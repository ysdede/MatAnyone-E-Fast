"""Frame-by-frame matting loop on top of the networks of `modules.py`.

The loop is the same whether the networks run in PyTorch (`TorchBackend`, used to validate the
re-implementation against upstream) or as TensorRT engines (`trt_runtime.TrtBackend`). A backend
is a callable `backend(name, **inputs) -> dict of outputs`, with every tensor on the GPU.
"""
from typing import Dict, List, Optional

import torch

from matanyone_e_trt import ops
from matanyone_e_trt.geometry import Geometry
from matanyone_e_trt.memory_bank_copy import load_fused_copy
from matanyone_e_trt.modules import build_modules
from matanyone_e_trt.specs import DECODER_FEATURES, NETWORKS, STILL_NETWORKS, split_blocks, tensor_specs

# What `still_start` reads of the encoder's outputs (next to the image and the given mask), and
# which of its outputs are the decoder's.
STILL_START_INPUTS = ("f8", "f4", "stem", "pix_mask")
DECODER_TERMS = ("short8", "short4", "skip2", "short2")


class TorchBackend:
    """Runs the export modules directly in PyTorch (FP32); with `still` also the ones for still
    images (`specs.STILL_NETWORKS`), which `MattingPipeline.matte_image` then uses."""

    def __init__(self, net, geo: Geometry, still: bool = False):
        torch.backends.cudnn.allow_tf32 = torch.backends.cuda.matmul.allow_tf32 = False  # real FP32
        self.modules = build_modules(net, geo, still=still)
        self.device = net.pixel_mean.device
        self.geo = geo
        self.stream = torch.cuda.current_stream(self.device)

    def has(self, name: str) -> bool:
        return name in self.modules

    def dtype_of(self, name: str) -> torch.dtype:
        return tensor_specs(self.geo)[name][1]

    def zeros(self, name: str) -> torch.Tensor:
        shape, dtype = tensor_specs(self.geo)[name]
        return torch.zeros(shape, dtype=dtype, device=self.device)

    def to_engine(self, name: str, tensor: torch.Tensor) -> torch.Tensor:
        """`tensor` as the networks exchange `name` (the TensorRT backend changes dtype and layout)."""
        return tensor.to(self.device, self.dtype_of(name)).contiguous()

    def from_engine(self, name: str, tensor: torch.Tensor) -> torch.Tensor:
        return tensor

    def placeholder(self, name: str) -> torch.Tensor:
        """A buffer to pass for input `name` when its contents do not matter."""
        return self.zeros(name)

    @torch.inference_mode()
    def __call__(self, name: str, _into=None, **inputs) -> Dict[str, torch.Tensor]:
        """`_into`: outputs to write into the caller's buffers (see `trt_runtime.Engine.__call__`)."""
        module = self.modules[name]
        outputs = module(*[inputs[k] for k in module.input_names])
        if isinstance(outputs, torch.Tensor):
            outputs = (outputs,)
        outputs = split_blocks(dict(zip(module.output_names, outputs)), self.geo)
        for key, buffer in (_into or {}).items():
            outputs[key] = buffer.copy_(outputs[key])
        return outputs


class MemoryBank:
    """Fixed-size memory: slot 0 holds the permanent first frame, the rest is a FIFO of recent frames.

    Per matching level there are two tables (see `Geometry.memory_tables`) with one entry per
    memory location, followed by 'null' locations (`Geometry.mem_rows`). The locations of unused
    slots are flagged as invalid. A table is [locations, channels], or the other way round where
    `Geometry.channel_major` says so.
    """

    def __init__(self, geo: Geometry, backend):
        self.geo = geo
        self.tables = {name: backend.zeros(f"mem_{name}") for name in geo.memory_tables()}
        # Every table as [locations, channels], whichever way it is stored.
        self._major = {name: geo.channel_major(int(name.rsplit("_lv", 1)[1])) for name in self.tables}
        self._rows = {name: table.t() if self._major[name] else table for name, table in self.tables.items()}
        self.mem_keep = backend.zeros("mem_keep")
        self._fused_copy = load_fused_copy()
        self.clear()

    def clear(self) -> None:
        for name, table in self._rows.items():
            table.zero_()
            if name.startswith(("feat", "key0")):
                table[:, -1] = 1.0  # invalid flag
        self.num_frames = 0
        self._fifo: List[int] = []  # working slots, oldest first
        self.mem_keep.fill_(0)

    def add(self, entry: Dict[str, torch.Tensor]) -> None:
        T = self.geo.max_mem_frames
        if self.num_frames == 0:
            slot = 0
        elif self.num_frames < T:
            slot = self.num_frames
            self._fifo.append(slot)
        else:
            slot = self._fifo.pop(0)
            self._fifo.append(slot)
        self.num_frames = min(self.num_frames + 1, T)
        pairs = [] if self._fused_copy else None
        for name, table in self._rows.items():
            rows = entry[name].t() if self._major[name] else entry[name]
            n = rows.shape[0]
            if pairs is None:
                table[slot * n:(slot + 1) * n] = rows
            else:
                pairs.append((table[slot * n:(slot + 1) * n], rows))
        if pairs is not None:
            self._fused_copy(pairs)
        self.mem_keep.fill_(self.geo.mem_keep(self.num_frames))

    def inputs(self) -> Dict[str, torch.Tensor]:
        out = {f"mem_{name}": table for name, table in self.tables.items()}
        if self.geo.use_smp:
            out["mem_keep"] = self.mem_keep
        return out


class MattingPipeline:
    """Upstream's `InferenceCore` for one object, without long-term memory, on fixed-size frames."""

    def __init__(self, backend, geo: Geometry, obj_mem_window: Optional[int] = 200):
        self.backend, self.geo = backend, geo
        self.device = backend.device
        self.obj_mem_window = obj_mem_window  # memorize updates (~1000 frames at mem_every=5); None = unbounded
        self._obj_mem_updates = 0
        self.memory = MemoryBank(geo, backend)
        # State carried from frame to frame. These are owned here (copied out of the backend's
        # output buffers, which the next call overwrites); the rest are read straight from the
        # outputs of `mask_encode`, which stay valid until its next call. `obj_mem` holds the
        # running sums of the object summaries, `obj_values` their average (see `modules.Memorize`).
        self.state: Dict[str, torch.Tensor] = {name: backend.zeros(name) for name in
                                               ("obj_mem", "obj_values", "last_uncert")}
        # The sensory memory lives in two buffers: an update reads one and writes the other
        # (`_update_sensory`), so that it is never copied. With the plugin an update also leaves
        # an FP16 copy, which is what the convolutions read (the decoder's and the next
        # update's); it alternates between two buffers in step.
        self._sensory = [{"sensory": backend.zeros("sensory")} for _ in range(2)]
        if geo.plugin:
            for buffers in self._sensory:
                buffers["sensory_half"] = backend.zeros("sensory_half")
        self.state.update(self._sensory[0])
        self._decoder_sensory = "sensory_half" if geo.plugin else "sensory"
        # The matte averaged to 1/16, which the decoder writes and also reads (the previous
        # frame's): two buffers again, written in turn.
        self._mask16 = [backend.zeros("mask16") for _ in range(2)]
        self.state["last_mask16"] = self._mask16[0]
        # The decoder's features for the sensory update: its outputs once it has run. Before
        # that the update's result is not used, so anything of the right size will do.
        self._no_features = {name: backend.placeholder(name) for name in DECODER_FEATURES}
        self.state.update(self._no_features)
        self._norm = [v.to(self.device) for v in ops.frame_normalisation(geo.pixel_mean, geo.pixel_std)]
        self._first_given = {}  # see `_start`
        # The engines read every frame from this buffer, so they always see the same addresses,
        # which is what lets their launch sequences be replayed as CUDA graphs. Callers either
        # write the frame into it and pass it, or pass another tensor, which is copied in.
        self.image = backend.zeros("image")
        self._handover = torch.cuda.Event() if self.device.type == "cuda" else None  # see `_after_caller`
        # A second stream for the deep update, which runs next to the memory entry (`_memorize`).
        self._side = None
        if getattr(backend, "side_streams", False):
            self._side = (torch.cuda.Stream(device=self.device), torch.cuda.Event(), torch.cuda.Event())
        # Whether the backend has the networks made for still images, and those for video
        # (`matte_image` uses the former where they are there, `start` and `step` need the latter).
        self._still_networks = all(backend.has(name) for name in STILL_NETWORKS)
        self._video_networks = all(backend.has(name) for name in NETWORKS)
        self._ahead = None  # see `prepare`
        self._prepared = None
        self._started = False  # whether `start` has set up the state that `step` continues from
        self.ti = 0
        self.last_mem_ti = 0
        self.refine_counts: List[torch.Tensor] = []  # per frame: coarse cells above the uncertainty threshold

    def _encode(self, image) -> Dict[str, torch.Tensor]:
        if self._ahead is None:
            return self.backend("encode", image=image)
        # With look-ahead there are two encoders; use the one whose frame buffer this is.
        ahead = self._ahead
        feats = ahead["encoders"][ahead["slot"]](self.backend.stream, {"image": image})
        # The two may work in the same memory (`TrtBackend.twin`): the one that `prepare` starts
        # next, on the look-ahead stream, has to wait for this one.
        ahead["fence"].record(self.backend.stream)
        ahead["stream"].wait_event(ahead["fence"])
        return feats

    def _update_sensory(self, network: str, _stream=None, **inputs) -> Dict[str, torch.Tensor]:
        """Runs a network that updates the sensory memory: it reads the memory from one of its
        two buffers and writes the other, which is the memory from then on."""
        st = self.state
        target = self._sensory[1] if st["sensory"] is self._sensory[0]["sensory"] else self._sensory[0]
        on = {} if _stream is None else {"_stream": _stream}
        out = self.backend(network, _into={f"{name}_out": buffer for name, buffer in target.items()},
                           **on, **self._sensory_now(), **inputs)
        st.update(target)
        return out

    def _sensory_now(self) -> Dict[str, torch.Tensor]:
        """The sensory memory as an update reads it."""
        return {name: self.state[name] for name in self._sensory[0]}

    def _encode_mask(self, frame_alpha, mask, feats, decoded: bool = True, terms=None) -> None:
        """The value features of a matte, and with them the sensory update that follows the
        decoder that produced it (`decoded=False`: the matte is a given mask, there was none).
        `frame_alpha`: the mask encoder's input as the decoder leaves it, which with `terms` (a
        still image on its own networks, see `_start`) is the matte's blocks alone; the frame's
        share of the first convolution is among the terms then, and what `read` would need of
        the matte is not made."""
        st = self.state
        if terms is not None:
            out = self._update_sensory("mask_encode_still", matte_blocks=frame_alpha, stem_share=terms["stem_share"],
                                       pix_mask=feats["pix_mask"], **{name: st[name] for name in DECODER_FEATURES})
            self.state["last_msk_value"] = out["msk_value"]
            return
        inputs = dict(frame_alpha=frame_alpha, mask=mask, mask16=st["last_mask16"], pix_mask=feats["pix_mask"])
        if decoded:
            out = self._update_sensory("mask_encode", **inputs, **{name: st[name] for name in DECODER_FEATURES})
        else:  # the update's result goes nowhere
            out = self.backend("mask_encode", **self._sensory_now(), **inputs, **self._no_features)
        self.state["last_msk_value"] = out["msk_value"]
        for s in self.geo.coarse_scales:
            self.state[f"last_mask_lv{s}"] = out[f"mask_lv{s}"]
            self.state[f"last_msk_value_lv{s}"] = out[f"msk_value_lv{s}"]

    def _memorize(self, feats, reset: bool, bank: bool = True) -> None:
        """`bank=False` leaves the memory bank alone: a still image never reads it. Where the
        backend has the network that makes the object summaries alone, the entry is not even
        computed then."""
        st = self.state
        if reset:  # upstream's clear_temp_mem(): drop the memory bank and the object summaries
            if bank:
                self.memory.clear()
            st["obj_mem"].zero_()
            self._obj_mem_updates = 0
        elif self.obj_mem_window and self._obj_mem_updates >= self.obj_mem_window:
            # Keep running sums bounded for long-running / 24-7 live streams without CPU-GPU sync:
            # `obj_values = obj_mem[..., :-1] / (obj_mem[..., -1:] + 1e-4)` is scale-invariant, so
            # uniform EMA decay preserves the ratio while preventing FP32 mantissa saturation.
            st["obj_mem"].mul_((self.obj_mem_window - 1.0) / self.obj_mem_window)
        # The deep update of the sensory memory, which upstream does on the same frames. It and
        # the memory entry read the same things and write different ones, and neither fills the
        # GPU: where the backend can, the update runs on a second stream next to the entry.
        side = self._side
        if side is not None:
            stream, before, after = side
            before.record(self.backend.stream)
            stream.wait_event(before)
            with torch.cuda.stream(stream):
                self._update_sensory("deep_update", _stream=stream, msk_value=st["last_msk_value"])
            after.record(stream)
        if not bank and self._still_networks:
            out = self.backend("summarize", msk_value=st["last_msk_value"], mask16=st["last_mask16"],
                               obj_mem=st["obj_mem"])
        else:
            out = self.backend("memorize", msk_value=st["last_msk_value"], mask16=st["last_mask16"],
                               obj_mem=st["obj_mem"], key=feats["key"], shrink_root=feats["shrink_root"])
        st["obj_mem"].copy_(out["obj_mem_out"])
        st["obj_values"].copy_(out["obj_values"])
        self._obj_mem_updates += 1
        if bank:
            self.memory.add(out)
        if side is None:
            self._update_sensory("deep_update", msk_value=st["last_msk_value"])
        else:
            self.backend.stream.wait_event(side[2])
        self.last_mem_ti = self.ti

    def _decode(self, feats, visual, terms: Optional[Dict[str, torch.Tensor]] = None) -> torch.Tensor:
        """Returns the matte [1, 1, H, W]; `state['frame_alpha']` is then what `mask_encode` reads,
        as are the decoder's features for the sensory update, and `state['last_mask16']` is this
        matte's average. `terms`: the outputs of `still_start` for this frame, for the decoder
        that takes them (still images)."""
        st = self.state
        mask16 = self._mask16[1] if st["last_mask16"] is self._mask16[0] else self._mask16[0]
        # The frame for the full-resolution layers: `frame` as the encoder passes it on, or with
        # the plugin the image itself.
        frame = {"frame": feats["frame"]} if "frame" in feats else {"image": self.image}
        frame_terms = {"stem": feats["stem"]} if terms is None else {name: terms[name] for name in DECODER_TERMS}
        out = self.backend("decode" if terms is None else "decode_still", _into={"mask16": mask16}, **frame,
                           pix_decode=feats["pix_decode"], visual=visual,
                           last_mask16=st["last_mask16"], obj_values=st["obj_values"],
                           **{self._decoder_sensory: st[self._decoder_sensory]},
                           f8=feats["f8"], f4=feats["f4"], **frame_terms)
        st["frame_alpha"] = out["frame_alpha" if terms is None else "matte_blocks"]
        st["last_mask16"] = mask16
        for name in DECODER_FEATURES:
            st[name] = out[name]
        return out["mask"]

    def _crop(self, mask: torch.Tensor) -> torch.Tensor:
        left, _, top, _ = self.geo.pad
        return mask[0, 0, top:top + self.geo.height, left:left + self.geo.width]

    def _after_caller(self, *tensors) -> None:
        """The work runs on the backend's CUDA stream, and streams do not wait for each other: a
        tensor the caller made a moment ago on their own stream may still be in the making when
        this one reads it. So this stream is told to wait for what is queued on the caller's.
        Not for this object's own buffers (`image`, `next_image`), which callers write on its
        streams, and not for a caller that is on this stream already."""
        own = [self.image] if self._ahead is None else self._ahead["images"]
        if self._handover is None or not any(t is not None and t.is_cuda and not any(t is o for o in own)
                                             for t in tensors):
            return
        caller = torch.cuda.current_stream(self.device)
        if caller.cuda_stream != self.backend.stream.cuda_stream:
            self._handover.record(caller)
            self.backend.stream.wait_event(self._handover)

    def start(self, image: Optional[torch.Tensor], mask: torch.Tensor, n_warmup: int = 10) -> torch.Tensor:
        """First frame; see `_start`. Runs on the backend's CUDA stream (call `sync()` before
        using the result from another stream, e.g. before `.cpu()`)."""
        self._after_caller(image, mask)
        with torch.inference_mode(), torch.cuda.stream(self.backend.stream):
            return self._start(image, mask, n_warmup)

    def matte_image(self, image: Optional[torch.Tensor], mask: torch.Tensor, n_warmup: int = 10) -> torch.Tensor:
        """The matte of a still image: what `start` returns for it, without the work that only
        prepares a following frame (the memory bank, and encoding the final matte). `step` cannot
        follow; every call is independent of the ones before it."""
        self._after_caller(image, mask)
        with torch.inference_mode(), torch.cuda.stream(self.backend.stream):
            return self._start(image, mask, n_warmup, still=True)

    def step(self, image: Optional[torch.Tensor] = None, on_matte=None) -> torch.Tensor:
        """Next frame: uint8 [1, 3, height, width] -> alpha matte [height, width] (a view that the
        next call overwrites, made on the backend's stream: call `sync()` before using it from
        another). Without an image, the frame given to `prepare()`.

        A frame's work has two parts: what produces its matte, and after that what only prepares
        the next frame (encoding the new matte, and on every `mem_every`-th frame the memory
        update), about a sixth of the time and more on memory frames. `on_matte(alpha)`, if given,
        is called between the two, on the backend's stream: GPU work queued there, or an event
        recorded there, is done as soon as the matte is, which is what a live stream wants.
        """
        self._after_caller(image)
        with torch.inference_mode(), torch.cuda.stream(self.backend.stream):
            return self._step(image, on_matte)

    def sync(self) -> None:
        self.backend.stream.synchronize()

    # ---- encoding one frame ahead ----------------------------------------------------------
    # When the next frame is already known (files, not live video), its encoder can run while
    # the current frame is still in the later networks: the two overlap on the GPU instead of
    # queueing. That takes a second instance of the encoder with its own buffers, and frames
    # alternate between the two instances.
    def enable_lookahead(self) -> bool:
        """Sets up `prepare`. Returns False if the backend cannot run two encoders at once."""
        if self._ahead is None and hasattr(self.backend, "twin"):
            spare = self.backend.twin("encode")
            self._ahead = {"stream": torch.cuda.Stream(device=self.device), "slot": 0,
                           "images": [self.image, self.backend.zeros("image")],
                           "encoders": [self.backend.engines["encode"], spare],
                           "done": [torch.cuda.Event(), torch.cuda.Event()], "fence": torch.cuda.Event()}
        return self._ahead is not None

    @property
    def lookahead_stream(self):
        """The CUDA stream the frame for `prepare` has to be written on."""
        return self._ahead["stream"]

    @property
    def next_image(self) -> torch.Tensor:
        """The buffer for the frame after the current one, to be filled before `prepare()`."""
        ahead = self._ahead
        return ahead["images"][1 - ahead["slot"]]

    @property
    def next_slot(self) -> int:
        """Which of the two frame buffers `next_image` is (0 or 1): they take turns."""
        return 1 - self._ahead["slot"]

    def record_entry(self, slot: int, fill) -> Optional[int]:
        """For frames that always arrive at the same place (a camera's buffer in CPU memory):
        records as one unit the GPU work of `fill(image)`, which has to write frame buffer `slot`
        from there on `lookahead_stream`, and that buffer's encoder behind it. `prepare(handle)`
        then puts a frame on its way with a single call into the CUDA runtime, which matters
        because the first calls after a pause are slow ones and a live frame waits for them.
        None where the backend cannot do it. Nothing runs here."""
        ahead = self._ahead
        encoder, image = ahead["encoders"][slot], ahead["images"][slot]
        if not hasattr(encoder, "record"):
            return None
        return encoder.record(ahead["stream"], {"image": image}, lambda: fill(image))

    def prepare(self, entry: Optional[int] = None) -> None:
        """Starts encoding the frame in `next_image`; the following `step()`, `start()` or
        `matte_image()` (called without an image) continues from it. Call it right after the
        `step`, `start` or `matte_image` of the current frame. With `entry`, a handle from
        `record_entry` for `next_slot`, the frame is written by this call as well; any thread
        may make it then, while no other thread uses this object.

        The buffer is the one that held the frame before the current one, so everything that
        reads that frame (the caller's own work included) has to be finished or queued on
        `lookahead_stream` by now; calling `sync()` once per frame takes care of it.
        """
        ahead = self._ahead
        slot = 1 - ahead["slot"]
        encoder, stream = ahead["encoders"][slot], ahead["stream"]
        if entry is not None:
            feats = encoder.launch(entry, stream)
        else:
            inputs = {"image": ahead["images"][slot]}
            # Once the encoder's launches are recorded, replaying them on its stream is one
            # call, with no change of torch's current stream around it.
            feats = encoder.replay(inputs, stream) if hasattr(encoder, "replay") else None
            if feats is None:
                with torch.inference_mode(), torch.cuda.stream(stream):
                    feats = encoder(stream, inputs)
        done = ahead["done"][slot]
        done.record(stream)
        self._prepared = (slot, feats, done)

    def _features(self, image: Optional[torch.Tensor]) -> Dict[str, torch.Tensor]:
        """The encoder's outputs for the frame to work on, which `self.image` holds afterwards:
        `image`, or without one the frame that `prepare()` started on."""
        if image is None:
            if self._prepared is None:
                raise RuntimeError("a call without an image needs a frame from prepare()")
            slot, feats, done = self._prepared
            self._prepared = None
            self._ahead["slot"] = slot
            self.image = self._ahead["images"][slot]
            self.backend.stream.wait_event(done)
            return feats
        if self._prepared is not None:
            raise RuntimeError("a frame was prepared; make this call without an image")
        if image is not self.image:
            self.image.copy_(image)
        return self._encode(self.image)

    def _start(self, image: Optional[torch.Tensor], mask: torch.Tensor, n_warmup: int = 10,
               still: bool = False) -> torch.Tensor:
        """First frame. image: uint8 [1, 3, height, width]; mask: [height, width] in [0, 1].

        Mirrors upstream: memorise the given mask, then predict the first frame `n_warmup + 1`
        times, each time replacing the memory with the latest prediction. Returns the alpha
        matte [height, width] of the first frame. With `still` see `matte_image`.
        """
        geo = self.geo
        if not (self._video_networks or (still and self._still_networks)):
            raise RuntimeError("the backend holds the networks for still images only: use matte_image(), or load "
                               "the networks for video")
        for name in self._sensory[0]:
            self.state[name].zero_()
        feats = self._features(image)  # the frame does not change during warm-up
        image = self.image
        own = still and self._still_networks  # a still image on the networks made for still images
        # Like upstream, the mask is padded to a multiple of 16 on its own, so a mask that is a few
        # rows smaller than the frame (1080 vs a 1088-row video) is centred on it.
        mask_pad = Geometry(mask.shape[-2], mask.shape[-1]).pad
        padded = torch.nn.functional.pad(mask.to(self.device, self.backend.dtype_of("mask"))[None, None], mask_pad)
        if tuple(padded.shape[-2:]) != (geo.H, geo.W):
            raise ValueError(f"mask of size {tuple(mask.shape[-2:])} does not fit {geo.width}x{geo.height} frames")
        self.ti = self.last_mem_ti = 0
        # The mask encoder's input, which `decode` writes from here on: normalised frame, then
        # matte, as 2x2 blocks; for a still image on its own networks the matte's blocks alone.
        if own:
            kind, given = "matte_blocks", ops.space_to_depth(padded.float())
        else:  # (in strips: as one expression this would set the peak of the whole run's GPU memory)
            kind = "frame_alpha"
            given = ops.first_frame_blocks(image, padded, self._norm, geo.pad, self.backend.dtype_of(kind))
        given = self.backend.to_engine(kind, given)
        if kind not in self._first_given:
            self._first_given[kind] = given
        else:  # the same buffer for every clip
            self._first_given[kind].copy_(given)
        # The given mask's average, which the decoder makes of every matte from here on.
        self._mask16[0].copy_(torch.nn.functional.avg_pool2d(padded.float(), 16))
        self.state["last_mask16"] = self._mask16[0]
        terms = None
        if own:
            # What a still image needs once, ahead of its eleven passes: what decoder and mask
            # encoder make of the frame alone, and the value features of the given mask. (On the
            # look-ahead stream, behind the next image's encoder, the frame's part was no gain:
            # it competes with the passes of the image before.)
            out = self.backend("still_start", image=image, matte_blocks=self._first_given[kind],
                               **{name: feats[name] for name in STILL_START_INPUTS})
            terms = {name: out[name] for name in (*DECODER_TERMS, "stem_share")}
            self.state["last_msk_value"] = out["msk_value"]
        else:
            self._encode_mask(self._first_given[kind], padded, feats, decoded=False)
        self._memorize(feats, reset=True, bank=not still)
        alpha = padded
        for i in range(n_warmup + 1):
            # Upstream's read_first_frame: the readout is the previous value, no matching.
            alpha = self._decode(feats, self.state["last_msk_value"], terms)
            if still and i == n_warmup:
                break
            self._encode_mask(self.state["frame_alpha"], alpha, feats, terms=terms)
            self._memorize(feats, reset=True, bank=not still)
        self._started = not still
        if not still:
            self.state["last_uncert"].copy_(feats["uncert_next"])
        self.refine_counts = []
        return self._crop(alpha)

    def _step(self, image: Optional[torch.Tensor], on_matte=None) -> torch.Tensor:
        st = self.state
        if not self._started:
            raise RuntimeError("step() needs a first frame: call start() before it")
        self.ti += 1
        feats = self._features(image)
        read_inputs = {k: st[k] for k in st if k.startswith("last_")}
        out = self.backend("read", key=feats["key"], selection_logits=feats["selection_logits"],
                           uncert_cur=feats["uncert_cur"], **read_inputs, **self.memory.inputs())
        if "refine_count" in out:
            self.refine_counts.append(out["refine_count"].clone())
        alpha = self._decode(feats, out["visual"])
        if on_matte is not None:
            on_matte(self._crop(alpha))
        self._encode_mask(st["frame_alpha"], alpha, feats)
        if self.ti - self.last_mem_ti >= self.geo.mem_every:
            self._memorize(feats, reset=False)
        st["last_uncert"].copy_(feats["uncert_next"])
        return self._crop(alpha)

    def refine_overflow(self) -> Optional[Dict[str, float]]:
        """How often the pure-ONNX refinement cap was hit (None with dense matching)."""
        if not self.refine_counts:
            return None
        counts = torch.stack(self.refine_counts).float().cpu()  # [frames, levels - 1]
        caps = torch.tensor([self.geo.refine_k(s) for s in self.geo.scales[:-1]], dtype=torch.float32)
        cells = torch.tensor([self.geo.cells(s) for s in self.geo.scales[:-1]], dtype=torch.float32)
        return {"frames": int(counts.shape[0]),
                "frames_over_cap": int((counts > caps).any(dim=1).sum()),
                "mean_fraction": [float(x) for x in (counts / cells).mean(dim=0)],
                "max_fraction": [float(x) for x in (counts / cells).max(dim=0).values],
                "cap_fraction": [float(x) for x in caps / cells]}
