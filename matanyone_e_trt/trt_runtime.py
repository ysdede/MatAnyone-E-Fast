"""Runs the TensorRT engines with PyTorch CUDA tensors as zero-copy input/output buffers."""
import ctypes
import time
import weakref
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import torch

from matanyone_e_trt import plugin
from matanyone_e_trt.gate import GATE
from matanyone_e_trt.project import engine_file, has_engines, int8_engines, is_current, load_geometry
from matanyone_e_trt.specs import (BLOCKS, IMAGE_NETWORKS, INT8_LEVELS, NETWORKS, engine_dtype, example_input, packed_shape, read_as_bytes,
                                   split_blocks, tensor_specs)
from matanyone_e_trt.trt_utils import get_logger, import_tensorrt


_graph_launch = False  # not looked up yet


def graph_launch():
    """`cudaGraphLaunch(graph exec, stream) -> error code` of the CUDA runtime PyTorch uses, or
    None where it cannot be reached. `torch.cuda.CUDAGraph.replay()` launches on whatever
    stream is torch's current one, which costs a change of stream around every call that has to
    go elsewhere; this launches on the stream it is given."""
    global _graph_launch
    if _graph_launch is False:
        _graph_launch = None
        if hasattr(torch.cuda.CUDAGraph, "raw_cuda_graph_exec"):
            major = (torch.version.cuda or "").split(".")[0]
            for name in (f"cudart64_{major}.dll", f"libcudart.so.{major}"):  # loaded already, by PyTorch
                try:
                    function = ctypes.CDLL(name).cudaGraphLaunch
                except (OSError, AttributeError):
                    continue
                function.argtypes = [ctypes.c_void_p, ctypes.c_void_p]
                function.restype = ctypes.c_int
                _graph_launch = function
                break
    return _graph_launch


def _torch_dtype(trt, dtype) -> torch.dtype:
    return {trt.DataType.HALF: torch.float16, trt.DataType.FLOAT: torch.float32, trt.DataType.INT32: torch.int32,
            trt.DataType.UINT8: torch.uint8, trt.DataType.INT64: torch.int64, trt.DataType.BOOL: torch.bool}[dtype]


def packed(tensor: torch.Tensor) -> torch.Tensor:
    """[N, C, H, W] -> the same map in TensorRT's channels-last layout, [N, H, W, C8]."""
    out = torch.zeros(packed_shape(tensor.shape), dtype=tensor.dtype, device=tensor.device)
    out[..., :tensor.shape[1]] = tensor.permute(0, 2, 3, 1)
    return out


class Scratch:
    """Working memory that several engines use in turn.

    An engine needs a block of GPU memory for the tensors between its layers, and uses it only
    while it runs. By default each gets its own, so a set of engines holds the sum of their
    blocks although one at a time is in use. Engines that never run at the same time can be
    given the same block (TensorRT's user-managed device memory), which then has the size of
    the largest. Whoever puts engines into one `Scratch` promises that: they run on one CUDA
    stream, or are kept apart by events."""
    ALIGNMENT = 4096  # TensorRT asks for 256 bytes

    def __init__(self, device: torch.device):
        self.device = device
        self._buffer: Optional[torch.Tensor] = None
        self._pointer = 0
        self._engines = weakref.WeakSet()  # an engine that is dropped leaves by itself

    @property
    def size(self) -> int:
        """Bytes the members need: the most that one of them does."""
        return max((engine.scratch_size for engine in self._engines), default=0)

    def add(self, engine: "Engine") -> None:
        """Takes `engine` in; `commit` hands out the memory."""
        self._engines.add(engine)

    def remove(self, engine: "Engine") -> None:
        self._engines.discard(engine)

    def commit(self) -> None:
        """Gives every member the block, after making it large enough for all of them. Nothing
        of theirs may be running."""
        size = self.size
        if self._buffer is None or self._buffer.numel() < size + self.ALIGNMENT:
            self._buffer = None  # the old block goes before the new one comes
            self._buffer = torch.empty(size + self.ALIGNMENT, dtype=torch.uint8, device=self.device)
            self._pointer = -(-self._buffer.data_ptr() // self.ALIGNMENT) * self.ALIGNMENT
        for engine in self._engines:
            engine.work_in(self._pointer, self._buffer.numel() - self.ALIGNMENT)


class Engine:
    """One deserialized engine with fixed output buffers. Inputs are bound per call (no copies).

    Tensors are in the layout the engine was built for: [N, C, H, W], or for the feature maps of
    `specs.PACKED_EXCHANGE` TensorRT's channels-last layout (`packed`, shape [N, H, W, C8]).
    The members of an output block (`specs.BLOCKS`) are among the outputs as views of it. An
    input whose bytes the engine reads (`specs.read_as_bytes`) is bound as the uint8 tensor it is.

    With `cuda_graph`, the kernel launches of a call are recorded once per set of input buffers
    and replayed as a single CUDA graph afterwards, which removes TensorRT's per-layer launch
    overhead on the CPU. The engines qualify because nothing in them depends on the CPU mid-way:
    shapes are static and data-dependent work reads its sizes from GPU memory.

    `scratch`: working memory shared with other engines (`Scratch`), which has to be committed
    before the first inference; without it the engine has its own.
    """

    def __init__(self, trt, runtime, path: Path, device: torch.device, cuda_graph: bool = False, share=None,
                 geo=None, scratch: Optional[Scratch] = None):
        self.name = Path(path).stem
        self._setup = (trt, runtime, path, device, cuda_graph)
        self._geo = geo  # of the model, for engines that are part of one
        self.engine = share.engine if share is not None else runtime.deserialize_cuda_engine(Path(path).read_bytes())
        if self.engine is None:
            raise RuntimeError(f"Could not load {path}; it was probably built with another TensorRT version, GPU "
                               "or plugin library. Build the engines again (python -m matanyone_e_trt.build).")
        self.scratch_size = int(self.engine.device_memory_size_v2)
        self.scratch = scratch
        if scratch is None:
            self.context = self.engine.create_execution_context()
        else:
            self.context = self.engine.create_execution_context(trt.ExecutionContextAllocationStrategy.USER_MANAGED)
        if self.context is None:
            raise RuntimeError(f"Could not create an execution context for {path} (see TensorRT's message above).")
        self._scratch_pointer = None  # where the shared working memory is, once it has been handed out
        if scratch is not None:
            scratch.add(self)
        self.inputs: Dict[str, tuple] = {}
        self.outputs: Dict[str, torch.Tensor] = {}
        self.packed = set()  # tensors in the channels-last layout
        for i in range(self.engine.num_io_tensors):
            name = self.engine.get_tensor_name(i)
            shape = tuple(self.engine.get_tensor_shape(name))
            dtype = _torch_dtype(trt, self.engine.get_tensor_dtype(name))
            layout = self.engine.get_tensor_format(name)
            if layout == trt.TensorFormat.HWC8 and len(shape) == 4:
                shape = packed_shape(shape)
                self.packed.add(name)
            elif layout != trt.TensorFormat.LINEAR:
                raise RuntimeError(f"{path}: tensor '{name}' has a layout this code does not handle ({layout}); "
                                   "build the engines again")
            if self.engine.get_tensor_mode(name) == trt.TensorIOMode.INPUT:
                if geo is not None and read_as_bytes(name, geo):
                    words = (shape, dtype)
                    shape, dtype = tensor_specs(geo)[name]
                    if words != ((plugin.frame_words(*shape[-2:]),), plugin.WORD_DTYPE):
                        raise RuntimeError(f"{path}: input '{name}' is not the bytes of a {shape[-1]}x{shape[-2]} "
                                           "frame; the engine was built for another size or by another version")
                self.inputs[name] = (shape, dtype)
            else:
                self.outputs[name] = torch.zeros(shape, dtype=dtype, device=device)
                self.context.set_tensor_address(name, self.outputs[name].data_ptr())
        if geo is not None:
            if self.packed.intersection(BLOCKS):
                raise RuntimeError(f"{path}: an output block is channels-last, so its members are not "
                                   "contiguous; build the engines again")
            self.outputs = split_blocks(self.outputs, geo)
        self._names = list(self.inputs)
        self._bound: Dict[str, int] = {}
        self._redirected: Dict[str, int] = {}  # outputs that have been written elsewhere: name -> where now
        self.cuda_graph = cuda_graph
        self._graphs: Dict[tuple, object] = {}  # addresses of the inputs (and of outputs written elsewhere) -> captured graph
        self._execs: Dict[tuple, int] = {}  # the same -> the graph's handle for `graph_launch`
        self._seen: Dict[tuple, int] = {}
        self._records: list = []  # the graphs behind the handles `record` gave out
        self._handles = set()  # those handles
        self._failed_captures: list = []

    def twin(self, scratch: Optional[Scratch] = None) -> "Engine":
        """A second instance of this engine (same weights, its own output buffers, and its own
        working memory unless `scratch` is given), so that two inferences can be in flight at
        once, or with `scratch` prepared at once."""
        return Engine(*self._setup, share=self, geo=self._geo, scratch=scratch)

    def move_to(self, scratch: Scratch) -> None:
        """Takes this engine out of the working memory it shares and into `scratch` (to be
        committed by the caller). The engine must not be running."""
        if self.scratch is None:
            raise RuntimeError(f"{self.name} has working memory of its own, which cannot be exchanged")
        self.scratch.remove(self)
        self.scratch = scratch
        scratch.add(self)

    def work_in(self, pointer: int, size: int) -> None:
        """The shared working memory, from its `Scratch`. What was recorded of this engine's
        launches refers to the memory it had before and is dropped when that changes."""
        if pointer == self._scratch_pointer:
            return
        if size < self.scratch_size:
            raise RuntimeError(f"{self.name} needs {self.scratch_size} bytes of working memory, not {size}")
        self.context.set_device_memory(pointer, size)
        self._scratch_pointer = pointer
        self._graphs.clear()
        self._execs.clear()
        self._seen.clear()
        self._records.clear()
        self._handles.clear()

    def _bind(self, inputs: Dict[str, torch.Tensor], into: Optional[Dict[str, torch.Tensor]] = None) -> None:
        if into or self._redirected:
            for name in set(into or ()).union(self._redirected):
                own = self.outputs[name]
                target = into[name] if into and name in into else own
                if target.shape != own.shape or target.dtype != own.dtype or not target.is_contiguous():
                    raise ValueError(f"{self.name}: a buffer for output '{name}' must be contiguous {own.dtype} "
                                     f"{tuple(own.shape)}, got {target.dtype} {tuple(target.shape)}")
                if self._redirected.get(name, own.data_ptr()) != target.data_ptr():
                    self.context.set_tensor_address(name, target.data_ptr())
                    self._redirected[name] = target.data_ptr()
        for name, (shape, dtype) in self.inputs.items():
            tensor = inputs[name]
            if tuple(tensor.shape) != shape or tensor.dtype != dtype or not tensor.is_contiguous():
                raise ValueError(f"{self.name}: input '{name}' must be contiguous {dtype} {shape}, "
                                 f"got {tensor.dtype} {tuple(tensor.shape)}")
            pointer = tensor.data_ptr()
            if self._bound.get(name) != pointer:
                self.context.set_tensor_address(name, pointer)
                self._bound[name] = pointer

    def _capture(self, stream: torch.cuda.Stream, before=None):
        """Records the engine's launches on `stream` as a CUDA graph, behind the work that
        `before()` queues there if it is given; None if that failed.

        The capture is thread-local. Other threads use the GPU meanwhile (the video reader and
        the writers), and in CUDA's default mode a `synchronize` of theirs during a capture
        fails on their side and invalidates the capture on this one. Calls into the video
        encoder are kept out altogether (`gate`): those fail in any mode.
        """
        graph = torch.cuda.CUDAGraph()
        try:
            with GATE.recording(), torch.cuda.graph(graph, stream=stream, capture_error_mode="thread_local"):
                if before is not None:
                    before()
                if not self.context.execute_async_v3(stream.cuda_stream):
                    raise RuntimeError("enqueue failed during capture")
        except Exception as error:  # run without a graph rather than fail
            # The capture's memory pool has to outlive a capture that did not end properly, and
            # the stream refuses the next thing queued on it once more: something to refuse.
            self._failed_captures.append(graph)
            device = next(iter(self.outputs.values())).device
            for _ in range(4):
                try:
                    probe = torch.zeros(2, device=device)
                    probe[:1].copy_(probe[1:])
                    break
                except Exception:
                    pass
            last = len(self._failed_captures) >= 3
            print(f"[matanyone_e_trt] CUDA graph capture of {self.name} failed ({str(error).splitlines()[0]}); "
                  + ("running it without graphs from now on." if last else "running it normally this time."), flush=True)
            if last:
                self.cuda_graph = False
            return None
        return graph

    def record(self, stream: torch.cuda.Stream, inputs: Dict[str, torch.Tensor], before=None) -> Optional[int]:
        """Records as one unit the GPU work that `before()` queues on `stream` (the writing of
        an input, say) and this engine's inference from these input buffers behind it. Returns
        a handle that `launch` queues all of it with, in one call into the CUDA runtime and from
        any thread; None where that is not possible. Nothing runs here."""
        if not self.cuda_graph or graph_launch() is None:
            return None
        self._bind(inputs)
        graph = self._capture(stream, before)
        if graph is None:
            return None
        self._records.append(graph)
        handle = graph.raw_cuda_graph_exec()
        self._handles.add(handle)
        return handle

    def launch(self, handle: int, stream: torch.cuda.Stream) -> Dict[str, torch.Tensor]:
        """Queues on `stream` what was recorded under `handle` (`record`); returns the outputs."""
        if handle not in self._handles:
            raise RuntimeError(f"{self.name}: this recording is no longer valid (the engine's working memory changed "
                               "since); record it again")
        error = graph_launch()(handle, stream.cuda_stream)
        if error:
            raise RuntimeError(f"replaying the recorded launches of {self.name} failed with CUDA error {error}")
        return self.outputs

    def replay(self, inputs: Dict[str, torch.Tensor], stream: torch.cuda.Stream) -> Optional[Dict[str, torch.Tensor]]:
        """Queues one inference from these input buffers on `stream`, whatever torch's current
        stream is, if its launches have been recorded: one call into the CUDA runtime, from any
        thread. Returns the outputs, or None if the call has to be made the long way."""
        key = tuple([inputs[name].data_ptr() for name in self._names])
        if key not in self._execs:
            return None
        self._replay(key, stream)
        return self.outputs

    def _replay(self, key: tuple, stream: torch.cuda.Stream) -> None:
        handle = self._execs.get(key)
        if handle is None:
            self._graphs[key].replay()  # on torch's current stream
            return
        error = graph_launch()(handle, stream.cuda_stream)
        if error:
            raise RuntimeError(f"replaying the launches of {self.name} failed with CUDA error {error}")

    def __call__(self, stream: torch.cuda.Stream, inputs: Dict[str, torch.Tensor],
                 into: Optional[Dict[str, torch.Tensor]] = None) -> Dict[str, torch.Tensor]:
        """Queues one inference on `stream`, which must be torch's current stream. `into` names
        outputs to write into the caller's buffers instead of the engine's own (state that the
        caller keeps: nothing has to be copied out)."""
        outputs = dict(self.outputs, **into) if into else self.outputs
        if self.cuda_graph:
            key = tuple([inputs[name].data_ptr() for name in self._names])
            if into:
                key += tuple(into[name].data_ptr() for name in sorted(into))
            if key in self._graphs:
                self._replay(key, stream)
                return outputs
            self._bind(inputs, into)
            count = self._seen.get(key, 0) + 1
            self._seen[key] = count
            if count == 3:  # these buffers keep coming back: record the launches once, replay from now on
                graph = self._capture(stream)
                if graph is not None:
                    self._graphs[key] = graph
                    if graph_launch() is not None:
                        self._execs[key] = graph.raw_cuda_graph_exec()
                    self._replay(key, stream)  # capturing records the work without running it
                    return outputs
                self._seen[key] = 0  # another try when these buffers have come back again
        else:
            self._bind(inputs, into)
        if not self.context.execute_async_v3(stream.cuda_stream):
            raise RuntimeError(f"TensorRT execution of {self.name} failed (its own message is above). If the plugin "
                               "library was rebuilt since the engines were built, build the engines again: "
                               "python -m matanyone_e_trt.build --model <model folder>")
        return outputs


class TrtBackend:
    """`backend(name, **inputs) -> outputs` over the engines of a converted model (see `pipeline.MattingPipeline`).

    Outputs are views of buffers that the next call to the same engine overwrites. `networks`:
    the engines to load, by default the six that video runs through (`specs.NETWORKS`); see
    `still_networks` for still images.

    The engines share their working memory (`Scratch`), which takes a fifth to a third off the
    GPU memory a model needs: all of them work in one block, except those in `BESIDE`, which
    have their own. That is safe for calls queued on `stream`, where one engine runs after the
    other. A call queued elsewhere (`_stream`) must be kept from running while another engine
    of the block does, as `MattingPipeline` keeps the deep update apart with events; an engine
    in `BESIDE` may run next to anything. `share_memory=False` gives every engine its own block.

    `int8`: where the folder has an INT8 engine of a network (`convert --int8`), that one is
    loaded. False loads the FP16 engines throughout; "safe" loads the INT8 engines of the safe
    level only, that is the frame encoder in FP16 whatever the folder has
    (`specs.INT8_LEVELS`). True insists on there being an INT8 engine and "encoder" on the
    frame encoder's, and fail without (a conversion keeps an INT8 engine only where it is
    faster, so a folder converted with `--int8` need not have any). `int8` afterwards names
    the networks that run in INT8.
    """
    side_streams = True  # a call can be queued on another stream than `stream` (`_stream`)
    # What the loop runs next to another engine (the deep update, on its own stream): the
    # memory entry, and its counterpart for still images.
    BESIDE = ("memorize", "summarize")

    def __init__(self, model, engine_dir=None, device="cuda", cuda_graph: bool = True,
                 networks: Optional[Sequence[str]] = None, share_memory: bool = True, int8=None):
        trt = import_tensorrt()
        self.model = model = Path(model)
        self.geo = geo = load_geometry(model)
        if not is_current(model):
            raise RuntimeError(f"{model} was converted by another version of this project and does not fit this "
                               f"one. Convert it again: python -m matanyone_e_trt.convert --width {geo.width} "
                               f"--height {geo.height}")
        self.device = torch.device(device)
        self.logger = get_logger()
        if geo.plugin:
            plugin.load(trt)
        # A dedicated stream: TensorRT adds synchronisation when it is given the default stream.
        self.stream = torch.cuda.Stream(device=self.device)
        self.runtime = trt.Runtime(self.logger)
        engine_dir = Path(engine_dir) if engine_dir else model / "engines"
        networks = tuple(networks) if networks else NETWORKS
        missing = [name for name in networks if not (engine_dir / f"{name}.engine").is_file()]
        if missing:
            hint = ""
            if networks == NETWORKS and self.still_networks(model, engine_dir):
                hint = (" (this model was converted for still images only; for video convert it with "
                        "--pipelines video image live)")
            raise FileNotFoundError(f"No engines for {missing} in {engine_dir}; run matanyone_e_trt.convert{hint}")
        self.int8: Tuple[str, ...] = () if int8 is False else int8_engines(model, engine_dir, networks)
        if int8 == "safe":
            self.int8 = tuple(name for name in self.int8 if name in INT8_LEVELS["safe"])
        elif int8 not in (None, False, True, "encoder"):
            raise ValueError(f"int8={int8!r}: pass None, False, True, 'safe' or 'encoder'")
        if (int8 is True and not self.int8) or (int8 == "encoder" and "encode" in networks and "encode" not in self.int8):
            level = " encoder" if int8 == "encoder" else ""
            raise FileNotFoundError(f"The INT8 engines asked for are not in {engine_dir}. If the model was not converted "
                                    f"with them, add them with: python -m matanyone_e_trt.convert --width {geo.width} "
                                    f"--height {geo.height} --int8{level} --complete (an INT8 engine that is not "
                                    "faster than the FP16 one on this GPU is not kept, and then there is none to load)")
        self._scratch = Scratch(self.device) if share_memory else None
        self._encoders_scratch: Optional[Scratch] = None  # see `twin`
        self.engines = {name: Engine(trt, self.runtime, engine_dir / engine_file(name, name in self.int8), self.device,
                                     cuda_graph, geo=geo, scratch=None if name in self.BESIDE else self._scratch)
                        for name in networks}
        if self._scratch is not None:
            self._scratch.commit()
        self.packed = set().union(*(engine.packed for engine in self.engines.values()))
        for name in self.packed:  # every engine that touches such a tensor must agree on its layout
            for engine in self.engines.values():
                if (name in engine.inputs or name in engine.outputs) and name not in engine.packed:
                    raise RuntimeError(f"The engines in {engine_dir} disagree on the layout of '{name}'; build them again")
        for engine in self.engines.values():  # those that read the frame say what size they were built for
            if "image" in engine.inputs:
                height, width = engine.inputs["image"][0][-2:]
                if (height, width) != (geo.height, geo.width):
                    raise ValueError(f"Engines in {engine_dir} are for {width}x{height}, not {geo.width}x{geo.height}")

    @staticmethod
    def still_networks(model, engine_dir=None) -> Optional[Tuple[str, ...]]:
        """The engines to load for still images, when the model folder has the ones made for
        them (`specs.IMAGE_NETWORKS`); None when it does not, and still images run through the
        video networks."""
        return IMAGE_NETWORKS if has_engines(model, IMAGE_NETWORKS, engine_dir) else None

    def has(self, name: str) -> bool:
        """Whether network `name` is loaded."""
        return name in self.engines

    def precision_note(self) -> str:
        """For a tool's opening line: which networks run in INT8, if any."""
        return f"; INT8: {', '.join(self.int8)}" if self.int8 else ""

    def dtype_of(self, name: str) -> torch.dtype:
        return engine_dtype(name, self.geo)

    def zeros(self, name: str) -> torch.Tensor:
        shape = tensor_specs(self.geo)[name][0]
        return torch.zeros(packed_shape(shape) if name in self.packed else shape, dtype=self.dtype_of(name),
                           device=self.device)

    def placeholder(self, name: str) -> torch.Tensor:
        """A buffer to pass for input `name` when its contents do not matter: the output buffer of
        the engine that produces it, if there is one, so that it takes no memory of its own."""
        for engine in self.engines.values():
            if name in engine.outputs:
                return engine.outputs[name]
        return self.zeros(name)

    def to_engine(self, name: str, tensor: torch.Tensor) -> torch.Tensor:
        """An [N, C, H, W] tensor in the dtype and layout the engines exchange `name` in, on their device."""
        tensor = tensor.to(self.device, self.dtype_of(name))
        return packed(tensor) if name in self.packed else tensor.contiguous()

    def from_engine(self, name: str, tensor: torch.Tensor) -> torch.Tensor:
        """The reverse of `to_engine`'s layout change: what an engine produced as [N, C, H, W]."""
        if name in self.packed:
            return tensor[..., :tensor_specs(self.geo)[name][0][1]].permute(0, 3, 1, 2)
        return tensor

    def __call__(self, name: str, _into=None, _stream=None, **inputs) -> Dict[str, torch.Tensor]:
        """Queues engine `name` on `self.stream`, or on `_stream`; call it inside
        `torch.cuda.stream(...)` of that stream. `_into`: see `Engine.__call__`."""
        return self.engines[name](_stream or self.stream, inputs, _into)

    def twin(self, name: str) -> Engine:
        """A second instance of engine `name`, for work that is prepared while other engines
        run (`MattingPipeline.enable_lookahead`): it may run next to every engine but `name`
        itself. With shared working memory the two instances get a block of their own, which
        they share, and `name` leaves the common one."""
        engine = self.engines[name]
        if engine.scratch is None:
            return engine.twin()
        if self._encoders_scratch is None or engine.scratch is not self._encoders_scratch:
            if self._encoders_scratch is not None:
                raise RuntimeError("only one engine can have second instances when the working memory is shared")
            self.stream.synchronize()  # nothing of this engine may be running while its memory is exchanged
            self._encoders_scratch = Scratch(self.device)
            engine.move_to(self._encoders_scratch)
        spare = engine.twin(self._encoders_scratch)
        self._encoders_scratch.commit()
        return spare

    def working_memory(self) -> Dict[str, int]:
        """Bytes of working memory the engines hold, and what they would hold with a block each."""
        held = sum(engine.scratch_size for engine in self.engines.values() if engine.scratch is None)
        held += sum(scratch.size for scratch in (self._scratch, self._encoders_scratch) if scratch is not None)
        return {"held": held, "unshared": sum(engine.scratch_size for engine in self.engines.values())}


def time_engine(path: Path, geo, iters: int = 200, warmup: int = 30, device="cuda", busy_ms: float = 250.0) -> Dict[str, float]:
    """Latency in ms of one engine on its own, run the way `TrtBackend` runs it (replayed as a
    CUDA graph), on plausible inputs (`specs.example_input`). What the stock layers cost does not
    depend on the values, and the data-dependent work of the plugin is the same in every engine
    built from one graph, so this ranks such engines even though the inputs are not real frames
    (with the plugin, `read` takes about twice as long on these inputs as on real ones).

    The warm-up and the timed runs each last at least `busy_ms`. The card's clocks drop within
    milliseconds of a pause, and loading an engine is one; they need a while of steady work to
    come back up, which the `warmup` runs of an engine that takes a fraction of a millisecond
    do not give them: such an engine timed right after loading can come out at twice its time.
    """
    trt = import_tensorrt()
    if geo.plugin:
        plugin.load(trt)
    device = torch.device(device)
    engine = Engine(trt, trt.Runtime(get_logger()), path, device, cuda_graph=True, geo=geo)
    inputs = {}
    for name, (_, dtype) in engine.inputs.items():
        value = example_input(name, geo, device).to(dtype)
        inputs[name] = packed(value) if name in engine.packed else value.contiguous()
    stream = torch.cuda.Stream(device=device)
    times = []
    with torch.inference_mode(), torch.cuda.stream(stream):
        start, runs = time.perf_counter(), 0
        while runs < warmup or (time.perf_counter() - start) * 1e3 < busy_ms:
            engine(stream, inputs)
            stream.synchronize()
            runs += 1
        start = time.perf_counter()
        while len(times) < iters or ((time.perf_counter() - start) * 1e3 < busy_ms and len(times) < 50 * iters):
            t0 = time.perf_counter()
            engine(stream, inputs)
            stream.synchronize()
            times.append((time.perf_counter() - t0) * 1e3)
    times.sort()
    return {"ms": round(times[len(times) // 2], 4), "ms_p10": round(times[len(times) // 10], 4)}


def time_engines(paths: Sequence[Path], geo, passes: int = 3, iters: int = 80, warmup: int = 20) -> List[float]:
    """Latency in ms of engines built from the same graph, for comparing them: they are timed in
    turn, `passes` times over, and each gets the median of its best pass. Other programs that use
    the GPU now and then only ever add time, and this way they add it to every candidate alike.
    """
    best = [float("inf")] * len(paths)
    for _ in range(passes):
        for index, path in enumerate(paths):
            best[index] = min(best[index], time_engine(path, geo, iters, warmup)["ms"])
    return best
