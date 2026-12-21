"""Calibration for the INT8 engines (`convert --int8`).

    python -m matanyone_e_trt.calibrate --model work/1920x1080                              # on the official examples
    python -m matanyone_e_trt.calibrate --model work/1920x1080 -i my_footage.mp4 -m my_mask.png
    python -m matanyone_e_trt.build --model work/1920x1080 --int8                           # then build with the new ranges

An INT8 layer takes its input rounded to 255 steps of a range, one range per tensor. TensorRT
picks the ranges from what the tensors hold on example inputs (entropy calibration: the range
that loses the least information, which cuts off rare large values). This module feeds it those
inputs and writes the ranges to <model>/calibration/<network>.cache, which `build` reads.

The frame encoder is calibrated on frames: up to `--max-frames`, the same number from every
source and spread evenly over it. The other networks are given what the official model's own
networks hand them while it mattes the beginning of each source, for which it needs the mask
of the subject in the source's first frame (`-m`, one per source, as for `run`); sources
without a mask are left out there, and with no mask at all the official examples stand in.
The footage should look like what will be matted. Footage of another size is scaled to fill
the model's frame and cut in the middle. In our measurements the choice mattered little: an
encoder calibrated on 30 frames of one official example and one calibrated on the measured clip
itself gave the same accuracy on that clip.

TensorRT calibrates in FP32. The plugin's layers offer one precision each, so calibration runs
on a copy of the graph with those layers switched to FP32, and without the ones whose tensor
types are fixed (`FIXED_TYPE_OPS`). The ranges go by tensor name and serve the real graph.
"""
import argparse
import math
import time
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np
import torch

from matanyone_e_trt import plugin, upstream
from matanyone_e_trt.geometry import Geometry
from matanyone_e_trt.project import load_geometry, model_networks, read_meta, update_meta
from matanyone_e_trt.specs import INT8_LEVELS, INT8_NETWORKS, STILL_NETWORKS, engine_dtype
from matanyone_e_trt.trt_utils import get_logger, import_tensorrt
from matanyone_e_trt.video_io import iter_frames, load_mask

FOLDER = "calibration"
RECORD_BYTES = 6 << 30  # memory for the recorded inputs of the networks that are recorded in one run of the official model
TOGETHER = 16  # networks are recorded in one run if the memory holds this many calls of each; otherwise one network per run
# Plugin layers that write a network's outputs in the types the runtime keeps them in, whatever
# the rest of the network works in. They cannot be part of an FP32 calibration network and
# need not be: nothing behind them is calibrated. For calibration they are cut off, and what
# they read becomes an output of the graph.
FIXED_TYPE_OPS = ("MaeGates", "MaeAlphaHead")
ONNX_FLOAT = 1  # onnx.TensorProto.FLOAT


def cache_path(model: Path, name: str) -> Path:
    """Where the calibrated ranges of network `name` are kept."""
    return Path(model) / FOLDER / f"{name}.cache"


def default_sources() -> List[Tuple[Path, Path]]:
    """The two examples of the official repository, each with the mask of its first frame."""
    inputs = upstream.UPSTREAM_DIR / "inputs"
    return [(inputs / "video" / "test-sample1", inputs / "mask" / "test-sample1.png"),
            (inputs / "video" / "test-sample2.mp4", inputs / "mask" / "test-sample2.png")]


def fill(frame: np.ndarray, height: int, width: int) -> np.ndarray:
    """`frame` [H, W, 3], or a mask [H, W], scaled to cover height x width and cut in the middle."""
    h, w = frame.shape[:2]
    if (h, w) == (height, width):
        return frame
    scale = max(height / h, width / w)
    new_h, new_w = max(height, round(h * scale)), max(width, round(w * scale))
    how = cv2.INTER_NEAREST if frame.ndim == 2 else cv2.INTER_AREA if scale < 1 else cv2.INTER_CUBIC
    frame = cv2.resize(frame, (new_w, new_h), interpolation=how)
    top, left = (new_h - height) // 2, (new_w - width) // 2
    return np.ascontiguousarray(frame[top:top + height, left:left + width])


def load_frames(sources: Sequence, height: int, width: int, max_frames: int = 64) -> List[np.ndarray]:
    """Up to `max_frames` RGB frames [height, width, 3] from the videos or image folders in
    `sources`: the same number from each, spread evenly over it."""
    quota = max(1, math.ceil(max_frames / max(1, len(sources))))
    frames = []
    for source in sources:
        kept, stride = [], 1  # every `stride`-th frame; thinned out whenever there are twice the quota
        for index, frame in enumerate(iter_frames(str(source))):
            if index % stride:
                continue
            kept.append(fill(frame, height, width))
            if len(kept) >= 2 * quota + 1:
                kept, stride = kept[::2], stride * 2
        if not kept:
            raise ValueError(f"no frames in calibration source {source}")
        count = min(quota, len(kept))
        frames += [kept[round(i * (len(kept) - 1) / max(1, count - 1))] for i in range(count)]
    return frames[:max_frames]


class _Recorder:
    """A backend that keeps what some of the networks are given during the frames it is told
    to: one call per network and frame, on the CPU, in the types the engines take them in."""

    def __init__(self, backend, inputs: Dict[str, Sequence[str]], geo: Geometry):
        self.backend, self.inputs, self.geo = backend, inputs, geo
        self.kept: Dict[str, List[Dict[str, np.ndarray]]] = {name: [] for name in inputs}
        self._frame: Optional[Dict[str, list]] = None  # while a frame is recorded: network -> [calls so far, the one kept]
        self._names, self._take = set(), 0

    def __getattr__(self, attribute):  # device, zeros, dtype_of, ...
        return getattr(self.backend, attribute)

    def begin(self, names, take: int) -> None:
        """From here to `end`, keep of each network in `names` its call number `take` (from 0),
        or its last one if it is called fewer times."""
        self._names, self._take, self._frame = set(names), take, {}

    def end(self) -> None:
        for name, (_, call) in self._frame.items():
            self.kept[name].append(call)
        self._frame = None

    def _stored(self, key: str, tensor: torch.Tensor) -> np.ndarray:
        if tensor.is_floating_point() and engine_dtype(key, self.geo) == torch.float16:
            tensor = tensor.half()
        return tensor.detach().cpu().numpy()

    def __call__(self, name: str, _into=None, **inputs):
        if self._frame is not None and name in self._names:
            entry = self._frame.setdefault(name, [0, None])
            if entry[0] <= self._take:
                entry[1] = {key: self._stored(key, inputs[key]) for key in self.inputs[name]}
            entry[0] += 1
        return self.backend(name, _into=_into, **inputs)


def call_bytes(inputs: Sequence[Tuple[str, int, int]], geo: Geometry) -> int:
    """The memory one recorded call of a network takes (`inputs` as `_graph_inputs` gives them)."""
    return sum(count * (2 if engine_dtype(key, geo) == torch.float16 else 4) if kind == ONNX_FLOAT else 4 * count
               for key, kind, count in inputs)


def record_calls(geo: Geometry, inputs: Dict[str, Sequence[str]], clips: Sequence[Tuple[Path, Path]], calls: int,
                 frames_each: int = 32, n_warmup: int = 10) -> Dict[str, List[Dict[str, np.ndarray]]]:
    """What the networks in `inputs` (network -> the names of its inputs) are given while the
    official model, through its own networks behind the engines' interface, mattes the first
    `frames_each` frames of each clip (`clips`: pairs of a video or image folder and the mask of
    the subject in its first frame): `calls` calls of each network in all, from frames spread
    evenly over the clips.

    The networks for video are recorded as the clip is matted. Those for still images (if
    `inputs` names any, it may name no others) are recorded on single frames, each matted as a
    still image: a clip's first with its mask, later ones with the matte the video pass gave
    them, and of the passes over an image a different one each time.
    """
    from matanyone_e_trt.pipeline import MattingPipeline, TorchBackend
    stills = all(name in STILL_NETWORKS for name in inputs)
    if not stills and any(name in STILL_NETWORKS for name in inputs):
        raise ValueError("networks for video and for still images are recorded separately")
    recorder = _Recorder(TorchBackend(upstream.load_model(device="cuda"), geo, still=stills), inputs, geo)
    each = max(1, math.ceil(calls / len(clips)))
    images = 0
    for clip, mask_path in clips:
        frames = [fill(frame, geo.height, geo.width) for frame in iter_frames(str(clip), frames_each)]
        if not frames:
            raise ValueError(f"no frames in calibration source {clip}")
        count = min(each, len(frames))
        picked = {round(i * (len(frames) - 1) / max(1, count - 1)) for i in range(count)}
        mask = torch.from_numpy(fill(load_mask(str(mask_path)), geo.height, geo.width) / 255.0)
        pipeline = MattingPipeline(recorder.backend if stills else recorder, geo)
        as_stills = []
        for index, frame in enumerate(frames[:max(picked) + 1]):
            image = torch.from_numpy(frame).to(recorder.device).permute(2, 0, 1).unsqueeze(0).contiguous()
            if index in picked and not stills:
                recorder.begin(inputs, take=n_warmup + 1)  # the last of the calls made for this frame
            alpha = pipeline.start(image, mask, n_warmup) if index == 0 else pipeline.step(image)
            if index in picked and not stills:
                recorder.end()
            elif index in picked:
                as_stills.append((image, mask if index == 0 else (alpha.float() > 0.5).float().cpu().reshape(geo.height, geo.width)))
        del pipeline, frames
        for image, subject in as_stills:
            recorder.begin(inputs, take=(3 * images) % (n_warmup + 1))
            MattingPipeline(recorder, geo).matte_image(image, subject, n_warmup)
            recorder.end()
            images += 1
    torch.cuda.synchronize()
    kept = recorder.kept
    del recorder
    torch.cuda.empty_cache()
    return kept


def fp32_copy(graph: Path, copy: Path) -> int:
    """Writes the copy of an ONNX graph that calibration runs on: its plugin layers work in FP32
    (their `half` attributes off), and those of `FIXED_TYPE_OPS` are cut off, with what they
    read as outputs in their place. Returns how many nodes and attributes were changed."""
    import onnx
    model = onnx.load(str(graph))
    changed = 0
    for node in model.graph.node:
        if node.op_type.startswith("Mae"):
            for attribute in node.attribute:
                if (attribute.name == "half" or attribute.name.endswith("_half")) and attribute.i:
                    attribute.i = 0
                    changed += 1
    produced = {output for node in model.graph.node for output in node.output}
    for node in [node for node in model.graph.node if node.op_type in FIXED_TYPE_OPS]:
        written = {output for output in node.output if output}
        outputs = {output.name for output in model.graph.output}
        if not written <= outputs or any(name in written for other in model.graph.node for name in other.input):
            raise RuntimeError(f"{node.name} of {Path(graph).name} is read by other layers: it cannot be left out of the calibration")
        model.graph.node.remove(node)
        for output in [output for output in model.graph.output if output.name in written]:
            model.graph.output.remove(output)
        for name in node.input:
            if name in produced and name not in {output.name for output in model.graph.output}:
                model.graph.output.append(onnx.helper.make_tensor_value_info(name, onnx.TensorProto.FLOAT, None))
        changed += 1
    for inp in model.graph.input:
        if inp.type.tensor_type.elem_type == onnx.TensorProto.FLOAT16:
            inp.type.tensor_type.elem_type = onnx.TensorProto.FLOAT
            changed += 1
    onnx.save(model, str(copy))
    return changed


def ranges_reader(trt, cache: Path):
    """What `build` gives TensorRT as its calibrator: it only hands over ranges that were
    calibrated before."""
    class Ranges(trt.IInt8EntropyCalibrator2):
        def __init__(self):
            trt.IInt8EntropyCalibrator2.__init__(self)

        def get_batch_size(self):
            return 1

        def get_batch(self, names):
            return None

        def read_calibration_cache(self):
            return Path(cache).read_bytes()

        def write_calibration_cache(self, data):
            pass

    return Ranges()


def calibrate_network(trt, graph: Path, cache: Path, batches: Sequence[Dict[str, np.ndarray]], device="cuda") -> float:
    """Runs TensorRT's calibration of `graph` (which has to be able to run in FP32, see
    `fp32_copy`) on `batches`, each the network's inputs by name as arrays that hold the bytes
    TensorRT is to read. Writes the ranges to `cache`. Returns the seconds it took."""
    logger = get_logger()
    buffers = {name: torch.empty(array.nbytes, dtype=torch.uint8, device=device) for name, array in batches[0].items()}

    class Batches(trt.IInt8EntropyCalibrator2):
        def __init__(self):
            trt.IInt8EntropyCalibrator2.__init__(self)
            self.index = 0

        def get_batch_size(self):
            return 1

        def get_batch(self, names):
            if self.index >= len(batches):
                return None
            batch = batches[self.index]
            for name in names:
                array = np.ascontiguousarray(batch[name])
                buffers[name].copy_(torch.from_numpy(array.view(np.uint8).reshape(-1)))
            torch.cuda.synchronize(device)
            self.index += 1
            return [int(buffers[name].data_ptr()) for name in names]

        def read_calibration_cache(self):
            return None

        def write_calibration_cache(self, data):
            Path(cache).parent.mkdir(parents=True, exist_ok=True)
            Path(cache).write_bytes(bytes(data))

    builder = trt.Builder(logger)
    network = builder.create_network(0)
    parser = trt.OnnxParser(network, logger)
    if not parser.parse_from_file(str(graph)):
        errors = "\n".join(str(parser.get_error(i)) for i in range(parser.num_errors))
        raise RuntimeError(f"TensorRT could not parse {graph}:\n{errors}")
    config = builder.create_builder_config()
    config.builder_optimization_level = 0  # the engine is thrown away: only the ranges are kept
    config.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, 4 << 30)
    config.set_flag(trt.BuilderFlag.INT8)
    config.int8_calibrator = calibrator = Batches()
    Path(cache).unlink(missing_ok=True)
    t0 = time.time()
    if builder.build_serialized_network(network, config) is None or not Path(cache).is_file():
        raise RuntimeError(f"TensorRT could not calibrate {Path(graph).name} (see the log above)")
    del calibrator
    return time.time() - t0


class _AsRead:
    """Recorded calls as a sequence of batches for `calibrate_network`, each converted when it is
    asked for: floating-point inputs to FP32, anything else as its bytes, in whole 32-bit words."""

    def __init__(self, calls: List[Dict[str, np.ndarray]], inputs: Sequence[Tuple[str, int, int]]):
        self.calls, self.inputs = calls, inputs

    def __len__(self) -> int:
        return len(self.calls)

    def __getitem__(self, index: int) -> Dict[str, np.ndarray]:
        batch = {}
        for name, kind, count in self.inputs:
            array = self.calls[index][name]
            if kind == ONNX_FLOAT and name != "image":
                array = np.ascontiguousarray(array, dtype=np.float32).reshape(-1)
                if array.size != count:
                    raise ValueError(f"input '{name}' was recorded with {array.size} values; the graph takes {count}")
            else:
                raw = np.ascontiguousarray(array).view(np.uint8).reshape(-1)
                if raw.size > 4 * count:
                    raise ValueError(f"input '{name}' was recorded with {raw.size} bytes; the graph takes {4 * count}")
                array = np.zeros(4 * count, dtype=np.uint8)
                array[:raw.size] = raw
            batch[name] = array
        return batch


def _graph_inputs(graph: Path) -> List[Tuple[str, int, int]]:
    """The inputs of an ONNX graph: name, element type and number of elements."""
    import onnx
    return [(tensor.name, tensor.type.tensor_type.elem_type, int(np.prod([d.dim_value for d in tensor.type.tensor_type.shape.dim])))
            for tensor in onnx.load(str(graph), load_external_data=False).graph.input]


def calibrate(model: Path, sources: Optional[Sequence] = None, max_frames: int = 64,
              networks: Optional[Sequence[str]] = None, masks: Optional[Sequence] = None,
              record_bytes: int = RECORD_BYTES) -> Dict:
    """Calibrates the networks of `model` that can have an INT8 engine (`specs.INT8_NETWORKS`;
    `networks` narrows them down) on `sources`: videos or image folders, with `masks` the mask of
    the subject in the first frame of each (see the module's text; default: the official
    examples). `max_frames`: the frames, or recorded calls, each network is calibrated on at
    most; `record_bytes` of memory bound the recorded calls further, which are large at large
    frame sizes. Returns what was recorded in model.json."""
    model = Path(model)
    geo = load_geometry(model)
    if not geo.plugin:
        raise RuntimeError("The INT8 engines need the plugin; build it (python -m matanyone_e_trt.plugin) and convert again.")
    exported = model_networks(model)
    names = [name for name in INT8_NETWORKS if name in exported and (networks is None or name in networks)]
    if not names:
        raise ValueError(f"{model} has none of the networks that can be INT8 ({', '.join(INT8_NETWORKS)})")
    upstream.ensure_upstream()
    if sources is None:
        clips = default_sources()
    else:
        masks = list(masks or [])
        if len(masks) > len(sources):
            raise ValueError("more calibration masks than sources")
        clips = [(Path(source), Path(mask) if mask else None) for source, mask in zip(sources, masks + [None] * len(sources))]
    for path in [path for clip in clips for path in clip if path is not None]:
        if not path.exists():
            raise FileNotFoundError(f"calibration source {path} not found")
    inputs = {name: _graph_inputs(model / "onnx" / f"{name}.onnx") for name in names}
    framed = [name for name in names if [key for key, _, _ in inputs[name]] == ["image"]]
    recorded = [name for name in names if name not in framed]
    trt = import_tensorrt()
    plugin.load(trt)
    height, width = geo.height, geo.width
    record: Dict = {}  # per network: what it was calibrated on

    def run(name: str, batches: Sequence, what: str) -> None:
        copy = model / FOLDER / f"{name}.fp32.onnx"
        copy.parent.mkdir(parents=True, exist_ok=True)
        fp32_copy(model / "onnx" / f"{name}.onnx", copy)
        try:
            seconds = calibrate_network(trt, copy, cache_path(model, name), batches)
        finally:
            copy.unlink(missing_ok=True)
        print(f"  {name}: {len(batches)} {what}, {seconds:.0f} s", flush=True)

    if framed:
        frames = load_frames([clip for clip, _ in clips], height, width, max_frames)
        print(f"Calibrating {', '.join(framed)} on {len(frames)} frames from {', '.join(clip.name for clip, _ in clips)} ...",
              flush=True)
        words = plugin.frame_words(height, width)
        images = []
        for frame in frames:  # the image as the engines read it: RGB planes, in whole 32-bit words
            image = np.zeros(4 * words, dtype=np.uint8)
            image[:3 * height * width] = frame.transpose(2, 0, 1).reshape(-1)
            images.append({"image": image})
        del frames
        for name in framed:
            run(name, images, "frames")
            record[name] = {"sources": [str(clip) for clip, _ in clips], "frames": len(images), "tensorrt": trt.__version__}
        del images
    if recorded:
        masked = [clip for clip in clips if clip[1] is not None]
        if not masked:
            masked = default_sources()
            print(f"  No masks came with the calibration sources: {', '.join(recorded)} are calibrated on the official "
                  "examples (pass the mask of the subject in each source's first frame to use your footage for them too).")
        each = max(8, max_frames // len(masked))
        fits = lambda group: record_bytes // sum(call_bytes(inputs[name], geo) for name in group)
        # The networks for video and those for still images are recorded in turn, and what is recorded in one
        # run of the official model is held in memory at once. Where that leaves too few calls of each
        # network (large frames), every network gets a run of its own.
        runs = []
        for group in ([name for name in recorded if name not in STILL_NETWORKS], [name for name in recorded if name in STILL_NETWORKS]):
            if group:
                runs += [group] if fits(group) >= min(max_frames, TOGETHER) else [[name] for name in group]
        for group in runs:
            calls = max(2, min(max_frames, fits(group)))
            print(f"Recording up to {calls} calls of {', '.join(group)} while the official model mattes the first {each} "
                  f"frames of {', '.join(clip.name for clip, _ in masked)} ...", flush=True)
            kept = record_calls(geo, {name: [key for key, _, _ in inputs[name]] for name in group}, masked, calls, each)
            for name in group:
                if not kept[name]:
                    raise RuntimeError(f"nothing was recorded for {name}")
                record[name] = {"sources": [str(clip) for clip, _ in masked], "masks": [str(mask) for _, mask in masked],
                                "calls": len(kept[name]), "tensorrt": trt.__version__}
                run(name, _AsRead(kept.pop(name), inputs[name]), "calls")
            del kept
    update_meta(model, calibration={**read_meta(model).get("calibration", {}), **record})
    return record


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", required=True, help="model folder written by the export step")
    parser.add_argument("-i", "--input", nargs="*", default=None,
                        help="videos or image folders to calibrate on (default: the official examples)")
    parser.add_argument("-m", "--mask", nargs="*", default=None,
                        help="the mask of the subject in the first frame of each input, in the same order")
    parser.add_argument("--max-frames", type=int, default=64,
                        help="frames, or recorded calls, each network is calibrated on at most (default 64)")
    parser.add_argument("--memory-gb", type=float, default=RECORD_BYTES / 2**30,
                        help="memory for the recorded inputs, which bounds their number at large frame sizes (default 6)")
    parser.add_argument("--only", nargs="*", default=None, help="calibrate only these networks")
    parser.add_argument("--level", default="encoder", choices=tuple(INT8_LEVELS),
                        help="the INT8 level to calibrate for: 'safe' leaves the frame encoder out (default: encoder, "
                             "that is every network that can be INT8)")
    args = parser.parse_args()
    print(load_geometry(args.model).describe())
    networks = [name for name in INT8_LEVELS[args.level] if not args.only or name in args.only]
    calibrate(args.model, args.input or None, args.max_frames, networks, args.mask, int(args.memory_gb * 2**30))


if __name__ == "__main__":
    main()
