"""Build TensorRT engines from the exported ONNX graphs.

    python -m matanyone_e_trt.build --model work/1920x1080

Uses TensorRT 10.x weak typing: the FP16 flag lets the builder pick FP16 or FP32 per layer by
speed, and selected layers are pinned to FP32 (precision constraints are obeyed, not just
preferred). Weak typing was removed in TensorRT 11, so this needs a 10.x release.

Every engine is built in each of the ways TensorRT has of compiling a network, and the fastest
one measured is kept: see `build_all`.

    python -m matanyone_e_trt.build --model work/1920x1080 --int8             # the INT8 engines (after `calibrate`)
    python -m matanyone_e_trt.build --model work/1920x1080 --int8 encoder     # those of the frame encoder too
"""
import argparse
import hashlib
import json
import re
import threading
import time
from pathlib import Path
from typing import Dict, Iterable, List, Optional

import torch

from matanyone_e_trt import plugin, upstream
from matanyone_e_trt.calibrate import cache_path, ranges_reader
from matanyone_e_trt.geometry import Geometry
from matanyone_e_trt.project import engine_file, load_geometry, model_networks, read_meta, update_meta
from matanyone_e_trt.specs import (ALL_NETWORKS, FP32_STATE, INT8_LEVELS, Precision, engine_dtype, int8_level,
                                   network_precision, packed_exchange, read_as_bytes)
from matanyone_e_trt.trt_runtime import time_engines
from matanyone_e_trt.trt_utils import get_logger, import_tensorrt


# The ways of compiling a network ("backend strategies") the builder tries at each optimisation
# level, in the order it tries them; below level 4 it is strategy 2 alone. See `StrategyWatch`.
STRATEGIES = {4: (3, 2), 5: (4, 3, 2)}
# An INT8 engine is kept if it is this much faster than the FP16 engine, as a fraction: less is
# within what two timings of one engine differ by, and INT8 always costs some accuracy.
INT8_MIN_GAIN = 0.01


def _trt_dtype(trt, dtype: torch.dtype):
    return {torch.float16: trt.DataType.HALF, torch.float32: trt.DataType.FLOAT, torch.int32: trt.DataType.INT32,
            torch.uint8: trt.DataType.UINT8, torch.int64: trt.DataType.INT64}[dtype]


class _Load:
    """GPU work that competes with whatever else is running while it is switched on: a thread
    keeps matrix products queued on streams of its own. An engine that runs meanwhile takes
    about 40 times as long (RTX 3080)."""
    LIMIT_SECONDS = 120.0  # switches itself off after this long, whatever happens

    def __init__(self, streams: int = 4, size: int = 2048):
        device = torch.device("cuda")
        self._a, self._b = (torch.randn(size, size, device=device) for _ in range(2))
        self._lanes = [(torch.cuda.Stream(device=device), torch.empty(size, size, device=device))
                       for _ in range(streams)]
        self._on, self._ready, self._busy = threading.Event(), threading.Event(), threading.Lock()
        self._stop, self._since = False, 0.0
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()
        self._ready.wait()

    def _batch(self) -> None:
        with self._busy:
            for stream, out in self._lanes:
                with torch.cuda.stream(stream):
                    for _ in range(5):
                        torch.mm(self._a, self._b, out=out)
            for stream, _ in self._lanes:
                stream.synchronize()

    def _run(self) -> None:
        # A thread's first GPU work includes one-off set-up (CUDA context, cuBLAS handle): do it now.
        torch.cuda.synchronize(self._a.device)
        (self._a[0, :8] + 1).sum()
        self._batch()
        self._ready.set()
        while not self._stop:
            if not self._on.wait(timeout=0.2):
                continue
            if time.perf_counter() - self._since > self.LIMIT_SECONDS:
                self._on.clear()
                continue
            self._batch()

    def on(self) -> None:
        self._since = time.perf_counter()
        self._on.set()

    def off(self) -> None:
        """Returns once the load's work has left the GPU."""
        self._on.clear()
        with self._busy:
            pass

    def close(self) -> None:
        self._stop = True
        self.off()
        self._thread.join()


class StrategyWatch:
    """Follows in the builder's log which of its ways of compiling the network it keeps, and can
    make it keep a given one.

    The builder calls them backend strategies. They differ in how much of the graph goes to
    TensorRT's graph compiler instead of its library of layer kernels: strategy 4 the least,
    3 everything the compiler supports, 2 in between. Optimisation level 3 builds strategy 2
    only, level 4 builds 3 and 2, level 5 all three. Each candidate is run 16 times as soon as it
    is built, and the one with the lowest of these "estimated inference times" is kept
    (`estimates`, in ms).

    The builder has no setting for the strategy. With `keep`, the GPU is given other work
    (`_Load`) exactly while the builder takes that estimate for every other candidate, so those
    come out many times slower and lose. The load is switched on when the log reports the
    execution context the estimate is taken with, which is after the candidate's layers have
    been timed, and off when the log reports the decision, which is before the next candidate is
    started: no layer timing sees it.
    """
    _BUILDING = re.compile(r"Building graph using backend strategy (\d+)")
    _DECIDED = re.compile(r"(Use|Chose this engine with|Skip) backend strategy (\d+).*?estimated inference time \(([\d.e+-]+)\)")
    _MEASURING = "IExecutionContext creation"  # logged right before a candidate's estimate is taken

    def __init__(self, keep: Optional[int] = None):
        self.keep = keep
        self.kept = None
        self.estimates: Dict[int, float] = {}
        self._building = None
        self._load = _Load() if keep is not None else None

    def __call__(self, message: str) -> None:
        if self._load is not None and self._building != self.keep and self._MEASURING in message:
            self._load.on()
            return
        if "backend strategy" not in message:
            return
        if self._load is not None:
            self._load.off()
        match = self._BUILDING.search(message)
        if match:
            self._building = int(match.group(1))
            return
        match = self._DECIDED.search(message)
        if match:
            self.estimates[int(match.group(2))] = float(match.group(3))
            if match.group(1) != "Skip":
                self.kept = int(match.group(2))

    def close(self) -> None:
        if self._load is not None:
            self._load.close()
            self._load = None

    @property
    def strategy(self):
        return self.kept if self.kept is not None else self._building


def _names(part: str, layer_name: str) -> bool:
    """Whether a name of the precision settings refers to this layer: a part of its name, or
    with a leading "=" the whole of it."""
    return layer_name == part[1:] if part.startswith("=") else part in layer_name


def set_precision(trt, network, precision: Precision) -> int:
    """Applies the layer precisions of `specs.network_precision`. Returns the number of pinned layers.

    Plugin layers choose their own tensor types and are left alone, as are layers that do not
    produce floating point. A name that matches no layer is an error: the settings refer to node
    names of the exported graph, and a silent mismatch would change what the engine computes.
    """
    floats = (trt.DataType.FLOAT, trt.DataType.HALF)
    skip = (trt.LayerType.CONSTANT, trt.LayerType.SHAPE, trt.LayerType.CAST, trt.LayerType.IDENTITY,
            trt.LayerType.PLUGIN_V2, trt.LayerType.PLUGIN_V3)
    names = tuple(precision.half) + tuple(precision.half_outputs) + tuple(precision.fp32)
    pinned, found = 0, set()
    for i in range(network.num_layers):
        layer = network.get_layer(i)
        if layer.type in skip:
            continue
        outputs = [layer.get_output(j) for j in range(layer.num_outputs)]
        if not outputs or any(o.dtype not in floats for o in outputs):
            continue
        half = [name for name in precision.half if _names(name, layer.name)]
        half_out = [name for name in precision.half_outputs if _names(name, layer.name)]
        full = [name for name in precision.fp32 if _names(name, layer.name)]
        if not (half or half_out or full):
            continue
        found.update(half or half_out or full)
        layer.precision = trt.DataType.HALF if half else trt.DataType.FLOAT
        for j in range(layer.num_outputs):
            layer.set_output_type(j, trt.DataType.HALF if half or half_out else trt.DataType.FLOAT)
        pinned += 1
    missing = [name for name in names if name not in found]
    if missing:
        raise RuntimeError(f"no layer of the network is called {missing}: the precision settings in specs.py "
                           "no longer match the exported graph")
    return pinned


class StateInHalf(RuntimeError):
    """An engine takes state through FP16 that does not survive it (`specs.FP32_STATE`)."""


def converted_to_half(trt, logger, serialized, names: Iterable[str]) -> List[str]:
    """Which of the engine's inputs and outputs `names` TensorRT passes through FP16 although
    they are FP32 at the boundary: an input that is only ever read through a conversion to FP16,
    an output that is written by a conversion from FP16.

    The precision constraints of `set_precision` bind layers, and the builder converts between
    them as it sees fit; a cast or a reshape carries no constraint. One version of `memorize`
    had FP16 convolutions next to the FP32 sums of the object summaries, and TensorRT took the
    running sums into the fused remainder of the network as FP16: correct to four digits until
    the first of them passed 65504, 60 frames into a 3840x2160 clip.
    """
    names = set(names)
    engine = trt.Runtime(logger).deserialize_cuda_engine(serialized)
    info = json.loads(engine.create_engine_inspector().get_engine_information(trt.LayerInformationFormat.JSON))

    def half(tensors) -> bool:
        return any(("Half" in str(t.get("Format/Datatype")) or "FP16" in str(t.get("Format/Datatype"))) for t in tensors)

    readers, lost = {}, set()
    for layer in info.get("Layers", []):
        if not isinstance(layer, dict):
            continue  # an engine without detailed layer information
        converts = layer.get("LayerType") == "Reformat"
        for tensor in layer.get("Inputs", []):
            if tensor.get("Name") in names:
                readers.setdefault(tensor["Name"], []).append(converts and half(layer.get("Outputs", [])))
        for tensor in layer.get("Outputs", []):
            if tensor.get("Name") in names and converts and half(layer.get("Inputs", [])):
                lost.add(tensor["Name"])
    lost.update(name for name, through_half in readers.items() if all(through_half))
    return sorted(lost)


def build_engine(onnx_path: Path, engine_path: Path, geo: Geometry, *, precision: Precision, opt_level: int = 5,
                 workspace_gb: float = 8.0, timing_cache: Path = None, avg_timing: int = 16, tiling: int = 3,
                 tf32: bool = False, max_aux_streams: int = None, verbose: bool = False,
                 strategy: Optional[int] = None, calibration: Optional[Path] = None) -> Dict:
    """Builds one engine. `strategy`: the backend strategy the builder is made to keep (see
    `StrategyWatch`); None leaves the choice to the builder. The result says which one it kept.
    `calibration`: the calibrated ranges (`calibrate.cache_path`), for a precision with `int8`."""
    trt = import_tensorrt()
    if geo.plugin:
        plugin.load(trt)
    logger = get_logger(verbose)
    builder = trt.Builder(logger)
    network = builder.create_network(0)  # explicit batch, weakly typed
    parser = trt.OnnxParser(network, logger)
    if not parser.parse_from_file(str(onnx_path)):
        errors = "\n".join(str(parser.get_error(i)) for i in range(parser.num_errors))
        raise RuntimeError(f"TensorRT could not parse {onnx_path}:\n{errors}")

    config = builder.create_builder_config()
    config.builder_optimization_level = opt_level
    config.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, int(workspace_gb * (1 << 30)))
    config.avg_timing_iterations = avg_timing
    config.tiling_optimization_level = {0: trt.TilingOptimizationLevel.NONE, 1: trt.TilingOptimizationLevel.FAST,
                                        2: trt.TilingOptimizationLevel.MODERATE, 3: trt.TilingOptimizationLevel.FULL}[tiling]
    config.profiling_verbosity = trt.ProfilingVerbosity.DETAILED  # layer names in profiles; no runtime cost
    if max_aux_streams is not None:
        config.max_aux_streams = max_aux_streams
    if not tf32:
        # FP32 layers are FP32 on purpose (matching, recurrent state, alpha); TF32 would round
        # their products to 10 bits.
        config.clear_flag(trt.BuilderFlag.TF32)
    pinned = 0
    if precision.fp16:
        config.set_flag(trt.BuilderFlag.FP16)
        config.set_flag(trt.BuilderFlag.OBEY_PRECISION_CONSTRAINTS)
        pinned = set_precision(trt, network, precision)
    ranges = None
    if precision.int8:
        # The builder may now choose INT8 for every layer that is not pinned, and takes one
        # wherever that is faster. The ranges were calibrated before; this object only hands
        # them over, and has to live until the build is done.
        if calibration is None or not Path(calibration).is_file():
            raise RuntimeError(f"No calibrated ranges for {onnx_path.stem} ({calibration}). Run: "
                               f"python -m matanyone_e_trt.calibrate --model {onnx_path.parent.parent}")
        config.set_flag(trt.BuilderFlag.INT8)
        config.int8_calibrator = ranges = ranges_reader(trt, Path(calibration))

    # Boundary tensors keep the precision the runtime stores them in, so no conversions at run time.
    for tensor in [network.get_input(i) for i in range(network.num_inputs)] + \
                  [network.get_output(i) for i in range(network.num_outputs)]:
        if read_as_bytes(tensor.name, geo):
            continue  # stays the int32 words of the graph
        tensor.dtype = _trt_dtype(trt, engine_dtype(tensor.name, geo))
        if packed_exchange(tensor.name, geo):
            tensor.allowed_formats = 1 << int(trt.TensorFormat.HWC8)

    cache = None
    if timing_cache is not None:
        data = Path(timing_cache).read_bytes() if Path(timing_cache).is_file() else b""
        cache = config.create_timing_cache(data)
        config.set_timing_cache(cache, ignore_mismatch=False)

    logger.listener = watch = StrategyWatch(strategy)
    t0 = time.time()
    try:
        serialized = builder.build_serialized_network(network, config)
    finally:
        logger.listener = None
        watch.close()
    del ranges
    if serialized is None:
        raise RuntimeError(f"TensorRT failed to build {onnx_path.name} (see the log above)")
    seconds = time.time() - t0
    # A network that only reads a state may take it into FP16 layers (without the plugin the decoder
    # reads the sensory memory with a convolution); what counts is the network that writes it back.
    outputs = {network.get_output(i).name for i in range(network.num_outputs)}
    state = [name for name in FP32_STATE if name in outputs or f"{name}_out" in outputs]
    lost = converted_to_half(trt, logger, serialized, state) if state and precision.fp16 else []
    if lost:
        raise StateInHalf(f"TensorRT passes {', '.join(lost)} of {onnx_path.name} through FP16, which that state "
                          "does not survive (see specs.FP32_STATE); the precision settings of this network in "
                          "specs.py have to keep it from doing so")
    engine_path.parent.mkdir(parents=True, exist_ok=True)
    engine_path.write_bytes(bytes(serialized))
    if cache is not None:
        Path(timing_cache).parent.mkdir(parents=True, exist_ok=True)
        Path(timing_cache).write_bytes(bytes(config.get_timing_cache().serialize()))
    result = {"engine": engine_path.name, "fp16": precision.fp16, "pinned_layers": pinned,
              "build_seconds": round(seconds, 1), "size_mb": round(engine_path.stat().st_size / 2**20, 1),
              "strategy": watch.strategy, "estimates": {str(k): v for k, v in sorted(watch.estimates.items())}}
    if precision.int8:
        result["int8_layers"] = int8_layers(trt, logger, serialized)
    return result


def int8_layers(trt, logger, serialized) -> int:
    """How many of the engine's layers hand their result on as INT8."""
    engine = trt.Runtime(logger).deserialize_cuda_engine(serialized)
    info = json.loads(engine.create_engine_inspector().get_engine_information(trt.LayerInformationFormat.JSON))
    return sum(1 for layer in info.get("Layers", [])
               if isinstance(layer, dict) and layer.get("Outputs")
               and all("Int8" in str(tensor.get("Format/Datatype")) for tensor in layer["Outputs"]))


def timing_cache_path() -> Path:
    """TensorRT's timing cache: what the builder measured in earlier builds on this machine, so
    that a later build only times the layers that are new to it.

    The builder chooses between implementations by these timings, so a stale entry costs speed
    for good: one `read` engine built from a cache that had seen many earlier versions of the
    graph and of the plugin ran at 1.95 ms, and at 1.82 ms when everything was timed afresh. The
    file is therefore kept per build of the plugin library (an entry stands for a layer, and the
    plugin's layers change with the library), and `fresh_timings` starts it over.
    """
    tag = "no-plugin"
    if plugin.available():
        tag = hashlib.sha256(plugin.library_path().read_bytes()).hexdigest()[:12]
    return upstream.REPO_ROOT / "work" / f"timing-{tag}.cache"


def _round_cache(cache: Optional[Path], round_number: int) -> Optional[Path]:
    if cache is None or round_number == 1:
        return cache
    cache = Path(cache)
    return cache.with_name(f"{cache.stem}.round{round_number}{cache.suffix}")


def build_all(model: Path, engine_dir: Path = None, only: Iterable[str] = None, fresh_timings: bool = False,
              strategies: str = "all", rounds: int = 1, improve: bool = False, int8=False, **options) -> Dict:
    """Builds <model>/onnx/*.onnx into <model>/engines/*.engine (or `engine_dir`). Returns the build record.

    Every engine is built once per backend strategy of the optimisation level (three at level
    5, see `StrategyWatch`), each result is timed on its own the way the pipeline runs it, and
    the fastest is kept. Left to itself the builder decides by a few runs of each candidate right
    after building it, start-up costs included, and so keeps a slower one often enough to
    matter: at 1920x1088 on an RTX 3080 the frame encoder takes 5.4 ms with strategies 2 and 4
    and 6.3 ms with strategy 3, which the builder kept in one build out of three, while the
    decoder is fastest with strategy 3, which it kept only once. Builds after an engine's first
    reuse the timing cache and take a fraction of its time. `strategies="auto"` builds once and
    keeps the builder's own choice.

    `rounds` repeats all of that with layer timings measured anew (a timing cache per round).
    Layer timings are noisy too when other programs use the GPU during the build, and decide
    which implementation each layer gets; more rounds give more candidates to pick from.
    `improve` does the same across runs: an engine that is already there competes with the new
    candidates and stays if none of them is faster.

    `int8` (a level of `specs.INT8_LEVELS`, or True for the safe one) builds
    <network>.int8.engine for the networks of that level instead, from the ranges that
    `calibrate` wrote: once a round, because with INT8 allowed the builder has one strategy
    only. One that is not at least 1% faster than the FP16 engine on this GPU is not kept.
    """
    trt = import_tensorrt()
    model = Path(model)
    geo = load_geometry(model)
    engine_dir = Path(engine_dir) if engine_dir else model / "engines"
    cache = options.pop("timing_cache", timing_cache_path())
    default_tiling = options.pop("tiling", None)
    rounds = max(int(rounds), 1)
    if fresh_timings:
        for round_number in range(1, rounds + 1):
            if cache is not None:
                _round_cache(cache, round_number).unlink(missing_ok=True)
    targets = STRATEGIES.get(options.get("opt_level", 5), ()) if strategies == "all" else ()
    record = {"tensorrt": trt.__version__, "gpu": torch.cuda.get_device_name(0),
              "options": {k: str(v) for k, v in dict(options, timing_cache=cache, strategies=strategies,
                                                     rounds=rounds).items()},
              "engines": {}}
    networks = model_networks(model)  # what the folder was exported with (`specs.networks_for`)
    if only and set(only) - set(networks):
        raise ValueError(f"{', '.join(sorted(set(only) - set(networks)))}: not among the networks of {model} "
                         f"({', '.join(networks)})")
    jobs = [(name, False) for name in networks if not only or name in only]
    level = int8_level(int8)
    if level:  # the INT8 engines instead
        if not geo.plugin:
            raise RuntimeError("The INT8 engines need the plugin; build it (python -m matanyone_e_trt.plugin) and "
                               "convert again.")
        jobs = [(name, True) for name, _ in jobs if name in INT8_LEVELS[level]]
        if not jobs:
            raise ValueError(f"None of the networks that are INT8 at the level '{level}' ({', '.join(INT8_LEVELS[level])}) "
                             "is among those to build.")
    earlier = read_meta(model).get("builds", {}).get(engine_dir.name, {})
    for name, quantized in jobs:
        precision = network_precision(name, geo, int8=quantized)
        how = "FP32" if not precision.fp16 else "FP32 with FP16 parts" if "" in precision.fp32 else "mixed FP16/FP32"
        # TensorRT 10.16 full spatial L2-tiling (`l2tc`) on plugin decoders can collapse features
        # between g16 and g8 to empty alpha on Blackwell (sm_120) — even at 1080p on 32 MB L2 GPUs
        # (RTX 5060 Ti) and at 1440p/4K on 96 MB L2 GPUs (RTX 5090). Default to tiling=0 for all
        # plugin decoders (also builds 3x faster and runs at equal/better latency).
        net_tiling = (0 if (geo.plugin and name in ("decode", "decode_still")) else 3) \
            if default_tiling is None else default_tiling
        tiling_note = " [tiling=0]" if default_tiling is None and net_tiling == 0 else ""
        print(f"Building {name} ({'INT8 where that is faster, the rest ' if quantized else ''}{how}{tiling_note}) ...", flush=True)
        section = "int8" if quantized else "engines"
        final = engine_dir / engine_file(name, quantized)
        for left in engine_dir.glob(f"{final.stem}.candidate*.engine"):  # of a build that did not finish
            left.unlink()
        candidates = []
        previous = earlier.get(section, {}).get(name)
        if improve and final.is_file() and previous:
            try:  # it has to be an engine of this graph and this plugin library
                time_engines([final], geo, passes=1, iters=5, warmup=2)
                kept = {k: previous.get(k) for k in ("fp16", "pinned_layers", "size_mb", "strategy", "estimates")}
                if quantized:
                    kept["int8_layers"] = previous.get("int8_layers")
                kept.update(build_seconds=0.0, round=0)
                candidates.append((final, kept))
            except Exception as error:
                print(f"  the engine already there cannot be reused ({str(error).splitlines()[0][:100]})", flush=True)
        try:
            # With INT8 allowed the builder (10.16) compiles a network one way only, strategy 2, at
            # every level: the first build shows it, and then there is one build a round.
            single = False
            # A strategy can also be of no use: the builder's third compiles the sensory update of the
            # mask encoder in plain ONNX as one block, in FP16 whatever its layers are told, and
            # `build_engine` refuses an engine that takes that state through FP16. The other
            # strategies are then what there is to choose from; if the refused one was the builder's
            # own choice (`strategies="auto"`), each of the level's is tried instead.
            ways, refused, round_number = targets, None, 1
            while round_number <= rounds:
                again = False
                for target in (None,) if single else ways or (None,):
                    path = engine_dir / f"{final.stem}.candidate{len(candidates) + 1}.engine"
                    try:
                        result = build_engine(model / "onnx" / f"{name}.onnx", path, geo, precision=precision,
                                              timing_cache=_round_cache(cache, round_number), strategy=target,
                                              calibration=cache_path(model, name) if quantized else None,
                                              tiling=net_tiling, **options)
                    except StateInHalf as error:
                        get_logger().summary()
                        level_ways = STRATEGIES.get(options.get("opt_level", 5), ())
                        if target is None and (refused is not None or not level_ways):
                            raise  # the only way there is to build it
                        refused = error
                        print(f"  {f'round {round_number}, ' if rounds > 1 else ''}"
                              + (f"strategy {target}" if target is not None else "the builder's own choice of strategy")
                              + ": not used, it takes the network's FP32 state through FP16", flush=True)
                        if target is None:
                            ways, single, again = level_ways, False, True
                            break
                        continue
                    result["round"] = round_number
                    candidates.append((path, result))
                    skipped = get_logger().summary()
                    missed = target is not None and result["strategy"] != target
                    single = single or (missed and not result["estimates"])  # nothing was compared: there was no choice
                    print(f"  {f'round {round_number}, ' if rounds > 1 else ''}strategy {result['strategy']}: "
                          f"built in {result['build_seconds']:.0f} s ({result['size_mb']} MB"
                          + (f"; {result['int8_layers']} layers INT8" if quantized else "")
                          + ("; the only strategy the builder has for it" if single
                             else f"; asked for strategy {target}" if missed else "")
                          + (f"; {skipped}" if skipped else "") + ")", flush=True)
                    if single:
                        break
                if not again:
                    round_number += 1
            if not candidates:
                raise refused
            for (_, result), ms in zip(candidates, time_engines([path for path, _ in candidates], geo)):
                result["ms"] = round(ms, 4)
            best_path, best = min(candidates, key=lambda candidate: candidate[1]["ms"])
            if len(candidates) > 1:
                where = (" (the engine that was there)" if best["round"] == 0
                         else f" of round {best['round']}" if rounds > 1 else "")
                print("  timed: " + ", ".join(f"{r['ms']:.2f} ms" for _, r in candidates)
                      + f" -> kept strategy {best['strategy']}{where}", flush=True)
                best = dict(best, candidates=[{k: r[k] for k in ("round", "strategy", "ms", "estimates", "build_seconds")}
                                              for _, r in candidates])
            else:
                print(f"  timed: {best['ms']:.2f} ms", flush=True)
            if best_path != final:
                best_path.replace(final)
            for path, _ in candidates:
                if path != final:
                    path.unlink(missing_ok=True)
        except BaseException:  # a build that failed or was stopped leaves no candidates behind
            for path, _ in candidates:
                if path != final:
                    path.unlink(missing_ok=True)
            raise
        best["engine"] = final.name
        if quantized:
            # INT8 is worth its loss of accuracy only where it is faster, which depends on the GPU.
            plain = engine_dir / engine_file(name)
            if plain.is_file():
                fp16_ms, int8_ms = time_engines([plain, final], geo)
                best.update(ms=round(int8_ms, 4), fp16_ms=round(fp16_ms, 4))
                print(f"  {int8_ms:.2f} ms, against {fp16_ms:.2f} ms for the FP16 engine", flush=True)
                # Kept if it is faster by more than a measurement's noise, and INT8 at all: at small
                # frame sizes the builder may find no layer that is faster in INT8.
                why = ("the builder took no layer to INT8" if not best.get("int8_layers")
                       else "" if int8_ms <= (1 - INT8_MIN_GAIN) * fp16_ms
                       else f"not {100 * INT8_MIN_GAIN:.0f}% faster on this GPU")
                if why:
                    print(f"  {why}: {final.name} is not kept", flush=True)
                    final.unlink()
                    best["kept"] = False
        record.setdefault(section, {})[name] = best
    builds = read_meta(model).get("builds", {})
    # A partial build (`only`) leaves the folder's other engines as they are, so their records stay, each
    # with the options it was built with where those are not this build's.
    for section in ("engines", "int8"):
        for name, entry in earlier.get(section, {}).items():
            # (an INT8 engine that was not faster than the FP16 one has no file; that it was tried stays on record)
            if name not in record.get(section, {}) and ((engine_dir / engine_file(name, section == "int8")).is_file()
                                                        or entry.get("kept") is False):
                if "options" not in entry and earlier.get("options") != record["options"]:
                    entry = dict(entry, options=earlier.get("options"))
                record.setdefault(section, {})[name] = entry
        if section in record:
            record[section] = {name: record[section][name] for name in ALL_NETWORKS if name in record[section]}
    builds[engine_dir.name] = record
    update_meta(model, builds=builds)
    return record


def add_build_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--opt-level", type=int, default=5, help="builder optimisation level 0-5 (default 5)")
    parser.add_argument("--workspace-gb", type=float, default=8.0, help="builder workspace limit (default 8)")
    parser.add_argument("--avg-timing", type=int, default=16, help="timing iterations averaged per tactic")
    parser.add_argument("--tiling", type=int, default=None, choices=[0, 1, 2, 3],
                        help="tiling optimisation level (default: auto = 0 for plugin decoders, 3 otherwise)")
    parser.add_argument("--tf32", action="store_true", help="allow TF32 in FP32 layers (off by default)")
    parser.add_argument("--strategies", default="all", choices=("all", "auto"),
                        help="all (default): build every engine with each of TensorRT's ways of compiling a network "
                             "and keep the fastest measured; auto: build once and keep TensorRT's own choice (faster "
                             "to build, engines up to about 15%% slower)")
    parser.add_argument("--rounds", type=int, default=1,
                        help="repeat the builds this many times with layer timings measured anew and keep the "
                             "fastest engines of all rounds (default 1; more helps when other programs use the GPU)")
    parser.add_argument("--improve", action="store_true",
                        help="let the engines that are already there compete with the new ones: build again "
                             "(for instance with --fresh-timings on a quieter GPU) and keep whichever is faster")
    parser.add_argument("--int8", nargs="?", const="safe", default=None, choices=tuple(INT8_LEVELS),
                        help="INT8 engines next to the FP16 ones (convert builds them as well, build builds them "
                             "instead). --int8, or --int8 safe: parts of the mask encoder and the decoder, about "
                             "3%% faster with no visible change to the mattes. --int8 encoder: the third stage of the "
                             "frame encoder too, about 8%% faster in all; at 3840x2160 a small part of a matte came "
                             "out wrong in a few frames of the test clip. The tools use the INT8 engines a model has; "
                             "--fp16 and --fp16-encoder there go back to FP16")
    parser.add_argument("--fresh-timings", action="store_true",
                        help="time every layer again instead of reusing the timing cache of earlier builds "
                             "(slower; use it if those ran while something else was using the GPU)")
    parser.add_argument("--verbose", action="store_true")


def build_options(args) -> Dict:
    return dict(opt_level=args.opt_level, workspace_gb=args.workspace_gb, avg_timing=args.avg_timing,
                tiling=args.tiling, tf32=args.tf32, verbose=args.verbose, fresh_timings=args.fresh_timings,
                strategies=args.strategies, rounds=args.rounds, improve=args.improve, int8=args.int8)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", required=True, help="model folder written by the export step")
    parser.add_argument("--engines", default=None, help="output folder (default <model>/engines)")
    parser.add_argument("--only", nargs="*", default=None, help="build only these networks")
    add_build_arguments(parser)
    args = parser.parse_args()
    print(load_geometry(args.model).describe())
    build_all(args.model, engine_dir=args.engines, only=args.only, **build_options(args))


if __name__ == "__main__":
    main()
