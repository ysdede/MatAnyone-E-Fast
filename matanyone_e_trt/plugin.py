"""The TensorRT plugin library: building and loading it, the ops it adds to the exported graphs
and PyTorch references of what they compute. See plugin/src for the CUDA implementations.

`MaeCoarseAffinity` is the low-resolution pass of upstream's sparse memory propagation
(`MemoryManager._sparse_memory_propagation`, step 1): how well every cell of the coarsest query
grid matches every memory location, computed on the GPU's tensor cores. It returns the affinity
as weights and one factor per query cell (see `coarse_affinity_reference`).

`MaeSparseRefine` is one coarse-to-fine step of it (steps 2-4): pick the uncertain coarse cells,
prune the memory, match the children of those cells against the kept memory and write the result
into the upsampled coarse readout. It also returns how many coarse cells it picked.

`MaeUncertainty` is the head that says where a level's readout cannot be trusted (upstream's
`UncertPred` and its sigmoid), for one level: three kernels on tensor cores in place of a dozen
layers (see `uncertainty_reference`).

`MaeBlend` is the last step of that readout, base + delta * weight, computed in FP32 on data
that the engine stores in FP16.

`MaeFrameEntry` turns the frame's bytes into what the encoder's first convolution reads: the
normalised frame as 2x2 blocks, in that convolution's own layout.

`MaeSkipUp` is the input of a decoder block, relu(skip + upsampled features), where the skip is a
feature map or a 1x1 convolution of the frame.

`MaeAlphaHead` is the decoder's alpha head (ReLU, 3x3 convolution, clamp) computed in FP32
straight from the FP16 feature map, together with the pooled features of the sensory update,
the last block's shortcut and the mask encoder's input.

The layers that read the frame take its bytes (see `as_words`).

The library also holds two kernels that are not TensorRT layers (`image_kernels`): decoded Y'CbCr
video frames to the RGB planes the engines read, and a frame with its matte to encoder-ready
images (see `video_io` and `run.Composer`).

    python -m matanyone_e_trt.plugin              # build the library (needs a C++ compiler and the CUDA toolkit)
    python -m matanyone_e_trt.plugin --download   # or fetch the one of the release (Windows), checked by its SHA-256
"""
import ctypes
import hashlib
import math
import os
import platform
import re
import shutil
import subprocess
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import NamedTuple, Optional

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from matanyone_e_trt import ops
from matanyone_e_trt.upstream import REPO_ROOT

OP_NAME = "MaeSparseRefine"
COARSE_OP_NAME = "MaeCoarseAffinity"
UNCERTAINTY_OP_NAME = "MaeUncertainty"
ALPHA_OP_NAME = "MaeAlphaHead"
SKIP_UP_OP_NAME = "MaeSkipUp"
BLEND_OP_NAME = "MaeBlend"
FRAME_ENTRY_OP_NAME = "MaeFrameEntry"
GATES_OP_NAME = "MaeGates"
CHANNEL_GATE_OP_NAME = "MaeChannelGate"
TOKEN_MAP_OP_NAME = "MaeTokenMap"
TOKEN_LOGITS_OP_NAME = "MaeTokenLogits"
MEMORY_ROWS_OP_NAME = "MaeMemoryRows"
SUMMARY_POOL_OP_NAME = "MaeSummaryPool"
TOKEN_LOGITS_MAX_CHANNELS = 256
OP_DOMAIN = "mae"
PLUGIN_DIR = REPO_ROOT / "plugin"
_LIBRARY_NAME = "mae_trt_plugin.dll" if os.name == "nt" else "mae_trt_plugin.so"


# ---- library ---------------------------------------------------------------------------------
def library_path() -> Path:
    """Where the plugin library is (or would be). `MAE_TRT_PLUGIN` overrides the default location."""
    override = os.environ.get("MAE_TRT_PLUGIN")
    return Path(override) if override else PLUGIN_DIR / "build" / _LIBRARY_NAME


def available() -> bool:
    return library_path().is_file()


_loaded = None


def load(trt) -> None:
    """Registers the plugin with TensorRT (needed before parsing the ONNX file or loading an engine)."""
    global _loaded
    path = library_path()
    if _loaded == path:
        return
    if not path.is_file():
        raise FileNotFoundError(f"Plugin library not found at {path}. Build it with `python -m matanyone_e_trt.plugin` "
                                "(on Windows `--download` fetches the release's) or convert with `--plugin off`.")
    if trt.get_plugin_registry().load_library(str(path)) is None:
        raise RuntimeError(f"TensorRT could not load the plugin library {path}")
    _loaded = path


_HEADER_DIR = PLUGIN_DIR / "third_party" / "tensorrt" / "include"
_HEADER_URL = "https://raw.githubusercontent.com/NVIDIA/TensorRT/release/{release}/include/{name}"


def _tensorrt_include_dir() -> Optional[Path]:
    candidates = []
    if os.environ.get("TENSORRT_INCLUDE_DIR"):
        candidates.append(Path(os.environ["TENSORRT_INCLUDE_DIR"]))
    if os.environ.get("TENSORRT_DIR"):
        candidates.append(Path(os.environ["TENSORRT_DIR"]) / "include")
    candidates += [_HEADER_DIR, Path("/usr/include/x86_64-linux-gnu"), Path("/usr/include")]
    return next((c for c in candidates if (c / "NvInferRuntime.h").is_file()), None)


def fetch_tensorrt_headers() -> Path:
    """Downloads the TensorRT headers the plugin includes from NVIDIA's open-source repository
    (Apache-2.0), for the installed TensorRT release. The pip wheels do not ship them."""
    import urllib.request

    from matanyone_e_trt.trt_utils import import_tensorrt
    release = ".".join(import_tensorrt().__version__.split(".")[:2])  # e.g. 10.16
    print(f"Downloading the TensorRT {release} headers from github.com/NVIDIA/TensorRT to {_HEADER_DIR}", flush=True)
    _HEADER_DIR.mkdir(parents=True, exist_ok=True)
    pending, done = ["NvInferRuntime.h"], set()
    while pending:
        name = pending.pop()
        if name in done:
            continue
        done.add(name)
        with urllib.request.urlopen(_HEADER_URL.format(release=release, name=name), timeout=60) as response:
            text = response.read().decode("utf-8")
        (_HEADER_DIR / name).write_text(text, encoding="utf-8")
        pending += re.findall(r'^\s*#\s*include\s+"(Nv\w+\.h)"', text, flags=re.MULTILINE)
    return _HEADER_DIR


def _windows_build_env() -> dict:
    """Environment of a Visual Studio x64 developer prompt (the compiler is not on PATH by default)."""
    if shutil.which("cl"):
        return dict(os.environ)
    roots = [Path(os.environ.get(v, "")) / "Microsoft Visual Studio" for v in ("ProgramFiles(x86)", "ProgramFiles")]
    scripts = [p for root in roots if root.is_dir() for p in root.glob("*/*/VC/Auxiliary/Build/vcvars64.bat")]
    if not scripts:
        raise RuntimeError("No Visual Studio C++ compiler found. Install 'Build Tools for Visual Studio' with the "
                           "'Desktop development with C++' workload.")
    script = sorted(scripts)[-1]
    out = subprocess.run(f'"{script}" >nul && set', shell=True, capture_output=True, text=True, check=True).stdout
    env = dict(line.split("=", 1) for line in out.splitlines() if "=" in line)
    # CMake and Ninja ship with Visual Studio but are not on PATH either.
    extras = script.parents[3] / "Common7" / "IDE" / "CommonExtensions" / "Microsoft" / "CMake"
    for sub in ("CMake/bin", "Ninja"):
        if (extras / sub).is_dir():
            env["PATH"] = f"{extras / sub};{env['PATH']}"
    return env


def build_library(clean: bool = False, download_headers: bool = True) -> Path:
    """Compiles the plugin library with CMake. Returns its path.

    TensorRT's headers are taken from TENSORRT_INCLUDE_DIR, TENSORRT_DIR/include or the system;
    if they are nowhere to be found they are downloaded (see `fetch_tensorrt_headers`).
    """
    include_dir = _tensorrt_include_dir()
    if include_dir is None and download_headers:
        include_dir = fetch_tensorrt_headers()
    if include_dir is None:
        raise RuntimeError("TensorRT headers (NvInferRuntime.h) not found. Set TENSORRT_INCLUDE_DIR, or TENSORRT_DIR "
                           "to an unpacked TensorRT SDK.")
    env = _windows_build_env() if os.name == "nt" else dict(os.environ)
    cmake = shutil.which("cmake", path=env.get("PATH"))
    if cmake is None:
        raise RuntimeError("CMake not found on PATH.")
    build_dir = PLUGIN_DIR / "build"
    if clean and build_dir.is_dir():
        shutil.rmtree(build_dir)
    configure = [cmake, "-S", str(PLUGIN_DIR), "-B", str(build_dir), "-DCMAKE_BUILD_TYPE=Release",
                 f"-DTENSORRT_INCLUDE_DIR={include_dir}"]
    if shutil.which("ninja", path=env.get("PATH")):
        configure += ["-G", "Ninja"]
    subprocess.run(configure, check=True, env=env)
    subprocess.run([cmake, "--build", str(build_dir), "--config", "Release"], check=True, env=env)
    path = PLUGIN_DIR / "build" / _LIBRARY_NAME
    if not path.is_file():
        raise RuntimeError(f"The build finished but {path} is missing")
    return path


# ---- the library of a release ------------------------------------------------------------------
# For those without a compiler: the library as it was built for a release, one file per platform
# it was built and tested on, with that file's SHA-256. A download is kept only if it is that file.
PREBUILT_RELEASE = "v1.0.0"
PREBUILT_URL = "https://github.com/jonadshead/MatAnyone-E-Fast/releases/download/{release}/{name}"
PREBUILT = {
    ("Windows", "AMD64"): {
        "name": "mae_trt_plugin-windows-x64.dll",
        "sha256": "15bead2c22baeb6d7881ca42eef027d79fa334524d16c9ba276d05b1f7ada5ed",
        "bytes": 19437568,
        "tensorrt": "10.16",  # the TensorRT release whose headers it was compiled with
    },
}


def prebuilt() -> Optional[dict]:
    """The release's library for this platform, or None if none was built for it."""
    machine = {"X86_64": "AMD64"}.get(platform.machine().upper(), platform.machine().upper())
    return PREBUILT.get((platform.system(), machine))


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def download_library(force: bool = False) -> Path:
    """Fetches the plugin library of this version's release to where `build_library` would put
    it. What arrives is kept only if it has the size and the SHA-256 recorded in `PREBUILT`.

    The environment variable `MAE_TRT_PLUGIN_URL` names another place to fetch it from (a mirror,
    or the `file:` address of a copy on disk); the check is the same.
    """
    import urllib.error
    import urllib.request

    from matanyone_e_trt.trt_utils import import_tensorrt
    entry = prebuilt()
    if entry is None:
        have = ", ".join(f"{system} {machine}" for system, machine in PREBUILT)
        raise RuntimeError(f"There is no prebuilt plugin library for {platform.system()} {platform.machine()} "
                           f"(only for {have}). Build it with `python -m matanyone_e_trt.plugin`.")
    installed = ".".join(import_tensorrt().__version__.split(".")[:2])
    if installed != entry["tensorrt"]:
        raise RuntimeError(f"The prebuilt library is for TensorRT {entry['tensorrt']} and TensorRT {installed} is "
                           "installed. Build the library with `python -m matanyone_e_trt.plugin`.")
    path = library_path()
    if path.is_file():
        if file_sha256(path) == entry["sha256"]:
            print(f"{path} is the library of release {PREBUILT_RELEASE} already.")
            return path
        if not force:
            raise FileExistsError(f"{path} exists and is another build (one of your own?). `--force` replaces it.")
    url = os.environ.get("MAE_TRT_PLUGIN_URL") or PREBUILT_URL.format(release=PREBUILT_RELEASE, name=entry["name"])
    print(f"Downloading {url} -> {path} ({entry['bytes'] / 1e6:.1f} MB)", flush=True)
    path.parent.mkdir(parents=True, exist_ok=True)
    part = path.with_name(path.name + ".part")
    digest, size = hashlib.sha256(), 0
    try:
        try:
            with urllib.request.urlopen(url, timeout=60) as response, open(part, "wb") as out:
                while size <= entry["bytes"]:  # a longer file is not the one: the rest is not taken
                    chunk = response.read(1 << 20)
                    if not chunk:
                        break
                    size += len(chunk)
                    digest.update(chunk)
                    out.write(chunk)
        except urllib.error.URLError as error:  # includes HTTPError: no such release, or no connection
            raise RuntimeError(f"The library could not be fetched from {url} ({error}). Build it with "
                               "`python -m matanyone_e_trt.plugin`, or convert with `--plugin off`.") from error
        if size != entry["bytes"] or digest.hexdigest() != entry["sha256"]:
            raise RuntimeError(f"What {url} sent is not the library of release {PREBUILT_RELEASE} ({size} bytes with "
                               f"SHA-256 {digest.hexdigest()}; expected {entry['bytes']} bytes with "
                               f"{entry['sha256']}). Nothing was kept.")
        os.replace(part, path)
    finally:
        part.unlink(missing_ok=True)
    return path


def check_library() -> None:
    """Raises unless the library that is there loads and holds the kernels this code expects."""
    path = library_path()
    if image_kernels() is None or kernel_api() is None:
        raise RuntimeError(f"{path} does not load, or was built from other sources than this code expects (its "
                           f"kernels have other version numbers). Build it with `python -m matanyone_e_trt.plugin`, "
                           f"or check out the tag {PREBUILT_RELEASE} that the release's library belongs to.")


# ---- image kernels (called directly, not through TensorRT) --------------------------------------
class ComposeArgs(ctypes.Structure):
    """`MaeComposeArgs` of plugin/src/compose.h."""
    _fields_ = [("image", ctypes.c_void_p), ("alpha", ctypes.c_void_p), ("alpha_stride", ctypes.c_int64),
                ("height", ctypes.c_int32), ("width", ctypes.c_int32), ("pha", ctypes.c_void_p),
                ("pha_chroma", ctypes.c_void_p), ("fgr", ctypes.c_void_p), ("fgr_chroma", ctypes.c_void_p),
                ("interleaved", ctypes.c_int32),
                ("background", ctypes.c_float * 3), ("matrix", ctypes.c_float * 9), ("offset", ctypes.c_float * 3),
                ("pha_scale", ctypes.c_float), ("pha_offset", ctypes.c_float)]


class YuvArgs(ctypes.Structure):
    """`MaeYuvArgs` of plugin/src/compose.h."""
    _fields_ = [("y", ctypes.c_void_p), ("y_stride", ctypes.c_int64), ("u", ctypes.c_void_p), ("v", ctypes.c_void_p),
                ("uv_stride", ctypes.c_int64), ("uv_step", ctypes.c_int64), ("height", ctypes.c_int32),
                ("width", ctypes.c_int32), ("rgb", ctypes.c_void_p), ("y_coeff", ctypes.c_int32),
                ("y_offset", ctypes.c_int32), ("vr_coeff", ctypes.c_int32), ("ug_coeff", ctypes.c_int32),
                ("vg_coeff", ctypes.c_int32), ("ub_coeff", ctypes.c_int32)]


class UnpackArgs(ctypes.Structure):
    """`MaeUnpackArgs` of plugin/src/compose.h."""
    _fields_ = [("pixels", ctypes.c_void_p), ("stride", ctypes.c_int64), ("height", ctypes.c_int32),
                ("width", ctypes.c_int32), ("bgr", ctypes.c_int32), ("rgb", ctypes.c_void_p),
                ("host", ctypes.c_void_p)]


class ShowArgs(ctypes.Structure):
    """`MaeShowArgs` of plugin/src/compose.h."""
    _fields_ = [("image", ctypes.c_void_p), ("alpha", ctypes.c_void_p), ("alpha_stride", ctypes.c_int64),
                ("height", ctypes.c_int32), ("width", ctypes.c_int32), ("out", ctypes.c_void_p),
                ("out_height", ctypes.c_int32), ("out_width", ctypes.c_int32), ("channels", ctypes.c_int32),
                ("bgr", ctypes.c_int32), ("composite", ctypes.c_int32), ("background", ctypes.c_float * 3)]


class KeepBusyArgs(ctypes.Structure):
    """`MaeKeepBusyArgs` of plugin/src/compose.h."""
    _fields_ = [("turn", ctypes.c_void_p), ("mine", ctypes.c_uint32), ("rounds", ctypes.c_int64),
                ("sink", ctypes.c_void_p)]


IMAGE_KERNELS_VERSION = 5
_image_kernels = False  # not looked up yet


def image_kernels():
    """The library's image kernels as a dict of `function(args, stream) -> CUDA error code`
    ('compose' takes `ComposeArgs`, 'yuv_to_rgb' `YuvArgs`, 'unpack' `UnpackArgs`, 'show'
    `ShowArgs`, 'keep_busy' `KeepBusyArgs`; 'keep_busy_turn' is `function(turn, value, stream)`),
    or None when the library has not been built or is an older build."""
    global _image_kernels
    if _image_kernels is False:
        _image_kernels = None
        path = library_path()
        if path.is_file():
            try:
                library = ctypes.CDLL(str(path))
                library.maeComposeVersion.restype = ctypes.c_int
                if library.maeComposeVersion() == IMAGE_KERNELS_VERSION:
                    kernels = {}
                    for name, symbol, args in (("compose", "maeCompose", ComposeArgs),
                                               ("yuv_to_rgb", "maeYuvToRgb", YuvArgs),
                                               ("unpack", "maeUnpack", UnpackArgs), ("show", "maeShow", ShowArgs),
                                               ("keep_busy", "maeKeepBusy", KeepBusyArgs)):
                        function = getattr(library, symbol)
                        function.argtypes = [ctypes.POINTER(args), ctypes.c_void_p]
                        function.restype = ctypes.c_int
                        kernels[name] = function
                    turn = library.maeKeepBusyTurn
                    turn.argtypes = [ctypes.c_void_p, ctypes.c_uint32, ctypes.c_void_p]
                    turn.restype = ctypes.c_int
                    kernels["keep_busy_turn"] = turn
                    _image_kernels = kernels
            except (OSError, AttributeError):
                pass
    return _image_kernels


def unpack(pixels: torch.Tensor, rgb: torch.Tensor, bgr: bool = False, native: bool = True,
           host: Optional[torch.Tensor] = None, stream: Optional[torch.cuda.Stream] = None) -> None:
    """Queues on `stream` (default: the current one): interleaved pixels (uint8 [H, W, 3] on the
    GPU, R, G, B or with `bgr` B, G, R) -> planar RGB in `rgb` (contiguous uint8 [3, H, W]).
    With `host` (the same frame in page-locked CPU memory) the frame is copied to `pixels`
    first. One call into the library when it has the kernel (and `native`), which is what a
    live frame's first moments are spent on; PyTorch operations otherwise."""
    height, width = pixels.shape[:2]
    kernels = image_kernels() if native else None
    fits = pixels.stride(1) == 3 and pixels.stride(2) == 1 and rgb.is_contiguous()
    if host is not None and (host.shape != pixels.shape or host.dtype != pixels.dtype):
        raise ValueError(f"the frame in CPU memory must be {pixels.dtype} {tuple(pixels.shape)}")
    if kernels is not None and fits and (host is None or (pixels.is_contiguous() and host.is_contiguous()
                                                          and host.is_pinned())):
        args = UnpackArgs(pixels=pixels.data_ptr(), stride=pixels.stride(0), height=height, width=width,
                          bgr=int(bgr), rgb=rgb.data_ptr(), host=None if host is None else host.data_ptr())
        error = kernels["unpack"](ctypes.byref(args), (stream or torch.cuda.current_stream()).cuda_stream)
        if error:
            raise RuntimeError(f"the unpacking kernel failed with CUDA error {error}")
        return
    with torch.cuda.stream(stream or torch.cuda.current_stream()):
        if host is not None:
            pixels.copy_(host, non_blocking=True)
        planes = pixels.permute(2, 0, 1)
        rgb.copy_(planes.flip(0) if bgr else planes)


def show(image: torch.Tensor, alpha: Optional[torch.Tensor], out: torch.Tensor, background=None,
         bgr: bool = False, native: bool = True) -> None:
    """Queues on the current stream: the frame (uint8 RGB [3, H, W]) and its matte (float
    [H, W], or None) as pixels in `out` (contiguous uint8 [h, w, C] on the GPU, at most the
    frame's size; every pixel is the average of the part of the frame it covers).

    C = 3: the colours, with `background` (RGB, 0..255) the subject over that colour; C = 4:
    the same and the matte as a fourth byte; C = 1: the matte alone. `bgr` writes the colours
    as B, G, R. One kernel when the library has it (and `native`), PyTorch operations otherwise:
    the same result to within one level of rounding when the frame's size is a multiple of the
    output's, and slightly different averaging areas when it is not.
    """
    height, width = image.shape[-2:]
    out_h, out_w, channels = out.shape
    kernels = image_kernels() if native else None
    fits = (image.is_contiguous() and out.is_contiguous()
            and (alpha is None or (alpha.dtype == torch.float32 and alpha.stride(1) == 1)))
    if kernels is not None and fits:
        args = ShowArgs(image=image.data_ptr(), alpha=None if alpha is None else alpha.data_ptr(),
                        alpha_stride=0 if alpha is None else alpha.stride(0), height=height, width=width,
                        out=out.data_ptr(), out_height=out_h, out_width=out_w, channels=channels, bgr=int(bgr),
                        composite=int(background is not None))
        if background is not None:
            args.background[:] = [float(v) for v in background]
        error = kernels["show"](ctypes.byref(args), torch.cuda.current_stream().cuda_stream)
        if error:
            raise RuntimeError(f"the display kernel failed with CUDA error {error}")
        return
    a = None if alpha is None else alpha.float().clamp(0, 1)
    colours = image.reshape(3, height, width).float()
    if a is not None and background is not None:
        colours = colours * a + torch.tensor(background, dtype=torch.float32, device=image.device).view(3, 1, 1) * (1 - a)
    planes = []
    if channels != 1:
        planes += list(colours.flip(0) if bgr else colours)
    if channels != 3:
        planes.append((a if a is not None else torch.ones_like(colours[0])) * 255.0)
    stacked = torch.stack(planes)[None]
    if (out_h, out_w) != (height, width):
        stacked = F.interpolate(stacked, size=(out_h, out_w), mode="area")
    out.copy_(stacked[0].add(0.5).clamp_(0, 255).to(torch.uint8).permute(1, 2, 0))


# ---- the feature-map kernels of the TensorRT layers, callable on their own ----------------------
ALPHA_MAX_CHANNELS, SKIP_UP_MAX_CONV_CHANNELS = 16, 64


class Strides(ctypes.Structure):
    """`mae::Strides` of plugin/src/layout.h: element (channel, y, x) of a feature map lies at
    `(y * width + x) * pixel + channel * channel`."""
    _fields_ = [("pixel", ctypes.c_size_t), ("channel", ctypes.c_size_t)]


class FrameBytes(ctypes.Structure):
    """`mae::FrameBytes` of plugin/src/layout.h (see `Placement`)."""
    _fields_ = [("image_h", ctypes.c_int), ("image_w", ctypes.c_int), ("top", ctypes.c_int), ("left", ctypes.c_int)]


class SkipUpParams(ctypes.Structure):
    """`mae::SkipUpParams` of plugin/src/skip_up_kernels.h."""
    _fields_ = [("c", ctypes.c_int), ("h", ctypes.c_int), ("w", ctypes.c_int), ("half", ctypes.c_int),
                ("conv", ctypes.c_int), ("weight", ctypes.c_float * (SKIP_UP_MAX_CONV_CHANNELS * 3)),
                ("bias", ctypes.c_float * SKIP_UP_MAX_CONV_CHANNELS), ("frame", FrameBytes), ("pool", ctypes.c_int),
                ("linear", ctypes.c_int)]


class AlphaParams(ctypes.Structure):
    """`mae::AlphaParams` of plugin/src/alpha_head_kernels.h."""
    _fields_ = [("c", ctypes.c_int), ("h", ctypes.c_int), ("w", ctypes.c_int), ("pool", ctypes.c_int),
                ("x_half", ctypes.c_int), ("bias", ctypes.c_float), ("weight", ctypes.c_float * (ALPHA_MAX_CHANNELS * 9)),
                ("shortcut", ctypes.c_int), ("short_weight", ctypes.c_float * (ALPHA_MAX_CHANNELS * 3)),
                ("short_bias", ctypes.c_float * ALPHA_MAX_CHANNELS),
                ("encoder_input", ctypes.c_int), ("pooled_matte", ctypes.c_int),
                ("image_scale", ctypes.c_float * 3), ("image_bias", ctypes.c_float * 3), ("frame", FrameBytes)]


class AlphaTensors(ctypes.Structure):
    """`mae::AlphaTensors` of plugin/src/alpha_head_kernels.h."""
    _fields_ = [("x", ctypes.c_void_p), ("x_strides", Strides), ("image", ctypes.c_void_p),
                ("g", ctypes.c_void_p), ("g_strides", Strides),
                ("encoder_input", ctypes.c_void_p), ("encoder_input_strides", Strides),
                ("pooled_matte", ctypes.c_void_p)]


class GatesParams(ctypes.Structure):
    """`mae::GatesParams` of plugin/src/gates_kernels.h."""
    _fields_ = [("c", ctypes.c_int), ("h", ctypes.c_int), ("w", ctypes.c_int), ("values_half", ctypes.c_int)]


CHANNEL_GATE_MAX_TAPS = 15
CHANNEL_GATE_PRED_MAX_CHANNELS = 256


class ChannelGateParams(ctypes.Structure):
    """`mae::ChannelGateParams` of plugin/src/channel_gate_kernels.h."""
    _fields_ = [("c", ctypes.c_int), ("h", ctypes.c_int), ("w", ctypes.c_int), ("half", ctypes.c_int),
                ("relu", ctypes.c_int), ("r_tokens", ctypes.c_int), ("out_tokens", ctypes.c_int),
                ("taps", ctypes.c_int), ("weight", ctypes.c_float * CHANNEL_GATE_MAX_TAPS),
                ("pred", ctypes.c_int), ("pred_bias", ctypes.c_float),
                ("pred_weight", ctypes.c_float * CHANNEL_GATE_PRED_MAX_CHANNELS)]


class TokenMapParams(ctypes.Structure):
    """`mae::TokenMapParams` of plugin/src/token_map_kernels.h."""
    _fields_ = [("c", ctypes.c_int), ("h", ctypes.c_int), ("w", ctypes.c_int), ("half", ctypes.c_int),
                ("relu", ctypes.c_int)]


class FrameEntryParams(ctypes.Structure):
    """`mae::FrameEntryParams` of plugin/src/frame_entry_kernels.h."""
    _fields_ = [("h", ctypes.c_int), ("w", ctypes.c_int), ("half", ctypes.c_int), ("frame", FrameBytes),
                ("scale", ctypes.c_float * 3), ("bias", ctypes.c_float * 3)]


class CoarseParams(ctypes.Structure):
    _fields_ = [("h", ctypes.c_int), ("w", ctypes.c_int), ("s", ctypes.c_int), ("frames", ctypes.c_int),
                ("ck", ctypes.c_int), ("exact", ctypes.c_int), ("q_half", ctypes.c_int), ("locations", ctypes.c_int),
                ("penalty", ctypes.c_float), ("sel_logits", ctypes.c_int)]


class CoarseTensors(ctypes.Structure):
    _fields_ = [("key", ctypes.c_void_p), ("selection", ctypes.c_void_p), ("table", ctypes.c_void_p),
                ("weights", ctypes.c_void_p), ("factors", ctypes.c_void_p)]


class UncertaintyParams(ctypes.Structure):
    _fields_ = [(name, ctypes.c_int) for name in ("h", "w", "fh", "fw", "s", "cv", "u", "m", "scaled", "subtract",
                                                   "out_half")]


class UncertaintyTensors(ctypes.Structure):
    _fields_ = [(name, ctypes.c_void_p) for name in ("value", "factors", "last", "cur", "prev", "mask", "weights",
                                                      "out")]


KERNEL_API_VERSION = 11
_kernel_api = False  # not looked up yet


def kernel_api():
    """The kernels behind `MaeFrameEntry`, `MaeSkipUp`, `MaeAlphaHead`, `MaeGates`,
    `MaeChannelGate`, `MaeTokenMap`, `MaeCoarseAffinity` and `MaeUncertainty` as plain functions
    (see plugin/src/kernel_api.cpp), for checking and timing them on tensors in a given layout,
    without an engine; None when the library has not been built or is an older build. Each
    returns 0 or a CUDA error code."""
    global _kernel_api
    if _kernel_api is False:
        _kernel_api = None
        path = library_path()
        if path.is_file():
            try:
                library = ctypes.CDLL(str(path))
                library.maeKernelApiVersion.restype = ctypes.c_int
                if library.maeKernelApiVersion() == KERNEL_API_VERSION:
                    pointer, strides = ctypes.c_void_p, ctypes.POINTER(Strides)
                    library.maeSkipUp.argtypes = [ctypes.POINTER(SkipUpParams), pointer, strides, pointer, strides,
                                                  pointer, strides, pointer, strides, pointer]
                    library.maeAlphaHead.argtypes = [ctypes.POINTER(AlphaParams), ctypes.POINTER(AlphaTensors), pointer,
                                                     pointer, pointer]
                    library.maeFrameEntry.argtypes = [ctypes.POINTER(FrameEntryParams), pointer, pointer, strides, pointer]
                    library.maeGates.argtypes = [ctypes.POINTER(GatesParams), pointer, strides, pointer, pointer, pointer,
                                                 strides, pointer]
                    library.maeChannelGate.argtypes = [ctypes.POINTER(ChannelGateParams), pointer, strides, pointer,
                                                       strides, pointer, strides, pointer, strides, pointer, pointer,
                                                       pointer]
                    library.maeChannelGateWorkspace.argtypes = [ctypes.POINTER(ChannelGateParams)]
                    library.maeChannelGateWorkspace.restype = ctypes.c_size_t
                    library.maeTokenMap.argtypes = [ctypes.POINTER(TokenMapParams), pointer, pointer, strides, pointer]
                    library.maeRefineTuning.argtypes = [ctypes.c_int, ctypes.c_int, ctypes.c_int]
                    library.maeRefineTuning.restype = None
                    library.maeCoarseAffinity.argtypes = [ctypes.POINTER(CoarseParams), ctypes.POINTER(CoarseTensors),
                                                          pointer, pointer]
                    library.maeCoarseAffinityWorkspace.argtypes = [ctypes.POINTER(CoarseParams)]
                    library.maeCoarseAffinityWorkspace.restype = ctypes.c_size_t
                    library.maeCoarseTuning.argtypes = [ctypes.c_int] * 5
                    library.maeCoarseTuning.restype = None
                    library.maeUncertainty.argtypes = [ctypes.POINTER(UncertaintyParams),
                                                       ctypes.POINTER(UncertaintyTensors), pointer, pointer]
                    for function in (library.maeUncertaintyWeights, library.maeUncertaintyWorkspace):
                        function.argtypes = [ctypes.POINTER(UncertaintyParams)]
                        function.restype = ctypes.c_size_t
                    library.maeUncertaintyTuning.argtypes = [ctypes.c_int]
                    library.maeUncertaintyTuning.restype = None
                    for function in (library.maeSkipUp, library.maeAlphaHead, library.maeFrameEntry, library.maeGates,
                                     library.maeChannelGate, library.maeTokenMap, library.maeCoarseAffinity,
                                     library.maeUncertainty):
                        function.restype = ctypes.c_int
                    _kernel_api = {"skip_up": library.maeSkipUp, "alpha_head": library.maeAlphaHead,
                                   "frame_entry": library.maeFrameEntry, "gates": library.maeGates,
                                   "channel_gate": library.maeChannelGate, "token_map": library.maeTokenMap,
                                   "channel_gate_workspace": library.maeChannelGateWorkspace,
                                   "refine_tuning": library.maeRefineTuning,
                                   "coarse_affinity": library.maeCoarseAffinity,
                                   "coarse_affinity_workspace": library.maeCoarseAffinityWorkspace,
                                   "coarse_tuning": library.maeCoarseTuning,
                                   "uncertainty": library.maeUncertainty,
                                   "uncertainty_weights": library.maeUncertaintyWeights,
                                   "uncertainty_workspace": library.maeUncertaintyWorkspace,
                                   "uncertainty_tuning": library.maeUncertaintyTuning}
            except (OSError, AttributeError):
                pass
    return _kernel_api


# ---- the op ----------------------------------------------------------------------------------
@dataclass(frozen=True)
class RefineParams:
    """Node attributes of the op (the names are the plugin's field names)."""
    hp: int  # grid of the uncertainty map (coarse query level)
    wp: int
    hs: int  # fine grid the step produces
    ws: int
    h0: int  # coarsest grid (low-resolution pass)
    w0: int
    r: int  # fine cells per coarse cell along one axis
    rq: int  # coarse cells per coarsest cell along one axis
    frames: int  # memory frames the bank can hold
    ck: int
    cv: int
    top_k: int
    max_keep: int
    tau: float
    # Storage types in the engine (1 = FP16, 0 = FP32); the PyTorch reference accepts anything.
    q_half: int = 0
    mem_half: int = 0
    value_half: int = 0
    coarse_half: int = 0  # the coarse readout
    fine_half: int = 0  # the result
    uncert_half: int = 0
    feat0_half: int = 0  # the coarsest memory table
    # 1: the node has one more input, `last` [1, cv, hs, ws] (stored as `last_half` says), and
    # returns the readout minus it.
    subtract: int = 0
    last_half: int = 0
    # Storage of the low-resolution affinity's weights. The affinity only ranks memory locations
    # for pruning; it is still part of the op, because rounding decides between nearly equal ones.
    affinity_half: int = 0
    # 1: `coarse` is the low-resolution readout before its rows' factors (the matrix product of
    # `MaeCoarseAffinity`'s weights with the memory values), and the op multiplies every cell's
    # values by the cell's factor. Only for the step from the coarsest grid.
    coarse_scaled: int = 0
    # 1: the engine hands `last` over channels-last (TensorRT's HWC8; FP16 only).
    last_packed: int = 0
    # 1: `q_sel` is the selection before its sigmoid, which the op applies (how `encode` hands
    # it over: see `modules.Encode`).
    sel_logits: int = 0


def reference(p: RefineParams, uncert, coarse, q_key, q_sel, affinity0, factors0, mem_feat0, mem_key, mem_value,
              mem_keep, last=None, details: Optional[dict] = None):
    """What the plugin computes, written with upstream's (data-dependent) operations.

    uncert [1,1,hp,wp]; coarse [1,cv,hp,wp] or [cv,hp*wp]; q_key, q_sel [1,ck,hs,ws]; affinity0 [h0*w0, L],
    factors0 [h0*w0] and mem_feat0 [F, L], where the low-resolution affinity of a coarsest cell is
    its row of `affinity0` times its factor (`coarse_affinity_reference`), the L >= T*h0*w0
    memory locations of the coarsest level are those of every frame followed by ones that never
    hold data, and the last row of the table flags locations without data (the op reads nothing
    else of it); mem_key [T*hs*ws+1, ck+1] (key, shrinkage); mem_value [T*hs*ws+1, cv]; mem_keep
    [1] int. Returns [1,cv,hs,ws] like `coarse`; with `last` [1,cv,hs,ws] (the op's `subtract`),
    that minus `last`. (The op's second output is the number of cells of `uncert` above the
    threshold.)

    `details`, if given, receives the refined cells and, per cell, how far the last similarity that
    made the top-k is ahead of the first one that did not (cells where that gap is within rounding
    error can legitimately come out either way).
    """
    T, n0, r0 = p.frames, p.h0 * p.w0, p.r * p.rq
    selected = uncert[0, 0].float() > p.tau  # [hp, wp]; an FP16 map is compared as the FP32 numbers it holds
    coarse = coarse.reshape(1, p.cv, p.hp, p.wp)  # the low-resolution pass hands it over as [cv, cells]
    if p.coarse_scaled:  # in FP32, whatever the readout is stored in
        coarse = coarse.float() * factors0.float().reshape(1, 1, p.hp, p.wp)
    fine = coarse.repeat_interleave(p.r, dim=2).repeat_interleave(p.r, dim=3)[..., :p.hs, :p.ws].clone()
    idx = selected.repeat_interleave(p.r, dim=0).repeat_interleave(p.r, dim=1)[:p.hs, :p.ws].flatten().nonzero()[:, 0]
    if idx.numel() == 0:
        return fine if last is None else fine - last.to(fine.dtype)
    # Memory pruning: score = largest low-resolution affinity to a refined query cell; rows without
    # data rank last; ties go to the lower index.
    cells0 = F.max_pool2d(selected[None, None].float(), p.rq, p.rq, ceil_mode=True).flatten().nonzero()[:, 0]
    score = (affinity0[cells0][:, :T * n0].float() * factors0[cells0].float()[:, None]).amax(dim=0)
    score = torch.where(mem_feat0[-1, :T * n0] != 0, torch.full_like(score, -1.0), score)
    keep = int(mem_keep.flatten()[0].clamp(1, min(p.max_keep, T * n0)))
    kept = torch.zeros(T * n0, dtype=torch.bool, device=score.device)
    kept[torch.argsort(score, descending=True, stable=True)[:keep]] = True
    rows = kept.view(T, p.h0, p.w0).repeat_interleave(r0, dim=1).repeat_interleave(r0, dim=2)[:, :p.hs, :p.ws]
    rows = rows.flatten().nonzero()[:, 0]
    # Anisotropic L2 similarity (upstream's get_similarity), in double precision.
    table = mem_key[rows].double()
    mk, ms = table[:, :p.ck], table[:, p.ck]
    qk = q_key.flatten(2)[0].t()[idx].double()  # [Q, ck]
    qe = q_sel.flatten(2)[0].t()[idx].double()
    if p.sel_logits:
        qe = torch.sigmoid(qe)
    similarity = -(qe @ (mk * mk).t()) + 2 * ((qk * qe) @ mk.t()) - (qe * qk * qk).sum(dim=1, keepdim=True)
    similarity = similarity * ms[None] / math.sqrt(p.ck)  # [Q, M]
    top_sim, top_idx = torch.topk(similarity, min(p.top_k, similarity.shape[1]), dim=1)
    if details is not None:
        details["cells"] = idx
        if similarity.shape[1] > p.top_k:
            details["gap"] = top_sim[:, -1] - torch.topk(similarity, p.top_k + 1, dim=1).values[:, -1]
        else:
            details["gap"] = torch.full_like(top_sim[:, 0], float("inf"))
    weights = torch.softmax(top_sim, dim=1)
    readout = (weights.unsqueeze(-1) * mem_value[rows[top_idx]].double()).sum(dim=1)  # [Q, cv]
    fine.flatten(2)[0][:, idx] = readout.t().to(fine.dtype)
    return fine if last is None else fine - last.to(fine.dtype)


class SparseRefine(nn.Module):
    """The op as a module: runs `reference` in PyTorch and exports as one `MaeSparseRefine` node.
    Returns the readout and, as a tensor [1], how many coarse cells were refined."""

    def __init__(self, params: RefineParams):
        super().__init__()
        self.params = params
        attributes = {f"{k}_{'f' if isinstance(v, float) else 'i'}": v for k, v in asdict(params).items()}

        class _Function(torch.autograd.Function):
            @staticmethod
            def forward(ctx, *tensors):
                count = (tensors[0].float() > params.tau).sum().reshape(1).to(tensors[1].dtype)
                return reference(params, *tensors), count

            @staticmethod
            def symbolic(g, *tensors):
                out, count = g.op(f"{OP_DOMAIN}::{OP_NAME}", *tensors, plugin_version_s="1", plugin_namespace_s="",
                                  outputs=2, **attributes)
                out.setType(tensors[1].type().with_sizes([1, params.cv, params.hs, params.ws]))
                count.setType(tensors[1].type().with_sizes([1]))
                return out, count

        self._function = _Function

    def forward(self, uncert, coarse, q_key, q_sel, affinity0, factors0, mem_feat0, mem_key, mem_value, mem_keep,
                last=None):
        if (last is not None) != bool(self.params.subtract):
            raise ValueError("MaeSparseRefine takes `last` exactly when its `subtract` is set")
        tensors = (uncert, coarse, q_key, q_sel, affinity0, factors0, mem_feat0, mem_key, mem_value, mem_keep)
        return self._function.apply(*tensors, *(() if last is None else (last,)))


def coarse_similarity(key: torch.Tensor, selection: torch.Tensor, table: torch.Tensor, s: int,
                      penalty: float = ops.INVALID_PENALTY, sel_logits: bool = False) -> torch.Tensor:
    """The similarity of the low-resolution pass in double precision, [coarse cells, L]: upstream's
    `get_similarity` between the query averaged over the cells of a coarse cell (key, selection
    [1, ck, h, w], `s` cells per coarse cell along an axis; windows that reach beyond the grid
    average the cells that exist) and the L memory locations of `table` [ck + 2, L] (rows of
    key, then shrinkage, then a flag: != 0 for a location without data, which lowers its
    similarity by `penalty`). `sel_logits`: `selection` is given before its sigmoid."""
    ck = key.shape[1]
    if sel_logits:
        selection = torch.sigmoid(selection.double())
    pool = lambda x: F.avg_pool2d(x.double(), s, s, ceil_mode=True, count_include_pad=False).flatten(2)[0]
    k, e = pool(key), pool(selection)  # [ck, cells]
    table = table.double()
    mk, scale, flag = table[:ck], table[ck] / math.sqrt(ck), table[ck + 1]
    similarity = -(e.t() @ (mk * mk)) + 2 * ((k * e).t() @ mk) - (e * k * k).sum(dim=0)[:, None]
    return similarity * scale[None] - penalty * flag[None]


def coarse_affinity_reference(key: torch.Tensor, selection: torch.Tensor, table: torch.Tensor, s: int,
                              penalty: float = ops.INVALID_PENALTY, sel_logits: bool = False):
    """What `MaeCoarseAffinity` computes: the low-resolution affinity, softmax over the memory
    locations of `coarse_similarity`, as two tensors: `weights` [coarse cells, L] in the type of
    `table` and `factors` [coarse cells] in FP32, with affinity = weights * factors[:, None].

    A row of the affinity sums to one over thousands of locations; FP16 keeps few digits of
    numbers that small. `weights` holds the row at a scale where FP16 is precise, and whatever
    reads it multiplies its own result by the row's factor. The scale is the layer's choice (here
    a row's largest weight is 1/16; the kernels' is close to that and never lets a row sum to
    more than 256), so only the product of the two is comparable between implementations."""
    similarity = coarse_similarity(key, selection, table, s, penalty, sel_logits)
    weights = (torch.exp(similarity - similarity.amax(dim=1, keepdim=True)) / 16).to(table.dtype)
    # (`1 / x` in the body of an op breaks the ONNX exporter's clean-up of the traced graph.)
    return weights, weights.double().sum(dim=1).reciprocal().float()


class CoarseAffinity(nn.Module):
    """The op as a module: runs `coarse_affinity_reference` in PyTorch and exports as one
    `MaeCoarseAffinity` node. It returns the weights, which the engine stores in FP16, and the
    factors, which it stores in FP32. `hw` is the size of key and selection, `s` the cells per coarse cell along an
    axis and `locations` the memory locations of the table; `exact` asks for the similarity to
    FP32 accuracy (see plugin/src/coarse_affinity_kernels.h), `q_half` says whether the engine
    stores key and selection in FP16, `sel_logits` that the selection arrives before its sigmoid
    (the op applies it, then averages over the coarse cells)."""

    def __init__(self, hw, s: int, frames: int, key_dim: int, locations: int, exact: bool, q_half: bool,
                 sel_logits: bool = False):
        super().__init__()
        h, w = hw
        cells = -(-h // s) * -(-w // s)
        attributes = dict(h_i=h, w_i=w, s_i=s, frames_i=frames, ck_i=key_dim, exact_i=int(exact), q_half_i=int(q_half),
                          locations_i=locations, penalty_f=float(ops.INVALID_PENALTY), sel_logits_i=int(sel_logits))

        class _Function(torch.autograd.Function):
            @staticmethod
            def forward(ctx, key, selection, table):
                return coarse_affinity_reference(key, selection, table, s, sel_logits=sel_logits)

            @staticmethod
            def symbolic(graph, key, selection, table):
                weights, factors = graph.op(f"{OP_DOMAIN}::{COARSE_OP_NAME}", key, selection, table,
                                            plugin_version_s="1", plugin_namespace_s="", outputs=2, **attributes)
                weights.setType(table.type().with_sizes([cells, locations]))
                factors.setType(table.type().with_sizes([cells]))
                return weights, factors

        self._function = _Function

    def forward(self, key, selection, table):
        return self._function.apply(key, selection, table)


class UncertaintyWeights(NamedTuple):
    """The numbers of the uncertainty head (upstream's UncertPred with its batch norms folded in),
    for a value of cv channels: u = 64 channels after the first layer, m = 32 after the second."""
    w1: torch.Tensor     # [u, cv]: the first layer's rows for the value
    shift: torch.Tensor  # [u]: its constant
    wm: torch.Tensor     # [u]: its column for the previous matte
    w2: torch.Tensor     # [m, u, 3, 3]: the first 3x3 convolution
    b2: torch.Tensor     # [m]
    w3: torch.Tensor     # [m, 3, 3]: the second 3x3 convolution, to one channel
    b3: torch.Tensor     # []


# The head's constants in the layer's weights: shift, wm, b2, w3 and b3, padded to a multiple of 16.
_UNCERTAINTY_CONSTANTS = 464


def pack_uncertainty_weights(weights: UncertaintyWeights) -> torch.Tensor:
    """The head's numbers as the FP16 list `MaeUncertainty` takes (plugin/src/uncertainty_kernels.h):
    the two weight tables rounded to FP16, the second with its taps first, then the constants
    rounded and, the same way, what rounding left of each."""
    w = UncertaintyWeights(*(t.detach().cpu() for t in weights))
    constants = torch.cat([w.shift, w.wm, w.b2, w.w3.permute(1, 2, 0).reshape(-1), w.b3.reshape(1)]).double()
    rounded = constants.half()
    pad = torch.zeros(_UNCERTAINTY_CONSTANTS - constants.numel(), dtype=torch.float16)
    return torch.cat([w.w1.reshape(-1).half(), w.w2.permute(2, 3, 0, 1).reshape(-1).half(), rounded, pad,
                      (constants - rounded.double()).half(), pad])


def uncertainty_reference(weights: UncertaintyWeights, value: torch.Tensor, cur: torch.Tensor, prev: torch.Tensor,
                          mask: torch.Tensor, s: int, factors: Optional[torch.Tensor] = None,
                          last: Optional[torch.Tensor] = None) -> torch.Tensor:
    """What `MaeUncertainty` computes for the level with `s` cells of the full grid per cell along
    a side: upstream's UncertPred and its sigmoid on the terms of its first layer, in the type of
    `weights` (the kernels round the two weight tables and the first layer's output to FP16).

    value: the level's readout, [cv, cells] or [1, cv, h, w]; with `factors` [cells] it is the
    readout before its cells' factors, with `last` (shaped like the value) the previous frame's
    value is still to be subtracted. cur, prev [1, u, fh, fw]: the two terms of the first layer
    that depend on one frame each (`modules.FrameFeatures`), on the full grid; windows of the
    level's cells that reach beyond it average the cells that exist. mask: the previous matte on
    the level's grid, [1, 1, h, w]. Returns [1, 1, h, w]."""
    dtype, u = weights.w1.dtype, weights.w1.shape[0]
    fh, fw = cur.shape[-2:]
    h, w = -(-fh // s), -(-fw // s)
    v = value.to(dtype).reshape(-1, h * w)
    if factors is not None:
        v = v * factors.to(dtype).reshape(1, -1)
    if last is not None:
        v = v - last.to(dtype).reshape(-1, h * w)
    pool = lambda x: F.avg_pool2d(x.to(dtype).reshape(1, u, fh, fw), s, s, ceil_mode=True, count_include_pad=False)
    terms = (pool(cur) + pool(prev)).reshape(u, -1)
    x1 = torch.relu(weights.w1 @ v + terms + weights.wm[:, None] * mask.to(dtype).reshape(1, -1) + weights.shift[:, None])
    x2 = torch.relu(F.conv2d(x1.reshape(1, u, h, w), weights.w2, weights.b2, padding=1))
    return torch.sigmoid(F.conv2d(x2, weights.w3[None], weights.b3.reshape(1), padding=1))


class Uncertainty(nn.Module):
    """The op as a module: runs `uncertainty_reference` in PyTorch and exports as one
    `MaeUncertainty` node, which takes the head's numbers as an FP16 constant
    (`pack_uncertainty_weights`). `hw` is the full grid (of `cur` and `prev`), `s` the level's
    step; `scaled` and `subtract` say whether the node has the inputs `factors` and `last`, and
    `out_half` whether the engine stores the result in FP16. The engine stores every input in
    FP16, except the factors."""

    def __init__(self, weights: UncertaintyWeights, hw, s: int, scaled: bool, subtract: bool, out_half: bool = False):
        super().__init__()
        (fh, fw), (u, cv), m = hw, weights.w1.shape, weights.w2.shape[0]
        h, w = -(-fh // s), -(-fw // s)
        if (u, m) != (64, 32) or cv % 32 != 0 or h * w < 16:
            raise ValueError(f"MaeUncertainty does not support a head of {cv} -> {u} -> {m} channels on {h}x{w} cells")
        self.scaled, self.subtract, self.count = bool(scaled), bool(subtract), len(weights)
        for name, tensor in zip(weights._fields, weights):
            self.register_buffer(f"head_{name}", tensor.detach().clone().float(), persistent=False)
        self.register_buffer("packed", pack_uncertainty_weights(weights), persistent=False)
        attributes = dict(h_i=h, w_i=w, fh_i=fh, fw_i=fw, s_i=s, cv_i=cv, u_i=u, m_i=m, scaled_i=int(scaled),
                          subtract_i=int(subtract), out_half_i=int(out_half))
        names = ("value",) + (("factors",) if scaled else ()) + (("last",) if subtract else ()) + ("cur", "prev", "mask")
        count = len(names) + 1  # inputs of the node: these and the packed weights

        class _Function(torch.autograd.Function):
            @staticmethod
            def forward(ctx, *tensors):
                # The node's inputs, then the head's numbers as PyTorch computes with them.
                given = dict(zip(names, tensors))
                head = UncertaintyWeights(*tensors[count:])
                out = uncertainty_reference(head, given["value"], given["cur"], given["prev"], given["mask"], s,
                                            given.get("factors"), given.get("last"))
                return out.to(given["cur"].dtype)

            @staticmethod
            def symbolic(graph, *tensors):
                out = graph.op(f"{OP_DOMAIN}::{UNCERTAINTY_OP_NAME}", *tensors[:count], plugin_version_s="1",
                               plugin_namespace_s="", **attributes)
                out.setType(tensors[names.index("cur")].type().with_sizes([1, 1, h, w]))
                return out

        self._function = _Function

    def forward(self, value, cur, prev, mask, factors=None, last=None):
        if (factors is not None) != self.scaled or (last is not None) != self.subtract:
            raise ValueError("MaeUncertainty takes `factors` and `last` exactly when it was made for them")
        tensors = (value,) + (() if factors is None else (factors,)) + (() if last is None else (last,))
        head = tuple(getattr(self, f"head_{name}") for name in UncertaintyWeights._fields)
        return self._function.apply(*tensors, cur, prev, mask, self.packed, *head)


def blend_reference(base: torch.Tensor, delta: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
    """What `MaeBlend` computes: base + delta * weight for base, delta [1, C, H, W] and weight [1, 1, H, W]."""
    return base.to(delta.dtype) + delta * weight


class Blend(nn.Module):
    """The op as a module: runs `blend_reference` in PyTorch and exports as one `MaeBlend` node.
    `hw` is the size of the maps; the flags say which of the tensors the engine stores in FP16,
    and whether it keeps `base` and the result channels-last (TensorRT's HWC8, FP16 only): the
    layout of its FP16 convolutions, for a map that one of them made or reads."""

    def __init__(self, channels: int, hw, base_half: bool, out_half: bool, delta_half: bool = False,
                 weight_half: bool = False, base_packed: bool = False, out_packed: bool = False):
        super().__init__()
        c, (h, w) = channels, hw
        if (base_packed and not base_half) or (out_packed and not out_half):
            raise ValueError("MaeBlend: only FP16 maps can be channels-last")
        attributes = dict(c_i=c, h_i=h, w_i=w, base_half_i=int(base_half), out_half_i=int(out_half),
                          delta_half_i=int(delta_half), weight_half_i=int(weight_half),
                          base_packed_i=int(base_packed), out_packed_i=int(out_packed))

        class _Function(torch.autograd.Function):
            @staticmethod
            def forward(ctx, base, delta, weight):
                return blend_reference(base, delta, weight)

            @staticmethod
            def symbolic(graph, base, delta, weight):
                out = graph.op(f"{OP_DOMAIN}::{BLEND_OP_NAME}", base, delta, weight, plugin_version_s="1",
                               plugin_namespace_s="", **attributes)
                out.setType(delta.type().with_sizes([1, c, h, w]))
                return out

        self._function = _Function

    def forward(self, base, delta, weight):
        return self._function.apply(base, delta, weight)


def gates_reference(values: torch.Tensor, state: torch.Tensor) -> torch.Tensor:
    """What `MaeGates` computes: the recurrent update of `state` [1, C, H, W] from the three groups
    of channels of `values` [1, 3 C, H, W] (upstream's `_recurrent_update`), in FP32."""
    values, state = values.float(), state.float()
    dim = state.shape[1]
    forget_gate = torch.sigmoid(values[:, :dim])
    update_gate = torch.sigmoid(values[:, dim:dim * 2])
    new_value = torch.tanh(values[:, dim * 2:])
    return forget_gate * state * (1 - update_gate) + update_gate * new_value


class Gates(nn.Module):
    """The op as a module: runs `gates_reference` in PyTorch and exports as one `MaeGates` node.
    It returns the new state twice: the engine stores the first in FP32 and the second in FP16.
    `hw` is the size of the maps; `values_half` says whether the engine stores `values` in FP16."""

    def __init__(self, channels: int, hw, values_half: bool):
        super().__init__()
        c, (h, w) = channels, hw
        attributes = dict(c_i=c, h_i=h, w_i=w, values_half_i=int(values_half))

        class _Function(torch.autograd.Function):
            @staticmethod
            def forward(ctx, values, state):
                out = gates_reference(values, state)
                return out, out.clone()

            @staticmethod
            def symbolic(graph, values, state):
                results = graph.op(f"{OP_DOMAIN}::{GATES_OP_NAME}", values, state, plugin_version_s="1",
                                   plugin_namespace_s="", outputs=2, **attributes)
                for result in results:
                    result.setType(state.type().with_sizes([1, c, h, w]))
                return results

        self._function = _Function

    def forward(self, values, state):
        return self._function.apply(values, state)


def channel_gate_reference(x: torch.Tensor, r: torch.Tensor, taps: torch.Tensor) -> torch.Tensor:
    """What `MaeChannelGate` computes for x, r [1, C, H, W]: what upstream's CAResBlock does after
    its second convolution. `taps` are the weights of its convolution over the channels."""
    mean = x.float().mean(dim=(2, 3))  # [1, C]
    taps = taps.reshape(1, 1, -1).to(mean)
    weight = torch.sigmoid(F.conv1d(mean[:, None], taps, padding=(taps.shape[-1] - 1) // 2))  # [1, 1, C]
    return x * weight.reshape(1, -1, 1, 1).to(x.dtype) + r


def channel_gate_prediction(out: torch.Tensor, weight: torch.Tensor, bias: torch.Tensor) -> torch.Tensor:
    """`MaeChannelGate`'s prediction from its output [1, C, H, W]: a 1x1 convolution of relu(out)
    to one channel, as logits [1, 1, H * W] in FP32."""
    logits = F.conv2d(torch.relu(out.float()), weight.float().reshape(1, -1, 1, 1), bias.float())
    return logits.flatten(2)


def tokens_of(feature: torch.Tensor) -> torch.Tensor:
    """[1, C, H, W] -> [1, H * W, C], the shape a transformer works on."""
    return feature.flatten(2).transpose(1, 2)


def map_of(tokens: torch.Tensor, hw) -> torch.Tensor:
    """[1, H * W, C] -> [1, C, H, W]."""
    return tokens.transpose(1, 2).reshape(1, tokens.shape[2], *hw)


class ChannelGate(nn.Module):
    """The op as a module: runs `channel_gate_reference` in PyTorch and exports as one
    `MaeChannelGate` node that carries the taps of `conv` (upstream's `CAResBlock.conv`) as an
    attribute. `hw` is the size of the maps and `half` says whether the engine stores them in
    FP16. With `relu` there is a second output, relu of the first. With `r_tokens` the shortcut
    is taken as tokens, [1, H * W, C], and with `out_tokens` the results are handed over as
    tokens: next to a transformer's attention layers that saves rearranging the map (tokens are
    the channel-last layout in memory, which the kernel reads and writes anyway).

    With `pred` (a 1x1 convolution to one channel) the last output is that convolution of
    relu(out), as logits [1, 1, H * W] in FP32: the object transformer's mask prediction
    between two blocks (`channel_gate_prediction`)."""

    def __init__(self, conv: nn.Conv1d, channels: int, hw, half: bool, relu: bool = False, r_tokens: bool = False,
                 out_tokens: bool = False, pred: Optional[nn.Module] = None):
        super().__init__()
        if (conv.in_channels, conv.out_channels) != (1, 1) or conv.bias is not None or conv.stride != (1,) \
                or conv.kernel_size[0] % 2 == 0 or conv.padding != ((conv.kernel_size[0] - 1) // 2,) \
                or conv.kernel_size[0] > CHANNEL_GATE_MAX_TAPS:
            raise ValueError("MaeChannelGate implements an odd, padded convolution over the channels without bias")
        self.conv = conv
        c, (h, w) = channels, hw
        attributes = dict(c_i=c, h_i=h, w_i=w, half_i=int(half), relu_i=int(relu), r_tokens_i=int(r_tokens),
                          out_tokens_i=int(out_tokens),
                          weight_f=[float(v) for v in conv.weight.detach().float().cpu().flatten()])
        out_sizes = [1, h * w, c] if out_tokens else [1, c, h, w]
        self.pred = pred
        if pred is not None:
            if tuple(pred.weight.shape[:2]) != (1, c) or pred.weight[0, 0].numel() != 1 or pred.bias is None:
                raise ValueError("the prediction is a 1x1 convolution of the output to one channel, with a bias")
            if c > CHANNEL_GATE_PRED_MAX_CHANNELS:
                raise ValueError(f"a prediction is supported for at most {CHANNEL_GATE_PRED_MAX_CHANNELS} channels")
            attributes.update(pred_weight_f=[float(v) for v in pred.weight.detach().float().cpu().flatten()],
                              pred_bias_f=float(pred.bias.detach().float().cpu()[0]))
        maps = 2 if relu else 1
        outputs = maps + (pred is not None)

        class _Function(torch.autograd.Function):
            @staticmethod
            def forward(ctx, x, r, taps, *pred_weights):
                out = channel_gate_reference(x, map_of(r, (h, w)) if r_tokens else r, taps)
                results = [tokens_of(out) if out_tokens else out]
                if relu:
                    results.append(torch.relu(results[0]))
                if pred_weights:
                    results.append(channel_gate_prediction(out, *pred_weights))
                return tuple(results) if len(results) > 1 else results[0]

            @staticmethod
            def symbolic(graph, x, r, taps, *pred_weights):  # the weights travel as attributes, not as inputs
                results = graph.op(f"{OP_DOMAIN}::{CHANNEL_GATE_OP_NAME}", x, r, plugin_version_s="1",
                                   plugin_namespace_s="", outputs=outputs, **attributes)
                results = list(results) if outputs > 1 else [results]
                for result in results[:maps]:
                    result.setType(x.type().with_sizes(out_sizes))
                if pred_weights:
                    results[-1].setType(x.type().with_dtype(torch.float32).with_sizes([1, 1, h * w]))
                return tuple(results) if outputs > 1 else results[0]

        self._function = _Function

    def forward(self, x, r):
        if self.pred is None:
            return self._function.apply(x, r, self.conv.weight)
        return self._function.apply(x, r, self.conv.weight, self.pred.weight, self.pred.bias)


def token_logits_reference(tokens: torch.Tensor, weight: torch.Tensor, bias: torch.Tensor) -> torch.Tensor:
    """What `MaeTokenLogits` computes for tokens [1, N, C]: a linear layer with one output on
    relu(tokens), as logits [1, 1, N] in FP32."""
    return F.linear(torch.relu(tokens.float()), weight.float().reshape(1, -1), bias.float().reshape(1)).transpose(1, 2)


def memory_rows_reference(value: torch.Tensor, key: torch.Tensor, root: torch.Tensor, levels):
    """What `MaeMemoryRows` computes: a frame's tables for the memory bank. value [1, cv, h, w],
    key [1, ck, h, w], root [1, 1, h, w] (the shrinkage is its square plus one); `levels` lists
    (s, major, flag) per matching level, coarsest first: the level's cells are s x s cells of the
    grid (clipped at its edges, where they average the cells that exist). Per level it returns
    the key table (rows of key, then shrinkage, then with `flag` a zero: the bank's mark for a
    location without data) and the value table, as [cells, channels], or with `major` as
    [channels, cells]."""
    work = torch.float64 if value.dtype == torch.float64 else torch.float32
    shrinkage = root.to(work) ** 2 + 1
    tables = []
    for s, major, flag in levels:
        pooled = [t.to(work) if s == 1 else F.avg_pool2d(t.to(work), s, s, ceil_mode=True, count_include_pad=False)
                  for t in (key, shrinkage, value)]
        k, e, v = (t.flatten(2)[0].t() for t in pooled)
        table = torch.cat([k, e, torch.zeros_like(e)] if flag else [k, e], dim=1)
        tables += [table.t() if major else table, v.t() if major else v]
    return tuple(t.to(value.dtype) for t in tables)


def summary_pool_reference(feature: torch.Tensor, logits: torch.Tensor, mask: torch.Tensor, sums: torch.Tensor):
    """What `MaeSummaryPool` computes: a frame's object summaries added to their running sums.
    feature [1, C, h, w], logits [1, Q, h, w], mask [1, 1, h, w], sums [1, Q, C + 1] (the last
    column: the running sum of the weights). Every query's weight at a pixel is the sigmoid of
    its logit times the mask (first half of the queries) or one minus the mask (second half);
    returns the new sums [1, Q, C + 1] and the averages [1, Q, C] (upstream's ObjectSummarizer
    after its linear layers, and the streaming average of the object memory)."""
    work = torch.float64 if feature.dtype == torch.float64 else torch.float32
    flat = lambda x: x.to(work).flatten(2)[0]  # [1, C, h, w] -> [C, HW]
    m, half = flat(mask), logits.shape[1] // 2
    weights = torch.sigmoid(flat(logits)) * torch.cat([m.expand(half, -1), (1 - m).expand(half, -1)])  # [Q, HW]
    summary = torch.cat([weights @ flat(feature).t(), weights.sum(dim=1, keepdim=True)], dim=1)  # [Q, C + 1]
    total = sums.to(work) + summary.unsqueeze(0)
    return total, total[..., :-1] / (total[..., -1:] + 1e-4)


class SummaryPool(nn.Module):
    """The op as a module: runs `summary_pool_reference` in PyTorch and exports as one
    `MaeSummaryPool` node, which takes the features and logits as the engine's convolutions
    leave them (FP16, channels-last) and sums in FP32. `hw` is their grid."""

    def __init__(self, hw, queries: int, channels: int):
        super().__init__()
        if queries % 8 or channels % 8:
            raise ValueError("MaeSummaryPool takes multiples of 8 queries and channels")
        attributes = dict(h_i=hw[0], w_i=hw[1], q_i=queries, c_i=channels)

        class _Function(torch.autograd.Function):
            @staticmethod
            def forward(ctx, feature, logits, mask, sums):
                return summary_pool_reference(feature, logits, mask, sums)

            @staticmethod
            def symbolic(graph, feature, logits, mask, sums):
                total, values = graph.op(f"{OP_DOMAIN}::{SUMMARY_POOL_OP_NAME}", feature, logits, mask, sums,
                                         plugin_version_s="1", plugin_namespace_s="", outputs=2, **attributes)
                total.setType(sums.type().with_sizes([1, queries, channels + 1]))
                values.setType(sums.type().with_sizes([1, queries, channels]))
                return total, values

        self._function = _Function

    def forward(self, feature, logits, mask, sums):
        return self._function.apply(feature, logits, mask, sums)


class MemoryRows(nn.Module):
    """The op as a module: runs `memory_rows_reference` in PyTorch and exports as one
    `MaeMemoryRows` node, whose inputs and outputs the engine keeps in FP16. `hw` is the grid of
    key and value, `levels` as in the reference (at most three), `value_packed` says that the
    engine receives the value features channels-last (`specs.packed_exchange`)."""

    def __init__(self, hw, key_dim: int, value_dim: int, levels, value_packed: bool):
        super().__init__()
        h, w = hw
        levels = [(int(s), bool(major), bool(flag)) for s, major, flag in levels]
        if not 1 <= len(levels) <= 3 or value_dim % 8:
            raise ValueError("MaeMemoryRows takes one to three levels and a multiple of 8 value channels")
        attributes = dict(h_i=h, w_i=w, ck_i=key_dim, cv_i=value_dim, value_packed_i=int(value_packed))
        for i, (s, major, flag) in enumerate(levels + [(0, False, False)] * (3 - len(levels))):
            attributes.update({f"s{i}_i": s, f"major{i}_i": int(major), f"flag{i}_i": int(flag)})
        shapes = []
        for s, major, flag in levels:
            cells = -(-h // s) * -(-w // s)
            for channels in (key_dim + 1 + int(flag), value_dim):
                shapes.append([channels, cells] if major else [cells, channels])

        class _Function(torch.autograd.Function):
            @staticmethod
            def forward(ctx, value, key, root):
                return memory_rows_reference(value, key, root, levels)

            @staticmethod
            def symbolic(graph, value, key, root):
                outputs = graph.op(f"{OP_DOMAIN}::{MEMORY_ROWS_OP_NAME}", value, key, root, plugin_version_s="1",
                                   plugin_namespace_s="", outputs=len(shapes), **attributes)
                for out, shape in zip(outputs, shapes):
                    out.setType(value.type().with_sizes(shape))
                return outputs

        self._function = _Function

    def forward(self, value, key, root):
        return self._function.apply(value, key, root)


class TokenLogits(nn.Module):
    """The op as a module: runs `token_logits_reference` in PyTorch and exports as one
    `MaeTokenLogits` node that carries the weights of `pred` (a 1x1 convolution to one channel)
    as attributes. `count` is the number of tokens and `half` says whether the engine stores
    them in FP16; the logits are FP32 either way (see plugin/src/token_logits_kernels.h)."""

    def __init__(self, pred: nn.Module, count: int, half: bool):
        super().__init__()
        c = pred.weight.shape[1]
        if pred.weight.shape[0] != 1 or pred.weight[0, 0].numel() != 1 or pred.bias is None:
            raise ValueError("the prediction is a 1x1 convolution to one channel, with a bias")
        if c % 8 or c > TOKEN_LOGITS_MAX_CHANNELS:
            raise ValueError(f"MaeTokenLogits takes a multiple of 8 channels, at most {TOKEN_LOGITS_MAX_CHANNELS}")
        self.pred = pred
        attributes = dict(n_i=count, c_i=c, half_i=int(half),
                          weight_f=[float(v) for v in pred.weight.detach().float().cpu().flatten()],
                          bias_f=float(pred.bias.detach().float().cpu()[0]))

        class _Function(torch.autograd.Function):
            @staticmethod
            def forward(ctx, tokens, weight, bias):
                return token_logits_reference(tokens, weight, bias)

            @staticmethod
            def symbolic(graph, tokens, weight, bias):  # the weights travel as attributes, not as inputs
                result = graph.op(f"{OP_DOMAIN}::{TOKEN_LOGITS_OP_NAME}", tokens, plugin_version_s="1",
                                  plugin_namespace_s="", **attributes)
                result.setType(tokens.type().with_dtype(torch.float32).with_sizes([1, 1, count]))
                return result

        self._function = _Function

    def forward(self, tokens):
        return self._function.apply(tokens, self.pred.weight, self.pred.bias)


class TokenMap(nn.Module):
    """A transformer's tokens [1, H * W, C], after a ReLU if `relu`, as the map [1, C, H, W] that
    its convolutions read: one `MaeTokenMap` node (see plugin/src/token_map_kernels.h for what
    that saves). `half` says whether the engine stores the tensors in FP16."""

    def __init__(self, channels: int, hw, half: bool, relu: bool = True):
        super().__init__()
        c, (h, w) = channels, hw
        attributes = dict(c_i=c, h_i=h, w_i=w, half_i=int(half), relu_i=int(relu))

        class _Function(torch.autograd.Function):
            @staticmethod
            def forward(ctx, tokens):
                return map_of(torch.relu(tokens) if relu else tokens, (h, w)).contiguous()

            @staticmethod
            def symbolic(graph, tokens):
                result = graph.op(f"{OP_DOMAIN}::{TOKEN_MAP_OP_NAME}", tokens, plugin_version_s="1",
                                  plugin_namespace_s="", **attributes)
                result.setType(tokens.type().with_sizes([1, c, h, w]))
                return result

        self._function = _Function

    def forward(self, tokens):
        return self._function.apply(tokens)


def upsample2(g: torch.Tensor) -> torch.Tensor:
    """The upsampling of upstream's decoder, which the kernels reproduce."""
    return F.interpolate(g, scale_factor=2, mode="bilinear", align_corners=False)


# ---- the frame as the layers read it -------------------------------------------------------------
@dataclass(frozen=True)
class Placement:
    """Where the image lies in the frame the networks compute on: its first pixel is at
    (top, left) of the [h, w] frame, and whatever of the frame it does not cover is zero (the
    padding to a multiple of 16)."""
    h: int
    w: int
    image_h: int
    image_w: int
    top: int = 0
    left: int = 0

    def attributes(self) -> dict:
        return dict(image_h_i=self.image_h, image_w_i=self.image_w, top_i=self.top, left_i=self.left)


WORD_DTYPE = torch.float16
WORD_BYTES = 2


def frame_words(image_h: int, image_w: int) -> int:
    """Number of 16-bit words that hold the bytes of a uint8 [3, image_h, image_w] image."""
    return (3 * image_h * image_w + WORD_BYTES - 1) // WORD_BYTES


def as_words(image: torch.Tensor) -> torch.Tensor:
    """A uint8 image as the 16-bit word tensor the graphs declare it as: its bytes, two to a word.

    TensorRT has no uint8 tensors inside a plugin graph, int32 inputs trigger a Blackwell Myelin
    shape-tensor check in TensorRT 10.16, and float32 inputs can be cast through FP16 by the
    builder. Declaring the raw byte buffer as float16 avoids both: nothing is converted or copied,
    the runtime binds the uint8 buffer directly (`trt_runtime.Engine`), and the CUDA kernels read
    it as raw bytes. This function only exists for ONNX tracing and tests.
    """
    flat = image.contiguous().view(-1)
    if flat.numel() % WORD_BYTES:
        flat = F.pad(flat, (0, WORD_BYTES - flat.numel() % WORD_BYTES))
    return flat.view(WORD_DTYPE)


def padded_frame(image: torch.Tensor, place: Placement) -> torch.Tensor:
    """The frame [1, 3, h, w] in FP32 (values 0..255) from the image, given as uint8
    [1, 3, image_h, image_w] or as its words (`as_words`)."""
    if image.ndim == 1 and image.dtype == WORD_DTYPE:
        # Through NumPy: reinterpreting a tensor's bytes is an operation the ONNX tracer, which
        # follows this code when a graph is exported, cannot record.
        data = image.contiguous().cpu().numpy().view(np.uint8)[:3 * place.image_h * place.image_w]
        image = torch.from_numpy(data.copy()).to(image.device)
    image = image.reshape(1, 3, place.image_h, place.image_w).float()
    return F.pad(image, (place.left, place.w - place.left - place.image_w,
                         place.top, place.h - place.top - place.image_h))


def frame_entry_reference(image: torch.Tensor, place: Placement, scale: torch.Tensor, bias: torch.Tensor) -> torch.Tensor:
    """What `MaeFrameEntry` computes: the normalised frame, frame * scale + bias, as 2x2 blocks
    (`ops.space_to_depth`), [1, 12, h / 2, w / 2]."""
    return ops.space_to_depth(padded_frame(image, place) * scale.float() + bias.float())


class FrameEntry(nn.Module):
    """The op as a module: runs `frame_entry_reference` in PyTorch and exports as one
    `MaeFrameEntry` node that carries the normalisation as attributes. `norm` is its (scale, bias),
    [1, 3, 1, 1] each; `half` says whether the engine stores the result in FP16."""

    def __init__(self, place: Placement, norm, half: bool):
        super().__init__()
        if place.h % 2 or place.w % 2:
            raise ValueError("MaeFrameEntry needs a frame of even size")
        scale, bias = [v.detach().float().cpu().reshape(1, 3, 1, 1).clone() for v in norm]
        self.register_buffer("scale", scale, persistent=False)
        self.register_buffer("bias", bias, persistent=False)
        attributes = dict(h_i=place.h, w_i=place.w, half_i=int(half), scale_f=[float(v) for v in scale.flatten()],
                          bias_f=[float(v) for v in bias.flatten()], **place.attributes())

        class _Function(torch.autograd.Function):
            @staticmethod
            def forward(ctx, image, scale, bias):
                return frame_entry_reference(image, place, scale, bias)

            @staticmethod
            def symbolic(graph, image, scale, bias):  # the normalisation travels as attributes
                out = graph.op(f"{OP_DOMAIN}::{FRAME_ENTRY_OP_NAME}", image, plugin_version_s="1",
                               plugin_namespace_s="", **attributes)
                out.setType(image.type().with_dtype(torch.float32).with_sizes([1, 12, place.h // 2, place.w // 2]))
                return out

        self._function = _Function

    def forward(self, image):
        return self._function.apply(image, self.scale, self.bias)


def _image_conv(conv: nn.Conv2d, what: str):
    """Weights of a 1x1 convolution of the image as the kernels take them: ([c][3], [c])."""
    if conv.kernel_size != (1, 1) or conv.in_channels != 3 or conv.groups != 1 or conv.bias is None:
        raise ValueError(f"{what} takes a 1x1 convolution of the three image channels with a bias")
    return ([float(v) for v in conv.weight.detach().float().cpu().flatten()],
            [float(v) for v in conv.bias.detach().float().cpu()])


def alpha_head_reference(x: torch.Tensor, weight: torch.Tensor, bias: torch.Tensor, pool: int, image=None, g=None,
                         short_weight=None, short_bias=None, image_scale=None, image_bias=None,
                         place: Optional[Placement] = None, pooled_matte: bool = False, matte_blocks: bool = False):
    """What `MaeAlphaHead` computes. x [1, C, H, W] -> (alpha [1, 1, H, W] in [0, 1],
    pooled [1, C + 1, H / pool, W / pool]: window averages of the features and of the unclamped
    alpha). The features are x, or with the shortcut x + conv1x1(frame) + upsample2(g), where
    `image` holds the frame's image (see `padded_frame`).

    With `image_scale` and `image_bias` ([1, 3, 1, 1]) there is a third result, the mask encoder's
    input: frame * image_scale + image_bias with alpha as a fourth channel, as 2x2 blocks
    (`ops.space_to_depth`), [1, 16, H / 2, W / 2]; with `matte_blocks` instead, the third result
    is alpha alone as 2x2 blocks, [1, 4, H / 2, W / 2]. With `pooled_matte` the last result is
    the window averages of alpha, [1, 1, H / pool, W / pool]."""
    x = x.float()
    if image is not None:
        frame = padded_frame(image, place)
        x = x + F.conv2d(frame, short_weight.float(), short_bias.float()) + upsample2(g.float())
    logits = F.conv2d(F.relu(x), weight.float(), bias.float(), padding=1)
    alpha, pooled = logits.clamp(0.0, 1.0), F.avg_pool2d(torch.cat([x, logits], dim=1), pool)
    results = [alpha, pooled]
    if image_scale is not None:
        results.append(ops.space_to_depth(torch.cat([frame * image_scale.float() + image_bias.float(), alpha], dim=1)))
    elif matte_blocks:
        results.append(ops.space_to_depth(alpha))
    if pooled_matte:
        results.append(F.avg_pool2d(alpha, pool))
    return tuple(results)


class AlphaHead(nn.Module):
    """The op as a module: runs `alpha_head_reference` in PyTorch and exports as one `MaeAlphaHead`
    node that carries the convolutions' weights as attributes.

    `x_half` says whether the engine stores the feature maps in FP16. With `shortcut` (a 1x1
    convolution of the frame) the module takes the frame's image and a half-resolution map as
    well and adds the decoder block's shortcut itself; `place` says where the image lies in the
    frame. With `encoder_norm` on top of that (scale and bias of the image normalisation,
    [1, 3, 1, 1] each) it has a third output, the mask encoder's input, stored like the feature
    maps, or with `matte_blocks` instead the matte's 2x2 blocks alone (for a mask encoder that
    is given the frame's share of its first convolution, see `modules.MaskEncode`); with
    `pooled_matte` its last output is the matte averaged over the pooling windows (which the
    engine stores in FP16 with `matte_half`). See `alpha_head_reference`.
    """

    def __init__(self, conv: nn.Conv2d, hw, pool: int, x_half: bool, shortcut: Optional[nn.Conv2d] = None,
                 encoder_norm=None, place: Optional[Placement] = None, pooled_matte: bool = False,
                 matte_half: bool = False, matte_blocks: bool = False):
        super().__init__()
        if conv.kernel_size != (3, 3) or conv.out_channels != 1 or conv.padding != (1, 1) or conv.groups != 1:
            raise ValueError("MaeAlphaHead implements a 3x3 convolution to one channel with padding 1")
        self.conv, self.shortcut = conv, shortcut
        c, (h, w) = conv.in_channels, hw
        attributes = dict(c_i=c, h_i=h, w_i=w, pool_i=pool, x_half_i=int(x_half),
                          bias_f=float(conv.bias.detach().float().cpu()[0]),
                          weight_f=[float(v) for v in conv.weight.detach().float().cpu().flatten()])  # [c][ky][kx]
        if shortcut is not None:
            if shortcut.out_channels != c:
                raise ValueError("the shortcut must have as many channels as the feature map")
            if place is None or (place.h, place.w) != (h, w):
                raise ValueError("the shortcut reads the frame's image: it needs its placement in a frame of this size")
            short_weight, short_bias = _image_conv(shortcut, "MaeAlphaHead's shortcut")
            attributes.update(shortcut_i=1, short_weight_f=short_weight, short_bias_f=short_bias, **place.attributes())
        self.norm = None
        if encoder_norm is not None:
            if shortcut is None:
                raise ValueError("the mask encoder's input needs the image, which comes with the shortcut")
            self.norm = [v.detach().float().cpu().reshape(1, 3, 1, 1).clone() for v in encoder_norm]
            attributes.update(encoder_input_i=1, image_scale_f=[float(v) for v in self.norm[0].flatten()],
                              image_bias_f=[float(v) for v in self.norm[1].flatten()])
        if matte_blocks:
            if shortcut is None or encoder_norm is not None:
                raise ValueError("the matte's blocks are written with the shortcut, and in place of the mask encoder's input")
            attributes.update(encoder_input_i=2)
        if pooled_matte:
            attributes.update(pooled_matte_i=2 if matte_half else 1)
        sizes = [[1, 1, h, w], [1, c + 1, h // pool, w // pool]]
        sizes += [[1, 16, h // 2, w // 2]] if self.norm is not None else [[1, 4, h // 2, w // 2]] if matte_blocks else []
        sizes += [[1, 1, h // pool, w // pool]] if pooled_matte else []

        class _Function(torch.autograd.Function):
            @staticmethod
            def forward(ctx, x, weight, bias, *rest):  # rest: image, g, the shortcut's weight and bias[, scale, bias]
                return alpha_head_reference(x, weight, bias, pool, *rest, place=place, pooled_matte=pooled_matte,
                                            matte_blocks=matte_blocks)

            @staticmethod
            def symbolic(g, x, weight, bias, *rest):  # the weights travel as attributes, not as inputs
                results = g.op(f"{OP_DOMAIN}::{ALPHA_OP_NAME}", x, *rest[:2], plugin_version_s="1",
                               plugin_namespace_s="", outputs=len(sizes), **attributes)
                float_type = x.type().with_dtype(torch.float32)
                for result, size in zip(results, sizes):
                    result.setType(float_type.with_sizes(size))
                return results

        self._function = _Function

    def forward(self, x, image=None, g=None):
        if self.shortcut is None:
            return self._function.apply(x, self.conv.weight, self.conv.bias)
        norm = [] if self.norm is None else [v.to(x.device) for v in self.norm]
        return self._function.apply(x, self.conv.weight, self.conv.bias, image, g, self.shortcut.weight,
                                    self.shortcut.bias, *norm)


def skip_up_reference(skip: torch.Tensor, g: torch.Tensor, weight: Optional[torch.Tensor] = None,
                      bias: Optional[torch.Tensor] = None, place: Optional[Placement] = None, pool: int = 0,
                      linear: bool = False):
    """What `MaeSkipUp` computes: relu(skip + upsample2(g)) for g [1, C, H / 2, W / 2] and a skip
    that is [1, C, H, W], or with `weight` and `bias` the 1x1 convolution of the [H, W] frame,
    whose image `skip` then holds (see `padded_frame`). With `pool`, a pair: that, and `g`
    averaged over windows of pool x pool pixels. With `linear` the sum without the ReLU."""
    skip = skip.float() if weight is None else F.conv2d(padded_frame(skip, place), weight.float(), bias.float())
    out = skip + upsample2(g.float())
    if not linear:
        out = F.relu(out)
    return (out, F.avg_pool2d(g.float(), pool)) if pool else out


class SkipUp(nn.Module):
    """The op as a module: runs `skip_up_reference` in PyTorch and exports as one `MaeSkipUp` node.

    With `conv` (a 1x1 convolution of the frame, the full-resolution skip) the node carries the
    convolution's weights as attributes and takes the frame's image, which lies in the frame as
    `place` says; without, it takes a skip feature map of `channels` channels. `hw` is the
    output's size and `half` says whether the engine stores the feature maps in FP16. With
    `pool` the module returns a pair, and `linear` leaves out the ReLU; see `skip_up_reference`."""

    def __init__(self, conv: Optional[nn.Conv2d], hw, half: bool, channels: Optional[int] = None,
                 place: Optional[Placement] = None, pool: int = 0, linear: bool = False):
        super().__init__()
        self.conv, self.pool = conv, pool
        c, (h, w) = (conv.out_channels if conv is not None else channels), hw
        attributes = dict(c_i=c, h_i=h, w_i=w, half_i=int(half))
        if conv is not None:
            if place is None or (place.h, place.w) != (h, w):
                raise ValueError("a skip from the frame needs the image's placement in a frame of the output's size")
            weight, bias = _image_conv(conv, "MaeSkipUp")
            attributes.update(weight_f=weight, bias_f=bias, **place.attributes())
        if pool:
            if (h // 2) % pool or (w // 2) % pool:
                raise ValueError("the pooling window must divide the size of the lower-resolution map")
            attributes.update(pool_i=pool)
        if linear:
            attributes.update(linear_i=1)

        class _Function(torch.autograd.Function):
            @staticmethod
            def forward(ctx, skip, g, *conv_weights):
                return skip_up_reference(skip, g, *conv_weights, place=place, pool=pool, linear=linear)

            @staticmethod
            def symbolic(graph, skip, g, *conv_weights):  # the weights travel as attributes, not as inputs
                out = graph.op(f"{OP_DOMAIN}::{SKIP_UP_OP_NAME}", skip, g, plugin_version_s="1", plugin_namespace_s="",
                               outputs=2 if pool else 1, **attributes)
                if not pool:
                    out.setType(g.type().with_sizes([1, c, h, w]))
                    return out
                out[0].setType(g.type().with_sizes([1, c, h, w]))
                out[1].setType(g.type().with_sizes([1, c, h // 2 // pool, w // 2 // pool]))
                return out

        self._function = _Function

    def forward(self, skip, g):
        if self.conv is None:
            return self._function.apply(skip, g)
        return self._function.apply(skip, g, self.conv.weight, self.conv.bias)


def main() -> None:
    import argparse
    parser = argparse.ArgumentParser(description="Build the TensorRT plugin library, or fetch the one of the release.")
    parser.add_argument("--clean", action="store_true", help="start from an empty build folder")
    parser.add_argument("--no-download", action="store_true",
                        help="fail instead of downloading TensorRT's headers when they are not installed")
    parser.add_argument("--download", action="store_true",
                        help=f"do not build: fetch the library of release {PREBUILT_RELEASE} (there is one for "
                             f"{', '.join(' '.join(key) for key in PREBUILT)}) and check it against its SHA-256")
    parser.add_argument("--force", action="store_true", help="with --download: replace a library that is another build")
    parser.add_argument("--sha256", action="store_true",
                        help="do not build: print the size and SHA-256 of the library that is there")
    args = parser.parse_args()
    if args.sha256:
        path = library_path()
        print(f"{path}: {path.stat().st_size} bytes, SHA-256 {file_sha256(path)}")
    elif args.download:
        path = download_library(force=args.force)
        check_library()
        print(f"{path} is the library of release {PREBUILT_RELEASE}: its SHA-256 is the recorded one, it loads, "
              "and its kernels are the versions this code expects.")
    else:
        print(f"Built {build_library(clean=args.clean, download_headers=not args.no_download)}")


if __name__ == "__main__":
    main()
