"""Frame and mask loading shared by the reference runner and the TensorRT runners."""
import functools
import os
import struct
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Iterator, List, Optional, Tuple

import cv2
import numpy as np

from matanyone_e_trt.gate import GATE

VIDEO_EXTENSIONS = (".mp4", ".mov", ".avi", ".mkv", ".webm")
IMAGE_EXTENSIONS = (".jpg", ".jpeg", ".png", ".bmp")


def iter_frames(path: str, max_frames: Optional[int] = None) -> Iterator[np.ndarray]:
    """Yields RGB uint8 HxWx3 frames from a video file or a folder of images."""
    count = 0
    if os.path.isdir(path):
        for name in sorted(os.listdir(path)):
            if not name.lower().endswith(IMAGE_EXTENSIONS):
                continue
            if max_frames is not None and count >= max_frames:
                return
            yield np.ascontiguousarray(cv2.imread(os.path.join(path, name))[..., ::-1])
            count += 1
    else:
        import av  # same decoder as upstream, so reference inputs match bit for bit
        with av.open(path) as container:
            stream = container.streams.video[0]
            for frame in container.decode(stream):
                if max_frames is not None and count >= max_frames:
                    return
                yield frame.to_ndarray(format="rgb24")
                count += 1


def video_fps(path: str, default: float = 24.0) -> float:
    if os.path.isdir(path):
        return default
    import av
    with av.open(path) as container:
        return float(container.streams.video[0].average_rate)


def read_frames(path: str, max_frames: Optional[int] = None) -> Tuple[List[np.ndarray], float]:
    return list(iter_frames(path, max_frames)), video_fps(path)


def load_mask(path: str, r_dilate: int = 10, r_erode: int = 10) -> np.ndarray:
    """First-frame mask as float32 HxW in {0, 255}, with upstream's dilate-then-erode clean-up."""
    from PIL import Image
    return clean_mask(np.array(Image.open(path).convert("L")), r_dilate, r_erode)


def clean_mask(mask: np.ndarray, r_dilate: int = 10, r_erode: int = 10) -> np.ndarray:
    """Upstream's clean-up of a segmentation mask (uint8 HxW): dilate, then erode. Returns float32 in {0, 255}."""
    if r_dilate > 0:
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (r_dilate, r_dilate))
        mask = cv2.dilate(np.not_equal(mask, 0).astype(np.float32), kernel, iterations=1) * 255
    if r_erode > 0:
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (r_erode, r_erode))
        mask = cv2.erode(np.equal(mask, 255).astype(np.float32), kernel, iterations=1) * 255
    return mask.astype(np.float32)


def output_stem(path: str) -> str:
    return Path(path).stem if not os.path.isdir(path) else Path(path).name


# ---- colour -----------------------------------------------------------------------------------
@dataclass(frozen=True)
class ColorInfo:
    """How a video stores colour: its Y'CbCr matrix and range, and the tags that describe them.

    Decoded frames are converted to RGB for the networks and the results back to Y'CbCr for the
    output. Using the source's own description in both directions (and copying its tags) makes
    the unchanged parts of the picture come out with the values they went in with, to within a
    level or two (the reading is FFmpeg's, which rounds down), so the output looks like the source
    in any player, whatever that player assumes for untagged video.
    """
    kr: float = 0.2126
    kb: float = 0.0722
    full_range: bool = False
    # FFmpeg's numbers for colorspace, primaries, transfer and range (2, 2, 2, 0 = unspecified).
    colorspace: int = 1
    primaries: int = 1
    transfer: int = 1
    color_range: int = 1
    # The file's display matrix (FFmpeg's nine whole numbers), or () without one: the note with
    # which a file asks players to show its picture turned or mirrored, as a phone writes it for
    # video that was shot upright. The frames are matted the way they are stored, which is how the
    # official script reads them; the note is passed on to the output files, so that they play
    # the way the source does.
    display: Tuple[int, ...] = ()

    @staticmethod
    def of_stream(stream) -> "ColorInfo":
        """The description FFmpeg's own conversion to RGB goes by: the stream's tags where it has
        them, BT.601 limited range where it does not."""
        context = stream.codec_context
        colorspace, color_range = int(context.colorspace or 2), int(context.color_range or 0)
        kr, kb = {1: (0.2126, 0.0722), 4: (0.30, 0.11), 7: (0.212, 0.087), 9: (0.2627, 0.0593),
                  10: (0.2627, 0.0593)}.get(colorspace, (0.299, 0.114))
        full = color_range == 2 or str(context.pix_fmt or "").startswith("yuvj")
        try:
            note = context.coded_side_data.get("display_matrix")
            display = struct.unpack("=9i", note) if note is not None and len(note) == 36 else ()
        except Exception:  # (a PyAV that does not hand the note out)
            display = ()
        return ColorInfo(kr, kb, full, colorspace, int(context.color_primaries or 2), int(context.color_trc or 2),
                         color_range, display)

    def from_rgb(self) -> Tuple[np.ndarray, np.ndarray]:
        """(matrix [3, 3], offset [3]) with Y'CbCr = matrix @ RGB + offset, for RGB in 0..255."""
        kr, kb = self.kr, self.kb
        kg = 1.0 - kr - kb
        matrix = np.array([[kr, kg, kb],
                           [-kr / (2 * (1 - kb)), -kg / (2 * (1 - kb)), 0.5],
                           [0.5, -kg / (2 * (1 - kr)), -kb / (2 * (1 - kr))]], dtype=np.float64)
        if not self.full_range:
            matrix *= np.array([[219.0], [224.0], [224.0]]) / 255.0
        return matrix, np.array([0.0 if self.full_range else 16.0, 128.0, 128.0])

    def to_rgb(self) -> Tuple[np.ndarray, np.ndarray]:
        """(matrix [3, 3], offset [3]) with RGB = matrix @ (Y'CbCr - offset): the conversion as
        the standards define it. Frames are read with FFmpeg's whole-number version of it
        (`ffmpeg_terms`), which comes out up to three levels below this."""
        matrix, offset = self.from_rgb()
        return np.linalg.inv(matrix), offset

    def ffmpeg_terms(self) -> Tuple[int, int, int, int, int, int]:
        """The whole numbers FFmpeg converts this video's 8-bit 4:2:0 frames to RGB with."""
        return ffmpeg_terms(self.colorspace, self.full_range)

    def luma_of_unit(self) -> Tuple[float, float]:
        """(scale, offset) that take a value in 0..1 to this range's luma (used for the matte)."""
        return (255.0, 0.0) if self.full_range else (219.0, 16.0)

    def tag(self, stream) -> None:
        """Copies the description to an output stream: the tags to its encoder (unspecified ones
        stay unset), and the note to show the picture turned, if the source has one."""
        context = stream.codec_context
        for name, value, unset in (("colorspace", self.colorspace, 2), ("color_primaries", self.primaries, 2),
                                   ("color_trc", self.transfer, 2), ("color_range", self.color_range, 0)):
            if value != unset:
                try:
                    setattr(context, name, value)
                except Exception:  # older PyAV lacks some of the setters
                    pass
        if self.display:
            try:
                stream.set_display_matrix(self.display)
            except Exception:  # (a PyAV that cannot write the note: the output plays as it is stored)
                pass


def probe_colors(path: str) -> ColorInfo:
    """Colour description of a video file; image folders are RGB and are written as BT.709."""
    if os.path.isdir(path):
        return ColorInfo()
    import av
    with av.open(path) as container:
        return ColorInfo.of_stream(container.streams.video[0])


# FFmpeg's whole-number factors for Y'CbCr -> RGB (the table of libswscale: Cr to R, Cb to B, Cb to
# G and Cr to G, times 65536, for limited range), by colourspace number. Every other number, and
# with it untagged video, takes BT.601's.
_FFMPEG_FACTORS = {1: (117489, 138438, 13975, 34925), 4: (104448, 132798, 24759, 53109),
                   7: (117579, 136230, 16907, 35559), 9: (110013, 140363, 12277, 42626),
                   10: (110013, 140363, 12277, 42626)}
_FFMPEG_BT601 = (104597, 132201, 25675, 53279)


@functools.lru_cache(maxsize=None)
def ffmpeg_terms(colorspace: int, full_range: bool) -> Tuple[int, int, int, int, int, int]:
    """The six whole numbers (y, y_offset, vr, ug, vg, ub) with which FFmpeg converts 8-bit 4:2:0
    Y'CbCr of this colourspace number and range to RGB:

        y  = ((Y' << 3) - y_offset) * y >> 16
        cb = (Cb << 3) - 1024,  cr = (Cr << 3) - 1024
        R  = y + (cr * vr >> 16),  G = y + (cb * ug >> 16) + (cr * vg >> 16),  B = y + (cb * ub >> 16)

    each limited to 0..255, every shift rounding down, and every 2x2 block of pixels taking the one
    chroma sample it shares. The numbers are derived as libswscale derives them for its x86 code,
    which is what PyAV's `to_ndarray(format="rgb24")` runs and so what the official script reads a
    video with. `matches_ffmpeg` checks on the machine at hand that the two agree.

    Why reproduce it: the mattes follow the frames to the last level. With frames that differ from
    FFmpeg's by one level in places (the conversion as the standards define it, rounded to nearest,
    gives such frames) the mattes moved further from the official model's than its own mixed
    precision moves them."""
    crv, cbu, cgu, cgv = _FFMPEG_FACTORS.get(colorspace, _FFMPEG_BT601)
    cgu, cgv = -cgu, -cgv
    cy, oy = 1 << 16, 0
    if full_range:  # (C's division, which rounds towards zero)
        crv, cbu, cgu, cgv = (-(-c * 224 // 255) if c < 0 else c * 224 // 255 for c in (crv, cbu, cgu, cgv))
    else:
        cy, oy = (cy * 255) // 219, 16 << 16

    def to16(value: int) -> int:
        return max(-0x8000, min(0x7FFF, (value + (1 << 15)) >> 16))
    return to16(cy << 13), to16(oy << 3), to16(crv << 13), to16(cgu << 13), to16(cgv << 13), to16(cbu << 13)


def whole_number_rgb(y: np.ndarray, u: np.ndarray, v: np.ndarray, terms) -> np.ndarray:
    """The conversion of `ffmpeg_terms` in NumPy: uint8 planes [H, W], [H/2, W/2] and [H/2, W/2]
    -> uint8 [H, W, 3]."""
    cy, oy, vr, ug, vg, ub = terms
    luma = ((y.astype(np.int32) << 3) - oy) * cy >> 16
    cb, cr = (u.astype(np.int32) << 3) - 1024, (v.astype(np.int32) << 3) - 1024
    chroma = np.stack([cr * vr >> 16, (cb * ug >> 16) + (cr * vg >> 16), cb * ub >> 16], axis=-1)
    return (luma[..., None] + chroma.repeat(2, axis=0).repeat(2, axis=1)).clip(0, 255).astype(np.uint8)


def ffmpeg_rgb(y: np.ndarray, u: np.ndarray, v: np.ndarray, colorspace: int = 2, color_range: int = 0,
               jpeg_format: bool = False) -> Optional[np.ndarray]:
    """What PyAV's `to_ndarray(format="rgb24")` makes of an 8-bit 4:2:0 frame with these planes
    (uint8 [H, W], [H/2, W/2], [H/2, W/2]) and colour tags: uint8 [H, W, 3], the way the official
    script reads a video. None where PyAV refuses a frame with such tags (the colourspace numbers
    3, 8 and 10 to 17 with PyAV 19)."""
    import av
    height, width = y.shape
    frame = av.VideoFrame(width, height, "yuvj420p" if jpeg_format else "yuv420p")
    for plane, data in zip(frame.planes, (y, u, v)):
        rows = np.frombuffer(plane, np.uint8).reshape(-1, plane.line_size)
        rows[:data.shape[0], :data.shape[1]] = data
    try:
        frame.colorspace, frame.color_range = colorspace, color_range
        return frame.to_ndarray(format="rgb24")
    except Exception:
        return None


@functools.lru_cache(maxsize=None)
def matches_ffmpeg(colorspace: int, color_range: int, jpeg_format: bool = False, width: int = 512) -> Optional[bool]:
    """Whether `ffmpeg_terms` reproduces, bit for bit, what the installed PyAV makes of 8-bit 4:2:0
    frames with these tags that are `width` (an even number) wide. Tried on one small frame that has
    every value of each component, on its own and in combinations, and on one of that width: FFmpeg
    picks its code by the width as well. None: PyAV refuses such frames, so there is nothing to
    reproduce.

    It does on x86 with PyAV 19, from 16 pixels of width up (PyAV 19.1 converts narrower frames with
    another rounding). A build of FFmpeg without its x86 code, or one for another kind of
    processor, computes in another way; `FrameReader` then lets FFmpeg convert."""
    rng = np.random.default_rng(0)
    y = rng.integers(0, 256, (16, 512), dtype=np.uint8)
    u, v = rng.integers(0, 256, (2, 8, 256), dtype=np.uint8)
    ramp = np.arange(256, dtype=np.uint8)
    y[0:2], u[0], v[0] = ramp.repeat(2), 128, 128
    y[2:4], u[1], v[1] = 128, ramp, 128
    y[4:6], u[2], v[2] = 128, 128, ramp
    y[6:8], u[3], v[3] = ramp.repeat(2), ramp[::-1], ramp
    frames = [(y, u, v)]
    if width != 512:
        frames.append((rng.integers(0, 256, (16, width), dtype=np.uint8),
                       *rng.integers(0, 256, (2, 8, width // 2), dtype=np.uint8)))
    terms = ffmpeg_terms(colorspace, jpeg_format or color_range == 2)
    for y, u, v in frames:
        theirs = ffmpeg_rgb(y, u, v, colorspace, color_range, jpeg_format)
        if theirs is None:
            return None
        if not np.array_equal(theirs, whole_number_rgb(y, u, v, terms)):
            return False
    return True


# ---- threaded reading and writing for the runners ---------------------------------------------
def probe(path: str) -> Tuple[int, int, float, Optional[int]]:
    """(width, height, fps, number of frames or None if unknown) of a video file or image folder."""
    if os.path.isdir(path):
        names = [n for n in sorted(os.listdir(path)) if n.lower().endswith(IMAGE_EXTENSIONS)]
        if not names:
            raise FileNotFoundError(f"No images in {path}")
        first = cv2.imread(os.path.join(path, names[0]))
        return first.shape[1], first.shape[0], 24.0, len(names)
    import av
    with av.open(path) as container:
        stream = container.streams.video[0]
        # (Size, pixel format, options and threading are read and set on the codec context
        # throughout: PyAV 19.1 calls the same names on the stream deprecated.)
        context = stream.codec_context
        return context.width, context.height, float(stream.average_rate), (stream.frames or None)


class GpuVideoUnavailable(RuntimeError):
    """The GPU's hardware decoder or encoder cannot be used here; the CPU path takes over."""


# The formats whose standard fixes every decoded value: the GPU's decoder then gives the very
# frames FFmpeg's decoder gives on the CPU, which are the ones the official script reads. The older
# formats (MPEG-1, -2 and -4, JPEG) leave their inverse transform some freedom, and the GPU's
# frames come out a few levels from FFmpeg's (up to 6 of 255 in a try), which is enough to move
# the mattes: those are decoded on the CPU.
_SAME_ON_EVERY_DECODER = ("h264", "hevc", "vp8", "vp9", "av1")


# FFmpeg is told to work in the CUDA context that is current on the calling thread, which
# `_torch_context` makes PyTorch's. Decoder, networks and encoder then share GPU memory directly
# and never wait for a switch between contexts. (Asking FFmpeg for the device's primary context,
# which is the same context, fails: it insists on scheduling flags that differ from PyTorch's.)
_JOIN_CURRENT_CONTEXT = {"primary_ctx": "0", "current_ctx": "1"}


def _cuda_index(device) -> int:
    import torch
    index = torch.device(device).index
    return torch.cuda.current_device() if index is None else index


@contextmanager
def _torch_context(device):
    import torch
    with torch.cuda.device(_cuda_index(device)):
        torch.zeros(1, device=device)  # creates the context if nothing has used the GPU yet
        yield


class YuvToRgb:
    """8-bit 4:2:0 Y'CbCr on the GPU -> uint8 RGB [3, height, width], in FFmpeg's whole-number
    arithmetic (`ffmpeg_terms`), so that the frames are the ones FFmpeg's own converter gives, to
    the bit. One kernel of the plugin library when that is built, a few PyTorch operations
    otherwise; the two give the same values."""

    def __init__(self, height: int, width: int, colors: ColorInfo, device):
        from matanyone_e_trt import plugin
        self.terms = colors.ffmpeg_terms()
        self._kernel = None
        kernels = plugin.image_kernels()
        if kernels is not None and height % 2 == 0 and width % 2 == 0:
            self._kernel = (kernels["yuv_to_rgb"], plugin.YuvArgs(height=height, width=width))

    def __call__(self, y, u, v, target, terms=None) -> None:
        """y: uint8 [H, W]; u, v: uint8 [H/2, W/2]; views with padded rows or with the two chroma
        planes interleaved are fine. Queues the conversion into `target` on torch's current stream.
        `terms`: other numbers than the video's own, for a frame with a description of its own."""
        import ctypes
        import torch
        cy, oy, vr, ug, vg, ub = terms or self.terms
        if self._kernel is not None and y.stride(1) == 1 and u.stride() == v.stride() and target.is_contiguous():
            function, args = self._kernel
            args.y, args.y_stride = y.data_ptr(), y.stride(0)
            args.u, args.v, args.uv_stride, args.uv_step = u.data_ptr(), v.data_ptr(), u.stride(0), u.stride(1)
            args.rgb = target.data_ptr()
            args.y_coeff, args.y_offset, args.vr_coeff, args.ug_coeff, args.vg_coeff, args.ub_coeff = cy, oy, vr, ug, vg, ub
            error = function(ctypes.byref(args), torch.cuda.current_stream(target.device).cuda_stream)
            if error:
                raise RuntimeError(f"the colour conversion kernel failed with CUDA error {error}")
            return
        luma = ((y.to(torch.int32) << 3) - oy) * cy >> 16
        cb, cr = (u.to(torch.int32) << 3) - 1024, (v.to(torch.int32) << 3) - 1024
        chroma = torch.stack([cr * vr >> 16, (cb * ug >> 16) + (cr * vg >> 16), cb * ub >> 16])
        chroma = chroma.repeat_interleave(2, dim=1).repeat_interleave(2, dim=2)
        target.copy_((luma[None] + chroma).clamp_(0, 255).to(torch.uint8))


class FrameReader:
    """Decodes a video file or a folder of images on a background thread and hands the frames
    over in GPU memory.

    With `hardware`, video goes to the GPU's own decoder when that can take it (8-bit 4:2:0
    H.264, HEVC, VP8, VP9 or AV1): the frames then never pass through the CPU, and the decoder
    shares PyTorch's CUDA context, so nothing waits for a context switch either. Otherwise FFmpeg
    decodes on the CPU. In both cases the decoded Y'CbCr is turned into RGB on the GPU, in the whole-number
    arithmetic of FFmpeg's own converter: the frames are then, to the bit, the ones `iter_frames`
    and the official script get, and the mattes need them to be (see `ffmpeg_terms`). Opening a
    file checks that the arithmetic reproduces the installed FFmpeg (`matches_ffmpeg`); where it
    does not, FFmpeg converts on the CPU. Sources that are not 8-bit 4:2:0, frames of an odd size
    and image folders arrive as RGB from the CPU as well.

    Iterating yields the frames as CUDA tensors in the layout they were decoded to, from a small
    ring: a frame stays valid until `held` more have been read (two, unless told otherwise).
    `to_rgb` writes one as RGB planes.
    Attributes: `width`, `height`, `fps`, `num_frames` (None if unknown), `colors`, `decoded_on`
    ('GPU' or 'CPU') and, when the hardware decoder was wanted but could not be used,
    `hardware_error`.
    """

    def __init__(self, path: str, device="cuda", max_frames: Optional[int] = None, depth: int = 3,
                 hardware: bool = True, held: int = 2):
        import queue
        import threading
        import torch
        width, height, self.fps, self.num_frames = probe(path)
        if max_frames is not None:
            self.num_frames = max_frames if self.num_frames is None else min(self.num_frames, max_frames)
        self.width, self.height, self.device = width, height, torch.device(device)
        self.colors = probe_colors(path)
        self.hardware_error = None
        source = None
        # Frames that are full range by their pixel format alone (yuvj420p) rather than by a tag.
        self._jpeg = self.colors.full_range and self.colors.color_range != 2
        # (Checked at the video's own width; a frame of odd width is converted by FFmpeg anyway.)
        self._own_way = os.path.isdir(path) or matches_ffmpeg(self.colors.colorspace, self.colors.color_range, self._jpeg,
                                                              width if width % 2 == 0 else 512) is not False
        if hardware and not os.path.isdir(path):
            if not self._own_way:
                self.hardware_error = ("this FFmpeg converts colours in another way than the conversion on the GPU "
                                       "reproduces, so FFmpeg converts")
            else:
                try:
                    source = self._hardware(path, max_frames)
                except GpuVideoUnavailable as error:
                    self.hardware_error = str(error)
        self.decoded_on = "GPU" if source is not None else "CPU"
        self.layout, shape, produce = source if source is not None else self._software(path, max_frames)
        self._frame_terms = {}  # by a frame's address in GPU memory: its own numbers, if it has any
        if self.layout != "rgb":
            self._convert = YuvToRgb(height, width, self.colors, device)
        # The consumer may still be reading the `held` frames it took last, `depth` more can be
        # waiting, and the next one is written before there is room for it.
        ring = [torch.empty(shape, dtype=torch.uint8, device=device) for _ in range(depth + 1 + held)]
        self._queue = queue.Queue(maxsize=depth)
        self._error = None
        self._stop = threading.Event()
        self._done = False

        def hand_over(item) -> bool:
            while not self._stop.is_set():
                try:
                    self._queue.put(item, timeout=0.1)
                    return True
                except queue.Full:
                    pass
            return False

        def work():
            frames = produce(ring)
            try:
                for frame in frames:
                    if not hand_over(frame):
                        return
            except Exception as error:  # re-raised on the consuming thread
                self._error = error
            finally:
                frames.close()  # lets the source close its file
                self._done = True
                hand_over(None)  # the end: the consumer need not wait to find out

        self._thread = threading.Thread(target=work, name="frame-reader", daemon=True)
        self._thread.start()

    def _hardware(self, path: str, max_frames: Optional[int]):
        """(layout, ring shape, frame source) for the GPU's decoder, or `GpuVideoUnavailable`."""
        import torch
        height, width, device = self.height, self.width, self.device

        class Surface:
            """One plane of a decoded frame as PyTorch takes it without a copy: its address in
            GPU memory, with the frame held for as long as a tensor looks at it."""

            def __init__(self, frame, plane, shape, strides):
                self.frame = frame
                self.__cuda_array_interface__ = {"shape": shape, "strides": strides, "typestr": "|u1", "version": 2,
                                                 "data": (int(plane.buffer_ptr), False)}

        def planes(frame):
            """Zero-copy views of the decoder's surface (they keep it alive): luma [H, W] and
            chroma [H/2, W/2, 2], with the decoder's row padding as strides.

            Made from the planes' addresses. PyAV can also export a plane through DLPack, which
            gives the same views in PyAV 19.0 and raises for a decoded frame in 19.1."""
            if len(frame.planes) != 2:
                raise GpuVideoUnavailable("only 8-bit 4:2:0 video is decoded on the GPU")
            luma, chroma = frame.planes
            if (min(luma.line_size, chroma.line_size) < width or luma.buffer_size < luma.line_size * height
                    or chroma.buffer_size < chroma.line_size * (height // 2)):
                raise GpuVideoUnavailable(f"the decoder's surface is not NV12 at {width}x{height}")
            y = torch.as_tensor(Surface(frame, luma, (height, width), (luma.line_size, 1)), device=device)
            uv = torch.as_tensor(Surface(frame, chroma, (height // 2, width // 2, 2), (chroma.line_size, 2, 1)), device=device)
            return y, uv

        container = None
        try:
            import av
            from av.codec.hwaccel import HWAccel
            if width % 2 or height % 2:
                raise GpuVideoUnavailable(f"odd frame size {width}x{height}")
            with av.open(path) as plain:  # (the decoder's surface would not say: 10 bits have two planes as well)
                if str(plain.streams.video[0].codec_context.pix_fmt) not in ("yuv420p", "yuvj420p"):
                    raise GpuVideoUnavailable("only 8-bit 4:2:0 video is decoded on the GPU")
                codec = plain.streams.video[0].codec_context.codec
                kind, preferred = codec.canonical_name, codec.name
            if kind not in _SAME_ON_EVERY_DECODER:
                raise GpuVideoUnavailable(f"the standard of this format ({kind}) lets decoders differ in the last "
                                          f"bits, and the GPU's frames are not FFmpeg's")
            with _torch_context(device):
                hwaccel = HWAccel("cuda", allow_software_fallback=True, is_hw_owned=True, options=_JOIN_CURRENT_CONTEXT)
                container = av.open(path, hwaccel=hwaccel)
                stream = container.streams.video[0]
                if preferred == kind:
                    frames = container.decode(stream)
                else:
                    # FFmpeg prefers another library's decoder for this format (libdav1d for AV1),
                    # and that one only runs on the CPU. FFmpeg's own decoder can hand the work
                    # to the GPU; it has to be told the size and format the file announces.
                    context = av.CodecContext.create(kind, "r", hwaccel=hwaccel)
                    announced = stream.codec_context
                    context.width, context.height, context.pix_fmt = announced.width, announced.height, announced.pix_fmt
                    if announced.extradata:
                        context.extradata = announced.extradata
                    frames = (frame for packet in container.demux(stream) for frame in context.decode(packet))
                pending = [next(frames)]
                if pending[0].format.name != "cuda":
                    raise GpuVideoUnavailable("the GPU has no decoder for this video")
                planes(pending[0])
        except Exception as error:
            if container is not None:
                container.close()
            if isinstance(error, GpuVideoUnavailable):
                raise
            raise GpuVideoUnavailable(f"{type(error).__name__}: {error}") from None

        def produce(ring):
            # The decoder finishes writing a surface on the context's default stream, without
            # waiting for it. Copying on that same stream is what puts the copy behind it: on a
            # stream of its own it would now and then read a surface that is still being written.
            default = torch.cuda.default_stream(device)
            try:
                frame, i = pending.pop(), 0
                while frame is not None and (max_frames is None or i < max_frames):
                    slot = ring[i % len(ring)]
                    y, uv = planes(frame)
                    with GATE.encoder_call():  # default stream + NVDEC conflict with CUDA graph capture
                        with torch.cuda.stream(default):
                            slot[:height].copy_(y)
                            slot[height:].view(height // 2, width // 2, 2).copy_(uv)
                        default.synchronize()
                    self._note_terms(slot, frame)
                    del y, uv, frame  # the surface goes back to the decoder, which has few of them
                    yield slot
                    with GATE.encoder_call():
                        frame, i = next(frames, None), i + 1
            finally:
                container.close()

        return "nv12", (height * 3 // 2, width), produce

    def _software(self, path: str, max_frames: Optional[int]):
        """(layout, ring shape, frame source) for decoding on the CPU."""
        import torch
        height, width, device = self.height, self.width, self.device
        planar = ("yuv420p", "yuvj420p")
        if not os.path.isdir(path) and width % 2 == 0 and height % 2 == 0 and self._own_way:
            import av
            with av.open(path) as container:
                pix_fmt = str(container.streams.video[0].codec_context.pix_fmt)
        else:
            pix_fmt = None

        def upload(pinned, slot, stream):
            with torch.cuda.stream(stream):
                slot.copy_(pinned, non_blocking=True)
            stream.synchronize()
            return slot

        def produce_planar(ring):
            import av
            stream = torch.cuda.Stream(device=device)
            pinned = torch.empty(height * width * 3 // 2, dtype=torch.uint8).pin_memory()
            flat = pinned.numpy()
            with av.open(path) as container:
                video = container.streams.video[0]
                video.codec_context.thread_type = "AUTO"  # frame threads as well as slice threads
                for i, frame in enumerate(container.decode(video)):
                    if max_frames is not None and i >= max_frames:
                        return
                    if frame.format.name not in planar or (frame.width, frame.height) != (width, height):
                        raise ValueError(f"frame {i} is {frame.format.name} {frame.width}x{frame.height}, "
                                         f"expected {pix_fmt} {width}x{height}")
                    start = 0
                    for plane in frame.planes:  # NumPy copies without holding Python's global lock
                        size = plane.width * plane.height
                        rows = np.frombuffer(plane, np.uint8).reshape(-1, plane.line_size)
                        flat[start:start + size].reshape(plane.height, plane.width)[...] = rows[:plane.height, :plane.width]
                        start += size
                    self._note_terms(ring[i % len(ring)], frame)
                    yield upload(pinned, ring[i % len(ring)], stream)

        def produce_rgb(ring):
            stream = torch.cuda.Stream(device=device)
            pinned = torch.empty((height, width, 3), dtype=torch.uint8).pin_memory()
            for i, array in enumerate(iter_frames(path, max_frames)):
                if array.shape != (height, width, 3):
                    raise ValueError(f"frame {i} is {array.shape[1]}x{array.shape[0]}, expected {width}x{height}")
                pinned.numpy()[...] = array
                yield upload(pinned, ring[i % len(ring)], stream)

        if pix_fmt in planar:
            return "i420", (height * width * 3 // 2,), produce_planar
        return "rgb", (height, width, 3), produce_rgb

    def _note_terms(self, slot, frame) -> None:
        """On the decoding thread: FFmpeg converts every frame by the frame's own colour tags, so
        a frame that carries other tags than the video announced takes the numbers that go with
        them. (Nearly every video keeps one description from start to end.)"""
        terms = ffmpeg_terms(int(frame.colorspace or 2), self._jpeg or int(frame.color_range or 0) == 2)
        self._frame_terms[slot.data_ptr()] = None if terms == self._convert.terms else terms

    def to_rgb(self, frame, target) -> None:
        """Queues the conversion of a frame from this reader into `target`, uint8 RGB
        [3, height, width], on torch's current stream."""
        h, w = self.height, self.width
        if self.layout == "rgb":  # [H, W, 3]
            target.copy_(frame.permute(2, 0, 1))
            return
        terms = self._frame_terms.get(frame.data_ptr())
        if self.layout == "nv12":  # the luma rows, then the rows of interleaved chroma
            chroma = frame[h:].view(h // 2, w // 2, 2)
            self._convert(frame[:h], chroma[..., 0], chroma[..., 1], target, terms)
        else:  # i420: a luma plane, then two chroma planes at half size
            n = h * w
            self._convert(frame[:n].view(h, w), frame[n:n + n // 4].view(h // 2, w // 2),
                          frame[n + n // 4:].view(h // 2, w // 2), target, terms)

    def __iter__(self):
        import queue
        while True:
            try:
                frame = self._queue.get(timeout=0.05)
            except queue.Empty:
                if self._done and self._queue.empty():
                    break
                continue
            if frame is None:  # the end of the source
                break
            yield frame
        if self._error is not None:
            raise self._error

    def close(self) -> None:
        self._stop.set()
        self._thread.join()


def pick_video_codec(preference: str = "auto") -> str:
    """'auto' -> the GPU's H.264 encoder when this GPU and PyAV build offer it, else libx264."""
    if preference != "auto":
        return preference
    from fractions import Fraction
    import av
    try:
        context = av.CodecContext.create("h264_nvenc", "w")
        context.width, context.height, context.pix_fmt = 256, 256, "yuv420p"
        context.time_base = Fraction(1, 30)
        context.open()
        return "h264_nvenc"
    except Exception:
        return "libx264"


def fill_yuv420p(frame, array: np.ndarray) -> None:
    """Copies an array in PyAV's yuv420p layout (see `VideoWriter.write`) into a PyAV frame.

    `av.VideoFrame.from_ndarray` does the same but holds Python's global lock for all of it (it
    goes through a bytes object and copies row by row), which stalls the thread driving the GPU
    for milliseconds per frame. NumPy releases the lock while it copies.
    """
    flat = array.reshape(-1)
    start = 0
    for plane in frame.planes:
        size = plane.width * plane.height
        target = np.frombuffer(plane, np.uint8).reshape(-1, plane.line_size)
        target[:plane.height, :plane.width] = flat[start:start + size].reshape(plane.height, plane.width)
        start += size


def _set_time_base(stream, time_base) -> None:
    """Frame times in another unit than one frame, for the encoder and for the file: a recording
    whose frames come at uneven intervals."""
    if time_base is not None:
        stream.time_base = time_base
        stream.codec_context.time_base = time_base


class VideoWriter:
    """Encodes yuv420p frames on a background thread.

    `write` takes a uint8 array of shape [height * 3 // 2, width]: the Y plane followed by the
    quarter-size U and V planes, which is PyAV's layout for yuv420p. The array must stay untouched
    until `depth` further frames have been written.

    Frames are `1 / fps` apart. For frames with times of their own, give `time_base` (the unit,
    a fraction of a second) and each frame's time in that unit as `pts`: for every frame, in
    rising order.
    """

    def __init__(self, path: str, width: int, height: int, fps: float, codec: str = "libx264", quality: int = 16,
                 depth: int = 8, colors: ColorInfo = ColorInfo(), time_base=None):
        import queue
        import threading
        from fractions import Fraction
        import av
        if width % 2 or height % 2:
            raise ValueError(f"4:2:0 video needs an even width and height, got {width}x{height}")
        self.depth = depth
        self._container = av.open(str(path), mode="w")
        stream = self._container.add_stream(codec, rate=Fraction(fps).limit_denominator(1001))
        context = stream.codec_context
        context.width, context.height, context.pix_fmt = width, height, "yuv420p"
        _set_time_base(stream, time_base)
        if codec.endswith("_nvenc"):
            context.options = {"preset": "p5", "tune": "hq", "rc": "vbr", "cq": str(quality + 3), "b": "0"}
        else:
            context.options = {"preset": "medium", "crf": str(quality)}
        colors.tag(stream)
        self._stream = stream
        self._queue = queue.Queue(maxsize=depth)
        self._error = None

        def work():
            while True:
                item = self._queue.get()
                if item is None:
                    break
                if self._error is not None:
                    continue  # keep draining so the producer never blocks
                try:
                    array, pts = item
                    frame = av.VideoFrame(width, height, "yuv420p")
                    fill_yuv420p(frame, array)
                    if pts is not None:
                        frame.pts = pts  # (PyAV numbers the frames that come without one)
                    for packet in stream.encode(frame):
                        self._container.mux(packet)
                except Exception as error:
                    self._error = error

        self._thread = threading.Thread(target=work, name="video-writer", daemon=True)
        self._thread.start()

    def write(self, yuv420p: np.ndarray, pts: Optional[int] = None) -> None:
        if self._error is not None:
            raise self._error
        self._queue.put((yuv420p, pts))

    def close(self) -> None:
        self._queue.put(None)
        self._thread.join()
        try:
            if self._error is None:
                for packet in self._stream.encode():
                    self._container.mux(packet)
        finally:
            self._container.close()
        if self._error is not None:
            raise self._error


# ---- encoding on the GPU's video encoder from GPU memory ----------------------------------------
class GpuVideoWriter:
    """`VideoWriter` on the GPU's hardware encoder, fed with frames that are already on the GPU.

    `write` takes an NV12 image as one uint8 CUDA tensor [height * 3 / 2, width]: the luma rows
    followed by the rows of interleaved chroma. (The encoder is given a single address per frame
    and expects the chroma right behind the luma.) It reads the image later and straight from
    that memory, so the contents have to be final (the stream that wrote them synchronised) and
    must not change afterwards: pass a new tensor for every frame. `time_base` and `pts` as for
    `VideoWriter`.
    """

    # The encoder's settings, next to the quality ("cq"). "delay": by default FFmpeg's encoder
    # hands out its first packet only when it holds 15 frames, and every frame it holds is GPU
    # memory of ours (30 full frames for the two outputs). With 0 it holds what its B-frames
    # need: the same files byte for byte, at the same speed.
    OPTIONS = {"preset": "p5", "tune": "hq", "rc": "vbr", "b": "0", "delay": "0"}

    def __init__(self, path, width: int, height: int, fps: float, codec: str = "h264_nvenc", quality: int = 16,
                 depth: int = 8, colors: ColorInfo = ColorInfo(), device="cuda", time_base=None):
        import queue
        import threading
        from fractions import Fraction
        import torch
        if width % 2 or height % 2:
            raise GpuVideoUnavailable(f"video encoders need even dimensions, got {width}x{height}")
        self._height, self._count = height, 0
        self._container = None
        try:
            import av
            from av.video.frame import CudaContext
            to_memory = hasattr(path, "write")
            self._container = av.open(path if to_memory else str(path), mode="w", format="mp4" if to_memory else None)
            stream = self._container.add_stream(codec, rate=Fraction(fps).limit_denominator(1001))
            context = stream.codec_context
            context.width, context.height, context.pix_fmt = width, height, "cuda"
            _set_time_base(stream, time_base)
            context.options = {**self.OPTIONS, "cq": str(quality + 3)}
            colors.tag(stream)
            self._cuda = CudaContext(device_id=_cuda_index(device), primary_ctx=False, current_ctx=True)
            with _torch_context(device):
                # FFmpeg joins the current context the first time `_cuda` is used: here, not on the
                # encoding thread. (This frame is never encoded.)
                blank = torch.empty((height * 3 // 2, width), dtype=torch.uint8, device=device)
                self._frame(blank)
        except Exception as error:
            if self._container is not None:
                self._container.close()
            raise GpuVideoUnavailable(f"{type(error).__name__}: {error}") from None
        self._stream = stream
        self._queue = queue.Queue(maxsize=depth)
        self._error = None

        def work():
            while True:
                item = self._queue.get()
                if item is None:
                    break
                if self._error is not None:
                    continue  # keep draining so the producer never blocks
                try:
                    image, pts = item
                    frame = self._frame(image)
                    # In units of one frame unless the caller has its own; frames made from GPU memory get none.
                    frame.pts = self._count if pts is None else pts
                    self._count += 1
                    del image, item
                    with GATE.encoder_call():  # not while a CUDA graph is being recorded
                        packets = self._stream.encode(frame)
                    for packet in packets:
                        self._container.mux(packet)
                except Exception as error:
                    self._error = error

        self._thread = threading.Thread(target=work, name="gpu-video-writer", daemon=True)
        self._thread.start()

    def _frame(self, image):
        import av
        h = self._height
        return av.VideoFrame.from_dlpack([image[:h], image[h:]], format="nv12", cuda_context=self._cuda)

    def write(self, image, pts: Optional[int] = None) -> None:
        if self._error is not None:
            raise self._error
        self._queue.put((image, pts))

    def close(self) -> None:
        self._queue.put(None)
        self._thread.join()
        try:
            # (Without a frame there is nothing to flush, and no encoder: it is opened with the
            # first frame, which tells it where its frames live. No file is written then.)
            if self._error is None and self._count:
                with GATE.encoder_call():
                    packets = self._stream.encode()
                for packet in packets:
                    self._container.mux(packet)
        finally:
            self._container.close()
        if self._error is not None:
            raise self._error

    @staticmethod
    def check(codec: str = "h264_nvenc", device="cuda") -> None:
        """Encodes two small frames into memory; raises `GpuVideoUnavailable` if that fails (no
        such encoder on this GPU, a PyAV build without it, too many encoding sessions, ...)."""
        import io
        import torch
        try:
            writer = GpuVideoWriter(io.BytesIO(), 256, 256, 30.0, codec, device=device)
            for _ in range(2):
                image = torch.full((384, 256), 128, dtype=torch.uint8, device=device)
                torch.cuda.synchronize(device)
                writer.write(image)
            writer.close()
        except GpuVideoUnavailable:
            raise
        except Exception as error:
            raise GpuVideoUnavailable(f"{type(error).__name__}: {error}") from None
