"""Matte a live video source with the TensorRT engines, frame by frame as the frames arrive.

    python -m matanyone_e_trt.live --camera 0 --mask auto --show
    python -m matanyone_e_trt.live -i clip.mp4 -m first_frame_mask.png --record results

The first form takes a webcam, finds the people in its first frame for the starting mask and
shows the subject on a green screen in a window. The second plays a file at its own frame rate,
the way a camera would deliver it, which is how this was developed and measured.

A live source is handled differently from a file. Only the newest frame is ever worked on (a
frame that arrives while the previous one is still busy replaces any that is waiting), and each
frame's matte is handed over as soon as it exists: what the GPU still has to do for the
following frame is done while waiting for that frame to arrive. If the frame is there first,
its encoder starts at once, alongside that remaining work instead of behind it.
"""
import argparse
import collections
import ctypes
import math
import os
import threading
import time
from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path
from typing import Callable, Optional, Sequence, Tuple, Union

import cv2
import numpy as np
import torch
import torch.nn.functional as F

from matanyone_e_trt import plugin
from matanyone_e_trt.pipeline import MattingPipeline
from matanyone_e_trt.project import add_precision_arguments, list_models, load_geometry, model_dir, precision_choice
from matanyone_e_trt.upstream import CHECKPOINT
from matanyone_e_trt.video_io import ColorInfo, clean_mask, load_mask, probe

GREEN = (120, 255, 155)  # upstream's green-screen colour (RGB)


class _Latest:
    """Passes frames from a producer thread to one consumer through a few page-locked buffers.

    The consumer always gets the newest frame; one that was not taken before the next arrived
    is dropped and counted. With `lossless`, the producer waits for each frame to be taken
    instead (a file read as fast as it can be matted).

    A consumer that waits for a frame can leave a function with `take`, which the producer then
    calls with the frame the moment it has it, before the consumer has even been woken: the
    place to start the frame's work on the GPU from. A frame started like that is not dropped
    for a newer one; `take` returns it first."""

    PENDING = object()  # what `take` returns when it was given a time limit and no frame came

    def __init__(self, shape: tuple, lossless: bool = False, slots: int = 4):
        self._buffers = [torch.empty(shape, dtype=torch.uint8).pin_memory() for _ in range(slots)]
        self._condition = threading.Condition()
        self._latest = None  # (slot, capture time, index): published, not taken yet
        self._entered = None  # the same for a frame whose work was started on arrival
        self._on_arrival = None  # the waiting consumer's function for the next frame
        self._held = None  # the slot the consumer is reading
        self._lossless = lossless
        self._ended = False
        self.error = None
        self.dropped = 0
        self.stopped = threading.Event()

    @property
    def buffers(self) -> list:
        """The page-locked tensors that frames arrive in; `take` returns one of these."""
        return list(self._buffers)

    def buffer(self, keep: Optional[int] = None):
        """For the producer: (slot, array) to write the next frame into, or None once stopped.
        `keep` is a slot to leave alone: the frame published last, for a producer that compares
        the next one with it. (That frame is waiting or with the consumer, so a slot is free.)"""
        with self._condition:
            while (self._lossless and (self._latest is not None or self._entered is not None)
                   and not self.stopped.is_set()):
                self._condition.wait(0.05)
            if self.stopped.is_set():
                return None
            taken = {self._held, keep} | {pending[0] for pending in (self._latest, self._entered) if pending is not None}
            slot = next(i for i in range(len(self._buffers)) if i not in taken)
        return slot, self._buffers[slot].numpy()

    def tensor(self, slot: int) -> torch.Tensor:
        """The page-locked tensor behind a slot that `buffer` gave out."""
        return self._buffers[slot]

    def publish(self, slot: int, captured: float, index: int) -> None:
        with self._condition:
            on_arrival, self._on_arrival = self._on_arrival, None
            if (on_arrival is not None and self._latest is None and self._entered is None
                    and on_arrival(self._buffers[slot])):
                self._entered = (slot, captured, index)
            else:
                if self._latest is not None:
                    self.dropped += 1
                self._latest = (slot, captured, index)
            self._condition.notify_all()

    def end(self, error: Optional[BaseException] = None) -> None:
        with self._condition:
            self._ended, self.error = True, error
            self._condition.notify_all()

    def take(self, timeout: Optional[float] = None, on_arrival: Optional[Callable] = None):
        """For the consumer: (page-locked uint8 tensor, capture time, frame index, started) of the
        newest frame, waiting for one; None when the source has ended. The tensor stays valid
        until the next call. With `timeout` (seconds) it waits no longer than that and returns
        `PENDING` if no frame came.

        While this waits, a frame that arrives is handed to `on_arrival(tensor) -> bool` on the
        producer's thread first; if that returns True, the frame comes back with `started` set."""
        deadline = None if timeout is None else time.perf_counter() + timeout
        with self._condition:
            try:
                while (self._latest is None and self._entered is None and not self._ended
                       and not self.stopped.is_set()):
                    left = 0.05 if deadline is None else deadline - time.perf_counter()
                    if left <= 0:
                        return self.PENDING
                    self._on_arrival = on_arrival
                    self._condition.wait(min(left, 0.05))
            finally:
                self._on_arrival = None
            started = self._entered is not None
            if started:
                (slot, captured, index), self._entered = self._entered, None
            elif self._latest is not None:
                (slot, captured, index), self._latest = self._latest, None
            else:
                if self.error is not None:
                    raise self.error
                return None
            self._held = slot
            self._condition.notify_all()
        return self._buffers[slot], captured, index, started


# Frame rates that cameras run at: a measured rate close to one of these is that one.
COMMON_RATES = (5, 7.5, 10, 12, 12.5, 15, 20, 24, 25, 30, 48, 50, 60, 72, 75, 90, 100, 120, 144, 240)


def _same(a: np.ndarray, b: np.ndarray) -> bool:
    """Check a short contiguous strip first. The centre usually has sensor noise
    even with letterboxing. Only an exact match can suppress a frame."""
    if a.shape != b.shape or a.ndim != 3 or a.shape[0] == 0 or a.shape[1] < 32:
        return bool(np.array_equal(a, b))
    y, x = a.shape[0] // 2, max(0, a.shape[1] // 2 - 16)
    if a[y, x:x + 32].tobytes() != b[y, x:x + 32].tobytes():
        return False
    return bool((a[::16, ::16] == b[::16, ::16]).all()) and bool(np.array_equal(a, b))


class CameraSource:
    """A capture device (webcam) through OpenCV: frames arrive as BGR in CPU memory.

    `camera` is OpenCV's device index or a device path/URL. The size and rate asked for are
    requests; `width`, `height` and `fps` say what the device delivers. Without a size, a
    device whose own size is none of `sizes` (the sizes that engines exist for) is asked for
    each of them in turn until it delivers one of them; if it delivers none, it stays at its
    own size.

    A device that is asked for a size it does not have delivers another, and that session
    with it may be dead from then on: a phone used as a webcam gave one more frame and then
    nothing, in most tries. So such a session is never kept. The device is opened again and
    asked for the size it answered with.

    `fps` is measured while the device is opened, as the rate at which new pictures arrive:
    drivers report rates that they do not keep, or none at all (`reported_fps`: what this one
    says). `delivered_fps` is the same over the whole time since.

    A device may hand a picture out more than once. Virtual cameras that pass on a phone's or
    a program's picture do, when they are read faster than their source produces. A frame that
    is byte for byte the one before is not passed on, and `repeats` counts them: there is
    nothing new in it to matte, and matting it would keep the next new picture waiting. A
    device whose picture stands still (paused, covered, a still image) therefore delivers
    nothing until it moves again; `still` says that it stood still while the rate was measured.

    A video file in place of a device is an emulated camera (`emulated`), for trying the
    camera's path without one: OpenCV reads it as it reads a device, its frames are released
    at the file's frame rate whether or not anyone is ready for them, and it starts over at
    its end."""
    bgr = True
    num_frames = None
    still = False
    timed_by_arrival = True  # a frame's time is the moment it arrived (a file's frames have numbers)

    def __init__(self, camera: Union[int, str] = 0, width: Optional[int] = None, height: Optional[int] = None,
                 fps: Optional[float] = None, mjpeg: bool = True, sizes: Sequence[Tuple[int, int]] = ()):
        self.emulated = isinstance(camera, str) and Path(camera).is_file()
        self.repeats = 0
        self._delivered = (0, 0.0, 0.0)  # new pictures so far, when the first came, when the last
        self._camera, self._rate_asked, self._mjpeg, self._capture = camera, fps, mjpeg, None
        first = self._open(width, height)
        if first is not None and not self.emulated:
            got, sizes = (first.shape[1], first.shape[0]), [tuple(size) for size in sizes]
            if width or height:
                if (width and got[0] != width) or (height and got[1] != height):
                    first = self._open(*got)  # it has no such size: a session at the size it gave instead
            elif sizes and got not in sizes:
                first = self._search(sizes)
        if first is None:
            self._capture.release()
            raise RuntimeError(f"camera {camera!r} delivers no frames")
        self.height, self.width = first.shape[:2]
        reported = float(self._capture.get(cv2.CAP_PROP_FPS) or 0.0)
        self.reported_fps = reported if math.isfinite(reported) and 0.0 < reported <= 1000.0 else None
        if self.emulated:  # the frame that was read to learn the size is the first one delivered, too
            self.fps = self.reported_fps or 30.0
            self._capture.set(cv2.CAP_PROP_POS_FRAMES, 0)
        else:
            measured = self._measure(first)
            self.still = measured is None  # its picture did not change meanwhile: paused, covered, a still image
            self.fps = measured or self.reported_fps or float(fps or 30.0)
        self.frames = _Latest((self.height, self.width, 3))
        self._thread = threading.Thread(target=self._work, name="camera", daemon=True)
        self._thread.start()

    def _open(self, width: Optional[int] = None, height: Optional[int] = None) -> Optional[np.ndarray]:
        """A new session with the device, asked for this size (or left at its own): the first
        frame it delivers, None if it delivers none."""
        if self._capture is not None:
            self._capture.release()
        self._capture = cv2.VideoCapture(self._camera)
        if not self._capture.isOpened():
            raise RuntimeError(f"cannot open camera {self._camera!r}")
        if not self.emulated:
            if self._mjpeg:  # most webcams only reach their full size and rate with compressed transfer
                self._capture.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
            for prop, value in ((cv2.CAP_PROP_FRAME_WIDTH, width), (cv2.CAP_PROP_FRAME_HEIGHT, height),
                                (cv2.CAP_PROP_FPS, self._rate_asked)):
                if value:
                    self._capture.set(prop, value)
            self._capture.set(cv2.CAP_PROP_BUFFERSIZE, 1)  # no queue of old frames inside the driver
        ok, frame = self._capture.read()
        return frame if ok else None

    def _search(self, sizes: list) -> Optional[np.ndarray]:
        """Asks the device for each of `sizes`, in a session of its own each time, until it
        delivers one of them (which need not be the one it was asked for). Returns the first
        frame of a session that was asked for exactly the size it delivers; if the device
        delivers none of `sizes`, of a session at its own size."""
        for wanted in sizes:
            frame = self._open(*wanted)
            got = None if frame is None else (frame.shape[1], frame.shape[0])
            if got in sizes:
                return frame if got == wanted else self._open(*got)
        return self._open()

    def _measure(self, first: np.ndarray, seconds: float = 0.5, least: int = 6, limit: float = 1.5) -> Optional[float]:
        """The rate at which new pictures arrive, counted over `seconds` (longer, up to `limit`,
        until `least` have come): a common rate if it is within 8% of one. None if too few came.

        The tolerance is for devices that do not deliver evenly. A virtual camera on Windows
        hands its pictures out on the system's 64 Hz clock: 60 per second come 15.6 ms apart
        with a beat left out now and then, and half a second holds 28 to 32 of them."""
        last, times = first, []
        begin = time.perf_counter()
        while True:
            ok, frame = self._capture.read()
            now = time.perf_counter()
            if not ok:
                break
            if not _same(frame, last):
                times.append(now)
                last = frame
            if now - begin >= (seconds if len(times) >= least else limit):
                break
        if len(times) < 3:
            return None
        rate = (len(times) - 1) / (times[-1] - times[0])
        nearest = min(COMMON_RATES, key=lambda common: abs(common - rate))
        return float(nearest) if abs(nearest - rate) <= 0.08 * nearest else round(rate, 2)

    @property
    def delivered_fps(self) -> Optional[float]:
        """New pictures per second since the source started; None before the second one."""
        count, first, last = self._delivered
        return (count - 1) / (last - first) if count > 1 and last > first else None

    def _work(self) -> None:
        index, start = 0, None
        last, last_slot = None, None  # the frame published before this one, and where it is
        try:
            while True:
                target = self.frames.buffer(keep=last_slot)
                if target is None:
                    break
                slot, array = target
                ok, frame = self._capture.read(array)
                if self.emulated:
                    if not ok:  # the file's end: a camera has none
                        self._capture.set(cv2.CAP_PROP_POS_FRAMES, 0)
                        ok, frame = self._capture.read(array)
                    # A camera's read returns when the frame has been exposed: wait for that moment.
                    now = time.perf_counter()
                    start = now if start is None else start
                    due = start + index / self.fps
                    if due > now:
                        time.sleep(due - now)
                captured = time.perf_counter()
                if not ok:
                    break
                if frame is not array:
                    if frame.shape != array.shape:
                        raise RuntimeError(f"the camera changed its frame size to {frame.shape[1]}x{frame.shape[0]}")
                    np.copyto(array, frame)
                if not self.emulated:  # (a file's frames are all its own, equal or not)
                    if last is not None and _same(array, last):
                        self.repeats += 1
                        continue
                    last, last_slot = array, slot
                self._delivered = (index + 1, captured if index == 0 else self._delivered[1], captured)
                self.frames.publish(slot, captured, index)
                index += 1
            self.frames.end()
        except BaseException as error:
            self.frames.end(error)

    def close(self) -> None:
        self.frames.stopped.set()
        self._thread.join()
        self._capture.release()


class FileSource:
    """A video file, or anything else FFmpeg opens, delivered as RGB in CPU memory.

    With `realtime` its frames are released at the file's frame rate (times `speed`), whether or
    not anyone is ready for them, which is what a camera does. Without it every frame is
    delivered, as fast as it is taken."""
    bgr = False

    def __init__(self, path: str, realtime: bool = True, speed: float = 1.0, loop: bool = False,
                 max_frames: Optional[int] = None):
        self.path, self.realtime, self.loop, self.max_frames = str(path), realtime, loop, max_frames
        self.width, self.height, fps, self.num_frames = probe(self.path)
        self.fps = fps * speed
        self.frames = _Latest((self.height, self.width, 3), lossless=not realtime)
        self._thread = threading.Thread(target=self._work, name="file-source", daemon=True)
        self._thread.start()

    def _work(self) -> None:
        import av
        index, start = 0, None
        try:
            while True:
                with av.open(self.path) as container:
                    stream = container.streams.video[0]
                    stream.codec_context.thread_type = "AUTO"
                    for frame in container.decode(stream):
                        if self.max_frames is not None and index >= self.max_frames:
                            return self.frames.end()
                        target = self.frames.buffer()
                        if target is None:
                            return self.frames.end()
                        slot, array = target
                        np.copyto(array, frame.to_ndarray(format="rgb24"))
                        if self.realtime:
                            now = time.perf_counter()
                            start = now if start is None else start
                            due = start + index / self.fps
                            if due > now:
                                time.sleep(due - now)
                        self.frames.publish(slot, time.perf_counter(), index)
                        index += 1
                if not self.loop:
                    return self.frames.end()
        except BaseException as error:
            self.frames.end(error)

    def close(self) -> None:
        self.frames.stopped.set()
        self._thread.join()


class MemorySource:
    """Frames held in memory (uint8 RGB arrays [H, W, 3]), released at exactly `fps` whether or
    not anyone is ready for them, played forwards and backwards without end. Without `fps` every
    frame is delivered, as fast as it is taken. For tests and timing: it costs the CPU nothing
    but a copy, so it keeps its rate at any frame size."""
    bgr = False
    num_frames = None

    def __init__(self, frames: Sequence[np.ndarray], fps: Optional[float] = None, nominal_fps: float = 30.0):
        self._frames = list(frames)
        self.height, self.width = self._frames[0].shape[:2]
        self.realtime = bool(fps)
        self.fps = float(fps) if fps else float(nominal_fps)
        self.frames = _Latest((self.height, self.width, 3), lossless=not self.realtime)
        self._thread = threading.Thread(target=self._work, name="memory-source", daemon=True)
        self._thread.start()

    def _work(self) -> None:
        index, start = 0, None
        period = max(1, 2 * (len(self._frames) - 1))
        try:
            while True:
                target = self.frames.buffer()
                if target is None:
                    return self.frames.end()
                slot, array = target
                at = index % period
                np.copyto(array, self._frames[min(at, period - at)])
                if self.realtime:
                    now = time.perf_counter()
                    start = now if start is None else start
                    due = start + index / self.fps
                    if due > now:
                        time.sleep(due - now)
                self.frames.publish(slot, time.perf_counter(), index)
                index += 1
        except BaseException as error:
            self.frames.end(error)

    def close(self) -> None:
        self.frames.stopped.set()
        self._thread.join()


class PersonMask:
    """A starting mask without a mask file: the people in the frame, found by torchvision's
    DeepLabV3 (MobileNetV3) segmentation network, whose weights (42 MB) are downloaded on first
    use, into the folder of the MatAnyone-E checkpoint. It runs once per start, in PyTorch.
    Returns None while the people it finds cover less than `min_fraction` of the frame."""

    def __init__(self, device, short_side: int = 520, r_dilate: int = 10, r_erode: int = 10,
                 min_fraction: float = 0.01):
        from torchvision.models.segmentation import DeepLabV3_MobileNet_V3_Large_Weights, deeplabv3_mobilenet_v3_large
        weights = DeepLabV3_MobileNet_V3_Large_Weights.DEFAULT
        # The weights go next to the MatAnyone-E checkpoint and not into PyTorch's shared cache, so
        # that everything this project downloads stays in its own folder.
        state = weights.get_state_dict(model_dir=str(CHECKPOINT.parent), progress=True, check_hash=True,
                                       weights_only=True)
        model = deeplabv3_mobilenet_v3_large(weights=None, weights_backbone=None, aux_loss=True,
                                             num_classes=len(weights.meta["categories"]))
        model.load_state_dict(state)
        self.model = model.eval().to(device)
        self.person = weights.meta["categories"].index("person")
        self.mean = torch.tensor((0.485, 0.456, 0.406), device=device).view(1, 3, 1, 1)
        self.std = torch.tensor((0.229, 0.224, 0.225), device=device).view(1, 3, 1, 1)
        self.short_side, self.kernels, self.min_fraction = short_side, (r_dilate, r_erode), min_fraction

    @torch.inference_mode()
    def __call__(self, image: torch.Tensor) -> Optional[torch.Tensor]:
        """image: uint8 RGB [1, 3, H, W] on the GPU -> mask [H, W] of zeros and ones, or None."""
        height, width = image.shape[-2:]
        scale = self.short_side / min(height, width)
        small = F.interpolate(image.float() / 255.0, size=(round(height * scale), round(width * scale)),
                              mode="bilinear", antialias=True, align_corners=False)
        scores = self.model((small - self.mean) / self.std)["out"]
        scores = F.interpolate(scores, size=(height, width), mode="bilinear", align_corners=False)
        people = scores.argmax(dim=1)[0] == self.person
        if float(people.float().mean()) < self.min_fraction:
            return None
        mask = clean_mask(people.cpu().numpy().astype(np.uint8) * 255, *self.kernels)
        return torch.from_numpy(mask / 255.0)


class _KeepBusy:
    """Gives the GPU something to do while the next frame is awaited.

    A GPU with nothing queued lowers its clocks within milliseconds, and raising them again
    takes far longer than one frame's matting: at a camera's 30 frames per second a 1280x720
    frame took 10 ms instead of 6, at 10 per second 19 ms. So for the length of each wait one
    thread of the GPU does arithmetic (`maeKeepBusy` of the plugin library) on a stream of its
    own, and the clocks stay up. It is ended as the frame arrives, because next to the networks
    it would cost them up to 1.5%.

    Its kernels end by themselves after about `SPAN_MS`, far below the two seconds after which
    Windows takes a GPU that does not answer for hung, and a longer wait gets the next one in
    good time. How many rounds that span takes is learnt from the kernels that run out; one
    that has not ended after three times the span is ended, and the next ones are shorter.
    """
    SPAN_MS = 100.0

    def __init__(self, device):
        kernels = plugin.image_kernels()
        if kernels is None:
            raise RuntimeError("keeping the GPU busy between frames needs the plugin library")
        self._kernel, self._turn_kernel = kernels["keep_busy"], kernels["keep_busy_turn"]
        self._stream = torch.cuda.Stream(device)  # the kernels' own: nothing else waits behind them
        self._signal = torch.cuda.Stream(device)  # for the write that ends them
        self._state = torch.zeros(2, dtype=torch.int32, device=device)  # whose turn it is; the kernels' output
        torch.cuda.current_stream(device).synchronize()
        self._mine = 0
        self._rounds = 20000
        # (rounds, event before, event after, when queued) of the kernels not known to have ended
        self._running = collections.deque()
        self._closed = False

    def _launch(self) -> None:
        before, after = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        args = plugin.KeepBusyArgs(turn=self._state.data_ptr(), mine=self._mine, rounds=self._rounds,
                                   sink=self._state.data_ptr() + 4)
        before.record(self._stream)
        error = self._kernel(ctypes.byref(args), self._stream.cuda_stream)
        after.record(self._stream)
        if error:
            raise RuntimeError(f"the keep-busy kernel failed with CUDA error {error}")
        self._running.append((self._rounds, before, after, time.perf_counter()))

    def _settle(self) -> None:
        """Forgets the kernels that have run out, and takes from each how many rounds fill the span.
        (Asking an event whether it has happened also makes the driver hand on at once what has
        been queued since, which on Windows it otherwise collects for a while.)"""
        while self._running and self._running[0][2].query():
            rounds, before, after, _ = self._running.popleft()
            ms = before.elapsed_time(after)
            if ms > 0:
                self._rounds = int(min(max(rounds * self.SPAN_MS / ms, rounds / 4, 1000), rounds * 4))

    def begin(self) -> None:
        """Nothing is queued for the GPU until a frame arrives."""
        self._settle()
        if not self._running:
            self._launch()
            self._settle()

    def extend(self) -> None:
        """Still no frame: a second kernel is queued behind the one that is running."""
        self._settle()
        if self._running and time.perf_counter() - self._running[0][3] > 3e-3 * self.SPAN_MS:
            self.end()  # far slower than measured: something holds the clocks down
            self._rounds = max(1000, self._rounds // 4)
        while len(self._running) < 2:
            self._launch()
        self._settle()

    def end(self) -> None:
        """A frame is here, or none will come: what is still running ends within microseconds."""
        self._settle()
        if self._running:
            self._mine = (self._mine + 1) & 0xFFFFFFFF
            error = self._turn_kernel(self._state.data_ptr(), self._mine, self._signal.cuda_stream)
            if error:
                raise RuntimeError(f"ending the keep-busy kernel failed with CUDA error {error}")
            self._running.clear()

    def close(self) -> None:
        if not self._closed:
            self._closed = True
            self.end()
            self._stream.synchronize()  # the kernels read and write `_state` until they have ended

    def __del__(self):
        try:
            self.close()
        except Exception:
            pass


class _Stamps:
    """The times of a recording's frames. A source whose frames have numbers (a file) is
    recorded in those, so the recording keeps the file's timing where frames were skipped. A
    camera's frames are recorded at the moments they arrived, in units of 1/90000 s: its rate is
    not even, and not every one of its frames is matted."""
    TICKS = 90000

    def __init__(self, by_arrival: bool):
        self.time_base = Fraction(1, self.TICKS) if by_arrival else None
        self._origin, self._last = None, -1

    def __call__(self, index: int, captured: float) -> int:
        at = index if self.time_base is None else captured
        if self._origin is None:
            self._origin = at
        stamp = at - self._origin if self.time_base is None else round((at - self._origin) * self.TICKS)
        self._last = stamp = max(stamp, self._last + 1)  # a file takes its frames in rising order only
        return stamp


@dataclass
class LiveFrame:
    """What `LiveMatting` hands over for one frame. `image` (uint8 RGB [1, 3, H, W]) and `alpha`
    (float [H, W], None while there is no starting mask yet) are on the GPU and valid until the
    next frame is taken; `preview` is the composite as a uint8 RGB array [h, w, 3], if asked for,
    valid as long (it lies in one of the buffers of `LiveMatting.previews`).
    `first` marks a frame the matting started from (at the beginning and after `restart()`)."""
    index: int
    captured: float
    latency_ms: float
    image: torch.Tensor
    alpha: Optional[torch.Tensor]
    preview: Optional[np.ndarray]
    first: bool = False


class LiveMatting:
    """Mattes the frames of a live source as they arrive.

        source = CameraSource(0, 1920, 1080)
        live = LiveMatting(source, mask="auto")
        live.run(on_frame=lambda frame: ...)       # frame: LiveFrame

    `mask` is the starting mask: a file, "auto" (`PersonMask`), or a function that takes the
    frame (uint8 RGB [1, 3, H, W] on the GPU) and returns a mask [H, W] or None for "not yet".
    `preview_height` asks for the composite over `background` at that height in CPU memory
    with every frame (`LiveFrame.preview`; another thread takes the newest from `previews`
    without a copy, as `Preview` does); `record` for the matte and the composite as videos in
    that folder.
    `keep_busy` keeps the GPU's clocks up while a frame is awaited (`_KeepBusy`; `keeps_busy`
    says whether it does: it needs the plugin library): mattes at full speed whatever the frame
    rate, for the power a busy GPU draws.
    """
    PAUSE_S = 1.0  # no frame for this long is a pause, not a frame rate: the GPU is left idle until the next one

    def __init__(self, source, model: Optional[str] = None, mask: Union[str, Callable, None] = "auto",
                 n_warmup: int = 10, r_dilate: int = 10, r_erode: int = 10, background: Sequence[int] = GREEN,
                 preview_height: Optional[int] = None, record: Optional[str] = None, codec: str = "auto",
                 quality: int = 16, video_io: str = "auto", convert_missing: bool = True, overlap: bool = True,
                 backend=None, keep_busy: bool = True, int8=None, async_preview: bool = True):
        from matanyone_e_trt.run import Composer, ensure_model, open_writers
        from matanyone_e_trt.trt_runtime import TrtBackend
        self.source = source
        width, height = source.width, source.height
        if backend is None:  # else: the engines of a model that is loaded already
            backend = TrtBackend(ensure_model(width, height, model, convert_missing), int8=int8)
        self.backend = backend
        self.geo = self.backend.geo
        if (self.geo.width, self.geo.height) != (width, height):
            raise ValueError(f"the engines are for {self.geo.width}x{self.geo.height}, the source is {width}x{height}")
        self.device = self.backend.device
        self.pipeline = MattingPipeline(self.backend, self.geo)
        self.n_warmup = n_warmup
        # Two encoder instances that take turns, as for files (`MattingPipeline.prepare`): the
        # work that follows a frame's matte still reads that frame's features, so the next
        # frame's encoder needs buffers of its own to start before that work is done.
        try:
            self._overlap = overlap and self.pipeline.enable_lookahead()
        except RuntimeError:  # not enough GPU memory for the second instance
            self._overlap = False
        if mask is None or mask == "auto":
            self._mask = PersonMask(self.device, r_dilate=r_dilate, r_erode=r_erode)
        elif callable(mask):
            self._mask = mask
        else:
            fixed = torch.from_numpy(load_mask(str(mask), r_dilate, r_erode) / 255.0)
            self._mask = lambda image: fixed
        self._background = tuple(float(v) for v in background)
        # A frame as it arrives (interleaved pixels), on its way into the engines' buffer. One
        # buffer is enough: every upload is queued behind the previous frame's.
        self._pixels = torch.empty((height, width, 3), dtype=torch.uint8, device=self.device)
        # The composite for a preview: made on the GPU and downloaded into one of a few
        # page-locked buffers, which hand the newest one to whoever shows it (`_Latest`).
        self._preview, self.previews, self.preview_size = None, None, None
        if preview_height:
            ph = min(int(preview_height), height)
            pw = max(1, round(width * ph / height))
            self.previews, self.preview_size = _Latest((ph, pw, 3)), (pw, ph)
            self._preview = (torch.empty((ph, pw, 3), dtype=torch.uint8, device=self.device), self.previews)
        self._record = None
        if record:
            if width % 2 or height % 2:
                raise ValueError(f"recording needs an even frame size, not {width}x{height}")
            colors = ColorInfo()
            self._stamps = _Stamps(bool(getattr(source, "timed_by_arrival", False)))
            writers, on_device, codec = open_writers(Path(record), "live", width, height, source.fps, codec, quality,
                                                     colors, self.device, video_io, time_base=self._stamps.time_base)
            self._record = (Composer(height, width, self.device, colors, ring=12, on_device=on_device), writers)
        self._keep_busy = None
        if keep_busy and plugin.image_kernels() is not None:
            self._keep_busy = _KeepBusy(self.device)
        # A frame's way into the engines, recorded as one launch per buffer it can arrive in
        # (`_record_entries`), which can then come from the source's thread (`_enter`).
        self._eager = self._overlap and plugin.image_kernels() is not None
        self._entries: dict = {}
        self._device_index = self.device.index if self.device.index is not None else torch.cuda.current_device()
        self._entry_thread = None
        self._ready = torch.cuda.Event()
        self._download = None
        if async_preview and self._preview is not None and self._record is None:
            self._download = torch.cuda.Stream(device=self.device)
            self._composed = torch.cuda.Event()
        self._restart = threading.Event()
        self._stop = threading.Event()
        self._started = False
        self._outputs = None

    @property
    def keeps_busy(self) -> bool:
        """Whether the GPU is given something to do while a frame is awaited."""
        return self._keep_busy is not None

    def restart(self) -> None:
        """Start over from a new mask with the next frame (e.g. after the subject left the frame)."""
        self._restart.set()

    def stop(self) -> None:
        self._stop.set()

    def _record_entries(self) -> None:
        """Records, for each buffer the source delivers frames in and each of the two encoders,
        the frame's upload, its conversion into the encoder's input and the encoder as one
        launch. Calls into the GPU's driver are several times slower after a pause than back
        to back, and a live frame waits for the ones that start it: this makes them one."""
        pipeline, buffers = self.pipeline, getattr(self.source.frames, "buffers", ())
        for slot in (0, 1):
            for host in buffers:
                if (id(host), slot) in self._entries:
                    continue
                handle = pipeline.record_entry(slot, lambda image, host=host: plugin.unpack(
                    self._pixels, image[0], self.source.bgr, host=host, stream=pipeline.lookahead_stream))
                if handle is None:
                    return
                self._entries[(id(host), slot)] = handle

    def _enter(self, host: torch.Tensor) -> bool:
        """A frame has arrived while the matting thread waits for one. Called on the source's
        thread before that thread is woken, this starts the frame's upload and its encoder,
        which is all the GPU waits for; a thread takes a good part of a tenth of a millisecond
        to wake up."""
        pipeline = self.pipeline
        entry = self._entries.get((id(host), pipeline.next_slot))
        if entry is None or self._restart.is_set():
            return False  # not recorded, or a new start: the matting thread's business
        if self._entry_thread != threading.get_ident():  # this thread's first time: the GPU it is to talk to
            torch.cuda.set_device(self._device_index)
            self._entry_thread = threading.get_ident()
        pipeline.prepare(entry)
        return True

    def _present(self, alpha: Optional[torch.Tensor]) -> None:
        """Queued right behind the networks that produce a frame's matte, on their stream: the
        images this frame is delivered as, their download, and the event that says they are done."""
        image = self.pipeline.image
        outputs = {}
        if self._preview is not None:  # the subject over the background at the preview's size, in one pass
            pixels, out = self._preview
            slot, array = out.buffer()  # one that nobody reads and none waits in: no copy is needed later
            plugin.show(image[0], alpha, pixels, self._background)
            outputs["preview"], outputs["preview_slot"] = array, slot
            if self._download is not None:
                # Only the transfer reads pixels. The main stream can encode the mask
                # while DMA runs. run() waits for _ready before reusing either buffer.
                self._composed.record()
                self._download.wait_event(self._composed)
                with torch.cuda.stream(self._download):
                    out.tensor(slot).copy_(pixels, non_blocking=True)
                    self._ready.record()
                self._outputs = outputs
                return
            out.tensor(slot).copy_(pixels, non_blocking=True)
        if self._record is not None and alpha is not None:
            outputs["record"] = self._record[0](image, alpha)
        self._outputs = outputs
        self._ready.record()

    def run(self, on_frame: Optional[Callable[[LiveFrame], None]] = None, max_frames: Optional[int] = None,
            max_seconds: Optional[float] = None) -> dict:
        """Mattes frames until the source ends, `stop()` is called or a limit is reached.
        `on_frame` is called for every frame once its matte is ready, before the next frame is
        taken. Returns what was measured."""
        pipeline, backend, source, keep = self.pipeline, self.backend, self.source, self._keep_busy
        stream = backend.stream
        latency, process, waits, indices = [], [], [], []
        frames, start_ms, t_begin = 0, None, time.perf_counter()

        def over() -> bool:  # asked at every frame and while one is awaited: a source may stand still
            return self._stop.is_set() or (max_seconds is not None and time.perf_counter() - t_begin >= max_seconds)

        try:
            while not over():
                if max_frames is not None and frames >= max_frames:
                    break
                t_wait = time.perf_counter()
                on_arrival = self._enter if self._eager and self._started else None
                item = source.frames.take(0.0) if keep is not None else _Latest.PENDING
                if item is _Latest.PENDING:
                    if keep is not None:  # the GPU runs out of work before the next frame is here
                        keep.begin()
                    while item is _Latest.PENDING and not over():
                        item = source.frames.take(0.05, on_arrival)
                        if item is _Latest.PENDING and keep is not None:
                            if time.perf_counter() - t_wait < self.PAUSE_S:
                                keep.extend()
                            else:
                                keep.end()
                if item is None or item is _Latest.PENDING:
                    break
                host, captured, index, entered = item
                t_taken = time.perf_counter()
                # A frame that `_enter` has started is carried on with whatever else was asked
                # for meanwhile; a new start then begins with the frame after it.
                first = (not self._started or self._restart.is_set()) and not entered
                ahead = self._overlap and not first
                if not entered:
                    # The frame goes into the engines' input buffer; with `ahead` into the other
                    # encoder's, on that encoder's stream, and the encoder is started. Until that
                    # is queued the GPU waits for this thread, so it is two calls and nothing else.
                    entry = self._entries.get((id(host), pipeline.next_slot)) if ahead else None
                    if entry is not None:
                        pipeline.prepare(entry)
                    else:
                        target = pipeline.next_image if ahead else pipeline.image
                        plugin.unpack(self._pixels, target[0], source.bgr, host=host,
                                      stream=pipeline.lookahead_stream if ahead else stream)
                        if ahead:
                            pipeline.prepare()
                if keep is not None:
                    keep.end()
                mask = None
                if first:
                    with torch.inference_mode(), torch.cuda.stream(stream):
                        stream.synchronize()  # the frame has to be there for the mask to be made from it
                        mask = self._mask(pipeline.image)
                if ahead:
                    alpha = pipeline.step(None, on_matte=self._present)
                elif first and mask is None:  # nothing to matte yet: the frame goes out as it is
                    with torch.inference_mode(), torch.cuda.stream(stream):
                        self._present(None)
                    alpha = None
                elif first:
                    self._restart.clear()
                    alpha = pipeline.start(pipeline.image, mask, self.n_warmup)
                    with torch.inference_mode(), torch.cuda.stream(stream):
                        self._present(alpha)
                    if self._eager and not self._entries:
                        self._record_entries()
                    self._started = True
                else:
                    alpha = pipeline.step(pipeline.image, on_matte=self._present)
                self._ready.synchronize()  # the matte and this frame's images exist; the GPU carries on
                t_ready = time.perf_counter()
                outputs = self._outputs
                if "preview" in outputs:  # wakes whoever shows the previews
                    self.previews.publish(outputs["preview_slot"], captured, index)
                if "record" in outputs:
                    stamp = self._stamps(index, captured)
                    for kind, writer in self._record[1].items():
                        writer.write(outputs["record"][kind], stamp)
                frame = LiveFrame(index, captured, (t_ready - captured) * 1e3, pipeline.image, alpha,
                                  outputs.get("preview"), first and mask is not None)
                if on_frame is not None:
                    on_frame(frame)
                if first and mask is not None:
                    start_ms = (t_ready - t_taken) * 1e3
                elif not first:
                    latency.append(frame.latency_ms)
                    process.append((t_ready - t_taken) * 1e3)
                    waits.append((t_taken - t_wait) * 1e3)
                    indices.append(index)
                frames += 1
        finally:
            if keep is not None:
                keep.end()
            pipeline.sync()
            if self._download is not None:
                self._download.synchronize()
        seconds = time.perf_counter() - t_begin
        # Steady state: once the memory bank is full and the engines' launch sequences are recorded.
        skip = min(25, len(latency) // 2)

        def summary(values):
            values = np.array(values[skip:]) if values[skip:] else np.array([0.0])
            p90, p95, p99 = np.percentile(values, (90, 95, 99))
            return {"median": float(np.median(values)), "mean": float(values.mean()), "p90": float(p90), "p95": float(p95), "p99": float(p99), "max": float(values.max())}

        steady = indices[skip:]
        span = steady[-1] - steady[0] if len(steady) > 1 else 0  # frames the source delivered meanwhile
        return {"frames": frames, "seconds": seconds, "dropped": source.frames.dropped,
                "source_fps": float(source.fps), "size": f"{source.width}x{source.height}",
                "repeats": int(getattr(source, "repeats", 0)), "delivered_fps": getattr(source, "delivered_fps", None),
                "fps": frames / seconds if seconds > 0 else 0.0,
                "matted_fraction": (len(steady) - 1) / span if span else 1.0,
                "latency_ms": summary(latency), "process_ms": summary(process), "wait_ms": summary(waits),
                "start_ms": start_ms, "keep_busy": keep is not None}

    def close(self) -> None:
        self.source.close()
        if self._keep_busy is not None:
            self._keep_busy.close()
        if self._record is not None:
            for writer in self._record[1].values():
                writer.close()


def _point_tk_at_its_libraries() -> None:
    """Sets TCL_LIBRARY and TK_LIBRARY to the script folders of the Python installation, for a
    Python that does not find them by itself: Python 3.13.0 on Windows inside a virtual
    environment fails with "Can't find a usable init.tcl" (fixed in 3.13.1)."""
    import sys
    for variable, pattern, script in (("TCL_LIBRARY", "tcl8*", "init.tcl"), ("TK_LIBRARY", "tk8*", "tk.tcl")):
        found = sorted(folder for folder in (Path(sys.base_prefix) / "tcl").glob(pattern) if (folder / script).is_file())
        if found and variable not in os.environ:
            os.environ[variable] = str(found[-1])


class _WindowBlit:
    """Draws a picture into a window with Windows' own call, straight from this process's
    memory: 0.7 ms for 960x540, where handing it to a Tk image takes 4.7 ms."""

    class _Header(ctypes.Structure):  # BITMAPINFOHEADER
        _fields_ = [("size", ctypes.c_uint32), ("width", ctypes.c_int32), ("height", ctypes.c_int32),
                    ("planes", ctypes.c_uint16), ("bits", ctypes.c_uint16), ("compression", ctypes.c_uint32),
                    ("image_size", ctypes.c_uint32), ("x_per_meter", ctypes.c_int32), ("y_per_meter", ctypes.c_int32),
                    ("colors_used", ctypes.c_uint32), ("colors_important", ctypes.c_uint32)]

    def __init__(self, window: int, width: int, height: int):
        user32, gdi32 = ctypes.WinDLL("user32"), ctypes.WinDLL("gdi32")
        self._get, self._release, self._put = user32.GetDC, user32.ReleaseDC, gdi32.SetDIBitsToDevice
        self._get.restype, self._get.argtypes = ctypes.c_void_p, [ctypes.c_void_p]
        self._release.argtypes = [ctypes.c_void_p, ctypes.c_void_p]
        self._put.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_int, ctypes.c_uint32, ctypes.c_uint32, ctypes.c_int,
                              ctypes.c_int, ctypes.c_uint, ctypes.c_uint, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_uint]
        self._window, self._size = window, (width, height)
        self._header = self._Header(ctypes.sizeof(self._Header), width, -height, 1, 32)  # 32 bits a pixel, rows from the top
        self._pixels = np.empty((height, width, 4), dtype=np.uint8)  # blue, green, red and a byte that is not looked at
        self._filled = False

    def __call__(self, rgb: Optional[np.ndarray] = None) -> bool:
        """Draws `rgb`; without one, the picture drawn before (the window was uncovered). False
        if Windows did not take it."""
        if rgb is not None:
            cv2.cvtColor(rgb, cv2.COLOR_RGB2BGRA, dst=self._pixels)
            self._filled = True
        if not self._filled:
            return True
        width, height = self._size
        dc = self._get(self._window)
        if not dc:
            return False
        try:
            return self._put(dc, 0, 0, width, height, 0, 0, 0, height, self._pixels.ctypes.data,
                             ctypes.byref(self._header), 0) == height
        finally:
            self._release(self._window, dc)


class Preview:
    """A window that shows the newest composite (Tk, which ships with Python). Runs on the main
    thread and is woken by each picture the matting thread hands over (`LiveMatting.previews`).
    `q` or Esc closes it, `r` starts over from a new mask.

    A picture is on its way to the screen about a millisecond after its matte: on Windows it is
    drawn straight into the window (`_WindowBlit`); elsewhere, and where that is refused, it
    goes through a Tk image, which takes about five. (Asking for a new picture every 5 ms, as
    this did at first, really asked every 15.6 ms, Windows' timer tick for a process that has
    not asked for a finer one, and with a new Tk image for each picture a matte was 16 ms old
    before it was drawn.)"""

    def __init__(self, title: str, on_key: Callable[[str], None], size: Tuple[int, int]):
        import tkinter
        self._tk = tkinter
        try:
            self.root = tkinter.Tk()
        except tkinter.TclError:
            _point_tk_at_its_libraries()
            self.root = tkinter.Tk()
        self.root.title(title)
        self.closed = threading.Event()
        self.root.bind("<Key>", lambda event: on_key(event.keysym.lower()))
        self.root.protocol("WM_DELETE_WINDOW", self.close)
        self._blit, self._surface, self._label, self._photo, self._uncovered = None, None, None, None, False
        if os.name == "nt":
            try:
                # A frame without a background colour: Tk paints nothing over what is drawn into it.
                self._surface = tkinter.Frame(self.root, width=size[0], height=size[1], background="")
                self._surface.pack()
                self._surface.bind("<Expose>", self._on_expose)
                self.root.update()  # the window exists from here on
                self._blit = _WindowBlit(self._surface.winfo_id(), *size)
            except (tkinter.TclError, OSError, AttributeError):
                self._blit = None
        self.drawn = "by Windows" if self._blit is not None else "through a Tk image"

    def _on_expose(self, event) -> None:
        self._uncovered = True

    def close(self) -> None:
        self.closed.set()

    def _show(self, rgb: Optional[np.ndarray]) -> None:
        if self._blit is not None:
            if self._blit(rgb):
                return
            self._blit, self.drawn = None, "through a Tk image"  # Windows refused: the other way from here on
        if self._surface is not None:
            self._surface.destroy()
            self._surface = None
        if rgb is None:
            return
        from PIL import Image, ImageTk
        image = Image.fromarray(rgb)
        if self._photo is None:
            self._photo = ImageTk.PhotoImage(image)
            self._label = self._tk.Label(self.root, image=self._photo, borderwidth=0)
            self._label.pack()
        else:
            self._photo.paste(image)  # into the image the window shows: 3.2 ms, a new one takes 8

    def run(self, frames: _Latest, alive: Callable[[], bool]) -> None:
        """Shows each picture that `frames` hands over as soon as it is there, until the window
        is closed or `alive()` says no."""
        try:
            while not self.closed.is_set() and alive():
                item = frames.take(0.02)  # woken by a picture; without one, the keys are looked at this often
                if item is None:
                    break
                if item is not _Latest.PENDING:
                    self._show(item[0].numpy())
                    self._uncovered = False
                elif self._uncovered:  # nothing new, and the window lost what it showed
                    self._show(None)
                    self._uncovered = False
                self.root.update()  # the keys, the close button and Tk's own drawing
        except self._tk.TclError:
            pass  # the window was destroyed from outside
        finally:
            self.closed.set()
            try:
                self.root.destroy()
            except self._tk.TclError:
                pass


def run(source, model: Optional[str] = None, mask: Union[str, Callable, None] = "auto", show: bool = False,
        preview_height: int = 540, record: Optional[str] = None, max_frames: Optional[int] = None,
        max_seconds: Optional[float] = None, on_frame: Optional[Callable[[LiveFrame], None]] = None,
        **options) -> dict:
    """Runs `LiveMatting` on `source` with an optional preview window; returns its measurements."""
    live = LiveMatting(source, model, mask, preview_height=preview_height if show else None, record=record, **options)
    print(f"Model: {live.backend.model} - {live.geo.describe()}{live.backend.precision_note()}", flush=True)
    try:
        if not show:
            return live.run(on_frame, max_frames, max_seconds)
        result = {}

        def key(name: str) -> None:
            if name in ("q", "escape"):
                preview.close()
            elif name == "r":
                live.restart()

        preview = Preview(f"MatAnyone-E live - {source.width}x{source.height} (q: quit, r: new mask)", key,
                          live.preview_size)

        def work():
            try:
                result.update(live.run(on_frame, max_frames, max_seconds))
            except BaseException as error:
                result["error"] = error

        worker = threading.Thread(target=work, name="matting", daemon=True)
        worker.start()
        preview.run(live.previews, worker.is_alive)
        live.stop()
        worker.join()
        if "error" in result:
            raise result["error"]
        return result
    finally:
        live.close()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--camera", default=None,
                        help="capture device: OpenCV's index (0, 1, ...) or a device path. A video file here is an "
                             "emulated camera: read as a device is, released at the file's frame rate, without end")
    parser.add_argument("-i", "--input", default=None,
                        help="instead of a camera: a video file or stream URL, played at its own frame rate")
    parser.add_argument("--width", type=int, default=None, help="frame width to ask the camera for")
    parser.add_argument("--height", type=int, default=None, help="frame height to ask the camera for")
    parser.add_argument("--fps", type=float, default=None, help="frame rate to ask the camera for")
    parser.add_argument("-m", "--mask", default="auto",
                        help="starting mask: a file for the first frame, or 'auto' (default) to find the people in "
                             "the frame with torchvision's DeepLabV3, whose weights (42 MB) are downloaded into checkpoints/ on first use")
    parser.add_argument("--model", default=None, help="model folder (default work/<width>x<height>)")
    parser.add_argument("-w", "--warmup", type=int, default=10, help="warm-up iterations at the start (default 10)")
    parser.add_argument("-e", "--erode-kernel", type=int, default=10, help="erosion of the starting mask (default 10)")
    parser.add_argument("-d", "--dilate-kernel", type=int, default=10, help="dilation of the starting mask (default 10)")
    parser.add_argument("--show", action="store_true", help="show the subject on a green screen in a window")
    parser.add_argument("--sync-preview", action="store_true",
                        help="download previews on the inference stream (always used when recording)")
    parser.add_argument("--preview-height", type=int, default=540, help="height of that window's image (default 540)")
    parser.add_argument("--record", default=None, help="folder to write live_pha.mp4 and live_fgr.mp4 to")
    parser.add_argument("--codec", default="auto", help="auto, h264_nvenc, libx264, hevc_nvenc, ... (default auto)")
    parser.add_argument("--video-io", default="auto", choices=("auto", "gpu", "cpu"),
                        help="where recordings are encoded (default auto: on the GPU where possible)")
    parser.add_argument("--no-realtime", action="store_true",
                        help="with -i: deliver every frame, as fast as it is matted, instead of at the file's rate")
    parser.add_argument("--loop", action="store_true", help="with -i: start the file over when it ends")
    parser.add_argument("--max-frames", type=int, default=None)
    parser.add_argument("--max-seconds", type=float, default=None)
    parser.add_argument("--no-convert", action="store_true", help="fail instead of building missing engines")
    parser.add_argument("--no-keep-busy", action="store_true",
                        help="let the GPU lower its clocks while a frame is awaited: less power, but at frame rates "
                             "that leave it idle most of the time each matte then takes up to several times as long")
    parser.add_argument("--no-overlap", action="store_true",
                        help="do not start a frame's encoder while the work after the previous frame's matte is still "
                             "running: saves the GPU memory of a second encoder (0.1 GB at 1280x720, 1.1 GB at "
                             "3840x2160), for a GPU that is short of it; a few percent slower when frames follow closely")
    add_precision_arguments(parser)
    args = parser.parse_args()
    if (args.camera is None) == (args.input is None):
        parser.error("give either --camera or -i")
    if args.input is not None:
        source = FileSource(args.input, realtime=not args.no_realtime, loop=args.loop)
    else:
        camera = int(args.camera) if str(args.camera).isdigit() else args.camera
        sizes = []
        if not (args.width or args.height):  # no size asked for: one that engines exist for, the largest first
            try:
                known = [load_geometry(Path(args.model))] if args.model else [
                    geo for folder, geo in list_models() if folder == model_dir(geo.width, geo.height)]
            except (OSError, KeyError, ValueError, TypeError):
                known = []  # not a model folder: said where the engines are loaded
            sizes = sorted({(geo.width, geo.height) for geo in known}, key=lambda size: -size[0] * size[1])
        source = CameraSource(camera, args.width, args.height, args.fps, sizes=sizes)
        if sizes and (source.width, source.height) not in sizes and not source.emulated:
            print(f"The camera delivers {source.width}x{source.height} and none of the sizes that engines exist for ("
                  + ", ".join(f"{w}x{h}" for w, h in sizes) + "). --width and --height ask it for another size.")
    note = ""
    if getattr(source, "emulated", False):
        note = " (a video file played as a camera)"
    elif args.input is None and not source.still:
        said = source.reported_fps
        note = " (measured" + ("; the device reports none)" if said is None else f"; the device reports {said:g})"
                               if abs(said - source.fps) > 0.1 * source.fps else ")")
    if getattr(source, "still", False):
        print(f"Source: {source.width}x{source.height}. Its picture did not change while its frame rate was measured "
              "(a camera that is paused or covered repeats one frame): nothing new is matted until it does.")
    else:
        print(f"Source: {source.width}x{source.height} at {source.fps:.2f} frames per second{note}")
    stats = run(source, args.model, args.mask, args.show, args.preview_height, args.record, args.max_frames,
                args.max_seconds, n_warmup=args.warmup, r_dilate=args.dilate_kernel, r_erode=args.erode_kernel,
                codec=args.codec, video_io=args.video_io, convert_missing=not args.no_convert,
                async_preview=not args.sync_preview, keep_busy=not args.no_keep_busy,
                overlap=not args.no_overlap, int8=precision_choice(args))
    lat, proc = stats["latency_ms"], stats["process_ms"]
    skipped = 1.0 - stats["matted_fraction"]  # once running
    where = "" if not stats["dropped"] else (
        f" ({100 * skipped:.1f}% of the frames once running)" if skipped > 0 else
        " (all at the start, while the engines were loaded and the first frame was warmed up; none once running)")
    print(f"{stats['frames']} frames in {stats['seconds']:.1f} s; {stats['dropped']} more were skipped, because a newer "
          f"one had arrived before they could be matted{where}")
    print(f"  from a frame's arrival to its matte: {lat['median']:.1f} ms (90% within {lat['p90']:.1f} ms, "
          f"longest {lat['max']:.1f} ms); of that, matting {proc['median']:.1f} ms")
    if stats["start_ms"] is not None:
        print(f"  the first frame, with its {args.warmup} warm-up passes, took {stats['start_ms']:.0f} ms")
    if stats["repeats"]:
        print(f"  the device delivered {stats['delivered_fps']:.1f} new frames per second; {stats['repeats']} times it "
              "gave the frame before once more, and that is not matted again")
    if stats["keep_busy"]:
        print("  while waiting for a frame the GPU was kept busy, so that its clocks stay up (--no-keep-busy: less "
              "power, slower mattes)")


if __name__ == "__main__":
    main()
