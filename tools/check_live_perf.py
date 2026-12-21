"""Run with python -m tools.check_live_perf [--video clip.mp4 --mask mask.png]."""
import argparse
import ctypes
import hashlib
import statistics

import numpy as np
import torch

from matanyone_e_trt import plugin
from matanyone_e_trt.live import FileSource, LiveMatting, _same


def check_camera():
    rng = np.random.default_rng(42)
    for h, w in [(1, 1), (35, 49), (1080, 1920)]:
        a = rng.integers(0, 256, (h, w, 3), dtype=np.uint8)
        b = a.copy()
        assert _same(a, b)
        for y, x in [(0, 0), (h // 2, w // 2), (h - 1, w - 1)]:
            b[y, x, 2] ^= 1
            assert not _same(a, b)
            b[y, x, 2] ^= 1


def elapsed(graph):
    start, end = (torch.cuda.Event(enable_timing=True) for _ in range(2))
    start.record()
    for _ in range(100):
        graph.replay()
    end.record()
    end.synchronize()
    return start.elapsed_time(end) * 10  # us per launch


def check_rgba_unpack():
    lib = ctypes.CDLL(str(plugin.library_path()))
    unpack = lib.maeUnpackRgba
    unpack.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_int, ctypes.c_int,
                       ctypes.c_void_p, ctypes.c_void_p]
    for h, w in [(1, 4), (13, 84), (1080, 1920), (2160, 3840)]:
        rgba = torch.randint(256, (h, w, 4), dtype=torch.uint8, device="cuda")
        out = torch.empty((3, h, w), dtype=torch.uint8, device="cuda")
        for bgra in (False, True):
            rc = unpack(rgba.data_ptr(), h, w, bgra, out.data_ptr(), torch.cuda.current_stream().cuda_stream)
            ref = rgba[..., :3].permute(2, 0, 1)
            assert rc == 0 and torch.equal(out, ref.flip(0) if bgra else ref), (h, w, bgra)


def check_unpack():
    if plugin.image_kernels() is None:
        raise RuntimeError("Build the native plugin first")
    for h, w in [(1, 4), (7, 13), (13, 84), (1080, 1920), (2160, 3840)]:
        host = torch.randint(256, (h, w, 3), dtype=torch.uint8, pin_memory=True)
        pixels = torch.empty_like(host, device="cuda")
        for bgr in (False, True):
            ref = host.permute(2, 0, 1)
            if bgr:
                ref = ref.flip(0)
            graphs, outputs = [], []
            for offset in (1, 0):  # unaligned destination forces the scalar kernel
                out = torch.empty(host.numel() + offset, dtype=torch.uint8, device="cuda")[offset:].view(3, h, w)
                outputs.append(out)
                plugin.unpack(pixels, out, bgr, host=host)
                assert torch.equal(out.cpu(), ref), (h, w, bgr, offset)
                if w >= 1920:
                    graph = torch.cuda.CUDAGraph()
                    with torch.cuda.graph(graph, stream=torch.cuda.current_stream()):
                        plugin.unpack(pixels, out, bgr)
                    graphs.append(graph)
            if graphs:
                for g in graphs:
                    g.replay()
                samples = [[elapsed(g) for g in graphs] for _ in range(9)]
                print(w, "BGR" if bgr else "RGB", "scalar (unaligned) / packed us",
                      *[round(statistics.median(col), 2) for col in zip(*samples)])


def trial(args, asynchronous, verify):
    source = FileSource(args.video, realtime=False, loop=True)
    live = None
    hashes = []

    def collect(frame):
        hashes.append((hashlib.sha256(frame.alpha.cpu().numpy().tobytes()).digest(),
                       hashlib.sha256(frame.preview).digest()))

    try:
        live = LiveMatting(source, mask=args.mask, preview_height=args.height,
                           async_preview=asynchronous, keep_busy=False, convert_missing=False)
        count = 32 if verify else args.frames
        stats = live.run(collect if verify else None, max_frames=count)
        assert stats["frames"] == count and not stats["dropped"]
        if not verify:
            print("async", asynchronous, "steady process ms", stats["process_ms"],
                  "arrival to ready ms", stats["latency_ms"])
        return hashes
    finally:
        (live or source).close()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--video")
    p.add_argument("--mask")
    p.add_argument("--frames", type=int, default=300)
    p.add_argument("--height", type=int, default=540)
    args = p.parse_args()
    if bool(args.video) != bool(args.mask) or args.height < 1 or args.frames < 60:
        p.error("Supply video and mask together, positive height and at least 60 frames")
    check_camera()
    with torch.cuda.stream(torch.cuda.Stream()):
        check_unpack()
        check_rgba_unpack()
    if args.video:
        baseline = trial(args, False, True)
        candidate = trial(args, True, True)
        for i, (a, b) in enumerate(zip(baseline, candidate)):
            if a != b:
                raise RuntimeError(f"Frame {i}: alpha match {a[0] == b[0]}, preview match {a[1] == b[1]}")
        for mode in (False, True, True, False):
            trial(args, mode, False)


if __name__ == "__main__":
    main()
