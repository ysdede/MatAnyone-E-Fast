"""Run a bitwise FIFO parity check and VRAM write benchmark on a locally built plugin.

    python -m tools.check_fused_bank_copy --width 3840 --height 2160

No TensorRT engine build, video decoding or subsequent network execution is timed here.
"""
import argparse
import os
import statistics
import time

import torch

from matanyone_e_trt.geometry import Geometry
from matanyone_e_trt.memory_bank_copy import load_fused_copy
from matanyone_e_trt.pipeline import MemoryBank
from matanyone_e_trt.specs import tensor_specs


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--width", type=int, default=1920)
    parser.add_argument("--height", type=int, default=1080)
    parser.add_argument("--iters", type=int, default=50)
    args = parser.parse_args()
    if min(args.width, args.height, args.iters) < 1:
        parser.error("width, height and iters must be positive")
    geo = Geometry(args.height, args.width, plugin=True)
    specs = tensor_specs(geo)

    class Backend:
        def zeros(self, name):
            return torch.zeros(specs[name][0], device="cuda",
                               dtype=torch.int32 if name == "mem_keep" else torch.float16)

    os.environ.pop("MAE_FUSED_BANK_COPY", None)
    baseline = MemoryBank(geo, Backend())
    variant = MemoryBank(geo, Backend())
    os.environ["MAE_FUSED_BANK_COPY"] = "1"
    variant._fused_copy = load_fused_copy()
    assert variant._fused_copy is not None
    gen = torch.Generator(device="cuda").manual_seed(1049)
    entries = [{name: torch.randint(-32768, 32768, specs[name][0], device="cuda",
                                   generator=gen, dtype=torch.int32).to(torch.int16).view(torch.float16)
                for name in geo.memory_tables()} for _ in range(3)]

    for j in range(3 * geo.max_mem_frames):
        if j == 2 * geo.max_mem_frames:
            baseline.clear()
            variant.clear()
        baseline.add(entries[j % len(entries)])
        variant.add(entries[j % len(entries)])
        assert baseline._fifo == variant._fifo
        assert baseline.num_frames == variant.num_frames
        assert torch.equal(baseline.mem_keep, variant.mem_keep)
        for name in geo.memory_tables():
            assert torch.equal(baseline.tables[name].view(torch.int16),
                               variant.tables[name].view(torch.int16)), name
    print("FIFO wrap/reset, whole bank including padding, and mem_keep are bitwise identical")

    stream = torch.cuda.current_stream()
    begin = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    banks, stats = (baseline, variant), [[], []]
    for repeat in range(8):
        for index in (repeat % 2, 1 - repeat % 2):
            bank = banks[index]
            for _ in range(8):
                bank.add(entries[0])
            stream.synchronize()
            t0 = time.perf_counter()
            begin.record(stream)
            for j in range(args.iters):
                bank.add(entries[j % len(entries)])
            end.record(stream)
            end.synchronize()
            wall = (time.perf_counter() - t0) * 1000 / args.iters
            stats[index].append((begin.elapsed_time(end) / args.iters, wall))
    for name, runs in zip(("baseline", "fused"), stats):
        gpu, wall = (statistics.median(samples) for samples in zip(*runs))
        print(f"{name}: {gpu:.4f} ms CUDA event span; {wall:.4f} ms wall per memory write")


if __name__ == "__main__":
    main()
