"""Side-by-side Full-Frame vs Fixed-Shot ROI vs Guard-Ring Auto-Fallback benchmark.

Evaluates true 1:1 native-pixel ROI matting (`SafeRoiMatting`) against full-frame matting:
  1. Studio-framed 4K (`3840x2160` full vs `1920x1080` native-pixel ROI, ~8-11% subject area)
     on both `test-sample1` and `test-sample2.mp4` — zero upsampling, exact native 4K pixels.
  2. Sudden Zoom-In Stress Test at 4K: subject begins inside the `1920x1080` ROI and zooms 2.2x
     mid-clip so it breaches the 24px interior guard ring. Compares:
       - Full Native 4K (reference)
       - Fixed ROI without guard ring (clips subject!)
       - SafeRoiMatting with 24px guard-ring auto-fallback (recovers seamlessly!)

Usage:
    python -m tools.bench_roi_vs_full --full-model work/3840x2160 --roi-model work/1920x1080
"""
import argparse
import json
import time
from pathlib import Path
from typing import Dict, List, Tuple

import cv2
import numpy as np
import torch

from matanyone_e_trt.pipeline import MattingPipeline
from matanyone_e_trt.project import load_geometry
from matanyone_e_trt.roi import SafeRoiMatting
from matanyone_e_trt.trt_runtime import TrtBackend
from matanyone_e_trt.validate import alpha_metrics

REPO_ROOT = Path(__file__).resolve().parent.parent


def make_studio_canvas_clip(
    src_frames_bgr: List[np.ndarray],
    src_mask_u8: np.ndarray,
    full_w: int,
    full_h: int,
    scale_per_frame: List[float],
) -> Tuple[List[torch.Tensor], torch.Tensor]:
    """Place a clip onto a realistic full-res studio canvas (edge-extended backdrop) at given scales.

    At scale=0.42 on 4K (3840x2160), a subject fills ~7-11% of the frame area — matching typical
    wide/medium studio camera framing where fixed-shot ROI shines. Increasing scale mid-clip
    simulates a live camera zoom-in.
    """
    frames_gpu: List[torch.Tensor] = []
    mask0_gpu = None
    src_h, src_w = src_frames_bgr[0].shape[:2]
    for i, (bgr, sc) in enumerate(zip(src_frames_bgr, scale_per_frame)):
        tw = max(16, int(round(full_w * sc)))
        th = max(16, int(round(full_h * sc)))
        resized = cv2.resize(bgr, (tw, th), interpolation=cv2.INTER_CUBIC)
        # Edge-replicated studio backdrop (no artificial black-box border artifacts)
        pad_top = max(0, (full_h - th) // 2)
        pad_bot = max(0, full_h - th - pad_top)
        pad_left = max(0, (full_w - tw) // 2)
        pad_right = max(0, full_w - tw - pad_left)
        if tw <= full_w and th <= full_h:
            canvas = cv2.copyMakeBorder(resized, pad_top, pad_bot, pad_left, pad_right, cv2.BORDER_REPLICATE)
        else:
            # Zoomed larger than full_w/full_h: center-crop to full frame
            cy, cx = th // 2, tw // 2
            y0, x0 = cy - full_h // 2, cx - full_w // 2
            canvas = resized[y0:y0 + full_h, x0:x0 + full_w]
        rgb = cv2.cvtColor(canvas, cv2.COLOR_BGR2RGB)
        frames_gpu.append(torch.from_numpy(np.ascontiguousarray(rgb.transpose(2, 0, 1)[None])).cuda())

        if i == 0:
            rm = cv2.resize(src_mask_u8, (tw, th), interpolation=cv2.INTER_NEAREST)
            cm = np.zeros((full_h, full_w), dtype=np.uint8)
            cm[pad_top:pad_top + th, pad_left:pad_left + tw] = rm
            mask0_gpu = torch.from_numpy(cm).cuda().float() / 255.0
    assert mask0_gpu is not None
    return frames_gpu, mask0_gpu


def load_sample_bgr(sample: str, max_frames: int) -> Tuple[List[np.ndarray], np.ndarray]:
    if sample == "sample1":
        clip = REPO_ROOT / "third_party/MatAnyone-E/inputs/video/test-sample1"
        msk = REPO_ROOT / "third_party/MatAnyone-E/inputs/mask/test-sample1.png"
        imgs = [cv2.imread(str(p), cv2.IMREAD_COLOR) for p in sorted(clip.glob("*.jpg"))[:max_frames]]
    else:
        vid = REPO_ROOT / "third_party/MatAnyone-E/inputs/video/test-sample2.mp4"
        msk = REPO_ROOT / "third_party/MatAnyone-E/inputs/mask/test-sample2.png"
        cap = cv2.VideoCapture(str(vid))
        imgs = []
        while len(imgs) < max_frames:
            ok, fr = cap.read()
            if not ok:
                break
            imgs.append(fr)
        cap.release()
    return imgs, cv2.imread(str(msk), cv2.IMREAD_GRAYSCALE)


def run_full_reference(full_pipe: MattingPipeline, frames: List[torch.Tensor], mask0: torch.Tensor) -> Tuple[Dict, np.ndarray]:
    s = full_pipe.backend.stream
    ev0, ev1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    # Warmup CUDA graph
    with torch.cuda.stream(s):
        full_pipe.start(frames[0], mask0, n_warmup=10)
    for fi in range(1, min(6, len(frames))):
        with torch.inference_mode(), torch.cuda.stream(s):
            full_pipe.step(frames[fi])
    full_pipe.sync()

    # Timed + accuracy pass
    with torch.cuda.stream(s):
        a0 = full_pipe.start(frames[0], mask0, n_warmup=10)
    full_pipe.sync()
    alphas = [a0.float().cpu().numpy().astype(np.float16)]
    lats = []
    t0 = time.perf_counter()
    for fi in range(1, len(frames)):
        with torch.inference_mode(), torch.cuda.stream(s):
            ev0.record(s)
            a = full_pipe.step(frames[fi], on_matte=lambda _: ev1.record(s))
        ev1.synchronize()
        if fi >= 4:
            lats.append(ev0.elapsed_time(ev1))
        full_pipe.sync()
        alphas.append(a.float().cpu().numpy().astype(np.float16))
    wall = time.perf_counter() - t0
    p50, p95 = np.percentile(lats, [50, 95])
    arr = np.stack(alphas)
    return {
        "synced_fps": round((len(frames) - 1) / wall, 2),
        "alpha_p50_ms": round(float(p50), 2),
        "alpha_p95_ms": round(float(p95), 2),
        "alpha_fps": round(1000.0 / float(p50), 1),
        "f0_mean": round(float(arr[0].mean(dtype=np.float64)), 5),
        "avg_mean": round(float(arr.mean(dtype=np.float64)), 5),
    }, arr


def run_roi_variant(
    full_pipe: MattingPipeline,
    roi_pipe: MattingPipeline,
    frames: List[torch.Tensor],
    mask0: torch.Tensor,
    enable_fallback: bool,
) -> Tuple[Dict, np.ndarray]:
    wrapper = SafeRoiMatting(full_pipe, roi_pipe, min_margin=48, guard_px=24, guard_thresh=0.02,
                             fallback_warmup=2, enable_fallback=enable_fallback)
    # Warmup
    wrapper.start(frames[0], mask0, n_warmup=10)
    wrapper.sync()
    for fi in range(1, min(6, len(frames))):
        wrapper.step(frames[fi], check_guard=False)
        wrapper.sync()

    # Timed + accuracy pass
    a0 = wrapper.start(frames[0], mask0, n_warmup=10)
    wrapper.sync()
    alphas = [a0.float().cpu().numpy().astype(np.float16)]
    lats = []
    ev0, ev1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    t0 = time.perf_counter()
    for fi in range(1, len(frames)):
        s = wrapper.active_stream
        ev0.record(s)
        a = wrapper.step(frames[fi], on_matte=lambda _: ev1.record(wrapper.active_stream), check_guard=enable_fallback)
        wrapper.sync()
        if fi >= 4:
            lats.append(ev0.elapsed_time(ev1))
        alphas.append(a.float().cpu().numpy().astype(np.float16))
    wall = time.perf_counter() - t0
    p50, p95 = np.percentile(lats, [50, 95])
    arr = np.stack(alphas)
    return {
        "synced_fps": round((len(frames) - 1) / wall, 2),
        "alpha_p50_ms": round(float(p50), 2),
        "alpha_p95_ms": round(float(p95), 2),
        "alpha_fps": round(1000.0 / float(p50), 1),
        "roi_frames": wrapper.roi_frames,
        "full_frames": wrapper.full_frames,
        "fallback_frame": wrapper.fallback_frame,
        "fallback_reason": wrapper.fallback_reason,
        "roi_box": None if wrapper.roi_box is None else [wrapper.roi_box.y0, wrapper.roi_box.x0, wrapper.roi_box.h, wrapper.roi_box.w],
        "f0_mean": round(float(arr[0].mean(dtype=np.float64)), 5),
        "avg_mean": round(float(arr.mean(dtype=np.float64)), 5),
    }, arr


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--full-model", default="work/3840x2160")
    p.add_argument("--roi-model", default="work/1920x1080")
    p.add_argument("--frames", type=int, default=30)
    args = p.parse_args()

    full_dir, roi_dir = Path(args.full_model), Path(args.roi_model)
    full_geo, roi_geo = load_geometry(full_dir), load_geometry(roi_dir)
    print(f"Full model: {full_geo.describe()}")
    print(f"ROI  model: {roi_geo.describe()}")

    full_be = TrtBackend(full_dir, cuda_graph=True)
    roi_be = TrtBackend(roi_dir, cuda_graph=True)
    full_pipe = MattingPipeline(full_be, full_geo, obj_mem_window=200)
    roi_pipe = MattingPipeline(roi_be, roi_geo, obj_mem_window=200)

    results = {}
    scenarios = [
        ("studio_s1_fixed", "sample1", [0.42] * args.frames),
        ("studio_s2_fixed", "sample2", [0.42] * args.frames),
        (
            "studio_s1_sudden_zoom",
            "sample1",
            [0.42] * (args.frames // 2) + [0.42 + 0.50 * (k / max(1, args.frames - args.frames // 2 - 1))
                                           for k in range(args.frames - args.frames // 2)],
        ),
    ]

    print("\n| Scenario | Variant | Alpha p50 / p95 (ms) | Synced FPS | Speedup | ROI/Full Frames | MAD×1000 | dtSSD×1000 | Wrong Patch |")
    print("| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |")

    for name, sample, scales in scenarios:
        bgrs, msk = load_sample_bgr(sample, args.frames)
        scales = scales[:len(bgrs)]
        frames_gpu, mask0_gpu = make_studio_canvas_clip(bgrs, msk, full_geo.width, full_geo.height, scales)
        init_cov = float(mask0_gpu.mean().item())

        r_full, a_full = run_full_reference(full_pipe, frames_gpu, mask0_gpu)
        r_fix, a_fix = run_roi_variant(full_pipe, roi_pipe, frames_gpu, mask0_gpu, enable_fallback=False)
        r_safe, a_safe = run_roi_variant(full_pipe, roi_pipe, frames_gpu, mask0_gpu, enable_fallback=True)

        m_fix = alpha_metrics(a_fix, a_full)
        m_safe = alpha_metrics(a_safe, a_full)

        print(f"| {name} (`cov={init_cov:.3f}`) | **Full Native** | `{r_full['alpha_p50_ms']} / {r_full['alpha_p95_ms']}` | `{r_full['synced_fps']}` | `1.00x` | `0 / {len(frames_gpu)}` | `REF` | `REF` | `0 px` |")
        print(f"| {name} | Fixed ROI (no guard) | `{r_fix['alpha_p50_ms']} / {r_fix['alpha_p95_ms']}` | `{r_fix['synced_fps']}` | `{r_full['alpha_p50_ms']/r_fix['alpha_p50_ms']:.2f}x` | `{r_fix['roi_frames']} / {r_fix['full_frames']}` | `{m_fix['mad_x1000']:.4f}` | `{m_fix['dtssd_x1000']:.4f}` | `{m_fix['largest_wrong_patch_pixels']} px` |")
        print(f"| {name} | **SafeRoi (24px guard)** | `{r_safe['alpha_p50_ms']} / {r_safe['alpha_p95_ms']}` | `{r_safe['synced_fps']}` | `{r_full['alpha_p50_ms']/r_safe['alpha_p50_ms']:.2f}x` | `{r_safe['roi_frames']} / {r_safe['full_frames']}` | `{m_safe['mad_x1000']:.4f}` | `{m_safe['dtssd_x1000']:.4f}` | `{m_safe['largest_wrong_patch_pixels']} px` |")

        results[name] = {
            "init_coverage": round(init_cov, 5),
            "full": r_full,
            "fixed_roi": dict(r_fix, mad_x1000=round(float(m_fix["mad_x1000"]), 4),
                              dtssd_x1000=round(float(m_fix["dtssd_x1000"]), 4),
                              wrong_patch_px=int(m_fix["largest_wrong_patch_pixels"])),
            "safe_roi": dict(r_safe, mad_x1000=round(float(m_safe["mad_x1000"]), 4),
                             dtssd_x1000=round(float(m_safe["dtssd_x1000"]), 4),
                             wrong_patch_px=int(m_safe["largest_wrong_patch_pixels"])),
        }
        del frames_gpu, mask0_gpu, a_full, a_fix, a_safe
        torch.cuda.empty_cache()

    out_path = REPO_ROOT / "work" / f"roi_vs_full_{full_geo.width}x{full_geo.height}_vs_{roi_geo.width}x{roi_geo.height}.json"
    out_path.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"\nSaved JSON -> {out_path}")


if __name__ == "__main__":
    main()
