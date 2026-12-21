"""Portable Real-Time Zero-Copy & Blackwell (RTX 5060 Ti / RTX 5090) Benchmark & Verification Harness.

Run from the repository root:
    python -m tools.bench_realtime_matrix --resolutions 1080p,1440p,4k --soak-frames 1500
    python -m tools.bench_realtime_matrix --resolutions 1080p --soak-frames 300 --skip-nvdec   # quick smoke test

What this harness tests and records (JSON + Markdown report under work/):
  1. Environment & idle GPU check (nvidia-smi, CUDA, PyTorch, TensorRT, plugin DLL symbols).
  2. Live unpack & camera dedup verification (`tools.check_live_perf`: kUnpack4 __byte_perm).
  3. Clean TensorRT engine builds (`--opt-level 3 --strategies auto`) for any missing resolutions.
  4. Per-resolution Zero-Copy VRAM benchmark (96 frames):
       - Planar RGB Zero-Copy (`queued / synced FPS`, `alpha_ready p50/p95/p99`, peak VRAM)
       - Direct `RGBA8` Zero-Copy + Shared Linear `R32F` Output (`maeSetImageLayout(1)` + `_into`)
       - Accuracy gate (`MAD×1000`, `dtSSD×1000`, `largest_wrong_patch_pixels`)
  5. Real-Time 4K Hybrid `GuidedRGB` (`1080p -> 4K` and `1440p -> 4K` if 1440p built):
       - Standalone `maeGuidedUpsample4K` latency (`p50/p95`)
       - End-to-end 4K `queued / synced FPS`, `4K alpha_ready p50/p95/p99`, peak VRAM
  6. Long-Running 3-Slot GPU Ring-Buffer Soak Test (`--soak-frames`, default 1500 frames):
       - Per-window FPS, `alpha_ready p50/p95/p99/max`, `memorize` jitter
       - VRAM leak check, `obj_mem` plateau (`obj_mem_window=200`, 0 NaNs), GPU temp/clock/power
  7. End-to-End GPU Video (`--video-io gpu`: NVDEC + TensorRT + NVENC H.264) on 1080p.
"""
import argparse
import ctypes
import gc
import json
import platform
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np
import torch

from matanyone_e_trt import plugin
from matanyone_e_trt.pipeline import MattingPipeline
from matanyone_e_trt.project import load_geometry
from matanyone_e_trt.trt_runtime import TrtBackend, time_engines
from matanyone_e_trt.trt_utils import import_tensorrt
from matanyone_e_trt.validate import alpha_metrics

REPO_ROOT = Path(__file__).resolve().parent.parent
RES_MAP: Dict[str, Tuple[int, int]] = {
    "720p": (1280, 720),
    "1080p": (1920, 1080),
    "1440p": (2560, 1440),
    "4k": (3840, 2160),
}
TARGETS_5090_MS: Dict[str, Tuple[float, float]] = {
    "1080p": (120.0, 8.33),
    "1440p": (90.0, 11.11),
    "4k": (60.0, 16.67),
}


def gpu_telemetry() -> Dict:
    out = subprocess.check_output(
        [
            "nvidia-smi",
            "--query-gpu=name,driver_version,temperature.gpu,clocks.gr,power.draw,memory.used,memory.total,utilization.gpu",
            "--format=csv,noheader,nounits",
        ],
        text=True,
    ).strip().splitlines()[0].split(",")
    return {
        "gpu_name": out[0].strip(),
        "driver": out[1].strip(),
        "temp_c": int(out[2].strip()),
        "clock_mhz": int(out[3].strip()),
        "power_w": float(out[4].strip()),
        "vram_used_mb": int(out[5].strip()),
        "vram_total_mb": int(out[6].strip()),
        "util_pct": int(out[7].strip()),
    }


def slugify(name: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", name.lower()).strip("_")


def load_plugin_cdll():
    lib = ctypes.CDLL(str(plugin.library_path()))
    lib.maeSetImageLayout.argtypes = [ctypes.c_int]
    lib.maeSetImageLayout.restype = None
    lib.maeUnpackRgba.argtypes = [
        ctypes.c_void_p, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_void_p, ctypes.c_void_p
    ]
    lib.maeUnpackRgba.restype = ctypes.c_int
    lib.maeGuidedUpsample4K.argtypes = [
        ctypes.c_void_p, ctypes.c_int, ctypes.c_int, ctypes.c_int,
        ctypes.c_void_p, ctypes.c_int, ctypes.c_int, ctypes.c_float,
        ctypes.c_void_p, ctypes.c_void_p,
    ]
    lib.maeGuidedUpsample4K.restype = ctypes.c_int
    return lib


def ensure_model(width: int, height: int, opt_level: int, workspace_gb: float, rebuild: bool) -> Path:
    mdir = REPO_ROOT / "work" / f"{width}x{height}"
    needed = ("encode.engine", "read.engine", "decode.engine", "mask_encode.engine", "memorize.engine", "deep_update.engine")
    if not rebuild and mdir.is_dir() and all((mdir / "engines" / e).is_file() for e in needed):
        print(f"  [reuse] {mdir}")
        return mdir
    if rebuild and mdir.is_dir():
        shutil.rmtree(mdir)
    print(f"  [build] {width}x{height} (--pipelines video --opt-level {opt_level} --strategies auto --workspace-gb {workspace_gb})")
    subprocess.run(
        [
            sys.executable, "-m", "matanyone_e_trt.convert",
            "--width", str(width), "--height", str(height),
            "--pipelines", "video",
            "--opt-level", str(opt_level),
            "--strategies", "auto",
            "--workspace-gb", str(workspace_gb),
        ],
        cwd=REPO_ROOT,
        check=True,
    )
    return mdir


def load_clip_rgba_gpu(width: int, height: int, max_frames: int = 96):
    clip = REPO_ROOT / "third_party/MatAnyone-E/inputs/video/test-sample1"
    mask_p = REPO_ROOT / "third_party/MatAnyone-E/inputs/mask/test-sample1.png"
    if not clip.is_dir() or not mask_p.is_file():
        raise FileNotFoundError(
            f"Sample clip not found at {clip}. Run `python -m matanyone_e_trt.convert` once to fetch third_party/MatAnyone-E."
        )
    frames = []
    for idx, fp in enumerate(sorted(clip.glob("*.jpg"))):
        if idx >= max_frames:
            break
        im = cv2.imread(str(fp), cv2.IMREAD_COLOR)
        if (im.shape[1], im.shape[0]) != (width, height):
            im = cv2.resize(im, (width, height), interpolation=cv2.INTER_CUBIC if width > im.shape[1] else cv2.INTER_LINEAR)
        rgb = cv2.cvtColor(im, cv2.COLOR_BGR2RGB)
        rgba = np.empty((height, width, 4), dtype=np.uint8)
        rgba[..., :3] = rgb
        rgba[..., 3] = 255
        frames.append(torch.from_numpy(rgba).cuda().contiguous())
    m = cv2.imread(str(mask_p), cv2.IMREAD_GRAYSCALE)
    if (m.shape[1], m.shape[0]) != (width, height):
        m = cv2.resize(m, (width, height), interpolation=cv2.INTER_NEAREST)
    return frames, (torch.from_numpy(m).cuda().float() / 255.0)


def pingpong_idx(step: int, n: int) -> int:
    period = 2 * (n - 1)
    k = step % period
    return k if k < n else period - k


def bench_zerocopy(
    lib,
    mdir: Path,
    rgba_frames: List[torch.Tensor],
    mask_t: torch.Tensor,
    direct_rgba: bool,
    collect_alphas: bool = True,
    guide_4k_frames: Optional[List[torch.Tensor]] = None,
) -> Tuple[Dict, Optional[np.ndarray]]:
    lib.maeSetImageLayout(0)
    geo = load_geometry(mdir)
    backend = TrtBackend(mdir, cuda_graph=True)
    pipe = MattingPipeline(backend, geo, obj_mem_window=200)
    stream = backend.stream
    prod_stream = torch.cuda.Stream()
    H, W, h_img, w_img = geo.H, geo.W, geo.height, geo.width

    temp_rgb = torch.empty((1, 3, h_img, w_img), dtype=torch.uint8, device="cuda")
    rgba_ring = [torch.empty((h_img, w_img, 4), dtype=torch.uint8, device="cuda") for _ in range(2)]
    rgba_views = [r.view(-1)[:3 * h_img * w_img].view(1, 3, h_img, w_img) for r in rgba_ring]
    out_shared_ring = [torch.zeros((1, 1, H, W), dtype=torch.float32, device="cuda") for _ in range(2)]
    out_4k_ring = [torch.zeros((2160, 3840), dtype=torch.float32, device="cuda") for _ in range(2)] if guide_4k_frames else None
    prod_fence = [torch.cuda.Event() for _ in range(2)]
    ev0, ev1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)

    def init0():
        lib.maeSetImageLayout(0)
        with torch.cuda.stream(stream):
            lib.maeUnpackRgba(rgba_frames[0].data_ptr(), h_img, w_img, 0, pipe.image.data_ptr(), stream.cuda_stream)
            a0 = pipe.start(pipe.image, mask_t, n_warmup=10)
            if guide_4k_frames is not None:
                lib.maeGuidedUpsample4K(
                    a0.data_ptr(), h_img, w_img, W, guide_4k_frames[0].data_ptr(),
                    2160, 3840, ctypes.c_float(1e-3), out_4k_ring[0].data_ptr(), stream.cuda_stream
                )
                a0 = out_4k_ring[0]
        pipe.sync()
        return a0

    def step_frame(fi: int, sync_each: bool):
        slot = fi % 2
        if sync_each:
            with torch.cuda.stream(prod_stream):
                rgba_ring[slot].copy_(rgba_frames[fi])
                prod_fence[slot].record(prod_stream)
        with torch.inference_mode(), torch.cuda.stream(stream):
            if sync_each:
                stream.wait_event(prod_fence[slot])
                ev0.record(stream)
            else:
                rgba_ring[slot].copy_(rgba_frames[fi])

            if direct_rgba:
                # Stock 2-plugin decode engines let Myelin copy `image` (3*H*W bytes) via __myl_Move,
                # which truncates the bottom 25% of a 4*H*W RGBA8 buffer if read raw. Unpack in-place
                # on GPU directly into fixed-address pipe.image (~8-32 us on RTX 5090, 0 extra D2D copy,
                # CUDA-Graph-safe for arbitrary ring-buffer addresses, zero OOB reads).
                lib.maeUnpackRgba(rgba_ring[slot].data_ptr(), h_img, w_img, 0, pipe.image.data_ptr(), stream.cuda_stream)
                img_in = pipe.image
            else:
                lib.maeUnpackRgba(rgba_ring[slot].data_ptr(), h_img, w_img, 0, temp_rgb.data_ptr(), stream.cuda_stream)
                pipe.image.copy_(temp_rgb)
                img_in = pipe.image

            st = pipe.state
            pipe.ti += 1
            feats = backend("encode", image=img_in)
            read_inputs = {k: st[k] for k in st if k.startswith("last_")}
            out_r = backend(
                "read", key=feats["key"], selection_logits=feats["selection_logits"],
                uncert_cur=feats["uncert_cur"], **read_inputs, **pipe.memory.inputs()
            )
            mask16 = pipe._mask16[1] if st["last_mask16"] is pipe._mask16[0] else pipe._mask16[0]
            into = {"mask16": mask16, "mask": out_shared_ring[slot]} if direct_rgba else {"mask16": mask16}
            out_d = backend(
                "decode", _into=into, image=img_in,
                pix_decode=feats["pix_decode"], visual=out_r["visual"],
                last_mask16=st["last_mask16"], obj_values=st["obj_values"],
                **{pipe._decoder_sensory: st[pipe._decoder_sensory]},
                f8=feats["f8"], f4=feats["f4"], stem=feats["stem"],
            )
            st["frame_alpha"] = out_d["frame_alpha"]
            st["last_mask16"] = mask16
            for nm in ("g16", "g8", "g4", "g2", "g1"):
                st[nm] = out_d[nm]
            cropped = pipe._crop(out_d["mask"])
            if guide_4k_frames is not None:
                g4k = guide_4k_frames[fi % len(guide_4k_frames)]
                lib.maeGuidedUpsample4K(
                    cropped.data_ptr(), h_img, w_img, W, g4k.data_ptr(),
                    2160, 3840, ctypes.c_float(1e-3), out_4k_ring[slot].data_ptr(), stream.cuda_stream
                )
                view = out_4k_ring[slot]
            else:
                view = cropped
            if sync_each:
                ev1.record(stream)
            pipe._encode_mask(st["frame_alpha"], out_d["mask"], feats)
            if pipe.ti - pipe.last_mem_ti >= pipe.geo.mem_every:
                pipe._memorize(feats, reset=False)
            st["last_uncert"].copy_(feats["uncert_next"])
        if sync_each:
            ev1.synchronize()
            return view, ev0.elapsed_time(ev1)
        return view, 0.0

    # Warm up CUDA graphs
    init0()
    for wi in range(1, min(13, len(rgba_frames))):
        step_frame(wi, sync_each=True)
    pipe.sync()

    alphas = None
    if collect_alphas:
        a0 = init0()
        arrs = [a0.float().cpu().numpy().astype(np.float16)]
        for fi in range(1, len(rgba_frames)):
            v, _ = step_frame(fi, sync_each=True)
            pipe.sync()
            arrs.append(v.float().cpu().numpy().astype(np.float16))
        alphas = np.stack(arrs)

    # Synced pass
    torch.cuda.reset_peak_memory_stats()
    init0()
    lats = []
    t0 = time.perf_counter()
    for fi in range(1, len(rgba_frames)):
        _, ms = step_frame(fi, sync_each=True)
        if fi >= 5:
            lats.append(ms)
    pipe.sync()
    synced_fps = (len(rgba_frames) - 1) / (time.perf_counter() - t0)
    peak_mb = torch.cuda.max_memory_allocated() / 2**20

    # Queued pass
    init0()
    for wi in range(1, min(13, len(rgba_frames))):
        step_frame(wi, sync_each=False)
    pipe.sync()
    init0()
    tq0 = time.perf_counter()
    for fi in range(1, len(rgba_frames)):
        step_frame(fi, sync_each=False)
    pipe.sync()
    queued_fps = (len(rgba_frames) - 1) / (time.perf_counter() - tq0)

    lib.maeSetImageLayout(0)
    p50, p95, p99 = np.percentile(lats, [50, 95, 99])
    del pipe, backend, rgba_ring, out_shared_ring, out_4k_ring
    torch.cuda.empty_cache()
    return {
        "queued_fps": round(float(queued_fps), 2),
        "synced_fps": round(float(synced_fps), 2),
        "alpha_p50_ms": round(float(p50), 2),
        "alpha_p95_ms": round(float(p95), 2),
        "alpha_p99_ms": round(float(p99), 2),
        "alpha_fps": round(1000.0 / float(p50), 1),
        "peak_vram_mb": round(float(peak_mb), 1),
    }, alphas


def bench_guided_kernel(lib, mask_lo: torch.Tensor, rgba_4k_sample: torch.Tensor) -> Dict:
    d_lo = mask_lo.contiguous()
    h_lo, w_lo = d_lo.shape
    d_hi = torch.empty((2160, 3840), dtype=torch.float32, device="cuda")
    s = torch.cuda.current_stream()
    ev0, ev1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    for _ in range(30):
        lib.maeGuidedUpsample4K(
            d_lo.data_ptr(), h_lo, w_lo, w_lo, rgba_4k_sample.data_ptr(),
            2160, 3840, ctypes.c_float(1e-3), d_hi.data_ptr(), s.cuda_stream
        )
    s.synchronize()
    kts = []
    for _ in range(100):
        ev0.record(s)
        lib.maeGuidedUpsample4K(
            d_lo.data_ptr(), h_lo, w_lo, w_lo, rgba_4k_sample.data_ptr(),
            2160, 3840, ctypes.c_float(1e-3), d_hi.data_ptr(), s.cuda_stream
        )
        ev1.record(s)
        ev1.synchronize()
        kts.append(ev0.elapsed_time(ev1))
    return {"p50_ms": round(float(np.median(kts)), 3), "p95_ms": round(float(np.percentile(kts, 95)), 3)}


def run_soak_1080p(mdir: Path, total_frames: int) -> Dict:
    clip = REPO_ROOT / "third_party/MatAnyone-E/inputs/video/test-sample1"
    mask_p = REPO_ROOT / "third_party/MatAnyone-E/inputs/mask/test-sample1.png"
    frames = []
    for fp in sorted(clip.glob("*.jpg"))[:96]:
        im = cv2.resize(cv2.imread(str(fp)), (1920, 1080), interpolation=cv2.INTER_CUBIC)
        rgb = cv2.cvtColor(im, cv2.COLOR_BGR2RGB)
        frames.append(torch.from_numpy(np.ascontiguousarray(rgb.transpose(2, 0, 1)[None])).cuda())
    mask_t = torch.from_numpy(cv2.resize(cv2.imread(str(mask_p), cv2.IMREAD_GRAYSCALE), (1920, 1080), interpolation=cv2.INTER_NEAREST)).cuda().float() / 255.0

    geo = load_geometry(mdir)
    backend = TrtBackend(mdir, cuda_graph=True)
    pipe = MattingPipeline(backend, geo, obj_mem_window=200)
    stream = backend.stream
    prod_stream = torch.cuda.Stream()
    ring = [torch.empty((1, 3, 1080, 1920), dtype=torch.uint8, device="cuda") for _ in range(3)]
    fences = [torch.cuda.Event() for _ in range(3)]
    ev0, ev_a, ev_tot = (torch.cuda.Event(enable_timing=True) for _ in range(3))

    with torch.cuda.stream(stream):
        pipe.start(frames[0], mask_t, n_warmup=10)
    pipe.sync()
    for wi in range(1, 18):
        slot = wi % 3
        ring[slot].copy_(frames[pingpong_idx(wi, len(frames))])
        with torch.inference_mode(), torch.cuda.stream(stream):
            pipe.step(ring[slot])
    pipe.sync()

    gc.collect()
    torch.cuda.reset_peak_memory_stats()
    vram_start = torch.cuda.memory_allocated() / 2**20
    telem_start = gpu_telemetry()
    with torch.cuda.stream(stream):
        pipe.start(frames[0], mask_t, n_warmup=10)
    pipe.sync()

    a_lats, t_lats, mem_lats, norm_lats = [], [], [], []
    t0 = time.perf_counter()
    for fi in range(1, total_frames + 1):
        slot = fi % 3
        with torch.cuda.stream(prod_stream):
            ring[slot].copy_(frames[pingpong_idx(fi, len(frames))])
            fences[slot].record(prod_stream)
        is_mem = (pipe.ti + 1 - pipe.last_mem_ti >= pipe.geo.mem_every)
        with torch.inference_mode(), torch.cuda.stream(stream):
            stream.wait_event(fences[slot])
            ev0.record(stream)
            pipe.step(ring[slot], on_matte=lambda _: ev_a.record(stream))
            ev_tot.record(stream)
        ev_a.synchronize()
        ev_tot.synchronize()
        a_lats.append(ev0.elapsed_time(ev_a))
        tot_ms = ev0.elapsed_time(ev_tot)
        t_lats.append(tot_ms)
        (mem_lats if is_mem else norm_lats).append(tot_ms)
    pipe.sync()
    wall_s = time.perf_counter() - t0
    obj_max = float(pipe.state["obj_mem"].abs().max().item())
    has_nan = bool(torch.isnan(pipe.state["obj_mem"]).any().item() or torch.isnan(pipe.state["sensory"]).any().item())
    vram_end = torch.cuda.memory_allocated() / 2**20
    vram_peak = torch.cuda.max_memory_allocated() / 2**20
    telem_end = gpu_telemetry()
    del pipe, backend, ring, frames
    torch.cuda.empty_cache()
    return {
        "total_frames": total_frames,
        "wall_seconds": round(wall_s, 2),
        "avg_fps": round(total_frames / wall_s, 2),
        "alpha_p50_ms": round(float(np.percentile(a_lats, 50)), 2),
        "alpha_p95_ms": round(float(np.percentile(a_lats, 95)), 2),
        "alpha_p99_ms": round(float(np.percentile(a_lats, 99)), 2),
        "alpha_max_ms": round(float(np.max(a_lats)), 2),
        "memorize_jitter_ms": round(float(np.median(mem_lats) - np.median(norm_lats)), 2),
        "obj_mem_max": round(obj_max, 1),
        "has_nan": has_nan,
        "vram_leak_mb": round(vram_end - vram_start, 2),
        "vram_peak_mb": round(vram_peak, 1),
        "temp_start_end_c": [telem_start["temp_c"], telem_end["temp_c"]],
        "clock_start_end_mhz": [telem_start["clock_mhz"], telem_end["clock_mhz"]],
    }


def bench_nvdec_nvenc_1080p(mdir: Path) -> Dict:
    tmp_dir = REPO_ROOT / "work" / "_bench_nvdec"
    tmp_dir.mkdir(parents=True, exist_ok=True)
    mp4_raw = tmp_dir / "clip_1080p_raw.mp4"
    mp4_h264 = tmp_dir / "clip_1080p_h264.mp4"
    mask_1080 = tmp_dir / "mask_1080p.png"
    clip = REPO_ROOT / "third_party/MatAnyone-E/inputs/video/test-sample1"
    mask_p = REPO_ROOT / "third_party/MatAnyone-E/inputs/mask/test-sample1.png"

    if not mp4_h264.is_file():
        imgs = sorted(clip.glob("*.jpg"))[:96]
        vw = cv2.VideoWriter(str(mp4_raw), cv2.VideoWriter_fourcc(*"mp4v"), 30.0, (1920, 1080))
        for fp in imgs:
            vw.write(cv2.resize(cv2.imread(str(fp)), (1920, 1080), interpolation=cv2.INTER_CUBIC))
        vw.release()
        ffmpeg = shutil.which("ffmpeg")
        if ffmpeg:
            subprocess.run([ffmpeg, "-y", "-i", str(mp4_raw), "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "18", str(mp4_h264)],
                           check=True, capture_output=True)
        else:
            mp4_h264 = mp4_raw
    if not mask_1080.is_file():
        m0 = cv2.imread(str(mask_p), cv2.IMREAD_GRAYSCALE)
        cv2.imwrite(str(mask_1080), cv2.resize(m0, (1920, 1080), interpolation=cv2.INTER_NEAREST))

    res = subprocess.run(
        [
            sys.executable, "-m", "matanyone_e_trt.run",
            "--model", str(mdir), "-i", str(mp4_h264), "-m", str(mask_1080),
            "-o", str(tmp_dir / "out"), "--video-io", "gpu",
        ],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
    )
    summary_line = ""
    for line in (res.stdout + "\n" + res.stderr).splitlines():
        if "FPS once running" in line:
            summary_line = line.strip()
    return {"returncode": res.returncode, "summary": summary_line}


def write_markdown_report(report: Dict, md_path: Path):
    env = report["env"]
    counts = ", ".join(f"{k}: {v.get('frames', '?')}f" for k, v in report["resolutions"].items())
    lines = [
        f"# MatAnyone-E-Fast Benchmark Report — {env['gpu_name']}",
        "",
        f"- **GPU:** `{env['gpu_name']}` ({env['vram_total_mb']} MB VRAM, Driver `{env['driver']}`)",
        f"- **Stack:** `{env['os']}` | PyTorch `{env['torch']}` | CUDA `{env['cuda']}` | TensorRT `{env['tensorrt']}`",
        "",
        f"## 1. Zero-Copy VRAM Matrix ({counts})",
        "",
        "| Resolution | Mode | `queued / synced` FPS | `alpha_ready` (`p50 / p95 / p99`) | Target (`5090`) | `MAD×1000` | Wrong Patch | Alpha Sanity | Peak VRAM |",
        "| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for res_key, rdata in report["resolutions"].items():
        tgt_str = f"{TARGETS_5090_MS[res_key][0]:.0f} FPS ({TARGETS_5090_MS[res_key][1]} ms)" if res_key in TARGETS_5090_MS else "—"
        san = rdata.get("alpha_sanity", {})
        for mode_label, key in (("Planar RGB ZC", "planar_zc"), ("Direct RGBA8 + Shared R32F", "direct_rgba_zc")):
            d = rdata[key]
            acc = rdata.get("direct_rgba_accuracy", {}) if key == "direct_rgba_zc" else {}
            mad = f"{acc['mad_x1000']:.4f}" if "mad_x1000" in acc else "REF"
            wp = f"{acc['wrong_patch_px']} px" if "wrong_patch_px" in acc else "0 px"
            mean_key = "planar_mean_alpha" if key == "planar_zc" else "rgba_mean_alpha"
            if mean_key in san:
                f0_m, clip_m = san[mean_key]
                ok_flag = san.get("ok", True)
                san_str = f"{'PASS' if ok_flag else 'FAIL'} (`f0={f0_m:.3f}`, `avg={clip_m:.3f}`)"
            else:
                san_str = "—"
            lines.append(
                f"| **{res_key}** | {mode_label} | `{d['queued_fps']} / {d['synced_fps']} FPS` | "
                f"`{d['alpha_p50_ms']} / {d['alpha_p95_ms']} / {d['alpha_p99_ms']} ms` (`{d['alpha_fps']} FPS`) | "
                f"{tgt_str} | `{mad}` | `{wp}` | {san_str} | `{d['peak_vram_mb']} MB` |"
            )

    for key, result in report["resolutions"].items():
        if result.get("alpha_sanity", {}).get("ok") is False:
            lines += ["", f"**Invalid {key} alpha.** Discard these timings and any hybrid "
                      f"timings using {key} as the source."]

    if report.get("hybrid_4k_guided"):
        lines += [
            "",
            "## 2. Real-Time 4K Hybrid `maeGuidedUpsample4K`",
            "",
            "| Source → Output | `queued / synced` FPS | `4K alpha_ready` (`p50 / p95 / p99`) | Kernel (`p50 / p95`) | Peak VRAM |",
            "| :--- | :---: | :---: | :---: | :---: |",
        ]
        for hk, hd in report["hybrid_4k_guided"].items():
            e2e, kn = hd["e2e"], hd["kernel"]
            lines.append(
                f"| **{hk}** | `{e2e['queued_fps']} / {e2e['synced_fps']} FPS` | "
                f"`{e2e['alpha_p50_ms']} / {e2e['alpha_p95_ms']} / {e2e['alpha_p99_ms']} ms` (`{e2e['alpha_fps']} FPS`) | "
                f"`{kn['p50_ms']} / {kn['p95_ms']} ms` | `{e2e['peak_vram_mb']} MB` |"
            )

    if report.get("soak_1080p"):
        sk = report["soak_1080p"]
        lines += [
            "",
            f"## 3. 3-Slot GPU Ring-Buffer Soak Test (`1080p`, `{sk['total_frames']}` frames)",
            "",
            f"- **Avg FPS:** `{sk['avg_fps']} FPS` (`{sk['wall_seconds']} s`)",
            f"- **Alpha Ready (`p50 / p95 / p99 / max`):** `{sk['alpha_p50_ms']} / {sk['alpha_p95_ms']} / {sk['alpha_p99_ms']} / {sk['alpha_max_ms']} ms`",
            f"- **`memorize` jitter (`on_matte` post-alpha):** `+{sk['memorize_jitter_ms']} ms`",
            f"- **`obj_mem` max (`obj_mem_window=200`):** `{sk['obj_mem_max']}` (`has_nan={sk['has_nan']}`)",
            f"- **VRAM leak / peak:** `{sk['vram_leak_mb']} MB` / `{sk['vram_peak_mb']} MB`",
            f"- **GPU Temp / Clock:** `{sk['temp_start_end_c'][0]}→{sk['temp_start_end_c'][1]}°C` | `{sk['clock_start_end_mhz'][0]}→{sk['clock_start_end_mhz'][1]} MHz`",
        ]

    if report.get("nvdec_nvenc_1080p"):
        nv = report["nvdec_nvenc_1080p"]
        lines += ["", "## 4. End-to-End GPU Video (`--video-io gpu`, NVDEC+NVENC)", "", f"- `rc={nv['returncode']}`: `{nv['summary']}`"]

    md_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--resolutions", default="1080p,1440p,4k", help="Comma-separated: 720p,1080p,1440p,4k")
    p.add_argument("--opt-level", type=int, default=3)
    p.add_argument("--workspace-gb", type=float, default=4.0, help="Use 3.0 on 8 GB GPUs, 8.0+ on RTX 5090")
    p.add_argument("--clear-timing-cache", action="store_true", help="Delete work/timing-*.cache before building")
    p.add_argument("--rebuild", action="store_true", help="Force rebuild engines for requested resolutions")
    p.add_argument("--soak-frames", type=int, default=1500, help="Frames for 1080p 3-slot GPU ring-buffer soak (0 to skip)")
    p.add_argument("--skip-nvdec", action="store_true", help="Skip NVDEC+NVENC video I/O test")
    args = p.parse_args()

    telem = gpu_telemetry()
    trt = import_tensorrt()
    print(f"=== GPU: {telem['gpu_name']} ({telem['vram_total_mb']} MB) | util={telem['util_pct']}% | temp={telem['temp_c']}C ===")
    if telem["util_pct"] > 15:
        print("WARNING: GPU utilization > 15%! Stop other GPU workloads before benchmarking or timing caches will be polluted.")

    if args.clear_timing_cache:
        for tc in (REPO_ROOT / "work").glob("timing-*.cache"):
            print(f"Removing timing cache: {tc}")
            tc.unlink()

    print("\n=== STEP 1: LIVE UNPACK & CAMERA DEDUP CHECK (tools.check_live_perf) ===")
    live_res = subprocess.run([sys.executable, "-m", "tools.check_live_perf"], cwd=REPO_ROOT, capture_output=True, text=True, check=True)
    print(live_res.stdout.strip())

    lib = load_plugin_cdll()
    res_list = [r.strip().lower() for r in args.resolutions.split(",") if r.strip()]
    report: Dict = {
        "env": {
            "gpu_name": telem["gpu_name"],
            "driver": telem["driver"],
            "vram_total_mb": telem["vram_total_mb"],
            "os": f"{platform.system()} {platform.release()}",
            "torch": torch.__version__,
            "cuda": torch.version.cuda,
            "tensorrt": trt.__version__,
        },
        "live_unpack_stdout": live_res.stdout.strip().splitlines(),
        "resolutions": {},
        "hybrid_4k_guided": {},
    }

    built_dirs: Dict[str, Path] = {}
    print("\n=== STEP 2: ENSURE ENGINES & BENCHMARK ZERO-COPY RESOLUTIONS ===")
    for rkey in res_list:
        w, h = RES_MAP[rkey]
        mdir = ensure_model(w, h, args.opt_level, args.workspace_gb, args.rebuild)
        built_dirs[rkey] = mdir
        geo = load_geometry(mdir)
        iso = {
            net: round(float(time_engines([mdir / "engines" / f"{net}.engine"], geo, passes=3, iters=50)[0]), 3)
            for net in ("encode", "read", "decode", "mask_encode")
        }
        # Keep frame count modest at native 4K on low-VRAM cards
        max_f = 48 if (rkey == "4k" and telem["vram_total_mb"] < 12000) else 96
        rgba_frames, mask_t = load_clip_rgba_gpu(w, h, max_frames=max_f)
        planar_res, ref_a = bench_zerocopy(lib, mdir, rgba_frames, mask_t, direct_rgba=False, collect_alphas=True)
        rgba_res, zc_a = bench_zerocopy(lib, mdir, rgba_frames, mask_t, direct_rgba=True, collect_alphas=True)
        init_cov = float(mask_t.mean().item())
        p_f0, p_avg = float(ref_a[0].mean(dtype=np.float64)), float(ref_a.mean(dtype=np.float64))
        r_f0, r_avg = float(zc_a[0].mean(dtype=np.float64)), float(zc_a.mean(dtype=np.float64))
        has_nan = bool(np.isnan(ref_a).any() or np.isnan(zc_a).any())
        # Guard against two collapsed/empty masks reporting MAD=0.0000 as a false pass.
        min_cov = 0.25 * init_cov if init_cov > 0.01 else 0.0
        # An infinite mean passes a lower-bound check, and tiny foreground masks
        # have min_cov=0. Neither case should hide an invalid first matte.
        means_finite = bool(np.isfinite([p_f0, r_f0, p_avg, r_avg]).all())
        nonempty = init_cov == 0 or (p_f0 > 0 and r_f0 > 0)
        sanity_ok = (not has_nan and means_finite and nonempty
                     and p_f0 >= min_cov and r_f0 >= min_cov
                     and p_avg >= min_cov * 0.5 and r_avg >= min_cov * 0.5)
        alpha_sanity = {
            "init_mask_coverage": round(init_cov, 5),
            "planar_mean_alpha": [round(p_f0, 5), round(p_avg, 5)],
            "rgba_mean_alpha": [round(r_f0, 5), round(r_avg, 5)],
            "has_nan": has_nan,
            "ok": sanity_ok,
        }
        am = alpha_metrics(zc_a, ref_a)
        acc = {
            "mad_x1000": round(float(am["mad_x1000"]), 4),
            "dtssd_x1000": round(float(am["dtssd_x1000"]), 4),
            "wrong_patch_px": int(am["largest_wrong_patch_pixels"]),
        }
        report["resolutions"][rkey] = {
            "frames": len(rgba_frames),
            "isolated_ms": iso,
            "planar_zc": planar_res,
            "direct_rgba_zc": rgba_res,
            "direct_rgba_accuracy": acc,
            "alpha_sanity": alpha_sanity,
        }
        print(f"  [{rkey:5s}] iso={iso}")
        print(f"          Planar ZC : {planar_res['queued_fps']}/{planar_res['synced_fps']} FPS | alpha p50={planar_res['alpha_p50_ms']} ms ({planar_res['alpha_fps']} FPS)")
        print(f"          RGBA8  ZC : {rgba_res['queued_fps']}/{rgba_res['synced_fps']} FPS | alpha p50={rgba_res['alpha_p50_ms']} ms | acc={acc}")
        print(f"          Sanity    : {'PASS' if sanity_ok else 'FAIL (COLLAPSED/EMPTY ALPHA!)'} | init={init_cov:.4f} | planar=({p_f0:.4f},{p_avg:.4f}) | rgba=({r_f0:.4f},{r_avg:.4f})")
        del rgba_frames, mask_t, ref_a, zc_a
        torch.cuda.empty_cache()

    # Step 3: Real-Time 4K Hybrid GuidedRGB (1080p -> 4K and 1440p -> 4K)
    hybrid_sources = [k for k in ("1080p", "1440p") if k in built_dirs]
    if hybrid_sources:
        print("\n=== STEP 3: REAL-TIME 4K HYBRID GUIDED-RGB (maeGuidedUpsample4K) ===")
        rgba_4k_pool, _ = load_clip_rgba_gpu(3840, 2160, max_frames=32)
        for src_k in hybrid_sources:
            w, h = RES_MAP[src_k]
            rgba_src, mask_src = load_clip_rgba_gpu(w, h, max_frames=66)
            kn = bench_guided_kernel(lib, mask_src, rgba_4k_pool[10])
            e2e, _ = bench_zerocopy(lib, built_dirs[src_k], rgba_src, mask_src, direct_rgba=True, collect_alphas=False, guide_4k_frames=rgba_4k_pool)
            tag = f"{src_k}_to_4k_GuidedRGB"
            report["hybrid_4k_guided"][tag] = {"kernel": kn, "e2e": e2e}
            print(f"  [{tag}] kernel p50/p95={kn['p50_ms']}/{kn['p95_ms']} ms | "
                  f"E2E {e2e['queued_fps']}/{e2e['synced_fps']} FPS | 4K alpha p50={e2e['alpha_p50_ms']} ms ({e2e['alpha_fps']} FPS) | VRAM={e2e['peak_vram_mb']} MB")
            del rgba_src, mask_src
            torch.cuda.empty_cache()
        del rgba_4k_pool
        torch.cuda.empty_cache()

    if args.soak_frames > 0 and "1080p" in built_dirs:
        print(f"\n=== STEP 4: 3-SLOT GPU RING-BUFFER SOAK TEST ({args.soak_frames} FRAMES, 1080p) ===")
        sk = run_soak_1080p(built_dirs["1080p"], args.soak_frames)
        report["soak_1080p"] = sk
        print(f"  [Soak {args.soak_frames}f] avg={sk['avg_fps']} FPS | alpha p50/p99/max={sk['alpha_p50_ms']}/{sk['alpha_p99_ms']}/{sk['alpha_max_ms']} ms | "
              f"obj_max={sk['obj_mem_max']} (nan={sk['has_nan']}) | leak={sk['vram_leak_mb']} MB")

    if not args.skip_nvdec and "1080p" in built_dirs:
        print("\n=== STEP 5: END-TO-END GPU VIDEO (NVDEC + TensorRT + NVENC, 1080p) ===")
        nv = bench_nvdec_nvenc_1080p(built_dirs["1080p"])
        report["nvdec_nvenc_1080p"] = nv
        print(f"  [NVDEC+NVENC] rc={nv['returncode']} | {nv['summary']}")

    gpu_slug = slugify(telem["gpu_name"])
    out_json = REPO_ROOT / "work" / f"bench_results_{gpu_slug}.json"
    out_md = REPO_ROOT / "work" / f"BENCH_REPORT_{gpu_slug}.md"
    out_json.write_text(json.dumps(report, indent=2), encoding="utf-8")
    write_markdown_report(report, out_md)
    print(f"\nSaved JSON report    -> {out_json}")
    print(f"Saved Markdown table -> {out_md}")


if __name__ == "__main__":
    main()
