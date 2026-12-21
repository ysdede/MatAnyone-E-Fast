# Blackwell (`sm_120`) & RTX 5090 Setup, Lessons Learned, and Benchmark Guide

This guide captures everything verified on **NVIDIA RTX 5060 Ti (`sm_120`, 8 GB, Windows 11)** and **NVIDIA L4 (`sm_89`, 24 GB, Ubuntu 24.04)** so you (or a coding agent on another machine such as an **RTX 5090**) can clone this repo, build cleanly on the first try, and run the exact same reproducible benchmark matrix.

---

## 1. Prerequisites & Clean Environment Setup

### Hardware / Driver / Toolkit
- **NVIDIA Driver:** `580+` (Windows `591+` recommended for RTX 50-series Blackwell `sm_120`).
- **CUDA Toolkit:** `12.8+` (`nvcc` must support `sm_120` / Blackwell).
- **C++ Compiler:**
  - **Windows:** Visual Studio 2022 (or 2019 Build Tools) with **Desktop development with C++** (CMake & Ninja are detected automatically by `python -m matanyone_e_trt.plugin`).
  - **Linux:** `g++ >= 11`, `cmake`, `ninja-build`.
- **FFmpeg (optional, for NVDEC+NVENC H.264 test):** `ffmpeg` on `PATH`.

### Python Virtual Environment (Isolated, `uv` recommended)
```bash
git clone https://github.com/ysdede/MatAnyone-E-Fast.git
cd MatAnyone-E-Fast

# Create an isolated venv (Python 3.11–3.13)
uv venv .venv --python 3.12
# Windows PowerShell: .\.venv\Scripts\Activate.ps1
# Linux/macOS:        source .venv/bin/activate

# Install PyTorch (CUDA 12.8/13.0 build supporting sm_120), TensorRT 10.16+, and repo deps
uv pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128
uv pip install tensorrt onnx opencv-python av tqdm numpy
```

### Build the Native CUDA / TensorRT Plugin Library
```bash
python -m matanyone_e_trt.plugin --clean
```
- Automatically downloads matching TensorRT headers (`NvInferRuntime.h`, etc.) if `TENSORRT_INCLUDE_DIR` is not set.
- Produces `plugin/build/mae_trt_plugin.dll` (Windows) or `plugin/build/libmae_trt_plugin.so` (Linux) with all Blackwell fixes, `kUnpack4 (__byte_perm)`, direct `RGBA8/BGRA8` zero-copy reads (`maeSetImageLayout`), and `maeGuidedUpsample4K`.

Verify the plugin library immediately:
```bash
python -m tools.check_live_perf
```

---

## 2. Single-Command Reproducible Benchmark Matrix (RTX 5090 / Real-Time)

Make sure **no other GPU workload is running** (`nvidia-smi` utilization `< 5%`) before building engines — otherwise TensorRT's `work/timing-*.cache` will record contended layer timings!

```bash
# Full RTX 5090 matrix (1080p, 1440p, native 4K + 4K Hybrid GuidedRGB + 1500f Ring-Buffer Soak + NVDEC/NVENC)
python -m tools.bench_realtime_matrix \
  --resolutions 1080p,1440p,4k \
  --workspace-gb 8 \
  --clear-timing-cache \
  --soak-frames 1500
```
*(On an 8 GB GPU like RTX 5060 Ti, pass `--resolutions 1080p --workspace-gb 3`.)*

Outputs generated automatically:
- `work/bench_results_<gpu_name>.json` — machine-readable timings, percentiles (`p50/p95/p99/max`), `MAD×1000`, `dtSSD×1000`, `wrong_patch_px`, soak telemetry.
- `work/BENCH_REPORT_<gpu_name>.md` — ready-to-compare Markdown table.

### Verified Performance Matrix (L4 vs RTX 5060 Ti vs RTX 5090, `--tiling 0` on `decode`)

| Resolution / Pipeline | Colab L4 (`sm_89`, 24 GB) | RTX 5060 Ti (`sm_120`, 8 GB) | **RTX 5090 (`sm_120`, 32 GB) Measured** | **Target** |
| :--- | :---: | :---: | :---: | :---: |
| **1080p Zero-Copy (`alpha_ready` / `synced`)** | `21.41 ms` (`19.15 ms` INT8) | **`18.68 ms` (`53.5 FPS`)** / `45.2 FPS` | **`4.91 ms` (`203.8 FPS`) / `172.76 FPS`** | ✅ 120 FPS |
| **1440p Zero-Copy (`alpha_ready` / `synced`)** | `~41.7 ms` | — | **`9.02 ms` (`110.8 FPS`) / `95.11 FPS`** | ✅ 90 FPS |
| **4K Hybrid `1080p → 4K GuidedRGB`** | `22.31 ms` (`44.8 FPS`) | **`19.17 ms` (`52.2 FPS`)**, `2.1 GB` VRAM | **`5.02 ms` (`199.2 FPS`) / `168.48 FPS`** (`0.094 ms` kernel) | ✅ 60 FPS |
| **4K Hybrid `1440p → 4K GuidedRGB`** *(recommended 4K)* | `42.11 ms` (`23.8 FPS`) | — | **`9.13 ms` (`109.5 FPS`) / `93.76 FPS`** (`0.092 ms` kernel) | ✅ 60 FPS |
| **Native 4K Zero-Copy (`alpha_ready` / `synced`)** | `95.06 ms` (`8.8 FPS`) | `88.94 ms` (`11.2 FPS`) / `9.53 FPS` | **`20.58 ms` (`48.6 FPS`) / `41.69 FPS`** | ❌ 60 FPS |
| **3× Concurrent 1080p Streams (Multi-Camera)** | — | — | **`187.3 FPS` agg. (`61.94 FPS`/stream)**, `MAD=0` | ✅ 3×60 FPS |

All stock resolutions verified with `MAD×1000 = 0.0000`, `dtSSD×1000 = 0.0000`, `wrong_patch = 0 px`, and non-empty alpha sanity PASS.

---

## 3. Hard-Won Engineering Lessons (Do Not Repeat These Dead Ends!)

1. **CRITICAL — Disable TensorRT Spatial Tiling (`--tiling 0`) on Plugin `decode` Engines (PR #15 / #16):**
   - TensorRT 10.16 `--tiling 3 (FULL)` inserts L2-tiling (`l2tc`) split convolutions in `up_16_8`/`up_8_4` whenever activations exceed L2 cache size, silently collapsing `decode.engine` to **empty alpha (`0.000`)** on Blackwell `sm_120`: at `1440p`/`4K` on 96 MB L2 GPUs (RTX 5090), and even at **`1080p`** on 32 MB L2 GPUs (RTX 5060 Ti).
   - `matanyone_e_trt/build.py` now defaults to `tiling=0` for all plugin `decode` / `decode_still` networks (3× faster builds, equal/better runtime latency, 100% valid alpha).
2. **Stock 2-Plugin `decode.engine` `RGBA8` Myelin `__myl_Move` Truncation (Fixed in PR #15):**
   - Because `image` is declared as `3*H*W` bytes (`frame_words`), Myelin's `__myl_Move` copies only `3*H*W` bytes into internal scratch when two plugins (`MaeSkipUp` + `MaeAlphaHead`) read `image`, truncating the bottom 25% of a `4*H*W` `RGBA8` buffer (`124,786 px` wrong patch at 4K).
   - Unpacking GPU-resident `RGBA8`/`BGRA8` in-place via `kUnpackRgba4` into the fixed-address planar `image` buffer (`8–32 µs` on RTX 5090) keeps CUDA Graphs constant across arbitrary ring-buffer slots with `MAD = 0.0000` and zero OOB reads.
3. **Always Clear `work/timing-*.cache` After Any Contended Run:**
   If another process was using the GPU during `convert`, TensorRT caches noisy tactic timings and can produce engines 1–2 ms slower. Pass `--clear-timing-cache` when doing clean benchmarks.
4. **Use `--opt-level 3 --strategies auto`:**
   On TensorRT 10.16, `--opt-level 5`, `16 GiB` workspace, and `--max-aux-streams 2..4` were A/B-B/A verified on RTX 5090 (`20.53–20.60 ms` vs `20.55 ms` baseline — within noise). `--opt-level 3 --strategies auto` gives identical performance in ~1/3 the build time.
5. **Blackwell (`sm_120`) Optimal Precision is Weak-Typed FP16 (Not Legacy INT8, Not Q/DQ FP8):**
   - **Legacy INT8 (`BuilderFlag.INT8`):** Big win on Ada L4 (`sm_89`: `+15.5%` E2E FPS), but **slower** on GeForce Blackwell (`encode`: `7.14 → 7.70 ms`).
   - **Strongly-Typed FP8 (`FLOAT8E4M3FN`):** Measured on both RTX 5060 Ti (`1080p`) and RTX 5090 (`Native 4K`: `24.99 ms` vs `20.58 ms` stock FP16, `MAD×1000 = 0.317`, `593 px` wrong patch). Q/DQ overhead outweighs Tensor Core gains at `batch=1`.
6. **Keep `PACKED_EXCHANGE = HWC8` on Blackwell:**
   Removing `stem`/`f4`/`f8` from `PACKED_EXCHANGE` saved `-0.38 ms` in `decode` but added `+0.57 ms` in `encode` (net `+0.51 ms` regression).
7. **Single-Stream Serial for Pure VRAM Inputs; `lookahead` + `async_preview` for Host-Decoded Video:**
   - When frames are already in VRAM, single-stream serial + `on_matte` fence handoff is optimal.
   - For host-decoded cameras/files over PCIe 5.0, `lookahead` + `async_preview` verified `MAD = 0` speedups on RTX 5090 (`1080p: 6.06 → 5.69 ms`, `4K: 24.80 → 24.39 ms`).
8. **Draft PR #10 (`MaeStemUp` + `MaeSkipUpConv1`):**
   Measured slower on Blackwell TensorRT 10.16 at both `1080p` (`+2.7 ms`) and `Native 4K` on RTX 5090 (`23.28 ms` vs `20.58 ms` stock) due to Myelin `stem` boundary reformats. Kept as Draft for Ada `sm_89` only.

---

## 4. Reverted Experiment Record: PR #14 (`MaeSparseUp21Alpha`)

PR #14 (`9e98b86`) attempted to replace the 6-layer full-res `up_2_1` decoder tail with a `16×16` tile-skipping CUDA kernel gated by a `5×5` (`32 px`) halo on `last_mask16`. It was **cleanly reverted from `main`** after cross-clip RTX 5090 A/B-B/A testing revealed severe accuracy regressions and limited gain on high-bandwidth GPUs:

- **Measured RTX 5090 results (`--tiling 0`):**
  - `1080p`: `4.89 → 4.80 ms` (`sample1`: `121 px` wrong patch; `sample2`: **`57,515 px`** on `50/60` frames)
  - `Native 4K`: `20.53 → 19.19 ms` (`sample1`: `1,506 px`; `sample2`: **`433,105 px`** on `59/60` frames; sudden zoom: **`648,939 px`** on `59/60` frames)
- **Three diagnosed root causes (if ever revisited):**
  1. **Tile-border receptive field truncation:** 3 consecutive `3×3` convs (`Conv1`, `Conv2`, `AlphaHead`) require `22×22 → 20×20 → 18×18 → 16×16` shared buffers (original `20×20 / 18×18` dropped outer `Conv2` taps; expanding to `22×22 / 20×20` cut `sample1` wrong patch from `121 → 1 px` at 1080p and `1,522 → 103 px` at 4K).
  2. **`g1` sensory memory zeroing:** Skipped tiles wrote `g1[0..15] = 0.0f` and clamped `g1[16]` instead of true pooled pre-ReLU features/logits (`|g1| ≈ 1.57`, `logit ≈ -0.64`), causing cumulative GRU `sensory` drift on challenging scenes (`sample2`).
  3. **Previous-frame-only (`t-1`) gating:** Fixed `32 px` halo on `last_mask16` misses fast motion (`> 32 px/frame` at 4K) and sudden zooms; future attempts would need current-frame `t` gating via `/fuse/object_transformer/gates.1/MaeChannelGate_output_1`.

---

## 5. Experimental / Future TODOs (Archived Off `main`)

1. **Fixed-Shot Native-Pixel ROI with 24 px Guard-Ring Auto-Fallback (`SafeRoiMatting`):**
   - Prototype archived on branch `exp/guard-ring-roi-wrapper` (`matanyone_e_trt/roi.py`, `tools/bench_roi_vs_full.py`) — intentionally **not merged into `main`**.
   - **Measured on RTX 5060 Ti (`3840×2160` full vs `1920×1080` native-pixel ROI, ~2–4.5% studio subject area):**
     - **Speed:** **4.6× faster** (`89.3 ms → 19.3 ms`), and guard ring caught a 2.2× sudden zoom on frame 18 (`962k px → 314k px`).
     - **Caveat:** Even on static shots, cropping changes `ObjectTransformer`'s global background context (`MAD×1000 = 0.81–1.68`, `~31k px` disagreement vs full-frame 4K) and fallback adds a 1-frame `n_warmup=2` spike. Prefer **`1440p → 4K GuidedRGB`** (`9.13 ms / 93.76 FPS` on RTX 5090, `0` crop edge cases) for production.
2. **2–4 Frame Buffered Lookahead / Event-Gated `mask_encode`:**
   - For pipelines tolerating 2–4 frames of latency (`[t-1, t, t+1]` GPU ring buffer), test conditional `mask_encode` skipping on near-static frames (strictly gated by `dtSSD×1000`) and `batch=2` `encode` weight amortization.

---

## 4. Prompt Template for Coding Agents on an RTX 5090 Machine

> Clone `https://github.com/ysdede/MatAnyone-E-Fast` (`main` branch), follow `docs/BLACKWELL_AND_RTX5090_SETUP.md`, build the native CUDA plugin (`python -m matanyone_e_trt.plugin --clean`), ensure the GPU is idle (`nvidia-smi`), and run:
> ```bash
> python -m tools.bench_realtime_matrix --resolutions 1080p,1440p,4k --workspace-gb 12 --clear-timing-cache --soak-frames 1500
> ```
> Report the generated `work/BENCH_REPORT_*.md` table and compare every resolution against the RTX 5090 targets (`1080p@120 = 8.33 ms`, `1440p@90 = 11.11 ms`, `4K@60 = 16.67 ms`). Then evaluate the RTX 5090-specific candidates in Section 5 if any target is not yet met.

---

## 5. Optimizations Worth Re-Testing Specifically on RTX 5090 (`32 GB`, `170 SMs`, `1792 GB/s`, `PCIe 5.0 x16`)

Several optimizations were neutral or constrained on the **8 GB RTX 5060 Ti (`36 SMs`, `448 GB/s`, low PCIe bandwidth)** but live in a very different regime on an **RTX 5090**:

1. **Larger TensorRT Workspace (`--workspace-gb 12` to `16`) + `--opt-level 5`:**
   - On 8 GB VRAM, `--workspace-gb` had to be capped at `3.0 GB`, which can prune high-throughput 1440p/4K split-K and persistent-tile tactics. Re-test `1440p` and `4k` with `--workspace-gb 12 --opt-level 5`.
2. **Native 4K (`3840×2160`) Strongly-Typed `FP8` (`FLOAT8E4M3FN`):**
   - At 1080p (`batch=1`) on RTX 5060 Ti, Q/DQ launch/cast overhead offset FP8 Tensor Core gains (`7.26 ms` vs `7.17 ms`). At **Native 4K**, feature maps are **4× larger**, amortizing Q/DQ overhead — worth re-testing on `encode` + `decode` (keeping `ObjectTransformer`'s `GreaterOrEqual`/`Where`/`LayerNorm` in FP32 so `MAD×1000` stays `< 0.5`).
3. **Auxiliary Streams (`--max-aux-streams 2..4` in `build.py`):**
   - With **170 SMs** (4.7× RTX 5060 Ti), single-stream `batch=1` layers under-utilize the GPU. Allowing TensorRT auxiliary streams lets parallel ResNet skip/branch convs execute concurrently and can cut `memorize` jitter (`+1.1 ms` → `~0.2 ms`).
4. **PCIe 5.0 x16 Host↔GPU Overlap (`async_preview` + Camera `lookahead`):**
   - On a PCIe-bandwidth-limited host, H2D/D2H transfers stall the pipeline. On PCIe 5.0 x16, verify `tools.check_live_perf --video <1080p/4k.mp4> --mask <mask.png>` and host-backed camera `lookahead` overlap (still keep single-stream serial for purely VRAM-resident zero-copy frames).
5. **Re-Check Draft PR #10 (`MaeStemUp` + `MaeSkipUpConv1`) at Native 4K / Newer TensorRT (`10.17+`):**
   - On RTX 5060 Ti + TRT 10.16, the `MaeStemUp` kernel itself ran in `0.579 ms` (`-1.14 ms` faster than Stock `up_4_2`) but was blocked by a `2.77 ms` Myelin `stem` boundary reformat. Re-check on newer TensorRT versions and at Native 4K (where it eliminates `1.06 GB/frame` of DRAM traffic).
6. **Multi-Camera Concurrent Streams:**
   - Because 1080p `batch=1` will not saturate 170 SMs / 32 GB VRAM on an RTX 5090, benchmark running 2–4 independent `MattingPipeline` instances on separate CUDA streams for multi-camera production setups.

