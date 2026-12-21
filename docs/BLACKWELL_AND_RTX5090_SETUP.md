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

### Target Performance Matrix (RTX 5090 vs Measured Baselines)

| Resolution / Pipeline | Colab L4 (`sm_89`, 24 GB) | RTX 5060 Ti (`sm_120`, 8 GB) | **RTX 5090 Target** |
| :--- | :---: | :---: | :---: |
| **1080p Zero-Copy (`alpha_ready`)** | `21.41 ms` (`19.15 ms` w/ INT8) | **`18.68 ms` (`53.5 FPS`)** / `45.2 FPS` E2E | **≤ 8.33 ms (`120 FPS`)** |
| **1440p Zero-Copy (`alpha_ready`)** | `~41.7 ms` | — | **≤ 11.11 ms (`90 FPS`)** |
| **4K Hybrid `1080p → 4K GuidedRGB`** | `22.31 ms` (`44.8 FPS`) | **`19.17 ms` (`52.2 FPS`)**, `2.1 GB` VRAM | **≤ 8.6 ms (`~115 FPS`)** |
| **4K Hybrid `1440p → 4K GuidedRGB`** | `42.11 ms` (`23.8 FPS`) | — | **≤ 16.67 ms (`60+ FPS`)** |
| **Native 4K Zero-Copy (`alpha_ready`)** | `95.06 ms` (`8.8 FPS`) | `88.36 ms` (`9.6 FPS`) | **≤ 16.67 ms (`60 FPS`)** |

---

## 3. Hard-Won Engineering Lessons (Do Not Repeat These Dead Ends!)

1. **Always Clear `work/timing-*.cache` After Any Contended Run:**
   If another process was using the GPU during `convert`, TensorRT caches noisy tactic timings and can produce engines 1–2 ms slower. Pass `--clear-timing-cache` when doing clean benchmarks.
2. **Use `--opt-level 3 --strategies auto`:**
   On TensorRT 10.16, all 6 video networks only expose `backend strategy 2`. `--opt-level 3 --strategies auto` produces the exact same strategy as `--opt-level 5 --strategies all` in ~1/3 the build time.
3. **Blackwell (`sm_120`) Optimal Precision is Weak-Typed FP16 (Not Legacy INT8, Not Q/DQ FP8):**
   - **Legacy INT8 (`BuilderFlag.INT8`):** Big win on Ada L4 (`sm_89`: `+15.5%` E2E FPS), but **slower** on GeForce Blackwell (`encode`: `7.14 → 7.70 ms`).
   - **Strongly-Typed FP8 (`FLOAT8E4M3FN`):** Fuses cleanly via `INetworkDefinition.add_quantize(..., FP8)` and shrinks engines by 34–42% with 0 wrong patches (`MAD×1000 = 0.1893`), but at `batch=1` Q/DQ cast overhead offsets Tensor Core gains (`encode`: `7.26 ms` vs Weak-Typed FP16 `7.17 ms`).
4. **Keep `PACKED_EXCHANGE = HWC8` on Blackwell:**
   Removing `stem`/`f4`/`f8` from `PACKED_EXCHANGE` saved `-0.38 ms` in `decode` but added `+0.57 ms` in `encode` (net `+0.51 ms` regression).
5. **Do Not Use Dual-Stream `lookahead_stream` When Frames Are Already in VRAM:**
   When frames are GPU-resident (zero PCIe H2D), `encode` and `decode` already saturate SMs/bandwidth; overlapping `encode(t+1)` adds 0–0.5% throughput while inflating per-frame latency (`21 → 26–46 ms`). Single-stream serial + `on_matte` fence handoff is optimal.
6. **Already Merged Fixes in `main` (PRs #5–#9, #11):**
   - Blackwell `sm_120` `kHALF` byte-carrier + FP32 INT8 calibration fix (#5)
   - Windows NVDEC + CUDA Graph capture `GATE.encoder_call()` fix (#6)
   - `kUnpack4 (__byte_perm)` (2.46× faster) + `async_preview` + shape-safe `_same` (#7)
   - Direct GPU-resident `RGBA8/BGRA8` input (`maeSetImageLayout(1)`) (#8)
   - Single-pass 3×3 RGB Guided Filter `maeGuidedUpsample4K` (`0.38–0.42 ms`) (#9)
   - 24/7 live-stream `obj_mem_window=200` zero-sync EMA decay (#11) — prevents FP32 saturation after ~20–30 minutes of continuous broadcast while remaining 100% bit-exact (`0.00e+00`) on `< 1000`-frame clips.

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

