# Pure C++17 TensorRT + CUDA Inference Runtime (`mae_runtime`)

Zero-Python, zero-PyTorch C/C++17 runtime library for running converted `MatAnyone-E-Fast` TensorRT engines directly inside real-time VFX, broadcast, and post-production hosts (Vulkan, DirectX, OpenGL, CUDA).

## Features
- **Zero Python / PyTorch dependency:** Links only `cudart` and loads `nvinfer_10.dll` / `libnvinfer.so.10` + `mae_trt_plugin` dynamically at runtime (no TensorRT `.lib` SDK required on Windows).
- **Zero-Copy GPU I/O:** Accepts GPU-resident `RGBA8` (`MAE_LAYOUT_RGBA8`), `BGRA8` (`MAE_LAYOUT_BGRA8`), or planar RGB (`MAE_LAYOUT_PLANAR_RGB`) device pointers directly and writes FP32 alpha directly into caller-owned device buffers.
- **Minimum-Latency `alpha_ready_event`:** Records an optional `cudaEvent_t` immediately after `decode` + crop (or `maeGuidedUpsample4K`), while `mask_encode` and `memorize` execute asynchronously afterward.
- **Automatic CUDA Graph Capture & Replay:** Captures and replays engine execution graphs per binding address tuple with thread-local capture mode.
- **24/7 Live Stability:** Includes zero-sync `obj_mem` EMA windowing (`obj_mem_window = 200` by default; `0` = unbounded) and parallel `deep_update` side stream.
- **Real-Time 4K Guided Refine:** `maeStepGuided()` pairs 1080p/1440p matting with the single-pass 3×3 RGB-covariance Guided Filter (`maeGuidedUpsample4K`).

## Build
1. Build the TensorRT plugin library first (fetches `NvInferRuntime.h` automatically if needed):
   ```bash
   python -m matanyone_e_trt.plugin
   ```
2. Build `mae_runtime` + `mae_bench_cli`:
   ```bash
   cmake -S cpp_runtime -B cpp_runtime/build -DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_ARCHITECTURES=120
   cmake --build cpp_runtime/build --config Release
   ```
   *(Pass `-DCMAKE_CUDA_ARCHITECTURES=89` for Ada/L4 or `89;120` for both Ada and Blackwell.)*

## Run Standalone Benchmark (Zero Python / Zero PyTorch)
```powershell
# Add TensorRT runtime DLL directory to PATH on Windows (e.g. .venv\Lib\site-packages\tensorrt_libs)
.\cpp_runtime\build\mae_bench_cli.exe work\1920x1080 plugin\build\mae_trt_plugin.dll 300 1
```

## Verification vs Python `MattingPipeline` (RTX 5060 Ti, 1920×1080, 96 frames)
- **C++ Planar RGB (`layout=0`):** `MAD×1000 = 0.0000`, `dtSSD×1000 = 0.0000`, `0` wrong patches (**100% bit-exact**).
- **C++ Direct RGBA8 Zero-Copy (`layout=1`):** `MAD×1000 = 0.0569`, `0` frames with wrong patches.
