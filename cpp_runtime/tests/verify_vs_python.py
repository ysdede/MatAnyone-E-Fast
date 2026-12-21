"""Verify pure C++17 mae_runtime.dll against Python MattingPipeline over 96 real frames (1920x1080)."""
import ctypes
import os
import sys
import time
from pathlib import Path
import cv2
import numpy as np
import torch

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))

from matanyone_e_trt import plugin
from matanyone_e_trt.pipeline import MattingPipeline
from matanyone_e_trt.project import load_geometry
from matanyone_e_trt.trt_runtime import TrtBackend
from matanyone_e_trt.validate import alpha_metrics


class MaeConfig(ctypes.Structure):
    _fields_ = [("device_id", ctypes.c_int), ("enable_cuda_graph", ctypes.c_int), ("obj_mem_window", ctypes.c_int)]


def main():
    # Ensure TensorRT DLL directory is on DLL search path
    trt_dir = Path(sys.executable).resolve().parent.parent / "Lib/site-packages/tensorrt_libs"
    if trt_dir.is_dir():
        os.add_dll_directory(str(trt_dir))
    for cuda_bin in (os.environ.get("CUDA_PATH", ""), r"C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v12.8"):
        if cuda_bin and (Path(cuda_bin) / "bin").is_dir():
            os.add_dll_directory(str(Path(cuda_bin) / "bin"))
    bld_dir = REPO / "cpp_runtime/build"
    if bld_dir.is_dir():
        os.add_dll_directory(str(bld_dir))

    rt = ctypes.CDLL(str(bld_dir / ("mae_runtime.dll" if os.name == "nt" else "libmae_runtime.so")))
    rt.maeDefaultConfig.restype = MaeConfig
    rt.maeCreateSession.argtypes = [ctypes.c_char_p, ctypes.c_char_p, ctypes.POINTER(MaeConfig)]
    rt.maeCreateSession.restype = ctypes.c_void_p
    rt.maeDestroySession.argtypes = [ctypes.c_void_p]
    rt.maeLastError.restype = ctypes.c_char_p
    rt.maeStart.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int, ctypes.c_int, ctypes.c_void_p, ctypes.c_void_p]
    rt.maeStart.restype = ctypes.c_int
    rt.maeStep.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p]
    rt.maeStep.restype = ctypes.c_int

    # Load 96 real frames
    clip = REPO / "third_party/MatAnyone-E/inputs/video/test-sample1"
    mask_p = REPO / "third_party/MatAnyone-E/inputs/mask/test-sample1.png"
    planar_frames, rgba_frames = [], []
    for fp in sorted(clip.glob("*.jpg"))[:96]:
        im = cv2.resize(cv2.imread(str(fp), cv2.IMREAD_COLOR), (1920, 1080), interpolation=cv2.INTER_CUBIC)
        rgb = cv2.cvtColor(im, cv2.COLOR_BGR2RGB)
        planar_frames.append(torch.from_numpy(np.ascontiguousarray(rgb.transpose(2, 0, 1)[None])).cuda())
        a = np.empty((1080, 1920, 4), dtype=np.uint8); a[..., :3] = rgb; a[..., 3] = 255
        rgba_frames.append(torch.from_numpy(a).cuda().contiguous())
    mask_t = torch.from_numpy(cv2.resize(cv2.imread(str(mask_p), cv2.IMREAD_GRAYSCALE), (1920, 1080), interpolation=cv2.INTER_NEAREST)).cuda().float() / 255.0

    # 1. Python reference (96 frames)
    mdir = REPO / "work/1920x1080"
    geo = load_geometry(mdir)
    backend = TrtBackend(mdir, cuda_graph=True)
    pipe = MattingPipeline(backend, geo, obj_mem_window=200)
    with torch.cuda.stream(backend.stream):
        a0 = pipe.start(planar_frames[0], mask_t, n_warmup=10)
    pipe.sync()
    py_alphas = [a0.float().cpu().numpy().astype(np.float16)]
    for fi in range(1, len(planar_frames)):
        with torch.inference_mode(), torch.cuda.stream(backend.stream):
            a = pipe.step(planar_frames[fi])
        pipe.sync()
        py_alphas.append(a.float().cpu().numpy().astype(np.float16))
    py_alphas = np.stack(py_alphas)
    del pipe, backend
    torch.cuda.empty_cache()

    # 2. Pure C++ mae_runtime.dll (both Planar RGB and Direct RGBA8 Zero-Copy!)
    cfg = rt.maeDefaultConfig()
    sess = rt.maeCreateSession(str(mdir).encode(), str(plugin.library_path()).encode(), ctypes.byref(cfg))
    assert sess, f"maeCreateSession failed: {rt.maeLastError().decode()}"

    stream = torch.cuda.Stream()
    out_buf = torch.empty((1080, 1920), dtype=torch.float32, device="cuda")

    for label, layout, f_list in [
        ("C++ Planar RGB (layout=0)", 0, planar_frames),
        ("C++ Direct RGBA8 Zero-Copy (layout=1)", 1, rgba_frames),
    ]:
        rc = rt.maeStart(sess, f_list[0].data_ptr(), mask_t.data_ptr(), layout, 10, out_buf.data_ptr(), stream.cuda_stream)
        assert rc == 0, f"maeStart failed: {rt.maeLastError().decode()}"
        stream.synchronize()
        cpp_alphas = [out_buf.cpu().numpy().astype(np.float16)]
        for fi in range(1, len(f_list)):
            rc = rt.maeStep(sess, f_list[fi].data_ptr(), layout, out_buf.data_ptr(), None, stream.cuda_stream)
            assert rc == 0, f"maeStep failed at {fi}: {rt.maeLastError().decode()}"
            stream.synchronize()
            cpp_alphas.append(out_buf.cpu().numpy().astype(np.float16))
        cpp_alphas = np.stack(cpp_alphas)
        am = alpha_metrics(cpp_alphas, py_alphas)
        # Also time 96 real frames on C++ runtime (alpha_ready p50/p95 + synced FPS)
        ev0, ev1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        rt.maeStart(sess, f_list[0].data_ptr(), mask_t.data_ptr(), layout, 10, out_buf.data_ptr(), stream.cuda_stream)
        for wi in range(1, 15):
            rt.maeStep(sess, f_list[wi % 2].data_ptr(), layout, out_buf.data_ptr(), None, stream.cuda_stream)
        stream.synchronize()
        rt.maeStart(sess, f_list[0].data_ptr(), mask_t.data_ptr(), layout, 10, out_buf.data_ptr(), stream.cuda_stream)
        stream.synchronize()
        lats = []
        t0 = time.perf_counter()
        for fi in range(1, len(f_list)):
            ev0.record(stream)
            rt.maeStep(sess, f_list[fi].data_ptr(), layout, out_buf.data_ptr(), None, stream.cuda_stream)
            ev1.record(stream)
            ev1.synchronize()
            if fi >= 5:
                lats.append(ev0.elapsed_time(ev1))
        stream.synchronize()
        fps = (len(f_list) - 1) / (time.perf_counter() - t0)
        p50, p95 = np.percentile(lats, [50, 95])
        print(f"  [{label:38s}] vs Python ref | MAD*1000={am['mad_x1000']:.4f} | dtSSD*1000={am['dtssd_x1000']:.4f} | "
              f"wrong_patch={am['largest_wrong_patch_pixels']}px | synced={fps:.2f} FPS | alpha p50/p95={p50:.2f}/{p95:.2f} ms")
        assert am["frames_with_wrong_patch"] == 0 and am["mad_x1000"] < 0.1, f"Accuracy failure: {am}"

    rt.maeDestroySession(sess)
    print("ALL C++ ACCURACY CHECKS PASSED WITH 0 WRONG PATCHES!")


if __name__ == "__main__":
    main()
