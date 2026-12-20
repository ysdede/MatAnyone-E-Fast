"""Optional CUDA batching for the FP16 recurrent memory-bank writes."""
import ctypes
import os

import torch

from matanyone_e_trt import plugin


class _Plane(ctypes.Structure):
    _fields_ = [("src", ctypes.c_void_p), ("dst", ctypes.c_void_p),
                ("width", ctypes.c_uint32), ("height", ctypes.c_uint32),
                ("src_pitch", ctypes.c_uint32), ("dst_pitch", ctypes.c_uint32)]


def _prepare(pairs):
    """Flatten each copy into contiguous rows without transposing its storage."""
    if not 1 <= len(pairs) <= 8:
        return None
    device = pairs[0][0].device
    descriptors, read_storage, write_storage = [], set(), set()
    for dst, src in pairs:
        if (not dst.is_cuda or not src.is_cuda or dst.device != device or src.device != device
                or dst.dtype != torch.float16 or src.dtype != dst.dtype
                or dst.ndim != 2 or dst.shape != src.shape):
            return None
        axis = next((i for i in (1, 0) if dst.stride(i) == src.stride(i) == 1), None)
        if axis is None:
            return None
        width, height = dst.shape[axis], dst.shape[1 - axis]
        src_pitch, dst_pitch = src.stride(1 - axis), dst.stride(1 - axis)
        if (not width or not height or width * height > 0xffffffff
                or not width <= src_pitch <= 0xffffffff or not width <= dst_pitch <= 0xffffffff):
            return None
        read_storage.add(src.untyped_storage().data_ptr())
        dst_storage = dst.untyped_storage().data_ptr()
        if dst_storage in write_storage:
            return None
        write_storage.add(dst_storage)
        descriptors.append(_Plane(src.data_ptr(), dst.data_ptr(), width, height, src_pitch, dst_pitch))
    if read_storage & write_storage:
        return None
    return (_Plane * len(descriptors))(*descriptors)


def load_fused_copy():
    """Opt in through MAE_FUSED_BANK_COPY=1. Unsupported copy layouts use Torch."""
    if os.environ.get("MAE_FUSED_BANK_COPY") != "1":
        return None
    try:
        library = ctypes.CDLL(str(plugin.library_path()))
        function = library.maeBankCopyFp16V1
    except (OSError, AttributeError) as exc:
        raise RuntimeError("MAE_FUSED_BANK_COPY=1 requires a freshly built MatAnyone-E plugin") from exc
    function.argtypes = [ctypes.POINTER(_Plane), ctypes.c_uint32, ctypes.c_void_p]
    function.restype = ctypes.c_int

    def copy(pairs):
        planes = _prepare(pairs)
        if planes is None:
            for dst, src in pairs:
                dst.copy_(src)
            return
        # Launch on the stream used by MemoryBank.add; descriptors themselves are copied
        # as CUDA launch parameters, so no async host allocation or staging is required.
        device = pairs[0][0].device
        with torch.cuda.device(device):
            stream = torch.cuda.current_stream(device)
            status = function(planes, len(planes), stream.cuda_stream)
        if status:
            raise RuntimeError(f"fused memory-bank copy failed with CUDA error {status}")

    return copy
