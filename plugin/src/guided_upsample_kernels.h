#pragma once
#include <cuda_runtime.h>
#include <cstdint>

namespace mae
{
// Full 3x3 RGB local-linear Guided Upsample from [hLo, wLo] FP32 alpha (with row stride loStride)
// and [hHi, wHi, 4] RGBA8 guide image -> [hHi, wHi] FP32 alphaHi.
int guidedUpsample4KEnqueue(float const* alphaLo, int hLo, int wLo, int loStride,
    uint8_t const* rgbaHi, int hHi, int wHi, float eps, float* alphaHi, cudaStream_t stream);
} // namespace mae
