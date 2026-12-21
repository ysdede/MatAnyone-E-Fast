#pragma once
#include "alpha_head_kernels.h"
#include "skip_up_kernels.h"
#include <cuda_runtime.h>

namespace mae
{
// Fused MaeSkipUp (c=32, pool=8, conv=1 on image) + 3x3 Conv1 (32->16) + ReLU
// conv1Weight: [9, 16, 32] FP16 (tap = ky*3 + kx, out_c=0..15, in_c=0..31)
// conv1Bias  : [16] FP32
// out        : [1, 16, H, W] FP16 HWC8
// g2         : [1, 32, H/16, W/16] FP16 HWC8
int skipUpConv1Enqueue(SkipUpParams const& p, void const* image, void const* p2,
    void const* conv1Weight, float const* conv1Bias, void* out, void* g2, cudaStream_t stream);

// Fused 3x3 Conv2 (16->16, no ReLU) + MaeAlphaHead (c=16, pool=16, shortcut=1, encoderInput=1, pooledMatte=2)
// conv1Out   : [1, 16, H, W] FP16 HWC8
// conv2Weight: [9, 16, 16] FP16 (tap = ky*3 + kx, out_c=0..15, in_c=0..15)
// conv2Bias  : [16] FP32
int convAlphaHeadEnqueue(AlphaParams const& p, void const* conv1Out, void const* image, void const* shortG,
    void const* conv2Weight, float const* conv2Bias, float* alpha, float* pooled, void* frameAlpha, void* mask16,
    cudaStream_t stream);
} // namespace mae
