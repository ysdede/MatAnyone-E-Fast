#pragma once
#include <cuda_runtime.h>
#include <cstdint>

namespace mae
{
void setImageLayout(int mode);

// Fused up_4_2 entry + shortcut:
// stem: [h2, w2, 64] FP16 HWC8
// g4: [h2/2, w2/2, 64] FP16 HWC8
// shortG: [h2/2, w2/2, 32] FP16 HWC8
// weight: [96, 64] FP16 row-major per output channel (skip2 [64, 64] followed by short_skip [32, 64])
// bias: [96] FP32
// entered: [h2, w2, 64] FP16 HWC8 = relu(stem @ W_skip2^T + b_skip2 + bilinear2x(g4))
// short2: [h2, w2, 32] FP16 HWC8 = stem @ W_short2^T + b_short2 + bilinear2x(shortG)
int stemUpEnqueue(int h2, int w2, void const* stem, void const* g4, void const* shortG,
    void const* weight, float const* bias, void* entered, void* short2, cudaStream_t stream);
} // namespace mae
