#pragma once

#include "layout.h"
#include <cuda_runtime.h>
#include <stdint.h>

namespace mae
{
// Packed weight layout in 1D FP16 buffer (7,281 elements = 14.56 KB):
//   [   0 ..   95] skip_weight  [32, 3]
//   [  96 ..  127] skip_bias    [32]
//   [ 128 .. 4735] conv1_weight [16, 32, 3, 3] (OC, IC, KH, KW)
//   [4736 .. 4751] conv1_bias   [16]
//   [4752 .. 7055] conv2_weight [16, 16, 3, 3] (OC, IC, KH, KW)
//   [7056 .. 7071] conv2_bias   [16]
//   [7072 .. 7119] short_weight [16, 3]
//   [7120 .. 7135] short_bias   [16]
//   [7136 .. 7279] head_weight  [16, 3, 3] (IC, KH, KW)
//   [7280]         head_bias    [1]
inline constexpr int kSparseUp21WeightCount = 7281;

struct SparseUp21Params
{
    int h = 0;
    int w = 0;
    int halo = 2; // 2 -> 5x5 tile neighborhood (80x80 px safety halo)
    FrameBytes frame{};
    float imageScale[3] = {0.0f, 0.0f, 0.0f};
    float imageBias[3] = {0.0f, 0.0f, 0.0f};
};

struct SparseUp21Tensors
{
    void const* image = nullptr;
    void const* g2In = nullptr;     // [1, 32, H/2, W/2] FP16
    void const* shortG = nullptr;   // [1, 16, H/2, W/2] FP16
    void const* lastMask16 = nullptr; // [1, 1, H/16, W/16] FP16 LINEAR
    void const* weights = nullptr;  // [kSparseUp21WeightCount] FP16 LINEAR
    Strides sG2In{};
    Strides sShortG{};
    Strides sFrameAlpha{};
    Strides sG2Out{};
};

int sparseUp21Enqueue(SparseUp21Params const& p, SparseUp21Tensors const& t,
    float* maskOut, float* g1Out, void* frameAlphaOut, void* mask16Out, void* g2Out,
    cudaStream_t stream);
} // namespace mae
