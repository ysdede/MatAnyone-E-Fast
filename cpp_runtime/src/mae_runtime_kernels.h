#pragma once

#include <cuda_runtime.h>
#include <stdint.h>

namespace mae_rt
{
//! Pads [height, width] FP32 mask -> [H, W] FP32 padded mask (zero outside) and computes
//! [H/16, W/16] FP16 average-pooled mask16.
int padAndPoolMask(const float* maskHw, int height, int width, int H, int W, int top, int left,
    float* paddedOut, void* mask16HalfOut, cudaStream_t stream);

//! Builds frame_alpha [H/2, W/2, 16] FP16 (HWC8-packed, 16 ch = 12 normalized RGB 2x2 + 4 mask 2x2)
//! for first-frame initialization (`start`). `planarRgb` is [3, height, width] uint8.
int firstFrameBlocks(const uint8_t* planarRgb, const float* paddedMask,
    int height, int width, int H, int W, int top, int left,
    const float mean[3], const float stdv[3], void* frameAlphaHwc8HalfOut, cudaStream_t stream);

//! Initializes a channel-major or row-major key0/feat memory table with zeros and invalid-flag = 1.0
//! in the last channel (channel = C - 1).
int clearMemoryTable(void* tableHalf, int rows, int cols, int channelMajor, int hasInvalidFlag, cudaStream_t stream);

//! Copies one frame's memory entry into slot `slot` (0..max_mem_frames-1) of the memory bank table.
//! If channelMajor==0: table is [mem_rows, C], entry is [cells, C] -> contiguous slice copy.
//! If channelMajor==1: table is [C, mem_rows], entry is [C, cells] (already channel-major!) -> 2D strided copy.
int insertMemoryEntry(void* tableHalf, const void* entryHalf,
    int memRows, int cells, int channels, int slot, int channelMajor, cudaStream_t stream);

//! In-place scales an FP32 buffer of `count` floats by `scale` (used for zero-sync obj_mem EMA decay).
int scaleFp32Inplace(float* data, int count, float scale, cudaStream_t stream);

//! Copies [top:top+height, left:left+width] from padded [H, W] FP32 alpha into tight [height, width] FP32 output.
int cropAlphaFp32(const float* paddedAlpha, int H, int W, int top, int left,
    int height, int width, float* outHw, cudaStream_t stream);
} // namespace mae_rt
