// The encoder's entry as one kernel: the frame's bytes become the normalised frame in 2x2 blocks,
//
//     out[(2 py + px) * 3 + c][by][bx] = frame[c][2 by + py][2 bx + px] * scale[c] + bias[c]
//
// which is what the encoder's first convolution reads (a 7x7 stride-2 convolution rewritten as a
// 4x4 one over blocks; see ops.StemConv). With stock layers the frame is written out four times
// on the way there: converted to floating point, normalised, regrouped, and moved to the
// convolution's channels-last layout. Here it is read once, as bytes, and written once.
#pragma once

#include "layout.h"

#include <cstddef>
#include <cuda_runtime.h>

namespace mae
{
struct FrameEntryParams
{
    int h, w;         // size of the frame (even)
    int half;         // storage of the output: 1 = FP16, 0 = FP32
    FrameBytes frame; // where the image lies in the frame
    float scale[3];   // the normalisation, per image channel
    float bias[3];
};

//! Checks the limits of the implementation; returns nullptr if supported, else the reason.
char const* frameEntryUnsupported(FrameEntryParams const& p);

//! Queues the kernel on `stream`. `image` holds the image's bytes (see `FrameBytes`); `out` is
//! [12, h / 2, w / 2] in the layout its strides describe. Returns 0 on success, else the CUDA
//! error code.
int frameEntryEnqueue(FrameEntryParams const& p, void const* image, void* out, Strides outStrides,
    cudaStream_t stream);
int imageLayout();
void setImageLayout(int mode);
int unpackRgbaEnqueue(uint8_t const* rgba, int height, int width, int bgra, uint8_t* planarRgb, cudaStream_t stream);
} // namespace mae
