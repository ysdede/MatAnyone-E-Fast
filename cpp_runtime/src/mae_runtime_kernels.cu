#include "mae_runtime_kernels.h"
#include <cuda_fp16.h>

namespace mae_rt
{
namespace
{
__global__ void kPadMask(const float* __restrict__ maskHw, int height, int width,
    int H, int W, int top, int left, float* __restrict__ paddedOut)
{
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= W || y >= H) return;
    int iy = y - top;
    int ix = x - left;
    float v = 0.0f;
    if (iy >= 0 && iy < height && ix >= 0 && ix < width)
        v = maskHw[static_cast<size_t>(iy) * width + ix];
    paddedOut[static_cast<size_t>(y) * W + x] = v;
}

__global__ void kAvgPool16ToHalf(const float* __restrict__ padded, int H, int W, __half* __restrict__ mask16Out)
{
    int h = H / 16;
    int w = W / 16;
    int cx = blockIdx.x * blockDim.x + threadIdx.x;
    int cy = blockIdx.y * blockDim.y + threadIdx.y;
    if (cx >= w || cy >= h) return;
    float sum = 0.0f;
    int y0 = cy * 16;
    int x0 = cx * 16;
    for (int dy = 0; dy < 16; ++dy)
    {
        const float* row = padded + static_cast<size_t>(y0 + dy) * W + x0;
#pragma unroll
        for (int dx = 0; dx < 16; ++dx) sum += row[dx];
    }
    mask16Out[static_cast<size_t>(cy) * w + cx] = __float2half_rn(sum * (1.0f / 256.0f));
}

__global__ void kFirstFrameBlocksHwc8(
    const uint8_t* __restrict__ planarRgb, const float* __restrict__ paddedMask,
    int height, int width, int H, int W, int top, int left,
    float s0, float s1, float s2, float b0, float b1, float b2,
    __half* __restrict__ outHwc8)
{
    int h2 = H / 2;
    int w2 = W / 2;
    int bx = blockIdx.x * blockDim.x + threadIdx.x;
    int by = blockIdx.y * blockDim.y + threadIdx.y;
    if (bx >= w2 || by >= h2) return;

    size_t plane = static_cast<size_t>(height) * width;
    const float sc[3] = {s0, s1, s2};
    const float bi[3] = {b0, b1, b2};

    __half* dst = outHwc8 + (static_cast<size_t>(by) * w2 + bx) * 16;

    // ONNX SpaceToDepth (DCR) order: pixel q = dy*2 + dx has its 4 channels [R, G, B, mask] at q*4 + c
    for (int dy = 0; dy < 2; ++dy)
    {
        int y = by * 2 + dy;
        int iy = y - top;
        bool yOk = (iy >= 0 && iy < height);
        for (int dx = 0; dx < 2; ++dx)
        {
            int x = bx * 2 + dx;
            int ix = x - left;
            int q = dy * 2 + dx;
            if (yOk && ix >= 0 && ix < width)
            {
                size_t pix = static_cast<size_t>(iy) * width + ix;
#pragma unroll
                for (int c = 0; c < 3; ++c)
                {
                    float v = static_cast<float>(planarRgb[c * plane + pix]) * sc[c] + bi[c];
                    dst[q * 4 + c] = __float2half_rn(v);
                }
            }
            else
            {
#pragma unroll
                for (int c = 0; c < 3; ++c)
                    dst[q * 4 + c] = __float2half_rn(bi[c]);
            }
            dst[q * 4 + 3] = __float2half_rn(paddedMask[static_cast<size_t>(y) * W + x]);
        }
    }
}

__global__ void kSetLastChannelOne(__half* __restrict__ table, int rows, int cols, int channelMajor)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (channelMajor)
    {
        // table is [C, memRows]: last row is channel C - 1
        if (idx >= cols) return;
        table[static_cast<size_t>(rows - 1) * cols + idx] = __float2half_rn(1.0f);
    }
    else
    {
        // table is [memRows, C]: last col is channel C - 1
        if (idx >= rows) return;
        table[static_cast<size_t>(idx) * cols + (cols - 1)] = __float2half_rn(1.0f);
    }
}

__global__ void kScaleFp32(float* __restrict__ data, int count, float scale)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < count) data[idx] *= scale;
}
} // namespace

int padAndPoolMask(const float* maskHw, int height, int width, int H, int W, int top, int left,
    float* paddedOut, void* mask16HalfOut, cudaStream_t stream)
{
    dim3 block(16, 16);
    dim3 gridPad((W + 15) / 16, (H + 15) / 16);
    kPadMask<<<gridPad, block, 0, stream>>>(maskHw, height, width, H, W, top, left, paddedOut);
    cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess) return static_cast<int>(err);

    dim3 gridPool((W / 16 + 15) / 16, (H / 16 + 15) / 16);
    kAvgPool16ToHalf<<<gridPool, block, 0, stream>>>(paddedOut, H, W, static_cast<__half*>(mask16HalfOut));
    return static_cast<int>(cudaGetLastError());
}

int firstFrameBlocks(const uint8_t* planarRgb, const float* paddedMask,
    int height, int width, int H, int W, int top, int left,
    const float mean[3], const float stdv[3], void* frameAlphaHwc8HalfOut, cudaStream_t stream)
{
    float s[3], b[3];
    for (int c = 0; c < 3; ++c)
    {
        s[c] = 1.0f / (255.0f * stdv[c]);
        b[c] = -mean[c] / stdv[c];
    }
    dim3 block(16, 16);
    dim3 grid((W / 2 + 15) / 16, (H / 2 + 15) / 16);
    kFirstFrameBlocksHwc8<<<grid, block, 0, stream>>>(
        planarRgb, paddedMask, height, width, H, W, top, left,
        s[0], s[1], s[2], b[0], b[1], b[2],
        static_cast<__half*>(frameAlphaHwc8HalfOut));
    return static_cast<int>(cudaGetLastError());
}

int clearMemoryTable(void* tableHalf, int rows, int cols, int channelMajor, int hasInvalidFlag, cudaStream_t stream)
{
    cudaError_t err = cudaMemsetAsync(tableHalf, 0, static_cast<size_t>(rows) * cols * sizeof(__half), stream);
    if (err != cudaSuccess) return static_cast<int>(err);
    if (hasInvalidFlag)
    {
        int n = channelMajor ? cols : rows;
        int block = 256;
        kSetLastChannelOne<<<(n + block - 1) / block, block, 0, stream>>>(
            static_cast<__half*>(tableHalf), rows, cols, channelMajor);
        return static_cast<int>(cudaGetLastError());
    }
    return 0;
}

int insertMemoryEntry(void* tableHalf, const void* entryHalf,
    int memRows, int cells, int channels, int slot, int channelMajor, cudaStream_t stream)
{
    auto* dst = static_cast<__half*>(tableHalf);
    auto* src = static_cast<const __half*>(entryHalf);
    if (!channelMajor)
    {
        // table: [memRows, channels], entry: [cells, channels]
        size_t offset = static_cast<size_t>(slot) * cells * channels;
        size_t bytes = static_cast<size_t>(cells) * channels * sizeof(__half);
        return static_cast<int>(cudaMemcpyAsync(dst + offset, src, bytes, cudaMemcpyDeviceToDevice, stream));
    }
    else
    {
        // table: [channels, memRows], entry: [channels, cells] -> copy `channels` rows of width `cells`
        return static_cast<int>(cudaMemcpy2DAsync(
            dst + static_cast<size_t>(slot) * cells,
            static_cast<size_t>(memRows) * sizeof(__half),
            src,
            static_cast<size_t>(cells) * sizeof(__half),
            static_cast<size_t>(cells) * sizeof(__half),
            static_cast<size_t>(channels),
            cudaMemcpyDeviceToDevice,
            stream));
    }
}

int scaleFp32Inplace(float* data, int count, float scale, cudaStream_t stream)
{
    int block = 256;
    kScaleFp32<<<(count + block - 1) / block, block, 0, stream>>>(data, count, scale);
    return static_cast<int>(cudaGetLastError());
}

int cropAlphaFp32(const float* paddedAlpha, int H, int W, int top, int left,
    int height, int width, float* outHw, cudaStream_t stream)
{
    (void)H;
    const float* src = paddedAlpha + static_cast<size_t>(top) * W + left;
    if (left == 0 && width == W)
    {
        return static_cast<int>(cudaMemcpyAsync(
            outHw, src, static_cast<size_t>(height) * width * sizeof(float), cudaMemcpyDeviceToDevice, stream));
    }
    return static_cast<int>(cudaMemcpy2DAsync(
        outHw,
        static_cast<size_t>(width) * sizeof(float),
        src,
        static_cast<size_t>(W) * sizeof(float),
        static_cast<size_t>(width) * sizeof(float),
        static_cast<size_t>(height),
        cudaMemcpyDeviceToDevice,
        stream));
}
} // namespace mae_rt
