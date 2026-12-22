#include "skip_up_kernels.h"

#include "kernel_common.h"

namespace mae
{
namespace
{
// The bilinear weights of a 3x3 neighbourhood for the four output pixels around its centre:
// row or column 1 weighs 3/4 for an output pixel, the outer one on its side 1/4.
__device__ __forceinline__ float tapWeight(int a, int b)
{
    return (a == 1 ? 0.75f : 0.25f) * (b == 1 ? 0.75f : 0.25f);
}

// FP16, channels last (TensorRT's HWC8): one thread per pixel of `g` and per eight channels. It
// makes those channels of the four output pixels that interpolate around the pixel: (2k, 2j),
// (2k, 2j + 1), (2k + 1, 2j) and (2k + 1, 2j + 1). Eight channels are one 16-byte load or store,
// and the threads of a warp lie next to each other in memory: along a row, pixel by pixel and
// within a pixel group by group.
//
// With POOL the kernel also averages `g` over windows of p.pool x p.pool pixels. That takes a
// window's row to be exactly one warp (p.pool pixels of 32 / p.pool groups, see `poolsInKernel`)
// and a block to hold whole windows: the threads of a warp add up their pixels with shuffles,
// which leaves the row's sums with the first thread of every group, and the first row of a
// window then adds up its rows through shared memory.
constexpr int kPoolMaxGroups = 32;

template <bool CONV, bool POOL>
__global__ void kSkipUpPacked(__half const* skip, __half const* g, __half* out, __half* pooled, SkipUpParams p,
    Strides ss, Strides sg, Strides so, Strides sp, int fmt)
{
    __shared__ float sSum[POOL ? 8 * kPoolMaxGroups * 8 : 1]; // [warp of the block][group][channel of the group]
    int groups = (p.c + 7) >> 3;
    int t = blockIdx.x * blockDim.x + threadIdx.x, k = blockIdx.y * blockDim.y + threadIdx.y;
    int j = t / groups, c0 = (t - j * groups) << 3;
    int h2 = p.h >> 1, w2 = p.w >> 1;
    if (j >= w2 || k >= h2) return;
    // Rows and columns of the neighbourhood; the border repeats, as in PyTorch.
    int const rows[3] = {max(k - 1, 0) * w2, k * w2, min(k + 1, h2 - 1) * w2};
    int const cols[3] = {max(j - 1, 0), j, min(j + 1, w2 - 1)};

    // Everything is requested before the first value is used, so that the thread waits for
    // memory once.
    uint4 raw[9];
#pragma unroll
    for (int a = 0; a < 3; ++a)
    {
#pragma unroll
        for (int b = 0; b < 3; ++b) raw[a * 3 + b] = ld16(g + static_cast<size_t>(rows[a] + cols[b]) * sg.pixel + c0);
    }
    uint4 rawSkip[4];
    float im[4][3];
#pragma unroll
    for (int q = 0; q < 4; ++q)
    {
        size_t at = static_cast<size_t>(2 * k + (q >> 1)) * p.w + 2 * j + (q & 1);
        if (!CONV)
            rawSkip[q] = ld16(skip + at * ss.pixel + c0);
        else
            ldFrame(reinterpret_cast<unsigned char const*>(skip), p.frame, 2 * k + (q >> 1), 2 * j + (q & 1), im[q], fmt);
    }
#if defined(MAE_SKIP_UP_SHARE_TAPS)
    // Two output pixels in a row use six different taps, not eight. Reuse each
    // unpacked tap across the row pair, but keep each pixel's original FMA order.
    // Retain the shared middle row; load the two outer rows near use so their
    // packed vectors do not have to stay live across both output rows.
#pragma unroll
    for (int r = 0; r < 2; ++r)
    {
        float acc[2][8];
#pragma unroll
        for (int x = 0; x < 2; ++x)
        {
            int q = 2 * r + x;
            if (CONV)
            {
                float const* weight = p.weight + c0 * 3;
#pragma unroll
                for (int i = 0; i < 8; ++i)
                    acc[x][i] = p.bias[c0 + i] + weight[i * 3] * im[q][0] + weight[i * 3 + 1] * im[q][1]
                        + weight[i * 3 + 2] * im[q][2];
            }
            else
                unpack8(rawSkip[q], acc[x]);
        }
#pragma unroll
        for (int dy = 0; dy < 2; ++dy)
        {
            int a = r + dy;
#pragma unroll
            for (int b = 0; b < 3; ++b)
            {
                float tap[8];
                unpack8(a == 1 ? raw[3 + b] : ld16(g + static_cast<size_t>(rows[a] + cols[b]) * sg.pixel + c0), tap);
#pragma unroll
                for (int i = 0; i < 8; ++i)
                {
                    if (b < 2) acc[0][i] = fmaf(tapWeight(a, b), tap[i], acc[0][i]);
                    if (b > 0) acc[1][i] = fmaf(tapWeight(a, b), tap[i], acc[1][i]);
                }
            }
        }
#pragma unroll
        for (int x = 0; x < 2; ++x)
        {
#pragma unroll
            for (int i = 0; i < 8; ++i)
                acc[x][i] = c0 + i < p.c ? (p.linear ? acc[x][i] : fmaxf(acc[x][i], 0.0f)) : 0.0f;
            size_t at = static_cast<size_t>(2 * k + r) * p.w + 2 * j + x;
            st16(out + at * so.pixel + c0, pack8(acc[x]));
        }
    }
#else
#pragma unroll
    for (int q = 0; q < 4; ++q)
    {
        float acc[8];
        if (CONV)
        {
            float const* weight = p.weight + c0 * 3;
#pragma unroll
            for (int i = 0; i < 8; ++i)
                acc[i] = p.bias[c0 + i] + weight[i * 3] * im[q][0] + weight[i * 3 + 1] * im[q][1]
                    + weight[i * 3 + 2] * im[q][2];
        }
        else
            unpack8(rawSkip[q], acc);
#pragma unroll
        for (int dy = 0; dy < 2; ++dy)
        {
#pragma unroll
            for (int dx = 0; dx < 2; ++dx)
            {
                int a = (q >> 1) + dy, b = (q & 1) + dx;
                float tap[8];
                unpack8(raw[a * 3 + b], tap);
#pragma unroll
                for (int i = 0; i < 8; ++i) acc[i] = fmaf(tapWeight(a, b), tap[i], acc[i]);
            }
        }
#pragma unroll
        for (int i = 0; i < 8; ++i) // zeros in the padding
            acc[i] = c0 + i < p.c ? (p.linear ? acc[i] : fmaxf(acc[i], 0.0f)) : 0.0f;
        size_t at = static_cast<size_t>(2 * k + (q >> 1)) * p.w + 2 * j + (q & 1);
        st16(out + at * so.pixel + c0, pack8(acc));
    }
#endif
    if (POOL)
    {
        // The threads that left above did so in whole warps and whole windows: the map's width
        // and height are multiples of the window.
        float sum[8];
        unpack8(raw[4], sum); // the pixel itself
        for (int step = groups; step < 32; step <<= 1)
        {
#pragma unroll
            for (int i = 0; i < 8; ++i) sum[i] += __shfl_xor_sync(0xffffffffu, sum[i], step);
        }
        int const lane = threadIdx.x & 31, perRow = blockDim.x >> 5;
        int const warp = threadIdx.y * perRow + (threadIdx.x >> 5);
        if (lane < groups)
        {
#pragma unroll
            for (int i = 0; i < 8; ++i) sSum[(warp * kPoolMaxGroups + lane) * 8 + i] = sum[i];
        }
        __syncthreads();
        if (lane < groups && threadIdx.y % p.pool == 0)
        {
            float acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
            for (int r = 0; r < p.pool; ++r)
            {
                float const* row = sSum + ((warp + r * perRow) * kPoolMaxGroups + lane) * 8;
#pragma unroll
                for (int i = 0; i < 8; ++i) acc[i] += row[i];
            }
            float const scale = 1.0f / static_cast<float>(p.pool * p.pool);
#pragma unroll
            for (int i = 0; i < 8; ++i) acc[i] = c0 + i < p.c ? acc[i] * scale : 0.0f;
            size_t const at = static_cast<size_t>(k / p.pool) * (w2 / p.pool) + j / p.pool;
            store8(pooled, sp, at, c0, p.c, acc);
        }
    }
}

// The averages of `g` on their own, for the layouts and sizes that the kernel above does not
// cover: one thread per window and channel.
template <typename T>
__global__ void kPoolG(T const* g, T* pooled, SkipUpParams p, Strides sg, Strides sp)
{
    int const hp = (p.h >> 1) / p.pool, wp = (p.w >> 1) / p.pool, w2 = p.w >> 1;
    int const x = blockIdx.x * blockDim.x + threadIdx.x, y = blockIdx.y * blockDim.y + threadIdx.y, c = blockIdx.z;
    if (x >= wp || y >= hp) return;
    float sum = 0.0f;
    for (int r = 0; r < p.pool; ++r)
        for (int q = 0; q < p.pool; ++q)
            sum += ldT(g, (static_cast<size_t>(y * p.pool + r) * w2 + x * p.pool + q) * sg.pixel + static_cast<size_t>(c) * sg.channel);
    stT(pooled, (static_cast<size_t>(y) * wp + x) * sp.pixel + static_cast<size_t>(c) * sp.channel,
        sum / static_cast<float>(p.pool * p.pool));
}

// Whether the packed kernel can average `g` on the way: a window's row must be one warp, and the
// blocks (64 x 4 threads, or 32 x 8 for windows of 8) must hold whole windows.
inline bool poolsInKernel(SkipUpParams const& p)
{
    int const groups = (p.c + 7) / 8;
    return p.pool > 0 && groups * p.pool == 32 && (p.pool == 1 || p.pool == 2 || p.pool == 4 || p.pool == 8);
}

// Any other layout or type: one thread per pixel of `g`, one value at a time.
template <typename T, bool CONV>
__global__ void kSkipUp(T const* skip, T const* g, T* out, SkipUpParams p, Strides ss, Strides sg, Strides so, int fmt)
{
    int j = blockIdx.x * blockDim.x + threadIdx.x, k = blockIdx.y * blockDim.y + threadIdx.y;
    int h2 = p.h >> 1, w2 = p.w >> 1;
    if (j >= w2 || k >= h2) return;
    size_t const rows[3] = {static_cast<size_t>(max(k - 1, 0)) * w2, static_cast<size_t>(k) * w2,
        static_cast<size_t>(min(k + 1, h2 - 1)) * w2};
    size_t const cols[3] = {static_cast<size_t>(max(j - 1, 0)), static_cast<size_t>(j),
        static_cast<size_t>(min(j + 1, w2 - 1))};
    size_t pixel[4];
    float im[4][3];
#pragma unroll
    for (int q = 0; q < 4; ++q)
    {
        pixel[q] = static_cast<size_t>(2 * k + (q >> 1)) * p.w + 2 * j + (q & 1);
        if (CONV)
            ldFrame(reinterpret_cast<unsigned char const*>(skip), p.frame, 2 * k + (q >> 1), 2 * j + (q & 1), im[q], fmt);
    }
    for (int c = 0; c < p.c; ++c)
    {
        float acc[4];
#pragma unroll
        for (int q = 0; q < 4; ++q)
        {
            if (CONV)
            {
                float const* w = p.weight + c * 3;
                acc[q] = p.bias[c] + w[0] * im[q][0] + w[1] * im[q][1] + w[2] * im[q][2];
            }
            else
                acc[q] = ldT(skip, pixel[q] * ss.pixel + c * ss.channel);
        }
#pragma unroll
        for (int a = 0; a < 3; ++a)
        {
#pragma unroll
            for (int b = 0; b < 3; ++b)
            {
                float tap = ldT(g, (rows[a] + cols[b]) * sg.pixel + c * sg.channel);
#pragma unroll
                for (int q = 0; q < 4; ++q)
                {
                    int da = a - (q >> 1), db = b - (q & 1); // 0 or 1 for the taps of output q
                    if (da >= 0 && da < 2 && db >= 0 && db < 2) acc[q] = fmaf(tapWeight(a, b), tap, acc[q]);
                }
            }
        }
#pragma unroll
        for (int q = 0; q < 4; ++q)
            stT(out, pixel[q] * so.pixel + c * so.channel, p.linear ? acc[q] : fmaxf(acc[q], 0.0f));
    }
}
} // namespace

char const* skipUpUnsupported(SkipUpParams const& p)
{
    if (p.c < 1 || p.c > kSkipUpMaxC) return "at most 512 channels are supported";
    if (p.conv && p.c > kSkipUpMaxConvC) return "at most 64 channels are supported when the skip is a convolution";
    if (p.h < 2 || p.w < 2 || p.h % 2 || p.w % 2) return "the size must be even";
    if (p.conv && !frameFits(p.frame, p.h, p.w)) return "the image does not lie inside the frame";
    if (p.pool < 0 || p.pool > 64 || (p.pool && ((p.h / 2) % p.pool || (p.w / 2) % p.pool)))
        return "the pooling window must divide the size of the lower-resolution map";
    if (static_cast<long long>(p.h) * p.w * ((p.c + 7) / 8 * 8) > 0x7fffffffLL) return "the feature map is too large";
    return nullptr;
}

template <typename T>
void skipUpLaunch(SkipUpParams const& p, void const* skip, Strides skipStrides, void const* g, Strides gStrides,
    void* out, Strides outStrides, dim3 grid, dim3 block, cudaStream_t stream)
{
    T const* s = static_cast<T const*>(skip);
    T const* gt = static_cast<T const*>(g);
    T* o = static_cast<T*>(out);
    if (p.conv)
        kSkipUp<T, true><<<grid, block, 0, stream>>>(s, gt, o, p, skipStrides, gStrides, outStrides, imageLayout());
    else
        kSkipUp<T, false><<<grid, block, 0, stream>>>(s, gt, o, p, skipStrides, gStrides, outStrides, 0);
}

int skipUpEnqueue(SkipUpParams const& p, void const* skip, Strides skipStrides, void const* g, Strides gStrides,
    void* out, Strides outStrides, void* pooled, Strides pooledStrides, cudaStream_t stream)
{
    int h2 = p.h / 2, w2 = p.w / 2;
    if (p.pool && pooled == nullptr) return static_cast<int>(cudaErrorInvalidValue);
    bool pooledHere = false;
    if (p.half && packedLayout(gStrides) && packedLayout(outStrides) && (p.conv || packedLayout(skipStrides)))
    {
        int groups = (p.c + 7) / 8;
        __half const* s = static_cast<__half const*>(skip);
        __half const* gh = static_cast<__half const*>(g);
        __half* o = static_cast<__half*>(out);
        __half* ph = static_cast<__half*>(pooled);
        if (poolsInKernel(p))
        {
            dim3 block = p.pool == 8 ? dim3(32, 8) : dim3(64, 4);
            dim3 grid((w2 * groups + block.x - 1) / block.x, (h2 + block.y - 1) / block.y);
            if (p.conv)
                kSkipUpPacked<true, true><<<grid, block, 0, stream>>>(s, gh, o, ph, p, skipStrides, gStrides, outStrides,
                    pooledStrides, imageLayout());
            else
                kSkipUpPacked<false, true><<<grid, block, 0, stream>>>(s, gh, o, ph, p, skipStrides, gStrides, outStrides,
                    pooledStrides, imageLayout());
            pooledHere = true;
        }
        else
        {
            dim3 block(64, 4), grid((w2 * groups + 63) / 64, (h2 + 3) / 4);
            if (p.conv)
                kSkipUpPacked<true, false><<<grid, block, 0, stream>>>(s, gh, o, ph, p, skipStrides, gStrides, outStrides,
                    pooledStrides, imageLayout());
            else
                kSkipUpPacked<false, false><<<grid, block, 0, stream>>>(s, gh, o, ph, p, skipStrides, gStrides, outStrides,
                    pooledStrides, imageLayout());
        }
    }
    else
    {
        dim3 block(32, 8), grid((w2 + 31) / 32, (h2 + 7) / 8);
        if (p.half)
            skipUpLaunch<__half>(p, skip, skipStrides, g, gStrides, out, outStrides, grid, block, stream);
        else
            skipUpLaunch<float>(p, skip, skipStrides, g, gStrides, out, outStrides, grid, block, stream);
    }
    if (p.pool && !pooledHere)
    {
        dim3 block(32, 8), grid((w2 / p.pool + 31) / 32, (h2 / p.pool + 7) / 8, p.c);
        if (p.half)
            kPoolG<__half><<<grid, block, 0, stream>>>(static_cast<__half const*>(g), static_cast<__half*>(pooled), p,
                gStrides, pooledStrides);
        else
            kPoolG<float><<<grid, block, 0, stream>>>(static_cast<float const*>(g), static_cast<float*>(pooled), p,
                gStrides, pooledStrides);
    }
    return static_cast<int>(cudaGetLastError());
}
} // namespace mae
