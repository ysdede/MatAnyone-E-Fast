#include "sparse_up21_kernels.h"
#include "kernel_common.h"

#include <cuda_fp16.h>

namespace mae
{
namespace
{
inline constexpr int kOffSkipW  = 0;
inline constexpr int kOffSkipB  = 96;
inline constexpr int kOffConv1W = 128;
inline constexpr int kOffConv1B = 4736;
inline constexpr int kOffConv2W = 4752;
inline constexpr int kOffConv2B = 7056;
inline constexpr int kOffShortW = 7072;
inline constexpr int kOffShortB = 7120;
inline constexpr int kOffHeadW  = 7136;
inline constexpr int kOffHeadB  = 7280;

__device__ __forceinline__ float bilinearTapHalf(
    __half const* base, Strides s, int h2, int w2, int yy, int xx, int c)
{
    int ky = yy >> 1, kx = xx >> 1;
    int oy = (yy & 1) ? min(ky + 1, h2 - 1) : max(ky - 1, 0);
    int ox = (xx & 1) ? min(kx + 1, w2 - 1) : max(kx - 1, 0);
    size_t p00 = (static_cast<size_t>(ky) * w2 + kx) * s.pixel + c * s.channel;
    size_t p01 = (static_cast<size_t>(ky) * w2 + ox) * s.pixel + c * s.channel;
    size_t p10 = (static_cast<size_t>(oy) * w2 + kx) * s.pixel + c * s.channel;
    size_t p11 = (static_cast<size_t>(oy) * w2 + ox) * s.pixel + c * s.channel;
    return 0.5625f * __half2float(base[p00])
         + 0.1875f * __half2float(base[p01])
         + 0.1875f * __half2float(base[p10])
         + 0.0625f * __half2float(base[p11]);
}

// One block per 16x16 full-res tile; 256 threads (16x16).
// Shared memory:
//   bufA: 20 * 20 * 32 half = 25,600 B  (holds x0 [20x20x32], then reused for x2 [18x18x16])
//   bufB: 18 * 18 * 16 half = 10,368 B  (holds x1 [18x18x16])
//   Total: ~36 KB static shared memory.
__global__ void kSparseUp21Alpha(
    SparseUp21Params p, SparseUp21Tensors t,
    float* __restrict__ maskOut,
    float* __restrict__ g1Out,
    __half* __restrict__ frameAlphaOut,
    __half* __restrict__ mask16Out,
    __half* __restrict__ g2Out,
    int fmt)
{
    __shared__ __half sBufA[20 * 20 * 32]; // 25,600 B: x0 [20][20][32], reused for x2 [18][18][16]
    __shared__ __half sBufB[18 * 18 * 16]; // 10,368 B: x1 [18][18][16]
    __shared__ float sPool[17 * 16];       // 1,088 B: row reductions for g1[0..16] + mask16
    __shared__ float sMaskSum[16];
    __shared__ int sTileMode;              // 0 = sure_bg, 1 = sure_fg, 2 = active

    int const cx = blockIdx.x;
    int const cy = blockIdx.y;
    int const w16 = p.w >> 4;
    int const h16 = p.h >> 4;
    int const w2 = p.w >> 1;
    int const h2 = p.h >> 1;
    int const tid = threadIdx.x; // 0..255
    int const ty = tid >> 4;     // 0..15
    int const tx = tid & 15;     // 0..15
    int const y0 = cy << 4;
    int const x0 = cx << 4;

    __half const* g2In = static_cast<__half const*>(t.g2In);
    __half const* shortG = static_cast<__half const*>(t.shortG);
    __half const* lastM16 = static_cast<__half const*>(t.lastMask16);
    __half const* W = static_cast<__half const*>(t.weights);
    unsigned char const* img = static_cast<unsigned char const*>(t.image);

    // ---- 1. Compute g2 [1, 32, h16, w16] = 8x8 average of g2In (32 threads, 1 channel each) ----
    if (tid < 32)
    {
        float sum = 0.0f;
        int by0 = cy << 3;
        int bx0 = cx << 3;
        for (int dy = 0; dy < 8; ++dy)
        {
            for (int dx = 0; dx < 8; ++dx)
            {
                size_t idx = (static_cast<size_t>(by0 + dy) * w2 + (bx0 + dx)) * t.sG2In.pixel + tid * t.sG2In.channel;
                sum += __half2float(g2In[idx]);
            }
        }
        size_t outIdx = (static_cast<size_t>(cy) * w16 + cx) * t.sG2Out.pixel + tid * t.sG2Out.channel;
        g2Out[outIdx] = __float2half_rn(sum * (1.0f / 64.0f));
    }

    // ---- 2. Hair-safe halo check on last_mask16 (thread 0) ----
    if (tid == 0)
    {
        float pmax = 0.0f;
        float pmin = 1.0f;
        int r = p.halo;
        for (int dy = -r; dy <= r; ++dy)
        {
            int ny = min(max(cy + dy, 0), h16 - 1);
            for (int dx = -r; dx <= r; ++dx)
            {
                int nx = min(max(cx + dx, 0), w16 - 1);
                float v = __half2float(lastM16[static_cast<size_t>(ny) * w16 + nx]);
                pmax = fmaxf(pmax, v);
                pmin = fminf(pmin, v);
            }
        }
        sTileMode = (pmax <= 0.002f) ? 0 : ((pmin >= 0.998f) ? 1 : 2);
    }
    __syncthreads();

    int const mode = sTileMode;
    int const yy = y0 + ty;
    int const xx = x0 + tx;

    // ---- 3. FAST PATH: sure_bg (0) or sure_fg (1) (~90-96% of tiles!) ----
    if (mode != 2)
    {
        float const matte = (mode == 1) ? 1.0f : 0.0f;
        maskOut[static_cast<size_t>(yy) * p.w + xx] = matte;

        // Write frame_alpha [H/2, W/2, 16] for this pixel's 2x2 slot
        float v[4];
        ldFrame(img, p.frame, yy, xx, v, fmt);
#pragma unroll
        for (int ch = 0; ch < 3; ++ch) v[ch] = fmaf(v[ch], p.imageScale[ch], p.imageBias[ch]);
        v[3] = matte;
        size_t block = (static_cast<size_t>(yy >> 1) * w2 + (xx >> 1)) * t.sFrameAlpha.pixel;
        int first = (((yy & 1) << 1) | (xx & 1)) * 4;
        if (packedLayout(t.sFrameAlpha))
        {
            st8(frameAlphaOut + block + first, v);
        }
        else
        {
#pragma unroll
            for (int ch = 0; ch < 4; ++ch)
                frameAlphaOut[block + (first + ch) * t.sFrameAlpha.channel] = __float2half_rn(v[ch]);
        }

        if (tid == 0)
        {
            mask16Out[static_cast<size_t>(cy) * w16 + cx] = __float2half_rn(matte);
        }
        if (tid < 17)
        {
            size_t plane16 = static_cast<size_t>(h16) * w16;
            g1Out[static_cast<size_t>(tid) * plane16 + static_cast<size_t>(cy) * w16 + cx] = (tid == 16) ? matte : 0.0f;
        }
        return;
    }

    // ---- 4. ACTIVE PATH: Exact MaeSkipUp + Conv1 + ReLU + Conv2 + MaeAlphaHead ----
    // 4a. Compute x0 [20][20][32] in sBufA (halo=2 around 16x16 tile)
    for (int idx = tid; idx < 400; idx += 256)
    {
        int ly = idx / 20;
        int lx = idx - ly * 20;
        int gy = y0 + ly - 2;
        int gx = x0 + lx - 2;
        __half* dst = sBufA + idx * 32;
        if (gy < 0 || gy >= p.h || gx < 0 || gx >= p.w)
        {
#pragma unroll
            for (int c = 0; c < 32; ++c) dst[c] = __float2half_rn(0.0f);
        }
        else
        {
            float im[3];
            ldFrame(img, p.frame, gy, gx, im, fmt);
#pragma unroll
            for (int c = 0; c < 32; ++c)
            {
                float acc = __half2float(W[kOffSkipB + c])
                    + __half2float(W[kOffSkipW + c * 3 + 0]) * im[0]
                    + __half2float(W[kOffSkipW + c * 3 + 1]) * im[1]
                    + __half2float(W[kOffSkipW + c * 3 + 2]) * im[2]
                    + bilinearTapHalf(g2In, t.sG2In, h2, w2, gy, gx, c);
                dst[c] = __float2half_rn(fmaxf(acc, 0.0f));
            }
        }
    }
    __syncthreads();

    // 4b. Conv1 (3x3, 32 -> 16) + ReLU: sBufA [20][20][32] -> sBufB [18][18][16]
    for (int idx = tid; idx < 324; idx += 256)
    {
        int ly = idx / 18;
        int lx = idx - ly * 18;
        int gy = y0 + ly - 1;
        int gx = x0 + lx - 1;
        __half* dst = sBufB + idx * 16;
        if (gy < 0 || gy >= p.h || gx < 0 || gx >= p.w)
        {
#pragma unroll
            for (int oc = 0; oc < 16; ++oc) dst[oc] = __float2half_rn(0.0f);
        }
        else
        {
            float acc[16];
#pragma unroll
            for (int oc = 0; oc < 16; ++oc) acc[oc] = __half2float(W[kOffConv1B + oc]);
            for (int ky = 0; ky < 3; ++ky)
            {
                for (int kx = 0; kx < 3; ++kx)
                {
                    __half const* src = sBufA + ((ly + ky) * 20 + (lx + kx)) * 32;
                    int kOff = ky * 3 + kx;
                    float xVec[32];
#pragma unroll
                    for (int ic = 0; ic < 32; ++ic) xVec[ic] = __half2float(src[ic]);
                    for (int oc = 0; oc < 16; ++oc)
                    {
                        __half const* wRow = W + kOffConv1W + (oc * 32) * 9;
                        float s = acc[oc];
#pragma unroll
                        for (int ic = 0; ic < 32; ++ic) s = fmaf(__half2float(wRow[ic * 9 + kOff]), xVec[ic], s);
                        acc[oc] = s;
                    }
                }
            }
#pragma unroll
            for (int oc = 0; oc < 16; ++oc) dst[oc] = __float2half_rn(fmaxf(acc[oc], 0.0f));
        }
    }
    __syncthreads();

    // 4c. Conv2 (3x3, 16 -> 16) + AlphaHead shortcut (image 1x1 + short_g bilinear) -> sBufA [18][18][16]
    //     Note: sBufA is reused as x2 [18][18][16] (stores pre-ReLU feature for g1 pooling; ReLU applied in 4d).
    for (int idx = tid; idx < 324; idx += 256)
    {
        int ly = idx / 18;
        int lx = idx - ly * 18;
        int gy = y0 + ly - 1;
        int gx = x0 + lx - 1;
        __half* dst = sBufA + idx * 16;
        if (gy < 0 || gy >= p.h || gx < 0 || gx >= p.w)
        {
#pragma unroll
            for (int oc = 0; oc < 16; ++oc) dst[oc] = __float2half_rn(0.0f);
        }
        else
        {
            float im[3];
            ldFrame(img, p.frame, gy, gx, im, fmt);
            float acc[16];
#pragma unroll
            for (int oc = 0; oc < 16; ++oc)
            {
                acc[oc] = __half2float(W[kOffConv2B + oc])
                        + __half2float(W[kOffShortB + oc])
                        + __half2float(W[kOffShortW + oc * 3 + 0]) * im[0]
                        + __half2float(W[kOffShortW + oc * 3 + 1]) * im[1]
                        + __half2float(W[kOffShortW + oc * 3 + 2]) * im[2]
                        + bilinearTapHalf(shortG, t.sShortG, h2, w2, gy, gx, oc);
            }
            for (int ky = 0; ky < 3; ++ky)
            {
                int sy = ly + ky - 1;
                if (sy < 0 || sy >= 18) continue;
                for (int kx = 0; kx < 3; ++kx)
                {
                    int sx = lx + kx - 1;
                    if (sx < 0 || sx >= 18) continue;
                    // For halo boundary pixels (ly==0/17 or lx==0/17), out-of-image neighbors are already 0
                    __half const* src = sBufB + (sy * 18 + sx) * 16;
                    int kOff = ky * 3 + kx;
                    float xVec[16];
#pragma unroll
                    for (int ic = 0; ic < 16; ++ic) xVec[ic] = __half2float(src[ic]);
                    for (int oc = 0; oc < 16; ++oc)
                    {
                        __half const* wRow = W + kOffConv2W + (oc * 16) * 9;
                        float s = acc[oc];
#pragma unroll
                        for (int ic = 0; ic < 16; ++ic) s = fmaf(__half2float(wRow[ic * 9 + kOff]), xVec[ic], s);
                        acc[oc] = s;
                    }
                }
            }
#pragma unroll
            for (int oc = 0; oc < 16; ++oc) dst[oc] = __float2half_rn(acc[oc]);
        }
    }
    __syncthreads();

    // 4d. Head 3x3 Conv (16 -> 1) on ReLU(sBufA) -> mask, frame_alpha, g1[0..16], mask16
    float logit = __half2float(W[kOffHeadB]);
    for (int ky = 0; ky < 3; ++ky)
    {
        for (int kx = 0; kx < 3; ++kx)
        {
            __half const* src = sBufA + ((ty + ky) * 18 + (tx + kx)) * 16;
            int kOff = ky * 3 + kx;
#pragma unroll
            for (int ic = 0; ic < 16; ++ic)
            {
                float r = fmaxf(__half2float(src[ic]), 0.0f);
                logit = fmaf(__half2float(W[kOffHeadW + ic * 9 + kOff]), r, logit);
            }
        }
    }
    float const matte = fminf(fmaxf(logit, 0.0f), 1.0f);
    maskOut[static_cast<size_t>(yy) * p.w + xx] = matte;

    // Write frame_alpha
    {
        float v[4];
        ldFrame(img, p.frame, yy, xx, v, fmt);
#pragma unroll
        for (int ch = 0; ch < 3; ++ch) v[ch] = fmaf(v[ch], p.imageScale[ch], p.imageBias[ch]);
        v[3] = matte;
        size_t block = (static_cast<size_t>(yy >> 1) * w2 + (xx >> 1)) * t.sFrameAlpha.pixel;
        int first = (((yy & 1) << 1) | (xx & 1)) * 4;
        if (packedLayout(t.sFrameAlpha))
        {
            st8(frameAlphaOut + block + first, v);
        }
        else
        {
#pragma unroll
            for (int ch = 0; ch < 4; ++ch)
                frameAlphaOut[block + (first + ch) * t.sFrameAlpha.channel] = __float2half_rn(v[ch]);
        }
    }

    // Store logit & matte in sBufB for 16x16 pooling (reuse sBufB[0..511] as floats? Use sBufB half or warp reduce!)
    // Use warp-level reduction per row (16 rows, 16 threads per row -> half-warp!)
    float rowMatte = matte;
    float rowLogit = logit;
#pragma unroll
    for (int off = 8; off > 0; off >>= 1)
    {
        rowMatte += __shfl_down_sync(0xFFFFFFFFu, rowMatte, off, 16);
        rowLogit += __shfl_down_sync(0xFFFFFFFFu, rowLogit, off, 16);
    }
    if (tx == 0)
    {
        sMaskSum[ty] = rowMatte;
        sPool[16 * 16 + ty] = rowLogit;
    }
    // Pool 16 feature channels from sBufA[(ty+1)*18 + (tx+1)]
    __half const* ownFeat = sBufA + ((ty + 1) * 18 + (tx + 1)) * 16;
#pragma unroll
    for (int c = 0; c < 16; ++c)
    {
        float fv = __half2float(ownFeat[c]);
#pragma unroll
        for (int off = 8; off > 0; off >>= 1)
            fv += __shfl_down_sync(0xFFFFFFFFu, fv, off, 16);
        if (tx == 0) sPool[c * 16 + ty] = fv;
    }
    __syncthreads();

    if (tid < 17)
    {
        float sum = 0.0f;
#pragma unroll
        for (int r = 0; r < 16; ++r) sum += sPool[tid * 16 + r];
        size_t plane16 = static_cast<size_t>(h16) * w16;
        g1Out[static_cast<size_t>(tid) * plane16 + static_cast<size_t>(cy) * w16 + cx] = sum * (1.0f / 256.0f);
    }
    if (tid == 17)
    {
        float msum = 0.0f;
#pragma unroll
        for (int r = 0; r < 16; ++r) msum += sMaskSum[r];
        mask16Out[static_cast<size_t>(cy) * w16 + cx] = __float2half_rn(msum * (1.0f / 256.0f));
    }
}
} // namespace

int sparseUp21Enqueue(SparseUp21Params const& p, SparseUp21Tensors const& t,
    float* maskOut, float* g1Out, void* frameAlphaOut, void* mask16Out, void* g2Out,
    cudaStream_t stream)
{
    if (p.h <= 0 || p.w <= 0 || (p.h % 16) != 0 || (p.w % 16) != 0)
        return static_cast<int>(cudaErrorInvalidValue);
    dim3 grid(p.w >> 4, p.h >> 4);
    dim3 block(256);
    kSparseUp21Alpha<<<grid, block, 0, stream>>>(
        p, t, maskOut, g1Out,
        static_cast<__half*>(frameAlphaOut),
        static_cast<__half*>(mask16Out),
        static_cast<__half*>(g2Out),
        imageLayout());
    return static_cast<int>(cudaGetLastError());
}
} // namespace mae
