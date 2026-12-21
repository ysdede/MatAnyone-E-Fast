#include "guided_upsample_kernels.h"
#include <cuda_runtime.h>

namespace mae
{
namespace
{
__device__ __forceinline__ float sampleBilinear(float const* src, int hLo, int wLo, int loStride, float yHi, float xHi, float scaleY, float scaleX)
{
    float fy = (yHi + 0.5f) * scaleY - 0.5f;
    float fx = (xHi + 0.5f) * scaleX - 0.5f;
    fy = fminf(fmaxf(fy, 0.0f), static_cast<float>(hLo - 1));
    fx = fminf(fmaxf(fx, 0.0f), static_cast<float>(wLo - 1));
    int y0 = static_cast<int>(fy), x0 = static_cast<int>(fx);
    int y1 = min(y0 + 1, hLo - 1), x1 = min(x0 + 1, wLo - 1);
    float wy = fy - static_cast<float>(y0), wx = fx - static_cast<float>(x0);
    float v00 = src[y0 * loStride + x0];
    float v01 = src[y0 * loStride + x1];
    float v10 = src[y1 * loStride + x0];
    float v11 = src[y1 * loStride + x1];
    return (1.0f - wy) * ((1.0f - wx) * v00 + wx * v01) + wy * ((1.0f - wx) * v10 + wx * v11);
}

// 16x16 output tile, radius R = 3 (7x7 box -> 22x22 linear models -> 28x28 halo input = 784 px).
// Shared memory: 4 * 784 * 4B (12544 B) + 4 * 484 * 4B (7744 B) + 64 B = 20352 B (~19.9 KB).
constexpr int kR = 3;
constexpr int kMid = 16 + 2 * kR;      // 22
constexpr int kHalo = 16 + 4 * kR;     // 28

__global__ void __launch_bounds__(256, 4) kGuidedUpsampleRGB(
    float const* __restrict__ alphaLo, int hLo, int wLo, int loStride,
    uchar4 const* __restrict__ rgbaHi, int hHi, int wHi,
    float eps, float* __restrict__ alphaHi)
{
    __shared__ float sP[kHalo][kHalo];
    __shared__ float sR[kHalo][kHalo];
    __shared__ float sG[kHalo][kHalo];
    __shared__ float sB[kHalo][kHalo];
    __shared__ float sAr[kMid][kMid];
    __shared__ float sAg[kMid][kMid];
    __shared__ float sAb[kMid][kMid];
    __shared__ float sB0[kMid][kMid];
    __shared__ int sHasEdge;

    int const tid = threadIdx.x;
    int const x0 = blockIdx.x * 16;
    int const y0 = blockIdx.y * 16;
    float const scaleY = static_cast<float>(hLo) / static_cast<float>(hHi);
    float const scaleX = static_cast<float>(wLo) / static_cast<float>(wHi);

    if (tid == 0) sHasEdge = 0;
    __syncthreads();

    // 1. Sample low-res alpha across 28x28 halo and check if ANY pixel is non-solid (0.001 < p < 0.999)
    int localEdge = 0;
    for (int idx = tid; idx < kHalo * kHalo; idx += 256)
    {
        int hy = idx / kHalo;
        int hx = idx - hy * kHalo;
        int yy = min(max(y0 + hy - 2 * kR, 0), hHi - 1);
        int xx = min(max(x0 + hx - 2 * kR, 0), wHi - 1);
        float p = sampleBilinear(alphaLo, hLo, wLo, loStride, static_cast<float>(yy), static_cast<float>(xx), scaleY, scaleX);
        sP[hy][hx] = p;
        if (p > 1e-3f && p < 1.0f - 1e-3f) localEdge = 1;
    }
    if (__any_sync(0xffffffffu, localEdge))
    {
        if ((tid & 31) == 0) atomicOr(&sHasEdge, 1);
    }
    __syncthreads();

    int const outR = tid >> 4, outC = tid & 15;
    int const outY = y0 + outR, outX = x0 + outC;

    // Fast path (~90% of 4K tiles!): solid foreground or solid background -> skip reading 4K RGBA8 completely!
    if (!sHasEdge)
    {
        if (outY < hHi && outX < wHi)
        {
            float p = sP[outR + 2 * kR][outC + 2 * kR];
            alphaHi[static_cast<size_t>(outY) * wHi + outX] = p < 0.5f ? 0.0f : 1.0f;
        }
        return;
    }

    // 2. Edge/hair tile: load 28x28 4K RGBA8 halo into shared memory (normalized to [0, 1])
    constexpr float kInv255 = 1.0f / 255.0f;
    for (int idx = tid; idx < kHalo * kHalo; idx += 256)
    {
        int hy = idx / kHalo;
        int hx = idx - hy * kHalo;
        int yy = min(max(y0 + hy - 2 * kR, 0), hHi - 1);
        int xx = min(max(x0 + hx - 2 * kR, 0), wHi - 1);
        uchar4 px = rgbaHi[static_cast<size_t>(yy) * wHi + xx];
        sR[hy][hx] = static_cast<float>(px.x) * kInv255;
        sG[hy][hx] = static_cast<float>(px.y) * kInv255;
        sB[hy][hx] = static_cast<float>(px.z) * kInv255;
    }
    __syncthreads();

    // 3. Fit 3x3 RGB ridge linear model q = ar*R + ag*G + ab*B + b0 on each of the 22x22 = 484 centers
    constexpr float kInvN = 1.0f / static_cast<float>((2 * kR + 1) * (2 * kR + 1)); // 1/49
    for (int idx = tid; idx < kMid * kMid; idx += 256)
    {
        int my = idx / kMid;
        int mx = idx - my * kMid;
        float mr = 0.f, mg = 0.f, mb = 0.f, mp = 0.f;
        float crr = 0.f, crg = 0.f, crb = 0.f, cgg = 0.f, cgb = 0.f, cbb = 0.f;
        float crp = 0.f, cgp = 0.f, cbp = 0.f;

        for (int dy = 0; dy <= 2 * kR; ++dy)
        {
#pragma unroll
            for (int dx = 0; dx <= 2 * kR; ++dx)
            {
                float r = sR[my + dy][mx + dx];
                float g = sG[my + dy][mx + dx];
                float b = sB[my + dy][mx + dx];
                float p = sP[my + dy][mx + dx];
                mr += r; mg += g; mb += b; mp += p;
                crr += r * r; crg += r * g; crb += r * b;
                cgg += g * g; cgb += g * b; cbb += b * b;
                crp += r * p; cgp += g * p; cbp += b * p;
            }
        }
        mr *= kInvN; mg *= kInvN; mb *= kInvN; mp *= kInvN;
        float s00 = crr * kInvN - mr * mr + eps;
        float s01 = crg * kInvN - mr * mg;
        float s02 = crb * kInvN - mr * mb;
        float s11 = cgg * kInvN - mg * mg + eps;
        float s12 = cgb * kInvN - mg * mb;
        float s22 = cbb * kInvN - mb * mb + eps;

        float v0 = crp * kInvN - mr * mp;
        float v1 = cgp * kInvN - mg * mp;
        float v2 = cbp * kInvN - mb * mp;

        // Symmetric 3x3 cofactor inverse
        float c00 = s11 * s22 - s12 * s12;
        float c01 = s02 * s12 - s01 * s22;
        float c02 = s01 * s12 - s02 * s11;
        float c11 = s00 * s22 - s02 * s02;
        float c12 = s01 * s02 - s00 * s12;
        float c22 = s00 * s11 - s01 * s01;
        float det = s00 * c00 + s01 * c01 + s02 * c02;
        float invDet = det > 1e-12f ? (1.0f / det) : 0.0f;

        float ar = (c00 * v0 + c01 * v1 + c02 * v2) * invDet;
        float ag = (c01 * v0 + c11 * v1 + c12 * v2) * invDet;
        float ab = (c02 * v0 + c12 * v1 + c22 * v2) * invDet;
        float b0 = mp - ar * mr - ag * mg - ab * mb;

        sAr[my][mx] = ar;
        sAg[my][mx] = ag;
        sAb[my][mx] = ab;
        sB0[my][mx] = b0;
    }
    __syncthreads();

    // 4. Average (ar, ag, ab, b0) over 7x7 window around each of the 16x16 output pixels & evaluate on 4K RGB!
    if (outY < hHi && outX < wHi)
    {
        float mar = 0.f, mag = 0.f, mab = 0.f, mb0 = 0.f;
        for (int dy = 0; dy <= 2 * kR; ++dy)
        {
#pragma unroll
            for (int dx = 0; dx <= 2 * kR; ++dx)
            {
                mar += sAr[outR + dy][outC + dx];
                mag += sAg[outR + dy][outC + dx];
                mab += sAb[outR + dy][outC + dx];
                mb0 += sB0[outR + dy][outC + dx];
            }
        }
        mar *= kInvN; mag *= kInvN; mab *= kInvN; mb0 *= kInvN;
        float r = sR[outR + 2 * kR][outC + 2 * kR];
        float g = sG[outR + 2 * kR][outC + 2 * kR];
        float b = sB[outR + 2 * kR][outC + 2 * kR];
        float q = mar * r + mag * g + mab * b + mb0;
        alphaHi[static_cast<size_t>(outY) * wHi + outX] = fminf(fmaxf(q, 0.0f), 1.0f);
    }
}
} // namespace

int guidedUpsample4KEnqueue(float const* alphaLo, int hLo, int wLo, int loStride,
    uint8_t const* rgbaHi, int hHi, int wHi, float eps, float* alphaHi, cudaStream_t stream)
{
    dim3 block(256);
    dim3 grid((wHi + 15) / 16, (hHi + 15) / 16);
    kGuidedUpsampleRGB<<<grid, block, 0, stream>>>(
        alphaLo, hLo, wLo, loStride,
        reinterpret_cast<uchar4 const*>(rgbaHi), hHi, wHi,
        eps, alphaHi);
    return static_cast<int>(cudaGetLastError());
}
} // namespace mae
