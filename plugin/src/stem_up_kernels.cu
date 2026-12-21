#include "stem_up_kernels.h"
#include "kernel_common.h"
#include <mma.h>

namespace mae
{
namespace
{
int gImageLayout = 0;

// Vectorized 4-pixels-per-thread (16-byte uint4 load, three 4-byte uint32 stores) RGBA8/BGRA8 -> planar RGB8
__global__ void kUnpackRgba4(uint4 const* __restrict__ rgba4, uint32_t* __restrict__ r4,
    uint32_t* __restrict__ g4, uint32_t* __restrict__ b4, size_t n4, int bgra)
{
    size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= n4) return;
    uint4 px = rgba4[idx];
    uint32_t p0 = px.x, p1 = px.y, p2 = px.z, p3 = px.w;
    uint32_t c0 = (p0 & 0xffu) | ((p1 & 0xffu) << 8) | ((p2 & 0xffu) << 16) | ((p3 & 0xffu) << 24);
    uint32_t c1 = ((p0 >> 8) & 0xffu) | (((p1 >> 8) & 0xffu) << 8) | (((p2 >> 8) & 0xffu) << 16) | (((p3 >> 8) & 0xffu) << 24);
    uint32_t c2 = ((p0 >> 16) & 0xffu) | (((p1 >> 16) & 0xffu) << 8) | (((p2 >> 16) & 0xffu) << 16) | (((p3 >> 16) & 0xffu) << 24);
    r4[idx] = bgra ? c2 : c0;
    g4[idx] = c1;
    b4[idx] = bgra ? c0 : c2;
}

using namespace nvcuda;

// 6 warps (192 threads) per CTA.
// Covers 2x8 cells of g4 = 4x16 pixels of stem (4 rows of 16 pixels; each row is one 16x64 WMMA M-tile).
// Warps 0..3 compute entered channels 0..63 (16 channels per warp).
// Warps 4..5 compute short2 channels 0..31 (16 channels per warp).
__global__ void __launch_bounds__(192, 4) kStemUpWmma(
    int h2, int w2,
    __half const* __restrict__ stem,
    __half const* __restrict__ g4,
    __half const* __restrict__ shortG,
    __half const* __restrict__ weight,
    float const* __restrict__ bias,
    __half* __restrict__ entered,
    __half* __restrict__ short2)
{
    __shared__ __half sStem[4][16][64];     // 8192 B
    __shared__ __half sG4[4][10][64];       // 5120 B (2+2 halo rows x 8+2 halo cols)
    __shared__ __half sShortG[4][10][32];   // 2560 B
    __shared__ float sAcc[6][16][16];       // 6144 B (22016 B total)

    int const tid = threadIdx.x;
    int const warp = tid >> 5;
    int const lane = tid & 31;

    int const h4 = h2 >> 1, w4 = w2 >> 1;
    int const gx0 = blockIdx.x * 8;   // g4 col start
    int const gy0 = blockIdx.y * 2;   // g4 row start
    int const sx0 = gx0 * 2;          // stem col start (multiple of 16)
    int const sy0 = gy0 * 2;          // stem row start

    // Load warp's [16, 64] weight slice into 4 col_major 16x16x16 matrix_b fragments
    int const outC0 = warp * 16;
    wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::col_major> fragB[4];
#pragma unroll
    for (int k = 0; k < 4; ++k)
    {
        wmma::load_matrix_sync(fragB[k], weight + outC0 * 64 + k * 16, 64);
    }

    // Cooperative uint4 (8 halves = 16 B) load of sStem: 4 * 16 * 8 = 512 uint4s
    for (int idx = tid; idx < 512; idx += 192)
    {
        int ry = idx >> 7;
        int rx = (idx >> 3) & 15;
        int cg = idx & 7;
        int yy = sy0 + ry, xx = sx0 + rx;
        uint4 val = make_uint4(0, 0, 0, 0);
        if (yy < h2 && xx < w2)
            val = ld16(stem + (static_cast<size_t>(yy) * w2 + xx) * 64 + cg * 8);
        st16(&sStem[ry][rx][cg * 8], val);
    }

    // Cooperative uint4 load of sG4: 4 * 10 * 8 = 320 uint4s (halo around [gy0..gy0+1, gx0..gx0+7])
    for (int idx = tid; idx < 320; idx += 192)
    {
        int hy = idx / 80;
        int rem = idx - hy * 80;
        int hx = rem >> 3;
        int cg = rem & 7;
        int gy = min(max(gy0 + hy - 1, 0), h4 - 1);
        int gx = min(max(gx0 + hx - 1, 0), w4 - 1);
        st16(&sG4[hy][hx][cg * 8], ld16(g4 + (static_cast<size_t>(gy) * w4 + gx) * 64 + cg * 8));
    }

    // Cooperative uint4 load of sShortG: 4 * 10 * 4 = 160 uint4s
    if (tid < 160)
    {
        int hy = tid / 40;
        int rem = tid - hy * 40;
        int hx = rem >> 2;
        int cg = rem & 3;
        int gy = min(max(gy0 + hy - 1, 0), h4 - 1);
        int gx = min(max(gx0 + hx - 1, 0), w4 - 1);
        st16(&sShortG[hy][hx][cg * 8], ld16(shortG + (static_cast<size_t>(gy) * w4 + gx) * 32 + cg * 8));
    }

    __syncthreads();

    // Preload this lane's 8 biases: 2 lanes per pixel (rx = lane >> 1, sub = (lane & 1) * 8)
    int const rx = lane >> 1;
    int const sub = (lane & 1) * 8;
    float bReg[8];
#pragma unroll
    for (int i = 0; i < 8; ++i) bReg[i] = bias[outC0 + sub + i];

    int const hxBase = (rx >> 1) + 1; // index in sG4/sShortG (1..8)
    int const qx = rx & 1;
    int const hx0 = qx ? hxBase : (hxBase - 1);
    int const hx1 = qx ? (hxBase + 1) : hxBase;
    float const wx0 = qx ? 0.75f : 0.25f;
    float const wx1 = qx ? 0.25f : 0.75f;

#pragma unroll
    for (int ry = 0; ry < 4; ++ry)
    {
        int const yy = sy0 + ry;
        if (yy >= h2) break;

        wmma::fragment<wmma::accumulator, 16, 16, 16, float> acc;
        wmma::fill_fragment(acc, 0.0f);
#pragma unroll
        for (int k = 0; k < 4; ++k)
        {
            wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::row_major> fragA;
            wmma::load_matrix_sync(fragA, &sStem[ry][0][k * 16], 64);
            wmma::mma_sync(acc, fragA, fragB[k], acc);
        }
        wmma::store_matrix_sync(&sAcc[warp][0][0], acc, 16, wmma::mem_row_major);
        __syncwarp();

        int const xx = sx0 + rx;
        if (xx < w2)
        {
            int const hyBase = (ry >> 1) + 1; // 1 or 2
            int const qy = ry & 1;
            int const hy0 = qy ? hyBase : (hyBase - 1);
            int const hy1 = qy ? (hyBase + 1) : hyBase;
            float const wy0 = qy ? 0.75f : 0.25f;
            float const wy1 = qy ? 0.25f : 0.75f;

            float const w00 = wy0 * wx0, w01 = wy0 * wx1, w10 = wy1 * wx0, w11 = wy1 * wx1;
            float t00[8], t01[8], t10[8], t11[8], out8[8];

            if (warp < 4)
            {
                int const cOff = warp * 16 + sub;
                unpack8(ld16(&sG4[hy0][hx0][cOff]), t00);
                unpack8(ld16(&sG4[hy0][hx1][cOff]), t01);
                unpack8(ld16(&sG4[hy1][hx0][cOff]), t10);
                unpack8(ld16(&sG4[hy1][hx1][cOff]), t11);
#pragma unroll
                for (int i = 0; i < 8; ++i)
                {
                    float v = sAcc[warp][rx][sub + i] + bReg[i];
                    float up = w00 * t00[i] + w01 * t01[i] + w10 * t10[i] + w11 * t11[i];
                    out8[i] = fmaxf(v + up, 0.0f);
                }
                st16(entered + (static_cast<size_t>(yy) * w2 + xx) * 64 + cOff, pack8(out8));
            }
            else
            {
                int const cOff = (warp - 4) * 16 + sub;
                unpack8(ld16(&sShortG[hy0][hx0][cOff]), t00);
                unpack8(ld16(&sShortG[hy0][hx1][cOff]), t01);
                unpack8(ld16(&sShortG[hy1][hx0][cOff]), t10);
                unpack8(ld16(&sShortG[hy1][hx1][cOff]), t11);
#pragma unroll
                for (int i = 0; i < 8; ++i)
                {
                    float v = sAcc[warp][rx][sub + i] + bReg[i];
                    float up = w00 * t00[i] + w01 * t01[i] + w10 * t10[i] + w11 * t11[i];
                    out8[i] = v + up;
                }
                st16(short2 + (static_cast<size_t>(yy) * w2 + xx) * 32 + cOff, pack8(out8));
            }
        }
        __syncwarp();
    }
}
} // namespace

int imageLayout() { return gImageLayout; }
void setImageLayout(int mode) { gImageLayout = mode; }

int unpackRgbaEnqueue(uint8_t const* rgba, int height, int width, int bgra, uint8_t* planarRgb, cudaStream_t stream)
{
    size_t pixels = static_cast<size_t>(height) * width;
    if (pixels % 4 != 0) return static_cast<int>(cudaErrorInvalidValue);
    size_t n4 = pixels / 4;
    uint32_t* r4 = reinterpret_cast<uint32_t*>(planarRgb);
    uint32_t* g4 = reinterpret_cast<uint32_t*>(planarRgb + pixels);
    uint32_t* b4 = reinterpret_cast<uint32_t*>(planarRgb + 2 * pixels);
    int block = 256;
    int grid = static_cast<int>((n4 + block - 1) / block);
    kUnpackRgba4<<<grid, block, 0, stream>>>(reinterpret_cast<uint4 const*>(rgba), r4, g4, b4, n4, bgra);
    return static_cast<int>(cudaGetLastError());
}

int stemUpEnqueue(int h2, int w2, void const* stem, void const* g4, void const* shortG,
    void const* weight, float const* bias, void* entered, void* short2, cudaStream_t stream)
{
    if (h2 % 2 != 0 || w2 % 2 != 0) return static_cast<int>(cudaErrorInvalidValue);
    int h4 = h2 / 2, w4 = w2 / 2;
    dim3 block(192);
    dim3 grid((w4 + 7) / 8, (h4 + 1) / 2);
    kStemUpWmma<<<grid, block, 0, stream>>>(
        h2, w2,
        static_cast<__half const*>(stem),
        static_cast<__half const*>(g4),
        static_cast<__half const*>(shortG),
        static_cast<__half const*>(weight),
        bias,
        static_cast<__half*>(entered),
        static_cast<__half*>(short2));
    return static_cast<int>(cudaGetLastError());
}
} // namespace mae
