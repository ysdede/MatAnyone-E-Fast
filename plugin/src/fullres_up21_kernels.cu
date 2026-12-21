#include "fullres_up21_kernels.h"
#include "stem_up_kernels.h"
#include "kernel_common.h"
#include <mma.h>

namespace mae
{
namespace
{
using namespace nvcuda;

// 8 warps (256 threads) per CTA, 1 CTA per 16x16 full-res output tile (= 8x8 p2 pooling window).
// Static shared memory: 6400 + 20736 + 8192 = 35328 B (34.5 KB <= 48 KB default limit!).
__global__ void __launch_bounds__(256, 3) kSkipUpConv1Wmma(
    SkipUpParams p,
    unsigned char const* __restrict__ image,
    __half const* __restrict__ p2,
    __half const* __restrict__ conv1Weight,
    float const* __restrict__ conv1Bias,
    __half* __restrict__ out,
    __half* __restrict__ g2,
    int fmt)
{
    __shared__ __half sP2[10][10][32];       // 6400 B (8x8 p2 window + 1-cell halo)
    __shared__ __half sEntered[18][18][32];  // 20736 B (16x16 tile + 1-px halo; each pixel = 32 halves = 64B aligned!)
    __shared__ float sWarp[8][16][16];       // 8192 B

    int const tid = threadIdx.x;
    int const warp = tid >> 5;
    int const lane = tid & 31;

    int const H = p.h, W = p.w;
    int const h2 = H >> 1, w2 = W >> 1;
    int const x0 = blockIdx.x * 16, y0 = blockIdx.y * 16;
    int const gx0 = blockIdx.x * 8, gy0 = blockIdx.y * 8;

    // 1. Load 10x10 p2 halo tile (100 * 4 = 400 uint4s)
    for (int idx = tid; idx < 400; idx += 256)
    {
        int cell = idx >> 2;
        int cg = idx & 3;
        int hy = cell / 10;
        int hx = cell - hy * 10;
        int gy = min(max(gy0 + hy - 1, 0), h2 - 1);
        int gx = min(max(gx0 + hx - 1, 0), w2 - 1);
        st16(&sP2[hy][hx][cg * 8], ld16(p2 + (static_cast<size_t>(gy) * w2 + gx) * 32 + cg * 8));
    }
    __syncthreads();

    // 2. Pool inner 8x8 p2 window -> 1 pixel of g2 [1, H/16, W/16, 32] HWC8 (first 32 threads, 1 channel each)
    if (p.pool == 8 && tid < 32)
    {
        float sum = 0.0f;
        for (int hy = 1; hy <= 8; ++hy)
        {
#pragma unroll
            for (int hx = 1; hx <= 8; ++hx)
                sum += __half2float(sP2[hy][hx][tid]);
        }
        int const hp = h2 >> 3, wp = w2 >> 3;
        (void)hp;
        g2[(static_cast<size_t>(blockIdx.y) * wp + blockIdx.x) * 32 + tid] = __float2half(sum * (1.0f / 64.0f));
    }

    // 3. Compute sEntered[18][18][32] = relu(conv1x1(image) + bilinear2x(p2)), zero outside [0..H-1, 0..W-1]
    // 324 pixels * 4 groups (8 ch each) = 1296 uint4 writes across 256 threads
    for (int idx = tid; idx < 1296; idx += 256)
    {
        int pix = idx >> 2;
        int cg = idx & 3;
        int ty = pix / 18;
        int tx = pix - ty * 18;
        int yy = y0 + ty - 1;
        int xx = x0 + tx - 1;
        if (yy < 0 || yy >= H || xx < 0 || xx >= W)
        {
            st16(&sEntered[ty][tx][cg * 8], make_uint4(0, 0, 0, 0));
        }
        else
        {
            float rgb[3];
            ldFrame(image, p.frame, yy, xx, rgb, fmt);
            int ky = yy >> 1, kx = xx >> 1;
            int oy = (yy & 1) ? min(ky + 1, h2 - 1) : max(ky - 1, 0);
            int ox = (xx & 1) ? min(kx + 1, w2 - 1) : max(kx - 1, 0);
            int hy0 = (ky - gy0) + 1, hx0 = (kx - gx0) + 1;
            int hy1 = (oy - gy0) + 1, hx1 = (ox - gx0) + 1;

            int c0 = cg * 8;
            float t00[8], t01[8], t10[8], t11[8], acc8[8];
            unpack8(ld16(&sP2[hy0][hx0][c0]), t00);
            unpack8(ld16(&sP2[hy0][hx1][c0]), t01);
            unpack8(ld16(&sP2[hy1][hx0][c0]), t10);
            unpack8(ld16(&sP2[hy1][hx1][c0]), t11);
#pragma unroll
            for (int i = 0; i < 8; ++i)
            {
                float const* w = p.weight + (c0 + i) * 3;
                float v = p.bias[c0 + i] + w[0] * rgb[0] + w[1] * rgb[1] + w[2] * rgb[2];
                v = fmaf(0.5625f, t00[i], v);
                v = fmaf(0.1875f, t01[i], v);
                v = fmaf(0.1875f, t10[i], v);
                v = fmaf(0.0625f, t11[i], v);
                acc8[i] = fmaxf(v, 0.0f);
            }
            st16(&sEntered[ty][tx][c0], pack8(acc8));
        }
    }

    // Load 9 taps x 2 K-slices = 18 matrix_b [16, 16] col_major fragments into registers
    wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::col_major> fragB[9][2];
#pragma unroll
    for (int tap = 0; tap < 9; ++tap)
    {
        __half const* wTap = conv1Weight + tap * (16 * 32);
        wmma::load_matrix_sync(fragB[tap][0], wTap, 32);
        wmma::load_matrix_sync(fragB[tap][1], wTap + 16, 32);
    }

    int const rx = lane >> 1;
    int const sub = (lane & 1) * 8;
    float bReg[8];
#pragma unroll
    for (int i = 0; i < 8; ++i) bReg[i] = conv1Bias[sub + i];

    __syncthreads();

    // 4. Zero-im2col WMMA 3x3 32->16 conv + bias + ReLU: each warp computes 2 output rows (ry = 2*warp, 2*warp + 1)
#pragma unroll
    for (int rSub = 0; rSub < 2; ++rSub)
    {
        int const ry = warp * 2 + rSub;
        wmma::fragment<wmma::accumulator, 16, 16, 16, float> acc;
        wmma::fill_fragment(acc, 0.0f);
#pragma unroll
        for (int dy = 0; dy < 3; ++dy)
        {
#pragma unroll
            for (int dx = 0; dx < 3; ++dx)
            {
                int const tap = dy * 3 + dx;
                wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::row_major> fragA0, fragA1;
                wmma::load_matrix_sync(fragA0, &sEntered[ry + dy][dx][0], 32);
                wmma::mma_sync(acc, fragA0, fragB[tap][0], acc);
                wmma::load_matrix_sync(fragA1, &sEntered[ry + dy][dx][16], 32);
                wmma::mma_sync(acc, fragA1, fragB[tap][1], acc);
            }
        }
        wmma::store_matrix_sync(&sWarp[warp][0][0], acc, 16, wmma::mem_row_major);
        __syncwarp();

        float out8[8];
#pragma unroll
        for (int i = 0; i < 8; ++i)
            out8[i] = fmaxf(sWarp[warp][rx][sub + i] + bReg[i], 0.0f);
        st16(out + (static_cast<size_t>(y0 + ry) * W + (x0 + rx)) * 16 + sub, pack8(out8));
        __syncwarp();
    }
}

__device__ __forceinline__ void addAlphaTaps(AlphaParams const& p, int c, float feature, float* v)
{
    float r = fmaxf(feature, 0.0f);
#pragma unroll
    for (int t = 0; t < 9; ++t) v[t] = fmaf(p.weight[c * 9 + t], r, v[t]);
}

// 8 warps (256 threads) per CTA, 1 CTA per 16x16 full-res output tile (p.pool == 16, p.c == 16).
// Shared memory: union(sIn[20][20][16] + sWarp[8][16][16] = 20992 B, sLogit[256] + sPart[18*16] = 2176 B)
//                + sContrib[9*324] (11664 B) + sFeature[16*256] (8192 B) = 40848 B (39.9 KB <= 48 KB!).
union StageScratch
{
    struct
    {
        __half sIn[20][20][16];
        float sWarp[8][16][16];
    } conv;
    struct
    {
        float sLogit[256];
        float sPart[18 * 16];
    } tail;
};

__global__ void __launch_bounds__(256, 2) kConvAlphaHeadWmma(
    AlphaParams p,
    __half const* __restrict__ conv1Out,
    unsigned char const* __restrict__ image,
    __half const* __restrict__ shortG,
    __half const* __restrict__ conv2Weight,
    float const* __restrict__ conv2Bias,
    float* __restrict__ alpha,
    float* __restrict__ pooled,
    __half* __restrict__ encoder,
    void* __restrict__ pooledMatte,
    int fmt)
{
    __shared__ StageScratch sU;
    __shared__ float sContrib[9 * 18 * 18];
    __shared__ __half sFeature[16 * 256];

    int const tid = threadIdx.x;
    int const threads = 256;
    int const warp = tid >> 5;
    int const lane = tid & 31;

    int const H = p.h, W = p.w;
    int const h2 = H >> 1, w2 = W >> 1;
    int const x0 = blockIdx.x * 16, y0 = blockIdx.y * 16;

    // 1. Load 20x20 halo tile of conv1Out [1, H, W, 16] (400 * 2 = 800 uint4s), zero-padded outside [0..H-1, 0..W-1]
    for (int idx = tid; idx < 800; idx += 256)
    {
        int pix = idx >> 1;
        int cg = idx & 1;
        int iy = pix / 20;
        int ix = pix - iy * 20;
        int yy = y0 + iy - 2;
        int xx = x0 + ix - 2;
        uint4 val = make_uint4(0, 0, 0, 0);
        if (yy >= 0 && yy < H && xx >= 0 && xx < W)
            val = ld16(conv1Out + (static_cast<size_t>(yy) * W + xx) * 16 + cg * 8);
        st16(&sU.conv.sIn[iy][ix][cg * 8], val);
    }

    // Preload 9 taps of [16, 16] col_major conv2 weights
    wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::col_major> fragB[9];
#pragma unroll
    for (int tap = 0; tap < 9; ++tap)
        wmma::load_matrix_sync(fragB[tap], conv2Weight + tap * 256, 16);

    __syncthreads();

    // 2. Compute 3x3 16->16 conv2 + shortcut + addAlphaTaps for the 18x18 inner tile (ty=0..17, tx=0..17)
    // Distribute 18 rows across 8 warps
    float const tapW[4] = {0.5625f, 0.1875f, 0.1875f, 0.0625f};
    for (int ty = warp; ty < 18; ty += 8)
    {
        int const yy = y0 + ty - 1;
        if (yy < 0 || yy >= H)
        {
            for (int tx = lane; tx < 18; tx += 32)
            {
                int const tileIdx = ty * 18 + tx;
#pragma unroll
                for (int t = 0; t < 9; ++t) sContrib[t * 324 + tileIdx] = 0.0f;
            }
            continue;
        }

        // Pass 0: tx = 0..15 (xStart = 0); Pass 1: tx = 16..17 via xStart = 2 (rows 14..15 of the 16-row WMMA tile!)
#pragma unroll
        for (int pass = 0; pass < 2; ++pass)
        {
            int const xStart = pass * 2;
            wmma::fragment<wmma::accumulator, 16, 16, 16, float> acc;
            wmma::fill_fragment(acc, 0.0f);
#pragma unroll
            for (int dy = 0; dy < 3; ++dy)
            {
#pragma unroll
                for (int dx = 0; dx < 3; ++dx)
                {
                    wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::row_major> fragA;
                    wmma::load_matrix_sync(fragA, &sU.conv.sIn[ty + dy][xStart + dx][0], 16);
                    wmma::mma_sync(acc, fragA, fragB[dy * 3 + dx], acc);
                }
            }
            wmma::store_matrix_sync(&sU.conv.sWarp[warp][0][0], acc, 16, wmma::mem_row_major);
            __syncwarp();

            // In pass 0 lanes 0..15 process m=0..15 (tx=0..15); in pass 1 lanes 14..15 process m=14..15 (tx=16..17)
            if ((pass == 0 && lane < 16) || (pass == 1 && (lane == 14 || lane == 15)))
            {
                int const m = lane;
                int const tx = xStart + m;
                int const xx = x0 + tx - 1;
                int const tileIdx = ty * 18 + tx;
                float v[9] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};

                if (xx >= 0 && xx < W)
                {
                    bool const own = (ty >= 1 && ty <= 16 && tx >= 1 && tx <= 16);
                    int const ownIdx = (ty - 1) * 16 + (tx - 1);

                    float im[3];
                    ldFrame(image, p.frame, yy, xx, im, fmt);
                    int const ky = yy >> 1, kx = xx >> 1;
                    int const oy = (yy & 1) ? min(ky + 1, h2 - 1) : max(ky - 1, 0);
                    int const ox = (xx & 1) ? min(kx + 1, w2 - 1) : max(kx - 1, 0);
                    __half const* tapPtr[4] = {
                        shortG + (static_cast<size_t>(ky) * w2 + kx) * 16,
                        shortG + (static_cast<size_t>(ky) * w2 + ox) * 16,
                        shortG + (static_cast<size_t>(oy) * w2 + kx) * 16,
                        shortG + (static_cast<size_t>(oy) * w2 + ox) * 16,
                    };

#pragma unroll
                    for (int cg = 0; cg < 2; ++cg)
                    {
                        int const c0 = cg * 8;
                        float f[8];
#pragma unroll
                        for (int j = 0; j < 8; ++j)
                        {
                            // Match FP16 storage rounding of /Conv_1_output_0
                            __half hConv2 = __float2half(sU.conv.sWarp[warp][m][c0 + j] + conv2Bias[c0 + j]);
                            f[j] = __half2float(hConv2);
                        }
#pragma unroll
                        for (int q = 0; q < 4; ++q)
                        {
                            float t8[8];
                            unpack8(ld16(tapPtr[q] + c0), t8);
#pragma unroll
                            for (int j = 0; j < 8; ++j) f[j] = fmaf(tapW[q], t8[j], f[j]);
                        }
#pragma unroll
                        for (int j = 0; j < 8; ++j)
                        {
                            int const c = c0 + j;
                            float const* sw = p.shortWeight + c * 3;
                            f[j] += p.shortBias[c] + sw[0] * im[0] + sw[1] * im[1] + sw[2] * im[2];
                            if (own) sFeature[c * 256 + ownIdx] = __float2half(f[j]);
                            addAlphaTaps(p, c, f[j], v);
                        }
                    }
                }
#pragma unroll
                for (int t = 0; t < 9; ++t) sContrib[t * 324 + tileIdx] = v[t];
            }
            __syncwarp();
        }
    }
    __syncthreads();

    // 3. Stage 2: Exact MaeAlphaHead matte + encoderInput (frame_alpha HWC8) + 16x16 pooling (g1 & mask16)
    float* sLogit = sU.tail.sLogit;
    float* sPart = sU.tail.sPart;
    int const n = 256, lTile = 18, tiles = 324;

    for (int i = tid; i < n; i += threads)
    {
        int r = i >> 4, j = i & 15;
        float const* at = sContrib + r * lTile + j;
        float acc = p.bias;
#pragma unroll
        for (int ky = 0; ky < 3; ++ky)
#pragma unroll
            for (int kx = 0; kx < 3; ++kx) acc += at[(ky * 3 + kx) * tiles + ky * lTile + kx];
        size_t const pixel = static_cast<size_t>(y0 + r) * W + (x0 + j);
        float const matte = fminf(fmaxf(acc, 0.0f), 1.0f);
        alpha[pixel] = matte;
        sLogit[i] = acc;
        if (p.encoderInput == 1)
        {
            int const yy = y0 + r, xx = x0 + j;
            size_t const block = (static_cast<size_t>(yy >> 1) * w2 + (xx >> 1)) * 16;
            int const place = ((yy & 1) << 1) | (xx & 1);
            float v4[4];
            ldFrame(image, p.frame, yy, xx, v4, fmt);
#pragma unroll
            for (int ch = 0; ch < 3; ++ch) v4[ch] = fmaf(v4[ch], p.imageScale[ch], p.imageBias[ch]);
            v4[3] = matte;
            st8(encoder + block + place * 4, v4);
        }
    }
    __syncthreads();

    int const channels = 16 + (p.pooledMatte ? 2 : 1);
    for (int i = tid; i < channels * 16; i += threads)
    {
        int c = i >> 4, row = i & 15;
        float sum = 0.0f;
        if (c < 16)
        {
            __half const* src = sFeature + c * 256 + row * 16;
            for (int j = 0; j < 16; ++j) sum += __half2float(src[j]);
        }
        else if (c == 16)
        {
            for (int j = 0; j < 16; ++j) sum += sLogit[row * 16 + j];
        }
        else
        {
            for (int j = 0; j < 16; ++j) sum += fminf(fmaxf(sLogit[row * 16 + j], 0.0f), 1.0f);
        }
        sPart[i] = sum;
    }
    __syncthreads();

    int const hp = H >> 4, wp = W >> 4;
    if (tid < channels)
    {
        int const c = tid;
        float sum = 0.0f;
        for (int row = 0; row < 16; ++row) sum += sPart[c * 16 + row];
        float const mean = sum * (1.0f / 256.0f);
        if (c <= 16)
            pooled[(static_cast<size_t>(c) * hp + blockIdx.y) * wp + blockIdx.x] = mean;
        else if (p.pooledMatte == 2)
            static_cast<__half*>(pooledMatte)[static_cast<size_t>(blockIdx.y) * wp + blockIdx.x] = __float2half(mean);
        else
            static_cast<float*>(pooledMatte)[static_cast<size_t>(blockIdx.y) * wp + blockIdx.x] = mean;
    }
}
} // namespace

int skipUpConv1Enqueue(SkipUpParams const& p, void const* image, void const* p2,
    void const* conv1Weight, float const* conv1Bias, void* out, void* g2, cudaStream_t stream)
{
    if (p.c != 32 || !p.half || (p.h % 16) != 0 || (p.w % 16) != 0)
        return static_cast<int>(cudaErrorInvalidValue);
    dim3 block(256);
    dim3 grid(p.w / 16, p.h / 16);
    kSkipUpConv1Wmma<<<grid, block, 0, stream>>>(
        p,
        static_cast<unsigned char const*>(image),
        static_cast<__half const*>(p2),
        static_cast<__half const*>(conv1Weight),
        conv1Bias,
        static_cast<__half*>(out),
        static_cast<__half*>(g2),
        imageLayout());
    return static_cast<int>(cudaGetLastError());
}

int convAlphaHeadEnqueue(AlphaParams const& p, void const* conv1Out, void const* image, void const* shortG,
    void const* conv2Weight, float const* conv2Bias, float* alpha, float* pooled, void* frameAlpha, void* mask16,
    cudaStream_t stream)
{
    if (p.c != 16 || p.pool != 16 || !p.xHalf || !p.shortcut || (p.h % 16) != 0 || (p.w % 16) != 0)
        return static_cast<int>(cudaErrorInvalidValue);
    dim3 block(256);
    dim3 grid(p.w / 16, p.h / 16);
    kConvAlphaHeadWmma<<<grid, block, 0, stream>>>(
        p,
        static_cast<__half const*>(conv1Out),
        static_cast<unsigned char const*>(image),
        static_cast<__half const*>(shortG),
        static_cast<__half const*>(conv2Weight),
        conv2Bias,
        alpha,
        pooled,
        static_cast<__half*>(frameAlpha),
        mask16,
        imageLayout());
    return static_cast<int>(cudaGetLastError());
}
} // namespace mae
