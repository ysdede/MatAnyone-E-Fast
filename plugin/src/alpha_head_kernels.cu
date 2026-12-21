#include "alpha_head_kernels.h"

#include "kernel_common.h"

#include <type_traits>

namespace mae
{
namespace
{
constexpr int kAlphaGroups = kAlphaMaxC / 8;

// Shared memory of one block, in floats: what every pixel of the tile gives to each of the nine
// kernel taps, the unclamped matte of the window, the sums of single rows, and after those the
// features of the window in their storage type. (With the shortcut the kernel computes the
// features itself, in FP32; keeping them so for the pooling was measured: the larger blocks left
// less room for the data cache and the kernel got 0.05 ms slower at 1920x1088. In their storage
// type the averages carry the same rounding as when TensorRT adds the shortcut.)
struct AlphaLayout
{
    int tile;    // side of the window with the ring of pixels the 3x3 kernel reaches
    int contrib; // [9][tile * tile]
    int logit;   // [pool * pool]
    int part;    // [(c + 2) * pool]
    int feature; // [c][pool * pool] of T
};

__host__ __device__ inline AlphaLayout alphaLayout(AlphaParams const& p)
{
    AlphaLayout l;
    l.tile = p.pool + 2;
    l.contrib = 0;
    l.logit = 9 * l.tile * l.tile;
    l.part = l.logit + p.pool * p.pool;
    l.feature = l.part + (p.c + 2) * p.pool;
    return l;
}

inline size_t alphaSharedBytes(AlphaParams const& p)
{
    return static_cast<size_t>(alphaLayout(p).feature) * sizeof(float)
        + static_cast<size_t>(p.c) * p.pool * p.pool * (p.xHalf ? sizeof(__half) : sizeof(float));
}

// What one feature of a pixel gives to the nine outputs the pixel touches.
__device__ __forceinline__ void addTaps(AlphaParams const& p, int c, float feature, float* v)
{
    float r = fmaxf(feature, 0.0f);
#pragma unroll
    for (int t = 0; t < 9; ++t) v[t] = fmaf(p.weight[c * 9 + t], r, v[t]);
}

// One block per pooling window, one thread per pixel of the window and of the ring around it.
//
// Every pixel is read once. Its thread works out what the pixel adds to each of the nine outputs
// it touches (FP32 accumulation over the channels); an output is then the sum of nine such values
// from its neighbourhood.
//
// With SHORTCUT the features of a pixel are x + conv1x1(image) + upsample2(g). The pixel lies
// between four pixels of `g`: (ky, kx) with weight 9/16, its neighbour along the row and the one
// along the column with 3/16 each, and the diagonal one with 1/16. An even row is nearer to the
// row before ky, an odd one to the row after it (the border repeats); the same along a row.
//
// With ENCODER (which needs SHORTCUT) the thread that finishes a pixel's matte also writes the
// mask encoder's input for it: the normalised frame and the matte, four values that go into the
// pixel's place in its 2x2 block; or, with `encoderInput` 2, the matte alone.
template <typename T, bool SHORTCUT, bool ENCODER>
__global__ void kAlphaHead(T const* x, unsigned char const* image, T const* g, float* alpha, float* pooled,
    T* encoder, void* pooledMatte, AlphaParams p, Strides sx, Strides sg, Strides se, int fmt)
{
    extern __shared__ float sMem[];
    AlphaLayout const l = alphaLayout(p);
    float* sContrib = sMem + l.contrib;
    float* sLogit = sMem + l.logit;
    float* sPart = sMem + l.part;
    T* sFeature = reinterpret_cast<T*>(sMem + l.feature);
    int n = p.pool * p.pool, tiles = l.tile * l.tile;
    int tid = threadIdx.x, threads = blockDim.x;
    int x0 = blockIdx.x * p.pool, y0 = blockIdx.y * p.pool;
    int h2 = p.h >> 1, w2 = p.w >> 1;
    float const tapWeight[4] = {0.5625f, 0.1875f, 0.1875f, 0.0625f};
    bool const packed = std::is_same<T, __half>::value && packedLayout(sx) && (!SHORTCUT || packedLayout(sg));

    for (int i = tid; i < tiles; i += threads)
    {
        int ty = i / l.tile, tx = i - ty * l.tile;
        int yy = y0 + ty - 1, xx = x0 + tx - 1;
        float v[9] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
        if (yy >= 0 && yy < p.h && xx >= 0 && xx < p.w) // zero padding outside the image
        {
            size_t at = static_cast<size_t>(yy) * p.w + xx;
            bool own = ty >= 1 && ty <= p.pool && tx >= 1 && tx <= p.pool;
            T* keep = sFeature + (ty - 1) * p.pool + (tx - 1);
            T const* src = x + at * sx.pixel;
            T const* tap[4] = {g, g, g, g};
            float im[3] = {0.0f, 0.0f, 0.0f};
            if (SHORTCUT)
            {
                int ky = yy >> 1, kx = xx >> 1;
                int oy = (yy & 1) ? min(ky + 1, h2 - 1) : max(ky - 1, 0);
                int ox = (xx & 1) ? min(kx + 1, w2 - 1) : max(kx - 1, 0);
                tap[0] = g + (static_cast<size_t>(ky) * w2 + kx) * sg.pixel;
                tap[1] = g + (static_cast<size_t>(ky) * w2 + ox) * sg.pixel;
                tap[2] = g + (static_cast<size_t>(oy) * w2 + kx) * sg.pixel;
                tap[3] = g + (static_cast<size_t>(oy) * w2 + ox) * sg.pixel;
                ldFrame(image, p.frame, yy, xx, im, fmt);
            }
            if (packed)
            {
                // Eight channels at a time: what they need is requested before the first value
                // is used, so that the thread waits for memory once per group. (All sixteen at
                // once would cost registers, and with them the blocks that can run side by
                // side.)
#pragma unroll
                for (int k = 0; k < kAlphaGroups; ++k)
                {
                    if (k * 8 >= p.c) break;
                    uint4 rawX = ld16(src + k * 8), rawG[4];
                    if (SHORTCUT)
                    {
#pragma unroll
                        for (int q = 0; q < 4; ++q) rawG[q] = ld16(tap[q] + k * 8);
                    }
                    float f[8];
                    unpack8(rawX, f);
                    if (SHORTCUT)
                    {
#pragma unroll
                        for (int q = 0; q < 4; ++q)
                        {
                            float t[8];
                            unpack8(rawG[q], t);
#pragma unroll
                            for (int j = 0; j < 8; ++j) f[j] = fmaf(tapWeight[q], t[j], f[j]);
                        }
#pragma unroll
                        for (int j = 0; j < 8; ++j)
                        {
                            float const* w = p.shortWeight + (k * 8 + j) * 3;
                            f[j] += p.shortBias[k * 8 + j] + w[0] * im[0] + w[1] * im[1] + w[2] * im[2];
                        }
                    }
#pragma unroll
                    for (int j = 0; j < 8; ++j)
                    {
                        int c = k * 8 + j;
                        if (c >= p.c) break;
                        if (own) keep[c * n] = toT<T>(f[j]);
                        addTaps(p, c, f[j], v);
                    }
                }
            }
            else if (!SHORTCUT)
            {
                // Other layouts: all channels are requested first here, too.
                T raw[kAlphaMaxC];
#pragma unroll
                for (int c = 0; c < kAlphaMaxC; ++c)
                {
                    if (c >= p.c) break;
                    raw[c] = src[c * sx.channel];
                }
#pragma unroll
                for (int c = 0; c < kAlphaMaxC; ++c)
                {
                    if (c >= p.c) break;
                    if (own) keep[c * n] = raw[c];
                    addTaps(p, c, ldT(&raw[c], 0), v);
                }
            }
            else
            {
                // The shortcut in other layouts: one value at a time.
                for (int c = 0; c < p.c; ++c)
                {
                    float const* w = p.shortWeight + c * 3;
                    float f = ldT(src, c * sx.channel) + (p.shortBias[c] + w[0] * im[0] + w[1] * im[1] + w[2] * im[2]);
#pragma unroll
                    for (int q = 0; q < 4; ++q) f = fmaf(tapWeight[q], ldT(tap[q], c * sg.channel), f);
                    if (own) keep[c * n] = toT<T>(f);
                    addTaps(p, c, f, v);
                }
            }
        }
#pragma unroll
        for (int t = 0; t < 9; ++t) sContrib[t * tiles + i] = v[t];
    }
    __syncthreads();

    // The matte: output (r, j) of the window takes tap (ky, kx) from tile pixel (r + ky, j + kx).
    for (int i = tid; i < n; i += threads)
    {
        int r = i / p.pool, j = i - r * p.pool;
        float const* at = sContrib + r * l.tile + j;
        float acc = p.bias;
#pragma unroll
        for (int ky = 0; ky < 3; ++ky)
#pragma unroll
            for (int kx = 0; kx < 3; ++kx) acc += at[(ky * 3 + kx) * tiles + ky * l.tile + kx];
        size_t const pixel = static_cast<size_t>(y0 + r) * p.w + x0 + j;
        float const matte = fminf(fmaxf(acc, 0.0f), 1.0f);
        alpha[pixel] = matte;
        sLogit[i] = acc;
        if (ENCODER)
        {
            int const yy = y0 + r, xx = x0 + j;
            size_t const block = (static_cast<size_t>(yy >> 1) * (p.w >> 1) + (xx >> 1)) * se.pixel;
            int const place = ((yy & 1) << 1) | (xx & 1); // the pixel's place in its 2x2 block
            if (p.encoderInput == 2)
            {
                // The matte alone: channel `place` of the block. Stored channels last, a block has
                // room for eight channels: one of its pixels clears the four that are not used,
                // which lie in the same line of memory.
                stT(encoder, block + place * se.channel, matte);
                if (place == 0 && std::is_same<T, __half>::value && packedLayout(se))
                {
                    float const zeros[4] = {0.0f, 0.0f, 0.0f, 0.0f};
                    st8(encoder + block + 4, zeros);
                }
            }
            else
            {
                // The image pixel was read a moment ago, by another thread of this block: it
                // comes from the cache.
                float v[4];
                ldFrame(image, p.frame, yy, xx, v, fmt);
#pragma unroll
                for (int ch = 0; ch < 3; ++ch) v[ch] = fmaf(v[ch], p.imageScale[ch], p.imageBias[ch]);
                v[3] = matte;
                // Channels `place * 4` onwards.
                int const first = place * 4;
                if (std::is_same<T, __half>::value && packedLayout(se))
                    st8(encoder + block + first, v); // channels last: the four values lie side by side
                else
                {
#pragma unroll
                    for (int ch = 0; ch < 4; ++ch) stT(encoder, block + (first + ch) * se.channel, v[ch]);
                }
            }
        }
    }
    __syncthreads();

    // Window averages in two steps so that no thread works alone: sums of single rows of a
    // channel, then the sum of a channel's rows. Channel `c` is the unclamped matte, and with
    // `pooledMatte` channel `c + 1` the matte itself.
    int const channels = p.c + (p.pooledMatte ? 2 : 1);
    for (int i = tid; i < channels * p.pool; i += threads)
    {
        int c = i / p.pool, row = i - c * p.pool;
        float sum = 0.0f;
        if (c < p.c)
        {
            T const* src = sFeature + c * n + row * p.pool;
            for (int j = 0; j < p.pool; ++j) sum += ldT(src, j);
        }
        else if (c == p.c)
            for (int j = 0; j < p.pool; ++j) sum += sLogit[row * p.pool + j];
        else
            for (int j = 0; j < p.pool; ++j) sum += fminf(fmaxf(sLogit[row * p.pool + j], 0.0f), 1.0f);
        sPart[i] = sum;
    }
    __syncthreads();
    int hp = p.h / p.pool, wp = p.w / p.pool;
    for (int c = tid; c < channels; c += threads)
    {
        float sum = 0.0f;
        for (int row = 0; row < p.pool; ++row) sum += sPart[c * p.pool + row];
        float const mean = sum / static_cast<float>(n);
        if (c <= p.c) pooled[(static_cast<size_t>(c) * hp + blockIdx.y) * wp + blockIdx.x] = mean;
        else if (p.pooledMatte == 2)
            static_cast<__half*>(pooledMatte)[static_cast<size_t>(blockIdx.y) * wp + blockIdx.x] = __float2half(mean);
        else
            static_cast<float*>(pooledMatte)[static_cast<size_t>(blockIdx.y) * wp + blockIdx.x] = mean;
    }
}
} // namespace

char const* alphaUnsupported(AlphaParams const& p)
{
    if (p.c < 1 || p.c > kAlphaMaxC) return "at most 16 channels are supported";
    if (p.pool < 1 || p.pool > kAlphaMaxPool) return "the pooling window must be between 1 and 32";
    if (p.h < p.pool || p.w < p.pool || p.h % p.pool || p.w % p.pool) return "the size must be a multiple of the pooling window";
    if (p.shortcut && (p.h % 2 || p.w % 2)) return "the size must be even for the shortcut";
    if (p.shortcut && !frameFits(p.frame, p.h, p.w)) return "the image does not lie inside the frame";
    if (p.encoderInput && !p.shortcut) return "the mask encoder's input needs the image, which comes with the shortcut";
    if (alphaSharedBytes(p) > kAlphaMaxShared) return "this many channels with this pooling window need more shared memory than a kernel has";
    return nullptr;
}

template <typename T>
void alphaLaunch(AlphaParams const& p, AlphaTensors const& t, float* alpha, float* pooled, dim3 grid, dim3 block,
    size_t shared, cudaStream_t stream)
{
    T const* x = static_cast<T const*>(t.x);
    unsigned char const* image = static_cast<unsigned char const*>(t.image);
    T const* g = static_cast<T const*>(t.g);
    T* encoder = static_cast<T*>(t.encoderInput);
    if (p.shortcut && p.encoderInput)
        kAlphaHead<T, true, true><<<grid, block, shared, stream>>>(x, image, g, alpha, pooled, encoder, t.pooledMatte, p,
            t.xStrides, t.gStrides, t.encoderInputStrides, imageLayout());
    else if (p.shortcut)
        kAlphaHead<T, true, false><<<grid, block, shared, stream>>>(x, image, g, alpha, pooled, encoder, t.pooledMatte, p,
            t.xStrides, t.gStrides, t.encoderInputStrides, imageLayout());
    else
        kAlphaHead<T, false, false><<<grid, block, shared, stream>>>(x, image, g, alpha, pooled, encoder, t.pooledMatte, p,
            t.xStrides, t.gStrides, t.encoderInputStrides, imageLayout());
}

int alphaEnqueue(AlphaParams const& p, AlphaTensors const& t, float* alpha, float* pooled, cudaStream_t stream)
{
    int tiles = (p.pool + 2) * (p.pool + 2);
    dim3 block(tiles < 1024 ? (tiles + 31) / 32 * 32 : 1024), grid(p.w / p.pool, p.h / p.pool);
    size_t shared = alphaSharedBytes(p);
    if (shared > kAlphaMaxShared) return static_cast<int>(cudaErrorInvalidValue);
    if (p.shortcut && (t.image == nullptr || t.g == nullptr)) return static_cast<int>(cudaErrorInvalidValue);
    if (p.encoderInput && (!p.shortcut || t.encoderInput == nullptr)) return static_cast<int>(cudaErrorInvalidValue);
    if (p.pooledMatte && t.pooledMatte == nullptr) return static_cast<int>(cudaErrorInvalidValue);
    if (p.xHalf)
        alphaLaunch<__half>(p, t, alpha, pooled, grid, block, shared, stream);
    else
        alphaLaunch<float>(p, t, alpha, pooled, grid, block, shared, stream);
    return static_cast<int>(cudaGetLastError());
}
} // namespace mae
