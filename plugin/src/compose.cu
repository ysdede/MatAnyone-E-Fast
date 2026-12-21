#include "compose.h"

#include <cuda_runtime.h>

namespace
{
__device__ __forceinline__ uint8_t toByte(float v) { return static_cast<uint8_t>(fminf(fmaxf(v, 0.0f), 255.0f)); }
__device__ __forceinline__ uint8_t clampByte(int v) { return static_cast<uint8_t>(min(max(v, 0), 255)); }

struct ComposeParams
{
    int h, w, interleaved;
    float bg[3], m[9], off[3], phaScale, phaOffset;
};

// One thread per 2x2 block of pixels, which is one chroma sample.
__global__ void kCompose(uint8_t const* image, float const* alpha, size_t alphaStride, uint8_t* pha, uint8_t* phaChroma,
    uint8_t* fgr, uint8_t* chroma, ComposeParams p)
{
    int bx = blockIdx.x * blockDim.x + threadIdx.x, by = blockIdx.y * blockDim.y + threadIdx.y;
    int wc = p.w / 2, hc = p.h / 2;
    if (bx >= wc || by >= hc) return;
    size_t plane = static_cast<size_t>(p.h) * p.w;
    float cb = 0.0f, cr = 0.0f;
    for (int dy = 0; dy < 2; ++dy)
        for (int dx = 0; dx < 2; ++dx)
        {
            int x = 2 * bx + dx, y = 2 * by + dy;
            size_t i = static_cast<size_t>(y) * p.w + x;
            float a = fminf(fmaxf(alpha[static_cast<size_t>(y) * alphaStride + x], 0.0f), 1.0f);
            float r = image[i] * a + p.bg[0] * (1.0f - a);
            float g = image[plane + i] * a + p.bg[1] * (1.0f - a);
            float b = image[2 * plane + i] * a + p.bg[2] * (1.0f - a);
            fgr[i] = toByte(p.m[0] * r + p.m[1] * g + p.m[2] * b + p.off[0] + 0.5f);
            cb += p.m[3] * r + p.m[4] * g + p.m[5] * b + p.off[1];
            cr += p.m[6] * r + p.m[7] * g + p.m[8] * b + p.off[2];
            pha[i] = toByte(a * p.phaScale + p.phaOffset + 0.5f);
        }
    uint8_t u = toByte(cb * 0.25f + 0.5f), v = toByte(cr * 0.25f + 0.5f);
    // The two chroma samples of this block: next to each other, or in a U plane and a V plane.
    size_t at = p.interleaved ? static_cast<size_t>(by) * p.w + 2 * bx : static_cast<size_t>(by) * wc + bx;
    size_t second = p.interleaved ? 1 : plane / 4;
    chroma[at] = u;
    chroma[at + second] = v;
    if (phaChroma != nullptr)
    {
        phaChroma[at] = 128;
        phaChroma[at + second] = 128;
    }
}

struct YuvParams
{
    int h, w;
    size_t yStride, uvStride, uvStep;
    int yCoeff, yOffset, vr, ug, vg, ub;
};

// One thread per 2x2 block of pixels. Whole numbers throughout, and every term rounded down on its
// own before they are added: that is FFmpeg's arithmetic, which this has to reproduce to the bit
// (see compose.h). `>>` on a negative int rounds down here, as the formula needs.
__global__ void kYuvToRgb(uint8_t const* luma, uint8_t const* u, uint8_t const* v, uint8_t* rgb, YuvParams p)
{
    int bx = blockIdx.x * blockDim.x + threadIdx.x, by = blockIdx.y * blockDim.y + threadIdx.y;
    if (bx >= p.w / 2 || by >= p.h / 2) return;
    size_t plane = static_cast<size_t>(p.h) * p.w;
    size_t at = static_cast<size_t>(by) * p.uvStride + static_cast<size_t>(bx) * p.uvStep;
    int cb = (static_cast<int>(u[at]) << 3) - 1024, cr = (static_cast<int>(v[at]) << 3) - 1024;
    int rc = (cr * p.vr) >> 16, gc = ((cb * p.ug) >> 16) + ((cr * p.vg) >> 16), bc = (cb * p.ub) >> 16;
    for (int dy = 0; dy < 2; ++dy)
        for (int dx = 0; dx < 2; ++dx)
        {
            int x = 2 * bx + dx, y = 2 * by + dy;
            int yy = (((static_cast<int>(luma[static_cast<size_t>(y) * p.yStride + x]) << 3) - p.yOffset) * p.yCoeff) >> 16;
            size_t i = static_cast<size_t>(y) * p.w + x;
            rgb[i] = clampByte(yy + rc);
            rgb[plane + i] = clampByte(yy + gc);
            rgb[2 * plane + i] = clampByte(yy + bc);
        }
}

// One thread per pixel.
__global__ void kUnpack(uint8_t const* pixels, size_t stride, uint8_t* rgb, int h, int w, int first, int last)
{
    int x = blockIdx.x * blockDim.x + threadIdx.x, y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= w || y >= h) return;
    uint8_t const* pixel = pixels + static_cast<size_t>(y) * stride + 3 * static_cast<size_t>(x);
    size_t plane = static_cast<size_t>(h) * w, i = static_cast<size_t>(y) * w + x;
    rgb[i] = pixel[first];
    rgb[plane + i] = pixel[1];
    rgb[2 * plane + i] = pixel[last];
}

// Four interleaved pixels span three words. Gather channel bytes with PRMT
// and store one aligned word per plane. The scalar path also handles row padding.
template<bool BGR>
__global__ void kUnpack4(unsigned const* pixels, unsigned* rgb, size_t groups)
{
    size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= groups) return;
    unsigned a = pixels[3 * i], b = pixels[3 * i + 1], c = pixels[3 * i + 2];
    // Byte indices in a,b,c: 0369, 147A, 258B.
    unsigned first = __byte_perm(__byte_perm(a, b, 0x0630), c, 0x5210);
    unsigned green = __byte_perm(__byte_perm(a, b, 0x0741), c, 0x6210);
    unsigned last = __byte_perm(__byte_perm(a, b, 0x0052), c, 0x7410);
    rgb[i] = BGR ? last : first;
    rgb[groups + i] = green;
    rgb[2 * groups + i] = BGR ? first : last;
}

struct ShowParams
{
    int h, w, oh, ow, channels, first, last, composite;
    float bg[3];
};

// One thread per output pixel, which averages the frame over the area it covers. Along each
// axis that area is measured in whole units of 1/out-size of a frame pixel, so the weights (the
// covered share of each frame pixel) are exact, and exactly one where the sizes are equal.
__global__ void kShow(uint8_t const* image, float const* alpha, size_t alphaStride, uint8_t* out, ShowParams p)
{
    int ox = blockIdx.x * blockDim.x + threadIdx.x, oy = blockIdx.y * blockDim.y + threadIdx.y;
    if (ox >= p.ow || oy >= p.oh) return;
    long long x0 = static_cast<long long>(ox) * p.w, x1 = x0 + p.w, y0 = static_cast<long long>(oy) * p.h, y1 = y0 + p.h;
    int xa = static_cast<int>(x0 / p.ow), xb = static_cast<int>((x1 + p.ow - 1) / p.ow);
    int ya = static_cast<int>(y0 / p.oh), yb = static_cast<int>((y1 + p.oh - 1) / p.oh);
    size_t plane = static_cast<size_t>(p.h) * p.w;
    float sum[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    for (int y = ya; y < yb; ++y)
    {
        long long top = static_cast<long long>(y) * p.oh;
        float wy = static_cast<float>(min(top + p.oh, y1) - max(top, y0)) / static_cast<float>(p.h);
        for (int x = xa; x < xb; ++x)
        {
            long long left = static_cast<long long>(x) * p.ow;
            float weight = wy * (static_cast<float>(min(left + p.ow, x1) - max(left, x0)) / static_cast<float>(p.w));
            size_t i = static_cast<size_t>(y) * p.w + x;
            float a = alpha == nullptr ? 1.0f : fminf(fmaxf(alpha[static_cast<size_t>(y) * alphaStride + x], 0.0f), 1.0f);
            sum[3] += weight * a;
            if (p.channels == 1) continue;
            float r = image[i], g = image[plane + i], b = image[2 * plane + i];
            if (p.composite)
            {
                r = r * a + p.bg[0] * (1.0f - a);
                g = g * a + p.bg[1] * (1.0f - a);
                b = b * a + p.bg[2] * (1.0f - a);
            }
            sum[0] += weight * r;
            sum[1] += weight * g;
            sum[2] += weight * b;
        }
    }
    uint8_t* pixel = out + (static_cast<size_t>(oy) * p.ow + ox) * p.channels;
    if (p.channels == 1)
    {
        pixel[0] = toByte(sum[3] * 255.0f + 0.5f);
        return;
    }
    pixel[p.first] = toByte(sum[0] + 0.5f);
    pixel[1] = toByte(sum[1] + 0.5f);
    pixel[p.last] = toByte(sum[2] + 0.5f);
    if (p.channels == 4) pixel[3] = toByte(sum[3] * 255.0f + 0.5f);
}

bool evenSize(int height, int width) { return height >= 2 && width >= 2 && !(height & 1) && !(width & 1); }

dim3 blocksFor(int height, int width, dim3 block)
{
    return dim3((width / 2 + block.x - 1) / block.x, (height / 2 + block.y - 1) / block.y);
}

// One thread, for as long as `*turn` has not moved past `mine` and at most `rounds` rounds. The
// load is `volatile` so that it reads memory every time: another kernel's write to it is what
// ends this one, and a value kept in a register or a cache would never show it.
__global__ void kKeepBusy(uint32_t volatile const* turn, uint32_t mine, long long rounds, uint32_t* sink)
{
    uint32_t x = 2463534242u;
    for (long long i = 0; i < rounds && static_cast<int32_t>(*turn - mine) <= 0; ++i)
    {
#pragma unroll 1
        for (int k = 0; k < 64; ++k)
        {
            x ^= x << 13;
            x ^= x >> 17;
            x ^= x << 5;
        }
    }
    *sink = x;
}

__global__ void kKeepBusyTurn(uint32_t* turn, uint32_t value) { *turn = value; }
} // namespace

extern "C" int maeComposeVersion() { return 5; }

extern "C" int maeKeepBusy(MaeKeepBusyArgs const* args, void* stream)
{
    if (args == nullptr || args->turn == nullptr || args->sink == nullptr || args->rounds < 0)
        return static_cast<int>(cudaErrorInvalidValue);
    kKeepBusy<<<1, 1, 0, static_cast<cudaStream_t>(stream)>>>(args->turn, args->mine, args->rounds, args->sink);
    return static_cast<int>(cudaGetLastError());
}

extern "C" int maeKeepBusyTurn(uint32_t* turn, uint32_t value, void* stream)
{
    if (turn == nullptr) return static_cast<int>(cudaErrorInvalidValue);
    kKeepBusyTurn<<<1, 1, 0, static_cast<cudaStream_t>(stream)>>>(turn, value);
    return static_cast<int>(cudaGetLastError());
}

extern "C" int maeUnpack(MaeUnpackArgs const* args, void* stream)
{
    if (args == nullptr || args->height < 1 || args->width < 1) return static_cast<int>(cudaErrorInvalidValue);
    if (args->host != nullptr)
    {
        size_t bytes = static_cast<size_t>(args->stride) * (args->height - 1) + 3 * static_cast<size_t>(args->width);
        cudaError_t error = cudaMemcpyAsync(const_cast<uint8_t*>(args->pixels), args->host, bytes,
            cudaMemcpyHostToDevice, static_cast<cudaStream_t>(stream));
        if (error != cudaSuccess) return static_cast<int>(error);
    }
    size_t count = static_cast<size_t>(args->height) * args->width;
    if (args->stride == 3 * static_cast<size_t>(args->width) && count % 4 == 0
        && (reinterpret_cast<uintptr_t>(args->pixels) | reinterpret_cast<uintptr_t>(args->rgb)) % 4 == 0)
    {
        auto src = reinterpret_cast<unsigned const*>(args->pixels);
        auto dst = reinterpret_cast<unsigned*>(args->rgb);
        unsigned blocks = static_cast<unsigned>((count / 4 + 255) / 256);
        if (args->bgr)
            kUnpack4<true><<<blocks, 256, 0, static_cast<cudaStream_t>(stream)>>>(src, dst, count / 4);
        else
            kUnpack4<false><<<blocks, 256, 0, static_cast<cudaStream_t>(stream)>>>(src, dst, count / 4);
        return static_cast<int>(cudaGetLastError());
    }
    dim3 block(32, 8);
    dim3 grid((args->width + block.x - 1) / block.x, (args->height + block.y - 1) / block.y);
    kUnpack<<<grid, block, 0, static_cast<cudaStream_t>(stream)>>>(args->pixels, static_cast<size_t>(args->stride),
        args->rgb, args->height, args->width, args->bgr ? 2 : 0, args->bgr ? 0 : 2);
    return static_cast<int>(cudaGetLastError());
}

extern "C" int maeShow(MaeShowArgs const* args, void* stream)
{
    if (args == nullptr || args->height < 1 || args->width < 1 || args->outHeight < 1 || args->outWidth < 1
        || (args->channels != 1 && args->channels != 3 && args->channels != 4)
        || (args->channels == 1 && args->alpha == nullptr))
        return static_cast<int>(cudaErrorInvalidValue);
    ShowParams p{};
    p.h = args->height;
    p.w = args->width;
    p.oh = args->outHeight;
    p.ow = args->outWidth;
    p.channels = args->channels;
    p.first = args->bgr ? 2 : 0;
    p.last = args->bgr ? 0 : 2;
    p.composite = args->composite && args->alpha != nullptr;
    for (int i = 0; i < 3; ++i) p.bg[i] = args->background[i];
    dim3 block(16, 16);
    dim3 grid((p.ow + block.x - 1) / block.x, (p.oh + block.y - 1) / block.y);
    kShow<<<grid, block, 0, static_cast<cudaStream_t>(stream)>>>(args->image, args->alpha,
        static_cast<size_t>(args->alphaStride), args->out, p);
    return static_cast<int>(cudaGetLastError());
}

extern "C" int maeCompose(MaeComposeArgs const* args, void* stream)
{
    if (args == nullptr || !evenSize(args->height, args->width)) return static_cast<int>(cudaErrorInvalidValue);
    ComposeParams p{};
    p.h = args->height;
    p.w = args->width;
    p.interleaved = args->interleaved;
    p.phaScale = args->phaScale;
    p.phaOffset = args->phaOffset;
    for (int i = 0; i < 3; ++i) p.bg[i] = args->background[i];
    for (int i = 0; i < 9; ++i) p.m[i] = args->matrix[i];
    for (int i = 0; i < 3; ++i) p.off[i] = args->offset[i];
    dim3 block(16, 16);
    kCompose<<<blocksFor(p.h, p.w, block), block, 0, static_cast<cudaStream_t>(stream)>>>(args->image, args->alpha,
        static_cast<size_t>(args->alphaStride), args->pha, args->phaChroma, args->fgr, args->fgrChroma, p);
    return static_cast<int>(cudaGetLastError());
}

extern "C" int maeYuvToRgb(MaeYuvArgs const* args, void* stream)
{
    if (args == nullptr || !evenSize(args->height, args->width)) return static_cast<int>(cudaErrorInvalidValue);
    YuvParams p{};
    p.h = args->height;
    p.w = args->width;
    p.yStride = static_cast<size_t>(args->yStride);
    p.uvStride = static_cast<size_t>(args->uvStride);
    p.uvStep = static_cast<size_t>(args->uvStep);
    p.yCoeff = args->yCoeff;
    p.yOffset = args->yOffset;
    p.vr = args->vrCoeff;
    p.ug = args->ugCoeff;
    p.vg = args->vgCoeff;
    p.ub = args->ubCoeff;
    dim3 block(16, 16);
    kYuvToRgb<<<blocksFor(p.h, p.w, block), block, 0, static_cast<cudaStream_t>(stream)>>>(args->y, args->u, args->v,
        args->rgb, p);
    return static_cast<int>(cudaGetLastError());
}
