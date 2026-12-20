#include "memory_rows_kernels.h"

#include "kernel_common.h"
#include "compose.h"

namespace mae
{
namespace
{
struct Grid
{
    int h, w;   // the frame's grid
    int s, ws;  // cells per cell of the level along an axis, and the level's cells per row
    int cells;  // of the level
};

struct Window
{
    int y0, y1, x0, x1;
    float inv;
};

__device__ __forceinline__ Window windowOf(Grid const& g, unsigned cell)
{
    Window win;
    win.y0 = static_cast<int>(cell / g.ws) * g.s;
    win.x0 = static_cast<int>(cell % g.ws) * g.s;
    win.y1 = min(win.y0 + g.s, g.h);
    win.x1 = min(win.x0 + g.s, g.w);
    win.inv = 1.0f / static_cast<float>((win.y1 - win.y0) * (win.x1 - win.x0));
    return win;
}

// A thread takes eight channels of a cell: in the channels-last layout one 16-byte load per
// pixel of its window and, into a table of rows, one 16-byte store.
__global__ void kValueRows(__half const* value, __half* table, Grid g, int cv, int packed, int major)
{
    unsigned const i = blockIdx.x * blockDim.x + threadIdx.x;
    unsigned const groups = static_cast<unsigned>(cv) / 8, cell = i / groups;
    if (cell >= static_cast<unsigned>(g.cells)) return;
    int const first = static_cast<int>(i % groups) * 8;
    Window const win = windowOf(g, cell);
    size_t const plane = static_cast<size_t>(g.h) * g.w;
    Strides const in = packed ? Strides{paddedChannels(cv), 1} : Strides{1, plane};
    float sum[8];
#pragma unroll
    for (int k = 0; k < 8; ++k) sum[k] = 0.0f;
    for (int y = win.y0; y < win.y1; ++y)
        for (int x = win.x0; x < win.x1; ++x)
        {
            float v[8];
            load8(value, in, static_cast<size_t>(y) * g.w + x, first, cv, v);
#pragma unroll
            for (int k = 0; k < 8; ++k) sum[k] += v[k];
        }
#pragma unroll
    for (int k = 0; k < 8; ++k) sum[k] *= win.inv;
    Strides const out = major ? Strides{1, static_cast<size_t>(g.cells)} : Strides{static_cast<size_t>(cv), 1};
    store8(table, out, cell, first, cv, sum);
}

// The same for the key table, whose channels are the key's, then the shrinkage (the root's
// square plus one, averaged like the rest), then with `flag` a zero.
__global__ void kKeyRows(__half const* key, __half const* root, __half* table, Grid g, int ck, int flag, int major)
{
    int const channels = ck + 1 + flag;
    unsigned const i = blockIdx.x * blockDim.x + threadIdx.x;
    unsigned const groups = static_cast<unsigned>(channels + 7) / 8, cell = i / groups;
    if (cell >= static_cast<unsigned>(g.cells)) return;
    int const first = static_cast<int>(i % groups) * 8;
    Window const win = windowOf(g, cell);
    size_t const plane = static_cast<size_t>(g.h) * g.w;
    float sum[8];
#pragma unroll
    for (int k = 0; k < 8; ++k) sum[k] = 0.0f;
    for (int y = win.y0; y < win.y1; ++y)
        for (int x = win.x0; x < win.x1; ++x)
        {
            size_t const pixel = static_cast<size_t>(y) * g.w + x;
#pragma unroll
            for (int k = 0; k < 8; ++k)
            {
                int const c = first + k;
                if (c < ck)
                    sum[k] += ldT(key, static_cast<size_t>(c) * plane + pixel);
                else if (c == ck)
                {
                    float const r = ldT(root, pixel);
                    sum[k] += fmaf(r, r, 1.0f);
                }
            }
        }
#pragma unroll
    for (int k = 0; k < 8; ++k) sum[k] *= win.inv;
    Strides const out = major ? Strides{1, static_cast<size_t>(g.cells)} : Strides{static_cast<size_t>(channels), 1};
    store8(table, out, cell, first, channels, sum);
}

unsigned blocksFor(size_t threads) { return static_cast<unsigned>((threads + 255) / 256); }
} // namespace

char const* memoryRowsUnsupported(MemoryRowsParams const& p)
{
    if (p.h < 1 || p.w < 1 || p.ck < 1 || p.cv < 8) return "MaeMemoryRows: empty input";
    if (p.cv % 8 != 0) return "MaeMemoryRows: the value channels must be a multiple of 8";
    int const levels = memoryRowsLevels(p);
    if (levels < 1) return "MaeMemoryRows: no level";
    for (int i = levels; i < kMemoryRowsLevels; ++i)
        if (memoryRowsLevel(p, i).s != 0) return "MaeMemoryRows: levels must be given in order";
    for (int i = 0; i < levels; ++i)
        if (memoryRowsLevel(p, i).s > 64) return "MaeMemoryRows: a level's cells span at most 64 cells of the grid";
    return nullptr;
}

int memoryRowsEnqueue(MemoryRowsParams const& p, MemoryRowsTensors const& t, cudaStream_t stream)
{
    int const levels = memoryRowsLevels(p);
    for (int i = 0; i < levels; ++i)
    {
        MemoryRowsLevel const level = memoryRowsLevel(p, i);
        Grid g;
        g.h = p.h;
        g.w = p.w;
        g.s = level.s;
        g.ws = (p.w + level.s - 1) / level.s;
        g.cells = ((p.h + level.s - 1) / level.s) * g.ws;
        int const flag = level.flag ? 1 : 0, major = level.major ? 1 : 0;
        kKeyRows<<<blocksFor(static_cast<size_t>(g.cells) * ((p.ck + 1 + flag + 7) / 8)), 256, 0, stream>>>(
            static_cast<__half const*>(t.key), static_cast<__half const*>(t.root), static_cast<__half*>(t.keyTable[i]), g,
            p.ck, flag, major);
        kValueRows<<<blocksFor(static_cast<size_t>(g.cells) * (p.cv / 8)), 256, 0, stream>>>(
            static_cast<__half const*>(t.value), static_cast<__half*>(t.valueTable[i]), g, p.cv, p.valuePacked ? 1 : 0,
            major);
    }
    return static_cast<int>(cudaGetLastError());
}
} // namespace mae

namespace
{
// Match matanyone_e_trt.memory_bank_copy._Plane. Pitches count 16-bit elements.
struct BankCopyPlane
{
    uint16_t const* src;
    uint16_t* dst;
    uint32_t width, height, srcPitch, dstPitch;
};

constexpr unsigned kBankBatchPlanes = 8;
constexpr unsigned kBankThreads = 256;
struct BankCopyBatch
{
    BankCopyPlane planes[kBankBatchPlanes];
    uint32_t blockEnd[kBankBatchPlanes];
};

__global__ void kBankCopyFp16(const __grid_constant__ BankCopyBatch batch)
{
    uint32_t i = 0;
    while (blockIdx.x >= batch.blockEnd[i]) ++i;
    BankCopyPlane const& plane = batch.planes[i];
    uint32_t first = i ? batch.blockEnd[i - 1] : 0;
    uint32_t index = (blockIdx.x - first) * kBankThreads + threadIdx.x;
    if (index >= plane.width * plane.height) return;
    if (plane.width == plane.srcPitch && plane.width == plane.dstPitch)
    {
        plane.dst[index] = plane.src[index];
        return;
    }
    uint32_t y = index / plane.width, x = index - y * plane.width;
    plane.dst[static_cast<size_t>(y) * plane.dstPitch + x] =
        plane.src[static_cast<size_t>(y) * plane.srcPitch + x];
}
} // namespace

extern "C" MAE_EXPORT int maeBankCopyFp16V1(BankCopyPlane const* planes, uint32_t count, void* stream)
{
    if (!planes || !count || count > kBankBatchPlanes) return static_cast<int>(cudaErrorInvalidValue);
    BankCopyBatch batch{};
    uint32_t blocks = 0;
    for (uint32_t i = 0; i < count; ++i)
    {
        BankCopyPlane const& p = planes[i];
        uint64_t const elements = static_cast<uint64_t>(p.width) * p.height;
        if (!p.src || !p.dst || !elements || elements > 0xffffffffu
            || p.srcPitch < p.width || p.dstPitch < p.width)
            return static_cast<int>(cudaErrorInvalidValue);
        batch.planes[i] = p;
        blocks += static_cast<uint32_t>((elements + kBankThreads - 1) / kBankThreads);
        batch.blockEnd[i] = blocks;
    }
    kBankCopyFp16<<<blocks, kBankThreads, 0, static_cast<cudaStream_t>(stream)>>>(batch);
    return static_cast<int>(cudaGetLastError());
}
