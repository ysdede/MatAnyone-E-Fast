// Loads and stores shared by the kernels that work on feature maps.
#pragma once

#include "layout.h"

#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <type_traits>

namespace mae
{
template <typename T>
__device__ __forceinline__ float ldT(T const* p, size_t i);
template <>
__device__ __forceinline__ float ldT<float>(float const* p, size_t i) { return p[i]; }
template <>
__device__ __forceinline__ float ldT<__half>(__half const* p, size_t i) { return __half2float(p[i]); }

template <typename T>
__device__ __forceinline__ void stT(T* p, size_t i, float v);
template <>
__device__ __forceinline__ void stT<float>(float* p, size_t i, float v) { p[i] = v; }
template <>
__device__ __forceinline__ void stT<__half>(__half* p, size_t i, float v) { p[i] = __float2half(v); }

// Four neighbouring values as one load or store. A map's rows follow each other in memory, so
// four pixels of a channel are four neighbouring values wherever the map has a multiple of four
// pixels (which keeps every group aligned).
template <typename T>
struct Quad;
template <>
struct Quad<float>
{
    static __device__ __forceinline__ float4 load(float const* p, size_t i) { return *reinterpret_cast<float4 const*>(p + i); }
    static __device__ __forceinline__ void store(float* p, size_t i, float4 v) { *reinterpret_cast<float4*>(p + i) = v; }
};
template <>
struct Quad<__half>
{
    static __device__ __forceinline__ float4 load(__half const* p, size_t i)
    {
        uint2 const w = *reinterpret_cast<uint2 const*>(p + i);
        float2 const a = __half22float2(*reinterpret_cast<__half2 const*>(&w.x));
        float2 const b = __half22float2(*reinterpret_cast<__half2 const*>(&w.y));
        return make_float4(a.x, a.y, b.x, b.y);
    }
    static __device__ __forceinline__ void store(__half* p, size_t i, float4 v)
    {
        uint2 w;
        *reinterpret_cast<__half2*>(&w.x) = __floats2half2_rn(v.x, v.y);
        *reinterpret_cast<__half2*>(&w.y) = __floats2half2_rn(v.z, v.w);
        *reinterpret_cast<uint2*>(p + i) = w;
    }
};

template <typename T>
__device__ __forceinline__ T toT(float v);
template <>
__device__ __forceinline__ float toT<float>(float v) { return v; }
template <>
__device__ __forceinline__ __half toT<__half>(float v) { return __float2half(v); }

// In TensorRT's channel-last FP16 layout the channels of a pixel lie next to each other, padded
// to a multiple of eight: eight of them travel as one 16-byte load or store instead of eight
// small ones. A thread can then ask for everything it needs before it uses the first value, and
// so waits for memory once.
__host__ __device__ __forceinline__ bool packedLayout(Strides s) { return s.channel == 1 && s.pixel % 8 == 0; }

// Channels of a map in that layout: padded to a multiple of eight.
__host__ __device__ __forceinline__ size_t paddedChannels(int c) { return static_cast<size_t>((c + 7) / 8 * 8); }

// The frame's selection arrives before its sigmoid where the encoder computes it together with
// the key (`selLogits` of the layers that read it).
__device__ __forceinline__ float selectionOf(float x, int logits) { return logits ? 1.0f / (1.0f + expf(-x)) : x; }

__device__ __forceinline__ float component(float4 const& v, int i) { return i == 0 ? v.x : i == 1 ? v.y : i == 2 ? v.z : v.w; }

__device__ __forceinline__ uint4 ld16(void const* p) { return *static_cast<uint4 const*>(p); }
__device__ __forceinline__ void st16(void* p, uint4 w) { *static_cast<uint4*>(p) = w; }

__device__ __forceinline__ float halfBits(unsigned int bits)
{
    return __half2float(__ushort_as_half(static_cast<unsigned short>(bits)));
}

__device__ __forceinline__ unsigned int bitsOf(float a, float b)
{
    return static_cast<unsigned int>(__half_as_ushort(__float2half(a)))
        | (static_cast<unsigned int>(__half_as_ushort(__float2half(b))) << 16);
}

__device__ __forceinline__ void unpack8(uint4 w, float* v)
{
    v[0] = halfBits(w.x);
    v[1] = halfBits(w.x >> 16);
    v[2] = halfBits(w.y);
    v[3] = halfBits(w.y >> 16);
    v[4] = halfBits(w.z);
    v[5] = halfBits(w.z >> 16);
    v[6] = halfBits(w.w);
    v[7] = halfBits(w.w >> 16);
}

__device__ __forceinline__ uint4 pack8(float const* v)
{
    uint4 w;
    w.x = bitsOf(v[0], v[1]);
    w.y = bitsOf(v[2], v[3]);
    w.z = bitsOf(v[4], v[5]);
    w.w = bitsOf(v[6], v[7]);
    return w;
}

// Four FP16 values as one 8-byte store.
__device__ __forceinline__ void st8(void* p, float const* v)
{
    *static_cast<unsigned long long*>(p) = static_cast<unsigned long long>(bitsOf(v[0], v[1]))
        | (static_cast<unsigned long long>(bitsOf(v[2], v[3])) << 32);
}

// Eight channels of a pixel, in whichever layout the map has: channel-last FP16 data as one
// 16-byte access, anything else value by value (along a row of threads the pixels are neighbours,
// so that in the channel-first layout their accesses to one channel lie side by side).
template <typename T>
__device__ __forceinline__ void load8(T const* map, Strides s, size_t pixel, int first, int channels, float* v)
{
    if (std::is_same<T, __half>::value && packedLayout(s))
    {
        unpack8(ld16(map + pixel * s.pixel + first), v);
        return;
    }
#pragma unroll
    for (int k = 0; k < 8; ++k)
        v[k] = first + k < channels ? ldT(map, pixel * s.pixel + static_cast<size_t>(first + k) * s.channel) : 0.0f;
}

template <typename T>
__device__ __forceinline__ void store8(T* map, Strides s, size_t pixel, int first, int channels, float const* v)
{
    if (std::is_same<T, __half>::value && packedLayout(s))
    {
        st16(map + pixel * s.pixel + first, pack8(v));
        return;
    }
#pragma unroll
    for (int k = 0; k < 8; ++k)
        if (first + k < channels) stT(map, pixel * s.pixel + static_cast<size_t>(first + k) * s.channel, v[k]);
}

// Pixel (y, x) of the frame, 0..255, from the image's bytes (see `FrameBytes`).
int imageLayout();
void setImageLayout(int mode);

__device__ __forceinline__ void ldFrame(unsigned char const* image, FrameBytes f, int y, int x, float* rgb, int fmt = 0)
{
    int iy = y - f.top, ix = x - f.left;
    if (iy >= 0 && iy < f.imageH && ix >= 0 && ix < f.imageW)
    {
        size_t at = static_cast<size_t>(iy) * f.imageW + ix;
        if (fmt == 0)
        {
            size_t plane = static_cast<size_t>(f.imageH) * f.imageW;
            rgb[0] = static_cast<float>(image[at]);
            rgb[1] = static_cast<float>(image[plane + at]);
            rgb[2] = static_cast<float>(image[2 * plane + at]);
        }
        else
        {
            uchar4 const px = reinterpret_cast<uchar4 const*>(image)[at];
            rgb[0] = static_cast<float>(fmt == 2 ? px.z : px.x);
            rgb[1] = static_cast<float>(px.y);
            rgb[2] = static_cast<float>(fmt == 2 ? px.x : px.z);
        }
    }
    else
        rgb[0] = rgb[1] = rgb[2] = 0.0f;
}
} // namespace mae
