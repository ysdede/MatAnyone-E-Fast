// Shared by the plugins of this library.
#pragma once

#include "layout.h"

#include <NvInferRuntime.h>

#include <cstdint>
#include <cstring>

#ifndef MAE_EXPORT
#if defined(_WIN32)
#define MAE_EXPORT __declspec(dllexport)
#else
#define MAE_EXPORT __attribute__((visibility("default")))
#endif
#endif

namespace mae
{
//! One creator per plugin; `getCreators` in library.cpp hands them to TensorRT.
nvinfer1::IPluginCreatorInterface* sparseRefineCreator();
nvinfer1::IPluginCreatorInterface* alphaHeadCreator();
nvinfer1::IPluginCreatorInterface* skipUpCreator();
nvinfer1::IPluginCreatorInterface* stemUpCreator();
nvinfer1::IPluginCreatorInterface* skipUpConv1Creator();
nvinfer1::IPluginCreatorInterface* convAlphaHeadCreator();
nvinfer1::IPluginCreatorInterface* blendCreator();
nvinfer1::IPluginCreatorInterface* frameEntryCreator();
nvinfer1::IPluginCreatorInterface* gatesCreator();
nvinfer1::IPluginCreatorInterface* channelGateCreator();
nvinfer1::IPluginCreatorInterface* tokenMapCreator();
nvinfer1::IPluginCreatorInterface* coarseAffinityCreator();
nvinfer1::IPluginCreatorInterface* uncertaintyCreator();
nvinfer1::IPluginCreatorInterface* tokenLogitsCreator();
nvinfer1::IPluginCreatorInterface* memoryRowsCreator();
nvinfer1::IPluginCreatorInterface* summaryPoolCreator();

//! Reports an error through TensorRT's logger (library.cpp).
void logError(char const* message);

//! Passes on the result of queueing a kernel (0 or a CUDA error code), reporting a failure.
int32_t launched(char const* layer, int status);

inline nvinfer1::DataType floatType(int half) { return half ? nvinfer1::DataType::kHALF : nvinfer1::DataType::kFLOAT; }

//! Whether the kernels take a feature map as TensorRT offers it: channel-first, or for FP16 the
//! channel-last layout of its convolutions (channels padded to 8), so that no copy is needed on
//! either side. Channel-last FP32 is left out on purpose: single values lie too far apart in it
//! for the kernels (one measured 30 times slower than on channel-first data).
inline bool featureFormat(nvinfer1::PluginTensorDesc const& d, int half)
{
    using nvinfer1::TensorFormat;
    if (d.type != floatType(half)) return false;
    return d.format == TensorFormat::kLINEAR || (half && d.format == TensorFormat::kHWC8);
}

//! Whether TensorRT may hand a feature map between convolutions over in the layout `d`: as its
//! convolutions keep it, which is channels-last for FP16 and channel-first for FP32. A layer that
//! also accepted the other layout would leave the choice to TensorRT, which goes by timings it
//! takes while building, and those are close enough for a rearranging copy to end up in the
//! engine every now and then.
inline bool convFormat(nvinfer1::PluginTensorDesc const& d, int half)
{
    using nvinfer1::TensorFormat;
    if (d.type != floatType(half)) return false;
    return d.format == (half ? TensorFormat::kHWC8 : TensorFormat::kLINEAR);
}

//! How to address a [channels, height, width] feature map in the layout TensorRT chose.
inline Strides stridesOf(nvinfer1::PluginTensorDesc const& d, int channels, int height, int width)
{
    using nvinfer1::TensorFormat;
    if (d.format == TensorFormat::kHWC8) return {static_cast<size_t>((channels + 7) / 8 * 8), 1};
    return {1, static_cast<size_t>(height) * width};
}

inline int64_t volume(nvinfer1::PluginTensorDesc const& d)
{
    int64_t v = 1;
    for (int32_t i = 0; i < d.dims.nbDims; ++i) v *= d.dims.d[i];
    return v;
}

//! Whether a tensor is the frame's image as the graphs declare it: 16-bit half words carrying
//! raw uint8 bytes (see `FrameBytes` and `plugin.as_words`). Using kHALF instead of kINT32 avoids
//! TensorRT 10.16 Blackwell Myelin treating a 1D integer graph input as a shape tensor, and avoids
//! FP16 builder passes inserting Float<->Half casts over raw byte data.
inline bool bytesFormat(nvinfer1::PluginTensorDesc const& d, int /*half*/ = 1)
{
    return (d.type == nvinfer1::DataType::kHALF || d.type == nvinfer1::DataType::kFLOAT)
        && d.format == nvinfer1::TensorFormat::kLINEAR;
}

//! Number of 16-bit words that hold the image's bytes.
inline int64_t frameWords(FrameBytes const& f)
{
    return (3LL * f.imageH * f.imageW + 1) / 2;
}

//! The node attributes that place the image in the frame, which are also serialized fields.
struct FrameField
{
    char const* name;
    int FrameBytes::* member;
};
inline constexpr FrameField kFrameFields[] = {{"image_h", &FrameBytes::imageH}, {"image_w", &FrameBytes::imageW},
    {"top", &FrameBytes::top}, {"left", &FrameBytes::left}};
inline constexpr size_t kNbFrameFields = sizeof(kFrameFields) / sizeof(kFrameFields[0]);

//! Reads an integer node attribute, whatever integer type the parser stored it as.
inline bool readInt(nvinfer1::PluginField const& f, int& out)
{
    using nvinfer1::PluginFieldType;
    if (f.data == nullptr || f.length < 1) return false;
    switch (f.type)
    {
    case PluginFieldType::kINT32: out = *static_cast<int32_t const*>(f.data); return true;
    case PluginFieldType::kINT64: out = static_cast<int>(*static_cast<int64_t const*>(f.data)); return true;
    case PluginFieldType::kINT16: out = *static_cast<int16_t const*>(f.data); return true;
    case PluginFieldType::kINT8: out = *static_cast<int8_t const*>(f.data); return true;
    default: return false;
    }
}

//! Reads `field` into `frame` if it is one of the frame fields, counting it in `found`; returns
//! whether it was one.
inline bool readFrameField(nvinfer1::PluginField const& field, FrameBytes& frame, size_t& found)
{
    for (FrameField const& f : kFrameFields)
    {
        if (std::strcmp(field.name, f.name) != 0) continue;
        if (readInt(field, frame.*f.member)) ++found;
        return true;
    }
    return false;
}

//! Reads element `index` of a floating-point node attribute.
inline bool readFloat(nvinfer1::PluginField const& f, float& out, int32_t index = 0)
{
    using nvinfer1::PluginFieldType;
    if (f.data == nullptr || index < 0 || f.length <= index) return false;
    switch (f.type)
    {
    case PluginFieldType::kFLOAT32: out = static_cast<float const*>(f.data)[index]; return true;
    case PluginFieldType::kFLOAT64: out = static_cast<float>(static_cast<double const*>(f.data)[index]); return true;
    default: return false;
    }
}
} // namespace mae
