// The feature-map kernels of the TensorRT layers as plain functions, so that they can be checked
// and timed on their own, on tensors in any layout, without building an engine
// (matanyone_e_trt/plugin_test.py).
#include "alpha_head_kernels.h"
#include "channel_gate_kernels.h"
#include "coarse_affinity_kernels.h"
#include "compose.h"
#include "frame_entry_kernels.h"
#include "gates_kernels.h"
#include "token_map_kernels.h"
#include "skip_up_kernels.h"
#include "guided_upsample_kernels.h"
#include "sparse_refine_kernels.h"
#include "uncertainty_kernels.h"

extern "C"
{
//! Version of this interface (the parameter structs are part of it).
MAE_EXPORT int maeKernelApiVersion() { return 11; }

//! `mae::refineTuning`: launch shape of MaeSparseRefine's matching kernel, for tests (0 = the device's).
MAE_EXPORT void maeRefineTuning(int matchWarps, int sms, int terms) { mae::refineTuning(matchWarps, sms, terms); }

//! Bytes of scratch memory `maeCoarseAffinity` needs (0 for unsupported parameters).
MAE_EXPORT size_t maeCoarseAffinityWorkspace(mae::CoarseParams const* p)
{
    return mae::coarseUnsupported(*p) != nullptr ? 0 : mae::coarseWorkspaceSize(*p);
}

//! `mae::coarseEnqueue`; returns 0, a CUDA error code, or -1 for unsupported parameters.
MAE_EXPORT int maeCoarseAffinity(mae::CoarseParams const* p, mae::CoarseTensors const* t, void* workspace, void* stream)
{
    if (mae::coarseUnsupported(*p) != nullptr) return -1;
    return mae::coarseEnqueue(*p, *t, workspace, static_cast<cudaStream_t>(stream));
}

//! `mae::coarseTuning`: how MaeCoarseAffinity's kernels are launched, for tests (0 = the device's).
MAE_EXPORT void maeCoarseTuning(int sms, int tiles, int tilesFirst, int step, int stages)
{
    mae::coarseTuning(sms, tiles, tilesFirst, step, stages);
}

//! `mae::tokenMapEnqueue`; returns 0, a CUDA error code, or -1 for unsupported parameters.
MAE_EXPORT int maeTokenMap(mae::TokenMapParams const* p, void const* tokens, void* map, mae::Strides const* mapStrides,
    void* stream)
{
    if (mae::tokenMapUnsupported(*p) != nullptr) return -1;
    return mae::tokenMapEnqueue(*p, tokens, map, *mapStrides, static_cast<cudaStream_t>(stream));
}

//! `mae::gatesEnqueue`; returns 0, a CUDA error code, or -1 for unsupported parameters.
MAE_EXPORT int maeGates(mae::GatesParams const* p, void const* values, mae::Strides const* valuesStrides,
    float const* state, float* out, void* outHalf, mae::Strides const* outHalfStrides, void* stream)
{
    if (mae::gatesUnsupported(*p) != nullptr) return -1;
    return mae::gatesEnqueue(*p, values, *valuesStrides, state, out, outHalf, *outHalfStrides,
        static_cast<cudaStream_t>(stream));
}

//! Bytes of scratch memory `maeChannelGate` needs (0 for unsupported parameters).
MAE_EXPORT size_t maeChannelGateWorkspace(mae::ChannelGateParams const* p)
{
    return mae::channelGateUnsupported(*p) != nullptr ? 0 : mae::channelGateWorkspace(*p);
}

//! Number of FP16 values `maeUncertainty` takes as its weights.
MAE_EXPORT size_t maeUncertaintyWeights(mae::UncertaintyParams const* p) { return mae::uncertaintyWeightCount(*p); }

//! Bytes of scratch memory `maeUncertainty` needs (0 for unsupported parameters).
MAE_EXPORT size_t maeUncertaintyWorkspace(mae::UncertaintyParams const* p)
{
    return mae::uncertaintyUnsupported(*p) != nullptr ? 0 : mae::uncertaintyWorkspaceSize(*p);
}

//! `mae::uncertaintyEnqueue`; returns 0, a CUDA error code, or -1 for unsupported parameters.
MAE_EXPORT int maeUncertainty(mae::UncertaintyParams const* p, mae::UncertaintyTensors const* t, void* workspace, void* stream)
{
    if (mae::uncertaintyUnsupported(*p) != nullptr) return -1;
    return mae::uncertaintyEnqueue(*p, *t, workspace, static_cast<cudaStream_t>(stream));
}

//! `mae::uncertaintyTuning`: which of MaeUncertainty's kernels run and how, for tests (0 = all, as it chooses).
MAE_EXPORT void maeUncertaintyTuning(int stages) { mae::uncertaintyTuning(stages); }

//! `mae::channelGateEnqueue`; returns 0, a CUDA error code, or -1 for unsupported parameters.
MAE_EXPORT int maeChannelGate(mae::ChannelGateParams const* p, void const* x, mae::Strides const* xStrides,
    void const* r, mae::Strides const* rStrides, void* out, mae::Strides const* outStrides, void* outRelu,
    mae::Strides const* outReluStrides, float* logits, void* workspace, void* stream)
{
    if (mae::channelGateUnsupported(*p) != nullptr) return -1;
    return mae::channelGateEnqueue(*p, x, *xStrides, r, *rStrides, out, *outStrides, outRelu,
        outReluStrides ? *outReluStrides : mae::Strides{0, 0}, logits, workspace, static_cast<cudaStream_t>(stream));
}

//! `mae::frameEntryEnqueue`; returns 0, a CUDA error code, or -1 for unsupported parameters.
MAE_EXPORT int maeFrameEntry(mae::FrameEntryParams const* p, void const* image, void* out,
    mae::Strides const* outStrides, void* stream)
{
    if (mae::frameEntryUnsupported(*p) != nullptr) return -1;
    return mae::frameEntryEnqueue(*p, image, out, *outStrides, static_cast<cudaStream_t>(stream));
}

//! `mae::skipUpEnqueue`; returns 0, a CUDA error code, or -1 for unsupported parameters.
MAE_EXPORT int maeSkipUp(mae::SkipUpParams const* p, void const* skip, mae::Strides const* skipStrides,
    void const* g, mae::Strides const* gStrides, void* out, mae::Strides const* outStrides, void* pooled,
    mae::Strides const* pooledStrides, void* stream)
{
    if (mae::skipUpUnsupported(*p) != nullptr) return -1;
    return mae::skipUpEnqueue(*p, skip, skipStrides ? *skipStrides : mae::Strides{0, 0}, g, *gStrides, out, *outStrides,
        pooled, pooledStrides ? *pooledStrides : mae::Strides{0, 0}, static_cast<cudaStream_t>(stream));
}

//! `mae::alphaEnqueue`; returns 0, a CUDA error code, or -1 for unsupported parameters.
MAE_EXPORT int maeAlphaHead(mae::AlphaParams const* p, mae::AlphaTensors const* t, float* alpha, float* pooled,
    void* stream)
{
    if (mae::alphaUnsupported(*p) != nullptr) return -1;
    return mae::alphaEnqueue(*p, *t, alpha, pooled, static_cast<cudaStream_t>(stream));
}

MAE_EXPORT void maeSetImageLayout(int mode) { mae::setImageLayout(mode); }
MAE_EXPORT int maeGetImageLayout() { return mae::imageLayout(); }

MAE_EXPORT int maeUnpackRgba(uint8_t const* rgba, int height, int width, int bgra, uint8_t* planarRgb, void* stream)
{
    return mae::unpackRgbaEnqueue(rgba, height, width, bgra, planarRgb, static_cast<cudaStream_t>(stream));
}

MAE_EXPORT int maeGuidedUpsample4K(float const* alphaLo, int hLo, int wLo, int loStride,
    uint8_t const* rgbaHi, int hHi, int wHi, float eps, float* alphaHi, void* stream)
{
    return mae::guidedUpsample4KEnqueue(alphaLo, hLo, wLo, loStride, rgbaHi, hHi, wHi, eps, alphaHi, static_cast<cudaStream_t>(stream));
}
}
