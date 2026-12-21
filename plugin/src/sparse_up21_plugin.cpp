#include "plugin_common.h"
#include "sparse_up21_kernels.h"

#include <cstring>
#include <new>
#include <vector>

namespace mae
{
namespace
{
using namespace nvinfer1;

char const* const kPluginName = "MaeSparseUp21Alpha";
char const* const kPluginVersion = "1";
char const* const kPluginNamespace = "";

struct IntField
{
    char const* name;
    int SparseUp21Params::* member;
};

constexpr IntField kIntFields[] = {
    {"h", &SparseUp21Params::h},
    {"w", &SparseUp21Params::w},
    {"halo", &SparseUp21Params::halo},
};

class SparseUp21Plugin final : public IPluginV3, public IPluginV3OneCore, public IPluginV3OneBuild, public IPluginV3OneRuntime
{
public:
    explicit SparseUp21Plugin(SparseUp21Params const& params) : mParams(params)
    {
        for (IntField const& f : kIntFields) mFields.emplace_back(f.name, &(mParams.*f.member), PluginFieldType::kINT32, 1);
        for (FrameField const& f : kFrameFields) mFields.emplace_back(f.name, &(mParams.frame.*f.member), PluginFieldType::kINT32, 1);
        mFields.emplace_back("image_scale", mParams.imageScale, PluginFieldType::kFLOAT32, 3);
        mFields.emplace_back("image_bias", mParams.imageBias, PluginFieldType::kFLOAT32, 3);
        mCollection.nbFields = static_cast<int32_t>(mFields.size());
        mCollection.fields = mFields.data();
    }

    IPluginCapability* getCapabilityInterface(PluginCapabilityType type) noexcept override
    {
        if (type == PluginCapabilityType::kBUILD) return static_cast<IPluginV3OneBuild*>(this);
        if (type == PluginCapabilityType::kRUNTIME) return static_cast<IPluginV3OneRuntime*>(this);
        return static_cast<IPluginV3OneCore*>(this);
    }

    IPluginV3* clone() noexcept override { return new (std::nothrow) SparseUp21Plugin(mParams); }

    AsciiChar const* getPluginName() const noexcept override { return kPluginName; }
    AsciiChar const* getPluginVersion() const noexcept override { return kPluginVersion; }
    AsciiChar const* getPluginNamespace() const noexcept override { return kPluginNamespace; }

    // Inputs: 0=image, 1=g2_in, 2=short_g, 3=last_mask16, 4=weights
    // Outputs: 0=mask (FP32), 1=g1 (FP32), 2=frame_alpha (FP16), 3=mask16 (FP16), 4=g2 (FP16)
    int32_t getNbOutputs() const noexcept override { return 5; }

    int32_t configurePlugin(DynamicPluginTensorDesc const*, int32_t, DynamicPluginTensorDesc const*, int32_t) noexcept override
    {
        return 0;
    }

    int32_t getOutputDataTypes(DataType* outputTypes, int32_t nbOutputs, DataType const*, int32_t nbInputs) const noexcept override
    {
        if (nbInputs != 5 || nbOutputs != 5) return 1;
        outputTypes[0] = DataType::kFLOAT; // mask
        outputTypes[1] = DataType::kFLOAT; // g1
        outputTypes[2] = DataType::kHALF;  // frame_alpha
        outputTypes[3] = DataType::kHALF;  // mask16
        outputTypes[4] = DataType::kHALF;  // g2
        return 0;
    }

    int32_t getOutputShapes(DimsExprs const*, int32_t nbInputs, DimsExprs const*, int32_t, DimsExprs* outputs,
        int32_t nbOutputs, IExprBuilder& exprBuilder) noexcept override
    {
        if (nbInputs != 5 || nbOutputs != 5) return 1;
        int const h2 = mParams.h >> 1, w2 = mParams.w >> 1;
        int const h16 = mParams.h >> 4, w16 = mParams.w >> 4;
        int const shapes[5][4] = {
            {1, 1, mParams.h, mParams.w},
            {1, 17, h16, w16},
            {1, 16, h2, w2},
            {1, 1, h16, w16},
            {1, 32, h16, w16},
        };
        for (int o = 0; o < 5; ++o)
        {
            outputs[o].nbDims = 4;
            for (int i = 0; i < 4; ++i) outputs[o].d[i] = exprBuilder.constant(shapes[o][i]);
        }
        return 0;
    }

    bool supportsFormatCombination(int32_t pos, DynamicPluginTensorDesc const* inOut, int32_t nbInputs, int32_t nbOutputs) noexcept override
    {
        if (nbInputs != 5 || nbOutputs != 5 || pos < 0 || pos >= 10) return false;
        PluginTensorDesc const& d = inOut[pos].desc;
        if (pos == 0) return bytesFormat(d);
        if (pos == 1 || pos == 2) return featureFormat(d, 1); // g2_in, short_g: LINEAR or HWC8 (zero reformat!)
        if (pos == 3 || pos == 4) return d.type == DataType::kHALF && d.format == TensorFormat::kLINEAR; // last_mask16, weights
        if (pos == 5 || pos == 6) return d.type == DataType::kFLOAT && d.format == TensorFormat::kLINEAR; // mask, g1
        if (pos == 7) return convFormat(d, 1); // frame_alpha HWC8
        if (pos == 8) return d.type == DataType::kHALF && d.format == TensorFormat::kLINEAR; // mask16
        return convFormat(d, 1); // g2 HWC8 (matches PACKED_EXCHANGE)
    }

    size_t getWorkspaceSize(DynamicPluginTensorDesc const*, int32_t, DynamicPluginTensorDesc const*, int32_t) const noexcept override
    {
        return 0;
    }

    int32_t onShapeChange(PluginTensorDesc const* in, int32_t nbInputs, PluginTensorDesc const* out, int32_t nbOutputs) noexcept override
    {
        if (nbInputs != 5 || nbOutputs != 5) return 1;
        if (volume(in[0]) != frameWords(mParams.frame)) return 1;
        if (volume(in[4]) != kSparseUp21WeightCount) return 1;
        return 0;
    }

    int32_t enqueue(PluginTensorDesc const* inputDesc, PluginTensorDesc const* outputDesc, void const* const* inputs,
        void* const* outputs, void*, cudaStream_t stream) noexcept override
    {
        int const h2 = mParams.h >> 1, w2 = mParams.w >> 1;
        int const h16 = mParams.h >> 4, w16 = mParams.w >> 4;
        SparseUp21Tensors t{};
        t.image = inputs[0];
        t.g2In = inputs[1];
        t.shortG = inputs[2];
        t.lastMask16 = inputs[3];
        t.weights = inputs[4];
        t.sG2In = stridesOf(inputDesc[1], 32, h2, w2);
        t.sShortG = stridesOf(inputDesc[2], 16, h2, w2);
        t.sFrameAlpha = stridesOf(outputDesc[2], 16, h2, w2);
        t.sG2Out = stridesOf(outputDesc[4], 32, h16, w16);
        return launched(kPluginName, sparseUp21Enqueue(
            mParams, t,
            static_cast<float*>(outputs[0]),
            static_cast<float*>(outputs[1]),
            outputs[2], outputs[3], outputs[4], stream));
    }

    IPluginV3* attachToContext(IPluginResourceContext*) noexcept override { return clone(); }
    PluginFieldCollection const* getFieldsToSerialize() noexcept override { return &mCollection; }

private:
    SparseUp21Params mParams;
    std::vector<PluginField> mFields;
    PluginFieldCollection mCollection{};
};

class SparseUp21Creator final : public IPluginCreatorV3One
{
public:
    SparseUp21Creator()
    {
        for (IntField const& f : kIntFields) mFields.emplace_back(f.name, nullptr, PluginFieldType::kINT32, 1);
        for (FrameField const& f : kFrameFields) mFields.emplace_back(f.name, nullptr, PluginFieldType::kINT32, 1);
        mFields.emplace_back("image_scale", nullptr, PluginFieldType::kFLOAT32, 3);
        mFields.emplace_back("image_bias", nullptr, PluginFieldType::kFLOAT32, 3);
        mCollection.nbFields = static_cast<int32_t>(mFields.size());
        mCollection.fields = mFields.data();
    }

    IPluginV3* createPlugin(AsciiChar const*, PluginFieldCollection const* fc, TensorRTPhase) noexcept override
    {
        if (!fc) return nullptr;
        SparseUp21Params params{};
        params.halo = 2;
        size_t foundFrame = 0;
        for (int32_t i = 0; i < fc->nbFields; ++i)
        {
            PluginField const& field = fc->fields[i];
            if (!field.name) continue;
            if (std::strcmp(field.name, "image_scale") == 0)
            {
                for (int c = 0; c < 3; ++c) readFloat(field, params.imageScale[c], c);
            }
            else if (std::strcmp(field.name, "image_bias") == 0)
            {
                for (int c = 0; c < 3; ++c) readFloat(field, params.imageBias[c], c);
            }
            else if (!readFrameField(field, params.frame, foundFrame))
            {
                for (IntField const& f : kIntFields)
                    if (std::strcmp(field.name, f.name) == 0) readInt(field, params.*f.member);
            }
        }
        if (params.h <= 0 || params.w <= 0 || foundFrame != kNbFrameFields) return nullptr;
        return new (std::nothrow) SparseUp21Plugin(params);
    }

    PluginFieldCollection const* getFieldNames() noexcept override { return &mCollection; }
    AsciiChar const* getPluginName() const noexcept override { return kPluginName; }
    AsciiChar const* getPluginVersion() const noexcept override { return kPluginVersion; }
    AsciiChar const* getPluginNamespace() const noexcept override { return kPluginNamespace; }

private:
    std::vector<PluginField> mFields;
    PluginFieldCollection mCollection{};
};
} // namespace

IPluginCreatorInterface* sparseUp21Creator()
{
    static SparseUp21Creator creator;
    return &creator;
}
} // namespace mae
