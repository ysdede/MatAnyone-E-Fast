// TensorRT plugin "MaeStemUp": fused up_4_2 entry + shortcut in FP16 HWC8.
#include "stem_up_kernels.h"
#include "plugin_common.h"

#include <cstring>
#include <new>
#include <vector>

namespace mae
{
using namespace nvinfer1;

namespace
{
char const* const kPluginName = "MaeStemUp";
char const* const kPluginVersion = "1";
char const* const kPluginNamespace = "";

struct Params
{
    int h;
    int w;
    int half;
};

struct IntField
{
    char const* name;
    int Params::* member;
};

IntField const kIntFields[] = {{"h", &Params::h}, {"w", &Params::w}, {"half", &Params::half}};

class StemUpPlugin final : public IPluginV3,
                           public IPluginV3OneCore,
                           public IPluginV3OneBuild,
                           public IPluginV3OneRuntime
{
public:
    explicit StemUpPlugin(Params const& p) : mParams(p)
    {
        for (IntField const& f : kIntFields)
            mFields.emplace_back(f.name, &(mParams.*f.member), PluginFieldType::kINT32, 1);
        mCollection.nbFields = static_cast<int32_t>(mFields.size());
        mCollection.fields = mFields.data();
    }

    IPluginCapability* getCapabilityInterface(PluginCapabilityType type) noexcept override
    {
        if (type == PluginCapabilityType::kBUILD) return static_cast<IPluginV3OneBuild*>(this);
        if (type == PluginCapabilityType::kRUNTIME) return static_cast<IPluginV3OneRuntime*>(this);
        return static_cast<IPluginV3OneCore*>(this);
    }

    IPluginV3* clone() noexcept override { return new (std::nothrow) StemUpPlugin(mParams); }

    AsciiChar const* getPluginName() const noexcept override { return kPluginName; }
    AsciiChar const* getPluginVersion() const noexcept override { return kPluginVersion; }
    AsciiChar const* getPluginNamespace() const noexcept override { return kPluginNamespace; }

    int32_t getNbOutputs() const noexcept override { return 2; }

    int32_t configurePlugin(DynamicPluginTensorDesc const*, int32_t, DynamicPluginTensorDesc const*, int32_t) noexcept override
    {
        return 0;
    }

    int32_t getOutputDataTypes(DataType* outputTypes, int32_t nbOutputs, DataType const*, int32_t nbInputs) const noexcept override
    {
        if (nbOutputs != 2 || nbInputs != 5) return 1;
        outputTypes[0] = floatType(mParams.half);
        outputTypes[1] = floatType(mParams.half);
        return 0;
    }

    int32_t getOutputShapes(DimsExprs const*, int32_t nbInputs, DimsExprs const*, int32_t, DimsExprs* outputs,
        int32_t nbOutputs, IExprBuilder& exprBuilder) noexcept override
    {
        if (nbOutputs != 2 || nbInputs != 5) return 1;
        int const d0[4] = {1, 64, mParams.h, mParams.w};
        int const d1[4] = {1, 32, mParams.h, mParams.w};
        outputs[0].nbDims = 4;
        outputs[1].nbDims = 4;
        for (int i = 0; i < 4; ++i)
        {
            outputs[0].d[i] = exprBuilder.constant(d0[i]);
            outputs[1].d[i] = exprBuilder.constant(d1[i]);
        }
        return 0;
    }

    bool supportsFormatCombination(int32_t pos, DynamicPluginTensorDesc const* inOut, int32_t nbInputs, int32_t nbOutputs) noexcept override
    {
        if (nbInputs != 5 || nbOutputs != 2 || pos < 0 || pos >= 7) return false;
        PluginTensorDesc const& desc = inOut[pos].desc;
        // inputs: 0=stem, 1=g4, 2=short_g (all HWC8 FP16), 3=weight [96,64] FP16 LINEAR, 4=bias [96] FP32 LINEAR
        // outputs: 5=entered [1,64,h,w] HWC8 FP16, 6=short2 [1,32,h,w] HWC8 FP16
        if (pos == 3) return desc.type == DataType::kHALF && desc.format == TensorFormat::kLINEAR;
        if (pos == 4) return desc.type == DataType::kFLOAT && desc.format == TensorFormat::kLINEAR;
        return convFormat(desc, mParams.half);
    }

    size_t getWorkspaceSize(DynamicPluginTensorDesc const*, int32_t, DynamicPluginTensorDesc const*, int32_t) const noexcept override
    {
        return 0;
    }

    int32_t onShapeChange(PluginTensorDesc const* in, int32_t nbInputs, PluginTensorDesc const* out, int32_t nbOutputs) noexcept override
    {
        if (nbInputs != 5 || nbOutputs != 2) return 1;
        int64_t const p2 = static_cast<int64_t>(mParams.h) * mParams.w;
        int64_t const p4 = (mParams.h / 2) * static_cast<int64_t>(mParams.w / 2);
        bool ok = volume(in[0]) == 64 * p2 && volume(in[1]) == 64 * p4 && volume(in[2]) == 32 * p4
            && volume(in[3]) == 96 * 64 && volume(in[4]) == 96
            && volume(out[0]) == 64 * p2 && volume(out[1]) == 32 * p2;
        return ok ? 0 : 1;
    }

    int32_t enqueue(PluginTensorDesc const*, PluginTensorDesc const*, void const* const* inputs, void* const* outputs,
        void*, cudaStream_t stream) noexcept override
    {
        return launched(kPluginName,
            stemUpEnqueue(mParams.h, mParams.w, inputs[0], inputs[1], inputs[2], inputs[3],
                static_cast<float const*>(inputs[4]), outputs[0], outputs[1], stream));
    }

    IPluginV3* attachToContext(IPluginResourceContext*) noexcept override { return clone(); }

    PluginFieldCollection const* getFieldsToSerialize() noexcept override { return &mCollection; }

private:
    Params mParams;
    std::vector<PluginField> mFields;
    PluginFieldCollection mCollection{};
};

class StemUpCreator final : public IPluginCreatorV3One
{
public:
    StemUpCreator()
    {
        for (IntField const& f : kIntFields) mFields.emplace_back(f.name, nullptr, PluginFieldType::kINT32, 1);
        mCollection.nbFields = static_cast<int32_t>(mFields.size());
        mCollection.fields = mFields.data();
    }

    IPluginV3* createPlugin(AsciiChar const*, PluginFieldCollection const* fc, TensorRTPhase) noexcept override
    {
        if (fc == nullptr) return nullptr;
        Params p{};
        size_t found = 0;
        for (int32_t i = 0; i < fc->nbFields; ++i)
        {
            PluginField const& field = fc->fields[i];
            if (field.name == nullptr) continue;
            for (IntField const& f : kIntFields)
                if (std::strcmp(field.name, f.name) == 0 && readInt(field, p.*f.member)) ++found;
        }
        if (found != 3 || !p.half || p.h < 2 || p.w < 2 || p.h % 2 || p.w % 2) return nullptr;
        return new (std::nothrow) StemUpPlugin(p);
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

IPluginCreatorInterface* stemUpCreator()
{
    static StemUpCreator creator;
    return &creator;
}
} // namespace mae
