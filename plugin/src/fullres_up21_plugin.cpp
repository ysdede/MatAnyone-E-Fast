// TensorRT IPluginV3 wrappers for MaeSkipUpConv1 and MaeConvAlphaHead.
#include "fullres_up21_kernels.h"
#include "plugin_common.h"

#include <cstring>
#include <new>
#include <vector>

namespace mae
{
using namespace nvinfer1;

namespace
{
// ==================== 1. MaeSkipUpConv1 ====================
char const* const kSUC1Name = "MaeSkipUpConv1";
char const* const kPluginVersion = "1";
char const* const kPluginNamespace = "";

struct SUC1IntField { char const* name; int SkipUpParams::* member; };
SUC1IntField const kSUC1Ints[] = {
    {"c", &SkipUpParams::c}, {"h", &SkipUpParams::h}, {"w", &SkipUpParams::w},
    {"half", &SkipUpParams::half}, {"pool", &SkipUpParams::pool}
};

class SkipUpConv1Plugin final : public IPluginV3, public IPluginV3OneCore, public IPluginV3OneBuild, public IPluginV3OneRuntime
{
public:
    explicit SkipUpConv1Plugin(SkipUpParams const& p) : mParams(p)
    {
        for (auto const& f : kSUC1Ints) mFields.emplace_back(f.name, &(mParams.*f.member), PluginFieldType::kINT32, 1);
        for (auto const& f : kFrameFields) mFields.emplace_back(f.name, &(mParams.frame.*f.member), PluginFieldType::kINT32, 1);
        mFields.emplace_back("weight", mParams.weight, PluginFieldType::kFLOAT32, mParams.c * 3);
        mFields.emplace_back("bias", mParams.bias, PluginFieldType::kFLOAT32, mParams.c);
        mCollection.nbFields = static_cast<int32_t>(mFields.size());
        mCollection.fields = mFields.data();
    }

    IPluginCapability* getCapabilityInterface(PluginCapabilityType t) noexcept override
    {
        if (t == PluginCapabilityType::kBUILD) return static_cast<IPluginV3OneBuild*>(this);
        if (t == PluginCapabilityType::kRUNTIME) return static_cast<IPluginV3OneRuntime*>(this);
        return static_cast<IPluginV3OneCore*>(this);
    }
    IPluginV3* clone() noexcept override { return new (std::nothrow) SkipUpConv1Plugin(mParams); }
    AsciiChar const* getPluginName() const noexcept override { return kSUC1Name; }
    AsciiChar const* getPluginVersion() const noexcept override { return kPluginVersion; }
    AsciiChar const* getPluginNamespace() const noexcept override { return kPluginNamespace; }

    int32_t getNbOutputs() const noexcept override { return 2; }
    int32_t configurePlugin(DynamicPluginTensorDesc const*, int32_t, DynamicPluginTensorDesc const*, int32_t) noexcept override { return 0; }

    int32_t getOutputDataTypes(DataType* out, int32_t nbOut, DataType const*, int32_t nbIn) const noexcept override
    {
        if (nbOut != 2 || nbIn != 4) return 1;
        out[0] = DataType::kHALF;
        out[1] = DataType::kHALF;
        return 0;
    }

    int32_t getOutputShapes(DimsExprs const*, int32_t nbIn, DimsExprs const*, int32_t, DimsExprs* out, int32_t nbOut, IExprBuilder& eb) noexcept override
    {
        if (nbOut != 2 || nbIn != 4) return 1;
        int const d0[4] = {1, 16, mParams.h, mParams.w};
        int const d1[4] = {1, 32, mParams.h / 16, mParams.w / 16};
        out[0].nbDims = 4; out[1].nbDims = 4;
        for (int i = 0; i < 4; ++i) { out[0].d[i] = eb.constant(d0[i]); out[1].d[i] = eb.constant(d1[i]); }
        return 0;
    }

    bool supportsFormatCombination(int32_t pos, DynamicPluginTensorDesc const* inOut, int32_t nbIn, int32_t nbOut) noexcept override
    {
        if (nbIn != 4 || nbOut != 2 || pos < 0 || pos >= 6) return false;
        PluginTensorDesc const& d = inOut[pos].desc;
        // in: 0=image(bytes), 1=p2(HWC8 FP16), 2=conv1_w(LINEAR FP16), 3=conv1_b(LINEAR FP32)
        // out: 4=conv1_out(HWC8 FP16), 5=g2(HWC8 FP16)
        if (pos == 0) return bytesFormat(d, mParams.half);
        if (pos == 2) return d.type == DataType::kHALF && d.format == TensorFormat::kLINEAR;
        if (pos == 3) return d.type == DataType::kFLOAT && d.format == TensorFormat::kLINEAR;
        return convFormat(d, 1);
    }

    size_t getWorkspaceSize(DynamicPluginTensorDesc const*, int32_t, DynamicPluginTensorDesc const*, int32_t) const noexcept override { return 0; }

    int32_t onShapeChange(PluginTensorDesc const* in, int32_t nbIn, PluginTensorDesc const* out, int32_t nbOut) noexcept override
    {
        if (nbIn != 4 || nbOut != 2) return 1;
        int64_t const px = static_cast<int64_t>(mParams.h) * mParams.w;
        bool ok = volume(in[0]) == frameWords(mParams.frame) && volume(in[1]) == 32 * (px / 4)
            && volume(in[2]) == 9 * 16 * 32 && volume(in[3]) == 16
            && volume(out[0]) == 16 * px && volume(out[1]) == 32 * (px / 256);
        return ok ? 0 : 1;
    }

    int32_t enqueue(PluginTensorDesc const*, PluginTensorDesc const*, void const* const* inputs, void* const* outputs,
        void*, cudaStream_t stream) noexcept override
    {
        return launched(kSUC1Name, skipUpConv1Enqueue(mParams, inputs[0], inputs[1], inputs[2],
            static_cast<float const*>(inputs[3]), outputs[0], outputs[1], stream));
    }

    IPluginV3* attachToContext(IPluginResourceContext*) noexcept override { return clone(); }
    PluginFieldCollection const* getFieldsToSerialize() noexcept override { return &mCollection; }

private:
    SkipUpParams mParams;
    std::vector<PluginField> mFields;
    PluginFieldCollection mCollection{};
};

class SkipUpConv1Creator final : public IPluginCreatorV3One
{
public:
    SkipUpConv1Creator()
    {
        for (auto const& f : kSUC1Ints) mFields.emplace_back(f.name, nullptr, PluginFieldType::kINT32, 1);
        for (auto const& f : kFrameFields) mFields.emplace_back(f.name, nullptr, PluginFieldType::kINT32, 1);
        mFields.emplace_back("weight", nullptr, PluginFieldType::kFLOAT32, 0);
        mFields.emplace_back("bias", nullptr, PluginFieldType::kFLOAT32, 0);
        mCollection.nbFields = static_cast<int32_t>(mFields.size());
        mCollection.fields = mFields.data();
    }

    IPluginV3* createPlugin(AsciiChar const*, PluginFieldCollection const* fc, TensorRTPhase) noexcept override
    {
        if (!fc) return nullptr;
        SkipUpParams p{};
        p.conv = 1;
        for (int32_t i = 0; i < fc->nbFields; ++i)
        {
            PluginField const& field = fc->fields[i];
            if (!field.name) continue;
            for (auto const& f : kSUC1Ints) if (std::strcmp(field.name, f.name) == 0) readInt(field, p.*f.member);
            for (auto const& f : kFrameFields) if (std::strcmp(field.name, f.name) == 0) readInt(field, p.frame.*f.member);
            if (std::strcmp(field.name, "weight") == 0 && field.data && field.length == 96)
                std::memcpy(p.weight, field.data, 96 * sizeof(float));
            if (std::strcmp(field.name, "bias") == 0 && field.data && field.length == 32)
                std::memcpy(p.bias, field.data, 32 * sizeof(float));
        }
        if (p.c != 32 || !p.half || p.pool != 8) return nullptr;
        return new (std::nothrow) SkipUpConv1Plugin(p);
    }

    PluginFieldCollection const* getFieldNames() noexcept override { return &mCollection; }
    AsciiChar const* getPluginName() const noexcept override { return kSUC1Name; }
    AsciiChar const* getPluginVersion() const noexcept override { return kPluginVersion; }
    AsciiChar const* getPluginNamespace() const noexcept override { return kPluginNamespace; }

private:
    std::vector<PluginField> mFields;
    PluginFieldCollection mCollection{};
};

// ==================== 2. MaeConvAlphaHead ====================
char const* const kCAHName = "MaeConvAlphaHead";

struct CAHIntField { char const* name; int AlphaParams::* member; };
CAHIntField const kCAHInts[] = {
    {"c", &AlphaParams::c}, {"h", &AlphaParams::h}, {"w", &AlphaParams::w}, {"pool", &AlphaParams::pool},
    {"x_half", &AlphaParams::xHalf}, {"shortcut", &AlphaParams::shortcut},
    {"encoder_input", &AlphaParams::encoderInput}, {"pooled_matte", &AlphaParams::pooledMatte}
};

class ConvAlphaHeadPlugin final : public IPluginV3, public IPluginV3OneCore, public IPluginV3OneBuild, public IPluginV3OneRuntime
{
public:
    explicit ConvAlphaHeadPlugin(AlphaParams const& p) : mParams(p)
    {
        for (auto const& f : kCAHInts) mFields.emplace_back(f.name, &(mParams.*f.member), PluginFieldType::kINT32, 1);
        for (auto const& f : kFrameFields) mFields.emplace_back(f.name, &(mParams.frame.*f.member), PluginFieldType::kINT32, 1);
        mFields.emplace_back("bias", &mParams.bias, PluginFieldType::kFLOAT32, 1);
        mFields.emplace_back("weight", mParams.weight, PluginFieldType::kFLOAT32, 16 * 9);
        mFields.emplace_back("short_weight", mParams.shortWeight, PluginFieldType::kFLOAT32, 16 * 3);
        mFields.emplace_back("short_bias", mParams.shortBias, PluginFieldType::kFLOAT32, 16);
        mFields.emplace_back("image_scale", mParams.imageScale, PluginFieldType::kFLOAT32, 3);
        mFields.emplace_back("image_bias", mParams.imageBias, PluginFieldType::kFLOAT32, 3);
        mCollection.nbFields = static_cast<int32_t>(mFields.size());
        mCollection.fields = mFields.data();
    }

    IPluginCapability* getCapabilityInterface(PluginCapabilityType t) noexcept override
    {
        if (t == PluginCapabilityType::kBUILD) return static_cast<IPluginV3OneBuild*>(this);
        if (t == PluginCapabilityType::kRUNTIME) return static_cast<IPluginV3OneRuntime*>(this);
        return static_cast<IPluginV3OneCore*>(this);
    }
    IPluginV3* clone() noexcept override { return new (std::nothrow) ConvAlphaHeadPlugin(mParams); }
    AsciiChar const* getPluginName() const noexcept override { return kCAHName; }
    AsciiChar const* getPluginVersion() const noexcept override { return kPluginVersion; }
    AsciiChar const* getPluginNamespace() const noexcept override { return kPluginNamespace; }

    int32_t getNbOutputs() const noexcept override { return 4; }
    int32_t configurePlugin(DynamicPluginTensorDesc const*, int32_t, DynamicPluginTensorDesc const*, int32_t) noexcept override { return 0; }

    int32_t getOutputDataTypes(DataType* out, int32_t nbOut, DataType const*, int32_t nbIn) const noexcept override
    {
        if (nbOut != 4 || nbIn != 5) return 1;
        out[0] = DataType::kFLOAT; // mask
        out[1] = DataType::kFLOAT; // g1 (pooled)
        out[2] = DataType::kHALF;  // frame_alpha
        out[3] = mParams.pooledMatte == 2 ? DataType::kHALF : DataType::kFLOAT; // mask16
        return 0;
    }

    int32_t getOutputShapes(DimsExprs const*, int32_t nbIn, DimsExprs const*, int32_t, DimsExprs* out, int32_t nbOut, IExprBuilder& eb) noexcept override
    {
        if (nbOut != 4 || nbIn != 5) return 1;
        int const hp = mParams.h / 16, wp = mParams.w / 16;
        int const dims[4][4] = {
            {1, 1, mParams.h, mParams.w},
            {1, 17, hp, wp},
            {1, 16, mParams.h / 2, mParams.w / 2},
            {1, 1, hp, wp},
        };
        for (int o = 0; o < 4; ++o)
        {
            out[o].nbDims = 4;
            for (int i = 0; i < 4; ++i) out[o].d[i] = eb.constant(dims[o][i]);
        }
        return 0;
    }

    bool supportsFormatCombination(int32_t pos, DynamicPluginTensorDesc const* inOut, int32_t nbIn, int32_t nbOut) noexcept override
    {
        if (nbIn != 5 || nbOut != 4 || pos < 0 || pos >= 9) return false;
        PluginTensorDesc const& d = inOut[pos].desc;
        // inputs : 0=conv1_out(HWC8 FP16), 1=image(bytes), 2=short_g(HWC8 FP16), 3=conv2_w(LINEAR FP16), 4=conv2_b(LINEAR FP32)
        // outputs: 5=mask(LINEAR FP32), 6=g1(LINEAR FP32), 7=frame_alpha(HWC8 FP16), 8=mask16(LINEAR FP16/FP32)
        if (pos == 0 || pos == 2 || pos == 7) return convFormat(d, 1);
        if (pos == 1) return bytesFormat(d, mParams.xHalf);
        if (pos == 3) return d.type == DataType::kHALF && d.format == TensorFormat::kLINEAR;
        if (pos == 4 || pos == 5 || pos == 6) return d.type == DataType::kFLOAT && d.format == TensorFormat::kLINEAR;
        return d.format == TensorFormat::kLINEAR && d.type == (mParams.pooledMatte == 2 ? DataType::kHALF : DataType::kFLOAT);
    }

    size_t getWorkspaceSize(DynamicPluginTensorDesc const*, int32_t, DynamicPluginTensorDesc const*, int32_t) const noexcept override { return 0; }

    int32_t onShapeChange(PluginTensorDesc const* in, int32_t nbIn, PluginTensorDesc const* out, int32_t nbOut) noexcept override
    {
        if (nbIn != 5 || nbOut != 4) return 1;
        int64_t const px = static_cast<int64_t>(mParams.h) * mParams.w;
        bool ok = volume(in[0]) == 16 * px && volume(in[1]) == frameWords(mParams.frame) && volume(in[2]) == 16 * (px / 4)
            && volume(in[3]) == 9 * 16 * 16 && volume(in[4]) == 16
            && volume(out[0]) == px && volume(out[1]) == 17 * (px / 256) && volume(out[2]) == 16 * (px / 4) && volume(out[3]) == (px / 256);
        return ok ? 0 : 1;
    }

    int32_t enqueue(PluginTensorDesc const*, PluginTensorDesc const*, void const* const* inputs, void* const* outputs,
        void*, cudaStream_t stream) noexcept override
    {
        return launched(kCAHName, convAlphaHeadEnqueue(
            mParams, inputs[0], inputs[1], inputs[2], inputs[3], static_cast<float const*>(inputs[4]),
            static_cast<float*>(outputs[0]), static_cast<float*>(outputs[1]), outputs[2], outputs[3], stream));
    }

    IPluginV3* attachToContext(IPluginResourceContext*) noexcept override { return clone(); }
    PluginFieldCollection const* getFieldsToSerialize() noexcept override { return &mCollection; }

private:
    AlphaParams mParams;
    std::vector<PluginField> mFields;
    PluginFieldCollection mCollection{};
};

class ConvAlphaHeadCreator final : public IPluginCreatorV3One
{
public:
    ConvAlphaHeadCreator()
    {
        for (auto const& f : kCAHInts) mFields.emplace_back(f.name, nullptr, PluginFieldType::kINT32, 1);
        for (auto const& f : kFrameFields) mFields.emplace_back(f.name, nullptr, PluginFieldType::kINT32, 1);
        mFields.emplace_back("bias", nullptr, PluginFieldType::kFLOAT32, 1);
        mFields.emplace_back("weight", nullptr, PluginFieldType::kFLOAT32, 0);
        mFields.emplace_back("short_weight", nullptr, PluginFieldType::kFLOAT32, 0);
        mFields.emplace_back("short_bias", nullptr, PluginFieldType::kFLOAT32, 0);
        mFields.emplace_back("image_scale", nullptr, PluginFieldType::kFLOAT32, 0);
        mFields.emplace_back("image_bias", nullptr, PluginFieldType::kFLOAT32, 0);
        mCollection.nbFields = static_cast<int32_t>(mFields.size());
        mCollection.fields = mFields.data();
    }

    IPluginV3* createPlugin(AsciiChar const*, PluginFieldCollection const* fc, TensorRTPhase) noexcept override
    {
        if (!fc) return nullptr;
        AlphaParams p{};
        for (int32_t i = 0; i < fc->nbFields; ++i)
        {
            PluginField const& field = fc->fields[i];
            if (!field.name) continue;
            for (auto const& f : kCAHInts) if (std::strcmp(field.name, f.name) == 0) readInt(field, p.*f.member);
            for (auto const& f : kFrameFields) if (std::strcmp(field.name, f.name) == 0) readInt(field, p.frame.*f.member);
            auto cpFloats = [&](char const* nm, float* dst, int len) {
                if (std::strcmp(field.name, nm) == 0 && field.data && field.length == len)
                    std::memcpy(dst, field.data, len * sizeof(float));
            };
            cpFloats("bias", &p.bias, 1);
            cpFloats("weight", p.weight, 144);
            cpFloats("short_weight", p.shortWeight, 48);
            cpFloats("short_bias", p.shortBias, 16);
            cpFloats("image_scale", p.imageScale, 3);
            cpFloats("image_bias", p.imageBias, 3);
        }
        if (p.c != 16 || p.pool != 16 || !p.xHalf || !p.shortcut) return nullptr;
        return new (std::nothrow) ConvAlphaHeadPlugin(p);
    }

    PluginFieldCollection const* getFieldNames() noexcept override { return &mCollection; }
    AsciiChar const* getPluginName() const noexcept override { return kCAHName; }
    AsciiChar const* getPluginVersion() const noexcept override { return kPluginVersion; }
    AsciiChar const* getPluginNamespace() const noexcept override { return kPluginNamespace; }

private:
    std::vector<PluginField> mFields;
    PluginFieldCollection mCollection{};
};
} // namespace

IPluginCreatorInterface* skipUpConv1Creator() { static SkipUpConv1Creator c; return &c; }
IPluginCreatorInterface* convAlphaHeadCreator() { static ConvAlphaHeadCreator c; return &c; }
} // namespace mae
