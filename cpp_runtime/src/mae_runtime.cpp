#include "mae_runtime.h"
#include "mae_runtime_kernels.h"

#include <NvInferRuntime.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <deque>
#include <filesystem>
#include <fstream>
#include <map>
#include <memory>
#include <regex>
#include <sstream>
#include <string>
#include <unordered_map>
#include <vector>

#if defined(_WIN32)
#define NOMINMAX
#include <windows.h>
#else
#include <dlfcn.h>
#endif

namespace
{
thread_local std::string gLastError;

void setError(const std::string& msg) { gLastError = msg; }

int fail(const std::string& msg, int code = -1)
{
    setError(msg);
    return code;
}

class TrtLogger final : public nvinfer1::ILogger
{
public:
    void log(Severity severity, const char* msg) noexcept override
    {
        if (severity <= Severity::kERROR)
            std::fprintf(stderr, "[mae_runtime TRT] %s\n", msg);
    }
};

struct Geometry
{
    int height = 0;
    int width = 0;
    int maxMemFrames = 5;
    int memEvery = 5;
    int smpBudget = 4096;
    int smpMinShortSide = 720;
    int numQueries = 16;
    int embedDim = 256;
    int keyDim = 64;
    int valueDim = 256;
    int uncertDim = 64;
    float smpRho = 0.15f;
    bool smpEnabled = true;
    bool plugin = true;
    float pixelMean[3] = {0.485f, 0.456f, 0.406f};
    float pixelStd[3] = {0.229f, 0.224f, 0.225f};

    static int ceilDiv(int a, int b) { return (a + b - 1) / b; }

    int padLeft() const
    {
        int newW = ceilDiv(width, 16) * 16;
        return (newW - width) / 2;
    }
    int padTop() const
    {
        int newH = ceilDiv(height, 16) * 16;
        return (newH - height) / 2;
    }
    int H() const { return ceilDiv(height, 16) * 16; }
    int W() const { return ceilDiv(width, 16) * 16; }
    int h() const { return H() / 16; }
    int w() const { return W() / 16; }

    bool useSmp() const { return smpEnabled && std::min(h(), w()) * 16 >= smpMinShortSide; }
    bool usePlugin() const { return plugin && useSmp(); }

    std::vector<int> scales() const
    {
        if (!useSmp()) return {1};
        int s = 2;
        while (ceilDiv(h(), s) * ceilDiv(w(), s) > smpBudget) s *= 2;
        std::vector<int> out;
        for (int v = s; v >= 1; v >>= 1) out.push_back(v);
        return out;
    }

    int cells(int s) const { return ceilDiv(h(), s) * ceilDiv(w(), s); }
    bool channelMajor(int s) const { return useSmp() && s == scales()[0]; }
    int memRows(int s) const
    {
        int n = maxMemFrames * cells(s) + 1;
        return channelMajor(s) ? ceilDiv(n, 8) * 8 : n;
    }
    int memKeep(int numFrames) const
    {
        int n0 = cells(scales()[0]);
        if (numFrames <= 1 || smpRho >= 1.0f) return n0 * std::max(numFrames, 1);
        return std::max(1, static_cast<int>(std::lround(numFrames * n0 * static_cast<double>(smpRho))));
    }
};

bool parseJsonInt(const std::string& text, const char* key, int& out)
{
    std::regex re(std::string("\"") + key + "\"\\s*:\\s*(-?[0-9]+)");
    std::smatch m;
    if (!std::regex_search(text, m, re)) return false;
    out = std::stoi(m[1].str());
    return true;
}

bool parseJsonFloat(const std::string& text, const char* key, float& out)
{
    std::regex re(std::string("\"") + key + "\"\\s*:\\s*(-?[0-9]+(?:\\.[0-9]+)?(?:[eE][+-]?[0-9]+)?)");
    std::smatch m;
    if (!std::regex_search(text, m, re)) return false;
    out = std::stof(m[1].str());
    return true;
}

bool parseJsonBool(const std::string& text, const char* key, bool& out)
{
    std::regex re(std::string("\"") + key + "\"\\s*:\\s*(true|false)");
    std::smatch m;
    if (!std::regex_search(text, m, re)) return false;
    out = (m[1].str() == "true");
    return true;
}

bool parseJsonFloat3(const std::string& text, const char* key, float out[3])
{
    std::regex re(std::string("\"") + key + "\"\\s*:\\s*\\[\\s*([^,\\]]+),\\s*([^,\\]]+),\\s*([^,\\]]+)\\s*\\]");
    std::smatch m;
    if (!std::regex_search(text, m, re)) return false;
    for (int i = 0; i < 3; ++i) out[i] = std::stof(m[i + 1].str());
    return true;
}

bool loadGeometryFromModelJson(const std::filesystem::path& modelDir, Geometry& g)
{
    std::ifstream ifs(modelDir / "model.json");
    if (!ifs)
    {
        setError("Failed to open " + (modelDir / "model.json").string());
        return false;
    }
    std::stringstream ss;
    ss << ifs.rdbuf();
    std::string text = ss.str();

    if (!parseJsonInt(text, "height", g.height) || !parseJsonInt(text, "width", g.width))
    {
        setError("Missing height/width in model.json");
        return false;
    }
    parseJsonInt(text, "max_mem_frames", g.maxMemFrames);
    parseJsonInt(text, "mem_every", g.memEvery);
    parseJsonInt(text, "smp_budget", g.smpBudget);
    parseJsonInt(text, "smp_min_short_side", g.smpMinShortSide);
    parseJsonInt(text, "num_queries", g.numQueries);
    parseJsonInt(text, "embed_dim", g.embedDim);
    parseJsonInt(text, "key_dim", g.keyDim);
    parseJsonInt(text, "value_dim", g.valueDim);
    parseJsonInt(text, "uncert_dim", g.uncertDim);
    parseJsonFloat(text, "smp_rho", g.smpRho);
    parseJsonBool(text, "smp_enabled", g.smpEnabled);
    parseJsonBool(text, "plugin", g.plugin);
    parseJsonFloat3(text, "pixel_mean", g.pixelMean);
    parseJsonFloat3(text, "pixel_std", g.pixelStd);
    return true;
}

size_t dtypeSize(nvinfer1::DataType dt)
{
    switch (dt)
    {
    case nvinfer1::DataType::kFLOAT: return 4;
    case nvinfer1::DataType::kHALF: return 2;
    case nvinfer1::DataType::kINT32: return 4;
    case nvinfer1::DataType::kINT8: return 1;
    case nvinfer1::DataType::kUINT8: return 1;
    case nvinfer1::DataType::kBOOL: return 1;
    case nvinfer1::DataType::kINT64: return 8;
    default: return 4;
    }
}

struct DeviceBuffer
{
    void* ptr = nullptr;
    size_t bytes = 0;

    DeviceBuffer() = default;
    ~DeviceBuffer()
    {
        if (ptr) cudaFree(ptr);
    }
    DeviceBuffer(const DeviceBuffer&) = delete;
    DeviceBuffer& operator=(const DeviceBuffer&) = delete;
    DeviceBuffer(DeviceBuffer&& o) noexcept : ptr(o.ptr), bytes(o.bytes)
    {
        o.ptr = nullptr;
        o.bytes = 0;
    }
    DeviceBuffer& operator=(DeviceBuffer&& o) noexcept
    {
        if (this != &o)
        {
            if (ptr) cudaFree(ptr);
            ptr = o.ptr;
            bytes = o.bytes;
            o.ptr = nullptr;
            o.bytes = 0;
        }
        return *this;
    }

    bool alloc(size_t nbytes, bool zeroInit = true)
    {
        if (ptr) cudaFree(ptr);
        ptr = nullptr;
        bytes = 0;
        if (nbytes == 0) return true;
        if (cudaMalloc(&ptr, nbytes) != cudaSuccess) return false;
        bytes = nbytes;
        if (zeroInit) cudaMemset(ptr, 0, nbytes);
        return true;
    }
};

struct TensorInfo
{
    std::string name;
    nvinfer1::Dims dims{};
    nvinfer1::DataType dtype = nvinfer1::DataType::kFLOAT;
    nvinfer1::TensorFormat format = nvinfer1::TensorFormat::kLINEAR;
    bool isInput = false;
    size_t bytes = 0;
};

size_t tensorStorageBytes(const TensorInfo& t)
{
    if (t.format == nvinfer1::TensorFormat::kHWC8 && t.dims.nbDims == 4)
    {
        size_t n = static_cast<size_t>(t.dims.d[0]);
        size_t c = static_cast<size_t>((t.dims.d[1] + 7) / 8 * 8);
        size_t h = static_cast<size_t>(t.dims.d[2]);
        size_t w = static_cast<size_t>(t.dims.d[3]);
        return n * c * h * w * dtypeSize(t.dtype);
    }
    size_t vol = 1;
    for (int i = 0; i < t.dims.nbDims; ++i) vol *= static_cast<size_t>(t.dims.d[i]);
    return vol * dtypeSize(t.dtype);
}

struct GraphEntry
{
    cudaGraph_t graph = nullptr;
    cudaGraphExec_t exec = nullptr;
    ~GraphEntry()
    {
        if (exec) cudaGraphExecDestroy(exec);
        if (graph) cudaGraphDestroy(graph);
    }
    GraphEntry() = default;
    GraphEntry(const GraphEntry&) = delete;
    GraphEntry& operator=(const GraphEntry&) = delete;
    GraphEntry(GraphEntry&& o) noexcept : graph(o.graph), exec(o.exec)
    {
        o.graph = nullptr;
        o.exec = nullptr;
    }
};

class TrtEngine
{
public:
    std::string name;
    std::unique_ptr<nvinfer1::ICudaEngine> engine;
    std::unique_ptr<nvinfer1::IExecutionContext> context;
    std::vector<TensorInfo> inputs;
    std::vector<TensorInfo> outputs;
    std::unordered_map<std::string, TensorInfo> allTensors;
    std::unordered_map<std::string, DeviceBuffer> ownedOutputs;
    bool enableCudaGraph = true;

    bool load(nvinfer1::IRuntime* rt, const std::filesystem::path& path, bool useGraph)
    {
        name = path.stem().string();
        enableCudaGraph = useGraph;
        std::ifstream ifs(path, std::ios::binary | std::ios::ate);
        if (!ifs)
        {
            setError("Missing engine file: " + path.string());
            return false;
        }
        size_t sz = static_cast<size_t>(ifs.tellg());
        ifs.seekg(0);
        std::vector<char> blob(sz);
        ifs.read(blob.data(), static_cast<std::streamsize>(sz));

        engine.reset(rt->deserializeCudaEngine(blob.data(), sz));
        if (!engine)
        {
            setError("Failed to deserialize TensorRT engine: " + path.string());
            return false;
        }
        context.reset(engine->createExecutionContext());
        if (!context)
        {
            setError("Failed to create execution context: " + name);
            return false;
        }

        int nbIo = engine->getNbIOTensors();
        for (int i = 0; i < nbIo; ++i)
        {
            TensorInfo ti;
            ti.name = engine->getIOTensorName(i);
            ti.dims = engine->getTensorShape(ti.name.c_str());
            ti.dtype = engine->getTensorDataType(ti.name.c_str());
            ti.format = engine->getTensorFormat(ti.name.c_str());
            ti.isInput = (engine->getTensorIOMode(ti.name.c_str()) == nvinfer1::TensorIOMode::kINPUT);
            ti.bytes = tensorStorageBytes(ti);
            allTensors[ti.name] = ti;
            if (ti.isInput)
            {
                inputs.push_back(ti);
            }
            else
            {
                outputs.push_back(ti);
                if (!ownedOutputs[ti.name].alloc(ti.bytes))
                {
                    setError("cudaMalloc failed for output " + name + "." + ti.name);
                    return false;
                }
            }
        }
        return true;
    }

    void* outputPtr(const std::string& tname) const
    {
        auto it = ownedOutputs.find(tname);
        return it == ownedOutputs.end() ? nullptr : it->second.ptr;
    }

    bool execute(cudaStream_t stream,
        const std::unordered_map<std::string, void*>& inPtrs,
        const std::unordered_map<std::string, void*>& intoPtrs = {})
    {
        // Build deterministic pointer key for CUDA Graph cache
        std::vector<uintptr_t> key;
        key.reserve(inputs.size() + outputs.size());
        for (const auto& t : inputs)
        {
            auto it = inPtrs.find(t.name);
            if (it == inPtrs.end() || it->second == nullptr)
            {
                setError("Engine " + name + " missing input binding: " + t.name);
                return false;
            }
            key.push_back(reinterpret_cast<uintptr_t>(it->second));
        }
        for (const auto& t : outputs)
        {
            auto it = intoPtrs.find(t.name);
            void* p = (it != intoPtrs.end() && it->second != nullptr) ? it->second : ownedOutputs[t.name].ptr;
            key.push_back(reinterpret_cast<uintptr_t>(p));
        }

        if (enableCudaGraph)
        {
            auto git = mGraphs.find(key);
            if (git != mGraphs.end())
            {
                cudaError_t err = cudaGraphLaunch(git->second.exec, stream);
                if (err != cudaSuccess)
                {
                    setError("cudaGraphLaunch failed for " + name + ": " + cudaGetErrorString(err));
                    return false;
                }
                return true;
            }
        }

        // Bind tensor addresses
        size_t kIdx = 0;
        for (const auto& t : inputs)
            context->setTensorAddress(t.name.c_str(), reinterpret_cast<void*>(key[kIdx++]));
        for (const auto& t : outputs)
            context->setTensorAddress(t.name.c_str(), reinterpret_cast<void*>(key[kIdx++]));

        if (enableCudaGraph)
        {
            int count = ++mSeenCount[key];
            if (count == 3)
            {
                GraphEntry ge;
                cudaError_t err = cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal);
                if (err == cudaSuccess)
                {
                    bool ok = context->enqueueV3(stream);
                    err = cudaStreamEndCapture(stream, &ge.graph);
                    if (ok && err == cudaSuccess && ge.graph != nullptr)
                    {
                        err = cudaGraphInstantiate(&ge.exec, ge.graph, 0);
                        if (err == cudaSuccess)
                        {
                            err = cudaGraphLaunch(ge.exec, stream);
                            if (err == cudaSuccess)
                            {
                                mGraphs.emplace(std::move(key), std::move(ge));
                                return true;
                            }
                        }
                    }
                }
                // Capture failed -> fall back to eager enqueueV3 cleanly
                enableCudaGraph = false;
            }
        }

        if (!context->enqueueV3(stream))
        {
            setError("enqueueV3 failed for " + name);
            return false;
        }
        return true;
    }

private:
    std::map<std::vector<uintptr_t>, int> mSeenCount;
    std::map<std::vector<uintptr_t>, GraphEntry> mGraphs;
};

struct TrtDll
{
    using CreateRuntimeFn = void* (*)(void*, int32_t);
    using GetRegistryFn = nvinfer1::IPluginRegistry* (*)();

    void* handle = nullptr;
    CreateRuntimeFn createRuntime = nullptr;
    GetRegistryFn getRegistry = nullptr;

    bool load()
    {
#if defined(_WIN32)
        const char* names[] = {"nvinfer_10.dll", "nvinfer.dll"};
        for (const char* nm : names)
        {
            HMODULE m = GetModuleHandleA(nm);
            if (!m) m = LoadLibraryA(nm);
            if (m)
            {
                handle = m;
                createRuntime = reinterpret_cast<CreateRuntimeFn>(GetProcAddress(m, "createInferRuntime_INTERNAL"));
                getRegistry = reinterpret_cast<GetRegistryFn>(GetProcAddress(m, "getPluginRegistry"));
                if (createRuntime && getRegistry) return true;
            }
        }
#else
        const char* names[] = {"libnvinfer.so.10", "libnvinfer.so"};
        for (const char* nm : names)
        {
            void* m = dlopen(nm, RTLD_LAZY | RTLD_GLOBAL);
            if (m)
            {
                handle = m;
                createRuntime = reinterpret_cast<CreateRuntimeFn>(dlsym(m, "createInferRuntime_INTERNAL"));
                getRegistry = reinterpret_cast<GetRegistryFn>(dlsym(m, "getPluginRegistry"));
                if (createRuntime && getRegistry) return true;
            }
        }
#endif
        setError("Failed to load TensorRT runtime library (nvinfer_10.dll / libnvinfer.so.10). Add it to PATH.");
        return false;
    }

    nvinfer1::IRuntime* newRuntime(nvinfer1::ILogger& logger) const
    {
        return static_cast<nvinfer1::IRuntime*>(createRuntime(&logger, NV_TENSORRT_VERSION));
    }
};

struct PluginApi
{
    using SetLayoutFn = void (*)(int);
    using UnpackRgbaFn = int (*)(const uint8_t*, int, int, int, uint8_t*, void*);
    using Guided4KFn = int (*)(const float*, int, int, int, const uint8_t*, int, int, float, float*, void*);

    void* handle = nullptr;
    SetLayoutFn setImageLayout = nullptr;
    UnpackRgbaFn unpackRgba = nullptr;
    Guided4KFn guidedUpsample4K = nullptr;

    bool load(const std::filesystem::path& libPath)
    {
#if defined(_WIN32)
        HMODULE mod = LoadLibraryA(libPath.string().c_str());
        if (!mod) return false;
        handle = mod;
        setImageLayout = reinterpret_cast<SetLayoutFn>(GetProcAddress(mod, "maeSetImageLayout"));
        unpackRgba = reinterpret_cast<UnpackRgbaFn>(GetProcAddress(mod, "maeUnpackRgba"));
        guidedUpsample4K = reinterpret_cast<Guided4KFn>(GetProcAddress(mod, "maeGuidedUpsample4K"));
#else
        handle = dlopen(libPath.string().c_str(), RTLD_LAZY);
        if (!handle) return false;
        setImageLayout = reinterpret_cast<SetLayoutFn>(dlsym(handle, "maeSetImageLayout"));
        unpackRgba = reinterpret_cast<UnpackRgbaFn>(dlsym(handle, "maeUnpackRgba"));
        guidedUpsample4K = reinterpret_cast<Guided4KFn>(dlsym(handle, "maeGuidedUpsample4K"));
#endif
        return setImageLayout != nullptr && unpackRgba != nullptr;
    }

    ~PluginApi()
    {
#if defined(_WIN32)
        if (handle) FreeLibrary(static_cast<HMODULE>(handle));
#else
        if (handle) dlclose(handle);
#endif
    }
};

struct MemoryTableState
{
    std::string entryName;   // e.g. "key0_lv2"
    std::string memName;     // e.g. "mem_key0_lv2"
    int scale = 1;
    int memRows = 0;
    int cells = 0;
    int channels = 0;
    bool channelMajor = false;
    bool hasInvalidFlag = false;
    DeviceBuffer buf;
};
} // namespace

struct MaeSession
{
    int deviceId = 0;
    int objMemWindow = 200;
    int objMemUpdates = 0;
    int ti = 0;
    int lastMemTi = 0;
    bool started = false;

    Geometry geo;
    TrtLogger logger;
    TrtDll trtDll;
    PluginApi pluginApi;
    std::unique_ptr<nvinfer1::IRuntime> runtime;

    TrtEngine enc, read, dec, maskEnc, memorize, deepUpdate;

    // Persistent GPU state buffers
    DeviceBuffer imageBuf;          // [1, 3, height, width] uint8 planar (for layout==0 / start)
    DeviceBuffer paddedMaskBuf;     // [1, 1, H, W] FP32
    DeviceBuffer firstFrameAlpha;   // [1, 16, H/2, W/2] FP16 HWC8
    DeviceBuffer objMemBuf;         // [1, Q, C+1] FP32
    DeviceBuffer objValuesBuf;      // [1, Q, C] FP32
    DeviceBuffer lastUncertBuf;     // [1, uncert_dim, h, w] FP16
    DeviceBuffer sensoryBuf[2];     // ping-pong FP32
    DeviceBuffer sensoryHalfBuf[2]; // ping-pong FP16 HWC8
    DeviceBuffer mask16Buf[2];      // ping-pong FP16
    std::unordered_map<std::string, DeviceBuffer> noDecFeats;

    int sensoryIdx = 0;
    int mask16Idx = 0;

    // Memory bank
    std::vector<MemoryTableState> memTables;
    DeviceBuffer memKeepBuf; // [1] int32
    int memNumFrames = 0;
    std::deque<int> memFifo;

    // Side stream for parallel deep_update during memorize
    cudaStream_t sideStream = nullptr;
    cudaEvent_t sideBefore = nullptr;
    cudaEvent_t sideAfter = nullptr;

    ~MaeSession()
    {
        if (sideAfter) cudaEventDestroy(sideAfter);
        if (sideBefore) cudaEventDestroy(sideBefore);
        if (sideStream) cudaStreamDestroy(sideStream);
    }

    void clearMemoryBank(cudaStream_t stream)
    {
        memNumFrames = 0;
        memFifo.clear();
        for (auto& mt : memTables)
        {
            int rows = mt.channelMajor ? mt.channels : mt.memRows;
            int cols = mt.channelMajor ? mt.memRows : mt.channels;
            mae_rt::clearMemoryTable(mt.buf.ptr, rows, cols, mt.channelMajor ? 1 : 0, mt.hasInvalidFlag ? 1 : 0, stream);
        }
        int32_t zero = 0;
        cudaMemcpyAsync(memKeepBuf.ptr, &zero, sizeof(int32_t), cudaMemcpyHostToDevice, stream);
    }

    void addMemoryBank(cudaStream_t stream)
    {
        int T = geo.maxMemFrames;
        int slot = 0;
        if (memNumFrames == 0)
        {
            slot = 0;
        }
        else if (memNumFrames < T)
        {
            slot = memNumFrames;
            memFifo.push_back(slot);
        }
        else
        {
            slot = memFifo.front();
            memFifo.pop_front();
            memFifo.push_back(slot);
        }
        memNumFrames = std::min(memNumFrames + 1, T);
        for (auto& mt : memTables)
        {
            void* entryPtr = memorize.outputPtr(mt.entryName);
            mae_rt::insertMemoryEntry(mt.buf.ptr, entryPtr, mt.memRows, mt.cells, mt.channels, slot,
                mt.channelMajor ? 1 : 0, stream);
        }
        int32_t keep = geo.memKeep(memNumFrames);
        cudaMemcpyAsync(memKeepBuf.ptr, &keep, sizeof(int32_t), cudaMemcpyHostToDevice, stream);
    }

    // Helper: split encode's stacked uncert_block / key_block outputs by contiguous channel offset
    void* encodeFeature(const std::string& name) const
    {
        if (void* direct = enc.outputPtr(name)) return direct;
        size_t hw = static_cast<size_t>(geo.h()) * geo.w();
        size_t elem = 2; // FP16
        if (name == "uncert_cur") return enc.outputPtr("uncert_block");
        if (name == "uncert_next") return static_cast<uint8_t*>(enc.outputPtr("uncert_block")) + geo.uncertDim * hw * elem;
        if (name == "key") return enc.outputPtr("key_block");
        if (name == "selection_logits") return static_cast<uint8_t*>(enc.outputPtr("key_block")) + geo.keyDim * hw * elem;
        if (name == "shrink_root") return static_cast<uint8_t*>(enc.outputPtr("key_block")) + (2 * geo.keyDim) * hw * elem;
        return nullptr;
    }

    bool runEncodeMask(void* frameAlphaPtr, void* maskPtr, bool decoded, cudaStream_t stream)
    {
        std::unordered_map<std::string, void*> ins = {
            {"frame_alpha", frameAlphaPtr},
            {"mask", maskPtr},
            {"mask16", mask16Buf[mask16Idx].ptr},
            {"pix_mask", encodeFeature("pix_mask")},
            {"sensory", sensoryBuf[sensoryIdx].ptr},
            {"sensory_half", sensoryHalfBuf[sensoryIdx].ptr},
        };
        static const char* kDecFeats[5] = {"g16", "g8", "g4", "g2", "g1"};
        for (const char* f : kDecFeats)
            ins[f] = decoded ? dec.outputPtr(f) : noDecFeats[f].ptr;

        if (decoded)
        {
            int nextIdx = 1 - sensoryIdx;
            std::unordered_map<std::string, void*> into = {
                {"sensory_out", sensoryBuf[nextIdx].ptr},
                {"sensory_half_out", sensoryHalfBuf[nextIdx].ptr},
            };
            if (!maskEnc.execute(stream, ins, into)) return false;
            sensoryIdx = nextIdx;
        }
        else
        {
            if (!maskEnc.execute(stream, ins)) return false;
        }
        return true;
    }

    bool runMemorize(bool reset, cudaStream_t stream)
    {
        if (reset)
        {
            clearMemoryBank(stream);
            cudaMemsetAsync(objMemBuf.ptr, 0, objMemBuf.bytes, stream);
            objMemUpdates = 0;
        }
        else if (objMemWindow > 0 && objMemUpdates >= objMemWindow)
        {
            float scale = static_cast<float>(objMemWindow - 1) / static_cast<float>(objMemWindow);
            int count = static_cast<int>(objMemBuf.bytes / sizeof(float));
            mae_rt::scaleFp32Inplace(static_cast<float*>(objMemBuf.ptr), count, scale, stream);
        }

        // Launch deep_update concurrently on sideStream
        int nextSensory = 1 - sensoryIdx;
        cudaEventRecord(sideBefore, stream);
        cudaStreamWaitEvent(sideStream, sideBefore, 0);
        {
            std::unordered_map<std::string, void*> duIn = {
                {"sensory", sensoryBuf[sensoryIdx].ptr},
                {"sensory_half", sensoryHalfBuf[sensoryIdx].ptr},
                {"msk_value", maskEnc.outputPtr("msk_value")},
            };
            std::unordered_map<std::string, void*> duInto = {
                {"sensory_out", sensoryBuf[nextSensory].ptr},
                {"sensory_half_out", sensoryHalfBuf[nextSensory].ptr},
            };
            if (!deepUpdate.execute(sideStream, duIn, duInto)) return false;
        }
        cudaEventRecord(sideAfter, sideStream);

        // Run memorize on main stream
        std::unordered_map<std::string, void*> memIn = {
            {"msk_value", maskEnc.outputPtr("msk_value")},
            {"mask16", mask16Buf[mask16Idx].ptr},
            {"obj_mem", objMemBuf.ptr},
            {"key", encodeFeature("key")},
            {"shrink_root", encodeFeature("shrink_root")},
        };
        if (!memorize.execute(stream, memIn)) return false;
        cudaMemcpyAsync(objMemBuf.ptr, memorize.outputPtr("obj_mem_out"), objMemBuf.bytes, cudaMemcpyDeviceToDevice, stream);
        cudaMemcpyAsync(objValuesBuf.ptr, memorize.outputPtr("obj_values"), objValuesBuf.bytes, cudaMemcpyDeviceToDevice, stream);
        ++objMemUpdates;
        addMemoryBank(stream);

        cudaStreamWaitEvent(stream, sideAfter, 0);
        sensoryIdx = nextSensory;
        lastMemTi = ti;
        return true;
    }

    bool runDecode(void* imgPtr, void* visualPtr, cudaStream_t stream)
    {
        int nextM16 = 1 - mask16Idx;
        std::unordered_map<std::string, void*> dIn = {
            {"image", imgPtr},
            {"pix_decode", encodeFeature("pix_decode")},
            {"visual", visualPtr},
            {"last_mask16", mask16Buf[mask16Idx].ptr},
            {"obj_values", objValuesBuf.ptr},
            {"sensory_half", sensoryHalfBuf[sensoryIdx].ptr},
            {"f8", encodeFeature("f8")},
            {"f4", encodeFeature("f4")},
            {"stem", encodeFeature("stem")},
        };
        std::unordered_map<std::string, void*> dInto = {
            {"mask16", mask16Buf[nextM16].ptr},
        };
        if (!dec.execute(stream, dIn, dInto)) return false;
        mask16Idx = nextM16;
        return true;
    }
};

extern "C" {

MAE_API MaeConfig maeDefaultConfig(void)
{
    MaeConfig cfg{};
    cfg.device_id = 0;
    cfg.enable_cuda_graph = 1;
    cfg.obj_mem_window = 200;
    return cfg;
}

MAE_API const char* maeLastError(void) { return gLastError.c_str(); }

MAE_API MaeSession* maeCreateSession(const char* model_dir, const char* plugin_lib_path, const MaeConfig* cfg)
{
    if (!model_dir)
    {
        setError("model_dir is NULL");
        return nullptr;
    }
    MaeConfig c = cfg ? *cfg : maeDefaultConfig();
    if (cudaSetDevice(c.device_id) != cudaSuccess)
    {
        setError("cudaSetDevice failed");
        return nullptr;
    }

    auto s = std::make_unique<MaeSession>();
    s->deviceId = c.device_id;
    s->objMemWindow = c.obj_mem_window;

    std::filesystem::path mdir(model_dir);
    if (!loadGeometryFromModelJson(mdir, s->geo)) return nullptr;

    // Resolve plugin library path
    std::filesystem::path pPath;
    if (plugin_lib_path && plugin_lib_path[0] != '\0')
    {
        pPath = plugin_lib_path;
    }
    else
    {
#if defined(_WIN32)
        pPath = mdir.parent_path().parent_path() / "plugin/build/mae_trt_plugin.dll";
#else
        pPath = mdir.parent_path().parent_path() / "plugin/build/libmae_trt_plugin.so";
#endif
    }
    if (!s->trtDll.load()) return nullptr;
    if (!s->pluginApi.load(pPath))
    {
        setError("Failed to load plugin library: " + pPath.string());
        return nullptr;
    }
    auto* registry = s->trtDll.getRegistry();
    if (registry->getCreator("MaeFrameEntry", "1", "") == nullptr)
    {
        if (registry->loadLibrary(pPath.string().c_str()) == nullptr)
        {
            setError("TensorRT getPluginRegistry()->loadLibrary failed: " + pPath.string());
            return nullptr;
        }
    }

    s->runtime.reset(s->trtDll.newRuntime(s->logger));
    if (!s->runtime)
    {
        setError("createInferRuntime failed");
        return nullptr;
    }

    std::filesystem::path ed = mdir / "engines";
    bool useG = (c.enable_cuda_graph != 0);
    if (!s->enc.load(s->runtime.get(), ed / "encode.engine", useG)) return nullptr;
    if (!s->read.load(s->runtime.get(), ed / "read.engine", useG)) return nullptr;
    if (!s->dec.load(s->runtime.get(), ed / "decode.engine", useG)) return nullptr;
    if (!s->maskEnc.load(s->runtime.get(), ed / "mask_encode.engine", useG)) return nullptr;
    if (!s->memorize.load(s->runtime.get(), ed / "memorize.engine", useG)) return nullptr;
    if (!s->deepUpdate.load(s->runtime.get(), ed / "deep_update.engine", useG)) return nullptr;

    // Allocate persistent GPU state buffers from exact engine tensor sizes
    auto allocFrom = [&](DeviceBuffer& dst, const TrtEngine& eng, const std::string& tname) -> bool {
        auto it = eng.allTensors.find(tname);
        if (it == eng.allTensors.end())
        {
            setError("Tensor not found in " + eng.name + ": " + tname);
            return false;
        }
        return dst.alloc(it->second.bytes);
    };

    if (!s->imageBuf.alloc(static_cast<size_t>(3) * s->geo.height * s->geo.width)) return nullptr;
    if (!s->paddedMaskBuf.alloc(static_cast<size_t>(s->geo.H()) * s->geo.W() * sizeof(float))) return nullptr;
    if (!allocFrom(s->firstFrameAlpha, s->maskEnc, "frame_alpha")) return nullptr;
    if (!allocFrom(s->objMemBuf, s->memorize, "obj_mem")) return nullptr;
    if (!allocFrom(s->objValuesBuf, s->dec, "obj_values")) return nullptr;
    if (!allocFrom(s->lastUncertBuf, s->read, "last_uncert")) return nullptr;
    for (int i = 0; i < 2; ++i)
    {
        if (!allocFrom(s->sensoryBuf[i], s->maskEnc, "sensory")) return nullptr;
        if (!allocFrom(s->sensoryHalfBuf[i], s->maskEnc, "sensory_half")) return nullptr;
        if (!allocFrom(s->mask16Buf[i], s->dec, "last_mask16")) return nullptr;
    }
    for (const char* f : {"g16", "g8", "g4", "g2", "g1"})
    {
        if (!allocFrom(s->noDecFeats[f], s->maskEnc, f)) return nullptr;
    }

    // Memory bank tables
    auto sc = s->geo.scales();
    for (size_t idx = 0; idx < sc.size(); ++idx)
    {
        int lv = sc[idx];
        std::string kind = (idx == 0) ? "key0" : "key";
        for (const std::string& base : {kind, std::string("value")})
        {
            MemoryTableState mt;
            mt.entryName = base + "_lv" + std::to_string(lv);
            mt.memName = "mem_" + mt.entryName;
            mt.scale = lv;
            mt.cells = s->geo.cells(lv);
            mt.memRows = s->geo.memRows(lv);
            mt.channelMajor = s->geo.channelMajor(lv);
            mt.hasInvalidFlag = (base == "key0" || base == "feat");
            auto it = s->read.allTensors.find(mt.memName);
            if (it == s->read.allTensors.end())
            {
                setError("Missing memory bank tensor in read.engine: " + mt.memName);
                return nullptr;
            }
            const auto& d = it->second.dims;
            mt.channels = mt.channelMajor ? d.d[0] : d.d[1];
            if (!mt.buf.alloc(it->second.bytes)) return nullptr;
            s->memTables.push_back(std::move(mt));
        }
    }
    if (!s->memKeepBuf.alloc(sizeof(int32_t))) return nullptr;

    cudaStreamCreateWithFlags(&s->sideStream, cudaStreamNonBlocking);
    cudaEventCreateWithFlags(&s->sideBefore, cudaEventDisableTiming);
    cudaEventCreateWithFlags(&s->sideAfter, cudaEventDisableTiming);

    return s.release();
}

MAE_API void maeDestroySession(MaeSession* session) { delete session; }

MAE_API int maeGetDimensions(const MaeSession* s, int* width, int* height,
    int* padded_w, int* padded_h, int* crop_top, int* crop_left)
{
    if (!s) return fail("session is NULL");
    if (width) *width = s->geo.width;
    if (height) *height = s->geo.height;
    if (padded_w) *padded_w = s->geo.W();
    if (padded_h) *padded_h = s->geo.H();
    if (crop_top) *crop_top = s->geo.padTop();
    if (crop_left) *crop_left = s->geo.padLeft();
    return 0;
}

MAE_API int maeStart(MaeSession* s, const void* image_dev, const float* mask_hw_dev,
    MaeImageLayout layout, int n_warmup, float* out_alpha_hw_dev, void* cuda_stream)
{
    if (!s || !image_dev || !mask_hw_dev) return fail("Invalid NULL argument to maeStart");
    cudaStream_t stream = static_cast<cudaStream_t>(cuda_stream);

    // Prepare planar RGB in imageBuf for frame 0 (firstFrameBlocks + encode/decode)
    s->pluginApi.setImageLayout(0);
    if (layout == MAE_LAYOUT_PLANAR_RGB)
    {
        cudaMemcpyAsync(s->imageBuf.ptr, image_dev, s->imageBuf.bytes, cudaMemcpyDeviceToDevice, stream);
    }
    else
    {
        int bgra = (layout == MAE_LAYOUT_BGRA8) ? 1 : 0;
        int rc = s->pluginApi.unpackRgba(static_cast<const uint8_t*>(image_dev), s->geo.height, s->geo.width,
            bgra, static_cast<uint8_t*>(s->imageBuf.ptr), stream);
        if (rc != 0) return fail("maeUnpackRgba failed in maeStart", rc);
    }

    // Zero sensory memory
    s->sensoryIdx = 0;
    s->mask16Idx = 0;
    cudaMemsetAsync(s->sensoryBuf[0].ptr, 0, s->sensoryBuf[0].bytes, stream);
    cudaMemsetAsync(s->sensoryHalfBuf[0].ptr, 0, s->sensoryHalfBuf[0].bytes, stream);

    // Encode frame 0
    if (!s->enc.execute(stream, {{"image", s->imageBuf.ptr}})) return -1;

    // Pad mask & compute mask16
    if (mae_rt::padAndPoolMask(mask_hw_dev, s->geo.height, s->geo.width, s->geo.H(), s->geo.W(),
            s->geo.padTop(), s->geo.padLeft(),
            static_cast<float*>(s->paddedMaskBuf.ptr), s->mask16Buf[0].ptr, stream) != 0)
        return fail("padAndPoolMask failed");

    // Compute frame_alpha 2x2 blocks for frame 0
    if (mae_rt::firstFrameBlocks(static_cast<const uint8_t*>(s->imageBuf.ptr),
            static_cast<const float*>(s->paddedMaskBuf.ptr),
            s->geo.height, s->geo.width, s->geo.H(), s->geo.W(), s->geo.padTop(), s->geo.padLeft(),
            s->geo.pixelMean, s->geo.pixelStd, s->firstFrameAlpha.ptr, stream) != 0)
        return fail("firstFrameBlocks failed");

    s->ti = 0;
    s->lastMemTi = 0;

    if (!s->runEncodeMask(s->firstFrameAlpha.ptr, s->paddedMaskBuf.ptr, false, stream)) return -1;
    if (!s->runMemorize(true, stream)) return -1;

    for (int i = 0; i <= n_warmup; ++i)
    {
        if (!s->runDecode(s->imageBuf.ptr, s->maskEnc.outputPtr("msk_value"), stream)) return -1;
        if (!s->runEncodeMask(s->dec.outputPtr("frame_alpha"), s->dec.outputPtr("mask"), true, stream)) return -1;
        if (!s->runMemorize(true, stream)) return -1;
    }

    cudaMemcpyAsync(s->lastUncertBuf.ptr, s->encodeFeature("uncert_next"), s->lastUncertBuf.bytes,
        cudaMemcpyDeviceToDevice, stream);
    s->started = true;

    if (out_alpha_hw_dev)
    {
        mae_rt::cropAlphaFp32(static_cast<const float*>(s->dec.outputPtr("mask")),
            s->geo.H(), s->geo.W(), s->geo.padTop(), s->geo.padLeft(),
            s->geo.height, s->geo.width, out_alpha_hw_dev, stream);
    }
    return 0;
}

static int runStepInternal(MaeSession* s, const void* image_dev, MaeImageLayout layout,
    float* out_alpha_hw_dev, const void* rgba_hi_dev, int out_h, int out_w, float eps,
    float* out_alpha_hi_dev, void* alpha_ready_event, void* cuda_stream)
{
    if (!s || !image_dev) return fail("Invalid NULL argument to maeStep");
    if (!s->started) return fail("maeStart() must be called before maeStep()");
    cudaStream_t stream = static_cast<cudaStream_t>(cuda_stream);

    s->ti += 1;

    void* imgPtr = nullptr;
    s->pluginApi.setImageLayout(0);
    if (layout == MAE_LAYOUT_PLANAR_RGB)
    {
        cudaMemcpyAsync(s->imageBuf.ptr, image_dev, s->imageBuf.bytes, cudaMemcpyDeviceToDevice, stream);
        imgPtr = s->imageBuf.ptr;
    }
    else
    {
        // GPU-resident RGBA8/BGRA8 -> planar RGB directly into fixed-address imageBuf via kUnpackRgba4.
        // Avoids TensorRT Myelin __myl_Move truncating 4*H*W buffers to 3*H*W on stock 2-plugin decode
        // engines, and keeps CUDA Graph input addresses constant across caller ring-buffer slots.
        int bgra = (layout == MAE_LAYOUT_BGRA8) ? 1 : 0;
        int rc = s->pluginApi.unpackRgba(static_cast<const uint8_t*>(image_dev), s->geo.height, s->geo.width,
            bgra, static_cast<uint8_t*>(s->imageBuf.ptr), stream);
        if (rc != 0) return fail("maeUnpackRgba failed in maeStep", rc);
        imgPtr = s->imageBuf.ptr;
    }

    if (!s->enc.execute(stream, {{"image", imgPtr}})) return -1;

    std::unordered_map<std::string, void*> readIn = {
        {"key", s->encodeFeature("key")},
        {"selection_logits", s->encodeFeature("selection_logits")},
        {"uncert_cur", s->encodeFeature("uncert_cur")},
        {"last_uncert", s->lastUncertBuf.ptr},
        {"last_mask16", s->mask16Buf[s->mask16Idx].ptr},
        {"last_msk_value", s->maskEnc.outputPtr("msk_value")},
    };
    for (int lv : s->geo.scales())
    {
        if (lv > 1)
        {
            readIn["last_mask_lv" + std::to_string(lv)] = s->maskEnc.outputPtr("mask_lv" + std::to_string(lv));
            readIn["last_msk_value_lv" + std::to_string(lv)] = s->maskEnc.outputPtr("msk_value_lv" + std::to_string(lv));
        }
    }
    for (const auto& mt : s->memTables)
        readIn[mt.memName] = mt.buf.ptr;
    if (s->geo.useSmp())
        readIn["mem_keep"] = s->memKeepBuf.ptr;

    if (!s->read.execute(stream, readIn)) return -1;
    if (!s->runDecode(imgPtr, s->read.outputPtr("visual"), stream)) return -1;

    const float* alphaPadded = static_cast<const float*>(s->dec.outputPtr("mask"));
    if (rgba_hi_dev && out_alpha_hi_dev)
    {
        if (!s->pluginApi.guidedUpsample4K) return fail("Plugin library does not export maeGuidedUpsample4K");
        const float* alphaCrop = alphaPadded + static_cast<size_t>(s->geo.padTop()) * s->geo.W() + s->geo.padLeft();
        int rc = s->pluginApi.guidedUpsample4K(
            alphaCrop, s->geo.height, s->geo.width, s->geo.W(),
            static_cast<const uint8_t*>(rgba_hi_dev), out_h, out_w, eps, out_alpha_hi_dev, stream);
        if (rc != 0) return fail("maeGuidedUpsample4K failed", rc);
    }
    else if (out_alpha_hw_dev)
    {
        mae_rt::cropAlphaFp32(alphaPadded, s->geo.H(), s->geo.W(), s->geo.padTop(), s->geo.padLeft(),
            s->geo.height, s->geo.width, out_alpha_hw_dev, stream);
    }

    if (alpha_ready_event)
        cudaEventRecord(static_cast<cudaEvent_t>(alpha_ready_event), stream);

    // Post-alpha recurrent updates (downstream consumer can already composite while this runs)
    if (!s->runEncodeMask(s->dec.outputPtr("frame_alpha"), s->dec.outputPtr("mask"), true, stream)) return -1;
    if (s->ti - s->lastMemTi >= s->geo.memEvery)
    {
        if (!s->runMemorize(false, stream)) return -1;
    }
    cudaMemcpyAsync(s->lastUncertBuf.ptr, s->encodeFeature("uncert_next"), s->lastUncertBuf.bytes,
        cudaMemcpyDeviceToDevice, stream);

    // Reset layout mode to planar default after step so external callers aren't surprised
    if (layout != MAE_LAYOUT_PLANAR_RGB) s->pluginApi.setImageLayout(0);
    return 0;
}

MAE_API int maeStep(MaeSession* session, const void* image_dev, MaeImageLayout layout,
    float* out_alpha_hw_dev, void* alpha_ready_event, void* cuda_stream)
{
    return runStepInternal(session, image_dev, layout, out_alpha_hw_dev,
        nullptr, 0, 0, 0.0f, nullptr, alpha_ready_event, cuda_stream);
}

MAE_API int maeStepGuided(MaeSession* session, const void* image_lo_dev, MaeImageLayout layout_lo,
    const void* rgba_hi_dev, int out_h, int out_w, float eps,
    float* out_alpha_hi_dev, void* alpha_ready_event, void* cuda_stream)
{
    return runStepInternal(session, image_lo_dev, layout_lo, nullptr,
        rgba_hi_dev, out_h, out_w, eps, out_alpha_hi_dev, alpha_ready_event, cuda_stream);
}

} // extern "C"
