// Entry points nvinfer1::IPluginRegistry::loadLibrary looks for. Exporting them is all TensorRT
// needs, so the library compiles against TensorRT's headers but does not link against TensorRT.
#include "plugin_common.h"

#include <cuda_runtime_api.h>

#include <string>

namespace
{
nvinfer1::ILoggerFinder* gLoggerFinder = nullptr;
}

void mae::logError(char const* message)
{
    nvinfer1::ILogger* logger = gLoggerFinder ? gLoggerFinder->findLogger() : nullptr;
    if (logger) logger->log(nvinfer1::ILogger::Severity::kERROR, message);
}

int32_t mae::launched(char const* layer, int status)
{
    if (status == 0) return 0;
    std::string message = std::string(layer) + ": could not start its kernel ("
        + cudaGetErrorString(static_cast<cudaError_t>(status)) + ")";
    logError(message.c_str());
    return 1;
}

extern "C" MAE_EXPORT void setLoggerFinder(nvinfer1::ILoggerFinder* finder) { gLoggerFinder = finder; }

extern "C" MAE_EXPORT nvinfer1::IPluginCreatorInterface* const* getCreators(int32_t& nbCreators)
{
    static nvinfer1::IPluginCreatorInterface* const creators[] = {mae::sparseRefineCreator(), mae::alphaHeadCreator(),
        mae::skipUpCreator(), mae::stemUpCreator(), mae::skipUpConv1Creator(), mae::convAlphaHeadCreator(), mae::blendCreator(), mae::frameEntryCreator(), mae::gatesCreator(),
        mae::channelGateCreator(), mae::tokenMapCreator(), mae::coarseAffinityCreator(), mae::uncertaintyCreator(),
        mae::tokenLogitsCreator(), mae::memoryRowsCreator(),
        mae::summaryPoolCreator()};
    nbCreators = static_cast<int32_t>(sizeof(creators) / sizeof(creators[0]));
    return creators;
}
