# TensorRT plugins: the encoder's entry (src/frame_entry_*), the low-resolution matching pass of
# the memory readout (src/coarse_affinity_*), its uncertainty head (src/uncertainty_*), its fused
# sparse-matching step (src/sparse_refine_*) and its last step (src/blend_*), the inputs of decoder
# blocks (src/skip_up_*), the alpha head (src/alpha_head_*), the arithmetic of the sensory
# memory's update (src/gates_*), the channel attention of the residual blocks
# (src/channel_gate_*), the hand-over from the transformer's tokens to its convolutions
# (src/token_map_*), the transformer's first mask prediction (src/token_logits_*), a frame's
# entry for the memory bank (src/memory_rows_*) and its object summaries (src/summary_pool_*), plus
# kernels for the input and output images that Python calls directly (src/compose.*).
#
#   cmake -S plugin -B plugin/build -G Ninja -DCMAKE_BUILD_TYPE=Release -DTENSORRT_INCLUDE_DIR=<dir with NvInfer.h>
#   cmake --build plugin/build
#
# Needs a C++17 compiler, the CUDA toolkit (nvcc) and TensorRT's headers. The library does not
# link against TensorRT, so the headers of the open-source repository are enough.
cmake_minimum_required(VERSION 3.20)
if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES)
    # Native code for RTX 20, 30 and 40 series (and GTX 16) in one binary. This has to be set before
    # project(), which would otherwise settle on the compiler's oldest architecture.
    set(CMAKE_CUDA_ARCHITECTURES 75 80 86 89)
    set(MAE_DEFAULT_ARCHITECTURES ON)
endif()
project(mae_trt_plugin LANGUAGES CXX CUDA)
if(MAE_DEFAULT_ARCHITECTURES AND CMAKE_CUDA_COMPILER_VERSION VERSION_GREATER_EQUAL 12.8)
    list(APPEND CMAKE_CUDA_ARCHITECTURES 120) # RTX 50 series; older toolkits leave it to the driver's JIT
endif()

set(TENSORRT_INCLUDE_DIR "" CACHE PATH "Folder that contains NvInfer.h")
if(NOT TENSORRT_INCLUDE_DIR AND DEFINED ENV{TENSORRT_DIR})
    set(TENSORRT_INCLUDE_DIR "$ENV{TENSORRT_DIR}/include")
endif()
if(NOT EXISTS "${TENSORRT_INCLUDE_DIR}/NvInferRuntime.h")
    message(FATAL_ERROR "TensorRT headers not found. Pass -DTENSORRT_INCLUDE_DIR=<folder with NvInfer.h> "
                        "or set the TENSORRT_DIR environment variable.")
endif()

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CUDA_STANDARD 17)
set(CMAKE_CXX_VISIBILITY_PRESET hidden)
set(CMAKE_CUDA_VISIBILITY_PRESET hidden)
add_library(mae_trt_plugin SHARED
    src/library.cpp
    src/coarse_affinity_plugin.cpp
    src/coarse_affinity_kernels.cu
    src/uncertainty_plugin.cpp
    src/uncertainty_kernels.cu
    src/sparse_refine_plugin.cpp
    src/sparse_refine_kernels.cu
    src/alpha_head_plugin.cpp
    src/alpha_head_kernels.cu
    src/skip_up_plugin.cpp
    src/skip_up_kernels.cu
    src/stem_up_plugin.cpp
    src/stem_up_kernels.cu
    src/fullres_up21_plugin.cpp
    src/fullres_up21_kernels.cu
    src/blend_plugin.cpp
    src/blend_kernels.cu
    src/frame_entry_plugin.cpp
    src/frame_entry_kernels.cu
    src/gates_plugin.cpp
    src/gates_kernels.cu
    src/channel_gate_plugin.cpp
    src/channel_gate_kernels.cu
    src/token_map_plugin.cpp
    src/token_map_kernels.cu
    src/token_logits_plugin.cpp
    src/token_logits_kernels.cu
    src/memory_rows_plugin.cpp
    src/memory_rows_kernels.cu
    src/summary_pool_plugin.cpp
    src/summary_pool_kernels.cu
    src/kernel_api.cpp
    src/compose.cu)
target_include_directories(mae_trt_plugin PRIVATE src "${TENSORRT_INCLUDE_DIR}")
set_target_properties(mae_trt_plugin PROPERTIES
    CUDA_RUNTIME_LIBRARY Static
    PREFIX ""
    RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}"
    LIBRARY_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}"
    # the same place with multi-configuration generators (Visual Studio), which add a sub-folder otherwise
    RUNTIME_OUTPUT_DIRECTORY_RELEASE "${CMAKE_BINARY_DIR}"
    LIBRARY_OUTPUT_DIRECTORY_RELEASE "${CMAKE_BINARY_DIR}")
find_package(CUDAToolkit REQUIRED)
target_include_directories(mae_trt_plugin PRIVATE ${CUDAToolkit_INCLUDE_DIRS})
