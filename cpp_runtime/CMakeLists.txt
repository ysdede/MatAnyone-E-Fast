cmake_minimum_required(VERSION 3.18)
project(mae_runtime LANGUAGES CXX CUDA)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CUDA_STANDARD 17)
set(CMAKE_CUDA_STANDARD_REQUIRED ON)

if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES)
    set(CMAKE_CUDA_ARCHITECTURES "89;120")
endif()

find_package(CUDAToolkit REQUIRED)

# Locate TensorRT headers (reuse plugin/third_party/tensorrt/include if present)
find_path(TENSORRT_INCLUDE_DIR NvInferRuntime.h
    HINTS
        "${CMAKE_CURRENT_SOURCE_DIR}/../plugin/third_party/tensorrt/include"
        "$ENV{TENSORRT_INCLUDE_DIR}"
        "$ENV{TENSORRT_DIR}/include"
        /usr/include/x86_64-linux-gnu
        /usr/include
)
if(NOT TENSORRT_INCLUDE_DIR)
    message(FATAL_ERROR "NvInferRuntime.h not found. Set -DTENSORRT_INCLUDE_DIR=... or build plugin first.")
endif()

add_library(mae_runtime SHARED
    src/mae_runtime.cpp
    src/mae_runtime_kernels.cu
)
target_compile_definitions(mae_runtime PRIVATE MAE_RUNTIME_BUILD)
target_include_directories(mae_runtime
    PUBLIC "${CMAKE_CURRENT_SOURCE_DIR}/include"
    PRIVATE "${TENSORRT_INCLUDE_DIR}"
)
target_link_libraries(mae_runtime PRIVATE CUDA::cudart)
if(UNIX)
    target_link_libraries(mae_runtime PRIVATE dl)
endif()

add_executable(mae_bench_cli tests/bench_and_verify.cpp)
target_link_libraries(mae_bench_cli PRIVATE mae_runtime CUDA::cudart)
