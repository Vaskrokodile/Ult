cmake_minimum_required(VERSION 3.24)

project(ult VERSION 0.2.41 LANGUAGES CXX CUDA)

# =============================================================================
# Standards & Target Architectures (NO global --use_fast_math)
# =============================================================================
set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

set(CMAKE_CUDA_STANDARD 20)
set(CMAKE_CUDA_STANDARD_REQUIRED ON)
set(CMAKE_CUDA_EXTENSIONS OFF)

if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES OR CMAKE_CUDA_ARCHITECTURES STREQUAL "")
    # "86" emits both sm_86 SASS and compute_86 PTX for forward JIT (RTX 30/40/50)
    set(CMAKE_CUDA_ARCHITECTURES "86")
endif()

set(CMAKE_POSITION_INDEPENDENT_CODE ON)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

set(CMAKE_RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin")
set(CMAKE_LIBRARY_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin")
set(CMAKE_ARCHIVE_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/lib")

find_package(CUDAToolkit REQUIRED)

# =============================================================================
# Compiler Warning & Strict IEEE Flags (ZERO global --use_fast_math)
# =============================================================================
add_library(ult_compile_options INTERFACE)
target_include_directories(ult_compile_options INTERFACE
    "${CMAKE_CURRENT_SOURCE_DIR}/include"
)

if(MSVC)
    target_compile_options(ult_compile_options INTERFACE
        $<$<COMPILE_LANGUAGE:CXX>:/W4 /permissive- /Zc:__cplusplus>
        $<$<COMPILE_LANGUAGE:CUDA>:-allow-unsupported-compiler -Xcompiler=/W4>
    )
else()
    target_compile_options(ult_compile_options INTERFACE
        $<$<COMPILE_LANGUAGE:CXX>:-Wall -Wextra>
        $<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=-Wall,-Wextra>
    )
endif()

# =============================================================================
# Core Static Library (ult_core)
# =============================================================================
add_library(ult_core STATIC
    csrc/core/runtime.cu
)
target_link_libraries(ult_core
    PUBLIC  ult_compile_options
    PRIVATE CUDA::cudart
)
target_compile_definitions(ult_core PRIVATE ULT_BUILDING_DLL)

# =============================================================================
# Extensible Phase 2 Static Modules (ult_quant, ult_attn, ult_moe, ult_megakernel)
# Automatically built and whole-archive linked into ult_kernels when populated.
# =============================================================================
set(ULT_PHASE2_MODULES "")

function(ult_register_optional_module target_name subdir)
    file(GLOB_RECURSE module_sources CONFIGURE_DEPENDS
        "${CMAKE_CURRENT_SOURCE_DIR}/csrc/${subdir}/*.cu"
        "${CMAKE_CURRENT_SOURCE_DIR}/csrc/${subdir}/*.cpp"
    )
    if(module_sources)
        add_library(${target_name} STATIC ${module_sources})
        target_link_libraries(${target_name}
            PUBLIC  ult_compile_options
            PRIVATE ult_core CUDA::cudart
        )
        target_compile_definitions(${target_name} PRIVATE ULT_BUILDING_DLL)
        list(APPEND ULT_PHASE2_MODULES "$<LINK_LIBRARY:WHOLE_ARCHIVE,${target_name}>")
        set(ULT_PHASE2_MODULES "${ULT_PHASE2_MODULES}" PARENT_SCOPE)
    endif()
endfunction()

ult_register_optional_module(ult_quant      quant)
ult_register_optional_module(ult_attn       attn)
ult_register_optional_module(ult_moe        moe)
ult_register_optional_module(ult_megakernel megakernel)

# =============================================================================
# Shared Kernel Library (ult_kernels.dll / libult_kernels.so)
# =============================================================================
add_library(ult_kernels SHARED
    csrc/core/c_api.cpp
)
target_compile_definitions(ult_kernels PRIVATE ULT_BUILDING_DLL)
target_link_libraries(ult_kernels
    PUBLIC  ult_compile_options
    PRIVATE ult_core ${ULT_PHASE2_MODULES} CUDA::cudart
)

# =============================================================================
# CTest Unit & Oracle Test Suite (ult_tests)
# =============================================================================
enable_testing()

add_executable(ult_tests
    csrc/tests/test_main.cpp
    csrc/tests/test_quant.cu
    csrc/tests/test_attn_moe.cu
    csrc/tests/test_megakernel.cu
)
target_link_libraries(ult_tests
    PRIVATE ult_kernels ult_compile_options CUDA::cudart
)

add_test(NAME ult_aot_full_tests COMMAND ult_tests)

# =============================================================================
# AOT Kernel Microbenchmark & Roofline Suite (ult_bench)
# =============================================================================
add_executable(ult_bench
    csrc/bench/bench_all_kernels.cu
)
target_link_libraries(ult_bench
    PRIVATE ult_kernels ult_compile_options CUDA::cudart
)

# =============================================================================
# Round 2 / 8: Raw sm_86 CUBIN Machine-Code Binary Engine (ZERO cudart, ZERO Python!)
# Compiles hot kernels directly to ELF SASS machine code, embeds via pure C++20
# ult_bin2h (FIPS 180-4 SHA-256), and executes strictly via nvcuda.dll Driver API.
# =============================================================================
add_executable(ult_bin2h
    csrc/tools/ult_bin2h.cpp
)
target_compile_options(ult_bin2h PRIVATE
    $<$<CXX_COMPILER_ID:MSVC>:/W4 /O2 /permissive- /Zc:__cplusplus>
    $<$<NOT:$<CXX_COMPILER_ID:MSVC>>:-Wall -Wextra -O2>
)

set(ULT_HOT_CUBIN "${CMAKE_BINARY_DIR}/bin/ult_hot_sm86.cubin")
set(ULT_CUBIN_HDR "${CMAKE_BINARY_DIR}/generated/ult_cubin_sm86_embedded.hpp")

add_custom_command(
    OUTPUT "${ULT_HOT_CUBIN}"
    COMMAND "${CMAKE_CUDA_COMPILER}"
        -cubin -arch=sm_86 -std=c++20 -O3
        --ptxas-options=-v
        -allow-unsupported-compiler
        -I "${CMAKE_CURRENT_SOURCE_DIR}/include"
        -c "${CMAKE_CURRENT_SOURCE_DIR}/csrc/bin_engine/ult_hot_kernels.cu"
        -o "${ULT_HOT_CUBIN}"
    DEPENDS
        "${CMAKE_CURRENT_SOURCE_DIR}/csrc/bin_engine/ult_hot_kernels.cu"
        "${CMAKE_CURRENT_SOURCE_DIR}/include/ult/core/ult_ptx.cuh"
        "${CMAKE_CURRENT_SOURCE_DIR}/include/ult/core/ult_math.cuh"
        "${CMAKE_CURRENT_SOURCE_DIR}/include/ult/core/ult_types.h"
        "${CMAKE_CURRENT_SOURCE_DIR}/include/ult/quant/w4a16_lop3.cuh"
        "${CMAKE_CURRENT_SOURCE_DIR}/include/ult/quant/ggml_vecdotq.cuh"
    COMMENT "Compiling raw sm_86 ELF machine-code CUBIN (ult_hot_sm86.cubin)"
    VERBATIM
)

add_custom_command(
    OUTPUT "${ULT_CUBIN_HDR}"
    COMMAND "$<TARGET_FILE:ult_bin2h>"
        "${ULT_HOT_CUBIN}"
        "${ULT_CUBIN_HDR}"
    DEPENDS
        ult_bin2h
        "${ULT_HOT_CUBIN}"
    COMMENT "Embedding ult_hot_sm86.cubin into C++20 constexpr header (zero-Python ult_bin2h)"
    VERBATIM
)

add_executable(ult_bare_bench
    csrc/bin_engine/ult_driver_engine.cpp
    csrc/bin_engine/ult_bare_bench.cpp
    "${ULT_CUBIN_HDR}"
)
target_include_directories(ult_bare_bench PRIVATE
    "${CMAKE_CURRENT_SOURCE_DIR}/include"
    "${CMAKE_CURRENT_SOURCE_DIR}/csrc/bin_engine"
    "${CMAKE_BINARY_DIR}/generated"
)
target_compile_options(ult_bare_bench PRIVATE
    $<$<CXX_COMPILER_ID:MSVC>:/W4 /O2 /permissive- /Zc:__cplusplus>
    $<$<NOT:$<CXX_COMPILER_ID:MSVC>>:-Wall -Wextra -O2>
)
target_link_libraries(ult_bare_bench PRIVATE kernel32)

# =============================================================================
# Round 3 / 6: Static Runtime & CPU Libraries + ult_run.exe
# =============================================================================
add_library(ult_cpu STATIC
    csrc/cpu/avx2_quant_gemv.cpp
)
target_include_directories(ult_cpu PUBLIC
    "${CMAKE_CURRENT_SOURCE_DIR}/include"
)
if(MSVC)
    target_compile_options(ult_cpu PRIVATE /W4 /O2 /arch:AVX2 /permissive- /Zc:__cplusplus)
else()
    target_compile_options(ult_cpu PRIVATE -Wall -Wextra -O3 -mavx2 -mfma)
endif()

add_library(ult_runtime STATIC
    csrc/runtime/gguf_loader.cpp
    csrc/runtime/bpe_tokenizer.cpp
    csrc/runtime/sampler.cpp
    csrc/runtime/suffix_trie.cpp
    csrc/runtime/pulse_cascade.cpp
    csrc/runtime/lfm_ops.cu
    csrc/runtime/lfm_ops_batch.cu
    csrc/runtime/lfm_ops_prefill.cu
    csrc/runtime/lfm_ops_tree.cu
    csrc/runtime/lfm_runner.cpp
)
target_include_directories(ult_runtime PUBLIC
    "${CMAKE_CURRENT_SOURCE_DIR}/include"
)
target_link_libraries(ult_runtime
    PUBLIC  ult_kernels ult_compile_options
    PRIVATE CUDA::cudart
)

add_executable(ult_run
    csrc/runtime/ult_run.cpp
)
target_link_libraries(ult_run
    PRIVATE ult_runtime ult_kernels ult_compile_options CUDA::cudart
)

add_executable(ult_runtime_tests
    csrc/tests/test_runtime_bpe.cpp
    csrc/tests/test_runtime_ops.cu
)
target_link_libraries(ult_runtime_tests
    PRIVATE ult_runtime ult_kernels ult_compile_options CUDA::cudart
)
add_test(NAME ult_runtime_bpe_tests COMMAND ult_runtime_tests)

# =============================================================================
# Round 4C: Hand-Vectorized x86-64 AVX2+FMA CPU Expert Microkernel
# =============================================================================
add_executable(ult_cpu_bench
    csrc/cpu/ult_cpu_bench.cpp
)
target_link_libraries(ult_cpu_bench PRIVATE ult_cpu)
if(MSVC)
    target_compile_options(ult_cpu_bench PRIVATE /W4 /O2 /arch:AVX2 /permissive- /Zc:__cplusplus)
else()
    target_compile_options(ult_cpu_bench PRIVATE -Wall -Wextra -O3 -mavx2 -mfma)
endif()
add_test(NAME ult_cpu_avx2_parity COMMAND ult_cpu_bench --verify-only)

# =============================================================================
# Round D: Zero-Dependency C++20 Winsock2 OpenAI HTTP/SSE Server (ult_serve)
# =============================================================================
add_executable(ult_serve
    csrc/server/sha256.cpp
    csrc/server/json_lite.cpp
    csrc/server/http_server.cpp
    csrc/server/openai_router.cpp
    csrc/server/ult_serve.cpp
)
target_link_libraries(ult_serve
    PRIVATE ult_runtime ult_kernels ult_compile_options CUDA::cudart
)
if(WIN32)
    target_link_libraries(ult_serve PRIVATE ws2_32)
endif()

add_executable(ult_server_tests
    csrc/tests/test_server_unit.cpp
    csrc/server/sha256.cpp
    csrc/server/json_lite.cpp
    csrc/server/http_server.cpp
)
target_link_libraries(ult_server_tests
    PRIVATE ult_compile_options
)
if(WIN32)
    target_link_libraries(ult_server_tests PRIVATE ws2_32)
endif()
add_test(NAME ult_server_unit_tests COMMAND ult_server_tests)
