cmake_minimum_required(VERSION 3.24)

project(ult VERSION 1.0.0 LANGUAGES CXX CUDA)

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
