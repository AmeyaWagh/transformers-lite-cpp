cmake_minimum_required(VERSION 3.16)
project(transformers-lite
    VERSION 0.2.0
    LANGUAGES CXX
    DESCRIPTION "Transformer inference in C++"
)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON CACHE INTERNAL "")

# Without a build type, CMake compiles without optimizations. Leave the choice to the project that includes this one, if any.
if(CMAKE_SOURCE_DIR STREQUAL PROJECT_SOURCE_DIR AND NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
    set(CMAKE_BUILD_TYPE Release CACHE STRING "Debug, Release, RelWithDebInfo or MinSizeRel" FORCE)
endif()

set(TRANSFORMERS_LITE_AVX2_FLAGS "-mavx2 -mfma -mf16c")
set(TRANSFORMERS_LITE_AVX512_FLAGS "-mavx512f")
include(cmake/DetectHardware.cmake)

# Use the best kernels for this computer, unless the user chose with either option.
if(NOT DEFINED ENABLE_AVX2 AND NOT DEFINED ENABLE_AVX512)
    transformers_lite_detect_simd()
endif()

option(BUILD_TESTS "Build unit tests" OFF)
option(BUILD_EXAMPLES "Build the programs in example/" OFF)
option(BUILD_PYTHON "Build Python bindings (fetches pybind11)" OFF)
option(ENABLE_ASAN "Enable AddressSanitizer" ON)
option(ENABLE_CUDA "Enable CUDA compute backend" OFF)
option(ENABLE_AVX2 "Enable AVX2 compute backend" OFF)
option(ENABLE_AVX512 "Enable AVX-512 compute backend" OFF)

transformers_lite_find_homebrew_openmp()
find_package(OpenMP)
if(OPENMP_FOUND)
    set(CMAKE_C_FLAGS "${CMAKE_C_FLAGS} ${OpenMP_C_FLAGS}")
    set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} ${OpenMP_CXX_FLAGS}")
    set(CMAKE_EXE_LINKER_FLAGS "${CMAKE_EXE_LINKER_FLAGS} ${OpenMP_EXE_LINKER_FLAGS}")
endif()

set(CMAKE_CXX_FLAGS_DEBUG "-g")
set(CMAKE_CXX_FLAGS_RELEASE "-O3")

file(GLOB_RECURSE HDR_FILES ${PROJECT_SOURCE_DIR}/include/transformers-lite/*.hpp)

add_library(transformers_lite INTERFACE)
target_sources(transformers_lite INTERFACE ${HDR_FILES})
target_compile_features(transformers_lite INTERFACE cxx_std_20) # also for projects that link to it
target_include_directories(transformers_lite
    INTERFACE
        $<BUILD_INTERFACE:${PROJECT_SOURCE_DIR}/include>
        $<INSTALL_INTERFACE:${CMAKE_INSTALL_INCLUDEDIR}>
)
# Also links the OpenMP library. The compiler flag alone is enough for GCC, but not for Apple's Clang with Homebrew's libomp.
if(OpenMP_CXX_FOUND)
    target_link_libraries(transformers_lite INTERFACE OpenMP::OpenMP_CXX)
endif()

if(ENABLE_CUDA)
    find_package(CUDAToolkit REQUIRED)
    target_compile_definitions(transformers_lite INTERFACE TRANSFORMERS_CUDA_ENABLED)
    target_link_libraries(transformers_lite INTERFACE CUDA::cudart)
endif()

if(ENABLE_AVX2)
    separate_arguments(flags UNIX_COMMAND "${TRANSFORMERS_LITE_AVX2_FLAGS}")
    target_compile_options(transformers_lite INTERFACE ${flags})
endif()

if(ENABLE_AVX512)
    target_compile_options(transformers_lite INTERFACE ${TRANSFORMERS_LITE_AVX512_FLAGS})
endif()

if(ENABLE_ASAN)
    add_compile_options(-fsanitize=address -fno-omit-frame-pointer)
    add_link_options(-fsanitize=address)
    if(ENABLE_AVX512 AND CMAKE_CXX_COMPILER_ID STREQUAL "GNU")
        # With ASan, GCC copies structs through 64-byte stack slots that it only aligns to 32 bytes, which crashes.
        # Limit the struct copies to 32 bytes. The AVX-512 intrinsics are unaffected.
        include(CheckCXXCompilerFlag)
        check_cxx_compiler_flag("-mmove-max=256 -mstore-max=256" HAS_MOVE_MAX)
        if(HAS_MOVE_MAX)
            add_compile_options(-mmove-max=256 -mstore-max=256)
        endif()
    endif()
endif()

transformers_lite_print_configuration()

if(BUILD_TESTS)
    enable_testing()
    add_subdirectory(tests)
endif()

if(BUILD_EXAMPLES)
    if(ENABLE_ASAN)
        message(WARNING "The examples run much slower with AddressSanitizer. Use -DENABLE_ASAN=OFF, unless you are looking for a bug.")
    endif()
    add_subdirectory(example)
endif()

# Optional: the library itself never depends on Python or pybind11.
if(BUILD_PYTHON)
    if(ENABLE_ASAN)
        message(FATAL_ERROR "BUILD_PYTHON requires -DENABLE_ASAN=OFF: Python cannot load an ASan-instrumented module normally")
    endif()
    enable_testing()
    add_subdirectory(python)
endif()
