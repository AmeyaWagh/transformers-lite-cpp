# Finds the fastest configuration for the computer that runs CMake.

include(CheckCXXSourceRuns)

# Sets ENABLE_AVX2 or ENABLE_AVX512 to ON in the caller if this computer can run those kernels, and the others to OFF.
#
# Each check compiles a small program with the same flags as the kernels and runs it, so it only passes if the compiler, the
# CPU and the operating system all support the instructions. 64-bit Arm needs no check, because it always uses NEON.
function(transformers_lite_detect_simd)
    set(ENABLE_AVX2 OFF)
    set(ENABLE_AVX512 OFF)

    # When compiling for another computer, nothing is known about its CPU.
    if(NOT CMAKE_CROSSCOMPILING AND CMAKE_SYSTEM_PROCESSOR MATCHES "^(x86_64|AMD64|amd64)$")
        # The volatile input keeps the compiler from calculating the result itself.
        set(CMAKE_REQUIRED_FLAGS "${TRANSFORMERS_LITE_AVX512_FLAGS}")
        check_cxx_source_runs("
            #include <immintrin.h>
            int main() {
                volatile float one = 1.0F;
                const __m512 x = _mm512_set1_ps(one);
                return _mm512_reduce_add_ps(_mm512_fmadd_ps(x, x, x)) == 32.0F ? 0 : 1;
            }" TRANSFORMERS_LITE_CAN_RUN_AVX512)

        if(TRANSFORMERS_LITE_CAN_RUN_AVX512)
            set(ENABLE_AVX512 ON)
        else()
            set(CMAKE_REQUIRED_FLAGS "${TRANSFORMERS_LITE_AVX2_FLAGS}")
            check_cxx_source_runs("
                #include <immintrin.h>
                int main() {
                    volatile float one = 1.0F;
                    volatile int two = 2;
                    const __m256 x = _mm256_set1_ps(one);
                    const __m256 sum = _mm256_fmadd_ps(x, x, x);                                     // FMA
                    const __m256i ints = _mm256_add_epi32(_mm256_set1_epi32(two), _mm256_set1_epi32(two)); // AVX2
                    const __m256 half = _mm256_cvtph_ps(_mm256_cvtps_ph(sum, _MM_FROUND_TO_NEAREST_INT)); // F16C
                    return _mm256_cvtss_f32(half) == 2.0F && _mm256_extract_epi32(ints, 7) == 4 ? 0 : 1;
                }" TRANSFORMERS_LITE_CAN_RUN_AVX2)
            if(TRANSFORMERS_LITE_CAN_RUN_AVX2)
                set(ENABLE_AVX2 ON)
            endif()
        endif()
    endif()

    set(ENABLE_AVX2 ${ENABLE_AVX2} PARENT_SCOPE)
    set(ENABLE_AVX512 ${ENABLE_AVX512} PARENT_SCOPE)
endfunction()

# Sets OpenMP_ROOT in the caller to Homebrew's libomp, if it is installed. Apple's Clang has no OpenMP of its own, and
# find_package(OpenMP) doesn't look there.
function(transformers_lite_find_homebrew_openmp)
    if(NOT APPLE OR CMAKE_CROSSCOMPILING OR DEFINED OpenMP_ROOT OR DEFINED ENV{OpenMP_ROOT})
        return()
    endif()
    find_program(TRANSFORMERS_LITE_BREW brew)
    mark_as_advanced(TRANSFORMERS_LITE_BREW)
    if(TRANSFORMERS_LITE_BREW)
        execute_process(COMMAND ${TRANSFORMERS_LITE_BREW} --prefix libomp
            OUTPUT_VARIABLE prefix OUTPUT_STRIP_TRAILING_WHITESPACE ERROR_QUIET)
        if(prefix AND EXISTS "${prefix}/include/omp.h") # brew also prints the path if libomp isn't installed
            set(OpenMP_ROOT "${prefix}" PARENT_SCOPE)
        endif()
    endif()
endfunction()

# Prints what the build uses, so that a slow configuration is easy to notice.
function(transformers_lite_print_configuration)
    if(ENABLE_AVX512)
        set(kernels "AVX-512")
    elseif(ENABLE_AVX2)
        set(kernels "AVX2")
    elseif(CMAKE_SYSTEM_PROCESSOR MATCHES "^(arm64|aarch64|ARM64)$")
        set(kernels "NEON")
    else()
        set(kernels "plain (slow)")
    endif()
    if(OpenMP_CXX_FOUND)
        set(threads "OpenMP")
    else()
        set(threads "one, OpenMP not found (slow)")
    endif()
    if(CMAKE_BUILD_TYPE)
        set(build_type "${CMAKE_BUILD_TYPE}")
    elseif(CMAKE_CONFIGURATION_TYPES)
        set(build_type "chosen when building")
    else()
        set(build_type "none, not optimized (slow)")
    endif()
    message(STATUS "transformers-lite: kernels: ${kernels}; threads: ${threads}; build type: ${build_type}")
endfunction()
