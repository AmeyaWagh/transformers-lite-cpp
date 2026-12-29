add_executable(test_ops_cpu test_ops_cpu.cpp)
target_link_libraries(test_ops_cpu PRIVATE transformers_lite GTest::gtest_main)
add_test(NAME test_ops_cpu COMMAND test_ops_cpu)

if(ENABLE_CUDA)
    add_executable(test_ops_cuda test_ops_cuda.cpp)
    target_link_libraries(test_ops_cuda PRIVATE transformers_lite GTest::gtest_main)
    add_test(NAME test_ops_cuda COMMAND test_ops_cuda)
endif()

if(ENABLE_AVX2 AND NOT ENABLE_AVX512)
    add_executable(test_ops_avx2 test_ops_avx2.cpp)
    target_link_libraries(test_ops_avx2 PRIVATE transformers_lite GTest::gtest_main)
    add_test(NAME test_ops_avx2 COMMAND test_ops_avx2)
endif()

if(ENABLE_AVX512)
    add_executable(test_ops_avx512 test_ops_avx512.cpp)
    target_link_libraries(test_ops_avx512 PRIVATE transformers_lite GTest::gtest_main)
    add_test(NAME test_ops_avx512 COMMAND test_ops_avx512)
endif()

# Every 64-bit Arm CPU has NEON, so these kernels are used without any option.
if(CMAKE_SYSTEM_PROCESSOR MATCHES "^(arm64|aarch64|ARM64)$")
    add_executable(test_ops_neon test_ops_neon.cpp)
    target_link_libraries(test_ops_neon PRIVATE transformers_lite GTest::gtest_main)
    add_test(NAME test_ops_neon COMMAND test_ops_neon)
endif()
