include(FetchContent)

FetchContent_Declare(
    googletest
    GIT_REPOSITORY https://github.com/google/googletest.git
    GIT_TAG v1.14.0
)
FetchContent_MakeAvailable(googletest)

add_executable(test_tensor test_tensor.cpp)
target_link_libraries(test_tensor PRIVATE transformers_lite GTest::gtest_main)
add_test(NAME test_tensor COMMAND test_tensor)

add_executable(test_memory test_memory.cpp)
target_link_libraries(test_memory PRIVATE transformers_lite GTest::gtest_main)
add_test(NAME test_memory COMMAND test_memory)

add_executable(test_types test_types.cpp)
target_link_libraries(test_types PRIVATE transformers_lite GTest::gtest_main)
add_test(NAME test_types COMMAND test_types)

add_subdirectory(ops)
add_subdirectory(layers)
add_subdirectory(transformer)

foreach(path hf/test_hf_loader generation/test_generate text_tokenizers/test_tokenizers)
    get_filename_component(name ${path} NAME)
    add_executable(${name} ${path}.cpp)
    target_link_libraries(${name} PRIVATE transformers_lite GTest::gtest_main)
    add_test(NAME ${name} COMMAND ${name})
endforeach()
