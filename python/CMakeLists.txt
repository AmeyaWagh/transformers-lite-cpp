include(FetchContent)

set(PYBIND11_FINDPYTHON ON)
find_package(Python 3.9 REQUIRED COMPONENTS Interpreter Development.Module)

FetchContent_Declare(
    pybind11
    GIT_REPOSITORY https://github.com/pybind/pybind11.git
    GIT_TAG v3.0.4
)
FetchContent_MakeAvailable(pybind11)

# The target name differs from the module name because the library target is already called transformers_lite.
pybind11_add_module(transformers_lite_python bindings.cpp)
set_target_properties(transformers_lite_python PROPERTIES OUTPUT_NAME transformers_lite)
target_link_libraries(transformers_lite_python PRIVATE transformers_lite)

# Only used when building the Python package (see pyproject.toml).
if(SKBUILD)
    install(TARGETS transformers_lite_python LIBRARY DESTINATION .)
endif()

add_test(NAME test_python
    COMMAND ${Python_EXECUTABLE} -m pytest -p no:cacheprovider ${CMAKE_CURRENT_SOURCE_DIR}/tests
)
set_tests_properties(test_python PROPERTIES
    ENVIRONMENT "PYTHONPATH=$<TARGET_FILE_DIR:transformers_lite_python>;PYTHONDONTWRITEBYTECODE=1"
)
