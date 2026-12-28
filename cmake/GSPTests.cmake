# Tests CMakeLists.txt
enable_testing()
set(GSP_TESTS_DIR ${PROJECT_SOURCE_DIR}/tests)

# C++ tests
file(GLOB TEST_SOURCES CONFIGURE_DEPENDS ${GSP_TESTS_DIR}/cpp/test_*.cpp)

if (TEST_SOURCES)
    add_executable(gsp_tests ${TEST_SOURCES} ${GSP_TESTS_DIR}/utest/utest_main.cxx)
    find_package(Threads REQUIRED)
    target_link_libraries(gsp_tests PRIVATE gsp Threads::Threads)
    target_compile_options(gsp_tests PRIVATE ${GSP_EIGEN_WARNING_FLAGS})
    gsp_copy_runtime_dlls(gsp_tests)
    target_include_directories(gsp_tests PRIVATE "${GSP_TESTS_DIR}/cpp" "${GSP_TESTS_DIR}")
    target_include_directories(gsp_tests PRIVATE src/third_party/tomlplusplus/include)

    add_test(NAME gsp_tests COMMAND gsp_tests)
endif()

# Python tests (if any)
if(EXISTS ${GSP_TESTS_DIR}/python AND GSP_BUILD_PYTHON)
    # The package as built (build/libgsp: __init__.py and the extension modules) is what the tests import.
    add_test(NAME python_tests
        COMMAND ${Python_EXECUTABLE} -m pytest -q ${GSP_TESTS_DIR}/python
        WORKING_DIRECTORY ${CMAKE_BINARY_DIR}
    )
    set_tests_properties(python_tests PROPERTIES ENVIRONMENT "PYTHONPATH=${CMAKE_BINARY_DIR}")
endif()

# MATLAB tests (if any)
if(EXISTS ${GSP_TESTS_DIR}/matlab AND BUILD_MEX_BINDINGS)
#    find_package(../tests/matlab)
    if(Matlab_FOUND)
        add_test(NAME matlab_tests
            COMMAND ${Matlab_MAIN_PROGRAM} -sd ..
            -batch "run('${GSP_TESTS_DIR}/matlab/TestMex.m')"
        )
    endif()
endif()
