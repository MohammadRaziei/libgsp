# Tests CMakeLists.txt
enable_testing()
set(GSP_TESTS_DIR ${PROJECT_SOURCE_DIR}/tests)

# Add GoogleTest if not already included
if(NOT TARGET gtest AND NOT TARGET GTest::gtest)
    set(INSTALL_GTEST OFF CACHE BOOL "" FORCE)
    set(BUILD_GMOCK  OFF CACHE BOOL "" FORCE)
    set(gtest_force_shared_crt ON CACHE BOOL "" FORCE)
    add_subdirectory("${GSP_TESTS_DIR}/third_party/googletest")
    set_target_properties(gtest gtest_main PROPERTIES
            RUNTIME_OUTPUT_DIRECTORY  "${CMAKE_BINARY_DIR}"
            LIBRARY_OUTPUT_DIRECTORY  "${CMAKE_BINARY_DIR}"
            ARCHIVE_OUTPUT_DIRECTORY  "${CMAKE_BINARY_DIR}"
    )
endif()

# C++ tests
file(GLOB TEST_SOURCES ${GSP_TESTS_DIR}/cpp/test_*.cpp)

if (TEST_SOURCES)
    add_executable(gsp_tests ${TEST_SOURCES})
    target_link_libraries(gsp_tests PRIVATE gsp gtest gtest_main pthread)
    gsp_copy_runtime_dlls(gsp_tests)
    target_include_directories(gsp_tests PRIVATE "${GSP_TESTS_DIR}/cpp")
    target_include_directories(gsp_tests PRIVATE src/third_party/tomlplusplus/include)
    target_include_directories(gsp_tests PRIVATE src/third_party/bin2text/include)   # test_base64.cpp tests the vendored base64.h directly

    add_test(NAME gsp_tests COMMAND gsp_tests)

#    include(GoogleTest)
#    gtest_discover_tests(gsp_tests)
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
