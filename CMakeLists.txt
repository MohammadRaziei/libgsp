cmake_minimum_required(VERSION 3.16)


list(APPEND CMAKE_MODULE_PATH "${CMAKE_CURRENT_LIST_DIR}/cmake")
include(PyProject)

project(${PyProject_NAME} LANGUAGES CXX VERSION ${PyProject_VERSION})
message(STATUS "Project: ${PROJECT_NAME}@v${PROJECT_VERSION}")

include(Startup)


option(BUILD_PYTHON_BINDINGS "export python module" OFF)
option(BUILD_MEX_BINDINGS "export matlab mex file" OFF)
option(BUILD_SHARED_LIBS "Build shared libraries" ON)
option(BUILD_TESTING "Build tests" ${PROJECT_IS_TOP_LEVEL})
option(BUILD_EXAMPLES "Build examples" ON)
option(BUILD_BENCHMARKS "Build benchmarks" OFF)
option(CMAKE_BUILD_TYPE "Set build type" "Release")



set(CMAKE_CXX_STANDARD 17 CACHE STRING "C++ version selection")
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

set(CMAKE_CXX_FLAGS_RELEASE "${CMAKE_CXX_FLAGS_RELEASE}" CACHE STRING "" FORCE)
set(CMAKE_CXX_FLAGS_DEBUG "${CMAKE_CXX_FLAGS_DEBUG}" CACHE STRING "" FORCE)
set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS}" CACHE STRING "" FORCE)


include(Optimize)
include(CopyRuntimeDlls)
gsp_set_default_optimizations()


# Try to import all Python components potentially needed by nanobind

# find_package(Python3 REQUIRED COMPONENTS Interpreter)


# ---- httpp: logging + HTTP server, linked DYNAMICALLY ---------------------------------------
# Declared in pyproject.toml ([tool.polybind.deps.httpp]) and resolved by polybind (`pip install polybind`; scikit-build-core
# installs it from [build-system].requires). Where httpp comes from (same rules as novasvg/libstb):
#   python   the httpp wheel (the one the libgsp wheel depends on at run time): `python -m httpp py --cmake-dir`. `auto` tries it first.
#   fetch    git clone of the tag that fits the version range, built here as a shared library.
# -DPOLYBIND_DEPS_PROVIDER_HTTPP=fetch|python|uv|pip|system forces one; -DFETCHCONTENT_SOURCE_DIR_HTTPP=<checkout> uses a local httpp.
find_package(Python COMPONENTS Interpreter REQUIRED)
execute_process(COMMAND "${Python_EXECUTABLE}" -m polybind cmake-dir
    OUTPUT_VARIABLE _gsp_polybind_dir OUTPUT_STRIP_TRAILING_WHITESPACE RESULT_VARIABLE _gsp_polybind_rc ERROR_QUIET)
if(NOT _gsp_polybind_rc EQUAL 0)
    message(FATAL_ERROR "libgsp resolves httpp with polybind, which ${Python_EXECUTABLE} does not have: "
                        "pip install polybind (or pass -DPython_EXECUTABLE=<an interpreter that has it>)")
endif()
include("${_gsp_polybind_dir}/PolybindDeps.cmake")
# polybind::polybind: the C++ dispatch helpers of polybind (header-only; one Python name for a function on both graph kinds)
find_package(polybind CONFIG REQUIRED PATHS "${_gsp_polybind_dir}" NO_DEFAULT_PATH)
if(NOT POLYBIND_DEPS_PYTHON)
    set(POLYBIND_DEPS_PYTHON "${Python_EXECUTABLE}" CACHE FILEPATH "Python interpreter of the python providers" FORCE)
endif()
polybind_deps_load(ROOT "${CMAKE_CURRENT_SOURCE_DIR}")
polybind_resolve_dep(httpp)
if(PROJECT_IS_TOP_LEVEL)
    polybind_deps_record_target()
endif()

# One logger registry per process: httpp_utils must be shared (a static copy per module would split it)
get_target_property(_gsp_httpp_type httpp::httpp_utils TYPE)
if(NOT _gsp_httpp_type STREQUAL "SHARED_LIBRARY")
    message(FATAL_ERROR "libgsp requires httpp as a shared library, got: ${_gsp_httpp_type}")
endif()
message(STATUS "libgsp: httpp ${POLYBIND_DEP_HTTPP_VERSION} (${POLYBIND_DEP_HTTPP_PROVIDER})")

add_library(eigen INTERFACE)
target_include_directories(eigen SYSTEM INTERFACE
        ${PROJECT_SOURCE_DIR}/src/third_party/eigen
        ${PROJECT_SOURCE_DIR}/src/third_party/spectra/include
)


include(EmbedTemplate)

file(GLOB GSP_SOURCES src/sources/*.cpp)
add_library(gsp ${GSP_SOURCES} ${GENERATED_TEMPLATE_HEADERS})
add_library(libgsp::libgsp ALIAS gsp)
target_include_directories(gsp PRIVATE ${GENERATED_TEMPLATE_HEADERS_DIR})

# GSP_API (libgsp/utils/Export.h): dllexport while building the shared library, empty for a static one
if(BUILD_SHARED_LIBS)
    target_compile_definitions(gsp PRIVATE GSP_BUILDING_LIBRARY)
else()
    target_compile_definitions(gsp PUBLIC GSP_STATIC_DEFINE)
endif()

target_include_directories(gsp
        PUBLIC ${PROJECT_SOURCE_DIR}/include
        PRIVATE ${PROJECT_SOURCE_DIR}/src/sources
)
target_include_directories(gsp PUBLIC src/third_party/bin2text/include)
target_include_directories(gsp PUBLIC src/third_party/mustache)
target_include_directories(gsp PUBLIC src/third_party/nanoflann/include)
target_include_directories(gsp PRIVATE src/third_party/tomlplusplus/include)
# logging (httpp::logging) and the figure server (httpp::server): httpp is a shared library, see above
target_link_libraries(gsp PUBLIC httpp::core httpp::utils)
target_compile_definitions(gsp PRIVATE PUGIXML_HEADER_ONLY)
target_include_directories(gsp PRIVATE src/third_party/pugixml/src)
target_link_libraries(gsp PUBLIC eigen)

# GCC 15 reports a false positive (-Wstringop-overflow) inside Eigen's
# SparseMatrix::operator= wherever Eigen headers are instantiated, so the same
# flags are applied to every target that instantiates them (gsp + examples)
option(GSP_SUPPRESS_EIGEN_WARNINGS "Pass -Wno-stringop-overflow to targets that instantiate Eigen" ON)
if(GSP_SUPPRESS_EIGEN_WARNINGS)
    set(GSP_EIGEN_WARNING_FLAGS
        $<$<CXX_COMPILER_ID:GNU>:-Wno-stringop-overflow>
        $<$<CXX_COMPILER_ID:Clang>:-Wno-stringop-overflow>
    )
else()
    set(GSP_EIGEN_WARNING_FLAGS "")
endif()
target_compile_options(gsp PRIVATE ${GSP_EIGEN_WARNING_FLAGS})



find_package(Python3 REQUIRED COMPONENTS Interpreter)

if(DEFINED SKBUILD)
    set(PYTHON_PROJECT_NAME "${SKBUILD_PROJECT_NAME}")
    message(STATUS "The `pip install` is detected")
elseif(BUILD_PYTHON_BINDINGS)
    set(PYTHON_PROJECT_NAME "${CMAKE_BINARY_DIR}")
    if(NOT PYTHON_REQUIREMENT_INSTALLED)
        execute_process(
                COMMAND "${Python3_EXECUTABLE}" -m pip install
                    nanobind ninja pytest # build requirements
                OUTPUT_QUIET
        )
        set(PYTHON_REQUIREMENT_INSTALLED TRUE CACHE INTERNAL "Python requirements installed")
    endif()

    execute_process(
        COMMAND "${Python3_EXECUTABLE}" -m nanobind --cmake_dir
        OUTPUT_STRIP_TRAILING_WHITESPACE OUTPUT_VARIABLE NB_DIR)

    message(STATUS "Found NanoBind at ${NB_DIR}")
    list(APPEND CMAKE_PREFIX_PATH "${NB_DIR}")

#    set(NB_DIR ${PROJECT_SOURCE_DIR}/src/third_party/nanobind)
    #    list(APPEND CMAKE_PREFIX_PATH "${NB_DIR}/cmake")
    #    add_subdirectory(${NB_DIR})
endif()



if(DEFINED PYTHON_PROJECT_NAME)
    # Try to import all Python components potentially needed by nanobind
    #set(Python3_FIND_STRATEGY LOCATION)
    find_package(Python 3.8
            REQUIRED COMPONENTS Interpreter Development.Module
            OPTIONAL_COMPONENTS Development.SABIModule)
    # Import nanobind through CMake's find_package mechanism
    message(STATUS "config nanobind python")
    find_package(nanobind CONFIG REQUIRED)


    set(NB_MODULE _about)
    nanobind_add_module(${NB_MODULE} STABLE_ABI NB_STATIC ${PROJECT_SOURCE_DIR}/src/bindings/python/about.cpp)
    target_compile_definitions(${NB_MODULE} PRIVATE
            VERSION_INFO=${PyProject_VERSION_COMPLETE}
            NB_MODULE_NAME=${NB_MODULE})

    file(GLOB PYTHON_BIND_MODULES_PATH ${PROJECT_SOURCE_DIR}/src/bindings/python/bind_*)
    set(PYTHON_BIND_MODULES "${NB_MODULE}")
    foreach(NB_MODULE_PATH IN LISTS PYTHON_BIND_MODULES_PATH)
        get_filename_component(NB_MODULE ${NB_MODULE_PATH} NAME)
        string(REGEX REPLACE "bind_(.*)" "\\1" NB_MODULE ${NB_MODULE})
        list(APPEND PYTHON_BIND_MODULES ${NB_MODULE})
        file(GLOB NB_MODULE_SOURCES ${NB_MODULE_PATH}/*.cpp)

        message(STATUS "Found module: ${NB_MODULE}")

        # Add more commands here to process each directory as needed

        # We are now ready to compile the actual extension module
        nanobind_add_module(
            # Name of the extension
            ${NB_MODULE}

            # Target the stable ABI for Python 3.12+, which reduces
            # the number of binary wheels that must be built. This
            # does nothing on older Python versions
            STABLE_ABI

            # Build libnanobind statically and merge it into the
            # extension (which itself remains a shared library)
            #
            # If your project builds multiple extensions, you can
            # replace this flag by NB_SHARED to conserve space by
            # reusing a shared libnanobind across libraries
            NB_STATIC

            # Source code goes here
            ${NB_MODULE_SOURCES}
        )

        # common/: what the modules share (the kinds of polybind, how buffers and lists are read)
        target_include_directories(${NB_MODULE} PRIVATE include src/sources src/bindings/python/common)
        target_link_libraries(${NB_MODULE} PRIVATE libgsp::libgsp polybind::polybind)
        target_compile_definitions(${NB_MODULE}  PRIVATE NB_MODULE_NAME=${NB_MODULE})
    endforeach()

    # httpp is a shared library that the httpp wheel provides (a dependency of the libgsp wheel): the modules find it through
    # an rpath, Windows (no rpath) through polybind_runtime, which libgsp/__init__.py imports first.
    if(APPLE)
        set(_gsp_httpp_rpath "@loader_path/../httpp/sdk/lib")
    else()
        set(_gsp_httpp_rpath "$ORIGIN/../httpp/sdk/lib")
    endif()
    foreach(_core IN LISTS PYTHON_BIND_MODULES)
        set_target_properties(${_core} PROPERTIES
            INSTALL_RPATH "${_gsp_httpp_rpath}"
            BUILD_RPATH "$<TARGET_FILE_DIR:httpp::httpp_utils>")   # a development build in the build tree
    endforeach()

    if(DEFINED SKBUILD)
    polybind_package(${PYTHON_PROJECT_NAME})   # libgsp/polybind_runtime/__init__.py (+ bundle.json)
    install(TARGETS ${PYTHON_BIND_MODULES}
            CONFIGURATIONS Release
            LIBRARY DESTINATION
            ${PYTHON_PROJECT_NAME})
    else()
    file(COPY ${PROJECT_SOURCE_DIR}/src/${PROJECT_NAME} DESTINATION ${PYTHON_PROJECT_NAME})

    foreach(_core IN LISTS PYTHON_BIND_MODULES)
        set_target_properties(${_core} PROPERTIES LIBRARY_OUTPUT_DIRECTORY ${PYTHON_PROJECT_NAME}/${PROJECT_NAME})
    endforeach()
    endif()
endif()

if(DEFINED SKBUILD)
    RETURN()
endif()



if (BUILD_EXAMPLES)
    message(STATUS "Building examples")

    # Add an example executable
    add_executable(example examples/samples/cpp/main.cpp)
    target_link_libraries(example PUBLIC libgsp::libgsp)
    target_compile_options(example PRIVATE ${GSP_EIGEN_WARNING_FLAGS})
    gsp_copy_runtime_dlls(example)

    add_executable(matrix examples/samples/cpp/matrix.cpp)
    target_link_libraries(matrix PUBLIC libgsp::libgsp)
    target_compile_options(matrix PRIVATE ${GSP_EIGEN_WARNING_FLAGS})
    gsp_copy_runtime_dlls(matrix)




    file(GLOB SAMPLES_SOURCES ${PROJECT_SOURCE_DIR}/examples/samples/cpp/sample*.cpp)
    foreach(SAMPLE_SOURCE IN LISTS SAMPLES_SOURCES)
        get_filename_component(SAMPLE_NAME ${SAMPLE_SOURCE} NAME)
        #        string(REGEX REPLACE "(sample[0-9]+).*" "\\1" SAMPLE_NAME ${SAMPLE_NAME})
        string(REGEX REPLACE "(sample[0-9]+_.*)\\.cpp" "\\1" SAMPLE_NAME ${SAMPLE_NAME})
        add_executable(${SAMPLE_NAME} ${SAMPLE_SOURCE} )
        target_link_libraries(${SAMPLE_NAME} PRIVATE libgsp::libgsp)
        target_compile_options(${SAMPLE_NAME} PRIVATE ${GSP_EIGEN_WARNING_FLAGS})
        gsp_copy_runtime_dlls(${SAMPLE_NAME})
    endforeach()

endif()

if(BUILD_TESTING)
    message(STATUS "Building tests")
    include(GSPTests)
endif()






option(ENABLE_UML "Enable UML generation" ON)

set(UML_DIAGRAM "core_class" CACHE STRING "clang-uml diagram name" FORCE)
set(UML_GENERATOR "plantuml" CACHE STRING "plantuml | mermaid | json" FORCE)
set(UML_TU "${CMAKE_SOURCE_DIR}/tools/uml/uml_tu.cpp"
        CACHE FILEPATH "A TU present in compile_commands.json" FORCE)

set(UML_FORMAT "svg" CACHE STRING "UML output format (svg, png, pdf)" FORCE)
set_property(CACHE UML_FORMAT PROPERTY STRINGS svg png pdf)


if(ENABLE_UML)
    add_library(uml_tu OBJECT ${UML_TU})
    target_link_libraries(uml_tu PRIVATE libgsp::libgsp)

    find_program(CLANG_UML_EXECUTABLE NAMES clang-uml REQUIRED)

    # Always generate compile_commands.json
    set(CMAKE_EXPORT_COMPILE_COMMANDS ON CACHE BOOL "Export compile_commands.json" FORCE)

    # Paths
    set(UML_CONFIG_TEMPLATE "${CMAKE_SOURCE_DIR}/tools/uml/clang-uml.in.yaml")
    set(UML_CONFIG          "${CMAKE_BINARY_DIR}/.clang-uml")
    set(UML_OUTPUT_DIR      "${CMAKE_BINARY_DIR}/diagrams")
    set(UML_COMPILATION_DATABASE_DIR "${CMAKE_BINARY_DIR}")

    file(MAKE_DIRECTORY "${UML_OUTPUT_DIR}")

    # Generate .clang-uml in build/
    configure_file("${UML_CONFIG_TEMPLATE}" "${UML_CONFIG}" @ONLY)


    set(CLANG_UML_CMD
            "${CLANG_UML_EXECUTABLE}" -v
            -g "${UML_GENERATOR}"
            -c "${UML_CONFIG}"
            -n "${UML_DIAGRAM}"
    )
    # -----------------------
    # PlantUML
    # -----------------------
    if(UML_GENERATOR STREQUAL "plantuml")
        find_program(PLANTUML_EXECUTABLE NAMES plantuml REQUIRED)
        set(UML_INPUT "${UML_OUTPUT_DIR}/${UML_DIAGRAM}.puml")
        set(UML_OUTPUT  "${UML_OUTPUT_DIR}/${UML_DIAGRAM}.${UML_FORMAT}")
        set(RENDER_CMD
                "${PLANTUML_EXECUTABLE}" -v
                "-t${UML_FORMAT}"
                "${UML_INPUT}"
        )
    # -----------------------
    # Mermaid
    # -----------------------
    elseif(UML_GENERATOR STREQUAL "mermaid")
        find_program(MMDC_EXECUTABLE NAMES mmdc REQUIRED)
        set(UML_INPUT "${UML_OUTPUT_DIR}/${UML_DIAGRAM}.mmd")
        set(UML_OUTPUT  "${UML_OUTPUT_DIR}/${UML_DIAGRAM}.${UML_FORMAT}")

        set(RENDER_CMD
                "${MMDC_EXECUTABLE}" -v
                -i "${UML_INPUT}"
                -o "${UML_OUTPUT}"
        )
    # -----------------------
    # Json
    # -----------------------
    elseif(UML_GENERATOR STREQUAL "json")
        set(UML_INPUT  "${UML_OUTPUT_DIR}/${UML_DIAGRAM}.json")
        set(UML_OUTPUT  "${UML_OUTPUT_DIR}/${UML_DIAGRAM}.json")
        set(RENDER_CMD
            "${CMAKE_COMMAND}" -E echo "json is ready!"
        )

    else()
        message(FATAL_ERROR "UML_GENERATOR must be plantuml, mermaid or json")
    endif()

    add_custom_target(uml
            COMMAND ${CLANG_UML_CMD}
            COMMAND ${RENDER_CMD}
            COMMAND "${CMAKE_COMMAND}" -E echo "-- [UML] Output written to: ${UML_OUTPUT}"
            WORKING_DIRECTORY "${UML_OUTPUT_DIR}"
            COMMENT "Generate UML (${UML_DIAGRAM}) with PlantUML (${UML_FORMAT})"
            VERBATIM
    )
    add_dependencies(uml uml_tu)
endif()
