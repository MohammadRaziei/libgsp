cmake_minimum_required(VERSION 3.21...3.31)  # 3.21: RPATH_SET in the installed SDK; the range sets newer policies (CMP0177) to NEW


list(APPEND CMAKE_MODULE_PATH "${CMAKE_CURRENT_LIST_DIR}/cmake")
include(PyProject)

project(${PyProject_NAME} LANGUAGES CXX VERSION ${PyProject_VERSION})
message(STATUS "Project: ${PROJECT_NAME}@v${PROJECT_VERSION}")

include(Startup)


option(GSP_BUILD_SHARED_LIBS "Build libgsp as a shared library (one copy of its registries per process; the Python modules need it)" ON)
option(GSP_BUILD_PYTHON "Build the Python modules" OFF)
option(GSP_BUILD_MEX "Build the MATLAB mex file" OFF)
option(GSP_BUILD_TESTS "Build the tests" ${PROJECT_IS_TOP_LEVEL})
option(GSP_BUILD_EXAMPLES "Build the examples" ${PROJECT_IS_TOP_LEVEL})
option(GSP_BUILD_BENCHMARKS "Build the benchmarks" OFF)
option(GSP_ENABLE_UML "Generate the UML diagrams (needs clang-uml)" OFF)

# Every Python module links libgsp: a static libgsp would be copied into each of them, and with it the registries (FigureManager,
# GspInfo) that must exist once per process.
if((GSP_BUILD_PYTHON OR DEFINED SKBUILD) AND NOT GSP_BUILD_SHARED_LIBS)
    message(FATAL_ERROR "The Python modules need GSP_BUILD_SHARED_LIBS=ON")
endif()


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


# ---- native dependency: httpp -------------------------------------------------------------------
# Declared in pyproject.toml ([tool.connective.deps.*]) and resolved by connective. The resolver and the settings are vendored
# (`connective vendor --deps --root . cmake/vendor`, run it again after a change of [tool.connective] or of connective.lock:
# `connective vendor --check --deps --root . cmake/vendor`), so a C++ build needs no Python (connective.lock is read). Where a dependency comes from:
#   python   its wheel (the libgsp wheel depends on the httpp wheel at run time):
#            headers, libraries and the CMake package from `<package>/sdk`. `auto` tries it first when an interpreter is found.
#   fetch    git clone of the tag that fits the version range, built here.
# -DCONNECTIVE_DEPS_PROVIDER_HTTPP=fetch|python|uv|pip|system forces one;
# -DFETCHCONTENT_SOURCE_DIR_<DEP>=<checkout> makes `fetch` use a local checkout (a change tried together with libgsp);
# -DCONNECTIVE_DEPS_OFFLINE=ON installs and fetches nothing. The tags that passed the tests are recorded in connective.lock
# (target connective_deps_record).
include("${CMAKE_CURRENT_SOURCE_DIR}/cmake/vendor/connective/ConnectiveDeps.cmake")
# connective::connective: the C++ dispatch helpers of connective (header-only; one Python name for a function on both graph kinds)
include("${CMAKE_CURRENT_SOURCE_DIR}/cmake/vendor/connective/connective-config.cmake")
connective_deps_load(ROOT "${CMAKE_CURRENT_SOURCE_DIR}")
connective_resolve_dep(httpp)
if(PROJECT_IS_TOP_LEVEL)
    connective_deps_record_target()   # no `connective_deps_record` target in the parent's build when embedded
endif()

# One registry per process: httpp (the loggers) must be a shared library, a static copy per module would split them.
foreach(_gsp_dep_target IN ITEMS httpp::httpp_utils)
    get_target_property(_gsp_dep_type ${_gsp_dep_target} TYPE)
    if(NOT _gsp_dep_type STREQUAL "SHARED_LIBRARY")
        message(FATAL_ERROR "libgsp requires ${_gsp_dep_target} as a shared library, got: ${_gsp_dep_type}")
    endif()
endforeach()
message(STATUS "libgsp: httpp ${CONNECTIVE_DEP_HTTPP_VERSION} (${CONNECTIVE_DEP_HTTPP_PROVIDER})")

include(GNUInstallDirs)
if(APPLE)
    set(_gsp_origin "@loader_path")
else()
    set(_gsp_origin "$ORIGIN")
endif()

# Where the SDK (libgsp, headers, CMake package) is installed. A normal install: the usual prefix layout. A wheel (scikit-build-core
# installs below the site-packages root): libgsp/sdk, like the httpp wheel. The shared library is always installed
# in a wheel (the Python modules need it); the headers and the CMake package only with GSP_WHEEL_SDK.
option(GSP_WHEEL_SDK "Wheel only: ship the C++ SDK (headers, CMake package) in libgsp/sdk, a few MB more" ON)
if(SKBUILD)
    set(GSP_SDK_INCLUDEDIR "libgsp/sdk/include")
    set(GSP_SDK_LIBDIR "libgsp/sdk/lib")     # not CMAKE_INSTALL_LIBDIR: lib64 on some distributions
    set(GSP_SDK_BINDIR "libgsp/sdk/bin")
    set(GSP_SDK_CMAKEDIR "libgsp/sdk/lib/cmake/libgsp")
else()
    set(GSP_SDK_INCLUDEDIR "${CMAKE_INSTALL_INCLUDEDIR}")
    set(GSP_SDK_LIBDIR "${CMAKE_INSTALL_LIBDIR}")
    set(GSP_SDK_BINDIR "${CMAKE_INSTALL_BINDIR}")
    set(GSP_SDK_CMAKEDIR "${CMAKE_INSTALL_DATADIR}/cmake/libgsp")
endif()
# Only the top-level project installs by default, so that embedding libgsp (FetchContent/add_subdirectory) doesn't change the
# parent project's install tree.
set(_gsp_install_default ${PROJECT_IS_TOP_LEVEL})
if(SKBUILD AND NOT GSP_WHEEL_SDK)
    set(_gsp_install_default OFF)
endif()
option(GSP_INSTALL "Install libgsp, its headers and the CMake package (libgspConfig.cmake, libgsp::libgsp)" ${_gsp_install_default})

# Eigen and Spectra (headers only) are used by the public headers: exported with libgsp, so that an installed libgsp brings the
# copies it was built with.
add_library(gsp_eigen INTERFACE)
set_target_properties(gsp_eigen PROPERTIES EXPORT_NAME eigen)
add_library(libgsp::eigen ALIAS gsp_eigen)
target_include_directories(gsp_eigen SYSTEM INTERFACE
        $<BUILD_INTERFACE:${PROJECT_SOURCE_DIR}/src/third_party/eigen>
        $<BUILD_INTERFACE:${PROJECT_SOURCE_DIR}/src/third_party/spectra/include>
        $<INSTALL_INTERFACE:${GSP_SDK_INCLUDEDIR}/libgsp/third_party/eigen>
        $<INSTALL_INTERFACE:${GSP_SDK_INCLUDEDIR}/libgsp/third_party/spectra>
)


include(EmbedTemplate)

file(GLOB GSP_SOURCES src/sources/*.cpp)
if(GSP_BUILD_SHARED_LIBS)
    set(_gsp_library_type SHARED)
else()
    set(_gsp_library_type STATIC)
endif()
add_library(gsp ${_gsp_library_type} ${GSP_SOURCES} ${GENERATED_TEMPLATE_HEADERS})
add_library(libgsp::libgsp ALIAS gsp)
set_target_properties(gsp PROPERTIES EXPORT_NAME libgsp)
target_include_directories(gsp PRIVATE ${GENERATED_TEMPLATE_HEADERS_DIR})

# GSP_API (libgsp/utils/Export.h): dllexport while building the shared library, empty for a static one
if(GSP_BUILD_SHARED_LIBS)
    target_compile_definitions(gsp PRIVATE GSP_BUILDING_LIBRARY)
else()
    target_compile_definitions(gsp PUBLIC GSP_STATIC_DEFINE)
endif()

target_include_directories(gsp
        PUBLIC $<BUILD_INTERFACE:${PROJECT_SOURCE_DIR}/include> $<INSTALL_INTERFACE:${GSP_SDK_INCLUDEDIR}>
        PRIVATE ${PROJECT_SOURCE_DIR}/src/sources
)
# nanoflann and mustache (header only) are used by public headers (learning/Distance.h, render.h) and installed with them
target_include_directories(gsp PUBLIC
        $<BUILD_INTERFACE:${PROJECT_SOURCE_DIR}/src/third_party/mustache>
        $<BUILD_INTERFACE:${PROJECT_SOURCE_DIR}/src/third_party/nanoflann/include>
        $<INSTALL_INTERFACE:${GSP_SDK_INCLUDEDIR}/libgsp/third_party>
)
target_include_directories(gsp PRIVATE src/third_party/tomlplusplus/include)
# logging and the figure server: httpp is a shared library, see above. The shared libraries themselves (httpp::httpp_core, httpp::httpp_utils),
# not the short wrappers httpp::core / httpp::utils: an installed libgsp finds only the former in the httpp package it installs with it. Its headers
# are used by the public headers.
target_link_libraries(gsp PUBLIC httpp::httpp_core httpp::httpp_utils)
target_compile_definitions(gsp PRIVATE PUGIXML_HEADER_ONLY)
target_include_directories(gsp PRIVATE src/third_party/pugixml/src)
target_link_libraries(gsp PUBLIC gsp_eigen)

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



# ---- install: libgsp, the SDK and the CMake package ---------------------------------------------------------------------------------
# libgsp.so beside the httpp libraries (installed with it, see below), found through $ORIGIN. In a wheel the runpath reaches
# the httpp wheel (set with the Python modules below).
if(NOT SKBUILD)
    set_target_properties(gsp PROPERTIES INSTALL_RPATH "${_gsp_origin}")
endif()
if(GSP_INSTALL)
    set(_gsp_export EXPORT libgspTargets)
else()
    set(_gsp_export "")
endif()
if(GSP_INSTALL OR SKBUILD)
    install(TARGETS gsp ${_gsp_export}
        LIBRARY DESTINATION ${GSP_SDK_LIBDIR}
        RUNTIME DESTINATION ${GSP_SDK_BINDIR}
        ARCHIVE DESTINATION ${GSP_SDK_LIBDIR})
endif()
if(GSP_INSTALL)
    include(CMakePackageConfigHelpers)
    set(_gsp_third_party ${GSP_SDK_INCLUDEDIR}/libgsp/third_party)
    install(DIRECTORY include/ DESTINATION ${GSP_SDK_INCLUDEDIR})
    install(FILES src/third_party/mustache/mustache.hpp src/third_party/nanoflann/include/nanoflann.hpp DESTINATION ${_gsp_third_party})
    install(DIRECTORY src/third_party/eigen/Eigen DESTINATION ${_gsp_third_party}/eigen)
    install(DIRECTORY src/third_party/eigen/unsupported/Eigen DESTINATION ${_gsp_third_party}/eigen/unsupported)
    install(DIRECTORY src/third_party/spectra/include/Spectra DESTINATION ${_gsp_third_party}/spectra)
    # the licenses that go with the headers that are copied
    install(FILES src/third_party/eigen/COPYING.MPL2 DESTINATION ${_gsp_third_party}/eigen)
    install(FILES src/third_party/spectra/LICENSE DESTINATION ${_gsp_third_party}/spectra)
    install(FILES src/third_party/mustache/LICENSE DESTINATION ${_gsp_third_party} RENAME mustache.LICENSE)
    install(FILES src/third_party/nanoflann/COPYING DESTINATION ${_gsp_third_party} RENAME nanoflann.COPYING)
    install(TARGETS gsp_eigen EXPORT libgspTargets)

    # The installation holds httpp too, so that find_package(libgsp) from the prefix finds them. `fetch`: they are built in
    # this tree and their own install() rules join ours. python/uv/pip: the SDK of their wheels (site-packages/<pkg>/sdk) is copied
    # below the prefix, so the installed binaries do not point into the environment of the build. system: they stay where they are
    # installed. A wheel (SKBUILD) does not take them along: it depends on their wheels.
    if(NOT SKBUILD)
        connective_install_dep(httpp SDK)
    endif()
    set(GSP_INSTALL_CMAKEDIR "${GSP_SDK_CMAKEDIR}" CACHE STRING
        "Where libgspConfig.cmake is installed (relative to the install prefix)")
    set(GSP_IN_WHEEL OFF)
    if(SKBUILD)
        set(GSP_IN_WHEEL ON)   # libgspConfig.cmake then looks for httpp in the wheel beside this package
    endif()
    install(EXPORT libgspTargets
        FILE libgspTargets.cmake
        NAMESPACE libgsp::
        DESTINATION "${GSP_INSTALL_CMAKEDIR}")
    configure_package_config_file(
        "${PROJECT_SOURCE_DIR}/cmake/libgspConfig.cmake.in"
        "${PROJECT_BINARY_DIR}/libgspConfig.cmake"
        INSTALL_DESTINATION "${GSP_INSTALL_CMAKEDIR}")
    # 0.x: the API is not frozen yet, so only the same minor version is considered compatible.
    write_basic_package_version_file(
        "${PROJECT_BINARY_DIR}/libgspConfigVersion.cmake"
        VERSION ${PROJECT_VERSION}
        COMPATIBILITY SameMinorVersion)
    install(FILES
        "${PROJECT_BINARY_DIR}/libgspConfig.cmake"
        "${PROJECT_BINARY_DIR}/libgspConfigVersion.cmake"
        DESTINATION "${GSP_INSTALL_CMAKEDIR}")
endif()

find_package(Python3 REQUIRED COMPONENTS Interpreter)

if(DEFINED SKBUILD)
    set(PYTHON_PROJECT_NAME "${SKBUILD_PROJECT_NAME}")
    message(STATUS "The `pip install` is detected")
elseif(GSP_BUILD_PYTHON)
    set(PYTHON_PROJECT_NAME "${CMAKE_BINARY_DIR}")
    # install what is missing of [build-system].requires and of these extras of pyproject.toml
    set(GSP_DEV_EXTRAS "test" CACHE STRING "Extras of pyproject.toml that a development build installs (test;browser)")
    set(_gsp_post_install)
    if("browser" IN_LIST GSP_DEV_EXTRAS)
        set(_gsp_post_install POST_INSTALL playwright install chromium)
    endif()
    connective_python_setup(PYTHON "${Python3_EXECUTABLE}" EXTRAS ${GSP_DEV_EXTRAS} ${_gsp_post_install})

    execute_process(
        COMMAND "${Python3_EXECUTABLE}" -m nanobind --cmake_dir
        OUTPUT_STRIP_TRAILING_WHITESPACE OUTPUT_VARIABLE NB_DIR)

    message(STATUS "Found NanoBind at ${NB_DIR}")
    list(APPEND CMAKE_PREFIX_PATH "${NB_DIR}")

    #    list(APPEND CMAKE_PREFIX_PATH "${NB_DIR}/cmake")
    #    add_subdirectory(${NB_DIR})
endif()



if(DEFINED PYTHON_PROJECT_NAME)
    # Try to import all Python components potentially needed by nanobind
    #set(Python3_FIND_STRATEGY LOCATION)
    # the interpreter found above (where the requirements were installed), not another one on the PATH
    if(NOT DEFINED Python_EXECUTABLE)
        set(Python_EXECUTABLE "${Python3_EXECUTABLE}")
    endif()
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

        # common/: what the modules share (the kinds of connective, how buffers and lists are read)
        target_include_directories(${NB_MODULE} PRIVATE include src/sources src/bindings/python/common)
        target_link_libraries(${NB_MODULE} PRIVATE libgsp::libgsp connective::connective)
        target_compile_definitions(${NB_MODULE}  PRIVATE NB_MODULE_NAME=${NB_MODULE})
    endforeach()

    # httpp is a shared library that its wheel provides (a dependency of the libgsp wheel), libgsp is the shared library
    # of this wheel (libgsp/sdk/lib): the modules find both through an rpath, Windows (no rpath) through connective_runtime, which
    # libgsp/__init__.py imports first. A development build in the build tree finds them where they were linked from.
    set(_gsp_module_rpath "${_gsp_origin}/sdk/lib;${_gsp_origin}/../httpp/sdk/lib")
    foreach(_core IN LISTS PYTHON_BIND_MODULES)
        set_target_properties(${_core} PROPERTIES
            INSTALL_RPATH "${_gsp_module_rpath}"
            BUILD_RPATH "$<TARGET_FILE_DIR:httpp::httpp_utils>")
    endforeach()

    if(DEFINED SKBUILD)
    connective_package(${PYTHON_PROJECT_NAME})   # libgsp/connective_runtime/__init__.py (+ bundle.json)
    install(TARGETS ${PYTHON_BIND_MODULES}
            CONFIGURATIONS Release
            LIBRARY DESTINATION
            ${PYTHON_PROJECT_NAME})
    # libgsp itself is installed in <package>/sdk/{lib,bin} (see the install section). Its own runpath reaches the httpp
    # wheel (libgsp/sdk/lib -> site-packages: three levels up).
    set_target_properties(gsp PROPERTIES
        INSTALL_RPATH "${_gsp_origin}/../../../httpp/sdk/lib")
    # `libgsp py --cmake-dir`: a module next to the package, not in it, so that starting it does not import the package (and httpp).
    install(FILES ${PROJECT_SOURCE_DIR}/src/libgsp_cli.py DESTINATION .)
    else()
    file(COPY ${PROJECT_SOURCE_DIR}/src/libgsp_cli.py DESTINATION ${PYTHON_PROJECT_NAME})
    file(COPY ${PROJECT_SOURCE_DIR}/src/${PROJECT_NAME} DESTINATION ${PYTHON_PROJECT_NAME})

    foreach(_core IN LISTS PYTHON_BIND_MODULES)
        set_target_properties(${_core} PROPERTIES LIBRARY_OUTPUT_DIRECTORY $<1:${PYTHON_PROJECT_NAME}/${PROJECT_NAME}>)
        # Windows has no rpath: put gsp.dll and the httpp DLLs beside the modules (_about links none)
        if(NOT _core STREQUAL "_about")
            gsp_copy_runtime_dlls(${_core})
        endif()
    endforeach()
    endif()
endif()

if(DEFINED SKBUILD)
    RETURN()
endif()



if(GSP_BUILD_EXAMPLES)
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

    # `cmake --build <dir> --target demo_figures` serves the Python sample with the modules of this build
    if(GSP_BUILD_PYTHON AND TARGET graph)
        add_custom_target(demo_figures
                COMMAND ${CMAKE_COMMAND} -E env PYTHONPATH=${CMAKE_BINARY_DIR}
                        ${Python_EXECUTABLE} ${PROJECT_SOURCE_DIR}/examples/samples/python/demo_figures.py
                DEPENDS graph
                USES_TERMINAL VERBATIM)
    endif()

endif()

if(GSP_BUILD_TESTS)
    message(STATUS "Building tests")
    include(GSPTests)
endif()







set(UML_DIAGRAM "core_class" CACHE STRING "clang-uml diagram name" FORCE)
set(UML_GENERATOR "plantuml" CACHE STRING "plantuml | mermaid | json" FORCE)
set(UML_TU "${CMAKE_SOURCE_DIR}/tools/uml/uml_tu.cpp"
        CACHE FILEPATH "A TU present in compile_commands.json" FORCE)

set(UML_FORMAT "svg" CACHE STRING "UML output format (svg, png, pdf)" FORCE)
set_property(CACHE UML_FORMAT PROPERTY STRINGS svg png pdf)


if(GSP_ENABLE_UML)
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

if(GSP_BUILD_BENCHMARKS)
    foreach(bench bench_edge_iteration bench_graph_io bench_learn_graph)
        add_executable(${bench} benchmarks/${bench}.cpp)
        target_link_libraries(${bench} PRIVATE gsp)
        target_compile_options(${bench} PRIVATE ${GSP_EIGEN_WARNING_FLAGS})
    endforeach()
endif()
