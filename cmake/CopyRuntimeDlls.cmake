# gsp_copy_runtime_dlls(<executable>)
#
# Windows has no rpath: a program finds a DLL in its own folder, in the system folders, or on PATH, and nowhere else.
# libgsp is a shared library by default (BUILD_SHARED_LIBS=ON), built into another folder than the examples and tests, so
# without this they cannot start (and on a machine that shows the loader's error dialog they wait for somebody to click it).
# After the link, the DLLs the program depends on (gsp and the shared libraries it needs) are copied next to it.
# Nothing happens on other platforms, where rpath does the job, for a static build (BUILD_SHARED_LIBS=OFF), or with a CMake
# older than 3.21 (it has no $<TARGET_RUNTIME_DLLS:...>).
#
# Origin: copied from MohammadRaziei/httpp (cmake/CopyRuntimeDlls.cmake). Only used on Windows, so it has not been run here on Linux.
#
# Usage:
#   include(CopyRuntimeDlls)
#   gsp_copy_runtime_dlls(my_example)
include_guard(GLOBAL)

function(gsp_copy_runtime_dlls target)
    if(WIN32 AND BUILD_SHARED_LIBS AND NOT CMAKE_VERSION VERSION_LESS 3.21)
        add_custom_command(TARGET ${target} POST_BUILD
            COMMAND ${CMAKE_COMMAND} -E copy_if_different $<TARGET_RUNTIME_DLLS:${target}> $<TARGET_FILE_DIR:${target}>
            COMMAND_EXPAND_LISTS)
    endif()
endfunction()
