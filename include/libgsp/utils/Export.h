#ifndef LIBGSP_EXPORT_H
#define LIBGSP_EXPORT_H
#pragma once

// GSP_API marks what the libgsp shared library exports: classes and non-inline functions.
//
//   building the shared library      GSP_BUILDING_LIBRARY is defined: dllexport on Windows,
//                                    default visibility elsewhere
//   using the shared library         dllimport on Windows, default visibility elsewhere
//   static library / sources compiled straight into a target
//                                    GSP_STATIC_DEFINE is defined: GSP_API is empty
//
// (Adapted from libstb's stb/export.hpp.)
#if defined(GSP_STATIC_DEFINE)
#define GSP_API
#elif defined(_WIN32) || defined(__CYGWIN__)
#if defined(GSP_BUILDING_LIBRARY)
#define GSP_API __declspec(dllexport)
#else
#define GSP_API __declspec(dllimport)
#endif
#elif defined(__GNUC__) || defined(__clang__)
#define GSP_API __attribute__((visibility("default")))
#else
#define GSP_API
#endif

// GSP_MIN and GSP_MAX: std::min and std::max without the Windows trap (<windows.h> defines min and max as
// macros, which breaks `std::min(a, b)` and `std::numeric_limits<T>::max()` in code that includes it).
#ifndef GSP_MIN
#define GSP_MIN(a, b) (((b) < (a)) ? (b) : (a))
#endif
#ifndef GSP_MAX
#define GSP_MAX(a, b) (((a) < (b)) ? (b) : (a))
#endif

#endif  // LIBGSP_EXPORT_H
