#ifndef LIBGSP_SIMD_H
#define LIBGSP_SIMD_H
#pragma once

// Which kernel set to run: run-time SIMD backend selection.
//
// Adapted from libstb (stb/image.hpp + src/image/simd.{hpp,cpp}, MIT, Copyright (c) 2023 Mohammad Raziei);
// see NOTICE.md.  Only the dispatch infrastructure is here, no kernels: a hot loop is written once per backend
// and picks one with gsp::detail::current_simd_backend():
//
//   GSP_TARGET_AVX2 static void axpy_avx2(...) { ... }     // compiled for AVX2 even if the build baseline is not
//   static void axpy_portable(...) { ... }                  // plain loop, vectorised for the build baseline
//   static void axpy_scalar(...) __attribute__((optimize("no-tree-vectorize"))) { ... }  // reference
//
//   switch (gsp::detail::current_simd_backend()) {
//   #ifdef GSP_HAVE_AVX2_DISPATCH
//       case gsp::detail::simd_backend::avx2: return axpy_avx2(...);
//   #endif
//       case gsp::detail::simd_backend::vector: return axpy_portable(...);
//       default: return axpy_scalar(...);
//   }
//
// Backends that exist in a build (simd_backends() lists those that also run on this CPU, best first, always
// ending with "scalar"):
//   "avx2"            kernels built with the AVX2 target attribute, picked at run time when the CPU supports them
//                     (x86-64, GCC or Clang). Not listed when the whole build already targets AVX or better
//                     (for example -march=native): then the portable backend below IS that code.
//   "sse2" / "neon" / "avx" / "avx2" / "avx512"
//                     the portable loops vectorised by the compiler for the platform baseline; the name is the
//                     instruction set the build targets
//   "scalar"          the same loops with auto-vectorisation switched off: the plain reference
//
// simd_name() is the backend in use, the first by default. set_simd("avx2") (or any listed name; "auto"
// restores the default) switches, and returns false, changing nothing, for an unknown or unavailable name.
// LIBGSP_SIMD=<name> | auto | off in the environment chooses the initial backend ("off", "0" and "false" mean
// "scalar"); it is meant for diagnosis: a name that is unknown or unavailable falls back to auto and logs one
// warning. Code should use set_simd or simd_scope. Thread-safe.
//
// set_simd changes the backend for the whole process. simd_scope changes it for the calling thread only, for as
// long as the object lives (scopes nest and take precedence over set_simd): other threads are not affected, so
// it is the one to use in a library or a thread pool. "auto" means the best backend. The constructor throws
// std::invalid_argument for an unknown or unavailable name. Create and destroy a scope on the same thread.
// simd_name() reports what the calling thread uses.
//
// Note: cmake/Optimize.cmake can add -march=native and -ffast-math (gsp_enable_optimizations), but it is not applied
// to the libgsp target at the moment, so the default build is plain -O3 for the platform baseline (SSE2 on x86-64):
// exactly the case run-time dispatch is for.  Under -ffast-math, results of different backends would be the same
// algorithm but not bit-identical, and with -march=native the "avx2" backend is not listed separately (see above).

#include <cstddef>
#include <string>
#include <string_view>
#include <vector>

#include "libgsp/utils/Export.h"

// Compile with -DGSP_NO_SIMD_DISPATCH to leave the AVX2 kernels out (they are only built for x86-64 with GCC or
// Clang anyway; arm64 and MSVC builds always use the portable ones).
#if (defined(__GNUC__) || defined(__clang__)) && defined(__x86_64__) && !defined(GSP_NO_SIMD_DISPATCH)
#define GSP_HAVE_AVX2_DISPATCH 1
#define GSP_TARGET_AVX2 __attribute__((target("avx2")))
#endif

namespace gsp {

GSP_API std::vector<std::string> simd_backends();
GSP_API const char* simd_name() noexcept;
GSP_API bool set_simd(std::string_view name) noexcept;

class GSP_API simd_scope {
public:
    explicit simd_scope(std::string_view name);
    ~simd_scope();
    simd_scope(const simd_scope&) = delete;
    simd_scope& operator=(const simd_scope&) = delete;
    simd_scope(simd_scope&&) = delete;  // a scope belongs to the thread and block that made it
    simd_scope& operator=(simd_scope&&) = delete;

private:
    std::size_t previous_;
};

namespace detail {

enum class simd_backend {
    avx2,    // the kernels built with the AVX2 target attribute (run-time dispatch)
    vector,  // the same loops, vectorised by the compiler for the platform baseline (SSE2 / NEON / -march)
    scalar,  // the same loops with auto-vectorisation off
};

GSP_API simd_backend current_simd_backend() noexcept;

}  // namespace detail
}  // namespace gsp

#endif  // LIBGSP_SIMD_H
