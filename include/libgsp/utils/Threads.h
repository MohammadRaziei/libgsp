#ifndef LIBGSP_THREADS_H
#define LIBGSP_THREADS_H
#pragma once

// How many threads one libgsp call may use.
//
// Adapted from libstb (stb/threads.hpp, MIT, Copyright (c) 2023 Mohammad Raziei); see NOTICE.md.
//
// Some operations share their work between several threads when there is enough of it to pay for starting
// them (see Parallel.h). Every extra thread has to get a few hundred microseconds of work, so small inputs
// always run on the calling thread. Threads live only for the duration of the call: there is no pool, nothing
// is left running afterwards, and fork() is safe.
//
// The number below is a ceiling, not a demand: set_threads(8) does not make a small problem use eight
// threads, it only allows a large one to.
//
//   thread_count()    the most threads, the calling thread included, that one operation started on the
//                     calling thread may use. Never less than 1.
//   set_threads(n)    for the whole process. n == 0: automatic (the default), as many threads as this process
//                     may run on at once: the CPUs it is allowed to use (CPU affinity) and, on Linux, a cgroup
//                     CPU limit such as `docker run --cpus=2`. That count is read once. n == 1: never use
//                     another thread. n >= 2: at most n. Returns false, changing nothing, for a negative n.
//   thread_scope(n)   the same for the calling thread only, for as long as the object lives: other threads
//                     are not affected. Scopes nest and take precedence over set_threads. Throws
//                     std::invalid_argument for a negative n. Create and destroy a scope on the same thread.
//
// LIBGSP_THREADS=auto | off | <n> in the environment chooses the initial setting ("off" is 1; an
// unrecognised value falls back to auto and logs one warning). A program that already runs one worker per
// CPU, or calls libgsp from a thread pool of its own, can set_threads(1) so that libgsp does not add threads
// on top of those. All of these are thread-safe.

#include <string_view>

#include "libgsp/utils/Export.h"

namespace gsp {

GSP_API int thread_count() noexcept;
GSP_API bool set_threads(int n) noexcept;

class GSP_API thread_scope {
public:
    explicit thread_scope(int n);
    ~thread_scope();
    thread_scope(const thread_scope&) = delete;
    thread_scope& operator=(const thread_scope&) = delete;
    thread_scope(thread_scope&&) = delete;  // a scope belongs to the thread and block that made it
    thread_scope& operator=(thread_scope&&) = delete;

private:
    int previous_;
};

namespace detail {
// The number of CPUs this process may use (affinity and, on Linux, a cgroup CPU limit), at least 1. Computed once.
GSP_API int available_cpus() noexcept;
// "auto" -> 0, "off" -> 1, decimal digits -> that number. False for anything else.
GSP_API bool parse_threads_setting(std::string_view text, int& out) noexcept;
}  // namespace detail

}  // namespace gsp

#endif  // LIBGSP_THREADS_H
