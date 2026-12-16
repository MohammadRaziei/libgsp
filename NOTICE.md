# NOTICE

libgsp is distributed under the BSD 3-Clause License (see `LICENSE`).

## Code adapted from libstb

The threading and SIMD-dispatch infrastructure was adapted from **libstb**
(https://github.com/MohammadRaziei/libstb), which is distributed under the MIT License,
Copyright (c) 2023 Mohammad Raziei:

| libgsp | adapted from (libstb) |
| :--- | :--- |
| `include/libgsp/utils/Threads.h`, `src/sources/Threads.cpp` | `stb/threads.hpp`, `src/util/threads.cpp` |
| `include/libgsp/utils/Parallel.h` | `stb/parallel.hpp` |
| `include/libgsp/utils/Simd.h`, `src/sources/Simd.cpp` | `stb/image.hpp` (SIMD section), `src/image/simd.hpp`, `src/image/simd.cpp` |
| `include/libgsp/utils/Export.h` | `stb/export.hpp` |
| `include/libgsp/utils/Env.h` | `stb::env` in `stb/util.hpp` |
| `tests/cpp/test_parallel.cpp` | `tests/cpp/test_parallel.cpp` |

Changes: the namespace is `gsp` (`gsp::utils` for `threads_for` / `run_parallel` / `parallel_for`), the environment
variables are `LIBGSP_THREADS` and `LIBGSP_SIMD`, logging goes through `gsp::logging` (httpp::logging), and the backend
enum is `gsp::detail::simd_backend`. The kernels of libstb (`src/image/resize/simd_vec.hpp` and others) are image
specific and were not copied.

The MIT License text of libstb:

    Permission is hereby granted, free of charge, to any person obtaining a copy of this software and associated
    documentation files (the "Software"), to deal in the Software without restriction, including without limitation
    the rights to use, copy, modify, merge, publish, distribute, sublicense, and/or sell copies of the Software, and
    to permit persons to whom the Software is furnished to do so, subject to the following conditions:

    The above copyright notice and this permission notice shall be included in all copies or substantial portions of
    the Software.

    THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO
    THE WARRANTIES OF MERCHANTABILITY, FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
    AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER LIABILITY, WHETHER IN AN ACTION OF
    CONTRACT, TORT OR OTHERWISE, ARISING FROM, OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS
    IN THE SOFTWARE.
