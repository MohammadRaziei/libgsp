from __future__ import annotations

# First: on Windows there is no rpath, and this imports httpp, which registers the directory of its DLLs before the extensions
# need them. The module is written into the wheel by the build (polybind_package() in CMake); a development build has none.
try:
    from . import polybind_runtime  # noqa: F401
except ImportError:
    pass

import httpp

from ._about import __doc__, __version__

# Every C++ logger of libgsp lives under "gsp" (gsp.Figure, gsp.simd, ...): they go to Python's `logging`, under the same names.
#     logging.getLogger("gsp").setLevel(logging.DEBUG)
httpp.bridge_logger("gsp")

__all__ = [
    "__doc__", "__version__"
]
