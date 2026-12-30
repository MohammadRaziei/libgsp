from __future__ import annotations

# First: on Windows there is no rpath, and this imports httpp, which registers the directory of its DLLs before the extensions
# need them. The module is written into the wheel by the build (connective_package() in CMake); a development build has none.
try:
    from . import connective_runtime  # noqa: F401
except ImportError:
    pass

import importlib as _importlib
import os as _os

import httpp

# Windows has no rpath: the modules need to be told where this wheel keeps gsp.dll.
_sdk_bin = _os.path.join(_os.path.dirname(_os.path.abspath(__file__)), "sdk", "bin")
if hasattr(_os, "add_dll_directory") and _os.path.isdir(_sdk_bin):
    _sdk_bin_handle = _os.add_dll_directory(_sdk_bin)

from ._about import __doc__, __version__

_SDK = _os.path.join(_os.path.dirname(__file__), "sdk")


def get_include_dir() -> str:
    """The directory with the C++ headers (``#include <libgsp/Graph.h>``) of this wheel, with Eigen, Spectra, nanoflann and mustache below ``libgsp/third_party``."""
    return _os.path.join(_SDK, "include")


def get_lib_dir() -> str:
    """The directory with the shared library (``libgsp.so``, ``libgsp.dylib``; the import library on Windows) of this wheel."""
    return _os.path.join(_SDK, "lib")


def get_cmake_dir() -> str:
    """The directory with ``libgspConfig.cmake``: ``find_package(libgsp CONFIG)`` with it in ``CMAKE_PREFIX_PATH`` or ``libgsp_DIR``."""
    return _os.path.join(_SDK, "lib", "cmake", "libgsp")


# Every C++ logger of libgsp lives under "gsp" (gsp.Figure, gsp.simd, ...): they go to Python's `logging`, under the same names.
#     logging.getLogger("gsp").setLevel(logging.DEBUG)
httpp.bridge_logger("gsp")

__all__ = [
    "__doc__", "__version__", "get_include_dir", "get_lib_dir", "get_cmake_dir"
]


_SUBMODULES = ("filters", "generators", "geometry", "graph", "layout", "learning", "plot", "spectral")


def __getattr__(name: str):
    """Load a submodule on first use, so ``import libgsp as gsp`` is enough for ``gsp.plot`` and the rest."""
    if name in _SUBMODULES:
        return _importlib.import_module(f".{name}", __name__)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__():
    return sorted([*globals(), *_SUBMODULES])
