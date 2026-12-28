"""`libgsp py ...`: where the C++ SDK of this installation is (headers, libgsp, the CMake package), answered from the location of this file.

`python -m libgsp_cli py --cmake-dir` is what connective runs to find libgsp when another project depends on it
([tool.connective.deps.libgsp]); `python -m libgsp py ...` is the same program.

This module sits next to the `libgsp` package in site-packages, not inside it, on purpose: a module inside the package would make Python
import `libgsp/__init__` (the compiled extensions, and httpp with them) before this code runs, and connective installs every dependency
apart (--no-deps), so httpp is not importable there. Stdlib only. Do not import `libgsp` at the top of this file.
"""

from __future__ import annotations

import sys
from pathlib import Path


def package_dir():
    """The `libgsp` package next to this module. No `resolve()`: on Windows it returns the case the disk has (`Lib`), not the one of sys.path (`lib`)."""
    return Path(__file__).parent / "libgsp"


def sdk_dir():
    """The C++ SDK of the wheel: <package>/sdk/{bin,include,lib}."""
    return package_dir() / "sdk"


# What `libgsp py path --<flag>` prints. Functions, so that nothing is looked up before it is asked for.
_PATHS = {
    "include-dir": ("include", lambda: sdk_dir() / "include"),
    "lib-dir": ("lib", lambda: sdk_dir() / "lib"),
    "cmake-dir": ("cmake", lambda: sdk_dir() / "lib" / "cmake" / "libgsp"),
}


def py_main(argv):
    """The Python commands, the arguments after `py`: only `path`, which needs no import."""
    import argparse  # here, not at the top: nothing else in this module pays for it

    flags = argparse.ArgumentParser(add_help=False)
    for flag, (label, _) in _PATHS.items():
        flags.add_argument(f"--{flag}", action="store_true", help=f"Print the {label} location and exit.")
    parser = argparse.ArgumentParser(prog="libgsp py", parents=[flags],
                                     description="libgsp Python commands: where the SDK of this installation is.")
    parser.add_subparsers(dest="command").add_parser("path", parents=[flags], help="Print the locations (also as top-level flags: `libgsp py --cmake-dir`).")
    args = vars(parser.parse_args(argv))
    chosen = [flag for flag in _PATHS if args[flag.replace("-", "_")]]
    if not chosen and args["command"] is None:
        parser.print_usage(sys.stderr)
        return 2
    if chosen:
        for flag in chosen:
            print(_PATHS[flag][1]())
    else:  # `path` with no flag: all of them, labeled
        for label, where in _PATHS.values():
            print(f"{label + ':':<8} {where()}")
    return 0


def main(argv=None):
    argv = sys.argv[1:] if argv is None else list(argv)
    if argv and argv[0] == "py":
        return py_main(argv[1:])
    print("usage: libgsp py [--include-dir] [--lib-dir] [--cmake-dir] | path", file=sys.stderr)
    return 2


if __name__ == "__main__":
    sys.exit(main())
