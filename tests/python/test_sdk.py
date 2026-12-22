from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import libgsp


def test_sdk_dirs_are_below_the_package():
    package = Path(libgsp.__file__).parent
    assert Path(libgsp.get_include_dir()) == package / "sdk" / "include"
    assert Path(libgsp.get_lib_dir()) == package / "sdk" / "lib"
    assert Path(libgsp.get_cmake_dir()) == package / "sdk" / "lib" / "cmake" / "libgsp"


def _py(module, *args):
    done = subprocess.run([sys.executable, "-m", module, "py", *args], capture_output=True, text=True)
    return done.returncode, done.stdout.strip()


def test_cli_prints_the_same_locations():
    for module in ("libgsp", "libgsp_cli"):
        assert _py(module, "--cmake-dir") == (0, libgsp.get_cmake_dir())
        assert _py(module, "--include-dir") == (0, libgsp.get_include_dir())
        assert _py(module, "--lib-dir") == (0, libgsp.get_lib_dir())


def test_cli_without_a_command_is_a_usage_error():
    assert _py("libgsp_cli")[0] == 2
