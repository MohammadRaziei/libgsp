"""Every example of the docs runs, and its C++ twin prints the same text."""

import os
import shutil
import subprocess
import sys
from pathlib import Path

import libgsp
import pytest

EXAMPLES = Path(__file__).resolve().parents[2] / "examples"
TOPICS = sorted(p.parent.parent.name for p in EXAMPLES.glob("*/python/main.py"))
CMAKE_LISTS = """cmake_minimum_required(VERSION 3.21)
project(example LANGUAGES CXX)
set(CMAKE_CXX_STANDARD 17)
find_package(libgsp CONFIG REQUIRED)
add_executable(example main.cpp)
target_link_libraries(example PRIVATE libgsp::libgsp)
"""


def run(command, cwd):
    done = subprocess.run(command, cwd=cwd, capture_output=True, text=True, timeout=600)
    assert done.returncode == 0, done.stdout + done.stderr
    return done.stdout


@pytest.mark.parametrize("topic", TOPICS)
def test_python_and_cpp_agree(topic, tmp_path):
    printed = run([sys.executable, str(EXAMPLES / topic / "python" / "main.py")], tmp_path)
    sdk = Path(libgsp.__file__).parent / "sdk"
    if not shutil.which("cmake") or not sdk.is_dir() or os.name == "nt":
        pytest.skip("the C++ example needs CMake and the installed SDK (not run on Windows)")
    shutil.copy(EXAMPLES / topic / "cpp" / "main.cpp", tmp_path)
    (tmp_path / "CMakeLists.txt").write_text(CMAKE_LISTS)
    run(["cmake", "-S", ".", "-B", "build", f"-DCMAKE_PREFIX_PATH={sdk}"], tmp_path)
    run(["cmake", "--build", "build"], tmp_path)
    assert run([str(tmp_path / "build" / "example")], tmp_path) == printed
