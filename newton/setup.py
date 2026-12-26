"""
setup.py

Date : 2026-12-26
Created by : Marina NELSON

Builds the torch-free ``newton_peach_ext`` CUDA extension via CMake, pybind11, and nvcc against
the ``peach_featherstone`` headers of this repository and the ``peach_math`` headers.

``PEACH_MATH_INCLUDE`` overrides the ``peach_math`` include directory (default:
``../../peach_math/include`` matching the orchard libraries layout).
"""

from __future__ import annotations

import os
from pathlib import Path
import shutil
import subprocess
import sys

from setuptools import Extension, find_packages, setup
from setuptools.command.build_ext import build_ext


ROOT = Path(__file__).resolve().parent
PEACH_MATH_INCLUDE = Path(os.environ.get("PEACH_MATH_INCLUDE", ROOT.parent.parent / "peach_math" / "include"))


def _detect_cuda_arch() -> str:
    env_arch = os.environ.get("CMAKE_CUDA_ARCHITECTURES", "").strip()
    if env_arch:
        return env_arch
    torch_arch = os.environ.get("TORCH_CUDA_ARCH_LIST", "").strip()
    if torch_arch:
        caps = []
        for item in torch_arch.replace(";", " ").replace(",", " ").split():
            caps.append(item.replace("+PTX", "").replace(".", ""))
        if caps:
            return ";".join(caps)
    nvidia_smi = shutil.which("nvidia-smi")
    if nvidia_smi:
        try:
            out = subprocess.check_output(
                [nvidia_smi, "--query-gpu=compute_cap", "--format=csv,noheader"],
                text=True,
                stderr=subprocess.DEVNULL,
            ).strip()
            caps = sorted({line.strip().replace(".", "") for line in out.splitlines() if line.strip()})
            if caps:
                return ";".join(caps)
        except (OSError, subprocess.SubprocessError):
            pass
    return "native"


class CMakeExtension(Extension):
    """Extension built through CMake instead of setuptools' compiler driver."""

    def __init__(self, name: str, source_dir: Path = ROOT) -> None:
        super().__init__(name, sources=[])
        self.source_dir = str(source_dir)


class CMakeBuild(build_ext):
    """Configures and builds ``CMakeExtension`` targets into ABI-tagged modules."""

    def build_extension(self, ext: CMakeExtension) -> None:
        ext_path = Path(self.get_ext_fullpath(ext.name)).resolve()
        ext_dir = ext_path.parent
        ext_dir.mkdir(parents=True, exist_ok=True)
        build_temp = Path(self.build_temp) / ext.name
        build_temp.mkdir(parents=True, exist_ok=True)

        cmake_args = [
            f"-DPython_EXECUTABLE={sys.executable}",
            f"-DPEACH_MATH_INCLUDE={PEACH_MATH_INCLUDE}",
            f"-DCMAKE_CUDA_ARCHITECTURES={_detect_cuda_arch()}",
            f"-DCMAKE_LIBRARY_OUTPUT_DIRECTORY={ext_dir}",
            "-DCMAKE_BUILD_TYPE=Release",
        ]
        # Allow pip-installed pybind11 to be discovered when system cmake package is absent.
        try:
            import pybind11  # noqa: PLC0415

            cmake_args.append(f"-Dpybind11_DIR={pybind11.get_cmake_dir()}")
        except ImportError:
            pass

        if shutil.which("ninja"):
            cmake_args = ["-G", "Ninja", *cmake_args]

        subprocess.run(["cmake", "-S", ext.source_dir, "-B", str(build_temp), *cmake_args], check=True)
        subprocess.run(["cmake", "--build", str(build_temp), "--config", "Release"], check=True)


setup(
    name="newton_peach",
    packages=find_packages(include=["newton_peach", "newton_peach.*"]),
    ext_modules=[CMakeExtension("newton_peach_ext", ROOT)],
    cmdclass={"build_ext": CMakeBuild},
)
