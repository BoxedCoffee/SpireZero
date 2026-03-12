from __future__ import annotations

import os
import platform
import re
import subprocess
import sys
from pathlib import Path

from setuptools import Extension, setup
from setuptools.command.build_ext import build_ext


class CMakeExtension(Extension):
    def __init__(self, name: str, sourcedir: str = "") -> None:
        super().__init__(name, sources=[])
        self.sourcedir = str(Path(sourcedir).resolve())


class CMakeBuild(build_ext):
    def build_extension(self, ext: Extension) -> None:
        if not isinstance(ext, CMakeExtension):
            raise TypeError("CMakeBuild only supports CMakeExtension")

        ext_fullpath = Path(self.get_ext_fullpath(ext.name)).resolve()
        extdir = ext_fullpath.parent

        cfg = "Debug" if self.debug else "Release"

        build_temp = Path(self.build_temp) / ext.name
        build_temp.mkdir(parents=True, exist_ok=True)

        cmake_exe = os.environ.get("CMAKE_EXE")
        if not cmake_exe:
            default = Path(r"C:\Program Files\CMake\bin\cmake.exe")
            cmake_exe = str(default) if default.exists() else "cmake"

        try:
            import pybind11

            pybind11_dir = pybind11.get_cmake_dir()
        except Exception as e:
            raise RuntimeError("pybind11 is required (pip install pybind11)") from e

        cmake_args: list[str] = [
            f"-DCMAKE_LIBRARY_OUTPUT_DIRECTORY={extdir}",
            f"-DCMAKE_RUNTIME_OUTPUT_DIRECTORY={extdir}",
            f"-DCMAKE_ARCHIVE_OUTPUT_DIRECTORY={build_temp}",
            f"-DCMAKE_BUILD_TYPE={cfg}",
            f"-Dpybind11_DIR={pybind11_dir}",
            f"-DPYTHON_EXECUTABLE={sys.executable}",
            "-DCMAKE_POLICY_VERSION_MINIMUM=3.5",
        ]

        cmake_cfg = cfg.upper()
        cmake_args += [
            f"-DCMAKE_LIBRARY_OUTPUT_DIRECTORY_{cmake_cfg}={extdir}",
            f"-DCMAKE_RUNTIME_OUTPUT_DIRECTORY_{cmake_cfg}={extdir}",
            f"-DCMAKE_ARCHIVE_OUTPUT_DIRECTORY_{cmake_cfg}={build_temp}",
        ]

        if platform.system() == "Windows":
            cmake_args += ["-G", "Visual Studio 17 2022", "-A", "x64"]

        subprocess.check_call(
            [cmake_exe, ext.sourcedir, *cmake_args],
            cwd=str(build_temp),
        )

        build_args: list[str] = ["--config", cfg]
        if platform.system() == "Windows":
            build_args += ["--", "/m"]

        subprocess.check_call(
            [cmake_exe, "--build", ".", *build_args],
            cwd=str(build_temp),
        )

        if platform.system() == "Windows":
            pattern = re.compile(r"^lightspeed_core\..*\.pyd$", re.IGNORECASE)
        else:
            pattern = re.compile(r"^lightspeed_core\..*\.(so|dylib)$")

        for search_dir in [extdir, extdir / cfg]:
            if not search_dir.exists():
                continue
            for cand in search_dir.iterdir():
                if pattern.match(cand.name):
                    return

        raise RuntimeError(f"Expected built module in {extdir} but not found")


setup(
    name="lightspeed_core",
    version="0.0.0",
    ext_modules=[CMakeExtension("lightspeed_core", sourcedir="sim_build")],
    cmdclass={"build_ext": CMakeBuild},
    zip_safe=False,
)
