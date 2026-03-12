"""Build instructions (Windows/MSVC):

1) Install build deps:
   python -m pip install --upgrade pip
   python -m pip install pybind11 setuptools wheel

2) Build the extension in-place:
   cd C:\\Users\\Box\\Omni\\Workspace\\SpireZero
   python setup.py build_ext --inplace

3) Quick import test:
   python -c "import conquer_core; s=conquer_core.Simulator('0','IRONCLAD',0); print(s.get_state_dict())"
"""

from __future__ import annotations

from setuptools import setup

try:
    from pybind11.setup_helpers import Pybind11Extension, build_ext
except ImportError as e:  # pragma: no cover
    raise SystemExit("pybind11 is required: python -m pip install pybind11") from e


ext_modules = [
    Pybind11Extension(
        "conquer_core",
        ["sim_build/conquer_core.cpp"],
        cxx_std=17,
    )
]


setup(
    name="conquer_core",
    version="0.0.0",
    description="pybind11 stub for conquer-the-spire integration",
    ext_modules=ext_modules,
    cmdclass={"build_ext": build_ext},
    zip_safe=False,
)
