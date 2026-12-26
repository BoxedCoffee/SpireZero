from __future__ import annotations

from setuptools import find_packages, setup

setup(
    name="spirezero",
    version="0.1.0",
    packages=find_packages(include=["spirezero", "spirezero.*"]),
    zip_safe=False,
)
