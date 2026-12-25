"""Install the existing flat modules and inference namespace compatibility."""

import pathlib

import setuptools

ROOT = pathlib.Path(__file__).resolve().parent
MODULES = sorted(path.stem for path in (ROOT / "inference").glob("*.py"))
PACKAGES = setuptools.find_namespace_packages(
    include=[
        "evaluate",
        "evaluate.*",
        "inference",
        "inference.backends",
    ]
)

setuptools.setup(
    packages=PACKAGES + ["backends"],
    py_modules=MODULES,
    package_dir={
        "": "inference",
        "evaluate": "evaluate",
        "inference": "inference",
        "backends": "inference/backends",
    },
    package_data={
        "evaluate": ["**/*.json", "**/*.txt", "**/*.j2"],
    },
)
