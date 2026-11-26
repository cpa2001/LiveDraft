"""Install the existing flat modules and inference namespace compatibility."""

import pathlib

import setuptools

ROOT = pathlib.Path(__file__).resolve().parent
MODULES = sorted(
    path.stem
    for path in (ROOT / "inference").glob("*.py")
    if path.stem not in {"demo", "demo_ui", "kv_check", "kv_check_qwen3vl"}
)
PACKAGES = setuptools.find_namespace_packages(
    include=[
        "evaluate",
        "evaluate.*",
        "inference",
        "inference.backends",
        "reproduction",
    ]
)

setuptools.setup(
    packages=PACKAGES + ["backends"],
    py_modules=MODULES,
    package_dir={
        "": "inference",
        "evaluate": "evaluate",
        "reproduction": "reproduction",
        "inference": "inference",
        "backends": "inference/backends",
    },
    package_data={
        "evaluate": ["**/*.json", "**/*.txt", "**/*.j2"],
        "reproduction": ["*.json", "data/*.csv", "data/*.json", "data/*.md"],
    },
)
