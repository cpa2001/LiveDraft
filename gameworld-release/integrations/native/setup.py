"""Ship the pinned baseline as isolated source, without namespace collisions."""

import pathlib
import setuptools

ROOT = pathlib.Path(__file__).resolve().parent
FILES = [
    str(path.relative_to(ROOT))
    for directory in ("agents", "runtime", "env", "catalog", "tools")
    for path in (ROOT / directory).rglob("*")
    if path.is_file() and "__pycache__" not in path.parts
]
setuptools.setup(
    packages=["native_baseline"],
    package_dir={"native_baseline": "."},
    package_data={"native_baseline": FILES},
)
