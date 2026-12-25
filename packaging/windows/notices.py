"""Collect notices into the PyInstaller payload without bundling pip metadata."""
from importlib.metadata import distribution
from pathlib import Path
import shutil
import sys

out = Path("build/viewer-notices")
out.mkdir(parents=True, exist_ok=True)
for name in ("LICENSE", "NOTICE"):
    shutil.copyfile(name, out / name)
for package in ("Pillow", "numpy", "opencv-python-headless"):
    dist = distribution(package)
    for entry in dist.files or []:
        if ".dist-info/" in str(entry) and entry.name.upper().startswith("LICENSE"):
            shutil.copyfile(dist.locate_file(entry), out / (package + "-" + entry.name))
for name in ("LICENSE_PYTHON.txt", "LICENSE.txt"):
    item = Path(sys.prefix) / name
    if item.is_file():
        shutil.copyfile(item, out / "Python-LICENSE.txt")
        break
