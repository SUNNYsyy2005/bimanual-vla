"""Relocate a dedicated Conda prefix without activation on the target computer."""
import sys
import subprocess
from pathlib import Path
from conda_pack import CondaEnv

source, target, destination = sys.argv[1:]
env = CondaEnv.from_prefix(source, ignore_missing_files=True)
for pattern in (
    "conda-meta/*", "*/__pycache__/*", "*.pyc", "*.pyo", "*/direct_url.json",
    "*/.git/*", "etc/conda/*", "etc/aau_token", "*/.env", "**/.netrc", "*/.git-credentials",
    "lib/python*/site-packages/pip/*", "bin/pip*", "bin/conda*", "bin/activate",
    "bin/deactivate", "share/doc/*", "share/man/*", "lib/*.a", "include/*", "lib/cmake/*", "cmake/*",
    "*/libcuda.so*", "*/libnvidia*.so*", "*.ko", "*/.cache/*",
):
    env = env.exclude(pattern)
archive = target + ".tar"
env.pack(output=archive, format="tar", dest_prefix=destination)
Path(target).mkdir(parents=True)
subprocess.run(["tar", "-xf", archive, "-C", target], check=True)
Path(archive).unlink()
root = Path(target).resolve()
for path in root.rglob("*"):
    if path.is_symlink() and not path.resolve().is_relative_to(root):
        raise RuntimeError(f"External symlink: {path}")
    if path.name in {".env", ".netrc", "id_rsa", "id_ed25519", "server.env", "hardware.json"}:
        raise RuntimeError(f"Unexpected local configuration: {path}")
