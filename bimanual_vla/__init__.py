"""Bimanual Piper collection, data, and deployment toolkit."""

__version__ = "1.0.0"

# Keep the project SDK ahead of shared Conda packages for CLI and GUI workers.
from pathlib import Path
import sys

_sdk_root = Path(__file__).resolve().parent.parent / ".piper-v3"
if (_sdk_root / "piper_sdk" / "__init__.py").is_file():
    sys.path.insert(0, str(_sdk_root))
