"""ROS-free Quest collection. Optional IK dependencies load only in VR mode."""

from pathlib import Path

SOURCE_COMMIT = "393a32b26dfe2b9f4151f3cdfcfe9ba4d56d3a78"
DEFAULT_MODEL_DIR = Path.home() / ".cache/bimanual-vla/questVR_ws/src/Piper_ros/src/piper_description"

# The Debian package carries a read-only model, independent of the user's cache.
_bundled = Path(__file__).resolve().parents[3] / "piper_description"
if (_bundled / "urdf/piper_description.urdf").is_file():
    DEFAULT_MODEL_DIR = _bundled
