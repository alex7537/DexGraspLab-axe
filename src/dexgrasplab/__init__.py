"""DexGraspLab simulation and grasp policy package."""

from pathlib import Path

__version__ = "0.1.0"
DEXGRASP_ASSET_DIR = str(Path(__file__).resolve().parents[2] / "assets/logistics")
USD_ASSET_DIR = str(Path(__file__).resolve().parents[2] / "assets/usd")

from . import sim, rl  # noqa: E402,F401
