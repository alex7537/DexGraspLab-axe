"""Helpers for loading and normalizing target catalog data."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any


def load_targets_catalog(catalog_path: Path) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Load and normalize enabled targets from a catalog JSON file.

    Returns:
        A tuple of (targets, default_cfg).
    """
    default_cfg: dict[str, Any] = {
        "scale": [1.0, 1.0, 1.0],
        "z_offset": 0.78,
        "enabled": True,
    }

    if not catalog_path.exists():
        raise FileNotFoundError(f"targets catalog not found: {catalog_path}")

    with catalog_path.open("r", encoding="utf-8") as f:
        catalog = json.load(f)

    if isinstance(catalog, dict) and isinstance(catalog.get("default"), dict):
        default_cfg.update(catalog["default"])

    parsed_targets: list[dict[str, Any]] = []
    for entry in catalog.get("targets", []):
        if not isinstance(entry, dict):
            continue

        enabled = entry.get("enabled", default_cfg.get("enabled", True))
        if not bool(enabled):
            continue

        usd_path = entry.get("usd_path")
        if not isinstance(usd_path, str) or not usd_path:
            continue
        asset_path = Path(usd_path).expanduser()
        if not asset_path.is_absolute():
            asset_path = (Path(__file__).resolve().parents[4] / asset_path).resolve()
        if not asset_path.exists():
            continue
        usd_path = str(asset_path)

        scale = entry.get("scale", default_cfg.get("scale", [1.0, 1.0, 1.0]))
        z_offset = entry.get("z_offset", default_cfg.get("z_offset", 0.78))

        if not isinstance(scale, (list, tuple)) or len(scale) != 3:
            scale = [1.0, 1.0, 1.0]

        parsed = {
            "id": str(entry.get("id", len(parsed_targets) + 1)),
            "name": str(entry.get("name", f"target_{len(parsed_targets) + 1}")),
            "usd_path": usd_path,
            "scale": [float(scale[0]), float(scale[1]), float(scale[2])],
            "z_offset": float(z_offset),
        }
        # Optional: override the spawn mass (kg) authored in the scene config / USD.
        mass_kg = entry.get("mass_kg", default_cfg.get("mass_kg"))
        if mass_kg is not None:
            parsed["mass_kg"] = float(mass_kg)
        # Optional: spawn resting on the table in one of these poses instead of a random drop.
        # Each pose is {"quat_wxyz": [w, x, y, z], "z": root height above the table top in metres, scale applied}.
        stable_poses = entry.get("stable_poses")
        if isinstance(stable_poses, list) and stable_poses:
            parsed["stable_poses"] = [
                {"quat_wxyz": [float(v) for v in pose["quat_wxyz"]], "z": float(pose["z"])}
                for pose in stable_poses
            ]
        parsed_targets.append(parsed)

    return parsed_targets, default_cfg
