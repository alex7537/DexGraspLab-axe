"""Spawn one predetermined object per environment using Isaac Lab's multi-asset spawner."""

from __future__ import annotations

import re

import isaaclab.sim as sim_utils
from isaaclab.sim.spawners.wrappers.wrappers_cfg import MultiAssetSpawnerCfg
from isaaclab.utils import configclass


def asset_index_for_prim_path(prim_path: str, num_assets: int) -> int:
    match = re.search(r"/env_(\d+)(?:/|$)", prim_path)
    if match is None:
        raise ValueError(f"Cannot find an environment index in prim path: {prim_path}")
    return int(match.group(1)) % num_assets


def spawn_objects_by_env_index(
    prim_path: str,
    cfg: "EnvIndexedMultiAssetCfg",
    translation=None,
    orientation=None,
    clone_in_fabric: bool = False,
    replicate_physics: bool = False,
):
    from isaaclab.sim.spawners.wrappers.wrappers import spawn_multi_asset

    root_path, asset_name = prim_path.rsplit("/", 1)
    if re.match(r"^[a-zA-Z0-9/_]+$", root_path) is None:
        roots = sim_utils.find_matching_prim_paths(root_path)
    else:
        roots = [root_path]
    if not roots:
        raise RuntimeError(f"No environments match {root_path}")
    paths = [f"{root}/{asset_name}" for root in roots]
    assets = [cfg.assets_cfg[asset_index_for_prim_path(path, len(cfg.assets_cfg))] for path in paths]
    return spawn_multi_asset(
        prim_path,
        cfg.replace(assets_cfg=assets, spawn_paths=paths),
        translation=translation,
        orientation=orientation,
        clone_in_fabric=clone_in_fabric,
        replicate_physics=replicate_physics,
    )


@configclass
class EnvIndexedMultiAssetCfg(MultiAssetSpawnerCfg):
    func = spawn_objects_by_env_index
