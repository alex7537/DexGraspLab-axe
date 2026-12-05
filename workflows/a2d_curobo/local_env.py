"""Build the native collection configuration before launching Isaac Sim."""

from pathlib import Path

from dexgrasplab.sim.scenes.collection_cfg import CollectionEnvCfg
from dexgrasplab.sim.utils.target_catalog import load_targets_catalog


def make_collection_cfg(*, device, num_envs, seed, enable_cameras, enable_random,
                        use_target_catalog, target_catalog_path, target_index,
                        enable_grasp_pose_ik=True):
    cfg = CollectionEnvCfg()
    cfg.sim.device = device or "cuda:0"
    cfg.scene.num_envs = num_envs
    cfg.seed = seed
    cfg.enable_random = enable_random
    cfg.enable_grasp_pose_ik = enable_grasp_pose_ik
    if not enable_random:
        cfg.events.randomize_target = None
    if not enable_cameras:
        cfg.scene.head_camera = None
        cfg.scene.wrist_camera_right = None
    if use_target_catalog:
        path = (Path(target_catalog_path).expanduser().resolve() if target_catalog_path else
                Path(__file__).resolve().parents[2] / "src/dexgrasplab/sim/scenes/targets_catalog.json")
        entries, _ = load_targets_catalog(path)
        if not entries:
            raise ValueError(f"No accessible target assets in {path}")
        entry = entries[int(target_index) % len(entries)]
        cfg.target_entry = entry
        target = cfg.scene.object1
        target.spawn.usd_path = entry["usd_path"]
        target.spawn.scale = tuple(entry["scale"])
        target.init_state.pos = (*target.init_state.pos[:2], entry["z_offset"])
        if "mass_kg" in entry:
            target.spawn.mass_props = target.spawn.mass_props.replace(mass=entry["mass_kg"])
    return cfg
