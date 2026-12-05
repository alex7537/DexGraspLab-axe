"""Render a multi-object DGN lift-rollout montage with a trained policy."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from isaaclab.app import add_launcher_args, launch_simulation


PROJECT_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_CHECKPOINT = (
    PROJECT_ROOT
    / "models/v30"
    / "checkpoints/agent_5000.pt"
)
DEFAULT_OUTPUT = PROJECT_ROOT / "outputs/dgn_v30_lift_montage_20261204"
SHOWCASE_SELECTIONS = (
    ("dgn0033", 0, "Cell phone"), ("dgn0754", 0, "Cell phone II"),
    ("dgn1209", 2, "Piano"), ("dgn2665", 0, "Book"), ("dgn2737", 0, "USB stick"),
    ("dgn0682", 0, "Bottle"), ("dgn0851", 0, "Cereal box"),
    ("dgn1456", 0, "Bottle II"), ("dgn2172", 0, "Can"), ("dgn1039", 0, "Vase"),
    ("dgn1183", 0, "Compact bottle"), ("dgn2063", 0, "Compact mug"),
    ("dgn1767", 0, "Compact jar"), ("dgn2166", 0, "Small bottle"),
    ("dgn1348", 0, "Compact vase"), ("dgn0590", 0, "Jar"), ("dgn0982", 0, "Mug"),
    ("dgn1399", 0, "Drinking utensil"), ("dgn2906", 0, "Square jar"),
    ("dgn2079", 0, "Jar II"), ("dgn0507", 0, "Camera"),
    ("dgn0134", 0, "Irregular jar"), ("dgn2259", 0, "Food package"),
    ("dgn1093", 0, "Metal tin"), ("dgn2696", 0, "Telephone"),
)
FAMILY_COLORS = {
    "thin_flat": (0.18, 0.42, 0.88),
    "elongated_rod": (0.06, 0.62, 0.48),
    "compact": (0.55, 0.27, 0.78),
    "irregular_anisotropic": (0.92, 0.44, 0.12),
    "boxlike_moderate": (0.84, 0.18, 0.25),
}
FAMILY_LABELS = {
    "thin_flat": "thin",
    "elongated_rod": "long",
    "compact": "compact",
    "irregular_anisotropic": "irregular",
    "boxlike_moderate": "boxlike",
}

parser = argparse.ArgumentParser()
parser.add_argument("--checkpoint", type=Path, default=DEFAULT_CHECKPOINT)
parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
parser.add_argument("--steps", type=int, default=135)
parser.add_argument("--capture-stride", type=int, default=2)
add_launcher_args(parser)
args, hydra_args = parser.parse_known_args()
args.enable_cameras = True
sys.argv = [sys.argv[0], *hydra_args]


import gymnasium as gym
import imageio.v2 as imageio
import numpy as np
import torch
import yaml
from PIL import Image, ImageDraw, ImageFont

from isaaclab import sim as sim_utils
from isaaclab.sensors import TiledCameraCfg
from isaaclab_rl.skrl import SkrlVecEnvWrapper
from isaaclab_tasks.utils.hydra import resolve_task_config

import isaaclab_tasks  # noqa: F401
import dexgrasplab  # noqa: F401
from dexgrasplab.rl.common.constants import FINGERTIP_SENSOR_NAMES
from dexgrasplab.rl.common.multi_object_spawner import EnvIndexedMultiAssetCfg
from dexgrasplab.rl.common.observations import filtered_force_vectors_w
from dexgrasplab.rl.v30.data import OBJECT_ORDER
from tanh_policy import TanhRunner


def _font(size: int, bold: bool = False) -> ImageFont.FreeTypeFont:
    name = "DejaVuSans-Bold.ttf" if bold else "DejaVuSans.ttf"
    return ImageFont.truetype(f"/usr/share/fonts/truetype/dejavu/{name}", size=size)


def _montage(
    rgb: torch.Tensor,
    items: list[dict[str, object]],
    labels: list[str],
    unique_objects: int,
    lift_m: torch.Tensor,
    valid_grasp: torch.Tensor,
    failed: torch.Tensor,
    frame_index: int,
) -> np.ndarray:
    columns, rows = 5, 5
    view = 250
    label_h = 48
    header_h = 68
    canvas = Image.new("RGB", (columns * view, header_h + rows * (view + label_h)), (241, 244, 248))
    draw = ImageDraw.Draw(canvas)
    draw.text((20, 11), "V30 DGN Multi-Object Lift Rollout", font=_font(26, True), fill=(20, 31, 46))
    draw.text(
        (790, 18),
        f"25 selected rollouts · {unique_objects} objects · 50 g · frame {frame_index:03d}",
        font=_font(17),
        fill=(72, 84, 100),
    )
    images = rgb[..., :3].detach().cpu().numpy().astype(np.uint8)
    lifts = lift_m.detach().cpu().numpy()
    valid_grasps = valid_grasp.detach().cpu().numpy()
    failures = failed.detach().cpu().numpy()
    for index, (item, label) in enumerate(zip(items, labels)):
        row, column = divmod(index, columns)
        x = column * view
        y = header_h + row * (view + label_h)
        image = Image.fromarray(images[index]).resize((view, view), Image.Resampling.LANCZOS)
        canvas.paste(image, (x, y))
        family = str(item["geometry_class"])
        color = tuple(int(255 * value) for value in FAMILY_COLORS[family])
        draw.rectangle((x, y + view, x + view, y + view + label_h), fill=(255, 255, 255))
        draw.rounded_rectangle((x + 7, y + view + 8, x + 88, y + view + 40), radius=7, fill=color)
        draw.text((x + 14, y + view + 14), FAMILY_LABELS[family], font=_font(13, True), fill="white")
        draw.text((x + 96, y + view + 6), label, font=_font(14, True), fill=(25, 37, 52))
        status = "FAIL" if failures[index] else ("HOLD" if lifts[index] >= 0.04 and valid_grasps[index] else "closing")
        status_color = (205, 55, 65) if failures[index] else ((20, 145, 95) if status == "HOLD" else (105, 115, 128))
        draw.text(
            (x + 96, y + view + 28),
            f"{status}  {100*lifts[index]:.1f} cm",
            font=_font(13),
            fill=status_color,
        )
        draw.line((x, y, x + view, y), fill=(215, 222, 230), width=1)
        draw.line((x, y, x, y + view + label_h), fill=(215, 222, 230), width=1)
    return np.asarray(canvas)


def main(env_cfg, agent_cfg) -> None:
    output = args.output_dir.expanduser().resolve()
    output.mkdir(parents=True, exist_ok=True)
    checkpoint = args.checkpoint.expanduser().resolve(strict=True)
    saved_cfg = checkpoint.parents[1] / "params/agent.yaml"
    agent_cfg = yaml.safe_load(saved_cfg.read_text(encoding="utf-8"))
    agent_cfg["trainer"]["close_environment_at_exit"] = False
    agent_cfg["agent"]["experiment"]["write_interval"] = 0
    agent_cfg["agent"]["experiment"]["checkpoint_interval"] = 0
    agent_cfg["agent"]["experiment"]["wandb"] = False

    data_dir = PROJECT_ROOT / "src/dexgrasplab/rl/data"
    manifest = json.loads((data_dir / "dgn_train_manifest.json").read_text(encoding="utf-8"))
    source_pool = json.loads((data_dir / "dgn_a10_train_pool.json").read_text(encoding="utf-8"))
    by_id = {item["id"]: item for item in manifest["train_objects"]}
    selections = [
        {"object_id": object_id, "seed_index": seed_index, "alias": object_id, "label": label}
        for object_id, seed_index, label in SHOWCASE_SELECTIONS
    ]
    items = [by_id[selection["object_id"]] for selection in selections]
    aliases = tuple(selection["alias"] for selection in selections)
    labels = [selection["label"] for selection in selections]
    entries = []
    for selection in selections:
        object_id = selection["object_id"]
        candidates = [
            entry for entry in source_pool["entries"]
            if entry["object_id"] == object_id and 2 in entry.get("compatible_grasp_types", ())
        ]
        seed_index = int(selection["seed_index"])
        if seed_index >= len(candidates):
            raise RuntimeError(f"Invalid screened seed index for {object_id}: {seed_index}")
        entry = dict(candidates[seed_index])
        entry["object_id"] = selection["alias"]
        entry["compatible_grasp_types"] = [0, 1, 2]
        entries.append(entry)
    pool_path = output / "rollout_pool.json"
    pool_path.write_text(json.dumps({"version": 1, "entries": entries}, indent=2) + "\n")

    asset_by_id = dict(zip(OBJECT_ORDER, env_cfg.scene.target.spawn.assets_cfg))
    assets = []
    for item in items:
        family = str(item["geometry_class"])
        assets.append(asset_by_id[item["id"]].replace(
            mass_props=sim_utils.MassPropertiesCfg(mass=0.05),
            visual_material=sim_utils.PreviewSurfaceCfg(
                diffuse_color=FAMILY_COLORS[family], roughness=0.42, metallic=0.05
            ),
        ))
    env_cfg.scene.target.spawn = EnvIndexedMultiAssetCfg(assets_cfg=assets)
    env_cfg.scene.num_envs = len(items)
    env_cfg.scene.env_spacing = 3.5
    env_cfg.scene.replicate_physics = False
    env_cfg.sim.physics.gpu_collision_stack_size = 2147483648
    env_cfg.actions.hand.reset_pool_path = str(pool_path)
    reset = env_cfg.events.reset_from_grasp_pool.params
    reset["pool_path"] = str(pool_path)
    reset["object_order"] = aliases
    reset["mass_levels_kg"] = (0.05,)
    reset["fixed_grasp_type"] = 2
    reset["object_position_perturbation_m"] = 0.0
    reset["object_yaw_perturbation_rad"] = 0.0
    reset["deterministic_seed_cycle"] = True
    env_cfg.scene.rollout_camera = TiledCameraCfg(
        prim_path="{ENV_REGEX_NS}/RolloutCamera",
        update_period=0.0,
        height=250,
        width=250,
        data_types=["rgb"],
        spawn=sim_utils.PinholeCameraCfg(
            focal_length=38.0,
            focus_distance=0.7,
            horizontal_aperture=20.955,
            clipping_range=(0.03, 8.0),
        ),
        offset=TiledCameraCfg.OffsetCfg(
            pos=(0.0, 0.0, 0.0), rot=(0.0, 0.0, 0.0, 1.0), convention="ros"
        ),
    )

    with launch_simulation(env_cfg, args):
        env = gym.make("Isaac-A2D-Grasp-V30-v0", cfg=env_cfg)
        base = env.unwrapped
        wrapped = SkrlVecEnvWrapper(env, ml_framework="torch")
        runner = TanhRunner(wrapped, agent_cfg)
        runner.agent.load(str(checkpoint))
        runner.agent.enable_training_mode(False, apply_to_models=True)
        observations, _ = wrapped.reset()
        camera = base.scene["rollout_camera"]
        origins = base.scene.env_origins
        object_start = base._a2d_object_spawn_pos_w.clone()
        lookats = object_start + torch.tensor((0.0, 0.0, 0.055), device=base.device)
        eyes = lookats + torch.tensor((0.46, 0.56, 0.32), device=base.device)
        camera.set_world_poses_from_view(eyes, lookats)

        mp4_path = output / "dgn_v30_multi_object_lift.mp4"
        writer = imageio.get_writer(
            mp4_path, fps=15, codec="libx264", quality=8, macro_block_size=1,
            ffmpeg_params=["-pix_fmt", "yuv420p", "-movflags", "+faststart"],
        )
        max_lift = torch.zeros(len(items), device=base.device)
        last_lift = torch.zeros(len(items), device=base.device)
        last_contact_count = torch.zeros(len(items), dtype=torch.long, device=base.device)
        valid_hold = torch.zeros_like(last_contact_count)
        max_valid_hold = torch.zeros_like(last_contact_count)
        active = torch.ones(len(items), dtype=torch.bool, device=base.device)
        failed = torch.zeros_like(active)
        base.sim.render()
        camera.update(base.sim.get_physics_dt(), force_recompute=True)
        frozen_rgb = camera.data.output["rgb"].clone()
        final_frame = None
        with torch.inference_mode():
            for step in range(int(args.steps)):
                outputs = runner.agent.act(observations, wrapped.state(), timestep=0, timesteps=0)
                actions = outputs[-1].get("mean_actions", outputs[0]).tanh()
                observations, _, terminated, truncated, _ = wrapped.step(actions)
                lift = base.scene["target"].data.root_pos_w[:, 2] - object_start[:, 2]
                done = torch.logical_or(terminated, truncated).reshape(-1)
                invalid = ~torch.isfinite(lift) | (lift.abs() > 0.25)
                newly_finished = active & (done | invalid)
                success = base.termination_manager.get_term("success")
                failed |= newly_finished & (~success | invalid)
                still_active = active & ~newly_finished
                max_lift = torch.where(still_active, torch.maximum(max_lift, lift), max_lift)
                last_lift = torch.where(still_active, lift, last_lift)
                force = torch.linalg.norm(
                    filtered_force_vectors_w(base, FINGERTIP_SENSOR_NAMES), dim=-1
                )
                contact_count = (force >= 0.5).sum(dim=-1)
                last_contact_count = torch.where(still_active, contact_count, last_contact_count)
                valid_now = still_active & (lift >= 0.04) & (contact_count >= 4)
                valid_hold = torch.where(valid_now, valid_hold + 1, torch.zeros_like(valid_hold))
                max_valid_hold = torch.maximum(max_valid_hold, valid_hold)
                active &= ~newly_finished
                if step % int(args.capture_stride) == 0:
                    base.sim.render()
                    camera.update(base.sim.get_physics_dt(), force_recompute=True)
                    current_rgb = camera.data.output["rgb"]
                    frozen_rgb[active] = current_rgb[active]
                    frame = _montage(
                        frozen_rgb,
                        items,
                        labels,
                        len(set(item["id"] for item in items)),
                        last_lift,
                        last_contact_count >= 4,
                        failed,
                        step,
                    )
                    writer.append_data(frame)
                    final_frame = frame
        writer.close()
        if final_frame is not None:
            Image.fromarray(final_frame).save(output / "dgn_v30_multi_object_lift_cover.png")
        final_lift = last_lift.detach().cpu().tolist()
        failure_flags = failed.detach().cpu().tolist()
        final_contact_counts = last_contact_count.detach().cpu().tolist()
        max_hold_steps = max_valid_hold.detach().cpu().tolist()
        env.close()

        results = []
        for selection, item, label, lift, held_lift, first_failed, contact_count, hold_steps in zip(
            selections,
            items,
            labels,
            max_lift.detach().cpu().tolist(),
            final_lift,
            failure_flags,
            final_contact_counts,
            max_hold_steps,
        ):
            results.append({
                "object_id": item["id"],
                "label": label,
                "category": item["category"],
                "geometry_class": item["geometry_class"],
                "selected_alias": selection["alias"],
                "selected_seed_index": selection["seed_index"],
                "maximum_lift_m": lift,
                "reached_4cm": lift >= 0.04,
                "final_lift_m": held_lift,
                "held_4cm_final": held_lift >= 0.04,
                "first_episode_failed": bool(first_failed),
                "final_contact_fingers": int(contact_count),
                "maximum_strict_hold_steps": int(hold_steps),
                "strict_success": (
                    not bool(first_failed)
                    and held_lift >= 0.04
                    and int(contact_count) >= 4
                    and int(hold_steps) >= 15
                ),
            })
        (output / "metadata.json").write_text(json.dumps({
            "checkpoint": str(checkpoint),
            "mass_kg": 0.05,
            "grasp_type": "power",
            "evaluation_scope": (
                "Curated rollouts on training-set objects with deterministic reset seeds, zero pose "
                "perturbation, and scripted arm motion. This is a qualitative showcase, "
                "not an unbiased success-rate or unseen-object generalization evaluation."
            ),
            "results": results,
        }, indent=2) + "\n")
        print(f"WROTE {mp4_path}")
        print(f"LIFTED {sum(result['reached_4cm'] for result in results)}/{len(results)}")
        print(f"FIRST_EPISODE_VALID {sum(not result['first_episode_failed'] for result in results)}/{len(results)}")
        print(f"STRICT_SUCCESS {sum(result['strict_success'] for result in results)}/{len(results)}")


if __name__ == "__main__":
    env_cfg, agent_cfg = resolve_task_config("Isaac-A2D-Grasp-V30-v0", "skrl_cfg_entry_point")
    main(env_cfg, agent_cfg)
