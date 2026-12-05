"""Collect A2D grasp episodes in one Isaac process."""

from __future__ import annotations

import argparse
import os
from pathlib import Path
import time

# Isaac and cuRobo share one GPU in this process; reduce allocator fragmentation.
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")


def _parse_args() -> argparse.Namespace:
    from isaaclab.app import add_launcher_args, launch_simulation

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--num-envs", "--num_envs", dest="num_envs", type=int, default=1)
    parser.add_argument("--episodes", type=int, default=1, help="Global successful episode target.")
    parser.add_argument(
        "--max-attempts",
        type=int,
        default=0,
        help="Stop after this many completed successes/failures (0: unlimited).",
    )
    parser.add_argument(
        "--max-minutes",
        type=float,
        default=0.0,
        help="Stop after this many collection minutes, excluding simulator startup (0: unlimited).",
    )
    parser.add_argument(
        "--output-dir",
        "--out",
        type=Path,
        default=None,
        help="New output directory (default: outputs/a2d_collect_<date>_<time>).",
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--camera-mode", choices=("rgb", "rgbd"), default="rgbd")
    parser.add_argument(
        "--record-cameras",
        action=argparse.BooleanOptionalAction,
        default=True,
    )
    parser.add_argument("--sampling-processes", type=int, default=6)
    parser.add_argument("--candidate-pairs", type=int, default=256)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--planning-batch-envs", type=int, default=8)
    parser.add_argument(
        "--fast-pregrasp-planning",
        action=argparse.BooleanOptionalAction,
        default=False,
    )
    parser.add_argument("--object-name", default="")
    parser.add_argument(
        "--print-every",
        type=int,
        default=20,
        help="Legacy option accepted for existing launch scripts; use --status-every for progress output.",
    )
    parser.add_argument(
        "--enable-random",
        "--enable_random",
        dest="enable_random",
        action=argparse.BooleanOptionalAction,
        default=True,
    )
    parser.add_argument(
        "--use-target-catalog",
        "--use_target_catalog",
        dest="use_target_catalog",
        action=argparse.BooleanOptionalAction,
        default=True,
    )
    parser.add_argument("--target-catalog-path", default="")
    parser.add_argument(
        "--target-index", "--target_index", dest="target_index", type=int, default=0
    )
    parser.add_argument(
        "--log-level",
        choices=("quiet", "info", "debug"),
        default="info",
        help="Terminal verbosity; run.log always records full detail (default: info).",
    )
    parser.add_argument(
        "--tensorboard",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Write live progress charts to <output-dir>/tensorboard (default: on).",
    )
    parser.add_argument(
        "--status-every",
        type=float,
        default=30.0,
        help="Seconds between terminal progress lines (default: 30).",
    )
    parser.add_argument(
        "--gui",
        action="store_true",
        help="Open the Isaac Sim window (default: headless).",
    )
    parser.add_argument("--headless", action="store_true", help="Run without a viewer (default).")
    add_launcher_args(parser)
    args = parser.parse_args()
    if args.gui and args.headless:
        parser.error("--gui and --headless cannot be used together")
    args.visualizer = ["kit"] if args.gui else []
    args.headless = not args.gui
    if args.num_envs <= 0:
        parser.error("--num-envs must be positive")
    if args.episodes <= 0:
        parser.error("--episodes must be positive")
    if args.max_attempts < 0:
        parser.error("--max-attempts must be non-negative")
    if args.max_minutes < 0.0:
        parser.error("--max-minutes must be non-negative")
    if args.sampling_processes <= 0:
        parser.error("--sampling-processes must be positive")
    if args.planning_batch_envs <= 0 or args.planning_batch_envs > 16:
        parser.error("--planning-batch-envs must be in [1, 16]")
    if args.output_dir is None:
        args.output_dir = Path("outputs") / time.strftime("a2d_collect_%Y%m%d_%H%M%S")
    if args.output_dir.exists():
        parser.error(f"--output-dir already exists: {args.output_dir}")
    args.enable_cameras = bool(args.record_cameras)
    if args.log_level != "debug":
        # Keep Isaac Kit's own terminal stream to warnings and errors.
        args.kit_args = " ".join(
            part for part in (args.kit_args, "--/log/outputStreamLevel=Warning") if part
        )
    return args


def _set_cuda_arch_for_jit(device: str) -> None:
    """Pin cuRobo's JIT build to the local GPU; avoids the all-arch warning and build."""
    import os

    if os.environ.get("TORCH_CUDA_ARCH_LIST"):
        return
    try:
        import torch

        index = torch.device(device).index or 0
        major, minor = torch.cuda.get_device_capability(index)
    except Exception:
        return
    os.environ["TORCH_CUDA_ARCH_LIST"] = f"{major}.{minor}"


def main() -> None:
    from isaaclab.app import launch_simulation
    from workflows.a2d_curobo.local_env import make_collection_cfg

    args = _parse_args()
    cfg = make_collection_cfg(
        device=args.device, num_envs=args.num_envs, seed=args.seed,
        enable_cameras=args.record_cameras, enable_random=args.enable_random,
        use_target_catalog=args.use_target_catalog, target_catalog_path=args.target_catalog_path,
        target_index=args.target_index, enable_grasp_pose_ik=True,
    )
    with launch_simulation(cfg, args):
        from dexgrasplab.sim.collection_env import CollectionSession
        from workflows.a2d_curobo.inprocess_collection import run_collection, CollectionConfigError
        from workflows.a2d_curobo.monitoring import terminal_err

        _set_cuda_arch_for_jit(str(cfg.sim.device))
        env = CollectionSession(cfg)
        try:
            run_collection(env, args, render_gui=args.gui)
        except CollectionConfigError as exc:
            terminal_err().write(f"[datagen] Error: {exc}\n")
            raise SystemExit(1) from exc
        finally:
            env.close()


if __name__ == "__main__":
    main()
