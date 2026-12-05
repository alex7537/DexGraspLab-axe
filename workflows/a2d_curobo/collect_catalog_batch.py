"""Collect successful reset seeds for the train split of a target catalog."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time


ROOT = Path(__file__).resolve().parents[2]
CATALOG = ROOT / "src/dexgrasplab/sim/scenes/targets_catalog_dgn.json"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--catalog", type=Path, default=CATALOG)
    parser.add_argument("--split", choices=("train", "test", "all"), default="train")
    parser.add_argument("--start", type=int, default=0, help="Offset in the train split.")
    parser.add_argument("--limit", type=int, default=0, help="Objects to run (0: all remaining).")
    parser.add_argument("--episodes", type=int, default=3)
    parser.add_argument("--max-attempts", type=int, default=128)
    parser.add_argument("--max-minutes", type=float, default=3.0)
    parser.add_argument("--hard-timeout-minutes", type=float, default=6.0)
    parser.add_argument("--status-every", type=float, default=15.0)
    parser.add_argument("--num-envs", type=int, default=16)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--gui", action="store_true", help="Open the Isaac Sim window.")
    parser.add_argument(
        "--record-cameras",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Record camera frames (default: disabled for RL reset seeds).",
    )
    parser.add_argument("--camera-mode", choices=("rgb", "rgbd"), default="rgbd")
    parser.add_argument("--retry-incomplete", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    if min(args.start, args.limit, args.max_attempts) < 0:
        parser.error("start, limit, and max-attempts must be non-negative")
    if min(
        args.episodes,
        args.num_envs,
        args.max_minutes,
        args.hard_timeout_minutes,
        args.status_every,
    ) <= 0:
        parser.error("episode, environment, and time limits must be positive")
    if args.hard_timeout_minutes <= args.max_minutes:
        parser.error("hard timeout must be greater than the collection time limit")
    return args


def success_count(object_dir: Path) -> int:
    return sum(1 for _ in object_dir.glob("run_*/**/*_success.hdf5"))


def stop_process(process: subprocess.Popen) -> None:
    if process.poll() is not None:
        return
    try:
        os.killpg(process.pid, signal.SIGTERM)
    except ProcessLookupError:
        return
    try:
        process.wait(timeout=45)
    except subprocess.TimeoutExpired:
        try:
            os.killpg(process.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
        process.wait()


def latest_collector_status(run_dir: Path) -> str:
    log_path = run_dir / "run.log"
    if not log_path.exists():
        return "starting Isaac/cuRobo"
    with log_path.open("rb") as log_file:
        log_file.seek(max(0, log_path.stat().st_size - 65536))
        lines = log_file.read().decode("utf-8", errors="replace").splitlines()
    for line in reversed(lines):
        if "[a2d-curobo-inprocess] status " in line:
            return line.split(" status ", 1)[1]
        if line.startswith("[datagen] Ready"):
            return line.removeprefix("[datagen] ")
    return "initializing environment"


def main() -> int:
    args = parse_args()
    catalog_path = args.catalog.expanduser().resolve()
    catalog = json.loads(catalog_path.read_text(encoding="utf-8"))
    targets = [
        (index, target)
        for index, target in enumerate(catalog["targets"])
        if args.split == "all" or target.get("split") == args.split
    ]
    end = len(targets) if args.limit == 0 else args.start + args.limit
    selected = targets[args.start:end]
    if not selected:
        raise SystemExit("No train targets selected")
    output_root = args.output_root.expanduser().resolve()
    output_root.mkdir(parents=True, exist_ok=True)
    if not os.access(output_root, os.W_OK):
        raise PermissionError(f"Output directory is not writable: {output_root}")

    print(f"[batch] selected={len(selected)} output={output_root}", flush=True)
    for selected_index, (catalog_index, target) in enumerate(selected, start=args.start):
        if abs(float(target.get("mass_kg", -1.0)) - 0.1) > 1.0e-6:
            raise ValueError(f"Catalog target {catalog_index} is not 0.1 kg")
        target_id, target_name = str(target["id"]), str(target["name"])
        object_dir = output_root / f"{catalog_index:04d}_{target_id}"
        object_dir.mkdir(parents=True, exist_ok=True)
        (object_dir / "object.json").write_text(
            json.dumps(
                {
                    "catalog_index": catalog_index,
                    "id": target_id,
                    "name": target_name,
                    "scale": target["scale"],
                    "mass_kg": target["mass_kg"],
                },
                indent=2,
            )
            + "\n",
            encoding="utf-8",
        )

        existing = success_count(object_dir)
        done_path = object_dir / "done.json"
        if existing >= args.episodes or (done_path.exists() and not args.retry_incomplete):
            print(f"[batch] {selected_index}: skip {target_name} successes={existing}", flush=True)
            continue
        run_number = 1 + len(list(object_dir.glob("run_*")))
        run_dir = object_dir / f"run_{run_number:02d}"
        console_path = object_dir / f"run_{run_number:02d}.console.log"
        command = [
            sys.executable,
            "-m", "workflows.a2d_curobo.collect_inprocess",
            "--target-catalog-path", str(catalog_path),
            "--target-index", str(catalog_index),
            "--output-dir", str(run_dir),
            "--episodes", str(args.episodes - existing),
            "--max-attempts", str(args.max_attempts),
            "--max-minutes", str(args.max_minutes),
            "--num-envs", str(args.num_envs),
            "--sampling-processes", "2",
            "--candidate-pairs", "256",
            "--batch-size", "64",
            "--planning-batch-envs", "8",
            "--seed", str(42 + catalog_index),
            "--device", args.device,
            "--camera-mode", args.camera_mode,
            "--log-level", "quiet",
        ]
        command.append("--gui" if args.gui else "--headless")
        command.append("--record-cameras" if args.record_cameras else "--no-record-cameras")
        command.append("--no-tensorboard")
        print(
            f"[batch] object {selected_index + 1}/{len(targets)}: "
            f"run {target_name} successes={existing}/{args.episodes}",
            flush=True,
        )
        if args.dry_run:
            print(" ".join(command), flush=True)
            continue

        child_env = os.environ.copy()
        child_env.update(PYTHONDONTWRITEBYTECODE="1", PYTHONUNBUFFERED="1")
        if Path("/etc/vulkan/icd.d/nvidia_icd.json").exists():
            child_env.setdefault("VK_ICD_FILENAMES", "/etc/vulkan/icd.d/nvidia_icd.json")
        started = time.time()
        timed_out = interrupted = False
        with console_path.open("w", encoding="utf-8") as console:
            process = subprocess.Popen(
                command, cwd=ROOT, env=child_env, stdout=console,
                stderr=subprocess.STDOUT, start_new_session=True,
            )
            deadline = time.monotonic() + args.hard_timeout_minutes * 60
            next_status = time.monotonic() + args.status_every
            try:
                while process.poll() is None:
                    now = time.monotonic()
                    if now >= deadline:
                        timed_out = True
                        stop_process(process)
                        break
                    if now >= next_status:
                        print(
                            f"[batch] object {selected_index + 1}/{len(targets)} "
                            f"elapsed={(time.time() - started) / 60.0:.1f} min "
                            f"successes={success_count(object_dir)}/{args.episodes} · "
                            f"{latest_collector_status(run_dir)}",
                            flush=True,
                        )
                        next_status = now + args.status_every
                    time.sleep(1.0)
                return_code = process.returncode
            except KeyboardInterrupt:
                interrupted = True
                stop_process(process)
                return_code = process.returncode

        successes = success_count(object_dir)
        if successes >= args.episodes:
            status = "complete"
        elif timed_out:
            status = "timeout"
        elif interrupted:
            status = "interrupted"
        elif successes:
            status = "partial"
        else:
            status = "zero" if return_code == 0 else "error"
        result = {
            "catalog_index": catalog_index, "id": target_id, "name": target_name,
            "status": status, "successes": successes, "return_code": return_code,
            "elapsed_s": round(time.time() - started, 2), "console": str(console_path),
        }
        # A user interruption is resumable: keep partial HDF5 files, but do not
        # mark the object done so the next invocation continues it automatically.
        if not interrupted:
            done_path.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
        with (output_root / "progress.jsonl").open("a", encoding="utf-8") as progress:
            progress.write(json.dumps(result) + "\n")
        print(f"[batch] result: {result}", flush=True)
        if interrupted:
            return 130
        if status == "error":
            return return_code or 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
