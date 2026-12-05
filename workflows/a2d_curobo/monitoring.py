"""Collection log streams, terminal progress and TensorBoard output."""

from __future__ import annotations

import atexit
import os
from pathlib import Path
import sys
import threading
from typing import Any
from collections import Counter
from dataclasses import dataclass, field
import time


_RUN_LOG_FILE: Any | None = None


_LOG_LEVEL = "info"


_TERMINAL_OUT: Any = sys.__stdout__


_TERMINAL_ERR: Any = sys.__stderr__


class _TeeTextStream:
    def __init__(self, *streams: Any) -> None:
        self._streams = streams
        self._lock = threading.RLock()

    @property
    def encoding(self) -> str:
        return str(getattr(self._streams[0], "encoding", "utf-8"))

    @property
    def errors(self) -> str:
        return str(getattr(self._streams[0], "errors", "replace"))

    def write(self, data: str) -> int:
        with self._lock:
            for stream in self._streams:
                stream.write(data)
        return len(data)

    def flush(self) -> None:
        with self._lock:
            for stream in self._streams:
                stream.flush()

    def isatty(self) -> bool:
        return any(stream.isatty() for stream in self._streams)

    def fileno(self) -> int:
        return self._streams[0].fileno()

    def writable(self) -> bool:
        return True


def _configure_run_log(output_root: Path, log_level: str) -> Path:
    """Send all detail to run.log; the terminal gets only console() lines unless debug."""
    global _RUN_LOG_FILE, _LOG_LEVEL, _TERMINAL_OUT, _TERMINAL_ERR
    log_path = output_root / "run.log"
    log_file = log_path.open("a", encoding="utf-8", buffering=1)
    _RUN_LOG_FILE = log_file
    _LOG_LEVEL = log_level
    sys.stdout.flush()
    sys.stderr.flush()
    saved_fds: tuple[int, int] | None = None
    if log_level == "debug":
        _TERMINAL_OUT = sys.__stdout__
        _TERMINAL_ERR = sys.__stderr__
        sys.stdout = _TeeTextStream(sys.__stdout__, log_file)
    else:
        # Keep private handles on the terminal for the progress view and errors,
        # then point fds 1/2 at run.log so raw writes (Isaac C++, child-process
        # startup output) cannot scroll through the live panel.
        saved_fds = (os.dup(1), os.dup(2))
        _TERMINAL_OUT = os.fdopen(os.dup(saved_fds[0]), "w", buffering=1, encoding="utf-8")
        _TERMINAL_ERR = os.fdopen(os.dup(saved_fds[1]), "w", buffering=1, encoding="utf-8")
        os.dup2(log_file.fileno(), 1)
        os.dup2(log_file.fileno(), 2)
        sys.stdout = _TeeTextStream(log_file)
    # Errors and tracebacks stay visible in every mode.
    sys.stderr = _TeeTextStream(_TERMINAL_ERR, log_file)

    def close_log() -> None:
        sys.stdout.flush()
        sys.stderr.flush()
        sys.stdout = sys.__stdout__
        sys.stderr = sys.__stderr__
        if saved_fds is not None:
            os.dup2(saved_fds[0], 1)
            os.dup2(saved_fds[1], 2)
        log_file.close()

    atexit.register(close_log)
    print(f"[a2d-curobo-inprocess] run log: {log_path}")
    return log_path


def terminal_out() -> Any:
    return _TERMINAL_OUT


def terminal_err() -> Any:
    return _TERMINAL_ERR


def _console(message: str, *, force: bool = False) -> None:
    """Write one line to run.log and, unless quiet, to the terminal."""
    print(message)
    if _LOG_LEVEL == "debug":
        return
    if _LOG_LEVEL == "quiet" and not force:
        return
    _TERMINAL_OUT.write(message + "\n")
    _TERMINAL_OUT.flush()


FAILURE_LABELS = {
    "no_plan": "no plan",
    "no_candidates": "no candidates",
    "invalid_scene": "invalid scene",
    "sampling_worker": "sampling worker",
    "lift_low": "lift too low",
    "lift_wrist_err": "lift wrist error",
    "grasp_not_ready": "grasp not ready",
    "missing_wrist_pose": "missing wrist pose",
    "missing_hand_qpos": "missing hand qpos",
    "other": "other",
}


LIVE_REFRESH_S = 1.0


TENSORBOARD_EVERY_S = 10.0


def format_duration(seconds: float) -> str:
    seconds = max(0, int(seconds))
    hours, remainder = divmod(seconds, 3600)
    minutes = remainder // 60
    if hours:
        return f"{hours} h {minutes} min"
    if minutes:
        return f"{minutes} min"
    return f"{seconds} s"


def failure_text(counts: Counter[str], limit: int | None = None) -> str:
    return (
        ", ".join(
            f"{FAILURE_LABELS.get(key, key)} {count}" for key, count in counts.most_common(limit)
        )
        or "none"
    )


def _percent(value: float | None, digits: int = 0) -> str:
    return "--" if value is None else f"{value:.{digits}f}%"


@dataclass
class Snapshot:
    saved: int
    successful: int
    target: int
    elapsed_s: float
    ticks: int
    execution_success: float | None
    planning_success: float | None
    envs: dict[str, int]
    failures: Counter[str] = field(default_factory=Counter)

    @property
    def rate_per_min(self) -> float:
        return 60.0 * self.successful / max(1e-6, self.elapsed_s)

    def time_left(self) -> str:
        if self.rate_per_min <= 0.0:
            return "estimating"
        remaining_s = 60.0 * max(0, self.target - self.successful) / self.rate_per_min
        finish = time.strftime("%H:%M", time.localtime(time.time() + remaining_s))
        return f"about {format_duration(remaining_s)} (done ~{finish})"


class CollectionProgress:
    """Live panel on a terminal; periodic lines otherwise; optional TensorBoard."""

    def __init__(
        self,
        *,
        log_level: str,
        status_every_s: float,
        tensorboard_dir: Path | None,
        terminal: Any = None,
    ) -> None:
        self._terminal = terminal if terminal is not None else sys.__stdout__
        self._log_level = log_level
        self._status_every_s = status_every_s
        self._live = None
        self._writer = None
        self._last_draw_s = 0.0
        self._last_line_s = time.perf_counter()
        self._last_tb_s = 0.0
        self._last_ticks = 0
        self._last_tick_time_s = time.perf_counter()
        self._ticks_per_s = 0.0
        self._line_failures: Counter[str] = Counter()

        if log_level == "info" and self._terminal.isatty():
            from rich.console import Console
            from rich.live import Live

            self._live = Live(
                console=Console(file=self._terminal),
                refresh_per_second=2,
                redirect_stdout=False,
                redirect_stderr=False,
                transient=False,
            )
            self._live.start()

        if tensorboard_dir is not None:
            try:
                from torch.utils.tensorboard import SummaryWriter

                self._writer = SummaryWriter(log_dir=str(tensorboard_dir), flush_secs=10)
            except Exception as exc:  # noqa: BLE001 - optional viewer only
                print(f"[datagen] tensorboard disabled: {type(exc).__name__}: {exc}")

    def update(self, snapshot: Snapshot) -> None:
        now_s = time.perf_counter()
        if now_s - self._last_tick_time_s >= LIVE_REFRESH_S:
            self._ticks_per_s = (snapshot.ticks - self._last_ticks) / (
                now_s - self._last_tick_time_s
            )
            self._last_ticks = snapshot.ticks
            self._last_tick_time_s = now_s

        if self._live is not None:
            if now_s - self._last_draw_s >= LIVE_REFRESH_S:
                self._live.update(self._panel(snapshot))
                self._last_draw_s = now_s
        elif now_s - self._last_line_s >= self._status_every_s:
            self._print_lines(snapshot)
            self._last_line_s = now_s

        if self._writer is not None and now_s - self._last_tb_s >= TENSORBOARD_EVERY_S:
            self._write_scalars(snapshot)
            self._last_tb_s = now_s

    def close(self, snapshot: Snapshot) -> list[str]:
        if self._live is not None:
            self._live.update(self._panel(snapshot))
            self._live.stop()
            self._live = None
        if self._writer is not None:
            self._write_scalars(snapshot)
            self._writer.close()
            self._writer = None
        return [
            f"[datagen] Done: saved {snapshot.saved} trajectories in "
            f"{format_duration(snapshot.elapsed_s)}, "
            f"{60.0 * snapshot.saved / max(1e-6, snapshot.elapsed_s):.2f} trajectories/min",
            f"[datagen] Success rate: execution {_percent(snapshot.execution_success, 1)}, "
            f"planning {_percent(snapshot.planning_success, 1)}",
            f"[datagen] Main failure causes: {failure_text(snapshot.failures, 4)}",
        ]

    def _panel(self, snapshot: Snapshot) -> Any:
        from rich.panel import Panel
        from rich.progress_bar import ProgressBar
        from rich.table import Table

        progress = Table.grid(padding=(0, 1))
        progress.add_row(
            ProgressBar(total=max(1, snapshot.target), completed=snapshot.saved, width=36),
            f"{snapshot.saved} / {snapshot.target}",
            f"{100.0 * snapshot.saved / max(1, snapshot.target):.0f}%",
        )

        table = Table.grid(padding=(0, 2))
        table.add_column(style="bold")
        table.add_column()
        table.add_row("Saved trajectories", progress)
        table.add_row("Speed", f"{snapshot.rate_per_min:.1f} trajectories/min")
        table.add_row("Time left", snapshot.time_left())
        table.add_row("Elapsed", format_duration(snapshot.elapsed_s))
        table.add_row(
            "Success rate",
            f"execution {_percent(snapshot.execution_success)}   "
            f"planning {_percent(snapshot.planning_success)}",
        )
        table.add_row("Simulation", f"{self._ticks_per_s:.0f} steps/s")
        table.add_row(
            "Environments",
            " · ".join(f"{name} {count}" for name, count in snapshot.envs.items()),
        )
        table.add_row("Failures (total)", failure_text(snapshot.failures, 5))
        return Panel(table, title="A2D grasp data collection", border_style="cyan")

    def _print_lines(self, snapshot: Snapshot) -> None:
        if self._log_level == "quiet":
            return
        recent = snapshot.failures - self._line_failures
        self._line_failures = Counter(snapshot.failures)
        lines = [
            f"[{time.strftime('%H:%M:%S')}] saved {snapshot.saved}/{snapshot.target} "
            f"({100.0 * snapshot.saved / max(1, snapshot.target):.0f}%) · "
            f"{snapshot.rate_per_min:.1f} trajectories/min · {snapshot.time_left()}",
            f"           success: execution {_percent(snapshot.execution_success)}, "
            f"planning {_percent(snapshot.planning_success)} · "
            f"simulation {self._ticks_per_s:.0f} steps/s",
            "           envs: "
            + ", ".join(f"{name} {count}" for name, count in snapshot.envs.items())
            + f" · failures in last {self._status_every_s:.0f}s: {failure_text(recent)}",
        ]
        for line in lines:
            print(line)
            if self._log_level != "debug":
                self._terminal.write(line + "\n")
        self._terminal.flush()

    def _write_scalars(self, snapshot: Snapshot) -> None:
        step = int(snapshot.elapsed_s)
        writer = self._writer
        writer.add_scalar("progress/saved_trajectories", snapshot.saved, step)
        writer.add_scalar("progress/trajectories_per_min", snapshot.rate_per_min, step)
        if snapshot.execution_success is not None:
            writer.add_scalar("success/execution_pct", snapshot.execution_success, step)
        if snapshot.planning_success is not None:
            writer.add_scalar("success/planning_pct", snapshot.planning_success, step)
        writer.add_scalar("simulation/steps_per_s", self._ticks_per_s, step)
        for name, count in snapshot.envs.items():
            writer.add_scalar(f"envs/{name}", count, step)
        for key, count in snapshot.failures.items():
            writer.add_scalar(f"failures_total/{key}", count, step)
