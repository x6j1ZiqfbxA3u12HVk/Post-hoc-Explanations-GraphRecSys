"""Device selection, thread and process-priority configuration, and the live status file."""
from __future__ import annotations

import ctypes
import json
import os
from pathlib import Path
import sys
import time
from typing import Mapping, Sequence

import config

STATUS_FILE = config.RESULTS_DIR / "live_status.json"


def get_default_device() -> str:
    """Return `'cuda'` when a CUDA or ROCm device is available, else `'cpu'`."""
    try:
        import torch

        if torch.cuda.is_available():
            return "cuda"
    except Exception:
        pass
    return "cpu"


def configure_compute_runtime(
    high_priority: bool = True,
    num_threads: int | None = None,
) -> dict[str, object]:
    """Set thread counts for BLAS/OpenMP/torch, detect the GPU and optionally raise process priority."""
    logical_cpus = os.cpu_count() or 8
    threads = int(num_threads) if num_threads is not None else int(logical_cpus)

    for env_var in (
        "OMP_NUM_THREADS",
        "MKL_NUM_THREADS",
        "OPENBLAS_NUM_THREADS",
        "NUMEXPR_NUM_THREADS",
        "VECLIB_MAXIMUM_THREADS",
    ):
        os.environ[env_var] = str(threads)

    torch_threads = threads
    device_str = "cpu"
    gpu_name = "None (CPU only)"
    gpu_vram_gb = 0.0
    try:
        import torch

        torch.set_num_threads(threads)
        try:
            torch.set_num_interop_threads(max(1, threads // 2))
        except RuntimeError:
            pass
        torch_threads = int(torch.get_num_threads())
        if torch.cuda.is_available():
            device_str = "cuda"
            gpu_name = str(torch.cuda.get_device_name(0))
            props = torch.cuda.get_device_properties(0)
            gpu_vram_gb = round(float(props.total_memory) / (1024**3), 2)
    except ImportError:
        pass

    priority_label = "NORMAL"
    if high_priority:
        priority_label = _set_process_priority_high()

    return {
        "pid": os.getpid(),
        "device": device_str,
        "gpu_name": gpu_name,
        "gpu_vram_gb": gpu_vram_gb,
        "logical_cpus": logical_cpus,
        "configured_threads": threads,
        "torch_threads": torch_threads,
        "priority": priority_label,
    }


def set_low_dashboard_priority() -> None:
    """Run the dashboard at below-normal priority so it does not compete with workers."""
    try:
        import psutil

        if sys.platform == "win32":
            psutil.Process().nice(psutil.BELOW_NORMAL_PRIORITY_CLASS)
        else:
            psutil.Process().nice(10)
    except Exception:
        pass


def _set_process_priority_high() -> str:
    try:
        import psutil

        proc = psutil.Process()
        if sys.platform == "win32":
            proc.nice(psutil.HIGH_PRIORITY_CLASS)
            return "HIGH_PRIORITY_CLASS"
        proc.nice(-10)
        return "HIGH (nice=-10)"
    except Exception:
        if sys.platform == "win32":
            try:
                HIGH_PRIORITY_CLASS = 0x00000080
                handle = ctypes.windll.kernel32.GetCurrentProcess()
                if ctypes.windll.kernel32.SetPriorityClass(handle, HIGH_PRIORITY_CLASS):
                    return "HIGH_PRIORITY_CLASS"
            except Exception:
                pass
    return "NORMAL"


class LiveStatusTracker:
    """Throttled, atomically replaced JSON status file read by `dashboard.py`."""

    def __init__(
        self,
        title: str = "Post-hoc Explanation RS — Experiment Pipeline",
        upcoming_stages: Sequence[str] = (),
        runtime_info: Mapping[str, object] | None = None,
        status_path: Path = STATUS_FILE,
        min_write_interval: float = 0.6,
    ):
        self.status_path = Path(status_path)
        self.min_write_interval = float(min_write_interval)
        self._last_write = 0.0
        self.started_at = time.time()

        self.state: dict[str, object] = {
            "title": title,
            "status": "running",
            "started_at": self.started_at,
            "updated_at": self.started_at,
            "runtime": dict(runtime_info) if runtime_info else {"pid": os.getpid()},
            "current_stage": "Initialising...",
            "progress_current": 0,
            "progress_total": 1,
            "unit": "steps",
            "stage_started_at": self.started_at,
            "metrics": {},
            "completed_stages": [],
            "upcoming_stages": list(upcoming_stages),
            "recent_logs": [],
        }
        self._flush(force=True)

    def start_stage(
        self,
        stage_name: str,
        total: int = 100,
        unit: str = "steps",
        upcoming_stages: Sequence[str] | None = None,
    ) -> None:
        now = time.time()
        self.state["current_stage"] = stage_name
        self.state["progress_current"] = 0
        self.state["progress_total"] = max(int(total), 1)
        self.state["unit"] = unit
        self.state["stage_started_at"] = now
        self.state["metrics"] = {}
        if upcoming_stages is not None:
            self.state["upcoming_stages"] = list(upcoming_stages)
        else:
            self._advance_upcoming(stage_name)
        self.log(f"Started: {stage_name}")
        self._flush(force=True)

    def _advance_upcoming(self, stage_name: str) -> None:
        """Pop `stage_name` (and any skipped earlier stages before it) from `upcoming_stages`."""
        upcoming: list[str] = list(self.state.get("upcoming_stages", []))  # type: ignore[arg-type]
        if not upcoming:
            return
        needle = stage_name.strip().lower()
        match_idx: int | None = None
        for idx, item in enumerate(upcoming):
            low = item.strip().lower()
            if low == needle or low in needle or needle in low:
                match_idx = idx
                break
        if match_idx is not None:
            # Also drop earlier queued stages that were skipped (e.g. loaded from cache).
            self.state["upcoming_stages"] = upcoming[match_idx + 1 :]

    def pop_upcoming(self, stage_name: str) -> None:
        """Explicitly remove a stage from `upcoming_stages` (e.g. when satisfied from cache)."""
        self._advance_upcoming(stage_name)
        self._flush(force=True)

    def update(
        self,
        current: int | None = None,
        total: int | None = None,
        metrics: Mapping[str, object] | None = None,
        force: bool = False,
    ) -> None:
        if current is not None:
            self.state["progress_current"] = int(current)
        if total is not None:
            self.state["progress_total"] = max(int(total), 1)
        if metrics:
            merged = dict(self.state.get("metrics", {}))  # type: ignore[arg-type]
            merged.update(metrics)
            self.state["metrics"] = merged
        self._flush(force=force)

    def complete_stage(self, summary_line: str | None = None) -> None:
        label = summary_line or str(self.state["current_stage"])
        completed: list[str] = list(self.state["completed_stages"])  # type: ignore[arg-type]
        completed.append(label)
        self.state["completed_stages"] = completed
        self.state["progress_current"] = self.state["progress_total"]
        self.log(f"Finished: {label}")
        self._flush(force=True)

    def finish_all(self, summary_line: str = "All experiments and figures completed.") -> None:
        self.state["status"] = "completed"
        self.state["current_stage"] = summary_line
        self.state["upcoming_stages"] = []
        self.log(summary_line)
        self._flush(force=True)

    def log(self, message: str) -> None:
        stamp = time.strftime("%H:%M:%S")
        logs: list[str] = list(self.state["recent_logs"])  # type: ignore[arg-type]
        logs.append(f"[{stamp}] {message}")
        self.state["recent_logs"] = logs[-8:]

    def _flush(self, force: bool = False) -> None:
        now = time.time()
        if not force and (now - self._last_write) < self.min_write_interval:
            return
        self.state["updated_at"] = now
        self.status_path.parent.mkdir(parents=True, exist_ok=True)
        tmp_path = self.status_path.with_suffix(".tmp")
        try:
            tmp_path.write_text(json.dumps(self.state, indent=2), encoding="utf-8")
            os.replace(tmp_path, self.status_path)
            self._last_write = now
        except OSError:
            pass
