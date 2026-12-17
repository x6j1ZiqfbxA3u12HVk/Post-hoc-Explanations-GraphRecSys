"""Console monitor for training and experiment runs.

Reads the status file written by `utils.runtime.LiveStatusTracker` and shows the
current stage, progress, metrics, and completed and upcoming stages.

Usage:
    python dashboard.py          # refresh until Ctrl+C
    python dashboard.py --once   # print one snapshot and exit
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import sys
import time

from utils.runtime import STATUS_FILE, set_low_dashboard_priority


def _fmt_duration(seconds: float) -> str:
    sec = max(0, int(seconds))
    m, s = divmod(sec, 60)
    h, m = divmod(m, 60)
    if h > 0:
        return f"{h:d}h {m:02d}m {s:02d}s"
    return f"{m:02d}m {s:02d}s"


def _progress_bar(cur: int, tot: int, width: int = 34) -> str:
    tot = max(tot, 1)
    ratio = min(max(cur / tot, 0.0), 1.0)
    filled = int(round(ratio * width))
    bar = "#" * filled + "-" * (width - filled)
    return f"[{bar}] {100.0 * ratio:5.1f}% ({cur}/{tot})"


def _worker_resource_line(pid: int | None) -> str:
    if not pid:
        return "Worker process: idle"
    try:
        import psutil

        proc = psutil.Process(int(pid))
        if not proc.is_running():
            return f"Worker PID {pid}: finished"
        mem_mb = proc.memory_info().rss / (1024 * 1024)
        threads = proc.num_threads()
        return f"Worker PID {pid}: ACTIVE | OS Threads={threads} | RAM={mem_mb:.0f} MB"
    except Exception:
        return f"Worker PID {pid}: inactive"


def render_snapshot(status_path: Path = STATUS_FILE) -> str:
    width = 82
    sep = "=" * width
    thin = "-" * width

    if not status_path.exists():
        return "\n".join(
            [
                sep,
                " POST-HOC EXPLANATION RS — LIVE TRAINING & EXPERIMENT DASHBOARD",
                sep,
                " Status : Waiting for a training or experiment run to start...",
                " Tip    : Run `python -m experiments.run_experiment` in another terminal.",
                sep,
            ]
        )

    try:
        data = json.loads(status_path.read_text(encoding="utf-8"))
    except Exception:
        return "Reading latest status snapshot..."

    now = time.time()
    started_at = float(data.get("started_at", now))
    stage_started = float(data.get("stage_started_at", started_at))
    status = str(data.get("status", "running")).upper()
    rt = data.get("runtime", {})
    pid = rt.get("pid")
    threads = rt.get("torch_threads", rt.get("configured_threads", "?"))
    logical = rt.get("logical_cpus", "?")
    prio = rt.get("priority", "NORMAL")
    gpu_name = rt.get("gpu_name", "None")
    gpu_vram = rt.get("gpu_vram_gb", 0.0)
    gpu_str = f"{gpu_name} ({gpu_vram:.1f} GB)" if gpu_vram else str(gpu_name)

    cur = int(data.get("progress_current", 0))
    tot = max(int(data.get("progress_total", 1)), 1)
    unit = str(data.get("unit", "steps"))
    stage_elapsed = max(now - stage_started, 0.001)

    eta_str = "--:--"
    if 0 < cur < tot and status == "RUNNING":
        rate = cur / stage_elapsed
        if rate > 0:
            eta_str = _fmt_duration((tot - cur) / rate)
    elif cur >= tot:
        eta_str = "00m 00s"

    lines = [
        sep,
        f" {data.get('title', 'POST-HOC EXPLANATION RS')}  [{status}]",
        sep,
        f" GPU     : {gpu_str}",
        f" CPU     : {threads}/{logical} Threads | Priority: {prio} | Elapsed: {_fmt_duration(now - started_at)}",
        f" Process : {_worker_resource_line(pid)}",
        thin,
        f" CURRENT : {data.get('current_stage', 'Idle')}",
        f" Progress: {_progress_bar(cur, tot)} {unit} | ETA: {eta_str}",
    ]

    metrics = data.get("metrics", {})
    if metrics:
        m_parts = []
        for k, v in metrics.items():
            if isinstance(v, float):
                m_parts.append(f"{k}={v:.4f}")
            else:
                m_parts.append(f"{k}={v}")
        lines.append(" Metrics : " + "  |  ".join(m_parts))

    lines.append(thin)
    completed = data.get("completed_stages", [])
    lines.append(f" COMPLETED ({len(completed)}):")
    if completed:
        for item in completed[-5:]:
            lines.append(f"   [OK]   {item}")
    else:
        lines.append("   (none yet)")

    upcoming = data.get("upcoming_stages", [])
    lines.append(f" WHAT'S NEXT ({len(upcoming)}):")
    if upcoming:
        for item in upcoming[:5]:
            lines.append(f"   [NEXT] {item}")
    else:
        lines.append("   (pipeline finalising / complete)")

    logs = data.get("recent_logs", [])
    if logs:
        lines.append(thin)
        lines.append(" RECENT ACTIVITY:")
        for entry in logs[-5:]:
            lines.append(f"   {entry}")

    lines.append(sep)
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description="Lightweight live experiment dashboard.")
    parser.add_argument("--once", action="store_true", help="Print a single snapshot and exit")
    parser.add_argument("--interval", type=float, default=1.5, help="Refresh interval in seconds")
    args = parser.parse_args()

    set_low_dashboard_priority()
    if sys.platform == "win32":
        os.system("")  # enables ANSI escape sequences in the Windows console

    if args.once:
        print(render_snapshot())
        return

    sys.stdout.write("\033[2J\033[H")
    sys.stdout.flush()
    try:
        while True:
            frame = render_snapshot()
            # Overwrite in place and clear line/screen tails to avoid flicker.
            padded = "\n".join(line + "\033[K" for line in frame.splitlines()) + "\033[J\n"
            sys.stdout.write("\033[H" + padded)
            sys.stdout.flush()
            time.sleep(max(args.interval, 0.5))
    except KeyboardInterrupt:
        print("\nDashboard closed.")


if __name__ == "__main__":
    main()
