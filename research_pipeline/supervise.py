import argparse
import os
import subprocess
import sys
import time
from pathlib import Path

from core.storage import read_json, read_rows, workspace_lock, write_json
from run_experiment import PROJECT

FATAL = {"HTTP 401", "HTTP 403", "HTTP 429", "API connection or timeout",
         "API request could not be encoded", "API reported a different served model"}
JOURNALS = {"predictions.jsonl", "evaluation.jsonl", "errors.jsonl", "scores.jsonl", "rules.jsonl",
            "candidate.jsonl"}


def snapshot(project):
    folders = [project / "experiments", project / "research/runs", project / "research/optimization"]
    successful, failures = set(), {}
    for folder in folders:
        for path in folder.rglob("*.jsonl"):
            if path.name not in JOURNALS:
                continue
            rel = path.relative_to(project).as_posix()
            latest = {row["sample_id"]: row for row in read_rows(path) if "sample_id" in row}
            for sid, row in latest.items():
                if row.get("status") != "failed":
                    successful.add((rel, sid))
                elif row.get("error_message") in FATAL:
                    failures[(rel, sid)] = row["error_message"]
    return successful, failures


def supervise(project, windows, seconds):
    root = project / "research"
    path = root / "supervisor_status.json"
    stage_status = root / "stage_status.json"
    state = {"pid": os.getpid(), "status": "waiting", "window_limit": windows,
             "call_ceiling": windows * 250, "windows_started": 0, "successful_rows_added": 0,
             "calls_reserved": 0}
    deadline = time.monotonic() + seconds
    write_json(path, state)
    while time.monotonic() < deadline:
        try:
            with workspace_lock(project):
                before, known_failures = snapshot(project)
            break
        except ValueError:
            time.sleep(5)
    else:
        write_json(path, {**state, "status": "paused", "reason": "Workspace remained busy."})
        return 1
    state["status"] = "active"
    reason = "Configured window budget reached."
    for index in range(windows):
        if (root / "supervisor.stop").is_file():
            reason = "Pause requested between windows."
            break
        remaining = int(deadline - time.monotonic())
        if remaining < 30:
            reason = "Configured total runtime budget reached."
            break
        state["windows_started"] = index + 1
        write_json(path, state)
        print(f"Starting bounded window {index + 1}/{windows}", flush=True)
        env = dict(os.environ)
        cuda = project / ".nenv/comet_cuda"
        ready = cuda / ".verified"
        if ready.is_file():
            env["PYTHONPATH"] = os.pathsep.join(filter(None, (str(cuda), env.get("PYTHONPATH"))))
        command = [sys.executable, "-u", "run_experiment.py", "run-all", "--pilot-size", "200", "--resume",
                   "--max-api-calls", "250", "--max-tokens", "1000000", "--max-runtime", str(min(900, remaining))]
        receipt = root / "last_budget_window.json"
        before_receipt = receipt.stat().st_mtime_ns if receipt.is_file() else None
        result = subprocess.run(command, cwd=project, env=env, check=False)
        if receipt.is_file() and receipt.stat().st_mtime_ns != before_receipt:
            state["calls_reserved"] += read_json(receipt)["calls_reserved"]
        after, failures = snapshot(project)
        state["successful_rows_added"] += len(after - before)
        before = after
        new_errors = sorted({reason for key, reason in failures.items() if known_failures.get(key) != reason})
        known_failures = failures
        write_json(path, state)
        stages = read_json(stage_status) if stage_status.is_file() else {}
        if result.returncode == 0:
            reason = "Research pipeline completed."
            state["status"] = "complete"
            break
        if new_errors:
            reason = "API stopped the run: " + ", ".join(new_errors)
            break
        if not state["successful_rows_added"] or not any(
                item.get("status") == "complete" for item in stages.values()):
            reason = "No verified checkpoint progress."
            break
        if index and not len(after - last_window):
            reason = "The last window produced no new checkpoint rows."
            break
        last_window = after
        time.sleep(5)
    if state["status"] == "active":
        state["status"] = "paused"
    state["reason"] = reason
    write_json(path, state)
    print(reason, flush=True)
    return int(state["status"] != "complete")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--windows", type=int, required=True)
    parser.add_argument("--max-seconds", type=int, required=True)
    args = parser.parse_args()
    if not 1 <= args.windows <= 120 or not 30 <= args.max_seconds <= 43200:
        parser.error("Choose 1–120 windows and 30–43,200 seconds.")
    with workspace_lock(PROJECT / "research" / "supervisor_lock"):
        return supervise(PROJECT, args.windows, args.max_seconds)


if __name__ == "__main__":
    raise SystemExit(main())
