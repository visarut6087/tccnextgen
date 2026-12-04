import os
import subprocess
from pathlib import Path
from urllib.parse import urlsplit

from core.config import EXPERIMENTS
from core.dataset import open_pilot
from core.environment import environment, git_commit
from core.evaluator import prediction_data
from core.remote_client import DEFAULT_URL, RemoteClient
from core.storage import atomic_file, read_json, write_json


def git_paths(project, *arguments):
    try:
        result = subprocess.check_output(
            ["git", "-C", str(project), *arguments],
            stderr=subprocess.DEVNULL, timeout=5,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    return result.decode("utf-8", errors="replace").splitlines()


def api_configuration():
    try:
        client = RemoteClient.from_env()
        host = urlsplit(client.url).hostname
        return {"protocol": client.protocol, "configured": bool(client.key),
                "expected_host": host == "aichat.rtarf.mi.th",
                "expected_model": client.model == "Qwen3.8-Flash-Next",
                "loopback": host in {"localhost", "127.0.0.1", "::1"}}
    except ValueError:
        return {"configured": False, "reason": "Missing or invalid API configuration"}


def baseline_status(artifacts, dataset):
    try:
        pilot, _, _ = open_pilot(dataset)
    except FileNotFoundError:
        return {"status": "blocked", "reason": "No frozen baseline pilot"}
    except (ValueError, KeyError, TypeError):
        return {"status": "blocked", "reason": "Frozen pilot failed integrity checks"}
    result = {}
    for name in EXPERIMENTS:
        path = artifacts / "experiments" / name
        if not (path / "config.json").is_file():
            result[name] = {"status": "missing", "successful": 0}
            continue
        try:
            # The legacy reader can recover a torn journal. An audit leaves it for resume.
            raw = (path / "predictions.jsonl").read_bytes() if (path / "predictions.jsonl").exists() else b""
            if raw and not raw.endswith(b"\n"):
                result[name] = {"status": "resume_required", "reason": "Journal has an unterminated record"}
                continue
            latest, _, config, _ = prediction_data(path, name, pilot)
            count = sum(row["status"] == "success" and bool(row.get("prediction_th"))
                        for row in latest.values())
            result[name] = {"status": "coverage_available" if count else "missing",
                            "successful": count, "config_hash": config["config_hash"]}
        except (OSError, ValueError, KeyError, TypeError):
            result[name] = {"status": "incompatible", "reason": "Prediction integrity check failed"}
    return {"status": "audited", "pilot_size": pilot["actual"], "configurations": result}


def source_audit(project, artifacts, dataset, input_paths=None):
    reports = artifacts / "reports"
    research_root = artifacts / "research"
    env = environment()
    api = api_configuration()
    tracked = git_paths(project, "ls-files") or []
    dirty = git_paths(project, "status", "--porcelain=v1", "--untracked-files=all")
    local_env = os.environ.get("OLLAMA_URL", DEFAULT_URL)
    status = {
        "source_commit": git_commit(project),
        "git_change_count": len(dirty) if dirty is not None else None,
        "tracked_env_files": [path for path in tracked if Path(path).name == ".env"],
        "environment": {"python": env["python"], "pytorch": env.get("pytorch"),
                        "nvidia_driver": env["nvidia_driver"]},
        "api": {**api, "default_endpoint": local_env == DEFAULT_URL},
        "baseline": baseline_status(artifacts, dataset),
        "inputs": {name: len(list(path.glob("*.srt"))) if path.is_dir() else 0
                   for name, path in {"chinese": dataset / "chinese",
                                      "thai_gold": dataset / "thai_gold"}.items()},
        "report_files": sorted(path.name for path in reports.iterdir() if path.is_file())
                        if reports.is_dir() else [],
    }
    inventory_path = research_root / "reports" / "input_inventory.json"
    if input_paths is not None or inventory_path.exists():
        status["research_inputs"] = input_paths if input_paths is not None else read_json(inventory_path)
    research = research_root / "dataset" / "split_manifest.json"
    if research.exists():
        status["research_dataset"] = read_json(research)
    study_status = research_root / "stage_status.json"
    if study_status.exists():
        status["stages"] = read_json(study_status)
    write_json(reports / "environment_report.json", env)
    write_json(reports / "project_status.json", status)
    inventory = {
        "CLI": [path for path in tracked if path == "run_experiment.py"],
        "Configuration and dependencies": [
            path for path in tracked if path.startswith(("configs/", "requirements"))],
        "Core": [path for path in tracked if path.startswith("core/")],
        "Prompts": [path for path in tracked if path.startswith("prompts/")],
        "Tests": [path for path in tracked if path.startswith("tests/")],
    }
    lines = ["# DramaRAG source audit", "", f"Source commit `{status['source_commit']}`.",
             f"Baseline status is `{status['baseline']['status']}`.",
             f"The default dataset folders contain {status['inputs']['chinese']} Chinese and "
             f"{status['inputs']['thai_gold']} Thai Gold.",
             f"The configured endpoint matches the study host: {api.get('expected_host', False)}.",
             "Baseline coverage is inspected separately from provenance. "
             "Coverage alone cannot establish that predictions came from a live server.", ""]
    if status.get("research_inputs"):
        supplied = status["research_inputs"]
        lines.extend([f"The research manifest supplied {supplied['supplied_pairs']} paired records. "
                      f"Inventory found {len(supplied.get('unpaired_files', []))} unpaired SRT files.",
                      ""])
    lines.extend(f"- **{topic}** {', '.join(paths)}" for topic, paths in inventory.items())
    with atomic_file(reports / "source_audit.md") as stream:
        stream.write("\n".join(lines) + "\n")
    return status
