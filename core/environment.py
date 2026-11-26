import importlib.metadata
import platform
import subprocess
import sys
from pathlib import Path
from shutil import which


def dependencies():
    return {item.metadata["Name"]: item.version for item in importlib.metadata.distributions()
            if item.metadata.get("Name")}


def environment():
    result = {"python": platform.python_version(), "os": platform.platform(),
              "isolated_environment": sys.prefix != sys.base_prefix,
              "virtual_environment": Path(sys.prefix).name if sys.prefix != sys.base_prefix else None,
              "dependencies": dependencies()}
    for label, cmd in (
        ("nvidia_driver", ["nvidia-smi", "--query-gpu=name,memory.total,driver_version", "--format=csv,noheader"]),
        ("cuda_toolkit", ["nvcc", "--version"]),
    ):
        try:
            result[label] = subprocess.check_output(cmd, text=True, timeout=10).strip()
        except (OSError, subprocess.SubprocessError):
            result[label] = None
    try:
        import torch
        result["pytorch"] = {"version": torch.__version__, "cuda_build": torch.version.cuda,
                             "cuda_available": torch.cuda.is_available()}
        if result["pytorch"]["cuda_available"]:
            value = torch.ones(4, device="cuda")
            result["pytorch"]["cuda_allocation_test"] = bool(value.is_cuda and value.sum().item() == 4)
            result["pytorch"]["gpu"] = torch.cuda.get_device_name()
            result["pytorch"]["compute_capability"] = torch.cuda.get_device_capability()
            del value
            torch.cuda.empty_cache()
    except ImportError:
        result["pytorch"] = {"status": "unavailable", "reason": "PyTorch is absent from this environment"}
    except (RuntimeError, OSError) as exc:
        result["pytorch"] = {"status": "unavailable", "reason": type(exc).__name__}
    return result


def git_commit(root):
    candidates = [which("git")]
    if sys.platform == "win32":
        import os
        if os.environ.get("ProgramFiles"):
            candidates.append(str(Path(os.environ["ProgramFiles"]) / "Git" / "cmd" / "git.exe"))
    for executable in filter(None, candidates):
        try:
            return subprocess.check_output([executable, "-C", str(root), "rev-parse", "HEAD"],
                                           text=True, stderr=subprocess.DEVNULL, timeout=5).strip()
        except (OSError, subprocess.SubprocessError):
            continue
    return None
