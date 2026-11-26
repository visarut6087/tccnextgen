import os
from pathlib import Path

from .storage import digest, file_hash, read_json

EXPERIMENTS = {
    "B0": (0, 0, False, False), "B1": (3, 0, False, False), "B2": (0, 3, False, False),
    "B3": (3, 3, False, False), "B4": (5, 5, False, False), "B5": (3, 3, True, False),
    "B6": (1, 1, True, True),
}
PROMPTS = ("translation", "emotion_analysis", "adaptive_context", "evaluation", "error_analysis")


def experiment_configs(path):
    raw = read_json(path)
    for key, values in EXPERIMENTS.items():
        item = raw[key]
        fields = ("previous", "next", "emotion", "adaptive")
        if any(type(item[field]) is not type(value) or item[field] != value
               for field, value in zip(fields, values)):
            raise ValueError(f"Experiment {key} must match the Phase 1 design.")
    return raw


def environment_int(name, default, minimum=None):
    try:
        value = int(os.environ.get(name, default))
    except ValueError:
        raise ValueError(f"{name} must be an integer.") from None
    if minimum is not None and value < minimum:
        raise ValueError(f"{name} must be at least {minimum}.")
    return value


def settings_from(path):
    settings = read_json(path)
    temperature = os.environ.get("TEMPERATURE")
    if temperature is not None:
        try:
            settings["temperature"] = float(temperature) if temperature.strip() else None
        except ValueError:
            raise ValueError("TEMPERATURE must be a number or blank.") from None
    if settings["seed"] is not None:
        settings["seed"] = environment_int("RANDOM_SEED", settings["seed"])
    settings["comet_batch_size"] = environment_int("EVAL_BATCH_SIZE", settings["comet_batch_size"], 1)
    settings["eval_device"] = os.environ.get("EVAL_DEVICE", "auto").strip().lower()
    if settings["eval_device"] not in ("auto", "cuda", "cpu"):
        raise ValueError("EVAL_DEVICE must be auto, cuda or cpu.")
    for key in ("max_tokens", "adaptive_max_context_tokens", "comet_batch_size"):
        if type(settings[key]) is not int or settings[key] <= 0:
            raise ValueError(f"{key} must be a positive integer.")
    for key, maximum in (("adaptive_max_expansions", 3), ("evaluation_context", 10)):
        if type(settings[key]) is not int or not 0 <= settings[key] <= maximum:
            raise ValueError(f"{key} must be an integer between 0 and {maximum}.")
    for key, upper in (("alignment_overlap", 1), ("temperature", 2)):
        value = settings[key]
        if key == "temperature" and value is None:
            continue
        if type(value) not in (int, float) or not 0 <= value <= upper:
            raise ValueError(f"Invalid {key}.")
    if settings["seed"] is not None and type(settings["seed"]) is not int:
        raise ValueError("seed must be an integer or null.")
    if type(settings["structured"]) is not bool:
        raise ValueError("structured must be boolean.")
    return settings


def generation_settings(settings):
    return {key: settings[key] for key in ("temperature", "seed", "max_tokens", "structured")}


def load_prompts(path):
    return {name: (path / f"{name}.txt").read_text(encoding="utf-8-sig").strip() for name in PROMPTS}


def implementation_hash(names):
    folder = Path(__file__).parent
    return digest({name: file_hash(folder / f"{name}.py") for name in names})
