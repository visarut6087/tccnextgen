import gc
import math
import os
import sys
import time
from pathlib import Path
import warnings

from .config import generation_settings, implementation_hash
from .context_builder import evaluation_context
from .dataset import episode_index
from .error_analyzer import validate_errors
from .remote_client import RemoteError, Usage
from .storage import Journal, digest, file_hash, read_json, read_rows, write_json
from .translator import process_samples

SCORES = ("semantic_score", "naturalness_score", "drama_style_score", "emotion_score",
          "pronoun_score", "register_score", "context_score", "completeness_score")


def judge_scores(row):
    if any(row[k] is not None and (type(row[k]) is not int or not 0 <= row[k] <= 5) for k in SCORES):
        raise ValueError
    return {k: row[k] for k in SCORES}


def load_gold(dataset, manifest):
    index = read_json(dataset / "splits" / "gold_index.json")
    path = dataset / "aligned" / "episode_gold.jsonl"
    if digest(index) != manifest["gold_index_hash"] or file_hash(path) != manifest["gold_hash"]:
        raise ValueError("Gold timeline or index changed since split.")
    return episode_index(path, "thai_gold"), index


def prediction_data(path, experiment_id, manifest):
    if not (path / "config.json").exists():
        return {}, [], None, []
    config = read_json(path / "config.json")
    identity = config["config_hash"]
    if (config["experiment_id"] != experiment_id
            or digest({k: v for k, v in config.items() if k != "config_hash"}) != identity
            or config["dataset_hash"] != manifest["dataset_hash"]
            or config["pilot_hash"] != manifest["pilot_hash"]):
        raise ValueError(f"Prediction configuration or dataset mismatch for {experiment_id}.")
    journal = Journal(path / "predictions.jsonl", identity, experiment_id)
    all_attempts = read_rows(path / "predictions.jsonl")
    checkpoint = path / "checkpoint.json"
    requested = read_json(checkpoint)["requested_ids"] if checkpoint.exists() else list(journal.latest)
    if (set(journal.latest) | set(requested)) - set(manifest["sample_ids"]):
        raise ValueError(f"Prediction sample outside the pilot for {experiment_id}.")
    return journal.latest, all_attempts, config, requested


def prediction_key(row):
    return digest({key: row[key] for key in ("sample_id", "config_hash", "prediction_th")})


def run_review(path, experiment_id, predictions, contexts, stage, prompt, settings, client, translation_id):
    filename = "evaluation" if stage == "judge" else "errors"
    config = {"stage": stage, "model": client.model, "api_endpoint_hash": digest(client.url),
              "api_protocol": client.protocol,
              "prompt": prompt, "prompt_hash": digest(prompt), "context_cues": settings["evaluation_context"],
              "generation": generation_settings(settings), "translation_config_hash": translation_id,
              "implementation_hash": implementation_hash(("evaluator", "error_analyzer", "context_builder",
                                                           "remote_client", "api_adapters"))}
    identity = digest(config)
    config["config_hash"] = identity
    config_path = path / f"{filename}_config.json"
    if config_path.exists() and read_json(config_path) != config:
        raise ValueError(f"{filename} configuration changed for {experiment_id}. Use a new artifact directory.")
    journal = Journal(path / f"{filename}.jsonl", identity, experiment_id)
    write_json(config_path, config)
    pending = [sid for sid, row in predictions.items() if
               journal.latest.get(sid, {}).get("status") != "success"
               or journal.latest[sid]["prediction_hash"] != prediction_key(row)]

    def work(sid):
        row = predictions[sid]
        usage = Usage()
        start = time.monotonic()
        context = contexts[sid]
        error, fatal = None, False
        result = {}
        try:
            validator = judge_scores if stage == "judge" else validate_errors
            result = client.chat(prompt, context, config["generation"], validator, usage)
        except RemoteError as exc:
            error, fatal = str(exc), exc.stops_batch
        if stage == "errors":
            result = {**context, **result}
        return ({"sample_id": sid, "prediction_hash": prediction_key(row), **result, **vars(usage),
                 "request_latency_ms": round((time.monotonic() - start) * 1000, 3),
                 "model": client.model, "prompt_hash": config["prompt_hash"],
                 "status": "failed" if error else "success", "error_message": error}, fatal)

    halted = process_samples(pending, client.concurrency, work, journal.append, client.cancel)
    completed = sum(journal.latest.get(sid, {}).get("status") == "success" for sid in predictions)
    print(f"{experiment_id}: {filename} {completed}/{len(predictions)} completed")
    return halted, completed == len(predictions)


def run_comet(path, predictions, contexts, settings):
    keys = {sid: prediction_key(row) for sid, row in predictions.items()}
    config = {"model": settings["comet_model"], "batch_size_requested": settings["comet_batch_size"],
              "device_requested": settings["eval_device"], "inputs_hash": digest(keys)}
    dest = path / "comet.json"
    if dest.exists():
        cached = read_json(dest)
        if cached["status"] == "available" and all(cached.get(k) == v for k, v in config.items()):
            return cached
    result = {**config, "status": "unavailable", "scores": {}, "reason": None}
    if not keys:
        result["reason"] = "No successful translations"
    else:
        try:
            result.update(comet_scores(keys, contexts, config))
        except ImportError as exc:
            result["reason"] = f"Optional COMET dependency unavailable ({exc.name or type(exc).__name__})"
        except Exception as exc:
            result["reason"] = f"COMET load or inference failed ({type(exc).__name__})"
    write_json(dest, result)
    return result


def comet_scores(keys, contexts, config):
    if sys.prefix != sys.base_prefix:
        os.environ.setdefault("HF_HOME", str(Path(sys.prefix) / "model_cache"))
    import torch
    from comet import download_model, load_from_checkpoint

    model = None
    records = [{"src": contexts[sid]["chinese_target"], "mt": contexts[sid]["ai_translation"],
                "ref": contexts[sid]["thai_gold_target"]} for sid in keys]
    batch = config["batch_size_requested"]
    requested_device = config.get("device_requested", "auto")
    gpu = requested_device != "cpu" and torch.cuda.is_available()

    def predict(use_gpu, size):
        try:
            result = model.predict(records, batch_size=size, gpus=int(use_gpu),
                                   num_workers=0, progress_bar=False)
            return result.scores, None
        except Exception as exc:
            if use_gpu and ("out of memory" in str(exc).lower() or isinstance(exc, torch.cuda.OutOfMemoryError)):
                return None, "cuda_oom"
            if use_gpu:
                return None, f"gpu_inference_error:{type(exc).__name__}"
            raise

    fallback = "cuda_unavailable" if requested_device == "cuda" and not gpu else None
    try:
        model = load_from_checkpoint(download_model(config["model"]))
        while True:
            if not gpu:
                model.cpu()
            scores, failure = predict(gpu, batch)
            if failure is None:
                break
            gc.collect()
            torch.cuda.empty_cache()
            if failure == "cuda_oom" and batch > 1:
                batch = max(1, batch // 2)
                continue
            fallback, gpu = failure, False
        if len(scores) != len(keys) or any(not math.isfinite(float(s)) for s in scores):
            raise ValueError("Unexpected COMET scores")
        return {"status": "available", "reason": None, "device": "cuda" if gpu else "cpu",
                "fallback": fallback, "batch_size_used": batch,
                "scores": {sid: {"score": float(score), "prediction_hash": keys[sid]}
                           for sid, score in zip(keys, scores)}}
    finally:
        if model is not None:
            del model
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


def read_stage(path, experiment_id, predictions, filename, translation_id):
    config_path = path / f"{filename}_config.json"
    if not config_path.exists():
        return {}, None
    config = read_json(config_path)
    if config["translation_config_hash"] != translation_id:
        raise ValueError(f"Stale {filename} config for {experiment_id}")
    identity = config["config_hash"]
    if digest({k: v for k, v in config.items() if k != "config_hash"}) != identity:
        raise ValueError(f"Invalid {filename} config hash for {experiment_id}")
    rows = Journal(path / f"{filename}.jsonl", identity, experiment_id).latest
    return ({sid: row for sid, row in rows.items() if sid in predictions and row["status"] == "success"
             and row["prediction_hash"] == prediction_key(predictions[sid])}, config)


def run_evaluation(root, manifest, pilot, chinese, thai, index, experiments, prompts, settings,
                   client, stage, comet):
    by_id = {row["sample_id"]: row for row in pilot}
    complete = True
    for experiment_id in experiments:
        path = root / experiment_id
        rows, _, config, _ = prediction_data(path, experiment_id, manifest)
        predictions = {sid: row for sid, row in rows.items() if row["status"] == "success"}
        if not predictions:
            print(f"{experiment_id}: no successful translations")
            complete = False
            continue
        contexts = {sid: evaluation_context(by_id[sid], chinese, thai, index,
                                            settings["evaluation_context"], row["prediction_th"])
                    for sid, row in predictions.items()}
        if stage == "judge":
            if comet:
                result = run_comet(path, predictions, contexts, settings)
            else:
                result = read_json(path / "comet.json") if (path / "comet.json").exists() else {
                    "status": "unavailable", "reason": "COMET was not requested", "scores": {}}
                write_json(path / "comet.json", result)
            print(f"{experiment_id}: COMET {result['status']}"
                  + (f" ({result['reason']})" if result["reason"] else ""))
        if client is not None:
            prompt = prompts["evaluation" if stage == "judge" else "error_analysis"]
            halted, reviewed = run_review(path, experiment_id, predictions, contexts, stage, prompt,
                                          settings, client, config["config_hash"])
            if halted:
                return False
            complete &= reviewed
    return complete
