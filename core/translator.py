import time
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait

from .config import generation_settings, implementation_hash
from .context_builder import chinese_context, subtitle_payload
from .emotion_analyzer import confidence, emotion_analysis
from .remote_client import RemoteError, Usage
from .storage import Journal, digest, json_text, read_json, write_json

LEVELS = (1, 3, 5, 10)


def adaptive_context(client, prompt, sample, episodes, settings, usage):
    generation = generation_settings(settings)
    sample_id = sample["sample_id"]
    p = n = 0
    context = chinese_context(sample, episodes, LEVELS[p], LEVELS[n])
    cap = settings["adaptive_max_context_tokens"]

    def size(candidate):
        if not candidate[0] and not candidate[2]:
            return 0
        item = subtitle_payload(sample_id, candidate, evidence=True)
        return len(json_text([item["previous_zh"], item["next_zh"]]).encode("utf-8")) + 8

    while size(context) > cap and (context[0] or context[2]):
        before, target, after = context
        context = (before[1:], target, after) if before else (before, target, after[:-1])
    initial = subtitle_payload(sample_id, context, evidence=True)
    steps = []
    for step in range(settings["adaptive_max_expansions"] + 1):
        directions = {}
        if step < settings["adaptive_max_expansions"]:
            for direction, dp, dn in (("previous", 1, 0), ("next", 0, 1), ("both", 1, 1)):
                if p + dp >= len(LEVELS) or n + dn >= len(LEVELS):
                    continue
                candidate = chinese_context(sample, episodes, LEVELS[p + dp], LEVELS[n + dn])
                if ((dp and len(candidate[0]) <= len(context[0]))
                        or (dn and len(candidate[2]) <= len(context[2])) or size(candidate) > cap):
                    continue
                directions[direction] = (p + dp, n + dn, candidate)

        def validate(row):
            if (row["direction"] not in ("none", *directions) or not isinstance(row["reason"], str)
                    or not confidence(row["confidence"])):
                raise ValueError
            return {k: row[k] for k in ("direction", "reason", "confidence")}

        payload = subtitle_payload(sample_id, context, evidence=True)
        payload["available_directions"] = list(directions)
        decision = client.chat(prompt, payload, generation, validate, usage)
        if decision["direction"] == "none":
            break
        p, n, context = directions[decision["direction"]]
        steps.append({**decision, "previous": len(context[0]), "next": len(context[2])})
    final = subtitle_payload(sample_id, context, evidence=True)
    return context, {"initial_context": initial, "final_previous_context": final["previous_zh"],
                     "final_next_context": final["next_zh"], "expansion_steps": steps,
                     "expansion_reason": [item["reason"] for item in steps],
                     "final_reason": decision["reason"], "final_confidence": decision["confidence"],
                     "context_token_upper_estimate": size(context), "api_calls": usage.total_api_calls}


def translate(client, sample, episode_map, which, prompts, settings):
    usage = Usage()
    started = time.monotonic()
    generation = generation_settings(settings)
    context = chinese_context(sample, episode_map, which["previous"], which["next"])
    adaptive, emotion, prediction, error, fatal = None, None, None, None, False
    sample_id = sample["sample_id"]

    def validate(row):
        if row["sample_id"] != sample_id or not isinstance(row["translation"], str):
            raise ValueError
        return row["translation"].strip()

    try:
        if which["adaptive"]:
            context, adaptive = adaptive_context(client, prompts["adaptive_context"], sample,
                                                 episode_map, settings, usage)
        if which["emotion"]:
            emotion = emotion_analysis(client, prompts["emotion_analysis"], sample_id, context,
                                       generation, usage)
        payload = subtitle_payload(sample_id, context)
        if emotion is not None:
            payload["emotion_analysis"] = emotion
        prediction = client.chat(prompts["translation"], payload, generation, validate, usage)
    except RemoteError as exc:
        error, fatal = str(exc), exc.stops_batch
    payload = subtitle_payload(sample_id, context)
    before, target, after = context
    row = {"sample_id": sample_id, "series_id": sample["series_id"], "episode_id": sample["episode_id"],
           "cue_id": target["cue_id"], "timestamp": {"start_ms": target["start_time"], "end_ms": target["end_time"]},
           "source_zh": payload["target_zh"], "previous_zh": payload["previous_zh"],
           "next_zh": payload["next_zh"], "prediction_th": prediction, "emotion_analysis": emotion,
           "adaptive_context": adaptive, "context_size": {"previous": len(before), "next": len(after)},
           "model": client.model, "prompt_version": digest(prompts["translation"]),
           "request_latency_ms": round((time.monotonic() - started) * 1000, 3),
           **vars(usage), "status": "failed" if error else "success", "error_message": error}
    return row, fatal


def process_samples(items, concurrency, worker, commit, cancel):
    """Bound in-flight samples and commit their rows from the calling thread."""
    source = iter(items)
    stop = False
    executor = ThreadPoolExecutor(max_workers=concurrency)
    pending = {}
    try:
        for item in (next(source, None) for _ in range(concurrency)):
            if item is not None:
                pending[executor.submit(worker, item)] = item
        while pending:
            done, _ = wait(pending, return_when=FIRST_COMPLETED)
            for future in done:
                pending.pop(future)
                row, fatal = future.result()
                commit(row)
                stop |= fatal
                if fatal:
                    cancel.set()
            if not stop:
                for _ in done:
                    item = next(source, None)
                    if item is not None:
                        pending[executor.submit(worker, item)] = item
    except BaseException:
        cancel.set()
        executor.shutdown(wait=False, cancel_futures=True)
        raise
    else:
        executor.shutdown()
    return stop


def run_translation(root, manifest, pilot, episodes, experiments, prompts, settings, client, limit, resume):
    ids = [item["sample_id"] for item in pilot]
    requested = ids[:limit] if limit is not None else ids
    complete = True
    controls = {"model": client.model, "api_endpoint_hash": digest(client.url),
                "api_protocol": client.protocol,
                "pilot_hash": manifest["pilot_hash"], "dataset_hash": manifest["dataset_hash"],
                "generation": generation_settings(settings),
                "adaptive_max_expansions": settings["adaptive_max_expansions"],
                "adaptive_max_context_tokens": settings["adaptive_max_context_tokens"],
                "prompt_hashes": {name: digest(prompts[name]) for name in
                                  ("translation", "emotion_analysis", "adaptive_context")},
                "implementation_hash": implementation_hash(("context_builder", "translator",
                                                             "emotion_analyzer", "remote_client",
                                                             "api_adapters"))}
    for existing in root.glob("B[0-6]/config.json"):
        prior = read_json(existing)
        if any(prior.get(key) != value for key, value in controls.items()):
            raise ValueError(f"Experiment controls differ from {existing}. Use a new artifact directory.")
    for experiment_id, which in experiments.items():
        path = root / experiment_id
        config = {"experiment_id": experiment_id, "design": which, **controls}
        identity = digest(config)
        config.update(config_hash=identity)
        if (path / "config.json").exists() and read_json(path / "config.json") != config:
            raise ValueError(f"Configuration changed for {experiment_id}. Use a new artifact directory.")
        journal = Journal(path / "predictions.jsonl", identity, experiment_id, resume)
        checkpoint = path / "checkpoint.json"
        prior = read_json(checkpoint) if checkpoint.exists() else {}
        if ((prior and prior["config_hash"] != identity) or
                (set(journal.latest) | set(prior.get("requested_ids", []))) - set(ids)):
            raise ValueError(f"Checkpoint sample or configuration mismatch in {experiment_id}.")
        target_ids = set(requested) | set(prior.get("requested_ids", []))
        write_json(path / "config.json", config)

        def save_checkpoint():
            write_json(checkpoint, {"config_hash": identity, "experiment_id": experiment_id,
                                    "requested_ids": [sid for sid in ids if sid in target_ids],
                                    "successful_ids": sorted(sid for sid, row in journal.latest.items()
                                                             if row["status"] == "success"),
                                    "failed_ids": sorted(sid for sid, row in journal.latest.items()
                                                         if row["status"] == "failed")})

        def commit(row):
            journal.append(row)
            save_checkpoint()
            with (path / "run.log").open("a", encoding="utf-8") as log:
                log.write(f"{row['sample_id']} {row['status']} calls={row['total_api_calls']}"
                          f" error={row['error_message'] or '-'}\n")

        save_checkpoint()
        pending = [item for item in pilot if item["sample_id"] in target_ids
                   and journal.latest.get(item["sample_id"], {}).get("status") != "success"]
        stop = process_samples(
            pending, client.concurrency,
            lambda item: translate(client, item, episodes, which, prompts, settings),
            commit, client.cancel)
        completed = sum(row["status"] == "success" for row in journal.latest.values())
        print(f"{experiment_id} {completed}/{len(target_ids)} completed")
        if stop:
            return False
        complete &= completed == len(target_ids)
    return complete
