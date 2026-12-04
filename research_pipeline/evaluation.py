import random
import statistics
from collections import defaultdict
from itertools import combinations

from core.context_builder import evaluation_context
from core.dataset import episode_key
from core.evaluator import SCORES, prediction_data, prediction_key, read_stage, run_evaluation
from core.metrics import corpus_scores, mean, per_sample
from core.report import sum_available, write_csv
from core.storage import digest, read_json, write_json


def cohort_manifest(corpus, samples):
    return {"dataset_hash": corpus["dataset_hash"], "pilot_hash": digest(samples),
            "sample_ids": [row["sample_id"] for row in samples]}


def percentile(values, quantile):
    ordered = sorted(values)
    if not ordered:
        return None
    return ordered[min(len(ordered) - 1, int((len(ordered) - 1) * quantile))]


def paired_statistics(scores_a, scores_b, groups, seed, replicates=2000):
    common = sorted(scores_a.keys() & scores_b.keys())
    if not common:
        return None
    diffs = {sid: scores_a[sid] - scores_b[sid] for sid in common}
    blocks = defaultdict(list)
    for sid in common:
        blocks[groups[sid]].append(diffs[sid])
    clusters = list(blocks.values())
    method = "clustered" if len(clusters) >= 4 else "cue_exploratory"
    if method != "clustered":
        clusters = [[value] for value in diffs.values()]
    stats = [(sum(block), len(block)) for block in clusters]
    rng = random.Random(seed)
    draws = []
    for _ in range(replicates):
        sample = rng.choices(stats, k=len(stats))
        draws.append(sum(total for total, _ in sample) / sum(count for _, count in sample))
    sd = statistics.stdev(diffs.values()) if len(common) > 1 else None
    average = mean(diffs.values())
    return {
        "common_evaluated_samples": len(common), "cluster_count": len(blocks), "bootstrap": method,
        "mean_a": mean(scores_a[sid] for sid in common), "mean_b": mean(scores_b[sid] for sid in common),
        "median_difference": statistics.median(diffs.values()), "mean_difference": average,
        "sd_difference": sd, "standardized_paired_difference": average / sd if sd else None,
        "ci95_low": percentile(draws, .025), "ci95_high": percentile(draws, .975),
        "wins": sum(value > 0 for value in diffs.values()),
        "ties": sum(value == 0 for value in diffs.values()),
        "losses": sum(value < 0 for value in diffs.values()),
    }


def blind_review(path, private, a, b, samples, chinese, thai, refs, seed):
    common = sorted(a.keys() & b.keys())
    rng = random.Random(seed)
    # Interleave available episode/scene groups before capping the review cohort.
    by_scene = defaultdict(list)
    for sid in common:
        sample = samples[sid]
        by_scene[(*episode_key(sample), *sample["scope"])].append(sid)
    strata = list(by_scene.values())
    for stratum in strata:
        rng.shuffle(stratum)
    selection = [stratum[i] for i in range(max((len(ids) for ids in strata), default=0))
                 for stratum in strata if i < len(stratum)][:50]
    rows, assignments = [], []
    for sid in selection:
        values = [a[sid], b[sid]]
        rng.shuffle(values)
        context = evaluation_context(samples[sid], chinese, thai, refs, 5, None)
        cases = {"sample_id": sid, "chinese_previous": " | ".join(context["chinese_context_before"]),
                 "chinese": context["chinese_target"], "chinese_next": " | ".join(context["chinese_context_after"]),
                 "gold": context["thai_gold_target"],
                 "candidate_a": values[0]["prediction_th"], "candidate_b": values[1]["prediction_th"]}
        rows.append({key: csv_safe(value) for key, value in cases.items()})
        assignments.append({"sample_id": sid, "a": values[0]["experiment_id"], "b": values[1]["experiment_id"]})
    fields = ("sample_id", "chinese_previous", "chinese", "chinese_next", "gold", "candidate_a",
              "candidate_b", "preference", "semantic_accuracy", "naturalness", "emotion",
              "pronoun_appropriateness", "actual_edit", "post_edit_seconds")
    # The blind mapping stays outside the report bundle.
    write_json(private, assignments)
    write_csv(path, rows, fields)
    return len(rows)


def csv_safe(value):
    if isinstance(value, str) and value.lstrip().startswith(("=", "+", "-", "@", "\t", "\r")):
        return "'" + value
    return value


def evaluate(path, reports, name, corpus, samples, chinese, thai, refs, variants,
             prompts, settings, client=None, comet=False, provenance="real"):
    manifest = cohort_manifest(corpus, samples)
    active = [eid for eid in variants if (path / eid / "predictions.jsonl").is_file()]
    if any(read_json(path / eid / "config.json").get("provenance") != provenance for eid in active):
        raise ValueError("Prediction provenance does not match this report.")
    if active:
        run_evaluation(path, manifest, samples, chinese, thai, refs, active, prompts, settings, client, "judge", comet)
    sample_set = {row["sample_id"]: row for row in samples}
    groups = {sid: (*episode_key(row), *row["scope"]) for sid, row in sample_set.items()}
    predictions, edits, judgments, results = {}, {}, {}, []
    for eid in variants:
        folder = path / eid
        latest, attempts, config, requested = prediction_data(folder, eid, manifest)
        passed = {sid: row for sid, row in latest.items() if row["status"] == "success" and row["prediction_th"]}
        predictions[eid] = passed
        judge, _ = read_stage(folder, eid, passed, "evaluation", config["config_hash"]) if config else ({}, None)
        judgments[eid] = judge
        comet_path = folder / "comet.json"
        comet_result = read_json(comet_path) if comet_path.exists() else {"scores": {}}
        def gold(sid):
            return thai[episode_key(sample_set[sid])][refs[sid]]["original_text"]
        measured = {sid: per_sample(row["prediction_th"], gold(sid),
                                    row["timestamp"]["end_ms"] - row["timestamp"]["start_ms"])
                    for sid, row in passed.items()}
        edits[eid] = {sid: 1 - row["normalized_edit_distance"] for sid, row in measured.items()}
        latency = [row["request_latency_ms"] for row in passed.values()]
        comet_scores = [info["score"] for sid, info in comet_result["scores"].items()
                        if sid in passed and info["prediction_hash"] == prediction_key(passed[sid])]
        requested_count = len(requested)
        valid = sum(not row["chinese_leakage"] and not row["empty_translation"] for row in measured.values())
        result = {
            "phase": name, "experiment_id": eid, "architecture": config.get("recipe") if config else None,
            "dataset_split": samples[0]["split"] if samples else None, "sample_count": requested_count,
            "successful_samples": len(passed), "failed_samples": sum(row["status"] == "failed" for row in latest.values()),
            "coverage": len(passed) / requested_count if requested_count else None,
            "srt_validity_proxy": valid / len(passed) if passed else None,
            "mean_characters_per_second": mean(row["characters_per_second"] for row in measured.values()),
            "empty_translation_rate": mean(bool(row["empty_translation"]) for row in measured.values()),
            "chinese_leakage_rate": mean(bool(row["chinese_leakage"]) for row in measured.values()),
            "normalized_edit_distance": mean(row["normalized_edit_distance"] for row in measured.values()),
            "average_latency_ms": mean(latency), "p50_latency_ms": percentile(latency, .50),
            "p95_latency_ms": percentile(latency, .95), "total_api_calls": sum_available(attempts, "total_api_calls"),
            "reused_samples": sum(bool(row.get("reused_from")) for row in passed.values()),
            "new_translation_api_calls": sum(row["total_api_calls"] for row in attempts
                                             if not row.get("reused_from")),
            "average_api_calls_per_cue": mean(row["total_api_calls"] for row in passed.values()),
            "input_tokens": sum_available(attempts, "prompt_tokens"),
            "output_tokens": sum_available(attempts, "completion_tokens"), "peak_vram_mb": None,
            "comet": mean(comet_scores), "comet_samples": len(comet_scores),
            "model_id": config["model"] if config else None, "config_hash": config["config_hash"] if config else None,
            "provenance": provenance,
            "result_status": ("evaluated" if passed and len(passed) == requested_count else
                              "partial" if passed else "unavailable"),
        }
        result["judge_complete"] = len(judge) == len(passed) and bool(passed)
        results.append(result)
    shared = sorted(set.intersection(*(set(rows) for rows in predictions.values()))) if predictions else []
    common_judges = {key: [sid for sid in shared if all(
        entries.get(sid, {}).get(key) is not None for entries in judgments.values())] for key in SCORES}
    weights = {"semantic_score": .30, "naturalness_score": .20, "drama_style_score": .15,
               "emotion_score": .15, "context_score": .10, "pronoun_score": .05, "register_score": .05}
    for row in results:
        eid = row["experiment_id"]
        current = predictions[eid]
        metrics = corpus_scores([current[sid]["prediction_th"] for sid in shared],
                                [thai[episode_key(sample_set[sid])][refs[sid]]["original_text"] for sid in shared])
        row.update(chrf=metrics["chrf_score"], bleu=metrics["bleu_score"], common_evaluated_samples=len(shared))
        row.update({key: mean(judgments[eid][sid][key] for sid in common_judges[key]) for key in SCORES})
        row["common_judge_counts"] = {key: len(ids) for key, ids in common_judges.items()}
        row["quality_objective"] = (sum(row[key] * weight / 5 for key, weight in weights.items())
                                    if all(row[key] is not None for key in weights) else None)
    comparisons = []
    for a, b in combinations(variants, 2):
        pair = paired_statistics(edits[a], edits[b], groups, corpus["seed"])
        if pair:
            comparisons.append({"experiment_a": a, "experiment_b": b,
                                "metric": "inverse_normalized_edit_distance", **pair})
    top = [row for row in results if row["result_status"] == "evaluated" and
           row["sample_count"] == len(samples) and row["judge_complete"] and
           row["quality_objective"] is not None and row["srt_validity_proxy"] >= .95]
    best = max(top, key=lambda row: (row["quality_objective"], -(row["average_latency_ms"] or 0))) if top else None
    write_json(reports / f"{name}_summary.json", results)
    if results:
        write_csv(reports / f"{name}_summary.csv", results, tuple(results[0].keys()))
    if comparisons:
        write_csv(reports / f"{name}_paired.csv", comparisons, tuple(comparisons[0].keys()))
    measured_variants = [eid for eid in variants if predictions[eid]]
    if len(measured_variants) >= 2:
        count = blind_review(reports / f"{name}_human_review.csv", path / "blind_review_key.json",
                             predictions[measured_variants[0]], predictions[measured_variants[1]], sample_set,
                             chinese, thai, refs, corpus["seed"])
    else:
        count = 0
    write_json(reports / f"{name}_evaluation_status.json", {
        "human_review": "pending_human_review", "human_review_rows": count, "selected": best,
        "judge_limitation": "Translator and judge use the same model family, which may lead to self-preference.",
        "statistical_limitation": "Pairwise intervals are exploratory and unadjusted for multiple comparisons. "
                                  "Cue sampling is exploratory when there are fewer than four groups.",
    })
    return best
