import csv
import random
from collections import Counter
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

from .config import EXPERIMENTS
from .context_builder import evaluation_context
from .dataset import open_pilot
from .environment import dependencies, git_commit
from .evaluator import SCORES, load_gold, prediction_data, prediction_key, read_stage
from .metrics import BLEU_TOKENIZER, corpus_scores, mean, per_sample
from .storage import atomic_file, digest, file_hash, read_json, write_json, write_rows

SUMMARY_FIELDS = (
    "experiment_id", "requested_samples", "completed_samples", "failed_samples",
    "common_evaluated_samples", "comet_score", "chrf_score", "bleu_score", *SCORES,
    "normalized_edit_distance", "average_latency_ms", "total_api_calls", "total_prompt_tokens",
    "total_completion_tokens", "average_previous_context", "average_next_context", "coverage",
    "pilot_coverage", "pending_samples", "nonempty_translations", "empty_translation_rate", "chinese_leakage_rate",
    "average_chinese_character_count", "average_subtitle_length", "average_characters_per_second",
    "mean_character_edit_distance", "common_judged_samples", "error_analyzed_samples",
    "token_usage_reported_calls", "comet_status", "comet_reason",
)


def write_csv(path, rows, fields):
    with atomic_file(path) as stream:
        stream.write("\ufeff")
        writer = csv.DictWriter(stream, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def sum_available(rows, field):
    values = [row[field] for row in rows if row.get(field) is not None]
    return sum(values) if values else None


def common_ids(maps):
    return sorted(set.intersection(*(set(value) for value in maps))) if maps else []


def ensure_comparable(configs, fields, label):
    present = [item for item in configs if item is not None]
    if len({digest({key: item.get(key) for key in fields}) for item in present}) > 1:
        raise ValueError(f"Different {label} settings across selected experiments.")


def summarize(root, dataset, experiments=tuple(EXPERIMENTS)):
    manifest, pilot, chinese = open_pilot(dataset)
    thai, gold_index = load_gold(dataset, manifest)
    samples = {row["sample_id"]: row for row in pilot}
    data = {}
    for eid in experiments:
        path = root / eid
        latest, attempts, config, requested = prediction_data(path, eid, manifest)
        predictions = {sid: row for sid, row in latest.items() if row["status"] == "success"}
        judge, judge_config = read_stage(path, eid, predictions, "evaluation", config["config_hash"]) if config else ({}, None)
        errors, error_config = read_stage(path, eid, predictions, "errors", config["config_hash"]) if config else ({}, None)
        comet_path = path / "comet.json"
        comet = read_json(comet_path) if comet_path.exists() else {
            "status": "unavailable", "reason": "COMET has not run", "scores": {}}
        comet_scores = {sid: item["score"] for sid, item in comet["scores"].items()
                        if sid in predictions and item["prediction_hash"] == prediction_key(predictions[sid])}
        data[eid] = {"latest": latest, "attempts": attempts, "config": config, "requested": requested,
                     "predictions": predictions, "judge": judge, "judge_config": judge_config,
                     "errors": errors, "error_config": error_config, "comet": comet,
                     "comet_scores": comet_scores}
    ensure_comparable([v["config"] for v in data.values()],
                      ("model", "api_endpoint_hash", "api_protocol", "generation", "prompt_hashes", "implementation_hash"),
                      "translation")
    served_models = {model for item in data.values() for row in item["predictions"].values()
                     for model in row.get("reported_models", [])}
    if len(served_models) > 1:
        raise ValueError("The API reported multiple served model IDs across successful translations.")
    for stage in ("judge", "error"):
        ensure_comparable([v[f"{stage}_config"] for v in data.values()],
                          ("model", "api_endpoint_hash", "api_protocol", "prompt_hash", "context_cues", "generation",
                           "implementation_hash"), stage)
    ensure_comparable([v["comet"] for v in data.values() if v["comet"]["status"] == "available"],
                      ("model",), "COMET")
    shared = common_ids([v["predictions"] for v in data.values()])
    judged = common_ids([v["judge"] for v in data.values()])
    analyzed = common_ids([v["errors"] for v in data.values()])
    judge_ids = {score: [sid for sid in judged if all(v["judge"][sid][score] is not None
                                                      for v in data.values())] for score in SCORES}
    references = {sid: thai[(sample["series_id"], sample["episode_id"])][gold_index[sid]]["original_text"]
                  for sid, sample in samples.items()}
    summaries = []
    for eid, item in data.items():
        predictions = item["predictions"]
        comparison = []
        for sid in [row["sample_id"] for row in pilot if row["sample_id"] in item["latest"]]:
            row = item["latest"][sid]
            timestamp = row["timestamp"]
            measures = (per_sample(row["prediction_th"], references[sid],
                                   timestamp["end_ms"] - timestamp["start_ms"])
                        if sid in predictions else {})
            comparison.append({"sample_id": sid, "status": row["status"], "source_zh": row["source_zh"],
                               "thai_gold": references[sid], "prediction_th": row["prediction_th"],
                               "common_sample": sid in shared, **measures,
                               **{score: item["judge"].get(sid, {}).get(score) for score in SCORES},
                               "comet_score": item["comet_scores"].get(sid)})
        comparable_rows = [row for row in comparison if row["common_sample"]]
        attempts = item["attempts"]
        count = len(item["requested"])
        nonempty = sum(bool(row["prediction_th"].strip()) for row in predictions.values())
        score = item["comet_scores"]
        have_comet = bool(shared) and all(set(shared) <= set(v["comet_scores"]) for v in data.values())
        row = {"experiment_id": eid, "requested_samples": count, "completed_samples": len(predictions),
               "failed_samples": sum(row["status"] == "failed" for row in item["latest"].values()),
               "pending_samples": len(set(item["requested"]) - set(item["latest"])),
               "common_evaluated_samples": len(shared),
               "common_judged_samples": len(judged), "error_analyzed_samples": len(item["errors"]),
               "nonempty_translations": nonempty, "coverage": nonempty / count if count else None,
               "pilot_coverage": nonempty / len(pilot),
               "comet_score": mean(score[sid] for sid in shared) if have_comet else None,
               "comet_status": "available" if have_comet else "unavailable",
               "comet_reason": (None if have_comet else item["comet"]["reason"]
                                or "COMET scores incomplete across the common cohort"),
               "average_latency_ms": mean(r["request_latency_ms"] for r in predictions.values()),
               "total_api_calls": sum(r["total_api_calls"] for r in attempts),
               "total_prompt_tokens": sum_available(attempts, "prompt_tokens"),
               "total_completion_tokens": sum_available(attempts, "completion_tokens"),
               "token_usage_reported_calls": sum(r["usage_reported_calls"] for r in attempts),
               "judge_sample_counts": {key: len(value) for key, value in judge_ids.items()},
               **corpus_scores([predictions[sid]["prediction_th"] for sid in shared],
                               [references[sid] for sid in shared]),
               **{score: mean(item["judge"][sid][score] for sid in judge_ids[score]) for score in SCORES}}
        for metric, field in (("normalized_edit_distance", "normalized_edit_distance"),
                              ("empty_translation_rate", "empty_translation"),
                              ("chinese_leakage_rate", "chinese_leakage"),
                              ("average_chinese_character_count", "chinese_character_count"),
                              ("average_subtitle_length", "subtitle_length"),
                              ("average_characters_per_second", "characters_per_second"),
                              ("mean_character_edit_distance", "character_edit_distance")):
            row[metric] = mean(r[field] for r in comparable_rows)
        for key in ("previous", "next"):
            row[f"average_{key}_context"] = mean(r["context_size"][key] for r in predictions.values())
        summaries.append(row)
        if item["config"]:
            path = root / eid
            write_json(path / "metrics.json", row)
            write_csv(path / "comparison.csv", comparison,
                      ("sample_id", "status", "source_zh", "thai_gold", "prediction_th", "common_sample",
                       "character_edit_distance", "normalized_edit_distance", "empty_translation",
                       "chinese_character_count", "chinese_leakage", "subtitle_length",
                       "characters_per_second", "comet_score", *SCORES))
    return {"manifest": manifest, "pilot": pilot, "chinese": chinese, "thai": thai, "gold_index": gold_index,
            "data": data, "shared": shared, "judged": judged, "analyzed": analyzed,
            "judge_ids": judge_ids, "summaries": summaries}


def chart_results(reports, rows, distribution, complete_token_data):
    import matplotlib

    matplotlib.use("Agg")
    from matplotlib import pyplot as plt

    directory = reports / "charts"
    directory.mkdir(parents=True, exist_ok=True)
    generated = []

    def chart(name, title, y_label, values, scatter=False):
        path = directory / f"{name}.png"
        if not values:
            path.unlink(missing_ok=True)
            return
        fig, axis = plt.subplots(figsize=(8, 4.5), layout="constrained")
        if scatter:
            for label, x, y in values:
                axis.scatter(x, y, label=label)
            axis.legend()
            axis.set_xlabel("Mean number of previous and next cues")
        else:
            axis.bar([x for x, _ in values], [y for _, y in values], color="#305d7a")
            if name == "error_distribution":
                axis.tick_params(axis="x", labelrotation=35)
        axis.set_title(title)
        axis.set_ylabel(y_label)
        fig.savefig(path, dpi=140)
        plt.close(fig)
        generated.append(path)

    for name, title, unit in (
        ("comet_score", "COMET", "Score"), ("chrf_score", "chrF++", "Score"),
        ("naturalness_score", "Thai Naturalness", "Judge / 5"), ("drama_style_score", "Drama Dialogue Style", "Judge / 5"),
        ("emotion_score", "Emotional Appropriateness", "Judge / 5"), ("pronoun_score", "Pronoun Appropriateness", "Judge / 5"),
        ("average_latency_ms", "Translation Latency", "Milliseconds per successful sample"),
    ):
        chart(name, title, unit, [(row["experiment_id"], row[name]) for row in rows if row[name] is not None])
    pooled = Counter()
    for row in distribution:
        pooled[row["error_type"]] += row["common_count"]
    chart("error_distribution", "Error labels on commonly analyzed samples", "Label count",
          [(key, count) for key, count in pooled.most_common() if count])
    chart("context_quality", "Context size vs chrF++", "chrF++",
          [(row["experiment_id"], row["average_previous_context"] + row["average_next_context"], row["chrf_score"])
           for row in rows if row["chrf_score"] is not None], scatter=True)
    chart("token_usage", "Translation Token Usage", "API-reported tokens",
          [(row["experiment_id"], row["total_prompt_tokens"] + row["total_completion_tokens"])
           for row in rows if row["experiment_id"] in complete_token_data])
    return generated


def generate_report(root, dataset, reports, project, context_count):
    result = summarize(root, dataset)
    manifest, data, rows = (result[k] for k in ("manifest", "data", "summaries"))
    shared, judged, analyzed = (result[k] for k in ("shared", "judged", "analyzed"))
    write_csv(reports / "experiment_summary.csv", rows, SUMMARY_FIELDS)
    write_json(reports / "experiment_summary.json", {"experiments": rows, "common_sample_ids": shared,
               "common_judged_sample_ids": judged, "common_analyzed_sample_ids": analyzed,
               "judge_sample_ids_by_dimension": result["judge_ids"]})
    distribution, errors, rules = [], [], []
    for eid, item in data.items():
        records = list(item["errors"].values())
        errors.extend(records)
        counts = Counter(t for row in records for t in row["error_types"])
        common = Counter(t for row in records if row["sample_id"] in analyzed for t in row["error_types"])
        distribution.extend({"experiment_id": eid, "error_type": t, "count": count,
                             "common_count": common[t], "analyzed_samples": len(records)}
                            for t, count in sorted(counts.items()))
        for record in records:
            if record["suggested_general_rule"]:
                rules.append({"sample_id": record["sample_id"], "experiment_id": eid,
                              "rule": record["suggested_general_rule"], "confidence": record["confidence"],
                              "status": "pending_validation"})
    write_csv(reports / "error_distribution.csv", distribution,
              ("experiment_id", "error_type", "count", "common_count", "analyzed_samples"))
    write_rows(reports / "error_analysis.jsonl", errors)
    write_rows(reports / "suggested_rules.jsonl", rules)

    human_rows = []
    selection = shared or sorted({sid for v in data.values() for sid in v["predictions"]})
    rng = random.Random(manifest["seed"])
    samples = {row["sample_id"]: row for row in result["pilot"]}
    for sid in rng.sample(selection, min(20, len(selection))):
        for eid, item in data.items():
            if sid not in item["predictions"]:
                continue
            count = item["judge_config"]["context_cues"] if item["judge_config"] else context_count
            context = evaluation_context(samples[sid], result["chinese"], result["thai"],
                                         result["gold_index"], count, item["predictions"][sid]["prediction_th"])
            human_rows.append({"sample_id": sid, "experiment_id": eid, **context})
    rng.shuffle(human_rows)
    write_csv(reports / "human_review.csv", human_rows,
              ("sample_id", "experiment_id", "chinese_context_before", "chinese_target",
               "chinese_context_after", "thai_gold_context_before", "thai_gold_target",
               "thai_gold_context_after", "ai_translation", *SCORES, "reviewer_notes"))

    chosen = {"status": "unavailable", "reason": "The fixed pilot is incomplete across B0–B6"}
    if len(shared) == manifest["actual"]:
        for metric in ("comet_score", "chrf_score"):
            if all(row[metric] is not None for row in rows):
                best = max(rows, key=lambda row: (row[metric], -int(row["experiment_id"][1:])))
                chosen = {"status": "available", "ranking_metric": metric, "score": best[metric],
                          "tie_break": "Lower experiment ID", "config": data[best["experiment_id"]]["config"]}
                break
        else:
            chosen["reason"] = "No complete comparable ranking metric"
    write_json(reports / "best_baseline_config.json", chosen)
    write_json(reports / "reproducibility_manifest.json", {
        "git_commit": git_commit(project), "pilot": manifest, "dependencies": dependencies(),
        "split_manifest": read_json(dataset / "splits" / "split_manifest.json"),
        "source_hashes": {path.relative_to(project).as_posix(): file_hash(path)
                          for path in [project / "run_experiment.py", *sorted((project / "core").glob("*.py"))]},
        "experiments": {eid: {k: item[k] for k in ("config", "judge_config", "error_config")}
                        for eid, item in data.items()},
    })

    complete_usage = {row["experiment_id"] for row in rows
                      if row["total_api_calls"] and row["token_usage_reported_calls"] == row["total_api_calls"]}
    charts = chart_results(reports, rows, distribution, complete_usage)
    split = read_json(dataset / "splits" / "split_manifest.json")

    def display(value):
        return f"{value:.3f}" if value is not None else "unavailable"

    with atomic_file(reports / "evaluation_report.md") as stream:
        stream.write("# DramaRAG Phase 1 evaluation\n\n")
        stream.write(f"Fixed validation pilot requested {manifest['requested']} pairs and contains "
                     f"{manifest['actual']}. {len(shared)} predictions, {len(judged)} judge reviews and "
                     f"{len(analyzed)} error reviews are available across all seven configurations.\n\n")
        if split["limitation"]:
            stream.write(split["limitation"] + "\n\n")
        stream.write("| Experiment | Completed / requested | Coverage | COMET | chrF++ | BLEU | Naturalness / 5 |\n"
                     "| --- | --- | --- | --- | --- | --- | --- |\n")
        for row in rows:
            stream.write(f"| {row['experiment_id']} | {row['completed_samples']} / {row['requested_samples']} | "
                         + " | ".join(display(row[key]) for key in ("coverage", "comet_score", "chrf_score",
                                                                    "bleu_score", "naturalness_score")) + " |\n")
        stream.write(f"\nQuality metrics use common successful sample IDs. Coverage counts nonempty predictions. "
                     f"Judge dimensions use only IDs "
                     f"assessable across all configurations. BLEU uses {BLEU_TOKENIZER}. chrF++ uses "
                     "SacreBLEU word order 2. Character edit distance measures text divergence from Gold. "
                     "The remote judge provides preliminary scores for human review. Token totals reflect "
                     "usage reported by the API.\n\n")
        if chosen["status"] == "available":
            stream.write(f"Pilot ranking selected {chosen['config']['experiment_id']} by {chosen['ranking_metric']}. "
                         "The test split is reserved for held-out evaluation.\n")
        else:
            stream.write(f"Pilot ranking unavailable. {chosen['reason']}.\n")
    report_names = ("source_audit.md", "dataset_statistics.json", "pilot_manifest.json", "environment_report.json",
                    "verification.md", "api_probe.json", "experiment_summary.csv", "experiment_summary.json",
                    "evaluation_report.md", "error_distribution.csv", "error_analysis.jsonl", "human_review.csv",
                    "suggested_rules.jsonl", "best_baseline_config.json", "reproducibility_manifest.json")
    bundle = reports / "report_bundle.zip"
    temporary = bundle.with_suffix(".tmp")
    try:
        with ZipFile(temporary, "w", ZIP_DEFLATED) as archive:
            for path in [*(reports / name for name in report_names), *charts]:
                if path.is_file():
                    archive.write(path, Path("reports") / path.relative_to(reports))
            for eid in EXPERIMENTS:
                for name in ("config.json", "predictions.jsonl", "evaluation.jsonl", "errors.jsonl",
                             "metrics.json", "comparison.csv", "comet.json", "evaluation_config.json",
                             "errors_config.json", "checkpoint.json", "run.log"):
                    path = root / eid / name
                    if path.is_file():
                        archive.write(path, Path("experiments") / eid / name)
        temporary.replace(bundle)
    finally:
        temporary.unlink(missing_ok=True)
    return bundle
