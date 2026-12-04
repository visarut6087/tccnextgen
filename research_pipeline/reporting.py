import os
from itertools import combinations
from zipfile import ZIP_DEFLATED, ZipFile

from core.config import EXPERIMENTS, load_prompts
from core.dataset import episode_key
from core.metrics import corpus_scores, per_sample
from core.report import summarize, write_csv
from core.storage import atomic_file, digest, read_json, read_rows, write_json

from .evaluation import paired_statistics, percentile
from .inference import AGENTS, MEMORY_INSTRUCTION, RAG
from .retrieval import MODELS, REPRESENTATIONS

OUTPUT_FIELDS = (
    "phase", "experiment_id", "architecture", "dataset_split", "sample_count", "successful_samples",
    "failed_samples", "coverage", "comet", "chrf", "bleu", "semantic_accuracy", "thai_naturalness",
    "drama_style", "emotion_score", "pronoun_score", "register_score", "context_consistency",
    "normalized_edit_distance", "average_latency_ms", "p50_latency_ms", "p95_latency_ms",
    "total_api_calls", "new_translation_api_calls", "reused_samples", "average_api_calls_per_cue",
    "input_tokens", "output_tokens", "peak_vram_mb",
    "model_id", "config_hash", "result_status",
)
QUESTIONS = (
    "Does previous context improve subtitle quality?",
    "Does following context improve subtitle quality?",
    "Does bidirectional context outperform one-sided context?",
    "Does text-inferred emotion improve drama dialogue?",
    "Which embedding model works best for the Chinese–Thai task?",
    "Does multi-granularity RAG improve on sentence RAG?",
    "Does agent routing improve on a fixed workflow?",
    "Does critic revision correct or introduce errors?",
    "Do learned error rules generalize?",
    "Does automatic optimization improve quality?",
    "Are improvements worth the API usage and latency?",
    "Does the system reduce human post-editing work?",
)
CONTRASTS = {
    1: (("baseline", "B1", "B0"),), 2: (("baseline", "B2", "B0"),),
    3: (("baseline", "B3", "B1"), ("baseline", "B3", "B2")),
    4: (("baseline", "B5", "B3"),), 6: (("rag", "R4", "R1"),),
    7: (("agentic", "A3", "A2"),), 8: (("agentic", "A2", "A1"),),
    10: (("optimization", "O5", "O0"),), 11: (("optimization", "O5", "O0"),),
}


def research_answer(index, results):
    if index == 5:
        return "See the retrieval measurements above. Translation model comparison requires downstream results."
    if index == 12:
        return "Unconfirmed. A human post-editing study is pending."
    findings = []
    for stage, left, right in CONTRASTS.get(index, ()):
        first, second = results.get((stage, left), {}), results.get((stage, right), {})
        if first.get("result_status") != "evaluated" or second.get("result_status") != "evaluated":
            continue
        differences = []
        for name, label in (("chrf", "chrF++"), ("semantic_accuracy", "semantic judge score"),
                            ("average_latency_ms", "mean latency ms"), ("total_api_calls", "API calls")):
            if first.get(name) is not None and second.get(name) is not None:
                differences.append(f"{label} {first[name] - second[name]:+.2f}")
        if differences:
            findings.append(f"{left} versus {right} on {stage} samples gave " + ", ".join(differences) + ".")
    return " ".join(findings) if findings else "No verified comparison is available for this question."


def optional(path, default):
    return read_json(path) if path.is_file() else default


def baseline_results(artifacts, dataset):
    root = artifacts / "experiments"
    probe = optional(artifacts / "reports" / "api_probe.json", {})
    endpoint = os.environ.get("OLLAMA_URL")
    model = os.environ.get("OLLAMA_MODEL")
    if not endpoint or not model or probe.get("model") != model or probe.get("chat") != "ok":
        return []
    configs = {eid: optional(root / eid / "config.json", {}) for eid in EXPERIMENTS}
    checks = [config for config in configs.values() if config]
    if not checks or any(item.get("model") != model or item.get("api_endpoint_hash") != digest(endpoint)
                         for item in checks):
        return []
    report = summarize(root, dataset)
    results = []
    for data in report["summaries"]:
        eid = data["experiment_id"]
        if not configs[eid]:
            continue
        target = report["manifest"]["actual"]
        evaluated = data["completed_samples"] == target and data["common_judged_samples"] == target
        predictions = report["data"][eid]["predictions"].values()
        latencies = [row["request_latency_ms"] for row in predictions]
        results.append({"experiment_id": eid, "phase": "baseline", "dataset_split": "baseline_pilot",
                        "architecture": configs[eid]["design"], "sample_count": target,
                        "successful_samples": data["completed_samples"], "failed_samples": data["failed_samples"],
                        "coverage": data["completed_samples"] / target if target else None,
                        "common_evaluated_samples": data["common_evaluated_samples"],
                        "chrf": data["chrf_score"], "bleu": data["bleu_score"], "comet": data["comet_score"],
                        "model_id": model, "config_hash": configs[eid]["config_hash"],
                        "p50_latency_ms": percentile(latencies, .50), "p95_latency_ms": percentile(latencies, .95),
                        "average_api_calls_per_cue": (data["total_api_calls"] / data["completed_samples"]
                                                     if data["completed_samples"] else None),
                        "input_tokens": data["total_prompt_tokens"], "output_tokens": data["total_completion_tokens"],
                        "result_status": "evaluated" if evaluated else "partial",
                        **{key: data.get(key) for key in ("semantic_score", "naturalness_score", "drama_style_score",
                            "emotion_score", "pronoun_score", "register_score", "context_score",
                            "normalized_edit_distance", "average_latency_ms", "total_api_calls")}})
    baseline_comparisons(artifacts / "reports" / "statistical_comparison.csv", report)
    return results


def baseline_comparisons(path, report):
    cohort = {sample["sample_id"]: sample for sample in report["pilot"]}
    groups = {sid: (*episode_key(sample), *sample["scope"]) for sid, sample in cohort.items()}
    refs = {sid: report["thai"][episode_key(sample)][report["gold_index"][sid]]["original_text"]
            for sid, sample in cohort.items()}
    translations = {eid: {sid: row for sid, row in item["predictions"].items()
                          if row.get("prediction_th", "").strip()} for eid, item in report["data"].items()}
    scores = {eid: {sid: 1 - per_sample(row["prediction_th"], refs[sid],
                                       row["timestamp"]["end_ms"] - row["timestamp"]["start_ms"])
                           ["normalized_edit_distance"] for sid, row in rows.items()}
              for eid, rows in translations.items()}
    pairs = []
    for a, b in combinations(scores, 2):
        common = sorted(scores[a].keys() & scores[b].keys())
        if not common:
            continue
        measures = paired_statistics(scores[a], scores[b], groups, report["manifest"]["seed"])
        gold = [refs[sid] for sid in common]
        chrf = [corpus_scores([translations[eid][sid]["prediction_th"] for sid in common], gold)["chrf_score"]
                for eid in (a, b)]
        pairs.append({"experiment_a": a, "experiment_b": b, "pair_scope": "common_successful_baseline_cues",
                      "bootstrap_metric": "inverse_normalized_edit_distance",
                      "chrf_a": chrf[0], "chrf_b": chrf[1], **measures})
    if pairs:
        write_csv(path, pairs, tuple(pairs[0]))


def recorded_results(artifacts, research, dataset):
    rows = []
    for phase, experiments in (
        ("baseline", EXPERIMENTS),
        *((f"embedding_{model}", [f"{model}_{rep}" for rep in REPRESENTATIONS]) for model in MODELS),
        ("rag", RAG), ("agentic", AGENTS),
        ("optimization", [f"O{i}" for i in range(6)]), ("final_test", ()),
    ):
        actual = [row for row in optional(research / f"{phase}_summary.json", [])
                  if row.get("provenance") == "real"]
        if phase == "baseline":
            actual.extend(baseline_results(artifacts, dataset))
        known = {row["experiment_id"] for row in actual}
        for row in actual:
            for output, internal in (("semantic_accuracy", "semantic_score"), ("thai_naturalness", "naturalness_score"),
                                     ("drama_style", "drama_style_score"), ("context_consistency", "context_score")):
                row[output] = row.get(internal)
            rows.append(row)
        for eid in experiments:
            if eid not in known:
                rows.append({"phase": phase, "experiment_id": eid, "result_status": "unavailable"})
    return rows


def selected_artifacts(root, reports, prompts_dir):
    selections = {stage: item for stage in ("baseline", "embedding", "rag", "agentic", "optimization")
                  if (item := optional(root / "selection" / f"{stage}.json", {}))}
    if not selections:
        return {}
    config = reports / "best_config.json"
    write_json(config, selections)
    files = {config.name: config}
    design = next((selections[stage] for stage in ("optimization", "agentic", "rag", "embedding", "baseline")
                   if stage in selections), None)
    if design is not None and (prompts_dir / "translation.txt").is_file():
        path = reports / "best_prompt.txt"
        prompt = load_prompts(prompts_dir)["translation"]
        recipe = design.get("recipe", {})
        if recipe.get("channels"):
            prompt += MEMORY_INSTRUCTION
        if recipe.get("prompt_suffix"):
            prompt += "\n" + recipe["prompt_suffix"]
        with atomic_file(path) as stream:
            stream.write(prompt + "\n")
        files[path.name] = path
    return files


def draw_baseline_progress(path, rows):
    baseline = [row for row in rows if row["phase"] == "baseline" and "successful_samples" in row]
    if not baseline:
        return None
    import matplotlib
    matplotlib.use("Agg")
    from matplotlib import pyplot as plt
    figure, axes = plt.subplots(figsize=(7, 3.8))
    axes.bar([row["experiment_id"] for row in baseline], [row["successful_samples"] for row in baseline],
             color="#2f604c")
    axes.set_ylim(0, max(row["sample_count"] for row in baseline))
    axes.set_ylabel("Successful pilot cues")
    axes.set_title("Baseline translation checkpoint coverage")
    path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(path, dpi=160, bbox_inches="tight")
    plt.close(figure)
    return path


def draw_embeddings(path, embeddings):
    usable = [(f"{model['model_id']}/{row['representation']}", row["ndcg_at_10"])
              for model in embeddings for row in model.get("summary", []) if row.get("ndcg_at_10") is not None]
    if not usable:
        return None
    import matplotlib
    matplotlib.use("Agg")
    from matplotlib import pyplot as plt
    labels, values = zip(*usable)
    figure, axes = plt.subplots(figsize=(7.8, 4.2))
    axes.bar(labels, values, color="#2f604c")
    axes.set_ylabel("nDCG@10")
    axes.set_title("Retrieval on Chinese overlapping-bigram relevance labels")
    axes.tick_params(axis="x", rotation=45 if len(labels) > 5 else 0)
    path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(path, dpi=160, bbox_inches="tight")
    plt.close(figure)
    return path


def draw_retrieval_efficiency(path, embeddings):
    points = []
    for model in embeddings:
        usable = [row for row in model.get("summary", []) if row.get("ndcg_at_10") is not None]
        if usable:
            best = max(usable, key=lambda row: row["ndcg_at_10"])
            points.append((f"{model['model_id']}/{best['representation']}",
                           best["mean_query_embedding_ms_all_fields"], best["ndcg_at_10"]))
    if not points:
        return None
    import matplotlib
    matplotlib.use("Agg")
    from matplotlib import pyplot as plt
    figure, axes = plt.subplots(figsize=(7.0, 4.2))
    for label, latency, score in points:
        axes.scatter(latency, score, color="#2f604c")
        axes.annotate(label, (latency, score), xytext=(7, 5), textcoords="offset points")
    axes.set_xlabel("Mean query embedding time for three fields (ms)")
    axes.set_ylabel("Proxy nDCG@10")
    axes.set_title("Retrieval quality and encoding latency")
    axes.margins(.22)
    path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(path, dpi=160, bbox_inches="tight")
    plt.close(figure)
    return path


def research_report(artifacts, stages, dataset=None):
    reports = artifacts / "reports"
    root = artifacts / "research"
    generated = root / "reports"
    rows = recorded_results(artifacts, generated, dataset or artifacts / "dataset")
    embeddings = optional(generated / "embedding_status.json", [])
    corpus = optional(root / "dataset" / "split_manifest.json", {})
    knowledge = optional(root / "knowledge" / "current.json", {})
    api = optional(reports / "api_probe.json", {})
    final = optional(root / "selection" / "final_freeze.json", {})
    write_json(reports / "all_experiments.json", rows)
    write_csv(reports / "all_experiments.csv", rows, OUTPUT_FIELDS)
    baselines = [row for row in rows if row["phase"] == "baseline"]
    write_csv(reports / "baseline_summary.csv", baselines, OUTPUT_FIELDS)
    write_json(reports / "human_evaluation_status.json", {
        "status": "pending_human_review",
        "blind_review_files": sorted(path.name for path in generated.glob("*_human_review.csv")),
        "actual_post_editing_time": None,
    })
    write_json(reports / "reproducibility_manifest.json", {
        "corpus": corpus, "knowledge": knowledge,
        "frozen_sample_ids": {
            label: [row["sample_id"] for row in read_rows(root / "dataset" / "splits" / f"{label}.jsonl")]
            for label in corpus.get("counts", {})
        },
        "embedding_query_ids": optional(root / "benchmark" / "query_set.json", {}).get("sample_ids", []),
        "embedding_runs": [{key: value for key, value in row.items() if key != "summary"} for row in embeddings],
        "final_freeze": final, "stages": stages,
    })
    status = optional(reports / "project_status.json", {})
    status.update(stages=stages, human_evaluation="pending_human_review")
    write_json(reports / "project_status.json", status)
    lines = ["# DramaRAG research report", ""]
    if corpus:
        counts = corpus["counts"]
        lines.extend([f"Frozen {corpus['grouping']} split contains {sum(counts.values()):,} eligible cues.",
                      ", ".join(f"{label} {count:,}" for label, count in counts.items()) + ".",
                      corpus["limitation"] or "", ""])
    if knowledge:
        lines.append(f"Knowledge memory contains {knowledge['counts']['sentence_memory']:,} sentence records.")
    if api:
        lines.append(f"The recorded API probe returned `{api.get('chat') or api.get('listing')}`.")
    measured_baselines = [row for row in baselines if "successful_samples" in row]
    if measured_baselines:
        lines.extend(["", "## Baseline checkpoints", ""])
        lines.extend(f"- {row['experiment_id']} completed {row['successful_samples']}/{row['sample_count']} cues "
                     f"with {row['total_api_calls']} translation-stage API calls."
                     for row in measured_baselines)
    lines.extend(["", "## Observed retrieval", ""])
    for model in embeddings:
        if model["status"] != "retrieval_measured":
            lines.append(f"- {model['model_id']} is unavailable. {model.get('reason', '')}")
            continue
        labeled = [result for result in model["summary"] if result.get("labeled_queries")]
        if labeled:
            best = max(labeled, key=lambda row: row["ndcg_at_10"])
            lines.append(f"- {model['model_id']} {best['representation']} had nDCG@10 "
                         f"{best['ndcg_at_10']:.3f} on {best['labeled_queries']} of {best['queries']} queries "
                         "with proxy evidence.")
    lines.extend(["", "These retrieval labels measure overlap in Chinese character bigrams. "
                  "Downstream quality requires translated predictions and independent evaluation.",
                  "", "## Stage status", ""])
    lines.extend(f"- {name} — {state['status']}. {state.get('reason', '')}".rstrip()
                 for name, state in stages.items())
    lines.extend(["", "## Research questions", ""])
    results = {(row["phase"], row["experiment_id"]): row for row in rows}
    for i, question in enumerate(QUESTIONS, 1):
        lines.extend([f"### RQ{i} {question}", "", research_answer(i, results), ""])
    with atomic_file(reports / "final_research_report.md") as stream:
        stream.write("\n".join(lines) + "\n")
    evaluation = ["# DramaRAG evaluation report", "",
                  "Relevance uses a Chinese character-bigram overlap proxy. Metrics exclude queries with no proxy labels.",
                  "", "| Model | Vector representation | Labeled queries | Recall@10 | MRR@10 | nDCG@10 |",
                  "| --- | --- | ---: | ---: | ---: | ---: |"]
    for model in embeddings:
        for item in model.get("summary", []):
            if item.get("ndcg_at_10") is not None:
                evaluation.append(f"| {model['model_id']} | {item['representation']} | {item['labeled_queries']} "
                                  f"| {item['recall_at_10']:.3f} | {item['mrr_at_10']:.3f} | {item['ndcg_at_10']:.3f} |")
    ranker = optional(generated / "retrieval_ranker_report.json", {})
    if ranker:
        evaluation.extend(["", "## Retrieval ranking", "", f"Ranker status is `{ranker['status']}`."])
        if "learned_ndcg_at_10" in ranker:
            evaluation.append(f"Fixed weights scored {ranker['fixed_mean_ndcg_at_10']:.3f} nDCG@10.")
            evaluation.extend(f"- {name} scored {score:.3f} nDCG@10."
                              for name, score in ranker["learned_ndcg_at_10"].items())
    evaluation.extend(["", "## Translation evaluation", "",
                       f"Evaluated experiment rows in this bundle: "
                       f"{sum(row['result_status'] == 'evaluated' for row in rows)}.",
                       "Human evaluation is pending.",
                       "See the stage status in the research report for blocked translation work."])
    with atomic_file(reports / "evaluation_report.md") as stream:
        stream.write("\n".join(evaluation) + "\n")
    charts = [draw_embeddings(reports / "charts" / "embedding_retrieval.png", embeddings),
              draw_retrieval_efficiency(reports / "charts" / "retrieval_efficiency.png", embeddings),
              draw_baseline_progress(reports / "charts" / "baseline_progress.png", rows)]
    names = {"project_status.json", "source_audit.md", "environment_report.json", "all_experiments.csv",
             "all_experiments.json", "reproducibility_manifest.json", "final_research_report.md",
             "evaluation_report.md", "api_probe.json", "pilot_manifest.json", "baseline_summary.csv",
             "human_evaluation_status.json", "statistical_comparison.csv", "baseline_review_smoke.json"}
    sources = {name: reports / name for name in names if (reports / name).is_file()}
    candidates = {"split_manifest.json", "dataset_statistics.json", "duplicate_groups.json", "embedding_summary.csv",
                  "retrieval_summary.csv",
                  "retrieval_ranker_report.json", "input_inventory.json", "embedding_downstream_selection.json",
                  "embedding_status.json", "optimization_history.jsonl", "learned_rules.jsonl", "rejected_rules.jsonl"}
    candidates.update(f"{stage}_{suffix}" for stage in ("rag", "agentic", "optimization", "final_test")
                      for suffix in ("summary.csv", "summary.json", "evaluation_status.json", "paired.csv"))
    sources.update({name: generated / name for name in candidates if (generated / name).is_file()})
    for name in ("stage_status.json", "last_budget_window.json", "supervisor_status.json"):
        if (root / name).is_file():
            sources[name] = root / name
    sources.update(selected_artifacts(root, reports, artifacts / "prompts"))
    phases = {"rag", "agentic", "optimization", "final_test", *(f"embedding_{model}" for model in MODELS)}
    for phase in phases:
        for kind in ("summary.csv", "summary.json", "paired.csv", "human_review.csv"):
            file = generated / f"{phase}_{kind}"
            if file.is_file():
                sources[file.name] = file
        for config in (root / "runs" / phase).glob("*/config.json"):
            if read_json(config).get("provenance") != "real":
                continue
            for name in ("config.json", "checkpoint.json", "predictions.jsonl", "evaluation.jsonl", "comet.json"):
                file = config.parent / name
                if file.is_file():
                    sources[f"runs/{phase}/{config.parent.name}/{name}"] = file
    for row in measured_baselines:
        eid = row["experiment_id"]
        folder = artifacts / "experiments" / eid
        for name in ("config.json", "comparison.csv", "predictions.jsonl", "evaluation.jsonl", "errors.jsonl"):
            file = folder / name
            if file.is_file():
                sources[f"baseline/{eid}/{name}"] = file
    sources.update({f"charts/{chart.name}": chart for chart in charts if chart})
    secret = os.environ.get("OLLAMA_API_KEY", "").encode("utf-8")
    temp = reports / "research_bundle.tmp"
    dest = reports / "report_bundle.zip"
    try:
        with ZipFile(temp, "w", compression=ZIP_DEFLATED) as bundle:
            for name, path in sorted(sources.items()):
                contents = path.read_bytes()
                if secret and secret in contents:
                    raise ValueError(f"Report was withheld because {name} contains credential material.")
                bundle.writestr(f"reports/{name}", contents)
        temp.replace(dest)
    finally:
        temp.unlink(missing_ok=True)
    return dest
