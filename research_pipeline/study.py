import os
import time
from argparse import Namespace
from contextlib import contextmanager
from pathlib import Path
from urllib.parse import urlsplit

from core.config import EXPERIMENTS, environment_int, generation_settings, load_prompts, settings_from
from core.context_builder import evaluation_context
from core.dataset import episode_index, open_pilot
from core.environment import dependencies, git_commit
from core.evaluator import load_gold, prediction_data, run_evaluation, run_review
from core.metrics import HAN
from core.remote_client import Budget, BudgetExceeded, RemoteClient, RemoteError, Usage
from core.report import generate_report, summarize
from core.storage import Journal, digest, file_hash, read_json, read_rows, write_json
from core.translator import run_translation, translate

from .corpus import load_corpus
from .evaluation import cohort_manifest, evaluate
from .inference import AGENTS, RAG, Retriever, translate_sample
from .memory import load
from .retrieval import MODELS, Embedder, LexicalIndex, ModelUnavailable, vector_store

class StageBlocked(RuntimeError):
    pass


class TimedBudget(Budget):
    def __init__(self, calls, tokens, seconds):
        super().__init__(calls, tokens)
        self.deadline = time.monotonic() + seconds

    def reserve(self, estimate):
        stop_file = os.environ.get("DRAMARAG_STOP_FILE")
        if stop_file and Path(stop_file).is_file():
            raise BudgetExceeded("Stopped at a safe checkpoint")
        if time.monotonic() >= self.deadline:
            raise BudgetExceeded("Runtime budget exhausted before starting the next request")
        super().reserve(estimate)


class StudyRemoteClient(RemoteClient):
    def chat(self, prompt, item, generation, validate, usage):
        def validate_compatible(row):
            if {"speaker_intent", "supporting_cue_ids", "confidence"} <= row.keys():
                # The serving adapter can encode these two flags as JSON booleans.
                row = {**row, **{key: str(row[key]).lower() for key in ("sarcasm", "ambiguity")
                                if type(row.get(key)) is bool}}
            return validate(row)

        return super().chat(prompt, item, generation, validate_compatible, usage)


def study_client(args):
    if not all(os.environ.get(name, "").strip() for name in ("OLLAMA_URL", "OLLAMA_MODEL", "OLLAMA_API_KEY")):
        raise StageBlocked("Set OLLAMA_URL, OLLAMA_MODEL and OLLAMA_API_KEY in the local environment.")
    client = StudyRemoteClient.from_env()
    url = urlsplit(client.url)
    protocol = os.environ.get("API_PROTOCOL", "auto").strip().lower()
    if protocol not in {"auto", client.protocol}:
        raise StageBlocked("API_PROTOCOL disagrees with the configured endpoint path.")
    if url.scheme != "https" and url.hostname not in {"localhost", "127.0.0.1", "::1"}:
        raise StageBlocked("The configured remote service must use HTTPS for a bearer credential.")
    client.budget = TimedBudget(args.max_api_calls, args.max_tokens, args.max_runtime)
    client.timeout = min(client.timeout, args.max_runtime)
    if client.concurrency != 1:
        raise StageBlocked("Research workloads require API_CONCURRENCY=1 until concurrency is validated.")
    try:
        listed = client.model in client.models()
    except RemoteError as exc:
        if exc.http_status not in (404, 405, 501):
            raise StageBlocked(f"Cannot verify the configured model ({exc}).") from None
        listed = False
    if not listed:
        usage = Usage()

        def validate(row):
            if row.get("ok") is not True:
                raise ValueError("Unexpected model verification response.")
            return row

        try:
            generation = {"max_tokens": 128, "temperature": None, "seed": None, "structured": True}
            client.chat('Return exactly {"ok":true} as JSON.', {}, generation, validate, usage)
        except RemoteError as exc:
            raise StageBlocked(f"Cannot verify the configured model through chat ({exc}).") from None
        if usage.reported_models != [client.model]:
            raise StageBlocked("Chat did not confirm the model ID in OLLAMA_MODEL.")
    return client


def settings_and_prompts(args, project):
    settings = settings_from(getattr(args, "settings", project / "configs/settings.json"))
    prompts = load_prompts(getattr(args, "prompts_dir", project / "prompts"))
    return settings, prompts


def baseline(args, project, artifacts, dataset, client):
    from core.config import experiment_configs

    manifest, pilot, chinese = open_pilot(dataset)
    settings, prompts = settings_and_prompts(args, project)
    variants = experiment_configs(getattr(args, "experiment_config", project / "configs/experiments.json"))
    if len(pilot) != args.pilot_size:
        raise StageBlocked("Baseline pilot size does not match the requested size.")
    experiments = artifacts / "experiments"
    reports = artifacts / "reports"
    upper_per_sample = sum((1 + int(cfg["emotion"]) +
                            (settings["adaptive_max_expansions"] + 1 if cfg["adaptive"] else 0))
                           * (client.retries + 1) for cfg in variants.values())
    write_json(reports / "baseline_budget.json", {
        "request_upper_bound_no_prior_results": len(pilot) * upper_per_sample,
        "configured_call_budget": args.max_api_calls, "configured_token_budget": args.max_tokens,
        "configured_runtime_seconds": args.max_runtime,
    })
    smoke_ids = {sample["sample_id"] for sample in pilot[:5]}
    def smoke_complete():
        for eid in variants:
            latest, _, _, _ = prediction_data(experiments / eid, eid, manifest)
            if any(latest.get(sid, {}).get("status") != "success" for sid in smoke_ids):
                return False
        return True

    if not smoke_complete() and not run_translation(
            experiments, manifest, pilot, chinese, variants, prompts, settings,
            client, min(5, len(pilot)), True):
        raise StageBlocked("Baseline smoke phase is incomplete. Resume with the same configuration.")
    for eid in variants:
        latest, _, _, _ = prediction_data(experiments / eid, eid, manifest)
        for sample in pilot[:5]:
            prediction = latest[sample["sample_id"]]["prediction_th"]
            if not prediction or not prediction.strip() or HAN.search(prediction):
                raise StageBlocked(f"{eid} smoke validation requires review before the full experiment.")
    thai, refs = load_gold(dataset, manifest)
    smoke_review = reports / "baseline_review_smoke.json"
    if not smoke_review.exists():
        sample = pilot[0]
        sid = sample["sample_id"]
        latest, _, config, _ = prediction_data(experiments / "B0", "B0", manifest)
        prediction = latest[sid]
        context = evaluation_context(sample, chinese, thai, refs, settings["evaluation_context"],
                                     prediction["prediction_th"])
        results = {}
        for stage, prompt in (("judge", "evaluation"), ("errors", "error_analysis")):
            halted, completed = run_review(experiments / "B0", "B0", {sid: prediction}, {sid: context},
                                           stage, prompts[prompt], settings, client, config["config_hash"])
            results[stage] = "passed" if completed else "retry_pending"
            if halted:
                break
        write_json(smoke_review, {"sample_id": sid, "review": results})
    if not run_translation(experiments, manifest, pilot, chinese, variants, prompts, settings,
                           client, len(pilot), True):
        raise StageBlocked("Baseline translation budget ended or the API failed. Resume to continue.")
    if not run_evaluation(experiments, manifest, pilot, chinese, thai, refs, variants, prompts,
                          settings, client, "judge", not args.skip_comet):
        raise StageBlocked("Baseline evaluation is incomplete.")
    if not run_evaluation(experiments, manifest, pilot, chinese, thai, refs, variants, prompts,
                          settings, client, "errors", False):
        raise StageBlocked("Baseline contextual error analysis is incomplete.")
    report = summarize(experiments, dataset)
    measures = report["summaries"]
    candidates = [row for row in measures if row["coverage"] == 1 and
                  row["semantic_score"] is not None and row["naturalness_score"] is not None and
                  row["chrf_score"] is not None]
    if not candidates:
        raise StageBlocked("Baseline selection requires comparable complete contextual scores and chrF++.")
    best = max(candidates, key=lambda row: (
        .4 * row["semantic_score"] / 5 + .35 * row["naturalness_score"] / 5 + .25 * row["chrf_score"] / 100,
        -row["average_latency_ms"]))
    selection = {"experiment_id": best["experiment_id"], "design": variants[best["experiment_id"]],
                 "dataset_hash": manifest["dataset_hash"], "pilot_hash": manifest["pilot_hash"],
                 "provenance": "configured_api_validated", "model": client.model}
    write_json(artifacts / "research" / "selection" / "baseline.json", selection)
    generate_report(experiments, dataset, reports, project, settings["evaluation_context"])
    return selection


def read_selection(root, name):
    path = root / "selection" / f"{name}.json"
    if not path.exists():
        raise StageBlocked(f"{name} requires a validated result before dependent experiments can start.")
    return read_json(path)


def load_source(root, label, limit=None, offset=0):
    dataset = root / "dataset"
    manifest = load_corpus(dataset)
    sample_path = dataset / "splits" / f"{label}.jsonl"
    end = offset + limit if limit is not None else None
    samples = read_rows(sample_path)[offset:end]
    if not samples or any(row["split"] != label for row in samples):
        raise StageBlocked(f"Missing or invalid frozen {label} cues.")
    chinese = episode_index(dataset / "aligned" / "episode_chinese.jsonl", "chinese")
    return manifest, samples, chinese


def load_references(root):
    dataset = root / "dataset"
    refs = read_json(dataset / "splits" / "gold_index.json")
    thai = episode_index(dataset / "aligned" / "episode_gold.jsonl", "thai_gold")
    return thai, {sid: item["th_index"] for sid, item in refs.items()}


def rule_set(root):
    file = root / "selection" / "rules.json"
    if not file.exists():
        return []
    record = read_json(file)
    if digest(record["rules"]) != record["rule_version"]:
        raise ValueError("Rule version failed verification.")
    return record["rules"]


def recipes_for(root, stage):
    if stage == "rag":
        baseline = read_selection(root, "baseline")["design"]
        rules = rule_set(root)
        return {eid: {"baseline": baseline, "channels": list(channels)}
                for eid, channels in RAG.items() if eid != "R6" or rules}
    if stage == "agentic":
        recipe = read_selection(root, "rag")["recipe"]
        channels = set(recipe["channels"]) - {"rules"}
        return {eid: {**recipe, **({"agent_level": i} if i else {}), "channels": sorted(
            (channels or (set(RAG["R4"]) if i >= 4 else set())) | ({"rules"} if eid == "A5" else set()))}
                for i, eid in enumerate(AGENTS) if eid != "A5" or rule_set(root)}
    raise ValueError("Unknown experiment stage.")


def retrieval_model(root, model_id=None):
    if model_id is not None:
        return model_id
    selected = root / "selection" / "embedding.json"
    if selected.exists():
        return read_json(selected)["embedding_model"]
    statuses = read_json(root / "reports" / "embedding_status.json")
    measured = [model for model in statuses if model["status"] == "retrieval_measured" and
                any(row.get("labeled_queries") for row in model["summary"])]
    if not measured:
        raise StageBlocked("A measured retrieval model is required.")
    return max(measured, key=lambda model: max(row.get("ndcg_at_10", -1)
                                              for row in model["summary"]))["model_id"]


def embedding_downstream(args, project, root, client=None):
    client = client or study_client(args)
    design = read_selection(root, "baseline")["design"]
    status_path = root / "reports" / "embedding_status.json"
    if not status_path.is_file():
        raise StageBlocked("Run intrinsic retrieval benchmarks before evaluating translation.")
    models = [row for row in read_json(status_path) if row["status"] == "retrieval_measured"]
    if not models:
        raise StageBlocked("No embedding model has a measured retrieval result.")
    choices = []
    channels = {
        "V1": ["sentence"], "V2": ["context"], "V3": ["emotion"],
        "V4": ["sentence", "context"], "V5": ["sentence", "context", "emotion", "lexical", "rerank"],
    }
    for model in models:
        model_id = model["model_id"]
        current = Namespace(**{**vars(args), "embedding_model": model_id})
        variants = {f"{model_id}_{rep}": {"baseline": design, "channels": fields}
                    for rep, fields in channels.items()}
        choice = run_stage(current, project, root, f"embedding_{model_id}", variants, client=client)
        if choices and choice["cohort_hash"] != choices[0]["cohort_hash"]:
            raise StageBlocked("Embedding downstream cohorts do not match.")
        choices.append(choice)
    selection = max(choices, key=lambda row: (row["quality_objective"], row["experiment_id"]))
    selected = {**selection, "candidate_models": [row["model_id"] for row in models]}
    write_json(root / "selection" / "embedding.json", selected)
    write_json(root / "reports" / "embedding_downstream_selection.json", selected)
    return selected


@contextmanager
def open_retriever(root, model_id, deadline=None):
    memory, records, _ = load(root)
    try:
        embedder = Embedder(MODELS[model_id], deadline=deadline)
        try:
            with vector_store(root, memory["memory_version"], model_id, embedder, records) as (store, identity, _):
                yield Retriever(store, embedder, LexicalIndex(records), records), {
                    "embedding_model": model_id, "embedding_revision": embedder.revision,
                    "index_version": identity, "memory_version": memory["memory_version"],
                }
        finally:
            embedder.close()
    except ModelUnavailable as exc:
        raise StageBlocked(str(exc)) from None


def implementation_version():
    folder = Path(__file__).parent
    return digest({path.name: file_hash(path) for path in sorted(folder.glob("*.py"))})


def matching_predictions(path, config):
    def controls(item):
        return {key: value for key, value in item.items() if key not in {"experiment_id", "config_hash"}}

    eligible = set(config["sample_ids"])
    reused = {}
    for file in sorted(path.parent.parent.glob("*/*/config.json")):
        if file.parent == path:
            continue
        donor = read_json(file)
        if controls(donor) != controls(config):
            continue
        identity = donor["config_hash"]
        if digest({key: value for key, value in donor.items() if key != "config_hash"}) != identity:
            raise ValueError("A reusable prediction configuration failed its hash check.")
        latest = {}
        for row in read_rows(file.parent / "predictions.jsonl"):
            if row.get("config_hash") != identity or row.get("experiment_id") != donor["experiment_id"]:
                raise ValueError("A reusable prediction disagrees with its experiment identity.")
            latest[row["sample_id"]] = row
        for sid in eligible:
            row = latest.get(sid, {})
            if row.get("status") == "success" and row.get("prediction_th"):
                reused.setdefault(sid, {**row, "reused_from": row.get("reused_from", {
                    "experiment_id": donor["experiment_id"], "config_hash": identity,
                })})
        if eligible <= reused.keys():
            break
    return reused


def run_variant(path, eid, corpus, samples, chinese, recipe, prompts, settings, client,
                vectors, retriever, rules, project, resume, final_version=None, provenance="real"):
    manifest = cohort_manifest(corpus, samples)
    config = {"experiment_id": eid, **manifest, "split_identity": corpus["identity"],
              "recipe": recipe, "model": client.model, "api_protocol": client.protocol,
              "endpoint_hash": digest(client.url), "generation": generation_settings(settings),
              "prompts": {name: digest(value) for name, value in prompts.items()},
              "settings_hash": digest(settings), "rules_version": digest(rules),
              "source_commit": git_commit(project), "implementation_version": implementation_version(),
              "dependencies": dependencies(), "seed": corpus["seed"],
              "final_version": final_version, "provenance": provenance, **vectors}
    identity = digest(config)
    config["config_hash"] = identity
    folder = path / eid
    existing = folder / "config.json"
    if existing.exists() and read_json(existing) != config:
        raise ValueError(f"{eid} configuration changed. Use a new artifacts directory or the original settings.")
    journal = Journal(folder / "predictions.jsonl", identity, eid, resume)
    if set(journal.latest) - set(manifest["sample_ids"]):
        raise ValueError("Checkpoint contains a sample outside the frozen cohort.")
    write_json(existing, config)
    reused = matching_predictions(folder, config) if resume and len(journal.latest) < len(samples) else {}
    started = time.time()
    smoke_count = min(5, len(samples))
    for offset, sample in enumerate(samples):
        if offset == smoke_count:
            for item in samples[:smoke_count]:
                text = journal.latest.get(item["sample_id"], {}).get("prediction_th")
                if not text or HAN.search(text):
                    raise StageBlocked(f"{eid} smoke validation requires review.")
        sid = sample["sample_id"]
        if journal.latest.get(sid, {}).get("status") == "success":
            continue
        if sid in reused:
            row, fatal = reused[sid].copy(), False
        elif recipe.get("legacy"):
            row, fatal = translate(client, sample, chinese, recipe["baseline"], prompts, settings)
        else:
            row, fatal = translate_sample(client, sample, chinese, recipe, prompts, settings, retriever, rules)
        if any(model != client.model for model in row["reported_models"]):
            row.update(status="failed", error_message="API reported a different served model")
            fatal = True
        if offset < smoke_count and row["status"] == "success" and (
                not row["prediction_th"] or HAN.search(row["prediction_th"])):
            row.update(status="failed", error_message="Smoke result failed subtitle validation")
            fatal = True
        journal.append(row)
        count = sum(row["status"] == "success" for row in journal.latest.values())
        write_json(folder / "checkpoint.json", {"config_hash": identity, "requested_ids": manifest["sample_ids"],
                   "successful": count, "started_this_run_unix": started, "updated_unix": time.time()})
        if fatal:
            raise StageBlocked(f"{eid} stopped at a safe checkpoint ({row['error_message']}).")
    if any(journal.latest.get(sid, {}).get("status") != "success" for sid in manifest["sample_ids"]):
        raise StageBlocked(f"{eid} has retryable samples. Use --resume.")
    print(f"{eid}: {len(samples)}/{len(samples)} successful")


def run_stage(args, project, root, stage, variants, label="validation", client=None,
              evaluate_results=True, final_version=None):
    client = client or study_client(args)
    corpus, samples, chinese = load_source(root, label, args.limit)
    settings, prompts = settings_and_prompts(args, project)
    rules = rule_set(root)
    reports = root / "reports"
    recipes = {}
    for eid, recipe in variants.items():
        recipes[eid] = {"max_agent_steps": environment_int("MAX_AGENT_STEPS", 8, 1),
                        "max_revision_rounds": environment_int("MAX_REVISION_ROUNDS", 2, 0),
                        **recipe}
    estimated = sum(recipe.get("max_api_calls_per_cue", 16) for recipe in recipes.values()) * len(samples)
    write_json(reports / f"{stage}_budget.json", {"translation_request_upper_bound": estimated,
               "cohort": len(samples), "variants": list(recipes), "configured_call_budget": args.max_api_calls,
               "configured_token_budget": args.max_tokens, "configured_runtime_seconds": args.max_runtime})
    model_id = retrieval_model(root, getattr(args, "embedding_model", None)) if any(
        set(recipe["channels"]) - {"rules"} for recipe in recipes.values()) else None
    path = root / "runs" / stage
    metadata = {}

    def run(retriever, vectors):
        metadata.update(vectors)
        for eid, recipe in recipes.items():
            run_variant(path, eid, corpus, samples, chinese, recipe, prompts, settings, client,
                        vectors, retriever, rules if "rules" in recipe["channels"] else [],
                        project, args.resume, final_version)

    if model_id:
        with open_retriever(root, model_id) as (retriever, vectors):
            run(retriever, vectors)
    else:
        run(None, {})
    if not evaluate_results:
        return
    # Release embedding weights before starting COMET.
    thai, refs = load_references(root)
    best = evaluate(path, reports, stage, corpus, samples, chinese, thai, refs, variants,
                    prompts, settings, client, not args.skip_comet)
    if label == "test":
        summary = read_json(reports / f"{stage}_summary.json")
        if all(row["judge_complete"] for row in summary):
            return summary
        raise StageBlocked("Final translations are frozen. Resume to complete their evaluation.")
    if best and label == "validation" and all(
            row["judge_complete"] and row["result_status"] == "evaluated"
            for row in read_json(reports / f"{stage}_summary.json")):
        choice = {"experiment_id": best["experiment_id"], "recipe": recipes[best["experiment_id"]],
                  "quality_objective": best["quality_objective"], "cohort_hash": digest(samples),
                  "dataset_identity": corpus["identity"], "model": client.model, **metadata}
        write_json(root / "selection" / f"{stage}.json", choice)
        return choice
    raise StageBlocked(f"{stage} lacks complete comparable validation. Resume when the budget is available.")


def final_test(args, project, root, client=None):
    client = client or study_client(args)
    baseline_choice = read_selection(root, "baseline")
    rag_choice = read_selection(root, "rag")
    agent_choice = read_selection(root, "agentic")
    optimized = read_selection(root, "optimization")
    from core.config import experiment_configs
    designs = experiment_configs(project / "configs/experiments.json")
    baseline = baseline_choice["experiment_id"]
    variants = {"B0": {"baseline": designs["B0"], "channels": [], "legacy": True}}
    if baseline != "B0":
        variants[baseline] = {"baseline": designs[baseline], "channels": [], "legacy": True}
    variants.update({choice["experiment_id"]: choice["recipe"]
                     for choice in (rag_choice, agent_choice, optimized)})
    corpus, samples, _ = load_source(root, "test", args.limit)
    settings, prompts = settings_and_prompts(args, project)
    model_id = optimized["embedding_model"]
    for choice in (rag_choice, agent_choice, optimized):
        if choice["dataset_identity"] != corpus["identity"] or choice["model"] != client.model:
            raise StageBlocked("Validation selections do not belong to this frozen corpus and model.")
        if choice["embedding_model"] != model_id:
            raise StageBlocked("Final selection contains mixed embedding versions.")
    with open_retriever(root, model_id) as (_, vectors):
        if any(choice["index_version"] != vectors["index_version"]
               for choice in (rag_choice, agent_choice, optimized)):
            raise StageBlocked("The validated vector index version has changed.")
    freeze_path = root / "selection" / "final_freeze.json"
    plan = {"dataset_identity": corpus["identity"], "samples": [sample["sample_id"] for sample in samples],
            "variants": variants, "settings": settings, "prompts": {k: digest(v) for k, v in prompts.items()},
            "rules_version": digest(rule_set(root)), "model": client.model, "api_protocol": client.protocol,
            "endpoint_hash": digest(client.url), "implementation_version": implementation_version(), **vectors}
    plan["final_version"] = digest(plan)
    if freeze_path.exists() and read_json(freeze_path) != plan:
        raise StageBlocked("Final-test inputs have changed. Restore the original frozen inputs to resume.")
    write_json(freeze_path, plan)
    args.embedding_model = model_id
    return run_stage(args, project, root, "final_test", variants, "test", client,
                     final_version=plan["final_version"])
