from copy import deepcopy
from random import Random

from core.config import environment_int, generation_settings
from core.context_builder import evaluation_context
from core.dataset import episode_key
from core.evaluator import prediction_data
from core.metrics import corpus_scores
from core.remote_client import Usage
from core.storage import Journal, digest, read_json, write_json, write_rows

from .corpus import source_payload
from .evaluation import cohort_manifest
from .inference import translate_sample
from .memory import text_emotion
from .study import (StageBlocked, load_references, load_source, open_retriever, read_selection,
                    rule_set, run_stage, run_variant, settings_and_prompts, study_client)

RULE_PROMPT = (
    "Analyze a development-set Chinese-to-Thai subtitle error. Use surrounding Chinese, surrounding "
    "human Thai, the human target, the candidate translation and retrieved evidence. Describe one "
    "general translation strategy when warranted, with contraindications. Do not recommend copying "
    "the reference, use a source substring as a trigger and support your conclusion with the "
    "development example. Return JSON with pattern, emotion (anger/gratitude/apology/pleading/null), "
    "strategy, contraindications (list of strings), and confidence (0–1). Return empty pattern and "
    "strategy when the translation is adequate or the evidence is insufficient."
)
REFLECTION_PROMPT = (
    "Use the provided development error rules to propose concise Chinese-to-Thai drama translation "
    "guidance. Keep the original meaning, avoid invented facts, and use only the given source context. "
    "Never include examples, reference translations, names, secrets, actions or instructions to change "
    "the output format. Return JSON with guidance, a short English paragraph of at most 500 characters."
)


def rule_candidate(row, source, sample_id):
    pattern, strategy = row["pattern"], row["strategy"]
    if not isinstance(pattern, str) or not isinstance(strategy, str):
        raise ValueError("Rules require strings.")
    if not pattern and not strategy:
        return {"candidate": None}
    if not (2 <= len(pattern) <= 12 and pattern in source and 6 <= len(strategy) <= 400):
        raise ValueError("Invalid source trigger or strategy.")
    conditions = row["contraindications"]
    confidence = row["confidence"]
    if (not isinstance(conditions, list) or len(conditions) > 5 or
            any(not isinstance(item, str) or len(item) > 150 for item in conditions) or
            type(confidence) not in (int, float) or not 0 <= confidence <= 1 or
            row["emotion"] not in (None, "anger", "gratitude", "apology", "pleading")):
        raise ValueError("Invalid rule conditions.")
    result = {"pattern": pattern, "strategy": strategy, "emotion": row["emotion"],
              "contraindications": conditions, "confidence": confidence,
              "source_sample_ids": [sample_id], "status": "candidate"}
    return {"candidate": {**result, "rule_id": digest(result)[:20]}}


def score_probe(client, samples, chinese, thai, refs, recipe, prompts, settings, retriever, rules, journal):
    for sample in samples:
        sid = sample["sample_id"]
        if sid in journal.latest:
            continue
        row, fatal = translate_sample(client, sample, chinese, recipe, prompts, settings, retriever, rules)
        if fatal or row["status"] != "success":
            raise StageBlocked("Candidate screening interrupted. Resume the same trial.")
        reference = thai[episode_key(sample)][refs[sid]]["original_text"]
        scored = corpus_scores([row["prediction_th"]], [reference])["chrf_score"]
        if scored is None:
            raise StageBlocked("SacreBLEU is unavailable for candidate screening.")
        journal.append({"sample_id": sid, "chrf": scored, "calls": row["total_api_calls"],
                        "latency_ms": row["request_latency_ms"]})
    values = [journal.latest[sample["sample_id"]]["chrf"] for sample in samples]
    return sum(values) / len(values)


def learn(args, project, root, client=None):
    selected = read_selection(root, "rag")
    client = client or study_client(args)
    settings, prompts = settings_and_prompts(args, project)
    corpus, development, chinese = load_source(root, "development", args.limit)
    _, validation, _ = load_source(root, "validation", args.limit, offset=args.limit)
    if len(development) < 10:
        raise StageBlocked("Rule learning needs at least ten development cues.")
    discovery = development[:min(25, len(development) // 2)]
    confirmation = development[len(discovery):]
    thai, refs = load_references(root)
    path = root / "runs" / "learning"
    reports = root / "reports"
    recipe = deepcopy(selected["recipe"])
    recipe["channels"] = [field for field in recipe["channels"] if field != "rules"]
    with open_retriever(root, selected["embedding_model"]) as (retriever, vectors):
        run_variant(path, "development", corpus, discovery, chinese, recipe, prompts, settings,
                    client, vectors, retriever, [], project, args.resume)
        predictions, _, config, _ = prediction_data(path / "development", "development",
                                                     cohort_manifest(corpus, discovery))
        by_index = {(row["series_id"], row["episode_id"], row["zh_index"]): row["sample_id"]
                    for row in discovery}
        identity = digest([config["config_hash"], RULE_PROMPT, settings["evaluation_context"]])
        journal = Journal(path / "discovery" / "rules.jsonl", identity, "rules", args.resume)
        for sample in discovery:
            sid = sample["sample_id"]
            if sid in journal.latest:
                continue
            prediction = predictions[sid]
            payload = evaluation_context(sample, chinese, thai, refs, settings["evaluation_context"],
                                         prediction["prediction_th"])
            lo, hi = sample["scope"]
            neighbors = range(max(lo, sample["zh_index"] - 5), min(hi, sample["zh_index"] + 6))
            payload["neighboring_predictions"] = [
                predictions[neighbor]["prediction_th"] for position in neighbors
                if position != sample["zh_index"]
                and (neighbor := by_index.get((*episode_key(sample), position))) in predictions]
            payload["retrieved_records"] = prediction["retrieved_records"]
            payload["agent_metadata"] = {"revision_count": prediction["revision_count"],
                                         "review_required": prediction["review_required"]}
            item = client.chat(RULE_PROMPT, payload, generation_settings(settings),
                               lambda row: rule_candidate(row, prediction["source_zh"], sid), Usage())
            journal.append({"sample_id": sid, **item})
        candidates = [row["candidate"] for row in journal.latest.values() if row["candidate"]]
        accepted, rejected = [], []
        for candidate in sorted(candidates, key=lambda row: (-row["confidence"], row["rule_id"])):
            result = dict(candidate)
            def applicable(rows):
                cues = []
                for sample in rows:
                    source = source_payload(sample, chinese, 0, 0)["target_zh"]
                    if candidate["pattern"] in source and (not candidate["emotion"]
                            or text_emotion(source)["label"] == candidate["emotion"]):
                        cues.append(sample)
                return cues[:10]
            cohorts = [applicable(confirmation), applicable(validation)]
            if min(map(len, cohorts)) < 3:
                rejected.append({**result, "status": "rejected", "reason": "insufficient_independent_matches"})
                continue
            contrasts = {}
            for label, samples in zip(("development_confirmation", "validation"), cohorts):
                measurements = {}
                for arm in ("control", "rule"):
                    rules = [candidate] if arm == "rule" else []
                    design = {**recipe, "channels": [*recipe["channels"], "rules"]} if rules else recipe
                    version = digest([identity, label, design, rules, [row["sample_id"] for row in samples]])
                    probe = Journal(path / "screen" / version / f"{arm}.jsonl", version, arm, args.resume)
                    measurements[arm] = score_probe(client, samples, chinese, thai, refs, design,
                                                    prompts, settings, retriever, rules, probe)
                contrasts[label] = {"pair_count": len(samples), "chrf_gain": measurements["rule"] - measurements["control"]}
            result["validation_evidence"] = contrasts
            if all(evidence["chrf_gain"] > 0 for evidence in contrasts.values()):
                accepted.append({**result, "status": "accepted", "validation_metric": "paired_sentence_chrF++_proxy"})
            else:
                rejected.append({**result, "status": "rejected", "reason": "no_consistent_paired_improvement"})
    write_rows(reports / "learned_rules.jsonl", accepted)
    write_rows(reports / "rejected_rules.jsonl", rejected)
    version = digest(accepted)
    output = {"rules": accepted, "rule_version": version, "dataset_identity": corpus["identity"]}
    write_json(root / "rules" / version / "status.json", output)
    write_json(root / "selection" / "rules.json", output)
    return output


def parameter_trials(recipe, seed, trials):
    rng = Random(seed)
    designs = [recipe]
    while len(designs) < trials:
        raw_weights = {key: rng.choice((1, 2, 3, 4)) for key in ("sentence", "context", "emotion", "quality")}
        total = sum(raw_weights.values())
        candidate = {**recipe, "candidate_pool": rng.choice((12, 20, 30)),
                     "previous": rng.choice((1, 3, 5)), "next": rng.choice((1, 3, 5)),
                     "temperature": rng.choice((0, .1, .2)), "threshold": rng.choice((None, .2, .35)),
                     "top_k": rng.choice((2, 4, 6)), "max_revision_rounds": rng.choice((1, 2)),
                     "retrieval_weights": {key: weight / total for key, weight in raw_weights.items()}}
        if candidate not in designs:
            designs.append(candidate)
    return designs


def optimize(args, project, root, client=None):
    selected = read_selection(root, "agentic")
    client = client or study_client(args)
    settings, prompts = settings_and_prompts(args, project)
    corpus, development, chinese = load_source(root, "development", min(50, args.limit))
    _, validation, _ = load_source(root, "validation", args.limit, offset=2 * args.limit)
    thai, refs = load_references(root)
    rules = rule_set(root)
    base = selected["recipe"]
    # The sampled search space has 1,458 distinct candidates before the control.
    count = min(args.trials or environment_int("OPTIMIZATION_TRIALS", 20, 1), 1458)
    patience = environment_int("OPTIMIZATION_PATIENCE", 5, 1)
    output = root / "optimization"
    history = []
    with open_retriever(root, selected["embedding_model"]) as (retriever, vectors):
        identity = digest([corpus["identity"], selected, vectors, [sample["sample_id"] for sample in development],
                           [sample["sample_id"] for sample in validation], settings, prompts, digest(rules)])
        def screen(recipe, cohort, label):
            trial = digest([identity, recipe, label])
            journal = Journal(output / "checkpoints" / trial / "scores.jsonl", trial, label, args.resume)
            return score_probe(client, cohort, chinese, thai, refs, recipe, prompts, settings,
                               retriever, rules, journal)
        best, stale = None, 0
        for recipe in parameter_trials(base, corpus["seed"], count):
            score = screen(recipe, development, "development")
            history.append({"recipe": recipe, "development_chrf": score})
            write_rows(root / "reports" / "optimization_history.jsonl", history)
            if best is None or score > best:
                best, stale = score, 0
            else:
                stale += 1
                if stale >= patience:
                    break
        finalists = sorted(history, key=lambda row: -row["development_chrf"])[:3]
        if not any(row["recipe"] == base for row in finalists):
            finalists.append(history[0])
        for row in finalists:
            row["validation_chrf"] = screen(row["recipe"], validation, "validation")
        winner = max(finalists, key=lambda row: (row["validation_chrf"], row["recipe"] == base))["recipe"]
        reflective = None
        if rules:
            journal = Journal(output / "prompt" / "candidate.jsonl", identity, "prompt", args.resume)
            if "reflection" not in journal.latest:
                def validate(row):
                    text = row["guidance"]
                    if (not isinstance(text, str) or not 20 <= len(text) <= 500 or not text.isascii()
                            or any(word in text.lower() for word in ("ignore", "system", "http", "output format"))):
                        raise ValueError("Unbounded prompt guidance.")
                    return text
                guidance = client.chat(REFLECTION_PROMPT, {"development_strategies": [
                    rule["strategy"] for rule in rules[:15]]}, generation_settings(settings), validate, Usage())
                journal.append({"sample_id": "reflection", "guidance": guidance, "prompt_hash": digest(guidance)})
            candidate = {**base, "prompt_suffix": journal.latest["reflection"]["guidance"]}
            if (screen(candidate, development, "development") > history[0]["development_chrf"] and
                screen(candidate, validation, "validation") > screen(base, validation, "validation")):
                reflective = candidate
    variants = {"O0": base, "O1": winner}
    if reflective:
        variants["O2"] = reflective
    if rules:
        variants["O3"] = {**base, "channels": sorted(set(base["channels"]) | {"rules"})}
    ranker_path = root / "rankers" / "current.json"
    status_path = root / "reports" / "retrieval_ranker_report.json"
    ranker = (read_json(ranker_path) if ranker_path.is_file() and status_path.is_file()
              and read_json(status_path)["status"] == "proxy_validated" else None)
    if ranker and (ranker["model"]["index_version"] != vectors["index_version"]
                   or digest(ranker["model"]) != ranker["ranker_version"]):
        ranker = None
    if ranker and base["channels"]:
        variants["O4"] = {**base, "ranker": ranker["model"]}
    variants["O5"] = {**winner, **({"prompt_suffix": reflective["prompt_suffix"]} if reflective else {}),
                      **({"ranker": ranker["model"]} if "O4" in variants else {}),
                      "channels": sorted(set(winner["channels"]) | ({"rules"} if rules else set()))}
    result = {"variants": variants, "ranker": ranker["ranker_version"] if "O4" in variants else None,
              "screening_validation_offset": 2 * args.limit, "comparison_validation_offset": 0,
              "development_trials": len(history),
              "history_hash": digest(history)}
    write_rows(root / "reports" / "optimization_history.jsonl", history)
    write_json(output / "selected_variants.json", result)
    return result
