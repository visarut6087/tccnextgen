import math
from collections import Counter
from functools import lru_cache

from core.storage import digest, write_json

from .corpus import source_payload
from .memory import features, tokens
from .retrieval import dense_search, fuse, metrics

FEATURES = ("sentence", "context", "emotion", "lexical", "context_overlap", "alignment")


def candidates_for(retriever, item, pool):
    query = features(item)
    fields = FEATURES[:3]
    vectors = retriever.embedder.encode([query[field] for field in fields], query=True)
    dense = {field: dense_search(retriever.store, field, vector, pool)
             for field, vector in zip(fields, vectors)}
    sparse = retriever.lexical.search(item["target_zh"], pool)
    lexical = {sid: 1 / (i + 1) for i, sid in enumerate(sparse)}
    candidates = fuse(*dense.values(), sparse)[:pool]
    context = set(tokens(query["context"]))
    result = {}
    for sid in candidates:
        row = retriever.records[sid]
        document = set(tokens(" ".join([*row["previous_zh"], row["source"], *row["next_zh"]])))
        cosines = [(1 + max(-1, min(1, dense[field].get(sid, -1)))) / 2 for field in fields]
        result[sid] = [*cosines, lexical.get(sid, 0), len(context & document) / max(1, len(context | document)),
                       row["alignment_confidence"]]
    return result


def rank_score(values, model):
    return model["intercept"] + sum(weight * value for weight, value in zip(model["weights"], values))


def train_ranker(root, retriever, development, validation, chinese, identity):
    from sklearn.linear_model import LogisticRegression

    def collect(samples):
        sets = []
        for sample in samples:
            item = source_payload(sample, chinese, 3, 3)
            labels = retriever.lexical.proxy_relevance(item["target_zh"])
            if labels:
                sets.append((candidates_for(retriever, item, 30), labels))
        return sets
    train, heldout = collect(development), collect(validation)
    data = [(row, int(sid in labels)) for candidates, labels in train for sid, row in candidates.items()]
    counts = Counter(label for _, label in data)
    path = root / "reports" / "retrieval_ranker_report.json"
    if min(counts.get(0, 0), counts.get(1, 0)) < 15 or min(len(train), len(heldout)) < 10:
        report = {"status": "unavailable", "reason": "Insufficient proxy-labeled queries or relevance classes",
                  "train_queries": len(train), "validation_queries": len(heldout), "points_by_label": dict(counts),
                  "index_version": identity}
        write_json(path, report)
        return report
    trainer = LogisticRegression(class_weight="balanced", max_iter=500, random_state=0)
    trainer.fit([row for row, _ in data], [label for _, label in data])
    model = {"weights": trainer.coef_[0].tolist(), "intercept": float(trainer.intercept_[0]),
             "features": FEATURES, "index_version": identity}
    models = {"logistic": model}
    tree = fit_tree(train)
    if tree is not None:
        models["lambdamart"] = {**tree, "features": FEATURES, "index_version": identity}
    fixed, learned = [], {name: [] for name in models}
    for candidates, labels in heldout:
        baseline = sorted(candidates, key=lambda sid: (-math.fsum(candidates[sid]), sid))
        fixed.append(metrics(baseline, labels)["ndcg_at_10"])
        for name, candidate in models.items():
            report = metrics(rank_candidates(candidates, candidate), labels)
            learned[name].append(report["ndcg_at_10"])
    averages = {name: sum(values) / len(heldout) for name, values in learned.items()}
    selected = max(averages, key=lambda name: (averages[name], name == "logistic"))
    model = models[selected]
    delta = averages[selected] - sum(fixed) / len(heldout)
    report = {"status": "proxy_validated" if delta > 0 else "no_proxy_improvement",
              "train_queries": len(train), "validation_queries": len(heldout),
              "positive_training_points": counts[1], "fixed_mean_ndcg_at_10": sum(fixed) / len(fixed),
              "learned_ndcg_at_10": averages, "ndcg_difference": delta,
              "label_method": "Chinese character bigram relevance proxy",
              "index_version": identity,
              "limitation": "Requires downstream translation validation before selection.",
              "selected_algorithm": selected if delta > 0 else None,
              "lambdamart_status": "evaluated" if tree is not None else "unavailable"}
    write_json(path, report)
    if delta > 0:
        version = digest(model)
        write_json(root / "rankers" / version / "ranker.json", model)
        write_json(root / "rankers" / "current.json", {"ranker_version": version, "model": model})
    return report



@lru_cache(maxsize=2)
def booster(model_text):
    from lightgbm import Booster
    return Booster(model_str=model_text)


def rank_candidates(candidates, model):
    ids = sorted(candidates)
    if not ids:
        return []
    if "model_text" in model:
        scores = booster(model["model_text"]).predict([candidates[sid] for sid in ids], num_threads=1)
    else:
        scores = [rank_score(candidates[sid], model) for sid in ids]
    return [sid for sid, _ in sorted(zip(ids, scores), key=lambda item: (-item[1], item[0]))]


def fit_tree(training):
    try:
        from lightgbm import LGBMRanker
    except (ImportError, OSError):
        return None
    groups = [(candidates, labels) for candidates, labels in training if candidates]
    rows = [(values, labels.get(sid, 0)) for candidates, labels in groups
            for sid, values in candidates.items()]
    model = LGBMRanker(objective="lambdarank", n_estimators=35, max_depth=4, num_leaves=12,
                       min_child_samples=8, random_state=0, n_jobs=1, verbosity=-1)
    model.fit([values for values, _ in rows], [label for _, label in rows],
              group=[len(candidates) for candidates, _ in groups])
    return {"model_text": model.booster_.model_to_string()}
