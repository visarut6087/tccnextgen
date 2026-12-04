import re
from collections import Counter, defaultdict

from core.context_builder import evaluation_context
from core.dataset import episode_index, episode_key, open_pilot
from core.storage import digest, read_json, read_rows, write_json, write_rows

from .corpus import load_corpus, normalized, source_payload

MEMORIES = ("sentence_memory", "context_memory", "phrase_memory", "pattern_memory",
            "emotion_memory", "style_memory", "error_memory")
CLUES = {
    "anger": ("滚", "混蛋", "闭嘴"),
    "gratitude": ("谢谢", "多谢"),
    "apology": ("对不起", "抱歉"),
    "pleading": ("求你", "拜托"),
}


def text_emotion(text):
    evidence = [{"label": label, "cue": word} for label, words in CLUES.items()
                for word in words if word in text]
    labels = {item["label"] for item in evidence}
    return {"provenance": "text_inferred", "label": next(iter(labels)) if len(labels) == 1 else None,
            "evidence": evidence, "confidence": None, "intensity": None, "reaction": None,
            "intent": None}


def tokens(text):
    words = re.findall(r"[\u3400-\u9fff]+|[A-Za-z0-9]+", normalized(text).casefold())
    output = []
    for word in words:
        if "\u3400" <= word[0] <= "\u9fff":
            output.extend(word)
            output.extend(word[i:i + 2] for i in range(len(word) - 1))
        else:
            output.append(word)
    return output


def context_text(payload):
    return "\n".join([*payload["previous_zh"], payload["target_zh"], *payload["next_zh"]])


def features(payload):
    context = context_text(payload)
    emotion = text_emotion(payload["target_zh"])
    return {
        "sentence": payload["target_zh"],
        "context": context,
        "emotion": context + "\n" + " ".join(item["cue"] for item in emotion["evidence"]),
    }


def build(root, baseline):
    corpus = root / "dataset"
    manifest = load_corpus(corpus)
    aligned, splits = corpus / "aligned", corpus / "splits"
    knowledge = read_rows(splits / "knowledge.jsonl")
    chinese = episode_index(aligned / "episode_chinese.jsonl", "chinese")
    # Gold is read from the frozen timeline only for knowledge examples.
    gold = episode_index(aligned / "episode_gold.jsonl", "thai_gold")
    refs = read_json(splits / "gold_index.json")
    for episode in {episode_key(row) for row in knowledge}:
        if episode not in gold:
            raise ValueError("Missing knowledge Gold timeline.")
    forbidden = set()
    for label in ("development", "validation", "test"):
        for row in read_rows(splits / f"{label}.jsonl"):
            lo, hi = row["scope"]
            forbidden.add((episode_key(row), lo, hi))
    held_out = {normalized(cue["original_text"]) for key, lo, hi in forbidden
                for cue in chinese[key][lo:hi]}
    baseline_hash = None
    try:
        pilot_manifest, pilot, pilot_chinese = open_pilot(baseline)
    except FileNotFoundError:
        if manifest.get("baseline_pilot_hash"):
            raise ValueError("The baseline pilot is required to verify knowledge exclusion.") from None
    else:
        baseline_hash = pilot_manifest["pilot_hash"]
        if baseline_hash != manifest.get("baseline_pilot_hash"):
            raise ValueError("Baseline pilot changed. Audit the corpus in a separate artifact directory.")
        for key in {episode_key(sample) for sample in pilot}:
            held_out.update(normalized(cue["original_text"]) for cue in pilot_chinese[key])

    records, seen = [], set()
    excluded = Counter()
    for sample in knowledge:
        sid = sample["sample_id"]
        reference = refs[sid]
        key = episode_key(sample)
        if not any(episode == key for episode, _, _ in forbidden):
            scoped_gold = gold[key]
        else:
            # For scene-level splits, Gold context is allowed only through 1:1 knowledge links.
            scoped_gold = None
        source = chinese[key][sample["zh_index"]]
        text = normalized(source["original_text"])
        translation = gold[key][reference["th_index"]]["original_text"]
        if text in held_out:
            excluded["held_out_source"] += 1
            continue
        pair_key = (text, normalized(translation))
        if pair_key in seen:
            excluded["duplicate_pair"] += 1
            continue
        seen.add(pair_key)
        if scoped_gold is not None:
            context = evaluation_context(sample, chinese, {key: scoped_gold},
                                         {sid: reference["th_index"]}, 3, None)
        else:
            payload = source_payload(sample, chinese, 3, 3)
            context = {"chinese_context_before": payload["previous_zh"],
                       "chinese_context_after": payload["next_zh"],
                       "thai_gold_context_before": [], "thai_gold_context_after": []}
        zh_before = context["chinese_context_before"]
        zh_after = context["chinese_context_after"]
        th_before = context["thai_gold_context_before"]
        th_after = context["thai_gold_context_after"]
        for side, neighbors in (("before", zh_before), ("after", zh_after)):
            if any(normalized(cue) in held_out for cue in neighbors):
                context[f"chinese_context_{side}"] = [cue for cue in neighbors if normalized(cue) not in held_out]
                if side == "before":
                    th_before = []
                else:
                    th_after = []
        previous = context["chinese_context_before"]
        following = context["chinese_context_after"]
        current = text_emotion(source["original_text"])
        before = text_emotion(previous[-1]) if previous else None
        after = text_emotion(following[0]) if following else None
        records.append({
            "record_id": sid, "source_ref": {"source_file": source["source_file"],
                                          "cue_id": source["cue_id"], "start_ms": source["start_time"],
                                          "end_ms": source["end_time"]},
            "series_id": key[0], "episode_id": key[1], "scope": sample["scope"],
            "split": "knowledge", "alignment_confidence": reference["confidence"],
            "quality_status": "eligible_temporal_alignment",
            "source": source["original_text"], "target": translation,
            "previous_zh": previous, "next_zh": following, "previous_th": th_before, "next_th": th_after,
            "emotion": {"previous": before, "current": current, "next": after,
                        "transition": [item["label"] if item else None for item in (before, current, after)]},
            "style": {"genre": None, "register": None, "translation_style": None},
            "character": {"speaker": None, "listener": None, "relationships": None, "pronouns": None},
        })
    if not records:
        raise ValueError("No knowledge records remain after held-out and duplicate exclusions.")
    occurrences = defaultdict(list)
    for row in records:
        for term in sorted(set(tokens(row["source"]))):
            if len(term) > 1:
                occurrences[term].append(row["record_id"])
    phrases = [{"phrase": term, "support": len(ids), "example_ids": ids[:4],
                "status": "source_pattern_candidate"}
               for term, ids in sorted(occurrences.items()) if len(ids) >= 3]
    identity = digest({"dataset": manifest["identity"], "baseline": baseline_hash,
                       "records": records, "phrases": phrases})
    dest = root / "knowledge" / identity
    write_rows(dest / "memory.jsonl", records)
    write_rows(dest / "phrase_memory.jsonl", phrases)
    found_emotions = sum(bool(row["emotion"]["current"]["evidence"]) for row in records)
    summary = {"memory_version": identity, "dataset_identity": manifest["identity"], "excluded": dict(excluded),
               "counts": dict(zip(MEMORIES, (len(records), len(records), len(phrases), len(phrases),
                                            found_emotions, 0, 0)))}
    write_json(dest / "status.json", summary)
    write_json(root / "knowledge" / "current.json", summary)
    return summary


def load(root, version=None):
    base = root / "knowledge"
    status = read_json(base / "current.json" if version is None else base / version / "status.json")
    manifest = load_corpus(root / "dataset")
    if status["dataset_identity"] != manifest["identity"]:
        raise ValueError("Knowledge memory belongs to a different frozen corpus.")
    dest = base / status["memory_version"]
    rows = read_rows(dest / "memory.jsonl")
    phrases = read_rows(dest / "phrase_memory.jsonl")
    if any(row.get("split") != "knowledge" for row in rows):
        raise ValueError("Knowledge memory contains a record from a held-out split.")
    if digest({"dataset": manifest["identity"], "baseline": manifest.get("baseline_pilot_hash"),
               "records": rows, "phrases": phrases}) != status["memory_version"]:
        raise ValueError("Knowledge memory failed its frozen content hash check.")
    return status, rows, phrases
