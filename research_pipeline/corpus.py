import random
import re
import tempfile
import unicodedata
from collections import Counter, defaultdict
from pathlib import Path

from core.context_builder import chinese_context
from core.dataset import SPLITS, episode_index, episode_key, prepare, scene_units
from core.srt_parser import parse_srt
from core.storage import digest, file_hash, read_json, read_rows, write_json, write_rows

RATIOS = dict(zip(SPLITS, (0.6, 0.2, 0.1, 0.1)))
NEAR_DUPLICATE_THRESHOLD = 0.85
SCHEMA = 1


def normalized(text):
    return re.sub(r"\s+", " ", unicodedata.normalize("NFKC", text)).strip()


def fingerprint(cues):
    ordered = sorted(cues, key=lambda cue: cue["position"])
    return digest([(cue["start_time"], cue["end_time"], normalized(cue["original_text"]))
                   for cue in ordered])


def adjacent_text(cues):
    text = [normalized(cue["original_text"]) for cue in cues if cue["original_text"]]
    return set(zip(text, text[1:]))


def duplicates(pairs):
    inputs = []
    for series, episode, chinese, gold in sorted(pairs):
        cues, _ = parse_srt(chinese, series, episode)
        gold_cues, _ = parse_srt(gold, series, episode)
        inputs.append({
            "id": [series, episode], "chinese_hash": file_hash(chinese), "gold_hash": file_hash(gold),
            "chinese_canonical": fingerprint(cues), "gold_canonical": fingerprint(gold_cues),
            "shingles": adjacent_text(cues), "quality": min(len(cues), len(gold_cues)),
        })
    if len({tuple(row["id"]) for row in inputs}) != len(inputs):
        raise ValueError("Pair manifest contains duplicate episode identifiers.")
    roots = list(range(len(inputs)))

    def find(i):
        while roots[i] != i:
            i = roots[i]
        return i

    links = []
    for i, current in enumerate(inputs):
        for j, earlier in enumerate(inputs[:i]):
            evidence = [key for key in ("chinese_hash", "gold_hash", "chinese_canonical", "gold_canonical")
                        if current[key] == earlier[key] and current["quality"] and earlier["quality"]]
            left, right = current["shingles"], earlier["shingles"]
            similarity = len(left & right) / len(left | right) if min(len(left), len(right)) >= 5 else None
            if similarity is not None and similarity >= NEAR_DUPLICATE_THRESHOLD:
                evidence.append("adjacent_source_cue_jaccard")
            if evidence:
                roots[find(i)] = find(j)
                links.append({"episodes": [earlier["id"], current["id"]], "evidence": evidence,
                              "source_similarity": similarity})
    groups = defaultdict(list)
    for i, row in enumerate(inputs):
        groups[find(i)].append(row)
    report = []
    retained = set()
    for rows in groups.values():
        representative = min(rows, key=lambda row: (-row["quality"], row["id"]))
        retained.add(tuple(representative["id"]))
        if len(rows) > 1:
            report.append({"retained": representative["id"], "episodes": [row["id"] for row in rows]})
    return [pair for pair in sorted(pairs) if pair[:2] in retained], {
        "groups": report, "links": links, "near_duplicate_threshold": NEAR_DUPLICATE_THRESHOLD,
        "inputs": [{key: value for key, value in row.items() if key != "shingles"} for row in inputs],
    }


def split_ranges(chinese, seed):
    series = defaultdict(list)
    for key, cues in sorted(chinese.items()):
        if cues:
            series[key[0]].append((key, 0, len(cues)))
    episodes = [episode for group in series.values() for episode in group]
    if len(series) >= 4:
        grouping, units = "series", list(series.values())
    elif len(episodes) >= 4:
        grouping, units = "episode", [[episode] for episode in episodes]
    else:
        grouping, units = "scene", [unit["ranges"] for unit in scene_units(chinese)]
    if len(units) < len(SPLITS):
        raise ValueError("Dataset needs at least four nonempty independent split units.")
    random.Random(seed).shuffle(units)
    counts = dict.fromkeys(SPLITS, 1)
    for _ in range(len(units) - len(counts)):
        label = max(SPLITS, key=lambda name: len(units) * RATIOS[name] - counts[name])
        counts[label] += 1
    scopes = defaultdict(list)
    offset = 0
    for label in SPLITS:
        for group in units[offset:offset + counts[label]]:
            for key, start, stop in group:
                scopes[key].append((start, stop, label))
        offset += counts[label]
    return grouping, scopes


def freeze_corpus(root, reports, pairs, threshold, seed, baseline=None):
    if not pairs:
        raise ValueError("No Chinese–Thai SRT pairs supplied.")
    retained, duplicate_report = duplicates(pairs)
    reserved = set((baseline or {}).get("episode_fingerprints", []))
    reserved_ids = {tuple(row["id"]) for row in duplicate_report["inputs"]
                    if row["chinese_canonical"] in reserved}
    for group in duplicate_report["groups"]:
        if any(tuple(episode) in reserved_ids for episode in group["episodes"]):
            reserved_ids.update(map(tuple, group["episodes"]))
    retained = [pair for pair in retained if pair[:2] not in reserved_ids]
    if not retained:
        raise ValueError("All supplied episodes are reserved for the baseline pilot.")
    duplicate_report["reserved_for_baseline"] = sorted(reserved_ids)
    identity = digest({"inputs": duplicate_report["inputs"], "seed": seed, "overlap": threshold,
                       "schema": SCHEMA, "baseline": baseline or {}})
    manifest_path = root / "split_manifest.json"
    if manifest_path.exists():
        manifest = read_json(manifest_path)
        if manifest["identity"] != identity:
            raise ValueError("Research split is frozen for different inputs. Use a new artifacts directory.")
        verify_corpus(root, manifest)
    else:
        root.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=root.parent) as folder:
            staging = Path(folder) / "dataset"
            stats = prepare(staging, staging, retained, threshold)
            write_json(staging / "duplicate_groups.json", duplicate_report)
            manifest = manifest_for(staging, stats, identity, seed, baseline)
            write_json(staging / "split_manifest.json", manifest)
            staging.rename(root)
    reports.mkdir(parents=True, exist_ok=True)
    for file in ("split_manifest.json", "duplicate_groups.json", "dataset_statistics.json"):
        write_json(reports / file, read_json(root / file))
    write_rows(reports / "alignment_review.jsonl", read_rows(root / "aligned" / "alignment_review.jsonl"))
    return manifest


def manifest_for(root, stats, identity, seed, baseline):
    aligned = root / "aligned"
    chinese = episode_index(aligned / "episode_chinese.jsonl", "chinese")
    grouping, scopes = split_ranges(chinese, seed)
    sets = {label: [] for label in SPLITS}
    refs = {}
    for row in read_rows(aligned / "aligned_dataset.jsonl"):
        if not row["eligible"]:
            continue
        key = episode_key(row)
        index = row["zh_indices"][0]
        lo, hi, label = next(scope for scope in scopes[key] if scope[0] <= index < scope[1])
        sample = {"sample_id": row["sample_id"], "series_id": key[0], "episode_id": key[1],
                  "zh_index": index, "scope": [lo, hi], "split": label}
        sets[label].append(sample)
        refs[sample["sample_id"]] = {"th_index": row["th_indices"][0], "confidence": row["overlap_ratio"]}
    if any(not sets[label] for label in SPLITS):
        raise ValueError("At least one split has no eligible 1:1 cues. Review alignment or add episodes.")
    for label, rows in sets.items():
        random.Random(seed).shuffle(rows)
        write_rows(root / "splits" / f"{label}.jsonl", rows)
    write_json(root / "splits" / "gold_index.json", refs)
    files = [f"splits/{label}.jsonl" for label in SPLITS]
    files += ["splits/gold_index.json", "aligned/episode_chinese.jsonl", "aligned/episode_gold.jsonl",
              "aligned/aligned_dataset.jsonl", "aligned/alignment_review.jsonl", "dataset_statistics.json",
              "duplicate_groups.json"]
    duplicate_source_cues = sum(count - 1 for count in Counter(
        normalized(cue["original_text"]) for episode in chinese.values() for cue in episode
        if cue["original_text"]).values())
    return {"identity": identity, "dataset_hash": stats["dataset_hash"], "grouping": grouping,
            "seed": seed, "split_target_ratios": RATIOS,
            "allocation": "Whole split units with at least one unit per split",
            "counts": {label: len(rows) for label, rows in sets.items()},
            "scope_count": sum(len(items) for items in scopes.values()),
            "duplicate_source_cues": duplicate_source_cues,
            "baseline_pilot_hash": (baseline or {}).get("pilot_hash"),
            "limitation": None if grouping == "series" else
            "Episode or scene separation does not establish cross-series generalization.",
            "files": {name: file_hash(root / name) for name in files}}


def verify_corpus(root, manifest):
    for name, expected in manifest["files"].items():
        if file_hash(root / name) != expected:
            raise ValueError("Frozen research corpus failed an integrity check.")


def load_corpus(root):
    manifest = read_json(root / "split_manifest.json")
    verify_corpus(root, manifest)
    return manifest


def source_payload(sample, chinese, previous, following):
    before, target, after = chinese_context(sample, chinese, previous, following)
    return {"sample_id": sample["sample_id"],
            "previous_zh": [cue["original_text"] for cue in before],
            "target_zh": target["original_text"],
            "next_zh": [cue["original_text"] for cue in after]}
