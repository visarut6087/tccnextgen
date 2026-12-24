import random
from collections import Counter, defaultdict
from pathlib import Path

from .alignment import align
from .srt_parser import parse_srt
from .storage import digest, file_hash, read_json, read_rows, write_json, write_rows

SPLITS = ("knowledge", "development", "validation", "test")


def input_pairs(manifest, chinese_dir, gold_dir):
    if manifest:
        rows = read_json(manifest)
        if not isinstance(rows, list):
            raise ValueError("Pair manifest must contain a JSON array.")
        return [(r["series_id"], r["episode_id"], manifest.parent / Path(r["chinese"]),
                 manifest.parent / Path(r["thai_gold"])) for r in rows]
    def index(directory):
        if not directory.is_dir():
            raise ValueError(f"Input directory does not exist: {directory}")
        files = {}
        for path in directory.iterdir():
            if path.is_file() and path.suffix.lower() == ".srt":
                stem = path.stem.casefold()
                if stem in files:
                    raise ValueError(f"Ambiguous SRT stem in {directory}: {stem}")
                files[stem] = path
        return files
    zh, th = index(chinese_dir), index(gold_dir)
    if zh.keys() != th.keys():
        raise ValueError(f"Unpaired stems. Chinese only: {sorted(zh.keys() - th.keys())}; "
                         f"Gold only: {sorted(th.keys() - zh.keys())}. Supply --manifest.")
    return [("default", name, zh[name], th[name]) for name in sorted(zh)]


def prepare(dataset, reports, pairs, threshold):
    if not pairs:
        raise ValueError("No Chinese–Thai SRT pairs supplied.")
    aligned, review, timelines, files = [], [], [], []
    episode_keys, chinese_hashes, thai_hashes = set(), set(), set()
    for series, episode, zh_file, th_file in sorted(pairs):
        key = (series, episode)
        if not all(isinstance(part, str) and part.strip() for part in key) or key in episode_keys:
            raise ValueError("Pair manifest needs distinct, nonempty series/episode identifiers.")
        episode_keys.add(key)
        zh_hash, th_hash = file_hash(zh_file), file_hash(th_file)
        if zh_hash == th_hash or zh_hash in chinese_hashes or th_hash in thai_hashes:
            raise ValueError(f"Duplicate SRT content detected at {series}/{episode}.")
        chinese_hashes.add(zh_hash)
        thai_hashes.add(th_hash)
        zh, zh_issues = parse_srt(zh_file, *key)
        th, th_issues = parse_srt(th_file, *key)
        meta = dict(series_id=series, episode_id=episode)
        files.append({**meta, "zh_file": zh_file.name, "gold_file": th_file.name,
                      "zh_sha256": zh_hash, "gold_sha256": th_hash, "zh_cues": len(zh), "gold_cues": len(th)})
        timelines.append({**meta, "chinese": zh, "thai_gold": th})
        for side, issues in (("chinese", zh_issues), ("thai_gold", th_issues)):
            review.extend({**meta, "side": side, **issue} for issue in issues)
        for group in align(zh, th, threshold):
            row = {**meta, **group}
            if group["review_reason"]:
                review.append(row)
                continue
            row["eligible"] = group["shape"] == "1:1"
            if row["eligible"]:
                source = zh[row["zh_indices"][0]]
                row["sample_id"] = "sample_" + digest([series, episode, source["position"],
                                                       source["cue_id"], source["start_time"]])[:20]
            aligned.append(row)
    root = dataset / "aligned"
    write_rows(root / "aligned_dataset.jsonl", aligned)
    write_rows(root / "alignment_review.jsonl", review)
    write_rows(root / "episode_chinese.jsonl", (
        {key: item[key] for key in ("series_id", "episode_id", "chinese")} for item in timelines))
    write_rows(root / "episode_gold.jsonl", (
        {key: item[key] for key in ("series_id", "episode_id", "thai_gold")} for item in timelines))
    stats = {"episode_count": len(files), "files": files, "alignment_overlap_threshold": threshold,
             "accepted_shapes": dict(Counter(r["shape"] for r in aligned)),
             "review_counts": dict(Counter(r.get("reason") or r["review_reason"] for r in review)),
             "eligible_1_to_1": sum(r["eligible"] for r in aligned),
             "dataset_hash": digest({"timelines": timelines, "aligned": aligned, "review": review})}
    write_json(root / "dataset_statistics.json", stats)
    write_json(reports / "dataset_statistics.json", stats)
    return stats


def scene_units(timelines):
    units = []
    for key, cues in sorted(timelines.items()):
        n = len(cues)
        # Prefer natural time gaps near each quarter and keep actual boundaries disjoint.
        cuts = [0]
        for quarter in range(1, 4):
            ideal = n * quarter // 4
            width = max(1, n // 16)
            candidates = range(max(cuts[-1] + 1, ideal - width), min(n - 1, ideal + width) + 1)
            if candidates:
                cut = max(candidates, key=lambda i: (
                    cues[i]["start_time"] - cues[i - 1]["end_time"], -abs(i - ideal)))
                cuts.append(cut)
        cuts.append(n)
        units.extend({"ranges": [(key, start, stop)]}
                     for start, stop in zip(cuts, cuts[1:]) if start < stop)
    return units


def assign_splits(timelines, seed):
    keys = sorted(key for key, cues in timelines.items() if cues)
    series = defaultdict(list)
    for key in keys:
        series[key[0]].append(key)
    if len(series) >= 4:
        level = "series"
        units = [{"ranges": [(key, 0, len(timelines[key])) for key in group]}
                 for group in series.values()]
    elif len(keys) >= 4:
        level = "episode"
        units = [{"ranges": [(key, 0, len(timelines[key]))]} for key in keys]
    else:
        level = "scene"
        units = scene_units(timelines)
    random.Random(seed).shuffle(units)
    labels = ("validation", "test", "development", "knowledge")
    ranges = {}
    for i, unit in enumerate(units):
        label = labels[i % len(labels)]
        for key, lo, hi in unit["ranges"]:
            ranges.setdefault(key, []).append((lo, hi, label))
    return level, ranges


def split(dataset, reports, seed, size):
    root = dataset / "aligned"
    stats = read_json(root / "dataset_statistics.json")
    timelines = episode_index(root / "episode_chinese.jsonl", "chinese")
    level, ranges = assign_splits(timelines, seed)
    entries = {label: [] for label in SPLITS}
    refs = {}
    for row in read_rows(root / "aligned_dataset.jsonl"):
        if not row["eligible"]:
            continue
        key = episode_key(row)
        index = row["zh_indices"][0]
        lo, hi, label = next(scope for scope in ranges[key] if scope[0] <= index < scope[1])
        entries[label].append({"sample_id": row["sample_id"], "series_id": key[0], "episode_id": key[1],
                               "zh_index": index, "scope": [lo, hi]})
        refs[row["sample_id"]] = row["th_indices"][0]
    ordered = sorted(entries["validation"], key=lambda row: row["sample_id"])
    pilot = random.Random(seed).sample(ordered, min(size, len(ordered)))
    manifest = {"seed": seed, "requested": size, "actual": len(pilot),
                "validation_eligible": len(ordered), "split": "validation",
                "sample_ids": [r["sample_id"] for r in pilot], "pilot_hash": digest(pilot),
                "dataset_hash": stats["dataset_hash"],
                "chinese_hash": file_hash(root / "episode_chinese.jsonl"),
                "gold_hash": file_hash(root / "episode_gold.jsonl"),
                "gold_index_hash": digest(refs), "grouping": level}
    dest = dataset / "splits"
    prior = dest / "pilot_manifest.json"
    if prior.exists() and read_json(prior) != manifest:
        raise ValueError("A different pilot already exists. Use a new --dataset-dir to preserve it.")
    for name, rows in entries.items():
        write_rows(dest / f"{name}.jsonl", rows)
    write_rows(dest / "pilot_200.jsonl", pilot)
    write_json(dest / "gold_index.json", refs)
    write_json(dest / "split_manifest.json", {
        "grouping": level, "seed": seed, "dataset_hash": stats["dataset_hash"],
        "limitation": ("Scene boundaries inferred from time gaps in episodes. Adjacent scenes may share "
                       "characters and plot; context is restricted to the selected scene.") if level == "scene" else None,
        "counts": {label: len(rows) for label, rows in entries.items()},
        "ranges": [{"series_id": key[0], "episode_id": key[1], "start": lo, "stop": hi, "split": label}
                   for key, scopes in sorted(ranges.items()) for lo, hi, label in sorted(scopes)]})
    write_json(prior, manifest)
    write_json(reports / "pilot_manifest.json", manifest)
    return manifest


def episode_key(row):
    return row["series_id"], row["episode_id"]


def episode_index(path, field):
    return {episode_key(row): row[field] for row in read_rows(path)}


def open_pilot(dataset):
    dest = dataset / "splits"
    manifest = read_json(dest / "pilot_manifest.json")
    pilot = read_rows(dest / "pilot_200.jsonl")
    chinese = dataset / "aligned" / "episode_chinese.jsonl"
    if (digest(pilot) != manifest["pilot_hash"] or file_hash(chinese) != manifest["chinese_hash"]
            or [r["sample_id"] for r in pilot] != manifest["sample_ids"]):
        raise ValueError("Pilot or source timeline changed since split. Use a new dataset directory.")
    if not pilot:
        raise ValueError("No eligible validation pairs in the fixed pilot.")
    return manifest, pilot, episode_index(chinese, "chinese")
