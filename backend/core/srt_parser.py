import re
from collections import Counter

TIME = r"(\d{2,}):(\d{2}):(\d{2})[,.](\d{3})"
SPAN = re.compile(rf"^{TIME}\s*-->\s*{TIME}(?:\s+.*)?$")


def milliseconds(parts):
    hours, minutes, seconds, millis = map(int, parts)
    if minutes >= 60 or seconds >= 60:
        raise ValueError("invalid_timestamp")
    return ((hours * 60 + minutes) * 60 + seconds) * 1000 + millis


def parse_srt(path, series_id, episode_id):
    text = path.read_text(encoding="utf-8-sig").strip()
    cues, issues = [], []
    if not text:
        return cues, [{"reason": "empty_file"}]
    for order, block in enumerate(re.split(r"\n[^\S\n]*\n(?:[^\S\n]*\n)*", text)):
        lines = block.splitlines()
        cue_id = lines[0].strip()
        meta = {"series_id": series_id, "episode_id": episode_id,
                "source_file": path.name, "cue_id": cue_id, "position": order}
        if not cue_id.isascii() or not cue_id.isdecimal():
            issues.append({**meta, "reason": "invalid_cue_id"})
            continue
        cue_id = int(cue_id)
        meta["cue_id"] = cue_id
        span = SPAN.fullmatch(lines[1].strip()) if len(lines) > 1 else None
        try:
            if span is None:
                raise ValueError("invalid_timestamp")
            start = milliseconds(span.groups()[:4])
            end = milliseconds(span.groups()[4:])
            if end <= start:
                raise ValueError("invalid_timestamp")
        except ValueError:
            issues.append({**meta, "reason": "invalid_timestamp"})
            continue
        original_text = "\n".join(lines[2:]).strip()
        cues.append({**meta, "start_time": start, "end_time": end, "duration": end - start,
                     "original_text": original_text})
        if not original_text:
            issues.append({**meta, "reason": "empty_cue"})
    ids = Counter(cue["cue_id"] for cue in cues)
    for cue in cues:
        cue["duplicate_id"] = ids[cue["cue_id"]] > 1
        if cue["duplicate_id"]:
            issues.append({"cue_id": cue["cue_id"], "position": cue["position"],
                           "reason": "duplicate_cue_id"})
    cues.sort(key=lambda cue: (cue["start_time"], cue["position"]))
    return cues, issues
