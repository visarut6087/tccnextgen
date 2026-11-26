from collections import defaultdict


def overlap(a, b):
    return max(0, min(a["end_time"], b["end_time"]) - max(a["start_time"], b["start_time"]))


def align(chinese, thai, threshold):
    """Sweep overlapping intervals and group mutually linked cues without repartitioning Gold."""
    cues = [chinese, thai]
    active = [{}, {}]
    graph = defaultdict(set)
    weak = defaultdict(set)
    events = sorted((cue["start_time"], side, i)
                    for side, timeline in enumerate(cues) for i, cue in enumerate(timeline))
    for start, side, i in events:
        other = 1 - side
        active[other] = {j: cue for j, cue in active[other].items() if cue["end_time"] > start}
        cue = cues[side][i]
        active[side][i] = cue
        for j, candidate in active[other].items():
            shared = overlap(cue, candidate)
            left, right = (side, i), (other, j)
            if shared >= 0.5 * min(cue["duration"], candidate["duration"]):
                graph[left].add(right)
                graph[right].add(left)
            elif shared >= 120 and shared >= 0.2 * min(cue["duration"], candidate["duration"]):
                weak[left].add(right)
                weak[right].add(left)
    seen = set()
    for _, side, index in events:
        root = (side, index)
        if root in seen:
            continue
        group, stack = set(), [root]
        while stack:
            node = stack.pop()
            if node in group:
                continue
            group.add(node)
            stack.extend(graph[node] - group)
        seen.update(group)
        positions = [[i for s, i in sorted(group) if s == k] for k in range(2)]
        a, b = ([cues[k][i] for i in positions[k]] for k in range(2))
        reason, confidence = None, None
        if not a or not b:
            reason = "unmatched_temporal"
        elif any(not c["original_text"] or c["duplicate_id"] for c in a + b):
            reason = "empty_or_duplicate_cue"
        elif not all(max(indices) - min(indices) + 1 == len(indices) for indices in positions):
            reason = "discontinuous_group"
        else:
            spans = [{"start_time": items[0]["start_time"], "end_time": max(c["end_time"] for c in items)}
                     for items in (a, b)]
            confidence = overlap(*spans) / max(span["end_time"] - span["start_time"] for span in spans)
            if confidence < threshold or any(weak[node] - group for node in group):
                reason = "ambiguous_overlap"
        yield {"zh_indices": positions[0], "th_indices": positions[1],
               "zh_cue_ids": [cue["cue_id"] for cue in a], "th_cue_ids": [cue["cue_id"] for cue in b],
               "zh_text": "\n".join(cue["original_text"] for cue in a),
               "th_text": "\n".join(cue["original_text"] for cue in b),
               "shape": f"{len(a)}:{len(b)}", "overlap_ratio": confidence, "review_reason": reason}
