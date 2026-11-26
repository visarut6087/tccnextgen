from .dataset import episode_key


def chinese_context(sample, episodes, previous, following):
    cues = episodes[episode_key(sample)]
    i = sample["zh_index"]
    low, high = sample["scope"]
    return (cues[max(low, i - previous):i], cues[i], cues[i + 1:min(high, i + 1 + following)])


def subtitle_payload(sample_id, context, evidence=False):
    before, target, after = context

    def part(cue):
        if evidence:
            return {"cue_id": cue["cue_id"], "text": cue["original_text"]}
        return cue["original_text"]

    return {"sample_id": sample_id, "previous_zh": [part(cue) for cue in before],
            "target_zh": part(target), "next_zh": [part(cue) for cue in after]}


def evaluation_context(sample, chinese, thai, gold_index, count, prediction):
    zh_before, zh_target, zh_after = chinese_context(sample, chinese, count, count)
    zh_episode = chinese[episode_key(sample)]
    th_episode = thai[episode_key(sample)]
    gi = gold_index[sample["sample_id"]]
    low, high = sample["scope"]
    th_low = zh_episode[low]["start_time"] if low > 0 else -1
    th_high = zh_episode[high]["start_time"] if high < len(zh_episode) else float("inf")
    th_before = [c for c in th_episode[max(0, gi - count):gi]
                 if c["start_time"] >= th_low]
    th_after = [c for c in th_episode[gi + 1:gi + 1 + count]
                if c["end_time"] <= th_high]
    return {"chinese_context_before": [c["original_text"] for c in zh_before],
            "chinese_target": zh_target["original_text"],
            "chinese_context_after": [c["original_text"] for c in zh_after],
            "thai_gold_context_before": [c["original_text"] for c in th_before],
            "thai_gold_target": th_episode[gi]["original_text"],
            "thai_gold_context_after": [c["original_text"] for c in th_after],
            "ai_translation": prediction}
