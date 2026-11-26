from .context_builder import subtitle_payload

FIELDS = ("speaker", "listener", "speaker_intent", "previous_emotion", "current_emotion",
          "next_emotion", "emotion_intensity", "emotional_transition", "relationship",
          "register", "sarcasm", "ambiguity")


def confidence(value):
    return type(value) in (int, float) and 0 <= value <= 1


def emotion_analysis(client, prompt, sample_id, context, generation, usage):
    payload = subtitle_payload(sample_id, context, evidence=True)
    before, target, after = context
    allowed = {c["cue_id"] for c in [*before, target, *after]}

    def validate(row):
        ids = row["supporting_cue_ids"]
        if (any(row[k] is not None and not isinstance(row[k], str) for k in FIELDS)
                or not isinstance(ids, list) or not all(type(i) is int and i in allowed for i in ids)
                or not confidence(row["confidence"])):
            raise ValueError
        return {**{k: row[k] for k in FIELDS}, "supporting_cue_ids": ids,
                "confidence": row["confidence"], "kind": "text_inferred",
                "evidence": [c for c in [*payload["previous_zh"], payload["target_zh"],
                                        *payload["next_zh"]] if c["cue_id"] in ids]}

    return client.chat(prompt, payload, generation, validate, usage)
