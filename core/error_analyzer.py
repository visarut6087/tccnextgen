from .emotion_analyzer import confidence

ERROR_TYPES = (
    "Semantic Error", "Missing Meaning", "Hallucination", "Literal Translation", "Unnatural Thai",
    "Emotion Error", "Emotion Exaggeration", "Pronoun Error", "Register Error", "Context Error",
    "Character Relationship Error", "Terminology Error", "Subtitle Length Error",
    "Valid Alternative Translation", "Uncertain",
)


def validate_errors(row):
    types = row["error_types"]
    evidence = row["supporting_evidence"]
    if (not isinstance(types, list) or not all(isinstance(t, str) and t in ERROR_TYPES for t in types)
            or not isinstance(evidence, list) or not all(isinstance(x, str) for x in evidence)
            or not isinstance(row["error_explanation"], str)
            or not all(row[k] is None or isinstance(row[k], str)
                       for k in ("suggested_translation", "suggested_general_rule"))
            or not confidence(row["confidence"])):
        raise ValueError
    fields = ("supporting_evidence", "error_explanation", "suggested_translation",
              "suggested_general_rule", "confidence")
    return {**{k: row[k] for k in fields}, "error_types": list(dict.fromkeys(types)),
            "rule_status": "pending_validation" if row["suggested_general_rule"] else None}
