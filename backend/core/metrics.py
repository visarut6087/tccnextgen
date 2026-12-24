import re
import statistics
import unicodedata

HAN = re.compile(r"[\u3400-\u4dbf\u4e00-\u9fff\uf900-\ufaff\U00020000-\U0002ee5f\U0002f800-\U0002fa1f\U00030000-\U00033479]")
BLEU_TOKENIZER = "NFC Unicode code points excluding whitespace (SacreBLEU tokenize=none)"


def mean(values):
    valid = [v for v in values if v is not None]
    return statistics.fmean(valid) if valid else None


def normalize(text):
    return " ".join(unicodedata.normalize("NFC", text).split())


def edit_distance(left, right):
    if len(left) < len(right):
        left, right = right, left
    previous = list(range(len(right) + 1))
    for i, a in enumerate(left, 1):
        current = [i]
        for j, b in enumerate(right, 1):
            current.append(min(previous[j] + 1, current[-1] + 1, previous[j - 1] + (a != b)))
        previous = current
    return previous[-1]


def per_sample(prediction, reference, duration_ms):
    hyp, ref = normalize(prediction), normalize(reference)
    count = sum(not char.isspace() for char in hyp)
    han = len(HAN.findall(hyp))
    distance = edit_distance(hyp, ref)
    return {"character_edit_distance": distance, "normalized_edit_distance": distance / max(1, len(ref)),
            "chinese_character_count": han, "chinese_leakage": bool(han), "subtitle_length": count,
            "characters_per_second": count / (duration_ms / 1000) if duration_ms > 0 else None,
            "empty_translation": not hyp}


def corpus_scores(hypotheses, references):
    if not hypotheses:
        return {"chrf_score": None, "bleu_score": None, "corpus_metrics_status": "unavailable: no common samples"}
    try:
        from sacrebleu.metrics import BLEU, CHRF
    except ImportError:
        return {"chrf_score": None, "bleu_score": None, "corpus_metrics_status": "unavailable: sacrebleu missing"}
    hyps = [normalize(s) for s in hypotheses]
    refs = [normalize(s) for s in references]

    def chars(text):
        return " ".join(c for c in text if not c.isspace())

    chrf = CHRF(word_order=2)
    bleu = BLEU(tokenize="none", effective_order=True)
    return {"chrf_score": chrf.corpus_score(hyps, [refs]).score,
            "bleu_score": bleu.corpus_score(list(map(chars, hyps)), [list(map(chars, refs))]).score,
            "corpus_metrics_status": "available", "chrf_signature": str(chrf.get_signature()),
            "bleu_signature": str(bleu.get_signature()), "bleu_tokenizer": BLEU_TOKENIZER}
