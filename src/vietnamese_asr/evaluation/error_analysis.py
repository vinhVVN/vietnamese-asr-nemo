"""Vietnamese linguistic diagnostics and reporting strata."""
import re
import unicodedata as ud
from collections import Counter, defaultdict

from ..data.preprocessing import Normalizer
from .metrics import aggregate, align, counts

TONE_MARKS = frozenset("\u0300\u0301\u0303\u0309\u0323")


def strip_marks(text: str, tone_only: bool) -> str:
    text = ud.normalize("NFD", text)
    if tone_only:
        return "".join(char for char in text if char not in TONE_MARKS)
    return "".join(char for char in text if not ud.combining(char)).replace("đ", "d").replace("Đ", "D")


def diagnostics(reference: str, hypothesis: str, entities: list[str], normalize: Normalizer) -> dict:
    ref, hyp = reference.split(), hypothesis.split()
    word_edits = align(ref, hyp)
    character_edits = align("".join(ref), "".join(hyp))
    substitutions = [(a, b) for op, a, b in word_edits if op == "substitution"]
    tones = sum(strip_marks(a, True) == strip_marks(b, True) for a, b in substitutions)
    diacritics = sum(strip_marks(a, False) == strip_marks(b, False) for a, b in substitutions)
    expected_entities = [normalize(entity) for entity in entities if normalize(entity)]
    padded = f" {hypothesis} "
    numeric_edits = counts(align(re.findall(r"\d+", reference), re.findall(r"\d+", hypothesis)))
    wer = counts(word_edits)
    ref_ngrams = Counter(zip(ref, ref[1:], ref[2:]))
    hyp_ngrams = Counter(zip(hyp, hyp[1:], hyp[2:]))
    repetitions = sum(max(0, count - max(1, ref_ngrams[gram])) for gram, count in hyp_ngrams.items())
    return {
        "wer": wer, "cer": counts(character_edits),
        "tone_only_substitutions": tones, "diacritic_or_stroke_substitutions": diacritics,
        "entity_annotations": len(expected_entities),
        "entity_misses": sum(f" {entity} " not in padded for entity in expected_entities),
        "numeric_edits": numeric_edits, "excess_repeated_trigrams": repetitions,
        "insertion_heavy": wer["insertion"] >= max(3, len(ref) / 2),
    }


def summarize(rows: list[dict]) -> dict:
    strata = defaultdict(list)
    for row in rows:
        strata["all"].append(row)
        strata["duration:<5s" if row["duration"] < 5 else "duration:>=5s"].append(row)
        if row.get("accent"):
            strata[f"accent:{row['accent']}"].append(row)
    return {
        name: {
            "utterances": len(group),
            "wer": aggregate([row["wer"] for row in group]),
            "cer": aggregate([row["cer"] for row in group]),
            "numeric": aggregate([row["numeric_edits"] for row in group]),
            **{key: sum(row[key] for row in group) for key in (
                "entity_annotations", "entity_misses", "tone_only_substitutions",
                "diacritic_or_stroke_substitutions", "excess_repeated_trigrams", "insertion_heavy"
            )},
        }
        for name, group in strata.items()
    }
