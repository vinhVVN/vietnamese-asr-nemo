"""Reproducible, group-disjoint assignment."""
import random
from collections import defaultdict

SPLITS = ("train", "validation", "test")


def split_rows(rows: list[dict], fractions: dict[str, float], seed: int) -> dict[str, list[dict]]:
    if set(fractions) != set(SPLITS) or any(not 0 < p < 1 for p in fractions.values()):
        raise ValueError("Supply positive train, validation and test fractions")
    if abs(sum(fractions.values()) - 1) > 1e-9:
        raise ValueError("Split fractions must sum to one")
    groups = defaultdict(list)
    for row in rows:
        speaker = row.get("speaker")
        group = ("speaker", speaker) if speaker else ("utterance", row["id"])
        groups[group].append(row)
    keys = sorted(groups)
    if len(keys) < len(SPLITS):
        raise ValueError("At least three independent groups are required")
    random.Random(seed).shuffle(keys)
    keys.sort(key=lambda key: -len(groups[key]))
    result = {split: [] for split in SPLITS}
    for index, key in enumerate(keys):
        remaining = len(keys) - index
        empty = [split for split in SPLITS if not result[split]]
        candidates = empty if remaining == len(empty) else SPLITS
        split = max(candidates, key=lambda name: fractions[name] * len(rows) - len(result[name]))
        result[split].extend(groups[key])
    assert_disjoint(*result.values())
    return result


def assert_disjoint(*splits: list[dict]) -> None:
    """Reject cross-split speaker, path, utterance ID or available content hash overlap."""
    for field in ("speaker", "audio_filepath", "id", "audio_sha256"):
        seen = set()
        for rows in splits:
            values = {row[field] for row in rows if row.get(field)}
            if seen & values:
                raise ValueError(f"Split leakage through {field}")
            seen.update(values)
