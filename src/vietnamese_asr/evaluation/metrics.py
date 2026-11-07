"""Levenshtein alignments and micro-averaged ASR metrics."""
from collections import Counter
from typing import Sequence

import numpy as np


def align(reference: Sequence[str], hypothesis: Sequence[str]) -> list[tuple[str, str, str]]:
    """Return operation, reference token, hypothesis token with stable tie-breaking."""
    n, m = len(reference), len(hypothesis)
    cost = [list(range(m + 1))]
    for i, ref in enumerate(reference, 1):
        row = [i]
        prev = cost[-1]
        for j, hyp in enumerate(hypothesis, 1):
            row.append(min(prev[j - 1] + (ref != hyp), prev[j] + 1, row[j - 1] + 1))
        cost.append(row)
    edits = []
    while n or m:
        if n and m:
            ref, hyp = reference[n - 1], hypothesis[m - 1]
            if cost[n][m] == cost[n - 1][m - 1] + (ref != hyp):
                edits.append(("match" if ref == hyp else "substitution", ref, hyp))
                n, m = n - 1, m - 1
                continue
        if n and cost[n][m] == cost[n - 1][m] + 1:
            edits.append(("deletion", reference[n - 1], ""))
            n -= 1
        else:
            edits.append(("insertion", "", hypothesis[m - 1]))
            m -= 1
    return edits[::-1]


def counts(edits: list[tuple[str, str, str]]) -> dict:
    tally = Counter(op for op, _, _ in edits)
    result = {name: tally[name] for name in ("substitution", "deletion", "insertion")}
    result["errors"] = sum(result.values())
    result["reference"] = len(edits) - tally["insertion"]
    return result


def aggregate(rows: list[dict]) -> dict:
    keys = ("substitution", "deletion", "insertion", "errors", "reference")
    totals = {key: sum(row[key] for row in rows) for key in keys}
    return dict(totals, rate=totals["errors"] / totals["reference"] if totals["reference"] else None)


def bootstrap(rows: list[dict], repetitions: int, seed: int, field: str) -> list[float] | None:
    """Resample known speakers, using one cluster per utterance for missing speakers."""
    clusters: dict[tuple, list[int]] = {}
    for row in rows:
        key = ("speaker", row["speaker"]) if row.get("speaker") else ("id", row["id"])
        sums = clusters.setdefault(key, [0, 0])
        sums[0] += row[field]["errors"]
        sums[1] += row[field]["reference"]
    if len(clusters) < 2 or not repetitions:
        return None
    values = np.array(list(clusters.values()))
    rng = np.random.default_rng(seed)
    rates = []
    for _ in range(repetitions):
        errors, ref = values[rng.integers(len(values), size=len(values))].sum(axis=0)
        if ref:
            rates.append(errors / ref)
    return np.quantile(rates, [0.025, 0.975]).tolist() if rates else None
