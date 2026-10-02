"""Summarize accepted audio and metadata coverage."""
from collections import Counter


def statistics(rows: list[dict]) -> dict:
    durations = [row["duration"] for row in rows]
    return {
        "utterances": len(rows),
        "hours": sum(durations) / 3600,
        "min_seconds": min(durations, default=None),
        "max_seconds": max(durations, default=None),
        "speakers": len({row["speaker"] for row in rows if row.get("speaker")}),
        "missing_speaker": sum(not row.get("speaker") for row in rows),
        "accent_counts": dict(Counter(row.get("accent") or "unknown" for row in rows)),
    }
