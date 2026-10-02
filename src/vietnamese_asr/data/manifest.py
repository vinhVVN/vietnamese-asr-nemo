"""Manifest I/O with validation of ASR records."""
import json
import math
from pathlib import Path
from typing import Iterable


def write_manifest(path: Path, rows: Iterable[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as stream:
        for row in rows:
            stream.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")


def read_manifest(path: str | Path) -> list[dict]:
    path = Path(path)
    rows = []
    seen = set()
    for number, line in enumerate(path.read_text(encoding="utf-8-sig").splitlines(), 1):
        try:
            row = json.loads(line)
            duration = float(row["duration"])
            audio = Path(row["audio_filepath"])
            if not math.isfinite(duration) or duration <= 0:
                raise ValueError("duration must be finite and positive")
            if not isinstance(row["text"], str) or not row["text"].strip():
                raise ValueError("text must be a nonempty string")
            row["audio_filepath"] = str((path.parent / audio).resolve())
            row["duration"] = duration
            identifier = row.setdefault("id", row["audio_filepath"])
            if not isinstance(identifier, str) or not identifier or identifier in seen:
                raise ValueError("missing or duplicate utterance ID")
            seen.add(identifier)
        except (ValueError, TypeError, KeyError) as exc:
            raise ValueError(f"{path}:{number}: {exc}") from exc
        rows.append(row)
    if not rows:
        raise ValueError(f"Empty manifest: {path}")
    return rows
