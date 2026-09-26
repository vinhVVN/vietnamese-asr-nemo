"""Strict JSON configuration and shared artifact I/O."""
import hashlib
import json
from pathlib import Path
from typing import Any


def config(path: str | Path, required: set[str], optional: set[str] = frozenset()) -> dict:
    values = json.loads(Path(path).read_text(encoding="utf-8-sig"))
    if not isinstance(values, dict):
        raise ValueError(f"{path}: expected an object")
    missing = required - values.keys()
    extra = values.keys() - required - optional
    if missing or extra:
        raise ValueError(f"{path}: missing {sorted(missing)}, unexpected {sorted(extra)}")
    return values


def write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def digest(path: str | Path) -> str:
    with Path(path).open("rb") as stream:
        hasher = hashlib.sha256()
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            hasher.update(block)
        return hasher.hexdigest()


def derived_seed(seed: int, *parts: str) -> int:
    payload = json.dumps([seed, *parts], ensure_ascii=False).encode()
    return int.from_bytes(hashlib.sha256(payload).digest()[:8], "big")
