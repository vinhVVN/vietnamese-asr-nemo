"""Prepare local corpora and Common Voice TSV releases."""
import csv
import hashlib
import json
import logging
from pathlib import Path

import numpy as np

from ..audio.augmentation import Condition
from ..audio.processing import RATE, load_audio, save_audio
from ..config import config, derived_seed, digest, write_json
from .manifest import read_manifest, write_manifest
from .preprocessing import Normalizer
from .splitting import split_rows
from .statistics import statistics


def audio_hash(samples: np.ndarray) -> str:
    return hashlib.sha256(samples.astype("<f4", copy=False).tobytes()).hexdigest()


def prepare(config_path: str) -> None:
    cfg = config(config_path, {"format", "metadata", "audio_root", "output", "seed", "fractions", "provenance"},
                 {"normalization", "min_seconds", "max_seconds", "require_speaker"})
    if cfg["format"] not in {"common_voice", "local"}:
        raise ValueError("Expected format common_voice or local")
    if not isinstance(cfg["provenance"], dict) or any(
        not cfg["provenance"].get(key) for key in ("source", "release", "license")
    ):
        raise ValueError("Record the dataset source, release and license")
    lower, upper = cfg.get("min_seconds", 0.3), cfg.get("max_seconds", 25)
    if not 0 < lower < upper <= 120:
        raise ValueError("Invalid duration limits")
    normalize = Normalizer(**cfg.get("normalization", {}))
    metadata = Path(cfg["metadata"])
    root = Path(cfg["audio_root"]).resolve()
    output = Path(cfg["output"]).resolve()
    if output.exists():
        raise ValueError(f"Choose a fresh dataset output directory: {output}")
    rows, rejected = [], []
    identities, hashes = set(), set()
    with metadata.open(encoding="utf-8-sig", newline="") as stream:
        common = cfg["format"] == "common_voice"
        reader = csv.DictReader(stream, delimiter="\t" if common or metadata.suffix == ".tsv" else ",")
        audio_field, text_field = ("path", "sentence") if common else ("audio_filepath", "text")
        if not {audio_field, text_field} <= set(reader.fieldnames or []):
            raise ValueError(f"Missing metadata columns {audio_field}, {text_field}")
        for line, raw in enumerate(reader, 2):
            try:
                path = (root / raw[audio_field]).resolve()
                transcript = normalize(raw[text_field])
                speaker = (raw.get("client_id" if common else "speaker") or "").strip()
                identifier = (raw.get("id") or path.relative_to(root).as_posix()).strip()
                if not path.is_relative_to(root) or not identifier or not transcript:
                    raise ValueError("Invalid path, ID or empty transcript")
                if cfg.get("require_speaker", False) and not speaker:
                    raise ValueError("Missing speaker ID")
                samples = load_audio(path, max_seconds=upper)
                duration = len(samples) / RATE
                if not lower <= duration <= upper or not np.any(samples):
                    raise ValueError("Out-of-range duration or silent audio")
                checksum = audio_hash(samples)
                if identifier in identities or checksum in hashes:
                    raise ValueError("Duplicate ID or decoded waveform")
                entities = json.loads(raw.get("entities") or "[]")
                if not isinstance(entities, list) or any(not isinstance(item, str) for item in entities):
                    raise ValueError("entities must be a JSON array of strings")
                identities.add(identifier)
                hashes.add(checksum)
                rows.append(dict(id=identifier, speaker=speaker, accent=(raw.get("accent") or "").strip(),
                                 text=transcript, duration=duration, audio_sha256=checksum,
                                 audio_filepath=str(output / "audio" / f"{checksum}.wav"),
                                 entities=entities, source=str(path)))
            except (ValueError, OSError, TypeError) as exc:
                rejected.append({"line": line, "reason": str(exc)})
    splits = split_rows(rows, cfg["fractions"], cfg["seed"])
    output.mkdir(parents=True, exist_ok=False)
    for name, split in splits.items():
        for row in split:
            samples = load_audio(row.pop("source"), max_seconds=upper)
            if audio_hash(samples) != row["audio_sha256"]:
                raise ValueError("Source audio changed during preparation")
            save_audio(Path(row["audio_filepath"]), samples)
        write_manifest(output / f"{name}.jsonl", split)
    write_json(output / "quality.json", {
        "config": cfg, "metadata_sha256": digest(metadata), "accepted": len(rows), "rejected": rejected,
        "splits": {name: statistics(split) for name, split in splits.items()},
    })
    logging.info("Prepared %d utterances, rejected %d", len(rows), len(rejected))


def validate(path: str) -> dict:
    rows = read_manifest(path)
    for row in rows:
        audio = load_audio(row["audio_filepath"])
        if abs(len(audio) / RATE - row["duration"]) > 1 / RATE:
            raise ValueError(f"Duration mismatch: {row['id']}")
        if row.get("audio_sha256") and audio_hash(audio) != row["audio_sha256"]:
            raise ValueError(f"Waveform hash mismatch: {row['id']}")
    return statistics(rows)


def augment_training(config_path: str) -> Path:
    cfg = config(config_path, {"train", "validation", "test", "output", "seed", "conditions"})
    from .splitting import assert_disjoint

    rows, validation, test = [read_manifest(cfg[key]) for key in ("train", "validation", "test")]
    assert_disjoint(rows, validation, test)
    output = Path(cfg["output"]).resolve()
    conditions = [Condition(**settings) for settings in cfg["conditions"]]
    if not conditions or len({c.name for c in conditions}) != len(conditions):
        raise ValueError("Specify uniquely named training conditions")
    output.mkdir(parents=True, exist_ok=False)
    augmented = []
    used_ids = {row["id"] for row in rows}
    for row in rows:
        samples = load_audio(row["audio_filepath"])
        for condition in conditions:
            identifier = f"{row['id']}::{condition.name}"
            if identifier in used_ids:
                raise ValueError(f"Augmentation ID collision: {identifier}")
            used_ids.add(identifier)
            waveform = condition.apply(samples, derived_seed(cfg["seed"], row["id"], condition.name))
            path = output / condition.name / f"{len(augmented)}.wav"
            save_audio(path, waveform)
            augmented.append(dict(row, id=identifier, source_id=row["id"], audio_filepath=str(path),
                                  audio_sha256=audio_hash(waveform), duration=len(waveform) / RATE))
    manifest = output / "train.jsonl"
    write_manifest(manifest, rows + augmented)
    write_json(output / "augmentation.json", {
        "config": cfg,
        "manifest_sha256": {key: digest(cfg[key]) for key in ("train", "validation", "test")},
        "asset_sha256": {path: digest(path) for condition in conditions
                         for path in (condition.background, condition.impulse_response) if path},
    })
    return manifest
