"""Evaluate a shared manifest under deterministic acoustic conditions."""
import logging
from dataclasses import asdict
from pathlib import Path
from time import perf_counter

from ..audio.augmentation import Condition
from ..audio.processing import RATE, load_audio
from ..config import config, derived_seed, digest, write_json
from ..data.manifest import read_manifest, write_manifest
from ..data.preprocessing import Normalizer
from ..models.base import load_adapter
from ..utils.environment import environment
from .benchmark import timing_summary
from .error_analysis import diagnostics, summarize
from .metrics import bootstrap


def evaluate(model: str, settings: str, manifest: str, output: str, batch_size: int | None = None) -> None:
    cfg = config(settings, {"seed", "conditions"}, {"batch_size", "warmup", "bootstrap", "normalization"})
    bs = cfg.get("batch_size", 1) if batch_size is None else batch_size
    warmup, repetitions = cfg.get("warmup", 2), cfg.get("bootstrap", 0)
    if any(type(v) is not int or v < 0 for v in (bs, warmup, repetitions)) or bs < 1:
        raise ValueError("Invalid batch size, warmup or bootstrap count")
    normalize = Normalizer(**cfg.get("normalization", {}))
    conditions = [Condition(**condition) for condition in cfg["conditions"]]
    if not conditions or len({condition.name for condition in conditions}) != len(conditions):
        raise ValueError("Evaluation requires uniquely named conditions")
    rows = read_manifest(manifest)
    if any(not normalize(row["text"]) for row in rows):
        raise ValueError("Evaluation contains an empty normalized reference")
    output = Path(output)
    if output.exists():
        raise ValueError(f"Choose a fresh result directory: {output}")
    adapter = load_adapter(model)
    adapter.load()
    model_info = adapter.settings.copy()
    if model_info["checkpoint"].lower().endswith(".nemo"):
        model_info["checkpoint_sha256"] = digest(model_info["checkpoint"])
    output.mkdir(parents=True, exist_ok=False)
    summary = {
        "model": model_info, "model_size": adapter.size(), "evaluation": cfg, "batch_size": bs,
        "manifest": str(Path(manifest).resolve()), "manifest_sha256": digest(manifest),
        "environment": environment(adapter.torch, adapter.device), "conditions": {},
        "asset_sha256": {path: digest(path) for condition in conditions
                         for path in (condition.background, condition.impulse_response) if path},
    }

    def waveforms(batch: list[dict], condition: Condition) -> list:
        # The same noise realization is shared across SNR levels for each utterance.
        return [condition.apply(load_audio(row["audio_filepath"]), derived_seed(cfg["seed"], row["id"]))
                for row in batch]

    cuda = adapter.device.type == "cuda"
    for condition in conditions:
        logging.info("Evaluating %s on %s (%d utterances)", model, condition.name, len(rows))
        if warmup:
            warm = waveforms(rows[:bs], condition)
            for _ in range(warmup):
                adapter.predict(warm)
        adapter.synchronize()
        if cuda:
            adapter.torch.cuda.reset_peak_memory_stats(adapter.device)
        predictions, batches = [], []
        for start in range(0, len(rows), bs):
            batch = rows[start:start + bs]
            adapter.synchronize()
            t0 = perf_counter()
            audio = waveforms(batch, condition)
            t1 = perf_counter()
            prediction = adapter.predict(audio)
            adapter.synchronize()
            t2 = perf_counter()
            if len(prediction.texts) != len(batch):
                raise RuntimeError("Adapter returned the wrong number of hypotheses")
            batches.append(dict(end_to_end=t2 - t0, adapter=t2 - t1, model_only=prediction.model_seconds,
                                utterances=len(batch), audio_seconds=sum(len(x) / RATE for x in audio)))
            for row, raw, waveform in zip(batch, prediction.texts, audio, strict=True):
                reference, hypothesis = normalize(row["text"]), normalize(raw)
                predictions.append({
                    **row, "reference": reference, "hypothesis": hypothesis, "raw_hypothesis": raw,
                    "input_duration": len(waveform) / RATE, "condition": condition.name,
                    **diagnostics(reference, hypothesis, row.get("entities", []), normalize),
                })
        peak = adapter.torch.cuda.max_memory_allocated(adapter.device) if cuda else None
        summary["conditions"][condition.name] = {
            "condition": asdict(condition), "quality": summarize(predictions),
            "wer_ci95": bootstrap(predictions, repetitions, cfg["seed"], "wer"),
            "cer_ci95": bootstrap(predictions, repetitions, cfg["seed"], "cer"),
            "timing": timing_summary(batches, peak),
        }
        write_manifest(output / condition.name / "predictions.jsonl", predictions)
        write_json(output / condition.name / "batches.json", batches)
    write_json(output / "summary.json", summary)
