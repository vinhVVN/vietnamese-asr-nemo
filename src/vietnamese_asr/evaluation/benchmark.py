"""Batch-level timing and peak allocator measurements."""
import numpy as np


def timing_summary(batches: list[dict], cuda_peak: int | None) -> dict:
    def summarize(key: str) -> dict | None:
        values = [batch[key] for batch in batches]
        if any(value is None for value in values):
            return None
        total = sum(values)
        return {
            "mean_batch_ms": float(np.mean(values) * 1000),
            "median_batch_ms": float(np.median(values) * 1000),
            "p95_batch_ms": float(np.quantile(values, 0.95) * 1000),
            "rtf": total / sum(batch["audio_seconds"] for batch in batches),
            "utterances_per_second": sum(batch["utterances"] for batch in batches) / total,
            "total_seconds": total,
        }

    return {name: summarize(name) for name in ("end_to_end", "adapter", "model_only")} | {
        "peak_cuda_allocated_bytes": cuda_peak,
        "batches": len(batches),
    }
