"""Render experiment summaries and actual predictions into figures."""
import json
from pathlib import Path


def report(paths: list[str], output: str) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    summaries = [(Path(path), json.loads(Path(path).read_text(encoding="utf-8"))) for path in paths]
    reference = summaries[0][1]
    for _, summary in summaries[1:]:
        if (summary["manifest_sha256"] != reference["manifest_sha256"]
                or summary["evaluation"].get("normalization", {}) != reference["evaluation"].get("normalization", {})):
            raise ValueError("Comparisons require the same manifest and normalization")
    destination = Path(output)
    destination.mkdir(parents=True, exist_ok=True)
    fig, panels = plt.subplots(2, 3, figsize=(16, 9), layout="constrained")
    quality, latency, noise, distribution, duration, _ = panels.flat
    labels, wers, cers = [], [], []
    for path, summary in summaries:
        label = path.parent.name
        conditions = list(summary["conditions"].items())
        base_name, base = next(((n, c) for n, c in conditions if n == "clean"), conditions[0])
        label = f"{label}/{base_name}"
        metrics = base["quality"]["all"]
        labels.append(label)
        wers.append(100 * metrics["wer"]["rate"])
        cers.append(100 * metrics["cer"]["rate"])
        latency.scatter(base["timing"]["end_to_end"]["median_batch_ms"], wers[-1], label=label)
        points = sorted((c["condition"]["snr"], 100 * c["quality"]["all"]["wer"]["rate"])
                        for _, c in conditions if c["condition"]["snr"] is not None)
        if points:
            noise.plot(*zip(*points), marker="o", label=label)
        bottom = 0
        for op in ("substitution", "deletion", "insertion"):
            count = metrics["wer"][op]
            distribution.bar(label, count, bottom=bottom, label=op if len(labels) == 1 else None)
            bottom += count
        rows = [json.loads(line) for line in (path.parent / base_name / "predictions.jsonl")
                .read_text(encoding="utf-8").splitlines()]
        duration.scatter([row["input_duration"] for row in rows],
                         [100 * row["wer"]["errors"] / row["wer"]["reference"] for row in rows],
                         alpha=0.25, s=12, label=label)
    positions = list(range(len(labels)))
    quality.bar([i - 0.2 for i in positions], wers, 0.4, label="WER")
    quality.bar([i + 0.2 for i in positions], cers, 0.4, label="CER")
    quality.set_xticks(positions, labels, rotation=20, ha="right")
    quality.set_ylabel("Error rate (%)")
    latency.set(xlabel="Median end-to-end batch latency (ms)", ylabel="WER (%)")
    noise.set(xlabel="SNR (dB)", ylabel="WER (%)")
    distribution.tick_params(axis="x", labelrotation=20)
    distribution.set_ylabel("Whitespace-token edit count")
    duration.set(xlabel="Input duration (s)", ylabel="Utterance WER (%)")
    for panel in (quality, latency, noise, distribution, duration):
        if panel.get_legend_handles_labels()[0]:
            panel.legend(fontsize=8)
    panels.flat[-1].set_axis_off()
    fig.savefig(destination / "evaluation.png", dpi=180)
    plt.close(fig)
