"""Command-line entry points for each stage of an ASR run."""
import argparse
import json
import logging
from pathlib import Path

from .config import config


def run_experiment(path: str, score: bool, selected: str | None) -> None:
    from .data.dataset import augment_training
    from .evaluation.robustness import evaluate
    from .training.train import train

    settings = config(path, {"evaluations"}, {"training", "augmentation"})
    if settings.get("training") and not score:
        if selected is not None:
            raise ValueError("--only-model applies to evaluation. Use --score to evaluate a training preset")
        if settings.get("augmentation"):
            augment_training(settings["augmentation"])
        train(settings["training"])
        return
    runs = [run for run in settings["evaluations"]
            if selected is None or Path(run["model"]).stem == selected]
    if not runs:
        raise ValueError(f"No evaluation preset for {selected}")
    for run in runs:
        evaluate(**run)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    for name in ("prepare", "augment-training", "train"):
        commands.add_parser(name).add_argument("config")
    commands.add_parser("validate").add_argument("manifest")
    for name in ("evaluate", "benchmark"):
        entry = commands.add_parser(name)
        for arg in ("model", "settings", "manifest", "output"):
            entry.add_argument(f"--{arg}", required=True)
        entry.add_argument("--batch-size", type=int)
    entry = commands.add_parser("transcribe")
    entry.add_argument("--model", required=True)
    entry.add_argument("audio", nargs="+")
    entry = commands.add_parser("experiment")
    entry.add_argument("config")
    entry.add_argument("--only-model", help="Run only the named model preset (filename stem)")
    entry.add_argument("--score", action="store_true", help="Score previously trained checkpoints")
    entry = commands.add_parser("report")
    entry.add_argument("--output", required=True)
    entry.add_argument("summaries", nargs="+")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    try:
        if args.command in {"prepare", "validate", "augment-training"}:
            from .data.dataset import augment_training, prepare, validate

            if args.command == "prepare":
                prepare(args.config)
            elif args.command == "validate":
                print(json.dumps(validate(args.manifest), ensure_ascii=False, indent=2))
            else:
                print(augment_training(args.config))
        elif args.command == "train":
            from .training.train import train

            train(args.config)
        elif args.command in {"evaluate", "benchmark"}:
            from .evaluation.robustness import evaluate

            evaluate(args.model, args.settings, args.manifest, args.output, args.batch_size)
        elif args.command == "transcribe":
            from .inference.transcribe import transcribe

            for path, text in zip(args.audio, transcribe(args.model, args.audio), strict=True):
                print(json.dumps({"audio": path, "text": text}, ensure_ascii=False))
        elif args.command == "experiment":
            run_experiment(args.config, args.score, args.only_model)
        else:
            from .evaluation.visualization import report

            report(args.summaries, args.output)
    except (ValueError, OSError, ImportError, TypeError, KeyError) as exc:
        logging.error("%s", exc)
        return 1
    return 0
