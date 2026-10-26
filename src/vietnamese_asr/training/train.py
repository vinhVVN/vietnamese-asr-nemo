"""NeMo-native supervised fine-tuning with Lightning lifecycle management."""
import logging
from pathlib import Path
from time import perf_counter

from ..audio.processing import RATE
from ..config import config, digest, write_json
from ..data.manifest import read_manifest
from ..data.splitting import assert_disjoint
from ..models.nemo import restore
from ..utils.environment import environment


def check_tokenizer(tokenizer, rows: list[dict], maximum: float) -> dict:
    processor = getattr(tokenizer, "tokenizer", None)
    if not callable(getattr(processor, "unk_id", None)):
        raise ValueError("Fine-tuning requires the checkpoint's single SentencePiece tokenizer")
    unknown_id = processor.unk_id()
    unknown, total = 0, 0
    for row in rows:
        ids = list(tokenizer.text_to_ids(row["text"]))
        if not ids:
            raise ValueError(f"Tokenizer produced no targets for {row['id']}")
        unknown += ids.count(unknown_id)
        total += len(ids)
    if unknown / total > maximum:
        raise ValueError(f"Tokenizer unknown-token fraction {unknown / total:.6f} exceeds {maximum}")
    return {"tokens": total, "unknown_tokens": unknown}


def train(path: str) -> None:
    cfg = config(path, {"checkpoint", "train", "validation", "test", "output", "seed", "trainer", "optim"},
                 {"revision", "loader", "freeze_encoder_layers", "spec_augment", "max_unknown_fraction",
                  "patience", "resume"})
    train_rows, val_rows, test_rows = [read_manifest(cfg[key]) for key in ("train", "validation", "test")]
    assert_disjoint(train_rows, val_rows, test_rows)
    run = Path(cfg["output"]).resolve()
    resume = cfg.get("resume")
    fingerprint = {key: digest(cfg[key]) for key in ("train", "validation", "test")}
    run_config = {key: value for key, value in cfg.items() if key != "resume"}
    checkpoint_hash = digest(cfg["checkpoint"]) if cfg["checkpoint"].lower().endswith(".nemo") else None
    signature = {"config": run_config, "manifest_sha256": fingerprint, "checkpoint_sha256": checkpoint_hash}
    if resume:
        import json

        resume_path = Path(resume).resolve()
        if resume_path.parent != run / "lightning" or not resume_path.is_file():
            raise ValueError("Resume requires a .ckpt from the original run's lightning directory")
        recorded = json.loads((run / "training.json").read_text(encoding="utf-8"))
        if any(recorded[key] != value for key, value in signature.items()):
            raise ValueError("Resume configuration or input manifests differ from the original run")
    elif run.exists():
        raise ValueError(f"Choose a fresh training directory: {run}")

    import torch
    from lightning.pytorch import Callback, Trainer, seed_everything
    from lightning.pytorch.callbacks import EarlyStopping, ModelCheckpoint
    from lightning.pytorch.loggers import CSVLogger, TensorBoardLogger
    from nemo.collections.asr.models import (
        EncDecCTCModelBPE, EncDecHybridRNNTCTCBPEModel, EncDecRNNTBPEModel,
    )
    from omegaconf import OmegaConf, open_dict

    seed_everything(cfg["seed"], workers=True)
    model = restore(cfg)
    if not isinstance(model, (EncDecCTCModelBPE, EncDecRNNTBPEModel, EncDecHybridRNNTCTCBPEModel)):
        raise ValueError("Training requires a NeMo CTC or RNN-T BPE model")
    if model.cfg.preprocessor.sample_rate != RATE:
        raise ValueError("Expected a 16 kHz NeMo model")
    maximum = cfg.get("max_unknown_fraction", 0.0)
    if not 0 <= maximum <= 1:
        raise ValueError("max_unknown_fraction must be between zero and one")
    vocab = {name: check_tokenizer(model.tokenizer, rows, maximum)
             for name, rows in (("train", train_rows), ("validation", val_rows))}

    requested = cfg.get("freeze_encoder_layers", 0)
    layers = getattr(model.encoder, "layers", ())
    if requested != "all" and (type(requested) is not int or not 0 <= requested <= len(layers)):
        raise ValueError("freeze_encoder_layers must be all or an available encoder prefix length")
    model.encoder.requires_grad_(True)
    frozen = [model.encoder] if requested == "all" else list(layers[:requested])
    for layer in frozen:
        layer.requires_grad_(False)

    class FrozenEncoderMode(Callback):
        """Keep frozen batch normalization and dropout in evaluation mode during training."""

        def on_train_batch_start(self, trainer, pl_module, batch, batch_idx):
            for layer in frozen:
                layer.eval()

    training_files = run / "manifests"
    from ..data.manifest import write_manifest

    for name, rows in (("train", train_rows), ("validation", val_rows)):
        # Materialize resolved paths, so NeMo and the leakage checks use identical paths.
        write_manifest(training_files / f"{name}.jsonl", rows)
    loader = cfg.get("loader", {})
    if set(loader) - {"batch_size", "num_workers", "pin_memory"}:
        raise ValueError("Unsupported training loader option")
    dataset_options = {"sample_rate": RATE, "batch_size": 8, "num_workers": 0, **loader}
    model.setup_training_data(OmegaConf.create(dict(dataset_options, shuffle=True,
                              manifest_filepath=str(training_files / "train.jsonl"))))
    model.setup_validation_data(OmegaConf.create(dict(dataset_options, shuffle=False,
                                manifest_filepath=str(training_files / "validation.jsonl"))))
    spec = cfg.get("spec_augment")
    model.spec_augmentation = None
    spec_config = None
    if spec:
        if set(spec) - {"freq_masks", "freq_width", "time_masks", "time_width"}:
            raise ValueError("Unsupported SpecAugment option")
        spec_config = OmegaConf.create({
            "_target_": "nemo.collections.asr.modules.SpectrogramAugmentation", **spec
        })
        model.spec_augmentation = model.from_config_dict(spec_config)
    with open_dict(model.cfg):
        model.cfg.spec_augment = spec_config
        model.cfg.optim = OmegaConf.create(cfg["optim"])
    checkpoint = ModelCheckpoint(dirpath=run / "lightning", monitor="val_wer", mode="min",
                                 filename="best-{epoch:02d}-{val_wer:.4f}", save_last=True, save_top_k=1)
    callbacks = [checkpoint, EarlyStopping(monitor="val_wer", mode="min", patience=cfg.get("patience", 5)),
                 FrozenEncoderMode()]
    trainer_cfg = cfg["trainer"]
    if trainer_cfg.get("devices", 1) != 1 or trainer_cfg.get("accelerator", "cpu") not in {"gpu", "cpu"}:
        raise ValueError("Select a single CPU or GPU for this research prototype")
    trainer = Trainer(default_root_dir=run, callbacks=callbacks, logger=[
        CSVLogger(run, name="csv"), TensorBoardLogger(run, name="tensorboard")
    ], **trainer_cfg)
    model.set_trainer(trainer)
    write_json(run / "training.json", {
        **signature, "vocabulary": vocab, "environment": environment(torch, trainer.strategy.root_device),
        "trainable_parameters": sum(p.numel() for p in model.parameters() if p.requires_grad),
    })
    start = perf_counter()
    trainer.fit(model, ckpt_path=resume)
    fit_seconds = perf_counter() - start
    if not checkpoint.best_model_path:
        raise RuntimeError("No checkpoint selected by validation WER")
    state_dict = torch.load(checkpoint.best_model_path, map_location="cpu", weights_only=False)["state_dict"]
    model.load_state_dict(state_dict)
    model.save_to(str(run / "best.nemo"))
    write_json(run / "export.json", {"best_checkpoint": checkpoint.best_model_path,
                                   "best_validation_wer": float(checkpoint.best_model_score),
                                   "fit_seconds": fit_seconds, "optimizer_steps": trainer.global_step,
                                   "export_sha256": digest(run / "best.nemo")})
    logging.info("Exported %s", run / "best.nemo")
