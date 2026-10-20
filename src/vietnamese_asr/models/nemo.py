"""Native NeMo checkpoint restoration and CTC/RNN-T inference."""
from pathlib import Path

import numpy as np

from ..audio.processing import RATE
from .base import ASR, Prediction


def restore(settings: dict):
    from nemo.collections.asr.models import ASRModel

    checkpoint = settings["checkpoint"]
    revision = settings.get("revision")
    if checkpoint.lower().endswith(".nemo"):
        if revision:
            raise ValueError("Use a file SHA-256 for a local checkpoint, without a revision")
        return ASRModel.restore_from(restore_path=checkpoint, map_location="cpu")
    if revision:
        from huggingface_hub import snapshot_download

        folder = snapshot_download(checkpoint, revision=revision, allow_patterns="*.nemo")
        files = sorted(Path(folder).glob("*.nemo"))
        if len(files) != 1:
            raise ValueError("Use a local .nemo path when the model revision has multiple archives")
        return ASRModel.restore_from(restore_path=str(files[0]), map_location="cpu")
    return ASRModel.from_pretrained(model_name=checkpoint, map_location="cpu")


class NeMo(ASR):
    def _load(self) -> None:
        from nemo.collections.asr.models import (
            EncDecCTCModel,
            EncDecHybridRNNTCTCModel,
            EncDecRNNTModel,
        )
        from omegaconf import OmegaConf, open_dict

        model = restore(self.settings).to(self.device).eval()
        if not isinstance(model, (EncDecCTCModel, EncDecRNNTModel)):
            raise ValueError("NeMo adapter requires a native CTC, RNN-T or hybrid checkpoint")
        if model.cfg.preprocessor.sample_rate != RATE:
            raise ValueError("Checkpoint requires a sample rate other than 16 kHz")
        decoder = self.settings.get("decoder")
        hybrid = isinstance(model, EncDecHybridRNNTCTCModel)
        if decoder == "rnnt" and not isinstance(model, EncDecRNNTModel):
            raise ValueError("Checkpoint has no RNN-T head")
        if decoder == "ctc" and not (isinstance(model, EncDecCTCModel) or hybrid):
            raise ValueError("Checkpoint has no CTC head")
        decoder = decoder or ("ctc" if isinstance(model, EncDecCTCModel) else "rnnt")
        cfg_key = "aux_ctc.decoding" if hybrid and decoder == "ctc" else "decoding"
        existing = OmegaConf.select(model.cfg, cfg_key)
        decoding = OmegaConf.create(OmegaConf.to_container(existing, resolve=True) if existing else {})
        with open_dict(decoding):
            decoding.strategy = "greedy" if decoder == "ctc" else "greedy_batch"
        if hybrid:
            model.change_decoding_strategy(decoding, decoder_type=decoder)
        else:
            model.change_decoding_strategy(decoding)
        self.model = model

    def predict(self, samples: list[np.ndarray]) -> Prediction:
        with self.torch.inference_mode():
            results = self.model.transcribe(audio=samples, batch_size=len(samples),
                                            num_workers=0, verbose=False)
        return Prediction([item if isinstance(item, str) else item.text for item in results])
