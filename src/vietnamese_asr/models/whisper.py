"""Shared Transformers adapter for multilingual Whisper and PhoWhisper."""
from time import perf_counter

import numpy as np

from ..audio.processing import RATE
from .base import ASR, Prediction


class Whisper(ASR):
    def _load(self) -> None:
        from transformers import WhisperForConditionalGeneration, WhisperProcessor

        model_id = self.settings["checkpoint"]
        revision = self.settings.get("revision")
        dtype = getattr(self.torch, self.settings.get("precision", "float32"))
        if dtype == self.torch.float16 and self.device.type == "cpu":
            raise ValueError("Select float32 on CPU")
        self.processor = WhisperProcessor.from_pretrained(model_id, revision=revision)
        self.model = WhisperForConditionalGeneration.from_pretrained(
            model_id, revision=revision, torch_dtype=dtype
        ).to(self.device).eval()
        self.model.generation_config.forced_decoder_ids = None

    def predict(self, samples: list[np.ndarray]) -> Prediction:
        if any(len(audio) > 30 * RATE for audio in samples):
            raise ValueError("Whisper short-form inference requires clips of at most 30 seconds")
        features = self.processor.feature_extractor(
            samples, sampling_rate=RATE, return_attention_mask=True, return_tensors="pt"
        )
        inputs = features.input_features.to(device=self.device, dtype=self.model.dtype)
        mask = features.attention_mask.to(self.device)
        self.synchronize()
        start = perf_counter()
        with self.torch.inference_mode():
            tokens = self.model.generate(inputs, attention_mask=mask, language="vi", task="transcribe",
                                         do_sample=False, num_beams=1)
        self.synchronize()
        seconds = perf_counter() - start
        return Prediction(self.processor.batch_decode(tokens.cpu(), skip_special_tokens=True), seconds)
