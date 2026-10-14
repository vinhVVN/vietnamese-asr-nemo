"""Lazy batched inference interface and device contracts."""
from abc import ABC, abstractmethod
from dataclasses import dataclass

import numpy as np

from ..config import config


@dataclass
class Prediction:
    texts: list[str]
    model_seconds: float | None = None


class ASR(ABC):
    def __init__(self, settings: dict):
        self.settings = settings
        self.model = None

    def load(self) -> None:
        if self.model is not None:
            return
        import torch

        self.torch = torch
        name = self.settings.get("device", "auto")
        self.device = torch.device(("cuda:0" if torch.cuda.is_available() else "cpu") if name == "auto" else name)
        if self.device.type not in {"cpu", "cuda"}:
            raise ValueError("Benchmark supports CPU and CUDA devices")
        if self.device.type == "cuda" and not torch.cuda.is_available():
            raise ValueError("CUDA requested but unavailable")
        if self.device.type == "cuda" and self.device.index is None:
            self.device = torch.device("cuda", torch.cuda.current_device())
        self._load()

    @abstractmethod
    def _load(self) -> None:
        """Load checkpoint and model-specific preprocessing objects."""

    @abstractmethod
    def predict(self, samples: list[np.ndarray]) -> Prediction:
        """Transcribe ordered mono 16 kHz waveforms."""

    def synchronize(self) -> None:
        if self.device.type == "cuda":
            self.torch.cuda.synchronize(self.device)

    def size(self) -> dict:
        params = list(self.model.parameters())
        return {"parameters": sum(p.numel() for p in params),
                "parameter_bytes": sum(p.numel() * p.element_size() for p in params)}


def load_adapter(path: str) -> ASR:
    settings = config(path, {"family", "checkpoint"}, {"device", "revision", "decoder", "precision"})
    family = settings["family"]
    if not isinstance(settings["checkpoint"], str) or not settings["checkpoint"]:
        raise ValueError("checkpoint must be a nonempty string")
    if family in {"whisper", "phowhisper"}:
        from .whisper import Whisper

        if "decoder" in settings or settings.get("precision", "float32") not in {"float32", "float16"}:
            raise ValueError("Invalid Whisper precision or decoder option")
        return Whisper(settings)
    if family == "nemo":
        from .nemo import NeMo

        if "precision" in settings or settings.get("decoder") not in {None, "ctc", "rnnt"}:
            raise ValueError("Invalid NeMo precision or decoder option")
        return NeMo(settings)
    raise ValueError(f"Unknown model family {family}")
