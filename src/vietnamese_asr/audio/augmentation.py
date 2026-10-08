"""Explicit, seeded waveform transformations."""
from dataclasses import dataclass
from fractions import Fraction

import numpy as np
from scipy.signal import fftconvolve, resample_poly

from .noise import inject
from .processing import RATE, load_audio


@dataclass(frozen=True)
class Condition:
    name: str
    snr: float | None = None
    speed: float = 1.0
    gain_db: float = 0
    shift_ms: float = 0
    background: str | None = None
    impulse_response: str | None = None

    def __post_init__(self) -> None:
        if not self.name or self.name in {".", ".."} or any(c in self.name for c in "/\\:"):
            raise ValueError("Condition requires a safe path component as its name")
        if not 0.5 <= self.speed <= 2 or not -60 <= self.gain_db <= 30:
            raise ValueError("Speed or gain out of range")
        if not -10000 <= self.shift_ms <= 10000 or (
            self.snr is not None and not -40 <= self.snr <= 60
        ):
            raise ValueError("Shift or SNR out of range")
        if self.background and self.snr is None:
            raise ValueError("Background requires an SNR")

    def apply(self, samples: np.ndarray, seed: int) -> np.ndarray:
        rng = np.random.default_rng(seed)
        if self.speed != 1:
            ratio = Fraction(1 / self.speed).limit_denominator(1000)
            samples = resample_poly(samples, ratio.numerator, ratio.denominator)
        if self.impulse_response:
            impulse = load_audio(self.impulse_response, max_seconds=10)
            norm = np.linalg.norm(impulse)
            if norm == 0:
                raise ValueError("Silent impulse response")
            samples = fftconvolve(samples, impulse / norm)[:len(samples)]
        if self.snr is not None:
            if self.background:
                background = load_audio(self.background)
                offset = rng.integers(len(background))
                noise = background[(offset + np.arange(len(samples))) % len(background)]
            else:
                noise = rng.standard_normal(len(samples))
            samples = inject(samples, noise, self.snr)
        shift = round(self.shift_ms * RATE / 1000)
        if shift:
            shifted = np.zeros_like(samples)
            if 0 < shift < len(samples):
                shifted[shift:] = samples[:-shift]
            elif -len(samples) < shift < 0:
                shifted[:shift] = samples[-shift:]
            samples = shifted
        return np.asarray(samples * 10 ** (self.gain_db / 20), dtype=np.float32)
