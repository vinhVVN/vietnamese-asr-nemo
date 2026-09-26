"""Decode short utterances, mix channels and resample."""
from math import gcd
from pathlib import Path

import numpy as np
from scipy.io import wavfile
from scipy.signal import resample_poly

RATE = 16000


def load_audio(path: str | Path, rate: int = RATE, max_seconds: float = 120) -> np.ndarray:
    path = Path(path)
    try:
        if path.suffix.lower() == ".wav":
            source_rate, samples = wavfile.read(path)
            if samples.dtype.kind in "iu":
                unsigned = samples.dtype.kind == "u"
                scale = 2 ** (8 * samples.dtype.itemsize - 1)
                samples = samples.astype(np.float32) / scale
                if unsigned:
                    samples -= 1
        else:
            try:
                import soundfile as sf
            except ImportError as exc:
                raise ValueError("Non-WAV audio requires the audio extra (soundfile)") from exc
            with sf.SoundFile(path) as stream:
                source_rate = stream.samplerate
                samples = stream.read(frames=int(max_seconds * source_rate) + 1, dtype="float32")
        if source_rate <= 0 or not 0 < len(samples) <= max_seconds * source_rate:
            raise ValueError("Audio is empty or exceeds the decoding duration limit")
        samples = np.asarray(samples, dtype=np.float32)
        if not np.isfinite(samples).all():
            raise ValueError("Nonfinite audio samples")
        if samples.ndim == 2:
            samples = samples.mean(axis=1)
        if source_rate != rate:
            divisor = gcd(rate, source_rate)
            samples = resample_poly(samples, rate // divisor, source_rate // divisor)
        if not np.isfinite(samples).all():
            raise ValueError("Resampling produced nonfinite audio")
        return samples
    except (OSError, ValueError, RuntimeError, EOFError) as exc:
        raise ValueError(f"Cannot decode {path}: {exc}") from exc


def save_audio(path: Path, samples: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    wavfile.write(path, RATE, samples.astype(np.float32))
