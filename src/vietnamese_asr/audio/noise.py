"""Power-based SNR and deterministic background mixing."""
import numpy as np


def power(samples: np.ndarray) -> float:
    return float(np.mean(np.square(samples, dtype=np.float64)))


def snr_db(signal: np.ndarray, noise: np.ndarray) -> float:
    speech_power, noise_power = power(signal), power(noise)
    if signal.shape != noise.shape or not (0 < speech_power < np.inf and 0 < noise_power < np.inf):
        raise ValueError("SNR requires equal-length, non-silent speech and background")
    return float(10 * np.log10(speech_power / noise_power))


def inject(signal: np.ndarray, noise: np.ndarray, db: float) -> np.ndarray:
    gain = 10 ** ((snr_db(signal, noise) - db) / 20)
    return (signal + noise * gain).astype(np.float32)
