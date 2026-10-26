"""Record software and hardware without importing optional frameworks."""
import importlib.metadata as metadata
import platform
import sys


def environment(torch=None, device=None) -> dict:
    packages = {}
    for name in ("numpy", "scipy", "soundfile", "torch", "torchaudio", "transformers", "nemo_toolkit",
                 "lightning", "sentencepiece", "huggingface-hub"):
        try:
            packages[name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            pass
    return {
        "python": sys.version,
        "platform": platform.platform(),
        "processor": platform.processor(),
        "packages": packages,
        "cuda_runtime": torch.version.cuda if torch is not None else None,
        "gpu": torch.cuda.get_device_name(device) if getattr(device, "type", None) == "cuda" else None,
        "device": str(device) if device is not None else None,
    }
