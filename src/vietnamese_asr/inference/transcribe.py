"""Transcribe local audio using a configured adapter."""
from ..audio.processing import load_audio
from ..models.base import load_adapter


def transcribe(model: str, paths: list[str]) -> list[str]:
    adapter = load_adapter(model)
    adapter.load()
    return adapter.predict([load_audio(path) for path in paths]).texts
