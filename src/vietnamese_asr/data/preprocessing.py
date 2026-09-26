"""Shared Unicode-aware Vietnamese normalization."""
import unicodedata as ud
from dataclasses import dataclass


@dataclass(frozen=True)
class Normalizer:
    lowercase: bool = True
    punctuation: str = "space"

    def __post_init__(self) -> None:
        if not isinstance(self.lowercase, bool) or self.punctuation not in ("keep", "space"):
            raise ValueError("Expected boolean lowercase and punctuation keep or space")

    def __call__(self, text: str) -> str:
        if not isinstance(text, str):
            raise ValueError("Transcript must be a string")
        text = ud.normalize("NFC", text)
        if self.lowercase:
            text = text.lower()
        if self.punctuation == "space":
            text = "".join(" " if ud.category(char).startswith("P") else char for char in text)
        return ud.normalize("NFC", " ".join(text.split()))
