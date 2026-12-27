"""Text embedders, plus the tokeniser shared by the two mocks."""

import hashlib
import math
import os
import re
from collections import Counter
from typing import Protocol

from corrective_rag.config import Settings

STOPWORDS = frozenset(
    "a about after all also am an and any are as at be been before being but by can could did do "
    "does doing for from get had has have how i if in into is it its just let many may me might "
    "much must my no not of on or our per please shall she he should so some tell than that the "
    "their them then there these they this those to too up us was we were what when where which "
    "while who whom whose why will with would you your".split()
)
_WORD = re.compile(r"[a-z0-9]+(?:[.,][0-9]+)*")


def stem(word: str) -> str:
    """Crude suffix stripping: enough to match fee/fees and refund/refunded/refunding."""
    if word[0].isdigit():
        return word.replace(",", "")
    for suffix, replacement in (("ies", "y"), ("ied", "y"), ("ing", ""), ("ed", ""), ("s", "")):
        if word.endswith(suffix) and not word.endswith("ss"):
            root = word[: -len(suffix)] + replacement
            if len(root) >= 3:
                word = root
                break
    if len(word) > 3 and word.endswith("e"):
        word = word[:-1]
    if len(word) > 3 and word[-1] == word[-2] and word[-1] not in "aeiou":
        word = word[:-1]
    return word


def words(text: str) -> list[str]:
    return _WORD.findall(text.lower().replace("'", "").replace("\u2019", ""))


def content_tokens(text: str) -> list[str]:
    """Lower-cased, stemmed tokens without stopwords, in order and with repeats."""
    return [stem(word) for word in words(text) if word not in STOPWORDS]


class Embedder(Protocol):
    dim: int

    def embed(self, texts: list[str]) -> list[list[float]]: ...


class MockEmbedder:
    """Hashed bag of words, L2-normalised. Same text gives the same vector in every process."""

    def __init__(self, dim: int = 512) -> None:
        self.dim = dim

    def embed(self, texts: list[str]) -> list[list[float]]:
        return [self._embed_one(text) for text in texts]

    def _embed_one(self, text: str) -> list[float]:
        vector = [0.0] * self.dim
        for token, count in Counter(content_tokens(text)).items():
            digest = int.from_bytes(hashlib.blake2b(token.encode(), digest_size=8).digest(), "big")
            sign = 1.0 if digest & 1 else -1.0
            vector[(digest >> 1) % self.dim] += sign * (1.0 + math.log(count))
        norm = math.sqrt(sum(value * value for value in vector))
        if norm == 0.0:  # no content words: a fixed unit vector keeps cosine search defined
            vector[0] = 1.0
            return vector
        return [value / norm for value in vector]


class FastEmbedEmbedder:
    """Local ONNX embeddings. Downloads the model on first use."""

    def __init__(self, model_name: str = "BAAI/bge-small-en-v1.5", dim: int = 384) -> None:
        from fastembed import TextEmbedding

        self.dim = dim
        cache_dir = os.environ.get("FASTEMBED_CACHE_PATH", "./.cache/fastembed")
        self._model = TextEmbedding(model_name=model_name, cache_dir=cache_dir)

    def embed(self, texts: list[str]) -> list[list[float]]:
        return [vector.tolist() for vector in self._model.embed(texts)]


def get_embedder(settings: Settings) -> Embedder:
    return MockEmbedder() if settings.mode == "mock" else FastEmbedEmbedder()
