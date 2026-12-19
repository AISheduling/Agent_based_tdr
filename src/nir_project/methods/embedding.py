"""Classical baseline with an embedding model (ADR 0002, method 1b).

The lexical baseline with one change: the similarity of an estimate name to a type is the cosine
of their sentence embeddings. The difference of the two baselines (TF-IDF and embedding model)
is the contribution of the vectors.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any

import yaml

from nir_project.methods.lexical import LexicalBinding, Scorer
from nir_project.methods.task import Knowledge
from nir_project.project.estimate import EstimateWork

VERSION = "embedding-v1"
DEFAULT_MODEL = "deepvk/USER-bge-m3"
DEFAULT_CONFIG = Path("configs/binding_embedding.yaml")

# texts -> one vector per text
Encoder = Callable[[Sequence[str]], Sequence[Sequence[float]]]


def load_encoder(model: str, revision: str) -> tuple[Encoder, str]:
    """The model from the hub (downloaded once into the local cache) and its commit hash."""
    from huggingface_hub import snapshot_download
    from sentence_transformers import SentenceTransformer

    path = snapshot_download(model, revision=revision)
    st = SentenceTransformer(path, device="cpu")

    def encode(texts: Sequence[str]) -> Sequence[Sequence[float]]:
        vectors = st.encode(list(texts), batch_size=32, normalize_embeddings=True)
        return [[float(x) for x in v] for v in vectors]

    return encode, Path(path).name  # the snapshot directory is named by the commit


def _unit(vector: Sequence[float]) -> tuple[float, ...]:
    norm = math.sqrt(sum(x * x for x in vector))
    return tuple(x / norm for x in vector) if norm else tuple(0.0 for _ in vector)


def _dot(a: Sequence[float], b: Sequence[float]) -> float:
    return sum(x * y for x, y in zip(a, b, strict=True))


class EmbeddingBinding(LexicalBinding):
    """The lexical baseline with embedding similarity. Reads the estimate and the type names."""

    model_family = "embedding"

    def __init__(
        self,
        model: str = DEFAULT_MODEL,
        revision: str = "main",
        *,
        encoder: Encoder | None = None,
        name: str = "embedding",
    ) -> None:
        super().__init__(name=name)
        self.model = model
        self.revision = revision
        self._encoder = encoder
        self._commit = "" if encoder is None else "injected"
        self._cache: dict[str, tuple[float, ...]] = {}

    @classmethod
    def from_yaml(cls, path: Path = DEFAULT_CONFIG) -> EmbeddingBinding:
        with path.open(encoding="utf-8") as fh:
            raw: dict[str, Any] = yaml.safe_load(fh) or {}
        return cls(
            model=str(raw.get("model", DEFAULT_MODEL)), revision=str(raw.get("revision", "main"))
        )

    def _encode_fn(self) -> Encoder:
        if self._encoder is None:  # loaded on first use: building the method costs nothing
            self._encoder, self._commit = load_encoder(self.model, self.revision)
        return self._encoder

    def params(self) -> Mapping[str, Any]:
        self._encode_fn()  # resolves the commit of the model
        return {
            "version": VERSION,
            "model": self.model,
            "revision": self.revision,
            "model_commit": self._commit,
        }

    def _vectors(self, texts: Sequence[str]) -> list[tuple[float, ...]]:
        new = sorted({t for t in texts if t not in self._cache})
        if new:
            for text, vector in zip(new, self._encode_fn()(new), strict=True):
                self._cache[text] = _unit(vector)
        return [self._cache[t] for t in texts]

    def _scorer(self, knowledge: Knowledge) -> Scorer:
        """Similarity of each work of an object to each type: cosine of the embeddings."""
        types = list(knowledge.types)
        type_vectors = dict(
            zip((t.id for t in types), self._vectors([t.name for t in types]), strict=True)
        )

        def score(works: Sequence[EstimateWork]) -> dict[tuple[str, str], float]:
            work_vectors = dict(
                zip((w.id for w in works), self._vectors([w.name for w in works]), strict=True)
            )
            return {
                (w.id, t.id): _dot(work_vectors[w.id], type_vectors[t.id])
                for w in works
                for t in types
            }

        return score
