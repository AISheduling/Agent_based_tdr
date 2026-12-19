"""The classical baseline with embeddings (method 1b): a fake encoder stands in for the model, so
the tests download nothing."""

from __future__ import annotations

import hashlib
from collections.abc import Sequence
from dataclasses import replace
from pathlib import Path
from typing import Any

import pytest

from nir_project.config import Settings
from nir_project.methods.embedding import VERSION, EmbeddingBinding
from nir_project.methods.lexical import LexicalBinding
from nir_project.methods.runner import Inputs, SweepConfig, build_method, load_inputs
from nir_project.methods.task import BindingTask, build_knowledge
from nir_project.project import (
    EstimateSettings,
    Generated,
    build_project,
    generate_estimate,
    load_config,
    parse_catalog,
)
from nir_project.project.scoring import score_binding

ROOT = Path(__file__).resolve().parents[1]
FAMILIES = ROOT / "data" / "families"
S2 = ROOT / "configs" / "projects" / "s2.yaml"
DIM = 256


class TrigramEncoder:
    """Letter trigrams hashed into a fixed vector: close texts get close vectors."""

    def __init__(self) -> None:
        self.calls: list[list[str]] = []

    def __call__(self, texts: Sequence[str]) -> list[list[float]]:
        self.calls.append(list(texts))
        out = []
        for text in texts:
            v = [0.0] * DIM
            padded = f"  {text.lower()} "
            for i in range(len(padded) - 2):
                h = int(hashlib.md5(padded[i : i + 3].encode()).hexdigest(), 16)
                v[h % DIM] += 1.0
            out.append(v)
        return out


@pytest.fixture(scope="module")
def inputs(blank_catalog_raw: dict[str, Any]) -> Inputs:
    """The real rule base with the blank catalog: works carry canonical names."""
    real = load_inputs(
        FAMILIES,
        ROOT / "data" / "sources.yaml",
        ROOT / "data" / "rules" / "cross_object.yaml",
        ROOT / "data" / "catalog" / "estimate_names.yaml",
    )
    return replace(real, catalog=parse_catalog(blank_catalog_raw, real.rules.families)[0])


@pytest.fixture(scope="module")
def generated(inputs: Inputs) -> Generated:
    project = build_project(load_config(S2), inputs.rules.families)
    return generate_estimate(project, inputs.catalog, EstimateSettings(seed=1))


@pytest.fixture(scope="module")
def task(inputs: Inputs, generated: Generated) -> BindingTask:
    return BindingTask(generated.estimate, build_knowledge(inputs.rules, FAMILIES), seed=1)


def test_the_embedding_baseline_logs_its_model() -> None:
    method = EmbeddingBinding("some/model", "abc123", encoder=TrigramEncoder())
    assert method.params() == {
        "version": VERSION,
        "model": "some/model",
        "revision": "abc123",
        "model_commit": "injected",
    }
    assert method.model_family == "embedding"


def test_on_canonical_names_the_embedding_baseline_is_perfect(
    inputs: Inputs, generated: Generated, task: BindingTask
) -> None:
    # a sanity check, not a measurement: canonical names are the type descriptions themselves
    out = EmbeddingBinding(encoder=TrigramEncoder()).predict(task)
    s = score_binding(inputs.rules, generated.truth, out.binding)
    assert s.main.recall == 1.0 and s.main.fp == 0 and s.edits == 0


def test_it_keeps_the_rest_of_the_lexical_baseline(task: BindingTask) -> None:
    emb = EmbeddingBinding(encoder=TrigramEncoder()).predict(task).binding
    lex = LexicalBinding().predict(task).binding
    assert emb.sections == lex.sections  # objects and their order come from the path
    assert {w: b.object for w, b in emb.works.items()} == {
        w: b.object for w, b in lex.works.items()
    }


def test_every_text_is_encoded_once(task: BindingTask) -> None:
    encoder = TrigramEncoder()
    method = EmbeddingBinding(encoder=encoder)
    method.predict(task)
    method.predict(task)
    seen = [t for call in encoder.calls for t in call]
    assert len(seen) == len(set(seen))


def test_the_runner_builds_it_without_loading_the_model(tmp_path: Path) -> None:
    config = tmp_path / "embedding.yaml"
    config.write_text("model: some/model\nrevision: abc123\n", encoding="utf-8")
    cfg = SweepConfig("t", "embedding", (S2,), (1,), method_config=config)
    method = build_method(cfg, Settings())
    assert isinstance(method, EmbeddingBinding)
    assert (method.model, method.revision) == ("some/model", "abc123")
    assert method._encoder is None  # nothing downloaded until the first prediction


def test_the_sweep_configs_point_to_the_model_config() -> None:
    for name in ("sweep_binding_embedding.yaml", "sweep_binding_embedding_estimate.yaml"):
        cfg = SweepConfig.from_yaml(ROOT / "configs" / name)
        assert cfg.method == "embedding"
        assert cfg.method_config == Path("configs/binding_embedding.yaml")
    assert EmbeddingBinding.from_yaml(ROOT / "configs" / "binding_embedding.yaml").model == (
        "deepvk/USER-bge-m3"
    )
