"""Methods 3 and 4: the pipeline and the agent, with a model that answers from the true binding."""

from __future__ import annotations

import json
import re
from collections.abc import Mapping, Sequence
from dataclasses import replace
from pathlib import Path
from typing import Any

import pytest
from pydantic import SecretStr

from nir_project.baselines.llm import Completion, LLMConfig
from nir_project.config import Settings
from nir_project.methods.pipeline import (
    STRUCTURE_SYSTEM,
    AgentBinding,
    PipelineBinding,
    parse_object,
    parse_structure,
)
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
CATALOG = ROOT / "data" / "catalog" / "estimate_names.yaml"
S2 = ROOT / "configs" / "projects" / "s2.yaml"
ROOF1 = "Секция 1 / Кровля"
CFG = LLMConfig(name="llm-binding")


@pytest.fixture(scope="module")
def inputs(blank_catalog_raw: dict[str, Any]) -> Inputs:
    real = load_inputs(
        FAMILIES,
        ROOT / "data" / "sources.yaml",
        ROOT / "data" / "rules" / "cross_object.yaml",
        CATALOG,
    )
    return replace(real, catalog=parse_catalog(blank_catalog_raw, real.rules.families)[0])


def _generated(inputs: Inputs, *, hide_missing: bool = False) -> Generated:
    project = build_project(load_config(S2), inputs.rules.families)
    settings = EstimateSettings(seed=1, hide_missing=hide_missing)
    return generate_estimate(project, inputs.catalog, settings)


@pytest.fixture(scope="module")
def generated(inputs: Inputs) -> Generated:
    return _generated(inputs)


def _task(inputs: Inputs, generated: Generated) -> BindingTask:
    return BindingTask(generated.estimate, build_knowledge(inputs.rules, FAMILIES), seed=1)


class TruthClient:
    """A model that answers from the true binding.

    `wrong` replaces the first answer for an object (object -> {work: type});
    `move` puts works on other objects in the first structure answer (work -> object);
    `drop_section` leaves a section out of the first structure answer.
    """

    def __init__(
        self,
        generated: Generated,
        *,
        wrong: Mapping[str, Mapping[str, str]] | None = None,
        move: Mapping[str, str] | None = None,
        drop_section: str | None = None,
    ) -> None:
        self.truth = generated.truth
        self.wrong = dict(wrong or {})
        self.move = dict(move or {})
        self.drop_section = drop_section
        self.calls: list[Sequence[Mapping[str, str]]] = []

    def _structure(self, user: str) -> dict[str, Any]:
        ids = re.findall(r"^- (w\d+) \|", user, re.MULTILINE)
        works = {w: self.truth.works[w].object for w in ids}
        sections = {s: list(objs) for s, objs in self.truth.sections.items()}
        first = not any(m[0]["content"] == STRUCTURE_SYSTEM for m in self.calls[:-1])
        if first:
            works.update(self.move)
            if self.drop_section:
                sections.pop(self.drop_section)
        return {"works": works, "sections": sections}

    def _object(self, user: str) -> dict[str, Any]:
        found = re.search(r"Объект «(.+?)»", user)
        assert found
        obj = found.group(1)
        ids = re.findall(r"^- (w\d+) \|", user, re.MULTILINE)
        types: dict[str, str | None] = {w: self.truth.works[w].type for w in ids}
        if obj in self.wrong and "Твой прежний ответ" not in user:
            types.update(self.wrong[obj])
        return {"works": types, "conditions": dict(self.truth.conditions.get(obj, {}))}

    def complete(self, messages: Sequence[Mapping[str, str]]) -> Completion:
        self.calls.append(messages)
        user = messages[1]["content"]
        if messages[0]["content"] == STRUCTURE_SYSTEM:
            answer = self._structure(user)
        else:
            answer = self._object(user)
        text = json.dumps(answer, ensure_ascii=False)
        return Completion(text, "fake", 10, 5, 0.01, "stop", 1, f"id-{len(self.calls)}", "fp-1")


def _rounds(out: Any) -> list[dict[str, Any]]:
    rounds: list[dict[str, Any]] = json.loads(out.artifacts["rounds.json"])
    return rounds


# --- pipeline -------------------------------------------------------------------------------------


def test_the_pipeline_with_true_answers_scores_perfectly(
    inputs: Inputs, generated: Generated
) -> None:
    client = TruthClient(generated)
    out = PipelineBinding(CFG, client).predict(_task(inputs, generated))
    assert out.problems == ()
    s = score_binding(inputs.rules, generated.truth, out.binding)
    assert s.main.recall == 1.0 and s.main.fp == 0 and s.steps.order_accuracy == 1.0
    assert len(client.calls) == 1 + 5  # the structure, then one call per object
    assert out.cost["calls"] == 6 and out.cost["prompt_tokens"] == 60
    assert {"calls.json", "binding.yaml", "provider.json"} <= set(out.artifacts)
    assert PipelineBinding(CFG, client).params()["prompt_version"] == "pipeline-v1"


def test_every_object_call_sees_only_its_object(inputs: Inputs, generated: Generated) -> None:
    client = TruthClient(generated)
    PipelineBinding(CFG, client).predict(_task(inputs, generated))
    structure, *objects = client.calls
    types = {t.id for t in _task(inputs, generated).knowledge.types}
    assert not [t for t in types if t in structure[1]["content"]]  # works, no knowledge base
    assert len(re.findall(r"^- w\d+ \|", structure[1]["content"], re.MULTILINE)) == len(
        generated.truth.works
    )  # the structure call decides the object of every work
    seen: list[str] = []
    for messages in objects:
        user = messages[1]["content"]
        found = re.search(r"Объект «(.+?)»", user)
        assert found
        ids = re.findall(r"^- (w\d+) \|", user, re.MULTILINE)
        assert {generated.truth.works[w].object for w in ids} == {found.group(1)}
        seen += ids
    assert sorted(seen) == sorted(generated.truth.works)


def test_the_parsers_keep_what_they_can(generated: Generated) -> None:
    w1, w2, w3 = generated.estimate.works[:3]
    text = json.dumps(
        {"works": {w1.id: ROOF1, w2.id: {"object": ROOF1}}, "sections": {"Секция 1": ROOF1}}
    )
    objects, sections, problems = parse_structure(text, [w1, w2, w3])
    assert objects == {w1.id: ROOF1, w2.id: ROOF1} and sections == {}
    assert len(problems) == 2  # w3 has no object, a section is not a list
    _, _, problems = parse_structure("no JSON", [w1])
    assert problems[0].startswith("structure: unreadable answer")


def test_the_object_parser_reads_plain_and_nested_types(generated: Generated) -> None:
    w1, w2, w3 = generated.estimate.works[:3]
    text = json.dumps(
        {
            "works": {w1.id: "ROOF.VAPOR", w2.id: {"type": None}},
            "conditions": {"screed": True, "expansion_joint": "no"},
        }
    )
    types, conditions, problems = parse_object(text, ROOF1, [w1, w2, w3])
    assert types == {w1.id: "ROOF.VAPOR", w2.id: None, w3.id: None}
    assert conditions == {"screed": True}
    assert len(problems) == 2  # w3 has no answer, a condition is not a boolean


# --- agent ----------------------------------------------------------------------------------------


def test_the_agent_stops_when_its_check_finds_nothing(inputs: Inputs, generated: Generated) -> None:
    client = TruthClient(generated)
    out = AgentBinding(CFG, client, inputs.rules).predict(_task(inputs, generated))
    assert len(client.calls) == 6  # every work is in the estimate: nothing is added, no errors
    rounds = _rounds(out)
    assert rounds[0]["errors"] == 0 and rounds[0]["objects"] == []
    assert rounds[-1] == {"round": "final", "errors": 0, "added": 0, "returned": 1}


def test_the_agent_fixes_a_wrong_object_by_its_own_check(
    inputs: Inputs, generated: Generated
) -> None:
    roof = sorted(w for w, b in generated.truth.works.items() if b.object == ROOF1)
    a, b = roof[0], roof[1]
    wrong = {ROOF1: {b: generated.truth.works[a].type or ""}}  # two works of one type
    client = TruthClient(generated, wrong=wrong)
    task = _task(inputs, generated)

    pipeline = PipelineBinding(CFG, TruthClient(generated, wrong=wrong)).predict(task)
    assert score_binding(inputs.rules, generated.truth, pipeline.binding).main.recall < 1.0

    out = AgentBinding(CFG, client, inputs.rules).predict(task)
    s = score_binding(inputs.rules, generated.truth, out.binding)
    assert s.main.recall == 1.0 and s.main.fp == 0
    rounds = _rounds(out)
    assert rounds[0]["errors"] > 0 and rounds[0]["objects"] == [ROOF1]
    revision = client.calls[6][1]["content"]
    assert "Твой прежний ответ" in revision and "две работы одного типа" in revision
    assert len(client.calls) == 7
    assert out.artifacts["rounds.json"] and AgentBinding(CFG, client, inputs.rules).params()[
        "prompt_version"
    ] == ("agent-v1")


class WorseningClient(TruthClient):
    """A model whose every revision of an object breaks more than its first answer did."""

    def __init__(self, generated: Generated, *, worse: Mapping[str, Mapping[str, str]], **kw: Any):
        super().__init__(generated, **kw)
        self.worse = dict(worse)

    def _object(self, user: str) -> dict[str, Any]:
        answer = super()._object(user)
        found = re.search(r"Объект «(.+?)»", user)
        if found and found.group(1) in self.worse and "Твой прежний ответ" in user:
            answer["works"].update(self.worse[found.group(1)])
        return answer


def test_the_agent_returns_its_best_binding_not_its_last(
    inputs: Inputs, generated: Generated
) -> None:
    roof = sorted(w for w, b in generated.truth.works.items() if b.object == ROOF1)
    t = {w: generated.truth.works[w].type or "" for w in roof}
    wrong = {ROOF1: {roof[1]: t[roof[0]]}}  # one pair of works of one type
    worse = {ROOF1: {roof[1]: t[roof[0]], roof[3]: t[roof[2]]}}  # two pairs
    task = _task(inputs, generated)
    draft = PipelineBinding(CFG, TruthClient(generated, wrong=wrong)).predict(task).binding

    client = WorseningClient(generated, wrong=wrong, worse=worse)
    out = AgentBinding(CFG, client, inputs.rules).predict(task)
    rounds = _rounds(out)
    assert [r["errors"] for r in rounds[:-1]] == [1, 2]  # the revision is worse, then it stays
    assert len(client.calls) == 6 + 2
    assert rounds[-1]["returned"] == 1 and rounds[-1]["errors"] == 1
    assert out.binding == draft  # the draft had the fewest problems

    # the rounds run out on a worse answer: it is checked after the loop and not kept
    client = WorseningClient(generated, wrong=wrong, worse=worse)
    out = AgentBinding(CFG, client, inputs.rules, max_rounds=1).predict(task)
    assert len(client.calls) == 6 + 1
    assert _rounds(out)[-1]["returned"] == 1 and out.binding == draft


def test_added_works_are_asked_about_once_and_may_stay() -> None:
    real = load_inputs(  # the real catalog: works with in_estimate false leave the estimate
        FAMILIES,
        ROOT / "data" / "sources.yaml",
        ROOT / "data" / "rules" / "cross_object.yaml",
        CATALOG,
    )
    generated = _generated(real, hide_missing=True)
    client = TruthClient(generated)
    out = AgentBinding(CFG, client, real.rules).predict(_task(real, generated))
    s = score_binding(real.rules, generated.truth, out.binding)
    assert s.main.recall == 1.0 and s.main.fp == 0 and s.added.fp == 0
    rounds = _rounds(out)
    assert rounds[0]["added"] > 0 and len(rounds[0]["objects"]) == 5
    assert rounds[0]["changed_works"] == 0  # the true answer stays: the agent stops
    assert len(client.calls) == 6 + 5
    assert "Это может быть верно" in client.calls[6][1]["content"]


def test_a_structure_problem_redoes_the_structure(inputs: Inputs, generated: Generated) -> None:
    client = TruthClient(generated, drop_section="Секция 2")
    out = AgentBinding(CFG, client, inputs.rules).predict(_task(inputs, generated))
    s = score_binding(inputs.rules, generated.truth, out.binding)
    assert s.main.recall == 1.0 and s.steps.order_accuracy == 1.0
    rounds = _rounds(out)
    assert any(r.startswith("object_without_section") for r in rounds[0]["structure"])
    structure_calls = [m for m in client.calls if m[0]["content"] == STRUCTURE_SYSTEM]
    assert len(structure_calls) == 2 and "Твой прежний ответ" in structure_calls[1][1]["content"]


def test_the_agent_moves_a_single_work_back(inputs: Inputs, generated: Generated) -> None:
    floor = "Секция 2 / Этаж 1"
    w = next(
        w
        for w in generated.estimate.works
        if generated.truth.works[w.id].object == "Секция 2 / Кровля"
    )
    task = _task(inputs, generated)
    pipeline = PipelineBinding(CFG, TruthClient(generated, move={w.id: floor})).predict(task)
    assert pipeline.binding.works[w.id].object == floor  # one work of a node, not the node
    assert score_binding(inputs.rules, generated.truth, pipeline.binding).steps.object_accuracy < 1

    client = TruthClient(generated, move={w.id: floor})
    out = AgentBinding(CFG, client, inputs.rules).predict(task)
    assert out.binding.works[w.id].object == "Секция 2 / Кровля"
    s = score_binding(inputs.rules, generated.truth, out.binding)
    assert s.main.recall == 1.0 and s.main.fp == 0 and s.steps.object_accuracy == 1.0
    assert any(r.startswith("mixed_families") for r in _rounds(out)[0]["structure"])
    revision = [m for m in client.calls if m[0]["content"] == STRUCTURE_SYSTEM][1][1]["content"]
    assert f"- {w.id} | {w.name}" in revision and f"объект: {floor}" in revision


# --- runner ---------------------------------------------------------------------------------------


def test_the_runner_builds_both_methods(inputs: Inputs, tmp_path: Path) -> None:
    settings = Settings(
        mlflow_tracking_uri=f"sqlite:///{tmp_path / 'mlflow.db'}",
        results_dir=tmp_path / "results",
        model_api_key=SecretStr("test"),
    )
    pipeline = build_method(SweepConfig("t", "pipeline", (S2,), (1,)), settings)
    assert isinstance(pipeline, PipelineBinding) and pipeline.name == "pipeline"
    cfg = SweepConfig("t", "agent", (S2,), (1,), max_rounds=2)
    agent = build_method(cfg, settings, inputs)
    assert isinstance(agent, AgentBinding) and agent.params()["max_rounds"] == 2
    with pytest.raises(ValueError):
        build_method(cfg, settings)  # the agent needs the rule base
    sweep = SweepConfig.from_yaml(ROOT / "configs" / "sweep_binding_agent.yaml")
    assert sweep.method == "agent" and sweep.max_rounds == 3
