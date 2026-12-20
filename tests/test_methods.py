"""Binding methods on the estimate (ADR 0002, «Лестница методов»): what a method sees, the
classical baseline, L1 with a fake client, and the runner without network."""

from __future__ import annotations

import copy
import json
from collections.abc import Mapping, Sequence
from dataclasses import fields, replace
from pathlib import Path
from typing import Any

import mlflow
import pytest

from nir_project.baselines.llm import Completion, LLMConfig
from nir_project.config import Settings
from nir_project.methods.lexical import VERSION, LexicalBinding, lemmas, stems
from nir_project.methods.llm_binding import LLMBinding, build_messages, parse_binding
from nir_project.methods.runner import (
    ORACLE,
    Inputs,
    Oracle,
    SweepConfig,
    build_method,
    iter_jobs,
    load_inputs,
    run_sweep,
    summarize,
    write_results,
)
from nir_project.methods.task import BindingOutput, BindingTask, binding_dict, build_knowledge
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
LEXICAL_SWEEP = ROOT / "configs" / "sweep_binding_lexical.yaml"


@pytest.fixture(scope="module")
def inputs(blank_catalog_raw: dict[str, Any]) -> Inputs:
    """The real rule base with the blank catalog: works carry canonical names."""
    real = load_inputs(
        FAMILIES,
        ROOT / "data" / "sources.yaml",
        ROOT / "data" / "rules" / "cross_object.yaml",
        CATALOG,
    )
    return replace(real, catalog=parse_catalog(blank_catalog_raw, real.rules.families)[0])


@pytest.fixture(scope="module")
def generated(inputs: Inputs) -> Generated:
    project = build_project(load_config(S2), inputs.rules.families)
    return generate_estimate(project, inputs.catalog, EstimateSettings(seed=1))


@pytest.fixture(scope="module")
def task(inputs: Inputs, generated: Generated) -> BindingTask:
    return BindingTask(generated.estimate, build_knowledge(inputs.rules, FAMILIES), seed=1)


@pytest.fixture
def settings(tmp_path: Path) -> Settings:
    return Settings(
        mlflow_tracking_uri=f"sqlite:///{tmp_path / 'mlflow.db'}", results_dir=tmp_path / "results"
    )


# --- what a method sees ---------------------------------------------------------------------------


def test_the_knowledge_base_has_types_parameters_and_rules(task: BindingTask) -> None:
    k = task.knowledge
    assert len(k.types) == 62 and len(k.rules) == 45 + 31 + 5
    screed = next(p for p in k.parameters if p.name == "screed")
    assert set(screed.types) == {"ROOF.SCREED", "ROOF.SCREED_READY", "ROOF.SCREED_JOINTS"}
    assert {f.name for f in fields(k.types[0])} == {"id", "name", "kind", "family"}


def test_the_task_does_not_carry_the_truth(task: BindingTask) -> None:
    assert {f.name for f in fields(task)} == {"estimate", "knowledge", "seed"}
    assert {f.name for f in fields(task.estimate.works[0])} == {"id", "name", "path"}


# --- classical baseline ---------------------------------------------------------------------------


def test_stems_cut_words_and_drop_short_ones() -> None:
    assert stems("Устройство пароизоляции в 1 слой", 5) == ["устро", "парои", "слой"]


def test_lemmas_meet_whatever_case_the_word_is_in() -> None:
    assert lemmas("Установка каркасов и сеток в стенах") == [
        "установка",
        "каркас",
        "сетка",
        "стена",
    ]
    assert lemmas("Бетонирование стен") == ["бетонирование", "стена"]


def test_the_lexical_baseline_logs_how_it_normalises_words() -> None:
    assert LexicalBinding().params() == {"version": VERSION, "normalize": "lemma"}
    prefix = LexicalBinding(normalize="prefix", stem_length=4).params()
    assert prefix["normalize"] == "prefix" and prefix["stem_length"] == 4
    with pytest.raises(ValueError):
        LexicalBinding(normalize="stem")


def test_on_canonical_names_the_lexical_baseline_is_perfect(
    inputs: Inputs, generated: Generated, task: BindingTask
) -> None:
    # a sanity check, not a measurement: canonical names are the type descriptions themselves
    out = LexicalBinding().predict(task)
    s = score_binding(inputs.rules, generated.truth, out.binding)
    assert s.main.recall == 1.0 and s.main.fp == 0 and s.edits == 0


def test_the_lexical_baseline_orders_objects_and_reads_conditions(task: BindingTask) -> None:
    b = LexicalBinding().predict(task).binding
    assert b.sections["Секция 1"] == ("Секция 1 / Этаж 1", "Секция 1 / Этаж 2", "Секция 1 / Кровля")
    assert b.conditions["Секция 1 / Кровля"]["screed"] is True
    assert b.conditions["Секция 2 / Кровля"]["screed"] is False


def test_the_lexical_baseline_reads_objects_with_and_without_zone_nodes(inputs: Inputs) -> None:
    project = build_project(load_config(S2), inputs.rules.families)
    knowledge = build_knowledge(inputs.rules, FAMILIES)
    objects = []
    for zone_nodes in (False, True):
        g = generate_estimate(
            project, inputs.catalog, EstimateSettings(seed=2, zone_nodes=zone_nodes)
        )
        b = LexicalBinding().predict(BindingTask(g.estimate, knowledge)).binding
        objects.append({w: wb.object for w, wb in b.works.items()})
        assert objects[-1] == {w: wb.object for w, wb in g.truth.works.items()}
    assert objects[0] == objects[1]


def test_a_sweep_config_can_ask_for_zone_nodes(tmp_path: Path) -> None:
    config = tmp_path / "sweep.yaml"
    config.write_text(
        "name: t\nmethod: lexical\nprojects: [configs/projects/s2.yaml]\nseeds: [1]\n"
        "zone_nodes: true\n",
        encoding="utf-8",
    )
    assert SweepConfig.from_yaml(config).zone_nodes is True
    assert SweepConfig.from_yaml(LEXICAL_SWEEP).zone_nodes is None


def test_the_object_family_resolves_an_ambiguous_name(
    inputs: Inputs, blank_catalog_raw: dict[str, Any]
) -> None:
    data = copy.deepcopy(blank_catalog_raw)
    shared = {"name": "Очистка основания", "source": "SRC.TTK_ROOF_2001", "locator": "п. 2.1"}
    for e in data["types"]:
        if e["type"] in ("FLR.BASE_CLEAN", "ROOF.BASE_CLEAN"):
            e["names"] = [shared]
    catalog = parse_catalog(data, inputs.rules.families)[0]
    project = build_project(load_config(S2), inputs.rules.families)
    g = generate_estimate(project, catalog, EstimateSettings(seed=4))
    out = LexicalBinding().predict(BindingTask(g.estimate, build_knowledge(inputs.rules, FAMILIES)))
    for w, truth in g.truth.works.items():
        if truth.type in ("FLR.BASE_CLEAN", "ROOF.BASE_CLEAN"):
            assert out.binding.works[w].type == truth.type


# --- L1 -------------------------------------------------------------------------------------------


class FakeClient:
    def __init__(self, text: str) -> None:
        self.text = text
        self.calls: list[Sequence[Mapping[str, str]]] = []

    def complete(self, messages: Sequence[Mapping[str, str]]) -> Completion:
        self.calls.append(messages)
        return Completion(self.text, "fake", 100, 50, 0.1, "stop", 1, "id-1", "fp-1")


def test_l1_with_a_perfect_answer_scores_perfectly(
    inputs: Inputs, generated: Generated, task: BindingTask
) -> None:
    answer = json.dumps(binding_dict(generated.truth), ensure_ascii=False)
    method = LLMBinding(LLMConfig(name="llm-binding"), FakeClient(f"```json\n{answer}\n```"))
    out = method.predict(task)
    assert out.problems == ()
    s = score_binding(inputs.rules, generated.truth, out.binding)
    assert s.main.recall == 1.0 and s.main.fp == 0
    assert out.cost["prompt_tokens"] == 100
    assert {"prompt.json", "raw.txt", "binding.yaml", "provider.json"} <= set(out.artifacts)
    assert method.params()["prompt_version"] == "l1-binding-v1"


def test_the_prompt_gives_the_estimate_but_not_the_truth(
    generated: Generated, task: BindingTask
) -> None:
    user = build_messages(task)[1]["content"]
    estimate_lines = [line for line in user.splitlines() if line.startswith("- w")]
    assert len(estimate_lines) == len(generated.estimate.works)
    types = {b.type for b in generated.truth.works.values() if b.type}
    assert not [line for line in estimate_lines if any(t in line for t in types)]
    assert "F2-R06: ROOF.VAPOR -> ROOF.INSUL" in user  # the rules are part of the knowledge base


def test_the_parser_keeps_what_it_can_and_lists_the_rest(generated: Generated) -> None:
    w1, w2 = generated.estimate.works[0].id, generated.estimate.works[1].id
    text = json.dumps(
        {
            "works": {w1: {"type": "ROOF.NOPE", "object": "Секция 1 / Кровля"}, "w999": {}},
            "sections": {"Секция 1": "not a list"},
            "conditions": {"Секция 1 / Кровля": {"screed": "yes", "expansion_joint": False}},
            "unknown_pairs": [[w1, w2], ["only one"]],
        }
    )
    binding, problems = parse_binding(text, generated.estimate)
    assert binding.works[w1].type == "ROOF.NOPE"  # kept: apply() reports unknown types
    assert binding.works[w2].type is None and binding.works[w2].object == ""
    assert binding.conditions["Секция 1 / Кровля"] == {"expansion_joint": False}
    assert binding.unknown_pairs == ((w1, w2),)
    assert len(problems) >= 5


def test_an_unreadable_answer_gives_an_empty_binding(generated: Generated) -> None:
    binding, problems = parse_binding("sorry, no JSON", generated.estimate)
    assert all(b.type is None for b in binding.works.values())
    assert problems[0].startswith("unreadable answer")


# --- runner ---------------------------------------------------------------------------------------


def test_the_sweep_config_reads_the_committed_file() -> None:
    cfg = SweepConfig.from_yaml(LEXICAL_SWEEP)
    assert cfg.method == "lexical" and cfg.seeds == (1, 2, 3, 4, 5)


def test_jobs_cover_every_project_and_seed(inputs: Inputs) -> None:
    cfg = SweepConfig("t", "lexical", (S2,), (1, 2))
    jobs = list(iter_jobs(cfg, inputs))
    assert [(j.project, j.seed) for j in jobs] == [("s2", 1), ("s2", 2)]
    assert jobs[0].non_relations  # confirmed independences, renamed to estimate works


def test_the_sweep_scores_the_oracle_and_the_lexical_baseline(
    inputs: Inputs, settings: Settings, tmp_path: Path
) -> None:
    for method in (Oracle(), LexicalBinding()):
        cfg = SweepConfig("t", method.name, (S2,), (1, 2))
        parent, items = run_sweep(cfg, method, inputs, settings, LEXICAL_SWEEP, log=lambda _: None)
        assert all(i.metrics["main_recall"] == 1.0 and not i.error for i in items)
        runs = mlflow.search_runs(
            experiment_names=[settings.mlflow_experiment_name],
            filter_string=f"tags.mlflow.parentRunId = '{parent}'",
            output_format="list",
        )
        assert len(runs) == 2
        assert runs[0].data.tags["model_family"] == method.model_family
    write_results(
        tmp_path / "out",
        items,
        summarize(items),
        commit="abc",
        config_path=LEXICAL_SWEEP,
        parent_run_id=parent,
    )
    rows = (tmp_path / "out" / "items.csv").read_text(encoding="utf-8").splitlines()
    assert rows[0].startswith("commit,config,project,seed,run_id")
    assert items[0].run_id in rows[1]


class Broken:
    name = "broken"
    model_family = "test"

    def params(self) -> Mapping[str, Any]:
        return {}

    def predict(self, task: BindingTask) -> BindingOutput:
        raise RuntimeError("provider down")


def test_a_failed_item_does_not_stop_the_sweep(inputs: Inputs, settings: Settings) -> None:
    cfg = SweepConfig("t", "broken", (S2,), (1, 2))
    _, items = run_sweep(cfg, Broken(), inputs, settings, LEXICAL_SWEEP, log=lambda _: None)
    assert [i.error for i in items] == ["RuntimeError: provider down"] * 2
    assert summarize(items)[0]["failed"] == 2


def test_the_llm_method_needs_a_key(settings: Settings) -> None:
    cfg = SweepConfig("t", "llm-binding", (S2,), (1,))
    without_key = settings.model_copy(update={"model_api_key": None})  # .env may hold a real one
    with pytest.raises(SystemExit):
        build_method(cfg, without_key)
    assert build_method(SweepConfig("t", ORACLE, (S2,), (1,)), settings).name == ORACLE
