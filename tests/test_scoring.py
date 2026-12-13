"""Scores of a binding against the true binding of an estimate (ADR 0002, «Метрики»): the truth
scores perfectly, and every kind of binding error shows in its own score."""

from __future__ import annotations

import copy
from dataclasses import replace
from pathlib import Path
from typing import Any

import pytest

from nir_project.project import (
    Binding,
    EstimateSettings,
    Generated,
    RuleBase,
    WorkBinding,
    build_project,
    generate_estimate,
    load_config,
    load_families,
    load_rule_base,
    parse_catalog,
)
from nir_project.project.scoring import EstimateScore, score_binding
from nir_project.verifier import Edge, Graph, compute_metrics

ROOT = Path(__file__).resolve().parents[1]
FAMILIES = ROOT / "data" / "families"
SOURCES = ROOT / "data" / "sources.yaml"
CROSS_RULES = ROOT / "data" / "rules" / "cross_object.yaml"
CATALOG = ROOT / "data" / "catalog" / "estimate_names.yaml"
S2 = ROOT / "configs" / "projects" / "s2.yaml"
ROOF1 = "Секция 1 / Кровля"
ROOF2 = "Секция 2 / Кровля"


@pytest.fixture(scope="module")
def families() -> dict[str, Any]:
    return load_families(FAMILIES, SOURCES)


@pytest.fixture(scope="module")
def rules(families: dict[str, Any]) -> RuleBase:
    return load_rule_base(families, CROSS_RULES)[0]


@pytest.fixture(scope="module")
def generated(families: dict[str, Any], blank_catalog_raw: dict[str, Any]) -> Generated:
    catalog = parse_catalog(blank_catalog_raw, families)[0]
    project = build_project(load_config(S2), families)
    return generate_estimate(project, catalog, EstimateSettings(seed=1))


def _work(g: Generated, type_: str, obj: str) -> str:
    return next(w for w, b in g.truth.works.items() if b.type == type_ and b.object == obj)


def _rebind(truth: Binding, work: str, wb: WorkBinding) -> Binding:
    works = dict(truth.works)
    works[work] = wb
    return replace(truth, works=works)


def _score(rules: RuleBase, g: Generated, predicted: Binding) -> EstimateScore:
    return score_binding(rules, g.truth, predicted)


def test_the_truth_scores_perfectly(rules: RuleBase, generated: Generated) -> None:
    s = _score(rules, generated, generated.truth)
    assert (s.main.tp, s.main.fp, s.main.fn) == (2046, 0, 0)
    assert s.main.masked_pairs == 5150 - 2046  # the unconfirmed part of the s2 reference
    assert (s.cross.tp, s.cross.fp, s.cross.fn) == (648, 0, 0)
    assert len(s.cross_found) == 7 and not s.cross_missed and not s.cross_false
    assert (s.added.tp, s.added.fp, s.added.fn) == (0, 0, 0)
    assert s.edits == 0 and s.binding_issues == 0
    assert s.steps.type_accuracy == s.steps.object_accuracy == 1.0
    assert s.steps.order_accuracy == s.steps.condition_accuracy == 1.0


def test_a_work_on_the_wrong_object_gives_false_cross_object_pairs(
    rules: RuleBase, generated: Generated
) -> None:
    w = _work(generated, "ROOF.VAPOR", ROOF1)
    s = _score(rules, generated, _rebind(generated.truth, w, WorkBinding("ROOF.VAPOR", ROOF2)))
    assert s.cross.fp > 0 and s.cross.fp <= s.main.fp
    assert s.cross_false  # direct edges from section 2 to the moved work
    assert s.binding_issues == 1  # two vapour barriers on the second roof
    assert s.added.fp_in_estimate == 1  # the first roof gets its vapour barrier added back
    assert s.steps.object_accuracy < 1.0
    assert s.steps.substituted["objects"].fp == 0 and s.steps.substituted["objects"].recall == 1.0
    assert s.edits > 0


def test_an_unrecognised_work_is_added_back_and_the_types_step_explains_it(
    rules: RuleBase, generated: Generated
) -> None:
    w = _work(generated, "ROOF.INSUL_ACCEPT", ROOF1)
    s = _score(rules, generated, _rebind(generated.truth, w, WorkBinding(None, ROOF1)))
    # the work `apply()` adds in its place is not scored a second time
    assert s.main.fn > 0 and s.main.fp == 0
    assert s.main_estimate.fn > 0 and s.main_estimate.fp == 0
    assert (s.added.fp, s.added.fp_in_estimate) == (1, 1)
    assert s.steps.type_accuracy < 1.0
    assert s.steps.substituted["types"].recall == 1.0


def test_a_wrong_yes_condition_shows_only_in_the_added_works(
    rules: RuleBase, generated: Generated
) -> None:
    conditions = {o: dict(p) for o, p in generated.truth.conditions.items()}
    conditions[ROOF2]["screed"] = True
    s = _score(rules, generated, replace(generated.truth, conditions=conditions))
    # the order is unchanged: the three extra screed works show only in the added works
    assert (s.main.fp, s.main.fn) == (0, 0)
    assert (s.main_estimate.fp, s.main_estimate.fn) == (0, 0)
    assert (s.added.fp, s.added.fp_not_on_object) == (3, 3)  # three screed works on that roof
    assert s.steps.condition_accuracy < 1.0
    assert s.steps.substituted["conditions"].fp == 0


def test_a_wrong_order_of_floors_moves_the_direct_cross_edges(
    rules: RuleBase, generated: Generated
) -> None:
    sections = dict(generated.truth.sections)
    sections["Секция 1"] = ("Секция 1 / Этаж 2", "Секция 1 / Этаж 1", ROOF1)
    s = _score(rules, generated, replace(generated.truth, sections=sections))
    assert s.cross_missed and s.cross_false
    assert s.steps.order_accuracy == 0.5
    assert s.steps.substituted["objects"].recall == 1.0


def test_unknown_pairs_are_reported_apart(rules: RuleBase, generated: Generated) -> None:
    a = _work(generated, "ROOF.VAPOR", ROOF1)
    b = _work(generated, "ROOF.VAPOR", ROOF2)
    s = _score(rules, generated, replace(generated.truth, unknown_pairs=((a, b),)))
    assert s.main.fp == 0 and s.main.unknown_pairs == 1
    assert s.cross.unknown_pairs == 1


def test_works_missing_from_the_estimate_are_added_back(
    rules: RuleBase, families: dict[str, Any], blank_catalog_raw: dict[str, Any]
) -> None:
    data = copy.deepcopy(blank_catalog_raw)
    next(e for e in data["types"] if e["type"] == "ROOF.INSUL_ACCEPT")["in_estimate"] = False
    catalog = parse_catalog(data, families)[0]
    project = build_project(load_config(S2), families)
    g = generate_estimate(project, catalog, EstimateSettings(seed=2, hide_missing=True))
    s = score_binding(rules, g.truth, g.truth)
    assert (s.added.tp, s.added.fp, s.added.fn) == (2, 0, 0)
    assert s.main.fp == 0 and s.main.fn == 0
    # the pairs through the hidden works stay in the main score
    assert s.main.tp == 2046 and s.main_estimate.tp < s.main.tp


def test_flat_numbers_cover_every_part(rules: RuleBase, generated: Generated) -> None:
    flat = _score(rules, generated, generated.truth).flat()
    for key in ("main_recall", "main_estimate_recall", "cross_fp", "added_fp", "edits"):
        assert key in flat
    assert flat["step_true_objects_recall"] == 1.0


def test_scope_keeps_the_closure_of_the_whole_graph() -> None:
    # a -> b -> c with b on another object: the pair (a, c) is inside one object
    ref = Graph(frozenset("abc"), (Edge("a", "b"), Edge("b", "c")))
    ans = Graph(frozenset("abc"), (Edge("a", "b"), Edge("b", "c")))
    side = {"a": 1, "b": 2, "c": 1}
    m = compute_metrics(ref, ans, scope=lambda p: side[p[0]] != side[p[1]])
    assert (m.tp, m.fp, m.fn) == (2, 0, 0)  # (a, b) and (b, c); (a, c) is out of scope
