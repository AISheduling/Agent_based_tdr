"""Rule base and `apply()` (ADR 0002): the true binding reproduces the assembled reference,
missing works are added, binding problems are reported without the reference."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path
from typing import Any

import pytest

from nir_project.project import (
    Applied,
    Binding,
    Project,
    RuleBase,
    WorkBinding,
    added_id,
    apply,
    build_project,
    load_config,
    load_families,
    load_rule_base,
    object_of,
    parse_cross_rules,
    true_binding,
)
from nir_project.verifier import Edge, transitive_closure, verify_graph

ROOT = Path(__file__).resolve().parents[1]
FAMILIES = ROOT / "data" / "families"
SOURCES = ROOT / "data" / "sources.yaml"
CROSS_RULES = ROOT / "data" / "rules" / "cross_object.yaml"
S2 = ROOT / "configs" / "projects" / "s2.yaml"

Pairs = set[tuple[str, str]]


@pytest.fixture(scope="module")
def families() -> dict[str, Any]:
    return load_families(FAMILIES, SOURCES)


@pytest.fixture(scope="module")
def rules(families: dict[str, Any]) -> RuleBase:
    base, report = load_rule_base(families, CROSS_RULES)
    assert report.ok, report.errors
    return base


@pytest.fixture(scope="module")
def s2(families: dict[str, Any]) -> Project:
    return build_project(load_config(S2), families)


@pytest.fixture(scope="module")
def truth(s2: Project) -> Binding:
    return true_binding(s2)


def _key(e: Edge) -> tuple[Any, ...]:
    return (e.src, e.dst, e.type, e.status, e.basis, e.sources)


def _closure(applied: Applied) -> Pairs:
    return transitive_closure((e.src, e.dst) for e in applied.edges if e.type == "mandatory")


def _estimate_pairs(applied: Applied) -> Pairs:
    works = set(applied.works)
    return {p for p in _closure(applied) if p[0] in works and p[1] in works}


def _with_work(binding: Binding, work: str, wb: WorkBinding | None) -> Binding:
    works = dict(binding.works)
    if wb is None:
        del works[work]
    else:
        works[work] = wb
    return replace(binding, works=works)


def _with_conditions(binding: Binding, obj: str, **params: bool) -> Binding:
    conditions = {k: dict(v) for k, v in binding.conditions.items()}
    conditions[obj] = {**conditions.get(obj, {}), **params}
    return replace(binding, conditions=conditions)


# --- cross-object rules ---------------------------------------------------------------------------


def test_cross_rules_are_composed_from_the_interfaces(rules: RuleBase) -> None:
    by_id = {r.id: r for r in rules.cross_rules}
    assert sorted(by_id) == ["L-R01", "L-R02", "L-R03", "L-R04", "L-R05"]
    floor = by_id["L-R01"]
    assert (floor.src, floor.dst, floor.composed_of) == (
        "SLAB.STRENGTH_LOAD",
        "FLR.AXES",
        ("F1-X08", "F1-X01"),
    )
    assert floor.status == "source_checked"
    assert floor.basis == ("object_state",)
    roof = by_id["L-R04"]
    assert roof.status == "expert_needed"  # the joint itself is an expert claim
    assert {s.source for s in roof.sources} == {"SRC.SP435", "SRC.TTK_ROOF_2001", "SRC.EXPERT"}


@pytest.mark.parametrize(
    ("change", "code"),
    [
        ({"id": "X-01"}, "cross_id"),
        ({"composed_of": ["F1-X08", "F9-X01"]}, "cross_parts"),
        ({"composed_of": ["F1-X01", "F1-X08"]}, "cross_parts"),  # input and output swapped
        ({"to": "FLR.LEVEL"}, "cross_parts"),  # the input part leads to FLR.AXES
        ({"scope": "same_object"}, "invalid_scope"),
        ({"type": "conditional"}, "invalid_type"),
        ({"sources": [{"source": "SRC.EXPERT"}]}, "expert_unconfirmed"),
        ({"sources": [{"source": "SRC.NOPE"}], "status": "needs_check"}, "unknown_source"),
    ],
)
def test_a_broken_cross_rule_is_reported_and_left_out(
    families: dict[str, Any], change: dict[str, Any], code: str
) -> None:
    rule = {
        "id": "L-R01",
        "from": "SLAB.STRENGTH_LOAD",
        "to": "FLR.AXES",
        "type": "mandatory",
        "scope": "object_above",
        "composed_of": ["F1-X08", "F1-X01"],
    }
    parsed, report = parse_cross_rules({"rules": [{**rule, **change}]}, families)
    assert parsed == ()
    assert code in report.codes("error")


# --- the true binding -----------------------------------------------------------------------------


def test_true_binding_reproduces_the_assembled_reference(
    rules: RuleBase, s2: Project, truth: Binding
) -> None:
    applied = apply(rules, truth)
    assert applied.report.ok, applied.report.errors
    assert applied.added == () and applied.without_rules == ()
    reference = s2.reference_graph()
    graph = applied.graph()
    assert graph.operations == reference.operations
    assert sorted(map(_key, graph.edges)) == sorted(map(_key, reference.edges))
    assert len(graph.edges) == 180 + 7


def test_true_binding_scores_perfectly(rules: RuleBase, s2: Project, truth: Binding) -> None:
    metrics = verify_graph(s2.reference_graph(), apply(rules, truth).graph()).metrics
    assert metrics.fn == 0 and metrics.fp == 0 and metrics.recall == 1.0


def test_unknown_pairs_of_the_method_never_count_as_false(
    rules: RuleBase, s2: Project, truth: Binding
) -> None:
    pair = ("S1.R/ROOF.VAPOR", "S2.R/ROOF.VAPOR")  # independent sections
    applied = apply(rules, replace(truth, unknown_pairs=(pair,)))
    assert applied.report.ok
    assert [(e.src, e.dst) for e in applied.graph().edges if e.type == "unknown"] == [pair]
    metrics = verify_graph(s2.reference_graph(), applied.graph()).metrics
    assert metrics.fp == 0 and metrics.unknown_pairs == 1


def test_an_unknown_pair_outside_the_estimate_is_reported(rules: RuleBase, truth: Binding) -> None:
    applied = apply(rules, replace(truth, unknown_pairs=(("S1.R/ROOF.VAPOR", "w999"),)))
    assert "unknown_pair" in applied.report.codes("error")
    assert applied.unknown_pairs == ()


def test_edges_name_their_rule_and_node(rules: RuleBase, truth: Binding) -> None:
    edges = apply(rules, truth).edges
    inner = next(e for e in edges if (e.src, e.dst) == ("S1.R/ROOF.VAPOR", "S1.R/ROOF.INSUL"))
    assert (inner.rule, inner.node) == ("F2-R06", "S1.R")
    cross = next(e for e in edges if e.dst == "S1.F2/FLR.AXES" and e.rule.startswith("L-"))
    assert (cross.src, cross.rule, cross.node) == ("S1.F1/SLAB.STRENGTH_LOAD", "L-R01", "S1")


def test_sections_stay_independent(rules: RuleBase, truth: Binding) -> None:
    applied = apply(rules, truth)
    section = {obj: s for s, objs in truth.sections.items() for obj in objs}
    assert not [
        p for p in _closure(applied) if section[object_of(p[0])] != section[object_of(p[1])]
    ]


# --- works not in the estimate --------------------------------------------------------------------

ACCEPT = "S1.R/ROOF.INSUL_ACCEPT"


def test_a_work_missing_from_the_estimate_is_added_and_the_order_kept(
    rules: RuleBase, truth: Binding
) -> None:
    full = apply(rules, truth)
    applied = apply(rules, _with_work(truth, ACCEPT, None))
    assert [w.id for w in applied.added] == [added_id("S1.R", "ROOF.INSUL_ACCEPT")]
    accept = applied.added[0]
    assert accept.kind == "control"
    # where the planner puts it: after the insulation, before what the acceptance opens
    assert accept.after == ("S1.R/ROOF.INSUL",)
    assert accept.before == ("S1.R/ROOF.BASE_CHECK", "S1.R/ROOF.SCREED", "S1.R/ROOF.UPSTANDS")
    assert ("S1.R/ROOF.INSUL", "S1.R/ROOF.SCREED") in _estimate_pairs(applied)
    # the order between the estimate works is the one of the full reference
    kept = {p for p in _estimate_pairs(full) if ACCEPT not in p}
    assert _estimate_pairs(applied) == kept


def test_a_work_left_without_type_gets_no_edges_and_its_type_is_added(
    rules: RuleBase, truth: Binding
) -> None:
    applied = apply(rules, _with_work(truth, ACCEPT, WorkBinding(None, "S1.R")))
    assert applied.report.ok
    assert applied.without_rules == (ACCEPT,)
    assert not [e for e in applied.edges if ACCEPT in (e.src, e.dst)]
    assert [w.id for w in applied.added] == [added_id("S1.R", "ROOF.INSUL_ACCEPT")]


def test_a_wrong_yes_condition_adds_works_but_keeps_the_order(
    rules: RuleBase, truth: Binding
) -> None:
    applied = apply(rules, _with_conditions(truth, "S2.R", screed=True))
    assert sorted(w.type for w in applied.added) == [
        "ROOF.SCREED",
        "ROOF.SCREED_JOINTS",
        "ROOF.SCREED_READY",
    ]
    assert _estimate_pairs(applied) == _estimate_pairs(apply(rules, truth))


# --- binding problems found without the reference -------------------------------------------------


def test_a_type_outside_the_instance_is_reported(rules: RuleBase, truth: Binding) -> None:
    applied = apply(rules, _with_conditions(truth, "S1.R", screed=False))
    assert "type_not_in_instance" in applied.report.codes("error")
    assert "S1.R/ROOF.SCREED" in applied.without_rules


@pytest.mark.parametrize(
    ("work", "wb", "code"),
    [
        ("S1.R/ROOF.VAPOR", WorkBinding("ROOF.INSUL", "S1.R"), "duplicate_type"),
        ("S1.R/ROOF.VAPOR", WorkBinding("WALL.CONCRETE", "S1.R"), "mixed_families"),
        ("S1.R/ROOF.VAPOR", WorkBinding("ROOF.NOPE", "S1.R"), "unknown_type"),
        ("S1.R/ROOF.VAPOR", WorkBinding("ROOF.VAPOR", "S9.R"), "object_without_section"),
    ],
)
def test_a_wrong_work_binding_is_reported(
    rules: RuleBase, truth: Binding, work: str, wb: WorkBinding, code: str
) -> None:
    applied = apply(rules, _with_work(truth, work, wb))
    assert code in applied.report.codes("error")
    assert work in applied.without_rules


def test_an_unknown_condition_is_reported(rules: RuleBase, truth: Binding) -> None:
    applied = apply(rules, _with_conditions(truth, "S1.R", skreed=True))
    assert "unknown_parameter" in applied.report.codes("error")


def test_a_wrong_order_of_floors_moves_the_cross_edges(rules: RuleBase, truth: Binding) -> None:
    sections = dict(truth.sections)
    sections["S1"] = ("S1.F2", "S1.F1", "S1.R")
    applied = apply(rules, replace(truth, sections=sections))
    cross = {(e.src, e.dst) for e in applied.edges if e.rule.startswith("L-")}
    assert ("S1.F2/SLAB.STRENGTH_LOAD", "S1.F1/FLR.AXES") in cross
    assert ("S1.F1/SLAB.STRENGTH_LOAD", "S1.R/ROOF.PREP_ACCEPT") in cross
    assert ("S1.F1/SLAB.STRENGTH_LOAD", "S1.F2/FLR.AXES") not in cross
