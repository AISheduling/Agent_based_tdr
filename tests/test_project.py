"""Multi-object project: assembly from the real corpus, composed reference, config errors."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest
import yaml

from nir_project.project import (
    Project,
    build_project,
    check_project,
    load_config,
    load_families,
    object_of,
)
from nir_project.project.__main__ import main
from nir_project.project.building import _weaker_status
from nir_project.verifier import FormatError, transitive_closure

ROOT = Path(__file__).resolve().parents[1]
FAMILIES = ROOT / "data" / "families"
SOURCES = ROOT / "data" / "sources.yaml"
S2 = ROOT / "configs" / "projects" / "s2.yaml"


@pytest.fixture(scope="module")
def families() -> dict[str, Any]:
    return load_families(FAMILIES, SOURCES)


@pytest.fixture(scope="module")
def s2(families: dict[str, Any]) -> Project:
    return build_project(load_config(S2), families)


def _closure(project: Project) -> set[tuple[str, str]]:
    graph = project.reference_graph()
    return transitive_closure((e.src, e.dst) for e in graph.edges if e.type == "mandatory")


def test_objects_follow_the_config(s2: Project) -> None:
    assert [o.id for o in s2.objects] == ["S1.F1", "S1.F2", "S1.R", "S2.F1", "S2.R"]
    roofs = {o.id: dict(o.instance.params) for o in s2.objects if o.level is None}
    assert roofs["S1.R"]["screed"] is True
    assert roofs["S2.R"]["screed"] is False
    sizes = {o.id: len(o.instance.operations) for o in s2.objects}
    assert len(s2.operations) == sum(sizes.values())
    assert sizes["S1.R"] > sizes["S2.R"]  # the screed works are only in the first roof


def test_operations_carry_their_object_and_path(s2: Project) -> None:
    op = next(o for o in s2.operations if o.id == "S1.F2/WALL.CONCRETE")
    assert op.object == "S1.F2" == object_of(op.id)
    assert op.path == ("Секция 1", "Этаж 2", "Стены")
    assert next(o for o in s2.operations if o.id == "S2.R/ROOF.VAPOR").path[:2] == (
        "Секция 2",
        "Кровля",
    )


def test_cross_relations_join_the_interfaces(s2: Project) -> None:
    pairs = {(r.src, r.dst) for r in s2.cross_relations}
    assert pairs == {
        ("S1.F1/SLAB.STRENGTH_LOAD", "S1.F2/FLR.AXES"),
        ("S1.F1/SLAB.STRENGTH_LOAD", "S1.F2/FLR.LEVEL"),
        ("S1.F1/SLAB.STRENGTH_LOAD", "S1.F2/FLR.BASE_CLEAN"),
        ("S1.F2/SLAB.STRENGTH_LOAD", "S1.R/ROOF.PREP_ACCEPT"),
        ("S1.F2/SLAB.STRENGTH_LOAD", "S1.R/ROOF.LEVEL"),
        ("S2.F1/SLAB.STRENGTH_LOAD", "S2.R/ROOF.PREP_ACCEPT"),
        ("S2.F1/SLAB.STRENGTH_LOAD", "S2.R/ROOF.LEVEL"),
    }


def test_cross_relation_keeps_the_provenance_of_both_interfaces(s2: Project) -> None:
    r = next(r for r in s2.cross_relations if r.dst == "S1.F2/FLR.AXES")
    assert r.id == "S1.F1/F1-X08>S1.F2/F1-X01"
    assert r.type == "mandatory"
    assert r.basis == ("object_state",)
    # both interface relations cite SP 435 p. 10.5; the citations differ by their note,
    # so both are kept (only identical citations are merged)
    assert [(s.source, s.locator) for s in r.sources] == [("SRC.SP435", "п. 10.5")] * 2
    assert r.status == "source_checked"


def test_floor_to_roof_is_an_expert_claim(s2: Project) -> None:
    r = next(r for r in s2.cross_relations if r.dst == "S1.R/ROOF.PREP_ACCEPT")
    assert r.status == "expert_needed"  # neither source says the two states are one
    assert {s.source for s in r.sources} == {"SRC.SP435", "SRC.TTK_ROOF_2001", "SRC.EXPERT"}


def test_weaker_status_wins() -> None:
    assert _weaker_status("source_checked", None, "expert_needed") == "expert_needed"
    assert _weaker_status("source_checked", "needs_check") == "needs_check"
    assert _weaker_status("expert_needed", "needs_check") == "expert_needed"
    assert _weaker_status(None, "source_checked") == "source_checked"
    assert _weaker_status(None, None) is None


def test_the_assembled_reference_is_valid(s2: Project) -> None:
    report = check_project(s2)
    assert report.ok, report.errors
    assert s2.relations and all(object_of(r.src) == object_of(r.dst) for r in s2.relations)


def test_sections_are_independent(s2: Project) -> None:
    section = {o.id: o.section for o in s2.objects}
    closure = _closure(s2)
    assert not [p for p in closure if section[object_of(p[0])] != section[object_of(p[1])]]


def test_lower_floor_precedes_the_upper_one_through_the_slab(s2: Project) -> None:
    closure = _closure(s2)
    assert ("S1.F1/WALL.CONCRETE", "S1.F2/WALL.CONCRETE") in closure
    assert ("S1.F2/SLAB.CONCRETE", "S1.R/ROOF.VAPOR") in closure
    # nothing goes down: the upper floor never precedes the lower one
    assert not [(a, b) for a, b in closure if object_of(a) == "S1.F2" and object_of(b) == "S1.F1"]


def test_non_relations_are_qualified_and_kept(s2: Project) -> None:
    pairs = {frozenset(p) for p in s2.non_relations}
    assert frozenset({"S1.F1/WALL.PLATFORM_REMOVE", "S1.F1/SLAB.FORM_SUPPORTS"}) in pairs
    assert frozenset({"S2.F1/WALL.PLATFORM_REMOVE", "S2.F1/SLAB.FORM_SUPPORTS"}) in pairs
    assert all(object_of(a) == object_of(b) for a, b in s2.non_relations)


@pytest.mark.parametrize(
    ("config", "error"),
    [
        ({"sections": []}, FormatError),
        ({"sections": [{"floors": 0}]}, FormatError),
        ({"sections": [{"floors": True}]}, FormatError),
        ({"sections": [{"floors": 1, "roof": {"screed": "yes"}}]}, FormatError),
        ({"sections": [{"floors": 1, "roof": {"skreed": True}}]}, ValueError),
    ],
)
def test_a_wrong_config_is_rejected(
    families: dict[str, Any], config: dict[str, Any], error: type[Exception]
) -> None:
    with pytest.raises(error):
        build_project(config, families)


def test_cli_writes_the_project(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.chdir(ROOT)
    out = tmp_path / "s2.yaml"
    assert main([str(S2), "--out", str(out)]) == 0
    data = yaml.safe_load(out.read_text(encoding="utf-8"))
    assert [o["id"] for o in data["objects"]] == ["S1.F1", "S1.F2", "S1.R", "S2.F1", "S2.R"]
    assert len(data["cross_relations"]) == 7


def test_cli_refuses_a_wrong_config(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.chdir(ROOT)
    bad = tmp_path / "bad.yaml"
    bad.write_text("sections: [{floors: 0}]\n", encoding="utf-8")
    assert main([str(bad)]) == 2
