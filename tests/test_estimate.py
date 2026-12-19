"""Catalog of estimate names and the estimate layer of the generator (ADR 0002)."""

from __future__ import annotations

import copy
from pathlib import Path
from typing import Any

import pytest
import yaml

from nir_project.project import (
    Catalog,
    EstimateSettings,
    Generated,
    Project,
    RuleBase,
    apply,
    build_project,
    generate_estimate,
    load_catalog,
    load_config,
    load_families,
    load_rule_base,
    parse_catalog,
    settings_from,
)
from nir_project.project.generate import main
from nir_project.verifier import Edge, FormatError, transitive_closure

ROOT = Path(__file__).resolve().parents[1]
FAMILIES = ROOT / "data" / "families"
SOURCES = ROOT / "data" / "sources.yaml"
CROSS_RULES = ROOT / "data" / "rules" / "cross_object.yaml"
CATALOG = ROOT / "data" / "catalog" / "estimate_names.yaml"
S2 = ROOT / "configs" / "projects" / "s2.yaml"


@pytest.fixture(scope="module")
def families() -> dict[str, Any]:
    return load_families(FAMILIES, SOURCES)


@pytest.fixture(scope="module")
def rules(families: dict[str, Any]) -> RuleBase:
    return load_rule_base(families, CROSS_RULES)[0]


@pytest.fixture(scope="module")
def s2(families: dict[str, Any]) -> Project:
    return build_project(load_config(S2), families)


@pytest.fixture(scope="module")
def raw_catalog(blank_catalog_raw: dict[str, Any]) -> dict[str, Any]:
    return blank_catalog_raw


@pytest.fixture(scope="module")
def catalog(families: dict[str, Any], raw_catalog: dict[str, Any]) -> Catalog:
    return parse_catalog(raw_catalog, families)[0]


def _edit(raw: dict[str, Any], type_: str, **fields: Any) -> dict[str, Any]:
    data = copy.deepcopy(raw)
    entry = next(e for e in data["types"] if e["type"] == type_)
    entry.update(fields)
    return data


def _name(name: str) -> dict[str, str]:
    return {"name": name, "source": "SRC.TTK_ROOF_2001", "locator": "п. 2.1"}


def _key(e: Edge, rename: dict[str, str]) -> tuple[Any, ...]:
    return (rename[e.src], rename[e.dst], e.type, e.status, e.basis, e.sources)


# --- catalog --------------------------------------------------------------------------------------


def test_the_catalog_template_covers_every_type(families: dict[str, Any]) -> None:
    catalog, report = load_catalog(CATALOG, families)
    assert report.ok, report.errors
    assert len(catalog.entries) == 62
    # every type has in_estimate decided; a few types still have no estimate name
    assert "in_estimate_unset" not in report.codes("warning")


@pytest.mark.parametrize(
    ("edit", "code"),
    [
        ({"canonical": "другое название"}, "canonical_changed"),
        ({"names": [{"name": "Очистка", "source": "SRC.NOPE"}]}, "unknown_source"),
        ({"names": [{"name": " ", "source": "SRC.TTK_ROOF_2001"}]}, "empty_name"),
    ],
)
def test_a_wrong_catalog_entry_is_an_error(
    families: dict[str, Any], raw_catalog: dict[str, Any], edit: dict[str, Any], code: str
) -> None:
    _, report = parse_catalog(_edit(raw_catalog, "ROOF.BASE_CLEAN", **edit), families)
    assert code in report.codes("error")


def test_missing_and_unknown_types_are_errors(
    families: dict[str, Any], raw_catalog: dict[str, Any]
) -> None:
    data = copy.deepcopy(raw_catalog)
    data["types"] = [e for e in data["types"] if e["type"] != "ROOF.VAPOR"]
    data["types"].append({"type": "ROOF.NOPE", "canonical": "", "kind": "work"})
    _, report = parse_catalog(data, families)
    assert {"missing_type", "unknown_type"} <= report.codes("error")


def test_a_catalog_of_wrong_shape_is_rejected(families: dict[str, Any]) -> None:
    with pytest.raises(FormatError):
        parse_catalog({"types": [{"type": "ROOF.VAPOR", "names": "Пароизоляция"}]}, families)


# --- estimate -------------------------------------------------------------------------------------


def test_the_estimate_hides_the_types(s2: Project, catalog: Catalog) -> None:
    g = generate_estimate(s2, catalog, EstimateSettings(seed=1))
    ids = [w.id for w in g.estimate.works]
    assert ids == [f"w{i}" for i in range(1, len(s2.operations) + 1)]
    types = {b.type for b in g.truth.works.values() if b.type is not None}
    assert not [w for w in g.estimate.works if any(t in w.id or t in w.name for t in types)]
    assert all(w.path[0].startswith("Секция") for w in g.estimate.works)
    assert g.canonical_names == len(ids)  # the blank catalog has no estimate names


def test_the_order_depends_on_the_seed_only(s2: Project, catalog: Catalog) -> None:
    def order(seed: int) -> list[str]:
        g = generate_estimate(s2, catalog, EstimateSettings(seed=seed))
        return [g.origin[w.id] for w in g.estimate.works]

    assert order(7) == order(7)
    assert order(7) != order(8)


def test_objects_and_sections_are_tree_nodes(s2: Project, catalog: Catalog) -> None:
    truth = generate_estimate(s2, catalog).truth
    assert truth.sections == {
        "Секция 1": ("Секция 1 / Этаж 1", "Секция 1 / Этаж 2", "Секция 1 / Кровля"),
        "Секция 2": ("Секция 2 / Этаж 1", "Секция 2 / Кровля"),
    }
    assert truth.conditions["Секция 1 / Кровля"]["screed"] is True


def test_the_path_ends_with_the_object_unless_zone_nodes_are_asked_for(
    s2: Project, catalog: Catalog
) -> None:
    plain = generate_estimate(s2, catalog, EstimateSettings(seed=1))
    zoned = generate_estimate(s2, catalog, EstimateSettings(seed=1, zone_nodes=True))
    for w in plain.estimate.works:  # the zone node is named after the type: a hint
        assert " / ".join(w.path) == plain.truth.works[w.id].object
    assert {len(w.path) for w in zoned.estimate.works} == {3}
    assert {w.path[-1] for w in zoned.estimate.works} >= {"Стены", "Перекрытие"}
    assert [w.path[:2] for w in zoned.estimate.works] == [w.path for w in plain.estimate.works]
    assert zoned.truth == plain.truth  # the same estimate otherwise


def test_no_two_works_of_one_object_share_a_name(families: dict[str, Any]) -> None:
    # with the real catalog: without zone nodes nothing else tells such works apart
    catalog = load_catalog(ROOT / "data" / "catalog" / "estimate_names.yaml", families)[0]
    project = build_project(load_config(S2), families)
    for seed in (1, 2, 3, 4, 5):
        g = generate_estimate(project, catalog, EstimateSettings(seed=seed))
        seen = [(w.path, w.name) for w in g.estimate.works]
        assert len(seen) == len(set(seen))


@pytest.mark.parametrize("seed", [0, 3, 42])
def test_the_estimate_reference_is_the_project_reference_renamed(
    rules: RuleBase, s2: Project, catalog: Catalog, seed: int
) -> None:
    g = generate_estimate(s2, catalog, EstimateSettings(seed=seed))
    applied = apply(rules, g.truth)
    assert applied.report.ok and applied.added == ()
    rename = dict(g.origin)
    ours = sorted(_key(e, rename) for e in applied.graph().edges)
    same = {o.id: o.id for o in s2.operations}
    assert ours == sorted(_key(e, same) for e in s2.reference_graph().edges)


def _named(raw: dict[str, Any], families: dict[str, Any]) -> Catalog:
    data = _edit(raw, "FLR.BASE_CLEAN", names=[_name("Очистка основания"), _name("Уборка мусора")])
    data = _edit(data, "ROOF.BASE_CLEAN", names=[_name("Очистка основания")])
    catalog, report = parse_catalog(data, families)
    assert report.ok
    return catalog


def _names_of(g: Generated, type_: str) -> set[str]:
    return {w.name for w in g.estimate.works if g.truth.works[w.id].type == type_}


def test_ambiguous_names_can_be_switched_off(
    s2: Project, raw_catalog: dict[str, Any], families: dict[str, Any]
) -> None:
    catalog = _named(raw_catalog, families)
    assert catalog.shared_names() == {"Очистка основания"}
    on = generate_estimate(s2, catalog, EstimateSettings(seed=0, ambiguous_names=True))
    assert _names_of(on, "ROOF.BASE_CLEAN") == {"Очистка основания"}
    off = generate_estimate(s2, catalog, EstimateSettings(seed=0, ambiguous_names=False))
    assert _names_of(off, "FLR.BASE_CLEAN") == {"Уборка мусора"}
    # nothing else fits the roof type: its canonical name stays, which is not ambiguous
    assert "Очистка основания" not in _names_of(off, "ROOF.BASE_CLEAN")


def test_hidden_works_come_back_as_added_and_keep_the_order(
    rules: RuleBase, s2: Project, raw_catalog: dict[str, Any], families: dict[str, Any]
) -> None:
    catalog, _ = parse_catalog(_edit(raw_catalog, "ROOF.INSUL_ACCEPT", in_estimate=False), families)
    g = generate_estimate(s2, catalog, EstimateSettings(seed=5, hide_missing=True))
    assert sorted(g.hidden) == ["S1.R/ROOF.INSUL_ACCEPT", "S2.R/ROOF.INSUL_ACCEPT"]
    assert len(g.estimate.works) == len(s2.operations) - 2
    applied = apply(rules, g.truth)
    assert sorted(w.type for w in applied.added) == ["ROOF.INSUL_ACCEPT"] * 2
    # the order between the estimate works is the order of the project reference
    works = set(applied.works)
    ours = transitive_closure((e.src, e.dst) for e in applied.edges if e.type == "mandatory")
    ours = {(g.origin[a], g.origin[b]) for a, b in ours if a in works and b in works}
    ref = s2.reference_graph()
    full = transitive_closure((e.src, e.dst) for e in ref.edges if e.type == "mandatory")
    assert ours == {p for p in full if not set(p) & set(g.hidden)}


def test_settings_come_from_the_config_and_flags_win() -> None:
    config = {"estimate": {"seed": 3, "hide_missing": True}}
    assert settings_from(config) == EstimateSettings(seed=3, hide_missing=True)
    assert settings_from(config, seed=9, hide_missing=None).seed == 9
    assert settings_from({"estimate": {"zone_nodes": True}}).zone_nodes is True
    with pytest.raises(FormatError):
        settings_from({"estimate": {"zone_nodes": "yes"}})
    with pytest.raises(FormatError):
        settings_from({"estimate": {"sead": 1}})
    with pytest.raises(FormatError):
        settings_from({"estimate": {"seed": "1"}})


def test_cli_writes_the_estimate_and_the_truth_apart(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(ROOT)
    assert main([str(S2), "--seed", "4", "--out-dir", str(tmp_path)]) == 0
    estimate = yaml.safe_load((tmp_path / "estimate.yaml").read_text(encoding="utf-8"))
    truth = yaml.safe_load((tmp_path / "truth.yaml").read_text(encoding="utf-8"))
    assert set(estimate) == {"name", "works"}
    assert set(estimate["works"][0]) == {"id", "name", "path"}  # no type, no object
    assert set(truth["works"]) == {w["id"] for w in estimate["works"]}
    assert truth["settings"]["seed"] == 4


def test_cli_refuses_a_broken_catalog(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.chdir(ROOT)
    bad = tmp_path / "catalog.yaml"
    bad.write_text("types: []\n", encoding="utf-8")
    assert main([str(S2), "--catalog", str(bad), "--out-dir", str(tmp_path)]) == 2


# --- names that hold only under some conditions ---------------------------------------------------

OKLEECH = "Устройство пароизоляции: оклеечной в один слой"
PROKLAD = "Устройство пароизоляции: прокладочной в один слой"


def _vapour(raw: dict[str, Any], *, both: bool = True) -> dict[str, Any]:
    names = [{**_name(OKLEECH), "when": {"bitumen_vapor_barrier": True}}]
    if both:
        names.append({**_name(PROKLAD), "when": {"bitumen_vapor_barrier": False}})
    return _edit(raw, "ROOF.VAPOR", names=names)


def test_a_name_follows_the_conditions_of_its_object(
    families: dict[str, Any], raw_catalog: dict[str, Any]
) -> None:
    catalog, report = parse_catalog(_vapour(raw_catalog), families)
    assert report.ok and "no_name_for_conditions" not in report.codes()
    config = {
        "name": "two-roofs",
        "sections": [
            {"floors": 1, "roof": {"bitumen_vapor_barrier": True}},
            {"floors": 1, "roof": {"bitumen_vapor_barrier": False}},
        ],
    }
    project = build_project(config, families)
    for seed in range(5):
        g = generate_estimate(project, catalog, EstimateSettings(seed=seed))
        for w in g.estimate.works:
            if g.truth.works[w.id].type == "ROOF.VAPOR":
                bitumen = g.truth.conditions[g.truth.works[w.id].object]["bitumen_vapor_barrier"]
                assert w.name == (OKLEECH if bitumen else PROKLAD)


def test_a_condition_the_family_lacks_is_an_error(
    families: dict[str, Any], raw_catalog: dict[str, Any]
) -> None:
    data = _edit(raw_catalog, "ROOF.VAPOR", names=[{**_name(OKLEECH), "when": {"skreed": True}}])
    assert "unknown_condition" in parse_catalog(data, families)[1].codes("error")


def test_a_variant_without_a_fitting_name_is_reported(
    families: dict[str, Any], raw_catalog: dict[str, Any]
) -> None:
    report = parse_catalog(_vapour(raw_catalog, both=False), families)[1]
    assert report.ok and "no_name_for_conditions" in report.codes("warning")


def test_when_must_map_parameters_to_booleans(
    families: dict[str, Any], raw_catalog: dict[str, Any]
) -> None:
    data = _edit(raw_catalog, "ROOF.VAPOR", names=[{**_name(OKLEECH), "when": {"screed": "yes"}}])
    with pytest.raises(FormatError):
        parse_catalog(data, families)
