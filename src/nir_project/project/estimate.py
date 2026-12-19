"""Estimate layer of the generator (ADR 0002, «Вход метода»): what a method sees, and the truth.

A method gets the estimate: works with meaningless ids (`w17`) in random order, an estimate name
from the catalog and the path in the work tree ("Секция 1 / Кровля"). The path ends with the
object: the zone node under it ("Кровельный ковёр и основание") is named after the zone of the
type, so it would tell the method part of the answer, and it is left out unless `zone_nodes` is
set (an ablation: what the sections of an estimate give). The true binding (type and object of
every work, objects of every section, object conditions) is kept apart: the reference is
`apply()` with it, and only the verifier sees it.

Objects and sections are named by their tree nodes: object "Секция 1 / Кровля", section
"Секция 1".
"""

from __future__ import annotations

import random
from collections import defaultdict
from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any

from nir_project.project.binding import Binding, WorkBinding
from nir_project.project.building import SEP, Project, ProjectOperation
from nir_project.project.catalog import Catalog
from nir_project.verifier.model import FormatError

PATH_SEP = " / "


@dataclass(frozen=True)
class EstimateWork:
    id: str  # w1, w2, ...: says nothing about the type
    name: str  # estimate name from the catalog
    path: tuple[str, ...]  # section / object, and the zone with `zone_nodes`


@dataclass(frozen=True)
class Estimate:
    name: str
    works: tuple[EstimateWork, ...]


@dataclass(frozen=True)
class EstimateSettings:
    seed: int = 0
    ambiguous_names: bool = True  # allow one estimate name for types of different families
    hide_missing: bool = False  # «Работы не в смете»: leave out types with `in_estimate: false`
    zone_nodes: bool = False  # end the path with the zone node ("Стены"), named after the type


@dataclass(frozen=True)
class Generated:
    estimate: Estimate
    truth: Binding
    origin: Mapping[str, str]  # estimate work -> operation of the assembled project
    hidden: tuple[str, ...]  # operations of the project left out of the estimate
    canonical_names: int  # works named by the canonical name: no usable estimate name yet
    settings: EstimateSettings = field(default_factory=EstimateSettings)


SETTINGS = ("seed", "ambiguous_names", "hide_missing", "zone_nodes")


def object_node(op: ProjectOperation) -> str:
    """Tree node of the operation's object: "Секция 1 / Кровля"."""
    return PATH_SEP.join(op.path[:2])


def _type_of(op: ProjectOperation) -> str:
    return op.id.split(SEP, 1)[1]


def settings_from(config: Mapping[str, Any], **overrides: Any) -> EstimateSettings:
    """`estimate: {seed, ambiguous_names, hide_missing, zone_nodes}` of a project config;
    overrides that are not None win."""
    raw = config.get("estimate") or {}
    if not isinstance(raw, Mapping):
        raise FormatError("project config: 'estimate' must be a mapping")
    values: dict[str, Any] = {k: raw[k] for k in SETTINGS if k in raw}
    values.update({k: v for k, v in overrides.items() if v is not None})
    unknown = sorted(set(raw) - set(SETTINGS))
    if unknown:
        raise FormatError(f"project config: unknown estimate setting(s) {unknown}")
    seed = values.get("seed", 0)
    if not isinstance(seed, int) or isinstance(seed, bool):
        raise FormatError(f"project config: estimate seed must be an integer, got {seed!r}")
    for key in SETTINGS[1:]:
        if key in values and not isinstance(values[key], bool):
            raise FormatError(f"project config: estimate {key} must be true or false")
    return EstimateSettings(**values)


def generate_estimate(
    project: Project, catalog: Catalog, settings: EstimateSettings | None = None
) -> Generated:
    """Turn an assembled project into an estimate for a method and the true binding."""
    settings = settings or EstimateSettings()
    rng = random.Random(settings.seed)
    shared = catalog.shared_names()

    kept: list[ProjectOperation] = []
    hidden: list[str] = []
    for op in project.operations:
        entry = catalog.entries.get(_type_of(op))
        if entry is None:
            raise ValueError(f"type {_type_of(op)} is not in the catalog")
        if settings.hide_missing and entry.in_estimate is False:
            hidden.append(op.id)
        else:
            kept.append(op)

    params_of = {o.id: o.instance.params for o in project.objects}
    named: list[tuple[ProjectOperation, str]] = []
    canonical = 0
    for op in kept:
        entry = catalog.entries[_type_of(op)]
        candidates = [
            n.name
            for n in entry.names
            if n.fits(params_of[op.object]) and (settings.ambiguous_names or n.name not in shared)
        ]
        if candidates:
            named.append((op, rng.choice(candidates)))
        else:
            named.append((op, entry.canonical))
            canonical += 1
    rng.shuffle(named)

    works: list[EstimateWork] = []
    bound: dict[str, WorkBinding] = {}
    origin: dict[str, str] = {}
    for i, (op, name) in enumerate(named, start=1):
        wid = f"w{i}"
        works.append(EstimateWork(wid, name, op.path if settings.zone_nodes else op.path[:2]))
        bound[wid] = WorkBinding(_type_of(op), object_node(op))
        origin[wid] = op.id

    sections: dict[str, list[str]] = defaultdict(list)
    conditions: dict[str, dict[str, bool]] = {}
    for obj in project.objects:  # floors from the bottom up, then the roof
        section = f"Секция {obj.section}"
        node = f"{section}{PATH_SEP}{obj.title}"
        sections[section].append(node)
        conditions[node] = dict(obj.instance.params)

    truth = Binding(
        works=bound,
        sections={s: tuple(objs) for s, objs in sections.items()},
        conditions=conditions,
    )
    return Generated(
        estimate=Estimate(project.name, tuple(works)),
        truth=truth,
        origin=origin,
        hidden=tuple(hidden),
        canonical_names=canonical,
        settings=settings,
    )


def estimate_dict(estimate: Estimate) -> dict[str, Any]:
    """The estimate as plain data: everything a method gets about the project."""
    return {
        "name": estimate.name,
        "works": [{"id": w.id, "name": w.name, "path": list(w.path)} for w in estimate.works],
    }


def truth_dict(generated: Generated) -> dict[str, Any]:
    """The true binding and the provenance of the estimate: for the verifier only."""
    t = generated.truth
    return {
        "settings": {
            "seed": generated.settings.seed,
            "ambiguous_names": generated.settings.ambiguous_names,
            "hide_missing": generated.settings.hide_missing,
            "zone_nodes": generated.settings.zone_nodes,
        },
        "canonical_names": generated.canonical_names,
        "works": {w: {"type": b.type, "object": b.object} for w, b in t.works.items()},
        "sections": {s: list(objs) for s, objs in t.sections.items()},
        "conditions": {o: dict(p) for o, p in t.conditions.items()},
        "origin": dict(generated.origin),
        "hidden": list(generated.hidden),
    }
