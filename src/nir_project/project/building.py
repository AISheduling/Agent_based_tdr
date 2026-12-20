"""Multi-object project: a building of sections, each with floors and a roof.

Every object (one floor or the roof of one section) is an instance of its template family. Its
operations and relations get the object id as a prefix: `S1.F2/WALL.CONCRETE` is the wall
concreting of floor 2 in section 1, `S1.R/ROOF.VAPOR` the vapour barrier of the roof of section 1.

Objects are linked through the interfaces the families already declare: an external output of
the lower object feeds an external input of the upper one. For two floors of one section

    floor 1:  SLAB.STRENGTH_LOAD -> OUT.NEXT_FLOOR_READY
    floor 2:  EXT.BASE_SLAB_READY -> FLR.AXES

give the cross-object relation `S1.F1/SLAB.STRENGTH_LOAD -> S1.F2/FLR.AXES`. It carries the
basis and the sources of both interface relations. That the output and the input are one state is
a claim of its own, so a `Link` has its own status and sources too; the relation takes the weakest
of the three statuses.

Sections are not linked: works of different sections are independent. Supply inputs (concrete,
rebar, roofing materials) stay outside the project, as they do in a single family.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

import yaml

from nir_project.verifier.checks import Report, check_graph
from nir_project.verifier.instances import Instance, make_instance, relation_edge
from nir_project.verifier.model import (
    EXPERT_SOURCE,
    STATUSES,
    Family,
    FormatError,
    Graph,
    Pair,
    Relation,
    SourceRef,
    load_family,
)

FLOOR_FAMILY = "monolithic_floor"
ROOF_FAMILY = "flat_roof"
SEP = "/"


@dataclass(frozen=True)
class Link:
    """An external output of the lower object that is the external input of the upper one.

    `status` and `sources` justify that the two are one state; None adds nothing to what the
    two interface relations already carry.
    """

    output: str
    input: str
    status: str | None = None
    sources: tuple[SourceRef, ...] = ()


# Both sides are the same requirement: work on a slab starts at 2.5 MPa (SP 435, p. 10.5).
FLOOR_TO_FLOOR = Link("OUT.NEXT_FLOOR_READY", "EXT.BASE_SLAB_READY")
# No source says that a slab ready for the next floor is ready for the roof: an expert claim.
FLOOR_TO_ROOF = Link(
    "OUT.NEXT_FLOOR_READY",
    "EXT.ROOF_SLAB_READY",
    status="expert_needed",
    sources=(
        SourceRef(
            EXPERT_SOURCE,
            None,
            "готовность основания кровли (ТТК кровли п. 2.1) приравнена к прочности перекрытия "
            "для работ следующего этажа (СП 435 п. 10.5): работы этажа нагружают перекрытие "
            "сильнее кровельных, просушка основания — отдельная работа ROOF.BASE_CLEAN. "
            "ТТК кровли написана для сборных плит покрытия, у нас покрытие монолитное.",
        ),
    ),
)

# Last level of an operation's path in the work hierarchy, taken from its `zone`.
ZONE_TITLES = {
    "floor": "Подготовка основания",
    "walls": "Стены",
    "slab": "Перекрытие",
    "rebar_yard": "Арматурный двор",
    "roof": "Кровельный ковёр и основание",
    "roof_parapet": "Парапеты и примыкания",
}


@dataclass(frozen=True)
class ProjectObject:
    id: str  # S1.F2 (floor 2 of section 1) or S1.R (roof of section 1)
    section: int
    level: int | None  # floor number; None for the roof
    instance: Instance

    @property
    def title(self) -> str:
        return "Кровля" if self.level is None else f"Этаж {self.level}"


@dataclass(frozen=True)
class ProjectOperation:
    id: str  # <object id>/<operation id of the family>
    name: str
    kind: str
    object: str
    path: tuple[str, ...]  # place in the work hierarchy: section / object / zone


@dataclass(frozen=True)
class Project:
    name: str
    objects: tuple[ProjectObject, ...]
    operations: tuple[ProjectOperation, ...]
    relations: tuple[Relation, ...]  # inside objects
    cross_relations: tuple[Relation, ...]  # between objects
    non_relations: tuple[Pair, ...]

    @property
    def operation_ids(self) -> frozenset[str]:
        return frozenset(o.id for o in self.operations)

    def reference_graph(self) -> Graph:
        """The reference of the whole project, as `reference_graph` gives it for one instance."""
        edges = tuple(relation_edge(r) for r in self.relations + self.cross_relations)
        return Graph(operations=self.operation_ids, edges=edges)


def object_of(operation_id: str) -> str:
    """The object an operation belongs to: `S1.F2/WALL.CONCRETE` -> `S1.F2`."""
    return operation_id.split(SEP, 1)[0]


def _qualified(obj: str, local: str) -> str:
    return f"{obj}{SEP}{local}"


def _weaker_status(*statuses: str | None) -> str | None:
    """The least established of the statuses; None adds nothing."""
    known = [s for s in statuses if s is not None]
    if not known:
        return None
    return max(known, key=lambda s: STATUSES.index(s) if s in STATUSES else len(STATUSES))


def _local_relation(obj: ProjectObject, r: Relation) -> Relation:
    return replace(
        r,
        id=_qualified(obj.id, r.id),
        src=_qualified(obj.id, r.src),
        dst=_qualified(obj.id, r.dst),
    )


def _link(lower: ProjectObject, upper: ProjectObject, link: Link) -> list[Relation]:
    """Cross-object relations: each work feeding `link.output` of `lower` precedes each work
    that `link.input` of `upper` feeds."""
    feeders = [r for r in lower.instance.interface_relations if r.dst == link.output]
    consumers = [r for r in upper.instance.interface_relations if r.src == link.input]
    if not feeders or not consumers:
        raise ValueError(
            f"cannot link {lower.id} to {upper.id}: "
            f"no interface relations for {link.output} -> {link.input}"
        )
    return [
        Relation(
            id=f"{_qualified(lower.id, f.id)}>{_qualified(upper.id, c.id)}",
            src=_qualified(lower.id, f.src),
            dst=_qualified(upper.id, c.dst),
            type="mandatory",
            basis=tuple(dict.fromkeys(f.basis + c.basis)),
            sources=tuple(dict.fromkeys(f.sources + c.sources + link.sources)),
            status=_weaker_status(f.status, c.status, link.status),
        )
        for f in feeders
        for c in consumers
    ]


def _sections(config: Mapping[str, Any]) -> list[tuple[int, dict[str, bool]]]:
    """`sections: [{floors: 2, roof: {screed: true}}, ...]` -> [(floors, roof params), ...]."""
    raw = config.get("sections")
    if not isinstance(raw, list) or not raw:
        raise FormatError("project config: 'sections' must be a non-empty list")
    sections: list[tuple[int, dict[str, bool]]] = []
    for i, item in enumerate(raw, start=1):
        where = f"project config: sections[{i}]"
        if not isinstance(item, Mapping):
            raise FormatError(f"{where}: expected a mapping")
        floors = item.get("floors")
        if not isinstance(floors, int) or isinstance(floors, bool) or floors < 1:
            raise FormatError(f"{where}: 'floors' must be a positive integer, got {floors!r}")
        roof = item.get("roof") or {}
        if not isinstance(roof, Mapping) or not all(isinstance(v, bool) for v in roof.values()):
            raise FormatError(f"{where}: 'roof' must map parameter names to true/false")
        sections.append((floors, {str(k): bool(v) for k, v in roof.items()}))
    return sections


def build_project(config: Mapping[str, Any], families: Mapping[str, Family]) -> Project:
    """Assemble the project described by `config` from the floor and roof families."""
    floor_family = families[FLOOR_FAMILY]
    roof_family = families[ROOF_FAMILY]
    name = str(config.get("name", "project"))

    objects: list[ProjectObject] = []
    cross: list[Relation] = []
    for s, (floors, roof_params) in enumerate(_sections(config), start=1):
        column = [
            ProjectObject(f"S{s}.F{k}", s, k, make_instance(floor_family, {}))
            for k in range(1, floors + 1)
        ]
        roof = ProjectObject(f"S{s}.R", s, None, make_instance(roof_family, roof_params))
        for lower, upper in zip(column, column[1:], strict=False):
            cross.extend(_link(lower, upper, FLOOR_TO_FLOOR))
        cross.extend(_link(column[-1], roof, FLOOR_TO_ROOF))
        objects.extend([*column, roof])

    operations = tuple(
        ProjectOperation(
            id=_qualified(obj.id, op.id),
            name=op.name,
            kind=op.kind,
            object=obj.id,
            path=(f"Секция {obj.section}", obj.title, ZONE_TITLES.get(op.zone, op.zone)),
        )
        for obj in objects
        for op in obj.instance.operations
    )
    relations = tuple(_local_relation(obj, r) for obj in objects for r in obj.instance.relations)
    non_relations = tuple(
        (_qualified(obj.id, a), _qualified(obj.id, b))
        for obj in objects
        for a, b in (nr.pair for nr in obj.instance.family.non_relations)
        if {a, b} <= obj.instance.operation_ids
    )
    return Project(name, tuple(objects), operations, relations, tuple(cross), non_relations)


def check_project(project: Project) -> Report:
    """Checks of the assembled reference: no cycle, every operation covered, no confirmed
    independence ordered. Relation provenance is not checked again: `check_family` checks the
    family relations, and a cross-object relation only copies two interface relations."""
    return check_graph(
        project.reference_graph(), project.operation_ids, project.non_relations, provenance=False
    )


def load_families(families_dir: Path, sources: Path | None = None) -> dict[str, Family]:
    """The two families a building is assembled from."""
    return {name: load_family(families_dir / name, sources) for name in (FLOOR_FAMILY, ROOF_FAMILY)}


def load_config(path: Path) -> dict[str, Any]:
    with path.open(encoding="utf-8") as fh:
        try:
            data = yaml.safe_load(fh)
        except yaml.YAMLError as exc:
            raise FormatError(f"{path}: invalid YAML: {exc}") from exc
    if not isinstance(data, dict):
        raise FormatError(f"{path}: top level must be a mapping")
    return data
