"""Binding of estimate works and the shared `apply()` (ADR 0002, «Выход метода», «Вывод графа»).

A method does not draw edges. It says, for every work of the estimate, its type and its object,
and for every object its conditions and which object stands above which in a section. `apply()`
turns that binding into a graph with the rule base, the same way for every method and for the
reference:

1. every object becomes a full instance of its family under its conditions: all works that the
   technology requires there. A required work with no estimate work bound to it is added to the
   result as `+<object>/<type>` ("not in the estimate");
2. family relations link works inside an object (`same_object`), cross-object rules link an
   object and the object directly above it in the same section (`object_above`);
3. a work with no type gets no edges. Pairs the method marks as `unknown` become `unknown`
   edges: they never count as false (ADR 0001).

Every added work lists the estimate works it stands between, for the planner to put it in the
schedule.

Problems of the binding that need no reference (a type outside the object's instance, two works
of one type in an object, families mixed in an object, a cycle) go to the report: they are the
formal check an agent can run.
"""

from __future__ import annotations

from collections import Counter, defaultdict
from collections.abc import Mapping
from dataclasses import dataclass, field, replace

from nir_project.project.building import SEP, Project
from nir_project.project.rules import OBJECT_ABOVE, RuleBase
from nir_project.verifier.checks import Issue, Report
from nir_project.verifier.closure import find_cycle
from nir_project.verifier.instances import Instance, make_instance, relation_edge
from nir_project.verifier.model import Edge, Graph, Pair, SourceRef

ADDED_PREFIX = "+"


@dataclass(frozen=True)
class WorkBinding:
    type: str | None  # work type of the rule base; None: no type fits the work
    object: str  # object the work belongs to: one floor or the roof of one section


@dataclass(frozen=True)
class Binding:
    """What a method outputs: types and objects of works, objects of sections, conditions."""

    works: Mapping[str, WorkBinding]  # estimate work id -> type and object
    sections: Mapping[str, tuple[str, ...]]  # section -> its objects, from the bottom up
    conditions: Mapping[str, Mapping[str, bool]] = field(default_factory=dict)  # object -> params
    unknown_pairs: tuple[
        Pair, ...
    ] = ()  # pairs of estimate works whose order the method leaves open


@dataclass(frozen=True)
class AppliedEdge:
    src: str
    dst: str
    rule: str  # id of the rule the edge is built by
    node: str  # where the rule is applied: the object, or the section for a cross-object rule
    type: str
    status: str | None
    basis: tuple[str, ...] = ()
    sources: tuple[SourceRef, ...] = ()

    def edge(self) -> Edge:
        return Edge(
            src=self.src,
            dst=self.dst,
            type=self.type,
            basis=self.basis,
            sources=self.sources,
            id=self.rule,
            status=self.status,
        )


@dataclass(frozen=True)
class AddedWork:
    """A work the technology requires on an object that no estimate work is bound to."""

    id: str  # +<object>/<type>
    object: str
    type: str
    name: str
    kind: str
    after: tuple[str, ...] = ()  # nearest estimate works before it (through other added works)
    before: tuple[str, ...] = ()  # nearest estimate works after it


@dataclass(frozen=True)
class Applied:
    works: tuple[str, ...]  # estimate works, all of them
    added: tuple[AddedWork, ...]
    edges: tuple[AppliedEdge, ...]
    without_rules: tuple[str, ...]  # estimate works that got no edges (no type, or an issue)
    report: Report  # problems of the binding found without the reference
    unknown_pairs: tuple[Pair, ...] = ()  # pairs the method marks `unknown`, as given

    def graph(self) -> Graph:
        operations = frozenset(self.works) | {w.id for w in self.added}
        unknown = tuple(Edge(a, b, type="unknown") for a, b in self.unknown_pairs)
        return Graph(operations=operations, edges=tuple(e.edge() for e in self.edges) + unknown)


def added_id(obj: str, type_: str) -> str:
    return f"{ADDED_PREFIX}{obj}{SEP}{type_}"


def _error(code: str, message: str, subject: str) -> Issue:
    return Issue("error", code, message, subject)


@dataclass
class _Object:
    instance: Instance
    node_of: dict[str, str]  # type -> estimate work or added work


def _instance(
    rules: RuleBase, obj: str, family: str, params: Mapping[str, bool], issues: list[Issue]
) -> Instance:
    fam = rules.families[family]
    unknown = sorted(set(params) - set(fam.parameters))
    if unknown:
        issues.append(_error("unknown_parameter", f"{family} has no parameter(s) {unknown}", obj))
    return make_instance(fam, {k: v for k, v in params.items() if k in fam.parameters})


def _object(
    rules: RuleBase,
    obj: str,
    typed: list[tuple[str, str]],
    params: Mapping[str, bool],
    issues: list[Issue],
    without_rules: list[str],
) -> _Object:
    family_of = rules.family_of_type()
    counts = Counter(family_of[t] for _, t in typed)
    family = min(counts, key=lambda name: (-counts[name], name))
    if len(counts) > 1:
        issues.append(
            _error("mixed_families", f"types of {sorted(counts)} in one object; kept {family}", obj)
        )
    instance = _instance(rules, obj, family, params, issues)
    node_of: dict[str, str] = {}
    for work, type_ in sorted(typed):
        if family_of[type_] != family:
            without_rules.append(work)
        elif type_ not in instance.operation_ids:
            issues.append(
                _error(
                    "type_not_in_instance",
                    f"{type_} is not on {obj} under its conditions ({instance.label})",
                    work,
                )
            )
            without_rules.append(work)
        elif type_ in node_of:
            issues.append(
                _error("duplicate_type", f"{node_of[type_]} already has type {type_}", work)
            )
            without_rules.append(work)
        else:
            node_of[type_] = work
    return _Object(instance, node_of)


def _neighbours(
    added: list[AddedWork], edges: list[AppliedEdge], works: set[str]
) -> list[AddedWork]:
    """Fill `after` / `before`: walk the mandatory edges through added works to estimate works."""
    succ: dict[str, set[str]] = defaultdict(set)
    pred: dict[str, set[str]] = defaultdict(set)
    for e in edges:
        if e.type == "mandatory":
            succ[e.src].add(e.dst)
            pred[e.dst].add(e.src)

    def nearest(start: str, step: Mapping[str, set[str]]) -> tuple[str, ...]:
        found: set[str] = set()
        seen = {start}
        stack = list(step.get(start, ()))
        while stack:
            node = stack.pop()
            if node in seen:
                continue
            seen.add(node)
            if node in works:
                found.add(node)
            else:
                stack.extend(step.get(node, ()))
        return tuple(sorted(found))

    return [replace(w, after=nearest(w.id, pred), before=nearest(w.id, succ)) for w in added]


def apply(rules: RuleBase, binding: Binding) -> Applied:
    """Build the graph of a binding with the rule base (see the module docstring)."""
    issues: list[Issue] = []
    without_rules: list[str] = []
    family_of = rules.family_of_type()

    section_of: dict[str, str] = {}
    for section, members in binding.sections.items():
        for obj in members:
            if obj in section_of:
                issues.append(
                    _error("duplicate_object", f"{obj} is in {section_of[obj]} and {section}", obj)
                )
            else:
                section_of[obj] = section

    typed: dict[str, list[tuple[str, str]]] = defaultdict(list)
    for work, wb in sorted(binding.works.items()):
        if wb.type is None:
            without_rules.append(work)
        elif wb.type not in family_of:
            issues.append(_error("unknown_type", f"type {wb.type} is not in the rule base", work))
            without_rules.append(work)
        elif wb.object not in section_of:
            issues.append(
                _error("object_without_section", f"object {wb.object} is in no section", work)
            )
            without_rules.append(work)
        else:
            typed[wb.object].append((work, wb.type))

    objects: dict[str, _Object] = {}
    added: list[AddedWork] = []
    edges: list[AppliedEdge] = []
    for section, column in binding.sections.items():
        for obj in column:
            if section_of.get(obj) != section:
                continue
            if not typed.get(obj):
                issues.append(
                    Issue("warning", "object_without_family", f"no typed work on {obj}", obj)
                )
                continue
            params = binding.conditions.get(obj, {})
            o = _object(rules, obj, typed[obj], params, issues, without_rules)
            for op in o.instance.operations:
                if op.id not in o.node_of:
                    new = AddedWork(added_id(obj, op.id), obj, op.id, op.name, op.kind)
                    added.append(new)
                    o.node_of[op.id] = new.id
            for r in o.instance.relations:
                e = relation_edge(r)
                edges.append(
                    AppliedEdge(
                        o.node_of[r.src],
                        o.node_of[r.dst],
                        r.id,
                        obj,
                        e.type,
                        e.status,
                        e.basis,
                        e.sources,
                    )
                )
            objects[obj] = o

    for section, column in binding.sections.items():
        present = [obj for obj in column if obj in objects and section_of.get(obj) == section]
        for lower, upper in zip(present, present[1:], strict=False):
            for rule in rules.cross_rules:
                if rule.scope != OBJECT_ABOVE:
                    continue
                src = objects[lower].node_of.get(rule.src)
                dst = objects[upper].node_of.get(rule.dst)
                if src is None or dst is None:
                    continue
                edges.append(
                    AppliedEdge(
                        src,
                        dst,
                        rule.id,
                        section,
                        "mandatory" if rule.type == "conditional" else rule.type,
                        rule.status,
                        rule.basis,
                        rule.sources,
                    )
                )

    cycle = find_cycle((e.src, e.dst) for e in edges if e.type == "mandatory")
    if cycle is not None:
        issues.append(_error("cycle", "cycle: " + " -> ".join(cycle), cycle[0]))

    unknown: list[Pair] = []
    for a, b in binding.unknown_pairs:
        if a in binding.works and b in binding.works and a != b:
            unknown.append((a, b))
        else:
            issues.append(
                _error("unknown_pair", "an unknown pair must join two estimate works", f"{a},{b}")
            )

    return Applied(
        works=tuple(sorted(binding.works)),
        added=tuple(_neighbours(added, edges, set(binding.works))),
        edges=tuple(edges),
        without_rules=tuple(sorted(set(without_rules))),
        report=Report(tuple(issues)),
        unknown_pairs=tuple(unknown),
    )


def true_binding(project: Project) -> Binding:
    """The binding a perfect method would output for an assembled project: every operation is
    an estimate work of its own type, on its own object, under the object's parameters."""
    sections: dict[str, list[str]] = defaultdict(list)
    for o in project.objects:
        sections[f"S{o.section}"].append(o.id)  # floors from the bottom up, then the roof
    return Binding(
        works={op.id: WorkBinding(op.id.split(SEP, 1)[1], op.object) for op in project.operations},
        sections={s: tuple(objs) for s, objs in sections.items()},
        conditions={o.id: dict(o.instance.params) for o in project.objects},
    )
