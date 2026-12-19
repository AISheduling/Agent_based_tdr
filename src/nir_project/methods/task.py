"""What a binding method sees and returns (ADR 0002, «Вход метода», «Выход метода»).

A method gets the estimate (meaningless work ids, estimate names, tree paths) and the knowledge
base: work types with their canonical names, family parameters with the types they switch on,
and the rules. It returns a `Binding`; the graph is built by the shared `apply()`.

Left out on purpose: the true binding, the reference, `requires` / `produces`, `ttk`,
`schedule_row`, zones and notes of the families.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Protocol

from nir_project.baselines.package import load_family_meta
from nir_project.project.binding import Binding
from nir_project.project.estimate import PATH_SEP, Estimate, EstimateWork
from nir_project.project.rules import SAME_OBJECT, RuleBase


@dataclass(frozen=True)
class TypeView:
    id: str
    name: str  # canonical name: the description of the type
    kind: str
    family: str


@dataclass(frozen=True)
class ParameterView:
    family: str
    name: str
    description: str
    types: tuple[str, ...]  # types present on an object only when the parameter is true


@dataclass(frozen=True)
class RuleView:
    id: str
    src: str
    dst: str
    type: str
    scope: str
    condition: str | None = None


@dataclass(frozen=True)
class Knowledge:
    """The knowledge base every method gets in the same form."""

    families: Mapping[str, str]  # family -> title
    types: tuple[TypeView, ...]
    parameters: tuple[ParameterView, ...]
    rules: tuple[RuleView, ...]


@dataclass(frozen=True)
class BindingTask:
    estimate: Estimate
    knowledge: Knowledge
    seed: int = 0


@dataclass(frozen=True)
class BindingOutput:
    binding: Binding
    cost: Mapping[str, float] = field(default_factory=dict)  # tokens, seconds, calls
    artifacts: Mapping[str, str] = field(default_factory=dict)  # file name -> text
    problems: tuple[str, ...] = ()  # what the method dropped while reading its own answer


class BindingMethod(Protocol):
    name: str
    model_family: str  # MLflow tag: lexical, llm-binding, oracle, ...

    def params(self) -> Mapping[str, Any]:
        """Everything that changes the output; logged as run parameters."""
        ...

    def predict(self, task: BindingTask) -> BindingOutput: ...


OBJECT_LEVELS = 2  # the work tree: section / object, and a zone under the object or not


def object_of_path(work: EstimateWork) -> str:
    """The object node of a work read off its path: its first two levels, section / object."""
    return PATH_SEP.join(work.path[:OBJECT_LEVELS])


def build_knowledge(rules: RuleBase, families_dir: Path) -> Knowledge:
    """The knowledge base of `rules`, with titles and parameter descriptions from the family
    files."""
    titles: dict[str, str] = {}
    types: list[TypeView] = []
    parameters: list[ParameterView] = []
    views: list[RuleView] = []
    for name, family in rules.families.items():
        raw = load_family_meta(families_dir / name)
        titles[name] = str(raw.get("name") or name)
        descriptions: Mapping[str, Any] = raw.get("parameters") or {}
        types.extend(TypeView(op.id, op.name, op.kind, name) for op in family.operations)
        for p in family.parameters:
            switched = tuple(t for t, q in family.optional_operations.items() if q == p)
            parameters.append(ParameterView(name, p, str(descriptions.get(p, "")), switched))
        views.extend(
            RuleView(r.id, r.src, r.dst, r.type, SAME_OBJECT, r.condition) for r in family.relations
        )
    views.extend(RuleView(r.id, r.src, r.dst, r.type, r.scope) for r in rules.cross_rules)
    return Knowledge(titles, tuple(types), tuple(parameters), tuple(views))


def binding_dict(binding: Binding) -> dict[str, Any]:
    """A binding as plain data: the answer artifact of a method."""
    return {
        "works": {w: {"type": b.type, "object": b.object} for w, b in binding.works.items()},
        "sections": {s: list(objs) for s, objs in binding.sections.items()},
        "conditions": {o: dict(p) for o, p in binding.conditions.items()},
        "unknown_pairs": [list(p) for p in binding.unknown_pairs],
    }
