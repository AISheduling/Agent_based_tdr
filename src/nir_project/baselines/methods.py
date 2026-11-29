"""What every baseline looks like to the runner: a task in, a graph with cost and artifacts out.

A `Task` holds only what a method may see. The LLM baselines read `package`; a classical baseline
that copies the template "as written" may read `meta`: the family file reduced to operation ids,
names, kinds, `schedule_row` and `ttk`. The family instance with its reference relations, and the
`requires` / `produces` the reference is built from, stay in the runner and never reach a method.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any, Protocol

from nir_project.baselines.package import Package
from nir_project.verifier.model import Graph

# What a method may read about an operation in `meta`: no `requires`, `produces` or `note`.
META_OPERATION_FIELDS = ("id", "name", "kind", "schedule_row", "ttk")


@dataclass(frozen=True)
class Task:
    package: Package
    meta: Mapping[str, Any]


def public_meta(raw: Mapping[str, Any]) -> dict[str, Any]:
    """The family file without what the reference is built from."""
    return {
        "family": raw.get("family"),
        "name": raw.get("name"),
        "scope": raw.get("scope"),
        "operations": [
            {k: op[k] for k in META_OPERATION_FIELDS if k in op}
            for op in raw.get("operations") or ()
        ],
    }


@dataclass(frozen=True)
class MethodOutput:
    graph: Graph
    cost: Mapping[str, float] = field(default_factory=dict)  # tokens, seconds, calls
    artifacts: Mapping[str, str] = field(default_factory=dict)  # file name -> text
    problems: tuple[str, ...] = ()  # what the method dropped while building the graph


class Method(Protocol):
    name: str
    model_family: str  # MLflow tag: llm-structured, template, ...

    def params(self) -> Mapping[str, Any]:
        """Everything that changes the output; logged as run parameters."""
        ...

    def predict(self, task: Task) -> MethodOutput: ...
