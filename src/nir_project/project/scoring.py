"""Scores of a method's binding against the true binding of an estimate (ADR 0002, «Метрики»).

Both bindings go through the same `apply()`. Closures are taken on the full graphs, added works
included, and then restricted to the works scored; the restricted closures are scored by
`compute_metrics` of ADR 0001, mask included.

* main          - pairs of the estimate works and of the works the reference adds by technology
                  (acceptance, control, works priced inside another estimate item). An added work is
                  the same node in both graphs when its object and type agree (`+<object>/<type>`),
                  so a work the answer fails to add leaves its pairs missed. A work only the answer
                  adds is not scored here: it usually stands for an estimate work the method did not
                  recognise, and that error is scored once, by the pairs of that estimate work, by
                  the type accuracy and by `added`; the order through it still counts;
* main_estimate - pairs of estimate works only;
* cross         - `main` for pairs whose works are on different true objects, plus the list of
                  direct cross-object edges (found, missed, false);
* added     - works added by technology, compared with the reference by (object, type);
* steps     - accuracy of types, objects, object order and conditions, and the main score with
              one part of the method's binding replaced by the true one;
* edits     - edges and works a planner would have to fix by hand.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field, replace

from nir_project.project.binding import Applied, Binding, WorkBinding, apply
from nir_project.project.rules import RuleBase
from nir_project.verifier.closure import transitive_closure
from nir_project.verifier.compare import CONFIRMED, Metrics, compute_metrics, is_confirmed
from nir_project.verifier.model import Edge, Graph, Pair

STEPS = ("types", "objects", "conditions")


@dataclass(frozen=True)
class AddedScore:
    tp: int  # added, and really missing from the estimate
    fp: int  # added, but the work is in the estimate or not on the object at all
    fn: int  # missing from the estimate, but not added
    fp_in_estimate: int  # the work is in the estimate: the method did not recognise it
    fp_not_on_object: int  # the technology does not put the work there: wrong object or condition


@dataclass(frozen=True)
class StepScore:
    type_accuracy: float
    object_accuracy: float
    order_accuracy: float  # sections whose objects the method orders as the truth does
    condition_accuracy: float
    substituted: Mapping[str, Metrics] = field(default_factory=dict)  # part made true -> main


@dataclass(frozen=True)
class EstimateScore:
    main: Metrics
    main_estimate: Metrics
    cross: Metrics
    cross_found: tuple[Pair, ...]
    cross_missed: tuple[Pair, ...]
    cross_false: tuple[Pair, ...]
    added: AddedScore
    steps: StepScore
    edits: int
    binding_issues: int  # errors `apply()` reports for the method's binding

    def flat(self) -> dict[str, float]:
        """Numbers for a results table or MLflow: main_*, cross_*, added_*, step_*, edits."""
        out: dict[str, float] = {}
        for prefix, m in (
            ("main", self.main),
            ("main_estimate", self.main_estimate),
            ("cross", self.cross),
        ):
            for k, v in m.as_dict().items():
                out[f"{prefix}_{k}"] = float(v)
        out["cross_edges_found"] = len(self.cross_found)
        out["cross_edges_missed"] = len(self.cross_missed)
        out["cross_edges_false"] = len(self.cross_false)
        for k, v in vars(self.added).items():
            out[f"added_{k}"] = float(v)
        s = self.steps
        out["step_type_accuracy"] = s.type_accuracy
        out["step_object_accuracy"] = s.object_accuracy
        out["step_order_accuracy"] = s.order_accuracy
        out["step_condition_accuracy"] = s.condition_accuracy
        for part, m in s.substituted.items():
            out[f"step_true_{part}_recall"] = m.recall
            out[f"step_true_{part}_fp_rate"] = m.fp_rate
        out["edits"] = float(self.edits)
        out["binding_issues"] = float(self.binding_issues)
        return out


# --- closures restricted to the estimate ----------------------------------------------------------


def _mandatory(applied: Applied) -> list[Pair]:
    return [(e.src, e.dst) for e in applied.edges if e.type == "mandatory"]


def _within(pairs: Iterable[Pair], works: frozenset[str]) -> set[Pair]:
    return {(a, b) for a, b in pairs if a in works and b in works}


def reference_view(reference: Applied, works: frozenset[str]) -> Graph:
    """The reference closures on the full graph, restricted to `works`, as one graph whose
    closures are the restricted ones: confirmed pairs carry `source_checked`, the others
    `expert_needed`; pairs that only `unknown` edges add come as `unknown` edges."""
    full = _within(transitive_closure(_mandatory(reference)), works)
    conf = _within(
        transitive_closure(
            (e.src, e.dst)
            for e in reference.edges
            if e.type == "mandatory" and is_confirmed(e.status)
        ),
        works,
    )
    poss = _within(
        transitive_closure(
            (e.src, e.dst) for e in reference.edges if e.type in ("mandatory", "unknown")
        ),
        works,
    )
    edges = [Edge(a, b, status=CONFIRMED if (a, b) in conf else "expert_needed") for a, b in full]
    edges += [Edge(a, b, type="unknown") for a, b in poss - full]
    edges += [
        Edge(e.src, e.dst, type="preferred")
        for e in reference.edges
        if e.type == "preferred" and e.src in works and e.dst in works
    ]
    return Graph(operations=works, edges=tuple(edges))


def answer_view(answer: Applied, works: frozenset[str]) -> Graph:
    """The answer's closure on its full graph, restricted to `works`, plus its unknown pairs."""
    pairs = _within(transitive_closure(_mandatory(answer)), works)
    edges = [Edge(a, b) for a, b in pairs]
    edges += [Edge(a, b, type="unknown") for a, b in answer.unknown_pairs]
    return Graph(operations=works, edges=tuple(edges))


# --- parts of the score ---------------------------------------------------------------------------


def _nodes(works: frozenset[str], *applied: Applied) -> frozenset[str]:
    """The estimate works and every work the given graphs add by technology."""
    return works | {w.id for a in applied for w in a.added}


def _object_map(applied: Applied, truth: Binding) -> dict[str, str]:
    """Node -> true object: estimate works by the truth, added works by their own object."""
    objects = {w: b.object for w, b in truth.works.items()}
    objects.update({w.id: w.object for w in applied.added})
    return objects


def _cross_edges(applied: Applied, objects: Mapping[str, str]) -> set[Pair]:
    return {
        (e.src, e.dst)
        for e in applied.edges
        if e.type == "mandatory"
        and e.src in objects
        and e.dst in objects
        and objects[e.src] != objects[e.dst]
    }


def _added(reference: Applied, answer: Applied, truth: Binding) -> AddedScore:
    ref = {(w.object, w.type) for w in reference.added}
    got = {(w.object, w.type) for w in answer.added}
    in_estimate = {(b.object, b.type) for b in truth.works.values() if b.type is not None}
    false = got - ref
    return AddedScore(
        tp=len(got & ref),
        fp=len(false),
        fn=len(ref - got),
        fp_in_estimate=len(false & in_estimate),
        fp_not_on_object=len(false - in_estimate),
    )


def _share(hits: int, total: int) -> float:
    return hits / total if total else 1.0


def _accuracy(truth: Binding, predicted: Binding) -> tuple[float, float, float, float]:
    works = list(truth.works)
    got = {w: predicted.works.get(w, WorkBinding(None, "")) for w in works}
    types = sum(got[w].type == truth.works[w].type for w in works)
    objects = sum(got[w].object == truth.works[w].object for w in works)
    order = sum(predicted.sections.get(s) == objs for s, objs in truth.sections.items())
    cells = [(o, p, v) for o, params in truth.conditions.items() for p, v in params.items()]
    conditions = sum(predicted.conditions.get(o, {}).get(p, False) == v for o, p, v in cells)
    return (
        _share(types, len(works)),
        _share(objects, len(works)),
        _share(order, len(truth.sections)),
        _share(conditions, len(cells)),
    )


def _substituted(truth: Binding, predicted: Binding, part: str) -> Binding:
    """The method's binding with one part replaced by the true one."""
    if part == "types":
        works = {
            w: WorkBinding(truth.works[w].type, b.object)
            for w, b in predicted.works.items()
            if w in truth.works
        }
        return replace(predicted, works=works)
    if part == "objects":
        works = {
            w: WorkBinding(b.type, truth.works[w].object)
            for w, b in predicted.works.items()
            if w in truth.works
        }
        return replace(predicted, works=works, sections=truth.sections)
    if part == "conditions":
        return replace(predicted, conditions=truth.conditions)
    raise ValueError(f"unknown part {part}")


def _reduction(pairs: set[Pair]) -> set[Pair]:
    """Transitive reduction of a closed, acyclic set of pairs."""
    succ: dict[str, set[str]] = {}
    for a, b in pairs:
        succ.setdefault(a, set()).add(b)
    return {(a, b) for a, b in pairs if not any((c, b) in pairs for c in succ[a] if c != b)}


def _edits(ref_view: Graph, ans_view: Graph, added: AddedScore) -> int:
    ref = {(e.src, e.dst) for e in ref_view.edges if e.type == "mandatory"}
    ans = {(e.src, e.dst) for e in ans_view.edges if e.type == "mandatory"}
    if any((b, a) in ans for a, b in ans):  # a cycle: every answer edge is to be redone
        return len(ans) + len(_reduction(ref)) + added.fp + added.fn
    wrong = _reduction(ans) - ref
    missing = _reduction(ref) - ans
    return len(wrong) + len(missing) + added.fp + added.fn


# --- the score ------------------------------------------------------------------------------------


def score_binding(
    rules: RuleBase,
    truth: Binding,
    predicted: Binding,
    non_relations: Sequence[Pair] = (),
) -> EstimateScore:
    """Score `predicted` against `truth`; both are bindings of the same estimate works.

    `non_relations` are confirmed independences between estimate works (for `fp_on_non_relation`).
    """
    works = frozenset(truth.works)
    reference = apply(rules, truth)
    answer = apply(rules, predicted)
    nodes = _nodes(works, reference)
    ref_view = reference_view(reference, nodes)
    ans_view = answer_view(answer, nodes)
    main = compute_metrics(ref_view, ans_view, non_relations)
    ref_estimate = reference_view(reference, works)
    ans_estimate = answer_view(answer, works)
    main_estimate = compute_metrics(ref_estimate, ans_estimate, non_relations)

    objects = {**_object_map(answer, truth), **_object_map(reference, truth)}

    def across(pair: Pair) -> bool:
        return objects[pair[0]] != objects[pair[1]]

    cross = compute_metrics(ref_view, ans_view, non_relations, scope=across)

    ref_cross = _cross_edges(reference, _object_map(reference, truth))
    ans_cross = _cross_edges(answer, _object_map(answer, truth))
    added = _added(reference, answer, truth)

    type_acc, object_acc, order_acc, condition_acc = _accuracy(truth, predicted)
    substituted = {}
    for part in STEPS:
        sub = apply(rules, _substituted(truth, predicted, part))
        substituted[part] = compute_metrics(ref_view, answer_view(sub, nodes))
    return EstimateScore(
        main=main,
        main_estimate=main_estimate,
        cross=cross,
        cross_found=tuple(sorted(ref_cross & ans_cross)),
        cross_missed=tuple(sorted(ref_cross - ans_cross)),
        cross_false=tuple(sorted(ans_cross - ref_cross)),
        added=added,
        steps=StepScore(type_acc, object_acc, order_acc, condition_acc, substituted),
        edits=_edits(ref_estimate, ans_estimate, added),
        binding_issues=len(answer.report.errors),
    )
