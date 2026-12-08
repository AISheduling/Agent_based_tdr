"""Rule base of a project (ADR 0002): family relations inside objects, cross-object rules between.

A rule inside an object is a family relation (`F1-R*`, `F2-R*`) with scope `same_object`.
A cross-object rule (`L-R*`, `data/rules/cross_object.yaml`) joins an external output of the lower
object and an external input of the upper one. For two floors

    F1-X08  SLAB.STRENGTH_LOAD -> OUT.NEXT_FLOOR_READY      (output of the lower floor)
    F1-X01  EXT.BASE_SLAB_READY -> FLR.AXES                (input of the upper floor)

give `L-R01: SLAB.STRENGTH_LOAD -> FLR.AXES` with scope `object_above`. The file keeps only the
claim that the output and the input are one state (its own status and sources); the rule gets the
basis and the sources of both parts and of that claim, and the weakest of the three statuses.
"""

from __future__ import annotations

import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml

from nir_project.verifier.checks import Issue, Report
from nir_project.verifier.model import (
    EXPERT_SOURCE,
    STATUSES,
    TYPES,
    Family,
    FormatError,
    Relation,
    SourceRef,
)

SAME_OBJECT = "same_object"
OBJECT_ABOVE = "object_above"
CROSS_SCOPES = (OBJECT_ABOVE,)
RULE_ID = re.compile(r"L-R\d+")


@dataclass(frozen=True)
class CrossRule:
    """A cross-object rule with basis, sources and status composed from its parts."""

    id: str
    src: str  # type of the work in the lower object
    dst: str  # type of the work in the upper object
    type: str
    scope: str
    composed_of: tuple[str, str]
    basis: tuple[str, ...]
    sources: tuple[SourceRef, ...]
    status: str | None


@dataclass(frozen=True)
class RuleBase:
    """Families (types and rules inside objects) plus the cross-object rules."""

    families: Mapping[str, Family]
    cross_rules: tuple[CrossRule, ...]

    def family_of_type(self) -> dict[str, str]:
        """Work type -> family name. Type ids are unique across families (prefixes differ)."""
        return {op.id: f.name for f in self.families.values() for op in f.operations}


def weaker_status(*statuses: str | None) -> str | None:
    """The least established of the statuses; None adds nothing."""
    known = [s for s in statuses if s is not None]
    if not known:
        return None
    return max(known, key=lambda s: STATUSES.index(s) if s in STATUSES else len(STATUSES))


def _error(code: str, message: str, subject: str) -> Issue:
    return Issue("error", code, message, subject)


def _str_list(value: Any, where: str) -> list[str]:
    if value is None:
        return []
    if not isinstance(value, list):
        raise FormatError(f"{where}: expected a list, got {type(value).__name__} {value!r}")
    return [str(v) for v in value]


def _sources(value: Any, where: str) -> tuple[SourceRef, ...]:
    refs: list[SourceRef] = []
    if value is None:
        return ()
    if not isinstance(value, list):
        raise FormatError(f"{where}: expected a list, got {type(value).__name__}")
    for item in value:
        if not isinstance(item, Mapping) or "source" not in item:
            raise FormatError(f"{where}: each source needs a 'source' key")
        locator = item.get("locator")
        note = item.get("note")
        refs.append(
            SourceRef(
                str(item["source"]),
                None if locator is None else str(locator),
                None if note is None else str(note),
            )
        )
    return tuple(refs)


def _interface_index(families: Mapping[str, Family]) -> dict[str, tuple[Family, Relation]]:
    return {r.id: (f, r) for f in families.values() for r in f.interface_relations}


def _check_parts(
    rid: str,
    src: str,
    dst: str,
    parts: Sequence[str],
    interfaces: Mapping[str, tuple[Family, Relation]],
) -> tuple[list[Issue], tuple[Relation, Relation] | None]:
    """The two parts exist, are an output then an input, and end at `src` and `dst`."""
    if len(parts) != 2:
        return [
            _error("cross_parts", f"composed_of must name two relations, got {parts}", rid)
        ], None
    issues: list[Issue] = []
    found = []
    for part in parts:
        if part not in interfaces:
            issues.append(_error("cross_parts", f"{part} is not an interface relation", rid))
        else:
            found.append(interfaces[part])
    if issues:
        return issues, None
    (lower, out_rel), (upper, in_rel) = found
    outputs = {e.id for e in lower.external_outputs}
    inputs = {e.id for e in upper.external_inputs}
    if out_rel.dst not in outputs or out_rel.src != src:
        issues.append(
            _error("cross_parts", f"{out_rel.id} must lead from {src} to an external output", rid)
        )
    if in_rel.src not in inputs or in_rel.dst != dst:
        issues.append(
            _error("cross_parts", f"{in_rel.id} must lead from an external input to {dst}", rid)
        )
    return issues, None if issues else (out_rel, in_rel)


def parse_cross_rules(
    raw: Mapping[str, Any], families: Mapping[str, Family], where: str = "cross rules"
) -> tuple[tuple[CrossRule, ...], Report]:
    """Parse and check the cross-object rules; a rule with an error is reported and left out.

    `FormatError` only for a wrong shape (no `rules` list, a rule without an id or ends).
    """
    items = raw.get("rules")
    if not isinstance(items, list):
        raise FormatError(f"{where}: 'rules' must be a list")
    interfaces = _interface_index(families)
    registry = next((f.sources for f in families.values() if f.sources is not None), None)
    rules: list[CrossRule] = []
    issues: list[Issue] = []
    seen: set[str] = set()
    for i, item in enumerate(items):
        if not isinstance(item, Mapping) or not {"id", "from", "to"} <= set(item):
            raise FormatError(f"{where}: rules[{i}] needs 'id', 'from' and 'to'")
        rid, src, dst = str(item["id"]), str(item["from"]), str(item["to"])
        own_status = None if item.get("status") is None else str(item["status"])
        own_sources = _sources(item.get("sources"), f"{where}: {rid}.sources")
        rule_issues: list[Issue] = []
        if not RULE_ID.fullmatch(rid):
            rule_issues.append(_error("cross_id", f"id must look like L-R<k>, got {rid}", rid))
        if rid in seen:
            rule_issues.append(_error("duplicate_id", f"id {rid} is used twice", rid))
        seen.add(rid)
        type_ = str(item.get("type", "mandatory"))
        if type_ not in TYPES or type_ == "conditional":
            rule_issues.append(_error("invalid_type", f"type '{type_}' is not allowed", rid))
        scope = str(item.get("scope", ""))
        if scope not in CROSS_SCOPES:
            rule_issues.append(_error("invalid_scope", f"scope must be one of {CROSS_SCOPES}", rid))
        if own_status is not None and own_status not in STATUSES:
            rule_issues.append(_error("invalid_status", f"unknown status '{own_status}'", rid))
        refs = [s.source for s in own_sources]
        if registry is not None:
            rule_issues.extend(
                _error("unknown_source", f"source {r} is not in the registry", rid)
                for r in refs
                if r not in registry
            )
        if EXPERT_SOURCE in refs and own_status != "expert_needed":
            rule_issues.append(
                _error("expert_unconfirmed", "an expert claim must be expert_needed", rid)
            )
        part_issues, parts = _check_parts(
            rid, src, dst, _str_list(item.get("composed_of"), f"{where}: {rid}"), interfaces
        )
        rule_issues.extend(part_issues)
        issues.extend(rule_issues)
        if rule_issues or parts is None:
            continue
        out_rel, in_rel = parts
        rules.append(
            CrossRule(
                id=rid,
                src=src,
                dst=dst,
                type=type_,
                scope=scope,
                composed_of=(out_rel.id, in_rel.id),
                basis=tuple(dict.fromkeys(out_rel.basis + in_rel.basis)),
                sources=tuple(dict.fromkeys(out_rel.sources + in_rel.sources + own_sources)),
                status=weaker_status(out_rel.status, in_rel.status, own_status),
            )
        )
    return tuple(rules), Report(tuple(issues))


def load_cross_rules(
    path: Path, families: Mapping[str, Family]
) -> tuple[tuple[CrossRule, ...], Report]:
    with path.open(encoding="utf-8") as fh:
        try:
            data = yaml.safe_load(fh)
        except yaml.YAMLError as exc:
            raise FormatError(f"{path}: invalid YAML: {exc}") from exc
    if not isinstance(data, dict):
        raise FormatError(f"{path}: top level must be a mapping")
    return parse_cross_rules(data, families, where=str(path))


def load_rule_base(
    families: Mapping[str, Family], cross_rules_path: Path
) -> tuple[RuleBase, Report]:
    """The rule base for `apply()`; the report lists the cross rules that were left out."""
    rules, report = load_cross_rules(cross_rules_path, families)
    return RuleBase(families=dict(families), cross_rules=rules), report
