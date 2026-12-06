"""Command line: assemble a project, check its reference, optionally write it out.

  python -m nir_project.project configs/projects/s2.yaml [--out project.yaml]

Exit codes: 0 the reference is valid, 1 the assembled reference fails its checks,
2 bad input (missing file, broken YAML, wrong config, or a family that fails its own checks).
"""

from __future__ import annotations

import argparse
import sys
from collections import Counter
from pathlib import Path
from typing import Any

import yaml

from nir_project.project.building import (
    Project,
    build_project,
    check_project,
    load_config,
    load_families,
)
from nir_project.verifier.checks import Report, check_family
from nir_project.verifier.model import Relation

DEFAULT_FAMILIES = Path("data/families")
DEFAULT_SOURCES = Path("data/sources.yaml")


def _print_report(report: Report, title: str, *, to_stderr: bool = False) -> None:
    out = sys.stderr if to_stderr else sys.stdout
    print(f"{title}: {len(report.errors)} error(s), {len(report.warnings)} warning(s)", file=out)
    for i in report.issues:
        where = f" [{i.instance}]" if i.instance else ""
        print(f"  {i.severity.upper():7} {i.code:28} {i.subject}: {i.message}{where}", file=out)


def _relation_dict(r: Relation) -> dict[str, Any]:
    return {
        "id": r.id,
        "from": r.src,
        "to": r.dst,
        "type": r.type,
        "basis": list(r.basis),
        "sources": [{"source": s.source, "locator": s.locator, "note": s.note} for s in r.sources],
        "status": r.status,
    }


def project_dict(project: Project) -> dict[str, Any]:
    """The project as plain data, for reading it with eyes or another program."""
    return {
        "name": project.name,
        "objects": [
            {
                "id": o.id,
                "family": o.instance.family.name,
                "params": dict(o.instance.params),
                "section": o.section,
                "level": o.level,
            }
            for o in project.objects
        ],
        "operations": [
            {"id": o.id, "name": o.name, "kind": o.kind, "object": o.object, "path": list(o.path)}
            for o in project.operations
        ],
        "relations": [_relation_dict(r) for r in project.relations],
        "cross_relations": [_relation_dict(r) for r in project.cross_relations],
        "non_relations": [list(p) for p in project.non_relations],
    }


def _print_summary(project: Project) -> None:
    per_object = Counter(o.object for o in project.operations)
    print(f"project {project.name}: {len(project.objects)} object(s)")
    for o in project.objects:
        params = ",".join(f"{k}={int(v)}" for k, v in sorted(o.instance.params.items()))
        label = o.instance.family.name + (f"[{params}]" if params else "")
        print(f"  {o.id:7} {label:60} {per_object[o.id]:3} operations")
    print(
        f"operations: {len(project.operations)}, relations inside objects: "
        f"{len(project.relations)}, between objects: {len(project.cross_relations)}"
    )
    for r in project.cross_relations:
        print(f"  {r.src} -> {r.dst}  ({r.status})")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="nir_project.project",
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("config", type=Path, help="project config, e.g. configs/projects/s2.yaml")
    parser.add_argument("--families", type=Path, default=DEFAULT_FAMILIES)
    parser.add_argument("--sources", type=Path, default=DEFAULT_SOURCES)
    parser.add_argument("--out", type=Path, default=None, help="write the project as YAML")
    args = parser.parse_args(argv)

    try:
        families = load_families(args.families, args.sources)
        broken = False
        for family in families.values():
            report = check_family(family)
            if not report.ok:
                _print_report(report, f"family {family.name}", to_stderr=True)
                broken = True
        if broken:
            print("error: a family fails its checks; nothing is assembled", file=sys.stderr)
            return 2
        project = build_project(load_config(args.config), families)
    except (ValueError, OSError) as exc:  # FormatError is a ValueError
        print(f"error: {exc}", file=sys.stderr)
        return 2

    _print_summary(project)
    report = check_project(project)
    _print_report(report, "reference")
    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        with args.out.open("w", encoding="utf-8") as fh:
            yaml.safe_dump(project_dict(project), fh, allow_unicode=True, sort_keys=False)
    return 0 if report.ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
