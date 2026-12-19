"""Command line: generate the estimate of a project and its true binding.

  python -m nir_project.project.generate configs/projects/s2.yaml [--seed 42]
      [--no-ambiguous-names] [--hide-missing] [--out-dir runs/estimates/s2-seed42]

Writes two files: `estimate.yaml` (what a method gets) and `truth.yaml` (the true binding, for the
verifier only). Settings come from the `estimate:` section of the project config; flags win.

Exit codes: 0 written, 2 bad input (missing file, broken YAML, wrong config, a family, the cross
rules or the catalog failing their checks).
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import yaml

from nir_project.project.binding import apply
from nir_project.project.building import build_project, load_config, load_families
from nir_project.project.catalog import load_catalog
from nir_project.project.estimate import (
    estimate_dict,
    generate_estimate,
    settings_from,
    truth_dict,
)
from nir_project.project.rules import load_rule_base
from nir_project.verifier.checks import Report, check_family

DEFAULT_FAMILIES = Path("data/families")
DEFAULT_SOURCES = Path("data/sources.yaml")
DEFAULT_RULES = Path("data/rules/cross_object.yaml")
DEFAULT_CATALOG = Path("data/catalog/estimate_names.yaml")


def _print_errors(report: Report, title: str) -> None:
    print(f"{title}: {len(report.errors)} error(s)", file=sys.stderr)
    for i in report.errors:
        print(f"  {i.code:22} {i.subject}: {i.message}", file=sys.stderr)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="nir_project.project.generate",
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("config", type=Path, help="project config, e.g. configs/projects/s2.yaml")
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument(
        "--no-ambiguous-names",
        dest="ambiguous_names",
        action="store_false",
        default=None,
        help="do not give one estimate name to types of different families",
    )
    parser.add_argument(
        "--hide-missing",
        dest="hide_missing",
        action="store_true",
        default=None,
        help="leave out works that usually have no estimate item (in_estimate: false)",
    )
    parser.add_argument(
        "--zone-nodes",
        dest="zone_nodes",
        action="store_true",
        default=None,
        help="end each path with the zone node (Стены, Перекрытие): a hint named after the type",
    )
    parser.add_argument("--families", type=Path, default=DEFAULT_FAMILIES)
    parser.add_argument("--sources", type=Path, default=DEFAULT_SOURCES)
    parser.add_argument("--rules", type=Path, default=DEFAULT_RULES)
    parser.add_argument("--catalog", type=Path, default=DEFAULT_CATALOG)
    parser.add_argument("--out-dir", type=Path, default=None)
    args = parser.parse_args(argv)

    try:
        families = load_families(args.families, args.sources)
        broken = False
        for family in families.values():
            report = check_family(family)
            if not report.ok:
                _print_errors(report, f"family {family.name}")
                broken = True
        rules, rules_report = load_rule_base(families, args.rules)
        if not rules_report.ok:
            _print_errors(rules_report, "cross rules")
            broken = True
        catalog, catalog_report = load_catalog(args.catalog, families)
        if not catalog_report.ok:
            _print_errors(catalog_report, "catalog")
            broken = True
        if broken:
            print("error: inputs fail their checks; nothing is generated", file=sys.stderr)
            return 2
        config = load_config(args.config)
        settings = settings_from(
            config,
            seed=args.seed,
            ambiguous_names=args.ambiguous_names,
            hide_missing=args.hide_missing,
            zone_nodes=args.zone_nodes,
        )
        project = build_project(config, families)
        generated = generate_estimate(project, catalog, settings)
    except (ValueError, OSError) as exc:  # FormatError is a ValueError
        print(f"error: {exc}", file=sys.stderr)
        return 2

    reference = apply(rules, generated.truth)
    out_dir = args.out_dir or Path("runs/estimates") / f"{project.name}-seed{settings.seed}"
    out_dir.mkdir(parents=True, exist_ok=True)
    for name, data in (
        ("estimate.yaml", estimate_dict(generated.estimate)),
        ("truth.yaml", truth_dict(generated)),
    ):
        with (out_dir / name).open("w", encoding="utf-8") as fh:
            yaml.safe_dump(data, fh, allow_unicode=True, sort_keys=False)

    n = len(generated.estimate.works)
    print(f"estimate {project.name}, seed {settings.seed}: {n} works -> {out_dir}")
    print(
        f"  hidden: {len(generated.hidden)}, added back by technology: {len(reference.added)}, "
        f"reference edges: {len(reference.edges)}"
    )
    warnings = catalog_report.warnings
    if generated.canonical_names:
        print(
            f"  warning: {generated.canonical_names} of {n} works carry the canonical name "
            "(catalog not filled): fine for debugging, not for measurements"
        )
    if warnings:
        print(f"  catalog: {len(warnings)} warning(s) (unset in_estimate, types without names)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
