"""Run a binding method over projects x seeds; score each binding; log it all to MLflow.

  uv run python -m nir_project.methods.runner configs/sweep_binding_lexical.yaml [--limit N]
      [--dry-run]

For every (project, seed) the generator builds the estimate and the true binding; the method
gets only the estimate and the knowledge base (`BindingTask`) and returns a binding;
`score_binding` compares it with the truth through the shared `apply()` (ADR 0002, «Метрики»).

One parent MLflow run per sweep, one child run per (project, seed). Tables go to
`results/<sweep name>/`: `items.csv` (commit, config, project, seed, run id, metrics) and
`summary.csv` (mean and stdev per project over seeds, then the macro mean over projects).

Method `oracle` returns the true binding. It is built by the runner,
the only place that holds the truth. While the catalog has no estimate names, the
estimate carries canonical names, the run is tagged `catalog_incomplete` and its numbers are not
measurements.
"""

from __future__ import annotations

import argparse
import csv
import math
import statistics
import sys
import tempfile
from collections import defaultdict
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import mlflow
import yaml
from dotenv import load_dotenv

from nir_project.config import Settings, load_settings
from nir_project.methods.lexical import LexicalBinding
from nir_project.methods.task import BindingMethod, BindingOutput, BindingTask, build_knowledge
from nir_project.pipeline import current_commit
from nir_project.project.binding import apply
from nir_project.project.building import build_project, load_config, load_families
from nir_project.project.catalog import Catalog, load_catalog
from nir_project.project.estimate import Generated, estimate_dict, generate_estimate, settings_from
from nir_project.project.rules import RuleBase, load_rule_base
from nir_project.project.scoring import score_binding
from nir_project.verifier.model import Pair

DEFAULT_FAMILIES = Path("data/families")
DEFAULT_SOURCES = Path("data/sources.yaml")
DEFAULT_RULES = Path("data/rules/cross_object.yaml")
DEFAULT_CATALOG = Path("data/catalog/estimate_names.yaml")
ORACLE = "oracle"
SUMMARY_METRICS = (
    "main_recall",
    "main_precision",
    "main_fp_rate",
    "main_fp_budget_ok",
    "main_estimate_recall",
    "main_estimate_fp_rate",
    "cross_recall",
    "cross_fp",
    "cross_edges_false",
    "added_fp",
    "added_fn",
    "step_type_accuracy",
    "step_object_accuracy",
    "step_order_accuracy",
    "step_condition_accuracy",
    "edits",
    "binding_issues",
)


@dataclass(frozen=True)
class SweepConfig:
    name: str
    method: str  # lexical, embedding, llm-binding, pipeline, agent, oracle
    projects: tuple[Path, ...]
    seeds: tuple[int, ...]
    method_config: Path | None = None
    include_rules: bool = True  # llm-binding, pipeline, agent: put the rules into the prompts
    max_rounds: int = 3  # agent: rounds of the check and fixes
    ambiguous_names: bool | None = None  # None: as the project config says
    hide_missing: bool | None = None
    zone_nodes: bool | None = None
    stage: str = "binding"

    @classmethod
    def from_yaml(cls, path: Path) -> SweepConfig:
        with path.open(encoding="utf-8") as fh:
            raw: dict[str, Any] = yaml.safe_load(fh)
        return cls(
            name=str(raw["name"]),
            method=str(raw["method"]),
            projects=tuple(Path(p) for p in raw["projects"]),
            seeds=tuple(int(s) for s in raw["seeds"]),
            method_config=Path(raw["method_config"]) if raw.get("method_config") else None,
            include_rules=bool(raw.get("include_rules", True)),
            max_rounds=int(raw.get("max_rounds", 3)),
            ambiguous_names=raw.get("ambiguous_names"),
            hide_missing=raw.get("hide_missing"),
            zone_nodes=raw.get("zone_nodes"),
            stage=str(raw.get("stage", "binding")),
        )


@dataclass(frozen=True)
class Inputs:
    """Everything loaded once per sweep."""

    rules: RuleBase
    catalog: Catalog
    families_dir: Path


@dataclass(frozen=True)
class Job:
    """One (project, seed): the task for the method and what only the runner may see."""

    project: str
    seed: int
    generated: Generated
    non_relations: tuple[Pair, ...]
    task: BindingTask


@dataclass
class ItemResult:
    project: str
    seed: int
    run_id: str = ""
    metrics: dict[str, float] = field(default_factory=dict)
    error: str = ""


def load_inputs(
    families_dir: Path = DEFAULT_FAMILIES,
    sources: Path = DEFAULT_SOURCES,
    rules_path: Path = DEFAULT_RULES,
    catalog_path: Path = DEFAULT_CATALOG,
) -> Inputs:
    families = load_families(families_dir, sources)
    rules, rules_report = load_rule_base(families, rules_path)
    catalog, catalog_report = load_catalog(catalog_path, families)
    if not rules_report.ok or not catalog_report.ok:
        codes = sorted(rules_report.codes("error") | catalog_report.codes("error"))
        raise ValueError(f"cross rules or catalog fail their checks: {codes}")
    return Inputs(rules, catalog, families_dir)


def iter_jobs(cfg: SweepConfig, inputs: Inputs) -> Iterator[Job]:
    knowledge = build_knowledge(inputs.rules, inputs.families_dir)
    for path in cfg.projects:
        config = load_config(path)
        project = build_project(config, inputs.rules.families)
        for seed in cfg.seeds:
            settings = settings_from(
                config,
                seed=seed,
                ambiguous_names=cfg.ambiguous_names,
                hide_missing=cfg.hide_missing,
                zone_nodes=cfg.zone_nodes,
            )
            generated = generate_estimate(project, inputs.catalog, settings)
            work_of = {op: w for w, op in generated.origin.items()}
            non_relations = tuple(
                (work_of[a], work_of[b])
                for a, b in project.non_relations
                if a in work_of and b in work_of
            )
            task = BindingTask(generated.estimate, knowledge, seed)
            yield Job(project.name, seed, generated, non_relations, task)


def _flat_params(params: Mapping[str, Any], prefix: str = "") -> dict[str, str]:
    flat: dict[str, str] = {}
    for key, value in params.items():
        name = f"{prefix}{key}"
        if isinstance(value, Mapping):
            flat.update(_flat_params(value, f"{name}."))
        else:
            flat[name] = str(value)
    return flat


class Oracle:
    """Method 5: the true binding. Only the runner can build its output."""

    name = ORACLE
    model_family = ORACLE

    def params(self) -> Mapping[str, Any]:
        return {"version": "oracle-v1"}

    def predict(self, task: BindingTask) -> BindingOutput:
        raise RuntimeError("the oracle needs the truth: the runner answers for it")


def _predict(method: BindingMethod, job: Job) -> BindingOutput:
    if method.name == ORACLE:
        return BindingOutput(job.generated.truth)
    return method.predict(job.task)


def evaluate(inputs: Inputs, job: Job, out: BindingOutput) -> tuple[dict[str, float], str]:
    """Metrics of one binding and a YAML report of what went wrong."""
    score = score_binding(inputs.rules, job.generated.truth, out.binding, job.non_relations)
    metrics = score.flat()
    metrics.update({k: float(v) for k, v in out.cost.items()})
    metrics["parse_problems"] = float(len(out.problems))
    metrics["works"] = float(len(job.generated.estimate.works))
    metrics["canonical_names"] = float(job.generated.canonical_names)
    applied = apply(inputs.rules, out.binding)
    report = {
        "binding_issues": [
            {"code": i.code, "subject": i.subject, "message": i.message}
            for i in applied.report.issues
        ],
        "cross_missed": [list(p) for p in score.cross_missed],
        "cross_false": [list(p) for p in score.cross_false],
        "added": [
            {"id": w.id, "after": list(w.after), "before": list(w.before)} for w in applied.added
        ],
        "problems": list(out.problems),
    }
    return metrics, yaml.safe_dump(report, allow_unicode=True, sort_keys=False)


def run_sweep(
    cfg: SweepConfig,
    method: BindingMethod,
    inputs: Inputs,
    settings: Settings,
    config_path: Path,
    *,
    limit: int | None = None,
    log: Any = print,
) -> tuple[str, list[ItemResult]]:
    """Run the sweep; return the parent run id and one result per (project, seed)."""
    mlflow.set_tracking_uri(settings.mlflow_tracking_uri)
    mlflow.set_experiment(settings.mlflow_experiment_name)
    commit = current_commit()
    tags = {"stage": cfg.stage, "model_family": method.model_family, "commit": commit}
    method_params = _flat_params(method.params())
    jobs = list(iter_jobs(cfg, inputs))[:limit]
    incomplete = any(j.generated.canonical_names for j in jobs)
    items: list[ItemResult] = []

    with mlflow.start_run(run_name=cfg.name) as parent:
        mlflow.set_tags(
            {
                **tags,
                "dataset": ",".join(p.stem for p in cfg.projects),
                "sweep": cfg.name,
                "catalog_incomplete": str(incomplete).lower(),
            }
        )
        mlflow.log_params({**method_params, "seeds": ",".join(map(str, cfg.seeds))})
        mlflow.log_artifact(str(config_path))
        if cfg.method_config is not None:
            mlflow.log_artifact(str(cfg.method_config))

        for n, job in enumerate(jobs, 1):
            item = ItemResult(job.project, job.seed)
            with mlflow.start_run(run_name=f"{job.project}-s{job.seed}", nested=True) as child:
                item.run_id = str(child.info.run_id)
                mlflow.set_tags({**tags, "dataset": job.project})
                mlflow.log_params({**method_params, "seed": job.seed, "project": job.project})
                try:
                    out = _predict(method, job)
                except Exception as exc:  # one failed call must not lose the whole sweep
                    item.error = f"{type(exc).__name__}: {exc}"
                    mlflow.set_tag("error", item.error[:500])
                    log(f"[{n}/{len(jobs)}] {job.project} s{job.seed}: FAILED {item.error}")
                    items.append(item)
                    continue
                item.metrics, report = evaluate(inputs, job, out)
                mlflow.log_metrics(item.metrics)
                with tempfile.TemporaryDirectory() as tmp:
                    estimate = yaml.safe_dump(
                        estimate_dict(job.generated.estimate), allow_unicode=True, sort_keys=False
                    )
                    files = {**out.artifacts, "estimate.yaml": estimate, "score.yaml": report}
                    for name, text in files.items():
                        (Path(tmp) / name).write_text(text, encoding="utf-8")
                    mlflow.log_artifacts(tmp)
                m = item.metrics
                log(
                    f"[{n}/{len(jobs)}] {job.project} s{job.seed}: "
                    f"recall={m['main_recall']:.3f} fp_rate={m['main_fp_rate']:.3f} "
                    f"cross_fp={int(m['cross_fp'])} added_fp={int(m['added_fp'])} "
                    f"types={m['step_type_accuracy']:.2f} objects={m['step_object_accuracy']:.2f}"
                )
            items.append(item)

        for row in summarize(items):
            prefix = str(row["project"])
            mlflow.log_metrics(
                {f"{prefix}.{k}": float(v) for k, v in row.items() if isinstance(v, float)}
            )
        if incomplete:
            log(
                "warning: the catalog has no estimate names yet; these numbers are not measurements"
            )
        return str(parent.info.run_id), items


def summarize(items: Sequence[ItemResult]) -> list[dict[str, Any]]:
    """Mean and stdev per project over seeds, then the macro mean over projects."""
    by_project: dict[str, list[ItemResult]] = defaultdict(list)
    for item in items:
        by_project[item.project].append(item)
    rows: list[dict[str, Any]] = []
    for project, group in sorted(by_project.items()):
        ok = [i for i in group if not i.error]
        row: dict[str, Any] = {
            "project": project,
            "runs": len(group),
            "failed": len(group) - len(ok),
        }
        for key in SUMMARY_METRICS:
            values = [i.metrics[key] for i in ok if key in i.metrics]
            row[f"{key}_mean"] = statistics.fmean(values) if values else math.nan
            row[f"{key}_std"] = statistics.stdev(values) if len(values) > 1 else 0.0
        rows.append(row)
    if rows:
        macro: dict[str, Any] = {
            "project": "macro",
            "runs": sum(r["runs"] for r in rows),
            "failed": sum(r["failed"] for r in rows),
        }
        for key in SUMMARY_METRICS:
            means = [r[f"{key}_mean"] for r in rows if not math.isnan(r[f"{key}_mean"])]
            macro[f"{key}_mean"] = statistics.fmean(means) if means else math.nan
            macro[f"{key}_std"] = math.nan
        rows.append(macro)
    return rows


def write_results(
    out_dir: Path,
    items: Sequence[ItemResult],
    summary: Sequence[Mapping[str, Any]],
    *,
    commit: str,
    config_path: Path,
    parent_run_id: str,
) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    keys = sorted({k for i in items for k in i.metrics})
    with (out_dir / "items.csv").open("w", encoding="utf-8", newline="") as fh:
        writer = csv.writer(fh)
        writer.writerow(["commit", "config", "project", "seed", "run_id", "error", *keys])
        for i in items:
            writer.writerow(
                [commit, config_path.as_posix(), i.project, i.seed, i.run_id, i.error]
                + [i.metrics.get(k, "") for k in keys]
            )
    with (out_dir / "summary.csv").open("w", encoding="utf-8", newline="") as fh:
        columns = list(summary[0]) if summary else []
        writer = csv.writer(fh)
        writer.writerow(["commit", "config", "parent_run_id", *columns])
        for row in summary:
            writer.writerow(
                [commit, config_path.as_posix(), parent_run_id]
                + [f"{v:.4f}" if isinstance(v, float) else v for v in row.values()]
            )


LLM_METHODS = ("llm-binding", "pipeline", "agent")


def build_method(
    cfg: SweepConfig, settings: Settings, inputs: Inputs | None = None
) -> BindingMethod:
    """The method of a sweep; the agent also needs the rule base to run `apply()` itself."""
    if cfg.method == "lexical":
        return LexicalBinding()
    if cfg.method == "embedding":
        from nir_project.methods.embedding import DEFAULT_CONFIG, EmbeddingBinding

        return EmbeddingBinding.from_yaml(cfg.method_config or DEFAULT_CONFIG)
    if cfg.method == ORACLE:
        return Oracle()
    if cfg.method not in LLM_METHODS:
        raise SystemExit(f"unknown method '{cfg.method}'")

    from nir_project.baselines.llm import LLMConfig, OpenAICompatibleClient
    from nir_project.methods.llm_binding import LLMBinding
    from nir_project.methods.pipeline import AgentBinding, PipelineBinding

    if settings.model_api_key is None:
        raise SystemExit("MODEL_API_KEY is not set (.env)")
    llm_cfg = LLMConfig.from_yaml(cfg.method_config or Path("configs/binding_llm.yaml"))
    client = OpenAICompatibleClient(
        llm_cfg, settings.model_api_key.get_secret_value(), settings.model_base_url
    )
    if cfg.method == "llm-binding":
        return LLMBinding(llm_cfg, client, include_rules=cfg.include_rules)
    if cfg.method == "pipeline":
        return PipelineBinding(llm_cfg, client, include_rules=cfg.include_rules)
    if inputs is None:
        raise ValueError("the agent needs the rule base: pass the inputs")
    return AgentBinding(
        llm_cfg,
        client,
        inputs.rules,
        include_rules=cfg.include_rules,
        max_rounds=cfg.max_rounds,
    )


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m nir_project.methods.runner")
    ap.add_argument(
        "config", type=Path, help="sweep config, e.g. configs/sweep_binding_lexical.yaml"
    )
    ap.add_argument("--limit", type=int, default=None, help="run only the first N tasks")
    ap.add_argument("--dry-run", action="store_true", help="list the tasks, call nothing")
    args = ap.parse_args(argv)

    load_dotenv()
    settings = load_settings()
    cfg = SweepConfig.from_yaml(args.config)
    try:
        inputs = load_inputs()
    except (ValueError, OSError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2

    if args.dry_run:
        jobs = list(iter_jobs(cfg, inputs))[: args.limit]
        for j in jobs:
            g = j.generated
            print(
                f"{j.project} seed={j.seed} works={len(g.estimate.works)} "
                f"hidden={len(g.hidden)} canonical_names={g.canonical_names}"
            )
        print(f"{len(jobs)} task(s)")
        return 0

    method = build_method(cfg, settings, inputs)
    parent_id, items = run_sweep(cfg, method, inputs, settings, args.config, limit=args.limit)
    summary = summarize(items)
    out_dir = settings.results_dir / cfg.name
    write_results(
        out_dir,
        items,
        summary,
        commit=current_commit(),
        config_path=args.config,
        parent_run_id=parent_id,
    )
    print(f"\nparent run {parent_id}; tables in {out_dir}")
    for row in summary:
        print(
            f"  {row['project']:10} runs={row['runs']:3} failed={row['failed']} "
            f"recall={row['main_recall_mean']:.3f} fp_rate={row['main_fp_rate_mean']:.3f} "
            f"cross_fp={row['cross_fp_mean']:.1f} added_fp={row['added_fp_mean']:.1f} "
            f"types={row['step_type_accuracy_mean']:.2f} "
            f"objects={row['step_object_accuracy_mean']:.2f}"
        )
    return 0


if __name__ == "__main__":
    sys.exit(main())
