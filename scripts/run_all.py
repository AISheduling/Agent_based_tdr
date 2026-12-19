"""Run every binding sweep: six methods, two estimate modes.

    uv run python scripts/run_all.py              # everything; methods 2-4 call the model
    uv run python scripts/run_all.py --free       # oracle, lexical, embedding: no API calls
    uv run python scripts/run_all.py --limit 1    # the first (project, seed) of every sweep
    uv run python scripts/run_all.py --dry-run    # list the tasks, call nothing

Sweeps run one after another; a failed one is reported and the rest go on. Each sweep writes
results/<sweep name>/items.csv and summary.csv and prints its MLflow parent run.
"""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
FREE = ("oracle", "lexical", "embedding")  # no model API calls
MODEL = ("llm", "pipeline", "agent")
MODES = ("", "_estimate")  # all works; the real estimate (hide_missing)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--free", action="store_true", help="only methods without API calls")
    ap.add_argument("--limit", type=int, default=None, help="the first N tasks of every sweep")
    ap.add_argument("--dry-run", action="store_true", help="list the tasks, call nothing")
    args = ap.parse_args()

    try:
        dirty = subprocess.run(
            ["git", "status", "--porcelain", "--", "src", "configs", "data"],
            capture_output=True,
            text=True,
            cwd=ROOT,
        ).stdout.strip()
    except OSError:  # no git: the runner tags the runs 'unknown'
        dirty = ""
    if dirty and not args.dry_run:
        print("warning: uncommitted changes in src/, configs/ or data/;")
        print("the runs get the tag of the last commit, not of this code:\n" + dirty + "\n")

    methods = FREE if args.free else FREE + MODEL
    configs = [
        ROOT / "configs" / f"sweep_binding_{m}{mode}.yaml" for mode in MODES for m in methods
    ]
    failed: list[str] = []
    for n, config in enumerate(configs, 1):
        print(f"\n=== [{n}/{len(configs)}] {config.name}", flush=True)
        cmd = [sys.executable, "-m", "nir_project.methods.runner", str(config)]
        if args.limit is not None:
            cmd += ["--limit", str(args.limit)]
        if args.dry_run:
            cmd.append("--dry-run")
        if subprocess.run(cmd, cwd=ROOT).returncode != 0:
            failed.append(config.name)

    print(f"\n{len(configs) - len(failed)} of {len(configs)} sweeps finished")
    for name in failed:
        print(f"FAILED: {name}")
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
