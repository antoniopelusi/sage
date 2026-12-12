# Copyright 2026 Antonio Pelusi
# SPDX-License-Identifier: Apache-2.0

import json
from pathlib import Path

from ._common import identity

_PROJECT_ROOT = Path(__file__).resolve().parents[1]


def run(ctx):
    print("===========================| Setup started...\n")

    _init_paths(ctx)
    _discover_pairs(ctx)

    print("\n===========================| Setup completed.")


def _init_paths(ctx):
    ctx.synthetics_dir = _PROJECT_ROOT / "data" / "synthetics"

    if not ctx.synthetics_dir.exists():
        raise FileNotFoundError(f"Synthetics directory not found: {ctx.synthetics_dir}")


def _discover_pairs(ctx):
    runs_by_pair = {}
    for path in sorted(ctx.synthetics_dir.glob("*.json")):
        try:
            run = identity(json.loads(path.read_text(encoding="utf-8")))
        except (OSError, ValueError, KeyError, TypeError):
            continue
        runs_by_pair.setdefault((run["model"], run["dataset"]), []).append(
            {"path": path, "epsilon": run["epsilon"], "icl": run["icl"]}
        )

    if not runs_by_pair:
        raise FileNotFoundError("No synthetic files found in synthetics directory.")

    for (model, dataset), runs in runs_by_pair.items():
        seen = {}
        for run in runs:
            key = run["icl"] or run["epsilon"] or "no_dp"
            if key in seen:
                raise ValueError(
                    f"{seen[key].name} and {run['path'].name} are both {key} runs of "
                    f"{model} / {dataset}: delete or move one of them."
                )
            seen[key] = run["path"]

    ctx.runs_by_pair = runs_by_pair
    ctx.pairs = sorted(runs_by_pair)

    for model, dataset in ctx.pairs:
        print(f"  {'pair':<16}: {model} / {dataset}")
