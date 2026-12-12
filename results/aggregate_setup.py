# Copyright 2026 Antonio Pelusi
# SPDX-License-Identifier: Apache-2.0

from pathlib import Path

_PROJECT_ROOT = Path(__file__).resolve().parents[1]


def run(ctx):
    print("===========================| Setup started...\n")

    _init_paths(ctx)

    print("\n===========================| Setup completed.")


def _init_paths(ctx):
    ctx.synthetics_dir = _PROJECT_ROOT / "data" / "synthetics"
    ctx.plots_dir = _PROJECT_ROOT / "data" / "results"
    ctx.output_file = _PROJECT_ROOT / "data" / "results" / "results.csv"

    if not ctx.synthetics_dir.exists():
        raise FileNotFoundError(f"Synthetics directory not found: {ctx.synthetics_dir}")

    ctx.plots_dir.mkdir(parents=True, exist_ok=True)

    print(f"  {'plots_dir':<16}: {ctx.plots_dir}")
    print(f"  {'output_file':<16}: {ctx.output_file}")
