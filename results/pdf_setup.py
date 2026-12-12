# Copyright 2026 Antonio Pelusi
# SPDX-License-Identifier: Apache-2.0

from pathlib import Path

_PROJECT_ROOT = Path(__file__).resolve().parents[1]


def run(ctx):
    print("===========================| Setup started...\n")

    _init_paths(ctx)

    print("\n===========================| Setup completed.")


def _init_paths(ctx):
    ctx.results_dir = _PROJECT_ROOT / "data" / "results"
    ctx.output_file = ctx.results_dir / "results.pdf"

    if not ctx.results_dir.exists():
        raise FileNotFoundError(f"Results directory not found: {ctx.results_dir}")

    print(f"  {'results_dir':<16}: {ctx.results_dir}")
    print(f"  {'output_file':<16}: {ctx.output_file}")
