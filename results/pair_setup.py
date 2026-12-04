# Copyright 2026 Antonio Pelusi
# SPDX-License-Identifier: Apache-2.0

from pathlib import Path

from ._common import SYNTHETIC_PATTERN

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
    pairs = set()
    for path in ctx.synthetics_dir.glob("*.json"):
        m = SYNTHETIC_PATTERN.match(path.name)
        if m:
            pairs.add((m.group("model"), m.group("dataset")))

    if not pairs:
        raise FileNotFoundError("No synthetic files found in synthetics directory.")

    ctx.pairs = sorted(pairs)

    for model, dataset in ctx.pairs:
        print(f"  {'pair':<16}: {model} / {dataset}")
