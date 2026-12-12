# Copyright 2026 Antonio Pelusi
# SPDX-License-Identifier: Apache-2.0

import json

import pandas as pd


def run(ctx):
    print("===========================| LoadData started...\n")

    _load_datasets(ctx)

    print(f"  {'synthetic':<16}: {len(ctx.synt_df)} records")

    print("\n===========================| LoadData completed.")


def _load_datasets(ctx):
    raw = json.loads(ctx.synthetic_file.read_text(encoding="utf-8"))

    ctx.raw = raw
    ctx.synt_df = pd.DataFrame(raw.get("records", []))

    train_file = ctx.train_file
    test_file = ctx.test_file

    read = {
        "dtype": {c: str for c in ctx.str_cols},
        "keep_default_na": False,
        "na_values": [""],
    }

    if train_file and train_file.exists():
        ctx.train_df = pd.read_csv(train_file, **read)
    else:
        ctx.train_df = None

    if test_file and test_file.exists():
        ctx.test_df = pd.read_csv(test_file, **read)
    else:
        ctx.test_df = None
