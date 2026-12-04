# Copyright 2026 Antonio Pelusi
# SPDX-License-Identifier: Apache-2.0

import json
import re
from pathlib import Path

_PROJECT_ROOT = Path(__file__).resolve().parents[1]


def run(ctx):
    print("===========================| Setup started...\n")

    _init_paths_and_meta(ctx)

    print(f"  {'synthetic':<16}: {ctx.synthetic_file.name}")

    print("\n===========================| Setup completed.")


def _init_paths_and_meta(ctx):
    stem = Path(ctx.config_file).stem
    icl_suffix = "_icl" if stem.endswith("_icl") else ""
    stem_no_icl = stem[:-4] if icl_suffix else stem
    dp_match = re.search(r"_dp_(\d+(?:\.\d+)?)$", stem_no_icl)
    if dp_match:
        dataset_base_name = stem_no_icl[: dp_match.start()]
        epsilon_str = f"{float(dp_match.group(1)):g}"
        synthetic_file_name = (
            f"{dataset_base_name}_synthetic_dp_{epsilon_str}{icl_suffix}.json"
        )
    else:
        dataset_base_name = stem_no_icl
        synthetic_file_name = f"{dataset_base_name}_synthetic{icl_suffix}.json"

    ctx.synthetic_file = _PROJECT_ROOT / "data" / "synthetics" / synthetic_file_name
    if not ctx.synthetic_file.exists():
        raise FileNotFoundError(f"Synthetic file not found: {ctx.synthetic_file}")

    raw = json.loads(ctx.synthetic_file.read_text(encoding="utf-8"))
    config = raw.get("config") or {}

    ds_base = config["dataset"]["name"].split("/")[-1]
    dataset_dir = _PROJECT_ROOT / "data" / "datasets"

    type_map = {"int": int, "str": str, "float": float}
    required_fields = {
        k: type_map[v["type"]] for k, v in config["dataset"]["fields"].items()
    }

    target_entry = next(
        ((k, v) for k, v in config["dataset"]["fields"].items() if v["is_target"]),
        None,
    )
    ctx.target_field = target_entry[0] if target_entry else None
    ctx.target_type = type_map[target_entry[1]["type"]] if target_entry else None

    ctx.num_cols = [k for k, v in required_fields.items() if v in (int, float)]
    free_text = [
        k
        for k, v in config["dataset"]["fields"].items()
        if v["type"] == "str" and v["range"] is None
    ]
    ctx.cat_cols = [
        k for k, v in required_fields.items() if v is str and k not in free_text
    ]
    if free_text:
        print(f"  {'free text':<16}: {', '.join(free_text)} (excluded)")

    ctx.str_cols = [k for k, v in required_fields.items() if v is str]
    ctx.train_file = dataset_dir / f"{ds_base}_train.csv"
    ctx.test_file = (
        (dataset_dir / f"{ds_base}_test.csv")
        if config["dataset"]["test_fraction"] > 0
        else None
    )
