# Copyright 2026 Antonio Pelusi
# SPDX-License-Identifier: Apache-2.0

import json
import re
from pathlib import Path

import pandas as pd

from ._common import get as _get

_PROJECT_ROOT = Path(__file__).resolve().parents[1]


def run(ctx):
    print("===========================| LoadData started...\n")

    _init_pair(ctx)
    _discover_runs(ctx)
    _load_metrics(ctx)

    print("\n===========================| LoadData completed.")


def _init_pair(ctx):
    ctx.plots_dir = _PROJECT_ROOT / "data" / "results" / f"{ctx.model}_{ctx.dataset}"
    ctx.plots_dir.mkdir(parents=True, exist_ok=True)

    print(f"  {'model':<16}: {ctx.model}")
    print(f"  {'dataset':<16}: {ctx.dataset}")


def _discover_runs(ctx):
    pattern = re.compile(
        rf"^{re.escape(ctx.model)}_{re.escape(ctx.dataset)}_synthetic(?:_dp_(\d+(?:\.\d+)?))?(_icl)?\.json$"
    )
    runs = []
    for path in sorted(ctx.synthetics_dir.glob("*.json")):
        match = pattern.match(path.name)
        if match is None:
            continue
        epsilon_str = match.group(1)
        is_icl = match.group(2) is not None
        epsilon = None if epsilon_str is None else float(epsilon_str)
        if is_icl:
            label = "icl"
        elif epsilon is None:
            label = "no_dp"
        else:
            label = f"dp_{epsilon_str}"
        runs.append({"path": path, "label": label, "epsilon": epsilon, "icl": is_icl})

    runs.sort(key=_sort_key)

    if not runs:
        raise FileNotFoundError(
            f"No synthetic files found for: {ctx.model} / {ctx.dataset}"
        )

    ctx.runs = runs
    for r in runs:
        print(f"  {r['label']:<16}: {r['path'].name}")


def _load_metrics(ctx):
    rows = []
    trtr_row = None

    for run in ctx.runs:
        raw = json.loads(run["path"].read_text(encoding="utf-8"))
        m = raw.get("metrics") or {}
        derived = raw.get("derived") or {}
        records = raw.get("records") or []
        discarded = raw.get("discarded") or []

        total_attempts = len(records) + len(discarded)
        discarded_count = len(discarded)
        discarded_pct = (
            100.0 * discarded_count / total_attempts if total_attempts > 0 else None
        )

        rows.append(
            {
                "run": run["label"],
                "epsilon": run["label"]
                if run["epsilon"] is None
                else f"{run['epsilon']:g}",
                "dp_epsilon": _get(derived, "epsilon_achieved"),
                "dp_delta": _get(derived, "delta"),
                "dp_sigma": _get(derived, "sigma"),
                "total_attempts": total_attempts,
                "discarded_count": discarded_count,
                "discarded_pct": discarded_pct,
                "tvd_numerical": _get(m, "fidelity", "tvd", "numerical"),
                "tvd_categorical": _get(m, "fidelity", "tvd", "categorical"),
                "tvd_total": _get(m, "fidelity", "tvd", "total"),
                "corr_max_error": _get(m, "fidelity", "correlation", "max_error"),
                "corr_total_error": _get(m, "fidelity", "correlation", "total_error"),
                "corr_worst_pair": _get(m, "fidelity", "correlation", "worst_pair"),
                "tstr_metric_name": _get(m, "utility", "metric_name"),
                "tstr_tree_mean": _get(m, "utility", "tstr_tree", "mean"),
                "tstr_tree_std": _get(m, "utility", "tstr_tree", "std"),
                "tstr_lr_mean": _get(m, "utility", "tstr_lr", "mean"),
                "tstr_lr_std": _get(m, "utility", "tstr_lr", "std"),
                "tstr_rf_mean": _get(m, "utility", "tstr_rf", "mean"),
                "tstr_rf_std": _get(m, "utility", "tstr_rf", "std"),
                "tstr_mlp_mean": _get(m, "utility", "tstr_mlp", "mean"),
                "tstr_mlp_std": _get(m, "utility", "tstr_mlp", "std"),
                "dcr_mean_synt_to_train": _get(m, "privacy", "dcr_mean_synt_to_train"),
                "dcr_train_mean": _get(m, "privacy", "dcr_train_mean"),
                "dcr_ratio": _get(m, "privacy", "dcr_ratio"),
                "qi_count_train": _get(m, "privacy", "qi_count_train"),
                "qi_count_synt": _get(m, "privacy", "qi_count_synt"),
                "qi_train": _get(m, "privacy", "qi_train"),
                "qi_synt": _get(m, "privacy", "qi_synt"),
                "direct_excluded": _get(m, "privacy", "direct_excluded"),
                "mia_auc": _get(m, "privacy", "dcr_mia", "auc"),
                "mia_accuracy": _get(m, "privacy", "dcr_mia", "accuracy"),
                "mia_tpr_at_fpr_01": _get(m, "privacy", "dcr_mia", "tpr_at_fpr_01"),
                "mia_tpr_at_fpr_1": _get(m, "privacy", "dcr_mia", "tpr_at_fpr_1"),
                "mia_num_auc": _get(m, "privacy", "dcr_mia_num", "auc"),
                "mia_num_accuracy": _get(m, "privacy", "dcr_mia_num", "accuracy"),
                "mia_num_tpr_at_fpr_01": _get(
                    m, "privacy", "dcr_mia_num", "tpr_at_fpr_01"
                ),
                "mia_num_tpr_at_fpr_1": _get(
                    m, "privacy", "dcr_mia_num", "tpr_at_fpr_1"
                ),
                "mia_cat_auc": _get(m, "privacy", "dcr_mia_cat", "auc"),
                "mia_cat_accuracy": _get(m, "privacy", "dcr_mia_cat", "accuracy"),
                "mia_cat_tpr_at_fpr_01": _get(
                    m, "privacy", "dcr_mia_cat", "tpr_at_fpr_01"
                ),
                "mia_cat_tpr_at_fpr_1": _get(
                    m, "privacy", "dcr_mia_cat", "tpr_at_fpr_1"
                ),
            }
        )

        if trtr_row is None and _get(m, "utility", "trtr_tree", "mean") is not None:
            trtr_row = {
                "run": "train",
                "epsilon": None,
                "tstr_metric_name": _get(m, "utility", "metric_name"),
                "tstr_tree_mean": _get(m, "utility", "trtr_tree", "mean"),
                "tstr_tree_std": _get(m, "utility", "trtr_tree", "std"),
                "tstr_lr_mean": _get(m, "utility", "trtr_lr", "mean"),
                "tstr_lr_std": _get(m, "utility", "trtr_lr", "std"),
                "tstr_rf_mean": _get(m, "utility", "trtr_rf", "mean"),
                "tstr_rf_std": _get(m, "utility", "trtr_rf", "std"),
                "tstr_mlp_mean": _get(m, "utility", "trtr_mlp", "mean"),
                "tstr_mlp_std": _get(m, "utility", "trtr_mlp", "std"),
            }

    ctx.metrics_df = pd.DataFrame(rows)
    ctx.trtr_row = trtr_row

    print(f"  {'loaded':<16}: {len(rows)} runs")


def _sort_key(r):
    if r["icl"]:
        return (0, 0.0)
    if r["epsilon"] is None:
        return (1, 0.0)
    return (2, -r["epsilon"])
