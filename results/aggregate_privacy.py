# Copyright 2026 Antonio Pelusi
# SPDX-License-Identifier: Apache-2.0

from ._plot import (
    apply_style,
    common_ylim,
    grouped_line,
    make_figure,
    no_icl,
    save_plot,
)


def run(ctx):
    print("===========================| Privacy started...\n")

    apply_style()
    _plot_dcr(ctx)
    _plot_mia_auc(ctx)

    print("\n===========================| Privacy completed.")


def _plot_dcr(ctx):
    df = ctx.metrics_df
    if df is None or df.empty or df["dcr_ratio"].isna().all():
        print(f"  {'dcr':<16}: {'skipped':<18} (no data)")
        return

    datasets = sorted(df["dataset"].unique())
    for dataset in datasets:
        sub = df[df["dataset"] == dataset]
        if sub["dcr_ratio"].isna().all():
            continue
        for dynamic in (False, True):
            _, ax = make_figure()
            grouped_line(
                ax,
                no_icl(sub) if dynamic else sub,
                y_col="dcr_ratio",
                title=f"DCR ratio — {dataset} (across models and privacy levels)",
                ylabel="Ratio  [> 1 = safe]",
                baseline=(1.0, "Neutral threshold"),
                ylim=common_ylim(df, "dcr_ratio") if dynamic else None,
            )
            save_plot(ctx, f"privacy_dcr_{dataset}" + ("_dynamic" if dynamic else ""))


def _plot_mia_auc(ctx):
    df = ctx.metrics_df
    if df is None or df.empty or df["mia_auc"].isna().all():
        print(f"  {'mia_auc':<16}: {'skipped':<18} (no data)")
        return

    datasets = sorted(df["dataset"].unique())
    for dataset in datasets:
        sub = df[df["dataset"] == dataset]
        if sub["mia_auc"].isna().all():
            continue
        for dynamic in (False, True):
            _, ax = make_figure()
            grouped_line(
                ax,
                no_icl(sub) if dynamic else sub,
                y_col="mia_auc",
                title=f"MIA AUC-ROC — {dataset} (across models and privacy levels)",
                ylabel="AUC-ROC  [0.5 = no leakage, 1.0 = full memorisation]",
                baseline=(0.5, "Random baseline"),
                ylim=common_ylim(df, "mia_auc") if dynamic else (0.0, 1.05),
            )
            save_plot(
                ctx, f"privacy_mia_auc_{dataset}" + ("_dynamic" if dynamic else "")
            )
