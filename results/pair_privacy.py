# Copyright 2026 Antonio Pelusi
# SPDX-License-Identifier: Apache-2.0

from ._plot import (
    C_PRIMARY,
    C_SECONDARY,
    C_TERTIARY,
    apply_style,
    line_plot,
    make_figure,
    save_plot,
)


def run(ctx):
    print("===========================| Privacy started...\n")

    apply_style()
    _plot_dcr(ctx)
    _plot_dcr_absolute(ctx)
    _plot_qi(ctx)
    _plot_mia_auc(ctx)
    _plot_mia_accuracy(ctx)
    _plot_mia_tpr_01(ctx)
    _plot_mia_tpr_1(ctx)

    print("\n===========================| Privacy completed.")


def _plot_dcr(ctx):
    df = ctx.metrics_df
    if df is None or df.empty or df["dcr_ratio"].isna().all():
        print(f"  {'dcr':<16}: {'skipped':<18} (no data)")
        return

    _, ax = make_figure()
    line_plot(
        ax,
        df,
        y_cols=["dcr_ratio"],
        labels=["DCR ratio"],
        colors=[C_PRIMARY],
        title="DCR ratio — synthetic-to-train distance vs train-to-train reference",
        ylabel="Ratio  [> 1 = safe]",
        baseline=(1.0, "Neutral threshold"),
    )
    save_plot(ctx, "privacy_dcr")


def _plot_dcr_absolute(ctx):
    df = ctx.metrics_df
    if df is None or df.empty or df["dcr_mean_synt_to_train"].isna().all():
        print(f"  {'dcr_absolute':<16}: {'skipped':<18} (no data)")
        return

    _, ax = make_figure()
    line_plot(
        ax,
        df,
        y_cols=["dcr_mean_synt_to_train"],
        labels=["Synt → Train (mean DCR)"],
        colors=[C_PRIMARY],
        title="DCR — absolute distances across runs",
        ylabel="Distance",
        reference_cols=["dcr_train_mean"],
        reference_labels=["Train → Train (reference)"],
    )
    save_plot(ctx, "privacy_dcr_absolute")


def _plot_qi(ctx):
    df = ctx.metrics_df
    if df is None or df.empty or df["qi_count_train"].isna().all():
        print(f"  {'qi':<16}: {'skipped':<18} (no data)")
        return

    _, ax = make_figure()
    line_plot(
        ax,
        df,
        y_cols=["qi_count_synt"],
        labels=["QI synt (k=5)"],
        colors=[C_PRIMARY],
        title="Quasi-identifier combinations across runs  (k=5)",
        ylabel="QI combinations  [0 = fully k-anonymous]",
        reference_cols=["qi_count_train"],
        reference_labels=["QI train (k=5)"],
    )
    save_plot(ctx, "privacy_qi")


def _plot_mia_auc(ctx):
    df = ctx.metrics_df
    if df is None or df.empty or df["mia_auc"].isna().all():
        print(f"  {'mia_auc':<16}: {'skipped':<18} (no data)")
        return

    _, ax = make_figure()
    line_plot(
        ax,
        df,
        y_cols=["mia_num_auc", "mia_cat_auc", "mia_auc"],
        labels=["Numerical only", "Categorical only", "Joint"],
        colors=[C_SECONDARY, C_TERTIARY, C_PRIMARY],
        title="MIA — AUC-ROC across runs  (DCR-distance attack)",
        ylabel="AUC-ROC  [0.5 = no leakage, 1.0 = full memorisation]",
        baseline=(0.5, "Random baseline"),
        ylim=(0.0, 1.05),
    )
    save_plot(ctx, "privacy_mia_auc")


def _plot_mia_accuracy(ctx):
    df = ctx.metrics_df
    if df is None or df.empty or df["mia_accuracy"].isna().all():
        print(f"  {'mia_accuracy':<16}: {'skipped':<18} (no data)")
        return

    _, ax = make_figure()
    line_plot(
        ax,
        df,
        y_cols=["mia_num_accuracy", "mia_cat_accuracy", "mia_accuracy"],
        labels=["Numerical only", "Categorical only", "Joint"],
        colors=[C_SECONDARY, C_TERTIARY, C_PRIMARY],
        title="MIA — Accuracy across runs  (optimal threshold)",
        ylabel="Accuracy  [0.5 = no leakage]",
        baseline=(0.5, "Random baseline"),
        ylim=(0.0, 1.05),
    )
    save_plot(ctx, "privacy_mia_accuracy")


def _plot_mia_tpr_01(ctx):
    df = ctx.metrics_df
    if df is None or df.empty or df["mia_tpr_at_fpr_01"].isna().all():
        print(f"  {'mia_tpr_01':<16}: {'skipped':<18} (no data)")
        return

    _, ax = make_figure()
    line_plot(
        ax,
        df,
        y_cols=["mia_num_tpr_at_fpr_01", "mia_cat_tpr_at_fpr_01", "mia_tpr_at_fpr_01"],
        labels=["Numerical only", "Categorical only", "Joint"],
        colors=[C_SECONDARY, C_TERTIARY, C_PRIMARY],
        title="MIA — TPR @ FPR=0.1%",
        ylabel="TPR (%)  [0.1% = no leakage]",
        baseline=(0.1, "Random baseline"),
        ylim=(0.0, 105.0),
    )
    save_plot(ctx, "privacy_mia_tpr_01")


def _plot_mia_tpr_1(ctx):
    df = ctx.metrics_df
    if df is None or df.empty or df["mia_tpr_at_fpr_1"].isna().all():
        print(f"  {'mia_tpr_1':<16}: {'skipped':<18} (no data)")
        return

    _, ax = make_figure()
    line_plot(
        ax,
        df,
        y_cols=["mia_num_tpr_at_fpr_1", "mia_cat_tpr_at_fpr_1", "mia_tpr_at_fpr_1"],
        labels=["Numerical only", "Categorical only", "Joint"],
        colors=[C_SECONDARY, C_TERTIARY, C_PRIMARY],
        title="MIA — TPR @ FPR=1%",
        ylabel="TPR (%)  [1.0% = no leakage]",
        baseline=(1.0, "Random baseline"),
        ylim=(0.0, 105.0),
    )
    save_plot(ctx, "privacy_mia_tpr_1")
