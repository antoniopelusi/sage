# Copyright 2026 Antonio Pelusi
# SPDX-License-Identifier: Apache-2.0

import matplotlib
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

from ._common import eps_sort_key

matplotlib.use("Agg")

_PALETTE = sns.color_palette("colorblind")
C_PRIMARY = _PALETTE[0]
C_SECONDARY = _PALETTE[1]
C_TERTIARY = _PALETTE[2]
C_QUATERNARY = _PALETTE[3]
C_NEUTRAL = "#888888"

_FIGSIZE = (10, 4)
_FIGSIZE_WIDE = (14, 4)


def apply_style():
    sns.set_theme(style="whitegrid", font_scale=1.05)
    plt.rcParams.update(
        {
            "figure.dpi": 150,
            "savefig.dpi": 300,
            "figure.figsize": _FIGSIZE,
        }
    )


def dynamic_ylim(values, pad=0.08):
    vals = pd.to_numeric(pd.Series(values), errors="coerce").dropna()
    lo, hi = float(vals.min()), float(vals.max())
    span = hi - lo
    if span <= 0:
        span = max(abs(hi), 1e-6) * 0.1
    return (lo - pad * span, hi + pad * span)


def no_icl(df):
    return df[df["epsilon"].astype(str) != "icl"]


def common_ylim(df, col, pad=0.08):
    return dynamic_ylim(no_icl(df)[col], pad=pad)


def make_figure(wide=False):
    if wide:
        return plt.subplots(1, 2, figsize=_FIGSIZE_WIDE)
    return plt.subplots()


def save_plot(ctx, name):
    plt.tight_layout()
    plt.savefig(ctx.plots_dir / f"{name}.svg", format="svg", bbox_inches="tight")
    plt.close()


def _setup_ax(ax, df, title, ylabel, ylim, legend=True):
    xlabels = df["run"].astype(str).tolist()
    ax.set_title(title)
    ax.set_ylabel(ylabel)
    ax.set_xticks(range(len(df)))
    ax.set_xticklabels(xlabels, rotation=45, ha="right")
    if legend:
        ax.legend(frameon=True)
    if ylim is not None:
        ax.set_ylim(ylim)


def line_plot(
    ax,
    df,
    y_cols,
    labels,
    colors,
    title,
    ylabel,
    baseline=None,
    ylim=None,
    reference_cols=None,
    reference_labels=None,
):
    x = range(len(df))
    for y_col, label, color in zip(y_cols, labels, colors):
        ax.plot(
            x,
            pd.to_numeric(df[y_col], errors="coerce"),
            marker="o",
            linewidth=2,
            color=color,
            label=label,
        )
    for ref_col, ref_label in zip(reference_cols or [], reference_labels or []):
        ax.plot(
            x,
            pd.to_numeric(df[ref_col], errors="coerce"),
            marker=None,
            linewidth=1.5,
            linestyle="--",
            color=C_NEUTRAL,
            alpha=0.7,
            label=ref_label,
        )
    if baseline is not None:
        value, blabel = baseline
        ax.axhline(
            value, color=C_NEUTRAL, linestyle="--", linewidth=1, alpha=0.7, label=blabel
        )
    _setup_ax(ax, df, title, ylabel, ylim)


def line_plot_with_errorbands(
    ax,
    df,
    mean_cols,
    std_cols,
    labels,
    colors,
    title,
    ylabel,
    ylim=None,
    linestyle="-",
    legend=True,
    hlines=None,
):
    x = list(range(len(df)))
    for mean_col, std_col, label, color in zip(mean_cols, std_cols, labels, colors):
        mean = pd.to_numeric(df[mean_col], errors="coerce")
        std = pd.to_numeric(df[std_col], errors="coerce")
        ax.plot(
            x,
            mean,
            marker="o",
            linewidth=2,
            color=color,
            label=label,
            linestyle=linestyle,
        )
        ax.fill_between(x, mean - std, mean + std, color=color, alpha=0.15)
    for value, label, color in hlines or []:
        ax.axhline(
            value,
            color=color,
            linestyle="--",
            linewidth=1.5,
            alpha=0.7,
            label=label,
        )
    _setup_ax(ax, df, title, ylabel, ylim, legend=legend)


def grouped_line(ax, df, y_col, title, ylabel, ylim=None, baseline=None):
    epsilons = sorted(df["epsilon"].unique(), key=eps_sort_key)
    models = sorted(df["model"].unique())
    x = range(len(epsilons))
    colors = (
        sns.color_palette("tab10", len(models))
        if len(models) <= 10
        else sns.color_palette("tab20", len(models))
    )

    for i, model in enumerate(models):
        sub = df[df["model"] == model].copy()
        sub = sub.set_index("epsilon").reindex(epsilons)
        ax.plot(
            x,
            pd.to_numeric(sub[y_col], errors="coerce"),
            marker="o",
            linewidth=2,
            color=colors[i % len(colors)],
            label=model,
        )

    if baseline is not None:
        value, blabel = baseline
        ax.axhline(
            value, color=C_NEUTRAL, linestyle="--", linewidth=1, alpha=0.7, label=blabel
        )

    xlabels = [
        f"dp_{e}"
        if e not in ("no_dp", "icl") and not str(e).startswith("dp_")
        else str(e)
        for e in epsilons
    ]
    ax.set_title(title)
    ax.set_ylabel(ylabel)
    ax.set_xticks(x)
    ax.set_xticklabels(xlabels, rotation=45, ha="right")
    ax.legend(frameon=True, bbox_to_anchor=(1.02, 1), loc="upper left")
    if ylim is not None:
        ax.set_ylim(ylim)
