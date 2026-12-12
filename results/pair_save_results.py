# Copyright 2026 Antonio Pelusi
# SPDX-License-Identifier: Apache-2.0


def run(ctx):
    print("===========================| SaveResults started...\n")

    _log_plots(ctx)

    print("\n===========================| SaveResults completed.")


def _log_plots(ctx):
    print(f"  {'model':<16}: {ctx.model}")
    print(f"  {'dataset':<16}: {ctx.dataset}")
    plots = list(ctx.plots_dir.glob("*.svg"))
    for plot in sorted(plots):
        print(f"  {'saved':<16}: {plot.name}")
