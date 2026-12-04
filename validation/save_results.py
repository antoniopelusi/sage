# Copyright 2026 Antonio Pelusi
# SPDX-License-Identifier: Apache-2.0

import json

from gui.results import fmt, summarize


def run(ctx):
    print("===========================| SaveResults started...\n")

    raw = _save_validation_results(ctx)

    print(f"  {'saved':<16}: {ctx.synthetic_file.name}")
    _print_summary(raw)

    print("\n===========================| SaveResults completed.")


def _save_validation_results(ctx):
    raw = json.loads(ctx.synthetic_file.read_text(encoding="utf-8"))
    raw["metrics"] = ctx.metrics

    ctx.synthetic_file.write_text(
        json.dumps(raw, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    return raw


def _print_summary(raw):
    ratings, details = summarize(raw)
    width = max(len(title) for title, _ in ratings + details)
    print()
    for title, value in ratings:
        print(f"  {title:<{width}}: {fmt(value)}")
    print()
    for title, value in details:
        print(f"  {title:<{width}}: {fmt(value)}")
