# Copyright 2026 Antonio Pelusi
# SPDX-License-Identifier: Apache-2.0

import json
from itertools import pairwise
from pathlib import Path

from .configs import ROOT


def _get(d, *keys):
    for key in keys:
        if not isinstance(d, dict):
            return None
        d = d.get(key)
    return d


def _avg(*values):
    vals = [v for v in values if v is not None]
    return round(sum(vals) / len(vals), 6) if vals else None


def _rating(value):
    return None if value is None else round(min(max(value, 0.0), 100.0), 2)


_SCALE = ((0.0, (201, 138, 138)), (50.0, (214, 179, 106)), (100.0, (143, 184, 154)))


def rating_color(value):
    if not isinstance(value, (int, float)):
        return None
    value = min(max(float(value), 0.0), 100.0)
    for (lo, a), (hi, b) in pairwise(_SCALE):
        if value <= hi:
            t = (value - lo) / (hi - lo)
            red, green, blue = (round(x + (y - x) * t) for x, y in zip(a, b))
            return f"rgb({red}, {green}, {blue})"
    return None


def _duration(seconds):
    if seconds is None:
        return None
    total = round(seconds)
    hours, rest = divmod(total, 3600)
    minutes, secs = divmod(rest, 60)
    if hours:
        return f"{hours}h {minutes:02d}m {secs:02d}s"
    if minutes:
        return f"{minutes}m {secs:02d}s"
    return f"{secs}s"


def synthetic_path(name, text):
    config = json.loads(text)
    model = str(config["model"]["name"]).split("/")[-1]
    dataset = str(config["dataset"]["name"]).split("/")[-1]
    epsilon = config["dp"]["epsilon"]
    if isinstance(epsilon, float) and epsilon == int(epsilon):
        epsilon = int(epsilon)
    dp = f"_dp_{epsilon}" if epsilon is not None else ""
    stem = Path(name).stem
    tag, sep, _ = stem.rpartition("+")
    icl = "_icl" if stem.endswith("_icl") else ""
    file = f"{tag}{sep}{model}_{dataset}_synthetic{dp}{icl}.json"
    return ROOT / "data" / "synthetics" / file


def fmt(value):
    if value is None:
        return "n/a"
    if isinstance(value, float):
        return f"{value:.4g}"
    return str(value)


def read_results(name, text):
    path = synthetic_path(name, text)
    return summarize(json.loads(path.read_text(encoding="utf-8")))


def summarize(raw):
    m = raw.get("metrics") or {}
    valid = len(raw.get("records") or [])
    discarded = len(raw.get("discarded") or [])

    attempts = valid + discarded
    reliability = _rating(100.0 * valid / attempts) if attempts else None

    tvd = _get(m, "fidelity", "tvd", "total")
    tstr = _avg(
        *(_get(m, "utility", f"tstr_{k}", "mean") for k in ("tree", "lr", "rf", "mlp"))
    )
    trtr = _avg(
        *(_get(m, "utility", f"trtr_{k}", "mean") for k in ("tree", "lr", "rf", "mlp"))
    )
    auc = _get(m, "privacy", "dcr_mia", "auc")

    fidelity = _rating(100.0 * (1.0 - tvd)) if tvd is not None else None
    utility = _rating(100.0 * tstr / trtr) if tstr is not None and trtr else None
    privacy = _rating(100.0 * (1.0 - 2.0 * abs(auc - 0.5))) if auc is not None else None
    epsilon = _get(raw, "derived", "epsilon_achieved")
    ratings = [
        ("Reliability", reliability),
        ("Fidelity", fidelity),
        ("Utility", utility),
        ("Privacy", privacy),
        ("Eps. achieved", "off" if epsilon is None else f"{epsilon:.4g}"),
        ("Time", _duration(_get(raw, "timing", "seconds"))),
    ]
    details = [
        ("Valid records", valid),
        ("Discarded records", discarded),
        ("TSTR score (mean)", tstr),
        ("TRTR score (mean)", trtr),
        ("TVD (numerical)", _get(m, "fidelity", "tvd", "numerical")),
        ("TVD (categorical)", _get(m, "fidelity", "tvd", "categorical")),
        ("TVD (total)", tvd),
        ("Correlation error (max)", _get(m, "fidelity", "correlation", "max_error")),
        ("DCR ratio", _get(m, "privacy", "dcr_ratio")),
        ("Quasi-identifiers (train)", _get(m, "privacy", "qi_count_train")),
        ("Quasi-identifiers (synthetic)", _get(m, "privacy", "qi_count_synt")),
        ("MIA AUC", auc),
    ]
    return ratings, details


def run_artifacts(name, text):
    config = json.loads(text)
    dataset = str(config["dataset"]["name"]).split("/")[-1]
    data = ROOT / "data"
    return [
        data / "datasets" / f"{dataset}_train.csv",
        data / "datasets" / f"{dataset}_test.csv",
        data / "datasets" / f"{dataset}.json",
        data / "adapters" / f"{Path(name).stem}_adapter",
        synthetic_path(name, text),
        synthetic_path(name, text).with_suffix(".csv"),
    ]
