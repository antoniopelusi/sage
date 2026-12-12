# Copyright 2026 Antonio Pelusi
# SPDX-License-Identifier: Apache-2.0


def identity(raw):
    config = raw["config"]
    model = str(config["model"]["name"]).split("/")[-1]
    dataset = str(config["dataset"]["name"]).split("/")[-1]
    epsilon = config["dp"]["epsilon"]
    if epsilon is not None and float(epsilon) == int(epsilon):
        epsilon = int(epsilon)
    icl = None
    if config["training"]["epochs"] == 0:
        few_shot = config["generation"].get("few_shot")
        icl = "icl_zero_shot" if few_shot is None else f"icl_{few_shot}_shot"
    return {
        "model": model,
        "dataset": dataset,
        "epsilon": None if epsilon is None else str(epsilon),
        "icl": icl,
    }


def get(d, *keys):
    for key in keys:
        if not isinstance(d, dict):
            return None
        d = d.get(key)
    return d


def eps_sort_key(eps):
    if str(eps).startswith("icl"):
        return (0, str(eps))
    if eps == "no_dp":
        return (1, 0.0)
    try:
        return (2, -float(eps))
    except (ValueError, TypeError):
        return (3, str(eps))
