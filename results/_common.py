# Copyright 2026 Antonio Pelusi
# SPDX-License-Identifier: Apache-2.0

import re

SYNTHETIC_PATTERN = re.compile(
    r"^(?P<model>.+?)_(?P<dataset>[^_]+(?:_[^_]+)*)_synthetic(?:_dp_(?P<epsilon>\d+(?:\.\d+)?))?(?P<icl>_icl)?\.json$"
)


def get(d, *keys):
    for key in keys:
        if not isinstance(d, dict):
            return None
        d = d.get(key)
    return d


def eps_sort_key(eps):
    if eps == "icl":
        return (0, 0.0)
    if eps == "no_dp":
        return (1, 0.0)
    try:
        return (2, -float(eps))
    except (ValueError, TypeError):
        return (3, str(eps))
