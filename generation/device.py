# Copyright 2026 Antonio Pelusi
# SPDX-License-Identifier: Apache-2.0

import gc
import os
import subprocess

import torch


def release():
    gc.collect()
    empty_cache()
    if name() == "cuda":
        torch.cuda.ipc_collect()


def memory():
    if name() == "cuda":
        return f"{torch.cuda.memory_allocated() / 2**30:.1f}G allocated, {torch.cuda.memory_reserved() / 2**30:.1f}G reserved"
    if name() == "mps":
        return f"{torch.mps.current_allocated_memory() / 2**30:.1f}G allocated, {torch.mps.driver_allocated_memory() / 2**30:.1f}G driver"
    return "n/a"


def name():
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def empty_cache():
    if name() == "cuda":
        torch.cuda.empty_cache()
    elif name() == "mps":
        torch.mps.empty_cache()


def reset_peak_memory():
    if name() == "cuda":
        torch.cuda.reset_peak_memory_stats()


def vram():
    if name() == "cuda":
        total = torch.cuda.get_device_properties(0).total_memory
        return f"{torch.cuda.max_memory_reserved() / 2**30:.1f}/{total / 2**30:.0f}G"
    if name() == "mps":
        used = torch.mps.current_allocated_memory()
        total = torch.mps.recommended_max_memory()
        return f"{used / 2**30:.1f}/{total / 2**30:.0f}G"
    return "n/a"


def gpu_stats():
    if name() != "cuda":
        return []
    index = os.environ.get("CUDA_VISIBLE_DEVICES", "").split(",")[0].strip()
    command = [
        "nvidia-smi",
        "--query-gpu=name,driver_version,memory.used,memory.total,utilization.gpu,temperature.gpu,power.draw,power.limit",
        "--format=csv,nounits,noheader",
    ]
    if index:
        command.insert(1, f"--id={index}")
    try:
        result = subprocess.run(
            command, capture_output=True, text=True, timeout=10, check=False
        )
    except (FileNotFoundError, subprocess.TimeoutExpired):
        return []
    if result.returncode != 0 or not result.stdout.strip():
        return []
    values = [v.strip() for v in result.stdout.strip().split("\n")[0].split(",")]
    if len(values) != 8:
        return []
    gpu, driver, used, total, util, temp, draw, limit = values

    def number(text, unit):
        return f"{float(text):g} {unit}" if text.replace(".", "", 1).isdigit() else None

    stats = [("gpu", f"{gpu} (driver {driver})")]
    if used.isdigit() and total.isdigit():
        stats.append(("memory", f"{int(used) / 1024:.1f} / {int(total) / 1024:.0f} GB"))
    for label, text, unit in (
        ("utilization", util, "%"),
        ("temperature", temp, "°C"),
    ):
        if number(text, unit):
            stats.append((label, number(text, unit)))
    if number(draw, "W") and number(limit, "W"):
        stats.append(("power", f"{float(draw):.0f} / {float(limit):.0f} W"))
    return stats
