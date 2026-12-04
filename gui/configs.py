# Copyright 2026 Antonio Pelusi
# SPDX-License-Identifier: Apache-2.0

import asyncio
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CONFIG_DIR = ROOT / "configs"
DEMO_CONFIG = ROOT / "demo" / "demo.json"

settings = {"demo": False}

_NAME_RE = re.compile(r"^[\w.+-]+\.json$")

_SAVE_SCRIPT = """
on run argv
    activate
    set target to choose file name with prompt "Save config" default name (item 1 of argv) default location ((POSIX file (item 2 of argv)) as alias)
    return POSIX path of target
end run
"""


def list_configs():
    return sorted(p.name for p in CONFIG_DIR.glob("*.json") if _NAME_RE.match(p.name))


def json_error(text):
    if not text or not text.strip():
        return None
    try:
        json.loads(text)
    except json.JSONDecodeError as error:
        return f"Line {error.lineno}, column {error.colno}: {error.msg}"
    return None


def read_demo_config():
    return DEMO_CONFIG.read_text(encoding="utf-8")


def _checked(path):
    path = Path(path)
    if not path.is_absolute():
        path = CONFIG_DIR / path
    if path.suffix != ".json":
        path = path.with_name(path.name + ".json")
    if path.parent.resolve() != CONFIG_DIR.resolve() or not _NAME_RE.match(path.name):
        raise ValueError("The file must be saved in configs/ with a valid name.")
    return path


def read_config(name):
    text = _checked(name).read_text(encoding="utf-8")
    json.loads(text)
    return text


def save_config(text, target):
    path = _checked(target)
    path.write_text(text, encoding="utf-8")
    return path.name


def derive_name(text):
    config = json.loads(text)
    model = str(config["model"]["name"]).split("/")[-1]
    dataset = str(config["dataset"]["name"]).split("/")[-1]
    epsilon = config["dp"]["epsilon"]
    if isinstance(epsilon, float) and epsilon == int(epsilon):
        epsilon = int(epsilon)
    suffix = f"_dp_{epsilon}" if epsilon is not None else ""
    return f"{model}_{dataset}{suffix}.json"


def demo_name(text):
    return f"demo+{derive_name(text)}"


def native_save_dialog_available():
    return sys.platform == "darwin"


async def choose_save_path(default_name):
    proc = await asyncio.create_subprocess_exec(
        "osascript",
        "-e",
        _SAVE_SCRIPT,
        default_name,
        str(CONFIG_DIR),
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.DEVNULL,
    )
    out, _ = await proc.communicate()
    if proc.returncode != 0:
        return None
    return out.decode("utf-8").strip() or None
