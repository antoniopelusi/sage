# Copyright 2026 Antonio Pelusi
# SPDX-License-Identifier: Apache-2.0

from pathlib import Path

from transformers import AutoModelForCausalLM, AutoTokenizer
from transformers.utils.logging import set_tqdm_hook

from . import device


def run(ctx):
    print("===========================| LoadModel started...\n")

    model_cfg = ctx.config["model"]
    local = model_cfg["source"] == "local"
    if local and not Path(model_cfg["name"]).is_dir():
        raise FileNotFoundError(
            f"config.model.name must be an existing directory when source is 'local': {model_cfg['name']}"
        )
    ctx.tokenizer = _load_tokenizer(model_cfg["name"], local)
    ctx.model = _load_model(model_cfg["name"], local)

    print("\n===========================| LoadModel completed.")


def _load_tokenizer(model_name, local):
    tokenizer = AutoTokenizer.from_pretrained(model_name, local_files_only=local)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
        tokenizer.pad_token_id = tokenizer.eos_token_id
    tokenizer.padding_side = "left"
    return tokenizer


def _aligned_tqdm(factory, args, kwargs):
    kwargs["desc"] = f"  {kwargs.get('desc', '').lower():<16}"
    kwargs["bar_format"] = (
        "{desc}: {percentage:3.0f}%|{bar:20}| {n_fmt}/{total_fmt} [{elapsed}<{remaining}, {rate_fmt}{postfix}]"
    )
    kwargs["ncols"] = 1000
    return factory(*args, **kwargs)


def _load_model(model_name, local):
    previous = set_tqdm_hook(_aligned_tqdm)
    try:
        return AutoModelForCausalLM.from_pretrained(
            model_name,
            torch_dtype="auto",
            device_map=device.name(),
            low_cpu_mem_usage=True,
            trust_remote_code=True,
            local_files_only=local,
        )
    finally:
        set_tqdm_hook(previous)
