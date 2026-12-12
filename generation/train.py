# Copyright 2026 Antonio Pelusi
# SPDX-License-Identifier: Apache-2.0

import contextlib

import torch
from peft import PeftModel
from tqdm.auto import tqdm

from . import device as gpu
from .setup_finetuning import RDP_ALPHAS, _prepare_training


def run(ctx):
    print("===========================| Train started...\n")

    _execute_training_lifecycle(ctx)
    _cleanup_training_state(ctx)

    print("\n===========================| Train completed.")


def _execute_training_lifecycle(ctx):
    if ctx.config["training"]["epochs"] == 0:
        pass
    elif ctx.skip_training:
        adapter_path = ctx.adapters_dir / f"{ctx.run_name}_adapter"
        ctx.model = PeftModel.from_pretrained(ctx.model, adapter_path)
        ctx.model.eval()
    else:
        orig_dtype = next(
            (p.dtype for p in ctx.model.parameters() if not p.requires_grad),
            torch.bfloat16,
        )
        if ctx.config["training"]["fl"]:
            _run_federated(ctx)
        else:
            _run_training(ctx)
        _compute_epsilon_achieved(ctx)
        ctx.model = _save_adapter(ctx, orig_dtype)


def _cleanup_training_state(ctx):
    if ctx.model is not None:
        for p in ctx.model.parameters():
            p.grad = None
    ctx.optimizer = None
    ctx.dataloader = None
    ctx.privacy_engine = None
    ctx.fl_shards = None
    ctx.fl_sigmas = None
    ctx.fl_engines = None
    gpu.release()
    print(f"  {'memory':<16}: {gpu.memory()}")


def _make_loader_ctx(ctx):
    if ctx.privacy_engine is not None:
        from opacus.utils.batch_memory_manager import BatchMemoryManager

        return BatchMemoryManager(
            data_loader=ctx.dataloader,
            max_physical_batch_size=ctx.config["training"]["max_physical_batch_size"],
            optimizer=ctx.optimizer,
        )
    return contextlib.nullcontext(ctx.dataloader)


def _null_batch(batch):
    return {
        k: torch.full(
            (1, *v.shape[1:]),
            -100 if k == "labels" else int(k == "attention_mask"),
            dtype=v.dtype,
            device=v.device,
        )
        for k, v in batch.items()
    }


def _train_step(batch, model):
    outputs = model(**batch)
    shift_logits = outputs.logits[..., :-1, :].contiguous()
    shift_labels = batch["labels"][..., 1:].contiguous()
    del outputs
    B, T, V = shift_logits.shape
    per_token = torch.nn.functional.cross_entropy(
        shift_logits.view(-1, V),
        shift_labels.view(-1),
        ignore_index=-100,
        reduction="none",
    ).view(B, T)
    del shift_logits
    valid = (shift_labels != -100).float()
    return ((per_token * valid).sum(dim=1) / valid.sum(dim=1).clamp(min=1)).mean()


def _compute_epsilon_achieved(ctx):
    engines = ctx.fl_engines or [ctx.privacy_engine]
    if engines[0] is not None:
        epsilon = max(
            e.accountant.get_epsilon(ctx.derived["delta"], alphas=RDP_ALPHAS)
            for e in engines
        )
        if epsilon > ctx.config["dp"]["epsilon"]:
            raise RuntimeError(
                f"Achieved epsilon {epsilon:.4f} exceeds the target {ctx.config['dp']['epsilon']}: aborting."
            )
        ctx.derived["epsilon_achieved"] = epsilon
    else:
        ctx.derived["epsilon_achieved"] = None


def _flush_micro_batches(micro_batches, model, optimizer):
    sizes = [b["input_ids"].shape[0] for b in micro_batches]
    total_samples = sum(sizes)
    batch_loss = 0.0
    for mb, size in zip(micro_batches, sizes):
        loss = _train_step(mb, model)
        if not torch.isfinite(loss):
            optimizer.zero_grad()
            return False, 0.0
        weight = size / total_samples
        (loss * weight).backward()
        batch_loss += loss.item() * weight
    optimizer.step()
    optimizer.zero_grad()
    return True, batch_loss


def _get_lora(model):
    return {
        name: p.detach().to("cpu", torch.float32).clone()
        for name, p in model.named_parameters()
        if p.requires_grad
    }


def _load_lora(model, state):
    params = dict(model.named_parameters())
    with torch.no_grad():
        for name, weight in state.items():
            params[name].copy_(weight.to(params[name].device, params[name].dtype))


def _fedavg(updates):
    total = sum(n for _, n in updates)
    return {
        name: sum(state[name] * (n / total) for state, n in updates)
        for name in updates[0][0]
    }


def _run_federated(ctx):
    is_dp = ctx.config["dp"]["epsilon"] is not None
    rounds = ctx.config["training"]["epochs"]
    global_state = _get_lora(ctx.model)
    for r in range(rounds):
        updates = []
        for k, shard in enumerate(ctx.fl_shards):
            round_label = f"round {r + 1}/{rounds}"
            print(f"\n  {round_label:<16}: client {k + 1}/{len(ctx.fl_shards)}")
            _load_lora(ctx.model, global_state)
            ctx.privacy_engine = ctx.fl_engines[k]
            _prepare_training(ctx, records=shard, noise_multiplier=ctx.fl_sigmas[k])
            _run_training(ctx, epochs=1)
            if is_dp:
                ctx.model = ctx.model.to_standard_module()
            updates.append((_get_lora(ctx.model), len(shard)))
            ctx.optimizer = None
            ctx.dataloader = None
            gpu.empty_cache()
        global_state = _fedavg(updates)
    _load_lora(ctx.model, global_state)
    if is_dp:
        ctx.derived["sigma"] = max(ctx.fl_sigmas)


def _run_training(ctx, epochs=None):
    device = next(ctx.model.parameters()).device
    ctx.model.train()
    gpu.reset_peak_memory()
    is_dp = ctx.privacy_engine is not None
    accum_steps = ctx.accumulation_steps or 1
    epochs = epochs or ctx.config["training"]["epochs"]
    for epoch in range(epochs):
        total_loss, steps = 0.0, 0
        with _make_loader_ctx(ctx) as loader:
            total_batches = len(ctx.dataloader) if is_dp else len(loader) // accum_steps
            with tqdm(
                total=total_batches,
                desc=f"  {'epoch ' + str(epoch + 1) + '/' + str(epochs):<16}",
                unit="batch",
                bar_format="{desc}: {percentage:3.0f}%|{bar:20}| {n_fmt}/{total_fmt} [{elapsed}<{remaining}, {rate_fmt}{postfix}]",
                ncols=1000,
            ) as pbar:
                if is_dp:
                    logical_loss, logical_size = 0.0, 0
                    for batch in loader:
                        batch = {k: v.to(device) for k, v in batch.items()}
                        phys_size = batch["input_ids"].shape[0]
                        if phys_size == 0:
                            batch = _null_batch(batch)
                        loss = _train_step(batch, ctx.model)
                        if not torch.isfinite(loss):
                            raise RuntimeError(
                                "Non-finite loss under DP: aborting to preserve the privacy guarantee."
                            )
                        loss.backward()
                        logical_loss += loss.item() * phys_size
                        logical_size += phys_size
                        ctx.optimizer.step()
                        ctx.optimizer.zero_grad()
                        if not ctx.optimizer._is_last_step_skipped:
                            if logical_size > 0:
                                total_loss += logical_loss / logical_size
                                steps += 1
                            logical_loss, logical_size = 0.0, 0
                            pbar.update(1)
                            pbar.set_postfix(
                                loss=f"{total_loss / max(steps, 1):.4f}",
                                vram=gpu.vram(),
                            )
                else:
                    micro_batches = []
                    for batch in loader:
                        micro_batches.append(
                            {k: v.to(device) for k, v in batch.items()}
                        )
                        if len(micro_batches) < accum_steps:
                            continue
                        stepped, batch_loss = _flush_micro_batches(
                            micro_batches, ctx.model, ctx.optimizer
                        )
                        micro_batches = []
                        if not stepped:
                            continue
                        total_loss += batch_loss
                        steps += 1
                        pbar.update(1)
                        pbar.set_postfix(
                            loss=f"{total_loss / steps:.4f}", vram=gpu.vram()
                        )


def _save_adapter(ctx, inference_dtype):
    path = ctx.adapters_dir / f"{ctx.run_name}_adapter"
    unwrapped = (
        ctx.model.to_standard_module()
        if hasattr(ctx.model, "to_standard_module")
        else ctx.model
    )
    unwrapped.config.use_cache = True
    unwrapped.to(inference_dtype)
    unwrapped.save_pretrained(path)
    ctx.tokenizer.save_pretrained(path)
    return unwrapped
