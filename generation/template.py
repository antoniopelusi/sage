# Copyright 2026 Antonio Pelusi
# SPDX-License-Identifier: Apache-2.0


def render(ctx, messages, **kwargs):
    try:
        return ctx.tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            enable_thinking=ctx.config["generation"]["thinking"],
            **kwargs,
        )
    except TypeError:
        return ctx.tokenizer.apply_chat_template(messages, tokenize=False, **kwargs)
