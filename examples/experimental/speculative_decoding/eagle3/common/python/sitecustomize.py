#
# Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
#
"""Register public target chat delimiters before TorchSpec workers start."""

from __future__ import annotations

import os


def _register_minimax_m3() -> None:
    from torchspec.data.template import TEMPLATE_REGISTRY, ChatTemplate

    if "minimax-m3" in TEMPLATE_REGISTRY.get_all_template_names():
        return
    # These delimiters are published in the target's chat_template.jinja.
    TEMPLATE_REGISTRY.register(
        name="minimax-m3",
        template=ChatTemplate(
            assistant_header="]~b]ai\n",
            user_header="]~b]user\n",
            # Let the public tokenizer's chat_template.jinja inject its own
            # versioned default system and thinking instructions. Supplying a
            # generic system message here would create train/serve template drift.
            system_prompt=None,
            end_of_turn_token="[e~[",
            parser_type="general",
            image_placeholder="]<]image[>[",
        ),
    )


def _register_chatml_thinking(name: str) -> None:
    from torchspec.data.template import TEMPLATE_REGISTRY, ChatTemplate

    if name in TEMPLATE_REGISTRY.get_all_template_names():
        return
    # Delimiters of the published chat_template.jinja: ChatML turns, and a generation prompt that opens the
    # reasoning block (`<think>` unless thinking is disabled). TorchSpec's stock `qwen3-*` templates inject a
    # default system message the template does not, which would drift from how the target is served.
    TEMPLATE_REGISTRY.register(
        name=name,
        template=ChatTemplate(
            assistant_header="<|im_start|>assistant\n<think>\n",
            user_header="<|im_start|>user\n",
            system_prompt=None,
            end_of_turn_token="<|im_end|>\n",
            parser_type="thinking",
            enable_thinking=True,
        ),
    )


def _register_qwen3_8_nonthinking() -> None:
    """Register the ChatML template of a target served with ``enable_thinking=false``.

    The published template then closes an empty reasoning block in the generation prompt
    (`<think>\\n\\n</think>\\n\\n`). TorchSpec's thinking parser only passes ``enable_thinking`` when it is true, and the
    template reads an unset value as "thinking on", so the parser is told to pass the flag explicitly for this template.
    """
    from torchspec.data import parse
    from torchspec.data.template import TEMPLATE_REGISTRY, ChatTemplate

    name = "qwen3.8-nonthinking"
    if name in TEMPLATE_REGISTRY.get_all_template_names():
        return
    template = ChatTemplate(
        assistant_header="<|im_start|>assistant\n<think>\n\n</think>\n\n",
        user_header="<|im_start|>user\n",
        system_prompt=None,
        end_of_turn_token="<|im_end|>\n",
        parser_type="thinking",
        enable_thinking=False,
    )
    TEMPLATE_REGISTRY.register(name=name, template=template)

    format_thinking = parse.ThinkingParser.format

    def format_explicit(self, conversation, **kwargs):
        if self.chat_template == template:
            kwargs["enable_thinking"] = False
        return format_thinking(self, conversation, **kwargs)

    parse.ThinkingParser.format = format_explicit


def _register_qwen3_8_thinking() -> None:
    _register_chatml_thinking("qwen3.8-thinking")


def _register_qwen3_5_thinking() -> None:
    _register_chatml_thinking("qwen3.5-thinking")


_REGISTRARS = {
    "minimax-m3": _register_minimax_m3,
    "qwen3.8-thinking": _register_qwen3_8_thinking,
    "qwen3.8-nonthinking": _register_qwen3_8_nonthinking,
    "qwen3.5-thinking": _register_qwen3_5_thinking,
}


def _register_requested_template() -> None:
    """Register the template this run needs, and fail loudly if it cannot.

    Nothing imports this module by name: it loads only because `train.sh` puts
    its directory on PYTHONPATH and `site.py` picks it up. Move or rename that
    directory and `site.py` skips it silently, the template is never
    registered, and training proceeds against delimiters that do not match what
    the target is served with -- visible only as a lower acceptance length with
    no error anywhere. Raising here turns that into a start-up failure.
    """
    requested = os.environ.get("TORCHSPEC_CHAT_TEMPLATE_PROFILE")
    register = _REGISTRARS.get(requested or "")
    if register is None:
        return
    register()
    from torchspec.data.template import TEMPLATE_REGISTRY

    if requested not in TEMPLATE_REGISTRY.get_all_template_names():
        raise RuntimeError(
            f"chat template {requested!r} is not registered after sitecustomize ran; "
            "training would use delimiters that do not match how the target is served"
        )


_register_requested_template()
