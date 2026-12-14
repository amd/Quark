# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
"""One lm-eval ``--model``, as the backend sees it.

lm-eval has a model per way of running a model (``hf``, ``onnxruntime``, ``local-completions``,
...). Each differs in what it needs from quark-eval: the accelerator whose venv runs it, what to
refuse before any work, how lm-eval is started. A subclass of ``LmEvalModel`` holds exactly that
for one model, so the backend itself stays generic and models never mix; the base class is what a
model with nothing special needs (a served endpoint, a model of lm-eval's with no setup).
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any, ClassVar

from ....backend import EnvSpec
from ....config import InProcessEngine, PytorchEngine
from ....envs import Accelerator


class LmEvalModel:
    """An lm-eval ``--model`` run with the resolved ``--model_args`` ``model_args``."""

    name: ClassVar[str] = ""
    """lm-eval's ``--model`` this class is for; empty for the models with nothing special."""
    engine: ClassVar[type[InProcessEngine] | None] = None
    """The in-process engine that runs as this model by default."""
    route: ClassVar[str | None] = None
    """The OpenAI route a served model posts to (``/completions``): lm-eval sends requests to its
    ``base_url`` as given, so a bare base URL gets this route. None for a model loaded in-process."""

    def __init__(self, model_args: Mapping[str, Any]) -> None:
        self.model_args = model_args

    def accelerator(self, machine: Accelerator) -> Accelerator:
        """The accelerator whose venv runs this model on a machine that has ``machine``."""
        return machine

    def check(self, env: EnvSpec) -> None:
        """Reject, before any work, a model ``env`` cannot run: the venv of its ``accelerator``, with its optional
        ``extras``, when quark-eval builds it (``managed``), else an interpreter the user set."""

    def command(self, native: EnvSpec) -> list[str]:
        """What starts lm-eval in ``native``'s interpreter; the backend appends ``run`` and its flags."""
        return [str(native.python), "-m", "lm_eval"]


class HfModel(LmEvalModel):
    """A Hugging Face model, loaded by lm-eval itself."""

    name = "hf"
    engine = PytorchEngine


class CompletionsModel(LmEvalModel):
    """A served model reached over the OpenAI completions API; lm-eval's default for one."""

    name = "local-completions"
    route = "/completions"


class ChatCompletionsModel(LmEvalModel):
    """A served model reached over the OpenAI chat completions API."""

    name = "local-chat-completions"
    route = "/chat/completions"


class OpenAICompletionsModel(CompletionsModel):
    name = "openai-completions"


class OpenAIChatCompletionsModel(ChatCompletionsModel):
    name = "openai-chat-completions"
