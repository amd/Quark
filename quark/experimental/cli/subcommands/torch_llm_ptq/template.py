#
# Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
#

"""Recipes that quantize with one of Quark's LLM templates: the model type, its choices and its allowlist.

When Quark has a built-in LLM template for a model type (``LLMTemplate.get(model_type)`` returns one),
the recipe for that model type does not write ``run()`` or ``validate()``: :py:func:`template_recipe`
provides them. The recipe declares only the choices it supports, as :py:class:`TemplateParams` narrowed
with ``Literal`` types, and the rows validated on a reference model. Every such recipe checks the model
type, loads the model, calibrates when the configuration needs data, quantizes, exports and evaluates
the same way, so a fix here reaches every model type at once.

A recipe for the ``qwen2`` template is the whole of ``torch_llm_ptq/qwen2/recipe.py`` (plus its
docstring, its ``__init__.py`` and its section in the user guide):

.. code-block:: python

    from typing import Annotated, Literal

    from quark.experimental.cli.core.support_matrix import SupportMatrix
    from quark.experimental.cli.subcommands.torch_llm_ptq.template import (
        TemplateParams, algo_field, kv_cache_field, one_or_more, scheme_field, template_recipe,
    )

    TEMPLATE = "qwen2"


    class Qwen2Params(TemplateParams):
        quant_scheme: Literal["fp8", "int4_wo_128"] = scheme_field()
        algo: Annotated[list[Literal["awq"]], one_or_more] | None = algo_field()
        kv_cache_dtype: Literal["fp8"] | None = kv_cache_field()


    recipe = template_recipe(
        TEMPLATE,
        Qwen2Params,
        SupportMatrix.product(quant_scheme=["fp8"], algo=[None], kv_cache_dtype=[None, "fp8"])
        | SupportMatrix.product(quant_scheme=["int4_wo_128"], algo=[["awq"]], kv_cache_dtype=[None]),
        examples=("quark-cli torch-llm-ptq qwen2 --model-dir Qwen/Qwen2.5-0.5B --output-dir q-fp8 --quant-scheme fp8",),
        validated_on=("Qwen/Qwen2.5-0.5B",),
    )

The factory names the recipe after the template and checks the allowlist against the choices:

>>> from quark.experimental.cli.core.support_matrix import SupportMatrix
>>> from quark.experimental.cli.subcommands.torch_llm_ptq.llama.recipe import LlamaParams
>>> recipe = template_recipe("llama", LlamaParams, SupportMatrix.product(quant_scheme=["fp8"], algo=[None], kv_cache_dtype=[None]))
>>> recipe.name, recipe.summary
('llama', "PTQ for 'llama' checkpoints (Quark LLM template 'llama')")
>>> template_recipe("llama", LlamaParams, SupportMatrix.product(quant_scheme=["fp3"], algo=[None], kv_cache_dtype=[None]))
Traceback (most recent call last):
...
ValueError: Invalid recipe 'llama': ...

A model whose run differs (another loader, extra steps) writes its own ``run`` and ``validate`` on
:py:class:`~quark.experimental.cli.subcommands.torch_llm_ptq.params.TorchLLMParams` instead.
"""

from __future__ import annotations

from collections.abc import Sequence
from functools import partial
from types import UnionType
from typing import Annotated, Any, Literal, Union, get_args, get_origin

from pydantic import BeforeValidator, Field

from quark.experimental.cli.core.errors import UnsupportedError
from quark.experimental.cli.core.recipe import Recipe, RecipeResult, RunContext
from quark.experimental.cli.core.support_matrix import SupportMatrix
from quark.experimental.cli.core.validation import ExistingFile
from quark.experimental.cli.subcommands.torch_llm_ptq.params import TorchLLMParams, layer_config

TemplateScheme = Literal[
    "int4_wo_32",
    "int4_wo_64",
    "int4_wo_128",
    "int4_wo_per_channel",
    "int4_wa_64",
    "uint4_wo_32",
    "uint4_wo_64",
    "uint4_wo_128",
    "uint4_wo_per_channel",
    "int8",
    "fp8",
    "ptpc_fp8",
    "mxfp4",
    "mxfp4_weight_only",
    "mxfp6_e3m2",
    "mxfp6_e2m3",
    "mxfp8_e4m3",
    "mxfp8_e5m2",
    "mxfp4_mxfp6_e2m3",
    "mxfp4_fp8",
    "amdfp4",
    "amdfp4_g32",
    "int4_fp8",
    "mx6",
    "mx9",
    "bfp16",
    "bf16",
    "nvfp4",
    "fp4_block16_scale_e4m3",
    "amdfp4_global16",
    "amdfp4_global32",
    "gguf_q2_0",
    "gguf_q2_0_imatrix",
    "gguf_q4_0",
    "gguf_q4_1",
    "gguf_q5_0",
    "gguf_q5_1",
    "gguf_q8_0",
    "gguf_q4_k",
    "gguf_q5_k",
    "gguf_q6_k",
    "gguf_iq4_nl",
    "gguf_iq4_xs",
    "gguf_iq2_xxs",
    "gguf_iq2_xs",
    "gguf_iq2_s",
]
"""Every built-in scheme of ``LLMTemplate`` (``LLMTemplate.get_supported_schemes()``; a test keeps them
equal). A recipe that offers them all uses it as is; the allowlist says which ones were validated."""

TemplateAlgorithm = Literal[
    "awq",
    "gptq",
    "gptaq",
    "qronos",
    "smoothquant",
    "autosmoothquant",
    "autoround",
    "twobitscalar",
    "rotation",
    "imatrix",
    "imatrix_apply",
    "local_hessian",
]
"""Every algorithm ``LLMTemplate.get_config`` takes (``get_supported_algorithm_types()``)."""


def _one_or_more(value: Any) -> Any:
    return [value] if isinstance(value, str) else value


one_or_more = BeforeValidator(_one_or_more)
"""Makes a list field also take one item on its own, as ``Annotated[list[...], one_or_more]``:
``algo="awq"`` is ``algo=["awq"]`` in the Python API, as before ``--algo`` took several."""

TemplateAlgorithms = Annotated[list[TemplateAlgorithm], one_or_more]
"""The ``algo`` type of a recipe that offers every algorithm (a narrower recipe writes
``Annotated[list[Literal["awq", "gptq"]], one_or_more]``)."""


def scheme_field() -> Any:
    """The ``quant_scheme`` field of a template recipe; narrow its type to the schemes it supports."""
    return Field(description="quantization scheme (a built-in LLMTemplate scheme)")


def algo_field() -> Any:
    """The ``algo`` field of a template recipe, a list of algorithms; narrow its item type to the
    algorithms it supports (``Annotated[list[Literal["awq", "gptq"]], one_or_more] | None``)."""
    return Field(
        default=None,
        min_length=1,
        description="accuracy-recovery algorithms, run in the order given (--algo rotation gptq)",
    )


def kv_cache_field() -> Any:
    """The ``kv_cache_dtype`` field of a template recipe; narrow its type to the KV-cache dtypes it supports."""
    return Field(default=None, description="also quantize the KV cache")


class TemplateParams(TorchLLMParams):
    """The choices of a template recipe. A recipe subclasses it and narrows ``quant_scheme``, ``algo``
    and ``kv_cache_dtype`` to ``Literal`` types, with :py:func:`scheme_field`, :py:func:`algo_field`
    and :py:func:`kv_cache_field`, so ``--help`` lists the values and a typo exits 2. The allowlist
    then picks the validated combinations of those values."""

    quant_scheme: str = scheme_field()
    algo: Sequence[str] | None = algo_field()  # a recipe narrows it: TemplateAlgorithms, or its own list
    kv_cache_dtype: str | None = kv_cache_field()
    exclude_layers: list[str] | None = Field(
        default=None,
        description="layer name patterns to leave unquantized (default: the template's, e.g. lm_head); "
        "the flag with no pattern quantizes every layer, lm_head included",
    )
    template_file: ExistingFile | None = Field(
        default=None,
        description="JSON file of an LLM template that replaces the built-in one for this model type "
        "(see 'quark-cli register-template -h'). Not covered by the allowlist",
    )


def _other_model(template: str, model_dir: str, model_type: str) -> UnsupportedError:
    return UnsupportedError(
        f"{model_dir} is a '{model_type}' model; the {template.replace('_', '-')} recipe quantizes "
        f"'{template}' models only. Run 'quark-cli torch-llm-ptq --help' for the other recipes."
    )


def validate(template: str, params: TemplateParams) -> None:
    """Refuse what the allowlist cannot express, at plan time and before the venv is built: another
    model type (from its config.json), and an algorithm with ``--multi-device``, which Quark runs
    without algorithms only."""
    from quark.experimental.cli.shared.model_loaders.hf import config_model_type

    if params.multi_device and params.algo is not None:
        raise UnsupportedError(
            f"--multi-device runs without an algorithm; drop --algo {' '.join(params.algo)} or --multi-device."
        )
    model_type = config_model_type(params.model_dir)
    if model_type is not None and model_type != template:
        raise _other_model(template, params.model_dir, model_type)


def run(template: str, params: TemplateParams, ctx: RunContext) -> RecipeResult:
    """Quantize ``params.model_dir`` with the ``template`` LLM template, export it, and report its
    WikiText-2 perplexity unless ``--no-evaluate``."""
    from quark.experimental.cli.shared.calib_data.llm import llm_calibration_loader
    from quark.experimental.cli.shared.evaluation.perplexity import wikitext_perplexity
    from quark.experimental.cli.shared.export.safetensors import export_quantized_llm
    from quark.experimental.cli.shared.model_loaders.hf import load_llm, read_model_type, resolve_device
    from quark.experimental.cli.shared.quant_config.llm_template import (
        build_llm_config,
        load_template_file,
        needs_calibration_data,
    )
    from quark.torch import ModelQuantizer

    model_type = read_model_type(params.model_dir, params.trust_remote_code)  # also when plan() could not tell
    if model_type != template:
        raise _other_model(template, params.model_dir, model_type)
    llm_template: Any = template  # the built-in template, or the --template-file one for this run only
    if params.template_file is not None:
        llm_template = load_template_file(template, params.template_file)
        ctx.progress("using the template file", template_file=str(params.template_file))
    config = build_llm_config(
        llm_template,
        params.quant_scheme,
        params.algo,
        params.kv_cache_dtype,
        params.exclude_layers,
        layer_config(params.layer_quant_scheme),
    )

    device = resolve_device(params.device)
    ctx.progress("loading model", model_dir=params.model_dir, device=device)
    llm = load_llm(
        params.model_dir, device, params.trust_remote_code, params.seq_len, params.multi_device, quant_config=config
    )
    calibration = None
    if needs_calibration_data(config):  # weight-only and dynamic schemes need no dataset
        ctx.progress("calibrating", dataset=params.dataset, samples=params.num_calib_data)
        calibration = llm_calibration_loader(
            params.dataset, llm.tokenizer, params.num_calib_data, params.seq_len, params.batch_size, llm.device
        )
    else:
        ctx.progress("no calibration data needed")
    # multi_device lets ModelQuantizer accept layers placed on the CPU: --device cpu, or --multi-device.
    quantizer = ModelQuantizer(config, multi_device=device == "cpu" or params.multi_device)
    model = quantizer.freeze(quantizer.quantize_model(llm.model, calibration))

    ctx.progress("exporting", output_dir=str(params.output_dir))
    export_quantized_llm(model, llm.tokenizer, params.output_dir)
    ctx.artifact("model", params.output_dir)
    if params.evaluate:
        ctx.progress("evaluating", dataset="wikitext-2")
        ctx.metric("perplexity", wikitext_perplexity(model, llm.tokenizer, llm.device))
    return RecipeResult()


def _list_of_choices(annotation: Any) -> bool:
    """``list[Literal[...]]``, ``Annotated[list[Literal[...]], ...]``, optionally ``| None``."""
    arms = (
        [a for a in get_args(annotation) if a is not type(None)]
        if get_origin(annotation) in (Union, UnionType)
        else [annotation]
    )
    if len(arms) != 1:
        return False
    arm = get_args(arms[0])[0] if get_origin(arms[0]) is Annotated else arms[0]
    return get_origin(arm) is list and get_origin(get_args(arm)[0]) is Literal


def template_recipe(
    template: str,
    params: type[TemplateParams],
    support: SupportMatrix,
    *,
    examples: tuple[str, ...] = (),
    validated_on: tuple[str, ...] = (),
    summary: str | None = None,
    extras: tuple[str, ...] = (),
) -> Recipe[Any]:
    """The recipe of the models of type ``template`` (``config.json``'s ``model_type``, also the key of
    ``LLMTemplate.get``): named after it with dashes for underscores, refusing every other model type,
    quantizing with ``LLMTemplate.get(template)`` (:py:func:`run`).

    ``params`` narrows the choices (:py:class:`TemplateParams`), ``support`` lists the combinations
    validated on the ``validated_on`` models, ``examples`` are full command lines (the tests plan
    each one), and ``extras`` are the family's ``pyproject.toml`` extras the model needs on top of its
    base. ``params.algo`` must be a list of choices (a ``Literal`` alone would be split into letters
    when the recipe runs), so a scalar one is refused here, when the recipe is built."""
    if not _list_of_choices(params.model_fields["algo"].annotation):
        raise ValueError(
            f"{params.__name__}.algo must be a list of choices, e.g. "
            '\'algo: Annotated[list[Literal["awq", "gptq"]], one_or_more] | None = algo_field()\' '
            "or 'algo: TemplateAlgorithms | None = algo_field()'"
        )
    return Recipe(
        name=template.replace("_", "-"),
        summary=summary or f"PTQ for '{template}' checkpoints (Quark LLM template '{template}')",
        params=params,
        support=support,
        run=partial(run, template),
        validate=partial(validate, template),
        examples=examples,
        validated_on=validated_on,
        extras=extras,
    )
