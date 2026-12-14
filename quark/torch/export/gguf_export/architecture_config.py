#
# Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
#
"""Declarative description of how a Hugging Face architecture is written to a GGUF file."""

from __future__ import annotations

import ast
import json
import operator
import re
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

HYPERPARAMETER_VALUE_TYPES = (
    "uint32",
    "uint32_array",
    # uint64 elements, for values that do not fit 32 bits: the int64 hash constants of the per-layer embedding of
    # Qwen3.8-Flash-Next (ple.layer_multipliers, ple.head_offsets, ple.head_vocab_sizes) are written by
    # GGUFWriter._add_u64_array.
    "uint64_array",
    "bool_array",
)
VOCABULARY_TYPES = ("bpe",)
TENSOR_OPERATIONS = (
    "stack_experts",
    "rename",
    "add_constant",
    "split",
    "concat",
    "reshape",
    "transpose",
    "force_float32",
    "force_float16",
    "force_bfloat16",
    "elementwise",
    "squeeze",
)
ELEMENTWISE_FUNCTIONS = ("neg_exp",)

_BINARY_OPERATORS: dict[type[ast.operator], Callable[[Any, Any], Any]] = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.FloorDiv: operator.floordiv,
}


_ARCHITECTURE_FIELDS = {
    "gguf_architecture",
    "architectures",
    "vocabulary",
    "hyperparameters",
    "skipped_tensor_suffixes",
    "tensor_rules",
    "extra_blocks",
    "extra_block_prefix",
}
_HYPERPARAMETER_FIELDS = {"key", "type", "from", "expression", "per_layer", "optional"}
_VOCABULARY_FIELDS = {"type", "pre_tokenizer"}
_TENSOR_RULE_FIELDS = {
    "operation",
    "suffix",
    "pattern",
    "num_experts",
    "replacement",
    "value",
    "axis",
    "sizes",
    "outputs",
    "parts",
    "shape",
    "dims",
    "function",
}
# For each operation the fields it needs and the optional ones.
_TENSOR_RULE_OPERATION_FIELDS: dict[str, tuple[set[str], set[str]]] = {
    "stack_experts": ({"pattern", "num_experts"}, {"axis"}),
    "rename": ({"pattern", "replacement"}, set()),
    "add_constant": ({"suffix", "value"}, set()),
    "split": ({"pattern", "outputs", "sizes"}, {"axis"}),
    "concat": ({"parts", "replacement"}, {"axis"}),
    "reshape": ({"pattern", "shape"}, set()),
    "transpose": ({"pattern", "dims"}, set()),
    "force_float32": ({"suffix"}, set()),
    "force_float16": ({"suffix"}, set()),
    "force_bfloat16": ({"suffix"}, set()),
    "elementwise": ({"pattern", "function"}, {"axis"}),
    "squeeze": ({"pattern"}, {"axis"}),
}


@dataclass
class HyperparameterRule:
    """
    One metadata entry written next to the ones that every architecture has (context length, embedding length, head
    counts, ...). Its value is the first of ``source_keys`` present in the Hugging Face configuration, or the value of
    an ``expression`` of configuration entries (arithmetic, or list literals joined with ``+`` for the array types, e.g.
    ``"default(rope_parameters.mrope_section, [11, 11, 10]) + [0]"`` for ``rope.dimension_sections``: the sections
    of the multimodal rotary embedding of Qwen3.5 have three entries, which llama.cpp pads to the four it reads), or,
    for the array types, one value per layer chosen by the
    type of the layer (``per_layer``).

    :param str key: The GGUF key without the architecture prefix, e.g. ``"rope.dimension_count"``.
    :param str value_type: One of ``HYPERPARAMETER_VALUE_TYPES``.
    :param tuple[str, ...] source_keys: Configuration entries to read, as dotted paths such as ``"rope_parameters.rope_theta"``.
    :param str | None expression: An arithmetic expression (``+ - * //``, parentheses, numbers) of configuration
        entries written as dotted paths, e.g. ``"hidden_size // num_attention_heads"``, with ``default(path, fallback)``
        for an entry that may be absent.
    :param dict[str, Any] | None per_layer: For the array types: ``{"source": "layer_types",
        "values": {"sliding_attention": true, "full_attention": false}}``. ``source`` is a configuration entry holding a
        list with one entry per layer, and ``values`` gives the element for each distinct entry (numbers are looked up
        by their text, ``"48"``), as a number or a boolean, or as an expression (a string) for a value that comes from
        the configuration. ``extra`` is the element for each block that ``extra_blocks`` adds after the layers.
    """

    key: str
    value_type: str
    source_keys: tuple[str, ...] = ()
    expression: str | None = None
    per_layer: dict[str, Any] | None = None
    # A configuration may lack the entry (e.g. `image_token_id` of a text-only config): then it is not written, like
    # convert_hf_to_gguf.py does.
    optional: bool = False


@dataclass
class TensorRule:
    """
    A rearrangement of some tensors of the exported model.

    ``"rename"`` renames the tensors whose whole name matches ``pattern`` with the regular expression substitution
    ``replacement``, for a tensor that the Hugging Face model names differently from ``gguf.TensorNameMap``. An
    ``{expression}`` in the new name (also in the names of the other operations) is replaced by the value of the
    expression of configuration entries, e.g. ``model.layers.{num_hidden_layers}.eh_proj.weight``.

    ``"add_constant"`` adds ``value`` to the tensors whose name ends with ``suffix`` (for example the ``1`` that Gemma
    norms have), which must be floating point.

    ``"stack_experts"`` stacks the weights of the experts of a mixture of experts layer, which the export holds as one
    tensor each, into the one tensor with a leading expert dimension that llama.cpp reads. It uses ``pattern`` (a
    regular expression that matches the whole name of an expert weight and has the groups ``prefix``, ``expert`` and
    ``projection``; the stacked tensor is named ``<prefix>.<projection>.weight``) and ``num_experts`` (an
    expression, as for a hyperparameter, for the number of experts). With ``axis``, the parts are joined along that
    existing axis in the order of their numbers instead of stacked, for a tensor stored in numbered shards.

    The operations that follow work on every tensor that matches ``pattern`` (a regular expression for the whole name,
    whose named groups can be used in the names of the results, as ``\\g<prefix>``). The rules apply in order, each one
    to every tensor that the rules before it gave. A size or a shape entry is a number or an expression of
    configuration entries, as for a hyperparameter. A tensor of GGUF blocks (``uint8``) can only be split or
    concatenated along an axis that is not the last one.

    ``"split"`` cuts the tensor along ``axis`` into pieces of ``sizes`` (one per name of ``outputs``, which are
    substitution templates for the names; the last size can be ``-1`` for the rest).

    ``"concat"`` joins the tensors of the ``parts`` (patterns, one per part, in the order of the result) that have the
    same values of the named groups along ``axis`` into the tensor named by the ``replacement`` template.

    ``"reshape"`` gives the tensor the ``shape`` (one entry can be ``-1``), and ``"transpose"`` permutes its axes by
    ``dims`` (a permutation of the axis numbers). Both need a floating point tensor.

    ``"elementwise"`` replaces the floating point tensor by ``function`` of it: ``"neg_exp"`` (``-exp(x)``, the state
    matrix of a state space layer).

    ``"squeeze"`` removes the axis ``axis`` of size one of the tensors, or all the axes of size one without ``axis``.
    The other tensors keep the shape of the checkpoint, like in ``convert_hf_to_gguf.py``.

    ``"force_float32"`` writes the tensors whose name ends with ``suffix`` as ``float32``.

    ``"force_float16"`` writes the tensors whose name ends with ``suffix`` as ``float16``, but only when the export is
    quantized (some weight is written as GGUF blocks); a float export keeps the dtype of the tensor. This is what
    ``llama-quantize`` does to a weight whose row length fits no block size, such as the ``[4, 10240]`` convolution of
    the per-layer embedding of Qwen3.8-Flash-Next: every fallback of its quantization chain ends at ``F16``
    (``llama_tensor_get_type`` of src/llama-quant.cpp), while ``--outtype f32`` leaves it at ``F32``.

    ``"force_bfloat16"`` writes the floating point tensors whose name ends with ``suffix`` as ``BF16``, as the floats of
    a file converted with ``convert_hf_to_gguf.py --outtype bf16`` that ``llama-quantize`` leaves unquantized. A
    ``bfloat16`` checkpoint keeps its exact values. Put it after the rules that rearrange the tensor.
    """

    operation: str
    suffix: str = ""
    pattern: str = ""
    num_experts: str = ""
    replacement: str = ""
    value: float = 0.0
    axis: int | None = None
    sizes: tuple[Any, ...] = ()
    outputs: tuple[str, ...] = ()
    parts: tuple[str, ...] = ()
    shape: tuple[Any, ...] = ()
    dims: tuple[int, ...] = ()
    function: str = ""


@dataclass
class ArchitectureConfig:
    """
    How the models of one or several Hugging Face architectures are written to GGUF.

    :param str gguf_architecture: The name of the ``gguf.MODEL_ARCH`` entry, e.g. ``"QWEN3"``. It fixes the tensor
        names (``gguf.TensorNameMap``) and the prefix of the metadata keys.
    :param tuple[str, ...] architectures: The values of ``architectures`` in the Hugging Face configuration to serve.
    :param str vocabulary_type: ``"bpe"`` (``tokenizer.json``), the only vocabulary type that is supported.
    :param str | None pre_tokenizer: The ``tokenizer.ggml.pre`` value of the vocabulary, e.g. ``"qwen35"``.
    :param list[HyperparameterRule] hyperparameters: The metadata entries beyond the common ones.
    :param tuple[str, ...] skipped_tensor_suffixes: Tensors of the exported model that are not written.
    :param list[TensorRule] tensor_rules: The tensors that are rearranged.
    :param str | None extra_blocks: An expression (as for a hyperparameter) for blocks that the model has after its
        layers, such as the next-token prediction layers (``"default(num_nextn_predict_layers, 0)"``). They count in
        ``block_count`` and in the tensor names that are known.
    :param str | None extra_block_prefix: The prefix of the names, in the checkpoint, of the tensors of the extra blocks
        (``"mtp."``). ``transformers`` does not load the multi-token prediction (MTP) layer, so a model exported from
        memory has no such tensors: the writer then announces no extra block (``block_count``, ``nextn_predict_layers``
        and the per-layer arrays), which llama.cpp could not find in the file. Only the prefix is needed to tell, not
        the full description of the tensors that a quantized export of the layer needs.
    """

    gguf_architecture: str
    architectures: tuple[str, ...]
    vocabulary_type: str
    pre_tokenizer: str | None = None
    hyperparameters: list[HyperparameterRule] = field(default_factory=list)
    skipped_tensor_suffixes: tuple[str, ...] = ()
    tensor_rules: list[TensorRule] = field(default_factory=list)
    extra_blocks: str | None = None
    extra_block_prefix: str | None = None

    @classmethod
    def from_dict(cls, description: dict[str, Any]) -> ArchitectureConfig:
        """
        Build the configuration from its JSON description and check it.

        :param dict[str, Any] description: The decoded JSON object.
        :return: The configuration.
        :rtype: ArchitectureConfig
        :raises ValueError: If a field is unknown, missing or has an unsupported value.
        """
        unknown_fields = set(description) - _ARCHITECTURE_FIELDS
        if unknown_fields:
            raise ValueError(f"Unknown fields {sorted(unknown_fields)} in the architecture config.")
        for required_field in ("gguf_architecture", "architectures", "vocabulary"):
            if required_field not in description:
                raise ValueError(f"The architecture config has no `{required_field}`.")
        architectures = tuple(description["architectures"])
        if not architectures:
            raise ValueError("`architectures` of the architecture config must not be empty.")

        vocabulary = description["vocabulary"]
        unknown_vocabulary_fields = set(vocabulary) - _VOCABULARY_FIELDS
        if unknown_vocabulary_fields:
            raise ValueError(f"Unknown fields {sorted(unknown_vocabulary_fields)} in `vocabulary`.")
        if vocabulary.get("type") not in VOCABULARY_TYPES:
            raise ValueError(f"`vocabulary.type` must be one of {VOCABULARY_TYPES}, got {vocabulary.get('type')!r}.")

        hyperparameters = []
        for hyperparameter in description.get("hyperparameters", []):
            hyperparameters.append(_parse_hyperparameter(hyperparameter))

        tensor_rules = []
        for tensor_rule in description.get("tensor_rules", []):
            tensor_rules.append(_parse_tensor_rule(tensor_rule))

        extra_blocks = description.get("extra_blocks")
        if extra_blocks is not None:
            _check_expression(extra_blocks, "`extra_blocks`")

        return cls(
            gguf_architecture=description["gguf_architecture"],
            architectures=architectures,
            vocabulary_type=vocabulary["type"],
            pre_tokenizer=vocabulary.get("pre_tokenizer"),
            hyperparameters=hyperparameters,
            skipped_tensor_suffixes=tuple(description.get("skipped_tensor_suffixes", [])),
            tensor_rules=tensor_rules,
            extra_blocks=extra_blocks,
            extra_block_prefix=description.get("extra_block_prefix"),
        )


def _parse_hyperparameter(description: dict[str, Any]) -> HyperparameterRule:
    unknown_fields = set(description) - _HYPERPARAMETER_FIELDS
    if unknown_fields:
        raise ValueError(f"Unknown fields {sorted(unknown_fields)} in the hyperparameter {description}.")
    if "key" not in description or "type" not in description:
        raise ValueError(f"A hyperparameter needs a `key` and a `type`: {description}.")
    if description["type"] not in HYPERPARAMETER_VALUE_TYPES:
        raise ValueError(
            f"`type` of hyperparameter `{description['key']}` must be one of {HYPERPARAMETER_VALUE_TYPES}, "
            f"got {description['type']!r}."
        )
    sources = [name for name in ("from", "expression", "per_layer") if name in description]
    if len(sources) != 1:
        raise ValueError(
            f"Hyperparameter `{description['key']}` needs exactly one of `from`, `expression`, `per_layer`."
        )
    is_array = description["type"].endswith("_array")
    # An array may also be an expression that gives a list, e.g. `[i - 1 for i in ple_layer_ids]`.
    if is_array and not ("per_layer" in description or "expression" in description):
        raise ValueError(f"The array hyperparameter `{description['key']}` needs `per_layer` or `expression`.")
    if not is_array and "per_layer" in description:
        raise ValueError(f"Hyperparameter `{description['key']}` uses `per_layer` only for an array type.")
    per_layer = description.get("per_layer")
    if per_layer is not None and not {"source", "values"} <= set(per_layer) <= {"source", "values", "extra"}:
        raise ValueError(
            f"`per_layer` of hyperparameter `{description['key']}` needs `source` and `values`, and may have `extra`."
        )
    expression = description.get("expression")
    if expression is not None:
        _check_expression(expression, f"`expression` of hyperparameter `{description['key']}`")
    return HyperparameterRule(
        key=description["key"],
        value_type=description["type"],
        source_keys=tuple(description.get("from", ())),
        expression=expression,
        per_layer=None if per_layer is None else dict(per_layer),
        optional=bool(description.get("optional", False)),
    )


def _check_expression(expression: str, what: str) -> None:
    try:
        ast.parse(expression, mode="eval")
    except SyntaxError as error:
        raise ValueError(f"{what} is not valid: {error}") from error


def _parse_tensor_rule(description: dict[str, Any]) -> TensorRule:
    unknown_fields = set(description) - _TENSOR_RULE_FIELDS
    if unknown_fields:
        raise ValueError(f"Unknown fields {sorted(unknown_fields)} in the tensor rule {description}.")
    if description.get("operation") not in TENSOR_OPERATIONS:
        raise ValueError(
            f"`operation` of a tensor rule must be one of {TENSOR_OPERATIONS}, got {description.get('operation')!r}."
        )
    fields = set(description) - {"operation"}
    required_fields, optional_fields = _TENSOR_RULE_OPERATION_FIELDS[description["operation"]]
    if not required_fields <= fields <= required_fields | optional_fields:
        raise ValueError(
            f"The tensor rule {description} needs the fields {sorted(required_fields)} and may have "
            f"{sorted(optional_fields)} besides `operation`."
        )
    patterns = list(description.get("parts", ()))
    if "pattern" in description:
        patterns.append(description["pattern"])
    compiled_patterns = []
    for pattern in patterns:
        try:
            compiled_patterns.append(re.compile(pattern))
        except re.error as error:
            raise ValueError(
                f"`pattern` {pattern!r} of the tensor rule {description} is not a regular expression: {error}"
            ) from error
    if description["operation"] == "stack_experts" and not {"prefix", "expert", "projection"} <= set(
        compiled_patterns[0].groupindex
    ):
        raise ValueError(f"`pattern` of the tensor rule {description} needs the groups prefix, expert and projection.")
    if description["operation"] == "split":
        outputs = description["outputs"]
        if len(outputs) < 2 or len(description["sizes"]) != len(outputs):
            raise ValueError(f"The split rule {description} needs at least two `outputs` and one `sizes` entry each.")
    if description["operation"] == "elementwise" and description["function"] not in ELEMENTWISE_FUNCTIONS:
        raise ValueError(f"`function` of the rule {description} must be one of {ELEMENTWISE_FUNCTIONS}.")
    if description["operation"] == "concat" and len(description["parts"]) < 2:
        raise ValueError(f"The concat rule {description} needs at least two `parts`.")
    if description["operation"] == "transpose" and sorted(description["dims"]) != list(range(len(description["dims"]))):
        raise ValueError(f"`dims` of the transpose rule {description} must be a permutation of the axis numbers.")
    for entry in (*description.get("sizes", ()), *description.get("shape", ())):
        if isinstance(entry, str):
            _check_expression(entry, f"The size {entry!r} of the tensor rule {description}")
    for list_field in ("outputs", "parts", "sizes", "shape", "dims"):
        if list_field in description:
            description = {**description, list_field: tuple(description[list_field])}
    return TensorRule(**description)


class MissingValueError(KeyError):
    """A configuration entry that an expression reads is not in the model configuration."""


def evaluate_expression(
    expression: str, lookup: Callable[[str], Any], functions: dict[str, Callable[..., Any]] | None = None
) -> Any:
    """
    Evaluate an arithmetic expression of configuration entries. Only constants (numbers, strings, ``True``,
    ``False``, ``None``), the operators ``+ - * //`` (``+`` also joins lists) and the unary minus, parentheses, dotted paths,
    ``default(path, fallback)``, the functions of ``functions``, lists ``[a, b]``,
    indexing ``a[i]`` and a comprehension with one ``for`` (``[x - 1 for x in ids]``) are allowed, so a configuration file cannot run code.

    The lists are for the array metadata that convert_hf_to_gguf.py derives from configuration lists, e.g.
    ``ple.layers`` of Qwen3.8-Flash-Next is ``[i - 1 for i in ple_layer_ids]`` (1-based in the configuration) and its
    ``attention.compress_ratios`` has one entry per layer of ``layer_types`` plus one per MTP layer
    (conversion/qwen4exp.py).

    :param str expression: The expression, e.g. ``"hidden_size // num_attention_heads"``.
    :param Callable[[str], Any] lookup: Returns the value of a dotted path, or raises ``MissingValueError``.
    :param dict functions: More functions the expression may call, e.g. those of a model writer that read tensors of
        the checkpoint (``tensor_values``, ``tensor_shape``).
    :return: The value of the expression.
    :raises MissingValueError: If an entry that the expression needs is missing.
    :raises ValueError: If the expression uses anything else than the allowed syntax.
    """

    def dotted_path(node: ast.expr) -> str | None:
        if isinstance(node, ast.Name):
            return node.id
        if isinstance(node, ast.Attribute):
            parent = dotted_path(node.value)
            return None if parent is None else f"{parent}.{node.attr}"
        return None

    allowed_functions = dict(functions or {})
    # The variables of the comprehensions being evaluated: `x` of `[x - 1 for x in ids]`, by name.
    local_variables: dict[str, Any] = {}

    def evaluate(node: ast.expr) -> Any:
        if isinstance(node, ast.Constant) and (node.value is None or isinstance(node.value, int | float | str)):
            return node.value
        if isinstance(node, ast.Name) and node.id in local_variables:
            return local_variables[node.id]
        path = dotted_path(node)
        if path is not None:
            # `True`, `False` and `None` are parsed as constants above, so every name here is a configuration path.
            return lookup(path)
        if isinstance(node, ast.List):
            return [evaluate(element) for element in node.elts]
        if isinstance(node, ast.Subscript) and not isinstance(node.slice, ast.Slice):
            # An index only, e.g. `eos_token_id[-1]`: the last of several end-of-sequence ids.
            return evaluate(node.value)[evaluate(node.slice)]
        if (
            isinstance(node, ast.ListComp)
            and len(node.generators) == 1
            and isinstance(node.generators[0].target, ast.Name)
            and not node.generators[0].ifs
            and not node.generators[0].is_async
        ):
            generator = node.generators[0]
            assert isinstance(generator.target, ast.Name)  # checked above; tells the type checker
            variable = generator.target.id
            elements = []
            for item in evaluate(generator.iter):
                local_variables[variable] = item
                elements.append(evaluate(node.elt))
            local_variables.pop(variable, None)
            return elements
        if isinstance(node, ast.BinOp) and type(node.op) in _BINARY_OPERATORS:
            # `+` also joins two lists, e.g. `default(rope_parameters.mrope_section, [11, 11, 10]) + [0]`.
            return _BINARY_OPERATORS[type(node.op)](evaluate(node.left), evaluate(node.right))
        if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.USub):
            return -evaluate(node.operand)
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id == "default":
            if len(node.args) != 2 or node.keywords:
                raise ValueError("`default` takes a path and a fallback.")
            try:
                return evaluate(node.args[0])
            except MissingValueError:
                return evaluate(node.args[1])
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id in allowed_functions:
            if node.keywords:
                raise ValueError(f"`{node.func.id}` takes positional arguments only.")
            return allowed_functions[node.func.id](*(evaluate(argument) for argument in node.args))
        raise ValueError(f"Unsupported syntax {ast.dump(node)} in the expression {expression!r}.")

    return evaluate(ast.parse(expression, mode="eval").body)


def load_architecture_configs(path: str | Path) -> list[ArchitectureConfig]:
    """
    Read architecture configurations from a JSON file, or from every ``*.json`` file of a directory.

    :param Union[str, Path] path: The file or the directory.
    :return: The configurations, in the order of the sorted file names.
    :rtype: list[ArchitectureConfig]
    """
    config_path = Path(path)
    if config_path.is_dir():
        config_files = sorted(config_path.glob("*.json"))
    else:
        config_files = [config_path]
    configs = []
    for config_file in config_files:
        with open(config_file) as file:
            configs.append(ArchitectureConfig.from_dict(json.load(file)))
    return configs
