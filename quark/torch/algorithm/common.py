from __future__ import annotations

import copy
from collections.abc import Iterator
from contextlib import AbstractContextManager, contextmanager, nullcontext
from types import TracebackType
from typing import Any, final

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from tqdm import tqdm

from quark.common.utils.log import ScreenLogger
from quark.torch.algorithm.blockwise_tuning.blockwise_utils import block_forward
from quark.torch.algorithm.processor import BaseAlgoProcessor
from quark.torch.algorithm.utils.coverage import SelectionPlan
from quark.torch.algorithm.utils.module import get_device, get_named_quant_linears, move_to_device
from quark.torch.algorithm.utils.prepare import (
    get_model_layers,
    init_blockwise_algo,
    init_device_map,
    reset_model_kv_cache,
)
from quark.torch.algorithm.utils.utils import clear_memory
from quark.torch.quantization.config.type import QSchemeType
from quark.torch.quantization.nn.modules.quantize_fused_experts import skip_fused_experts_compute
from quark.torch.quantization.observer.observer import PerChannelMinMaxObserver
from quark.torch.quantization.tensor_quantize import FakeQuantizeBase, ScaledFakeQuantize, gguf_weight_quantizer
from quark.torch.utils import QUARK_DISABLE_CUDA_GRAPH

logger = ScreenLogger(__name__)

CPU = torch.device("cpu")
META = torch.device("meta")
CUDA = torch.device("cuda")

_HIPBLAS_ALLOC_FAILED = "HIPBLAS_STATUS_ALLOC_FAILED"
_HIPBLAS_TRSM = "hipblasStrsmBatched"
_CHOLESKY_INVERSE_FALLBACK_CHUNK_SIZE = 16


def _is_hipblas_workspace_error(error: RuntimeError) -> bool:
    """Whether a batched inverse failed inside hipBLAS's TRSM workspace.

    ROCm 7.2 reports the same failure either as ``HIPBLAS_STATUS_ALLOC_FAILED`` or as
    ``<unknown>``, both raised from ``hipblasStrsmBatched``. Smaller batches avoid it in both cases.
    """
    message = str(error)
    return _HIPBLAS_ALLOC_FAILED in message or _HIPBLAS_TRSM in message


def cholesky_inverse_with_workspace_fallback(H: torch.Tensor) -> torch.Tensor:
    """Chunk a batched inverse only when hipBLAS's TRSM workspace fails.

    On the fallback path each chunk is independent, so the inverse is written back
    into ``H`` instead of allocating a second ``[E, cols, cols]`` buffer. Chunks
    that already succeeded are kept; a later workspace failure resumes from that
    index with a smaller batch.
    """
    try:
        return torch.cholesky_inverse(H)
    except RuntimeError as error:
        if not _is_hipblas_workspace_error(error) or H.dim() < 3 or H.shape[0] <= 1:
            raise

    num_matrices = H.shape[0]
    chunk_size = min(_CHOLESKY_INVERSE_FALLBACK_CHUNK_SIZE, max(num_matrices // 2, 1))
    start = 0
    logger.warning(
        "Batched Cholesky inverse exhausted the hipBLAS workspace; retrying from matrix %s with batch size %s.",
        start,
        chunk_size,
    )

    while start < num_matrices:
        end = min(start + chunk_size, num_matrices)
        try:
            chunk_result = torch.cholesky_inverse(H[start:end])
        except RuntimeError as error:
            if not _is_hipblas_workspace_error(error) or chunk_size == 1:
                raise
            chunk_size = max(chunk_size // 2, 1)
            logger.warning(
                "Batched Cholesky inverse exhausted the hipBLAS workspace; retrying from matrix %s with batch size %s.",
                start,
                chunk_size,
            )
            continue

        H[start:end].copy_(chunk_result)
        del chunk_result
        start = end

    return H


def safe_cholesky(H: torch.Tensor, *, upper: bool = False) -> tuple[torch.Tensor | None, RuntimeError | None]:
    """Try a Cholesky decomposition without choosing an algorithm-specific fallback.

    :param H: Matrix or batch of matrices to factor.
    :param upper: Whether to return the upper triangular factor.
    :return: ``(factor, None)`` on success, or ``(None, error)`` on a non-OOM
        ``RuntimeError``. The caller chooses the fallback or re-raises the error.
    :raises torch.cuda.OutOfMemoryError: If the operation runs out of memory.
    """
    try:
        return torch.linalg.cholesky(H, upper=upper), None
    except torch.cuda.OutOfMemoryError:
        raise
    except RuntimeError as error:
        return None, error


def safe_cholesky_inverse(H: torch.Tensor) -> tuple[torch.Tensor | None, RuntimeError | None]:
    """Try a Cholesky inverse, preserving the batched workspace recovery.

    :param H: Lower triangular Cholesky factor or batch of factors. Workspace
        recovery may overwrite this tensor; discard it on failure.
    :return: ``(inverse, None)`` on success, or ``(None, error)`` on a non-OOM
        ``RuntimeError``. The caller chooses the fallback or re-raises the error.
    :raises torch.cuda.OutOfMemoryError: If the operation runs out of memory.
    """
    try:
        return cholesky_inverse_with_workspace_fallback(H), None
    except torch.cuda.OutOfMemoryError:
        raise
    except RuntimeError as error:
        return None, error


def get_column_quantizer(
    group_size: int,
    static_groups: bool,
    actorder: bool,
    perm: torch.Tensor | None,
    W: torch.Tensor,
    scales: torch.Tensor | None,
    zero_points: torch.Tensor | None,
    quantizers: list[ScaledFakeQuantize],
    col: int,
    now_idx: int,
    scale: list[torch.Tensor],
    zero: list[torch.Tensor],
) -> tuple[ScaledFakeQuantize, torch.Tensor, torch.Tensor, int]:
    quantizer = quantizers[0]
    if group_size is None or group_size <= 0:
        return quantizer, scales, zero_points, now_idx
    if not static_groups:
        if col % group_size == 0:
            quantizer.observer.reset_min_max_vals()
            Wg = W[..., col : col + group_size]
            quantizer.observe(Wg.reshape(-1, Wg.shape[-1]) if Wg.dim() == 3 else Wg)
        if (col // group_size) - now_idx == -1:
            scale.append(quantizer.scale)
            zero.append(quantizer.zero_point)
            now_idx += 1
        return quantizer, quantizer.scale, quantizer.zero_point, now_idx
    E, rows = W.shape[0], W.shape[1]
    assert scales is not None and zero_points is not None
    n_groups = scales.shape[-1]
    if actorder:
        assert perm is not None
        g = perm[..., col] // group_size
    else:
        g = torch.full((E,), col // group_size, device=scales.device, dtype=torch.long)
    g_idx = g.view(E, 1, 1).expand(E, rows, 1)
    col_scale = torch.gather(scales.view(E, rows, n_groups), dim=-1, index=g_idx).reshape(-1)
    col_zero = torch.gather(zero_points.view(E, rows, n_groups), dim=-1, index=g_idx).reshape(-1)
    return quantizer, col_scale, col_zero, now_idx


def is_batched_moe_expert_ids(inp: torch.Tensor, expert_idx: torch.Tensor | None) -> bool:
    return bool(
        expert_idx is not None
        and torch.is_tensor(expert_idx)
        and expert_idx.ndim == 1
        and inp.ndim == 2
        and expert_idx.numel() == inp.shape[0]
    )


def iter_expert_token_groups(
    inp: torch.Tensor,
    out: torch.Tensor | None,
    expert_idx: torch.Tensor | None,
) -> list[tuple[torch.Tensor, torch.Tensor | None, torch.Tensor | None]]:
    """Split a batched MoE hook ``(x [N, K], expert_ids [N])`` into per-expert groups.

    GPTQ consumes the batched pair in one ``bmm``. GPTAQ/Qronos still update per expert;
    ``unique.tolist()`` is one host sync instead of one sync per expert.
    """
    if expert_idx is None or not torch.is_tensor(expert_idx) or expert_idx.ndim == 0:
        return [(inp, out, expert_idx)]
    ids = expert_idx.reshape(-1)
    unique = torch.unique(ids, sorted=True)
    groups: list[tuple[torch.Tensor, torch.Tensor | None, torch.Tensor | None]] = []
    for e in unique.detach().cpu().tolist():
        mask = ids == int(e)
        groups.append((inp[mask], None if out is None else out[mask], ids.new_tensor(int(e))))
    return groups


def is_expert_module(name: str) -> bool:
    return "experts" in name


def hessian_collect_forward_context(layer: Any, grouped_inner_layers: dict[str, Any]) -> AbstractContextManager[None]:
    """Skip fused MoE GEMMs unless this collect is for expert modules."""
    if any(is_expert_module(name) for name in grouped_inner_layers):
        return nullcontext()
    return skip_fused_experts_compute(layer)


def _is_input_quantizer_name(name: str) -> bool:
    """``..._input_quantizer`` of a linear layer, or ``..._input_quantizers.<e>`` of a batched MoE experts module."""
    parts = name.split(".")
    return parts[-1] == "_input_quantizer" or (len(parts) > 1 and parts[-2] == "_input_quantizers")


@contextmanager
def dynamic_input_fake_quant(layer: nn.Module) -> Iterator[None]:
    """Temporarily enable the fake quantization of the dynamic input quantizers of ``layer``.

    Quark disables every fake quantizer while an algorithm runs. The quantized-model path of a Hessian-based algorithm has to
    see the activation quantization that the weights see at inference, so its forward runs inside this context.
    """
    quantizers = [
        m for name, m in layer.named_modules() if _is_input_quantizer_name(name) and getattr(m, "is_dynamic", False)
    ]
    previous = [m.fake_quant_enabled for m in quantizers]
    for m in quantizers:
        m.enable_fake_quant()
    try:
        yield
    finally:
        for m, was_enabled in zip(quantizers, previous, strict=True):
            if was_enabled:
                m.enable_fake_quant()
            else:
                m.disable_fake_quant()


def quantize_statistics_input(
    module: nn.Module, x: torch.Tensor, expert_idx: torch.Tensor | None = None
) -> torch.Tensor:
    """Quantize ``x`` with the dynamic input quantizer of ``module``, if it has one.

    A batched MoE experts module has one input quantizer per expert; ``expert_idx`` selects it (a scalar index, or one
    index per row of ``x``).

    A forward hook receives the input of a module before the module's own input quantizer, so the statistics hooks
    of the quantized-model path call this to collect what the weight sees at inference.
    """
    input_quantizers = getattr(module, "_input_quantizers", None)
    if input_quantizers is not None and expert_idx is not None:
        if not getattr(input_quantizers[0], "is_dynamic", False):
            return x
        with torch.no_grad():
            if is_batched_moe_expert_ids(x, expert_idx):
                return module._apply_input_quantizers(x, expert_idx)  # type: ignore[no-any-return, operator]
            return input_quantizers[int(expert_idx)](x)  # type: ignore[no-any-return]
    input_quantizer = getattr(module, "_input_quantizer", None)
    if getattr(input_quantizer, "is_dynamic", False):
        with torch.no_grad():
            return input_quantizer(x)  # type: ignore[no-any-return, misc]
    return x


class BaseHessianAlgorithm:
    """Base class for Hessian-based quantization algorithms."""

    def __init__(self, layer: nn.Module) -> None:
        self.layer = layer
        self.device = self.layer.weight.device
        self.columns = layer.weight.data.shape[-1]
        if self.device == META:
            # should be execute_device, When cuda0 is very small, it could be any other value.
            self.device = self.layer._hf_hook.execution_device
        W = layer.weight.data.clone()
        if isinstance(self.layer, nn.Conv2d):
            W = W.flatten(1)
        # Transformers might not be in the user environment, hence the class name check instead.
        if "transformers.pytorch_utils.Conv1D" in str(self.layer.__class__):
            W = W.t()

        batch = layer.weight.shape[:-2]
        self.H: torch.Tensor | None = torch.zeros(
            (*batch, self.columns, self.columns), device=self.device, dtype=torch.float32
        )
        # Qronos
        # self.G: torch.Tensor | None = torch.zeros((self.columns, self.columns), device=self.device, dtype=torch.float32)
        # Keep on CPU: dividing H by a GPU scalar rounds ~1 ULP off the host-scalar path, perturbing ill-conditioned solves.
        self.nsamples = torch.zeros(batch, device="cpu", dtype=torch.float64)
        self.q_input: torch.Tensor | None = None

        self._setup_quantizer()

    def _setup_quantizer(self) -> None:
        """Setup quantizer based on quantization scheme."""
        self.original_qspec = self.layer._weight_quantizer.observer.qspec

        # for per group minmaxobserver: group_size > 1 and group_size == -1
        if self.original_qspec.qscheme == QSchemeType.per_group:
            from quark.torch.quantization.config.config import QTensorConfig

            self.adjusted_qspec = QTensorConfig(
                dtype=self.original_qspec.dtype,
                qscheme=QSchemeType.per_channel,
                observer_cls=PerChannelMinMaxObserver,
                symmetric=self.original_qspec.symmetric,
                scale_type=self.original_qspec.scale_type,
                round_method=self.original_qspec.round_method,  # useless for perchannel
                ch_axis=0,
                is_dynamic=self.original_qspec.is_dynamic,
                mx_element_dtype=self.original_qspec.mx_element_dtype,
                scale_format=self.original_qspec.scale_format,
                scale_calculation_mode=self.original_qspec.scale_calculation_mode,
            )
            # Due to the difference between cuda and cpu hardware architecture and calculation precision,
            # it will lead to the difference in the last few bits of the value obtained from the calculation,
            # this difference will be amplified by the calculation method of GPTQ, you should keep the consistency of the device.
            self.quantizer = FakeQuantizeBase.get_fake_quantize(self.adjusted_qspec, self.device)
        # pertensor & perchannel
        else:
            self.quantizer = self.layer._weight_quantizer

    def _preprocess_input(self, inp: torch.Tensor) -> torch.Tensor:
        """Preprocess input tensor for Linear layers."""
        inp = inp.float()
        if len(inp.shape) == 2:
            inp = inp.unsqueeze(0)
        if isinstance(self.layer, nn.Linear) and len(inp.shape) == 3:
            inp = inp.reshape((-1, inp.shape[-1]))
            inp = inp.t()
        if isinstance(self.layer, nn.Conv2d):
            assert not isinstance(self.layer.padding, str)
            unfold = nn.Unfold(
                self.layer.kernel_size,
                dilation=self.layer.dilation,
                padding=self.layer.padding,
                stride=self.layer.stride,
            )
            inp = unfold(inp)
            inp = inp.permute([1, 0, 2])
            inp = inp.flatten(1)
        return inp

    def add_batch_quantized(
        self, quant_inp: torch.Tensor, out: torch.Tensor, name: str, expert_idx: torch.Tensor | None = None
    ) -> None:
        raise NotImplementedError("Implement in subclass")

    def add_batch_nonquantized(self, inp: torch.Tensor, out: torch.Tensor, name: str) -> None:
        raise NotImplementedError("Implement in subclass")

    def _get_weight(self) -> torch.Tensor:
        """Get weight tensor from layer."""
        if get_device(self.layer) == META:
            return self.layer._hf_hook.weights_map["weight"].data.to(self.layer._hf_hook.execution_device)
        return self.layer.weight.data.clone()

    def _set_weight(self, Q: torch.Tensor, orig_dtype: torch.dtype) -> None:
        """Set quantized weight back to layer."""
        # Directly replace weight in dict with qweight
        if get_device(self.layer) == META:
            self.layer._hf_hook.weights_map["weight"].data = Q.reshape(self.layer.weight.shape).to(orig_dtype).to("cpu")
        else:
            self.layer.weight.data = Q.reshape(self.layer.weight.shape).type_as(self.layer.weight.data)

    def _setup_quantizers(
        self, W: torch.Tensor, group_size: int, static_groups: bool
    ) -> tuple[list[FakeQuantizeBase], list[torch.Tensor], list[torch.Tensor]]:
        """Setup quantizers for different quantization schemes."""
        quantizers = []
        scale = []
        zero = []

        per_group = group_size is not None and group_size > 0

        if per_group:
            if static_groups:
                fixed_group_scales = None
                if getattr(self.layer._weight_quantizer, "_has_local_hessian_scales", False):
                    fixed_group_scales = self.layer._weight_quantizer.scale.detach()
                fixed_scales = None
                if fixed_group_scales is not None:
                    num_groups = self.columns // group_size
                    expected_numel = W[..., 0].numel() * num_groups
                    if fixed_group_scales.numel() != expected_numel:
                        raise ValueError(
                            f"Expected {expected_numel} fixed group scales for weight shape {tuple(W.shape)}, "
                            f"got shape {tuple(fixed_group_scales.shape)}."
                        )
                    fixed_scales = fixed_group_scales.to(device=W.device, dtype=torch.float32).reshape(
                        *W.shape[:-1], num_groups
                    )

                for i in range(0, self.columns, group_size):
                    quantizer = copy.deepcopy(self.quantizer)
                    if fixed_scales is None:
                        Wg = W[..., i : (i + group_size)]
                        quantizer.observe(Wg.reshape(-1, Wg.shape[-1]) if Wg.dim() == 3 else Wg)
                    else:
                        group_index = i // group_size
                        group_scale = fixed_scales[..., group_index].reshape(-1)
                        quantizer.scale = group_scale.to(dtype=quantizer.scale.dtype)
                        quantizer.zero_point = torch.zeros_like(group_scale, dtype=quantizer.zero_point.dtype)
                    quantizers.append(quantizer)
                    scale.append(quantizer.scale)
                    zero.append(quantizer.zero_point)
            else:
                quantizers.append(self.quantizer)
        else:
            if getattr(
                self.quantizer, "_per_expert_tensor", False
            ):  # this branch will always run the per-channel machinery
                E, out = W.shape[0], W.shape[1]
                n_sub = getattr(self.quantizer, "_num_sub_projections", 1)
                sub_out = out // n_sub
                self.quantizer.observe(W.reshape(E * n_sub, -1))
                self.quantizer.scale = self.quantizer.scale.repeat_interleave(
                    sub_out
                )  # TODO(jonahbernard): profile this
                self.quantizer.zero_point = self.quantizer.zero_point.repeat_interleave(sub_out)
            else:
                self.quantizer.observe(W.reshape(-1, W.shape[-1]) if W.dim() == 3 else W)
            quantizers.append(self.quantizer)
            scale.append(self.quantizer.scale)
            zero.append(self.quantizer.zero_point)

        return quantizers, scale, zero

    def _apply_activation_order(
        self, W: torch.Tensor, H: torch.Tensor, actorder: bool
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None, torch.Tensor | None]:
        """Apply activation ordering if enabled.

        W is [E, rows, cols] and H is [E, cols, cols] (E=1 for a plain linear). Each expert
        permutes its own columns by descending Hessian diagonal, so perm/invperm are [E, cols].
        """
        if actorder:
            diag = torch.diagonal(H, dim1=-2, dim2=-1)  # [E, cols]
            perm = torch.argsort(diag, dim=-1, descending=True)  # [E, cols]
            W = torch.gather(W, -1, perm.unsqueeze(1).expand_as(W))
            # Symmetric per-expert permutation H = P H Pᵀ (perm is [E, cols]).
            cols = perm.shape[-1]
            H = torch.gather(H, -2, perm.unsqueeze(-1).expand(-1, -1, cols))
            H = torch.gather(H, -1, perm.unsqueeze(-2).expand(-1, cols, -1))
            invperm = torch.argsort(perm, dim=-1)  # [E, cols]
            return W, H, perm, invperm
        return W, H, None, None

    def _update_layer_quantizer(self, scale: list[torch.Tensor], zero: list[torch.Tensor], group_size: int) -> None:
        """Update layer's quantizer with computed scale and zero point."""
        # scale and zero of perchannel, pertensor have been added to buffer
        # but per_group (any groupsize) need be added
        if group_size is not None:
            if group_size > 0:  # if not static, scale and zero_point need to be reordered when using quantization
                self.layer._weight_quantizer.scale = torch.cat([s.view(-1, 1) for s in scale], dim=1)
                self.layer._weight_quantizer.zero_point = torch.cat([z.view(-1, 1) for z in zero], dim=1)
            else:  # when group size == -1, static_group does not work
                self.layer._weight_quantizer.scale = self.quantizer.scale
                self.layer._weight_quantizer.zero_point = self.quantizer.zero_point

    def free(self) -> None:
        self.H = None
        clear_memory()


class BaseHessianProcessor(BaseAlgoProcessor):
    supports_selection_check = True

    """Base processor for Hessian-based algorithms."""

    # An override would silently win over the base and bypass its _weight_quantizer guard.
    # Checked at runtime because @final is inert here: pyproject disables mypy's "misc" code
    # for quark.*, which is what "Cannot override final attribute" is reported under.
    _LOCKED_SNAPSHOT_HELPERS = ("register_original_weights", "delete_original_weight_buffer")

    def __init_subclass__(cls, **kwargs: Any) -> None:
        super().__init_subclass__(**kwargs)
        for name in BaseHessianProcessor._LOCKED_SNAPSHOT_HELPERS:
            if name in cls.__dict__:
                raise TypeError(
                    f"{cls.__name__} overrides BaseHessianProcessor.{name}, which is final. "
                    "These two must stay in lockstep: register_original_weights only snapshots "
                    "modules that have a weight quantizer, and delete_original_weight_buffer clears "
                    "exactly what it wrote. An override of either desynchronises them -- "
                    "reintroducing the redundant weight_orig clones, or leaking the ones taken."
                )

    def __init__(self, model: nn.Module, quant_algo_config: Any, data_loader: DataLoader[torch.Tensor]) -> None:
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.flags(enabled=True, allow_tf32=False)

        self.model = model
        self.block_size = quant_algo_config.block_size
        self.act_order = quant_algo_config.desc_act
        self.static_groups = quant_algo_config.static_groups
        self.inside_layer_modules = quant_algo_config.inside_layer_modules
        self.model_decoder_layers = quant_algo_config.model_decoder_layers
        self.data_loader = data_loader
        self.device_map = init_device_map(self.model)
        # Resolve the patterns before caching calibration inputs, so ones that match nothing are
        # reported in seconds instead of after the whole run.
        self.selection_plan = self._build_selection_plan()
        self.selection_plan.validate()
        self._check_layers()
        self.modules, self.module_kwargs, self.inps = init_blockwise_algo(
            self.model, self.model_decoder_layers, self.data_loader
        )

        # In case we use CUDA Graph, this dictionary holds all the recorded graphs and all the static inputs to the graphs. The graphs have no outputs and modify the input in place.
        self.graphs: dict[str, tuple[list[torch.cuda.CUDAGraph], dict[str, Any]]] = {}
        self._use_cuda = next(iter(model.parameters())).device.type == "cuda"
        self.use_cuda_graphs = not QUARK_DISABLE_CUDA_GRAPH and self.static_groups and self._use_cuda
        self._use_original_weight = False

    @staticmethod
    def quantizable_modules(layer: nn.Module) -> dict[str, nn.Module]:
        """The linears a Hessian algorithm can quantize: quant linears that carry a weight quantizer.

        Shared by the plan and ``apply()`` so that what is planned is exactly what can be looked up.
        """
        return {
            name: module
            for name, module in get_named_quant_linears(layer).items()
            if getattr(module, "_weight_quantizer", None) is not None
        }

    def _build_selection_plan(self) -> SelectionPlan:
        """Match ``inside_layer_modules`` against each decoder layer's quantizable linears, once."""
        assert self.inside_layer_modules is not None
        module_names = {
            f"{self.model_decoder_layers}.{i}": list(self.quantizable_modules(layer))
            for i, layer in enumerate(get_model_layers(self.model, self.model_decoder_layers))
        }
        return SelectionPlan.resolve(
            algorithm=self.__class__.__name__,
            kind="inside_layer_modules",
            patterns=dict.fromkeys(module_names, self.inside_layer_modules),
            module_names=module_names,
        )

    def _get_algorithm_instance(self, layer: nn.Module) -> Any:
        """Override this to return specific algorithm instance."""
        raise NotImplementedError

    def _quantize_layer(self, algo_instance: Any, layer: nn.Module, group_size: int) -> None:
        """Override this to call specific quantization method."""
        raise NotImplementedError

    def _selected_modules(self) -> Iterator[tuple[str, nn.Module]]:
        """The linears that ``inside_layer_modules`` selects, with their names in the model."""
        for i, layer in enumerate(get_model_layers(self.model, self.model_decoder_layers)):
            prefix = f"{self.model_decoder_layers}.{i}"
            modules = self.quantizable_modules(layer)
            for names in self.selection_plan.groups[prefix].values():
                for name in names:
                    yield f"{prefix}.{name}", modules[name]

    def _check_layers(self) -> None:
        """Called once ``inside_layer_modules`` is resolved, before the calibration inputs are cached, to reject in
        seconds a configuration that the algorithm cannot honour. By default, the GGUF formats: their encoders choose
        their own block scales, which only GPTQ supports."""
        for name, module in self._selected_modules():
            if (quantizer := gguf_weight_quantizer(module)) is not None:
                raise ValueError(
                    f"{type(self).__name__} does not support the GGUF formats, but layer '{name}' uses "
                    f"{quantizer.dtype.value}. Quantize it with GPTQ, or give it another format through "
                    "`layer_quant_config`."
                )

    def _finish_layer(self, layer: nn.Module) -> None:
        """Called once a decoder layer is quantized, its outputs (the next layer's inputs) are computed and it is back
        on its device. Override this to release what the algorithm kept for the layer."""

    def apply(self) -> None:
        cache_examples_on_gpu = True
        num_batches = len(self.inps)
        layer_inputs = [inp.clone() for inp in self.inps]
        orig_layer_inputs: list[torch.Tensor] | None = None
        if self._use_original_weight:
            orig_layer_inputs = [inp.clone() for inp in self.inps]
        layer_outputs: list[torch.Tensor] = []
        orig_layer_outputs: list[torch.Tensor] = []
        forward_pass_use_cache = reset_model_kv_cache(self.model, use_cache=False)

        for i in tqdm(range(len(self.modules)), desc=f"Applying {self.__class__.__name__}"):
            logger.info(f"Start quantizing layer {i + 1}/{len(self.modules)}")
            if self._use_original_weight:
                self.register_original_weights(self.modules[i])
            layer = self.modules[i]

            force_layer_back_to_cpu = get_device(layer) == CPU
            if force_layer_back_to_cpu:
                move_to_device(layer, self.device_map[f"{self.model_decoder_layers}.{i}"])

            current_layer_device = get_device(layer) if get_device(layer) != META else layer._hf_hook.execution_device

            all_inner_layer_modules = self.quantizable_modules(layer)
            assert self.inside_layer_modules is not None

            for pattern in self.inside_layer_modules:
                matched_names = self.selection_plan.groups[f"{self.model_decoder_layers}.{i}"][pattern]
                grouped_inner_layers = {name: all_inner_layer_modules[name] for name in matched_names}

                algo_instances = {
                    name: self._get_algorithm_instance(grouped_inner_layers[name]) for name in grouped_inner_layers
                }

                # for qronos it's collecting both quantized and non-quantized
                # for gptq it's only collecting quantized
                self._collect_statistics(
                    layer,
                    grouped_inner_layers,
                    algo_instances,
                    layer_inputs,
                    orig_layer_inputs,
                    num_batches,
                    current_layer_device,
                )

                for name in grouped_inner_layers:
                    logger.info(f"Quantizing {name} in layer {i + 1}/{len(self.modules)}...")
                    self._quantize_layer(
                        algo_instances[name],
                        grouped_inner_layers[name],
                        grouped_inner_layers[name]._weight_quantizer.group_size,
                    )
                    algo_instances[name].free()

            # The outputs of the quantized path are the inputs of the next layer: with a full-precision path to compare
            # with (GPTAQ, Qronos), they carry the activation quantization error of this layer, as at inference.
            with dynamic_input_fake_quant(layer) if self._use_original_weight else nullcontext():
                layer_outputs = block_forward(
                    layer,
                    self.module_kwargs,
                    num_batches,
                    current_layer_device,
                    layer_inputs,
                    layer_outputs,
                    cache_examples_on_gpu=cache_examples_on_gpu,
                )

            if self._use_original_weight:
                with RestoreOriginalWeights(layer):
                    orig_layer_outputs = block_forward(
                        layer,
                        self.module_kwargs,
                        num_batches,
                        current_layer_device,
                        orig_layer_inputs,
                        orig_layer_outputs,
                        cache_examples_on_gpu=cache_examples_on_gpu,
                    )

            if get_device(layer) != META:
                # if meta, scale and zero point are in execution_device, and weight is in meta, can't change.
                layer = move_to_device(layer, CPU if force_layer_back_to_cpu else current_layer_device)
            self._finish_layer(layer)

            del layer, algo_instances, layer_inputs
            self.delete_original_weight_buffer(self.modules[i])
            clear_memory()

            layer_inputs = layer_outputs  # noqa: F841
            if self._use_original_weight:
                orig_layer_inputs = orig_layer_outputs
            orig_layer_outputs, layer_outputs = [], []

        reset_model_kv_cache(self.model, use_cache=forward_pass_use_cache)

    def _collect_statistics(
        self,
        layer: nn.Module,
        grouped_inner_layers: dict[str, nn.Module],
        algo_instances: dict[str, Any],
        layer_inputs: list[torch.Tensor],
        orig_layer_inputs: list[torch.Tensor],
        num_batches: int,
        current_layer_device: torch.device,
    ) -> None:
        """Collect Hessian statistics. Override for algorithm-specific collection."""
        raise NotImplementedError

    @final
    @staticmethod
    def register_original_weights(layer: nn.Module) -> None:
        for submodule in layer.modules():
            if hasattr(submodule, "weight") and getattr(submodule, "_weight_quantizer", None) is not None:
                submodule.register_buffer("weight_orig", submodule.weight.detach().clone())

    @final
    @staticmethod
    def delete_original_weight_buffer(layer: nn.Module) -> None:
        for submodule in layer.modules():
            if hasattr(submodule, "weight_orig"):
                delattr(submodule, "weight_orig")


class RestoreOriginalWeights:
    """Context manager to temporarily restore original weights."""

    def __init__(self, module: nn.Module) -> None:
        self.module = module
        self.quantized_weight_states: list[dict[str, Any]] = []

    def __enter__(self) -> RestoreOriginalWeights:
        for submodule in self.module.modules():
            if hasattr(submodule, "weight") and hasattr(submodule, "weight_orig"):
                self.quantized_weight_states.append({"module": submodule, "current_weight": submodule.weight.data})
                submodule.weight.data = submodule.weight_orig.data
        return self

    def _swap_to_unquantized_weights(self, module: nn.Module) -> None:
        quantized_weight_state = {"module": module, "current_weight": module.weight.data}
        self.quantized_weight_states.append(quantized_weight_state)
        module.weight.data = module.weight_orig.data

    def __exit__(
        self, exc_type: type[BaseException] | None, exc_value: BaseException | None, exc_traceback: TracebackType | None
    ) -> None:
        for state in self.quantized_weight_states:
            state["module"].weight.data = state["current_weight"]
        self.quantized_weight_states.clear()
