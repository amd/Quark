#
# Copyright (C) 2025 - 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
#
"""Quark Quantization Algorithm Config API for ONNX"""

from abc import ABC, abstractmethod
from collections.abc import Callable
from dataclasses import MISSING, dataclass, field, fields
from pathlib import Path
from typing import Any, Self

from quark.common.config import BaseAlgoConfig
from quark.common.utils.log import ScreenLogger

from .spec import QLayerConfig
from .utils import config_to_dict

logger = ScreenLogger(__name__)


@dataclass
class BuiltinAlgoConfig(BaseAlgoConfig):
    """The base of the configs of the ONNX built-in algorithms — CLE, SmoothQuant, AdaRound and the rest.

    A built-in is a registered ``QuarkAlgorithm`` like any other. Its config is a dataclass that
    holds that algorithm's arguments and nothing else, and the algorithm is handed it whole: request
    an algorithm by putting its config in ``QConfig.algo_config``.
    """

    def to_dict(self) -> dict[str, Any]:
        """Serialize the config as its ``name`` and the arguments that differ from their defaults.

        An argument that has no default is left out, as it always was, and has to be given again to
        build the config back.
        """
        d: dict[str, Any] = {"name": self.name}
        for f in fields(self):
            if not f.init:
                continue
            if f.default is not MISSING:
                default = f.default
            elif f.default_factory is not MISSING:
                default = f.default_factory()
            else:
                continue
            value = getattr(self, f.name)
            if value != default:
                d[f.name] = value
        return d

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> Self:
        """Build the config from what :py:meth:`to_dict` wrote.

        :raises ValueError: If ``data`` carries the ``name`` of another algorithm.
        """
        kwargs = dict(data)
        name = kwargs.pop("name", cls.name)
        if str(name).strip().lower() != cls.name:
            raise ValueError(
                f"A {cls.__name__} configures {cls.name!r}; it cannot be built from a dict named {name!r}."
            )
        return cls(**kwargs)

    def get_options(self) -> dict[str, Any]:
        """Deprecated. The ``extra_options`` keys this algorithm was configured with before it took a config."""
        from .legacy_arguments import legacy_options

        return legacy_options(self)


class LegacyAlgoConfig(ABC):
    """Deprecated. The base of an algorithm config that reaches the pipeline as ``extra_options`` keys.

    The built-in algorithm configs used to derive from this class. They are dataclasses on
    :py:class:`BuiltinAlgoConfig` now, and their algorithms take them whole. The class is kept for
    configs written against the old contract: ``ModelQuantizer`` still merges what ``_get_config``
    returns into ``extra_options``. A new algorithm should register a ``QuarkAlgorithm`` and give it
    a ``quark.common.config.BaseAlgoConfig`` instead.
    """

    #: Set by every subclass's ``__init__``; the key the config is serialized under.
    name: str

    @abstractmethod
    def _get_config(self, extra_options: dict[str, Any]) -> dict[str, Any]:
        raise NotImplementedError()

    def to_dict(self) -> dict[str, Any]:
        return config_to_dict(self)

    def get_options(self) -> dict[str, Any]:
        """Get the extra_options-like dict based on the attributes of the algorithm."""
        return self._get_config({})


#: Deprecated alias. ``AlgoConfig`` is exported from ``quark.onnx`` and collides by name with the
#: unrelated ``quark.torch.quantization.config.config.AlgoConfig``, which is why the class was
#: renamed. Kept so existing imports and type annotations keep working.
AlgoConfig = LegacyAlgoConfig


@dataclass
class SmoothQuantConfig(BuiltinAlgoConfig):
    """Configuration for the Smooth Quant algorithm, which is originally proposed in the following paper:
    "Guangxuan Xiao et al., SmoothQuant: Accurate and Efficient Post-Training Quantization for Large Language Models,
    arXiv:2211.10438, 2022."

    SmoothQuant is a PTQ algorithm designed to reduce the accuracy drop when quantizing
    large language models (LLMs), especially for transformer architectures. It tackles
    one of the key issues in activation quantization: the mismatch in dynamic ranges
    between weights and activations across different layers.

    The core idea is to smooth out the activation and weight ranges by inserting a
    scaling factor that shifts some of the variation in activations into the weights.

    SmoothQuant requires only a small set of calibration data and no model retraining.
    By aligning the quantization ranges, it minimizes information loss in layers like
    attention or MLP, leading to much better accuracy retention. It has proven particularly
    effective for large models such as OPT, BLOOM, and GPT-like architectures under INT8 quantization.

    :param float alpha: A parameter in SmoothQuant that controls the trade-off between shifting activation range into weights and preserving the original distribution,
                        enabling optimal balancing for quantization accuracy. Defaults to 0.5.
    """

    name: str = field(default="smooth_quant", init=False)
    alpha: float = 0.5


@dataclass
class CLEConfig(BuiltinAlgoConfig):
    """Configuration for the CLE algorithm, which is originally proposed in the following paper:
    "Markus Nagel et al., Data-Free Quantization Through Weight Equalization and Bias Correction,
    arXiv:1906.04721, 2019."

    CLE (Cross-Layer Equalization) is a pre-processing technique used in PTQ that improves
    the quantization robustness of deep neural networks by reducing the range imbalance across layers.
    It operates by scaling the weights of adjacent layers in such a way that their output distributions
    become more uniform, minimizing the dynamic range mismatch that often causes quantization errors.

    The core idea behind CLE is that certain operations (like ReLU activations) are scale-invariant,
    meaning you can scale the output of one layer and inversely scale the next without affecting
    the final output. CLE leverages this property to propagate scale adjustments across consecutive layers,
    typically convolutional or linear layers followed by batch norm or ReLU.

    CLE does not require retraining, and it’s particularly effective when applied to networks that have large
    layer-wise scale imbalances. By smoothing out these differences before quantization, CLE helps
    preserve accuracy and stabilizes quantized inference in a lightweight, calibration-only pipeline.

    :param str cle_balance_method: The balance method of CLE. Defaults to "max".
    :param int cle_steps: The steps for CrossLayerEqualization execution. When set to -1, an adaptive CrossLayerEqualization will be conducted. Defaults to 1.
    :param float cle_weight_threshold: The threshold of the scale of the weights when calculating them. Defulats to 0.5.
    :param bool cle_scale_append_bias: Whether the bias be included when calculating the scale of the weights. Defaults to True.
    :param bool cle_scale_use_threshold: Whether use the threshold when calculating the scale of the wegiths. Defaults to True.
    :param float cle_total_layer_diff_threshold: The threshold represents the sum of mean transformations of CrossLayerEqualization transformations across all layers. Defaults to 1.9e-7.
    :param bool replace_clip6_relu: Whether to replace every Clip(0, 6) with a Relu before equalizing. Defaults to False.
    """

    name: str = field(default="cle", init=False)
    cle_balance_method: str = "max"
    cle_steps: int = 1
    cle_weight_threshold: float = 0.5
    cle_scale_append_bias: bool = True
    cle_scale_use_threshold: bool = True
    cle_total_layer_diff_threshold: float = 1.9e-7
    replace_clip6_relu: bool = False


@dataclass
class BiasCorrectionConfig(BuiltinAlgoConfig):
    """Configuration for the Bias Correction algorithm, which is originally proposed in the following paper:
    "Markus Nagel et al., Data-Free Quantization Through Weight Equalization and Bias Correction,
    arXiv:1906.04721, 2019."

    Bias Correction is a PTQ technique designed to reduce the quantization-induced shift in
    a neural network's output by adjusting the bias terms in layers like convolution or linear.
    It computes the difference (bias error) between the original float model and the quantized model outputs
    using a small calibration dataset. It then adjusts the biases of the affected layers so that
    the quantized model better matches the float model’s behavior, particularly at the layer output level.

    This method is simple, data-efficient (requiring no retraining), and effective at improving
    accuracy—especially for models that are sensitive to quantization noise, such as those with
    small activations or low-bit quantization like INT8.

    """

    name: str = field(default="bias_correction", init=False)


@dataclass
class GPTQConfig(BuiltinAlgoConfig):
    """Configuration for the GPTQ algorithm, which is originally proposed in the following paper:
    "Elias Frantar et al., GPTQ: Accurate Post-Training Quantization for Generative Pre-trained Transformers,
    arXiv:2210.17323, 2022."

    GPTQ is an efficient PTQ algorithm for compressing LLMs. It quantizes weights layer-by-layer and
    column-by-column within each layer. Crucially, when quantizing one column, it calculates the error and
    updates subsequent unquantized columns using an approximate Hessian matrix to minimize output distortion.
    This error correction step preserves accuracy far better than simple rounding.

    The result is near-original model accuracy at ultra-low precision (e.g., 4-bit) with fast,
    single-GPU quantization. This makes GPTQ a key technique for efficient LLM deployment.

    :param int bits: The quantization bits used in GPTQ. Defaults to 8.
    :param int block_size: The block size in GPTQ determines how many columns of weights will be quantized for one update. Defaults to 128.
    :param int group_size: The group size in GPTQ determines how many columns of weights share one set of scale and zero-point. Defaults is -1.
    :param float perc_damp: Percent of the average Hessian diagonal to use for dampening. Defaults to 0.01.
    :param bool act_order: Whether to re-order Hessian matrix according the values of diag. Defulats to False.
    :param bool per_channel: Whether to perform per-channel quantization in GPTQ. Defaults to False.
    :param bool mse: Whether to use MSE method to do data calibration in GPTQ. Defaults to False.
    :param bool weight_symmetric: Whether to only quantize weights of the model. Defaults to True.
    """

    name: str = field(default="gptq", init=False)
    bits: int = 8
    block_size: int = 128
    group_size: int = -1
    perc_damp: float = 0.01
    act_order: bool = False
    per_channel: bool = False
    mse: bool = False
    weight_symmetric: bool = True


@dataclass
class FastFinetuneConfig(BuiltinAlgoConfig):
    """The arguments :py:class:`AdaRoundConfig` and :py:class:`AdaQuantConfig` share, which are all of them.

    Not the config of an algorithm: request fast finetuning with one of the two.
    """

    optim_device: str = "cpu"
    infer_device: str = "cpu"
    fixed_seed: int = 1705472343
    data_size: int = 1000000000
    batch_size: int = 1
    num_batches: int = 1
    num_iterations: int = 1000
    learning_rate: float = 1e-1
    early_stop: bool = False
    output_index: int | None = None
    lr_adjust: tuple[float, float] | None = None
    target_op_type: list[str] = field(
        default_factory=lambda: [
            "Conv",
            "ConvTranspose",
            "Gemm",
            "MatMul",
            "InstanceNormalization",
            "LayerNormalization",
        ]
    )
    selective_update: bool = False
    update_bias: bool = False
    output_qdq: bool = False
    drop_ratio: float = 1.0
    mem_opt_level: int = 1
    cache_dir: str | None = None
    log_period: float = 100
    ref_model_path: str | None = None
    dynamic_batch: bool = False
    parallel: bool = False
    reg_param: float = 0.01
    beta_range: tuple[float, float] = (20, 2)
    warm_start: float = 0.2
    select_max_mem_layer: bool = False
    num_workers: int = 1
    pin_memory: bool = False
    use_gds: bool = False


@dataclass
class AdaRoundConfig(FastFinetuneConfig):
    """Configuration for the AdaRound algorithm, which is originally proposed in the following paper:
    "Markus Nagel et al., Up or Down? Adaptive Rounding for Post-Training Quantization,
    arXiv:2004.10568, 2020."

    AdaRound (Adaptive Rounding) is a post-training quantization method that
    aims to mitigate the accuracy degradation caused by rounding during quantization.
    Traditional quantization methods often use a simple rounding scheme (e.g.,
    round-to-nearest) to convert floating-point values to their quantized integer
    representation. This can lead to a significant loss of information, especially
    in deep neural networks.

    AdaRound addresses this by treating the rounding decision as a learnable
    parameter. Instead of deterministically rounding up or down, it introduces a
    soft rounding function and optimizes the rounding direction for each weight.
    The optimization is performed using a limited amount of unlabeled data
    (calibration data) to minimize the difference between the floating-point model's
    output and the quantized model's output. The objective function typically
    includes a reconstruction loss term to minimize the L2 distance between the
    original and quantized weight tensors, and a regularization term that
    encourages the soft rounding parameters to converge to either 0 or 1,
    corresponding to rounding down or up, respectively.

    The key idea behind AdaRound is to find the optimal rounding decisions for each
    weight, such that the overall model's performance is preserved after quantization.

    :param str optim_device: The device for optimization. Defaults to "cpu".
    :param str infer_device: The device for inference. Defaults to "cpu".
    :param int fixed_seed: A fixed seed for reproducibility. Defaults to 1705472343.
    :param int data_size: The total size of the dataset. Defaults to 1000000000.
    :param int batch_size: The batch size for optimization. Defaults to 1.
    :param int num_batches: The number of batches for optimization. Defaults to 1.
    :param int num_iterations: The number of optimization iterations. Defaults to 1000.
    :param float learning_rate: The learning rate for optimization. Defaults to 1e-1.
    :param bool early_stop: Whether to use early stopping. Defaults to False.
    :param Optional[int] output_index: The index of the model's output that selective update compares.
                                       Defaults to None, which compares every output.
    :param Optional[Tuple[float, float]] lr_adjust: Learning rate adjustment parameters. Defaults to None.
    :param List[str] target_op_type: List of operator types to be quantized. Defaults to ["Conv", "ConvTranspose", "Gemm", "MatMul", "InstanceNormalization", "LayerNormalization"].
    :param bool selective_update: Whether to selectively update weights. Defaults to False.
    :param bool update_bias: Whether to update the bias terms. Defaults to False.
    :param bool output_qdq: Whether to output QDQ format. Defaults to False.
    :param float drop_ratio: The ratio of weights to drop. Defaults to 1.0.
    :param int mem_opt_level: Memory optimization level. Defaults to 1.
    :param Optional[str] cache_dir: Directory for caching. Not used at present. Defaults to None.
    :param float log_period: Logging period, in iterations. Defaults to 100.
    :param Optional[str] ref_model_path: Path to the reference model. Defaults to None.
    :param bool dynamic_batch: Whether to use dynamic batching. Defaults to False.
    :param bool parallel: Whether to use parallel processing. Defaults to False.
    :param float reg_param: The regularization parameter for the rounding loss.
                            This controls the trade-off between minimizing the reconstruction error and forcing the rounding parameters to be binary.
                            Defaults to 0.01.
    :param Tuple[float, float] beta_range: The range of the temperature parameter 'beta'.
                                           the 'beta' controls the sharpness of the soft rounding function.
                                           It is annealed from the first value to the second value over the course of optimization.
                                           A high 'beta' at the beginning allows for more exploration,
                                           while a low 'beta' at the end encourages convergence to a binary solution. Defaults to (20, 2).
    :param float warm_start: The fraction of total iterations for the "warm start" phase.
                             During this phase, only the reconstruction loss is used, and the regularization term is gradually introduced.
                             This helps to find a good initial state before forcing the rounding decisions to be binary. Defaults to 0.2.
    :param bool select_max_mem_layer: Whether to select the layer with largest estimated memory usage to run.
    :param int num_workers: Number of subprocesses used for data loading.
                            - 0 means the data will be loaded in the main process.
                            - >0 enables multi-process data loading, which can significantly speed up data pipeline when dataset and transforms are heavy.
                            Note: Using multiple workers increases CPU usage and may require careful handling of worker-safe code.
    :param bool pin_memory: If True, the DataLoader will copy tensors into CUDA pinned memory before returning them.
    :param bool use_gds: If True, with optim_device equals to 'cuda' and mem_opt_level equals to 2  on special GPU, the GDS (GPU Direct Storage) pipeline will be built to speedup the fine tuning process.
    """

    name: str = field(default="adaround", init=False)


@dataclass
class AdaQuantConfig(FastFinetuneConfig):
    """Configuration for the AdaQuant algorithm, which is originally proposed in the following paper:
    "Itay Hubara et al., Improving Post Training Neural Quantization: Layer-wise Calibration and Integer Programming,
    arXiv:2006.10518, 2020."

    AdaQuant (Adaptive Quantization) is a PTQ algorithm that adaptively adjusts
    quantization parameters based on calibration data. Rather than relying on
    fixed statistics, it performs lightweight optimization to minimize the
    difference between the original and quantized model activations, leading to
    better accuracy retention.

    The core idea is to minimize loss metrics such as L2 distance between
    original and quantized activation distributions. Like Adaround, AdaQuant
    doesn't require labeled data or full retraining, making it suitable for
    deployment-time optimization. Its adaptive nature makes it more robust than
    static quantization, especially when quantizing large or sensitive models.

    :param str optim_device: The device for optimization. Defaults to "cpu".
    :param str infer_device: The device for inference. Defaults to "cpu".
    :param int fixed_seed: A fixed seed for reproducibility. Defaults to 1705472343.
    :param int data_size: The total size of the dataset. Defaults to 1000000000.
    :param int batch_size: The batch size for optimization. Defaults to 1.
    :param int num_batches: The number of batches for optimization. Defaults to 1.
    :param int num_iterations: The number of optimization iterations. Defaults to 3000.
    :param float learning_rate: The learning rate for optimization. Defaults to 1e-5.
    :param bool early_stop: Whether to use early stopping. Defaults to False.
    :param Optional[int] output_index: The index of the model's output that selective update compares.
                                       Defaults to None, which compares every output.
    :param Optional[Tuple[float, float]] lr_adjust: Learning rate adjustment parameters. Defaults to None.
    :param List[str] target_op_type: List of operator types to be quantized. Defaults to ["Conv", "ConvTranspose", "Gemm", "MatMul", "InstanceNormalization", "LayerNormalization"].
    :param bool selective_update: Whether to selectively update weights. Defaults to False.
    :param bool update_bias: Whether to update the bias terms. Defaults to False.
    :param bool output_qdq: Whether to output QDQ format. Defaults to False.
    :param float drop_ratio: The ratio of weights to drop. Defaults to 1.0.
    :param int mem_opt_level: Memory optimization level. Defaults to 1.
    :param Optional[str] cache_dir: Directory for caching. Not used at present. Defaults to None.
    :param float log_period: Logging period, in iterations. Defaults to 100.
    :param Optional[str] ref_model_path: Path to the reference model. Defaults to None.
    :param bool dynamic_batch: Whether to use dynamic batching. Defaults to False.
    :param bool parallel: Whether to use parallel processing. Defaults to False.
    :param float reg_param: The regularization parameter for the rounding loss.
                            This controls the trade-off between minimizing the reconstruction error and forcing the rounding parameters to be binary.
                            Defaults to 0.01.
    :param Tuple[float, float] beta_range: The range of the temperature parameter 'beta'.
                                           the 'beta' controls the sharpness of the soft rounding function.
                                           It is annealed from the first value to the second value over the course of optimization.
                                           A high 'beta' at the beginning allows for more exploration,
                                           while a low 'beta' at the end encourages convergence to a binary solution. Defaults to (20, 2).
    :param float warm_start: The fraction of total iterations for the "warm start" phase.
                             During this phase, only the reconstruction loss is used, and the regularization term is gradually introduced.
                             This helps to find a good initial state before forcing the rounding decisions to be binary. Defaults to 0.2.
    :param bool select_max_mem_layer: Whether to select the layer with largest estimated memory usage to run.
    :param int num_workers: Number of subprocesses used for data loading.
                            - 0 means the data will be loaded in the main process.
                            - >0 enables multi-process data loading, which can significantly speed up data pipeline when dataset and transforms are heavy.
                            Note: Using multiple workers increases CPU usage and may require careful handling of worker-safe code.
    :param bool pin_memory: If True, the DataLoader will copy tensors into CUDA pinned memory before returning them.
    :param bool use_gds: If True, with optim_device equals to 'cuda' and mem_opt_level equals to 2  on special GPU, the GDS (GPU Direct Storage) pipeline will be built to speedup the fine tuning process.
    """

    name: str = field(default="adaquant", init=False)
    num_iterations: int = 3000
    learning_rate: float = 1e-5


@dataclass
class QuarotConfig(BuiltinAlgoConfig):
    """Configuration for the Quarot algorithm, which is originally proposed in the following paper:
    "Saleh Ashkboos et al., QuaRot: Outlier-Free 4-Bit Inference in Rotated LLMs,
    arXiv:2404.00456, 2024."

    Quarot is a PTQ algorithm that enhances model robustness and accuracy by applying
    a rotation to the weight matrices before quantization. Instead of quantizing
    weights directly in their original basis, Quarot learns an optimal rotation
    that aligns the weights with a more quantization-friendly direction. This process
    reduces the quantization error without requiring full retraining.

    The algorithm works by factorizing a rotation matrix (e.g., using SVD or low-rank
    approximations) and optimizing it on unlabeled calibration data. The rotated
    weights are quantized, and the inverse rotation is fused back cleverly so that
    the final computation remains efficient and accurate.

    By leveraging the structure of the weight distribution and introducing minimal
    additional overhead, Quarot significantly improves quantization performance—especially
    in low-bit regimes. It’s particularly effective for transformer-based
    models or MLPs, where preserving fine-grained relationships between weights is
    crucial for maintaining performance.

    :param int r_matrix_dim: The dimension of constructing rotation matrix. Defaults to 4096.
    :param bool use_random_had: If True, the rotation matrix will be generated by the random Hadamard scheme. Defaults to False.
    :param Optional[str] r_config_path: The path of rotation config file. This is necessary when using QuaRot. Defaults to None.
    """

    name: str = field(default="quarot", init=False)
    r_matrix_dim: int = 4096
    use_random_had: bool = False
    r_config_path: str | None = None


@dataclass
class AutoMixprecisionConfig(BuiltinAlgoConfig):
    """Configuration for automatic mixed precision on quantized ONNX models.

    :param target_layer_config: Required. One of three forms:

        - **Single** ``QLayerConfig`` — applied to every candidate.
        - **Dict** ``{QLayerConfig: list[str]}`` — maps each config to the
          candidate names (node names) that should use it.  One entry may map
          to ``[]`` to act as the global fallback for unlisted candidates.
        - **List** ``[QLayerConfig, ...]`` — multi-config mode.  Sensitivity
          analysis scores every config per candidate and the one yielding the
          smallest score is selected for mixing.
    :param tuple[str, ...] | list[str] target_op_type: ONNX op_types that are candidates.
    :param list[str] include_layers: Layer names to include for mixing precision.
    :param list[str] exclude_layers: Layer names to exclude from mixing precision.
    :param str | Path | None subgraph_json: Path to subgraph partition JSON.
        When provided, subgraph-wise analysis is used; otherwise layer-wise.
    :param int data_size: Number of calibration samples (0 = all).
    :param int metric_output_index: Model output index used for metric computation.
    :param Callable | None metric_distance_fn: (float_out, quant_out) -> float; lower=better.
        Takes priority over *metric_default* when provided.
    :param Callable | None metric_evaluate_fn: (model_out) -> float; higher=better.
        Takes priority over *metric_default* when provided.
    :param str metric_default: Name of the built-in distance metric to use when neither
        *metric_distance_fn* nor *metric_evaluate_fn* is given.  Supported values:
        ``"l2"`` (default) — mean L2 norm of element-wise differences;
        ``"kl"`` — mean KL divergence KL(P_float ‖ P_quant);
        ``"cosine"`` — mean cosine distance (1 − cosine_similarity);
        ``"sqnr"`` — mean negative SQNR in dB (set a negative ``metric_threshold``,
        e.g. ``-30`` to stop when SQNR drops below 30 dB);
        ``"psnr"`` — mean negative PSNR in dB (set a negative ``metric_threshold``,
        e.g. ``-20`` to stop when PSNR drops below 20 dB).
    :param float | None metric_threshold: The accuracy threshold for the promotion loop.
        When set to ``None``, only sensitivity analysis is performed and the
        mixing (promotion) step is skipped entirely — useful for inspecting
        per-layer sensitivity scores without modifying the model.
        When set to ``0`` (default), the threshold is disabled and all candidates are
        promoted regardless of their score.
    :param str metric_optimize_object: Optimization objective. ``"speed"``
        (default) targets a high-precision baseline (e.g. Int16) and mixes in
        lower-precision layers (e.g. Int8) to maximize performance while keeping
        the metric below ``metric_threshold``. ``"quality"`` targets a
        low-precision baseline (e.g. Int8) and mixes in higher-precision layers
        (e.g. Int16) to maximize accuracy; the loop stops as soon as the metric
        drops to or below ``metric_threshold``.
    :param str | Path | None sensitivity_cache_file: Path for caching sensitivity
        analysis results. If the file exists, results are loaded from it and
        analysis is skipped. If it does not exist, analysis runs and results
        are saved to it. When ``None`` (default), no caching is performed.
    :param bool dual_quant_nodes: Insert paired Q/DQ paths at precision boundaries.
    :param bool no_input_qdq_shared: Skip nodes whose activation Q/DQ is shared.
    :param str shared_param_mode: How to handle scale/zp initializers that are shared
        between the promoted Q/DQ pair and other nodes (e.g. Q/DQ nodes at input and
        output of Transpose). ``"propagate"`` (default) keeps the shared initializer and
        updates the op_type/domain of every node that references it so that all users
        remain consistent with the new dtype. ``"unshare"`` gives the promoted pair
        its own copy of the initializer and leaves the original shared one untouched.
    :param int worker_num: Number of parallel workers for sensitivity analysis.
        Each worker scores one candidate spec independently. Default is ``1`` (serial).
    """

    name: str = field(default="auto_mixprecision", init=False)
    target_layer_config: QLayerConfig | dict[QLayerConfig, list[str]] | list[QLayerConfig]
    target_op_type: tuple[str, ...] | list[str] = ("Conv", "ConvTranspose", "Gemm", "MatMul")
    subgraph_json: str | Path | None = None
    include_layers: list[str] | None = None
    exclude_layers: list[str] | None = None
    data_size: int = 0
    metric_output_index: int = 0
    metric_distance_fn: Callable[..., float] | None = None
    metric_evaluate_fn: Callable[..., float] | None = None
    metric_default: str = "l2"
    metric_threshold: float | None = 0
    metric_optimize_object: str = "speed"
    sensitivity_cache_file: str | Path | None = None
    worker_num: int = 1
    dual_quant_nodes: bool = False
    no_input_qdq_shared: bool = False
    shared_param_mode: str = "propagate"

    def __post_init__(self) -> None:
        # The target may be written as the dicts a QLayerConfig serializes to, for example:
        # {"input_tensors": {"data_type": "Int8", "scale_type": "ScaleType.Float32"},
        #  "output_tensors": {"data_type": "Int16", "scale_type": "ScaleType.Float32"}}
        target = self.target_layer_config
        if isinstance(target, dict) and target and isinstance(next(iter(target.values())), dict):
            self.target_layer_config = QLayerConfig.from_dict(target)
        elif isinstance(target, list) and target and isinstance(target[0], dict):
            self.target_layer_config = [QLayerConfig.from_dict(e) for e in target]
        self.target_op_type = tuple(self.target_op_type)
        self.include_layers = self.include_layers or []
        self.exclude_layers = self.exclude_layers or []
        if self.metric_optimize_object not in ("speed", "quality"):
            raise ValueError(
                f"metric_optimize_object must be 'speed' or 'quality', got '{self.metric_optimize_object}'"
            )
        if self.shared_param_mode not in ("propagate", "unshare"):
            raise ValueError(f"shared_param_mode must be 'propagate' or 'unshare', got '{self.shared_param_mode}'")


def _resolove_algo_conflict(algorithms: list[Any]) -> list[Any]:
    """Keep the first of AdaRound and AdaQuant, which cannot both run, and every other config in its place."""
    kept: list[Any] = []
    has_fast_finetune = False
    for algo in algorithms:
        if isinstance(algo, FastFinetuneConfig):
            if has_fast_finetune:
                logger.warning(f"Only one of the AdaRound and AdaQuant can be selected. {algo.name} has been removed.")
                continue
            has_fast_finetune = True
        kept.append(algo)
    return kept


ALGO_NAME_TO_CLASS: dict[str, type[BuiltinAlgoConfig]] = {
    "smooth_quant": SmoothQuantConfig,
    "cle": CLEConfig,
    "bias_correction": BiasCorrectionConfig,
    "gptq": GPTQConfig,
    "auto_mixprecision": AutoMixprecisionConfig,
    "adaround": AdaRoundConfig,
    "adaquant": AdaQuantConfig,
    "quarot": QuarotConfig,
}


def from_dict(d: dict[str, Any]) -> BuiltinAlgoConfig:
    """
    Convert a dictionary into an algorithm configuration object.

    The dictionary must contain a valid algorithm name that maps
    to a supported algorithm configuration class.

    :param dict[str, Any] d: Dictionary representation of an algorithm config.
    :return: Constructed algorithm config instance.
    :raises ValueError: If the algorithm name is missing or unknown.
    """
    if "name" not in d:
        raise ValueError("Algo config dict must contain field 'name'.")

    name = d["name"]

    if name not in ALGO_NAME_TO_CLASS:
        raise ValueError(f"Unknown algo name: {name}")

    return ALGO_NAME_TO_CLASS[name].from_dict(d)
