"""
Simple test for model loading using get_model() function.
"""

from types import SimpleNamespace
from unittest.mock import MagicMock, call

import pytest
import torch
from transformers import AutoConfig, PreTrainedConfig

from quark.common.utils.import_utils import is_transformers_version_higher_or_equal
from quark.common.utils.testing_utils import PatchEverywhere
from quark.torch.utils.llm import get_model
from quark.torch.utils.llm import model_preparation as model_preparation_module


def test_deepseek_v4_loading_uses_native_config_after_vllm_registration(monkeypatch, tmp_path):
    native = pytest.importorskip("transformers.models.deepseek_v4.configuration_deepseek_v4")
    native.DeepseekV4Config(architectures=["DeepseekV4ForCausalLM"]).save_pretrained(tmp_path)
    shadow_config = native.PreTrainedConfig(model_type="deepseek_v4")
    monkeypatch.setattr(
        model_preparation_module,
        "AutoConfig",
        SimpleNamespace(from_pretrained=lambda *args, **kwargs: shadow_config),
    )

    def load_model(path, **kwargs):
        config = kwargs.get("config", shadow_config)
        assert isinstance(config, native.DeepseekV4Config)
        assert config.pad_token_id is None
        assert len(config.layer_types) == config.num_hidden_layers
        model = torch.nn.Linear(1, 1, device="meta")
        model.config = config
        return model

    loader = MagicMock(side_effect=load_model)
    monkeypatch.setattr(model_preparation_module, "AutoModelForCausalLM", SimpleNamespace(from_pretrained=loader))
    model, _ = get_model(str(tmp_path), device="meta")
    assert isinstance(model.config, native.DeepseekV4Config)
    loader.assert_called_once()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA not available")
@pytest.mark.skipif(
    not is_transformers_version_higher_or_equal("5.2.0"),
    reason="Qwen3.5 model_type=qwen3_5 requires transformers >= 5.2.0",
)
def test_get_model_qwen35_0_8b():
    """Test loading Qwen/Qwen3.5-0.8B model using get_model()."""
    model_id = "Qwen/Qwen3.5-0.8B"

    config = AutoConfig.from_pretrained(model_id)

    # Load model with default parameters
    model, model_dtype = get_model(
        ckpt_path=model_id,
        data_type="auto",
        device="cuda",
        multi_gpu=False,
        multi_device=False,
        attn_implementation="eager",
        trust_remote_code=True,
    )

    # Verify model is loaded correctly
    assert model is not None, "Model should not be None"
    assert isinstance(model, torch.nn.Module), "Model should be a torch.nn.Module"

    # Verify model is in eval mode
    assert not model.training, "Model should be in eval mode"

    # Verify model dtype
    assert model_dtype in [torch.float16, torch.bfloat16, torch.float32], f"Unexpected dtype: {model_dtype}"

    # Verify model config
    assert hasattr(model, "config"), "Model should have a config attribute"
    assert model.config._name_or_path == model_id, "Model config should have correct _name_or_path"

    # Verify model has parameters
    num_params = sum(p.numel() for p in model.parameters())
    assert num_params > 0, "Model should have parameters"

    assert model.config.model_type == config.model_type


@pytest.mark.parametrize(
    ("ckpt_path", "model_type", "loader_extra_kwargs"),
    [
        ("Qwen/Qwen2.5-VL-3B-Instruct", "qwen2_5_vl", {}),
        pytest.param("MiniMaxAI/MiniMax-M3-VL", "minimax_m3_vl", {}, id="minimax_m3_vl"),
        pytest.param("meta-models/Muse-Glimmer-30B", "muse_glimmer", {}, id="muse_glimmer"),
        pytest.param(
            "zai-org/GLM-5.3-Flash",
            "glm5_next",
            {"experts_implementation": "eager"},
            id="glm5_next",
        ),
    ],
)
def test_get_model_vlm_uses_image_text_loader(monkeypatch, ckpt_path, model_type, loader_extra_kwargs):
    """Image-text model wrappers load through AutoModelForImageTextToText with model-specific kwargs."""
    config = SimpleNamespace(model_type=model_type)
    if model_type == "qwen2_5_vl":
        config.architectures = ["Qwen2_5_VLForConditionalGeneration"]
    calls = {}

    class DummyAutoConfig:
        """Dummy AutoConfig class for testing purposes."""

        @staticmethod
        def from_pretrained(path, **kwargs):
            """Mock from_pretrained method that records calls.
            Args:
                path: Path to the model checkpoint.
                **kwargs: Additional keyword arguments.
            Returns:
                SimpleNamespace: A config object with model_type attribute.
            """
            calls["config"] = {"path": path, **kwargs}
            return config

    class DummyModel(torch.nn.Module):
        """Dummy model for testing purposes.
        This is a minimal torch.nn.Module implementation used for testing
        model loading functionality without requiring actual model weights.
        """

        def __init__(self):
            """Initialize the DummyModel.
            Creates a minimal model with a simple config, a single weight parameter,
            and initializes registered_auto_class to None.
            """
            super().__init__()
            self.config = SimpleNamespace(_name_or_path="")
            self.weight = torch.nn.Parameter(torch.ones(1, dtype=torch.float32))
            self.registered_auto_class = None

        def register_for_auto_class(self, auto_class):
            """Register the model for auto class.
            Args:
                auto_class: The auto class to register the model with.
            """
            self.registered_auto_class = auto_class

    class DummyImageTextLoader:
        """Dummy class to mock AutoModelForImageTextToText loader for testing."""

        @staticmethod
        def from_pretrained(path, **kwargs):
            """
            Mock the from_pretrained method to capture call arguments.
            Args:
                path: The model checkpoint path.
                **kwargs: Additional keyword arguments passed to the loader.
            Returns:
                DummyModel: A dummy model instance for testing.
            """
            calls["image_text_loader"] = {"path": path, **kwargs}
            return DummyModel()

    monkeypatch.setattr(model_preparation_module, "AutoConfig", DummyAutoConfig)
    monkeypatch.setattr(model_preparation_module, "AutoModelForImageTextToText", DummyImageTextLoader)
    monkeypatch.setattr("quark.torch.utils.llm.device_mapping.AutoModelForImageTextToText", DummyImageTextLoader)
    monkeypatch.setattr(
        model_preparation_module.AutoModelForCausalLM,
        "from_pretrained",
        MagicMock(side_effect=AssertionError("Wrong causal model factory")),
    )
    monkeypatch.setattr(model_preparation_module, "_is_compressed_tensors_model", lambda _: False)
    monkeypatch.setattr(model_preparation_module, "_set_hf_loader_workers", lambda _: "saved-workers")
    monkeypatch.setattr(
        model_preparation_module,
        "_restore_hf_loader_workers",
        lambda saved: calls.setdefault("restored", saved),
    )

    model, model_dtype = get_model(
        ckpt_path=ckpt_path,
        data_type="float32",
        device="cpu",
        multi_gpu=False,
        multi_device=False,
        attn_implementation="eager",
        trust_remote_code=True,
    )

    assert calls["config"] == {
        "path": ckpt_path,
        "trust_remote_code": True,
        "attn_implementation": "eager",
    }
    assert calls["image_text_loader"] == {
        "path": ckpt_path,
        "device_map": "cpu",
        "torch_dtype": torch.float32,
        "max_memory": None,
        "trust_remote_code": True,
        "attn_implementation": "eager",
        **loader_extra_kwargs,
    }
    assert calls["restored"] == "saved-workers"
    assert model.config._name_or_path == ckpt_path
    assert model.registered_auto_class is None
    assert not model.training
    assert model_dtype is torch.float32


def test_get_model_unknown_architecture_retries_without_attention(monkeypatch):
    """An unknown architecture keeps the causal loader and retries without unsupported attention kwargs."""
    ckpt_path = "unknown-day0-model"
    config = PreTrainedConfig(model_type="unknown_day0")
    model = torch.nn.Linear(1, 1, dtype=torch.float32)
    model.config = config
    monkeypatch.setattr(model_preparation_module.AutoConfig, "from_pretrained", MagicMock(return_value=config))
    loader = MagicMock(side_effect=[ValueError("Unsupported attn_implementation"), model])
    monkeypatch.setattr(model_preparation_module.AutoModelForCausalLM, "from_pretrained", loader)

    loaded, dtype = get_model(ckpt_path, data_type="float32", device="cpu")

    kwargs = {
        "device_map": "cpu",
        "torch_dtype": torch.float32,
        "max_memory": None,
        "trust_remote_code": True,
    }
    assert loader.call_args_list == [
        call(ckpt_path, **kwargs, attn_implementation="eager"),
        call(ckpt_path, **kwargs),
    ]
    assert loaded is model
    assert model.config._name_or_path == ckpt_path
    assert not model.training
    assert dtype is torch.float32


def test_get_model_compressed_tensors_restores_fp32_params_when_auto(monkeypatch):
    """
    The compressed-tensors loading branch (used by e.g. Kimi-K2.5) returns early, before the
    generic `AutoModelForCausalLM.from_pretrained` path's `_restore_fp32_params_from_source` call.
    `get_model` must also invoke it in this branch when `data_type="auto"`, otherwise fp32
    parameters downcast during compressed-tensors loading (e.g. `e_score_correction_bias`) are
    never restored.
    """
    ckpt_path = "moonshotai/Kimi-K2.5"
    config = SimpleNamespace(model_type="kimi_k25")
    calls = {}

    class DummyAutoConfig:
        @staticmethod
        def from_pretrained(path, **kwargs):
            return config

    class DummyModel(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.config = SimpleNamespace(_name_or_path="")
            self.weight = torch.nn.Parameter(torch.ones(1, dtype=torch.bfloat16))

    def dummy_load_from_compressed_tensors(**kwargs):
        calls["load_from_compressed_tensors"] = kwargs
        return DummyModel()

    monkeypatch.setattr(model_preparation_module, "AutoConfig", DummyAutoConfig)
    monkeypatch.setattr(model_preparation_module, "_is_compressed_tensors_model", lambda _: True)
    monkeypatch.setattr(model_preparation_module, "_load_from_compressed_tensors", dummy_load_from_compressed_tensors)
    monkeypatch.setattr(
        model_preparation_module,
        "_restore_fp32_params_from_source",
        lambda model, path: calls.setdefault("restore_fp32_params", (model, path)),
    )

    model, model_dtype = get_model(
        ckpt_path=ckpt_path,
        data_type="auto",
        device="cpu",
        multi_gpu=False,
        multi_device=False,
        attn_implementation="eager",
        trust_remote_code=True,
    )

    assert "restore_fp32_params" in calls, (
        "_restore_fp32_params_from_source must be called for the compressed-tensors branch"
    )
    assert calls["restore_fp32_params"] == (model, ckpt_path)
    assert model_dtype is None


def test_get_model_compressed_tensors_skips_restore_fp32_params_when_not_auto(monkeypatch):
    """When data_type is not "auto", the compressed-tensors branch must not attempt to restore fp32 params."""
    ckpt_path = "moonshotai/Kimi-K2.5"
    config = SimpleNamespace(model_type="kimi_k25")
    calls = {}

    class DummyAutoConfig:
        @staticmethod
        def from_pretrained(path, **kwargs):
            return config

    class DummyModel(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.config = SimpleNamespace(_name_or_path="")
            self.weight = torch.nn.Parameter(torch.ones(1, dtype=torch.bfloat16))

    monkeypatch.setattr(model_preparation_module, "AutoConfig", DummyAutoConfig)
    monkeypatch.setattr(model_preparation_module, "_is_compressed_tensors_model", lambda _: True)
    monkeypatch.setattr(model_preparation_module, "_load_from_compressed_tensors", lambda **kwargs: DummyModel())
    monkeypatch.setattr(
        model_preparation_module,
        "_restore_fp32_params_from_source",
        lambda model, path: calls.setdefault("restore_fp32_params", (model, path)),
    )

    get_model(
        ckpt_path=ckpt_path,
        data_type="bfloat16",
        device="cpu",
        multi_gpu=False,
        multi_device=False,
        attn_implementation="eager",
        trust_remote_code=True,
    )

    assert "restore_fp32_params" not in calls


def test_get_model_compressed_tensors_skips_restore_fp32_params_on_meta(monkeypatch):
    """A meta-only structural load must not reopen checkpoint shards to restore fp32 values."""
    ckpt_path = "moonshotai/Kimi-K2.5"
    config = SimpleNamespace(model_type="kimi_k25")
    calls = {}

    class DummyAutoConfig:
        @staticmethod
        def from_pretrained(path, **kwargs):
            return config

    class DummyModel(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.config = SimpleNamespace(_name_or_path="")
            self.weight = torch.nn.Parameter(torch.empty(1, device="meta"))

    def dummy_load_from_compressed_tensors(**kwargs):
        calls["load_from_compressed_tensors"] = kwargs
        return DummyModel()

    monkeypatch.setattr(model_preparation_module, "AutoConfig", DummyAutoConfig)
    monkeypatch.setattr(model_preparation_module, "_is_compressed_tensors_model", lambda _: True)
    monkeypatch.setattr(model_preparation_module, "_load_from_compressed_tensors", dummy_load_from_compressed_tensors)
    monkeypatch.setattr(
        model_preparation_module,
        "_restore_fp32_params_from_source",
        lambda model, path: calls.setdefault("restore_fp32_params", (model, path)),
    )

    model, model_dtype = get_model(
        ckpt_path=ckpt_path,
        data_type="auto",
        device="meta",
        multi_gpu=False,
        multi_device=False,
        attn_implementation="eager",
        trust_remote_code=True,
    )

    assert calls["load_from_compressed_tensors"]["device_map"] == "meta"
    assert "restore_fp32_params" not in calls
    assert model.weight.device.type == "meta"
    assert model_dtype is None


class _FakeShardHandle:
    """Stand-in for a ``safe_open`` handle exposing one weight key."""

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False

    def keys(self):
        return ["weight"]

    def get_tensor(self, key):
        return torch.zeros(1)


def _patch_ct_skeleton(monkeypatch, loading_module, dummy_model, config, calls):
    """Stub the skeleton-building dependencies of ``_load_from_compressed_tensors``.

    Everything up to (and including) ``compressor.compress_model`` is replaced so the
    real loader body runs without any model download, while the checkpoint-I/O and
    dispatch primitives are spied on so tests can assert whether they were reached.
    """
    import contextlib

    class DummyAutoModel:
        @staticmethod
        def from_config(cfg, **kwargs):
            return dummy_model

    class DummyCompressor:
        quantization_config = SimpleNamespace()

        def compress_model(self, model):
            pass

    class DummyModelCompressor:
        @staticmethod
        def from_compression_config(compression_config):
            return DummyCompressor()

    class DummyCompressedTensorsConfig:
        @staticmethod
        def from_dict(quantization_config):
            return SimpleNamespace()

    def fake_safe_open(path, framework="pt", device="cpu"):
        calls["safe_open"] = calls.get("safe_open", 0) + 1
        return _FakeShardHandle()

    def fake_set_module_tensor_to_device(model, key, device, value=None):
        calls["set_tensor"] = calls.get("set_tensor", 0) + 1

    def fake_dispatch_model(model, device_map):
        calls["dispatch"] = calls.get("dispatch", 0) + 1

    # Some names are only bound when compressed-tensors / accelerate are installed;
    # raising=False lets the stubs stand in even when those packages are absent.
    monkeypatch.setattr(loading_module, "is_compressed_tensors_available", lambda: True)
    monkeypatch.setattr(loading_module, "is_accelerate_available", lambda: True)
    monkeypatch.setattr(loading_module, "is_package_lower_or_equal", lambda *a, **k: False)
    monkeypatch.setattr(loading_module, "no_init_weights", contextlib.nullcontext, raising=False)
    monkeypatch.setattr(loading_module, "init_empty_weights", contextlib.nullcontext, raising=False)
    monkeypatch.setattr(loading_module, "AutoModelForCausalLM", DummyAutoModel, raising=False)
    monkeypatch.setattr(loading_module, "ModelCompressor", DummyModelCompressor, raising=False)
    monkeypatch.setattr(loading_module, "CompressedTensorsConfig", DummyCompressedTensorsConfig, raising=False)
    monkeypatch.setattr(loading_module, "apply_quantization_config", lambda *a, **k: None, raising=False)
    monkeypatch.setattr(loading_module, "safe_open", fake_safe_open)
    monkeypatch.setattr(loading_module, "set_module_tensor_to_device", fake_set_module_tensor_to_device, raising=False)
    monkeypatch.setattr(loading_module, "dispatch_model", fake_dispatch_model, raising=False)
    monkeypatch.setattr(loading_module.GlobalProfiler, "log_torch_memory", lambda *a, **k: None)


def test_load_from_compressed_tensors_meta_skips_io(monkeypatch, tmp_path):
    """A meta device_map must return the structural model without reading shards or dispatching."""
    from quark.torch.integrations.compressed_tensors import loading as ct_loading_module

    config = SimpleNamespace(model_type="llama", quantization_config={})

    class DummyModel(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.weight = torch.nn.Parameter(torch.empty(1, device="meta"))

    dummy_model = DummyModel()
    calls: dict = {}
    _patch_ct_skeleton(monkeypatch, ct_loading_module, dummy_model, config, calls)

    model = ct_loading_module._load_from_compressed_tensors(
        model_dir=str(tmp_path),
        config=config,
        device_map="meta",
        max_memory=None,
        trust_remote_code=True,
    )

    assert model is dummy_model
    assert model.weight.device.type == "meta"
    assert calls.get("safe_open", 0) == 0
    assert calls.get("set_tensor", 0) == 0
    assert calls.get("dispatch", 0) == 0


def test_load_from_compressed_tensors_normal_device_reads_shards(monkeypatch, tmp_path):
    """A non-meta device_map must follow the existing load path: read shards and move weights."""
    from quark.torch.integrations.compressed_tensors import loading as ct_loading_module

    config = SimpleNamespace(model_type="llama", quantization_config={})

    class DummyModel(torch.nn.Module):
        def __init__(self):
            super().__init__()
            # Already on cpu so the post-load meta guard passes with the stubbed setter.
            self.weight = torch.nn.Parameter(torch.zeros(1))
            self.to_calls: list = []

        def to(self, *args, **kwargs):
            self.to_calls.append((args, kwargs))
            return self

    dummy_model = DummyModel()
    calls: dict = {}
    _patch_ct_skeleton(monkeypatch, ct_loading_module, dummy_model, config, calls)

    # A real (empty) shard file so the loader's stat() succeeds; contents are unused
    # because safe_open is stubbed.
    (tmp_path / "model.safetensors").write_bytes(b"")

    model = ct_loading_module._load_from_compressed_tensors(
        model_dir=str(tmp_path),
        config=config,
        device_map="cpu",
        max_memory=None,
        trust_remote_code=True,
    )

    assert model is dummy_model
    assert calls.get("safe_open", 0) >= 1
    assert calls.get("set_tensor", 0) >= 1
    assert calls.get("dispatch", 0) == 0
    assert model.to_calls == [(("cpu",), {})]


@pytest.mark.parametrize(
    ("device_map", "expected"),
    [
        (torch.device("meta"), True),
        (torch.device("cpu"), False),
        ("meta", True),
        ("meta:0", True),
        ("cpu", False),
        # An unparsable string falls into the ``except RuntimeError`` branch.
        ("not-a-real-device", False),
        # Non-str / non-device inputs fall through to the final equality check.
        ({"": "cpu"}, False),
        (None, False),
    ],
)
def test_is_meta_device_map(device_map, expected):
    """Cover every branch of ``_is_meta_device_map`` (torch.device, str, and fallthrough)."""
    from quark.torch.integrations.compressed_tensors.loading import _is_meta_device_map

    assert _is_meta_device_map(device_map) is expected


@pytest.mark.parametrize(
    ("num_calib_data", "seq_len", "expected"),
    [
        # After the 30% margin the budget fits 134 samples, so 128 samples is the binding limit.
        (128, 2048, 128),
        # More samples than the budget fits: the budget wins.
        (1000, 2048, 134),
        # A sequence longer than the whole budget still has to run one sample at a time.
        (128, 1_000_000, 1),
    ],
)
def test_get_per_block_calib_batch_size(num_calib_data, seq_len, expected):
    """The batch is the smaller of the sample count and the activation budget, never below 1."""
    from quark.torch.utils.llm import get_per_block_calib_batch_size

    assert get_per_block_calib_batch_size(num_calib_data, seq_len) == expected


class _DecoderBlock(torch.nn.Module):
    """One decoder block whose weight is *numel* float32 elements (``numel * 4`` bytes)."""

    def __init__(self, numel: int):
        super().__init__()
        self.weight = torch.nn.Parameter(torch.zeros(numel))


class _DecoderStackCalibModel(torch.nn.Module):
    """Model exposing a ``layers`` ``nn.ModuleList`` -- what ``infer_decoder_layers_path`` looks for.

    Defaults to a single 400-byte (100 float32 elements) block and no non-block weights.
    """

    def __init__(self, block_numels: tuple[int, ...] = (100,), embed_numel: int = 0):
        super().__init__()
        self.layers = torch.nn.ModuleList([_DecoderBlock(n) for n in block_numels])
        if embed_numel:
            # Stands in for embed_tokens / lm_head / final norm: outside the decoder stack, but
            # pinned to the target device by per_block_runner.prepare() for the whole run.
            self.embed_tokens = torch.nn.Parameter(torch.zeros(embed_numel))


def test_per_block_resident_bytes_uses_largest_block_not_last():
    """Interleaved dense/MoE stacks can end on a dense block, so size off the largest one."""
    from quark.torch.utils.llm.model_preparation import _per_block_resident_bytes

    # Middle block: 100 elements (400 bytes, "moe"). Last block: 10 elements (40 bytes, "dense").
    # Measuring the last block would give 40; averaging would give (40+400+40)/3=160.
    model = _DecoderStackCalibModel(block_numels=(10, 100, 10))
    assert _per_block_resident_bytes(model) == (400, 0)


def test_per_block_resident_bytes_reports_non_block_weights():
    """Weights outside the decoder stack stay on the device for the whole run, so report them."""
    from quark.torch.utils.llm.model_preparation import _per_block_resident_bytes

    model = _DecoderStackCalibModel(block_numels=(100,), embed_numel=50)
    assert _per_block_resident_bytes(model) == (400, 200)


def test_per_block_resident_bytes_returns_none_without_decoder_stack():
    """No locatable decoder-block nn.ModuleList -> None, so callers fall back to the static budget."""
    from quark.torch.utils.llm.model_preparation import _per_block_resident_bytes

    model = torch.nn.Module()
    model.weight = torch.nn.Parameter(torch.zeros(10))
    assert _per_block_resident_bytes(model) is None


def test_get_per_block_calib_batch_size_falls_back_on_non_cuda_device():
    """A non-CUDA device has no free-memory query to make, so the static budget applies."""
    from quark.torch.utils.llm import get_per_block_calib_batch_size

    model = _DecoderStackCalibModel()
    assert get_per_block_calib_batch_size(128, 2048, device="cpu", model=model) == 128


@pytest.mark.parametrize(
    "hf_device_map,expected",
    [
        pytest.param({"layers.0": "cuda:0", "layers.1": "cuda:1"}, True, id="multi-device"),
        pytest.param({"layers.0": "cuda:0", "layers.1": "cpu"}, True, id="cpu-offload-map"),
        pytest.param({"": "cuda:0"}, False, id="single-device"),
        pytest.param(None, False, id="no-device-map"),
    ],
)
def test_requires_hf_per_block_follows_the_device_map(hf_device_map, expected):
    pytest.importorskip("accelerate")
    model = torch.nn.Linear(2, 2)
    if hf_device_map is not None:
        model.hf_device_map = hf_device_map
    assert model_preparation_module.requires_hf_per_block(model) is expected


def test_requires_hf_per_block_is_false_without_accelerate(monkeypatch):
    model = torch.nn.Linear(2, 2)
    model.hf_device_map = {"layers.0": "cuda:0", "layers.1": "cuda:1"}
    monkeypatch.setattr(model_preparation_module, "is_accelerate_available", lambda: False)
    assert model_preparation_module.requires_hf_per_block(model) is False


def test_get_per_block_calib_batch_size_keeps_the_request_for_an_hf_dispatched_model(monkeypatch):
    """Blocks of a dispatched model are placed by its device map, so nothing is streamed onto one device."""
    from quark.torch.utils.llm import get_per_block_calib_batch_size

    pytest.importorskip("accelerate")
    model = _DecoderStackCalibModel()
    model.hf_device_map = {"layers.0": "cuda:0", "layers.1": "cuda:1"}
    # The estimate must not even be attempted for a dispatched model.
    monkeypatch.setattr(model_preparation_module, "_per_block_resident_bytes", MagicMock(side_effect=AssertionError))
    assert get_per_block_calib_batch_size(128, 2048, device="cuda:0", model=model, requested_batch_size=2) == 2


def test_get_per_block_calib_batch_size_still_estimates_for_a_single_device_model():
    from quark.torch.utils.llm import get_per_block_calib_batch_size

    model = _DecoderStackCalibModel()
    model.hf_device_map = {"": "cuda:0"}
    assert get_per_block_calib_batch_size(128, 2048, device="cpu", model=model, requested_batch_size=2) == 128


def test_get_per_block_calib_batch_size_falls_back_without_model():
    """Without a model there's nothing to size a decoder block against, so use the static budget."""
    from quark.torch.utils.llm import get_per_block_calib_batch_size

    assert get_per_block_calib_batch_size(128, 2048, device=torch.device("cuda:0")) == 128


def test_get_per_block_calib_batch_size_uses_device_free_memory(monkeypatch):
    """The budget is derived from the device's actual free memory, not the static estimate."""
    from quark.torch.utils.llm import get_per_block_calib_batch_size

    model = _DecoderStackCalibModel()
    # A 400-byte block needs an 800-byte reserve including the fake-quantized copy.
    # The remaining budget, after a 30% margin, is 2_048_000 bytes: exactly five tokens.
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda _device: (2_926_515, 1 << 40))

    assert get_per_block_calib_batch_size(100, 1, device=torch.device("cuda:0"), model=model) == 5


def test_get_per_block_calib_batch_size_charges_for_eager_attention(monkeypatch):
    """A token's cost must include its row of the eager attention score matrix.

    That row is ``heads * seq_len`` elements, so unlike the rest of the per-token estimate it
    grows with *seq_len*. Leaving it out made the budget progressively wrong on long sequences:
    on a 64-head model at seq_len=2048 the derived batch needed a single 100.5 GiB allocation
    for the score matrix alone.
    """
    from quark.torch.utils.llm import get_per_block_calib_batch_size

    model = _DecoderStackCalibModel()
    model.config = SimpleNamespace(num_attention_heads=64)
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda _device: (2_926_515, 1 << 40))

    # reserve = 2_048_000 bytes. Without the attention term a token costs 400 KiB, so seq_len=1
    # would allow 5 tokens. The attention term adds 12 * 64 * 1 = 768 bytes per token, which is
    # small next to 400 KiB but must not be ignored -- and at seq_len=4 it dominates the change.
    per_token_1 = 400 * 1024 + 12 * 64 * 1
    assert get_per_block_calib_batch_size(100, 1, device=torch.device("cuda:0"), model=model) == (
        2_048_000 // per_token_1
    )

    # The whole point: doubling seq_len must more than halve the batch, because the per-token
    # cost itself rises. A seq_len-independent model would give exactly half. Needs a budget
    # big enough that neither side clamps to the floor of 1.
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda _device: ((100 << 30) + 800, 1 << 40))
    batch_small = get_per_block_calib_batch_size(10_000, 256, device=torch.device("cuda:0"), model=model)
    batch_large = get_per_block_calib_batch_size(10_000, 512, device=torch.device("cuda:0"), model=model)
    assert batch_small > 1 and batch_large > 1
    assert batch_large < batch_small / 2


def test_get_per_block_calib_batch_size_without_head_count_keeps_static_estimate(monkeypatch):
    """No readable head count means no attention term -- fall back rather than guess."""
    from quark.torch.utils.llm import get_per_block_calib_batch_size

    # No .config: the head count cannot be read.
    model = _DecoderStackCalibModel()
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda _device: (2_926_515, 1 << 40))

    assert get_per_block_calib_batch_size(100, 1, device=torch.device("cuda:0"), model=model) == 5


def test_get_per_block_calib_batch_size_subtracts_gpu_resident_blocks(monkeypatch):
    """Decoder blocks kept GPU-resident shrink the budget left for calibration activations."""
    from quark.torch.utils.llm import get_per_block_calib_batch_size

    model = _DecoderStackCalibModel()
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda _device: (2_926_515, 1 << 40))

    # Same free memory as above, but 2 resident blocks (2*400 bytes) eat into the budget:
    # reserve = (2_926_515 - 2*400 - 2*400) * 70 // 100 == 2_047_440: four tokens, not five.
    batch = get_per_block_calib_batch_size(100, 1, device=torch.device("cuda:0"), model=model, n_gpu_resident_blocks=2)
    assert batch == 4


def test_get_per_block_calib_batch_size_subtracts_non_block_weights(monkeypatch):
    """prepare() pins embeddings/lm_head to the device too, so they come out of the budget."""
    from quark.torch.utils.llm import get_per_block_calib_batch_size

    # 400-byte block as above, plus 800 bytes (200 float32 elements) of non-block weights.
    model = _DecoderStackCalibModel(block_numels=(100,), embed_numel=200)
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda _device: (2_926_515, 1 << 40))

    # reserve = (2_926_515 - 800 - 2*400) * 70 // 100 == 2_047_440: four tokens, not five.
    assert get_per_block_calib_batch_size(100, 1, device=torch.device("cuda:0"), model=model) == 4


@pytest.mark.parametrize("vlm", [False, True])
def test_get_per_block_calib_batch_size_leaves_headroom_for_minimax_m3(monkeypatch, vlm):
    """Budget for the late-layer peak, including the cache and allocator overhead.

    On MI300X, a 39-sample forward needed 122.55 GiB for sparse attention alone.
    Its 60-layer KV/index cache adds 10.23 GiB. Earlier-layer peaks therefore cannot
    establish that the chosen batch fits an entire calibration forward.
    """
    from quark.torch.utils.llm import get_per_block_calib_batch_size, model_preparation

    gib = 1024**3
    model = _DecoderStackCalibModel()
    text_config = SimpleNamespace(
        num_attention_heads=64, num_key_value_heads=4, head_dim=128, num_hidden_layers=60, use_cache=True
    )
    model.config = SimpleNamespace(text_config=text_config) if vlm else text_config
    monkeypatch.setattr(model_preparation, "_per_block_resident_bytes", lambda _: (int(13.81 * gib), int(6.19 * gib)))
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda _: (int(191.36 * gib), int(191.98 * gib)))

    batch = get_per_block_calib_batch_size(512, 2048, device="cuda:0", model=model)
    # Scale the measured attention and full-cache cost from the 39-sample probe.
    # Keep the independently observed resident and allocator costs fixed.
    measured_demand = (37 + (122.55 + 10.23) * batch / 39 + 29.11) * gib
    assert batch > 1
    assert measured_demand < 191.98 * gib
    # The issue's short-sequence repro must remain capped by the sample count.
    assert get_per_block_calib_batch_size(128, 512, device="cuda:0", model=model) == 128


@pytest.mark.parametrize("free_bytes", [0, 400, 800, 1000])
def test_get_per_block_calib_batch_size_keeps_one_sample_when_budget_is_exhausted(monkeypatch, free_bytes):
    """Insufficient free memory must not produce a zero or negative batch size."""
    from quark.torch.utils.llm import get_per_block_calib_batch_size

    model = _DecoderStackCalibModel()
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda _: (free_bytes, 1 << 30))
    assert get_per_block_calib_batch_size(128, 2048, device="cuda:0", model=model) == 1


@pytest.mark.parametrize("head_count", [None, 0, -1, "64", True])
def test_get_per_block_calib_batch_size_ignores_invalid_head_count(monkeypatch, head_count):
    """Missing or invalid head counts retain the static activation cost and budget margin."""
    from quark.torch.utils.llm import get_per_block_calib_batch_size

    model = _DecoderStackCalibModel()
    model.config = SimpleNamespace(num_attention_heads=head_count)
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda _: (2_926_515, 1 << 40))
    assert get_per_block_calib_batch_size(100, 1, device="cuda:0", model=model) == 5


@pytest.mark.parametrize("vlm", [False, True])
@pytest.mark.parametrize("explicit_head_dim", [False, True])
@pytest.mark.parametrize("grouped", [False, True])
def test_calibration_cache_estimate_spans_all_layers(vlm, explicit_head_dim, grouped):
    """Retained K/V storage must include every layer for both MHA and GQA configs."""
    from quark.torch.utils.llm.model_preparation import _act_bytes_per_token

    cfg = SimpleNamespace(use_cache=True, num_attention_heads=8, hidden_size=1024, num_hidden_layers=12)
    if explicit_head_dim:
        cfg.head_dim = 64
    if grouped:
        cfg.num_key_value_heads = 2
    model = _DecoderStackCalibModel()
    model.config = SimpleNamespace(text_config=cfg) if vlm else cfg
    enabled = _act_bytes_per_token(model, 256)
    cfg.use_cache = False
    disabled = _act_bytes_per_token(model, 256)
    expected = 4 * (2 if grouped else 8) * (64 if explicit_head_dim else 128) * 12
    assert enabled - disabled == expected


@pytest.mark.parametrize(
    "overrides",
    [
        {"use_cache": False},
        {"use_cache": None},
        {"use_cache": "true"},
        {"num_key_value_heads": None},
        {"num_key_value_heads": 0},
        {"num_key_value_heads": True},
        {"num_hidden_layers": None},
        {"num_hidden_layers": -1},
        {"num_hidden_layers": "12"},
        {"head_dim": 0},
        {"head_dim": "64"},
        {"head_dim": True},
        {"hidden_size": None},
        {"hidden_size": 0},
        {"hidden_size": "1024"},
        {"hidden_size": True},
        {"hidden_size": 1025},
        {"num_attention_heads": None},
    ],
)
def test_calibration_cache_estimate_ignores_unavailable_dimensions(overrides):
    """Unusable cache settings must not raise or invent dimensions for the heuristic."""
    from quark.torch.utils.llm.model_preparation import _kv_cache_bytes_per_token

    values = dict(use_cache=True, num_attention_heads=8, hidden_size=1024, num_hidden_layers=12)
    values.update(overrides)
    assert _kv_cache_bytes_per_token(SimpleNamespace(**values)) == 0


@pytest.mark.parametrize("config", [None, SimpleNamespace(), SimpleNamespace(text_config=SimpleNamespace())])
def test_calibration_cache_estimate_without_config(config):
    """Models without cache metadata must retain the independent activation estimate."""
    from quark.torch.utils.llm.model_preparation import _kv_cache_bytes_per_token

    assert _kv_cache_bytes_per_token(config) == 0


def test_eager_attention_estimate_covers_softmax_conversion_and_mask():
    """The softmax peak includes its FP32 input conversion and a live dense mask."""
    from quark.torch.utils.llm.model_preparation import _act_bytes_per_token

    model = _DecoderStackCalibModel()
    model.config = SimpleNamespace(num_attention_heads=64)
    batch, seq_len = 39, 2048
    # Isolated MI300X probe: 122.55 GiB for one sparse attention forward, without cache.
    assert batch * seq_len * _act_bytes_per_token(model, seq_len) > 122.55 * 1024**3


class _RecordingModel(torch.nn.Module):
    """Model that records ``.to`` targets instead of performing a real device move."""

    def __init__(self, numel: int = 4):
        super().__init__()
        self.weight = torch.nn.Parameter(torch.zeros(numel))
        self.register_buffer("bias", torch.zeros(numel))
        self.to_calls: list = []

    def to(self, *args, **kwargs):
        self.to_calls.append(args)
        return self


def test_move_model_to_device_if_it_fits_leaves_an_hf_dispatched_model_alone():
    from quark.torch.utils.llm import move_model_to_device_if_it_fits

    pytest.importorskip("accelerate")
    model = _RecordingModel()
    model.hf_device_map = {"layers.0": "cuda:0", "layers.1": "cpu"}

    assert move_model_to_device_if_it_fits(model, torch.device("cpu")) is model
    assert model.to_calls == []


def test_preprocess_for_quantization_marks_the_model():
    from quark.torch.utils.llm import preprocess_for_quantization

    model = torch.nn.Linear(2, 2)
    assert not hasattr(model, "_quark_preprocessed")
    preprocess_for_quantization(model)
    assert model._quark_preprocessed is True


def test_move_model_to_device_if_it_fits_non_cuda_always_moves():
    """A non-cuda target has no free-memory query to make, so the move is unconditional."""
    from quark.torch.utils.llm import move_model_to_device_if_it_fits

    model = _RecordingModel()
    device = torch.device("cpu")

    assert move_model_to_device_if_it_fits(model, device) is model
    assert model.to_calls == [(device,)]


def test_move_model_to_device_if_it_fits_moves_when_weights_fit(monkeypatch):
    """Weights well under the free memory are moved to the accelerator."""
    from quark.torch.utils.llm import move_model_to_device_if_it_fits

    model = _RecordingModel()
    device = torch.device("cuda:0")
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda _device: (1 << 30, 1 << 30))

    assert move_model_to_device_if_it_fits(model, device) is model
    assert model.to_calls == [(device,)]


def test_move_model_to_device_if_it_fits_keeps_model_when_weights_do_not_fit(monkeypatch):
    """Weights within 10% of the free memory leave the model where it is."""
    from quark.torch.utils.llm import move_model_to_device_if_it_fits

    model = _RecordingModel()
    device = torch.device("cuda:0")
    # 8 fp32 params/buffers = 32 bytes; 33 bytes free leaves no 10% headroom.
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda _device: (33, 1 << 30))

    assert move_model_to_device_if_it_fits(model, device) is model
    assert model.to_calls == []


class _DeviceTrackingModel(_RecordingModel):
    """Recording model that also exposes ``.device``, like a real HF model does."""

    def __init__(self, initial_device: str = "cpu"):
        super().__init__()
        self.device = torch.device(initial_device)


def _explode(_device):
    raise AssertionError("free memory should not be queried for an already-resident model")


def test_move_model_to_device_if_it_fits_no_op_when_already_resident(monkeypatch):
    """A model already on the target device is left alone, without a free-memory query."""
    from quark.torch.utils.llm import move_model_to_device_if_it_fits

    model = _DeviceTrackingModel(initial_device="cuda:0")
    monkeypatch.setattr(torch.cuda, "mem_get_info", _explode)

    assert move_model_to_device_if_it_fits(model, torch.device("cuda:0")) is model
    assert model.to_calls == []


def test_move_model_to_device_if_it_fits_no_op_for_indexless_target(monkeypatch):
    """``cuda`` as a target matches a model on ``cuda:0`` -- that is what ``--device`` looks like."""
    from quark.torch.utils.llm import move_model_to_device_if_it_fits

    model = _DeviceTrackingModel(initial_device="cuda:0")
    monkeypatch.setattr(torch.cuda, "mem_get_info", _explode)

    assert move_model_to_device_if_it_fits(model, torch.device("cuda")) is model
    assert model.to_calls == []


def test_move_model_to_device_if_it_fits_moves_across_device_indices(monkeypatch):
    """A different index on the same device type is still a move, subject to the fit check."""
    from quark.torch.utils.llm import move_model_to_device_if_it_fits

    model = _DeviceTrackingModel(initial_device="cuda:0")
    device = torch.device("cuda:1")
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda _device: (1 << 30, 1 << 30))

    assert move_model_to_device_if_it_fits(model, device) is model
    assert model.to_calls == [(device,)]


class _ModelWithNoPlacementParams(torch.nn.Module):
    _no_placement_params = ["big.weight"]


def test_quantization_oom_hint_recommends_balanced_for_no_placement_params_with_auto():
    hint = model_preparation_module.get_quantization_oom_hint(
        "/models/Qwen3.8-Flash-Next", _ModelWithNoPlacementParams(), "auto"
    )
    assert hint is not None
    assert "/models/Qwen3.8-Flash-Next" in hint
    assert "--multi_gpu auto" in hint
    assert "--multi_gpu balanced" in hint


@pytest.mark.parametrize(
    ("model", "multi_gpu"),
    [
        (_ModelWithNoPlacementParams(), "balanced"),
        (_ModelWithNoPlacementParams(), None),
        (torch.nn.Linear(2, 2), "auto"),
    ],
)
def test_quantization_oom_hint_is_none_otherwise(model, multi_gpu):
    assert model_preparation_module.get_quantization_oom_hint("m", model, multi_gpu) is None


def test_quantization_oom_hint_context_replaces_oom_error_and_keeps_the_cause():
    original = torch.OutOfMemoryError("HIP out of memory")
    with (
        pytest.raises(torch.OutOfMemoryError, match="--multi_gpu balanced") as exc_info,
        model_preparation_module.quantization_oom_hint("m", _ModelWithNoPlacementParams(), "auto"),
    ):
        raise original
    assert exc_info.value.__cause__ is original


def test_quantization_oom_hint_context_reraises_the_original_error_without_a_hint():
    original = torch.OutOfMemoryError("HIP out of memory")
    with (
        pytest.raises(torch.OutOfMemoryError) as exc_info,
        model_preparation_module.quantization_oom_hint("m", torch.nn.Linear(2, 2), "auto"),
    ):
        raise original
    assert exc_info.value is original


def test_quantization_oom_hint_context_does_not_touch_other_errors():
    with (
        pytest.raises(ValueError, match="boom"),
        model_preparation_module.quantization_oom_hint("m", _ModelWithNoPlacementParams(), "auto"),
    ):
        raise ValueError("boom")


@pytest.mark.parametrize("fused_moe_algo", [True, False], ids=["fused", "unfused"])
def test_get_model_glm5_next_fp8_dequantizes_only_for_fused_moe(monkeypatch, fused_moe_algo):
    """FP8 glm5_next must dequantize only under QUARK_FUSED_MOE_ALGO=1.

    Fused QuantFusedExperts.from_float treats gate_up_proj/down_proj as plain weights and
    never reads *_scale_inv; unfused QuarkFP8Experts keeps FP8 and must not inflate memory.
    """
    ckpt_path = "zai-org/GLM-5.3-Flash"
    config = SimpleNamespace(
        model_type="glm5_next",
        quantization_config={"quant_method": "fp8", "weight_block_size": [128, 128]},
    )
    calls: dict = {}

    class DummyAutoConfig:
        @staticmethod
        def from_pretrained(path, **kwargs):
            calls["config"] = {"path": path, **kwargs}
            return config

    class DummyModel(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.config = SimpleNamespace(_name_or_path="")
            self.weight = torch.nn.Parameter(torch.ones(1, dtype=torch.float32))

    class DummyFineGrainedFP8Config:
        def __init__(self, dequantize=False, weight_block_size=None):
            self.dequantize = dequantize
            self.weight_block_size = weight_block_size
            calls["fine_grained"] = {
                "dequantize": dequantize,
                "weight_block_size": weight_block_size,
            }

    class DummyImageTextLoader:
        @staticmethod
        def from_pretrained(path, **kwargs):
            calls["image_text_loader"] = {"path": path, **kwargs}
            return DummyModel()

    monkeypatch.setattr(model_preparation_module, "AutoConfig", DummyAutoConfig)
    monkeypatch.setattr(model_preparation_module, "AutoModelForImageTextToText", DummyImageTextLoader)
    monkeypatch.setattr(model_preparation_module, "FineGrainedFP8Config", DummyFineGrainedFP8Config)
    monkeypatch.setattr(model_preparation_module, "_is_compressed_tensors_model", lambda _: False)
    monkeypatch.setattr(model_preparation_module, "_set_hf_loader_workers", lambda _: None)
    monkeypatch.setattr(model_preparation_module, "_restore_hf_loader_workers", lambda saved: None)

    with PatchEverywhere("QUARK_FUSED_MOE_ALGO", fused_moe_algo, module_name_prefix="quark"):
        get_model(
            ckpt_path=ckpt_path,
            data_type="bfloat16",
            device="cpu",
            multi_gpu=False,
            multi_device=False,
            attn_implementation="eager",
            trust_remote_code=True,
        )

    loader_kwargs = calls["image_text_loader"]
    assert loader_kwargs["experts_implementation"] == "eager"
    if fused_moe_algo:
        assert calls["fine_grained"] == {
            "dequantize": True,
            "weight_block_size": (128, 128),
        }
        quant_cfg = loader_kwargs["quantization_config"]
        assert isinstance(quant_cfg, DummyFineGrainedFP8Config)
        assert quant_cfg.dequantize is True
    else:
        assert "fine_grained" not in calls
        assert "quantization_config" not in loader_kwargs


def test_get_model_glm5_next_fp8_accepts_non_dict_quantization_config(monkeypatch):
    """HF may expose quantization_config as an object with to_dict(); cover that branch."""
    ckpt_path = "zai-org/GLM-5.3-Flash"
    quant_config_obj = SimpleNamespace(
        to_dict=lambda: {"quant_method": "fp8", "weight_block_size": [128, 128]},
    )
    config = SimpleNamespace(model_type="glm5_next", quantization_config=quant_config_obj)
    calls: dict = {}

    class DummyAutoConfig:
        @staticmethod
        def from_pretrained(path, **kwargs):
            return config

    class DummyModel(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.config = SimpleNamespace(_name_or_path="")
            self.weight = torch.nn.Parameter(torch.ones(1, dtype=torch.float32))

    class DummyFineGrainedFP8Config:
        def __init__(self, dequantize=False, weight_block_size=None):
            self.dequantize = dequantize
            self.weight_block_size = weight_block_size
            calls["fine_grained"] = {
                "dequantize": dequantize,
                "weight_block_size": weight_block_size,
            }

    class DummyImageTextLoader:
        @staticmethod
        def from_pretrained(path, **kwargs):
            calls["image_text_loader"] = {"path": path, **kwargs}
            return DummyModel()

    monkeypatch.setattr(model_preparation_module, "AutoConfig", DummyAutoConfig)
    monkeypatch.setattr(model_preparation_module, "AutoModelForImageTextToText", DummyImageTextLoader)
    monkeypatch.setattr(model_preparation_module, "FineGrainedFP8Config", DummyFineGrainedFP8Config)
    monkeypatch.setattr(model_preparation_module, "_is_compressed_tensors_model", lambda _: False)
    monkeypatch.setattr(model_preparation_module, "_set_hf_loader_workers", lambda _: None)
    monkeypatch.setattr(model_preparation_module, "_restore_hf_loader_workers", lambda saved: None)

    with PatchEverywhere("QUARK_FUSED_MOE_ALGO", True, module_name_prefix="quark"):
        get_model(
            ckpt_path=ckpt_path,
            data_type="bfloat16",
            device="cpu",
            multi_gpu=False,
            multi_device=False,
            attn_implementation="eager",
            trust_remote_code=True,
        )

    assert calls["fine_grained"] == {
        "dequantize": True,
        "weight_block_size": (128, 128),
    }
    assert isinstance(calls["image_text_loader"]["quantization_config"], DummyFineGrainedFP8Config)
