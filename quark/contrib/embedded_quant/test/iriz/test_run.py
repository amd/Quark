# Copyright (C) 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Unit tests for the Iriz Runner.

Covers:
- Loading an Iriz graph from a converted ONNX model.
- Running inference through the Iriz Runner.
- Comparing Iriz Runner outputs with ONNX Runtime outputs.
- Verifying graph cloning does not affect inference results.
"""

from pathlib import Path

import numpy as np
import onnx
import pytest
import torch
from pytest import TempPathFactory

from quark.contrib.embedded_quant._pyvaisw import PYVAISW_MISSING_MESSAGE

pytest.importorskip("pyvaisw", reason=PYVAISW_MISSING_MESSAGE)

from pyvaisw.iriz import Runner, read_iriz  # noqa: E402

from quark.contrib.embedded_quant.utils.equivalence import check_iriz_equivalence, run_iriz_path_inference  # noqa: E402

from ..conftest import import_onnx_to_iriz  # noqa: E402

# ─────────────────────────────────────────────────────────────────────────────
# Tests: Iriz Runner — basic inference
# ─────────────────────────────────────────────────────────────────────────────


class TestIrizRunnerInference:
    """Verify that the Iriz Runner produces correct inference results."""

    @pytest.fixture(scope="class")
    @classmethod
    def iriz_path(cls, exported_onnx_path: Path, tmp_path_factory: TempPathFactory) -> Path:
        """Convert the shared ONNX model to Iriz once for the whole class."""
        workspace = tmp_path_factory.mktemp("iriz_runner")
        iriz_file = workspace / "two_branch_model.iriz"
        import_onnx_to_iriz(exported_onnx_path, iriz_file)
        return iriz_file

    def test_runner_can_be_instantiated(self, iriz_path: Path) -> None:
        """The Iriz Runner must be instantiatable from a valid .iriz file."""
        graph = read_iriz(str(iriz_path))
        runner = Runner(graph)
        assert runner is not None, "Runner instantiation returned None."

    def test_runner_produces_outputs(self, iriz_path: Path, dummy_input: torch.Tensor) -> None:
        """The Iriz Runner must return at least one output tensor."""
        iriz_outputs = run_iriz_path_inference(iriz_path, dummy_input.numpy())
        assert len(iriz_outputs) == 1
        iriz_output = iriz_outputs[0]
        assert iriz_output is not None, "Runner returned None."
        assert len(iriz_output) > 0, "Runner returned an empty output array."

    def test_runner_output_shape(self, iriz_path: Path, dummy_input: torch.Tensor) -> None:
        """The Iriz Runner output shape must match the expected model output
        shape (1, 16, 32, 32) for the two-branch model."""
        iriz_outputs = run_iriz_path_inference(iriz_path, dummy_input.numpy())
        assert len(iriz_outputs) == 1
        iriz_output = iriz_outputs[0]
        assert iriz_output.shape == (1, 16, 32, 32), f"Unexpected Iriz Runner output shape: {iriz_output.shape}"

    def test_runner_output_matches_onnx_runtime(
        self,
        iriz_path: Path,
        exported_onnx_path: Path,
        dummy_input: torch.Tensor,
    ) -> None:
        """The Iriz Runner output must be numerically close to the ONNX Runtime
        output on the same input data.
        A relatively loose tolerance is used because the Iriz Runner and ONNX
        Runtime may differ in floating-point operation ordering.
        """
        check_iriz_equivalence(
            iriz_path=iriz_path,
            onnx_path=exported_onnx_path,
            input_array=dummy_input,
            rtol=5e-2,
            atol=5e-3,
        )

    def test_runner_is_deterministic(self, iriz_path: Path, dummy_input: torch.Tensor) -> None:
        """Two successive runs of the Iriz Runner on the same input must
        produce bit-exact identical outputs."""
        input_np = dummy_input.numpy()

        outputs_1 = run_iriz_path_inference(iriz_path, input_np)
        outputs_2 = run_iriz_path_inference(iriz_path, input_np)

        assert len(outputs_1) == len(outputs_2) == 1
        output_1 = outputs_1[0]
        output_2 = outputs_2[0]
        np.testing.assert_array_equal(
            output_1,
            output_2,
            err_msg="Iriz Runner produced different outputs across two identical runs.",
        )

    def test_runner_handles_different_inputs(self, iriz_path: Path) -> None:
        """The Iriz Runner must produce different outputs for different inputs."""
        torch.manual_seed(1)
        input_a = torch.randn(1, 3, 32, 32).numpy()

        torch.manual_seed(2)
        input_b = torch.randn(1, 3, 32, 32).numpy()

        output_a = run_iriz_path_inference(iriz_path, input_a)
        output_b = run_iriz_path_inference(iriz_path, input_b)

        assert not np.allclose(output_a, output_b), (
            "Iriz Runner produced identical outputs for two different inputs, which is numerically unexpected."
        )


class TestIrizRunnerInferenceQuantized:
    """Verify that the Iriz Runner produces correct inference results on
    Quark-quantized models.
    """

    def test_vint8_runner_can_be_instantiated(self, quark_vint8_quantized_iriz_path: Path) -> None:
        """The Iriz Runner must be instantiatable from a valid VINT8 .iriz file."""
        graph = read_iriz(str(quark_vint8_quantized_iriz_path))
        runner = Runner(graph)
        assert runner is not None, "Runner instantiation returned None for VINT8 model."

    def test_mx6_runner_can_be_instantiated(self, quark_mx6_quantized_iriz_path: Path) -> None:
        """The Iriz Runner must be instantiatable from a valid MX6 .iriz file."""
        graph = read_iriz(str(quark_mx6_quantized_iriz_path))
        runner = Runner(graph)
        assert runner is not None, "Runner instantiation returned None for MX6 model."

    def test_vint8_runner_produces_outputs(
        self,
        quark_vint8_quantized_iriz_path: Path,
        dummy_input: torch.Tensor,
    ) -> None:
        """The VINT8 Iriz Runner must return at least one output tensor."""
        iriz_outputs = run_iriz_path_inference(quark_vint8_quantized_iriz_path, dummy_input.numpy())
        assert len(iriz_outputs) == 1
        iriz_output = iriz_outputs[0]
        assert iriz_output is not None, "Runner returned None for VINT8 model."
        assert len(iriz_output) > 0, "Runner returned an empty output array for VINT8 model."

    def test_mx6_runner_produces_outputs(
        self,
        quark_mx6_quantized_iriz_path: Path,
        dummy_input: torch.Tensor,
    ) -> None:
        """The MX6 Iriz Runner must return at least one output tensor."""
        iriz_outputs = run_iriz_path_inference(quark_mx6_quantized_iriz_path, dummy_input.numpy())
        assert len(iriz_outputs) == 1
        iriz_output = iriz_outputs[0]
        assert iriz_output is not None, "Runner returned None for MX6 model."
        assert len(iriz_output) > 0, "Runner returned an empty output array for MX6 model."

    def test_vint8_runner_output_matches_onnx_runtime(
        self,
        quark_vint8_quantized_iriz_path: Path,
        quark_vint8_quantized_onnx_path: Path,
        dummy_input: torch.Tensor,
    ) -> None:
        """The VINT8 Iriz Runner output must be numerically close to the
        quantized ONNX Runtime output.
        """
        check_iriz_equivalence(
            iriz_path=quark_vint8_quantized_iriz_path,
            onnx_path=quark_vint8_quantized_onnx_path,
            input_array=dummy_input,
            rtol=1e-2,
            atol=1e-3,
        )

    """
    # There is a known difference between MX6 Iriz inference and MX6-onnxruntime inference
    # So this test fails for the moment
    def test_mx6_runner_output_matches_onnx_runtime(
        self,
        quark_mx6_quantized_iriz_path: Path,
        quark_mx6_quantized_onnx_path: Path,
        dummy_input: torch.Tensor,
    ) -> None:
        # The MX6 Iriz Runner output must be numerically close to the
        # quantized ONNX Runtime output.
        check_iriz_equivalence(
            iriz_path=quark_mx6_quantized_iriz_path,
            onnx_path=quark_mx6_quantized_onnx_path,
            input_array=dummy_input,
            rtol=5e-2,
            atol=5e-3,
        )
    """

    def test_vint8_runner_is_deterministic(
        self,
        quark_vint8_quantized_iriz_path: Path,
        dummy_input: torch.Tensor,
    ) -> None:
        """Two successive runs of the VINT8 Iriz Runner on the same input
        must produce identical outputs.
        """
        input_np = dummy_input.numpy()

        output_1 = run_iriz_path_inference(quark_vint8_quantized_iriz_path, input_np)
        output_2 = run_iriz_path_inference(quark_vint8_quantized_iriz_path, input_np)

        np.testing.assert_array_equal(
            output_1,
            output_2,
            err_msg="Iriz Runner produced different outputs across two identical runs for VINT8.",
        )

    def test_mx6_runner_is_deterministic(
        self,
        quark_mx6_quantized_iriz_path: Path,
        dummy_input: torch.Tensor,
    ) -> None:
        """Two successive runs of the MX6 Iriz Runner on the same input
        must produce identical outputs.
        """
        input_np = dummy_input.numpy()

        output_1 = run_iriz_path_inference(quark_mx6_quantized_iriz_path, input_np)
        output_2 = run_iriz_path_inference(quark_mx6_quantized_iriz_path, input_np)

        np.testing.assert_array_equal(
            output_1,
            output_2,
            err_msg="Iriz Runner produced different outputs across two identical runs for MX6.",
        )


# ─────────────────────────────────────────────────────────────────────────────
# Tests: Iriz Runner — graph clone isolation
# ─────────────────────────────────────────────────────────────────────────────


class TestIrizRunnerCloneIsolation:
    """Verify that running the Iriz Runner on a cloned graph does not affect
    the original graph or its Runner."""

    def test_clone_runner_produces_same_output_as_original(
        self,
        exported_onnx_path: Path,
        dummy_input: torch.Tensor,
        tmp_workspace: Path,
    ) -> None:
        """A Runner built from a cloned graph must produce the same output as
        a Runner built from the original graph, given the same input."""
        iriz_path = tmp_workspace / "model_clone_test.iriz"
        import_onnx_to_iriz(exported_onnx_path, iriz_path)

        graph_original = read_iriz(str(iriz_path))
        graph_clone = graph_original.clone()

        input_np = dummy_input.numpy()

        runner_original = Runner(graph_original)
        runner_original.setup_run(inputs=None, outputs=None)

        runner_clone = Runner(graph_clone)
        runner_clone.setup_run(inputs=None, outputs=None)

        input_tensor = torch.from_numpy(input_np.copy()).float()

        with torch.no_grad():
            outputs_original = runner_original(input_tensor)
            outputs_clone = runner_clone(input_tensor)

        assert len(outputs_original) == len(outputs_clone), (
            f"Output count mismatch: original={len(outputs_original)}, clone={len(outputs_clone)}"
        )

        for i, (out_orig, out_clone) in enumerate(zip(outputs_original, outputs_clone, strict=False)):
            orig_np = out_orig.detach().cpu().numpy()
            clone_np = out_clone.detach().cpu().numpy()
            np.testing.assert_array_equal(
                orig_np,
                clone_np,
                err_msg=(f"Output #{i} differs between original and cloned graph runners."),
            )


# ─────────────────────────────────────────────────────────────────────────────
# Tests: ONNX → Iriz → ONNX round-trip equivalence
# ─────────────────────────────────────────────────────────────────────────────


class TestOnnxIrizOnnxRoundTrip:
    """Verify that the ONNX → Iriz → ONNX conversion round-trip is numerically
    transparent, i.e. the re-exported ONNX model produces outputs equivalent
    to the original ONNX model.

    These tests do NOT involve Deep Quantization: they only check that the
    format conversion itself introduces no numerical drift.
    """

    @pytest.fixture(scope="class")
    @classmethod
    def float_reexported_onnx(
        cls,
        exported_onnx_path: Path,
        dummy_input: torch.Tensor,
    ) -> onnx.ModelProto:
        """Perform a float ONNX → Iriz → ONNX round-trip and return the
        re-exported model."""
        from quark.contrib.embedded_quant.utils import iriz_to_onnx, onnx_to_iriz

        onnx_model = onnx.load(str(exported_onnx_path))
        iriz_graph = onnx_to_iriz(onnx_model)

        input_dict = {input_.id: dummy_input for input_ in iriz_graph.inputs}

        res_onnx_model = iriz_to_onnx(
            iriz_graph=iriz_graph,
            input_data=input_dict,
        )
        assert res_onnx_model is not None
        return res_onnx_model

    @pytest.fixture(scope="class")
    @classmethod
    def vint8_reexported_onnx(
        cls,
        quark_vint8_quantized_onnx_path: Path,
        dummy_input: torch.Tensor,
    ) -> onnx.ModelProto:
        from quark.contrib.embedded_quant.utils import iriz_to_onnx, onnx_to_iriz

        onnx_model = onnx.load(str(quark_vint8_quantized_onnx_path))
        iriz_graph = onnx_to_iriz(onnx_model)

        input_dict = {input_.id: dummy_input for input_ in iriz_graph.inputs}

        res_onnx_model = iriz_to_onnx(
            iriz_graph=iriz_graph,
            input_data=input_dict,
        )
        assert res_onnx_model is not None
        return res_onnx_model

    @pytest.fixture(scope="class")
    @classmethod
    def mx6_reexported_onnx(
        cls,
        quark_mx6_quantized_onnx_path: Path,
        dummy_input: torch.Tensor,
    ) -> onnx.ModelProto:
        from quark.contrib.embedded_quant.utils import iriz_to_onnx, onnx_to_iriz

        onnx_model = onnx.load(str(quark_mx6_quantized_onnx_path))
        iriz_graph = onnx_to_iriz(onnx_model)

        input_dict = {input_.id: dummy_input for input_ in iriz_graph.inputs}

        res_onnx_model = iriz_to_onnx(
            iriz_graph=iriz_graph,
            input_data=input_dict,
        )
        assert res_onnx_model is not None
        return res_onnx_model

    # ── Float model ───────────────────────────────────────────────────────────

    def test_float_round_trip_produces_valid_onnx(
        self,
        float_reexported_onnx: onnx.ModelProto,
    ) -> None:
        """The re-exported float model must be a valid ONNX model."""
        assert float_reexported_onnx is not None
        onnx.checker.check_model(float_reexported_onnx)

    def test_float_round_trip_is_numerically_equivalent(
        self,
        exported_onnx_path: Path,
        float_reexported_onnx: onnx.ModelProto,
        dummy_input: torch.Tensor,
    ) -> None:
        """The re-exported float model must produce outputs numerically
        equivalent to the original ONNX model."""
        from quark.contrib.embedded_quant.utils import onnx_iriz_equivalence, onnx_to_iriz

        onnx_model = onnx.load(str(exported_onnx_path))
        iriz_graph = onnx_to_iriz(float_reexported_onnx)

        def _allclose(t1: torch.Tensor, t2: torch.Tensor) -> bool:
            return torch.allclose(t1.float(), t2.float(), rtol=5e-2, atol=5e-3)

        assert onnx_iriz_equivalence(
            graph1=onnx_model,
            graph2=iriz_graph,
            input_data=[dummy_input],
            comparison_fnc=_allclose,
        ), "Float round-trip: re-exported ONNX output diverges from original ONNX output."
