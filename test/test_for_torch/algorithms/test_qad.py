#
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
#
import copy
import inspect
from tempfile import TemporaryDirectory

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F
from testing_algorithms_utils import (
    DummyLM,
    GradientCaptureCallback,
    assert_same_step,
    get_dummy_train_data,
    get_sgd_training_args,
    reference_sgd_step,
)
from transformers import Trainer, default_data_collator
from transformers.modeling_outputs import CausalLMOutput

from quark.torch import ModelQuantizer
from quark.torch.quantization import QConfig, QLayerConfig, Uint4PerGroupSpec
from quark.torch.quantization.tensor_quantize import FakeQuantizeBase
from quark.torch.training import KDLoss, KLDivergenceLoss, QADLoss, QADTrainer, QATTrainer

pytestmark = pytest.mark.usefixtures("sequential_train_sampler")


def get_quant_config() -> QConfig:
    weight_spec = Uint4PerGroupSpec(ch_axis=1, group_size=32, symmetric=False).to_quantization_spec()
    return QConfig(global_quant_config=QLayerConfig(weight=weight_spec))


def get_teacher_and_student() -> tuple[nn.Module, nn.Module]:
    torch.manual_seed(0)
    teacher = DummyLM().eval()
    student = ModelQuantizer(get_quant_config()).quantize_model(copy.deepcopy(teacher))
    return teacher, student


def reference_kd_loss(
    student_logits: torch.Tensor, teacher_logits: torch.Tensor, temperature: float, loss_type: str, reduction: str
) -> torch.Tensor:
    """Distillation loss written out from its definition, independently of `quark.torch.training.losses`."""
    log_p_s = F.log_softmax(student_logits / temperature, dim=-1)
    log_p_t = F.log_softmax(teacher_logits / temperature, dim=-1)
    p_s, p_t = log_p_s.exp(), log_p_t.exp()
    if loss_type == "kl":
        per_token = (p_t * (log_p_t - log_p_s)).sum(dim=-1)
    else:
        log_p_m = torch.log(0.5 * (p_t + p_s))
        per_token = 0.5 * (p_t * (log_p_t - log_p_m)).sum(dim=-1) + 0.5 * (p_s * (log_p_s - log_p_m)).sum(dim=-1)

    if reduction == "token":
        loss = per_token.mean()
    else:
        loss = per_token.sum() / per_token.shape[0]
    return loss * temperature**2


def kl_teacher_student(teacher: nn.Module, student: nn.Module, batch: dict) -> float:
    with torch.no_grad():
        return reference_kd_loss(student(**batch).logits, teacher(**batch).logits, 1.0, "kl", "token").item()


@pytest.mark.parametrize(
    "loss, loss_type, kd_reduction",
    [(KDLoss.KL, "kl", "token"), (KDLoss.KL_BATCHMEAN, "kl", "batchmean"), (KDLoss.JSD, "jsd", "token")],
)
def test_builtin_loss_matches_definition(loss: KDLoss, loss_type: str, kd_reduction: str):
    # The built-in losses compute the definition of `reference_kd_loss` with other ops (`F.kl_div` on probabilities,
    # and an epsilon in the JSD logarithm), so they are only equal up to float rounding.
    temperature = 2.0
    generator = torch.Generator().manual_seed(0)
    student_logits = torch.randn(4, 8, 64, generator=generator)
    teacher_logits = torch.randn(4, 8, 64, generator=generator)

    value = loss.build(temperature)(CausalLMOutput(logits=student_logits), CausalLMOutput(logits=teacher_logits), {})

    expected = reference_kd_loss(student_logits, teacher_logits, temperature, loss_type, kd_reduction)
    torch.testing.assert_close(value, expected, atol=1e-6, rtol=1e-5)


@pytest.mark.parametrize(
    "loss, kd_alpha", [(KDLoss.KL, 1.0), (KDLoss.KL_BATCHMEAN, 1.0), (KDLoss.JSD, 1.0), (KDLoss.KL, 0.3)]
)
def test_qad_step_matches_reference(loss: KDLoss, kd_alpha: float):
    # One `QADTrainer` step gives exactly the same gradients and updated weights as a plain PyTorch SGD step on the
    # loss `kd_alpha * kd_loss + (1 - kd_alpha) * model_loss`.
    temperature = 2.0
    train_data = get_dummy_train_data(n_samples=4)
    teacher, student = get_teacher_and_student()
    initial_student = copy.deepcopy(student)
    reference_student = copy.deepcopy(student)

    kd_loss_fn = loss.build(temperature)

    def reference_loss_fn(model: nn.Module, batch: dict) -> torch.Tensor:
        with torch.no_grad():
            teacher_outputs = teacher(x=batch["x"])
        outputs = model(**batch)
        return kd_alpha * kd_loss_fn(outputs, teacher_outputs, batch) + (1.0 - kd_alpha) * outputs.loss

    reference_grads = reference_sgd_step(
        reference_student, [default_data_collator(train_data)], reference_loss_fn, lr=0.1
    )

    capture = GradientCaptureCallback()
    with TemporaryDirectory() as tmpdir:
        trainer = QADTrainer(
            model=student,
            teacher_model=teacher,
            temperature=temperature,
            loss_fn=loss,
            kd_alpha=kd_alpha,
            args=get_sgd_training_args(tmpdir, steps=1, lr=0.1, batch_size=4),
            train_dataset=train_data,
            data_collator=default_data_collator,
            callbacks=[capture],
        )
        trainer.train()

    assert len(capture.grads) == 1
    assert_same_step(student, reference_student, initial_student, capture.grads[0], reference_grads)


def test_custom_loss_fn():
    # A callable `loss_fn` receives the full student and teacher outputs and the batch, labels included.
    train_data = get_dummy_train_data(n_samples=4)
    teacher, student = get_teacher_and_student()
    initial_student = copy.deepcopy(student)
    reference_student = copy.deepcopy(student)

    class EvenLabelMSELoss(QADLoss):
        # Logit MSE on the tokens whose label is even, an arbitrary loss that uses all three arguments.
        def __call__(self, student_outputs, teacher_outputs, inputs) -> torch.Tensor:
            assert not teacher_outputs.logits.requires_grad
            assert "labels" in inputs
            mask = (inputs["labels"] % 2 == 0).unsqueeze(-1)
            return ((student_outputs.logits - teacher_outputs.logits) ** 2 * mask).mean()

    loss_fn = EvenLabelMSELoss()

    def reference_loss_fn(model: nn.Module, batch: dict) -> torch.Tensor:
        with torch.no_grad():
            teacher_outputs = teacher(x=batch["x"])
        return loss_fn(model(x=batch["x"]), teacher_outputs, batch)

    reference_grads = reference_sgd_step(
        reference_student, [default_data_collator(train_data)], reference_loss_fn, lr=0.1
    )

    capture = GradientCaptureCallback()
    with TemporaryDirectory() as tmpdir:
        trainer = QADTrainer(
            model=student,
            teacher_model=teacher,
            loss_fn=loss_fn,
            args=get_sgd_training_args(tmpdir, steps=1, lr=0.1, batch_size=4),
            train_dataset=train_data,
            data_collator=default_data_collator,
            callbacks=[capture],
        )
        trainer.train()

    assert_same_step(student, reference_student, initial_student, capture.grads[0], reference_grads)


def test_qad_training():
    train_data = get_dummy_train_data(n_samples=4)
    batch = default_data_collator(train_data)
    teacher, student = get_teacher_and_student()
    teacher_weights = {name: param.clone() for name, param in teacher.named_parameters()}

    notrain_kl = kl_teacher_student(teacher, student, batch)

    with TemporaryDirectory() as tmpdir:
        trainer = QADTrainer(
            model=student,
            teacher_model=teacher,
            args=get_sgd_training_args(tmpdir, steps=20, lr=1.0, batch_size=4),
            train_dataset=train_data,
            data_collator=default_data_collator,
        )

        # Make sure QDQ is enabled during training.
        for module in student.modules():
            if isinstance(module, FakeQuantizeBase):
                assert module.is_fake_quant_enabled

        trainer.train()

    student.eval()
    train_kl = kl_teacher_student(teacher, student, batch)
    assert train_kl < notrain_kl * 0.5

    # The teacher is frozen, not trained and not a submodule of the student.
    assert not teacher.training
    for name, param in teacher.named_parameters():
        assert not param.requires_grad
        assert param.grad is None
        assert torch.equal(param, teacher_weights[name])
    assert all(module is not teacher for module in student.modules())


def test_only_compute_loss_is_overridden():
    trainer_methods = {name for name in vars(Trainer) if callable(getattr(Trainer, name))}
    assert set(vars(QATTrainer)) & trainer_methods == {"__init__"}
    assert set(vars(QADTrainer)) & trainer_methods == {"__init__", "compute_loss"}


@pytest.mark.parametrize("loss", [KDLoss.KL, KDLoss.JSD])
def test_gradient_accumulation(loss: KDLoss):
    # One step with 2 accumulated batches of 1 is the same as a plain PyTorch SGD step that accumulates the gradients
    # of the two batches, each loss divided by 2.
    train_data = get_dummy_train_data(n_samples=2)
    teacher, student = get_teacher_and_student()
    initial_student = copy.deepcopy(student)
    reference_student = copy.deepcopy(student)

    kd_loss_fn = loss.build()

    def reference_loss_fn(model: nn.Module, batch: dict) -> torch.Tensor:
        with torch.no_grad():
            teacher_outputs = teacher(x=batch["x"])
        return kd_loss_fn(model(x=batch["x"]), teacher_outputs, batch)

    reference_grads = reference_sgd_step(
        reference_student, [default_data_collator([sample]) for sample in train_data], reference_loss_fn, lr=1.0
    )

    capture = GradientCaptureCallback()
    with TemporaryDirectory() as tmpdir:
        trainer = QADTrainer(
            model=student,
            teacher_model=teacher,
            loss_fn=loss,
            args=get_sgd_training_args(tmpdir, steps=1, lr=1.0, batch_size=1, grad_accum=2),
            train_dataset=train_data,
            data_collator=default_data_collator,
            callbacks=[capture],
        )
        trainer.train()

    assert len(capture.grads) == 1
    assert_same_step(student, reference_student, initial_student, capture.grads[0], reference_grads)


def test_batchmean_matches_sgd_step():
    # `KDLoss.KL_BATCHMEAN` (the removed legacy `QADTrainer`'s reduction) gives exactly the step of a plain
    # PyTorch SGD step on the batchmean KL.
    temperature = 2.0
    train_data = get_dummy_train_data(n_samples=4)
    teacher, student = get_teacher_and_student()
    initial_student = copy.deepcopy(student)
    reference_student = copy.deepcopy(student)

    kd_loss_fn = KDLoss.KL_BATCHMEAN.build(temperature)

    def reference_loss_fn(model: nn.Module, batch: dict) -> torch.Tensor:
        with torch.no_grad():
            teacher_outputs = teacher(x=batch["x"])
        return kd_loss_fn(model(**batch), teacher_outputs, batch)

    reference_grads = reference_sgd_step(
        reference_student, [default_data_collator(train_data)], reference_loss_fn, lr=0.1
    )

    capture = GradientCaptureCallback()
    with TemporaryDirectory() as tmpdir:
        QADTrainer(
            model=student,
            teacher_model=teacher,
            temperature=temperature,
            loss_fn=KDLoss.KL_BATCHMEAN,
            args=get_sgd_training_args(tmpdir, steps=1, lr=0.1, batch_size=4),
            train_dataset=train_data,
            data_collator=default_data_collator,
            callbacks=[capture],
        ).train()

    assert len(capture.grads) == 1
    assert_same_step(student, reference_student, initial_student, capture.grads[0], reference_grads)


def test_invalid_arguments():
    teacher, student = get_teacher_and_student()
    with TemporaryDirectory() as tmpdir:
        args = get_sgd_training_args(tmpdir)
        with pytest.raises(ValueError, match="loss_fn"):
            QADTrainer(model=student, teacher_model=teacher, loss_fn="mse", args=args)
        with pytest.raises(TypeError, match="loss_fn"):
            QADTrainer(model=student, teacher_model=teacher, loss_fn=1, args=args)
        with pytest.raises(ValueError, match="temperature"):
            QADTrainer(model=student, teacher_model=teacher, loss_fn=KLDivergenceLoss(), temperature=2.0, args=args)
        with pytest.raises(TypeError, match="QADLoss"):
            # A plain function does not implement the `QADLoss` contract.
            QADTrainer(model=student, teacher_model=teacher, loss_fn=lambda s, t, i: s.loss, args=args)
        with pytest.raises(ValueError, match="KLDReduction"):
            KLDivergenceLoss(reduction="sum")
        with pytest.raises(ValueError, match="kd_alpha"):
            QADTrainer(model=student, teacher_model=teacher, kd_alpha=1.5, args=args)
        with pytest.raises(TypeError, match="positional"):
            QADTrainer(student, teacher_model=teacher, args=args)


def test_arguments_match_qat_trainer():
    # `QADTrainer` repeats the arguments of `QATTrainer` (those of `transformers.Trainer`) after its own.
    qat_params = list(inspect.signature(QATTrainer.__init__).parameters.values())[1:]
    params = list(inspect.signature(QADTrainer.__init__).parameters.values())[1:]
    assert [p.name for p in params[:4]] == ["teacher_model", "loss_fn", "temperature", "kd_alpha"]
    assert [(p.name, p.default, p.kind) for p in params[4:]] == [(p.name, p.default, p.kind) for p in qat_params]


def test_sum_loss_wraps_the_legacy_losses():
    from quark.torch.algorithm.qad_trainer import kd_attention_loss, kd_hidden_loss, kd_jsd_loss
    from quark.torch.training import AttentionLoss, HiddenStateLoss, SumLoss

    torch.manual_seed(0)
    student = {"logits": torch.randn(2, 5, 7), "hidden_states": (torch.randn(2, 5, 3),) * 2}
    teacher = {"logits": torch.randn(2, 5, 7), "hidden_states": (torch.randn(2, 5, 3),) * 2}
    student["attentions"] = (torch.randn(2, 1, 5, 5).softmax(-1),)
    teacher["attentions"] = (torch.randn(2, 1, 5, 5).softmax(-1),)
    loss = SumLoss((1.0, KDLoss.JSD.build(2.0)), (0.5, HiddenStateLoss()), (0.25, AttentionLoss()))

    assert dict(loss.model_kwargs) == {"output_hidden_states": True, "output_attentions": True}
    expected = (
        kd_jsd_loss(student["logits"], teacher["logits"], 2.0)
        + 0.5 * kd_hidden_loss(student["hidden_states"], teacher["hidden_states"])
        + 0.25 * kd_attention_loss(student["attentions"], teacher["attentions"])
    )
    torch.testing.assert_close(loss(student, teacher, {}), expected)


class MarkerTokenizer:
    def encode(self, text: str, add_special_tokens: bool = True) -> list[int]:
        return [9]


@pytest.mark.parametrize("kd_loss_type", ["kl", "jsd"])
@pytest.mark.parametrize(
    "input_ids, active",
    [
        # The first sequence is masked up to and including the marker, the second has no marker.
        ([[1, 9, 2, 3, 4], [1, 2, 3, 4, 5]], [[0, 0, 1, 1, 1], [1, 1, 1, 1, 1]]),
        # No sequence has the marker: nothing is masked.
        ([[1, 2, 3, 4, 5], [5, 4, 3, 2, 1]], [[1] * 5, [1] * 5]),
        # The last occurrence of the marker counts.
        ([[9, 2, 9, 3, 4], [1, 2, 3, 4, 5]], [[0, 0, 0, 1, 1], [1] * 5]),
    ],
)
def test_completion_masked_loss(kd_loss_type: str, input_ids: list, active: list):
    from quark.torch.training import CompletionMaskedLoss

    torch.manual_seed(0)
    student = CausalLMOutput(logits=torch.randn(2, 5, 7))
    teacher = CausalLMOutput(logits=torch.randn(2, 5, 7))
    inputs = {"input_ids": torch.tensor(input_ids)}
    loss = CompletionMaskedLoss(KDLoss(kd_loss_type).build(2.0), MarkerTokenizer())

    # Mean over the completion tokens of the per-token loss, written out from its definition.
    active_mask = torch.tensor(active, dtype=torch.bool)
    expected = reference_kd_loss(student.logits[active_mask], teacher.logits[active_mask], 2.0, kd_loss_type, "token")
    torch.testing.assert_close(loss(student, teacher, inputs), expected, atol=1e-6, rtol=1e-5)


@pytest.mark.parametrize("kd_loss_type", ["kl", "jsd"])
def test_completion_masked_loss_without_completion_tokens(kd_loss_type: str):
    from quark.torch.training import CompletionMaskedLoss

    torch.manual_seed(0)
    student_logits = torch.randn(2, 5, 7, requires_grad=True)
    student, teacher = CausalLMOutput(logits=student_logits), CausalLMOutput(logits=torch.randn(2, 5, 7))
    # The marker ends both sequences: every token is masked.
    inputs = {"input_ids": torch.tensor([[1, 2, 3, 4, 9], [5, 6, 7, 8, 9]])}
    loss = CompletionMaskedLoss(KDLoss(kd_loss_type).build(2.0), MarkerTokenizer())(student, teacher, inputs)

    assert loss.item() == 0.0
    # A zero connected to the graph, so that backward and the optimizer step still work.
    loss.backward()
    assert torch.count_nonzero(student_logits.grad) == 0


def get_tiny_llama(num_layers: int = 2) -> "nn.Module":
    from transformers import LlamaConfig, LlamaForCausalLM

    config = LlamaConfig(
        vocab_size=64,
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=num_layers,
        num_attention_heads=2,
        num_key_value_heads=2,
        max_position_embeddings=32,
        attn_implementation="eager",
    )
    torch.manual_seed(0)
    return LlamaForCausalLM(config).eval()


def get_llama_teacher_and_student() -> tuple[nn.Module, nn.Module]:
    teacher = get_tiny_llama()
    student = ModelQuantizer(get_quant_config()).quantize_model(copy.deepcopy(teacher))
    return teacher, student


def get_llama_train_data(n_samples: int, seq_len: int = 8) -> list[dict]:
    generator = torch.Generator().manual_seed(0)
    samples = []
    for _ in range(n_samples):
        input_ids = torch.randint(1, 64, (seq_len,), generator=generator)
        samples.append({"input_ids": input_ids, "labels": input_ids.clone()})
    return samples


class ForwardKwargsRecorder:
    """Records the keyword arguments of every forward of a module."""

    def __init__(self, module: nn.Module) -> None:
        self.calls: list[dict] = []
        module.register_forward_pre_hook(lambda mod, args, kwargs: self.calls.append(dict(kwargs)), with_kwargs=True)


@pytest.mark.parametrize("kd_alpha", [1.0, 0.5])
@pytest.mark.parametrize(
    "loss, key, attr",
    [("hidden", "output_hidden_states", "hidden_states"), ("attention", "output_attentions", "attentions")],
)
def test_intermediate_losses_train_a_llama(loss: str, key: str, attr: str, kd_alpha: float):
    # `QADTrainer` forwards `loss_fn.model_kwargs` to both the teacher and the student, and the loss reads the
    # hidden states / attention maps that they return. The student's own loss is only computed with `kd_alpha < 1`.
    from quark.torch.training import AttentionLoss, HiddenStateLoss

    loss_fn = HiddenStateLoss() if loss == "hidden" else AttentionLoss()
    teacher, student = get_llama_teacher_and_student()
    initial_weights = {name: param.detach().clone() for name, param in student.named_parameters()}
    teacher_calls, student_calls = ForwardKwargsRecorder(teacher), ForwardKwargsRecorder(student)

    with TemporaryDirectory() as tmpdir:
        trainer = QADTrainer(
            model=student,
            teacher_model=teacher,
            loss_fn=loss_fn,
            kd_alpha=kd_alpha,
            args=get_sgd_training_args(tmpdir, steps=2, lr=0.1, batch_size=2),
            train_dataset=get_llama_train_data(4),
            data_collator=default_data_collator,
        )
        trainer.train()

    assert len(teacher_calls.calls) == len(student_calls.calls) == 2
    for call in teacher_calls.calls + student_calls.calls:
        assert call[key] is True
    assert all("labels" not in call for call in teacher_calls.calls)
    assert all(("labels" in call) == (kd_alpha < 1.0) for call in student_calls.calls)

    losses = [log["loss"] for log in trainer.state.log_history if "loss" in log]
    assert len(losses) == 2 and all(torch.isfinite(torch.tensor(value)) and value > 0 for value in losses)
    assert any(not torch.equal(param, initial_weights[name]) for name, param in student.named_parameters())
    # The teacher stays untouched.
    assert all(not param.requires_grad and param.grad is None for param in teacher.parameters())


def test_completion_masked_loss_matches_sgd_step_on_a_llama():
    # `CompletionMaskedLoss` in `QADTrainer` gives exactly the step of a plain PyTorch SGD step on the KD loss of the
    # completion tokens.
    from quark.torch.training import CompletionMaskedLoss

    train_data = get_llama_train_data(n_samples=2)
    train_data[0]["input_ids"][3] = 9  # The first sequence has the marker, the second one has none.
    train_data[1]["input_ids"][train_data[1]["input_ids"] == 9] = 10
    teacher, student = get_llama_teacher_and_student()
    initial_student = copy.deepcopy(student)
    reference_student = copy.deepcopy(student)
    loss_fn = CompletionMaskedLoss(KDLoss.JSD.build(2.0), MarkerTokenizer())

    def reference_loss_fn(model: nn.Module, batch: dict) -> torch.Tensor:
        with torch.no_grad():
            teacher_logits = teacher(input_ids=batch["input_ids"]).logits
        student_logits = model(input_ids=batch["input_ids"]).logits
        active = torch.ones_like(batch["input_ids"], dtype=torch.bool)
        for row, ids in enumerate(batch["input_ids"]):
            marker = (ids == 9).nonzero()
            if len(marker):
                active[row, : marker[-1, 0] + 1] = False
        return reference_kd_loss(student_logits[active], teacher_logits[active], 2.0, "jsd", "token")

    reference_grads = reference_sgd_step(
        reference_student, [default_data_collator(train_data)], reference_loss_fn, lr=0.1
    )

    capture = GradientCaptureCallback()
    with TemporaryDirectory() as tmpdir:
        QADTrainer(
            model=student,
            teacher_model=teacher,
            loss_fn=loss_fn,
            args=get_sgd_training_args(tmpdir, steps=1, lr=0.1, batch_size=2),
            train_dataset=train_data,
            data_collator=default_data_collator,
            callbacks=[capture],
        ).train()

    # The reference loss is written with other ops, so the step is only equal up to float rounding.
    assert set(capture.grads[0]) == set(reference_grads)
    for name, grad in reference_grads.items():
        torch.testing.assert_close(capture.grads[0][name], grad, atol=1e-6, rtol=1e-4)
    initial_params, reference_params = (
        dict(initial_student.named_parameters()),
        dict(reference_student.named_parameters()),
    )
    for name, param in student.named_parameters():
        torch.testing.assert_close(param, reference_params[name], atol=1e-6, rtol=1e-4)
    assert any(not torch.equal(param, initial_params[name]) for name, param in student.named_parameters())


def test_on_policy_loss_trains_a_llama():
    # The student samples with `generate` during the step and the on-policy loss is added to the off-policy one.
    from quark.torch.training import OnPolicyLoss, SumLoss

    teacher, student = get_llama_teacher_and_student()
    on_policy = OnPolicyLoss(
        KDLoss.JSD.build(), student, teacher, every=1, alpha=1.0, prompt_len=4, max_gen_len=4, pad_token_id=0
    )

    with TemporaryDirectory() as tmpdir:
        trainer = QADTrainer(
            model=student,
            teacher_model=teacher,
            loss_fn=SumLoss((1.0, KDLoss.KL.build()), (0.5, on_policy)),
            args=get_sgd_training_args(tmpdir, steps=2, lr=0.1, batch_size=2),
            train_dataset=get_llama_train_data(4),
            data_collator=default_data_collator,
        )
        trainer.train()

    assert on_policy.calls == 2
    losses = [log["loss"] for log in trainer.state.log_history if "loss" in log]
    assert len(losses) == 2 and all(torch.isfinite(torch.tensor(value)) for value in losses)


def test_on_policy_loss_schedule(monkeypatch: pytest.MonkeyPatch):
    from quark.torch.algorithm.qad_trainer import losses
    from quark.torch.training import OnPolicyLoss

    def on_policy_kd_step(*args, kd_loss_fn, **kwargs):
        # The KL of equal logits is 0.
        return kd_loss_fn(torch.zeros(1, 2, 3), torch.zeros(1, 2, 3), 1.0) + 1.0, None

    monkeypatch.setattr(losses, "on_policy_kd_step", on_policy_kd_step)
    loss = OnPolicyLoss(KDLoss.KL.build(), nn.Identity(), nn.Identity(), every=2, alpha=0.5, ramp_calls=4)
    outputs, inputs = {"logits": torch.zeros(1, 2, 3)}, {"input_ids": torch.zeros(1, 2, dtype=torch.long)}

    assert [loss(outputs, outputs, inputs).item() for _ in range(6)] == [0.0, 0.25, 0.0, 0.5, 0.0, 0.5]
    # Evaluation does not advance the schedule.
    with torch.no_grad():
        assert loss(outputs, outputs, inputs).item() == 0.0
    assert loss.calls == 6
