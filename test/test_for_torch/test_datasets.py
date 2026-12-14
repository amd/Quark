#
# Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
#
"""CPU unit tests for ``quark.torch.datasets``.

``_hub.load_dataset`` is monkeypatched throughout, so no network access is needed.
"""

import json
import random

import pytest
import torch

from quark.torch.datasets import (
    Cap,
    FewShot,
    HFSource,
    JsonlSource,
    MixtureDataset,
    NormalizeMath,
    PackedDataset,
    Pile,
    SlimPajama,
    Task,
    TaskRegistry,
    WikiText,
    _hub,
    tasks,
)
from quark.torch.datasets.builtin_tasks.math import GSM8K, GSM8KShort
from quark.torch.datasets.builtin_tasks.reasoning import normalize_reasoning_answer
from quark.torch.datasets.packed import pool_texts
from quark.torch.datasets.transforms import extract_final_number, normalize_math_answer


class _FakeHFDataset(list):
    """The slice of the HF ``datasets.Dataset`` API the package uses: iteration, ``len``, columns, ``select``."""

    def __getitem__(self, key):
        if isinstance(key, str):
            return [row[key] for row in self]
        return super().__getitem__(key)

    def select(self, indices):
        return _FakeHFDataset(super(_FakeHFDataset, self).__getitem__(i) for i in indices)


class _CharTokenizer:
    """One token per character, so packing arithmetic is easy to predict."""

    def __call__(self, text, return_attention_mask=False, return_tensors="pt"):
        return {"input_ids": torch.tensor([[ord(c) for c in text]], dtype=torch.long)}


TOK = _CharTokenizer()

ROWS = {
    "allenai/ai2_arc": [{"question": "q", "choices": {"label": ["A", "B"], "text": ["x", "y"]}, "answerKey": "B"}],
    "openai/gsm8k": [{"question": f"q{i}", "answer": f"step {i}\n#### {i}"} for i in range(10)],
    "ChilleD/SVAMP": [{"Body": "b", "Question": "q", "Equation": "1+1", "Answer": "2"}],
    "google/boolq": [{"passage": "p", "question": "q", "answer": True}],
    "mit-han-lab/pile-val-backup": [{"text": "pile " * 20} for _ in range(10)],
    "DKYoon/SlimPajama-6B": [{"text": "pajama " * 20} for _ in range(5)],
}


@pytest.fixture
def fake_hub(monkeypatch):
    calls = []

    def load_dataset(path, config=None, split=None, streaming=False):
        calls.append((path, config, split, streaming))
        if path == "wikitext":
            return _FakeHFDataset([{"text": f"{split} text " * 10} for _ in range(4)])
        if path not in ROWS:
            raise ConnectionError(f"offline: {path}")
        rows = _FakeHFDataset(ROWS[path])
        return iter(rows) if streaming else rows

    monkeypatch.setattr(_hub, "load_dataset", load_dataset)
    return calls


# --------------------------------------------------------------------------- #
# Built-in task formatters
# --------------------------------------------------------------------------- #
def test_multiple_choice_formatters():
    lettered = {"label": ["A", "B", "C"], "text": ["x", "y", "z"]}
    assert tasks["arc"].format([{"question": "q", "choices": lettered, "answerKey": "B"}]) == [
        "Question: q\nA. x\nB. y\nC. z\nAnswer: B. y\n"
    ]
    assert tasks["openbookqa"].format([{"question_stem": "q", "choices": lettered, "answerKey": "A"}])
    assert (
        "Answer: A. x" in tasks["commonsenseqa"].format([{"question": "q", "choices": lettered, "answerKey": "A"}])[0]
    )
    hs = tasks["hellaswag"].format([{"ctx": "c", "label": "1", "endings": ["e0", "e1"]}])
    assert hs[0] == "c e1" and hs[1].endswith("Best completion: 2. e1\n")
    assert tasks["hellaswag"].format([{"ctx": "c", "label": "", "endings": ["e0"]}])[0] == "c e0"
    swag = {"sent1": "a", "sent2": "b ", "ending0": "0", "ending1": "1", "ending2": "2", "ending3": "3", "label": 2}
    assert tasks["swag"].format([swag])[0] == "a b 2"
    assert tasks["winogrande"].format([{"sentence": "a _ b", "option1": "o1", "option2": "o2", "answer": "2"}])[0] == (
        "a o2 b"
    )
    assert len(tasks["piqa"].format([{"goal": "g", "sol1": "s1", "sol2": "s2", "label": 0}])) == 2
    siqa = {"context": "c", "question": "q", "answerA": "a", "answerB": "b", "answerC": "cc", "label": "2"}
    assert tasks["siqa"].format([siqa])[0].endswith("Answer: b\n")
    copa = {"premise": "p", "choice1": "c1", "choice2": "c2", "question": "cause", "label": 1}
    assert tasks["copa"].format([copa])[1] == "p The cause is: c2"
    assert tasks["copa_sg"].format([copa])
    mmlu = {"question": "q", "choices": ["a", "b", "c", "d"], "answer": 2}
    assert tasks["mmlu"].format([mmlu])[0].startswith("Subject: general\n")
    race = {"article": "a" * 600, "question": "q", "options": ["o0", "o1", "o2", "o3"], "answer": "B"}
    assert "a" * 501 not in tasks["race"].format([race])[0]
    qasc = {"question": "q", "choices": {"label": ["A"], "text": ["x"]}, "answerKey": "A", "fact1": "f1", "fact2": ""}
    assert tasks["qasc"].format([qasc])[0].startswith("Question: q\n")


def test_superglue_and_knowledge_formatters():
    assert len(tasks["boolq"].format([{"passage": "p", "question": "q", "answer": False}])) == 2
    assert tasks["rte"].format([{"premise": "p", "hypothesis": "h", "label": 0}])[0].endswith("hypothesis? Yes\n")
    assert "Relation: neutral" in tasks["cb"].format([{"premise": "p", "hypothesis": "h", "label": 2}])[0]
    assert tasks["multirc"].format([{"paragraph": "p", "question": "q", "answer": "a", "label": 1}])
    assert tasks["record"].format([{"passage": "p", "query": "@placeholder x", "answers": ["ans"]}]) == [
        "Passage: p\nQuery: ans x\n"
    ]
    assert tasks["record"].format([{"passage": "p", "query": "q", "answers": []}]) == []
    assert tasks["wic"].format([{"word": "w", "sentence1": "s1", "sentence2": "s2", "label": 1}])
    assert len(tasks["sciq"].format([{"question": "q", "correct_answer": "a", "support": "s"}])) == 2
    trivia = tasks["triviaqa"].format(
        [{"question": "q", "answer": {"aliases": ["al"]}}, {"question": "q", "answer": {}}]
    )
    assert trivia == ["Question: q\nAnswer: al\n"]
    assert tasks["slimpajama"].format([{"text": "x" * 200}, {"text": "short"}]) == ["x" * 200]


def test_math_formatters():
    gsm = [{"question": "q", "answer": "steps #### 42"}]
    assert GSM8K().format(gsm) == ["Question: q\nAnswer: steps #### 42\n"]
    assert GSM8KShort().format(gsm) == ["Question: q\nAnswer: The answer is 42.\n"]
    assert GSM8K(include_cot=False).format([{"question": "q", "answer": "x"}])[0].endswith("The answer is x.\n")
    assert tasks["aqua_rat"].format([{"question": "q", "options": ["A)1"], "rationale": "r", "correct": "A"}])
    assert "Solution: 1+1 = 2" in tasks["svamp"].format(ROWS["ChilleD/SVAMP"])[0]
    assert tasks["metamathqa"].format([{"query": "q", "response": "r"}]) == ["Question: q\nAnswer: r\n"]
    assert tasks["mathinstruct"].format([{"instruction": "i", "output": "o"}]) == ["Question: i\nAnswer: o\n"]
    assert tasks["orcamath"].format([{"question": "q", "answer": "a"}]) == ["Question: q\nAnswer: a\n"]


def test_max_examples():
    assert (
        type(tasks["orcamath"])(max_examples=2).format([{"question": "q", "answer": "a"}] * 5)
        == ["Question: q\nAnswer: a\n"] * 2
    )
    for name in ("race", "record", "triviaqa", "slimpajama", "aqua_rat", "metamathqa", "mathinstruct", "openthoughts"):
        assert type(tasks[name])(max_examples=0).format([{}]) == [], name


def test_openthoughts_and_reasoning_answer():
    ot = tasks["openthoughts"]
    assert ot.format([{"conversations": [{"value": "u"}, {"value": "sol \\boxed{5}"}]}]) == [
        "Question: u\nAnswer: sol\n#### 5\n"
    ]
    assert ot.format([{"conversations": [{"value": "only"}]}]) == []
    assert ot.format([{"conversations": [{"value": ""}, {"value": ""}]}]) == []
    assert normalize_reasoning_answer("y" * 500 + "\\boxed{7}", max_chars=50) == "y" * 50 + "\n#### 7"
    assert normalize_reasoning_answer("z" * 100, max_chars=10) == "z" * 10
    assert normalize_reasoning_answer("short") == "short"


def test_jsonl_trace_tasks(tmp_path, monkeypatch):
    lines = [
        json.dumps({"messages": [{"role": "user", "content": "u"}, {"role": "assistant", "content": "a \\boxed{3}"}]}),
        "",
        "{not json",
        json.dumps({"messages": [{"role": "user", "content": "u2"}, {"role": "assistant", "content": "a2"}]}),
        json.dumps({"messages": [{"role": "user", "content": "u3"}]}),
    ]
    (tmp_path / "qwq32b_reasoning_generated.jsonl").write_text("\n".join(lines))
    (tmp_path / "phi4_bf16_reasoning_traces.jsonl").write_text("\n".join(lines))
    monkeypatch.setenv("QUARK_ROOT", str(tmp_path))
    # reasoning_jsonl rewrites \boxed{} answers; the BF16 trace tasks keep the text as generated.
    assert tasks["reasoning_jsonl"].load_texts() == ["Question: u\nAnswer: a\n#### 3\n", "Question: u2\nAnswer: a2\n"]
    assert tasks["phi4_bf16_traces"].load_texts()[0] == "Question: u\nAnswer: a \\boxed{3}\n"
    # max_examples counts raw lines, blank and malformed ones included.
    assert len(type(tasks["phi4_bf16_traces"])(max_examples=3).load_texts()) == 1
    monkeypatch.delenv("QUARK_ROOT")
    with pytest.raises(FileNotFoundError, match="QUARK_ROOT"):
        tasks["phi4_bf16_traces"].load_texts()


# --------------------------------------------------------------------------- #
# Sources
# --------------------------------------------------------------------------- #
def test_hf_source(fake_hub):
    assert HFSource("openai/gsm8k", "main").load() is not None
    HFSource("google/boolq", split="validation").load()
    assert fake_hub == [("openai/gsm8k", "main", "train", False), ("google/boolq", None, "validation", False)]


def test_jsonl_source(tmp_path):
    p = tmp_path / "rows.jsonl"
    p.write_text('{"a": 1}\n\n{bad\n{"a": 2}\n{"a": 3}\n')
    assert JsonlSource(p).load() == [{"a": 1}, {"a": 2}, {"a": 3}]
    assert JsonlSource(p, max_lines=4).load() == [{"a": 1}, {"a": 2}]


# --------------------------------------------------------------------------- #
# Transforms
# --------------------------------------------------------------------------- #
class _Numbers(Task):
    name = "numbers"
    tags = frozenset({"test"})
    source = HFSource("unused")

    def __init__(self, n: int = 10) -> None:
        self.n = n

    def format(self, dataset):
        raise AssertionError("load_texts is overridden")

    def load_texts(self):
        return [f"t{i}" for i in range(self.n)]


def test_task_transform_keeps_identity():
    capped = Cap(_Numbers(), n=3, seed=0)
    assert isinstance(capped, Task)
    assert (capped.name, capped.tags, capped.source) == ("numbers", frozenset({"test"}), HFSource("unused"))
    assert "Cap" in repr(capped)


def test_cap():
    assert Cap(_Numbers(), n=20, seed=0).load_texts() == _Numbers().load_texts()
    capped = Cap(_Numbers(), n=4, seed=1).load_texts()
    assert len(capped) == 4 and set(capped) < set(_Numbers().load_texts())
    assert capped == Cap(_Numbers(), n=4, seed=1).load_texts()
    expected = _Numbers().load_texts()
    random.Random(1).shuffle(expected)
    assert capped == expected[:4]


def test_normalize_math():
    assert extract_final_number("result #### 1,234") == "1234"
    assert extract_final_number("The answer is $56") == "56"
    assert extract_final_number("2 + 2 = 4") == "4"
    assert extract_final_number("just 7 and 9 here") == "9"
    assert extract_final_number("no digits") is None
    assert normalize_math_answer("done #### 5\n") == "done #### 5\n"
    long = "x" * 3000 + " #### 9"
    assert normalize_math_answer(long, max_reasoning_chars=100) == "x" * 100 + "\n#### 9\n"
    assert normalize_math_answer("the value is 12", max_reasoning_chars=5) == "the v\n#### 12\n"
    assert normalize_math_answer("nothing here") == "nothing here"
    assert NormalizeMath(_Numbers(2)).load_texts() == ["t0\n#### 0\n", "t1\n#### 1\n"]


def test_few_shot():
    shots = FewShot(_Numbers(5), k=2, seed=0, sep="|").load_texts()
    assert len(shots) == 5
    for i, text in enumerate(shots):
        parts = text.split("|")
        assert len(parts) == 3 and parts[-1] == f"t{i}" and f"t{i}" not in parts[:-1]
    assert FewShot(_Numbers(2), k=2).load_texts() == ["t0", "t1"]


# --------------------------------------------------------------------------- #
# Registry and selection
# --------------------------------------------------------------------------- #
def test_builtin_registry():
    assert len(tasks) == 33
    assert "gsm8k" in tasks and "nope" not in tasks
    assert tasks.names("normalize_math") == [
        "svamp",
        "metamathqa",
        "mathinstruct",
        "orcamath",
        "openthoughts",
        "reasoning_jsonl",
        "gptoss_bf16_traces",
        "phi4_bf16_traces",
    ]
    for name in tasks:
        task = tasks[name]
        assert task.name == name and task.tags and task.label


def test_select():
    assert len(tasks.select("all")) == len(tasks.select("math", "ALL")) == 33
    # Names and tags combine; members come back in registration order regardless of the order asked for.
    assert [t.name for t in tasks.select("svamp", " ARC")] == [t.name for t in tasks.select("ARC", "svamp")]
    assert [t.name for t in tasks.select("math")] == tasks.names("math")
    assert {t.name for t in tasks.select("math", "boolq")} == {*tasks.names("math"), "boolq"}
    with pytest.raises(ValueError, match="nope"):
        tasks.select("arc", "nope")
    with pytest.raises(ValueError, match="No tasks selected"):
        tasks.select()
    with pytest.raises(ValueError, match="No tasks selected"):
        tasks.select("", " ")
    with pytest.raises(ValueError, match="separate arguments"):
        tasks.select("arc,boolq")
    with pytest.raises(KeyError):
        tasks["nope"]


def test_register():
    registry = TaskRegistry()
    registry.add(_Numbers)

    class Letters(_Numbers):
        name = "letters"
        tags = frozenset({"test", "alpha"})

    registry.add(Letters)
    assert list(registry) == ["numbers", "letters"]
    assert registry.names("alpha") == ["letters"]
    with pytest.raises(ValueError, match="already registered"):
        registry.add(Letters)

    class Nameless(_Numbers):
        name = ""

    with pytest.raises(ValueError, match="non-empty"):
        registry.add(Nameless)


def test_pool_texts(fake_hub):
    selected = tasks.select("arc", "boolq", "hellaswag")
    with pytest.raises(ConnectionError):
        pool_texts(selected)
    texts = pool_texts(selected, seed=0, skip_failed=True)
    assert sorted(texts) == sorted(tasks["arc"].load_texts() + tasks["boolq"].load_texts())
    # Any TextSource pools and caps, not only tasks.
    assert len(pool_texts([Pile(), GSM8K()], seed=0, max_per_task=3)) == 6


def test_pool_texts_shares_one_rng(fake_hub):
    """Caps draw from one RNG in source order, then the pool is shuffled with the same RNG."""
    rng = random.Random(5)
    gsm, short = GSM8K().load_texts(), GSM8KShort().load_texts()
    rng.shuffle(gsm)
    rng.shuffle(short)
    expected = gsm[:3] + short[:3]
    rng.shuffle(expected)
    assert pool_texts(tasks.select("gsm8k", "gsm8k_short"), seed=5, max_per_task=3) == expected


# --------------------------------------------------------------------------- #
# Packed datasets, corpora, mixtures
# --------------------------------------------------------------------------- #
def test_packed_dataset():
    ds = PackedDataset.from_texts(TOK, ["abcde", "fgh"], seq_len=4)
    # "abcde\n\nfgh" is 10 tokens -> two windows, tail dropped.
    assert len(ds) == 2 and ds.seq_len == 4
    item = ds[1]
    assert item["input_ids"].tolist() == [ord(c) for c in "e\n\nf"]
    assert torch.equal(item["input_ids"], item["labels"]) and item["labels"] is not item["input_ids"]
    assert len(PackedDataset.from_texts(TOK, ["abcde", "fgh"], seq_len=4, max_samples=1)) == 1
    assert len(PackedDataset.from_texts(TOK, ["abcde", "fgh"], seq_len=4, max_samples=0)) == 2


def test_from_source_and_sources(fake_hub):
    # One source packs in source order, no shuffling.
    single = PackedDataset.from_source(TOK, GSM8K(), 16, max_samples=3)
    assert torch.equal(single.input_ids, PackedDataset.from_texts(TOK, GSM8K().load_texts(), 16, 3).input_ids)

    ds = PackedDataset.from_sources(TOK, tasks.select("gsm8k", "svamp"), 16, seed=0, max_per_task=4)
    assert ds.seq_len == 16 and len(ds) > 0
    pooled = pool_texts(tasks.select("gsm8k", "svamp"), seed=0, max_per_task=4)
    assert torch.equal(ds.input_ids, PackedDataset.from_texts(TOK, pooled, 16).input_ids)


def test_corpora(fake_hub):
    assert len(Pile(max_raw=3).load_texts()) == 3
    assert len(Pile().load_texts()) == 10
    assert WikiText("validation").load_texts()[0].startswith("validation")
    assert len(PackedDataset.from_source(TOK, WikiText("train"), 8, max_samples=2)) == 2
    assert len(SlimPajama(max_raw=2).load_texts()) == 2
    assert ("DKYoon/SlimPajama-6B", None, "train", True) in fake_hub


def test_mixture_dataset():
    a = PackedDataset(torch.zeros(10, 4, dtype=torch.long))
    b = PackedDataset(torch.ones(100, 4, dtype=torch.long))
    mix = MixtureDataset([(a, 0.5), (b, 0.5)], seed=0)
    assert mix.counts == [10, 10] and len(mix) == 20 and int(mix.input_ids.sum()) == 10 * 4
    assert MixtureDataset([(a, 0.25), (b, 0.75)], seed=0).counts == [10, 30]
    # Non-anchor parts are capped at their own size.
    assert MixtureDataset([(a, 0.01), (b, 0.99)], seed=0).counts == [10, 100]
    assert len(MixtureDataset([(a, 1.0), (b, 1.0)], seed=0, max_samples=5)) == 5
    assert torch.equal(
        MixtureDataset([(a, 1), (b, 1)], seed=3).input_ids, MixtureDataset([(a, 1), (b, 1)], seed=3).input_ids
    )
    with pytest.raises(ValueError):
        MixtureDataset([])
    with pytest.raises(ValueError):
        MixtureDataset([(a, 0.0), (b, 1.0)])
    with pytest.raises(ValueError):
        MixtureDataset([(a, 1.0), (PackedDataset(torch.ones(3, 8, dtype=torch.long)), 1.0)])


def test_distillation(fake_hub):
    kwargs = dict(tasks=["gsm8k", "svamp", "hellaswag"], lm_ratio=0.25, max_per_task=5, seed=0, skip_failed=True)
    mix = MixtureDataset.for_distillation(TOK, 16, **kwargs)
    n_task, n_lm = mix.counts
    assert n_lm == min(int(n_task * 0.25 / 0.75), len(PackedDataset.from_source(TOK, Pile(30000), 16)))
    assert torch.equal(mix.input_ids, MixtureDataset.for_distillation(TOK, 16, **kwargs).input_ids)

    normalized = [NormalizeMath(t) for t in tasks.select("gsm8k")]
    with_pajama = MixtureDataset.for_distillation(
        TOK, 16, tasks=normalized, corpora=[Pile(max_raw=2), SlimPajama(max_raw=2)], lm_ratio=0.9, seed=1, max_samples=3
    )
    assert len(with_pajama) == 3
    # A failing task raises unless skip_failed is set.
    with pytest.raises(ConnectionError):
        MixtureDataset.for_distillation(TOK, 16, tasks=["hellaswag"])
    with pytest.raises(TypeError, match="not the string"):
        MixtureDataset.for_distillation(TOK, 16, tasks="gsm8k,svamp")
    with pytest.raises(TypeError, match="not a mix"):
        MixtureDataset.for_distillation(TOK, 16, tasks=["gsm8k", GSM8K()])
