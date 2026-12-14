# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
"""End to end: a tiny real evaluation per backend through `quark-eval run`.

Each case builds its backend's venv from the lock, really runs the evaluator, and parses its
output. Scores are meaningless (tiny random model): a case passes when its run completes with
metrics for the expected tasks; then `quark-eval envs list` must show the venv it built as
current, and `quark-eval envs clean` must remove it. quark-eval's own CI runs every case as its own job
(.github/workflows/e2e-weekly.yml in quark-eval's repository) on its runners: Linux machines with AMD GPUs
(the ROCm runners, whose Docker is rootless) or NVIDIA GPUs (the CUDA runners), and Windows ones. Locally,
run one with `pytest "tests/e2e/test_e2e_backends.py::test_backend[<case>]"`.

Every case also goes through `-O`: the YAML points output_dir at a decoy and `-O` sets the
real one, the lm-eval cases override a backend arg, and the effective-config snapshot must
record both and re-run to the same commands. Each case then runs once more from Python
(`EvalRequest.load(config, overrides={...})`, `Evaluator().run`), which must complete like the
command line's run and record its overrides as made from Python.

Skipped unless QUARK_EVAL_E2E_MODEL is set (a model path or HF id). Served cases also need
QUARK_EVAL_E2E_URL, the /v1 root of an OpenAI-compatible server serving that model under that
name, and QUARK_EVAL_E2E_API_KEY when that server requires a key. A served case runs once per way
its service can name that server (``Variant``: a base URL, a full route, a chat model, ...), each
in its own subdirectory, so every URL form the backend accepts is run for real. ONNX cases need
QUARK_EVAL_E2E_ONNX, a Model Builder export of that model, and run on QUARK_EVAL_E2E_ONNX_PROVIDER
(default cpu, on the cpu build whatever the machine has). The subprocess case (a server quark-eval
starts from the venv it builds from the vLLM lock, about 20 GB) runs on a GPU machine with
QUARK_EVAL_VLLM_PYTHON unset, and gives the server QUARK_EVAL_E2E_GPUS as the docker cases do.
Docker cases (a server quark-eval
starts in a container) need QUARK_EVAL_E2E_DOCKER_IMAGE, an image with vLLM, and run where the
docker CLI reaches a daemon (on the host, not in a container); they give the server
QUARK_EVAL_E2E_GPUS (else 0) as runtime.gpus, which counts among the GPUs the test sees (after any
HIP_/CUDA_VISIBLE_DEVICES it inherits), add QUARK_EVAL_E2E_DOCKER_ARGS
(shell words) to `docker run`, its `--label` options, and QUARK_EVAL_E2E_LABELS (`key=value`
words), as `containers.labels`. The Stage 1 frontier preset's case (``sandbox``: EvalScope grades SciCode-Verified
in Docker sandboxes on the runner's own daemon, so it needs what the docker cases need, plus ModelScope, Hugging
Face and PyPI) also needs QUARK_EVAL_E2E_SCICODE_CACHE and QUARK_EVAL_E2E_SCICODE_REVISION, which
tests/e2e/scicode_preflight.py prepares; it runs several workloads, one result per workload, and leaves out
AA-LCR's and MMMU-Pro's (``not_run``), which are in its YAML but need a long-context model and a judge, and a
vision model, CI does not have. With
QUARK_EVAL_ACCELERATOR set, the other backends' venvs must be that accelerator's. Outputs go to
QUARK_EVAL_E2E_OUT if set.

The Harbor cases need a Docker daemon (Harbor starts each trial's containers), not a GPU, except
the server of harbor_docker and harbor_mini_docker. Their agent solves tests/e2e/harbor_dataset/hello:
the oracle, or an agent against tests/e2e/scripted_openai_server.py, which the test starts and which
answers with the solution, so each must score 1.0; harbor_docker (Terminus-2) and harbor_mini_docker
(mini-swe-agent, in the trial container) run against the tiny model and pass when the trial reaches
the verifier. harbor_registry runs the oracle on one task of a Terminal-Bench release Harbor
downloads from its registry. Each checks that no trial container is left.
The pier case is Pier's oracle on the same dataset (Docker, no model, no server), on a CUDA runner: Pier's
`docker compose cp` has no tar fallback, so it fails on the ROCm runners' rootless Docker. pier_deepswe is
run by hand: mini-swe-agent on DeepSWE's tasks, which needs QUARK_EVAL_E2E_PIER_TASKS (the tasks/ folder of
a checkout of github.com/datacurve-ai/deep-swe) and QUARK_EVAL_E2E_URL on the docker0 address at port 80 or
443, the only ports Pier's egress proxy lets a task container reach (TODO(QUARK-1933)).

lmeval_without_hip_ep and lmeval_without_hip_ep_amdgpu are lm-eval on ROCm where AMD's own index, which has
quark-hip-ep, does not answer, as on a machine outside AMD: every request of their command line and of their Python
API calls goes to a proxy that answers nothing. The first is only planned (a dry run: the proxy would stop the build),
on the ROCm build without the hip-ep extra and saying so (``ReducedBuildWarning``); the second, an ONNX model on the
AMD GPU, is refused before any work. Neither needs a model, a GPU or a build.

The swe-bench cases need a Docker daemon the docker CLI reaches (both of its tools start the
instance's container there), so they run on the host. ``swe_bench_scripted`` needs no model: the
test starts tests/e2e/scripted_openai_server.py, which answers with the instance's reference
patch, so the case knows its answer (resolved).
"""

from __future__ import annotations

import ast
import json
import logging
import os
import re
import shlex
import shutil
import subprocess
import sys
from collections.abc import Iterator, Mapping
from contextlib import contextmanager, nullcontext
from dataclasses import dataclass, field
from datetime import UTC, datetime, timedelta
from pathlib import Path
from string import Template
from typing import Any, NamedTuple
from urllib.parse import urlsplit

import pytest
import yaml

from quark_eval import cli as _cli_module
from quark_eval import envs
from quark_eval.docker_runtime import DockerPhaseRunner, DockerRuntime
from quark_eval.envs import Accelerator, Venv, VenvCache
from quark_eval.host import Host
from quark_eval.pins import Layer, PinKind
from quark_eval.registry import BackendRegistry
from quark_eval.subprocess_runtime import SubprocessRuntime

LOG = logging.getLogger(__name__)
CONFIGS = Path(__file__).parent / "configs"
VLLM_PYTHON_VAR = "QUARK_EVAL_VLLM_PYTHON"


def _docker_options() -> tuple[list[str], dict[str, str]]:
    """QUARK_EVAL_E2E_DOCKER_ARGS as the options for ``runtime.args`` and the labels its
    ``--label`` options set, which go in ``containers.labels`` instead (``runtime.args`` may not
    set ``--label``), with QUARK_EVAL_E2E_LABELS (``key=value`` words) on top."""
    args: list[str] = []
    labels: dict[str, str] = {}
    words = iter(shlex.split(os.environ.get("QUARK_EVAL_E2E_DOCKER_ARGS", "")))
    for word in words:
        if word in ("--label", "-l"):
            word = f"--label={next(words, '')}"
        if word.startswith("--label="):
            key, _, value = word.removeprefix("--label=").partition("=")
            labels[key] = value
        else:
            args.append(word)
    for word in shlex.split(os.environ.get("QUARK_EVAL_E2E_LABELS", "")):
        key, _, value = word.partition("=")
        labels[key] = value
    return args, labels


MODEL = os.environ.get("QUARK_EVAL_E2E_MODEL")
DOCKER_ARGS, LABELS = _docker_options()
DOCKER_IMAGE = os.environ.get("QUARK_EVAL_E2E_DOCKER_IMAGE")
SGLANG_IMAGE = os.environ.get("QUARK_EVAL_E2E_SGLANG_IMAGE")
# The image a backend-in-a-container case runs its backend in (echo needs only a Python).
BACKEND_IMAGE = os.environ.get("QUARK_EVAL_E2E_BACKEND_IMAGE") or "python:3.12-slim"
URL = os.environ.get("QUARK_EVAL_E2E_URL", "").rstrip("/")
API_KEY = os.environ.get("QUARK_EVAL_E2E_API_KEY")
# The key a Docker case's server requires (engine.api_key): every request lm-eval sends must
# carry it, or the run fails.
DOCKER_API_KEY = API_KEY or "quark-eval-e2e-docker-key"
# The preset's case: where its datasets and EvalScope's build context are kept, and SciCode-Verified's revision.
SCICODE_CACHE = os.environ.get("QUARK_EVAL_E2E_SCICODE_CACHE", "")
SCICODE_REVISION = os.environ.get("QUARK_EVAL_E2E_SCICODE_REVISION", "")
ONNX = os.environ.get("QUARK_EVAL_E2E_ONNX")
PIER_TASKS = os.environ.get("QUARK_EVAL_E2E_PIER_TASKS")
ONNX_PROVIDER = os.environ.get("QUARK_EVAL_E2E_ONNX_PROVIDER", "cpu")
ACCELERATOR = os.environ.get("QUARK_EVAL_ACCELERATOR")
LOADED = {name for name, driver in Host.current().drivers.items() if driver.exists()}
AMD_GPU = "rocm" in LOADED
# A GPU quark-eval detects, or one QUARK_EVAL_ACCELERATOR names (it detects no NVIDIA GPU on Windows,
# and never chooses cuda12 itself).
GPU = bool(LOADED) or ACCELERATOR not in (None, "", "cpu")

pytestmark = [
    pytest.mark.e2e,
    pytest.mark.skipif(not MODEL, reason="set QUARK_EVAL_E2E_MODEL to run the end-to-end suite"),
]


@dataclass(frozen=True)
class Variant:
    """One way a served case's service names the server: what follows its /v1 root in
    ``engine.url``, and engine fields and workload args set over the config's."""

    name: str
    """The variant's subdirectory of the case's output."""
    route: str = ""
    engine: Mapping[str, Any] = field(default_factory=dict)
    args: Mapping[str, Any] = field(default_factory=dict)


# A launched server hands over its base URL (/v1); a user may write it with a trailing slash or
# as the full route the backend posts to.
BASE = Variant("base")
SLASH = Variant("base-slash", "/")
CHAT = Variant("chat-route", "/chat/completions")
COMPLETIONS = Variant("completions-route", "/completions")
# lm-eval's chat model, chosen by the service's source or the workload's args.model.
_CHAT = "local-chat-completions"
_CHAT_TEMPLATE = {"apply_chat_template": True}
LMEVAL_CHAT_BASE = Variant("chat-source-base", engine={"source": _CHAT}, args=_CHAT_TEMPLATE)
LMEVAL_CHAT = Variant("chat-model-route", "/chat/completions", args={"model": _CHAT, **_CHAT_TEMPLATE})


class Case(NamedTuple):
    backend: str
    tasks: list[str]
    served: bool
    onnx: bool = False
    variants: tuple[Variant, ...] = ()
    """The URL forms a served case runs, one after another against the same server."""
    overrides: tuple[str, ...] = ()
    """``-O`` overrides of the case's own config, beyond output_dir."""
    samples: int | None = None
    """Samples per task the run must report, when an override sets them."""
    docker: bool = False
    """quark-eval starts the case's server itself, in a container (``runtime.kind: docker``)."""
    subprocess: bool = False
    """quark-eval starts the case's server itself, from its own vLLM venv (``runtime.kind: subprocess``)."""
    key: bool = True
    """A launched case's server requires ``engine.api_key``; not bfcl's, whose readiness poll sends none."""
    sandbox: bool = False
    """SciCode-Verified grades generated code in EvalScope's Docker sandboxes, on the runner's Docker daemon: its
    image is built beforehand, and the run's own log must show a verdict per grading environment."""
    judge: bool = False
    """The workload's ``args.judge`` sends every answer to the served model as its judge, with the server's key read
    from the variable its ``api_key_env`` names: the run must complete with each answer judged, and the key must be
    in neither EvalScope's record of its config nor the environment quark-eval records."""
    not_run: tuple[str, ...] = ()
    """Workloads of the case's YAML, by ``id``, left out of the config it runs: each must be in the YAML (so the
    YAML still mirrors what it smoke-tests), and is dropped from the config written."""
    scripted: str | None = None
    """What tests/e2e/scripted_openai_server.py answers, as the test starts it, the case's service:
    ``terminus-2`` and ``mini-swe-agent`` solve the Harbor hello task (mini-swe-agent from its trial
    container, so the server listens beyond loopback), and ``swe-bench`` writes the instance's
    reference patch, answering only requests with the case's key and model."""
    deepswe: bool = False
    """The case runs DeepSWE's tasks, the checkout's ``tasks/`` folder QUARK_EVAL_E2E_PIER_TASKS names."""
    score: tuple[str, float] | None = None
    """A metric and the value every run must report, for a case whose answer is known."""
    image: str = "vllm"
    """Which engine's image a docker case runs: ``vllm`` (QUARK_EVAL_E2E_DOCKER_IMAGE) or ``sglang``
    (QUARK_EVAL_E2E_SGLANG_IMAGE). SGLang takes no api key, so its case sets ``key=False``."""
    in_image: bool = False
    """The case's backend runs in a container of :py:data:`BACKEND_IMAGE`, with the image's own Python
    (``workloads[].runtime: {kind: docker, environment: image}``), on the runner's docker daemon."""
    unserved_api: bool = False
    """The case's service is an ``api`` one that QUARK_EVAL_E2E_URL does not name: a placeholder that is
    never called (echo, the oracle), or the scripted server the test starts."""
    probe: bool = False
    """An ``in_image`` case whose container gets a GPU, a volume, shared memory and labels: the volume
    is a probe on the backend's ``PYTHONPATH`` whose ``sitecustomize.py`` records, from inside the
    container, what it got (``_PROBE``), and the test checks it."""
    refused: str | None = None
    """What the plan must refuse the case with, before any work: it runs nothing."""
    planned: str | None = None
    """What the plan must warn the case with: the case is only planned (a dry run), and installs and writes nothing."""
    cli_env: tuple[tuple[str, str], ...] = ()
    """Variables the case's command line gets, on top of the job's (a refused case's cause)."""

    metrics: tuple[str, ...] = ()
    """The metric names each task's result carries, in order, when the case pins them."""

    @property
    def api(self) -> bool:
        """The case reaches its model through an ``api`` service, which quark-eval does not run."""
        return self.served or self.unserved_api

    @property
    def launched(self) -> bool:
        """quark-eval starts the case's server, in a container or as a subprocess."""
        return self.docker or self.subprocess


# lm-eval's limit is 2 in the YAML; -O lowers it, and the result must show it.
_LIMIT = ("workloads[0].args.limit=1",)
# This directory, which the configs name as ${E2E}: the suite runs from wherever pytest is started, here or where a
# host publishes it (tests/utils/tree.py).
E2E = Path(__file__).parent.as_posix()
# Harbor's one-task dataset.
_HELLO = [f"{E2E}/harbor_dataset"]
# A Terminal-Bench release by its registry revision (immutable), and the one task harbor_registry runs.
_TB21 = "terminal-bench/terminal-bench-2-1@6"
_TB21_TASK = "fix-git"
# A ROCm machine where no package index answers, AMD's own included: every request goes to a proxy at a port where
# nothing listens (the discard port), whatever this machine's own proxy settings exempt.
_NO_INDEX = (
    ("QUARK_EVAL_ACCELERATOR", "rocm"),
    *((name, "http://127.0.0.1:9") for name in ("HTTPS_PROXY", "https_proxy", "HTTP_PROXY", "http_proxy")),
    *((name, "") for name in ("NO_PROXY", "no_proxy")),
)


CASES = {
    "echo": Case("echo", ["a"], served=False, unserved_api=True),
    "echo_image": Case("echo", ["a"], served=False, in_image=True, unserved_api=True),
    # The same with a GPU, a volume (the probe), its own /dev/shm and labels, proven from inside.
    "echo_image_probe": Case("echo", ["a"], served=False, in_image=True, unserved_api=True, probe=True),
    # A Hugging Face cache its container would not see: refused before any work, naming the volume to add.
    "echo_image_unmounted": Case(
        "echo", ["a"], served=False, in_image=True, unserved_api=True, refused="is not in the backend's container; add"
    ),
    # QUARK_EVAL_VLLM_PYTHON with every vLLM server in a container: it would change nothing, so refused
    # before any work, run and dry run, naming the server (QUARK-1948).
    "lmeval_docker_interpreter_override": Case(
        "lm-eval",
        ["gsm8k"],
        served=False,
        docker=True,
        refused="QUARK_EVAL_VLLM_PYTHON applies to runtime.kind: subprocess only",
        cli_env=(("QUARK_EVAL_VLLM_PYTHON", sys.executable),),
    ),
    "lmeval_in_process": Case("lm-eval", ["lambada_openai"], served=False, overrides=_LIMIT, samples=1),
    # A ROCm machine that AMD's own index (quark-hip-ep's) does not answer, as outside AMD: a model plans on the ROCm
    # build without hip-ep, saying so, and an ONNX model on the AMD GPU is refused before any work (QUARK-2192).
    "lmeval_without_hip_ep": Case(
        "lm-eval", ["lambada_openai"], served=False, planned="is built without the 'hip-ep' extra", cli_env=_NO_INDEX
    ),
    "lmeval_without_hip_ep_amdgpu": Case(
        "lm-eval",
        ["lambada_openai"],
        served=False,
        refused="lm-eval: --model onnxruntime-genai runs on rocm through onnxruntime-genai with experimental",
        cli_env=_NO_INDEX,
    ),
    "lmeval_served": Case(
        "lm-eval",
        ["gsm8k"],
        served=True,
        variants=(BASE, SLASH, COMPLETIONS, LMEVAL_CHAT_BASE, LMEVAL_CHAT),
        overrides=_LIMIT,
        samples=1,
    ),
    "lmeval_onnx": Case("lm-eval", ["lambada_openai"], served=False, onnx=True, overrides=_LIMIT, samples=1),
    "lmeval_onnx_genai": Case("lm-eval", ["lambada_openai"], served=False, onnx=True, overrides=_LIMIT, samples=1),
    "lmeval_docker": Case("lm-eval", ["gsm8k"], served=False, docker=True, overrides=_LIMIT, samples=1),
    "lmeval_sglang_docker": Case(
        "lm-eval", ["gsm8k"], served=False, docker=True, overrides=_LIMIT, samples=1, key=False, image="sglang"
    ),
    "lmeval_sglang_docker_chat": Case(
        "lm-eval", ["gsm8k"], served=False, docker=True, overrides=_LIMIT, samples=1, key=False, image="sglang"
    ),
    "lmeval_subprocess": Case("lm-eval", ["gsm8k"], served=False, subprocess=True, overrides=_LIMIT, samples=1),
    "bfcl_docker": Case("bfcl", ["simple_python"], served=False, docker=True, key=False),
    "evalscope_docker": Case("evalscope", ["gsm8k"], served=False, docker=True),
    # examples/frontier_stage1.yaml, smoke-sized: one workload per benchmark, against one server. On Windows the
    # docker runtime of its server refuses, as evalscope_docker's. AA-LCR is not run: the tiny model's context
    # cannot hold its ~140k-token prompts, and CI has no key for its judge on the AMD LLM gateway. Nor is MMMU-Pro:
    # the tiny model takes no images.
    "frontier_stage1": Case(
        "evalscope",
        ["gpqa_diamond", "aime26", "mmlu_pro", "scicode_verified", "ifbench"],
        served=False,
        docker=True,
        sandbox=True,
        not_run=("aa_lcr", "mmmu_pro_standard", "mmmu_pro_vision"),
    ),
    # EvalScope speaks chat completions only.
    "bfcl": Case("bfcl", ["simple_python"], served=True, variants=(BASE, SLASH, CHAT, COMPLETIONS)),
    "evalscope": Case("evalscope", ["gsm8k"], served=True, variants=(BASE, SLASH, CHAT)),
    # IFBench through EvalScope's checker, on the tiny model: the four metrics reach the result, the
    # configured primary metric first (QUARK-1853). The tiny model fails every constraint: scores are 0.
    "evalscope_ifbench": Case(
        "evalscope",
        ["ifbench"],
        served=True,
        variants=(BASE,),
        metrics=("prompt_level_loose", "prompt_level_strict", "inst_level_strict", "inst_level_loose"),
    ),
    # EvalScope's LLM judge (args.judge): the served model judges every answer, with the server's key from the
    # variable api_key_env names (QUARK-1579); the key stays out of what EvalScope and quark-eval write.
    "evalscope_judge": Case("evalscope", ["gsm8k"], served=True, variants=(BASE,), judge=True),
    # Harbor needs Docker. The oracle needs no model: it applies the task's reference solution.
    "harbor": Case("harbor", _HELLO, served=False, unserved_api=True),
    # The oracle on one task of a registry release: harbor download, @ref and task_names.
    "harbor_registry": Case("harbor", [_TB21], served=False, unserved_api=True),
    # An agent loop against a scripted server that answers with the solution, in each URL form.
    "harbor_terminus2_scripted": Case(
        "harbor", _HELLO, served=False, variants=(BASE, SLASH, CHAT), scripted="terminus-2", unserved_api=True
    ),
    # Installed in the trial container, where the loopback URL it is given is rewritten for Docker's bridge.
    "harbor_mini_scripted": Case("harbor", _HELLO, served=False, scripted="mini-swe-agent", unserved_api=True),
    # Terminus-2, then mini-swe-agent from its trial container, against a vLLM server quark-eval launches.
    "harbor_docker": Case("harbor", _HELLO, served=False, docker=True),
    "harbor_mini_docker": Case("harbor", _HELLO, served=False, docker=True),
    # Pier is a Harbor fork. Its oracle needs Docker and no model, as Harbor's; on a CUDA runner (see above).
    "pier": Case("pier", _HELLO, served=False, unserved_api=True),
    # mini-swe-agent on DeepSWE's tasks against QUARK_EVAL_E2E_URL, which must be on the docker0 address
    # at port 80 or 443 (Pier's egress proxy): run by hand, not in the weekly matrix.
    "pier_deepswe": Case("pier", [PIER_TASKS or ""], served=True, deepswe=True),
    # SWE-bench on one Lite instance, on this host's Docker: the reference patch graded (no
    # model), the reference patch written by the agent from a scripted server (mini-swe-agent
    # speaks chat completions only), and the agent against a vLLM server quark-eval launches.
    "swe_bench_gold": Case("swe-bench", ["lite"], served=False, score=("resolved", 1.0)),
    "swe_bench_scripted": Case(
        "swe-bench",
        ["lite"],
        served=False,
        scripted="swe-bench",
        unserved_api=True,
        variants=(BASE, SLASH, CHAT),
        score=("resolved", 1.0),
    ),
    "swe_bench_docker": Case("swe-bench", ["lite"], served=False, docker=True),
}

# The scripted server's key and model: not secrets, a loopback stand-in for one test.
SCRIPTED_KEY = "quark-eval-e2e-scripted-key"
SCRIPTED_MODEL = "scripted"
_SCRIPTED_PATCH = Path(__file__).parent / "data" / "swe_bench_lite_pytest-dev__pytest-5227.patch"


def _image(case: Case) -> str | None:
    """The image a docker case's server runs from."""
    return SGLANG_IMAGE if case.image == "sglang" else DOCKER_IMAGE


def _skip_unless_set_up(case: Case) -> None:
    """Skip a case whose server, model or image this machine was not given."""
    if case.served and not URL:
        pytest.skip("set QUARK_EVAL_E2E_URL to run the served cases")
    if case.onnx and not ONNX:
        pytest.skip("set QUARK_EVAL_E2E_ONNX to run the ONNX cases")
    if case.docker and not _image(case):
        pytest.skip(
            f"set QUARK_EVAL_E2E_{'SGLANG' if case.image == 'sglang' else 'DOCKER'}_IMAGE to run this Docker case"
        )
    if case.subprocess and not GPU:
        pytest.skip("the subprocess case runs vLLM on a GPU")
    if case.in_image and shutil.which("docker") is None:
        pytest.skip("the backend-in-a-container case needs the docker CLI")
    if case.sandbox and not (SCICODE_CACHE and SCICODE_REVISION):
        pytest.skip("set QUARK_EVAL_E2E_SCICODE_CACHE and QUARK_EVAL_E2E_SCICODE_REVISION (see scicode_preflight.py)")
    if case.deepswe and not PIER_TASKS:
        pytest.skip("set QUARK_EVAL_E2E_PIER_TASKS to the tasks/ folder of a DeepSWE checkout")
    if case.backend == "swe-bench" and not shutil.which("docker"):
        pytest.skip("the swe-bench cases need the docker CLI and a daemon it reaches")


@contextmanager
def _scripted_server(answers: str, root: Path) -> Iterator[tuple[str, Path]]:
    """Start tests/e2e/scripted_openai_server.py for ``answers`` (``Case.scripted``); yield its
    loopback /v1 URL and the log of the requests it got, and stop it after. mini-swe-agent in a
    Harbor trial calls it from its container, where quark-eval rewrites the URL for Docker's bridge
    network (``DockerBridgeNetwork``): the server then listens on every interface. For swe-bench it
    answers with the instance's reference patch, and only requests with the case's key and model."""
    root.mkdir(parents=True, exist_ok=True)
    log = root / "scripted_requests.jsonl"
    host = "0.0.0.0" if answers == "mini-swe-agent" else "127.0.0.1"
    argv = [
        sys.executable,
        str(Path(__file__).with_name("scripted_openai_server.py")),
        "--host",
        host,
        "--log",
        str(log),
    ]
    if answers == "swe-bench":
        argv += ["--key", SCRIPTED_KEY, "--model", SCRIPTED_MODEL, "--patch", str(_SCRIPTED_PATCH)]
    proc = subprocess.Popen(argv, stdout=subprocess.PIPE, text=True)
    try:
        assert proc.stdout is not None
        port = int(proc.stdout.readline().strip().removeprefix("port="))
        LOG.info("scripted server for %s at http://127.0.0.1:%d/v1", answers, port)
        yield f"http://127.0.0.1:{port}/v1", log
    finally:
        proc.terminate()
        proc.wait(timeout=30)


def _refusal(case: Case, host: str) -> tuple[str, str] | None:
    """Why the case's combination does not run on ``host``, as quark-eval names the part that
    refuses (``backend 'harbor'``, ``runtime 'docker'``, ``runtime 'subprocess'``) and its reason; None when
    it runs there. The backend is checked first, as quark-eval does."""
    reason = BackendRegistry().resolve(case.backend).unsupported_hosts.get(host)
    if reason:
        return f"backend '{case.backend}'", reason
    reason = DockerRuntime.unsupported_hosts.get(host) if case.docker else None
    reason = reason or (DockerPhaseRunner.unsupported_hosts.get(host) if case.in_image else None)
    if reason:
        return "runtime 'docker'", reason
    reason = SubprocessRuntime.unsupported_hosts.get(host) if case.subprocess else None
    return ("runtime 'subprocess'", reason) if reason else None


@pytest.fixture(autouse=True)
def _indexes_answer() -> Iterator[None]:
    """The unit tests' fixture of that name (tests/conftest.py) makes every package index answer: here each case asks
    the real ones, as a user's run does, each with its own environment (``envs.OptionalExtra`` asks once per
    process)."""
    envs._unreachable.cache_clear()
    yield
    envs._unreachable.cache_clear()


@pytest.mark.parametrize("name", list(CASES))
def test_backend(name: str, tmp_path: Path) -> None:
    case = CASES[name]
    root = Path(os.environ["QUARK_EVAL_E2E_OUT"]) / name if os.environ.get("QUARK_EVAL_E2E_OUT") else tmp_path
    host = Host.current().name
    _assert_builds_its_own_venv(case)
    refusal = _refusal(case, host)
    if refusal:  # a combination that does not run on this host is still run: it must refuse, saying why
        _assert_refused(name, case.backend, *refusal, host, root)
        return
    _skip_unless_set_up(case)
    if case.refused:
        _assert_refused_before_any_work(name, case, root)
        return
    if case.planned:
        _assert_planned_with_its_warning(name, case, root)
        return
    started = datetime.now(UTC)
    runs: dict[str, dict[str, Any]] = {}  # every run of the case, by its label
    with _scripted_server(case.scripted, root) if case.scripted else nullcontext((None, None)) as (url, served_log):
        config, written, out = _run_variants(name, case, root, url, runs)
    run, *more = written["runs"]  # several for a config of several workloads, all from the same venv
    if case.scripted == "swe-bench":
        _assert_scripted_requests(name, served_log)
    assert_ran = {"harbor": _assert_harbor_ran, "pier": _assert_pier_ran}.get(case.backend)
    for label, labelled_run in runs.items():
        if assert_ran:
            assert_ran(label, case, labelled_run)
    if case.in_image:  # no venv of quark-eval's: the image's own python
        _assert_the_backend_ran_in_its_image(name, case, run, started)
        if case.probe:
            _assert_the_container_got_what_it_was_given(name, run)
        _assert_every_layer_is_pinned_or_says_why(name, case, run)
        _assert_the_machine_is_recorded(name, case, written)
        return
    _assert_it_ran_in_its_managed_venv(name, case, config, out, written)


def _assert_it_ran_in_its_managed_venv(name: str, case: Case, config: Path, out: Path, written: dict[str, Any]) -> None:
    """Every run of the case ran from the one managed venv built for it, the right build for the
    machine or provider, which ``envs list`` shows as current and ``envs clean`` removes."""
    run, *more = written["runs"]
    venv = Venv(Path(run["provenance"]["env_spec"]).parent.parent)  # <venv>/bin/python or <venv>/Scripts/python.exe
    built = str(venv.accelerator)  # the build its name says, with any optional extras after it (-rocm+hip-ep)
    if name == "lmeval_in_process" and AMD_GPU and not ACCELERATOR:
        assert built == "rocm", f"lm-eval did not get the ROCm torch build: {venv.path.name}"
    if case.onnx:  # the provider picks the build, whatever the machine has
        build = "cpu" if ONNX_PROVIDER == "cpu" else ACCELERATOR or _BUILD.get(ONNX_PROVIDER, ONNX_PROVIDER)
        assert built == build, f"lm-eval did not get its {build} venv: {venv.path.name}"  # cuda: cuda or cuda12
        if ONNX_PROVIDER == "amdgpu":  # hip-ep, from AMD's own index, which the CI runners reach
            assert "hip-ep" in venv.extras, f"lm-eval's rocm venv has no hip-ep: {venv.path.name}"
    elif case.backend == "lm-eval" and ACCELERATOR:
        assert built == ACCELERATOR, f"lm-eval did not get its {ACCELERATOR} venv: {venv.path.name}"
    if case.onnx:
        _assert_provider_in_use(config, name, out)
        _assert_run_logged_its_provider(run, name)
    _assert_the_launched_server_is_gone(case, out, name)

    # Then the venv the runs built: listed as current, and removed by `envs clean`.
    assert "unmanaged_interpreter" not in run["provenance"], f"{name} ran outside its managed venv"
    venv = Path(run["provenance"]["env_spec"]).parent.parent
    assert (venv / ".quark-eval-ready").exists(), f"{name} did not run in a managed venv: {venv}"
    for each in (run, *more):
        assert Path(each["provenance"]["env_spec"]).parent.parent == venv, f"{name}: {each['id']} ran from another venv"
        _assert_the_core_recorded_what_it_ran_from(name, case, each, venv)
        _assert_every_layer_is_pinned_or_says_why(name, case, each)
    _assert_the_machine_is_recorded(name, case, written)
    listed = _cli(out, "envs", "list")
    assert any(line.startswith("current") and str(venv) in line for line in listed.stdout.splitlines()), listed.stdout
    cleaned = _cli(out, "envs", "clean", case.backend, "--all", "--force")
    assert cleaned.returncode == 0, cleaned.stderr
    assert not venv.exists()
    assert str(venv) not in _cli(out, "envs", "list").stdout


# Proof that the job runs on the execution provider it asked for. ONNX Runtime falls back to CPU
# when a provider fails to load, and quark-eval's launcher stops a run that would; onnx_proof.py loads
# the real export with lm-eval's own model, in the interpreter and environment quark-eval gives
# lm-eval, with the provider the case runs on, and asks the library which provider the model is on
# (see there). The answer is asserted here, logged to quark-eval.log, and kept as
# provider_proof.json next to it.
_ENGINE = {"lmeval_onnx": "onnxruntime", "lmeval_onnx_genai": "onnxruntime-genai"}
# The venv a provider runs in, where it is not the provider's own name.
_BUILD = {"amdgpu": "rocm"}


def _assert_refused(name: str, backend: str, part: str, reason: str, host: str, out: Path) -> None:
    """The expected outcome on a host a part of the case (``part``: its backend, or its service's
    runtime) does not run on: quark-eval stops before any work, naming the part, the host and the
    reason, and writes no result, builds no venv and starts no server."""
    config, _, _ = _write_config(name, None, out)
    proc = _cli(out, "run", "--config", str(config), "-O", f"output_dir={out.as_posix()}")
    LOG.info("%s does not run on %s, as expected: %s", part, host, proc.stderr.strip())
    assert proc.returncode != 0, f"{part} ran on {host}, which it declares unsupported"
    assert f"{part} does not run on {host}: {reason}" in proc.stderr, proc.stderr[-3000:]
    assert not (out / "quark_eval_result.yaml").exists()
    built = [venv.path for venv in VenvCache.default().entries({}) if venv.backend == backend]
    assert not built, f"{backend}'s venv was built on {host}: {built}"


def _write_config(name: str, variant: Variant | None, out: Path, url: str | None = None) -> tuple[Path, str, Path]:
    """Write case ``name``'s config, as ``variant`` names the server (at ``url``, by default
    QUARK_EVAL_E2E_URL), into ``out``; return it, its text, and the decoy output_dir it names (see
    ``_run``)."""
    case = CASES[name]
    url = url or URL
    out.mkdir(parents=True, exist_ok=True)
    config = out / "config.yaml"
    decoy = out / "output_dir-from-yaml"
    template = Template((CONFIGS / f"{name}.yaml").read_text(encoding="utf-8"))
    text = template.substitute(
        # Paths with forward slashes, which Windows takes too: a backslash in a YAML string is an escape.
        MODEL=Path(MODEL).as_posix() if MODEL else "",
        URL=url or "http://unused/v1",
        ONNX=Path(ONNX).as_posix() if ONNX else "",
        ONNX_PROVIDER=ONNX_PROVIDER,
        PIER_TASKS=Path(PIER_TASKS).as_posix() if PIER_TASKS else "",
        E2E=E2E,
        OUT=decoy.as_posix(),
        DEVICE="cuda" if GPU else "cpu",
        IMAGE=_image(case) or "",
        BACKEND_IMAGE=BACKEND_IMAGE,
        SCICODE_CACHE=Path(SCICODE_CACHE).as_posix() if SCICODE_CACHE else "",
        SCICODE_REVISION=SCICODE_REVISION,
        GPUS=f"[{os.environ.get('QUARK_EVAL_E2E_GPUS') or '0'}]",  # among the GPUs this process sees
        PROBE=_probe(out).as_posix() if case.probe else "",
        UNMOUNTED=_unmounted(out).as_posix() if case.refused else "",
    )
    if case.not_run:
        data = yaml.safe_load(text)
        ids = [wl.get("id") for wl in data["workloads"]]
        missing = [wl_id for wl_id in case.not_run if wl_id not in ids]
        assert not missing, f"{name}: not_run names workloads its YAML does not have: {missing}"
        data["workloads"] = [wl for wl in data["workloads"] if wl.get("id") not in case.not_run]
        LOG.info("%s: not run, by the case's choice: %s", name, ", ".join(case.not_run))
        text = yaml.safe_dump(data, sort_keys=False)
    if case.launched:
        text = _launched(case, text)
    if case.in_image:
        text = _in_image(case, text)
    if variant is not None:
        data = yaml.safe_load(text)
        engine = data["services"]["main"]["engine"]
        engine["url"] = url + variant.route
        if _key(case):
            engine["api_key"] = _key(case)
        engine.update(variant.engine)
        data["workloads"][0].setdefault("args", {}).update(variant.args)
        text = yaml.safe_dump(data, sort_keys=False)
    config.write_text(text, encoding="utf-8")
    return config, text, decoy


def _run_variants(
    name: str, case: Case, root: Path, url: str | None, runs: dict[str, dict[str, Any]]
) -> tuple[Path, dict[str, Any], Path]:
    """Run case ``name`` once per URL form it accepts, each in its own subdirectory of ``root``,
    and the first once more from Python; put every run in ``runs`` by its label, and return the
    last run's config, its written result and its directory."""
    if case.sandbox:
        _build_the_sandbox_image(name, root)
    for i, variant in enumerate(case.variants or (None,)):
        out = root / variant.name if variant else root
        config, written = _run(name, case, variant, out, url, first=i == 0)
        assert written["runs"], written
        runs[f"{name}/{variant.name}" if variant else name] = written["runs"][0]
        if i == 0:  # the same run from Python, once per case
            api_out = root / (f"{variant.name}-api" if variant else "api")
            _run_api(name, case, variant, config, written, api_out)
            _assert_the_launched_server_is_gone(case, api_out, f"{name} (api)")  # the API launched its own too
            api_run, *_ = yaml.safe_load((api_out / "quark_eval_result.yaml").read_text(encoding="utf-8"))["runs"]
            runs[f"{name}/{api_out.name}" if variant else f"{name} (api)"] = api_run
    return config, written, out


def _assert_scripted_requests(name: str, log: Path) -> None:
    """The scripted server got requests, every one with the service's key and model."""
    requests = [json.loads(line) for line in log.read_text(encoding="utf-8").splitlines()]
    LOG.info("%s: the scripted server got %d request(s): %s", name, len(requests), requests[:3])
    assert requests and all(r["authorized"] and r["model"] == SCRIPTED_MODEL for r in requests), requests


def _key(case: Case) -> str | None:
    """The key a served or scripted case's server requires."""
    return SCRIPTED_KEY if case.scripted else API_KEY


def _run(
    name: str, case: Case, variant: Variant | None, out: Path, url: str | None = None, *, first: bool = False
) -> tuple[Path, dict[str, Any]]:
    """Run case ``name``'s config, as ``variant`` names the server (at ``url``), into ``out``; return
    the config and the result it wrote once its run completed with metrics for every task. The
    config's output_dir is a decoy: ``-O output_dir=`` sets the real one (with the case's own
    overrides), so a broken ``-O`` fails every case. The run accepts that quark-eval installs what
    it needs (``--accept-backend-install``); the ``first`` run of a case also checks that without
    that consent the same run is refused (``_assert_the_install_needs_consent``)."""
    config, text, decoy = _write_config(name, variant, out, url)
    label = f"{name}/{variant.name}" if variant else name
    if variant is not None:
        engine = {**yaml.safe_load(text)["services"]["main"]["engine"], "api_key": "***"}
        LOG.info("%s: service engine %s, args %s", label, json.dumps(engine), json.dumps(dict(variant.args)))
    overrides = [f"output_dir={out.as_posix()}", *case.overrides]
    dash_o = [arg for override in overrides for arg in ("-O", override)]
    if first:
        _assert_the_install_needs_consent(label, case, config, dash_o, out)
    proc = _cli(
        out,
        "run",
        "--config",
        str(config),
        *dash_o,
        "--accept-backend-install",
        timeout=SANDBOX_RUN_TIMEOUT if case.sandbox else None,
    )
    assert proc.returncode == 0, f"{label}: {proc.stderr[-3000:]}"
    assert not decoy.exists(), f"{label}: -O output_dir did not win over the config's"
    if case.launched:
        _assert_the_environments_were_prepared_before_the_server_started(case, proc.stderr, label)

    written = yaml.safe_load((out / "quark_eval_result.yaml").read_text(encoding="utf-8"))
    # Paths compared as paths: the output_dir is given with forward slashes, which Windows takes too.
    assert Path(written["config"]["eval_request_ref"]) == out / "_eval_request.snapshot.yaml"
    assert written["config"]["config_hash"].startswith("sha256:")
    runs = written["runs"]  # one per workload, in the config's order
    for run in runs:
        assert run["backend"]["name"] == case.backend
        assert run["status"] == "completed", f"{label}: {run.get('error')}"
    _assert_the_run_is_identified_and_timed(label, written)
    assert [r["task"] for run in runs for r in run["results"]] == case.tasks
    _assert_what_the_case_grades_with(label, case, runs, config, out)
    for result in (result for run in runs for result in run["results"]):
        assert result["metrics"], f"{label} {result['task']}: no metrics"
        if case.metrics:
            names = [m["name"] for m in result["metrics"]]
            assert names == list(case.metrics), f"{label} {result['task']}: metrics {names}"
        if case.samples is not None:
            effective = result["n_samples"]["effective"]
            assert effective == case.samples, f"{label}: {case.overrides} did not reach the backend ({effective})"
        if case.score is not None:
            metric, value = case.score
            got = {m["name"]: m["value"] for m in result["metrics"]}
            assert got.get(metric) == value, (
                f"{label}: {metric} {got.get(metric)}, expected {value}: {run['extensions']}"
            )
    # The snapshot leaves the api key out; re-running it means adding the key back, as its header says.
    if case.launched:
        key = ["-O", f"services.main.engine.api_key={DOCKER_API_KEY}"] if case.key else []
    else:
        key = ["-O", f"services.main.engine.api_key={_key(case)}"] if variant is not None and _key(case) else []
    _assert_snapshot(out, config, dash_o, overrides, key)
    return config, written


def _expected_installs(case: Case) -> list[str]:
    """What a run of the case installs on a machine with none of quark-eval's venvs: its backend, unless it runs in
    an image's own Python or is echo (whose lock installs nothing), then the vLLM server it launches from its own
    venv (``subprocess``; a docker server brings its image)."""
    backend = [] if case.in_image or case.backend == "echo" else [case.backend]
    return [*backend, *(["vllm"] if case.subprocess else [])]


def _assert_the_install_needs_consent(label: str, case: Case, config: Path, dash_o: list[str], out: Path) -> None:
    """No evaluator comes with quark-eval. On a machine with none of its venvs (an empty cache), the case's own run
    without consent (no ``--accept-backend-install``, ``QUARK_EVAL_ACCEPT_BACKEND_INSTALL=0``, no terminal) is
    refused before anything runs, exit 1, naming what it would install, and installs and writes nothing; a dry run
    lists the same. A case that installs nothing (echo, a backend in an image) is not asked: its dry run lists
    nothing."""
    expected = _expected_installs(case)
    empty = out / "no-consent-cache"
    env = {"QUARK_EVAL_CACHE": str(empty), "QUARK_EVAL_ACCEPT_BACKEND_INSTALL": "0"}
    dry = _cli(out, "run", "--config", str(config), *dash_o, "--dry-run", env=env)
    assert dry.returncode == 0, f"{label}: {dry.stderr[-3000:]}"
    listed = re.findall(r"^would install \(not installed yet; needs your consent\): (.*)$", dry.stdout, re.MULTILINE)
    assert listed == ([", ".join(expected)] if expected else []), f"{label}: the dry run lists {listed}"
    if not expected:
        shutil.rmtree(empty, ignore_errors=True)
        return
    proc = _cli(out, "run", "--config", str(config), *dash_o, env=env)
    assert proc.returncode == 1, f"{label}: a run without consent was not refused:\n{proc.stderr[-3000:]}"
    named = ", ".join(map(repr, expected))
    assert f"Error: this run would install {named}, not installed yet" in proc.stderr, proc.stderr[-3000:]
    assert "--accept-backend-install" in proc.stderr and "QUARK_EVAL_ACCEPT_BACKEND_INSTALL=1" in proc.stderr
    assert not (out / "quark_eval_result.yaml").exists() and not (out / "_eval_request.snapshot.yaml").exists()
    assert not (empty / "envs").exists() or not any((empty / "envs").iterdir()), f"{label}: it installed something"
    shutil.rmtree(empty, ignore_errors=True)
    LOG.info("%s: without consent, refused: %s", label, named)


def _run_api(name: str, case: Case, variant: Variant | None, config: Path, cli: dict[str, Any], out: Path) -> None:
    """Run the same config from Python, as a user of the API would: ``EvalRequest.load`` with the
    case's overrides as Python values, then ``Evaluator().run``. It must complete like the command
    line's run (same backend, tasks, metric names and sample counts; the values may differ on a
    GPU), return the result it wrote, and record the overrides as made from Python. It is the
    same evaluation in another ``output_dir``, so its ``config_hash`` is the command line's. It runs
    from a ``Plan``, whose workload hash must be the one the run records, a launched server's live
    port included (QUARK-1647). It is another run of it, so its ``run_id`` is its own."""
    from quark_eval import EvalRequest, Evaluator, QuarkResult

    label = f"{name}/{variant.name} (api)" if variant else f"{name} (api)"
    overrides = {"output_dir": str(out), **{p: yaml.safe_load(v) for p, v in (o.split("=", 1) for o in case.overrides)}}
    evaluator = Evaluator(accept_backend_install=True)  # built by the command line's run already, the same consent
    plan = evaluator.plan(EvalRequest.load(config, overrides=overrides))
    result = evaluator.run(plan)
    assert not result.failed, f"{label}: {[run.error for run in result.failed]}"
    for run in result.runs:
        assert run.backend.get("argv_sha256") == plan.workload(run.id).argv_sha256, label
    assert result.path == out / QuarkResult.FILE and QuarkResult.load(result.path).model_dump() == result.model_dump()
    assert result.snapshot_path == out / "_eval_request.snapshot.yaml"
    assert result.config["config_hash"] == cli["config"]["config_hash"], label
    assert result.provenance["run_id"] != cli["provenance"]["run_id"], label
    assert len(result.runs) == len(cli["runs"]), label
    assert [r.task for run in result.runs for r in run.results] == case.tasks

    def shape(results: list[dict[str, Any]]) -> list[tuple[str, list[tuple[str, Any]], Any]]:
        return [(r["task"], sorted((m["name"], m["filter"]) for m in r["metrics"]), r["n_samples"]) for r in results]

    for run, cli_run in zip(result.runs, cli["runs"], strict=True):
        assert (run.id, run.backend["name"], run.status) == (cli_run["id"], case.backend, "completed")
        assert [r.task for r in run.results] == [r["task"] for r in cli_run["results"]]
        assert shape([r.model_dump() for r in run.results]) == shape(cli_run["results"]), label
    if case.sandbox:
        scicode = next(run for run in result.runs if [r.task for r in run.results] == ["scicode_verified"])
        _assert_the_sandbox_graded_every_step(label, _eval_log(scicode.extensions))
    recorded = {e["path"]: e for e in yaml.safe_load(result.snapshot_path.read_text(encoding="utf-8"))["_provenance"]}
    for path in overrides:
        assert recorded[path]["source"] == "api", f"{label}: {recorded.get(path)}"


# The preset's case: a run (five workloads, the first of them downloading their datasets) that does not finish in
# this time fails the case, saying so, instead of running into the job's limit.
SANDBOX_RUN_TIMEOUT = 30 * 60
GRADED = re.compile(r"\bGraded subproblem (\S+): (PASS|FAIL), per_env (\{[^}]*\}), seconds")
SANDBOX_FAILED = "Code execution in sandbox failed"


def _run_of(runs: list[dict[str, Any]], task: str) -> dict[str, Any]:
    """The run, of a result's ``runs``, whose only task is ``task``."""
    [run] = [run for run in runs if [r["task"] for r in run["results"]] == [task]]
    return run


def _eval_log(extensions: Mapping[str, Any]) -> Path:
    """EvalScope's own log of the evalscope run whose result has these ``extensions``."""
    [native_output_dir] = {Path(task["native_output_dir"]) for task in extensions["evalscope"].values()}
    return native_output_dir / "logs" / "eval_log.log"


def _assert_the_sandbox_graded_every_step(label: str, log: Path) -> None:
    """The run's own EvalScope log shows its steps were really graded: no sandbox failure, the pinned dataset
    revision, the sandbox image built beforehand, and for every graded step a verdict per grading environment (a
    step that fails in the 2024 environment is tried in the 2025 one, so a tiny model's steps show both:
    ``per_env {}`` is a sandbox that did not run, and tiny models score 0.0 either way, so the scores cannot tell)."""
    text = log.read_text(encoding="utf-8", errors="replace")
    assert SANDBOX_FAILED not in text, f"{label}: {SANDBOX_FAILED} in {log}"
    assert f"'revision': '{SCICODE_REVISION}'" in text, f"{label}: not the pinned dataset revision: {log}"
    image = r"Sandbox image prepared: scicode-verified-benchmark:\w+ \(reused=True\)"
    assert re.search(image, text), f"{label}: not the sandbox image built beforehand: {log}"
    graded = GRADED.findall(text)
    assert graded, f"{label}: no graded step in {log}"
    for step, verdict, per_env in graded:
        envs = ast.literal_eval(per_env)
        assert envs, f"{label}: step {step} was graded without a verdict from any environment (per_env {{}}): {log}"
        assert verdict == "PASS" or set(envs) == {"2024", "2025"}, f"{label}: step {step} failed in {sorted(envs)} only"
    LOG.info("%s: %d step(s) graded, each with a verdict per environment, e.g. %s", label, len(graded), graded[0])


def _assert_what_the_case_grades_with(
    label: str, case: Case, runs: list[dict[str, Any]], config: Path, out: Path
) -> None:
    """A case's grading outside the model's answers really ran: SciCode-Verified's sandbox, an LLM judge (and a
    judge that does not answer fails the run, from ``config`` run again next to ``out``)."""
    if case.sandbox:
        _assert_the_sandbox_graded_every_step(label, _eval_log(_run_of(runs, "scicode_verified")["extensions"]))
    if case.judge:
        [judged] = runs
        _assert_the_judge_was_reached_with_its_key(label, judged, _key(case))
        _assert_an_unanswered_judge_fails_the_run(label, config, out.parent / f"{out.name}-judge-unanswered")


def _assert_the_judge_was_reached_with_its_key(label: str, run: Mapping[str, Any], key: str | None) -> None:
    """Every answer went to the judge, and the judge answered: EvalScope records each attempt in the run's reviews,
    and one refused or never answered (a missing or wrong key, a judge down) is a ``transport_error``, for which
    quark-eval fails the run; this reads the records itself. The tiny model's verdicts do not parse
    (``parse_error``), which is fine: it proves the judge answered. The key reached the judge only through the
    environment: EvalScope's record of its config has no key for the judge, and the phase environment quark-eval
    records has it masked."""
    assert key, f"{label}: the judge case needs a server that requires a key (QUARK_EVAL_E2E_API_KEY)"
    [out_dir] = {Path(task["native_output_dir"]) for task in run["extensions"]["evalscope"].values()}
    reviews = [json.loads(line) for path in sorted(out_dir.glob("reviews/*/*.jsonl")) for line in path.open()]
    assert reviews, f"{label}: no reviews in {out_dir}"
    for review in reviews:
        attempts = review["sample_score"]["score"]["metadata"]["judge_attempts"]
        statuses = [attempt["status"] for attempt in attempts]
        assert statuses and "transport_error" not in statuses, f"{label}: the judge was not reached: {statuses}"
    config = yaml.safe_load((out_dir / "configs" / "task_config.yaml").read_text(encoding="utf-8"))
    assert all(model.get("api_key") is None for model in config["judge"]["models"]), f"{label}: a judge key on file"
    phase_env = run["provenance"]["environment"]["phase_env"]
    assert all(env.get("MODELSCOPE_SDK_TOKEN") != key for env in phase_env), f"{label}: the judge key recorded"
    assert any("MODELSCOPE_SDK_TOKEN" in env for env in phase_env), f"{label}: the judge got no key: {phase_env}"
    LOG.info("%s: %d answer(s) judged, the key from the environment only", label, len(reviews))


# A port nothing listens on, on every runner: a judge there refuses every request at once.
CLOSED_JUDGE_URL = "http://127.0.0.1:9/v1"


def _assert_an_unanswered_judge_fails_the_run(name: str, config: Path, out: Path) -> None:
    """The judge case's failure path: its config again, with the judge at a port nothing listens on. EvalScope
    records each judge request as ``transport_error`` and exits 0; quark-eval must fail the workload (exit code 3),
    quoting EvalScope's error, and still write the result."""
    out.mkdir(parents=True, exist_ok=True)
    unanswered = f"workloads[0].args.judge.models[0].api_url={CLOSED_JUDGE_URL}"
    proc = _cli(out, "run", "--config", str(config), "-O", f"output_dir={out.as_posix()}", "-O", unanswered)
    assert proc.returncode == 3, f"{name} (judge unanswered): exit {proc.returncode}: {proc.stderr[-3000:]}"
    [run] = yaml.safe_load((out / "quark_eval_result.yaml").read_text(encoding="utf-8"))["runs"]
    assert run["status"] == "failed", f"{name} (judge unanswered): {run['status']}"
    assert "evalscope's judge did not answer" in run["error"], f"{name} (judge unanswered): {run['error']}"
    assert "APIConnectionError" in run["error"], f"{name} (judge unanswered): not EvalScope's error: {run['error']}"
    LOG.info("%s: a judge that does not answer fails the run: %s", name, run["error"].splitlines()[0])


def _build_the_sandbox_image(name: str, out: Path) -> None:
    """Build SciCode-Verified's sandbox image before the case's runs, with the docker CLI, from the build context
    EvalScope's adapter would write (tests/e2e/scicode_sandbox_image.py: a rootless daemon refuses EvalScope's own
    build), in the evalscope venv quark-eval builds from its lock; the runs must then reuse it."""
    out.mkdir(parents=True, exist_ok=True)
    python = BackendRegistry().resolve("evalscope").native_env().ensure()
    cache = Path(SCICODE_CACHE)
    snapshot = f"datasets--*SciCode-Verified/snapshots/{SCICODE_REVISION}/test_data_cleaned.h5"
    found = sorted((cache / "modelscope" / "datasets").glob(snapshot))
    assert found, f"{name}: no {snapshot} under {cache}: run tests/e2e/scicode_preflight.py first"
    test_data = found[0]
    context = cache / "evalscope" / "scicode_verified" / "docker"  # the config's EVALSCOPE_CACHE
    script = Path(__file__).with_name("scicode_sandbox_image.py")
    built = subprocess.run(
        [str(python), str(script), str(context), str(test_data)],
        capture_output=True,
        encoding="utf-8",
        errors="replace",
        timeout=SANDBOX_RUN_TIMEOUT,
        check=False,
    )
    with (out / "quark-eval.log").open("a", encoding="utf-8") as log:
        log.write(f"$ {python} {script.name} {context} {test_data}\n{built.stdout}{built.stderr}\n")
    assert built.returncode == 0, (
        f"{name}: the sandbox image was not built:\n{built.stdout[-2000:]}\n{built.stderr[-3000:]}"
    )
    LOG.info("%s: %s", name, built.stdout.strip().splitlines()[-1])


def _assert_snapshot(out: Path, config: Path, dash_o: list[str], overrides: list[str], key: list[str]) -> None:
    """The run wrote its effective config with each override under _provenance, and that
    snapshot, with ``key`` (the api key it does not record) added back, re-runs to the same
    commands as the config with the overrides."""
    snapshot = out / "_eval_request.snapshot.yaml"
    changed = {entry["path"]: entry for entry in yaml.safe_load(snapshot.read_text(encoding="utf-8"))["_provenance"]}
    for override in overrides:
        path, value = override.split("=", 1)
        assert path in changed, f"{path} is not in the snapshot's _provenance: {sorted(changed)}"
        assert str(changed[path]["to"]) == value, changed[path]
    given = _cli(out, "run", "--config", str(config), *dash_o, "--dry-run")
    again = _cli(out, "run", "--config", str(snapshot), *key, "--dry-run")
    assert given.returncode == 0 and again.returncode == 0, (given.stderr + again.stderr)[-3000:]
    argv = [line for line in again.stdout.splitlines() if "argv:" in line]
    assert argv and argv == [line for line in given.stdout.splitlines() if "argv:" in line]


def _assert_the_container_ran_and_is_gone(out: Path, name: str, case: Case) -> None:
    """The result says which image the server ran, pinned to its digest (which only the daemon,
    asked about the container by name, gives); the server's log shows it ran in the container and
    served lm-eval there; and quark-eval removed the container once the run was over.

    The log is the docker CLI's output, so the container's own: vLLM listened on the port the
    result's ``model.url`` (the one lm-eval was given) names, as PID 1 of its own PID namespace,
    which a vLLM on the host would never be; and it answered lm-eval's requests, one per sample
    at least. Its access log names the route lm-eval used."""
    result = yaml.safe_load((out / "quark_eval_result.yaml").read_text())
    model, runs = result["model"], result["runs"]
    server = model["server"]
    LOG.info("%s: server %s", name, server)
    for run in runs:  # one server for every workload of the config
        assert run["provenance"]["server"] == server, f"{name}: {run['id']} does not record the server it used"
    assert server["runtime"] == "docker" and server["image"] == _image(case), server
    assert "sha256:" in server["image_digest"], server
    log = Path(server["log"]).read_text()
    port = urlsplit(model["url"]).port
    if case.image == "sglang":
        # SGLang's own log: its launcher listened on the port lm-eval used and answered lm-eval's requests.
        assert "sglang" in log.lower(), f"{name}: no SGLang in the server's log: {log[-2000:]}"
        assert f"0.0.0.0:{port}" in log, f"{name}: the server did not listen on {port}, the port lm-eval used"
        # The server was PID 1 of its own container: its shutdown kills the process tree of parent 1.
        assert "parent_pid=1" in log, f"{name}: the server was not PID 1 of its own namespace: {log[-2000:]}"
        route = "chat/completions" if "_chat" in name else "completions"
        served = re.findall(rf'"POST /v1/{route} HTTP/[\d.]+" 200', log)
        samples = sum((r.get("n_samples") or {}).get("effective") or 0 for run in runs for r in run["results"])
        assert len(served) >= max(samples, 1), f"{name}: {len(served)} answered request(s) for {samples} sample(s)"
        _assert_the_container_is_gone(server["container"])
        return
    assert "Starting vLLM" in log or "Uvicorn running" in log or "Application startup complete" in log, log[-2000:]
    assert f"0.0.0.0:{port}" in log, f"{name}: the server did not listen on {port}, the port lm-eval used"
    assert "(APIServer pid=1)" in log, f"{name}: the server was not PID 1 of its own namespace: {log[-2000:]}"
    served = re.findall(r'"POST /v1/(?:chat/)?completions HTTP/[\d.]+" 200', log)
    # One request per sample at least; a backend that reports no sample count, at least one.
    samples = sum((r.get("n_samples") or {}).get("effective") or 0 for run in runs for r in run["results"])
    assert len(served) >= max(samples, 1), (
        f"{name}: {len(served)} answered request(s) in the server log for {samples} sample(s)"
    )
    _assert_the_container_is_gone(server["container"])


def _assert_the_container_is_gone(container: str) -> None:
    """quark-eval removed the container once the run was over."""
    # check=True: a failed query has an empty answer too, and would show the container gone.
    left = subprocess.run(
        ["docker", "ps", "-aq", "--filter", f"name=^{container}$"], capture_output=True, text=True, check=True
    )
    assert not left.stdout.strip(), f"container {container} was left behind"


def _assert_harbor_ran(name: str, case: Case, run: dict[str, Any]) -> None:
    """A Harbor run's checks, for every URL variant of the case and its Python API run: the score its
    agent earns, the tokens it spent against the scripted server, the pins (the tasks that ran, the
    mini-swe-agent release Harbor installed), and that no trial container is left."""
    harbor = run["extensions"]["harbor"]
    [detail] = harbor["datasets"].values()
    pins = run["provenance"]["pins"]
    tasks = pins["benchmark"]["detail"]["tasks"]
    assert tasks and all(task["digest"].startswith("sha256:") for task in tasks), f"{name}: {pins['benchmark']}"
    if case.tasks == [_TB21]:  # downloaded at the ref, and only the task the filter names ran
        assert pins["benchmark"]["kind"] == "ref" and pins["benchmark"]["value"] == _TB21, pins["benchmark"]
        assert [task["name"] for task in tasks] == [_TB21_TASK], tasks
        downloaded = Path(harbor["job_dir"]).parents[1] / "datasets" / "terminal-bench-2-1"
        assert (downloaded / _TB21_TASK / "task.toml").is_file(), f"{name}: nothing downloaded to {downloaded}"
    else:  # a dataset directory, pinned by the digests Harbor computed for its tasks
        assert pins["benchmark"]["kind"] == "digest" and pins["benchmark"]["detail"]["items"], pins["benchmark"]
    assert pins["images"]["kind"] == "unpinned", pins["images"]
    if harbor["agent"] == "mini-swe-agent":
        agent = pins["agent"]
        assert agent["kind"] == "unpinned", agent
        assert agent["detail"]["version_installed"] == [agent["detail"]["version_requested"]], f"{name}: {agent}"
    else:
        # The agent from the backend's own lock: the harness's digest, and which agent it is.
        agent = pins["agent"]
        assert agent["kind"] == "lock" and agent["value"] == run["provenance"]["environment"]["lock_digest"], pins
        assert agent["detail"]["agent"] == harbor["agent"] and agent["detail"]["package"] == "harbor", agent
    if case.docker:  # a tiny random model: the trial must reach the verifier, whatever it scores
        assert detail["counts"]["not_scorable"] == 0, f"{name}: {detail}"
    else:  # the oracle and the scripted server solve the task, so Harbor's mean is exact
        assert [(m["name"], m["value"]) for m in run["results"][0]["metrics"]] == [("mean", 1.0)], detail
    if case.scripted:
        assert (harbor["tokens"]["n_input_tokens"] or 0) > 0, f"{name}: {harbor['tokens']}"
    _assert_no_trial_containers(name, Path(harbor["job_dir"]))


def _assert_pier_ran(name: str, case: Case, run: dict[str, Any]) -> None:
    """A Pier case's checks: the oracle solves the task, so Pier's mean is exact; DeepSWE's tasks are
    scored by the model, so there the trials must only have reached a verifier. No trial container is left."""
    pier = run["extensions"]["pier"]
    counts = pier["dataset"]["counts"]
    if case.deepswe:
        assert counts["not_scorable"] == 0, f"{name}: {pier['dataset']}"
    else:
        assert counts["pass"] >= 1 and sum(counts.values()) == counts["pass"], f"{name}: {counts}"
        assert {m["value"] for m in run["results"][0]["metrics"]} == {1.0}, run["results"][0]["metrics"]
    _assert_no_trial_containers(name, Path(pier["job_dir"]))


def _assert_no_trial_containers(name: str, job_dir: Path) -> None:
    """No trial of the job ``job_dir`` left a container behind."""
    # Harbor and Pier run each trial as the docker compose project <trial>__env, lowercased and sanitized.
    trials = [path.name for path in job_dir.iterdir() if (path / "result.json").is_file()]
    assert trials, f"{name}: no trial in {job_dir}"
    for trial in trials:
        project = re.sub(r"[^a-z0-9_-]", "-", f"{trial}__env".lower())
        # check=True: a failed query has an empty answer too, and would show the containers gone.
        left = subprocess.run(
            ["docker", "ps", "-aq", "--filter", f"label=com.docker.compose.project={project}"],
            capture_output=True,
            text=True,
            check=True,
        )
        assert not left.stdout.strip(), f"{name}: trial {trial}'s containers were left behind"


def _assert_builds_its_own_venv(case: Case) -> None:
    """The subprocess case is about the venv quark-eval builds from its lock, not one of the user's."""
    if case.subprocess:
        assert not os.environ.get(VLLM_PYTHON_VAR), (
            f"{VLLM_PYTHON_VAR} is set: unset it to build the venv from the lock"
        )


def _assert_the_environments_were_prepared_before_the_server_started(case: Case, stderr: str, label: str) -> None:
    """The order of a run: the backend's environment is ready, then (a subprocess server) its engine
    venv is checked, then the server starts. Read from this run's own stderr, not from the shared
    ``quark-eval.log``, which appends the lines of several invocations."""
    lines = stderr.splitlines()

    def at(text: str) -> int:
        found = [i for i, line in enumerate(lines) if text in line]
        assert found, f"{label}: {text!r} is not in the run's log:\n{stderr[-3000:]}"
        return found[0]

    ready = at(f"backend '{case.backend}': environment ready")
    starting = at("starting server 'main'")
    assert ready < starting, f"{label}: the server started before the backend's environment was ready"
    if case.subprocess:
        checking = at("server 'main': checking the vllm venv")
        assert ready < checking < starting, f"{label}: the engine venv was not checked between them"


def _assert_the_launched_server_is_gone(case: Case, out: Path, name: str) -> None:
    """What a case whose server quark-eval started must show: how it ran, and that it is gone."""
    if case.docker:
        _assert_the_container_ran_and_is_gone(out, name, case)
    if case.subprocess:
        _assert_the_server_ran_from_the_locked_venv_and_is_gone(out, name)


def _vllm_processes(command: Path) -> list[int]:
    """The pids of the processes whose command line names ``command`` (the venv's ``vllm``): the
    server, and the workers it started, since they run the same command line or its child of it."""
    found = []
    for entry in Path("/proc").glob("[0-9]*"):
        try:
            argv = (entry / "cmdline").read_bytes().split(b"\0")
        except OSError:
            continue
        if str(command).encode() in argv and entry.name != str(os.getpid()):
            found.append(int(entry.name))
    return found


def _assert_the_server_ran_from_the_locked_venv_and_is_gone(out: Path, name: str) -> None:
    """The result says the server ran as a subprocess from the venv quark-eval builds from the
    vLLM lock (not an interpreter of the user's own), which `envs list` shows as current; the
    server's log shows vLLM served lm-eval's requests, on the port the result's ``model.url``
    names; and no process of it is left once the run is over, nor its pid file or its record."""
    result = yaml.safe_load((out / "quark_eval_result.yaml").read_text())
    model, [run] = result["model"], result["runs"]
    server = model["server"]
    LOG.info("%s: server %s", name, server)
    assert run["provenance"]["server"] == server, f"{name}: the run does not record the server it used"
    # The config's engine.served_model_name: vLLM listed it (the start checks that), lm-eval sent it.
    assert model["id"] == "tiny-qwen3", f"{name}: the result does not name the served alias: {model}"
    environment = server["environment"]
    assert server["runtime"] == "subprocess" and environment["managed"] is True, server
    assert environment["versions"].get("vllm") and Path(environment["installed"]).is_file(), environment
    python = Path(environment["python"])
    venv = python.parent.parent
    assert venv.name.startswith("vllm-") and (venv / ".quark-eval-ready").exists(), f"not the locked vllm venv: {venv}"
    listed = _cli(out, "envs", "list")
    assert any(line.startswith("current") and str(venv) in line for line in listed.stdout.splitlines()), listed.stdout
    log = Path(server["log"]).read_text()
    assert "Uvicorn running" in log or "Application startup complete" in log, log[-2000:]
    port = urlsplit(model["url"]).port
    assert f":{port}" in log, f"{name}: the server did not listen on {port}, the port lm-eval used"
    served = re.findall(r'"POST /v1/(?:chat/)?completions HTTP/[\d.]+" 200', log)
    samples = sum((r.get("n_samples") or {}).get("effective") or 0 for r in run["results"])
    assert len(served) >= max(samples, 1), f"{name}: {len(served)} answered request(s) for {samples} sample(s)"
    assert not _vllm_processes(python.parent / "vllm"), f"{name}: a vLLM process was left behind"
    assert not Path(server["log"]).with_suffix(".pid").exists(), f"{name}: the pid file was left behind"
    records = list((venv.parent.parent / "servers").glob("*.json"))  # <cache>/envs/<venv> -> <cache>/servers
    assert not records, f"{name}: the server's record was left behind: {records}"


def _assert_provider_in_use(config: Path, name: str, out: Path) -> None:
    proof_file = out / "provider_proof.json"
    proc = _in_lmeval_venv(
        config,
        out,
        f"provider proof ({ONNX_PROVIDER})",
        Path(__file__).with_name("onnx_proof.py"),
        _ENGINE[name],
        ONNX or "",
        ONNX_PROVIDER,
        str(proof_file),
    )
    assert proc.returncode == 0, f"{ONNX_PROVIDER} does not run: {(proc.stderr or proc.stdout)[-2000:]}"
    proof = json.loads(proof_file.read_text(encoding="utf-8"))
    LOG.info("%s: provider proof: %s", name, json.dumps(proof))
    want = ONNX_PROVIDER.lower().removesuffix("executionprovider")
    _check_proof(name, proof, want)
    _check_build_table(config, proof)


def _assert_run_logged_its_provider(run: dict[str, Any], name: str) -> None:
    """The run's own lm-eval process, not a later load of the export, logged that it was set up for
    the provider (quark-eval keeps every phase's output). On the CUDA and ROCm builds lm-eval starts
    through scripts/onnx_launch.py, which logs what it did."""
    stderr = (Path(run["provenance"]["phase_logs"]) / "phase-1.stderr.log").read_text(encoding="utf-8")
    lines = [line for line in stderr.splitlines() if "onnx_launch" in line or "execution provider" in line.lower()]
    LOG.info("%s: the run's own process logged:\n%s", name, "\n".join(lines))
    if ONNX_PROVIDER == "cuda":
        assert "onnx_launch: preloaded the CUDA and cuDNN libraries" in stderr, stderr[-2000:]
        if name == "lmeval_onnx":  # onnxruntime-genai raises by itself, so the launcher has no check to log
            assert "onnx_launch: execution provider in use: CUDAExecutionProvider" in stderr, stderr[-2000:]
    if ONNX_PROVIDER == "amdgpu":
        assert "onnx_launch: set up hip-ep for ONNX Runtime GenAI's amdgpu provider" in stderr, stderr[-2000:]
        # the wheel's EP, not another one an inherited AMDGPU_EP_PATH named
        assert re.search(r"quark_hip_ep[/\\](lib)?amdgpu-ep\.(so|dll)", stderr), stderr[-2000:]
        assert "onnxruntime-genai loads that, not quark-hip-ep's" not in stderr, stderr[-2000:]


def _check_proof(name: str, proof: dict[str, Any], want: str) -> None:
    """``proof`` says the model is on ``want`` (``cpu``, ``cuda`` or ``amdgpu``) and on nothing else."""
    if name == "lmeval_onnx":
        in_use = proof["in_use"]
        assert proof["requested"] in proof["available"], f"{proof['requested']} is not in the wheel: {proof}"
        assert in_use[0] == proof["requested"], f"{want} is not in use: {proof}"
        assert in_use[0].lower().removesuffix("executionprovider") == want, proof
        if want == "cpu":  # nothing but the CPU provider behind it
            assert in_use == ["CPUExecutionProvider"], proof
    else:
        assert str(proof["device_type"]).lower() == want, f"{want} is not in use: {proof}"
        if want == "cuda":
            assert "cuda" in proof["available"], proof


def _check_build_table(config: Path, proof: dict[str, Any]) -> None:
    """The providers quark-eval lists for this build (the ONNX models' ``builds``) are in the wheel
    the lock installs."""
    from quark_eval.backends import lmeval
    from quark_eval.backends.lmeval.models.onnx import OnnxGenaiModel, OnnxRuntimeModel
    from quark_eval.config import EvalRequest

    request = EvalRequest.load(config)
    wl = request.workloads[0]
    accelerator = lmeval.LmEvalBackend().native_env(wl, request.service_for(wl)).accelerator
    assert accelerator is not None
    tables = (OnnxRuntimeModel if proof["engine"] == "onnxruntime" else OnnxGenaiModel).builds
    listed = tables[accelerator].providers
    assert listed <= set(proof["available"]), f"{accelerator} build lists {sorted(listed)}: {proof['available']}"


def _in_lmeval_venv(config: Path, out: Path, label: str, script: Path, *args: str) -> subprocess.CompletedProcess[str]:
    """Run ``script`` with the interpreter and environment quark-eval gives lm-eval for ``config``."""
    from quark_eval.backends.lmeval import LmEvalBackend
    from quark_eval.config import EvalRequest

    request = EvalRequest.load(config)
    phase = LmEvalBackend().build_invocation(request, request.workloads[0], out).phases[0]
    proc = subprocess.run(
        [phase.argv[0], str(script), *args], capture_output=True, encoding="utf-8", env={**os.environ, **phase.env}
    )
    with (out / "quark-eval.log").open("a", encoding="utf-8") as log:
        log.write(f"$ {label} in {phase.argv[0]}\n{proc.stdout}{proc.stderr}\n")
    return proc


def _assert_the_run_is_identified_and_timed(label: str, written: dict[str, Any]) -> None:
    """The result says which run it was and when it ran (QUARK-1343): one ``run_id``, in the
    result's own provenance and in each of its runs', and ``timing`` (``started`` and ``finished``
    in UTC, ``duration_seconds``) for the whole run and for each workload, which ran within it."""
    whole = written["provenance"]
    assert re.fullmatch(r"[0-9a-f]{32}", str(whole.get("run_id"))), f"{label}: run_id {whole.get('run_id')!r}"
    timings = [whole["timing"], *(run["provenance"]["timing"] for run in written["runs"])]
    LOG.info("%s: run %s, timing %s", label, whole["run_id"], json.dumps(timings))
    for timing in timings:
        for at in ("started", "finished"):
            assert datetime.fromisoformat(timing[at]).utcoffset() == timedelta(0), f"{label}: {timing}"
        assert 0 <= timing["duration_seconds"] <= whole["timing"]["duration_seconds"], f"{label}: {timings}"
    for run in written["runs"]:
        assert run["provenance"]["run_id"] == whole["run_id"], f"{label}: {run['provenance']['run_id']}"


def _assert_the_machine_is_recorded(name: str, case: Case, written: dict[str, Any]) -> None:
    """The result says what machine the run ran on (QUARK-1732): its OS and CPU, and on a GPU
    runner each GPU's model and the version of its driver. A case whose model is served by
    someone else (an ``api`` service) did not run here, so the result names no machine."""
    if case.api:
        assert "machine" not in written["provenance"], f"{name}: a machine recorded for a model served elsewhere"
        return
    machine = written["provenance"]["machine"]
    LOG.info("%s: ran on %s", name, json.dumps(machine))
    assert machine["os"]["arch"] and machine["cpu"].get("logical_cores"), f"{name}: {machine}"
    if not GPU:
        return
    assert machine["gpus"], f"{name}: no GPU recorded on a GPU runner: {machine}"
    for gpu in machine["gpus"]:
        assert gpu.get("model") and not gpu["model"].startswith("PCI "), f"{name}: a GPU without its model: {machine}"
        if gpu["vendor"] == "AMD" and sys.platform != "win32":
            assert gpu.get("target", "").startswith("gfx"), f"{name}: an AMD GPU without its gfx target: {machine}"
    if sys.platform == "win32":  # WMI gives each adapter its own driver version
        assert all(gpu.get("driver_version") for gpu in machine["gpus"]), f"{name}: no GPU driver version: {machine}"
        return
    named = {"AMD": "amdgpu", "NVIDIA": "nvidia"}
    for vendor in {gpu["vendor"] for gpu in machine["gpus"]}:
        assert machine["drivers"].get(named[vendor]), f"{name}: no {vendor} driver: {machine}"


def _assert_the_core_recorded_what_it_ran_from(name: str, case: Case, run: dict[str, Any], venv: Path) -> None:
    """The result records what the backend ran from, written by quark-eval itself, not the
    backend (QUARK-1725): its managed venv and the digest of the lock it was built from, the
    installed version of its evaluator as the run's ``backend.version``, and everything installed,
    in a file next to the phase logs. Logged, so the job log shows what each case ran with."""
    environment = run["provenance"]["environment"]
    assert environment["managed"] is True and environment["venv"] == venv.name, environment
    assert environment["lock_digest"] and environment["lock_digest"] in venv.name, environment
    installed = Path(environment["installed"])
    assert installed.is_file(), f"{name}: no installed list at {installed}"
    environ = Path(environment["environ"]).read_text().splitlines()
    assert "PYTHONUTF8=1" in environ, f"{name}: the environment file does not show what the backend got"
    package = BackendRegistry().resolve(case.backend).info.package
    if package is not None:
        assert environment["versions"].get(package), f"{name}: {package} is not in {environment['versions']}"
        assert run["backend"]["version"] not in (None, "?"), run["backend"]
    LOG.info("%s: ran from %s\n%s", name, json.dumps(environment), installed.read_text().rstrip() or "(no packages)")


def _assert_the_backend_ran_in_its_image(name: str, case: Case, run: dict[str, Any], started: datetime) -> None:
    """The backend ran in containers of :py:data:`BACKEND_IMAGE`, as the daemon itself shows: it started
    containers carrying the workload's label from that image, by the id the run pulled, during the
    case (the command line's run and the Python API's), and none of them is left. The result records
    the image by its digest, what the image has installed (read in a throwaway container of it), and
    the environment the container got: quark-eval's UTF-8 settings, and none of the runner's own
    variables."""
    environment = run["provenance"]["environment"]
    LOG.info("%s: ran from %s", name, json.dumps(environment))
    assert environment["image"] == BACKEND_IMAGE and environment["managed"] is False, environment
    assert environment["image_id"].startswith("sha256:"), environment
    assert "@sha256:" in environment["image_digest"], environment  # pulled from a registry
    assert "unmanaged_interpreter" not in run["provenance"], run["provenance"]
    installed = Path(environment["installed"])
    assert installed.is_file() and "quark-eval" not in installed.read_text(), f"{name}: {installed}"
    received = dict(line.split("=", 1) for line in Path(environment["environ"]).read_text().splitlines())
    assert received.get("PYTHONUTF8") == "1", received
    assert not [key for key in received if key.startswith(("GITHUB_", "RUNNER_"))], (
        f"{name}: the runner's own env reached the container"
    )
    label = f"quark-eval.workload={run['id']}"
    until = datetime.now(UTC)
    events = subprocess.run(
        ["docker", "events", "--since", started.isoformat(), "--until", until.isoformat(),
         "--filter", "type=container", "--filter", "event=start", "--filter", f"label={label}",
         "--format", "{{json .Actor.Attributes}}"],
        capture_output=True, text=True, check=True,
    ).stdout.split("\n")  # fmt: skip
    ran = [json.loads(line) for line in events if line.strip()]
    LOG.info("%s: containers the daemon started for %s: %s", name, label, [(a["name"], a["image"]) for a in ran])
    # By the id of the image the run pulled, so a tag that moves during the run changes nothing.
    assert len(ran) >= 2 and all(a["image"] == environment["image_id"] for a in ran), f"{name}: {ran}"
    labels = environment.get("labels", {})  # the run-wide ones and the workload's, as the run recorded them
    assert all(labels.items() <= a.items() for a in ran), f"{name}: labels {labels} missing: {ran}"
    left = subprocess.run(
        ["docker", "ps", "-aq", "--filter", f"label={label}"], capture_output=True, text=True, check=True
    )
    assert not left.stdout.strip(), f"{name}: containers left behind: {left.stdout.split()}"


def _launched(case: Case, text: str) -> str:
    """A launched case's config, ``text``, with its server's key; and for a docker server, this
    runner's Hugging Face setup (``_hugging_face``), QUARK_EVAL_E2E_DOCKER_ARGS and CI's labels."""
    data = yaml.safe_load(text)
    if case.key:
        data["services"]["main"]["engine"]["api_key"] = DOCKER_API_KEY
    if case.docker:
        _hugging_face(data["services"]["main"]["runtime"])
    if case.docker and DOCKER_ARGS:
        data["services"]["main"]["runtime"]["args"] = DOCKER_ARGS
    if case.docker and LABELS:
        # Run-wide, unless the backend starts containers that cannot carry them (swe-bench),
        # which such a run refuses: then on the server's container alone.
        caps = BackendRegistry().resolve(case.backend).capabilities()
        if caps.creates_containers and not caps.honors_container_labels:
            data["services"]["main"]["runtime"]["labels"] = LABELS
        else:
            data["containers"] = {"labels": LABELS}
    return str(yaml.safe_dump(data, sort_keys=False))


def _hugging_face(runtime: dict[str, Any]) -> None:
    """Give a container this runner's Hugging Face setup, which quark-eval forwards to no container:
    its settings in ``runtime.env`` as ``${VAR}`` (so a token's value stays out of the config file
    and the snapshot), and ``runtime.volumes`` mounting its cache, and the model when it is outside
    it, at the same path."""
    env = runtime.setdefault("env", {})
    for name in ("HF_HOME", "HF_HUB_OFFLINE", "HF_TOKEN"):
        if name in os.environ:
            env.setdefault(name, f"${{{name}}}")
    hf_home = os.environ.get("HF_HOME")
    paths = [(Path(hf_home), "rw")] if hf_home and os.path.isdir(hf_home) else []
    if MODEL and os.path.exists(MODEL) and not any(Path(MODEL).resolve().is_relative_to(p.resolve()) for p, _ in paths):
        paths.append((Path(MODEL).resolve(), "ro"))
    volumes = runtime.setdefault("volumes", [])
    volumes += [f"{p.as_posix()}:{p.as_posix()}:{mode}" for p, mode in paths]


def _in_image(case: Case, text: str) -> str:
    """An ``in_image`` case's config, ``text``, with the runner's Hugging Face setup (``_hugging_face``),
    which its containers would not get otherwise, unless the case is the refusal of an unmounted cache;
    and CI's labels on its containers, for the job's cleanup."""
    data = yaml.safe_load(text)
    if not case.refused:
        _hugging_face(data["workloads"][0]["runtime"])
    if LABELS:
        data["containers"] = {"labels": LABELS}
    return str(yaml.safe_dump(data, sort_keys=False))


_PROBE = """import json, os, pathlib
here = pathlib.Path(__file__).resolve().parent
dri = "/dev/dri"
stat = os.statvfs("/dev/shm")
pathlib.Path("container_probe.json").write_text(json.dumps({
    "volume": str(here),
    "volume_read": here.is_dir(),
    "volume_writable": os.access(here, os.W_OK),
    "shm_bytes": stat.f_blocks * stat.f_frsize,
    "kfd": os.path.exists("/dev/kfd"),
    "render_nodes": sorted(n for n in os.listdir(dri) if n.startswith("renderD")) if os.path.isdir(dri) else [],
    "env": {k: os.environ[k] for k in ("HIP_VISIBLE_DEVICES", "CUDA_VISIBLE_DEVICES") if k in os.environ},
}))
"""


def _probe(out: Path) -> Path:
    """The probe directory of a ``probe`` case: its ``sitecustomize.py`` runs at the start of the
    backend's interpreter in the container (the directory is on its ``PYTHONPATH``) and writes what
    the container sees to ``container_probe.json`` in the working directory."""
    probe = out / "probe"
    probe.mkdir(parents=True, exist_ok=True)
    (probe / "sitecustomize.py").write_text(_PROBE, encoding="utf-8")
    return probe.resolve()


def _unmounted(out: Path) -> Path:
    """A directory of this machine that a ``refused`` case names as its Hugging Face cache, unmounted:
    beside ``out``, the output directory, which its containers do get."""
    path = out.parent / f"{out.name}-hf-not-mounted"
    path.mkdir(parents=True, exist_ok=True)
    return path.resolve()


def _assert_the_container_got_what_it_was_given(name: str, run: dict[str, Any]) -> None:
    """What the backend's container got, as it saw it from inside (``_PROBE``): the probe volume,
    read-only; a ``/dev/shm`` of ``runtime.shm_size`` (256m); on a ROCm runner the GPU's device nodes,
    passed one by one. The run records the same: the mounts, the shared memory and the GPUs."""
    workdir = Path(run["provenance"]["phase_logs"]).parent
    probe = json.loads((workdir / "container_probe.json").read_text(encoding="utf-8"))
    LOG.info("%s: the container saw %s", name, json.dumps(probe))
    assert probe["volume_read"] and not probe["volume_writable"], probe  # runtime.volumes, ro
    assert probe["shm_bytes"] == 256 * 1024 * 1024, probe
    if AMD_GPU:
        assert probe["kfd"] and probe["render_nodes"], probe
    environment = run["provenance"]["environment"]
    gpus = [int(os.environ.get("QUARK_EVAL_E2E_GPUS") or 0)]  # what _write_config's GPUS gave the case
    assert environment["shm_size"] == "256m" and environment["gpus"] == gpus, environment
    assert any(m["source"] == "runtime.volumes" and m["mode"] == "ro" for m in environment["mounts"]), environment


def _assert_refused_before_any_work(name: str, case: Case, out: Path) -> None:
    """A ``refused`` case: quark-eval stops when it plans, before any work, with the message the case
    names: exit code 1 from the command line, for a run and a dry run alike (with the case's ``cli_env``),
    and the same error from the Python API. It writes no result, installs nothing (into an empty cache of
    its own) and, for a case with a container, starts none (the backend's, for a case in an image; else
    the server's)."""
    assert case.refused is not None
    config, _, _ = _write_config(name, None, out)
    cache = out / "refused-cache"
    env = {**dict(case.cli_env), "QUARK_EVAL_CACHE": str(cache)}
    started = datetime.now(UTC)
    for dry_run in ((), ("--dry-run",)):
        proc = _cli(out, "run", "--config", str(config), "-O", f"output_dir={out.as_posix()}", *dry_run, env=env)
        LOG.info("%s%s: refused, as expected: %s", name, " (dry run)" if dry_run else "", proc.stderr.strip())
        assert proc.returncode == 1 and case.refused in proc.stderr, proc.stderr[-3000:]
    _assert_the_api_refuses_it_too(case, config, out, env)
    assert not (out / "quark_eval_result.yaml").exists()
    assert not (cache / "envs").exists() or not any((cache / "envs").iterdir()), f"{name}: it installed something"
    if not (case.in_image or case.docker):
        return
    label = "quark-eval.workload=unmounted" if case.in_image else "quark-eval.service=main"
    events = subprocess.run(
        ["docker", "events", "--since", started.isoformat(), "--until", datetime.now(UTC).isoformat(),
         "--filter", "type=container", "--filter", "event=start", "--filter", f"label={label}"],
        capture_output=True, text=True, check=True,
    ).stdout  # fmt: skip
    assert not events.strip(), f"{name}: a container started: {events}"


def _assert_planned_with_its_warning(name: str, case: Case, out: Path) -> None:
    """A ``planned`` case: quark-eval plans it, warning with what the case names, from the command line (a dry run,
    exit 0, with the case's ``cli_env``) and from the Python API (``Evaluator.plan``, its ``plan.warnings``), on the
    ROCm build without an optional extra. It writes no result and installs nothing (into an empty cache of its
    own)."""
    assert case.planned is not None
    from quark_eval import EvalRequest, Evaluator, ReducedBuildWarning

    config, _, _ = _write_config(name, None, out)
    cache = out / "planned-cache"
    env = {**dict(case.cli_env), "QUARK_EVAL_CACHE": str(cache)}
    proc = _cli(out, "run", "--config", str(config), "-O", f"output_dir={out.as_posix()}", "--dry-run", env=env)
    LOG.info("%s (dry run): %s", name, proc.stderr.strip())
    assert proc.returncode == 0 and case.planned in proc.stderr, proc.stderr[-3000:]
    saved = {key: os.environ.get(key) for key in env}
    os.environ.update(env)
    try:
        with pytest.warns(ReducedBuildWarning, match=re.escape(case.planned)):
            plan = Evaluator(cache_dir=cache).plan(EvalRequest.load(config, overrides={"output_dir": str(out)}))
    finally:
        for key, value in saved.items():
            if value is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = value
    [planned] = plan.workloads
    venv = planned.interpreter.managed_venv
    assert venv is not None and (venv.accelerator, venv.extras) == (Accelerator.ROCM, ()), planned.interpreter.python
    assert not (out / "quark_eval_result.yaml").exists()
    assert not (cache / "envs").exists() or not any((cache / "envs").iterdir()), f"{name}: it installed something"


def _assert_the_api_refuses_it_too(case: Case, config: Path, out: Path, env: Mapping[str, str]) -> None:
    """The refused case's config, loaded and run from Python with the same environment, raises the
    error the command line printed, before any work."""
    from quark_eval import EvalRequest, Evaluator, QuarkEvalError

    saved = {key: os.environ.get(key) for key in env}
    os.environ.update(env)
    try:
        with pytest.raises(QuarkEvalError) as refused:
            Evaluator().run(EvalRequest.load(config, overrides={"output_dir": str(out)}))
    finally:
        for key, value in saved.items():
            if value is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = value
    assert case.refused in str(refused.value), str(refused.value)


def _assert_every_layer_is_pinned_or_says_why(name: str, case: Case, run: dict[str, Any]) -> None:
    """The result says how each layer of the run was pinned (QUARK-1703), under ``provenance.pins``:
    the harness by the lock its venv was built from; a server quark-eval launches by its image digest
    or its venv's lock, one it does not launch as recorded; the layers the backend declares; and
    nothing for a layer the run does not have (a server for a model loaded in-process, extensions
    without ``ext``). Every pin has what its kind needs. Logged, so the job log shows the table."""
    provenance = run["provenance"]
    pins = provenance["pins"]
    in_process = {"pytorch", "onnxruntime", "onnxruntime-genai"}
    # A case with no service (swe_bench_gold grades the reference patches) has no model and no server.
    services = yaml.safe_load((CONFIGS / f"{name}.yaml").read_text()).get("services") or {}
    engines = {svc["engine"]["type"] for svc in services.values()}
    expected = {
        Layer.HARNESS.value,
        *(layer.value for layer in BackendRegistry().resolve(case.backend).layers),
    }
    if services:
        expected.add(Layer.MODEL.value)
    else:  # no model, so no agent drives one (swe_bench_gold): a declared layer the workload does not use
        expected.discard(Layer.AGENT.value)
    if services and not engines <= in_process:  # a model the backend loads itself has no server
        expected.add(Layer.SERVER.value)
    assert set(pins) == expected, f"{name}: pins for {sorted(pins)}, expected {sorted(expected)}"
    if case.in_image:  # the image it ran in, by the digest the daemon gave
        harness = {"kind": "digest", "value": provenance["environment"]["image_digest"]}
        assert {k: pins["harness"].get(k) for k in harness} == harness, pins["harness"]
    else:
        assert pins["harness"] == {"kind": "lock", "value": provenance["environment"]["lock_digest"]}, pins["harness"]
    if case.backend == "swe-bench" and services:  # the agent from the backend's own lock: the harness's digest
        agent = pins["agent"]
        assert agent["kind"] == "lock" and agent["value"] == pins["harness"]["value"], agent
        assert agent["detail"]["package"] == "mini-swe-agent" and agent["detail"]["version"], agent
    for layer, pin in pins.items():
        kind = PinKind(pin["kind"])
        if kind in (PinKind.LOCK, PinKind.REF, PinKind.DIGEST):
            assert pin.get("value"), f"{name}: {layer} is {kind.value} with no value"
        else:
            assert pin.get("reason"), f"{name}: {layer} is {kind.value} with no reason"
    if case.docker:
        server = provenance["server"]
        assert pins["server"]["kind"] == "digest" and pins["server"]["value"] == server["image_digest"], pins["server"]
    elif case.subprocess:
        assert pins["server"] == {"kind": "lock", "value": provenance["server"]["environment"]["lock_digest"]}, pins
    elif case.served:
        assert pins["server"]["kind"] == "recorded" and urlsplit(pins["server"]["detail"]["url"]).hostname, pins[
            "server"
        ]
    LOG.info("%s: pins\n%s", name, "\n".join(f"  {layer:<10} {json.dumps(pin)}" for layer, pin in pins.items()))


def _cli(
    out: Path, *args: str, timeout: float | None = None, env: Mapping[str, str] | None = None
) -> subprocess.CompletedProcess[str]:
    """Run `quark-eval <args>` and append its output to the case's log; with a ``timeout``, a run that
    does not finish in that many seconds fails the case, quoting what it had printed. ``env`` is set
    on top of this process's environment."""
    try:
        proc = subprocess.run(
            # The package under test by its real name: quark.experimental.eval where a host mounts it
            # (tests/utils/tree.py).
            [sys.executable, "-m", _cli_module.__name__, *args],
            capture_output=True,
            encoding="utf-8",
            timeout=timeout,
            env={**os.environ, **env} if env else None,
            stdin=subprocess.DEVNULL,  # no terminal: nothing is ever asked, as in CI
        )
    except subprocess.TimeoutExpired as exc:
        said = exc.stderr.decode("utf-8", "replace") if isinstance(exc.stderr, bytes) else exc.stderr or ""
        command = f"quark-eval {' '.join(args)}"
        raise AssertionError(f"`{command}` did not finish in {timeout:.0f} s:\n{said[-3000:]}") from exc
    with (out / "quark-eval.log").open("a", encoding="utf-8") as log:
        log.write(f"$ quark-eval {' '.join(args)}\n{proc.stdout}{proc.stderr}\n")
    return proc
