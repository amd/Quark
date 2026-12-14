# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
"""End to end: a tiny real evaluation per backend through `quark-eval run`.

Each case builds its backend's venv from the lock, really runs the evaluator, and parses its
output. Scores are meaningless (tiny random model): a case passes when its run completes with
metrics for the expected tasks; then `quark-eval envs list` must show the venv it built as
current, and `quark-eval envs clean` must remove it. CI runs every case as its own job
(.github/workflows/e2e-weekly.yml); locally, run one with
`pytest "tests/e2e/test_e2e_backends.py::test_backend[<case>]"`.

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
QUARK_EVAL_VLLM_PYTHON unset, and pins the server to QUARK_EVAL_E2E_GPUS as the docker cases do.
Docker cases (a server quark-eval
starts in a container) need QUARK_EVAL_E2E_DOCKER_IMAGE, an image with vLLM, and run where the
docker CLI reaches a daemon (on the host, not in a container); they pin the server to
QUARK_EVAL_E2E_GPUS (else HIP_VISIBLE_DEVICES, else 0) with the machine's own variable
(HIP_VISIBLE_DEVICES on ROCm, CUDA_VISIBLE_DEVICES on NVIDIA) and add QUARK_EVAL_E2E_DOCKER_ARGS
(shell words) to `docker run`. With
QUARK_EVAL_ACCELERATOR set, the other backends' venvs must be that accelerator's. Outputs go to
QUARK_EVAL_E2E_OUT if set.
"""

from __future__ import annotations

import json
import logging
import os
import re
import shlex
import subprocess
import sys
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path
from string import Template
from typing import Any, NamedTuple
from urllib.parse import urlsplit

import pytest
import yaml

from quark_eval.docker_runtime import DockerRuntime
from quark_eval.envs import VenvCache
from quark_eval.host import Host
from quark_eval.pins import Layer, PinKind
from quark_eval.registry import BackendRegistry
from quark_eval.subprocess_runtime import SubprocessRuntime

LOG = logging.getLogger(__name__)
CONFIGS = Path(__file__).parent / "configs"
VLLM_PYTHON_VAR = "QUARK_EVAL_VLLM_PYTHON"

MODEL = os.environ.get("QUARK_EVAL_E2E_MODEL")
DOCKER_IMAGE = os.environ.get("QUARK_EVAL_E2E_DOCKER_IMAGE")
SGLANG_IMAGE = os.environ.get("QUARK_EVAL_E2E_SGLANG_IMAGE")
DOCKER_ARGS = shlex.split(os.environ.get("QUARK_EVAL_E2E_DOCKER_ARGS", ""))
URL = os.environ.get("QUARK_EVAL_E2E_URL", "").rstrip("/")
API_KEY = os.environ.get("QUARK_EVAL_E2E_API_KEY")
# The key a Docker case's server requires (engine.api_key): every request lm-eval sends must
# carry it, or the run fails.
DOCKER_API_KEY = API_KEY or "quark-eval-e2e-docker-key"
ONNX = os.environ.get("QUARK_EVAL_E2E_ONNX")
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
    image: str = "vllm"
    """Which engine's image a docker case runs: ``vllm`` (QUARK_EVAL_E2E_DOCKER_IMAGE) or ``sglang``
    (QUARK_EVAL_E2E_SGLANG_IMAGE). SGLang takes no api key, so its case sets ``key=False``."""

    @property
    def api(self) -> bool:
        """The case reaches its model through an ``api`` service, which quark-eval does not run:
        the served cases, and echo, whose placeholder service is never called."""
        return self.served or self.backend == "echo"

    @property
    def launched(self) -> bool:
        """quark-eval starts the case's server, in a container or as a subprocess."""
        return self.docker or self.subprocess


# lm-eval's limit is 2 in the YAML; -O lowers it, and the result must show it.
_LIMIT = ("workloads[0].args.limit=1",)


CASES = {
    "echo": Case("echo", ["a"], served=False),
    "lmeval_in_process": Case("lm-eval", ["lambada_openai"], served=False, overrides=_LIMIT, samples=1),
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
    "nemo_docker": Case("nemo", ["gsm8k"], served=False, docker=True),
    "bfcl_docker": Case("bfcl", ["simple_python"], served=False, docker=True, key=False),
    "evalscope_docker": Case("evalscope", ["gsm8k"], served=False, docker=True),
    # NeMo and EvalScope speak chat completions only.
    "nemo": Case("nemo", ["gsm8k"], served=True, variants=(BASE, SLASH, CHAT)),
    "nemo_quick": Case("nemo", ["gsm8k"], served=True, variants=(BASE, CHAT)),
    "bfcl": Case("bfcl", ["simple_python"], served=True, variants=(BASE, SLASH, CHAT, COMPLETIONS)),
    "evalscope": Case("evalscope", ["gsm8k"], served=True, variants=(BASE, SLASH, CHAT)),
}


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


def _refusal(case: Case, host: str) -> tuple[str, str] | None:
    """Why the case's combination does not run on ``host``, as quark-eval names the part that
    refuses (``backend 'nemo'``, ``runtime 'docker'``, ``runtime 'subprocess'``) and its reason; None when
    it runs there. The backend is checked first, as quark-eval does."""
    reason = BackendRegistry().resolve(case.backend).unsupported_hosts.get(host)
    if reason:
        return f"backend '{case.backend}'", reason
    reason = DockerRuntime.unsupported_hosts.get(host) if case.docker else None
    if reason:
        return "runtime 'docker'", reason
    reason = SubprocessRuntime.unsupported_hosts.get(host) if case.subprocess else None
    return ("runtime 'subprocess'", reason) if reason else None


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
    for i, variant in enumerate(case.variants or (None,)):
        out = root / variant.name if variant else root
        config, written = _run(name, case, variant, out)
        [run] = written["runs"]
        if i == 0:  # the same run from Python, once per case
            api_out = root / (f"{variant.name}-api" if variant else "api")
            _run_api(name, case, variant, config, written, api_out)
            _assert_the_launched_server_is_gone(case, api_out, f"{name} (api)")  # the API launched its own too
    venv_name = Path(run["provenance"]["env_spec"]).parent.parent.name  # <venv>/bin/python or <venv>/Scripts/python.exe
    if name == "lmeval_in_process" and AMD_GPU and not ACCELERATOR:
        assert venv_name.endswith("-rocm"), "lm-eval did not get the ROCm torch build"
    if case.onnx:  # the provider picks the build, whatever the machine has
        build = "cpu" if ONNX_PROVIDER == "cpu" else ACCELERATOR or _BUILD.get(ONNX_PROVIDER, ONNX_PROVIDER)
        assert venv_name.endswith(f"-{build}"), f"lm-eval did not get its {build} venv"  # cuda: cuda or cuda12
    elif case.backend == "lm-eval" and ACCELERATOR:
        assert venv_name.endswith(f"-{ACCELERATOR}"), f"lm-eval did not get its {ACCELERATOR} venv"
    if case.onnx:
        _assert_provider_in_use(config, name, out)
        _assert_run_logged_its_provider(run, name)
    _assert_the_launched_server_is_gone(case, out, name)

    # Then the venv the runs built: listed as current, and removed by `envs clean`.
    assert "unmanaged_interpreter" not in run["provenance"], f"{name} ran outside its managed venv"
    venv = Path(run["provenance"]["env_spec"]).parent.parent
    assert (venv / ".quark-eval-ready").exists(), f"{name} did not run in a managed venv: {venv}"
    _assert_the_core_recorded_what_it_ran_from(name, case, run, venv)
    _assert_every_layer_is_pinned_or_says_why(name, case, run)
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


def _write_config(name: str, variant: Variant | None, out: Path) -> tuple[Path, str, Path]:
    """Write case ``name``'s config, as ``variant`` names the server, into ``out``; return it, its
    text, and the decoy output_dir it names (see ``_run``)."""
    case = CASES[name]
    out.mkdir(parents=True, exist_ok=True)
    config = out / "config.yaml"
    decoy = out / "output_dir-from-yaml"
    template = Template((CONFIGS / f"{name}.yaml").read_text(encoding="utf-8"))
    text = template.substitute(
        # Paths with forward slashes, which Windows takes too: a backslash in a YAML string is an escape.
        MODEL=Path(MODEL).as_posix() if MODEL else "",
        URL=URL or "http://unused/v1",
        ONNX=Path(ONNX).as_posix() if ONNX else "",
        ONNX_PROVIDER=ONNX_PROVIDER,
        OUT=decoy.as_posix(),
        DEVICE="cuda" if GPU else "cpu",
        IMAGE=_image(case) or "",
        GPU_VAR="HIP_VISIBLE_DEVICES" if AMD_GPU else "CUDA_VISIBLE_DEVICES",
        GPUS=os.environ.get("QUARK_EVAL_E2E_GPUS") or os.environ.get("HIP_VISIBLE_DEVICES") or "0",
    )
    if case.launched:
        data = yaml.safe_load(text)
        if case.key:
            data["services"]["main"]["engine"]["api_key"] = DOCKER_API_KEY
        if case.docker and DOCKER_ARGS:
            data["services"]["main"]["runtime"]["args"] = DOCKER_ARGS
        text = yaml.safe_dump(data, sort_keys=False)
    if variant is not None:
        data = yaml.safe_load(text)
        engine = data["services"]["main"]["engine"]
        engine["url"] = URL + variant.route
        if API_KEY:
            engine["api_key"] = API_KEY
        engine.update(variant.engine)
        data["workloads"][0].setdefault("args", {}).update(variant.args)
        text = yaml.safe_dump(data, sort_keys=False)
    config.write_text(text, encoding="utf-8")
    return config, text, decoy


def _run(name: str, case: Case, variant: Variant | None, out: Path) -> tuple[Path, dict[str, Any]]:
    """Run case ``name``'s config, as ``variant`` names the server, into ``out``; return the config
    and the result it wrote once its run completed with metrics for every task. The config's
    output_dir is a decoy: ``-O output_dir=`` sets the real one (with the case's own overrides),
    so a broken ``-O`` fails every case."""
    config, text, decoy = _write_config(name, variant, out)
    label = f"{name}/{variant.name}" if variant else name
    if variant is not None:
        engine = {**yaml.safe_load(text)["services"]["main"]["engine"], "api_key": "***"}
        LOG.info("%s: service engine %s, args %s", label, json.dumps(engine), json.dumps(dict(variant.args)))
    overrides = [f"output_dir={out.as_posix()}", *case.overrides]
    dash_o = [arg for override in overrides for arg in ("-O", override)]
    proc = _cli(out, "run", "--config", str(config), *dash_o)
    assert proc.returncode == 0, f"{label}: {proc.stderr[-3000:]}"
    assert not decoy.exists(), f"{label}: -O output_dir did not win over the config's"
    if case.launched:
        _assert_the_environments_were_prepared_before_the_server_started(case, proc.stderr, label)

    written = yaml.safe_load((out / "quark_eval_result.yaml").read_text(encoding="utf-8"))
    # Paths compared as paths: the output_dir is given with forward slashes, which Windows takes too.
    assert Path(written["config"]["eval_request_ref"]) == out / "_eval_request.snapshot.yaml"
    assert written["config"]["config_hash"].startswith("sha256:")
    [run] = written["runs"]
    assert run["backend"]["name"] == case.backend
    assert run["status"] == "completed", f"{label}: {run.get('error')}"
    assert [r["task"] for r in run["results"]] == case.tasks
    for result in run["results"]:
        assert result["metrics"], f"{label} {result['task']}: no metrics"
        if case.samples is not None:
            effective = result["n_samples"]["effective"]
            assert effective == case.samples, f"{label}: {case.overrides} did not reach the backend ({effective})"
    # The snapshot leaves the api key out; re-running it means adding the key back, as its header says.
    if case.launched:
        key = ["-O", f"services.main.engine.api_key={DOCKER_API_KEY}"] if case.key else []
    else:
        key = ["-O", f"services.main.engine.api_key={API_KEY}"] if variant is not None and API_KEY else []
    _assert_snapshot(out, config, dash_o, overrides, key)
    return config, written


def _run_api(name: str, case: Case, variant: Variant | None, config: Path, cli: dict[str, Any], out: Path) -> None:
    """Run the same config from Python, as a user of the API would: ``EvalRequest.load`` with the
    case's overrides as Python values, then ``Evaluator().run``. It must complete like the command
    line's run (same backend, tasks, metric names and sample counts; the values may differ on a
    GPU), return the result it wrote, and record the overrides as made from Python. It is the
    same evaluation in another ``output_dir``, so its ``config_hash`` is the command line's."""
    from quark_eval import EvalRequest, Evaluator, QuarkResult

    label = f"{name}/{variant.name} (api)" if variant else f"{name} (api)"
    overrides = {"output_dir": str(out), **{p: yaml.safe_load(v) for p, v in (o.split("=", 1) for o in case.overrides)}}
    result = Evaluator().run(EvalRequest.load(config, overrides=overrides))
    assert not result.failed, f"{label}: {[run.error for run in result.failed]}"
    assert result.path == out / QuarkResult.FILE and QuarkResult.load(result.path).model_dump() == result.model_dump()
    assert result.snapshot_path == out / "_eval_request.snapshot.yaml"
    assert result.config["config_hash"] == cli["config"]["config_hash"], label
    [run] = result.runs
    cli_run = cli["runs"][0]
    assert (run.id, run.backend["name"], run.status) == (cli_run["id"], case.backend, "completed")
    assert [r.task for r in run.results] == [r["task"] for r in cli_run["results"]] == case.tasks

    def shape(results: list[dict[str, Any]]) -> list[tuple[str, list[tuple[str, Any]], Any]]:
        return [(r["task"], sorted((m["name"], m["filter"]) for m in r["metrics"]), r["n_samples"]) for r in results]

    assert shape([r.model_dump() for r in run.results]) == shape(cli_run["results"]), label
    recorded = {e["path"]: e for e in yaml.safe_load(result.snapshot_path.read_text(encoding="utf-8"))["_provenance"]}
    for path in overrides:
        assert recorded[path]["source"] == "api", f"{label}: {recorded.get(path)}"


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
    model, [run] = result["model"], result["runs"]
    server = model["server"]
    LOG.info("%s: server %s", name, server)
    assert run["provenance"]["server"] == server, f"{name}: the run does not record the server it used"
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
        samples = sum((r.get("n_samples") or {}).get("effective") or 0 for r in run["results"])
        assert len(served) >= max(samples, 1), f"{name}: {len(served)} answered request(s) for {samples} sample(s)"
        _assert_the_container_is_gone(server["container"])
        return
    assert "Starting vLLM" in log or "Uvicorn running" in log or "Application startup complete" in log, log[-2000:]
    assert f"0.0.0.0:{port}" in log, f"{name}: the server did not listen on {port}, the port lm-eval used"
    assert "(APIServer pid=1)" in log, f"{name}: the server was not PID 1 of its own namespace: {log[-2000:]}"
    served = re.findall(r'"POST /v1/(?:chat/)?completions HTTP/[\d.]+" 200', log)
    # One request per sample at least; a backend that reports no sample count, at least one.
    samples = sum((r.get("n_samples") or {}).get("effective") or 0 for r in run["results"])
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


def _assert_every_layer_is_pinned_or_says_why(name: str, case: Case, run: dict[str, Any]) -> None:
    """The result says how each layer of the run was pinned (QUARK-1703), under ``provenance.pins``:
    the harness by the lock its venv was built from; a server quark-eval launches by its image digest
    or its venv's lock, one it does not launch as recorded; the layers the backend declares; and
    nothing for a layer the run does not have (a server for a model loaded in-process, extensions
    without ``ext``). Every pin has what its kind needs. Logged, so the job log shows the table."""
    provenance = run["provenance"]
    pins = provenance["pins"]
    in_process = {"pytorch", "onnxruntime", "onnxruntime-genai"}
    engines = {
        svc["engine"]["type"] for svc in yaml.safe_load((CONFIGS / f"{name}.yaml").read_text())["services"].values()
    }
    expected = {
        Layer.HARNESS.value,
        Layer.MODEL.value,
        *(layer.value for layer in BackendRegistry().resolve(case.backend).layers),
    }
    if not engines <= in_process:  # a model the backend loads itself has no server
        expected.add(Layer.SERVER.value)
    assert set(pins) == expected, f"{name}: pins for {sorted(pins)}, expected {sorted(expected)}"
    assert pins["harness"] == {"kind": "lock", "value": provenance["environment"]["lock_digest"]}, pins["harness"]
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


def _cli(out: Path, *args: str) -> subprocess.CompletedProcess[str]:
    """Run `quark-eval <args>` and append its output to the case's log."""
    proc = subprocess.run([sys.executable, "-m", "quark_eval.cli", *args], capture_output=True, encoding="utf-8")
    with (out / "quark-eval.log").open("a", encoding="utf-8") as log:
        log.write(f"$ quark-eval {' '.join(args)}\n{proc.stdout}{proc.stderr}\n")
    return proc
