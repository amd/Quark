# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
#
# Run one end-to-end case (tests/e2e/test_e2e_backends.py) on Windows, from the repository root: the
# Windows counterpart of run_in_container.sh.
# Usage: run_windows.ps1 <case> <serve: true|false> [<api key: true|false>]
# A case whose backend does not run on Windows (unsupported_hosts) passes when quark-eval refuses
# it, saying why, before any work: it needs no server.
#
# Environment: E2E_ROOT (scratch dir), MODEL_ID, MODEL_REVISION; optional HF_HOME (the
# Hugging Face cache; a scratch one otherwise), HF_CACHE_SOURCE (a read-only cache to copy the
# cases' entries from, see hf_cache.py), HF_HUB_OFFLINE / HF_TOKEN, QUARK_EVAL_E2E_OUT (where
# results and logs go), QUARK_EVAL_E2E_ONNX_PROVIDER (the ONNX cases' execution provider) and
# QUARK_EVAL_E2E_MODEL (for a case that never reads the model, e.g. a refusal: used as given, and
# the Hugging Face cache is left alone).
#
# Reproducible: the model is pinned to a commit, the backends' packages and the server's to their
# locks, and every case decodes greedily. lm-eval runs on the host's AMD GPU when quark-eval
# detects one (ROCm), else on the CPU; the model server always runs on the CPU.

param(
    [Parameter(Mandatory)][string]$Case,
    [Parameter(Mandatory)][ValidateSet("true", "false")][string]$Serve,
    [ValidateSet("true", "false")][string]$RequireKey = "true"  # false for bfcl, whose readiness probe sends no key
)

$ErrorActionPreference = "Stop"
foreach ($name in "E2E_ROOT", "MODEL_ID", "MODEL_REVISION") {
    if (-not [Environment]::GetEnvironmentVariable($name)) { throw "$name is not set." }
}

function Invoke-Native {
    # Run a command and stop on a non-zero exit, which PowerShell does not do for native commands.
    $command, $arguments = $args
    & $command @arguments
    if ($LASTEXITCODE -ne 0) { throw "exit $LASTEXITCODE`: $command $arguments" }
}

$root = $env:E2E_ROOT
if (-not $env:HF_HOME) { $env:HF_HOME = Join-Path $root "hf" }
$env:QUARK_EVAL_CACHE = Join-Path $root "quark-eval-cache"
$logs = if ($env:QUARK_EVAL_E2E_OUT) { $env:QUARK_EVAL_E2E_OUT } else { Join-Path $root "out" }
New-Item -ItemType Directory -Force -Path $root, $logs | Out-Null

# quark-eval in its own venv, as a user would install it: it brings everything each backend needs
# (it builds their venvs with the uv it depends on). The host needs no Python (the V100 fleet has
# none): a pinned uv, checked against its release's digest, provides one. huggingface_hub is only
# for hf_cache.py.
$uvVersion = "0.13.6"
$uvZip = Join-Path $root "uv.zip"
$uvRelease = "https://github.com/astral-sh/uv/releases/download/$uvVersion/uv-x86_64-pc-windows-msvc.zip"
$ProgressPreference = "SilentlyContinue"  # Invoke-WebRequest's progress bar slows the download down
Invoke-WebRequest $uvRelease -OutFile $uvZip
Invoke-WebRequest "$uvRelease.sha256" -OutFile "$uvZip.sha256"  # binary to Invoke-WebRequest: read it as a file
$digest = (Get-Content "$uvZip.sha256" -Raw).Split()[0]
if ((Get-FileHash $uvZip -Algorithm SHA256).Hash -ne $digest) { throw "uv $uvVersion does not match its release digest." }
Expand-Archive $uvZip -DestinationPath (Join-Path $root "uv") -Force
$uv = Join-Path $root "uv\uv.exe"
$venv = Join-Path $root "venv"
Invoke-Native $uv venv --quiet --managed-python --python 3.14 $venv
$python = Join-Path $venv "Scripts\python.exe"
Invoke-Native $uv pip install --quiet --python $python -e ".[dev]" huggingface_hub

# The model's snapshot in the Hugging Face cache, after copying in (HF_CACHE_SOURCE) and checking
# what the cases read.
if (-not $env:QUARK_EVAL_E2E_MODEL) {
    $model = & $python tests/e2e/hf_cache.py
    if ($LASTEXITCODE -ne 0) { throw "the Hugging Face cache is missing what the cases read." }
    $env:QUARK_EVAL_E2E_MODEL = $model
}

if ($Case -like "lmeval_onnx*") {
    # A Model Builder export of the same model, with the pinned toolchain run_in_container.sh uses
    # (onnx_builder.txt), so both systems export the same graph.
    $onnx = Join-Path $root "onnx"
    Invoke-Native $uv run --quiet --no-project --python 3.12 `
        --index-strategy unsafe-best-match --extra-index-url https://download.pytorch.org/whl/cpu `
        --with-requirements tests/e2e/onnx_builder.txt `
        python -I -m onnxruntime_genai.models.builder -m $model -o $onnx -p fp32 -e cpu -c (Join-Path $root "onnx-cache")
    $env:QUARK_EVAL_E2E_ONNX = $onnx
}

$server = $null
if ($Serve -eq "true") {
    # The served cases' endpoint: the repository's CPU OpenAI-compatible server (no vLLM on
    # Windows), run in lm-eval's venv (its torch and transformers, pinned), which quark-eval builds
    # as for a run, in a cache of its own: the lm-eval cases remove theirs. Served from the model's
    # path, so the served model name is the path, which bfcl also sends. It requires a key, as the
    # Linux jobs' vLLM does, so every case proves its backend sends the service's api_key; bfcl's
    # does not (bfcl polls /v1/models without its key). A host can run several runner instances,
    # whose jobs share its loopback: each server takes a free port, and only a server a cancelled
    # job of this runner left behind (its command line names this runner's scratch dir) is stopped.
    $mine = "*$([WildcardPattern]::Escape($root))*"
    Get-CimInstance Win32_Process |
        Where-Object { $_.CommandLine -like "*tiny_openai_server.py*" -and $_.CommandLine -like $mine } |
        ForEach-Object { Stop-Process -Id $_.ProcessId -Force -ErrorAction SilentlyContinue }
    $env:QUARK_EVAL_CACHE = Join-Path $root "server-cache"
    $serverPython = & $python -c "from quark_eval.registry import BackendRegistry; print(BackendRegistry().resolve('lm-eval').native_env().ensure())"
    if ($LASTEXITCODE -ne 0) { throw "building lm-eval's venv for the model server failed." }
    $env:QUARK_EVAL_CACHE = Join-Path $root "quark-eval-cache"
    $apiKey = if ($RequireKey -eq "true") { "quark-eval-e2e-key" } else { $null }  # not a secret: loopback, this job only
    $listener = [System.Net.Sockets.TcpListener]::new([System.Net.IPAddress]::Loopback, 0)
    $listener.Start()
    $port = $listener.LocalEndpoint.Port
    $listener.Stop()
    $serverArgs = @("tools/tiny_openai_server.py", "--port", $port, "--model", "`"$model`"")
    if ($apiKey) { $serverArgs += @("--api-key", $apiKey) }
    $server = Start-Process -FilePath $serverPython -PassThru -NoNewWindow -ArgumentList $serverArgs `
        -RedirectStandardOutput (Join-Path $logs "server.out.log") -RedirectStandardError (Join-Path $logs "server.log")
}
try {
    if ($server) {
        $url = "http://127.0.0.1:$port/v1"
        $auth = if ($apiKey) { @{ Authorization = "Bearer $apiKey" } } else { @{} }
        $ready = $false
        foreach ($attempt in 1..150) {
            if ($server.HasExited) { break }
            try { Invoke-RestMethod "$url/models" -Headers $auth -TimeoutSec 2 | Out-Null; $ready = $true; break } catch { Start-Sleep 2 }
        }
        if (-not $ready) {
            Get-Content (Join-Path $logs "server.log") -Tail 50
            throw "the model server did not start."
        }
        $env:QUARK_EVAL_E2E_URL = $url
        if ($apiKey) {
            # A request without the key must be refused, or the cases would pass without sending it.
            $status = (Invoke-WebRequest "$url/models" -SkipHttpErrorCheck -TimeoutSec 5).StatusCode
            if ($status -ne 401) { throw "the model server answered $status without the api key, expected 401." }
            $env:QUARK_EVAL_E2E_API_KEY = $apiKey
        }
    }
    # log_cli: what the tests log (an expected refusal, the provider proof) goes into the job log.
    Invoke-Native $python -m pytest -p no:cacheprovider -v -rs -o log_cli=true --log-cli-level=INFO `
        "tests/e2e/test_e2e_backends.py::test_backend[$Case]"
}
finally {
    if ($server) { Stop-Process -Id $server.Id -Force -ErrorAction SilentlyContinue }
}
