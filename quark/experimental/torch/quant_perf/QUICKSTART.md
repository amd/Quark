# Quant-Perf Quick Start (ROCm)

Requires Docker with ROCm GPU access, an available MI350X/MI355X GPU, a complete
local copy of `Qwen/Qwen3.5-35B-A3B`, and access to the source/package repositories.
These commands use GPU 0 and TP=1.

## 1. Start Docker (host)

```bash
export MODEL_DIR=/absolute/path/to/Qwen3.5-35B-A3B
export WORK_DIR="$HOME/quant-perf-work"
mkdir -p "$WORK_DIR/runs"

docker pull vllm/vllm-openai-rocm:v0.25.0
docker run -it --name quark-quant-perf \
  --device=/dev/kfd --device=/dev/dri --group-add video \
  --ipc=host --network=host \
  --cap-add=SYS_PTRACE --security-opt seccomp=unconfined \
  --ulimit memlock=-1 --ulimit stack=67108864 \
  --mount "type=bind,src=$WORK_DIR,dst=/workspace" \
  --mount "type=bind,src=$MODEL_DIR,dst=/models/Qwen3.5-35B-A3B,readonly" \
  --workdir /workspace --entrypoint /bin/bash \
  vllm/vllm-openai-rocm:v0.25.0
```

## 2. Install a coding agent (container)

Install Claude Code or Codex inside the container and complete its authentication
setup. The default kernel optimizer uses Claude Code 2.1.177 or newer,
even if Codex is your primary agent.

## 3. Install Quark and dependencies (container)

Run subsequent commands inside the container. Keep the image's PyTorch, vLLM,
AITER, and FlyDSL versions. Use `main` or a release branch that includes Quant-Perf.
The constraints below list the validated runtime versions for this image.
Default `profile_roofline` search needs PyTorch/Kineto GPU tracing and the ROCm
profiling runtime, even with performance optimization disabled. The image
supplies this stack; the quick check below verifies GPU access and Kineto availability.

```bash
export QUARK_REF=main  # Or the desired release branch name.
git clone --branch "$QUARK_REF" https://github.com/AMD-NeuralOpt/Quark.git /workspace/Quark
cd /workspace/Quark
export PATH="$HOME/.local/bin:$PATH"
apt-get update
apt-get install -y libcairo2-dev pkg-config

python - <<'PYTHON'
import vllm
import torch

assert torch.version.hip and torch.cuda.is_available()
assert torch.profiler.kineto_available()
x = torch.ones(1, device="cuda")
torch.cuda.synchronize()
print(x.item())
PYTHON
cat > /workspace/runtime-constraints.txt <<'EOF'
torch==2.11.0+gitd0c8b1f
vllm==0.25.0+rocm723
amd-aiter==0.1.16.post2
flydsl==0.2.0
grpcio==1.78.0
grpcio-status==1.78.0
EOF
export PIP_CONSTRAINT=/workspace/runtime-constraints.txt
python -m pip install pycairo
python -m pip install --no-build-isolation -e ".[quant_perf]"
python -m pip check
```

## 4. Prepare profiling and optimization tools

Install [TraceLens](https://github.com/AMD-AGI/TraceLens#quick-start) for bottleneck
analysis if this run enters PerfOpt. It is separate from the GPU tracing used by
Profile Roofline. GEAK setup is optional; see the [README](README.md#runtime-components).

```bash
python -m pip install "git+https://github.com/AMD-AGI/TraceLens.git@v1.0.0"
export CLAUDE_BIN="$(command -v claude)"
claude --version  # Requires >= 2.1.177.
python - <<'PYTHON'
from TraceLens import TreePerfAnalyzer
from TraceLens.EventReplay.event_replay import EventReplayer

print("TraceLens OK")
PYTHON
python -m pip check
```

## 5. Configure AMD LLM Gateway (when needed)

Quark uses the AMD LLM Gateway when kernel optimization or LLM-assisted repair
runs. Claude Code authentication does not provide these variables. In the same
container shell that will launch your agent, run:

```bash
read -rsp "AMD LLM Gateway key: " AMD_LLM_API_KEY
export AMD_LLM_API_KEY
export AMD_LLM_USER="your.name@amd.com"
```

At the prompt, paste your gateway key and press Enter; `read -s` keeps it hidden.
Replace `your.name@amd.com` with your AMD email address. These exports apply to
the current shell and its child processes, so set them again after opening a new
shell. Do not save the key in the repository.

## 6. Start your agent and run a prompt

Launch your installed agent inside the container:

```bash
cd /workspace/Quark
claude
# Or: codex
```

Replace MI350X with MI355X if applicable. Quant-Perf uses `profile_roofline`
for search and Claude Code for kernel optimization by default. In this workflow,
the accepted candidate's roofline prediction supplies the throughput target;
measured gain determines whether kernel optimization is needed.

### Prompt

```text
Quantize /models/Qwen3.5-35B-A3B with vLLM on MI350X GPU 0 and tensor parallelism 1.
Search at most 5 configurations using MXFP4 and PTPC-FP8 with native KV cache.
Screen each configuration on 64 GSM8K samples; evaluate the original and exported
models on all 1319 samples and require no more than 5% relative accuracy loss.
Optimize throughput after the accuracy gate.
Use input/output length 1024/1024 and concurrency 64.
Save the session to /workspace/runs/qwen35-accuracy-performance.
```

### Equivalent CLI command

```bash
cd /workspace/Quark
quark-quant-perf \
  --model /models/Qwen3.5-35B-A3B \
  --framework vllm --gpu-type mi350x --gpu-id 0 \
  --vllm-extra-arg "--tensor-parallel-size 1" \
  --layer-precision-candidates mxfp4 ptpc_fp8 \
  --kv-cache-precision-candidates native \
  --max-search-candidates 5 \
  --search-gsm8k-num-samples 64 --gsm8k-num-samples 1319 \
  --accuracy-gap 0.05 --performance-mode optimize \
  --isl 1024 --osl 1024 --bench-concurrency 64 \
  --workspace-source auto \
  --session-dir /workspace/runs/qwen35-accuracy-performance
```

### Outputs

Session directory: `/workspace/runs/qwen35-accuracy-performance`
(host: `$WORK_DIR/runs/qwen35-accuracy-performance`).

| Final artifact | Contents |
|---|---|
| `quant_ckpt/` | Selected exported checkpoint with quantized weights, configuration, and tokenizer files. |
| `reports/final.md` / `reports/final.json` | Accuracy, baseline/quantized/final throughput, resolved target, achieved gain, and retained changes. |
| `session_report.md` / `session_breakdown.json` | Detailed report and structured evidence for throughput and optimization attempts. |

If the final gain is below the automatic target after accuracy passes, the
terminal status is `perf_failed`; final reports and the checkpoint are still produced.
For measurement-only or fixed PTQ, see the [README](README.md#cli-usage).

### Accuracy only

Replace `--performance-mode optimize` with `--performance-mode off` in the CLI.
In the prompt, omit the throughput optimization and workload lines. Use a new
session directory, such as `/workspace/runs/qwen35-accuracy`, in both.
This mode stops after the exported-checkpoint accuracy gate and skips throughput
measurement and kernel optimization. Skip step 4; step 5 is needed only for
LLM-assisted repair. The profiling requirements in step 3 still apply.

## 7. Inspect or resume with the agent

```text
Check /workspace/runs/qwen35-accuracy-performance and report its current progress.
If interrupted and non-terminal, resume it with the same settings.
When finished, summarize reports/final.md and show the checkpoint path.
```

Use a new session directory for a new experiment.
