#
# Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
#
"""`transformers` is a peer dependency, and `safetensors` and `accelerate` are optional: `import quark.torch`
and non-LLM quantization must work without any of them.

An environment without them has none of the packages that require them either (`diffusers` requires
`safetensors`, `compressed-tensors` requires `transformers`, ...), so the test hides those too: every
installed distribution that depends on a hidden one, directly or not, as read from the installed
metadata. Whatever else the test image holds, the check stays "as if never installed"."""

import subprocess
import sys

_SCRIPT = """
import importlib.metadata as metadata
import re
import sys

OPTIONAL = {"transformers", "safetensors", "accelerate"}

def canonical(name):
    return re.sub(r"[-_.]+", "-", name).lower()

def requirement_name(requirement):
    return canonical(re.split(r"[ ;<>=!~\\[(@]", requirement.strip(), maxsplit=1)[0])

requires = {}
for dist in metadata.distributions():
    name = canonical(dist.metadata["Name"] or "")
    if name and not name.startswith("amd-quark"):  # the package under test is imported from the checkout
        requires[name] = {requirement_name(r) for r in dist.requires or () if "extra ==" not in r}
hidden = set(OPTIONAL)
while True:
    more = {name for name, deps in requires.items() if name not in hidden and deps & hidden}
    if not more:
        break
    hidden |= more
modules = {m for m, dists in metadata.packages_distributions().items() if any(canonical(d) in hidden for d in dists)}
modules |= {name.replace("-", "_") for name in OPTIONAL}
for module in modules:
    sys.modules[module] = None  # behave as if it were not installed
print("hidden:", sorted(hidden))

import torch
import torch.nn as nn

import quark.torch
# Modules that reference the optional packages; each must import without them.
import quark.torch.integrations.compressed_tensors.loading
import quark.torch.utils.llm.compatibility
import quark.torch.utils.llm.module_replacement.dbrx_expert
from quark.torch import ModelQuantizer
from quark.torch.quantization import OCP_MXFP4Spec
from quark.torch.quantization.config.config import QConfig, QLayerConfig

model = nn.Sequential(nn.Linear(64, 64), nn.ReLU(), nn.Linear(64, 16)).eval()
spec = OCP_MXFP4Spec(ch_axis=-1, is_dynamic=False).to_quantization_spec()
quantized = ModelQuantizer(QConfig(global_quant_config=QLayerConfig(weight=spec))).quantize_model(model)
with torch.no_grad():
    quantized(torch.randn(2, 64))
print("OK", quark.torch.__file__)
"""


def test_quark_torch_works_without_transformers() -> None:
    result = subprocess.run([sys.executable, "-c", _SCRIPT], capture_output=True, text=True)
    assert result.returncode == 0, result.stderr[-3000:]
    assert "OK" in result.stdout
    assert "'transformers'" in result.stdout and "'safetensors'" in result.stdout  # they were really hidden
