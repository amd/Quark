#
# Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
#
from __future__ import annotations

from quark.torch.kernel.hw_emulation.gguf_formats.base import GgufBlockFormat
from quark.torch.kernel.hw_emulation.gguf_formats.iq2_s import IQ2_S
from quark.torch.kernel.hw_emulation.gguf_formats.iq2_xs import IQ2_XS
from quark.torch.kernel.hw_emulation.gguf_formats.iq2_xxs import IQ2_XXS
from quark.torch.kernel.hw_emulation.gguf_formats.iq4_nl import IQ4_NL
from quark.torch.kernel.hw_emulation.gguf_formats.iq4_xs import IQ4_XS
from quark.torch.kernel.hw_emulation.gguf_formats.q2_0 import Q2_0, Q2_0Imatrix
from quark.torch.kernel.hw_emulation.gguf_formats.q4_0 import Q4_0
from quark.torch.kernel.hw_emulation.gguf_formats.q4_1 import Q4_1
from quark.torch.kernel.hw_emulation.gguf_formats.q4_k import Q4_K
from quark.torch.kernel.hw_emulation.gguf_formats.q5_0 import Q5_0
from quark.torch.kernel.hw_emulation.gguf_formats.q5_1 import Q5_1
from quark.torch.kernel.hw_emulation.gguf_formats.q5_k import Q5_K
from quark.torch.kernel.hw_emulation.gguf_formats.q6_k import Q6_K
from quark.torch.kernel.hw_emulation.gguf_formats.q8_0 import Q8_0

_FORMATS: dict[str, GgufBlockFormat] = {
    fmt.name: fmt
    for fmt in (
        Q2_0(),
        Q2_0Imatrix(),
        Q4_0(),
        Q4_1(),
        IQ4_NL(),
        IQ4_XS(),
        Q4_K(),
        Q5_0(),
        Q5_1(),
        Q5_K(),
        Q6_K(),
        Q8_0(),
        IQ2_XXS(),
        IQ2_XS(),
        IQ2_S(),
    )
}


def get_gguf_format(name: str) -> GgufBlockFormat:
    try:
        return _FORMATS[name.lower()]
    except KeyError:
        raise ValueError(f"Unsupported GGUF block format '{name}'. Available: {sorted(_FORMATS)}.") from None


def list_gguf_formats() -> list[str]:
    return sorted(_FORMATS)


__all__ = ["GgufBlockFormat", "get_gguf_format", "list_gguf_formats"]
