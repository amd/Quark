# Copyright (C) 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Optional ``pyvaisw`` dependency of the embedded_quant contrib.

Only the Iriz-backed features (ONNX/Iriz equivalence and Deep Quantization) need
``pyvaisw``. Everything else in this contrib must stay importable without it.
"""

from typing import NoReturn

PYVAISW_MISSING_MESSAGE = (
    "amd-pyvaisw is not installed. It is required by the Iriz-backed features of "
    "quark.contrib.embedded_quant (ONNX/Iriz equivalence and Deep Quantization). Install it with "
    "`pip install -r quark/contrib/embedded_quant/requirements.txt`."
)


def raise_pyvaisw_import_error(error: ModuleNotFoundError) -> NoReturn:
    """Re-raise ``error`` with an install hint when ``pyvaisw`` itself is missing.

    Any other missing module, such as a missing dependency of an installed pyvaisw, is
    re-raised unchanged.
    """
    if error.name != "pyvaisw":
        raise error
    raise ModuleNotFoundError(PYVAISW_MISSING_MESSAGE, name="pyvaisw") from error
