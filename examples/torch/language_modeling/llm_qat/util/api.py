#
# Copyright (C) 2023, Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
#

from quark.torch import ModelQuantizer
from quark.torch.quantization.config.config import QConfig, QLayerConfig, QTensorConfig
from quark.torch.quantization.config.type import Dtype, QSchemeType, RoundType, ScaleType
from quark.torch.quantization.observer.observer import PerGroupMinMaxObserver


def weight_only_quantize(model, loader, quant_scheme, group_size):
    if quant_scheme in ["w_uint4_asym", "w_int4_sym"]:
        dtype = Dtype.uint4 if "uint4" in quant_scheme else Dtype.int4
        symmetric = "asym" not in quant_scheme
        WEIGHT_SPEC = QTensorConfig(
            dtype=dtype,
            observer_cls=PerGroupMinMaxObserver,
            symmetric=symmetric,
            scale_type=ScaleType.float,
            round_method=RoundType.half_even,
            qscheme=QSchemeType.per_group,
            ch_axis=1,
            is_dynamic=False,
            group_size=group_size,
        )
    else:
        raise Exception(f"Not implement for other quant scheme {quant_scheme}")

    QUANT_SPEC = QLayerConfig(weight=WEIGHT_SPEC)
    quant_config = QConfig(global_quant_config=QUANT_SPEC)

    quantizer = ModelQuantizer(quant_config)

    model = quantizer.quantize_model(model, loader)
    model = quantizer.freeze(model)

    return model, quant_config
