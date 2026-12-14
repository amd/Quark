# SPDX-License-Identifier: MIT
# Copyright (c) 2020 Jun Li
# Modifications copyright(c) 2024 Advanced Micro Devices,Inc. All rights reserved.
#
# Adapted from stiefel_optimizer.py, gutils.py, and utils.py at commit
# 214f16c222fe9a2a8217d33019ac301a004d18c7 of:
# https://github.com/JunLi-Galios/Optimization-on-Stiefel-Manifold-via-Cayley-Transform
#
# Permission is hereby granted, free of charge, to any person obtaining a copy
# of this software and associated documentation files (the "Software"), to deal
# in the Software without restriction, including without limitation the rights
# to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
# copies of the Software, and to permit persons to whom the Software is
# furnished to do so, subject to the following conditions:
#
# The above copyright notice and this permission notice shall be included in all
# copies or substantial portions of the Software.
#
# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
# IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
# FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
# AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
# LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
# OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
# SOFTWARE.

import random
from collections.abc import Callable
from typing import Any

import torch
from torch.optim.optimizer import Iterable, Optimizer

from quark.common.utils.log import ScreenLogger

logger = ScreenLogger(__name__)


def norm(v: torch.Tensor, dim: int = 1) -> Any:
    assert len(v.size()) == 2
    return v.norm(p=2, dim=dim, keepdim=True)


def unit(v: torch.Tensor, dim: int = 1, eps: float = 1e-8) -> tuple[torch.Tensor, Any]:
    vnorm = norm(v, dim)
    return v / vnorm.add(eps), vnorm


def matrix_norm_one(W: torch.Tensor) -> torch.Tensor:
    out = torch.abs(W)
    out = torch.sum(out, dim=0)
    out = torch.max(out)
    return out


def Cayley_loop(X: torch.Tensor, W: torch.Tensor, tan_vec: torch.Tensor, t: float) -> torch.Tensor:
    [n, p] = X.size()
    Y = X + t * tan_vec
    for i in range(5):
        Y = X + t * torch.matmul(W, 0.5 * (X + Y))

    return Y.t()


def qr_retraction(tan_vec: torch.Tensor) -> torch.Tensor:  # tan_vec, p-by-n, p <= n
    [p, n] = tan_vec.size()
    tan_vec.t_()
    # Use torch.linalg.qr in place of upstream's deprecated torch.qr.
    q, r = torch.linalg.qr(tan_vec)
    d = torch.diag(r, 0)
    ph = d.sign()
    q *= ph.expand_as(q)
    q.t_()

    return q


episilon = 1e-8


class SGDG(Optimizer):
    """Cayley SGD for weight matrices with orthonormal rows.

    Only Stiefel parameter groups are supported. Use :class:`torch.optim.SGD`
    for unconstrained parameters.

    :param Iterable params: Parameters to optimize or dictionaries defining parameter groups.
    :param float lr: Learning rate.
    :param int momentum: Momentum factor. Defaults to ``0``.
    :param int dampening: Legacy plain-SGD option. Does not affect the Cayley update. Defaults to ``0``.
    :param int weight_decay: Legacy plain-SGD option. Ignored. Defaults to ``0``.
    :param bool nesterov: Legacy plain-SGD option. If enabled, requires positive momentum and zero dampening but does not affect the Cayley update. Defaults to ``False``.
    :param bool stiefel: Enable Stiefel updates. Must be ``True`` for each parameter group, even though the legacy default is ``False``.
    :param int omega: Reserved orthogonality regularization factor. Ignored. Defaults to ``0``.
    :param float | None grad_clip: Reserved gradient clipping threshold. Ignored. Defaults to ``None``.
    """

    def __init__(
        self,
        params: Iterable[torch.Tensor],
        lr: float,
        momentum: int = 0,
        dampening: int = 0,
        weight_decay: int = 0,
        nesterov: bool = False,
        stiefel: bool = False,
        omega: int = 0,
        grad_clip: float | None = None,
    ) -> None:
        if nesterov and (momentum <= 0 or dampening != 0):
            raise ValueError("Nesterov momentum requires a momentum and zero dampening")

        # Keep upstream's group defaults, including zero for the unused omega option.
        defaults = {
            "lr": lr,
            "momentum": momentum,
            "dampening": dampening,
            "weight_decay": weight_decay,
            "nesterov": nesterov,
            "stiefel": stiefel,
            "omega": 0,
            "grad_clip": grad_clip,
        }
        super().__init__(params, defaults)

    def __setstate__(self, state: dict[str, Any]) -> None:
        super().__setstate__(state)
        for group in self.param_groups:
            group.setdefault("nesterov", False)

    def step(self, closure: Callable | None = None) -> Any:  # type: ignore[type-arg]
        """Perform a single optimization step.

        :param Callable | None closure: Optional callable that reevaluates the model and returns the loss.
        :returns: The closure's return value, or ``None`` if no closure was supplied.
        :raises ValueError: If a parameter with a gradient is not in a Stiefel group or its matrix has more rows than columns.
        """
        loss = None
        if closure is not None:
            loss = closure()

        for group in self.param_groups:
            momentum = group["momentum"]
            stiefel = group["stiefel"]

            logger.debug(f"lr in SGDG: {group['lr']}")

            for p in group["params"]:
                if p.grad is None:
                    continue

                unity, _ = unit(p.data.view(p.size()[0], -1))
                if stiefel and unity.size()[0] <= unity.size()[1]:
                    rand_num = random.randint(1, 101)
                    if rand_num == 1:
                        unity = qr_retraction(unity)

                    g = p.grad.data.view(p.size()[0], -1)

                    lr = group["lr"]

                    param_state = self.state[p]
                    if "momentum_buffer" not in param_state:
                        param_state["momentum_buffer"] = torch.zeros(g.t().size())
                        if p.is_cuda:
                            param_state["momentum_buffer"] = param_state["momentum_buffer"].cuda()

                    V = param_state["momentum_buffer"]
                    V = momentum * V - g.t()
                    MX = torch.mm(V, unity)
                    XMX = torch.mm(unity, MX)
                    XXMX = torch.mm(unity.t(), XMX)
                    W_hat = MX - 0.5 * XXMX
                    W = W_hat - W_hat.t()
                    t = 0.5 * 2 / (matrix_norm_one(W) + episilon)
                    alpha = min(t, lr)

                    p_new = Cayley_loop(unity.t(), W, V, alpha)
                    V_new = torch.mm(W, unity.t())  # n-by-p
                    #                     check_identity(p_new.t())
                    p.data.copy_(p_new.view(p.size()))
                    V.copy_(V_new)

                else:
                    raise ValueError("SGDG requires stiefel=True and at least as many columns as rows")

        return loss
