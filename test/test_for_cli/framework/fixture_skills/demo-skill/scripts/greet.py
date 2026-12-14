#
# Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
#
"""The skill's own helper: the command imports it as the skill's agent would run it."""


def greet(name: str) -> str:
    return f"hello {name}"
