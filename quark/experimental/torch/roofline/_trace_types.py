#
# Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
#
"""Shared types for Kineto events and their decoded attribution metadata."""

from typing import Any

TraceEvent = dict[str, Any]
# Device event, enclosing step, optional compute region, optional CPU launch.
AttributedKernel = tuple[TraceEvent, TraceEvent, TraceEvent | None, TraceEvent | None]
TraceStream = tuple[Any, Any]
