#
# Copyright (C) 2025 - 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
#

# quark-cli framework core (QUARK-681). Small classes, one concern each:
#   params / validation   typed recipe parameters (flags, API kwargs, JSON Schema)
#   support_matrix        allowlist of tested combinations (pure check)
#   recipe / registry     the Recipe object and pluggable discovery
#   host / installer / environment / lock   where a recipe runs (plan is pure; prepare installs)
#   runner / child        in-process or venv execution with params.json / result.json
#   errors / presenters / prompts / recipe_command   exit codes and the CLI adapter
# Kept import-light: nothing here imports torch or other recipe backends.
