#!/usr/bin/env bash
#
# Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
#
# Thin wrapper: EAGLE-4 stage-1 training for Qwen3.8-27B. The shared pipeline does the work.
set -euo pipefail
PROFILE_DIR="$(cd "$(dirname "$0")" && pwd)"
export RUNNER_PROFILE="qwen3_8_27b_best_recipe"
export CONFIG_DIR="${CONFIG_DIR:-$PROFILE_DIR/configs}"
export TRAIN_CONFIG="${TRAIN_CONFIG:-$CONFIG_DIR/qwen3_8_27b_eagle4.yaml}"
export DRAFT_CONFIG_SOURCE="${DRAFT_CONFIG_SOURCE:-$CONFIG_DIR/qwen3_8_27b_eagle4_draft.json}"
export DRAFT_CONFIG_MODEL="Qwen3.8-27B"
export DRAFT_CONFIG_REQUIRED="1"
export BASE_MODEL="${BASE_MODEL:-Qwen/Qwen3.8-27B}"
export CHAT_TEMPLATE="${CHAT_TEMPLATE:-qwen3.8-thinking}"
export TARGET_TP_SIZE="${TARGET_TP_SIZE:-${target_tp_size:-1}}"
export TARGET_EMBEDDING_KEY="${TARGET_EMBEDDING_KEY:-model.language_model.embed_tokens.weight}"
export TARGET_LM_HEAD_KEY="${TARGET_LM_HEAD_KEY:-lm_head.weight}"
export TARGET_NORM_KEY="${TARGET_NORM_KEY:-model.language_model.norm.weight}"
export EXPORT_VLLM="${EXPORT_VLLM:-0}"
export SKIP_BENCH="${SKIP_BENCH:-1}"
export PROMPT_OPENS_THINK="${PROMPT_OPENS_THINK:-1}"
export SERVE_EXTRA_ARGS="${SERVE_EXTRA_ARGS:---language-model-only}"
export REQUIRED_FREE_GB="${REQUIRED_FREE_GB:-300}"
export QSD_SITECUSTOMIZE="${QSD_SITECUSTOMIZE:-1}"
export GENERATE_OVERSAMPLE_PCT="${GENERATE_OVERSAMPLE_PCT:-130}"
exec bash "$PROFILE_DIR/../../eagle3/common/run_all.sh" "$@"
