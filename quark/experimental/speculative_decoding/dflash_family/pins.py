#
# Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
#
"""Pinned external revisions for the DSpark and DFlash2 paths -- the single source; nothing follows a moving tag.
EAGLE-3 keeps its own pins (``setup.py``); the two never share a checkout, cache root or image tag.
"""

from __future__ import annotations

import hashlib

TORCHSPEC_REPO = "https://github.com/lightseekorg/TorchSpec.git"
TORCHSPEC_COMMIT = "076a738fdd7e64be1495338f055e8188784633c4"

VLLM_BASE_TAG = "vllm/vllm-openai-rocm:nightly-rocm100-77154ca6116ae34cbfe314beef1016bde9b63989"
VLLM_BASE_DIGEST = "sha256:7164f874815b44cfd639126cee25d80a5c4872a6f8e59c4495a2b172cc7e5d15"
VLLM_BASE_REF = f"{VLLM_BASE_TAG}@{VLLM_BASE_DIGEST}"
# Local image Id of that digest (``docker image inspect``), for archives loaded via ``docker load``.
VLLM_BASE_IMAGE_ID = "sha256:03bf36440dfcf3d09c59983da3ff4cad828e0212e65e0ebb15921090d6c37b7a"

QWEN3_4B_HF_ID = "Qwen/Qwen3-4B"
QWEN3_4B_REVISION = "1cfa9a7208912126459214e8b04321603b3df60c"
QWEN3_4B_FILE_SHA256: dict[str, str] = {
    "config.json": "8ba006f74fecfaaeb392872a60f4a480e7ec9860153d2e1b769ec81f9a147f8a",
    "generation_config.json": "2325da0f15bb848e018c5ae071b7943332e9f871d6b60e2ed22ca97d4cb993d2",
    "model.safetensors.index.json": "6dc0981b8829fead746441f68f38f24c5ca4a3a66351f652c26c6df0efc43ab2",
    "tokenizer.json": "aeb13307a71acd8fe81861d94ad54ab689df773318809eed3cbe794b4492dae4",
    "tokenizer_config.json": "d5d09f07b48c3086c508b30d1c9114bd1189145b74e982a265350c923acd8101",
    "vocab.json": "ca10d7e9fb3ed18575dd1e277a2579c16d108e32f27439684afa0e10b1440910",
    "merges.txt": "8831e4f1a044471340f7c0a83d7bd71306a5b867e95fd870f74d0c5308a904d5",
    "model-00001-of-00003.safetensors": "328a91d3122359d5547f9d79521205bc0a46e1f79a792dfe650e99fc2d651223",
    "model-00002-of-00003.safetensors": "6cd087b316306a68c562436b5492edbcf6e16c6dba3a1308279caa5a58e21ca5",
    "model-00003-of-00003.safetensors": "e4bf436957184f4eeb86a80e9db394503f1f56446b2e6b7edeac5b81470f4ca1",
}

# Qwen3.8-27B: hybrid (3 Gated-DeltaNet + 1 full-attention layer per group of
# four) multimodal checkpoint; only its language model is served and tapped.
QWEN3_8_27B_HF_ID = "Qwen/Qwen3.8-27B"
QWEN3_8_27B_REVISION = "1d4bf0f2ff6012fd82039f2fa52739d0dd7c60c0"
QWEN3_8_27B_FILE_SHA256: dict[str, str] = {
    "config.json": "191e0af232104ed8b65258cf3fb2b842e288008baca7633c11b82a1ac7203aab",
    "generation_config.json": "e70c136c1b78ddc1fb0905bac8e733a4dc448d4f852a5dd75143fffc70be550e",
    "chat_template.jinja": "c3cf9e34abf4f9e36c2d72165aa9c132d3e2a725b6c2586aaa3a8af9d7a81041",
    "model.safetensors.index.json": "77042094076611b69791a610065f28b7013b8c621795fa86ddccc8bac7d1b9df",
    "tokenizer.json": "0997f410c57a1f4e53b09e4be8f4a172d90edd9564368fb0847030937229b9f3",
    "tokenizer_config.json": "b11349aafa7cdc6a320767cf7ceb29ed82f7eda5d65e8e0819e76f0ce947bf27",
    "vocab.json": "ce99b4cb2983d118806ce0a8b777a35b093e2000a503ebde25853284c9dfa003",
    "merges.txt": "a9d356d7bdf1ef4949e3e748e95b8e10ad9d4e2e838eddc38a0a7b6b94d1db8d",
    "model-00001-of-00018.safetensors": "ba0ce20aae489ad196733da5064bcdf159a1fe84f53336648196e1ebb7751b1c",
    "model-00002-of-00018.safetensors": "06a148c01bfbe3faa14a5f184a7ff29a706f7ae1c8b2705d2058e26d17a001fb",
    "model-00003-of-00018.safetensors": "2e1bf62cbcd406eaa64b60d10353e1f0ef4039d0976e56f05cabe953454f9968",
    "model-00004-of-00018.safetensors": "511e34063187882659753c4d93f3859f93c019fd438d8813071921c81d9a3f1a",
    "model-00005-of-00018.safetensors": "635cb53446dc74f219740fc59e18b774f877b803b9722e289ca62575a6efa701",
    "model-00006-of-00018.safetensors": "0bc5214fac607f0e6cc92eec3789d4b8559410ef9fce66621ba8158e8410dae0",
    "model-00007-of-00018.safetensors": "80b0c49033e9a0d5762562aa12f4acdb7f54da586f3d0110f28c48d91cf07892",
    "model-00008-of-00018.safetensors": "7192c5b66185d3592927daabee1cc19e6f6e0ce75988ee20e824b624765fda79",
    "model-00009-of-00018.safetensors": "af3c48cc37af44f3db6ae0579baf019180d48d9c527caa0a1f03ff85813a56d8",
    "model-00010-of-00018.safetensors": "163490a76f3bea3a40855b7efc04ce6d27afaf1a34f0bbde495b9491f76457c9",
    "model-00011-of-00018.safetensors": "5f3ae1b948aeee39da77aec558e8236cd65fe4d7cb7686a76bb007acc563c6d8",
    "model-00012-of-00018.safetensors": "a3de1c7114677a8f5ac5c4892c90e8238ea5c1e2038c80e757dfc87c3902ca55",
    "model-00013-of-00018.safetensors": "06ab79a41f74c9c5cb734816feb0c7fc364104b227165ee7391231e1155aa02a",
    "model-00014-of-00018.safetensors": "4138ed94603065ba884bbcadedb04d7718bb40117e85e6f5c6fc5b9c05b7a85b",
    "model-00015-of-00018.safetensors": "69224e27b9de4e7dbf6fc936c6eaae08447bda3b80a6c31a871ab451173afd22",
    "model-00016-of-00018.safetensors": "73cb9a1089fb6155cb648609478d6633be8a5c7d9ca5a05bc8925ce8a553cefe",
    "model-00017-of-00018.safetensors": "beb51f01056142ac4984bd800507b0dd0fd18de57f8e9ef6ea41d1a3598983a8",
    "model-00018-of-00018.safetensors": "1d3479509e21494658f9b64d317f5ea8e55c4025d28c702d6c4d0b356ce8ea06",
}

# Evaluation suites (``gate.suite``), each pinned to one commit; gate_suite.py holds their file hashes.
SPEC_BENCH_REPO = "https://github.com/hemingkx/Spec-Bench.git"
SPEC_BENCH_COMMIT = "fd2c1cd7d2201ef71db4c5f4e455008f017967bf"
DEEPSPEC_REPO = "https://github.com/deepseek-ai/DeepSpec.git"
DEEPSPEC_COMMIT = "005e03b81cec38b7da6399833d609ee89a2587f2"
# DSpark training prompts: (dataset id, revision).
OPEN_PERFECTBLEND = ("mlabonne/open-perfectblend", "af60f3c18201652a83a93f46fcfee1b646ba3df7")
TULU3_SFT_MIXTURE = ("allenai/tulu-3-sft-mixture", "b14afda60f1bbebe55d5d2fa1e4df5042f97f8be")

# Public positive controls (repo id, revision): served only under ``controls/``, never a training input.
# The official DSpark draft (K=7) sets AL_official; the community DFlash2 draft is a load/serve
# sanity check at its native K, not an AL or recipe reference.
OFFICIAL_DSPARK_CONTROL: tuple[str, str] = (
    "deepseek-ai/dspark_qwen3_4b_block7",
    "3457dff1417cb84927f6098a5fcb7cee85c934b7",
)
REDHAT_DFLASH2_CONTROL: tuple[str, str] = (
    "RedHatAI/Qwen3-4B-speculator.dflash2",
    "27aa911ddb040c61adeeade08e92949e24c9e17b",
)

# Software cache (TorchSpec checkout, setup manifests), separate from EAGLE-3's.
# The environment variable wins over the recipe and the CLI.
DEFAULT_CACHE_DIR = "~/.cache/amd-quark/dflash-family"
CACHE_DIR_ENV = "QUARK_DFLASH_CACHE"
# Optional directory holding local target snapshots (``<dir>/Qwen3-4B``, ``<dir>/Qwen3.8-27B``), used
# when the recipe still names the Hugging Face id instead of a local path.
MODELS_DIR_ENV = "QUARK_DFLASH_MODELS_DIR"

# Derived training image: the pinned base plus TorchSpec's locked Python deps.
DERIVED_IMAGE_REPO = "quark-specdec-dflash-rocm"
IMAGE_LABEL_BASE_DIGEST = "qsd.base_digest"
IMAGE_LABEL_TORCHSPEC_COMMIT = "qsd.torchspec_commit"
IMAGE_LABEL_DEPS_LOCK_SHA256 = "qsd.deps_lock_sha256"
# sha256 of the packaged TorchSpec dependency lock
# (``dflash_family/common/docker/torchspec-deps-lock.json``) in its pretty-formatted shipped form.
TORCHSPEC_DEPS_LOCK_SHA256 = "f5bd4af79b2d37facd84f70fae91c09111f112038495c34561dd51dcb4585309"


def derived_image_tag(deps_lock_sha256: str = TORCHSPEC_DEPS_LOCK_SHA256) -> str:
    """Return the derived image tag: ``sha256(base_digest|torchspec|lock_sha)[:16]``.

    :param deps_lock_sha256: sha256 of the dependency lock the image installs.
    :return: A 16-hex-digit tag.
    """
    payload = f"{VLLM_BASE_DIGEST}|{TORCHSPEC_COMMIT}|{deps_lock_sha256}"
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:16]


def derived_image_ref(deps_lock_sha256: str = TORCHSPEC_DEPS_LOCK_SHA256) -> str:
    return f"{DERIVED_IMAGE_REPO}:{derived_image_tag(deps_lock_sha256)}"


def derived_image_labels(deps_lock_sha256: str = TORCHSPEC_DEPS_LOCK_SHA256) -> dict[str, str]:
    """Return the LABELs a derived image must carry; a mismatch means rebuild."""
    return {
        IMAGE_LABEL_BASE_DIGEST: VLLM_BASE_DIGEST,
        IMAGE_LABEL_TORCHSPEC_COMMIT: TORCHSPEC_COMMIT,
        IMAGE_LABEL_DEPS_LOCK_SHA256: deps_lock_sha256,
    }
