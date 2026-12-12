# Copyright (C) 2026, Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Bound and cache the ROCm theme's optional online header metadata.

rocm-docs-core 1.41.0 fetches metadata for every page and its version parser
crashes on an empty response after a network failure. These helpers keep the
header optional and avoid unbounded retries on HTTP errors.
"""

import logging
from functools import lru_cache

import requests

logger = logging.getLogger(__name__)


@lru_cache(maxsize=8)
def fetch_metadata(url: str) -> str:
    """Fetch each header metadata URL once, returning empty data on failure."""
    try:
        response = requests.get(url, timeout=(5, 10))
        response.raise_for_status()
        return response.text.strip()
    except requests.RequestException as exc:
        logger.info("Optional ROCm header metadata unavailable at %s: %s", url, exc)
        return ""


def parse_versions(content: str) -> dict[str, str]:
    """Parse version entries while ignoring empty or malformed lines."""
    versions = {}
    for line in content.splitlines():
        name, separator, version = line.partition(":")
        if separator and name.strip() and version.strip():
            versions[name.strip()] = version.strip()
    return versions


def configure_theme_metadata(app, config):
    """Install the workaround before the theme's builder/page callbacks."""
    if config.html_theme != "rocm_docs_theme":
        return
    from rocm_docs import theme

    def fetch_toolkits():
        content = fetch_metadata(theme.ROCM_TOOLKITS_URL)
        return theme._parse_rocm_toolkits(content)

    theme._get_version_from_url = fetch_metadata
    theme._parse_version = parse_versions
    theme._get_rocm_toolkits = fetch_toolkits


def setup(app):
    """Register the metadata workaround for the pinned ROCm theme."""
    app.connect("config-inited", configure_theme_metadata)
    return {"version": "1.0", "parallel_read_safe": True, "parallel_write_safe": True}
