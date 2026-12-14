# Copyright (C) 2026, Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Regression tests for optional ROCm theme metadata during docs builds."""

import importlib.util
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

import requests

extension_path = Path(__file__).resolve().parents[2] / "docs/source/_ext/quark_theme_metadata.py"
spec = importlib.util.spec_from_file_location("quark_theme_metadata", extension_path)
metadata = importlib.util.module_from_spec(spec)
spec.loader.exec_module(metadata)


class TestThemeMetadata(unittest.TestCase):
    def setUp(self):
        metadata.fetch_metadata.cache_clear()

    def test_empty_and_malformed_versions(self):
        self.assertEqual(metadata.parse_versions(""), {})
        self.assertEqual(
            metadata.parse_versions("ROCm: 7.0.2\n\ninvalid\n: missing name\nmissing version:\nQuark: 1.0"),
            {"ROCm": "7.0.2", "Quark": "1.0"},
        )

    def test_network_failure_is_cached(self):
        with patch.object(metadata.requests, "get", side_effect=requests.ConnectionError("DNS unavailable")) as get:
            self.assertEqual(metadata.fetch_metadata("https://example.com/versions"), "")
            self.assertEqual(metadata.fetch_metadata("https://example.com/versions"), "")
        get.assert_called_once_with("https://example.com/versions", timeout=(5, 10))

    def test_http_error_does_not_retry(self):
        response = Mock()
        response.raise_for_status.side_effect = requests.HTTPError("503")
        with patch.object(metadata.requests, "get", return_value=response) as get:
            self.assertEqual(metadata.fetch_metadata("https://example.com/versions"), "")
        get.assert_called_once()

    def test_valid_metadata_is_cached(self):
        response = Mock(text=" ROCm: 7.0.2\n")
        with patch.object(metadata.requests, "get", return_value=response) as get:
            self.assertEqual(metadata.fetch_metadata("https://example.com/versions"), "ROCm: 7.0.2")
            self.assertEqual(metadata.fetch_metadata("https://example.com/versions"), "ROCm: 7.0.2")
        get.assert_called_once()


if __name__ == "__main__":
    unittest.main()
