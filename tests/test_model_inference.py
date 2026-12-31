# SPDX-FileCopyrightText: Copyright contributors to the RouterArena project
# SPDX-License-Identifier: Apache-2.0

"""Tests for the Atlas Cloud provider in llm_inference/model_inference.py."""

import sys
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from llm_inference.model_inference import ModelInference


@pytest.fixture
def inference(monkeypatch):
    monkeypatch.setenv("ATLASCLOUD_API_KEY", "test-key")
    # The constructor loads a tiktoken encoding, which would download it.
    with mock.patch("llm_inference.model_inference.tiktoken.get_encoding"):
        return ModelInference()


def test_atlascloud_provider_detected(inference):
    assert (
        inference._get_provider("atlascloud/deepseek-ai/deepseek-v4.1-flash")
        == "atlascloud"
    )
    assert inference.atlascloud_api_key == "test-key"


def test_unknown_model_still_rejected(inference):
    with pytest.raises(ValueError):
        inference._get_provider("not-a-registered-model")


def test_atlascloud_call_uses_gateway_and_strips_prefix(inference):
    fake_response = SimpleNamespace(
        choices=[SimpleNamespace(message=SimpleNamespace(content="hi"))],
        usage=SimpleNamespace(prompt_tokens=3, completion_tokens=2, total_tokens=5),
    )
    with mock.patch("openai.OpenAI") as client_cls:
        create = client_cls.return_value.chat.completions.create
        create.return_value = fake_response
        result = inference.infer("atlascloud/deepseek-ai/deepseek-v4.1-flash", "hello")

    kwargs = client_cls.call_args.kwargs
    assert kwargs["base_url"] == "https://api.atlascloud.ai/v1"
    assert kwargs["api_key"] == "test-key"
    assert create.call_args.kwargs["model"] == "deepseek-ai/deepseek-v4.1-flash"
    assert result["success"] is True
    assert result["provider"] == "atlascloud"
    assert result["response"] == "hi"
    assert result["token_usage"] == {
        "input_tokens": 3,
        "output_tokens": 2,
        "total_tokens": 5,
    }
