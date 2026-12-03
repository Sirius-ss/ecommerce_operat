from types import SimpleNamespace

import pytest

from app.services.llm import (
    LLMNotConfiguredError,
    LLMResponseError,
    _chat_completion_url,
    create_json_chat_completion,
    is_llm_configured,
)
import app.services.llm as llm_module


def _settings(base_url="https://example.com/v1", api_key="sk-test", model="demo-model"):
    return SimpleNamespace(llm_base_url=base_url, llm_api_key=api_key, llm_model=model)


def test_chat_completion_url_appends_path():
    assert _chat_completion_url("https://example.com/v1") == "https://example.com/v1/chat/completions"


def test_chat_completion_url_keeps_full_path():
    given = "https://example.com/v1/chat/completions"
    assert _chat_completion_url(given) == given


def test_is_llm_configured_requires_three_fields():
    assert is_llm_configured(_settings()) is True
    assert is_llm_configured(_settings(api_key="")) is False
    assert is_llm_configured(_settings(model="")) is False


def test_not_configured_raises():
    with pytest.raises(LLMNotConfiguredError):
        create_json_chat_completion([{"role": "user", "content": "hi"}], settings=_settings(api_key=""))


def test_returns_parsed_dict(monkeypatch):
    monkeypatch.setattr(
        llm_module,
        "_post_chat_completion",
        lambda **kwargs: {"choices": [{"message": {"content": '{"ok": true}'}}]},
    )
    parsed, raw = create_json_chat_completion([{"role": "user", "content": "hi"}], settings=_settings())
    assert parsed == {"ok": True}
    assert raw["choices"][0]["message"]["content"] == '{"ok": true}'


def test_rejects_non_object_json(monkeypatch):
    monkeypatch.setattr(
        llm_module,
        "_post_chat_completion",
        lambda **kwargs: {"choices": [{"message": {"content": "[1, 2, 3]"}}]},
    )
    with pytest.raises(LLMResponseError):
        create_json_chat_completion([{"role": "user", "content": "hi"}], settings=_settings())


def test_rejects_invalid_json(monkeypatch):
    monkeypatch.setattr(
        llm_module,
        "_post_chat_completion",
        lambda **kwargs: {"choices": [{"message": {"content": "这不是 JSON"}}]},
    )
    with pytest.raises(LLMResponseError):
        create_json_chat_completion([{"role": "user", "content": "hi"}], settings=_settings())


def test_rejects_empty_content(monkeypatch):
    monkeypatch.setattr(
        llm_module,
        "_post_chat_completion",
        lambda **kwargs: {"choices": [{"message": {"content": "   "}}]},
    )
    with pytest.raises(LLMResponseError):
        create_json_chat_completion([{"role": "user", "content": "hi"}], settings=_settings())


def test_rejects_missing_content(monkeypatch):
    monkeypatch.setattr(llm_module, "_post_chat_completion", lambda **kwargs: {"choices": []})
    with pytest.raises(LLMResponseError):
        create_json_chat_completion([{"role": "user", "content": "hi"}], settings=_settings())