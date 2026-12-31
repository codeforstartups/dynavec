"""Tests for the pluggable Azure OpenAI backends (chat + embeddings).

Azure is an additive optional extra: these tests stub the ``openai`` SDK the
same way the other provider tests do, so they run offline.
"""

from __future__ import annotations

import sys
from types import ModuleType, SimpleNamespace
from typing import Any

import pytest

from dynavec.chat.azure import AzureOpenAIChatModel
from dynavec.chat.base import ChatModel, Message
from dynavec.embeddings.azure import AzureOpenAIEmbedder
from dynavec.embeddings.base import Embedder
from dynavec.exceptions import MissingDependencyError


def _stub_openai(monkeypatch: pytest.MonkeyPatch, captured: dict[str, Any]) -> None:
    """Install a minimal stand-in for the ``openai`` SDK."""

    class _AzureOpenAI:
        def __init__(self, **kwargs: Any) -> None:
            captured["init_kwargs"] = kwargs
            self.embeddings = SimpleNamespace(
                create=lambda **kw: SimpleNamespace(
                    data=[SimpleNamespace(embedding=[0.1, 0.2, 0.3])]
                )
            )

    class _AsyncAzureOpenAI(_AzureOpenAI):
        pass

    module = ModuleType("openai")
    module.AzureOpenAI = _AzureOpenAI  # type: ignore[attr-defined]
    module.AsyncAzureOpenAI = _AsyncAzureOpenAI  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "openai", module)


# ---------------------------------------------------------------------------
# Chat model
# ---------------------------------------------------------------------------
def test_azure_chat_model_is_a_chat_model_backend(monkeypatch: pytest.MonkeyPatch) -> None:
    captured: dict[str, Any] = {}
    _stub_openai(monkeypatch, captured)

    model = AzureOpenAIChatModel(
        model="gpt-4o-deployment",
        api_key="secret",
        azure_endpoint="https://my-resource.openai.azure.com",
        api_version="2024-06-01",
    )

    assert isinstance(model, ChatModel)
    assert captured["init_kwargs"] == {
        "api_key": "secret",
        "azure_endpoint": "https://my-resource.openai.azure.com",
        "api_version": "2024-06-01",
    }

    # Wire-protocol conversion is shared with the OpenAI backend: no API change.
    msgs = model._convert_messages([Message(role="user", content="Hi")])
    assert msgs == [{"role": "user", "content": "Hi"}]


def test_azure_chat_model_missing_dependency_guard(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setitem(sys.modules, "openai", None)
    with pytest.raises(MissingDependencyError) as exc_info:
        AzureOpenAIChatModel(model="gpt-4o-deployment")
    assert "AzureOpenAIChatModel" in str(exc_info.value)


def test_azure_chat_model_lazy_export() -> None:
    import dynavec.chat as chat

    assert chat.AzureOpenAIChatModel is AzureOpenAIChatModel


# ---------------------------------------------------------------------------
# Embedder
# ---------------------------------------------------------------------------
def test_azure_embedder_is_an_embedder_backend(monkeypatch: pytest.MonkeyPatch) -> None:
    captured: dict[str, Any] = {}
    _stub_openai(monkeypatch, captured)

    embedder = AzureOpenAIEmbedder(
        model="text-embedding-3-small-deployment",
        api_key="secret",
        azure_endpoint="https://my-resource.openai.azure.com",
        dimension=3,
    )

    assert isinstance(embedder, Embedder)
    assert captured["init_kwargs"] == {
        "api_key": "secret",
        "azure_endpoint": "https://my-resource.openai.azure.com",
        "api_version": "2024-06-01",
    }
    assert embedder.dimension == 3
    assert embedder.embed_documents(["hello"]) == [[0.1, 0.2, 0.3]]


def test_azure_embedder_missing_dependency_guard(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setitem(sys.modules, "openai", None)
    with pytest.raises(MissingDependencyError) as exc_info:
        AzureOpenAIEmbedder(model="text-embedding-3-small-deployment")
    assert "AzureOpenAIEmbedder" in str(exc_info.value)


def test_azure_embedder_lazy_export() -> None:
    import dynavec.embeddings as embeddings

    assert embeddings.AzureOpenAIEmbedder is AzureOpenAIEmbedder
