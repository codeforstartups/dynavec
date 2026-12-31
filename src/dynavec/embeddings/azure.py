"""Azure OpenAI embedder (pluggable Azure backend, roadmap §8/§9 P6).

Same :class:`~dynavec.embeddings.base.Embedder` interface as the other
backends, so a graph runs on Azure with no API change. Azure is an additive
optional extra: only the ``openai`` SDK is needed, imported lazily.

Parameters follow Azure OpenAI conventions: ``model`` is the *deployment name*
configured in your Azure resource, not the base model id.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from openai.types import CreateEmbeddingResponse

from ..exceptions import MissingDependencyError
from ..utils import retry
from .base import Embedder, Vector
from .openai import (
    _MODEL_DIMS,
    _is_openai_retryable,
    _openai_retry_after,
)


class AzureOpenAIEmbedder(Embedder):
    """Embeds text with Azure OpenAI's embeddings API.

    Parameters
    ----------
    model:
        Deployment name configured in your Azure OpenAI resource.
    api_key:
        Optional; falls back to the ``AZURE_OPENAI_API_KEY`` environment
        variable. Entra ID token credentials are out of scope for this backend.
    azure_endpoint:
        Your account endpoint, e.g. ``"https://my-resource.openai.azure.com"``.
    api_version:
        Azure OpenAI REST API version, e.g. ``"2024-06-01"``.
    dimension:
        Optional override. text-embedding-3-* support shortening via the API's
        ``dimensions`` parameter; pass it here to request a smaller vector.
    """

    def __init__(
        self,
        model: str = "text-embedding-3-small",
        api_key: str | None = None,
        azure_endpoint: str | None = None,
        api_version: str = "2024-06-01",
        dimension: int | None = None,
        batch_size: int = 256,
    ) -> None:
        try:
            from openai import AzureOpenAI
        except ImportError as exc:  # pragma: no cover - import guard
            raise MissingDependencyError("AzureOpenAIEmbedder", "openai", "openai") from exc

        self.model = model
        self._client = AzureOpenAI(
            api_key=api_key,
            azure_endpoint=azure_endpoint,
            api_version=api_version,
        )
        self._requested_dim = dimension
        self.dimension = dimension or _MODEL_DIMS.get(model, 1536)
        self.batch_size = batch_size

    def embed_documents(self, texts: list[str]) -> list[Vector]:
        out: list[Vector] = []
        for i in range(0, len(texts), self.batch_size):
            chunk = texts[i : i + self.batch_size]
            resp = self._create_embeddings(
                model=self.model, input=chunk, dimensions=self._requested_dim
            )
            out.extend(d.embedding for d in resp.data)
        return out

    @retry(
        retry_on=_is_openai_retryable,
        retry_delay=_openai_retry_after,
    )
    def _create_embeddings(
        self, *, model: str, input: list[str], dimensions: int | None = None
    ) -> CreateEmbeddingResponse:
        if dimensions is None:
            return self._client.embeddings.create(model=model, input=input)
        return self._client.embeddings.create(model=model, input=input, dimensions=dimensions)
