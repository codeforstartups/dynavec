"""Azure OpenAI chat model (pluggable Azure backend, roadmap §8/§9 P6).

Same :class:`~dynavec.chat.base.ChatModel` interface as the other providers, so
a graph runs on Azure with no API change. Azure is an additive optional extra:
the module is imported lazily and only needs the ``openai`` SDK (already an
extra) — nothing Azure-specific is required at base install.

Parameters follow Azure OpenAI conventions: the endpoint is account-scoped and
the ``model`` argument is the *deployment name* configured in your Azure
resource, not the base model id.
"""

from __future__ import annotations

from ..exceptions import MissingDependencyError
from .openai import OpenAIChatModel


class AzureOpenAIChatModel(OpenAIChatModel):
    """Chat with Azure OpenAI's deployments.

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
    """

    def __init__(
        self,
        model: str,
        api_key: str | None = None,
        azure_endpoint: str | None = None,
        api_version: str = "2024-06-01",
    ) -> None:
        try:
            from openai import AsyncAzureOpenAI, AzureOpenAI
        except ImportError as exc:
            raise MissingDependencyError("AzureOpenAIChatModel", "openai", "openai") from exc

        self.model = model
        self._client = AzureOpenAI(
            api_key=api_key,
            azure_endpoint=azure_endpoint,
            api_version=api_version,
        )
        self._async_client = AsyncAzureOpenAI(
            api_key=api_key,
            azure_endpoint=azure_endpoint,
            api_version=api_version,
        )

    # invoke / ainvoke / stream / astream are inherited unchanged: Azure OpenAI
    # serves the OpenAI chat-completions wire protocol.
