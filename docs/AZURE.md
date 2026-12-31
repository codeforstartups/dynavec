# Running dynavec on Azure

Azure is an **additive optional extra**: the base `dynavec` install (boto3 +
numpy) is unchanged, and Azure support only needs the `openai` SDK you already
use elsewhere. Graphs and agents run on Azure backends with **no API change** —
you swap the backend class and keep the same `Embedder` / `ChatModel`
interfaces.

```bash
pip install "dynavec[openai]"   # Azure OpenAI backends ride on the openai extra
```

## Azure OpenAI backends

Both backends follow Azure OpenAI conventions: `model` is the **deployment
name** configured in your Azure resource (not the base model id), and
`azure_endpoint` is your account endpoint.

```python
from dynavec import Dynavec, DynavecConfig
from dynavec.embeddings import AzureOpenAIEmbedder
from dynavec.chat import AzureOpenAIChatModel

db = Dynavec(
    DynavecConfig(vector_bucket="my-vectors", index="docs", table="dynavec_docs",
                  dimension=1536),
    embedder=AzureOpenAIEmbedder(
        model="text-embedding-3-small-deployment",
        azure_endpoint="https://my-resource.openai.azure.com",
    ),
)

chat = AzureOpenAIChatModel(
    model="gpt-4o-deployment",
    azure_endpoint="https://my-resource.openai.azure.com",
)
```

`api_key` falls back to the `AZURE_OPENAI_API_KEY` environment variable.

## Backend parity matrix

| Capability | AWS | Azure | Notes |
|------------|-----|-------|-------|
| Document / metadata store | DynamoDB (`DynamoDBStore`) | — | Azure port (Cosmos DB) planned |
| ANN vector tier | S3 Vectors (`S3VectorsStore`) | — | Azure AI Search port planned |
| Embedder | OpenAI, Bedrock, Gemini, Voyage, Mistral, Ollama, local | **Azure OpenAI** (`AzureOpenAIEmbedder`) | Same `Embedder` interface |
| Chat model | OpenAI, Anthropic, Bedrock | **Azure OpenAI** (`AzureOpenAIChatModel`) | Same `ChatModel` interface |
| Checkpointer / graph store | DynamoDB | — | Durable Functions port planned |
| Blob storage | S3 | — | Blob Storage port planned |
| Secrets / identity | IAM | — | Key Vault + Entra ID port planned |

The Azure OpenAI backends reuse the OpenAI wire protocol (chat completions,
embeddings), so message/tool conversion, batching, retry behavior and
dimension handling are identical to the AWS-side OpenAI backends.

## Roadmap

Cosmos DB, Azure Functions / Container Apps, Durable Functions, Blob Storage
and Key Vault backends are tracked in the roadmap (§8 cloud matrix, §9 P6).