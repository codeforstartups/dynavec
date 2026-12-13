"""dynavec — serverless hybrid vector database on DynamoDB + Amazon S3 Vectors.

Quick start
-----------
    from dynavec import Dynavec, DynavecConfig
    from dynavec.embeddings import OpenAIEmbedder

    cfg = DynavecConfig(
        vector_bucket="my-vectors",
        index="docs",
        table="dynavec_docs",
        dimension=1536,
        auto_provision=True,
    )
    db = Dynavec(cfg, embedder=OpenAIEmbedder(model="text-embedding-3-small"))

    db.upsert([{"id": "a", "text": "hello world", "metadata": {"lang": "en"}}])
    hits = db.search("greetings", top_k=3, filter={"lang": "en"})
"""

from __future__ import annotations

from .async_client import AsyncDynavec
from .bm25 import BM25Index
from .cache import BaseCache, DynamoDBCache, RedisCache, SemanticCache, warm_cache
from .checkpoint import (
    BaseCheckpointer,
    Checkpoint,
    DynamoDBCheckpointer,
    MemoryCheckpointer,
    Snapshot,
    SnapshotImmutableError,
)
from .client import Dynavec
from .config import DynavecConfig
from .credentials import AWSCredentials
from .exceptions import (
    AccessDeniedError,
    ConfigurationError,
    ConflictError,
    DimensionMismatchError,
    DynavecError,
    EmbeddingError,
    ItemTooLargeError,
    MissingDependencyError,
    NotFoundError,
    PartialWriteError,
    ProvisioningError,
    ValidationError,
)
from .fusion import FitResult, RRFWeightFitter
from .graph import GraphStore
from .graph_import import GraphImportResult
from .hot import HotTier
from .ingest import (
    CsvSource,
    DocxSource,
    IterableSource,
    MarkdownSource,
    MCPResourceSource,
    PDFSource,
    PptxSource,
    Record,
    S3Source,
    URLSource,
    XlsxSource,
    ingest,
)
from .logging import (
    DynamoDBLogSink,
    InMemoryLogSink,
    LogSink,
    RunLogger,
    RunLogRecord,
    StdoutSink,
    get_current_correlation,
    get_run_logger,
    log_run_event,
    node_context,
    run_context,
    set_default_run_logger,
)
from .models import (
    Document,
    ExplainedSearchResult,
    IndexInfo,
    RepairResult,
    SearchExplanation,
    SearchResult,
    UpsertResult,
)
from .namespace import NamespaceView
from .nodes import (
    GRAPH_SCHEMA_VERSION,
    ApprovalNode,
    CodeNode,
    Edge,
    GraphRunState,
    LLMNode,
    LoopNode,
    Node,
    NodePort,
    NodeRegistry,
    NodeSchema,
    NodeStatus,
    PortCompatibilityError,
    PortType,
    RetrieverNode,
    RetryPolicy,
    RouterNode,
    SimpleGraph,
    SubGraphNode,
    ToolNode,
    WebhookNode,
    custom_node,
    export_graph_to_code,
    import_graph_from_code,
    is_port_type_compatible,
    node_registry,
)
from .provisioning import create_telemetry_table, provision_all
from .quantization import (
    OPQRotation,
    OptimizedProductQuantizer,
    ProductQuantizer,
    ScalarQuantizer,
)
from .retrieval import (
    maximal_marginal_relevance,
    reciprocal_rank_fusion,
)
from .retrievers import (
    BM25HybridRetriever,
    BM25Retriever,
    HyDERetriever,
    MultiQueryRetriever,
    QueryExpansionRetriever,
)
from .spfresh import (
    Partition,
    SPFreshConfig,
    SPFreshHotIndex,
    SPFreshRebalancer,
)
from .telemetry import (
    DynamoDBTelemetryEvent,
    DynamoDBTelemetryRecorder,
    DynamoDBTelemetrySink,
    TelemetryEvent,
    TelemetryRecorder,
)
from .transforms import LambdaTransform, TransformContext, TransformPipeline

__version__ = "0.7.0"

__all__ = [
    "Dynavec",
    "AsyncDynavec",
    "DynavecConfig",
    "AWSCredentials",
    "Document",
    "IndexInfo",
    "SearchResult",
    "SearchExplanation",
    "ExplainedSearchResult",
    "UpsertResult",
    "RepairResult",
    "NamespaceView",
    "ProductQuantizer",
    "ScalarQuantizer",
    "OPQRotation",
    "OptimizedProductQuantizer",
    "GraphStore",
    "GraphImportResult",
    "BaseCache",
    "SemanticCache",
    "DynamoDBCache",
    "RedisCache",
    "warm_cache",
    "reciprocal_rank_fusion",
    "maximal_marginal_relevance",
    "QueryExpansionRetriever",
    "MultiQueryRetriever",
    "HyDERetriever",
    "BM25Index",
    "BM25Retriever",
    "BM25HybridRetriever",
    "FitResult",
    "RRFWeightFitter",
    "HotTier",
    "Partition",
    "SPFreshConfig",
    "SPFreshHotIndex",
    "SPFreshRebalancer",
    "TransformPipeline",
    "TransformContext",
    "LambdaTransform",
    # Logging & Observability (dynalogs)
    "RunLogger",
    "RunLogRecord",
    "LogSink",
    "StdoutSink",
    "InMemoryLogSink",
    "DynamoDBLogSink",
    "TelemetryEvent",
    "TelemetryRecorder",
    "DynamoDBTelemetryEvent",
    "DynamoDBTelemetrySink",
    "DynamoDBTelemetryRecorder",
    "create_telemetry_table",
    "provision_all",
    "run_context",
    "node_context",
    "get_current_correlation",
    "get_run_logger",
    "set_default_run_logger",
    "log_run_event",
    # Orchestration & Checkpointing (dynaflow)
    "Checkpoint",
    "Snapshot",
    "SnapshotImmutableError",
    "BaseCheckpointer",
    "MemoryCheckpointer",
    "DynamoDBCheckpointer",
    # Ingestion
    "Record",
    "ingest",
    "IterableSource",
    "PDFSource",
    "CsvSource",
    "DocxSource",
    "PptxSource",
    "XlsxSource",
    "URLSource",
    "MarkdownSource",
    "MCPResourceSource",
    "S3Source",
    # exceptions
    "DynavecError",
    "ConfigurationError",
    "ProvisioningError",
    "EmbeddingError",
    "DimensionMismatchError",
    "NotFoundError",
    "AccessDeniedError",
    "ValidationError",
    "ItemTooLargeError",
    "ConflictError",
    "MissingDependencyError",
    "PartialWriteError",
    # Nodes & Graph
    "Node",
    "NodePort",
    "NodeSchema",
    "NodeStatus",
    "PortCompatibilityError",
    "RetryPolicy",
    "PortType",
    "is_port_type_compatible",
    "NodeRegistry",
    "node_registry",
    "custom_node",
    "GRAPH_SCHEMA_VERSION",
    "Edge",
    "GraphRunState",
    "SimpleGraph",
    "RetrieverNode",
    "LLMNode",
    "ToolNode",
    "RouterNode",
    "CodeNode",
    "ApprovalNode",
    "LoopNode",
    "WebhookNode",
    "SubGraphNode",
    "export_graph_to_code",
    "import_graph_from_code",
]
