"""Configuration objects for dynavec.

Everything the client needs to talk to *the user's own* AWS account lives here.
No data leaves the account: DynamoDB + S3 Vectors are both regional AWS services
and dynavec only ever calls them with the caller's credentials.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Literal

if TYPE_CHECKING:
    from botocore.config import Config

DistanceMetric = Literal["cosine", "euclidean"]

# S3 Vectors reserves a couple of metadata keys for dynavec's own bookkeeping.
NS_METADATA_KEY = "_dv_ns"
TEXT_METADATA_KEY = "_dv_text"  # optional truncated text mirror (non-filterable)


@dataclass(frozen=True)
class DynavecConfig:
    """Top-level configuration for a :class:`~dynavec.client.Dynavec` client.

    Parameters
    ----------
    vector_bucket:
        Name of the S3 vector bucket (created if ``auto_provision=True``).
    index:
        Name of the vector index within the bucket.
    table:
        DynamoDB table name for the document / metadata store.
    dimension:
        Embedding dimension. Must match the embedder and the S3 Vectors index.
    distance_metric:
        ``"cosine"`` (default) or ``"euclidean"``.
    region:
        AWS region. Falls back to the standard boto3 resolution if ``None``.
    filterable_keys:
        Metadata keys that should be pushed into S3 Vectors so they can be used
        as pre-filters during ANN search. Everything else lives only in
        DynamoDB. Keep this list small — S3 Vectors caps filterable metadata size
        per vector. ``None`` (default) means "push all metadata keys as
        filterable" (fine for small metadata; not recommended with large text).
    store_text_in_s3vectors:
        If True, mirror a truncated copy of the source text into S3 Vectors as
        *non-filterable* metadata. Off by default — the canonical text lives in
        DynamoDB, which is cheaper to read and has no per-vector size cap.
    over_fetch:
        Multiplier applied to ``top_k`` when reranking is enabled, so the
        reranker has a candidate pool to work with.
    top_k_page_size:
        Optional client-side chunk size for streamed query pages. ``None``
        (default) yields native Amazon S3 Vectors pages (at most 100 vectors).
        Does not change the service page size.
    max_pool_connections:
        Optional botocore ``max_pool_connections`` tuning for DynamoDB and
        S3 Vectors clients. ``None`` (default) keeps boto3/botocore defaults
        (currently 10 connections per client).
    cache_invalidate_on_write:
        When a query ``cache`` is configured, evict the affected namespace's
        cached results after ``upsert``/``update``/``delete`` so writes are
        never hidden behind stale entries (default True). Disable only if
        write-side invalidation is expensive for your backend and brief
        staleness is acceptable.
    transactional_writes:
        If True, ``upsert()`` and ``aupsert()`` write DynamoDB before S3 Vectors
        and perform best-effort compensating rollback on failure, raising
        :class:`~dynavec.exceptions.PartialWriteError` with details of what
        succeeded, failed, and rolled back. Off by default to preserve maximum
        parallel write throughput.
    """

    vector_bucket: str
    index: str
    table: str
    dimension: int
    distance_metric: DistanceMetric = "cosine"
    region: str | None = None

    # metadata split between the two stores
    filterable_keys: list[str] | None = None
    non_filterable_keys: list[str] = field(default_factory=list)
    store_text_in_s3vectors: bool = False
    text_mirror_max_chars: int = 2048

    # retrieval tuning
    over_fetch: int = 4
    top_k_page_size: int | None = None
    cross_encoder_model: str = "cross-encoder/ms-marco-MiniLM-L-6-v2"

    # concurrency (I/O-bound: threads give real parallelism as boto3 releases
    # the GIL during network calls). See client._executor.
    max_workers: int = 8
    parallel_writes: bool = True
    transactional_writes: bool = False
    max_pool_connections: int | None = None
    put_rps: float | None = None
    query_rps: float | None = None

    # in-memory hot tier (optional): keep a hot working set in RAM so warmed
    # namespaces are served entirely from memory — no S3 Vectors query and no
    # DynamoDB hydration — for Pinecone-class latency without a paid cluster.
    hot_tier: bool = False
    hot_tier_max_vectors: int = 200_000  # global RAM safety cap across namespaces
    hot_tier_n_probe: int = 8  # partitions probed per query (recall vs latency)
    hot_tier_eviction: Literal["lru", "fifo", "none"] = "lru"

    # provisioning
    auto_provision: bool = False
    dynamodb_billing_mode: Literal["PAY_PER_REQUEST", "PROVISIONED"] = "PAY_PER_REQUEST"
    dynamodb_enable_ttl: bool = True
    dynamodb_ttl_attribute: str = "ttl"

    # document storage tuning
    gzip_threshold_bytes: int | None = None

    # query cache
    cache_invalidate_on_write: bool = True

    # observability
    structured_logging: bool = False
    log_level: str = "INFO"

    # telemetry persistence (dynalogs)
    telemetry_dynamodb: bool = False
    telemetry_table: str = "dynavec-telemetry"
    telemetry_ttl_attribute: str = "ttl"
    telemetry_ttl_days: int = 30
    telemetry_capture_text: bool = False

    def botocore_config(self) -> Config | None:
        """Return a botocore Config with pool tuning, or None for defaults.

        Local import keeps the base package cheap (boto3/botocore stay
        optional until a store actually builds a client).
        """
        if self.max_pool_connections is None:
            return None
        from botocore.config import Config

        return Config(max_pool_connections=self.max_pool_connections)

    def __post_init__(self) -> None:
        if self.dimension <= 0:
            raise ValueError("dimension must be a positive integer")
        if self.distance_metric not in ("cosine", "euclidean"):
            raise ValueError("distance_metric must be 'cosine' or 'euclidean'")
        if self.over_fetch < 1:
            raise ValueError("over_fetch must be >= 1")
        if (
            isinstance(self.max_workers, bool)
            or not isinstance(self.max_workers, int)
            or self.max_workers <= 0
        ):
            raise ValueError("max_workers must be a positive integer")
        if self.top_k_page_size is not None and self.top_k_page_size <= 0:
            raise ValueError("top_k_page_size must be a positive integer")
        if self.max_pool_connections is not None and self.max_pool_connections <= 0:
            raise ValueError("max_pool_connections must be a positive integer")
        if self.hot_tier_max_vectors <= 0:
            raise ValueError("hot_tier_max_vectors must be a positive integer")
        if self.hot_tier_n_probe < 1:
            raise ValueError("hot_tier_n_probe must be >= 1")
        if self.hot_tier_eviction not in ("lru", "fifo", "none"):
            raise ValueError("hot_tier_eviction must be 'lru', 'fifo', or 'none'")
        if self.gzip_threshold_bytes is not None and self.gzip_threshold_bytes <= 0:
            raise ValueError("gzip_threshold_bytes must be a positive integer")
        valid_log_levels = {"DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"}
        if self.log_level.upper() not in valid_log_levels:
            raise ValueError(f"log_level must be one of {valid_log_levels}")
        if self.telemetry_ttl_days <= 0:
            raise ValueError("telemetry_ttl_days must be a positive integer")
        
        if self.dimension > 4096:
            logger = logging.getLogger(__name__)
            logger.warning("Amazon S3 Vectors currently supports a maximum embedding dimension of 4096. You have configured a dimension of %d. This may result in an API error during provisioning or writing data.", self.dimension)

        if self.put_rps is not None and self.put_rps <= 0:
            raise ValueError("put_rps must be positive")

        if self.query_rps is not None and self.query_rps <= 0:
            raise ValueError("query_rps must be positive")


