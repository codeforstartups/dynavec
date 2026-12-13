"""Async Dynavec client for high-concurrency workloads."""

from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator, Iterable, Sequence
from contextlib import AsyncExitStack
from types import TracebackType
from typing import TYPE_CHECKING, Any, Union

if TYPE_CHECKING:
    from .cache import BaseCache

from .client_common import (
    DDBPayload,
    HotPayload,
    S3Payload,
    apply_transform_pipeline,
    assign_embeddings,
    build_write_payloads,
    ddb_restore_payload,
    documents_to_embed,
    embedding_texts,
    s3_key,
    s3_restore_payload,
    split_key,
    unique_ordered,
)
from .config import DynavecConfig
from .credentials import AWSCredentials, resolve_async_session
from .embeddings.base import Embedder
from .exceptions import ConfigurationError, DimensionMismatchError, PartialWriteError
from .hot import HotTier
from .metadata import build_s3_filter
from .models import Document, RepairResult, SearchResult, UpsertResult
from .retrieval import distance_to_score
from .stores.async_dynamodb import AsyncDynamoDBStore
from .stores.async_s3vectors import AsyncS3VectorsStore
from .telemetry import TelemetryRecorder
from .transforms import Transform, TransformPipeline, as_pipeline
from .utils import chunked

_S3_PUT_CHUNK = 500
_DDB_CHUNK = 500

TransformSpec = Union[TransformPipeline, Transform, Iterable[Transform]]
Metadata = dict[str, Any]


class AsyncDynavec:
    """Async Dynavec client backed by aioboto3."""

    def __init__(
        self,
        config: DynavecConfig,
        embedder: Embedder | None = None,
        *,
        credentials: AWSCredentials | None = None,
        boto_session: Any | None = None,
        transform: TransformSpec | None = None,
        cache: BaseCache | None = None,
        telemetry: TelemetryRecorder | None = None,
    ) -> None:
        self.config = config
        self.embedder = embedder
        self._session = resolve_async_session(
            credentials,
            boto_session,
        )

        self._vectors = AsyncS3VectorsStore(
            config,
            boto_session=self._session,
        )
        self._docs = AsyncDynamoDBStore(
            config,
            boto_session=self._session,
        )

        self._default_transform = as_pipeline(transform)
        self._cache = cache
        self._telemetry = telemetry
        self._hot = (
            HotTier(config)
            if config.hot_tier
            else None
        )

        self._exit_stack: AsyncExitStack | None = None

        if (
            embedder is not None
            and embedder.dimension != config.dimension
        ):
            raise ConfigurationError(
                f"Embedder dimension ({embedder.dimension}) "
                f"!= index dimension ({config.dimension}). "
                "Fix the embedder or DynavecConfig.dimension."
            )

    async def __aenter__(self) -> AsyncDynavec:
        if self._exit_stack is not None:
            return self

        stack = AsyncExitStack()
        await stack.__aenter__()

        try:
            await stack.enter_async_context(self._vectors)
            await stack.enter_async_context(self._docs)
        except Exception:
            await stack.aclose()
            raise

        self._exit_stack = stack
        return self

    async def __aexit__(
        self,
        exc_type: type[BaseException] | None,
        exc_value: BaseException | None,
        traceback: TracebackType | None,
    ) -> None:
        stack = self._exit_stack

        if stack is None:
            return

        try:
            await stack.__aexit__(
                exc_type,
                exc_value,
                traceback,
            )
        finally:
            self._exit_stack = None

    async def aclose(self) -> None:
        stack = self._exit_stack

        if stack is None:
            return

        try:
            await stack.aclose()
        finally:
            self._exit_stack = None

    def _require_open(self) -> None:
        if self._exit_stack is None:
            raise RuntimeError(
                "AsyncDynavec is not open. "
                "Use it inside 'async with' before performing AWS operations."
            )

    def _invalidate_cache(self, namespace: str) -> None:
        if (
            self._cache is not None
            and self.config.cache_invalidate_on_write
        ):
            self._cache.invalidate(namespace)

    async def _resolve_query_vector(
        self,
        query: str | None,
        vector: list[float] | None,
    ) -> list[float]:
        if vector is not None:
            if len(vector) != self.config.dimension:
                raise DimensionMismatchError(
                    f"Query vector dimension {len(vector)} "
                    f"!= {self.config.dimension}."
                )
            return vector

        if query is None:
            raise ValueError(
                "Provide either 'query' text or a 'vector'."
            )

        if self.embedder is None:
            raise ConfigurationError(
                "Text query requires an embedder. "
                "Pass one to AsyncDynavec(...) or query "
                "with a precomputed 'vector'."
            )

        return await self.embedder.aembed_query(query)

    async def asearch(
        self,
        query: str | None = None,
        *,
        vector: list[float] | None = None,
        top_k: int = 10,
        namespace: str = "default",
        filter: Metadata | None = None,
    ) -> list[SearchResult]:
        """Search asynchronously using query text or a precomputed vector."""
        self._require_open()

        query_vector = await self._resolve_query_vector(
            query,
            vector,
        )

        raw = await self._vectors.query(
            query_vector=query_vector,
            top_k=top_k,
            filter=build_s3_filter(
                filter,
                namespace,
            ),
            return_metadata=True,
            return_distance=True,
        )

        if not raw:
            return []

        hits = [
            (
                split_key(item["key"])[1],
                item.get("distance"),
            )
            for item in raw
        ]

        ids = [doc_id for doc_id, _ in hits]

        hydrated = await self._docs.get_many(
            namespace,
            ids,
        )

        results: list[SearchResult] = []

        for doc_id, distance in hits:
            doc = hydrated.get(doc_id, {})

            results.append(
                SearchResult(
                    id=doc_id,
                    score=(
                        distance_to_score(
                            distance,
                            self.config.distance_metric,
                        )
                        if distance is not None
                        else 0.0
                    ),
                    distance=distance,
                    text=doc.get("text"),
                    metadata=doc.get("metadata", {}),
                    ttl=doc.get("ttl"),
                )
            )

        return results

    async def asearch_stream(
        self,
        query: str | None = None,
        *,
        vector: list[float] | None = None,
        top_k: int = 50,
        namespace: str = "default",
        filter: Metadata | None = None,
        page_size: int | None = None,
    ) -> AsyncIterator[SearchResult]:
        """Stream search results asynchronously page by page."""
        self._require_open()

        query_vector = await self._resolve_query_vector(
            query,
            vector,
        )

        yielded = 0

        effective_page_size = (
            page_size
            if page_size is not None
            else self.config.top_k_page_size
        )

        async for page in self._vectors.query_pages(
            query_vector=query_vector,
            top_k=top_k,
            filter=build_s3_filter(
                filter,
                namespace,
            ),
            return_metadata=True,
            return_distance=True,
            page_size=effective_page_size,
        ):
            page_hits = [
                (
                    split_key(item["key"])[1],
                    item.get("distance"),
                )
                for item in page
            ]

            hydrated = await self._docs.get_many(
                namespace,
                [doc_id for doc_id, _ in page_hits],
            )

            for doc_id, distance in page_hits:
                if yielded >= top_k:
                    return

                doc = hydrated.get(doc_id, {})

                yield SearchResult(
                    id=doc_id,
                    score=(
                        distance_to_score(
                            distance,
                            self.config.distance_metric,
                        )
                        if distance is not None
                        else 0.0
                    ),
                    distance=distance,
                    text=doc.get("text"),
                    metadata=doc.get("metadata", {}),
                )

                yielded += 1

    async def _prepare(
        self,
        docs: list[Document],
        namespace: str,
        auto_metadata: bool,
        transform: TransformSpec | None,
        default_ttl_seconds: int | None = None,
    ) -> tuple[
        list[S3Payload],
        list[DDBPayload],
        list[str],
        list[HotPayload],
    ]:
        pipeline = (
            as_pipeline(transform)
            or self._default_transform
        )

        apply_transform_pipeline(
            docs,
            namespace,
            pipeline,
        )

        to_embed = documents_to_embed(docs)

        if to_embed:
            if self.embedder is None:
                raise ConfigurationError(
                    "Some documents have no vector and no embedder "
                    "is configured. Pass an embedder to "
                    "AsyncDynavec(...) or provide precomputed vectors."
                )

            texts = embedding_texts(to_embed)

            vectors = await self.embedder.aembed_documents(
                texts
            )

            assign_embeddings(
                docs,
                to_embed,
                vectors,
            )

        return build_write_payloads(
            docs,
            self.config,
            namespace,
            auto_metadata,
            default_ttl_seconds=default_ttl_seconds,
        )

    async def aupsert(
        self,
        documents: Sequence[
            Document | dict[str, Any]
        ]
        | None = None,
        *,
        namespace: str = "default",
        auto_metadata: bool = False,
        transform: TransformSpec | None = None,
        ttl_seconds: int | None = None,
    ) -> UpsertResult:
        """Insert or overwrite documents asynchronously."""
        if ttl_seconds is not None and ttl_seconds <= 0:
            raise ValueError(
                f"ttl_seconds must be positive, got {ttl_seconds}."
            )

        if not documents:
            return UpsertResult(
                count=0,
                ids=[],
            )

        self._require_open()

        docs = [
            document
            if isinstance(document, Document)
            else Document(**document)
            for document in documents
        ]

        (
            s3_payload,
            ddb_payload,
            ids,
            hot_payload,
        ) = await self._prepare(
            docs,
            namespace,
            auto_metadata,
            transform,
            default_ttl_seconds=ttl_seconds,
        )

        if self.config.transactional_writes:
            await self._awrite_transactional(namespace, s3_payload, ddb_payload)
        else:
            await asyncio.gather(
                self._vectors.put_vectors(
                    s3_payload,
                    max_workers=self.config.max_workers,
                ),
                self._docs.put_many(
                    namespace,
                    ddb_payload,
                ),
            )

        if self._hot is not None:
            self._hot.insert_many(
                namespace,
                hot_payload,
            )

        self._invalidate_cache(namespace)

        return UpsertResult(
            count=len(ids),
            ids=ids,
        )

    async def _arollback_dynamodb(
        self,
        namespace: str,
        doc_ids: list[str],
        existing_docs: dict[str, dict[str, Any]],
        rollback_errors: list[str],
    ) -> list[str]:
        if not doc_ids:
            return []
        to_restore, to_delete = ddb_restore_payload(doc_ids, existing_docs)
        rolled_back: list[str] = []
        if to_restore:
            try:
                for restore_chunk in chunked(to_restore, _DDB_CHUNK):
                    await self._docs.put_many(namespace, restore_chunk)
                rolled_back.extend(item[0] for item in to_restore)
            except Exception as exc:
                rollback_errors.append(f"dynamodb restore failed: {exc}")
        if to_delete:
            try:
                for delete_chunk in chunked(to_delete, _DDB_CHUNK):
                    await self._docs.delete_many(namespace, delete_chunk)
                rolled_back.extend(to_delete)
            except Exception as exc:
                rollback_errors.append(f"dynamodb delete failed: {exc}")
        return rolled_back

    async def _arollback_s3(
        self,
        keys: list[str],
        existing_vectors: dict[str, dict[str, Any]],
        rollback_errors: list[str],
    ) -> list[str]:
        if not keys:
            return []
        to_restore, to_delete = s3_restore_payload(keys, existing_vectors)
        rolled_back: list[str] = []
        if to_restore:
            try:
                for restore_chunk in chunked(to_restore, _S3_PUT_CHUNK):
                    await self._vectors.put_vectors(
                        restore_chunk, max_workers=self.config.max_workers
                    )
                rolled_back.extend(split_key(item[0])[1] for item in to_restore)
            except Exception as exc:
                rollback_errors.append(f"s3vectors restore failed: {exc}")
        if to_delete:
            try:
                for delete_chunk in chunked(to_delete, _S3_PUT_CHUNK):
                    await self._vectors.delete_vectors(delete_chunk)
                rolled_back.extend(split_key(key)[1] for key in to_delete)
            except Exception as exc:
                rollback_errors.append(f"s3vectors delete failed: {exc}")
        return rolled_back

    async def _awrite_transactional(
        self,
        namespace: str,
        s3_payload: list[S3Payload],
        ddb_payload: list[DDBPayload],
    ) -> None:
        unique_ids = unique_ordered([item[0] for item in ddb_payload])
        existing_docs = await self._docs.get_many(namespace, unique_ids)
        existing_vectors: dict[str, dict[str, Any]] = {}
        if existing_docs:
            existing_keys = [s3_key(namespace, doc_id) for doc_id in existing_docs]
            existing_vectors = await self._vectors.get_vectors(
                existing_keys, return_metadata=True
            )

        ddb_written: list[str] = []
        for ddb_chunk in chunked(ddb_payload, _DDB_CHUNK):
            try:
                await self._docs.put_many(namespace, ddb_chunk)
            except Exception as exc:
                written_set = set(ddb_written)
                failed_ids = unique_ordered(
                    [item[0] for item in ddb_payload if item[0] not in written_set]
                )
                rollback_errors: list[str] = []
                rolled_back = await self._arollback_dynamodb(
                    namespace, ddb_written, existing_docs, rollback_errors
                )
                raise PartialWriteError(
                    namespace,
                    "dynamodb",
                    exc,
                    succeeded_ids=unique_ordered(ddb_written),
                    failed_ids=failed_ids,
                    rolled_back_ids=unique_ordered(rolled_back),
                    rollback_errors=rollback_errors,
                ) from exc
            ddb_written.extend(item[0] for item in ddb_chunk)

        s3_written_keys: list[str] = []
        s3_written_ids: list[str] = []
        for s3_chunk in chunked(s3_payload, _S3_PUT_CHUNK):
            try:
                await self._vectors.put_vectors(s3_chunk, max_workers=self.config.max_workers)
            except Exception as exc:
                written_key_set = set(s3_written_keys)
                failed_ids = unique_ordered(
                    [
                        split_key(item[0])[1]
                        for item in s3_payload
                        if item[0] not in written_key_set
                    ]
                )
                rollback_errors = []
                s3_rb = await self._arollback_s3(
                    s3_written_keys, existing_vectors, rollback_errors
                )
                ddb_rb = await self._arollback_dynamodb(
                    namespace, ddb_written, existing_docs, rollback_errors
                )
                raise PartialWriteError(
                    namespace,
                    "s3vectors",
                    exc,
                    succeeded_ids=unique_ordered(s3_written_ids),
                    failed_ids=failed_ids,
                    rolled_back_ids=unique_ordered(ddb_rb + s3_rb),
                    rollback_errors=rollback_errors,
                ) from exc
            for key, _, _ in s3_chunk:
                s3_written_keys.append(key)
                s3_written_ids.append(split_key(key)[1])

    async def arepair(
        self,
        namespace: str = "default",
        *,
        dry_run: bool = True,
        page_size: int | None = None,
    ) -> RepairResult:
        """Reconcile orphaned vectors and documents in ``namespace`` asynchronously."""
        self._require_open()
        vector_ids: set[str] = set()
        async for page in self._vectors.list_pages(
            return_data=False,
            return_metadata=False,
            page_size=page_size,
        ):
            for entry in page:
                key_ns, doc_id = split_key(entry["key"])
                if key_ns == namespace:
                    vector_ids.add(doc_id)

        doc_ids = set(await self._docs.list_ids(namespace))
        orphan_vector_ids = sorted(vector_ids - doc_ids)
        orphan_doc_ids = sorted(doc_ids - vector_ids)

        deleted_vectors = 0
        deleted_docs = 0
        if not dry_run:
            if orphan_vector_ids:
                orphan_keys = [s3_key(namespace, doc_id) for doc_id in orphan_vector_ids]
                await self._vectors.delete_vectors(orphan_keys)
                deleted_vectors = len(orphan_vector_ids)
                if self._hot is not None:
                    self._hot.delete(namespace, orphan_vector_ids)
            if orphan_doc_ids:
                await self._docs.delete_many(namespace, orphan_doc_ids)
                deleted_docs = len(orphan_doc_ids)
            if deleted_vectors or deleted_docs:
                self._invalidate_cache(namespace)

        return RepairResult(
            namespace=namespace,
            orphan_vector_ids=orphan_vector_ids,
            orphan_doc_ids=orphan_doc_ids,
            deleted_vectors=deleted_vectors,
            deleted_docs=deleted_docs,
            dry_run=dry_run,
        )
