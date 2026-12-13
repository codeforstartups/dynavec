"""Offline tests for opt-in transactional writes, rollback, and repair helpers."""

from __future__ import annotations

from typing import Any

import pytest

import dynavec.async_client as async_client_mod
import dynavec.client as client_mod
from dynavec import (
    AsyncDynavec,
    Document,
    Dynavec,
    DynavecConfig,
    PartialWriteError,
    RepairResult,
    SemanticCache,
)
from dynavec.client_common import s3_key
from dynavec.embeddings.base import Embedder


class _FixedEmbedder(Embedder):
    dimension = 4

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [[float(len(t)), 1.0, 0.5, 0.25] for t in texts]

    async def aembed_documents(self, texts: list[str]) -> list[list[float]]:
        return self.embed_documents(texts)


class _SyncFakeS3(client_mod.S3VectorsStore):
    def __init__(self, config: DynavecConfig, boto_session: Any = None) -> None:
        self.config = config
        self._store: dict[str, tuple[list[float], dict[str, Any]]] = {}
        self.put_calls = 0
        self.fail_on_put_call: int | None = None
        self.fail_on_delete = False
        self.write_log: list[str] = []

    def put_vectors(self, vectors: Any) -> None:
        self.put_calls += 1
        self.write_log.append("s3.put")
        if self.fail_on_put_call is not None and self.put_calls == self.fail_on_put_call:
            raise RuntimeError("s3vectors unavailable")
        for key, vec, meta in vectors:
            self._store[key] = (list(vec), dict(meta))

    def get_vectors(
        self, keys: list[str], return_metadata: bool = False
    ) -> dict[str, dict[str, Any]]:
        return {
            k: {
                "vector": list(self._store[k][0]),
                "metadata": dict(self._store[k][1]) if return_metadata else {},
            }
            for k in keys
            if k in self._store
        }

    def list_pages(
        self,
        *,
        return_data: bool = False,
        return_metadata: bool = False,
        page_size: int | None = None,
    ) -> Any:
        entries = [{"key": k} for k in sorted(self._store)]
        if entries:
            yield entries

    def delete_vectors(self, keys: list[str]) -> None:
        self.write_log.append("s3.delete")
        if self.fail_on_delete:
            raise RuntimeError("s3vectors delete failed")
        for key in keys:
            self._store.pop(key, None)


class _SyncFakeDDB(client_mod.DynamoDBStore):
    def __init__(self, config: DynavecConfig, boto_session: Any = None) -> None:
        self.config = config
        self._store: dict[tuple[str, str], dict[str, Any]] = {}
        self.put_calls = 0
        self.fail_on_put_call: int | None = None
        self.fail_on_delete = False
        self.write_log: list[str] = []

    def put_many(self, namespace: str, items: Any) -> None:
        self.put_calls += 1
        self.write_log.append("ddb.put")
        if self.fail_on_put_call is not None and self.put_calls == self.fail_on_put_call:
            raise RuntimeError("dynamodb throttled")
        for item in items:
            doc_id, text, meta = item[0], item[1], dict(item[2])
            ttl = item[3] if len(item) > 3 else meta.pop("_ttl", None)
            entry: dict[str, Any] = {"text": text, "metadata": meta}
            if ttl is not None:
                entry["ttl"] = ttl
            self._store[(namespace, doc_id)] = entry

    def get_many(self, namespace: str, ids: list[str]) -> dict[str, dict[str, Any]]:
        out: dict[str, dict[str, Any]] = {}
        for doc_id in ids:
            if (namespace, doc_id) in self._store:
                entry = self._store[(namespace, doc_id)]
                copied: dict[str, Any] = {
                    "text": entry["text"],
                    "metadata": dict(entry["metadata"]),
                }
                if "ttl" in entry:
                    copied["ttl"] = entry["ttl"]
                out[doc_id] = copied
        return out

    def delete_many(self, namespace: str, ids: list[str]) -> None:
        self.write_log.append("ddb.delete")
        if self.fail_on_delete:
            raise RuntimeError("dynamodb delete failed")
        for doc_id in ids:
            self._store.pop((namespace, doc_id), None)

    def list_ids(self, namespace: str) -> list[str]:
        return [doc_id for (ns, doc_id) in self._store if ns == namespace]


class _AsyncFakeS3(async_client_mod.AsyncS3VectorsStore):
    def __init__(self, config: DynavecConfig, boto_session: Any = None) -> None:
        self._config = config
        self._store: dict[str, tuple[list[float], dict[str, Any]]] = {}
        self.put_calls = 0
        self.fail_on_put_call: int | None = None
        self.fail_on_delete = False

    async def __aenter__(self) -> _AsyncFakeS3:
        return self

    async def __aexit__(self, *args: Any) -> None:
        return None

    async def put_vectors(self, vectors: Any, *, max_workers: int = 1) -> None:
        self.put_calls += 1
        if self.fail_on_put_call is not None and self.put_calls == self.fail_on_put_call:
            raise RuntimeError("async s3vectors unavailable")
        for key, vec, meta in vectors:
            self._store[key] = (list(vec), dict(meta))

    async def get_vectors(
        self, keys: list[str], return_metadata: bool = False
    ) -> dict[str, dict[str, Any]]:
        return {
            k: {
                "vector": list(self._store[k][0]),
                "metadata": dict(self._store[k][1]) if return_metadata else {},
            }
            for k in keys
            if k in self._store
        }

    async def list_pages(
        self,
        *,
        return_data: bool = False,
        return_metadata: bool = False,
        page_size: int | None = None,
    ) -> Any:
        entries = [{"key": k} for k in sorted(self._store)]
        if entries:
            yield entries

    async def delete_vectors(self, keys: list[str]) -> None:
        if self.fail_on_delete:
            raise RuntimeError("async s3vectors delete failed")
        for key in keys:
            self._store.pop(key, None)


class _AsyncFakeDDB(async_client_mod.AsyncDynamoDBStore):
    def __init__(self, config: DynavecConfig, boto_session: Any = None) -> None:
        self._config = config
        self._store: dict[tuple[str, str], dict[str, Any]] = {}
        self.put_calls = 0
        self.fail_on_put_call: int | None = None
        self.fail_on_delete = False

    async def __aenter__(self) -> _AsyncFakeDDB:
        return self

    async def __aexit__(self, *args: Any) -> None:
        return None

    async def put_many(self, namespace: str, items: Any) -> None:
        self.put_calls += 1
        if self.fail_on_put_call is not None and self.put_calls == self.fail_on_put_call:
            raise RuntimeError("async dynamodb throttled")
        for item in items:
            doc_id, text, meta = item[0], item[1], dict(item[2])
            ttl = item[3] if len(item) > 3 else meta.pop("_ttl", None)
            entry: dict[str, Any] = {"text": text, "metadata": meta}
            if ttl is not None:
                entry["ttl"] = ttl
            self._store[(namespace, doc_id)] = entry

    async def get_many(self, namespace: str, ids: list[str]) -> dict[str, dict[str, Any]]:
        out: dict[str, dict[str, Any]] = {}
        for doc_id in ids:
            if (namespace, doc_id) in self._store:
                entry = self._store[(namespace, doc_id)]
                copied: dict[str, Any] = {
                    "text": entry["text"],
                    "metadata": dict(entry["metadata"]),
                }
                if "ttl" in entry:
                    copied["ttl"] = entry["ttl"]
                out[doc_id] = copied
        return out

    async def delete_many(self, namespace: str, ids: list[str]) -> None:
        if self.fail_on_delete:
            raise RuntimeError("async dynamodb delete failed")
        for doc_id in ids:
            self._store.pop((namespace, doc_id), None)

    async def list_ids(self, namespace: str) -> list[str]:
        return [doc_id for (ns, doc_id) in self._store if ns == namespace]


def _make_sync_client(
    monkeypatch: pytest.MonkeyPatch,
    *,
    transactional_writes: bool = True,
    cache: SemanticCache | None = None,
) -> tuple[Dynavec, _SyncFakeS3, _SyncFakeDDB]:
    cfg = DynavecConfig(
        vector_bucket="b",
        index="i",
        table="t",
        dimension=4,
        transactional_writes=transactional_writes,
    )
    fake_s3 = _SyncFakeS3(cfg)
    fake_ddb = _SyncFakeDDB(cfg)
    monkeypatch.setattr(client_mod, "S3VectorsStore", lambda c, boto_session=None: fake_s3)
    monkeypatch.setattr(client_mod, "DynamoDBStore", lambda c, boto_session=None: fake_ddb)
    db = Dynavec(cfg, embedder=_FixedEmbedder(), boto_session=object(), cache=cache)
    return db, fake_s3, fake_ddb


def _make_async_client(
    monkeypatch: pytest.MonkeyPatch,
    *,
    transactional_writes: bool = True,
) -> tuple[AsyncDynavec, _AsyncFakeS3, _AsyncFakeDDB]:
    cfg = DynavecConfig(
        vector_bucket="b",
        index="i",
        table="t",
        dimension=4,
        transactional_writes=transactional_writes,
    )
    fake_s3 = _AsyncFakeS3(cfg)
    fake_ddb = _AsyncFakeDDB(cfg)
    monkeypatch.setattr(async_client_mod, "AsyncS3VectorsStore", lambda c, boto_session=None: fake_s3)
    monkeypatch.setattr(async_client_mod, "AsyncDynamoDBStore", lambda c, boto_session=None: fake_ddb)
    db = AsyncDynavec(cfg, embedder=_FixedEmbedder(), boto_session=object())
    return db, fake_s3, fake_ddb


def test_transactional_upsert_writes_dynamodb_before_s3(monkeypatch: pytest.MonkeyPatch) -> None:
    db, fake_s3, fake_ddb = _make_sync_client(monkeypatch, transactional_writes=True)
    shared_log: list[str] = []
    fake_s3.write_log = shared_log
    fake_ddb.write_log = shared_log

    res = db.upsert([Document(id="d1", text="alpha"), Document(id="d2", text="beta")], namespace="ns")

    assert res.count == 2
    assert shared_log == ["ddb.put", "s3.put"]
    assert set(fake_ddb.list_ids("ns")) == {"d1", "d2"}
    assert set(fake_s3._store.keys()) == {s3_key("ns", "d1"), s3_key("ns", "d2")}


def test_transactional_upsert_rolls_back_dynamodb_when_s3_fails(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    db, fake_s3, fake_ddb = _make_sync_client(monkeypatch, transactional_writes=True)
    fake_s3.fail_on_put_call = 1

    with pytest.raises(PartialWriteError) as exc_info:
        db.upsert([Document(id="d1", text="alpha"), Document(id="d2", text="beta")], namespace="ns")

    err = exc_info.value
    assert err.failed_store == "s3vectors"
    assert err.succeeded_ids == []
    assert err.failed_ids == ["d1", "d2"]
    assert err.rolled_back_ids == ["d1", "d2"]
    assert err.rollback_errors == []
    assert fake_ddb.list_ids("ns") == []
    assert fake_s3._store == {}


def test_transactional_upsert_rolls_back_partial_chunks(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(client_mod, "_DDB_CHUNK", 1)
    monkeypatch.setattr(client_mod, "_S3_PUT_CHUNK", 1)
    db, fake_s3, fake_ddb = _make_sync_client(monkeypatch, transactional_writes=True)
    fake_s3.fail_on_put_call = 2

    with pytest.raises(PartialWriteError) as exc_info:
        db.upsert([Document(id="d1", text="alpha"), Document(id="d2", text="beta")], namespace="ns")

    err = exc_info.value
    assert err.failed_store == "s3vectors"
    assert err.succeeded_ids == ["d1"]
    assert err.failed_ids == ["d2"]
    assert set(err.rolled_back_ids) == {"d1", "d2"}
    assert err.rollback_errors == []
    assert fake_ddb.list_ids("ns") == []
    assert fake_s3._store == {}


def test_transactional_upsert_rolls_back_dynamodb_partial_chunk_without_touching_s3(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(client_mod, "_DDB_CHUNK", 1)
    db, fake_s3, fake_ddb = _make_sync_client(monkeypatch, transactional_writes=True)
    fake_ddb.fail_on_put_call = 2

    with pytest.raises(PartialWriteError) as exc_info:
        db.upsert([Document(id="d1", text="alpha"), Document(id="d2", text="beta")], namespace="ns")

    err = exc_info.value
    assert err.failed_store == "dynamodb"
    assert err.succeeded_ids == ["d1"]
    assert err.failed_ids == ["d2"]
    assert err.rolled_back_ids == ["d1"]
    assert fake_s3.put_calls == 0
    assert fake_ddb.list_ids("ns") == []


def test_transactional_overwrite_restores_previous_doc_and_vector_on_failure(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(client_mod, "_S3_PUT_CHUNK", 1)
    db, fake_s3, fake_ddb = _make_sync_client(monkeypatch, transactional_writes=True)

    db.upsert(
        [Document(id="d1", text="old", vector=[1.0, 0.0, 0.0, 0.0], metadata={"v": 1})],
        namespace="ns",
    )

    # Second S3 chunk (for d2) fails after d1 was overwritten in both stores.
    fake_s3.fail_on_put_call = fake_s3.put_calls + 2
    with pytest.raises(PartialWriteError) as exc_info:
        db.upsert(
            [
                Document(id="d1", text="new", vector=[0.0, 1.0, 0.0, 0.0], metadata={"v": 2}),
                Document(id="d2", text="brand-new", vector=[0.0, 0.0, 1.0, 0.0]),
            ],
            namespace="ns",
        )

    assert exc_info.value.rollback_errors == []
    assert fake_ddb.get_many("ns", ["d1"])["d1"]["text"] == "old"
    assert fake_ddb.get_many("ns", ["d1"])["d1"]["metadata"] == {"v": 1}
    assert "d2" not in fake_ddb.list_ids("ns")
    assert fake_s3._store[s3_key("ns", "d1")][0] == [1.0, 0.0, 0.0, 0.0]
    assert s3_key("ns", "d2") not in fake_s3._store


def test_transactional_upsert_reports_rollback_errors_cleanly(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    db, fake_s3, fake_ddb = _make_sync_client(monkeypatch, transactional_writes=True)
    fake_s3.fail_on_put_call = 1
    fake_ddb.fail_on_delete = True

    with pytest.raises(PartialWriteError) as exc_info:
        db.upsert([Document(id="d1", text="alpha")], namespace="ns")

    err = exc_info.value
    assert err.failed_store == "s3vectors"
    assert err.rolled_back_ids == []
    assert len(err.rollback_errors) == 1
    assert "repair(namespace='ns')" in str(err)


def test_repair_dry_run_and_apply(monkeypatch: pytest.MonkeyPatch) -> None:
    cache = SemanticCache()
    db, fake_s3, fake_ddb = _make_sync_client(monkeypatch, transactional_writes=True, cache=cache)

    db.upsert([Document(id="synced", text="ok")], namespace="ns")
    # Inject one orphan vector and one orphan doc, plus a synced doc in another namespace.
    fake_s3._store[s3_key("ns", "orphan_vec")] = ([1.0, 0.0, 0.0, 0.0], {"_dv_ns": "ns"})
    fake_ddb._store[("ns", "orphan_doc")] = {"text": "dangling", "metadata": {}}
    fake_s3._store[s3_key("other", "other_orphan")] = ([1.0, 0.0, 0.0, 0.0], {"_dv_ns": "other"})

    preview = db.repair("ns", dry_run=True)
    assert isinstance(preview, RepairResult)
    assert not preview.is_clean
    assert preview.dry_run is True
    assert preview.orphan_vector_ids == ["orphan_vec"]
    assert preview.orphan_doc_ids == ["orphan_doc"]
    assert preview.deleted_vectors == 0
    assert preview.deleted_docs == 0

    applied = db.repair("ns", dry_run=False)
    assert applied.dry_run is False
    assert applied.deleted_vectors == 1
    assert applied.deleted_docs == 1
    assert s3_key("ns", "orphan_vec") not in fake_s3._store
    assert ("ns", "orphan_doc") not in fake_ddb._store
    # Other namespace is untouched.
    assert s3_key("other", "other_orphan") in fake_s3._store

    clean = db.repair("ns", dry_run=True)
    assert clean.is_clean is True


@pytest.mark.asyncio
async def test_async_transactional_upsert_and_arepair(monkeypatch: pytest.MonkeyPatch) -> None:
    db, fake_s3, fake_ddb = _make_async_client(monkeypatch, transactional_writes=True)

    async with db:
        await db.aupsert([Document(id="d1", text="ok")], namespace="ns")

        fake_s3.fail_on_put_call = fake_s3.put_calls + 1
        with pytest.raises(PartialWriteError) as exc_info:
            await db.aupsert([Document(id="d2", text="fail")], namespace="ns")

        assert exc_info.value.failed_store == "s3vectors"
        assert exc_info.value.rolled_back_ids == ["d2"]
        assert await fake_ddb.list_ids("ns") == ["d1"]

        # Inject orphans and reconcile asynchronously.
        fake_s3._store[s3_key("ns", "ghost_v")] = ([0.1, 0.2, 0.3, 0.4], {"_dv_ns": "ns"})
        fake_ddb._store[("ns", "ghost_d")] = {"text": "orphan", "metadata": {}}

        preview = await db.arepair("ns", dry_run=True)
        assert preview.orphan_vector_ids == ["ghost_v"]
        assert preview.orphan_doc_ids == ["ghost_d"]

        result = await db.arepair("ns", dry_run=False)
        assert result.deleted_vectors == 1
        assert result.deleted_docs == 1
        assert (await db.arepair("ns", dry_run=True)).is_clean
