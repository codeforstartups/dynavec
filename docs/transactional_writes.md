# Best-Effort Transactional Writes & Reconciliation

## Problem

`dynavec` splits every document across two independent AWS services:

- **Amazon DynamoDB** stores the canonical document text and full metadata.
- **Amazon S3 Vectors** stores the embedding and small filterable metadata.

Because AWS provides no cross-service atomic transaction between DynamoDB and S3 Vectors, parallel writes can fail partway through. If S3 Vectors succeeds while DynamoDB fails, future searches return **orphaned vector IDs** that fail to hydrate. If an overwrite fails mid-batch, S3 Vectors can hold the new embedding while DynamoDB still holds the old text.

## Design

### 1. Opt-in ordered writes (`DynavecConfig.transactional_writes`)

By default (`transactional_writes=False`), `upsert()` and `aupsert()` keep maximum write throughput by sending S3 Vectors and DynamoDB chunks in parallel.

When `transactional_writes=True` is enabled:

1. **Snapshot existing items** — Before writing, the client reads existing DynamoDB records for the batch IDs via `get_many()`. Only when overwritten IDs exist does it also fetch their prior S3 Vectors entries via `get_vectors(..., return_metadata=True)`. Brand-new insert batches pay zero extra S3 read latency.
2. **Phase 1: DynamoDB first** — DynamoDB chunks are written sequentially. If any chunk fails, previously written chunks in the batch are rolled back (brand-new IDs are deleted; overwritten IDs are restored to their snapshotted state) and `PartialWriteError` is raised without touching S3 Vectors.
3. **Phase 2: S3 Vectors second** — Once DynamoDB succeeds, S3 Vectors chunks are written sequentially. Because searches start in S3 Vectors, unhydrated ghost vectors are never exposed. If any S3 Vectors chunk fails, written S3 keys and DynamoDB items are rolled back/restored and `PartialWriteError` is raised.

### 2. Structured failure reporting (`PartialWriteError`)

`PartialWriteError` preserves the original cause (`exc.cause`) and records:

- `namespace`: affected namespace
- `failed_store`: `"dynamodb"` or `"s3vectors"`
- `succeeded_ids`: IDs that succeeded in the failing store before the error
- `failed_ids`: IDs that did not complete
- `rolled_back_ids`: IDs successfully deleted or restored during compensation
- `rollback_errors`: any errors encountered while rolling back (empty on clean rollback)

### 3. Crash recovery & reconciliation (`repair()` / `arepair()`)

Compensating rollback cannot run if the calling process crashes mid-write or if a rollback call itself fails due to a transient AWS outage. `Dynavec.repair(namespace, dry_run=True)` and `AsyncDynavec.arepair(namespace, dry_run=True)` scan both stores for a namespace and compute:

- `orphan_vector_ids`: IDs in S3 Vectors with no matching DynamoDB item
- `orphan_doc_ids`: IDs in DynamoDB with no matching S3 Vectors entry

With `dry_run=True` (the default), nothing is modified. Passing `dry_run=False` deletes orphaned entries from both stores, removes orphaned vectors from the in-memory hot tier if enabled, and invalidates the query cache for that namespace.

## Trade-offs

- **Search latency:** Unchanged. Queries always hit S3 Vectors first and hydrate from DynamoDB.
- **Write latency:** Enabling `transactional_writes=True` adds one DynamoDB `BatchGetItem` snapshot plus sequential DynamoDB-then-S3 ordering (typically single-digit milliseconds for DynamoDB).
- **Concurrency:** This is a best-effort Saga/compensating-write design, not a distributed two-phase lock. For single-document optimistic concurrency control, use `Dynavec.update(..., expected_version=...)`.

## Usage

```python
from dynavec import Dynavec, DynavecConfig, PartialWriteError

cfg = DynavecConfig(
    vector_bucket="my-vectors",
    index="docs",
    table="dynavec_docs",
    dimension=1536,
    transactional_writes=True,
)
db = Dynavec(cfg, embedder=embedder)

try:
    db.upsert(docs, namespace="prod")
except PartialWriteError as err:
    if err.rollback_errors:
        report = db.repair("prod", dry_run=False)
```
