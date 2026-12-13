"""Exception hierarchy for dynavec."""

from __future__ import annotations


class DynavecError(Exception):
    """Base class for all dynavec errors."""


class ConfigurationError(DynavecError):
    """Raised when the client is misconfigured (bad region, missing table, etc.)."""


class ProvisioningError(DynavecError):
    """Raised when creating/verifying AWS resources fails."""


class EmbeddingError(DynavecError):
    """Raised when an embedder backend fails or is misconfigured."""


class DimensionMismatchError(DynavecError):
    """Raised when a vector's dimension does not match the index dimension."""


class NotFoundError(DynavecError):
    """Raised when a namespace, index, or document does not exist."""


class AccessDeniedError(DynavecError):
    """Raised when access to an AWS resource is denied."""


class ValidationError(DynavecError):
    """Raised when AWS rejects an invalid request."""


class ItemTooLargeError(DynavecError):
    """Raised when a document would exceed DynamoDB's 400 KB item size limit."""

    def __init__(self, doc_id: str, namespace: str, size_bytes: int, limit_bytes: int) -> None:
        super().__init__(
            f"Document {doc_id!r} in namespace {namespace!r} is about {size_bytes:,} bytes "
            f"as a DynamoDB item, over the {limit_bytes:,}-byte (400 KB) limit. Nothing "
            "was written. Split its text into smaller documents (e.g. with "
            "dynavec.ingest.chunk_text) or move large metadata values elsewhere."
        )
        self.doc_id = doc_id
        self.namespace = namespace
        self.size_bytes = size_bytes
        self.limit_bytes = limit_bytes


class ConflictError(DynavecError):
    """Raised when a document changed between being read and being written."""

    def __init__(self, doc_id: str, namespace: str, expected_version: int) -> None:
        super().__init__(
            f"Document {doc_id!r} in namespace {namespace!r} was modified concurrently: "
            f"expected version {expected_version}, but the stored version differs. "
            "Nothing was written. Re-read the document and retry the update."
        )
        self.doc_id = doc_id
        self.namespace = namespace
        self.expected_version = expected_version


class MissingDependencyError(DynavecError):
    """Raised when an optional dependency for a chosen backend is not installed."""

    def __init__(self, feature: str, package: str, extra: str) -> None:
        super().__init__(
            f"{feature} requires the '{package}' package. "
            f"Install it with:  pip install 'dynavec[{extra}]'"
        )
        self.feature = feature
        self.package = package
        self.extra = extra


class PartialWriteError(DynavecError):
    """Raised when a dual-store write fails partway through.

    Carries the IDs that succeeded before the failure, the IDs that failed,
    the IDs successfully rolled back or restored, and any rollback errors.
    """

    def __init__(
        self,
        namespace: str,
        failed_store: str,
        cause: Exception,
        *,
        succeeded_ids: list[str] | None = None,
        failed_ids: list[str] | None = None,
        rolled_back_ids: list[str] | None = None,
        rollback_errors: list[str] | None = None,
    ) -> None:
        self.namespace = namespace
        self.failed_store = failed_store
        self.cause = cause
        self.succeeded_ids = list(succeeded_ids or [])
        self.failed_ids = list(failed_ids or [])
        self.rolled_back_ids = list(rolled_back_ids or [])
        self.rollback_errors = list(rollback_errors or [])

        summary = (
            f"Transactional write failed in {failed_store} for namespace {namespace!r}: "
            f"{cause} (rolled back {len(self.rolled_back_ids)} id(s)"
        )
        if self.rollback_errors:
            summary += (
                f", {len(self.rollback_errors)} rollback error(s) — "
                f"run repair(namespace={namespace!r}) to reconcile)"
            )
        else:
            summary += ")"
        super().__init__(summary)
