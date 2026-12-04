"""Knowledge-graph / entity-relationship layer over DynamoDB.

This is the "meaning attached to embeddings" layer. Alongside the vector index,
dynavec keeps a lightweight graph in DynamoDB:

    (entity) --[relation]--> (entity)
        |
        └── linked to --> document ids  ---> S3 Vectors embeddings

Because DynamoDB is a superb adjacency store, you can **traverse the graph first**
(cheap, single-digit-ms key lookups) to gather a candidate set of documents that
are *semantically related by structure*, then rank only those against the query
embedding in S3 Vectors. That's the DynamoDB→S3-Vectors pointer/reference join:
graph edges narrow and guide the vector search instead of scanning everything.

Storage (single-table, works with the existing pk-only schema):
    node:  pk = "{ns}#node#{entity_id}"  attrs: ntype, props, edges[], docs[]
    edges are embedded adjacency lists:
    [{"relation": r, "target": entity_id, "weight": w, "props": {...}}, ...]

Note: embedded adjacency keeps a node's fan-out in one 400KB item. Very high
fan-out entities want a sort-key adjacency design (roadmap).
"""

from __future__ import annotations

import re
from collections import deque
from collections.abc import Sequence
from pathlib import Path
from typing import Any, Literal, cast, overload

from .config import DynavecConfig
from .graph_import import (
    GraphImportResult,
    _edge_weight,
    _load_files,
    _prepare_import,
    _PreparedImport,
    _properties,
)
from .utils import (
    KEY_SEPARATOR,
    chunked,
    decode_key_component,
    encode_key_component,
    is_retryable,
    retry,
)

Props = dict[str, Any]


def _edges_changed_or_retryable(exc: Exception) -> bool:
    """Retry policy for the read-filter-write edge removal.

    A failed ``edges = :old`` condition means another writer touched the
    adjacency list between our read and our write — re-read and try again.
    """
    code = getattr(exc, "response", {}).get("Error", {}).get("Code", "")
    return code == "ConditionalCheckFailedException" or is_retryable(exc)


EXPORT_FORMATS = ("mermaid", "dot")

# A bare Mermaid flowchart node id: letters/digits/underscore, not keyword-shaped.
_MERMAID_SAFE_ID = re.compile(r"^[A-Za-z][A-Za-z0-9_]*$")
# An unquoted Mermaid edge label may not carry the `|` delimiter or spaces.
_MERMAID_SAFE_LABEL = re.compile(r"^[A-Za-z0-9_]+$")
# Flowchart keywords. Used bare they are parsed as syntax, not as a node.
_MERMAID_RESERVED = frozenset(
    {
        "call",
        "class",
        "classdef",
        "click",
        "direction",
        "end",
        "flowchart",
        "graph",
        "href",
        "linkstyle",
        "style",
        "subgraph",
    }
)


def _mermaid_text(value: str) -> str:
    """Escape a Mermaid label. Mermaid uses `#nnn;` entities, not backslashes."""
    return (
        value.replace("#", "#35;")  # first: later replacements introduce `#`
        .replace('"', "#quot;")
        .replace("<", "#lt;")
        .replace(">", "#gt;")
    )


def _mermaid_label(relation: str) -> str:
    """Render an edge label, quoting it only when it cannot stand bare."""
    if _MERMAID_SAFE_LABEL.match(relation):
        return relation
    return f'"{_mermaid_text(relation)}"'


def _mermaid_aliases(nodes: list[str]) -> dict[str, str]:
    """Map entity id -> Mermaid node id.

    Ids that are already valid Mermaid identifiers are used verbatim, so the
    common case stays readable. Anything else (spaces, quotes, hyphens, a
    reserved keyword) gets an `nN` alias carrying the real id as its label.
    Alias numbering follows sorted id order, so it is stable across exports.
    """
    bare = {
        n for n in nodes if _MERMAID_SAFE_ID.match(n) and n.lower() not in _MERMAID_RESERVED
    }
    aliases: dict[str, str] = {}
    counter = 0
    for node in nodes:
        if node in bare:
            aliases[node] = node
            continue
        candidate = f"n{counter}"
        while candidate in bare:  # never shadow a real id spelled `n0`
            counter += 1
            candidate = f"n{counter}"
        aliases[node] = candidate
        counter += 1
    return aliases


def _render_mermaid(nodes: list[str], edges: list[tuple[str, str, str]]) -> str:
    aliases = _mermaid_aliases(nodes)
    linked = {n for src, _, dst in edges for n in (src, dst)}
    lines = ["graph LR"]
    for node in nodes:
        alias = aliases[node]
        if alias != node:
            lines.append(f'  {alias}["{_mermaid_text(node)}"]')
        elif node not in linked:
            lines.append(f"  {node}")  # isolated: declare it or it vanishes
    for src, relation, dst in edges:
        arrow = f"-->|{_mermaid_label(relation)}|" if relation else "-->"
        lines.append(f"  {aliases[src]} {arrow} {aliases[dst]}")
    return "\n".join(lines) + "\n"


def _dot_text(value: str) -> str:
    """Escape a DOT quoted string. Every id is quoted, so this is all it takes."""
    return (
        value.replace("\\", "\\\\")
        .replace('"', '\\"')
        .replace("\n", "\\n")
        .replace("\r", "\\r")
        .replace("\t", "\\t")
    )


def _render_dot(nodes: list[str], edges: list[tuple[str, str, str]]) -> str:
    linked = {n for src, _, dst in edges for n in (src, dst)}
    lines = ["digraph G {"]
    for node in nodes:
        if node not in linked:
            lines.append(f'  "{_dot_text(node)}";')
    for src, relation, dst in edges:
        attrs = f' [label="{_dot_text(relation)}"]' if relation else ""
        lines.append(f'  "{_dot_text(src)}" -> "{_dot_text(dst)}"{attrs};')
    lines.append("}")
    return "\n".join(lines) + "\n"


_RENDERERS = {"mermaid": _render_mermaid, "dot": _render_dot}


class GraphStore:
    """DynamoDB-backed property graph sharing the dynavec document table."""

    def __init__(self, config: DynavecConfig, boto_session: Any | None = None) -> None:
        import boto3

        session = boto_session or boto3.Session()
        self._config = config
        resource_kwargs: dict[str, object] = {"region_name": config.region}
        botocore_config = config.botocore_config()
        if botocore_config is not None:
            resource_kwargs["config"] = botocore_config
        self._ddb = session.resource("dynamodb", **resource_kwargs)
        self._table = self._ddb.Table(config.table)

    @staticmethod
    def _node_pk(ns: str, entity_id: str) -> str:
        return (
            f"{encode_key_component(ns)}{KEY_SEPARATOR}node{KEY_SEPARATOR}"
            f"{encode_key_component(entity_id)}"
        )

    # --------------------------------------------------------------- mutations
    def import_graph(
        self,
        ns: str,
        *,
        nodes: Sequence[dict[str, Any]] | None = None,
        edges: Sequence[dict[str, Any]] | None = None,
        batch_size: int = 100,
    ) -> GraphImportResult:
        """Prevalidate records, prepare unique nodes, and append grouped edges.

        ``batch_size`` bounds edges per UpdateItem, not item size. Existing
        metadata follows add_node semantics; duplicate edges remain duplicates.
        Prevalidation needs memory proportional to the import. AWS failures can
        leave partial writes; this operation is neither atomic nor idempotent.
        """
        return self._write_import(ns, _prepare_import(ns, nodes, edges, batch_size), batch_size)

    def import_graph_file(
        self,
        ns: str,
        *,
        json_file: str | Path | None = None,
        nodes_csv: str | Path | None = None,
        edges_csv: str | Path | None = None,
        batch_size: int = 100,
    ) -> GraphImportResult:
        """Load UTF-8 JSON or separate CSV files; validate both before writing.

        Supply a JSON object with nodes/edges arrays, or either/both CSV files.
        CSV props cells hold JSON objects. Errors include file/record context.
        """
        nodes, edges, node_contexts, edge_contexts = _load_files(json_file, nodes_csv, edges_csv)
        prepared = _prepare_import(
            ns, nodes, edges, batch_size, node_contexts=node_contexts, edge_contexts=edge_contexts
        )
        return self._write_import(ns, prepared, batch_size)

    def _write_import(
        self, ns: str, prepared: _PreparedImport, batch_size: int
    ) -> GraphImportResult:
        # add_node is safe to retry: it initializes lists only if absent and
        # assigns the same prevalidated metadata on every attempt.
        for entity_id, attrs in prepared.nodes.items():
            self.add_node(ns, entity_id, attrs.get("ntype"), attrs.get("props"))
        for src, edges in prepared.edges.items():
            for batch in chunked(edges, batch_size):
                # No application retry around appends or the multi-write import:
                # an ambiguous failure may have already appended the chunk.
                self._table.update_item(
                    Key={"pk": self._node_pk(ns, src)},
                    UpdateExpression="SET edges = list_append(if_not_exists(edges, :empty), :e)",
                    ExpressionAttributeValues={":e": batch, ":empty": []},
                )
        return GraphImportResult(len(prepared.nodes), prepared.edge_count)

    @retry()
    def add_node(
        self, ns: str, entity_id: str, ntype: str | None = None, props: Props | None = None
    ) -> None:
        props = _properties(props, depth=1)
        set_clauses = [
            "kind = if_not_exists(kind, :k)",
            "ns = if_not_exists(ns, :ns)",
            "entity_id = if_not_exists(entity_id, :eid)",
            "edges = if_not_exists(edges, :empty_list)",
            "docs = if_not_exists(docs, :empty_list)",
        ]
        values: dict[str, Any] = {
            ":k": "node",
            ":ns": ns,
            ":eid": entity_id,
            ":empty_list": [],
        }

        if ntype is not None:
            set_clauses.append("ntype = :t")
            values[":t"] = ntype
        else:
            set_clauses.append("ntype = if_not_exists(ntype, :null)")
            values[":null"] = None

        if props is not None:
            set_clauses.append("props = :p")
            values[":p"] = props
        else:
            set_clauses.append("props = if_not_exists(props, :empty_map)")
            values[":empty_map"] = {}

        self._table.update_item(
            Key={"pk": self._node_pk(ns, entity_id)},
            UpdateExpression="SET " + ", ".join(set_clauses),
            ExpressionAttributeValues=values,
        )

    @retry()
    def add_edge(
        self,
        ns: str,
        src: str,
        relation: str,
        dst: str,
        weight: float = 1.0,
        props: Props | None = None,
    ) -> None:
        # Validate before the first write: a rejected edge must not leave its
        # endpoints behind.
        edge = {
            "relation": relation,
            "target": dst,
            "weight": _edge_weight(weight),
            "props": _properties(props, depth=3) or {},
        }
        # ensure both endpoints exist, then append the edge to src's adjacency
        self.add_node(ns, src)
        self.add_node(ns, dst)
        self._table.update_item(
            Key={"pk": self._node_pk(ns, src)},
            UpdateExpression="SET edges = list_append(if_not_exists(edges, :empty), :e)",
            ExpressionAttributeValues={
                ":e": [edge],
                ":empty": [],
            },
        )

    @retry()
    def link_docs(self, ns: str, entity_id: str, doc_ids: list[str]) -> None:
        self.add_node(ns, entity_id)
        self._table.update_item(
            Key={"pk": self._node_pk(ns, entity_id)},
            UpdateExpression="SET docs = list_append(if_not_exists(docs, :empty), :d)",
            ExpressionAttributeValues={":d": list(doc_ids), ":empty": []},
        )

    def delete_edge(self, ns: str, src: str, relation: str, dst: str) -> int:
        """Remove every ``(src) -[relation]-> (dst)`` edge; return how many.

        Idempotent: a missing node or edge removes nothing and returns ``0``.
        Neither endpoint node is deleted.
        """
        return self._drop_edges(ns, src, dst, relation)

    def delete_node(self, ns: str, entity_id: str) -> int:
        """Delete a node, its outbound edges, and every inbound edge in ``ns``.

        Returns the number of inbound edges removed from other nodes.
        Idempotent: deleting a missing node is a no-op.

        Adjacency is embedded in the source node, so nothing indexes who points
        at ``entity_id``; finding inbound edges takes one scan of the namespace.
        Inbound edges are stripped before the node itself goes, so a failure
        partway through leaves the node in place and a retry finishes the job.
        """
        removed = 0
        for source_id, item in self._scan_nodes(ns, "pk, entity_id, edges"):
            if source_id == entity_id:  # self-loops go with the node
                continue
            if any(edge.get("target") == entity_id for edge in item.get("edges", [])):
                removed += self._drop_edges(ns, source_id, entity_id)
        self._delete_node_item(ns, entity_id)
        return removed

    @retry()
    def _delete_node_item(self, ns: str, entity_id: str) -> None:
        self._table.delete_item(Key={"pk": self._node_pk(ns, entity_id)})

    @retry(retry_on=_edges_changed_or_retryable)
    def _drop_edges(self, ns: str, src: str, dst: str, relation: str | None = None) -> int:
        """Read ``src``'s adjacency, filter, and write it back if it is unchanged.

        DynamoDB cannot remove list elements by value, and removing by index
        races with concurrent appends — hence the conditional whole-list write.
        ``relation=None`` matches edges to ``dst`` of any relation.
        """
        node = self.get_node(ns, src)
        if not node:
            return 0
        edges = node.get("edges", [])
        kept = [
            edge
            for edge in edges
            if not (
                edge.get("target") == dst
                and (relation is None or edge.get("relation") == relation)
            )
        ]
        if len(kept) == len(edges):
            return 0
        self._table.update_item(
            Key={"pk": self._node_pk(ns, src)},
            UpdateExpression="SET edges = :kept",
            ConditionExpression="edges = :old",
            ExpressionAttributeValues={":kept": kept, ":old": edges},
        )
        return len(edges) - len(kept)

    # ------------------------------------------------------------------ reads
    @retry()
    def get_node(self, ns: str, entity_id: str) -> dict[str, Any] | None:
        resp = self._table.get_item(Key={"pk": self._node_pk(ns, entity_id)})
        item = resp.get("Item")
        return cast(dict[str, Any], item) if item is not None else None

    @overload
    def neighbors(
        self,
        ns: str,
        entity_id: str,
        relation: str | None = None,
        *,
        min_weight: float | None = None,
        with_weights: Literal[False] = False,
    ) -> list[str]: ...

    @overload
    def neighbors(
        self,
        ns: str,
        entity_id: str,
        relation: str | None = None,
        *,
        min_weight: float | None = None,
        with_weights: Literal[True],
    ) -> list[tuple[str, float]]: ...

    @overload
    def neighbors(
        self,
        ns: str,
        entity_id: str,
        relation: str | None = None,
        *,
        min_weight: float | None = None,
        with_weights: bool,
    ) -> list[str] | list[tuple[str, float]]: ...

    def neighbors(
        self,
        ns: str,
        entity_id: str,
        relation: str | None = None,
        *,
        min_weight: float | None = None,
        with_weights: bool = False,
    ) -> list[str] | list[tuple[str, float]]:
        node = self.get_node(ns, entity_id)
        if not node:
            return []
        edges = [
            edge
            for edge in node.get("edges", [])
            if (relation is None or edge.get("relation") == relation)
            and (min_weight is None or float(edge.get("weight", 1.0)) >= min_weight)
        ]
        if with_weights:
            edges.sort(key=lambda edge: float(edge.get("weight", 1.0)), reverse=True)
            return [(edge["target"], float(edge.get("weight", 1.0))) for edge in edges]
        return [edge["target"] for edge in edges]

    def get_docs(self, ns: str, entity_ids: list[str]) -> list[str]:
        seen: set[str] = set()
        ordered: list[str] = []
        for eid in entity_ids:
            node = self.get_node(ns, eid)
            if not node:
                continue
            for doc_id in node.get("docs", []):
                if doc_id not in seen:
                    seen.add(doc_id)
                    ordered.append(doc_id)
        return ordered

    def list_node_ids(self, ns: str) -> list[str]:
        """Every entity id stored under ``ns``, sorted.

        The namespace lives in the node key, so — exactly like
        :meth:`~dynavec.client.Dynavec.list_vectors`, which scopes on the
        decoded vector key because ``ListVectors`` takes no server-side
        ``filter`` — the scope here is a prefix match on ``pk`` rather than a
        query on the ``_dv_ns`` tag. ``encode_key_component`` makes the prefix
        unambiguous: a namespace can never be a prefix of another one's key.

        This is a table scan. Fine for the export/debugging graphs this exists
        for; not something to put on a hot path.
        """
        return sorted(entity_id for entity_id, _ in self._scan_nodes(ns, "pk, entity_id"))

    @retry()
    def _scan_nodes(self, ns: str, projection: str) -> list[tuple[str, dict[str, Any]]]:
        """``(entity_id, item)`` for every node in ``ns``, following pagination."""
        prefix = f"{encode_key_component(ns)}{KEY_SEPARATOR}node{KEY_SEPARATOR}"
        params: dict[str, Any] = {
            "FilterExpression": "begins_with(pk, :prefix)",
            "ExpressionAttributeValues": {":prefix": prefix},
            "ProjectionExpression": projection,
        }
        nodes: list[tuple[str, dict[str, Any]]] = []
        while True:
            resp = self._table.scan(**params)
            for item in resp.get("Items", []):
                entity_id = item.get("entity_id")
                if entity_id is None:  # pre-``entity_id`` item: recover from the key
                    entity_id = decode_key_component(item["pk"][len(prefix) :])
                nodes.append((entity_id, item))
            start_key = resp.get("LastEvaluatedKey")
            if not start_key:
                return nodes
            params["ExclusiveStartKey"] = start_key

    # ----------------------------------------------------------------- export
    def graph_export(
        self,
        fmt: str,
        ns: str,
        *,
        roots: list[str] | None = None,
        relation: str | None = None,
    ) -> str:
        """Render the ``ns`` subgraph as Mermaid or Graphviz DOT source.

        Returns the diagram as a string — nothing is written or printed, so the
        caller decides whether it lands in a docs page, a log line, or a file.
        No new dependency: the text is emitted directly.

        Parameters
        ----------
        fmt:
            ``"mermaid"`` or ``"dot"``. Anything else raises ``ValueError``.
        ns:
            Namespace to export. Only this subgraph is walked, never the whole
            table.
        roots:
            Start the walk at these entities and follow edges outwards. The
            default (``None``) seeds from every node in the namespace, which is
            the whole subgraph including nodes nothing points at.
        relation:
            Only traverse and emit edges carrying this relation.

        Output is deterministic: nodes and edges are sorted, and each edge is
        emitted exactly once even when the graph contains cycles.
        """
        render = _RENDERERS.get(fmt)
        if render is None:
            supported = ", ".join(repr(f) for f in EXPORT_FORMATS)
            raise ValueError(f"Unknown export format {fmt!r}. Supported formats: {supported}.")
        nodes, edges = self._collect_subgraph(ns, roots, relation)
        return render(nodes, edges)

    def _collect_subgraph(
        self, ns: str, roots: list[str] | None, relation: str | None
    ) -> tuple[list[str], list[tuple[str, str, str]]]:
        """Breadth-first walk returning ``(sorted nodes, sorted unique edges)``.

        ``visited`` is what makes a cyclic graph terminate; ``edges`` is a set,
        so a duplicated adjacency entry still renders one arrow.
        """
        seeds = self.list_node_ids(ns) if roots is None else list(dict.fromkeys(roots))
        visited: set[str] = set(seeds)
        edges: set[tuple[str, str, str]] = set()
        queue = deque(seeds)
        while queue:
            entity_id = queue.popleft()
            node = self.get_node(ns, entity_id)
            if not node:
                continue
            for edge in node.get("edges", []):
                edge_relation = edge.get("relation") or ""
                if relation is not None and edge_relation != relation:
                    continue
                target = edge["target"]
                edges.add((entity_id, edge_relation, target))
                if target not in visited:
                    visited.add(target)
                    queue.append(target)
        return sorted(visited), sorted(edges)
