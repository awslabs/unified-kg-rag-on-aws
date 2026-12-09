# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0
"""The OpenSearch query DSL subset of the embedded search engine, over one index.

Exactly the clauses ``OpenSearchRetriever`` and ``OpenSearchIndexer`` build:
``match_all``, ``match_none``, ``ids``, ``term``, ``terms``, ``range``, ``exists``,
``multi_match`` (``best_fields``; ``fuzziness``/``max_expansions`` are
accepted and ignored), ``bool`` (``must``/``should``/``filter``/``must_not``)
and ``knn`` (``vector``/``k``/``filter``). A body's ``sort`` takes ``{field: {"order":
...}}`` entries, ``_score`` among them (``sort_hits``). Any other clause or parameter raises
``StoreRequestRejectedError``, as OpenSearch answers a query it cannot parse
with a 400, so a new query shape fails a test instead of silently matching
something else.

Scoring follows OpenSearch: ``multi_match`` takes the best field's BM25
(``bm25``); ``bool`` sums its ``must`` and ``should`` scores (``filter`` adds
nothing; ``should`` is optional next to ``must`` or ``filter``, else one must
match; ``must_not`` leaves out what it matches); ``match_all``, ``ids`` and a
``term``/``terms``/``range``/``exists`` clause outside a filter score 1; ``knn`` is an exact search (filter first, then the
top ``k``) scored by the field's ``space_type``.

Field values: a ``keyword`` field or an array matches when any element does;
a ``text`` field matches a ``term`` against its analyzed tokens; the
``name.keyword`` sub-field matches ``name`` exactly; ``attributes.<path>`` is
resolved as a dotted path; an unmapped string is a keyword, and so is any
value of a field a ``dynamic_templates`` entry (``path_match``) maps as one.
A keyword holds a number or boolean as its JSON text, as OpenSearch indexes
it (``2.0`` is "2.0", which a term ``2`` does not match). As on OpenSearch,
nothing inside an ``enabled: false`` object, nor an unmapped field of a
``dynamic: false`` object, is indexed (no clause matches it), and a
``term``/``terms``/``range`` on an ``index: false`` field is refused.
"""

from __future__ import annotations

import heapq
import threading
from collections.abc import Callable, Iterable
from dataclasses import dataclass, field
from fnmatch import fnmatchcase
from functools import cmp_to_key
from typing import Any

import numpy as np

from unified_kg_rag.adapters.local.search_engine.analyzers import get_analyzer
from unified_kg_rag.adapters.local.search_engine.bm25 import FieldIndex
from unified_kg_rag.shared.exceptions import StoreRequestRejectedError

Scores = dict[str, float]

NUMERIC_TYPES = frozenset(
    {"integer", "long", "short", "byte", "double", "float", "half_float"}
)
SPACE_TYPES = frozenset({"cosinesimil", "l2", "innerproduct"})


def rejected(reason: str) -> StoreRequestRejectedError:
    """The error OpenSearch's 400 for an unparsable query maps to."""
    reason = f"parsing_exception: {reason}"
    return StoreRequestRejectedError(
        f"Embedded search engine rejected the request: {reason}", reason=reason
    )


@dataclass(frozen=True)
class FieldSpec:
    type: str
    analyzer: str | None = None
    dimension: int | None = None
    space_type: str | None = None
    # A multi-field's parent (``name`` of ``name.keyword``).
    source_path: str | None = None
    # ``index: false``: kept in ``_source``, not searchable.
    indexed: bool = True
    # An object's ``dynamic`` (whether a new field under it is indexed) and
    # ``enabled`` (whether anything under it is).
    dynamic: bool = True
    enabled: bool = True


def _dynamic(value: Any) -> bool:
    """A mapping's ``dynamic`` setting as whether a new field is indexed
    (``true`` and ``runtime`` index it, ``false`` and ``strict`` do not)."""
    return str(value).lower() not in ("false", "strict")


def field_specs(mappings: dict[str, Any]) -> dict[str, FieldSpec]:
    """Mapped field path -> its spec, sub-fields and object properties included."""
    specs: dict[str, FieldSpec] = {}

    def walk(properties: dict[str, Any], prefix: str) -> None:
        for name, body in (properties or {}).items():
            if not isinstance(body, dict):
                continue
            path = f"{prefix}{name}"
            enabled = body.get("enabled", True) is not False
            if "properties" in body and enabled:
                walk(body["properties"], f"{path}.")
            kind = body.get("type", "object")
            method = body.get("method") or {}
            specs[path] = FieldSpec(
                type=kind,
                analyzer=body.get("analyzer") if kind == "text" else None,
                dimension=body.get("dimension"),
                space_type=(
                    method.get("space_type", "l2") if kind == "knn_vector" else None
                ),
                indexed=body.get("index", True) is not False,
                dynamic=_dynamic(body.get("dynamic", True)),
                enabled=enabled,
            )
            for sub_name, sub in (body.get("fields") or {}).items():
                specs[f"{path}.{sub_name}"] = FieldSpec(
                    type=sub.get("type", "keyword"),
                    analyzer=sub.get("analyzer") if sub.get("type") == "text" else None,
                    source_path=path,
                )

    walk(mappings.get("properties") or {}, "")
    return specs


def _flatten(value: Any) -> list[Any]:
    if isinstance(value, list):
        return [item for element in value for item in _flatten(element)]
    return [] if value is None else [value]


def resolve_path(source: dict[str, Any], path: str) -> list[Any]:
    """The values at ``path`` in ``source`` (a top-level key, else dotted)."""
    if path in source:
        return _flatten(source[path])
    values: list[Any] = [source]
    for part in path.split("."):
        values = [
            element[part]
            for value in values
            for element in _flatten(value)
            if isinstance(element, dict) and part in element
        ]
    return [item for value in values for item in _flatten(value)]


def _keyword(value: Any) -> str:
    """``value`` as OpenSearch indexes it into a keyword field (and reads a
    term on one): a number or boolean as its JSON text, ``2.0`` as "2.0"."""
    if isinstance(value, bool):
        return "true" if value else "false"
    return str(value)


def _number(value: Any) -> float | None:
    if isinstance(value, bool):
        return None
    if isinstance(value, int | float):
        return float(value)
    if isinstance(value, str):
        try:
            return float(value)
        except ValueError:
            return None
    return None


@dataclass
class VectorField:
    ids: list[str]
    rows: dict[str, int]
    matrix: np.ndarray  # (n, dimension) float32
    norms: np.ndarray  # (n,) float32
    dimension: int
    space_type: str


@dataclass
class LoadedIndex:
    """One index held in memory: its documents, vectors and lazy field indexes.

    A write bumps the index generation and the engine loads a new
    ``LoadedIndex``, so the lazy indexes never outlive the documents they index.
    """

    name: str
    generation: int
    mappings: dict[str, Any]
    settings: dict[str, Any]
    sources: dict[str, dict[str, Any]]
    vectors: dict[str, VectorField]
    specs: dict[str, FieldSpec] = field(init=False)
    _keyword_patterns: list[str] = field(init=False)
    _text: dict[str, FieldIndex] = field(init=False, default_factory=dict)
    _keywords: dict[str, dict[str, set[str]]] = field(init=False, default_factory=dict)
    _lock: threading.Lock = field(init=False, default_factory=threading.Lock)

    def __post_init__(self) -> None:
        self.specs = field_specs(self.mappings)
        self._keyword_patterns = [
            template["path_match"]
            for entry in self.mappings.get("dynamic_templates") or []
            for template in entry.values()
            if isinstance(template, dict)
            and isinstance(template.get("path_match"), str)
            and (template.get("mapping") or {}).get("type") == "keyword"
        ]

    def searchable(self, path: str) -> bool:
        """Whether OpenSearch indexes values at ``path``: not inside an
        ``enabled: false`` object, and mapped or under objects that map a
        new field (``dynamic``; the root's from the mappings)."""
        parts = path.split(".")
        dynamic = _dynamic(self.mappings.get("dynamic", True))
        for i in range(1, len(parts)):
            parent = self.specs.get(".".join(parts[:i]))
            if parent is None:
                continue
            if not parent.enabled:
                return False
            dynamic = parent.dynamic
        spec = self.specs.get(path)
        return spec.enabled if spec is not None else dynamic

    def spec(self, path: str) -> FieldSpec | None:
        """The spec of ``path``: its mapping, else a keyword when a
        ``dynamic_templates`` entry maps it as one (OpenSearch would map it
        on its first write)."""
        spec = self.specs.get(path)
        if spec is None and any(
            fnmatchcase(path, pattern) for pattern in self._keyword_patterns
        ):
            return FieldSpec(type="keyword")
        return spec

    def text_index(self, path: str) -> FieldIndex:
        """The BM25 index of text field ``path``, built on first use."""
        with self._lock:
            built = self._text.get(path)
            if built is None:
                analyze = get_analyzer(self.specs[path].analyzer)
                built = FieldIndex()
                for doc_id, source in self.sources.items():
                    texts = [str(v) for v in resolve_path(source, path)]
                    built.add(doc_id, [t for text in texts for t in analyze(text)])
                self._text[path] = built
            return built

    def keyword_index(self, path: str) -> dict[str, set[str]]:
        """Keyword value at ``path`` (a sub-field's parent) -> the ids of the
        documents holding it, built on first use."""
        with self._lock:
            built = self._keywords.get(path)
            if built is None:
                spec = self.specs.get(path)
                source_path = spec.source_path if spec and spec.source_path else path
                built = {}
                for doc_id, source in self.sources.items():
                    for value in resolve_path(source, source_path):
                        built.setdefault(_keyword(value), set()).add(doc_id)
                self._keywords[path] = built
            return built


Evaluator = Callable[[LoadedIndex, Any], Scores]
_CLAUSES: dict[str, Evaluator] = {}


def _clause(name: str) -> Callable[[Evaluator], Evaluator]:
    def decorator(func: Evaluator) -> Evaluator:
        _CLAUSES[name] = func
        return func

    return decorator


def evaluate(index: LoadedIndex, query: Any) -> Scores:
    """The documents of ``index`` that ``query`` matches, with their scores."""
    if not isinstance(query, dict) or len(query) != 1:
        raise rejected(f"a query must be an object with one clause, got {query!r}")
    ((name, body),) = query.items()
    handler = _CLAUSES.get(name)
    if handler is None:
        raise rejected(f"unsupported query clause [{name}]")
    return handler(index, body)


def _require_keys(clause: str, body: Any, allowed: set[str]) -> dict[str, Any]:
    if not isinstance(body, dict):
        raise rejected(f"[{clause}] takes an object, got {body!r}")
    unknown = set(body) - allowed
    if unknown:
        raise rejected(f"[{clause}] does not support {sorted(unknown)}")
    return body


def _single_field(clause: str, body: Any) -> tuple[str, Any]:
    if not isinstance(body, dict) or len(body) != 1:
        raise rejected(f"[{clause}] takes exactly one field, got {body!r}")
    ((path, value),) = body.items()
    return path, value


@_clause("match_all")
def _match_all(index: LoadedIndex, body: Any) -> Scores:
    _require_keys("match_all", body, set())
    return dict.fromkeys(index.sources, 1.0)


@_clause("ids")
def _ids(index: LoadedIndex, body: Any) -> Scores:
    values = _require_keys("ids", body, {"values"}).get("values")
    if not isinstance(values, list):
        raise rejected("[ids] takes a list of values")
    return {str(v): 1.0 for v in values if str(v) in index.sources}


def _matching(
    index: LoadedIndex, path: str, accept: Callable[[list[Any], FieldSpec | None], bool]
) -> Scores:
    spec = index.specs.get(path)
    source_path = spec.source_path if spec and spec.source_path else path
    return {
        doc_id: 1.0
        for doc_id, source in index.sources.items()
        if accept(resolve_path(source, source_path), spec)
    }


def _searched(index: LoadedIndex, path: str, clause: str) -> bool:
    """Whether a ``clause`` on ``path`` can match: ``False`` where OpenSearch
    indexes nothing (``LoadedIndex.searchable``). A search of an
    ``index: false`` field is refused, as OpenSearch refuses it."""
    if not index.searchable(path):
        return False
    spec = index.specs.get(path)
    if spec is not None and not spec.indexed:
        raise rejected(
            f"[{clause}] failed to create query: Cannot search on field [{path}] "
            "since it is not indexed."
        )
    return True


def _term_docs(index: LoadedIndex, path: str, values: list[Any]) -> Scores:
    if path == "_id":
        return {doc_id: 1.0 for v in values if (doc_id := _keyword(v)) in index.sources}
    if not _searched(index, path, "term"):
        return {}
    spec = index.spec(path)
    if spec is not None and spec.type == "text":
        # A term is not analyzed: it matches a token of the field as indexed.
        text = index.text_index(path)
        return {doc_id: 1.0 for v in values for doc_id in text.docs_with(_keyword(v))}
    if spec is not None and spec.type == "knn_vector":
        raise rejected(f"[{path}] is a knn_vector field and cannot be filtered")
    if spec is not None and spec.type in NUMERIC_TYPES:
        numbers = {_number(v) for v in values}
        if None in numbers:
            raise rejected(f"a value of [{path}] is not a number: {values!r}")
        return _matching(
            index,
            path,
            lambda doc_values, _spec: any(_number(v) in numbers for v in doc_values),
        )
    # Any other field (keyword, a keyword sub-field, an unmapped value) is
    # looked up, not scanned: a filter on a few ids is the common case.
    keywords = index.keyword_index(path)
    return {doc_id: 1.0 for v in values for doc_id in keywords.get(_keyword(v), ())}


@_clause("term")
def _term(index: LoadedIndex, body: Any) -> Scores:
    path, value = _single_field("term", body)
    if isinstance(value, dict):
        value = _require_keys("term", value, {"value"}).get("value")
    if isinstance(value, list | dict) or value is None:
        raise rejected(f"[term] takes one value for [{path}], got {value!r}")
    return _term_docs(index, path, [value])


@_clause("exists")
def _exists(index: LoadedIndex, body: Any) -> Scores:
    """The documents with a value at the field (``null`` and ``[]`` are none,
    as OpenSearch indexes neither)."""
    path = _require_keys("exists", body, {"field"}).get("field")
    if not isinstance(path, str):
        raise rejected(f"[exists] takes a field name, got {path!r}")
    spec = index.specs.get(path)
    if not index.searchable(path) or (spec is not None and not spec.indexed):
        return {}
    return _matching(index, path, lambda doc_values, _spec: bool(doc_values))


@_clause("terms")
def _terms(index: LoadedIndex, body: Any) -> Scores:
    path, values = _single_field("terms", body)
    if not isinstance(values, list):
        raise rejected(f"[terms] takes a list for [{path}], got {values!r}")
    return _term_docs(index, path, values)


_RANGE_OPERATORS: dict[str, Callable[[Any, Any], bool]] = {
    "gt": lambda a, b: a > b,
    "gte": lambda a, b: a >= b,
    "lt": lambda a, b: a < b,
    "lte": lambda a, b: a <= b,
}


@_clause("range")
def _range(index: LoadedIndex, body: Any) -> Scores:
    path, bounds = _single_field("range", body)
    bounds = _require_keys("range", bounds, set(_RANGE_OPERATORS))
    if not _searched(index, path, "range"):
        return {}
    spec = index.spec(path)
    numeric = spec is not None and spec.type in NUMERIC_TYPES
    if numeric and any(_number(v) is None for v in bounds.values()):
        raise rejected(f"a bound of [{path}] is not a number: {bounds!r}")

    numeric_bounds = {op: _number(bound) for op, bound in bounds.items()}

    def accept(doc_values: list[Any], _spec: FieldSpec | None) -> bool:
        for value in doc_values:
            # An unmapped number compares as one; a keyword's as text.
            is_number = isinstance(value, int | float) and not isinstance(value, bool)
            number = _number(value) if numeric or (is_number and spec is None) else None
            if number is not None:
                if all(b is not None for b in numeric_bounds.values()) and all(
                    _RANGE_OPERATORS[op](number, b) for op, b in numeric_bounds.items()
                ):
                    return True
            elif all(
                _RANGE_OPERATORS[op](_keyword(value), _keyword(b))
                for op, b in bounds.items()
            ):
                return True
        return False

    return _matching(index, path, accept)


def _clauses(clause: str, body: Any) -> list[Any]:
    if body is None:
        return []
    if isinstance(body, dict):
        return [body]
    if isinstance(body, list):
        return body
    raise rejected(f"[bool.{clause}] takes an object or a list, got {body!r}")


@_clause("bool")
def _bool(index: LoadedIndex, body: Any) -> Scores:
    body = _require_keys("bool", body, {"must", "should", "filter", "must_not"})
    # A match_all must clause (None here) matches every document at score 1:
    # it is not listed, so an id lookup beside it (``{"must": [match_all],
    # "filter": [ids]}``) costs the ids, not the whole index, under the GIL.
    must = [
        None if _is_match_all(q) else evaluate(index, q)
        for q in _clauses("must", body.get("must"))
    ]
    should = [evaluate(index, q) for q in _clauses("should", body.get("should"))]
    filters = [evaluate(index, q) for q in _clauses("filter", body.get("filter"))]
    excluded = {
        doc_id
        for q in _clauses("must_not", body.get("must_not"))
        for doc_id in evaluate(index, q)
    }
    required = [*(s for s in must if s is not None), *filters]
    candidates: set[str]
    if required:
        smallest: Scores = min(required, key=len)
        candidates = set(smallest)
        for matched in required:
            candidates.intersection_update(matched)
    elif must:
        candidates = set(index.sources)
    elif should:
        candidates = {doc_id for scores in should for doc_id in scores}
    elif "must_not" in body:
        # Only must_not: every other document, unscored (as OpenSearch).
        return dict.fromkeys(set(index.sources) - excluded, 0.0)
    else:
        # An empty bool matches every document.
        return dict.fromkeys(index.sources, 1.0)
    candidates -= excluded
    if not must and not should:
        return dict.fromkeys(candidates, 0.0)
    return {
        doc_id: sum(1.0 if s is None else s.get(doc_id, 0.0) for s in must)
        + sum(s.get(doc_id, 0.0) for s in should)
        for doc_id in candidates
    }


def _is_match_all(query: Any) -> bool:
    """Whether ``query`` is a (valid) ``match_all`` clause."""
    if not isinstance(query, dict) or set(query) != {"match_all"}:
        return False
    _require_keys("match_all", query["match_all"], set())
    return True


@_clause("multi_match")
def _multi_match(index: LoadedIndex, body: Any) -> Scores:
    body = _require_keys(
        "multi_match", body, {"query", "fields", "fuzziness", "max_expansions"}
    )
    text, fields = body.get("query"), body.get("fields")
    if not isinstance(text, str) or not isinstance(fields, list) or not fields:
        raise rejected("[multi_match] takes a query string and a list of fields")
    best: Scores = {}
    for path in fields:
        if not isinstance(path, str) or "^" in path or "*" in path:
            raise rejected(f"[multi_match] field [{path}] is not supported")
        spec = index.specs.get(path)
        if spec is None or spec.type != "text":
            continue  # OpenSearch skips an unmapped field.
        tokens = get_analyzer(spec.analyzer)(text)
        for doc_id, score in index.text_index(path).score(tokens).items():
            if score > best.get(doc_id, -1.0):
                best[doc_id] = score
    return best


def vector_scores(
    vectors: VectorField, query: np.ndarray, rows: np.ndarray | None = None
) -> np.ndarray:
    """OpenSearch's score of ``query`` against ``rows`` of the field (every
    row when ``None``, scored in place rather than on a copy)."""
    matrix = vectors.matrix if rows is None else vectors.matrix[rows]
    if vectors.space_type == "cosinesimil":
        norms = vectors.norms if rows is None else vectors.norms[rows]
        cosine = matrix @ query / (norms * float(np.linalg.norm(query)))
        return np.asarray((1.0 + cosine) / 2.0)
    if vectors.space_type == "l2":
        return np.asarray(1.0 / (1.0 + np.sum((matrix - query) ** 2, axis=1)))
    product = matrix @ query
    return np.asarray(
        np.where(product >= 0, product + 1.0, 1.0 / (1.0 - np.minimum(product, 0.0)))
    )


# Above this share of a field's rows a filtered cosine/innerproduct kNN
# scores the whole matrix in place and keeps the allowed rows. Over 50k x 1024
# rows gathering (copying) the rows first costs as much as the product over
# all of them at about 10% kept with 4 BLAS threads and 20% with 1, and up to
# 8x more at 50%; below that the gather wins (0.5 ms vs 4 ms at 1%). An l2 kNN
# always gathers: its ``matrix - query`` copies every row it scores anyway.
_SCORE_IN_PLACE_FRACTION = 0.1


def _top_k(ids: list[str], scores: np.ndarray, k: int) -> Scores:
    """The ``k`` best ``ids`` by score, ties by id: only the rows scoring at
    least the k-th best score are sorted."""
    if len(ids) > k and not np.isnan(scores).any():
        kth = np.partition(scores, len(scores) - k)[len(scores) - k]
        candidates: Iterable[int] = np.flatnonzero(scores >= kth).tolist()
    else:
        candidates = range(len(ids))
    ranked = sorted(
        ((ids[i], float(scores[i])) for i in candidates), key=lambda p: (-p[1], p[0])
    )
    return dict(ranked[:k])


@_clause("knn")
def _knn(index: LoadedIndex, body: Any) -> Scores:
    path, params = _single_field("knn", body)
    params = _require_keys("knn", params, {"vector", "k", "filter"})
    spec = index.specs.get(path)
    if spec is None or spec.type != "knn_vector":
        raise rejected(f"Field '{path}' is not knn_vector type.")
    vector, k = params.get("vector"), params.get("k")
    if not isinstance(vector, list) or not isinstance(k, int) or k < 1:
        raise rejected("[knn] takes a vector and a positive k")
    if len(vector) != spec.dimension:
        raise rejected(
            f"Query vector has invalid dimension: {len(vector)}. "
            f"Dimension should be: {spec.dimension}"
        )
    query = np.asarray(vector, dtype=np.float32)
    if spec.space_type == "cosinesimil" and not np.any(query):
        raise rejected("zero vector is not supported when space type is [cosinesimil]")
    # A filter that only excludes (the seed-graph predicate on text units)
    # lists what it excludes, not every other document.
    excluding = _exclusions(params["filter"]) if "filter" in params else None
    allowed = (
        evaluate(index, params["filter"])
        if "filter" in params and excluding is None
        else None
    )
    excluded = (
        None
        if excluding is None
        else {doc_id for q in excluding for doc_id in evaluate(index, q)}
    )
    stored = index.vectors.get(path)
    if stored is None:
        return {}
    if allowed is None and excluded is None:
        return _top_k(stored.ids, vector_scores(stored, query), k)
    if excluded is not None:
        keep = np.ones(len(stored.ids), dtype=bool)
        keep[[row for i in excluded if (row := stored.rows.get(i)) is not None]] = False
        rows = np.flatnonzero(keep)
    else:
        rows = np.sort(
            np.fromiter(
                (row for i in allowed or () if (row := stored.rows.get(i)) is not None),
                dtype=np.int64,
            )
        )
    if not rows.size:
        return {}
    kept = rows.size / len(stored.ids)
    if stored.space_type != "l2" and kept > _SCORE_IN_PLACE_FRACTION:
        # Copying many rows out costs more than one product over all of them.
        return _top_k_rows(stored.ids, vector_scores(stored, query), rows, k)
    ids = [stored.ids[row] for row in rows.tolist()]
    return _top_k(ids, vector_scores(stored, query, rows), k)


def _exclusions(query: Any) -> list[Any] | None:
    """The ``must_not`` clauses of a ``{"bool": {"must_not": ...}}`` query
    (nothing else), else ``None``."""
    if not isinstance(query, dict) or set(query) != {"bool"}:
        return None
    body = query["bool"]
    if not isinstance(body, dict) or set(body) != {"must_not"}:
        return None
    return _clauses("must_not", body["must_not"])


def _top_k_rows(ids: list[str], scores: np.ndarray, rows: np.ndarray, k: int) -> Scores:
    """``_top_k`` of the ``rows`` (sorted) of ``ids`` and ``scores``: only
    the rows it ranks have their ids read."""
    kept = scores[rows]
    if len(rows) > k and not np.isnan(kept).any():
        kth = np.partition(kept, len(kept) - k)[len(kept) - k]
        candidates = rows[np.flatnonzero(kept >= kth)].tolist()
    else:
        candidates = rows.tolist()
    ranked = sorted(
        ((ids[i], float(scores[i])) for i in candidates), key=lambda p: (-p[1], p[0])
    )
    return dict(ranked[:k])


Hit = tuple[LoadedIndex, str, float]


# A search body's ``sort`` as parsed (``parse_sort``): (field, descending).
SortFields = list[tuple[str, bool]]
# The sort field that names a hit's score, as in OpenSearch.
SCORE_SORT_FIELD = "_score"


def parse_sort(sort: Any) -> SortFields:
    """``[{field: {"order": "asc" | "desc"}}, ...]`` -> (field, descending).
    Parsed once per search: sorting compares every pair of hits."""
    if not isinstance(sort, list):
        raise rejected(f"[sort] takes a list, got {sort!r}")
    fields = []
    for entry in sort:
        path, options = _single_field("sort", entry)
        order = _require_keys("sort", options, {"order"}).get("order", "asc")
        if order not in ("asc", "desc"):
            raise rejected(f"[sort] order must be asc or desc, got {order!r}")
        fields.append((path, order == "desc"))
    return fields


def rank_key(hit: Hit) -> tuple[float, str, str]:
    """The score order of hits: best first, ties by index name then id."""
    index, doc_id, score = hit
    return -score, index.name, doc_id


def top_hits(hits: list[Hit], size: int) -> list[Hit]:
    """The ``size`` best of ``hits`` in score order (``rank_key``).

    A partial selection, not a sort of every match: the key is unique per
    hit, so the result is the head of the full sort.
    """
    return heapq.nsmallest(size, hits, key=rank_key)


def sort_values(hit: Hit, fields: SortFields) -> list[Any]:
    """The values ``hit`` sorts by under a body's sort ``fields`` (a hit's
    ``sort`` in the response, which ``search_after`` takes back): its score
    for ``_score``, a numeric field's number, any other's keyword; of a
    multi-valued field the
    smallest ascending, the largest descending; ``None`` without one."""
    index, doc_id, score = hit
    values: list[Any] = []
    for path, descending in fields:
        if path == SCORE_SORT_FIELD:
            values.append(score)
            continue
        spec = index.spec(path)
        raw = resolve_path(index.sources[doc_id], path)
        if spec is not None and spec.type in NUMERIC_TYPES:
            held: list[Any] = [n for v in raw if (n := _number(v)) is not None]
        else:
            held = [_keyword(v) for v in raw]
        values.append((max(held) if descending else min(held)) if held else None)
    return values


def _compare_values(fields: SortFields, x: list[Any], y: list[Any]) -> int:
    """``x`` against ``y`` (``sort_values``) in sort order; a missing value
    comes last either way. 0: tied on every field."""
    for (_, descending), a, b in zip(fields, x, y, strict=True):
        if a == b:
            continue
        if a is None or b is None:
            return 1 if a is None else -1
        if isinstance(a, str) != isinstance(b, str):
            raise rejected(f"[search_after] value {b!r} is not of the sort's type")
        return -1 if (a > b if descending else a < b) else 1
    return 0


def sort_hits(
    hits: list[Hit], fields: SortFields, size: int, after: list[Any] | None = None
) -> list[Hit]:
    """The first ``size`` of ``hits`` in a search body's sort order
    (``fields``, see ``parse_sort``), after ``after`` (``search_after``: the sort values of the last hit of
    the page before) when given.

    As OpenSearch sorts: a numeric field by number, any other by keyword; a
    multi-valued field by its smallest value ascending and its largest
    descending; a document without the field comes last either way. Ties
    keep the score order (``rank_key``).
    """
    if after is None and fields == RELEVANCE_SORT:
        if (top := _relevance_top(hits, size)) is not None:
            return top
    keyed = [(sort_values(hit, fields), hit) for hit in hits]
    if after is not None:
        if not isinstance(after, list) or len(after) != len(fields):
            raise rejected(
                "[search_after] takes one value per sort field, got " f"{after!r}"
            )
        keyed = [
            (values, hit)
            for values, hit in keyed
            if _compare_values(fields, values, after) > 0
        ]

    if after is None and (keys := _sort_keys(keyed, fields)) is not None:
        # One key a hit, compared in C: the comparator below runs a Python
        # call per comparison (most of a `simple` search's package time).
        return [
            hit
            for _, _, hit in heapq.nsmallest(
                size,
                (
                    (key, rank_key(hit), hit)
                    for key, (_, hit) in zip(keys, keyed, strict=True)
                ),
                key=lambda entry: (entry[0], entry[1]),
            )
        ]

    def compare(a: tuple[list[Any], Hit], b: tuple[list[Any], Hit]) -> int:
        order = _compare_values(fields, a[0], b[0])
        if order:
            return order
        first, second = rank_key(a[1]), rank_key(b[1])
        return -1 if first < second else int(first > second)

    return [hit for _, hit in heapq.nsmallest(size, keyed, key=cmp_to_key(compare))]


# The order of a search scored by relevance (the retrievers'
# ``_RELEVANCE_ORDER``), as parsed: by score, equal scores by id.
RELEVANCE_SORT: SortFields = [(SCORE_SORT_FIELD, True), ("id", False)]


def _relevance_top(hits: list[Hit], size: int) -> list[Hit] | None:
    """:data:`RELEVANCE_SORT`'s first ``size`` of ``hits``, keyed by the
    score and the hit's id: a document indexed by its ``id`` keeps it in its
    source (``bulk_index``), so the id field's keyword is the hit's id.
    ``None`` (the general path) where a hit's source holds another id or
    none, or an index maps ``id`` as a number."""
    numeric_ids: dict[str, bool] = {}
    for index, doc_id, _ in hits:
        if index.name not in numeric_ids:
            spec = index.spec("id")
            numeric_ids[index.name] = spec is not None and spec.type in NUMERIC_TYPES
        if numeric_ids[index.name] or index.sources[doc_id].get("id") != doc_id:
            return None
    return heapq.nsmallest(size, hits, key=lambda hit: (-hit[2], hit[1], hit[0].name))


class _Descending:
    """A keyword that sorts in reverse (a key of a descending keyword sort)."""

    __slots__ = ("value",)

    def __init__(self, value: str) -> None:
        self.value = value

    def __eq__(self, other: object) -> bool:
        return isinstance(other, _Descending) and self.value == other.value

    def __hash__(self) -> int:
        return hash(self.value)

    def __lt__(self, other: _Descending) -> bool:
        return self.value > other.value


def _sort_keys(
    keyed: list[tuple[list[Any], Hit]], fields: SortFields
) -> list[tuple[tuple[int, Any], ...]] | None:
    """A key per hit that orders as :func:`_compare_values` does: per field,
    a missing value last, then the value (negated, or reversed, descending).
    ``None`` where no key does: a field whose values mix keywords and numbers
    (the comparator rejects them when it meets a pair), or a NaN value or
    score (no order: the comparator's order is the one kept)."""
    if any(hit[2] != hit[2] for _, hit in keyed):
        return None
    columns: list[list[tuple[int, Any]]] = []
    for i, (_, descending) in enumerate(fields):
        values = [values[i] for values, _ in keyed]
        present = [value for value in values if value is not None]
        kinds = {isinstance(value, str) for value in present}
        if len(kinds) > 1:
            return None
        if kinds == {True}:
            wrap: Any = _Descending if descending else str
        elif any(value != value for value in present):  # NaN
            return None
        else:
            wrap = (lambda value: -value) if descending else (lambda value: value)
        columns.append(
            [(1, 0) if value is None else (0, wrap(value)) for value in values]
        )
    return list(zip(*columns, strict=True)) if columns else [()] * len(keyed)
