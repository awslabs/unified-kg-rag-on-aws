# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0
"""Renamed and removed configuration keys, and what the refusal of the
former and the warning of the latter say."""

import functools
import types
from collections.abc import Iterator
from typing import Any, Union, get_args, get_origin

from pydantic import BaseModel

# Settings a release renamed -> the key, or keys, that replace each. A config
# that sets one does not load: it is an unknown key, whose refusal names the
# replacement (:func:`unknown_key_note`).
RENAMED_KEYS: dict[str, tuple[str, ...]] = {
    "evaluation.prices": ("models.prices",),
    "processing.document_parsing.index_value": (
        "processing.document_parsing.namespace",
    ),
    # The flat retry keys, before the per-caller profiles: each governed the
    # callers whose profiles it names.
    "retry.max_attempts": (
        "retry.model.max_attempts",
        "retry.ingestion_item.max_attempts",
    ),
    "retry.base_delay_seconds": (
        "retry.model.base_delay_seconds",
        "retry.model_server.base_delay_seconds",
        "retry.graph_store.base_delay_seconds",
    ),
    "retry.max_delay_seconds": (
        "retry.model.max_delay_seconds",
        "retry.model_server.max_delay_seconds",
    ),
    "retry.max_total_seconds": (
        "retry.model.max_total_seconds",
        "retry.model_server.max_total_seconds",
    ),
    "retry.model_server_max_attempts": ("retry.model_server.max_attempts",),
    "retry.graph_store_max_attempts": ("retry.graph_store.max_attempts",),
    "retry.query_store_max_attempts": ("retry.query_store.max_attempts",),
}


def removed_key_warning(path: str, where: str | None = None) -> str:
    """The warning a config that sets the removed ``path`` gets (``where``:
    how the loader names it, a file key or an environment variable)."""
    return f"Config key {where or path} is removed and ignored: {REMOVED_KEYS[path]}"


# Removed settings -> why they are gone. A config that sets one, or a key
# under a removed section, loads with a WARNING and the setting ignored.
REMOVED_KEYS: dict[str, str] = {
    "aws.bedrock.guardrail.apply_to": (
        "the guardrail screens the user query and the answer only; ingestion "
        "and evaluation models are never guarded"
    ),
    "indexing.cross_run_merge": (
        "an incremental run always merges its delta into the stored graph; "
        "without the merge (false, 0.2.3's default) a run overwrote entities "
        "other documents still cite"
    ),
    **{
        f"graph.visualization.{key}": (
            "ingestion no longer renders visualizations; run-visualization "
            "renders the visualization_data.json it writes "
            "(graph.visualization.export_data), with a spring layout"
        )
        for key in (
            "enabled",
            "embedding_method",
            "layout_method",
            "layout",
            "embeddings",
        )
    },
    **{
        f"indexing.opensearch.{key}": (
            "the persisted S3 embedding cache is gone; an incremental run "
            "(providers.doc_status.enabled) embeds only the documents it "
            "re-indexes"
        )
        for key in ("persist_embedding_cache", "embedding_cache_s3_key")
    },
    "cache.chunking": (
        "a stage-cache entry of more than 1,000 items or 50 MB is always "
        "written in chunk files"
    ),
    "search.lightrag_search.structured_keyword_output": (
        "keyword extraction parses the model's text answer; the structured "
        "output pilot was removed before any release"
    ),
    **dict.fromkeys(
        (
            "search.global_search.reduce_with_llm",
            "search.global_search.map_reduce_model_id",
            "models.roles.global_reduce",
        ),
        "global search runs no reduce call: the ranked key points go to the "
        "answer model as one context section (0.2.3 reduced them with "
        "map_reduce_model_id by default)",
    ),
    "search.fusion.method": (
        "results are always fused by reciprocal rank fusion (rrf, the default "
        "before); weighted fusion is gone"
    ),
    **{
        f"graph.visualization.centrality.{key}": (
            "the visualization computes degree, betweenness and PageRank "
            "centrality; closeness and eigenvector centrality were never "
            "displayed"
        )
        for key in (
            "calculate_closeness",
            "calculate_eigenvector",
            "eigenvector_max_iter",
            "eigenvector_tol",
        )
    },
    "search.reranking.enabled": (
        "providers.rerank.kind picks the reranker, so reranking stays on; set "
        "providers.rerank.kind: none to turn it off"
    ),
    **{
        f"graph.analysis.statistics.{key}": (
            "the graph_analysis stage computes the density and the connected "
            "components; no stage read the average clustering coefficient or "
            "the diameter, which are no longer computed"
        )
        for key in (
            "calculate_density",
            "calculate_clustering",
            "calculate_components",
            "calculate_average_clustering",
            "calculate_diameter",
        )
    },
    "fixing": (
        "output fixing is always on (the default before); models.roles.fixing "
        "picks its model"
    ),
    "evaluation.warm_up_query": (
        "run-eval always answers one untimed, unscored warm-up query per "
        "strategy and run (the default before)"
    ),
    **dict.fromkeys(
        (
            "graph.community_detection.auto_resolution",
            "graph.community_detection.auto_resolution_candidates",
            "graph.community_detection.auto_resolution_max_nodes",
        ),
        "the modularity sweep is gone (it merged unrelated communities on the "
        "upper levels); set graph.community_detection.resolution",
    ),
    "aws.dynamodb.billing_mode": (
        "a table the library creates is on-demand (PAY_PER_REQUEST, the only "
        "value that worked); provision the table yourself, with "
        "aws.dynamodb.create_table_if_missing: false, for another mode"
    ),
    "evaluation.langchain_metrics": (
        "the langchain evaluator is removed; ragas' answer_correctness "
        "(evaluation.ragas_metrics) scores correctness against the answer"
    ),
}


def _sets(data: Any, path: str) -> bool:
    return _get(data, path) is not _ABSENT


def _get(data: Any, path: str) -> Any:
    """The value ``data`` sets at ``path``: a section given as a model (a
    ``RetryPolicy`` object) sets the fields it was given."""
    node = data
    for part in path.split("."):
        if isinstance(node, BaseModel):
            node = getattr(node, part) if part in node.model_fields_set else _ABSENT
        else:
            node = node.get(part, _ABSENT) if isinstance(node, dict) else _ABSENT
    return node


def removed_keys(data: Any) -> list[str]:
    """The removed settings ``data`` sets (see ``REMOVED_KEYS``)."""
    return [path for path in REMOVED_KEYS if _sets(data, path)]


_ABSENT: Any = object()


def nested_model(annotation: Any) -> type[BaseModel] | None:
    """The BaseModel behind ``Model`` / ``Model | None`` (not dict/list values)."""
    if get_origin(annotation) not in (None, Union, types.UnionType):
        return None
    for candidate in get_args(annotation) or (annotation,):
        if isinstance(candidate, type) and issubclass(candidate, BaseModel):
            return candidate
    return None


def unknown_keys(data: Any, model: type[BaseModel], prefix: str = "") -> list[str]:
    """The config keys in ``data`` the model does not define (pydantic would
    drop them), as dotted paths. Removed keys are left out (ignored with a
    warning)."""
    if not isinstance(data, dict):
        return []
    found: list[str] = []
    for key, value in data.items():
        path = f"{prefix}{key}"
        field = model.model_fields.get(key)
        if field is None:
            if path not in REMOVED_KEYS:
                found.extend(_unknown_in_gone_section(path, value))
            continue
        nested = nested_model(field.annotation)
        if nested is not None:
            found.extend(unknown_keys(value, nested, f"{path}."))
    return found


def _sections(
    model: type[BaseModel], prefix: str = ""
) -> Iterator[tuple[str, type[BaseModel]]]:
    """Each section of ``model``'s tree, as its dotted path and its type."""
    for key, field in model.model_fields.items():
        nested = nested_model(field.annotation)
        if nested is not None:
            yield f"{prefix}{key}", nested
            yield from _sections(nested, f"{prefix}{key}.")


@functools.cache
def _section_tree(root: type[BaseModel]) -> tuple[tuple[str, type[BaseModel]], ...]:
    return tuple(_sections(root))


def _sections_taking(
    model: type[BaseModel], key: str, root: type[BaseModel]
) -> tuple[str, ...]:
    """The sections of ``root`` that take ``key`` where a section of type
    ``model`` does not: those of a subclass of it that defines the key
    (``retry.bulk_item`` and ``retry.model``, of type ``ClientRetryPolicy``,
    for a ``RetryPolicy``'s ``client_max_attempts``)."""
    if key in model.model_fields:
        return ()
    return tuple(
        sorted(
            path
            for path, section in _section_tree(root)
            if section is not model
            and issubclass(section, model)
            and key in section.model_fields
        )
    )


def _taken_by_note(sections: tuple[str, ...]) -> str:
    """What a refusal of a key adds when other ``sections`` take it."""
    if not sections:
        return ""
    names = ", ".join(sections[:-1]) + " and " if len(sections) > 1 else ""
    return f" (only {names}{sections[-1]} take it)"


@functools.cache
def subclass_keys(root: type[BaseModel]) -> dict[str, tuple[str, ...]]:
    """The keys a section of ``root`` refuses that a section of a subclass
    of its type takes, as dotted paths, each with the sections that take it
    (:func:`_sections_taking`): what an unknown-key refusal names, whether
    the key comes from a file, a variable or a constructor."""
    found: dict[str, tuple[str, ...]] = {}
    for path, model in _section_tree(root):
        for _, section in _section_tree(root):
            if section is not model and issubclass(section, model):
                for key in section.model_fields.keys() - model.model_fields.keys():
                    found[f"{path}.{key}"] = _sections_taking(model, key, root)
    return found


def unknown_key_note(path: str, root: type[BaseModel]) -> str:
    """What a refusal of the unknown key ``path`` adds: the keys to set in
    place of a renamed one (:data:`RENAMED_KEYS`), or the sections that take
    it, should a section of a subclass of its section's type
    (:func:`subclass_keys`)."""
    if path in RENAMED_KEYS:
        return f" (renamed: set {' and '.join(RENAMED_KEYS[path])})"
    return _taken_by_note(subclass_keys(root).get(path, ()))


def _defined_keys_only(data: Any, model: type[BaseModel]) -> Any:
    """``data`` without the keys the model does not define, copied where it
    changes: once the unknown keys are refused, what the removed settings
    and the sections they emptied (``graph.analysis``) leave out
    of validation."""
    if not isinstance(data, dict):
        return data
    kept: dict[str, Any] = {}
    for key, value in data.items():
        field = model.model_fields.get(key)
        if field is None:
            continue
        nested = nested_model(field.annotation)
        kept[key] = value if nested is None else _defined_keys_only(value, nested)
    return kept


def _unknown_in_gone_section(path: str, value: Any) -> list[str]:
    """The unknown keys at ``path``, a key no model defines: none of a
    section that only holds removed keys (``graph.analysis``,
    whose last settings went) but the keys in it that are neither, else
    ``path`` itself."""
    if not isinstance(value, dict) or not any(
        k.startswith(f"{path}.") for k in REMOVED_KEYS
    ):
        return [path]
    found: list[str] = []
    for key, inner in value.items():
        inner_path = f"{path}.{key}"
        if inner_path not in REMOVED_KEYS:
            found.extend(_unknown_in_gone_section(inner_path, inner))
    return found


def without_keys(data: dict[str, Any], paths: list[str]) -> dict[str, Any]:
    """``data`` without the dotted ``paths`` (``unknown_keys``), copied
    where it changes: what ``allow_unknown_keys`` validates."""
    stripped = dict(data)
    for path in paths:
        *parents, last = path.split(".")
        node = stripped
        for key in parents:
            child = node.get(key)
            if not isinstance(child, dict):
                break
            node[key] = node = dict(child)
        else:
            node.pop(last, None)
    return stripped
