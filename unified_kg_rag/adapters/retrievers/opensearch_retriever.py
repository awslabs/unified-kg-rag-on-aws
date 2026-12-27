# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0
import asyncio
import functools
import json
import logging
import time
import unicodedata
from collections import OrderedDict
from collections.abc import Collection, Coroutine, Iterable
from typing import Any, ClassVar

from structlog.contextvars import get_contextvars

from unified_kg_rag.adapters.aws.opensearch import is_index_not_found
from unified_kg_rag.adapters.retrieval.base import (
    BaseGraphRAGRetriever,
    current_query_scope,
    entity_content,
    record_absorbed_failure,
    untranslated_query,
)
from unified_kg_rag.adapters.storage.embedding_settings import (
    configured_embedding_model,
    resolve_embedding_dimension,
    stored_build_record,
    stored_embedding_settings,
)
from unified_kg_rag.adapters.storage.filter_schema import (
    LATE_MAPPED_FIELDS,
    TEXT_UNIT_KIND_FIELD,
    IndexLimits,
)
from unified_kg_rag.adapters.storage.search_engine import (
    OPENSEARCH_ENGINE_NAME,
    ROOT_DEPTH_REPORT_SEARCH,
    SearchEngineClient,
    engine_name,
    ingested_suffixes,
)
from unified_kg_rag.adapters.store_errors import is_fatal_retrieval_error
from unified_kg_rag.domain.ingestion.cache_keys import index_language
from unified_kg_rag.domain.ingestion.claim_resolver import claim_date_key
from unified_kg_rag.domain.ingestion.seed_graph import (
    SEED_SOURCE_KIND,
    SOURCE_KINDS_FIELD,
)
from unified_kg_rag.domain.models import (
    Config,
    IndexArtifact,
    ModelPurpose,
    RetrievalResult,
    SearchQuery,
    SearchType,
    SectionType,
)
from unified_kg_rag.domain.retrieval.filters import (
    EXACT_SUBFIELD,
    ITEM_FILTER_FIELDS,
    AnyOf,
    Clause,
    FieldKind,
    FilterFields,
    KindsRule,
    Range,
    check_filter_values,
    kinds_rule,
    parse_any_of,
    parse_filters,
    translated_text_field,
    union_filter_fields,
)
from unified_kg_rag.domain.retrieval.hybrid_normalization import combine_min_max
from unified_kg_rag.domain.retrieval.index_prefixes import (
    configured_index_prefixes,
    index_artifact_of,
)
from unified_kg_rag.domain.retrieval.source_fields import id_list
from unified_kg_rag.domain.retrieval.store_names import (
    namespace_suffix,
)
from unified_kg_rag.ports.model_factory import EmbeddingFactoryPort
from unified_kg_rag.shared import (
    ConfigurationError,
    EmbeddingModelError,
    IndexNotFoundError,
    InvalidFilterError,
    get_logger,
)
from unified_kg_rag.shared.exceptions import (
    StoreAccessDeniedError,
    StoreRequestRejectedError,
    StoreTimeoutError,
)
from unified_kg_rag.shared.logging import log_error, warn_once
from unified_kg_rag.shared.utils import (
    EMBEDDING_FIELD_SUFFIX,
    interleave,
    search_text,
    strip_embedding_fields,
    text_digest,
)
from unified_kg_rag.shared.utils.concurrency import (
    discard,
    gather_bounded,
    gather_or_cancel,
    single_flight,
)
from unified_kg_rag.shared.utils.event_loop import to_cpu_thread
from unified_kg_rag.shared.utils.scripts import (
    has_dense_script,
    is_dense_script_char,
    is_unspaced_char,
)

logger = get_logger(__name__)

# OpenSearch's kNN rejection of a query vector of another dimension than the
# index's (the reason of a 400).
_INVALID_DIMENSION_MARKER = "query vector has invalid dimension"
# How much of a query the lexical (multi_match) side searches for. Lucene
# allows 1,024 clauses per query (indices.query.bool.max_clause_count), and a
# multi_match makes one per analyzed term per field, so a long question failed
# the search (400 "maxClauseCount", or 500 too_many_nested_clauses). A term is
# counted per word (its combining marks with it), and per character of
# Hangul, Han or Kana text, which
# analyzes to about a term per character. The terms get 1,000 clauses spread
# over the fields, at most 200 terms (five fields or fewer; text units search
# one more field per translated language): the question up to 150 of them and
# the optional keywords what is left. Fuzziness rewrites each term into up to
# max_expansions terms, so it is kept to short queries (entity names, keyword
# lists) and a longer question is matched exactly. The vector side still
# embeds the whole query.
_MAX_LEXICAL_QUERY_TERMS = 150
_LEXICAL_TERM_BUDGET = 200
_LEXICAL_CLAUSE_BUDGET = 1000
_MAX_FUZZY_QUERY_TERMS = 10
_FUZZY_MAX_EXPANSIONS = 10
# The order of a search scored by relevance: by score, equal scores by id
# (every searched index maps ``id`` as a keyword), as the embedded engine
# ranks; OpenSearch would rank a tie in its index order. Sent without
# track_scores (``_search_body``), so OpenSearch keeps its early termination.
_RELEVANCE_ORDER: list[dict[str, Any]] = [
    {"_score": {"order": "desc"}},
    {"id": {"order": "asc"}},
]
# The two requests of a hybrid search, in the order _build_search_bodies
# makes them and _fuse weighs them: one that failed while the other answered
# is named by its half in the degraded step and a failed query's message.
_HYBRID_HALVES = ("lexical", "kNN")
# The section a hit of each vector-store artifact's index reads as.
_ARTIFACT_SECTIONS: dict[IndexArtifact | None, SectionType] = {
    IndexArtifact.TEXT_UNITS: SectionType.TEXT,
    IndexArtifact.ENTITIES: SectionType.ENTITY,
    IndexArtifact.RELATIONSHIP_VECTORS: SectionType.RELATIONSHIP,
    IndexArtifact.CLAIMS: SectionType.CLAIM,
    IndexArtifact.COMMUNITY_REPORTS: SectionType.COMMUNITY,
    IndexArtifact.SUMMARY_TREE: SectionType.SUMMARY,
}


def _invalid_dimension_reason(reason: str | None) -> str | None:
    """OpenSearch's invalid-dimension rejection in a 400's ``reason``, if any."""
    start = (reason or "").lower().find(_INVALID_DIMENSION_MARKER)
    if start < 0:
        return None
    return (reason or "")[start:].rstrip(" .,")


def _beyond_index_limits(error: Exception) -> bool:
    """Whether OpenSearch rejected a search for asking more hits than the
    index's ``max_result_window`` or more terms than its ``max_terms_count``."""
    return any(
        marker in str(error)
        for marker in ("Result window is too large", "index.max_terms_count")
    )


def _lexical_query_text(text: str, max_terms: int) -> tuple[str, int]:
    """``text`` cut to ``max_terms`` terms (see the budget), and its term count.

    A combining mark (a vowel sign, a virama) continues the word it follows,
    as the analyzers' tokenizers keep it: "हिन्दी" is one term, not three,
    and a cut falls between words. In the spaceless scripts (Thai, Lao,
    Myanmar, Khmer), whose words no space ends, a mark still ends a term:
    their analyzers split a run into many words, which the count bounds.
    The text is searched as ``search_text`` reads it (no zero-width space
    inside a word, full-width ASCII as ASCII)."""
    text = search_text(text)
    terms = 0
    in_word = False
    for i, ch in enumerate(text):
        if is_dense_script_char(ch):
            terms += 1
            in_word = False
        elif not ch.isalnum():
            if in_word and _continues_word(ch):
                continue
            in_word = False
        elif not in_word:
            terms += 1
            in_word = True
        if terms > max_terms:
            return text[:i].rstrip(), max_terms
    return text, terms


def _continues_word(ch: str) -> bool:
    """Whether ``ch`` is a combining mark of a spaced script's word."""
    return unicodedata.category(ch)[0] == "M" and not is_unspaced_char(ch)


def _scope(
    filters: list[dict[str, Any]], must_not: list[dict[str, Any]]
) -> dict[str, Any]:
    """The bool clauses that scope a search: its filters and exclusions."""
    scope: dict[str, Any] = {"filter": filters} if filters else {}
    if must_not:
        scope["must_not"] = must_not
    return scope


def opensearch_filter_clauses(clauses: Iterable[Clause]) -> list[dict[str, Any]]:
    """The OpenSearch query DSL of filter ``clauses`` (``parse_filters``),
    one ``bool`` filter clause each, on OpenSearch and the embedded engine.

    A name is matched by its exact ``name.keyword`` sub-field; a
    ``source_kinds`` rule is the kinds held or, naming ``document``, no
    ``source_kinds`` at all; an any-of group a ``should`` of its groups' own
    ``bool`` filters (one must hold). An empty value list is an empty
    ``terms`` clause (the retriever sends no search under one).

    Raises:
        InvalidFilterError: A clause names analyzed text or an unindexed
            path (the parser refuses them first).
    """
    compiled: list[dict[str, Any]] = []
    for clause in clauses:
        if isinstance(clause, AnyOf):
            compiled.append(
                {
                    "bool": {
                        "should": [
                            {"bool": {"filter": opensearch_filter_clauses(group)}}
                            for group in clause.groups
                        ]
                    }
                }
            )
            continue
        if clause.kind in (FieldKind.TEXT, FieldKind.UNINDEXED):
            raise InvalidFilterError(
                f"Filter '{clause.field}' cannot be applied on the search index."
            )
        if isinstance(clause, KindsRule):
            compiled.append(_source_kinds_clause(clause))
            continue
        field = clause.field
        if clause.kind is FieldKind.NAME and not field.endswith(EXACT_SUBFIELD):
            # A term on the analyzed name matched one lowercase token of it.
            field = f"{field}{EXACT_SUBFIELD}"
        if isinstance(clause, Range):
            compiled.append({"range": {field: dict(clause.bounds)}})
        elif not clause.listed:
            compiled.append({"term": {field: clause.values[0]}})
        else:
            compiled.append({"terms": {field: list(clause.values)}})
    return compiled


def _source_kinds_clause(rule: KindsRule) -> dict[str, Any]:
    """The clause of a ``source_kinds`` rule: a document holds one of the
    kinds, or, when they name ``document``, holds no ``source_kinds`` (an
    item no seed graph states)."""
    kinds = list(rule.kinds)
    held: dict[str, Any] = (
        {"term": {rule.field: kinds[0]}}
        if len(kinds) == 1
        else {"terms": {rule.field: kinds}}
    )
    if not rule.unstated_passes:
        return held
    unstated = {"bool": {"must_not": [{"exists": {"field": rule.field}}]}}
    return {"bool": {"should": [held, unstated]}}


class OpenSearchRetriever(BaseGraphRAGRetriever):
    # Query embeddings are reused across the sub-queries of one search (local
    # search sends the same entity-focus text to several indices) and across
    # repeated queries. Bounded LRU: entries are only reused for identical
    # text; 256 x a 1024-dim vector is ~2 MB.
    QUERY_EMBEDDING_CACHE_SIZE: ClassVar[int] = 256
    # Window cuts remembered for the once-per-query warning (_log_window_cut).
    _WINDOW_CUTS_REMEMBERED: ClassVar[int] = 1024

    def __init__(
        self,
        config: Config,
        opensearch_client: SearchEngineClient,
        *,
        embedding_factory: EmbeddingFactoryPort,
        **kwargs: Any,
    ):
        super().__init__(config, **kwargs)
        self._opensearch_client = opensearch_client
        self._opensearch_config = config.indexing.opensearch
        # Private attributes: this is a pydantic model, which rejects
        # undeclared public attributes.
        self._max_size = self._opensearch_config.max_query_size
        # The configured limits; each index's own may be lower (_limits).
        self._configured_limits = IndexLimits.of(self._opensearch_config.index_settings)
        # The read of the limits in force on each alias: in flight, or done
        # and kept (see _limits).
        self._index_limits: dict[str, asyncio.Future[Any]] = {}
        # Whether a denied settings read was logged.
        self._settings_denied_logged = False
        # The (query id, index, top_k, window) cuts warned of
        # (_log_window_cut): a set, as concurrent queries interleave their
        # searches, cleared once it holds _WINDOW_CUTS_REMEMBERED.
        self._window_cut_warned: set[tuple[Any, str, int, int]] = set()
        self._embedding_factory = embedding_factory
        # Queries embed with the model and dimension the indexer embeds with
        # (OpenSearchIndexer), so their vectors are comparable.
        self._embedding_model_id = configured_embedding_model(config)
        self._embedding_dimension = resolve_embedding_dimension(
            embedding_factory, config
        )
        self._embedding_model = self._embedding_factory.get_model(
            config.embedding_model_id,
            dimensions=self._embedding_dimension,
            model_purpose=ModelPurpose.QUERY,
        )
        # Aliases whose indices were checked to hold this model's embeddings.
        self._embedding_checked_aliases: set[str] = set()
        # Text-unit aliases every index of which maps the source_kind of seed
        # units, as their mappings read (_excludes_seed_units).
        self._unit_kind_mapped: set[str] = set()
        # Whether skipping the check for want of permission was logged.
        self._embedding_check_denied_logged = False
        self._query_embedding_cache: OrderedDict[str, list[float]] = OrderedDict()
        # One embedding call per text in flight: concurrent sub-queries of one
        # search share it instead of each missing the cache.
        self._pending_embeddings: dict[str, asyncio.Future[Any]] = {}
        self._field_mappings = self._initialize_field_mappings()
        self._index_filter_fields = self._initialize_index_filter_fields()

    def close(self) -> None:
        """Release the underlying OpenSearch client's connections (best-effort)."""
        self._opensearch_client.close()

    async def aclose(self) -> None:
        """Async teardown: await the underlying OpenSearch client's close."""
        await self._opensearch_client.aclose()

    def _initialize_field_mappings(self) -> dict[str, dict[str, list[str]]]:
        languages = self._config.processing.translation.translated_languages
        return {
            self._opensearch_config.text_units_index_prefix: {
                "lexical": ["text", *map(translated_text_field, languages)],
                "vector": ["text_embedding"],
            },
            self._opensearch_config.entities_index_prefix: {
                "lexical": ["name", "description"],
                "vector": ["name_embedding", "description_embedding"],
            },
            self._opensearch_config.relationships_index_prefix: {
                "lexical": ["description", "source_name", "target_name"],
                "vector": ["description_embedding"],
            },
            self._opensearch_config.claims_index_prefix: {
                "lexical": [
                    "description",
                    "subject_name",
                    "object_name",
                    "source_text",
                ],
                "vector": ["description_embedding"],
            },
            self._opensearch_config.community_reports_index_prefix: {
                "lexical": ["name", "summary", "full_content"],
                "vector": [
                    "name_embedding",
                    "summary_embedding",
                    "full_content_embedding",
                ],
            },
            # The summary tree (tree strategy): reached only through an
            # explicit index_prefixes, never by the default sweep.
            self._opensearch_config.summary_nodes_index_prefix: {
                "lexical": ["text"],
                "vector": ["text_embedding"],
            },
        }

    def _initialize_index_filter_fields(self) -> dict[str, FilterFields]:
        """Index prefix -> its declared filterable fields
        (``ITEM_FILTER_FIELDS``)."""
        o = self._opensearch_config
        return {
            o.text_units_index_prefix: ITEM_FILTER_FIELDS["text_units"],
            o.entities_index_prefix: ITEM_FILTER_FIELDS["entities"],
            o.relationships_index_prefix: ITEM_FILTER_FIELDS["relationships"],
            o.claims_index_prefix: ITEM_FILTER_FIELDS["claims"],
            o.community_reports_index_prefix: ITEM_FILTER_FIELDS["community_reports"],
            o.summary_nodes_index_prefix: ITEM_FILTER_FIELDS["summary_nodes"],
        }

    def filter_fields(self) -> FilterFields:
        # The summary tree's index is searched by the tree strategy alone,
        # which names it (filter_fields_for).
        summary = self._opensearch_config.summary_nodes_index_prefix
        return union_filter_fields(
            fields
            for prefix, fields in self._index_filter_fields.items()
            if prefix != summary
        )

    def filter_fields_for(self, prefixes: Collection[str]) -> FilterFields:
        return union_filter_fields(
            fields
            for prefix, fields in self._index_filter_fields.items()
            if prefix in prefixes
        )

    def _filters_for_index(
        self, prefix: str, filters: dict[str, Any] | None, *, seedless: bool = False
    ) -> dict[str, Any] | None:
        """``filters`` restricted to the keys the ``prefix`` index declares.

        A ``term``/``terms``/``range`` clause on a field an index does not map
        matches no document, so one caller filter shared across sub-queries
        (e.g. ``type`` on entities, ``attr_category`` on text units) would empty
        every other index. See ``ITEM_FILTER_FIELDS`` for the declared fields.
        On a ``seedless`` index (``_seedless_prefixes``) a ``source_kinds``
        filter naming ``document`` matches every document and is dropped.
        """
        declared = self._index_filter_fields.get(prefix)
        if not filters or declared is None:
            return filters
        kept = {
            k: v
            for k, v in filters.items()
            if declared.declares(k) and not (seedless and k == SOURCE_KINDS_FIELD)
        }
        if len(kept) != len(filters):
            logger.debug(
                "Dropped filter keys absent from index '%s': %s",
                prefix,
                ", ".join(sorted(set(filters) - set(kept))),
            )
        return kept or None

    @property
    def _engine(self) -> str:
        """The engine as messages name it (OpenSearch, or the embedded one)."""
        return engine_name(getattr(self, "_opensearch_client", None))

    async def aretrieve(self, query: SearchQuery) -> list[RetrievalResult]:
        start_time = time.time()
        query_preview = text_digest(query.query)
        logger.info(
            "%s retrieval started - query: %s ('%s')",
            self._engine,
            query_preview,
            query.search_type.value,
        )

        search_type = query.search_type or SearchType.HYBRID
        index_prefixes = self._normalize_index_prefixes(query.index_prefixes)

        try:
            query_vector = await self._get_query_vector(
                query.query, search_type, ["any"]
            )
            if query_vector is not None:
                await self._check_embedding_settings(index_prefixes, query.suffix)

            found: list[list[RetrievalResult]] = []
            for attempt in range(2):
                limits = await self._limits_by_prefix(index_prefixes, query.suffix)
                terms_limit = min(
                    (lim.max_terms_count for lim in limits.values()),
                    default=self._configured_limits.max_terms_count,
                )
                if batches := self._batches(query, limits, terms_limit):
                    parts = await gather_bounded(
                        self._config.search.max_concurrency,
                        (self.aretrieve(b) for b in batches),
                    )
                    return [hit for part in parts for hit in part]
                asked = self._within_terms(query, terms_limit)
                self._check_filter_values(asked.filters, terms_limit)
                self._check_filter_values(asked.exclude, terms_limit)
                for group in asked.any_of or ():
                    self._check_filter_values(group, terms_limit)
                parse_any_of(asked.any_of)
                if any(value == [] for value in (asked.filters or {}).values()):
                    # A strategy scope that allows nothing matches nothing.
                    # Not sent: OpenSearch refuses an empty terms clause
                    # beside a kNN query ("query must be rewritten first").
                    return []
                seedless = await self._seedless_prefixes(
                    asked, search_type, index_prefixes, query_vector
                )
                no_seed_units = await self._excludes_seed_units(
                    asked, search_type, index_prefixes, query_vector
                )
                search_tasks = self._create_search_tasks(
                    asked,
                    search_type,
                    index_prefixes,
                    query_vector,
                    limits,
                    seedless,
                    no_seed_units=no_seed_units,
                )

                if not search_tasks:
                    logger.warning(
                        "No searchable indices available for query: %s",
                        query_preview,
                    )
                    return []
                try:
                    found = await gather_or_cancel(search_tasks)
                except ConfigurationError as e:
                    if attempt or not _beyond_index_limits(e):
                        raise
                    # An index replaced since its limits were read (a reset
                    # or reindex under other index_settings): read again, once.
                    # A read still in flight is left to finish: it is newer.
                    for prefix in limits:
                        name = self._get_name(prefix, query.suffix)
                        read = self._index_limits.get(name)
                        if read is not None and read.done():
                            del self._index_limits[name]
                    log_error(
                        logger,
                        logging.INFO,
                        "Index limits changed; searching again: %s",
                        error=e,
                    )
                    continue
                break

            final_results = self._interleave(found)[
                : query.top_k * query.retrieval_multiplier
            ]

            processing_time = time.time() - start_time

            logger.info(
                "%s retrieval completed - retrieved: %s results (%.2fs)",
                self._engine,
                len(final_results),
                processing_time,
            )
            return final_results

        except Exception as e:
            # Log loudly with the traceback. Re-raise fatal errors (an
            # unusable store, a refused configuration, a query embedding model
            # call that cannot succeed) so they surface instead of
            # masquerading as "0 results"; degrade only on transient ones.
            if is_fatal_retrieval_error(e):
                log_error(
                    logger,
                    logging.ERROR,
                    "%s retrieval failed (fatal): %s",
                    self._engine,
                    error=e,
                )
                raise
            log_error(
                logger,
                logging.ERROR,
                "%s retrieval failed (transient, degrading to empty results): %s",
                self._engine,
                error=e,
            )
            record_absorbed_failure(f"{self._engine} retrieval", e)
            return []

    @staticmethod
    def _batches(
        query: SearchQuery, limits: dict[str, IndexLimits], terms_limit: int
    ) -> list[SearchQuery] | None:
        """A text-less search split by a list filter longer than one search
        takes, or ``None`` when it fits.

        The strategies size every list by ``aindex_limits`` themselves
        (``BaseSearchStrategy._fetch_by_ids``, ``_ask_incident``, global
        search's browse, the source resolver), so theirs fit unless the
        store rejected the limits they were sized by: asked again after an
        index was rebuilt smaller, a search is split by the ``limits`` just
        read, a fetch by id by ``IndexLimits.id_batch_size``, any other
        list by ``max_terms_count``, each batch with the search's ``top_k``.
        A direct caller's oversized list is split the same way.
        """
        if query.query:
            return None
        id_step = min(
            (lim.id_batch_size for lim in limits.values()), default=terms_limit
        )
        filters = query.filters or {}
        for key, values in filters.items():
            step = id_step if key == "id" else terms_limit
            if not isinstance(values, list) or len(values) <= step:
                continue
            logger.debug(
                "Searching %s %s values in batches of %s", len(values), key, step
            )
            # Each batch keeps the search's top_k: a fetch by id asks for
            # all its ids (top_k=len(ids)), more than any batch names.
            return [
                query.model_copy(
                    update={"filters": {**filters, key: values[i : i + step]}}
                )
                for i in range(0, len(values), step)
            ]
        return None

    @staticmethod
    def _within_terms(query: SearchQuery, terms_limit: int) -> SearchQuery:
        """``query`` with each exclusion list cut to the ``terms_limit``
        values listed last. An exclusion only keeps hits out of the page (the
        walk leaves out the vertices it reached, in reach order: the last
        are the frontier's neighbourhood, whose edges would fill it)."""
        exclude = query.exclude or {}
        if not any(
            isinstance(v, list) and len(v) > terms_limit for v in exclude.values()
        ):
            return query
        cut = {
            k: v[-terms_limit:] if isinstance(v, list) else v
            for k, v in exclude.items()
        }
        return query.model_copy(update={"exclude": cut})

    def _create_search_tasks(
        self,
        query: SearchQuery,
        search_type: SearchType,
        index_prefixes: list[str],
        query_vector: list[float] | None,
        limits: dict[str, IndexLimits],
        seedless: Collection[str] = (),
        *,
        no_seed_units: bool = False,
    ) -> list[Coroutine[Any, Any, list[RetrievalResult]]]:
        """One search per index, each with the filters that index declares,
        sized by the index's ``limits`` (``seedless``: see
        :meth:`_filters_for_index`); with ``no_seed_units`` the text-units
        search leaves the seed graphs' units out (``_excludes_seed_units``)."""
        text_units = self._opensearch_config.text_units_index_prefix
        search_tasks = []
        for prefix in index_prefixes:
            mapping = self._field_mappings.get(prefix)
            if not mapping:
                continue

            lexical_fields = mapping.get("lexical", [])
            vector_fields = mapping.get("vector", [])

            if not self._is_search_type_supported(
                search_type, lexical_fields, vector_fields
            ):
                continue

            index_query = query
            for group in query.any_of or ():
                undeclared = sorted(
                    key
                    for key in group
                    if (declared := self._index_filter_fields.get(prefix)) is not None
                    and not declared.declares(key)
                )
                if undeclared:
                    # Dropped, the group would match every document.
                    raise InvalidFilterError(
                        f"Filter group key(s) {', '.join(undeclared)} of any_of "
                        f"are not declared on index '{prefix}'."
                    )
            if query.filters:
                index_query = query.model_copy(
                    update={
                        "filters": self._filters_for_index(
                            prefix, query.filters, seedless=prefix in seedless
                        )
                    }
                )
            if no_seed_units and prefix == text_units:
                # Beside the caller's exclusions, in the kNN filter as well:
                # efficient filtering, so seed units take none of the k.
                index_query = index_query.model_copy(
                    update={
                        "exclude": {
                            **(index_query.exclude or {}),
                            TEXT_UNIT_KIND_FIELD: SEED_SOURCE_KIND,
                        }
                    }
                )

            window = limits[prefix].max_result_window
            target_alias = self._get_name(prefix, query.suffix)
            sort = self._importance_sort(prefix, index_query, search_type)
            # Paged past one search: every hit up to top_k (search_after
            # needs the sort, which ends on the unique id).
            wanted = (
                query.top_k * query.retrieval_multiplier
                if query.page_through and sort is not None
                else None
            )
            size = (
                min(wanted, window)
                if wanted is not None
                else self._hit_count(index_query, window, target_alias)
            )
            bodies = self._build_search_bodies(
                index_query,
                search_type,
                lexical_fields,
                vector_fields,
                query_vector,
                size=size,
                sort=sort,
                window=window,
            )
            if query.source_fields is not None:
                # A check that needs the ids only ships no document back.
                for body in bodies:
                    body["_source"] = (
                        {"includes": query.source_fields}
                        if query.source_fields
                        else False
                    )
            probe = (
                self._attribute_probe(prefix, index_query.filters)
                if query_vector is not None and search_type != SearchType.LEXICAL
                else None
            )
            search_tasks.append(
                self._search_index(
                    target_alias, bodies, size, query.suffix, probe, wanted=wanted
                )
            )

        return search_tasks

    async def _excludes_seed_units(
        self,
        query: SearchQuery,
        search_type: SearchType,
        index_prefixes: list[str],
        query_vector: list[float] | None,
    ) -> bool:
        """Whether the text-units search of ``query`` leaves the seed graphs'
        units out (a ``must_not`` on their ``source_kind``).

        A seed unit is stored for its lineage, never retrieved as a text
        chunk, so every text search excludes them, a fetch by id included;
        an ids-only check (``source_fields=[]``, a filter check of the
        units an item cites) returns no text and is left as is. A document's
        unit lacks the field, so it is never excluded. OpenSearch 2.13
        refuses a kNN filter on a field the index does not map (a 400,
        "Rewrite first"), and an index built before the field lacks it until
        an ingestion run maps it: unless the alias's mappings showed the
        field (``_unit_kind_mapped``; they were not read, could not be, or
        lack it), a kNN search excludes them only when a size-1 probe finds
        a unit holding the field, kept for the query (``_probe``). An index
        none of whose units holds it has none to exclude; a failed probe
        excludes them (the search reports its own failure).
        """
        prefix = self._opensearch_config.text_units_index_prefix
        if prefix not in index_prefixes or query.source_fields == []:
            return False
        alias = self._get_name(prefix, query.suffix)
        if (
            query_vector is None
            or search_type == SearchType.LEXICAL
            or alias in self._unit_kind_mapped
        ):
            return True
        probe = {
            "size": 1,
            "query": {"exists": {"field": TEXT_UNIT_KIND_FIELD}},
            "_source": False,
        }
        found = await self._probe(alias, probe)
        return isinstance(found, Exception) or bool(found)

    async def _seedless_prefixes(
        self,
        query: SearchQuery,
        search_type: SearchType,
        index_prefixes: list[str],
        query_vector: list[float] | None,
    ) -> set[str]:
        """The indexes of ``index_prefixes`` none of whose documents holds
        ``source_kinds``, when a vector or hybrid search filters on it with
        ``document``.

        Such a filter matches every document without the field (document
        evidence only), so on an index without seed-graph items it filters
        nothing. An index built before the field was mapped is one, and
        OpenSearch 2.13 refuses a kNN filter on a field the index does not
        map (a 400, "Rewrite first"), as it does for ``attr_*`` keys
        (``_attribute_probe``): the filter is dropped there instead. One
        size-1 search per index, kept for the query (``_probe``); an index
        whose probe fails keeps the filter (its search degrades alike).
        """
        rule = kinds_rule(query.filters)
        if (
            rule is None
            or query_vector is None
            or search_type == SearchType.LEXICAL
            or not rule.unstated_passes
        ):
            return set()
        prefixes = [
            prefix
            for prefix in index_prefixes
            if (declared := self._index_filter_fields.get(prefix)) is not None
            and declared.declares(SOURCE_KINDS_FIELD)
        ]
        probe = {
            "size": 1,
            "query": {"exists": {"field": SOURCE_KINDS_FIELD}},
            "_source": False,
        }
        found = await gather_or_cancel(
            self._probe(self._get_name(prefix, query.suffix), probe)
            for prefix in prefixes
        )
        return {
            prefix
            for prefix, hits in zip(prefixes, found, strict=True)
            if not isinstance(hits, Exception) and not hits
        }

    def _attribute_probe(
        self, prefix: str, filters: dict[str, Any] | None
    ) -> dict[str, Any] | None:
        """A search for one document matching the filters' attribute keys.

        ``attr_<key>`` and ``attributes.<path>`` are mapped only once a
        document carries them, and OpenSearch 2.13 rejects a kNN filter on a
        field the index does not map (a 400, "Rewrite first"), so an
        attribute filter failed every vector and hybrid search of an index
        whose documents lack the attribute, community reports above all. When
        no document matches the attribute clauses the kNN search could find
        nothing anyway, so the index is skipped instead (fail-closed, as
        ``filter_schema`` documents). The schema annotations and the
        seed-graph fields are probed too: an index built before they were
        mapped lacks them until an ingestion run maps them, and a filter on
        one then matches nothing as well (a ``source_kinds`` filter naming
        ``document`` is dropped there first: ``_seedless_prefixes``). None
        when the filters have no such key.
        """
        declared = self._index_filter_fields.get(prefix) if filters else None
        if declared is None:
            return None
        attributes = {
            key: value
            for key, value in (filters or {}).items()
            if key not in declared.fields or key in LATE_MAPPED_FIELDS
        }
        if not attributes:
            return None
        return {
            "size": 1,
            "query": {"bool": {"filter": self._build_filter_clauses(attributes)}},
            "_source": False,
        }

    @staticmethod
    def _interleave(
        per_index: list[list[RetrievalResult]],
    ) -> list[RetrievalResult]:
        """The hits of several indices, each index's next best in turn.

        Scores of different indices are not comparable: a hybrid search
        normalizes each index's best hit to about 1.0, a vector search sums
        the scores of the index's two or three embedding fields, and BM25
        depends on each index's term statistics. Cut by raw score, one index
        crowded the others out before fusion and reranking saw them. Taking
        the indices' hits rank by rank keeps what an equal-weight rank fusion
        of the indices would.
        """
        return interleave(per_index)

    def _importance_sort(
        self, prefix: str, query: SearchQuery, search_type: SearchType
    ) -> list[dict[str, Any]] | None:
        """The order of a search without query text, on an index with ``rank``.

        Such a search (a filter browse, e.g. the edges incident to some
        entities) has no relevance to rank by, so OpenSearch returns its hits
        in index order and a capped page kept arbitrary ones. Rank them by the
        artifact's importance instead: ``rank`` (degree), then ``weight``,
        then ``id`` for a stable order. A fetch by id is left alone: it asks
        for every id it names, so no cut drops one.
        """
        if (
            search_type != SearchType.LEXICAL
            or (query.query and query.query != "*")
            or "id" in (query.filters or {})
        ):
            return None
        declared = self._index_filter_fields.get(prefix)
        if declared is None or "rank" not in declared.fields:
            return None
        return [
            {name: {"order": order}}
            for name, order in (("rank", "desc"), ("weight", "desc"), ("id", "asc"))
            if name in declared.fields
        ]

    def _normalize_index_prefixes(self, prefixes: str | list[str] | None) -> list[str]:
        return id_list(prefixes) or self._default_index_prefixes()

    def _default_index_prefixes(self) -> list[str]:
        return [
            prefix
            for prefix in configured_index_prefixes(self._config)
            if prefix in self._field_mappings
        ]

    async def _get_query_vector(
        self, query_text: str, search_type: SearchType, vector_fields: list[str]
    ) -> list[float] | None:
        if (
            query_text
            and search_type in [SearchType.VECTOR, SearchType.HYBRID]
            and vector_fields
        ):
            # Embedded as the lexical side searches it (search_text), so a
            # query pasted with zero-width spaces or typed in full width
            # finds what the plain one does.
            return await self._embed_query_cached(search_text(query_text))
        return None

    async def _embed_query_cached(self, query_text: str) -> list[float]:
        cache = self._query_embedding_cache
        cached = cache.get(query_text)
        if cached is not None:
            cache.move_to_end(query_text)
            return cached
        # Shared by concurrent queries (one waiter's cancellation must not
        # cancel the others' call); a failure reaches each as its own copy.
        return await single_flight(
            self._pending_embeddings,
            query_text,
            functools.partial(self._store_embedding, query_text),
            share_failure=True,
        )

    async def _store_embedding(self, query_text: str) -> list[float]:
        try:
            vector: list[float] = await self._embedding_model.aembed_query(query_text)
        except ConfigurationError:
            # Names the setting to change (no valid credentials, a model id
            # the provider refuses): kept, so the query fails as one.
            raise
        except Exception as e:
            # Raised after the client's own retries. Every vector section of
            # the query shares this one embedding: degrading it to "no
            # results" read as "could not find relevant information".
            raise EmbeddingModelError(
                f"Query embedding failed: {type(e).__name__}: {e}"
            ) from e
        cache = self._query_embedding_cache
        cache[query_text] = vector
        if len(cache) > self.QUERY_EMBEDDING_CACHE_SIZE:
            cache.popitem(last=False)
        return vector

    async def _check_embedding_settings(
        self, index_prefixes: list[str], suffix: str | None
    ) -> None:
        """Raise when an index to search holds another model's embeddings.

        A kNN search of a query vector of another dimension fails on every
        index, and one of another model of the same dimension ranks by
        unrelated vectors; either way the answer would come back empty or
        wrong while the query reports success. Each alias is checked once per
        retriever, against the model and dimension its indices record in
        ``_meta`` (indexes built before they did are checked by their
        ``knn_vector`` dimension alone). A missing or unreadable index is left
        to the search itself.

        Raises:
            ConfigurationError: An index was built with another embedding
                model or dimension than the query embeds with.
        """
        aliases = [
            alias
            for prefix in index_prefixes
            if prefix in self._field_mappings
            and (alias := self._get_name(prefix, suffix))
            not in self._embedding_checked_aliases
        ]
        if not aliases:
            return
        text_units = self._get_name(
            self._opensearch_config.text_units_index_prefix, suffix
        )
        for alias, mappings in zip(
            aliases,
            await gather_or_cancel(self._index_mappings(alias) for alias in aliases),
            strict=True,
        ):
            if mappings is None:
                continue
            for index_name, index_mappings in mappings.items():
                self._raise_on_embedding_mismatch(index_name, index_mappings)
            if alias == text_units and all(
                TEXT_UNIT_KIND_FIELD in (index_mappings.get("properties") or {})
                for index_mappings in mappings.values()
            ):
                self._unit_kind_mapped.add(alias)
            self._embedding_checked_aliases.add(alias)

    async def aread_build_record(self, suffix: str | None) -> dict[str, Any] | None:
        """The build record of ``suffix``'s text-unit index (see
        ``BuildRecordStore.record_build``), or ``None`` when it records none or
        cannot be read."""
        alias = self._get_name(self._opensearch_config.text_units_index_prefix, suffix)
        mappings = await self._index_mappings(alias)
        for index_mappings in (mappings or {}).values():
            if (record := stored_build_record(index_mappings)) is not None:
                return record
        return None

    async def aholds_root_depth_reports(self, suffix: str | None) -> bool | None:
        """Whether ``suffix``'s community-report index holds a report written
        without ``min_cut_depth`` (see the base): one size-1 search, which
        needs no mapping read. ``False`` without the index; ``None`` when the
        search fails (a fatal error raises)."""
        alias = self._get_name(
            self._opensearch_config.community_reports_index_prefix, suffix
        )
        try:
            response = await self._opensearch_client.asearch(
                index=alias, body=ROOT_DEPTH_REPORT_SEARCH
            )
        except Exception as e:  # noqa: BLE001 - "cannot tell", as ahas_index
            if is_index_not_found(e):
                return False
            if isinstance(e, StoreTimeoutError):
                raise self._unanswered_error(alias, e) from e
            if is_fatal_retrieval_error(e):
                raise
            log_error(
                logger,
                logging.WARNING,
                "Could not tell whether %s holds community reports written "
                "before 0.4.0 (%s): global search steps no cut below depth 0",
                alias,
                error=e,
            )
            return None
        return bool(response.get("hits", {}).get("hits"))

    async def aindex_limits(self, prefix: str, suffix: str | None) -> IndexLimits:
        """The limits in force on ``prefix``'s index (``_limits``)."""
        return await self._limits(self._get_name(prefix, suffix))

    async def _limits_by_prefix(
        self, index_prefixes: list[str], suffix: str | None
    ) -> dict[str, IndexLimits]:
        """The limits in force on the index of each of ``index_prefixes``."""
        prefixes = [p for p in index_prefixes if p in self._field_mappings]
        found = await gather_or_cancel(
            self._limits(self._get_name(p, suffix)) for p in prefixes
        )
        return dict(zip(prefixes, found, strict=True))

    async def _limits(self, alias: str) -> IndexLimits:
        """The limits in force on ``alias``'s indices: the smallest of the
        configured ``index_settings`` and the settings the indices were
        created with, read once per alias. An index keeps its settings when
        the config changes (until a reindex), so a configured window above
        the live one would ask for more hits than a search returns (a 400;
        ``aretrieve`` then reads them again). A concurrent caller waits for
        the read in flight. Settings that cannot be read leave the
        configured limits: kept when the read was denied or found no index,
        read again next time on any other failure."""
        limits: IndexLimits = (
            await single_flight(
                self._index_limits,
                alias,
                functools.partial(self._read_limits, alias),
                share_failure=False,
                keep=lambda read: read[1],
            )
        )[0]
        return limits

    async def _read_limits(self, alias: str) -> tuple[IndexLimits, bool]:
        """``_limits``' read of ``alias``'s settings, and whether to keep it."""
        try:
            live = await self._opensearch_client.aget_index_settings(alias)
        except Exception as e:  # noqa: BLE001 - the search reports real failures
            if isinstance(e, StoreTimeoutError):
                raise self._unanswered_error(alias, e) from e
            if isinstance(e, StoreAccessDeniedError):
                if not self._settings_denied_logged:
                    self._settings_denied_logged = True
                    log_error(
                        logger,
                        logging.WARNING,
                        "Not allowed to read the settings of %s (%s), so "
                        "searches are sized by the configured index_settings, "
                        "not the live index's max_result_window / "
                        "max_terms_count. Grant indices:monitor/settings/get "
                        "to size them by the live index.",
                        alias,
                        error=e,
                    )
                return self._configured_limits, True
            logger.debug("Could not read the settings of %s: %s", alias, e)
            return self._configured_limits, is_index_not_found(e)
        return (
            IndexLimits.of(self._opensearch_config.index_settings, *live.values()),
            True,
        )

    async def _index_mappings(self, alias: str) -> dict[str, dict[str, Any]] | None:
        try:
            mappings: dict[str, dict[str, Any]] = (
                await self._opensearch_client.aget_mappings(alias)
            )
        except Exception as e:  # noqa: BLE001 - the search reports real failures
            if isinstance(e, StoreAccessDeniedError):
                # A search-only principal may not read mappings; the search
                # itself still runs, and reports its own errors.
                self._embedding_checked_aliases.add(alias)
                if not self._embedding_check_denied_logged:
                    self._embedding_check_denied_logged = True
                    log_error(
                        logger,
                        logging.WARNING,
                        "Not allowed to read the mappings of %s (%s), so queries "
                        "are not checked against the embedding model the indices "
                        "were built with. Grant indices:admin/mappings/get to "
                        "enable the check.",
                        alias,
                        error=e,
                    )
                return None
            if isinstance(e, StoreTimeoutError):
                raise self._unanswered_error(alias, e) from e
            if is_fatal_retrieval_error(e):
                raise
            logger.debug("Could not read the mappings of %s: %s", alias, e)
            return None
        return mappings

    def _unanswered_error(self, target: str, cause: Exception) -> StoreTimeoutError:
        """The error a request the engine never answered (``cause``) fails
        the query with. OpenSearch's says what was waited for (the client's
        own names only the transport); another engine's timeout is its own
        and complete (the embedded engine's lock wait, made once, names the
        database, the lock and the setting), so it is kept and names the
        index."""
        if self._engine != OPENSEARCH_ENGINE_NAME:
            return StoreTimeoutError(f"{cause} (searching {target})")
        timeout = self._config.search.store_timeout_seconds
        attempts = self._config.retry.query_store.max_attempts
        return StoreTimeoutError(
            f"OpenSearch did not answer a request on {target} within "
            f"{timeout} s in {attempts} attempt(s) "
            "(search.store_timeout_seconds, retry.query_store.max_attempts)"
        )

    def _raise_on_embedding_mismatch(
        self, index_name: str, mappings: dict[str, Any]
    ) -> None:
        stored_model, stored_dimensions = stored_embedding_settings(mappings)
        model, dimension = self._embedding_model_id, self._embedding_dimension
        if stored_dimensions <= {dimension} and stored_model in (None, model):
            return
        stored = f"model '{stored_model}'" if stored_model else "an unrecorded model"
        shown_dimensions = ", ".join(str(d) for d in sorted(stored_dimensions))
        raise ConfigurationError(
            f"The {self._engine} index '{index_name}' holds embeddings of {stored} "
            f"(dimension {shown_dimensions or 'unknown'}), but queries embed with "
            f"'{model}' (dimension {dimension}), so its vector search would fail "
            "or rank by unrelated vectors. Query with the embedding model and "
            "dimension the corpus was ingested with "
            "(models.embedding.model_id / dimension), or "
            "re-ingest the corpus with this model (indexing.reset: true)."
        )

    @staticmethod
    def _is_search_type_supported(
        search_type: SearchType,
        lexical_fields: list[str],
        vector_fields: list[str],
    ) -> bool:
        if search_type == SearchType.LEXICAL:
            return bool(lexical_fields)
        if search_type == SearchType.VECTOR:
            return bool(vector_fields)
        return bool(lexical_fields or vector_fields)

    def _hit_count(self, query: SearchQuery, window: int, index: str) -> int:
        """How many hits of one ``index`` a search returns: at most ``window``
        (the index's ``max_result_window``)."""
        size = min(query.top_k * query.retrieval_multiplier, self._max_size)
        # Fetch-by-id callers (local/mix expansion, source resolution) set
        # top_k=len(ids) and pass those ids as an ``id`` filter to retrieve
        # every one. Capping size at max_query_size (default 100) would
        # silently drop ids beyond 100, so size is floored at the id count,
        # bounded by max_result_window (the cluster's hard hits ceiling). Only
        # the id list counts: a long list in another filter narrows the hits
        # rather than naming them, and must not raise size (and kNN k).
        ids = (query.filters or {}).get("id")
        wanted = len(ids) if isinstance(ids, list) else 0
        if wanted > window:
            logger.warning(
                "A filter lists %s ids, more than the %s hits one search of "
                "index '%s' returns (max_result_window); the rest are not fetched",
                wanted,
                window,
                index,
            )
        elif size > window:
            self._log_window_cut(query.top_k, size, window, index)
        return min(max(size, wanted), window)

    def _log_window_cut(self, top_k: int, size: int, window: int, index: str) -> None:
        """Log a search ``size`` cut to ``index``'s ``window``: a WARNING,
        once per query (the log context's ``query_id``), index and width,
        when the cut leaves fewer hits than ``top_k`` asks for; otherwise only
        the over-fetch (``retrieval_multiplier``) is cut, at DEBUG.

        ``top_k`` is this search's width, which a strategy derives from the
        caller's ``top_k`` (it may scale it), so the warning does not call it
        the caller's."""
        if top_k <= window:
            logger.debug(
                "Search over-fetch %s of index '%s' cut to max_result_window %s",
                size,
                index,
                window,
            )
            return
        key = (get_contextvars().get("query_id"), index, top_k, window)
        if (
            key not in self._window_cut_warned
            and len(self._window_cut_warned) >= self._WINDOW_CUTS_REMEMBERED
        ):
            # Bounded: past queries' cuts are not needed.
            self._window_cut_warned.clear()
        # Once per query, index and cut (this retriever's own keys).
        warn_once(
            logger,
            key,
            "Index '%s' returns at most %s hits per search (its "
            "max_result_window), fewer than the %s this search asks for, so "
            "the answer may draw on fewer results than requested; raise the "
            "index's max_result_window or lower top_k",
            index,
            window,
            top_k,
            seen=self._window_cut_warned,
        )

    def _build_search_bodies(
        self,
        query: SearchQuery,
        search_type: SearchType,
        lexical_fields: list[str],
        vector_fields: list[str],
        query_vector: list[float] | None,
        *,
        size: int,
        window: int,
        sort: list[dict[str, Any]] | None = None,
    ) -> list[dict[str, Any]]:
        """The searches of one index: one, or for a hybrid search two.

        A hybrid search is a lexical and a kNN search whose hits
        ``_fuse`` combines, rather than one ``hybrid`` query fused by a search
        pipeline: OpenSearch 2.13's normalization processor min-max normalized
        the lexical sub-query over a document outside its returned hits (the
        last-indexed match), which skewed every fused score of the index.
        Fused here, each search is normalized over exactly the hits it
        returned, on OpenSearch and the embedded engine alike. Both fetch
        ``search.hybrid.normalization_window`` hits at least, so the
        normalization range does not depend on ``size`` (normalized over only
        the ``size`` hits returned, the top 4 of a 4-hit and a 40-hit query
        shared 75% of their hits); ``_fuse`` cuts to ``size``.

        A search that scores by relevance ranks equal scores by id
        (``_RELEVANCE_ORDER``), as the embedded engine does: OpenSearch
        ranked a tie in index order, so a cut through it kept other hits
        after a rebuild (an incremental index against a clean build of the
        same corpus) and other hits than the embedded engine.
        """
        filters = self._build_filter_clauses(query.filters)
        if (any_of := parse_any_of(query.any_of)) is not None:
            filters.extend(opensearch_filter_clauses([any_of]))
        # The exclusions sit beside the filters, in their bool: a bool of
        # must_not alone matches every other document, which the embedded
        # engine builds in full before the filters narrow it.
        must_not = self._build_filter_clauses(query.exclude)
        scope = _scope(filters, must_not)
        lexical = self._build_lexical_query(query, lexical_fields)
        if scope:
            lexical = {"bool": {"must": [lexical], **scope}}
        if query_vector is not None and search_type != SearchType.LEXICAL:
            if search_type != SearchType.VECTOR:
                size = min(
                    max(size, self._config.search.hybrid.normalization_window),
                    window,
                )
            knn = self._search_body(
                self._build_vector_query(
                    query_vector, self._knn_k(size), vector_fields, filters, must_not
                ),
                size,
                _RELEVANCE_ORDER,
            )
            if search_type == SearchType.VECTOR:
                return [knn]
            return [self._search_body(lexical, size, _RELEVANCE_ORDER), knn]
        if search_type != SearchType.LEXICAL and not query.query:
            # A filter browse: no text to score by.
            lexical = {"bool": scope} if scope else {"match_all": {}}
        if sort is None and query.query and query.query != "*":
            sort = _RELEVANCE_ORDER
        return [self._search_body(lexical, size, sort)]

    def _knn_k(self, size: int) -> int:
        """The ``k`` of a kNN search returning ``size`` hits.

        The lucene engine ignores ``index.knn.algo_param.ef_search`` and
        explores ``k`` candidates per field, so a ``k`` of ``size`` (10 to 40
        for a query) cut recall@10 to about 0.8; it gets
        ``vector_search.ef_search`` at least. faiss and nmslib read the index
        setting, and ``size`` hits are kept either way.
        """
        value = self._opensearch_config.vector_search_value
        if value("engine") != "lucene":
            return size
        return max(size, int(value("ef_search")))

    @staticmethod
    def _search_body(
        query: dict[str, Any], size: int, sort: list[dict[str, Any]] | None = None
    ) -> dict[str, Any]:
        # Embedding vectors are only needed server-side for kNN scoring; never
        # ship them back (community reports alone carry three per hit).
        body: dict[str, Any] = {
            "size": size,
            "query": query,
            "_source": {"excludes": [f"*{EMBEDDING_FIELD_SUFFIX}"]},
        }
        if sort:
            body["sort"] = sort
            # Hits sorted by a field carry no _score unless asked to track
            # it. A sort that starts with the score gives it anyway, and
            # track_scores would have OpenSearch score every matching
            # document: it turns off Lucene's early termination (a
            # common-term search of a 1M-document index, single shard: p50
            # 5 ms without it, 26-70 ms with it, on OpenSearch 2.19.7).
            if next(iter(sort[0]), None) != "_score":
                body["track_scores"] = True
        return body

    def _build_lexical_query(
        self, query: SearchQuery, fields: list[str]
    ) -> dict[str, Any]:
        """The lexical (BM25) query of ``query``'s text over ``fields``.

        When the text is the query's translated question, the text it was
        translated from is searched beside it (``untranslated_query``): a
        document matching either scores, both scores summed, as a term of
        one query does. A question searched as asked builds the query it
        always did."""
        if not query.query or query.query == "*":
            return {"match_all": {}}

        budget = min(
            _LEXICAL_TERM_BUDGET, _LEXICAL_CLAUSE_BUDGET // max(len(fields), 1)
        )
        main_query, terms = self._match_clause(
            query.query, fields, min(_MAX_LEXICAL_QUERY_TERMS, budget), budget
        )
        source = untranslated_query(query.query)
        if source is not None and budget > terms:
            source_query, source_terms = self._match_clause(
                source,
                fields,
                min(_MAX_LEXICAL_QUERY_TERMS, budget - terms),
                budget - terms,
            )
            main_query = {"bool": {"should": [main_query, source_query]}}
            terms += source_terms

        optional_text, _ = _lexical_query_text(
            " ".join(query.optional_keywords), budget - terms
        )
        if not optional_text:
            return main_query

        should_clause = {"multi_match": {"query": optional_text, "fields": fields}}

        return {"bool": {"must": [main_query], "should": [should_clause]}}

    def _match_clause(
        self, text: str, fields: list[str], max_terms: int, budget: int
    ) -> tuple[dict[str, Any], int]:
        """One ``multi_match`` of ``text`` cut to ``max_terms`` terms, and
        the terms of ``budget`` it takes."""
        text, terms = _lexical_query_text(text, max_terms)
        clause: dict[str, Any] = {"multi_match": {"query": text, "fields": fields}}
        # search.hybrid.lexical_fuzziness (AUTO: one edit on a 3-5 character
        # term). On Latin words that absorbs a typo; on Hangul/Han/Kana,
        # where one character is a whole syllable or morpheme, it matches a
        # different word ("가나라상사" for "가나다상사"). A query containing
        # such text is matched exactly, as is a long one (see
        # _MAX_FUZZY_QUERY_TERMS).
        fuzziness = self._config.search.hybrid.lexical_fuzziness
        if (
            fuzziness != "0"
            and not has_dense_script(text)
            and terms <= _MAX_FUZZY_QUERY_TERMS
            and terms * _FUZZY_MAX_EXPANSIONS <= budget
        ):
            clause["multi_match"]["fuzziness"] = fuzziness
            clause["multi_match"]["max_expansions"] = _FUZZY_MAX_EXPANSIONS
            terms *= _FUZZY_MAX_EXPANSIONS
        return clause, terms

    @staticmethod
    def _build_vector_query(
        vector: list[float],
        k: int,
        fields: list[str],
        filters: list[dict[str, Any]] | None = None,
        must_not: list[dict[str, Any]] | None = None,
    ) -> dict[str, Any]:
        # Attach filters (and exclusions) to the kNN clause itself
        # (efficient/pre-filtering on the Lucene engine). Without this, a
        # VECTOR query that also carries filters (e.g. a non-empty query
        # scoped to a community_id set) returns the global top-k nearest
        # vectors, leaking documents outside the filter.
        scope = _scope(filters or [], must_not or [])

        def _knn(field: str) -> dict[str, Any]:
            clause: dict[str, Any] = {"vector": vector, "k": k}
            if scope:
                clause["filter"] = {"bool": scope}
            return {"knn": {field: clause}}

        if len(fields) == 1:
            return _knn(fields[0])

        return {"bool": {"should": [_knn(field) for field in fields]}}

    @staticmethod
    def _build_filter_clauses(filters: dict[str, Any] | None) -> list[dict[str, Any]]:
        """The DSL of ``filters`` (``opensearch_filter_clauses``); a
        strategy's own scope may allow nothing (an empty list)."""
        return opensearch_filter_clauses(parse_filters(filters, allow_empty_lists=True))

    @staticmethod
    def _check_filter_values(filters: dict[str, Any] | None, limit: int) -> None:
        """Reject a filter value OpenSearch would answer with a 400.

        A ``terms`` query takes at most the index's ``max_terms_count``
        values (65,536 by default), which the cluster would otherwise answer
        with a 400 (a text-less search is split under it first: ``_batches``).

        A value OpenSearch would refuse is rejected too (``check_filter_values``),
        so both engines refuse the same filters.

        Raises:
            InvalidFilterError: A list filter has more values than that, or a
                value is malformed.
        """
        # A strategy's own scope may allow nothing (an empty list).
        check_filter_values(filters, allow_empty_lists=True)
        for key, value in (filters or {}).items():
            if isinstance(value, list) and len(value) > limit:
                raise InvalidFilterError(
                    f"Filter '{key}' lists {len(value)} values; a terms query "
                    f"takes at most {limit} (index.max_terms_count). "
                    "Narrow the filter."
                )

    async def _search_index(
        self,
        alias: str,
        bodies: list[dict[str, Any]],
        size: int,
        suffix: str | None,
        probe: dict[str, Any] | None = None,
        *,
        wanted: int | None = None,
    ) -> list[RetrievalResult]:
        """The hits of ``bodies`` on ``alias``; two (hybrid) are fused. With
        ``wanted`` (``SearchQuery.page_through``; one sorted body) the pages
        after a full one are read too (``search_after`` the last hit's sort
        values), up to ``wanted`` hits.

        With a ``probe`` (``_attribute_probe``) that finds nothing, none. The
        searches start alongside the probe, so a filtered query waits for one
        round trip instead of two; when the probe finds nothing they are
        cancelled and their outcome (the 400 a kNN filter on an unmapped
        field draws, say) ignored. A search that failed transiently or found
        no index degrades to no hits (logged and recorded as a degraded
        step): of a hybrid's two, the other's hits are fused alone (the
        failed one's list empty), so a kNN-only fault (a k-NN circuit
        breaker) or a lexical-only one leaves the evidence the other found.
        """
        searches = [asyncio.ensure_future(self._search(alias, b)) for b in bodies]
        if probe is not None:
            try:
                found = await self._probe(alias, probe)
            except BaseException:
                await discard(searches)
                raise
            if isinstance(found, Exception) or not found:
                await discard(searches)
            if isinstance(found, Exception):
                return await self._degraded_search(alias, suffix, found)
            if not found:
                logger.debug(
                    "No document of %s matches the attribute filters; "
                    "skipping its search",
                    alias,
                )
                return []
        outcomes = await gather_or_cancel(searches)
        failed = [outcome for outcome in outcomes if isinstance(outcome, Exception)]
        if len(failed) == len(outcomes):
            return await self._degraded_search(alias, suffix, failed[0])
        if failed:
            # A hybrid's other request answered: what failed is that half.
            for half, outcome in zip(_HYBRID_HALVES, outcomes, strict=True):
                if isinstance(outcome, Exception):
                    await self._degraded_search(alias, suffix, outcome, half=half)
        responses = [[] if isinstance(o, Exception) else o for o in outcomes]
        if len(responses) == 1:
            found = responses[0]
            if wanted is not None:
                found = await self._next_pages(alias, bodies[0], found, wanted)
                if isinstance(found, Exception):
                    return await self._degraded_search(alias, suffix, found)
            # The parse validates every id list (a hub's lineage holds
            # thousands): off the event loop, as the fusion's.
            return await to_cpu_thread(self._parse_hits, found)
        return await to_cpu_thread(self._fuse, responses, size)

    async def _next_pages(
        self,
        alias: str,
        body: dict[str, Any],
        found: list[dict[str, Any]],
        wanted: int,
    ) -> list[dict[str, Any]] | Exception:
        """``found`` (the first page of the sorted ``body``) and the pages
        after it, each after the last hit's sort values (``search_after``),
        until a page comes back short or ``wanted`` hits are read; the error
        of a page that failed transiently."""
        hits = list(found)
        page = found
        while len(page) >= body["size"] and len(hits) < wanted and page[-1].get("sort"):
            outcome = await self._search(
                alias,
                {
                    **body,
                    "size": min(body["size"], wanted - len(hits)),
                    "search_after": page[-1]["sort"],
                },
            )
            if isinstance(outcome, Exception):
                return outcome
            page = outcome
            hits.extend(page)
        return hits

    async def _probe(
        self, alias: str, probe: dict[str, Any]
    ) -> list[dict[str, Any]] | Exception:
        """``probe``'s hits on ``alias``, or its outcome earlier in this query.

        The sub-searches of one query (DRIFT's follow-ups above all) probe
        the same index with the same filters; the outcome is kept in the
        query's memo (``query_scope``) only, so the next query sees what an
        ingestion or reset in between changed. A concurrent sub-search waits
        for the probe in flight and gets its outcome, a failure included (it
        degrades as the owner does). A failed probe is not kept, and when
        the owner is cancelled or raises, a waiter probes for itself.
        """
        memo = current_query_scope()
        if memo is None:
            return await self._search(alias, probe)
        return await single_flight(
            memo,
            f"probe\n{alias}\n{json.dumps(probe, sort_keys=True, default=str)}",
            functools.partial(self._search, alias, probe),
            share_failure=False,
            keep=lambda found: not isinstance(found, Exception),
        )

    def _fuse(
        self, sub_hits: list[list[dict[str, Any]]], size: int
    ) -> list[RetrievalResult]:
        """The lexical and kNN hits of one index fused, best ``size`` first.

        Min-max normalization of each search over its own hits and their
        weighted arithmetic mean (``search.hybrid``), as the neural-search
        normalization processor defines it (``combine_min_max``).
        """
        weights = self._config.search.hybrid
        hits: dict[str, dict[str, Any]] = {}
        sub_results: list[list[tuple[str, float]]] = []
        for found in sub_hits:
            scored = []
            for hit in found:
                # By id first: equal fused scores rank by id
                # (combine_min_max), whichever physical index holds them.
                key = f"{hit.get('_id', '')}\x00{hit.get('_index', '')}"
                hits.setdefault(key, hit)
                scored.append((key, float(hit.get("_score") or 0.0)))
            sub_results.append(scored)
        fused = combine_min_max(
            sub_results, [weights.lexical_weight, weights.vector_weight]
        )
        return [
            self._parse_hit({**hits[key], "_score": score})
            for key, score in fused[:size]
        ]

    async def _search(
        self, alias: str, body: dict[str, Any]
    ) -> list[dict[str, Any]] | Exception:
        """The hits of one search, or the error when it may degrade to none.

        Raises:
            ConfigurationError: OpenSearch denied or rejected the search.
            StoreTimeoutError: OpenSearch did not answer.
        """
        try:
            response = await self._opensearch_client.asearch(index=alias, body=body)
            hits: list[dict[str, Any]] = response.get("hits", {}).get("hits", [])
            return hits
        except Exception as e:
            if isinstance(e, StoreAccessDeniedError):
                raise ConfigurationError(
                    f"OpenSearch denied the search on {alias}: {e}. Grant the "
                    "query role indices:data/read/search on these indices, or "
                    "check its credentials."
                ) from e
            if isinstance(e, StoreTimeoutError):
                raise self._unanswered_error(alias, e) from e
            if reason := _invalid_dimension_reason(
                e.reason if isinstance(e, StoreRequestRejectedError) else None
            ):
                raise ConfigurationError(
                    f"{self._engine} rejected the query vector on {alias}: "
                    f"{reason}. The index was built with another embedding model "
                    f"or dimension than queries embed with ('{self._embedding_model_id}', "
                    f"dimension {self._embedding_dimension}). Query with the "
                    "embedding settings the corpus was ingested with, or re-ingest "
                    "it with this model (indexing.reset: true)."
                ) from e
            if isinstance(e, StoreRequestRejectedError):
                # A 400 (or a clause-limit 500) is the same for every retry and
                # every query: a filter value the field cannot hold, a setting
                # naming something the cluster lacks, a query over the cluster's
                # clause limit. Degrading it answered from no (or unfiltered)
                # context.
                settings = (
                    " and the OpenSearch settings the search uses, such as "
                    "indices.query.bool.max_clause_count"
                    if self._engine == OPENSEARCH_ENGINE_NAME
                    else ""
                )
                raise ConfigurationError(
                    f"{self._engine} rejected the search on {alias}: "
                    f"{e.reason}. Check the query filters (a value of another "
                    f"type than the field's){settings}."
                ) from e
            # Any other fatal error (an unreachable or overloaded cluster)
            # propagates (aretrieve logs it); a failure of this one search
            # degrades to no hits. A search discarded after the attribute probe
            # logs neither.
            if is_fatal_retrieval_error(e):
                raise
            return e

    async def _degraded_search(
        self,
        alias: str,
        suffix: str | None,
        error: Exception,
        *,
        half: str | None = None,
    ) -> list[RetrievalResult]:
        """No hits for a search on ``alias`` that failed with ``error``
        (``half``: the one request of a hybrid search that failed, the other
        answering), logged and recorded as the query's failed read."""
        if is_index_not_found(error):
            await self._require_ingested_suffix(suffix, error)
            # A missing alias is a config/index mismatch (the index was
            # never built), not a transient failure.
            log_error(
                logger,
                logging.WARNING,
                "Index not found for %s; skipping it (was it built by the "
                "ingestion config?): %s",
                alias,
                error=error,
            )
            return []
        if half is None:
            log_error(
                logger, logging.ERROR, "Search failed on %s: %s", alias, error=error
            )
            record_absorbed_failure(f"search on {alias}", error)
            return []
        log_error(
            logger,
            logging.ERROR,
            "The %s request of a hybrid search failed on %s (the other "
            "request's hits are ranked alone): %s",
            half,
            alias,
            error=error,
        )
        record_absorbed_failure(f"{half} search on {alias}", error)
        return []

    async def ahas_index(self, prefix: str, suffix: str | None) -> bool | None:
        try:
            return bool(
                await self._opensearch_client.aindex_exists(
                    self._get_name(prefix, suffix)
                )
            )
        except Exception as e:
            if is_fatal_retrieval_error(e):
                raise
            return None  # cannot tell

    async def arequire_namespace(self, suffix: str | None) -> None:
        """Raise ``IndexNotFoundError`` when ``suffix``'s text-units index
        does not exist (``_require_ingested_suffix``); nothing when the
        store cannot tell."""
        await self._require_ingested_suffix(suffix)

    async def _require_ingested_suffix(
        self, suffix: str | None, cause: Exception | None = None
    ) -> None:
        """Raise when nothing was ingested under ``suffix``.

        One missing index is normal: an index is created only when ingestion
        has items for it (a corpus without claims has no claims index). The
        text-units index exists for every ingested corpus, so its absence means
        the suffix was never ingested and every search would come back empty.
        """
        alias = self._get_name(self._opensearch_config.text_units_index_prefix, suffix)
        try:
            if await self._opensearch_client.aindex_exists(alias):
                return
        except Exception as e:
            if is_fatal_retrieval_error(e):
                raise
            return  # Cannot tell: keep skipping just the missing index.
        shown = namespace_suffix(suffix)
        raise IndexNotFoundError(
            f"No indices found for namespace '{shown}' (the text units index "
            f"'{alias}' does not exist). Did you run ingestion with "
            f"processing.document_parsing.namespace '{shown}'? Query the "
            f"namespace the corpus was ingested into (--namespace).",
            # Not in the message: a surface names those its caller may read.
            ingested=await self._ingested_suffixes(),
        ) from cause

    async def _ingested_suffixes(self) -> list[str] | None:
        """The suffixes a text units alias exists for (each ingested
        namespace has one), for the error of a suffix none exists for;
        ``None`` when the store cannot tell."""
        return await asyncio.to_thread(
            ingested_suffixes,
            self._opensearch_client,
            self._opensearch_config.text_units_index_prefix,
            self._config.indexing.additional_suffix,
        )

    def _parse_hits(self, hits: list[dict[str, Any]]) -> list[RetrievalResult]:
        return [self._parse_hit(hit) for hit in hits]

    def _parse_hit(self, hit: dict[str, Any]) -> RetrievalResult:
        source = hit.get("_source", {})
        index_name = hit.get("_index", "")
        source_id = str(source.get("id", hit.get("_id", "")))
        section_type = self._determine_section_type(index_name)
        # An entity reads as the graph walk renders it (one formatter for both
        # stores: name first, then type and description).
        content = (
            entity_content(source, [])
            if section_type is SectionType.ENTITY
            else self._extract_content(source)
        )

        # Defensive twin of the `_source` excludes in the request: a custom
        # client or a cluster that ignores excludes must still not leak vectors
        # into result metadata (and from there into reported sources).
        return RetrievalResult(
            content=content,
            score=hit.get("_score", 0.0),
            source=source_id,
            retriever_type=section_type,
            metadata={**strip_embedding_fields(source), "_search_index": index_name},
        )

    def _extract_content(self, source: dict[str, Any]) -> str:
        content_parts = []
        translated_key = translated_text_field(index_language(self._config))

        if translated_text := source.get(translated_key):
            content_parts.append(translated_text)

        # A relationship hit MUST name its endpoints.
        # Upstream LightRAG renders every relation as
        # `{"entity1": src, "entity2": tgt, "description": ...}` (operate.py
        # `relations_context`), so the reader can always tell what is related to
        # what. We indexed `source_name`/`target_name` (opensearch_indexer.py:371)
        # but never rendered them, emitting bare fragments like
        # "Description: Date of birth relationship" — text naming neither endpoint,
        # which the reader cannot resolve. That is why widening the relationship
        # stream made scores WORSE instead of better: it multiplied unusable lines.
        src_name = source.get("source_name")
        tgt_name = source.get("target_name")
        if src_name or tgt_name:
            rel_type = source.get("type")
            arrow = f" -[{rel_type}]-> " if rel_type else " -> "
            content_parts.append(
                f"Relationship: {src_name or 'unknown'}{arrow}{tgt_name or 'unknown'}"
            )

        # A claim hit names what it claims, its status and its known dates as
        # well: the description alone read a FALSE or SUSPECTED claim as a
        # plain fact (GraphRAG's covariate context shows the subject, object,
        # type, status and dates).
        subject, claimed = source.get("subject_name"), source.get("object_name")
        if subject or claimed:
            claim_type, status = source.get("type"), source.get("status")
            arrow = f" -[{claim_type}]-> " if claim_type else " -> "
            start, end = (
                (
                    str(source.get(key) or "").strip()
                    if claim_date_key(source.get(key))
                    else ""
                )
                for key in ("start_date", "end_date")
            )
            notes = [n for n in (status, f"{start}–{end}" if start or end else "") if n]
            content_parts.append(
                f"Claim: {subject or 'unknown'}{arrow}{claimed or 'unknown'}"
                + (f" ({', '.join(notes)})" if notes else "")
            )

        if description := source.get("description"):
            content_parts.append(f"Description: {description}")

        if full_content := source.get("full_content"):
            # A community report's full_content opens with its title and
            # summary (CommunityReport.render_full_content): repeating them
            # spent the context budget twice, and a character cut kept only
            # the repeats.
            content_parts.append(full_content)
        else:
            if name := source.get("name"):
                content_parts.append(f"Title: {name}")
            if summary := source.get("summary"):
                content_parts.append(f"Summary: {summary}")

        if (text := source.get("text")) and not source.get(translated_key):
            content_parts.append(text)

        # One newline inside a hit: the context separates hits with a blank
        # line (TokenManager.build_context_string), and a relationship whose
        # description sat a blank line below its endpoints read as two items.
        unique_parts = list(dict.fromkeys(content_parts))
        return "\n".join(unique_parts).strip()

    def _determine_section_type(self, index_name: str) -> SectionType:
        artifact = index_artifact_of(self._config, index_name)
        return _ARTIFACT_SECTIONS.get(artifact, SectionType.GENERAL)
