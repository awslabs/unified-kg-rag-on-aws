# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0
"""Input-aware cache keys for ingestion stage results, and the extraction
settings recorded with what a document produced.

A stage's cached output may only be reused when the inputs that PRODUCED it are
unchanged, so its key carries a fingerprint of those inputs:

* **Every setting counts unless declared otherwise.** ``CONFIG_KEYING``
  classifies every configuration field: :class:`Keyed` from the first stage
  whose output it shapes, or :class:`Unkeyed` with the reason it shapes none
  (a throughput knob, a connection setting, a query-time setting). A stage's
  key hashes every keyed field of it and of every upstream stage (a stage
  consumes its predecessors' output), the prompt templates those stages
  ask (``prompt_digest``), the package version and a stage format version (parsing
  rules and name keys are code) and the corpus manifest. A field the
  table does not cover counts from the first stage, and
  ``tests/unit/test_cache_key_coverage.py`` fails until it is classified.
* **Only settings in effect count.** A block switched off (``enabled:
  false``) contributes its switch alone, except for the fields other
  components read whatever the switch says (``READ_WHEN_DISABLED``); the
  local model knobs count only while the language models are not Bedrock's
  and the Bedrock ones only while they are, except the output cap every
  model is asked for (``_EVERY_PROVIDER``); a stage's prompt overrides only
  while the stage runs (``IN_EFFECT_WHEN``, ``PROVIDER_GATES``: the rules
  the load warnings apply too, ``domain.models.config._effect``).

The settings that shape what a document produces (its text units, entities,
relationships and claims) form its extraction settings
(:func:`extraction_settings`): a record of the keyed fields marked
``per_document`` through claim extraction, without the package version, so
an upgrade does not by itself re-extract an incrementally indexed corpus. An
incremental run records the fingerprint of the record on each document it
commits, and the record itself once per registry scope, so the next run can
compare the two field by field (:func:`changed_settings`).

The same classification says which settings shape what a query answers
(:func:`answer_settings`, hashed into the ``run-eval`` manifest): every
setting but the unkeyed ones that change no answer either (where a call goes,
how fast it runs, telemetry, provisioning) and the few keyed ones naming where
a run reads and writes (``_LOCATION_FIELDS``).

The corpus itself is an input too: the source path alone says nothing about
what the files contain, so with a fixed ``pipeline_id`` an edited, added, or
removed file would otherwise resume from the previous corpus's documents (and,
in incremental mode, its delta). The caller passes a corpus manifest
fingerprint (:func:`corpus_manifest_fingerprint`: relative path + size +
content hash per file), folded into every stage's key since parsing is the
first stage. The seed graphs a run imports are part of its corpus: their
converted content is folded into the same fingerprint
(:func:`seed_corpus_fingerprint`). A run of document changes has no corpus
directory: the documents it is given and the ids it deletes are its corpus
(:func:`changes_fingerprint`).
"""

from __future__ import annotations

import functools
import hashlib
import json
import os
from collections.abc import Callable, Collection, Iterable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from pydantic_core import to_jsonable_python

from unified_kg_rag import __version__
from unified_kg_rag.domain.models import (
    Config,
    ExtractionSettings,
    IndexArtifact,
    ModelRole,
    PipelineStageType,
)
from unified_kg_rag.domain.models.config import (
    READ_WHEN_DISABLED,
    SummaryTreeConfig,
    TreeSearchConfig,
    leaves,
    provider_unread,
    ruled_out,
)
from unified_kg_rag.domain.models.schema import (
    EntityTypeItem,
    RelationshipPattern,
    RelationshipPatternItem,
    RelationshipTypeItem,
    entity_type_spec,
    schema_key,
)
from unified_kg_rag.shared.utils.common import compute_hash
from unified_kg_rag.shared.utils.files import FileListing, list_files
from unified_kg_rag.shared.utils.scripts import (
    DENSE_SCRIPT_TOKEN_RANGES,
    LATIN_CHARS_PER_TOKEN,
    SCRIPTS,
    SYMBOL_CHARS_PER_TOKEN,
    UNMEASURED_CHARS_PER_TOKEN,
)

FINGERPRINT_LENGTH = 12

# Canonical ingestion order: PipelineStageType is declared in pipeline order.
_STAGE_ORDER: tuple[PipelineStageType, ...] = tuple(PipelineStageType)
_P = PipelineStageType


@dataclass(frozen=True)
class Keyed:
    """A setting that shapes the output of ``stage`` and every later stage.

    ``stage`` ``None``: it shapes every model call, so every stage's output.
    ``per_document`` ``False``: it says where a run reads or writes, or which
    documents it runs, not what a document produces (or shapes only what the
    merged graph does: a description summary), so it keys the run's stage
    caches but is not one of the extraction settings.
    """

    stage: PipelineStageType | None
    per_document: bool = True


@dataclass(frozen=True)
class Unkeyed:
    """A setting that shapes no cached stage output, and why.

    ``shapes_answers`` ``False``: it changes no query answer or score either
    (see :func:`answer_settings`).
    """

    reason: str
    shapes_answers: bool = True


def _neutral(reason: str) -> Unkeyed:
    """An unkeyed setting that changes no answer either."""
    return Unkeyed(reason, shapes_answers=False)


_EVERY_CALL = Keyed(None)
_WHERE = "says where a call goes or with which credentials, not what it returns"
_THROUGHPUT = "changes how long a stage takes, not what it produces"
_TIER = (
    "a tier model: it reaches a stage only through the roles that run on it, "
    "keyed by their resolved model where each role runs"
)
_AT_INDEXING = "read while indexing or querying, and neither caches stage output"
_QUERY = "read at query time only"
_QUERY_PROMPT = Unkeyed("a query-time prompt")


def _keyed_at(stage: PipelineStageType, *paths: str, **kwargs: Any) -> dict[str, Any]:
    return dict.fromkeys(paths, Keyed(stage, **kwargs))


# The description summary's settings: what summarizes a merged description.
_SUMMARY_SETTINGS = (
    "processing.graph_extraction.description_summarization",
    "models.roles.description_summary",
    "custom_prompts.description_summarization_system",
    "custom_prompts.description_summarization_human",
)

# Path prefix -> how the settings under it key the stage caches. The longest
# matching prefix wins. Subtree entries are for sections a stage reads as a
# whole (a new field there is keyed with it) or that no cached stage reads
# (a new field there is unkeyed with them); a mixed section lists its fields.
CONFIG_KEYING: dict[str, Keyed | Unkeyed] = {
    "backend": Unkeyed(
        "a preset: its effect is the provider settings it fills, keyed where "
        "they are read"
    ),
    # --- language models: the knobs that change what any call returns ------
    "providers.llm.kind": _EVERY_CALL,
    "providers.llm.context_window_size": _EVERY_CALL,
    "providers.llm.max_output_tokens": _EVERY_CALL,
    "providers.llm.temperature": _EVERY_CALL,
    "providers.llm.tokenizer": _EVERY_CALL,
    "providers.llm.tiktoken_encoding": _EVERY_CALL,
    "providers.llm.base_url": _neutral(_WHERE),
    "providers.llm.api_key": _neutral(_WHERE),
    "providers.llm.timeout_seconds": _neutral(_THROUGHPUT),
    "models.default_max_output_tokens": _EVERY_CALL,
    "aws.bedrock.model_overrides": _EVERY_CALL,
    "aws.bedrock.enable_1m_context": _EVERY_CALL,
    "aws.bedrock.default_effort": _EVERY_CALL,
    "aws.bedrock.fast_effort": _EVERY_CALL,
    "aws.bedrock.ingestion_effort": _EVERY_CALL,
    "aws.bedrock.region_name": _neutral(_WHERE),
    "aws.bedrock.assumed_role_arn": _neutral(_WHERE),
    "aws.bedrock.enable_global_profile": _neutral(_WHERE),
    # How long Bedrock keeps a query prompt cached: cost and latency, never
    # the answer, so the run-eval manifest leaves it out.
    "aws.bedrock.query_prompt_cache_ttl": _neutral(
        "query chains only; ingestion checkpoints keep the 5-minute TTL"
    ),
    "aws.bedrock.guardrail": Unkeyed("screens the user query and the answer only"),
    "aws.bedrock.guardrail.identifier": _neutral(_WHERE),
    "aws.bedrock.guardrail.version": _neutral(_WHERE),
    "aws.bedrock.guardrail.trace": _neutral(
        "adds trace details to a response, not to what the model returns"
    ),
    # Shapes answers: an ungrounded answer is refused instead of returned.
    "aws.bedrock.guardrail.contextual_grounding": Unkeyed(
        "checks the final answer against its retrieved context only"
    ),
    # --- models: each role keys the stage it runs in, by its resolved id ----
    "models.default": Unkeyed(_TIER),
    "models.fast": Unkeyed(_TIER),
    # Output fixing repairs malformed model output in every stage.
    "models.roles.fixing": _EVERY_CALL,
    "models.roles.chunking": Keyed(_P.TEXT_CHUNKING),
    "models.roles.translation": Keyed(_P.TRANSLATION),
    "models.roles.graph_extraction": Keyed(_P.GRAPH_EXTRACTION),
    "models.roles.description_summary": Keyed(_P.GRAPH_RESOLUTION, per_document=False),
    "models.roles.gleaning": Keyed(_P.GLEANING),
    "models.roles.claim_extraction": Keyed(_P.CLAIM_EXTRACTION),
    "models.roles.community_report": Keyed(_P.COMMUNITY_DETECTION),
    "models.roles.summary_tree": Keyed(_P.SUMMARY_TREE, per_document=False),
    "models.roles.query_translation": Unkeyed(_QUERY),
    "models.roles.entity_extraction": Unkeyed(_QUERY),
    "models.roles.strategy_selection": Unkeyed(_QUERY),
    "models.roles.query_rewrite": Unkeyed(_QUERY),
    "models.roles.answer_generation": Unkeyed(_QUERY),
    "models.roles.community_relevance": Unkeyed(_QUERY),
    "models.roles.global_map": Unkeyed(_QUERY),
    "models.roles.drift_primer": Unkeyed(_QUERY),
    "models.roles.drift_action": Unkeyed(_QUERY),
    "models.roles.query_controller": Unkeyed(_QUERY),
    "models.roles.graph_query": Unkeyed(_QUERY),
    "models.roles.evaluation": Unkeyed("read by run-eval only"),
    "models.roles.answer_span": Unkeyed("read by run-eval only"),
    "models.roles.pairwise_overlap": Unkeyed("read by run-eval only"),
    "models.embedding": Unkeyed(_AT_INDEXING),
    "models.rerank": Unkeyed(_QUERY),
    "models.prices": _neutral("prices the usage in USD; changes no model call"),
    "processing.max_run_model_calls": _neutral(
        "stops a run, resumed later; changes no output"
    ),
    "processing.max_run_usd": _neutral("stops a run, resumed later; changes no output"),
    # --- the corpus, its identity and the registry it is diffed against ----
    "processing.document_parsing": Keyed(_P.DOCUMENT_PARSING, per_document=False),
    # The registry records the loading stage diffs the corpus against.
    "processing.document_parsing.source_scope": Keyed(
        _P.DOCUMENT_LOADING, per_document=False
    ),
    "processing.ignore_errors": Keyed(_P.DOCUMENT_PARSING, per_document=False),
    # Part of every document's identity: its registry namespace names the
    # stores (see document_identity.store_namespace_tag).
    **_keyed_at(
        _P.DOCUMENT_PARSING,
        "indexing.additional_suffix",
        "indexing.opensearch.text_units_index_prefix",
        "indexing.opensearch.entities_index_prefix",
        "indexing.opensearch.community_reports_index_prefix",
        "indexing.opensearch.relationships_index_prefix",
        "indexing.opensearch.claims_index_prefix",
        "indexing.opensearch.summary_nodes_index_prefix",
        "indexing.opensearch.extraction_records_index_prefix",
        "indexing.neptune.entity_label_prefix",
        "indexing.neptune.community_label_prefix",
        per_document=False,
    ),
    # A reset loads the whole corpus where an incremental run loads its
    # delta; the registry and its retry, quarantine and retirement rules
    # decide what the delta holds.
    **_keyed_at(
        _P.DOCUMENT_LOADING,
        "processing.deduplicate",
        "processing.deduplicate_similarity_threshold",
        "indexing.reset",
        "indexing.retire_source_scopes",
        "indexing.max_document_failures",
        "indexing.max_document_attempts",
        "providers.doc_status",
        "aws.dynamodb.table_name",
        per_document=False,
    ),
    "aws.dynamodb.create_table_if_missing": _neutral("provisions the table"),
    # --- the per-document stages -------------------------------------------
    **_keyed_at(
        _P.TEXT_CHUNKING,
        "processing.chunking",
        "custom_prompts.text_chunking_system",
        "custom_prompts.text_chunking_human",
    ),
    **_keyed_at(
        _P.TRANSLATION,
        "processing.translation",
        "custom_prompts.text_translation_system",
        "custom_prompts.text_translation_human",
    ),
    **_keyed_at(
        _P.GRAPH_EXTRACTION,
        "processing.graph_extraction",
        "custom_prompts.graph_extraction_system",
        "custom_prompts.graph_extraction_human",
    ),
    # Descriptions are summarized once merged: at resolution, for the report
    # members and at indexing, never in a unit's record nor per document.
    # Keyed with the extraction section once, they changed every record's
    # key and every document's extraction settings, so a new summary
    # threshold asked the model to extract every unit again. A summary
    # records the settings it was made with (description_summary_fingerprint),
    # so a stored one made otherwise is not reused.
    **_keyed_at(
        _P.GRAPH_RESOLUTION,
        "processing.graph_extraction.description_summarization",
        "custom_prompts.description_summarization_system",
        "custom_prompts.description_summarization_human",
        per_document=False,
    ),
    # Where the schema source reads: start-up loads the schema into the
    # inline keys of processing.graph_extraction, keyed with the section.
    "processing.graph_extraction.schema_source.path": _neutral(
        "a location: the schema loaded from it is keyed as the inline keys"
    ),
    "processing.graph_extraction.schema_source.options": _neutral(
        "how the source loads: the schema loaded is keyed as the inline keys"
    ),
    "processing.graph_extraction.schema_source.secret_arn": _neutral(_WHERE),
    # Start-up converts each seed graph into virtual documents; their digest
    # is folded into the corpus fingerprint (seed_corpus_fingerprint), as the
    # loaded schema is keyed through the inline keys. Where a seed is read
    # from keys nothing, and no document re-extracts when a seed changes.
    "processing.seed_graphs": _neutral(
        "the converted seed content keys every stage through the corpus " "fingerprint"
    ),
    **_keyed_at(
        _P.GLEANING,
        "processing.gleaning",
        "custom_prompts.graph_refinement_system",
        "custom_prompts.graph_refinement_human",
    ),
    **_keyed_at(
        _P.GRAPH_RESOLUTION,
        "processing.resolution_method",
        "processing.similarity_threshold",
        "processing.minhash_similarity_threshold",
        "processing.fuzzy_entity_resolution",
    ),
    **_keyed_at(
        _P.CLAIM_EXTRACTION,
        "processing.claim_extraction",
        "custom_prompts.claim_extraction_system",
        "custom_prompts.claim_extraction_human",
    ),
    "processing.max_concurrency": _neutral(_THROUGHPUT),
    "processing.embedding_concurrency": _neutral(_THROUGHPUT),
    "processing.embedding_batch_size": _neutral(_THROUGHPUT),
    "processing.io_workers": _neutral(_THROUGHPUT),
    # --- the corpus-wide stages --------------------------------------------
    **_keyed_at(
        _P.COMMUNITY_DETECTION,
        "graph.community_detection",
        "custom_prompts.community_report_system",
        "custom_prompts.community_report_human",
    ),
    "graph.visualization": _neutral("renders the finished graph"),
    # The summary tree is built from the stored text units after indexing:
    # its settings key that stage alone, never what a document produces.
    **_keyed_at(
        _P.SUMMARY_TREE,
        "indexing.summary_tree",
        "custom_prompts.tree_summary_system",
        "custom_prompts.tree_summary_human",
        per_document=False,
    ),
    # --- indexing, stores and query time -----------------------------------
    # Which stages run and what the build record names, never what a stage
    # that runs produces (its switch keys a stage it turns off, which then
    # caches nothing): a methodology added to a pipeline id resumes from
    # its cached stages. Shapes answers (which strategies a query may use).
    "indexing.methodologies": Unkeyed(
        "selects the stages a run includes, not what one produces"
    ),
    "indexing.community_drift_threshold": Unkeyed(_AT_INDEXING),
    "indexing.community_compaction": _neutral(
        "only logs a recommendation after the commit, never changes what a "
        "stage produces"
    ),
    "indexing.lease_seconds": _neutral(
        "keeps concurrent runs apart, never changes what a stage produces"
    ),
    "indexing.max_failure_rate": _neutral(
        "fails a stage or the run, never changes what a stage produces"
    ),
    "indexing.max_deletion_share": _neutral(
        "stops a run before it writes, never changes what a stage produces"
    ),
    "indexing.neptune": Unkeyed(_AT_INDEXING),
    "indexing.opensearch": Unkeyed(_AT_INDEXING),
    "indexing.opensearch.refresh_after_batch": _neutral(_THROUGHPUT),
    "providers.embedding": Unkeyed(_AT_INDEXING),
    "providers.embedding.base_url": _neutral(_WHERE),
    "providers.embedding.api_key": _neutral(_WHERE),
    "providers.embedding.timeout_seconds": _neutral(_THROUGHPUT),
    "providers.rerank": Unkeyed(_QUERY),
    "providers.rerank.device": _neutral(_THROUGHPUT),
    "providers.rerank.batch_size": _neutral(_THROUGHPUT),
    "providers.graph": Unkeyed(_AT_INDEXING),
    "providers.graph.sqlite_path": _neutral(_WHERE),
    "providers.vector": Unkeyed(_AT_INDEXING),
    "providers.vector.sqlite_path": _neutral(_WHERE),
    "aws.region_name": _neutral(_WHERE),
    "aws.profile_name": _neutral(_WHERE),
    "aws.neptune": _neutral(_WHERE),
    "aws.opensearch": _neutral(_WHERE),
    "aws.s3": _neutral("says where caches and exports are stored"),
    "cache": _neutral("says how and how long caches are stored, not what they hold"),
    "retry": _neutral(_THROUGHPUT),
    # Graph expansion's settings (search.graph_expansion) included: they
    # shape answers (eval manifests record them), no cached stage output.
    "search": Unkeyed(_QUERY),
    "memory": Unkeyed(_QUERY),
    "evaluation": Unkeyed("read by run-eval only"),
    # It narrows auto through search.auto_routable_strategies, which counts.
    "mcp": _neutral("read by run-mcp-server only, to bound its tool calls"),
    "evaluation.outputs_directory": _neutral("says where run-eval writes"),
    "evaluation.save_detailed_results": _neutral("says what run-eval writes"),
    "logging": _neutral("telemetry"),
    "observability": _neutral("telemetry"),
    "custom_prompts.answer_generation_system": _QUERY_PROMPT,
    "custom_prompts.answer_generation_human": _QUERY_PROMPT,
    "custom_prompts.comprehensive_answer_system": _QUERY_PROMPT,
    "custom_prompts.comprehensive_answer_human": _QUERY_PROMPT,
    "custom_prompts.entity_extraction_system": _QUERY_PROMPT,
    "custom_prompts.entity_extraction_human": _QUERY_PROMPT,
    "custom_prompts.keywords_extraction_system": _QUERY_PROMPT,
    "custom_prompts.keywords_extraction_human": _QUERY_PROMPT,
    "custom_prompts.drift_primer_system": _QUERY_PROMPT,
    "custom_prompts.drift_primer_human": _QUERY_PROMPT,
    "custom_prompts.drift_hyde_system": _QUERY_PROMPT,
    "custom_prompts.drift_hyde_human": _QUERY_PROMPT,
    "custom_prompts.drift_action_system": _QUERY_PROMPT,
    "custom_prompts.drift_action_human": _QUERY_PROMPT,
    "custom_prompts.iterative_controller_system": _QUERY_PROMPT,
    "custom_prompts.iterative_controller_human": _QUERY_PROMPT,
    "custom_prompts.graph_query_system": _QUERY_PROMPT,
    "custom_prompts.graph_query_human": _QUERY_PROMPT,
    "custom_prompts.query_rewrite_system": _QUERY_PROMPT,
    "custom_prompts.query_rewrite_human": _QUERY_PROMPT,
    "custom_prompts.strategy_selection_system": _QUERY_PROMPT,
    "custom_prompts.strategy_selection_human": _QUERY_PROMPT,
    "custom_prompts.global_map_system": _QUERY_PROMPT,
    "custom_prompts.global_map_human": _QUERY_PROMPT,
    "custom_prompts.corpus_profile_system": _neutral("read by run-prompt-tuning only"),
    "custom_prompts.corpus_profile_human": _neutral("read by run-prompt-tuning only"),
    "custom_prompts.pairwise_comparison_system": Unkeyed("read by run-eval only"),
    "custom_prompts.pairwise_comparison_human": Unkeyed("read by run-eval only"),
    "custom_prompts.answer_span_extraction_system": Unkeyed("read by run-eval only"),
    "custom_prompts.answer_span_extraction_human": Unkeyed("read by run-eval only"),
    **{
        f"custom_prompts.{key}_{part}": Unkeyed("read by run-eval only")
        for key in (
            "pairwise_overlap",
            "pairwise_differential",
            "assertion_judgement",
            "closed_book_answer",
        )
        for part in ("system", "human")
    },
    **{
        f"custom_prompts.{key}_{part}": _neutral(
            "read by prepare-benchmark assertions only"
        )
        for key in (
            "benchmark_activity_context",
            "benchmark_questions",
            "benchmark_claims",
            "benchmark_assertions",
            "benchmark_validation",
        )
        for part in ("system", "human")
    },
}

# Keyed settings naming where a run reads or writes: they key the stage
# caches (another corpus or registry is another input) but not
# what a query answers, so the same evaluation hashes the same in every
# environment.
_LOCATION_FIELDS = frozenset(
    {
        "processing.document_parsing.source_directory",
        "processing.document_parsing.target_directory",
        "providers.doc_status.sqlite_path",
        "aws.dynamodb.table_name",
    }
)

# What an unclassified field gets: it counts for every stage, so forgetting
# to classify it costs a cache miss, never a stale hit.
_UNCLASSIFIED = _EVERY_CALL

# Fields added to a keyed (or answer-shaping) section whose default keeps
# the behaviour from before they existed: they count only once set to
# something else, so an upgrade re-keys no stage cache or extraction record
# and changes no recorded extraction settings or evaluation manifest. Take a
# field out when its default stops matching the earlier behaviour.
_KEYED_ONCE_SET = frozenset(
    {
        # Unkeyed, but in the evaluation manifest once set otherwise.
        "indexing.methodologies",
        "processing.graph_extraction.relationship_types",
        "processing.graph_extraction.relationship_patterns",
        "processing.graph_extraction.schema_mode",
        "processing.graph_extraction.schema_source.kind",
        "search.abstention.mode",
        "search.abstention.strip_marker",
        "search.abstention.on_insufficient",
        # Bounds RAGInput.history only, which no earlier query had.
        "memory.max_history_tokens",
        # The raptor methodology's settings (docs/design.md#65-raptor-summary-tree-raptor-tree-opt-in), added with
        # it: at their defaults they change nothing a run or a query did.
        "indexing.opensearch.summary_nodes_index_prefix",
        "models.roles.summary_tree",
        "custom_prompts.tree_summary_system",
        "custom_prompts.tree_summary_human",
        *(f"indexing.summary_tree.{name}" for name in SummaryTreeConfig.model_fields),
        *(f"search.tree_search.{name}" for name in TreeSearchConfig.model_fields),
        "search.token_manager.type_budgets.summary",
        # Unset, a file that is not UTF-8 is read in the detected encoding,
        # as before (one detected as none now fails instead of being read
        # as latin-1).
        "processing.document_parsing.encoding",
        # Unset, minhash resolution keeps similarity_threshold, as before
        # the field; deduplication keeps its former fixed 0.9.
        "processing.deduplicate_similarity_threshold",
        "processing.minhash_similarity_threshold",
        # Overrides of the chunker's and the translator's prompts, added
        # after them: unset, the prompts are the ones keyed before.
        "custom_prompts.text_chunking_system",
        "custom_prompts.text_chunking_human",
        "custom_prompts.text_translation_system",
        "custom_prompts.text_translation_human",
        # The query's search type when it names none: hybrid, as RAGInput's
        # fixed default was.
        "search.search_type",
        # Unset, the cross-encoder loads its model's default branch, as
        # before the field.
        "providers.rerank.revision",
    }
)


def _at_earlier_default(path: str, value: Any) -> bool:
    """Whether ``value`` is the default of a ``_KEYED_ONCE_SET`` field."""
    return path in _KEYED_ONCE_SET and to_jsonable_python(value) == to_jsonable_python(
        _field_default(path)
    )


def classify(path: str) -> Keyed | Unkeyed | None:
    """The ``CONFIG_KEYING`` entry of the longest prefix of ``path`` (or of
    the path a recorded one moved to, ``_RECORDED_AS``), if any."""
    parts = _CURRENT_PATH.get(path, path).split(".")
    for end in range(len(parts), 0, -1):
        entry = CONFIG_KEYING.get(".".join(parts[:end]))
        if entry is not None:
            return entry
    return None


def shapes_answers(path: str) -> bool:
    """Whether the setting at ``path`` can change what a query answers or how
    it is scored: every setting but the unkeyed ones marked otherwise and
    ``_LOCATION_FIELDS``. An unclassified field counts."""
    rule = classify(path)
    if isinstance(rule, Unkeyed) and not rule.shapes_answers:
        return False
    return path not in _LOCATION_FIELDS


def answer_settings(config: Config) -> dict[str, Any]:
    """``{path: value}`` of every setting that can change a query's answer
    or score (:func:`shapes_answers`), a role's model resolved through its
    tier. Ingestion settings count too: an index built otherwise answers
    otherwise. Whether a guardrail screens the queries counts as well
    (``aws.bedrock.guardrail.enabled``): its id is a location, left out, but
    a guarded run blocks and masks what an unguarded one answers."""
    settings = {
        _RECORDED_AS.get(path, path): to_jsonable_python(_resolved(config, path, value))
        for path, value, _ in leaves(config)
        if shapes_answers(path) and not _at_earlier_default(path, value)
    }
    settings["aws.bedrock.guardrail.enabled"] = config.aws.bedrock.guardrail.enabled
    return settings


def answer_settings_fingerprint(config: Config) -> str:
    """The hex SHA-256 of :func:`answer_settings`: the ``run-eval``
    manifest's ``retrieval_config_sha256`` and a query audit record's
    ``config_fingerprint``, so a query and an evaluation run under the same
    settings carry the same value."""
    encoded = json.dumps(
        answer_settings(config), sort_keys=True, ensure_ascii=False, default=str
    )
    return hashlib.sha256(encoded.encode("utf-8")).hexdigest()


# Settings every language model reads whatever its provider: the request's
# output cap (clamped to providers.llm's ceiling on a local model).
_EVERY_PROVIDER = frozenset({"models.default_max_output_tokens"})

# Settings moved to another path, keyed and recorded under the path they had
# before: an upgrade then re-keys no stage cache, re-extracts no document and
# changes no evaluation manifest for the move alone.
_RECORDED_AS: dict[str, str] = {
    "models.default_max_output_tokens": "aws.bedrock.default_max_output_tokens",
}
_CURRENT_PATH: dict[str, str] = {old: new for new, old in _RECORDED_AS.items()}

# The roles whose calls ingestion makes: those whose model keys a stage.
_INGESTION_ROLES: tuple[ModelRole, ...] = tuple(
    role
    for role in ModelRole
    if isinstance(CONFIG_KEYING.get(f"models.roles.{role.value}"), Keyed)
)


def _in_effect(config: Config, path: str, disabled: bool) -> bool:
    """Whether the setting at ``path`` takes effect under ``config``, by
    the rules the load warnings apply (``domain.models.config._effect``):
    not under a block switched off (``disabled``), nor ruled out by a
    condition (``IN_EFFECT_WHEN``) or by the providers
    (``PROVIDER_GATES``)."""
    if disabled and path not in READ_WHEN_DISABLED:
        return False
    if path in _EVERY_PROVIDER:
        return True
    return not ruled_out(config, path) and path not in provider_unread(config)


def _settings(config: Config, selected: Callable[[Keyed], bool]) -> dict[str, Any]:
    """``{path: value}`` of the keyed settings in effect that ``selected`` takes."""
    settings: dict[str, Any] = {}
    for path, value, disabled in leaves(config):
        rule = classify(path) or _UNCLASSIFIED
        if isinstance(rule, Keyed) and selected(rule):
            value = _as_extracted(config, path, value)
            if _in_effect(config, path, disabled) and not _at_earlier_default(
                path, value
            ):
                settings[_RECORDED_AS.get(path, path)] = to_jsonable_python(
                    _resolved(config, path, value)
                )
    return settings


_SCHEMA_PREFIX = "processing.graph_extraction."
_SCHEMA_TYPE_FIELDS = frozenset(
    {f"{_SCHEMA_PREFIX}entity_types", f"{_SCHEMA_PREFIX}relationship_types"}
)
_SCHEMA_PATTERNS_FIELD = f"{_SCHEMA_PREFIX}relationship_patterns"
_SCHEMA_MODE_FIELD = f"{_SCHEMA_PREFIX}schema_mode"


def _type_as_extracted(item: EntityTypeItem | RelationshipTypeItem) -> Any:
    """A schema type as extraction sees it: its label and description.

    A string item as written (as every configuration keyed it before the
    mapping form); a mapping as the string that reads back as the same
    label and description, so a type written either way keys alike, or,
    when no string does (a label with a ':'), as its label and description.
    Never its ``iri``: indexing stores it, extraction does not see it.
    """
    if isinstance(item, str):
        return item
    text = f"{item.label}: {item.description}" if item.description else item.label
    spec = entity_type_spec(text)
    if spec is not None and (spec.label, spec.description) == (
        item.label,
        item.description,
    ):
        return text
    return {"label": item.label, "description": item.description}


def _pattern_as_extracted(item: RelationshipPatternItem) -> Any:
    """A pattern as written, a mapping as the string that reads back as the
    same pattern (else as its fields)."""
    if isinstance(item, str):
        return item
    text = str(item)
    # Always of the form; a relation with a '->' reads back otherwise.
    if RelationshipPattern.parse(text) == item:
        return text
    return item.model_dump()


def _as_extracted(config: Config, path: str, value: Any) -> Any:
    """A setting's value as it reaches extraction.

    Only the schema keys differ from their value: a type or pattern by what
    the prompt and the schema check read of it (``_type_as_extracted``,
    ``_pattern_as_extracted``), and ``schema_mode`` only where extraction
    applies it (``SchemaConformance.applies``): ``strict`` always, ``off``
    once relationship types are declared; with entity types alone ``off``
    and ``align`` extract alike and key as the default. What the schema
    changes only in what indexing stores (its IRIs, ``off`` against
    ``align`` with entity types alone) keys the indexing stage
    (``_schema_iris``), and its digest (``SchemaAnnotator.digest``) is
    recorded per index namespace once the stores hold its annotations.
    """
    if path in _SCHEMA_TYPE_FIELDS:
        return [_type_as_extracted(item) for item in value]
    if path == _SCHEMA_PATTERNS_FIELD:
        return [_pattern_as_extracted(item) for item in value]
    if (
        path == _SCHEMA_MODE_FIELD
        and value != "strict"
        and not config.processing.graph_extraction.relationship_types
    ):
        return _field_default(path)
    if path in _EFFORT_FIELDS and not _effort_reaches_ingestion(config, path):
        return _field_default(path)
    return value


_EFFORT_FIELDS = frozenset(
    {
        "aws.bedrock.default_effort",
        "aws.bedrock.fast_effort",
        "aws.bedrock.ingestion_effort",
    }
)


def _effort_reaches_ingestion(config: Config, path: str) -> bool:
    """Whether the Bedrock effort knob at ``path`` sets the effort of an
    ingestion call (``BedrockConfig.tier_effort`` for the tier of an
    ingestion role's model): ``fast_effort`` when a role runs on the fast
    tier, ``ingestion_effort`` when one runs on the default tier, and
    ``default_effort`` when one does and ``ingestion_effort`` is unset (a
    query-only knob then). One that reaches none keys as its default, so
    changing it re-keys nothing, and a config that leaves it at its default
    keeps its keys."""
    tiers = {config.model_tier(config.model_id(role)) for role in _INGESTION_ROLES}
    if path == "aws.bedrock.fast_effort":
        return "fast" in tiers
    if path == "aws.bedrock.ingestion_effort":
        return "default" in tiers
    return "default" in tiers and not config.aws.bedrock.ingestion_effort


_ROLES_PREFIX = "models.roles."


# Fields whose type widened -> the value in the earlier type while one fits,
# so a configuration that holds one records what it recorded before (the
# evaluation manifest's hash stays): retrieval_k took one k before a list.
_RECORDED_NARROW: dict[str, Callable[[Any], Any]] = {
    "evaluation.retrieval_k": lambda ks: ks[0] if len(ks) == 1 else ks,
}


def _resolved(config: Config, path: str, value: Any) -> Any:
    """A setting's value as it takes effect: a role's model id resolved
    through its tier (``Config.model_id``); a widened field's in its earlier
    type while it fits (``_RECORDED_NARROW``)."""
    if path.startswith(_ROLES_PREFIX):
        return config.model_id(ModelRole(path.removeprefix(_ROLES_PREFIX)))
    if (narrow := _RECORDED_NARROW.get(path)) is not None:
        return narrow(value)
    return value


def _upstream_of(stage: PipelineStageType) -> Callable[[Keyed], bool]:
    cutoff = _STAGE_ORDER.index(stage)
    return lambda rule: rule.stage is None or _STAGE_ORDER.index(rule.stage) <= cutoff


def _digest(payload: Any) -> str:
    return compute_hash(
        json.dumps(payload, sort_keys=True, default=str), length=FINGERPRINT_LENGTH
    )


# --- code inputs ---------------------------------------------------------------

# token_rates_digest() of the token-rate tables every record key so far was
# written with: such a key leaves the digest out (token_rates_input), so it
# stays the key it was, and any change to the tables re-keys what they shape.
# Moved with the symbol rate (0.5.0), which changes estimates only of text
# with emoji or other symbols: re-keying every corpus's grounded
# extractions, tree summaries and local vectors for it would re-run model
# calls on text it leaves as it was (the tables before it: b15caea779d1). And
# with the Han letters 々, 〆 and 〇 (0.5.0), priced at the Han rate before
# too, so no estimate changed (the tables before them: 0fbdad946e48).
_TOKEN_RATES_BASELINE = "a0f6f91c89eb"  # pragma: allowlist secret


def token_rates_digest() -> str:
    """Digest of the local token estimate's rate tables
    (``shared.utils.scripts``: each script's letters, spacing and
    characters per token, the Latin, unmeasured and symbol rates, the dense
    ranges), which set lengths no setting shows: an entity-grounding span's
    length, the summary tree's length hint and where a local embedding
    model's input is cut."""
    return _digest(
        {
            "scripts": [
                [
                    script.name,
                    script.spacing.value,
                    script.chars_per_token,
                    script.ranges,
                ]
                for script in SCRIPTS
            ],
            "latin": LATIN_CHARS_PER_TOKEN,
            "unmeasured": UNMEASURED_CHARS_PER_TOKEN,
            "symbols": SYMBOL_CHARS_PER_TOKEN,
            "dense": DENSE_SCRIPT_TOKEN_RANGES,
        }
    )


def token_rates_input() -> dict[str, str]:
    """``{"token_rates": token_rates_digest()}`` for a record key whose
    output the token-rate tables shape, empty under the tables
    ``_TOKEN_RATES_BASELINE`` names. A release that changes a rate decides,
    and its changelog says, which of two it does: leave the baseline, so the
    grounded extractions, the tree summaries and a local embedding model's
    vectors re-key (re-run) under the new tables; or move the baseline to
    the new tables, so every stored key stays as it was, those of text the
    changed rate does shape included (as 0.5.0's symbol rate did)."""
    digest = token_rates_digest()
    return {} if digest == _TOKEN_RATES_BASELINE else {"token_rates": digest}


def prompt_digest(
    config: Config, prompt: Any, slots: dict[str, str] | None = None
) -> str:
    """The digest of ``prompt`` (a ``BasePrompt`` class) as a run under
    ``config`` asks it: its ``custom_prompts`` override where one is set,
    else the built-in template (code), with ``slots`` (its ``inlined_slots``
    by default) filled in, so editing the fixed text a slot renders to
    (``DEFAULT_RELATIONSHIP_TYPES``) re-keys what it shaped, and turning
    fixed text into such a slot does not."""
    from unified_kg_rag.domain.prompts.base import fill_slots

    resolved = prompt.resolve(config.custom_prompts)
    return compute_hash(
        fill_slots(
            resolved.system_prompt_template + "\n" + resolved.human_prompt_template,
            prompt.inlined_slots(config) if slots is None else slots,
        )
    )


_HASH_READ_BYTES = 1 << 20


def _file_digest(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(_HASH_READ_BYTES):
            digest.update(chunk)
    return digest.hexdigest()


def _below(path: Path, root: Path) -> list[str] | None:
    """The components of ``path`` below ``root``, or ``None`` when it is not
    under it as written. String operations: ``Path.relative_to`` cost more
    than the rest of a scan's per-file checks."""
    prefix = _prefix(root)
    text = os.fspath(path)
    if not text.startswith(prefix) or text == prefix:
        return None
    return text[len(prefix) :].split(os.sep)


def _prefix(root: Path) -> str:
    """What every path under ``root`` starts with as written (nothing for
    the current directory, which ``Path`` writes as ``"."``)."""
    text = os.fspath(root)
    return "" if text == "." else text.rstrip(os.sep) + os.sep


def _links_below(root: Path, parts: list[str]) -> bool:
    """Whether a component of ``root`` joined with ``parts`` is a symlink or
    ``..``: only then may the path resolve outside ``root``."""
    current = _prefix(root)
    for part in parts:
        current += part
        if part == ".." or os.path.islink(current):
            return True
        current += os.sep
    return False


def is_excluded_source_path(
    path: Path, root: Path, resolved_root: Path | None = None
) -> bool:
    """Whether a file found under the corpus ``root`` is outside the corpus.

    Any component of its path below ``root`` that starts with ``.`` (a hidden
    file, ``.git``, a hidden directory) or is ``__pycache__`` excludes it, and
    so does a path that resolves outside ``root`` (:func:`leaves_source_root`:
    a symlink to ``/etc/hostname`` is not corpus text). Discovery, the
    document loader and the corpus fingerprint share this rule, so a file is
    parsed exactly when it counts toward the fingerprint. A scan passes
    ``resolved_root`` (``root.resolve()``, once per scan).
    """
    parts = _below(path, root)
    shown = path.parts if parts is None else parts
    return any(
        part.startswith(".") or part == "__pycache__" for part in shown
    ) or leaves_source_root(path, root, resolved_root)


def real_source_path(path: Path, root: Path, resolved_root: Path | None = None) -> Path:
    """``path`` (found under the corpus ``root``) resolved, at the cost of
    one ``lstat`` per component below ``root`` when none is a symlink: then
    it is ``resolved_root`` (``root.resolve()``; a scan resolves it once)
    with the same components. Resolving every file and the root again
    doubled the cost of a corpus scan."""
    parts = _below(path, root)
    if parts is None or _links_below(root, parts):
        return path.resolve()
    return (resolved_root or root.resolve()).joinpath(*parts)


def leaves_source_root(
    path: Path, root: Path, resolved_root: Path | None = None
) -> bool:
    """Whether ``path``, found under the corpus ``root``, resolves outside it
    (a symlink, or one of its directories, leading elsewhere); a symlink to
    another file of the corpus stays in. Only a path with a symlink below
    ``root`` is resolved; ``resolved_root`` as for :func:`real_source_path`."""
    parts = _below(path, root)
    if parts is not None and not _links_below(root, parts):
        return False
    return not path.resolve().is_relative_to(resolved_root or root.resolve())


def corpus_manifest_fingerprint(
    source_directory: str | Path,
    extensions: Iterable[str],
    exclude_directories: Iterable[str | Path] = (),
    file_digest: Callable[[Path], str] = _file_digest,
    listing: FileListing | None = None,
) -> str:
    """Fingerprint the corpus contents under ``source_directory``.

    Every file the pipeline could ingest contributes its path relative to the
    source root, its size, and a SHA-256 of its bytes. Modification times are
    deliberately not used: an S3 sync into a fresh container or a new
    checkout changes them without changing the content, which would turn every
    phase handoff into a cache miss. What cannot be read, a folder or a
    file, contributes its path: the corpus without it is another one than the
    corpus with it.

    Args:
        source_directory: Corpus root.
        extensions: File suffixes the pipeline ingests (case-insensitive).
        exclude_directories: Directories the pipeline writes into (cache,
            parsed-JSON export), skipped so its own output never changes the
            fingerprint mid-run.
        file_digest: A file's SHA-256 (hex); a caller that also needs
            another digest of each file computes both in one read.
        listing: The files below ``source_directory``, when the caller
            listed them (``list_files``); listed here otherwise. A file that
            cannot be read moves from its files to its unread ones.

    Returns:
        A short hex digest; an empty or missing corpus has a fixed digest.

    Raises:
        OSError: ``source_directory`` cannot be read.
    """
    root = Path(source_directory).resolve()
    suffixes = {ext.lower() for ext in extensions}
    excluded = [Path(d).resolve() for d in exclude_directories]
    entries: list[str] = []
    unread: dict[str, str] = {}
    if root.is_dir():
        files, unread = listing or list_files(root, excluded, suffixes)
        failed: set[Path] = set()
        for relative in files:
            path = root / relative
            if path.suffix.lower() not in suffixes or is_excluded_source_path(
                path, root, root
            ):
                continue
            if excluded:
                # Resolved once per file, not once per excluded directory.
                real = real_source_path(path, root, root)
                if any(real.is_relative_to(d) for d in excluded):
                    continue
            name = relative.as_posix()
            try:
                entries.append(f"{name}\t{path.stat().st_size}\t{file_digest(path)}")
            except OSError as e:
                failed.add(relative)
                unread[name] = e.strerror or type(e).__name__
        files[:] = [relative for relative in files if relative not in failed]
    return compute_hash(
        "\n".join([*(f"{name}/" for name in unread), *entries]),
        length=FINGERPRINT_LENGTH,
    )


def seed_corpus_fingerprint(
    corpus_fingerprint: str, seed_digests: Iterable[str] = ()
) -> str:
    """``corpus_fingerprint`` with the seed graphs' content folded in.

    ``seed_digests`` are the converted seeds' digests
    (``SeedConversion.digest``: their shard paths, so their names, and
    texts, so their filters and statements), in configuration order. With
    none it is ``corpus_fingerprint`` itself, so a run without seed graphs
    keeps its keys. A seed read from another location with the same content
    keys alike; an edited seed changes every stage's key.
    """
    digests = list(seed_digests)
    if not digests:
        return corpus_fingerprint
    return compute_hash(
        json.dumps({"corpus": corpus_fingerprint, "seed_graphs": digests}),
        length=FINGERPRINT_LENGTH,
    )


def changes_fingerprint(documents: Iterable[str], deletions: Iterable[str]) -> str:
    """The corpus fingerprint of a run of document changes
    (``DataIngestionPipeline.insert_documents`` / ``delete_documents``): the
    digests of the ``documents`` it is given, in their order, and the ids it
    deletes, as a set.

    Not that of the directory it stages the documents in: that one is
    another at each call and its path is part of the staged files, so a
    retry of an interrupted insertion found none of its stages; and an id to
    delete stages no file, so every deletion of a source scope under one
    pipeline id restored the delta of the first and reported it done.
    """
    return compute_hash(
        json.dumps({"documents": list(documents), "deletions": sorted(set(deletions))}),
        length=FINGERPRINT_LENGTH,
    )


# --- extraction settings -----------------------------------------------------

# Bump when the record's meaning changes in a way its fields do not show (a
# setting removed whose old value shaped the output, say): every recorded
# set of extraction settings then reads as changed.
EXTRACTION_SETTINGS_VERSION = 1
# Values whose JSON is longer than this (prompt overrides, long entity-type
# lists) are recorded by digest, so the record stays small.
_RECORDED_VALUE_MAX_CHARS = 200


def _recorded(value: Any) -> Any:
    text = json.dumps(value, sort_keys=True, default=str)
    if len(text) <= _RECORDED_VALUE_MAX_CHARS:
        return value
    return f"sha256:{compute_hash(text)}"


def extraction_settings(config: Config) -> ExtractionSettings:
    """The settings that shape what a document produces, as a record.

    Every keyed field marked ``per_document`` and in effect, from the model
    knobs through claim extraction: models, prompts, entity types, chunking,
    translation, gleaning, resolution and claims. Not the corpus location,
    the registry or the switches that pick which documents run, and not the
    package version.
    """
    values = _settings(
        config,
        lambda rule: rule.per_document and _upstream_of(_P.CLAIM_EXTRACTION)(rule),
    )
    values.update(_language_input(config))
    return ExtractionSettings(
        version=EXTRACTION_SETTINGS_VERSION,
        values={path: _recorded(value) for path, value in sorted(values.items())},
    )


def _language_input(config: Config) -> dict[str, str]:
    """``{"index_language": ...}`` for a config whose translation settings
    alone do not say the language it is indexed in: translation off with a
    ``target_language`` other than ``source_language``, extracted in the
    target language before #605 and in the source language since. Keyed
    into its extraction settings and stage caches, a namespace extracted
    the earlier way re-extracts (or, where its analyzers differ, stops)
    instead of mixing languages, and a re-run of a pipeline id does not
    resume from target-language stage outputs. Empty for every other
    config, so its keys stay."""
    translation = config.processing.translation
    if translation.enabled or translation.source_language == (
        translation.target_language
    ):
        return {}
    return {"index_language": index_language(config)}


def extraction_fingerprint(config: Config) -> str:
    """Fingerprint of :func:`extraction_settings` (recorded per document)."""
    return extraction_settings(config).fingerprint


_MISSING = object()


def _field_default(path: str) -> Any:
    """The default of the field at ``path`` (a recorded path: see
    ``_RECORDED_AS``), or ``_MISSING``."""
    node: Any = _default_config()
    for name in _CURRENT_PATH.get(path, path).split("."):
        node = getattr(node, name, _MISSING)
        if node is _MISSING:
            return _MISSING
    return node


def _default_value(path: str) -> Any:
    node = _field_default(path)
    if node is _MISSING:
        return _MISSING
    node = _as_extracted(_default_config(), path, node)
    return _recorded(to_jsonable_python(_resolved(_default_config(), path, node)))


@functools.cache
def _default_config() -> Config:
    return Config()


def changed_settings(old: ExtractionSettings, new: ExtractionSettings) -> list[str]:
    """The paths whose value differs between two extraction-settings records.

    Compared field by field. A field only ``new`` records counts as
    unchanged while it holds its default (a field a newer version added,
    whose default keeps the earlier behaviour, or one that came into effect
    at its default); a field only ``old`` records counts as changed while it
    is still a configuration field (it went out of effect) and is ignored
    once removed from the configuration. Records of another
    ``EXTRACTION_SETTINGS_VERSION`` differ as a whole (``["version"]``).
    """
    if old.version != new.version:
        return ["version"]
    changed = []
    for path, value in new.values.items():
        before = old.values.get(path, _MISSING)
        if before is _MISSING:
            before = _default_value(path)
        if before != value:
            changed.append(path)
    for path in old.values.keys() - new.values.keys():
        if _default_value(path) is not _MISSING and _is_extraction_setting(path):
            changed.append(path)
    # Named as configured now (a moved setting is recorded by its old path).
    return sorted(_CURRENT_PATH.get(path, path) for path in changed)


def _is_extraction_setting(path: str) -> bool:
    """Whether ``path`` is keyed as one of the extraction settings (an
    earlier version's record may hold a field keyed otherwise since: the
    description summary settings)."""
    rule = classify(path) or _UNCLASSIFIED
    return (
        isinstance(rule, Keyed)
        and rule.per_document
        and _upstream_of(_P.CLAIM_EXTRACTION)(rule)
    )


# --- unit extraction records -------------------------------------------------

# A text unit's extraction record (``TextUnitExtraction``) is keyed by its
# text, so the settings that only shape the text (chunking, translation) are
# not inputs of it; the language its descriptions are written in is. Bump the
# version when the record format or its parsing rules change.
_RECORD_FORMAT_VERSION = 1


def _summary_settings(config: Config) -> dict[str, Any]:
    """The summary settings (``_SUMMARY_SETTINGS``) in effect, as a unit
    record's fingerprint held them when they were keyed at graph
    extraction."""
    return {
        path: value
        for path, value in _settings(config, lambda rule: True).items()
        if any(path == s or path.startswith(f"{s}.") for s in _SUMMARY_SETTINGS)
    }


@functools.cache
def _summary_key() -> dict[str, Any]:
    """The summary part of every record's fingerprint: :func:`_summary_settings`
    of the default configuration, a constant. A record stored under the
    default summary settings, when they were keyed at graph extraction,
    keeps its key, and no summary setting, nor a tier only the summary model
    reads, asks a unit again. (A document's extraction settings leave them
    out: ``changed_settings`` ignores them in an earlier record.)"""
    return _summary_settings(_default_config())


def unit_record_fingerprint(
    config: Config, *, gleaned: bool, claims: bool = False
) -> str:
    """Fingerprint the settings a text unit's extraction record depends on.

    The model knobs, graph extraction (entity types, limits, grounding,
    confidence threshold), gleaning when the record is ``gleaned``, claim
    extraction for a unit's ``claims`` record, the target language, and the
    prompt templates in effect: the built-in ones (code) as well as
    ``custom_prompts`` overrides, so editing a template re-keys the records
    it shaped (each hashed with its ``inlined_slots`` filled in). The
    extraction store keys a record by this fingerprint and
    the hash of the unit's text
    (``domain.ingestion.contributions.record_key``).
    """
    return _unit_record_fingerprint(config, gleaned, claims, _summary_key())


def _unit_record_fingerprint(
    config: Config, gleaned: bool, claims: bool, summary: dict[str, Any]
) -> str:
    from unified_kg_rag.domain.prompts import (
        ClaimExtractionPrompt,
        GraphExtractionPrompt,
        GraphRefinementPrompt,
    )

    stages = {_P.GRAPH_EXTRACTION}
    prompts: list[Any] = [GraphExtractionPrompt]
    if gleaned:
        stages.add(_P.GLEANING)
        prompts.append(GraphRefinementPrompt)
    if claims:
        stages.add(_P.CLAIM_EXTRACTION)
        prompts.append(ClaimExtractionPrompt)
    settings = _settings(
        config,
        lambda rule: rule.per_document and (rule.stage is None or rule.stage in stages),
    )
    settings.update(summary)
    return _digest(
        {
            "settings": settings,
            "version": _RECORD_FORMAT_VERSION,
            "gleaned": gleaned,
            "claims": claims,
            # The language the prompts ask for (``index_language``); kept
            # under its old name, so a corpus whose index language is its
            # target language keeps its records.
            "target_language": index_language(config),
            "prompts": [prompt_digest(config, prompt) for prompt in prompts],
            # Grounding measures a span by the token-rate tables.
            **(
                token_rates_input()
                if config.processing.graph_extraction.entity_grounding.enabled
                else {}
            ),
        }
    )


# The format of a pre-chunk's boundary record: bump it when the record or the
# way the chunker reads it changes.
_BOUNDARY_FORMAT_VERSION = 1


def chunk_boundary_fingerprint(config: Config) -> str:
    """Fingerprint the settings a pre-chunk's boundary answer depends on.

    The settings of every model call and of chunking (the chunking model
    resolved through its tier, the size range the prompt asks for, the
    length unit), and the boundary prompt (code). The extraction store keys
    the answer by this fingerprint and the hash of the pre-chunk's text
    (``contributions.record_key``), so an unchanged pre-chunk is not sent
    to the model again (a reset, an edited document's untouched part).
    """
    from unified_kg_rag.domain.prompts import TextChunkingPrompt

    settings = _settings(
        config,
        lambda rule: rule.per_document
        and (rule.stage is None or rule.stage is _P.TEXT_CHUNKING),
    )
    return _digest(
        {
            "record": "chunk_boundaries",
            "version": _BOUNDARY_FORMAT_VERSION,
            "settings": settings,
            "prompt": prompt_digest(config, TextChunkingPrompt),
        }
    )


# The format of a reused description summary or community report: bump it
# when the record or the way its stage reads it changes.
_ANSWER_FORMAT_VERSION = 1


# The format of a text unit's translation record: bump it when the record or
# the way the translator reads it changes.
_TRANSLATION_FORMAT_VERSION = 1


def translation_fingerprint(config: Config) -> str:
    """Fingerprint the settings a text unit's translations depend on beside
    its text: the settings of every model call, the translation model
    resolved through its tier, the source language, the languages it is
    translated into and the translation prompt (code, or its
    ``custom_prompts`` override). The extraction store keys a unit's
    translations by it and the hash of the unit's text
    (``contributions.record_key``), so a reset or an edited document's
    untouched text is not translated again, and extraction, which reads the
    translation, reuses its records too.
    """
    from unified_kg_rag.domain.prompts import TextTranslationPrompt

    translation = config.processing.translation
    # The section's languages are keyed below; its switch is on whenever a
    # unit is translated.
    settings = {
        path: value
        for path, value in _settings(
            config,
            lambda rule: rule.per_document
            and (rule.stage is None or rule.stage is _P.TRANSLATION),
        ).items()
        if not path.startswith("processing.translation.")
    }
    return _digest(
        {
            "record": "translation",
            "version": _TRANSLATION_FORMAT_VERSION,
            "settings": settings,
            "source_language": translation.source_language.value,
            "languages": translation.translated_languages,
            "prompt": prompt_digest(config, TextTranslationPrompt),
        }
    )


def _answer_fingerprint(
    config: Config, record: str, role: ModelRole, prompt: Any, section: str | None
) -> str:
    """Fingerprint the settings a corpus-wide model answer depends on beside
    its input text: the settings of every model call, the ``role``'s model
    resolved through its tier, the config ``section`` the stage reads (none
    when the input text holds all of it the answer depends on), the index
    language (``index_language``) and ``prompt`` (code, or its
    ``custom_prompts`` override)."""
    keyed: dict[str, Any] = {}
    if section is not None:
        node: Any = config
        for name in section.split("."):
            node = getattr(node, name)
        keyed["section"] = to_jsonable_python(node)
    return _digest(
        {
            "record": record,
            "version": _ANSWER_FORMAT_VERSION,
            "settings": _settings(
                config, lambda rule: rule.per_document and rule.stage is None
            ),
            "model": to_jsonable_python(config.model_id(role)),
            **keyed,
            "target_language": index_language(config),
            "prompt": prompt_digest(config, prompt),
        }
    )


def description_summary_fingerprint(config: Config) -> str:
    """Fingerprint the settings a description summary depends on beside the
    description (``_answer_fingerprint``). A summarized item records it, so
    a full build reuses a stored summary only when it was made the same way
    (``description_summarizer.reuse_summaries``)."""
    from unified_kg_rag.domain.prompts import DescriptionSummarizationPrompt

    return _answer_fingerprint(
        config,
        "description_summary",
        ModelRole.DESCRIPTION_SUMMARY,
        DescriptionSummarizationPrompt,
        "processing.graph_extraction.description_summarization",
    )


def community_report_fingerprint(config: Config) -> str:
    """Fingerprint the settings a community report depends on beside its
    input (``_answer_fingerprint``). The extraction store keys the report's
    answer by it and the input's text, so a full build that packs a
    community's input again does not ask the model again (a reset of an
    unchanged corpus). Not ``report_generation``: the input as packed
    reflects its packing budgets, and holds the report length the prompt
    asks for, so a budget change re-asks only the reports whose input it
    changed."""
    from unified_kg_rag.domain.prompts import CommunityReportPrompt

    return _answer_fingerprint(
        config,
        "community_report",
        ModelRole.COMMUNITY_REPORT,
        CommunityReportPrompt,
        None,
    )


# The corpus-wide model answers a full build writes for every item and an
# incremental run for its delta's alone (their names in _answer_fingerprint).
COMMUNITY_REPORT_ANSWERS = "community_report"
DESCRIPTION_SUMMARY_ANSWERS = "description_summary"
# The communities themselves: clustered over the whole graph by a full build,
# over its delta by an incremental run.
COMMUNITY_SETTINGS = "communities"


def community_settings_fingerprint(config: Config) -> str:
    """Fingerprint the settings the communities are clustered and their
    reports' inputs packed under: the keyed settings in effect that
    ``CONFIG_KEYING`` assigns to the community detection stage
    (``graph.community_detection``: the clustering, the hierarchy, the
    report packing budgets), but the report answers' own model and prompts,
    which ``community_report_fingerprint`` keys. A full build records it
    (``corpus_answer_fingerprints``): an incremental run clusters its delta
    under the configuration's settings beside the stored communities, so
    ``rebuild_due`` names settings changed since. A field added to the
    section is covered by the table's own classification."""
    return _digest(
        {
            "record": COMMUNITY_SETTINGS,
            "settings": {
                path: value
                for path, value in _settings(
                    config, lambda rule: rule.stage is _P.COMMUNITY_DETECTION
                ).items()
                if not path.startswith(("custom_prompts.", _ROLES_PREFIX))
            },
        }
    )


def report_settings_fingerprint(config: Config) -> str:
    """Fingerprint the settings of the community detection stage, which
    writes the community reports: those of its communities
    (``community_settings_fingerprint``) and of their reports' answers
    (``community_report_fingerprint``: the report prompts and model, and the
    settings of every model call). A FAILED record holds it when only that
    stage counted a failure in the run (``attempts.same_failure``). None of
    the stage's own settings is an extraction setting: a change of one
    re-extracts no document."""
    return _digest(
        {
            "record": "report_settings",
            COMMUNITY_SETTINGS: community_settings_fingerprint(config),
            COMMUNITY_REPORT_ANSWERS: community_report_fingerprint(config),
        }
    )


def corpus_answer_fingerprints(
    config: Config, building: Collection[IndexArtifact]
) -> dict[str, str | None]:
    """The settings fingerprints of the corpus-wide artifacts a run of
    ``config`` building ``building`` writes: its communities'
    (``community_settings_fingerprint``; None without ``COMMUNITIES``), its
    community reports' (``community_report_fingerprint``; None without
    ``COMMUNITY_REPORTS``) and its description summaries'
    (``description_summary_fingerprint``; None without entities or with
    summarization off). An incremental run
    writes them for its delta alone and reuses a stored summary whatever
    it was made with, so the build record keeps its full build's
    (``IndexBuildRecord.answer_fingerprints``) and ``rebuild_due`` tells a
    configuration that would write them otherwise."""
    summarizes = (
        IndexArtifact.ENTITIES in building
        and config.processing.graph_extraction.description_summarization.enabled
    )
    return {
        COMMUNITY_SETTINGS: (
            community_settings_fingerprint(config)
            if IndexArtifact.COMMUNITIES in building
            else None
        ),
        COMMUNITY_REPORT_ANSWERS: (
            community_report_fingerprint(config)
            if IndexArtifact.COMMUNITY_REPORTS in building
            else None
        ),
        DESCRIPTION_SUMMARY_ANSWERS: (
            description_summary_fingerprint(config) if summarizes else None
        ),
    }


def unbuilt_record_prefixes(
    config: Config, building: Collection[IndexArtifact]
) -> list[str]:
    """The key prefixes (a fingerprint and the ``:`` of
    ``contributions.record_key``) of the extraction records of the kinds a
    run that builds ``building`` does not produce, under the settings
    ``config`` would store them with: community-report answers without
    ``COMMUNITY_REPORTS``, claim records (gleaned or not, with claims on)
    without ``CLAIMS``. A full build keeps the records under them, so a run
    that builds the artifact again reuses them."""
    fingerprints: list[str] = []
    if IndexArtifact.COMMUNITY_REPORTS not in building:
        fingerprints.append(community_report_fingerprint(config))
    if IndexArtifact.CLAIMS not in building:
        # The claim section, its switch included, keys a claim record.
        claims_on = config.updated({"processing.claim_extraction.enabled": True})
        fingerprints.extend(
            unit_record_fingerprint(claims_on, gleaned=gleaned, claims=True)
            for gleaned in (False, True)
        )
    return [f"{fingerprint}:" for fingerprint in fingerprints]


def index_language(config: Config) -> str:
    """The language (its code) the corpus is indexed in: the target
    language when translation runs, the source language otherwise (the
    corpus is indexed as written).

    The one rule every component follows: text units are embedded and
    searched in it, extraction, gleaning, claims, description summaries,
    community reports and the summary tree are written in it, the graph
    indexes' text fields are analyzed for it, and a query without a
    requested language is processed into it."""
    translation = config.processing.translation
    language = (
        translation.target_language
        if translation.enabled
        else translation.source_language
    )
    return language.value


def tree_summary_fingerprint(config: Config) -> str:
    """Fingerprint the settings one summary of the summary tree depends on
    beside its children's texts: every model call's settings, the
    ``summary_tree`` role's model, the summary length, the index language
    and ``TreeSummaryPrompt`` (code, or its ``custom_prompts`` override). A
    node records the digest of its input under it (``input_key``), so a
    rebuild reuses a summary only when it was made the same way."""
    from unified_kg_rag.domain.prompts import TreeSummaryPrompt

    return _digest(
        {
            "record": "tree_summary",
            "version": _ANSWER_FORMAT_VERSION,
            "settings": _settings(
                config, lambda rule: rule.per_document and rule.stage is None
            ),
            "model": to_jsonable_python(config.model_id(ModelRole.SUMMARY_TREE)),
            "max_summary_tokens": config.indexing.summary_tree.max_summary_tokens,
            # 2: the length hint follows the token counter and an over-long
            # summary is cut at a sentence end (summaries of 1 were mostly
            # cut mid-sentence).
            "length": 2,
            "language": index_language(config),
            "prompt": prompt_digest(config, TreeSummaryPrompt),
            # The length hint is counted by the token-rate tables.
            **token_rates_input(),
        }
    )


def summary_tree_fingerprint(config: Config) -> str:
    """Fingerprint what a summary tree is built with beside its leaves: the
    tree settings, the summaries' (``tree_summary_fingerprint``) and the
    embedding model and dimension. The build record keeps it, so a run
    whose fingerprint and leaf set are the stored ones builds nothing."""
    tree = config.indexing.summary_tree.model_dump(
        mode="json", exclude={"refresh", "max_leaves_in_memory"}
    )
    return _digest(
        {
            "record": "summary_tree",
            "tree": tree,
            "summaries": tree_summary_fingerprint(config),
            "embedding": [
                to_jsonable_python(config.embedding_model_id),
                config.models.embedding.dimension,
            ],
        }
    )


# --- stage cache keys --------------------------------------------------------

# The format of a stage's cached output: bump it when the code that derives
# a stage's output changes what it holds within one package version (the
# name keys entity ids hash, a parsing rule), so a run resumed across the
# change finds no stage-cache entry. (Built-in prompts are keyed below.)
# 2: entity keys drop every quote mark and dense-script middle dot, read every
# dash as a space and compact keys strip more legal forms.
# 3: entity keys keep a leading minus sign, fold apostrophe stand-ins,
# invisible characters and Korean's "ㆍ"; legal forms are read as written;
# claims keep the suspected status.
# 4: every corpus document carries its path filters (file, folder).
# 5: a parsed file's metadata sets no key ingestion sets (the converter moves
# RESERVED_METADATA_KEYS under ignored_metadata): a parse cached before can
# hold such keys.
_STAGE_FORMAT_VERSION = 5


@functools.cache
def _stage_prompt_classes() -> tuple[tuple[str, Any, str, Keyed], ...]:
    """``(name, prompt class, override path, its rule)`` of every prompt a
    stage asks: those whose ``custom_prompts`` override keys a stage
    (``CONFIG_KEYING``)."""
    from unified_kg_rag.domain import prompts

    found: list[tuple[str, Any, str, Keyed]] = []
    for name in sorted(prompts.__all__):
        prompt = getattr(prompts, name)
        key = getattr(prompt, "prompt_key", None)
        path = f"custom_prompts.{key}_system"
        rule = CONFIG_KEYING.get(path) if key else None
        if isinstance(rule, Keyed) and rule.stage is not None:
            found.append((name, prompt, path, rule))
    return tuple(found)


def _stage_prompts(config: Config, stage_type: PipelineStageType) -> dict[str, str]:
    """``{prompt class: prompt_digest}`` of every prompt in effect that
    ``stage_type`` or an upstream stage asks: a dev build shares its package
    version with the build before, so an edited prompt re-keys the stages
    whose output it shapes. A prompt counts while its stage runs, as its
    override does (``IN_EFFECT_WHEN``: with claims off, not the claim
    prompt), and as the run asks it (an override in place of the built-in
    template), its slots filled with the fixed text they render to
    (``code_slots``: the schema they render otherwise is keyed as settings,
    and may not be loaded yet)."""
    upstream = _upstream_of(stage_type)
    return {
        name: prompt_digest(config, prompt, prompt.code_slots())
        for name, prompt, path, rule in _stage_prompt_classes()
        if upstream(rule) and _in_effect(config, path, False)
    }


def builtin_extraction_prompts(config: Config) -> dict[str, str]:
    """``{prompt class: digest of its built-in template}`` of every prompt
    in effect that the stages up to claim extraction ask (chunking,
    translation, extraction, gleaning, claims) and that ``config`` does not
    override. A document's extraction settings key the overrides but not
    the built-in templates (code): a release that edits one extracts the
    changed documents with it and keeps what the earlier template extracted
    of the others, so the full build records these
    (``IndexBuildRecord.extraction_prompts``) and ``rebuild_due`` names a
    template changed since."""
    upstream = _upstream_of(_P.CLAIM_EXTRACTION)
    built_in = config.model_copy(update={"custom_prompts": None})
    return {
        name: prompt_digest(built_in, prompt, prompt.code_slots())
        for name, prompt, path, rule in _stage_prompt_classes()
        if rule.per_document
        and upstream(rule)
        and _in_effect(config, path, False)
        and prompt.resolve(config.custom_prompts) == prompt.resolve(None)
    }


def stage_input_fingerprint(
    config: Config,
    stage_type: PipelineStageType,
    corpus_fingerprint: str | None = None,
) -> str:
    """Fingerprint the inputs that determine ``stage_type``'s output.

    The keyed settings in effect of the stage and every upstream stage
    (``CONFIG_KEYING``), the prompts in effect they ask
    (:func:`_stage_prompts`), the package version and stage format
    (``_STAGE_FORMAT_VERSION``), and the corpus.

    Args:
        config: The active framework configuration.
        stage_type: Ingestion stage whose inputs are being fingerprinted.
        corpus_fingerprint: :func:`corpus_manifest_fingerprint` of the run's
            source corpus. Every stage consumes the corpus (directly or through
            its predecessors), so it is folded into every key. ``None`` leaves
            the key a function of the configuration only.

    Returns:
        A short hex digest, identical for two equal configurations and
        different as soon as any output-determining input changes.

    Raises:
        ConfigurationError: The indexing stage's key, with a schema source
            not loaded into the inline keys yet (its IRIs key the stage).

    Example:
        >>> fp = stage_input_fingerprint(Config(), PipelineStageType.TEXT_CHUNKING)
        >>> len(fp)
        12
    """
    payload: dict[str, Any] = {
        "settings": _settings(config, _upstream_of(stage_type)),
        "package_version": __version__,
        "format": _STAGE_FORMAT_VERSION,
        "prompts": _stage_prompts(config, stage_type),
        "corpus_manifest": corpus_fingerprint,
    }
    if _STAGE_ORDER.index(stage_type) >= _STAGE_ORDER.index(_P.TRANSLATION):
        payload.update(_language_input(config))
    if stage_type is _P.INDEXING and (iris := _schema_iris(config)):
        payload["schema_iris"] = iris
    return _digest(payload)


def _schema_iris(config: Config) -> list[list[str]]:
    """``[kind, type key, iri]`` of each IRI indexing writes: what indexing
    alone reads of the schema (its labels and mode are keyed already)."""
    schema = config.processing.graph_extraction.extraction_schema()
    if schema.mode == "off":
        return []
    return [
        [kind, schema_key(spec.label), spec.iri]
        for kind, specs in (
            ("entity", schema.entity_types),
            ("relationship", schema.relationship_types),
        )
        for spec in specs
        if spec.iri
    ]


def stage_cache_key(
    config: Config,
    stage_type: PipelineStageType,
    context_attr: str,
    corpus_fingerprint: str | None = None,
) -> str:
    """Build the cache key for one stage output.

    Args:
        config: The active framework configuration.
        stage_type: Ingestion stage that produces (or produced) the output.
        context_attr: ``PipelineContext`` attribute holding the output, e.g.
            "documents" or "resolved_entities".
        corpus_fingerprint: The run's corpus manifest fingerprint (see
            :func:`stage_input_fingerprint`).

    Returns:
        The context attribute suffixed with the stage's input fingerprint, so a
        configuration change reads as a cache miss instead of a stale hit.

    Example:
        >>> key = stage_cache_key(
        ...     Config(), PipelineStageType.DOCUMENT_LOADING, "documents"
        ... )
        >>> key.startswith("documents-")
        True
    """
    fingerprint = stage_input_fingerprint(config, stage_type, corpus_fingerprint)
    return f"{context_attr}-{fingerprint}"


def loading_key(
    config: Config, corpus_fingerprint: str | None = None, *, reset: bool | None = None
) -> str:
    """The document_loading output's key (:func:`stage_cache_key`), with
    ``indexing.reset`` taken as ``reset`` when given.

    Example:
        >>> config = Config()
        >>> loading_key(config) == stage_cache_key(
        ...     config, PipelineStageType.DOCUMENT_LOADING, "documents"
        ... )
        True
        >>> loading_key(config, reset=True) == loading_key(config)
        False
    """
    if reset is not None and reset != config.indexing.reset:
        config = config.model_copy(
            update={"indexing": config.indexing.model_copy(update={"reset": reset})}
        )
    return stage_cache_key(
        config, PipelineStageType.DOCUMENT_LOADING, "documents", corpus_fingerprint
    )


def loading_settings_key(config: Config) -> str:
    """The document_loading output's key without the corpus and without
    ``indexing.reset``: what a run's loading settings are, for telling a
    later run's changed documents from changed settings.

    A reset is a run's way of loading (every document instead of the
    delta), not a setting the documents loaded after it depend on: with it
    in the key, the plain run after a ``--reset`` (or after the rebuild a
    methodology added to ``indexing.methodologies`` makes) read as a
    changed setting.

    Example:
        >>> config = Config()
        >>> plain = loading_settings_key(config)
        >>> config.indexing.reset = True
        >>> loading_settings_key(config) == plain
        True
    """
    return loading_key(config, reset=False)
