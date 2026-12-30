# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0
"""The ``processing`` section: parsing, chunking, translation and extraction."""

import codecs
from collections.abc import Callable
from pathlib import Path
from typing import Any

from pydantic import (
    Field,
    ValidationError,
    ValidationInfo,
    field_validator,
    model_validator,
)

from unified_kg_rag.domain.languages import PROFILES, LanguageCode
from unified_kg_rag.domain.models.evidence import ESSENTIAL, evidence
from unified_kg_rag.domain.models.namespace import deprecated_namespace_warning
from unified_kg_rag.shared.utils.deprecation import warn_deprecated

from ..retrieval import (
    validate_safe_name,
)
from ..schema import (
    EntityTypeField,
    EntityTypeItem,
    ExtractionSchema,
    RelationshipPatternField,
    RelationshipTypeField,
    SchemaMode,
    relationship_pattern,
    relationship_type_spec,
)
from ._common import ChunkingStrategy, ChunkLengthUnit, ConfigSection, ResolutionMethod
from ._seed import SeedGraphConfig

# The codes with a language profile, as the field descriptions name them.
_PROFILED_CODES = ", ".join(sorted(code.value for code in PROFILES))


class DocumentParsingConfig(ConfigSection):
    # namespace set in code is checked too (see IndexingConfig).

    source_directory: str | Path = Field(
        default="source",
        description=(
            "Directory to load documents from, for library "
            "callers (null = the default). run-ingestion requires "
            "--source-directory (or UKR_SOURCE_DIRECTORY) "
            "instead."
        ),
    )
    target_directory: str | Path | None = Field(
        default=None,
        description=(
            "Directory to export each parsed document to for inspection, as "
            "<path>.json by its path in the source directory (a/notes.txt -> "
            "a/notes.txt.json) (run-ingestion --output-directory). null = no "
            "export. Must not be the source directory."
        ),
    )
    namespace: str | None = Field(
        default=None,
        description=(
            "Namespace the run writes: every OpenSearch index and Neptune "
            "label is named <prefix>-<namespace>. null = 'default'. run-rag, "
            "run-eval and a RAGInput without a namespace query it too unless "
            "--namespace (RAGInput.namespace in Python) names another. "
            "run-ingestion --namespace sets it for one run. Lowercase "
            "letters, digits, '-' and '_'. Was index_value (deprecated)."
        ),
        json_schema_extra=ESSENTIAL,
    )
    source_scope: str | None = Field(
        default=None,
        description=(
            "Identity of the corpus source for incremental indexing: a run only "
            "treats registry documents of its own namespace AND source scope "
            "as deleted. None = the resolved source directory. Set it when the "
            "local directory is a staging copy, e.g. the S3 URI a container "
            "syncs from (env UKR__PROCESSING__DOCUMENT_PARSING__SOURCE_SCOPE). "
            "Document and text-unit ids derive from it, so set it for ids that "
            "are reproducible across paths and machines."
        ),
    )

    encoding: str | None = Field(
        default=None,
        description=(
            "Encoding of the text formats (.txt, .md, .csv, .json, .html) "
            "that do not decode as UTF-8, e.g. cp1252 or cp949. null = "
            "detect it per file (what an HTML or XML head declares, else by "
            "script, and for the Latin, Greek and Cyrillic scripts by the "
            "alphabets of their languages); a file whose encoding is not detected (a binary file "
            "with a text suffix) fails to parse and counts as failed. Set it "
            "when detection picks a neighbouring encoding (it can for a file "
            "of a few words, or in an old DOS or Mac page): setting or "
            "changing it parses the files that are not UTF-8 again in the "
            "next incremental run. A UTF-8 file is read as UTF-8 either way "
            "and is not parsed again."
        ),
    )

    @field_validator("encoding")
    @classmethod
    def _check_encoding(cls, value: str | None) -> str | None:
        # An unknown codec name fails at config load, not on the first
        # non-UTF-8 file after the run started.
        if value is None:
            return value
        try:
            return codecs.lookup(value).name
        except LookupError:
            raise ValueError(f"unknown encoding '{value}'") from None

    @field_validator("source_directory", mode="before")
    @classmethod
    def _unset_source_directory(cls, value: Any) -> Any:
        # The 0.2.3 template left the key empty (null); run-ingestion takes
        # the directory from its flag, so null reads as unset.
        if value is None:
            return cls.model_fields["source_directory"].default
        return value

    @field_validator("namespace")
    @classmethod
    def _check_namespace(cls, value: str | None) -> str | None:
        # Part of every index name: fail at config load, not at indexing
        # after the extraction was paid for.
        return value if value is None else validate_safe_name(value, "namespace")

    @property
    def index_value(self) -> str | None:
        """Deprecated (a ``DeprecationWarning``): read ``namespace``."""
        warn_deprecated(deprecated_namespace_warning("index_value"))
        return self.namespace

    @index_value.setter
    def index_value(self, value: str | None) -> None:
        warn_deprecated(deprecated_namespace_warning("index_value"))
        self.namespace = value


class ChunkingConfig(ConfigSection):
    # Settings set in code are checked too: a string length_unit would pick
    # the character splitter while the cache key reads tokens.

    chunker_type: ChunkingStrategy = Field(
        default=ChunkingStrategy.INTELLIGENT,
        description=(
            "intelligent lets the chunking model pick semantic boundaries (one"
            " fast LLM call per pre-chunk); simple splits by size with no LLM "
            "call."
        ),
        json_schema_extra=ESSENTIAL,
    )
    length_unit: ChunkLengthUnit = Field(
        default=ChunkLengthUnit.TOKENS,
        description=(
            "What the six chunk size settings below count. tokens (default) "
            "counts a local token estimate (a Han/Hangul/Kana character ~1 "
            "token; Thai, Indic, Southeast Asian, Caucasian and the other "
            "scripts the estimate rates at their measured rates, Bengali or "
            "Tamil ~0.75 characters per token, see Defaults and evidence, "
            "Token estimate; other text ~4 characters per token; at least one "
            "per word; no model call), so one setting keeps chunks inside the "
            "embedding and reranker token limits in any language: English "
            "chunks as with the character sizes four times as large, while "
            "Korean, Japanese and Chinese chunks hold about a third of the "
            "text they held at those. chars counts characters; set the sizes "
            "in characters with it (e.g. min 1000, max 8000, overlap 500, "
            "fallback 4800, pre-chunk 50000 and its overlap 500). Switching "
            "re-chunks and re-extracts the corpus."
        ),
        json_schema_extra=ESSENTIAL,
    )
    min_chunk_size: int = Field(
        default=250,
        ge=1,
        description=(
            "Minimum chunk size (length_unit, tokens by default); shorter "
            "pieces are merged into a neighbour. Default 250 (~1,000 English "
            "characters) keeps headings and short trailing paragraphs from "
            "becoming chunks of their own."
        ),
        json_schema_extra={**evidence("unmeasured"), **ESSENTIAL},
    )
    max_chunk_size: int = Field(
        default=2000,
        ge=1,
        description=(
            "Maximum chunk size (length_unit, tokens by default). Every "
            "chunk is embedded whole and reranked as one document, so it "
            "must fit the embedding model's input (Titan Text Embeddings V2: "
            "8,192 tokens) and the reranker's per-document limit (Cohere "
            "Rerank 3.5: 4,096 tokens), or its tail is never embedded or "
            "reranked. With length_unit: chars, English averages ~4 "
            "characters per token and a Han/Hangul/Kana character ~1, so "
            "size CJK corpora by their characters."
        ),
        json_schema_extra={**evidence("unmeasured"), **ESSENTIAL},
    )
    chunk_overlap: int = Field(
        default=125,
        ge=0,
        description=(
            "Overlap between consecutive chunks the size-based splitter cuts "
            "(the simple chunker, and the intelligent chunker's size "
            "fallbacks), in length_unit (tokens by default). The "
            "intelligent chunker's model-chosen boundaries cut between lines "
            "and share no text."
        ),
        json_schema_extra={
            **evidence(
                "deviation", "MS GraphRAG's and LightRAG's chunk overlap, 100 tokens"
            ),
            **ESSENTIAL,
        },
    )
    pre_chunk_size: int = Field(
        default=12500,
        ge=1,
        description=(
            "Pre-chunk size (length_unit, tokens by default): the window "
            "the intelligent chunker's "
            "LLM picks boundaries in. Not embedded itself (its chunks are capped "
            "by max_chunk_size), so it is sized for the chunking model's prompt."
        ),
        json_schema_extra=evidence("operational"),
    )
    pre_chunk_overlap: int = Field(
        default=125,
        ge=0,
        description="Pre-chunk overlap (length_unit, tokens by default)",
        json_schema_extra=evidence("operational"),
    )
    fallback_chunk_size: int = Field(
        default=1200,
        ge=1,
        description=(
            "Target chunk size for the size-based splitter (the simple "
            "chunker, and intelligent chunking when the LLM fails or a chunk "
            "exceeds max_chunk_size). It splits at paragraphs, then lines, "
            "then after CJK sentence terminators, then after a sentence's "
            "'.', '!', '?' or '…' before a space, then spaces "
            "(length_unit, tokens by default). 1,200 tokens (~4,800 English "
            "characters) is the default chunk size of MS GraphRAG and "
            "LightRAG."
        ),
        json_schema_extra=evidence(
            "upstream", "MS GraphRAG's and LightRAG's chunk size, 1200 tokens"
        ),
    )
    max_marker_miss_rate: float = Field(
        default=0.1,
        ge=0.0,
        le=1.0,
        description="Maximum allowed boundary marker miss rate",
        json_schema_extra=evidence("operational"),
    )

    @model_validator(mode="after")
    def validate_chunk_sizes(self, info: ValidationInfo) -> "ChunkingConfig":
        if info.field_name in type(self).model_fields:
            # An assignment (one field at a time): the sizes are checked
            # together where they are given together, so code can set
            # several in any order. Validated as a nested section, the
            # field name is the parent's (``chunking``) and the sizes are
            # checked.
            return self
        if self.min_chunk_size >= self.max_chunk_size:
            raise ValueError("min_chunk_size must be less than max_chunk_size")
        if self.chunk_overlap >= self.min_chunk_size:
            raise ValueError("chunk_overlap must be less than min_chunk_size")
        if self.chunk_overlap >= self.fallback_chunk_size:
            # The size-based splitter overlaps its chunks by chunk_overlap.
            raise ValueError("chunk_overlap must be less than fallback_chunk_size")
        if self.pre_chunk_overlap >= self.pre_chunk_size:
            raise ValueError("pre_chunk_overlap must be less than pre_chunk_size")
        return self


# The chunk sizes processing.chunking.length_unit counts.
_CHUNK_SIZE_FIELDS = (
    "min_chunk_size",
    "max_chunk_size",
    "chunk_overlap",
    "pre_chunk_size",
    "pre_chunk_overlap",
    "fallback_chunk_size",
)


class TranslationConfig(ConfigSection):
    # An assigned code ("ko") is checked and read as its LanguageCode, as a
    # loaded one is: the index language (cache_keys.index_language) reads
    # its value.

    enabled: bool = Field(
        default=True,
        description=(
            "Run the translation stage. It is skipped at no cost when "
            "source_language equals target_language and there are no "
            "additional_target_languages."
        ),
    )
    source_language: LanguageCode = Field(
        default=LanguageCode.EN,
        description="Predominant source language of the corpus: a code with a "
        f"language profile ({_PROFILED_CODES}) or another BCP-47 language code, which gets the defaults of a "
        "language without one (OpenSearch's built-in analyzer of it, else the "
        "default_analyzer; English declines; one WARNING). Selects the "
        "OpenSearch analyzer of the original chunk text and drives the "
        "same-language no-op skip; translation itself is content-driven. With "
        "translation disabled the corpus is indexed in it: extraction, "
        "descriptions, claims, community reports and the summary tree are "
        "written in it, the graph indexes are analyzed for it, and a query "
        "without a requested language is processed into it.",
        json_schema_extra=ESSENTIAL,
    )
    target_language: LanguageCode = Field(
        default=LanguageCode.EN,
        description=(
            "Language the corpus is translated into. When translation runs, "
            "the corpus is indexed in it: extraction, embeddings and the "
            "answer context use it, and descriptions, claims, community "
            "reports and the summary tree are written in it (with "
            "translation disabled, source_language takes this role)."
        ),
        json_schema_extra=ESSENTIAL,
    )
    additional_target_languages: list[LanguageCode] | None = Field(
        default=None,
        description=(
            "Extra languages to translate into. Each is indexed in its own "
            "translated_text_<language> field with that language's analyzer "
            "and searched lexically (useful with a per-query "
            "RAGInput.target_language); extraction, embeddings and the answer "
            "context use target_language only. Each language is one more LLM "
            "call per chunk."
        ),
    )

    @property
    def translated_languages(self) -> list[str]:
        """Language codes with a translated text field: target first, no repeats."""
        languages = [self.target_language, *(self.additional_target_languages or [])]
        return list(dict.fromkeys(language.value for language in languages))

    @property
    def is_noop(self) -> bool:
        """True when translation would do nothing useful (same-language skip)."""
        return (
            self.source_language == self.target_language
            and not self.additional_target_languages
        )


class DescriptionSummarizationConfig(ConfigSection):
    """LLM re-summarization of merged entity/relationship descriptions.

    Without this, merging an entity that appears in many chunks simply
    concatenates every chunk's description, so a popular entity's description
    grows unbounded — bloating prompts/embeddings and degrading quality. After
    merge, any description over the token budget is re-summarized by a cheap
    LLM into one coherent, deduplicated text; items below the threshold skip
    the LLM entirely. A cost variant of MS GraphRAG ``summarize_descriptions``
    (every item with more than one description) and LightRAG
    ``_handle_entity_relation_summary`` (also at ``force_llm_summary_on_merge``
    fragments), not parity: only the token budget triggers it.
    """

    enabled: bool = Field(
        default=True,
        description=(
            "Re-summarize merged descriptions longer than "
            "force_summary_threshold_tokens with an LLM (a cost variant of MS "
            "GraphRAG and LightRAG, which also summarize short merges). Off, "
            "descriptions are only concatenated and grow without bound for "
            "frequently mentioned entities."
        ),
    )
    force_summary_threshold_tokens: int = Field(
        default=600,
        ge=1,
        description="Re-summarize a merged description only when its estimated "
        "token count exceeds this threshold. Descriptions at or below it are left "
        "as-is, so cheap entities never incur an LLM call.",
        json_schema_extra=evidence("unmeasured"),
    )
    max_summary_tokens: int = Field(
        default=256,
        ge=1,
        description="Target length (in tokens) of the produced summary; injected "
        "into the summarization prompt as the budget.",
        json_schema_extra=evidence(
            "deviation", "MS GraphRAG's summarize_descriptions max_length: 500"
        ),
    )


class EntityGroundingConfig(ConfigSection):
    """Provenance grounding for extracted entities.

    The extraction prompt asks the model to emit a verbatim ``source_text`` span
    for every entity. When enabled, an entity whose evidence span does not occur
    in its source chunk (verbatim or by token overlap) is treated as a
    hallucination — the model invented it from domain priors rather than the
    document — and is either dropped or confidence-penalized. OFF by default:
    it relies on the model emitting spans and is conservative, but turning it on
    is the defense against corpus-absent entities polluting the index.
    """

    enabled: bool = Field(
        default=False,
        description=(
            "Hallucination guard: drop (or, with action 'penalize', "
            "down-weight) entities and relationships whose verbatim "
            "source_text span is not found in their chunk. Punctuation is "
            "ignored and Han/Hangul/Kana spans are compared by character "
            "bigrams, so a changed Korean particle still counts as present. It"
            " applies to gleaning additions too. Requires an extraction model "
            "that emits a source_text span per item."
        ),
    )
    action: str = Field(
        default="drop",
        pattern="^(drop|penalize)$",
        description="What to do with an ungrounded entity: 'drop' removes it; "
        "'penalize' multiplies its confidence by penalty_factor so the "
        "confidence threshold can filter it without hard deletion. An "
        "ungrounded relationship is likewise dropped, or kept at its weight "
        "times penalty_factor; 'penalize' still drops one naming an entity its "
        "chunk did not extract, which it would otherwise make cite the chunk. "
        "Gleaning additions follow the same action.",
    )
    penalty_factor: float = Field(
        default=0.5,
        ge=0.0,
        le=1.0,
        description="Confidence multiplier applied to ungrounded entities when "
        "action='penalize'.",
        json_schema_extra=evidence("unmeasured"),
    )
    min_span_tokens: int = Field(
        default=4,
        ge=1,
        description="Evidence spans shorter than this (after normalization) are "
        "treated as grounded — too short to judge, so the gate never deletes "
        "short legitimate names on weak signal. A Han/Hangul/Kana character "
        "counts as one token.",
        json_schema_extra=evidence("unmeasured"),
    )
    min_overlap_ratio: float = Field(
        default=0.6,
        ge=0.0,
        le=1.0,
        description="When the span is not a verbatim substring, the fraction of "
        "its tokens that must appear in the chunk to still count as grounded "
        "(handles light paraphrase / whitespace edits).",
        json_schema_extra=evidence("unmeasured"),
    )


INLINE_SCHEMA_SOURCE = "inline"


class SchemaSourceConfig(ConfigSection):
    """Where the extraction schema comes from: the inline keys, or a
    registered schema source that fills them at start-up."""

    kind: str = Field(
        default=INLINE_SCHEMA_SOURCE,
        pattern=r"^[a-z][a-z0-9_]*$",
        description=(
            "'inline' (default): the schema is the entity_types, "
            "relationship_types and relationship_patterns keys. Another kind "
            "names a registered schema source ('file': a YAML or JSON file of "
            "those keys; 'owl': an OWL or RDFS ontology, with the ontology "
            "extra) loaded once at start-up into those keys; the loaded "
            "content, not its location, keys the extraction caches. A file "
            "that sets entity_types replaces the config's, which must then "
            "be left unset."
        ),
    )
    path: str | None = Field(
        default=None,
        description=(
            "Location the schema source reads. For 'file', a local file "
            "path or an S3 object (s3://bucket/key.yaml); for 'owl', a local "
            "file or directory, an S3 object, or an S3 prefix read as a "
            "directory (s3://bucket/prefix/, the trailing '/' required). A "
            "local path may be written as a file:// URL. S3 is read with the run's AWS session "
            "(s3:GetObject, and s3:ListBucket for a prefix). A relative path "
            "is resolved against the config file's directory (the working "
            "directory without one); an HTTP location needs a source "
            "registered for it, which receives a URL as written. Logs and "
            "errors show it without userinfo, query or fragment. Must be "
            "unset for 'inline'."
        ),
    )
    options: dict[str, Any] = Field(
        default_factory=dict,
        description=(
            "Settings of the registered source, read by its loader ('file' "
            "takes none; 'owl' takes what is selected, how it is labelled and "
            "the caps). Not keyed: the schema the source loads is. Must be "
            "empty for 'inline'."
        ),
    )
    secret_arn: str | None = Field(
        default=None,
        pattern=r"^arn:aws[a-z-]*:secretsmanager:",
        description=(
            "ARN of a Secrets Manager secret holding the credentials a "
            "registered source reads at load time ('file' and 'owl' take "
            "none). Never logged. Must be unset for 'inline'."
        ),
    )

    @model_validator(mode="after")
    def _check_path(self) -> "SchemaSourceConfig":
        if self.kind == INLINE_SCHEMA_SOURCE:
            given = [
                name
                for name, value in (
                    ("path", self.path),
                    ("options", self.options or None),
                    ("secret_arn", self.secret_arn),
                )
                if value is not None
            ]
            if given:
                raise ValueError(
                    f"{', '.join(f'schema_source.{name}' for name in given)} "
                    f"{'is' if len(given) == 1 else 'are'} set but "
                    "schema_source.kind is 'inline'; set the kind of the "
                    "source that reads it"
                )
        return self


class GraphExtractionConfig(ConfigSection):

    max_entities_per_chunk: int = Field(
        default=50,
        ge=1,
        description=(
            "Most entities the extraction prompt asks for "
            "per text chunk; it also sizes the extraction "
            "call's output-token floor."
        ),
        json_schema_extra=evidence("unmeasured"),
    )
    max_relationships_per_chunk: int = Field(
        default=50,
        ge=1,
        description="Maximum relationships per text chunk",
        json_schema_extra=evidence("unmeasured"),
    )
    entity_confidence_threshold: float = Field(
        default=0.0,
        ge=0.0,
        le=1.0,
        description=(
            "Drop an entity from each chunk that scored it below this "
            "confidence, with that chunk's relationships naming it (per chunk,"
            " so the result does not depend on which documents are indexed "
            "together). Compared against the normalized confidence: the "
            "prompt's 1-10 score / 10. 0.0 keeps everything."
        ),
        json_schema_extra=evidence("unmeasured"),
    )
    entity_types: list[EntityTypeField] = Field(
        default_factory=lambda: list[EntityTypeItem](
            [
                "PERSON: Names, individuals, roles, titles",
                "ORGANIZATION: Companies, institutions, departments, groups",
                "LOCATION: Places, addresses, geographic areas, facilities",
                "CONCEPT: Ideas, theories, methodologies, frameworks, principles",
                "OBJECT: Documents, tools, products, systems, technologies",
                "EVENT: Meetings, projects, activities, processes, incidents",
                "TEMPORAL: Dates, time periods, schedules, deadlines",
            ]
        ),
        description=(
            "Entity categories injected into the extraction prompt, each "
            "'LABEL: short description' (the description is optional), e.g. "
            "['GENE: ...', 'DISEASE: ...'], or {label, description, iri} "
            "(iri: the ontology class the type maps to, stored as type_iri). "
            "The cheapest and "
            "most effective domain-adaptation knob; an empty list lets the "
            "model choose any relevant types. Labels must differ in more "
            "than case and word separators."
        ),
        json_schema_extra=ESSENTIAL,
    )
    relationship_types: list[RelationshipTypeField] = Field(
        default_factory=list,
        description=(
            "Relationship types of the extraction schema, each 'LABEL: short "
            "description' or {label, description, iri} (iri: the ontology "
            "property the type maps to, stored as predicate_iri). The "
            "extraction prompt lists them (and"
            " relationship_patterns) instead of its example types, and unless "
            "schema_mode is off a type naming one, or an entity type naming a "
            "declared one, is written as declared. Empty: none declared, the "
            "prompt shows its examples."
        ),
    )
    relationship_patterns: list[RelationshipPatternField] = Field(
        default_factory=list,
        description=(
            "Relationship types allowed between entity types, each "
            "'SOURCE -RELATION-> TARGET' (e.g. 'PERSON -WORKS_FOR-> "
            "ORGANIZATION') or {source_type, relation, target_type}; every "
            "label must be a declared type. A relationship type with patterns "
            "is allowed only between the entity types they name, in their "
            "direction; one without is not restricted. Empty: no restriction."
        ),
    )
    schema_mode: SchemaMode = Field(
        default="align",
        description=(
            "How extraction applies the schema: 'off' (the prompt only), "
            "'align' (keep every item, write in-schema labels as declared and "
            "count the rest; with entity types alone it changes nothing) or "
            "'strict' (also drop, per text unit, entities of an undeclared or "
            "empty type with their relationships, relationships of an "
            "undeclared type, and relationships a pattern does not allow "
            "between two entities of declared types). Labels match by case "
            "and word separators only, never by similarity. Where the schema "
            "applies, indexing stores in_schema on entities and "
            "relationships, and unless the mode is off it stores a declared "
            "type's iri (type_iri, predicate_iri) on the items of that type, "
            "with entity types alone too; both are filter keys."
        ),
    )
    schema_source: SchemaSourceConfig = Field(
        default_factory=SchemaSourceConfig,
        description="Where the extraction schema comes from",
    )
    description_summarization: DescriptionSummarizationConfig = Field(
        default_factory=DescriptionSummarizationConfig,
        description="LLM re-summarization of over-long merged descriptions",
    )
    entity_grounding: EntityGroundingConfig = Field(
        default_factory=EntityGroundingConfig,
        description="Provenance grounding guard against hallucinated entities",
    )

    @field_validator("relationship_types", "relationship_patterns")
    @classmethod
    def _check_items(cls, items: list[Any], info: ValidationInfo) -> list[Any]:
        """Parse each string item, naming the ones that do not."""
        parse: Callable[[Any], Any] = (
            relationship_type_spec
            if info.field_name == "relationship_types"
            else relationship_pattern
        )
        errors = []
        for position, item in enumerate(items):
            try:
                parse(item)
            except ValueError as e:
                errors.append(f"item {position}: {_schema_message(e)}")
        if errors:
            raise ValueError("; ".join(errors))
        return items

    @model_validator(mode="after")
    def _check_schema(self) -> "GraphExtractionConfig":
        """Reject an inconsistent schema, and inline relationship types or
        patterns beside a schema source (which fills them)."""
        errors: list[str] = []
        source = self.schema_source
        if source.kind != INLINE_SCHEMA_SOURCE and (
            self.relationship_types or self.relationship_patterns
        ):
            errors.append(
                f"schema_source.kind '{source.kind}' fills relationship_types "
                "and relationship_patterns; leave them unset here"
            )
        try:
            ExtractionSchema.from_config(self)
        except ValueError as e:
            errors.append(_schema_message(e))
        if errors:
            raise ValueError("; ".join(errors))
        return self

    def extraction_schema(self) -> ExtractionSchema:
        """The schema these settings hold inline.

        Raises:
            ConfigurationError: ``schema_source`` names a source that has not
                been loaded into the inline keys yet; the inline keys alone
                would be the wrong schema. Pass the config through
                ``application.bootstrap.resolve_extraction_schema`` first.
        """
        if self.schema_source.kind != INLINE_SCHEMA_SOURCE:
            # Imported here: shared.logging imports this module.
            from unified_kg_rag.shared.exceptions import ConfigurationError

            raise ConfigurationError(
                f"processing.graph_extraction.schema_source.kind "
                f"'{self.schema_source.kind}' is not loaded yet; resolve the "
                "config with application.bootstrap.resolve_extraction_schema "
                "before reading its extraction schema"
            )
        return ExtractionSchema.from_config(self)


def _schema_message(error: ValueError) -> str:
    """The messages of a schema error, without pydantic's framing."""
    if isinstance(error, ValidationError):
        return "; ".join(
            str(detail["msg"]).removeprefix("Value error, ")
            for detail in error.errors(include_url=False, include_input=False)
        )
    return str(error)


class GleaningConfig(ConfigSection):
    enabled: bool = Field(
        default=True,
        description=(
            "Extra extraction passes per text unit that ask the "
            "model for the entities and relationships it missed."
        ),
        json_schema_extra=ESSENTIAL,
    )
    max_rounds: int = Field(
        default=3,
        ge=1,
        description=(
            "Maximum gleaning rounds per text unit. Each round after the first"
            " re-sends only the text units whose previous answer added a new "
            "entity or relationship, so a unit stops once an answer adds "
            "nothing new. On MuSiQue, round 1 added most of gleaning's "
            "relationships to bridge entities and rounds 2-3 little more, "
            "gleaning was the largest share of the ingestion cost, and the "
            "answers favoured neither 1 nor 3 rounds (see "
            "docs/concepts/defaults-and-evidence.md#gleaning-rounds). 1 is MS "
            "GraphRAG's default and the cost lever."
        ),
        json_schema_extra={**evidence("measured", "#gleaning-rounds"), **ESSENTIAL},
    )
    max_entities_per_prompt: int = Field(
        default=100,
        ge=1,
        description="Maximum entities per gleaning prompt",
        json_schema_extra=evidence("unmeasured"),
    )
    max_relationships_per_prompt: int = Field(
        default=100,
        ge=1,
        description="Maximum relationships per gleaning prompt",
        json_schema_extra=evidence("unmeasured"),
    )


class ClaimExtractionConfig(ConfigSection):
    enabled: bool = Field(
        default=False,
        description=(
            "Extract claims (covariates): one more LLM call per text unit. "
            "When on, local search injects the matching claims into its "
            "context and simple search includes the claims index in its sweep."
            " Claim subjects and objects are not linked into the entity graph."
            " Turned on for an incremental namespace built without claims, the "
            "next run rebuilds it once from its stored extractions; that run, "
            "and one turning it off for a namespace that holds claims, is "
            "refused while the namespace holds other source scopes' documents."
        ),
        json_schema_extra=ESSENTIAL,
    )
    max_entities_per_prompt: int = Field(
        default=100,
        ge=0,
        description="Maximum entities per claim extraction prompt",
        json_schema_extra=evidence("unmeasured"),
    )


class ProcessingConfig(ConfigSection):
    max_concurrency: int = Field(
        default=40,
        ge=1,
        description=(
            "LLM calls an ingestion stage keeps in flight: the next item "
            "starts as soon as one finishes, so this is both the peak and the "
            "steady concurrency (embedding requests: at most "
            "processing.embedding_concurrency of them). "
            "These stages are I/O-bound, so this can be "
            "well above the CPU count. Bedrock quotas differ per account, "
            "model and Region: lower it if the logs show ThrottlingException "
            "retries, raise it if quota allows. The backend: local preset sets"
            " 20, since a local model server queues the calls it cannot run at"
            " once."
        ),
        json_schema_extra={**evidence("operational"), **ESSENTIAL},
    )
    embedding_concurrency: int = Field(
        default=16,
        ge=1,
        description=(
            "Embedding requests the indexing stage keeps in flight at once "
            "(also capped by processing.max_concurrency). In a real-AWS run, "
            "16 embedded 1,600 texts in half the time 8 took, without "
            "throttling; lower it if the logs show embedding "
            "ThrottlingException retries or a local embedding server queues."
        ),
        json_schema_extra=evidence("operational"),
    )
    embedding_batch_size: int = Field(
        default=50,
        ge=1,
        description=(
            "Texts per embedding request. The indexing stage embeds and writes "
            "embedding_batch_size x embedding_concurrency items at a time (at "
            "most 1,000, one read of their stored digests). Keep it within "
            "what the embedding endpoint takes per request."
        ),
        json_schema_extra=evidence("operational"),
    )
    io_workers: int = Field(
        default=64,
        ge=1,
        description=(
            "Threads for blocking I/O on the query path (the Bedrock calls "
            "LangChain runs in the event loop's default executor, Neptune "
            "traversals, reranking) in the CLIs and GraphRAGChain's sync "
            "methods. Python's default is min(32, CPUs + 4), six on a 2-vCPU "
            "task. An async host calls "
            "unified_kg_rag.configure_event_loop(asyncio.get_running_loop(), "
            "config.processing.io_workers) at startup."
        ),
        json_schema_extra=evidence("operational"),
    )
    max_run_model_calls: int | None = Field(
        default=None,
        ge=1,
        description=(
            "Model calls one ingestion run may make in all (every stage, the "
            "output fixer's too), counted from each call's start: every "
            "attempt sent counts, a retried call's too (a query's "
            "search.query_max_model_calls counts a retried call once). The call "
            "that would pass it is not sent: the run stops (RunBudgetExhausted, "
            "error class limit_exceeded; run-ingestion exits 1) once the calls "
            "already sent have answered, its finished stages checkpointed and "
            "those answers kept in the LLM response cache, so a re-run with "
            "the same pipeline id resumes at the stage it stopped in and pays "
            "only for the calls not yet answered (each run gets the budget "
            "anew). A response the cache serves is no call, and takes none "
            "of the budget while it is looked up. null (default): no cap. "
            "run-ingestion --estimate prices a corpus before a run."
        ),
    )
    max_run_usd: float | None = Field(
        default=None,
        gt=0,
        description=(
            "USD one ingestion run's model calls may cost, priced by "
            "models.prices (the calls so far at the tokens they reported, "
            "those in flight at their estimated input). Enforced as "
            "max_run_model_calls; run-ingestion refuses a run whose stages "
            "call a model without a price before any stage runs, naming it "
            "(exit 2). A call is checked at its start, before "
            "its output is known, and the stop waits for the calls in flight, "
            "so a run can end above it by their output (at most "
            "processing.max_concurrency calls'). Embedding requests are not "
            "counted. null (default): no cap."
        ),
    )
    ignore_errors: bool = Field(
        default=False,
        description=(
            "When a whole step fails (a batch call, a translation language, an"
            " evaluator, global map/reduce, the DRIFT primer, iterative's "
            "controller, the auto router), log it and continue with an empty or degraded result "
            "instead of raising. Items whose own LLM call fails are always "
            "skipped and reported, whatever this says. A query step's fatal "
            "error (no model access, a model id the provider refuses, an "
            "unusable store, a model server that cannot be reached: "
            "docs/design/aws-integration.md#81-retrieval-error-visibility) "
            "is never absorbed: the query gets the error answer."
        ),
    )
    deduplicate: bool = Field(
        default=False,
        description=(
            "Drop near-duplicate documents before extraction. Two documents "
            "are near-duplicates when the Jaccard similarity of their "
            "character 3-gram sets is at least "
            "deduplicate_similarity_threshold and they hold the "
            "same numbers in the same order (amounts, dates, ids in digits "
            "of any script or in Han numerals), so a number written so that "
            "differs keeps both, two filled-in copies of one form as a page "
            "with another date in its footer (numbers spelled in words, "
            "'thirty' or '삼십', are not compared). Of each pair the first is kept, and an "
            "incremental run keeps the already-indexed copy; a WARNING names "
            "the dropped documents and the ones they copy (the first 20, the "
            "rest counted). An LSH index of 128-permutation MinHashes "
            "proposes the pairs at the layout of name matching "
            "(minhash_similarity_threshold: 99% of the pairs at a threshold of "
            "0.85 or more) and their exact similarity decides."
        ),
    )
    deduplicate_similarity_threshold: float = Field(
        default=0.9,
        gt=0.0,
        le=1.0,
        description=(
            "The 3-gram similarity at which deduplicate reads two documents "
            "with the same numbers as copies. Documents that differ only in "
            "names (two parties of one template) still read as copies above "
            "it, as do distinct documents that share a boilerplate and hold "
            "little text of their own (at 0.9, under about 3% of the "
            "document): raise it, or leave deduplicate off, for such a corpus."
        ),
        json_schema_extra=evidence("unmeasured"),
    )
    resolution_method: ResolutionMethod = Field(
        default=ResolutionMethod.MINHASH,
        description=(
            "Name-similarity measure of fuzzy entity resolution "
            "(fuzzy_entity_resolution): minhash or sequence_matcher."
        ),
    )
    fuzzy_entity_resolution: bool = Field(
        default=False,
        description="Also merge entities whose names are only similar "
        "(resolution_method at similarity_threshold). An incremental merge "
        "folds each new entity into its one best-matching stored entity and "
        "never joins stored entities with each other, so where a full build "
        "chains similar names into one group it can keep several, until "
        "indexing.reset regroups the corpus. Off by default: names are merged when they "
        "are equal after normalization, legal-form removal ('Acme Inc' / "
        "'Acme') and dense-script spacing, because name similarity also joins "
        "different organizations that share most of their name ('... "
        "University' / '... University Hospital').",
    )
    similarity_threshold: float = Field(
        default=0.85,
        ge=0.0,
        le=1.0,
        description=(
            "Similarity two names need to match, as the sequence_matcher "
            "ratio (difflib) measures it: in fuzzy entity resolution "
            "(fuzzy_entity_resolution) and claim subject and object matching "
            "with resolution_method sequence_matcher, in both with minhash "
            "unless minhash_similarity_threshold is set, and for a word of a "
            "name a structured query gives to stand for a word of a stored "
            "entity's name. Raise it if distinct entities merge."
        ),
        json_schema_extra=evidence("unmeasured"),
    )
    minhash_similarity_threshold: float | None = Field(
        default=None,
        ge=0.0,
        le=1.0,
        description=(
            "Similarity two names need to match with resolution_method "
            "minhash: the Jaccard similarity of their character 3-gram sets, "
            "which reads lower than the sequence_matcher ratio of the same "
            "pair. null: similarity_threshold. The MinHash index proposes "
            "the candidates and their exact Jaccard similarity decides. It "
            "proposes 99% of the pairs at a threshold of 0.85 or more; a lower "
            "one is cheaper to reach by fewer of them (at most 5% of the pairs "
            "at half the threshold are proposed, which bounds the comparisons): "
            "about 92% at 0.75 and 63% at 0.6, never fewer than datasketch's "
            "own layout."
        ),
    )
    document_parsing: DocumentParsingConfig = Field(
        default_factory=DocumentParsingConfig,
        description="Document parsing configuration",
    )
    chunking: ChunkingConfig = Field(
        default_factory=ChunkingConfig, description="Text chunking configuration"
    )
    translation: TranslationConfig = Field(
        default_factory=TranslationConfig, description="Text translation configuration"
    )
    graph_extraction: GraphExtractionConfig = Field(
        default_factory=GraphExtractionConfig,
        description="Graph extraction configuration",
    )
    gleaning: GleaningConfig = Field(
        default_factory=GleaningConfig,
        description="Iterative extraction refinement configuration",
    )
    claim_extraction: ClaimExtractionConfig = Field(
        default_factory=ClaimExtractionConfig,
        description="Claim extraction configuration",
    )
    seed_graphs: list[SeedGraphConfig] = Field(
        default_factory=list,
        description=(
            "Knowledge graphs imported as virtual documents of this run's "
            "corpus and merged with the extracted graph (each item: "
            "processing.seed_graphs[] below). Documents are canonical: a "
            "seed fills types, names and confidence only where no document "
            "states them, and adds description lines, properties, IRIs and "
            "edges. Loaded once at start-up, after the extraction schema; "
            "what a seed converts to keys every stage, where it is read "
            "from does not. As an environment variable, a JSON list: "
            'UKR__PROCESSING__SEED_GRAPHS=\'[{"name": "procure", '
            '"kind": "jsonl", "path": "seed/procure.jsonl"}]\'.'
        ),
    )

    @field_validator("seed_graphs")
    @classmethod
    def _unique_seed_names(cls, value: list[SeedGraphConfig]) -> list[SeedGraphConfig]:
        names = [seed.name for seed in value]
        repeated = sorted({name for name in names if names.count(name) > 1})
        if repeated:
            raise ValueError(
                f"seed graph names must be unique: {', '.join(repeated)} "
                "appear more than once"
            )
        return value

    @property
    def resolution_threshold(self) -> float:
        """The similarity threshold of ``resolution_method``."""
        if (
            self.resolution_method == ResolutionMethod.MINHASH
            and self.minhash_similarity_threshold is not None
        ):
            return self.minhash_similarity_threshold
        return self.similarity_threshold
