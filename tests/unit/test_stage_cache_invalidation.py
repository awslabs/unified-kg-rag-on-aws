# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0
"""Stage-cache invalidation on a configuration change (AWS-free).

A resumed run must not reuse stage output produced by a different prompt, model
or processing rule. These tests drive the real save path
(``DataIngestionPipeline._save_stage_outputs_to_cache``) and the real restore
path (``PipelineResumeManager.restore_pipeline_context``) over a real
``CacheManager`` on tmp_path, so they assert the round-trip rather than the
key-building helper in isolation.
"""

from __future__ import annotations

import json
import shutil
from datetime import datetime
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from tests.fixtures.unlistable_folders import REASON, unlistable
from unified_kg_rag.application.ingestion.cache_manager import CacheManager
from unified_kg_rag.application.ingestion.pipeline import DataIngestionPipeline
from unified_kg_rag.application.ingestion.pipeline_manager import (
    PipelineResumeManager,
    PipelineStateManager,
)
from unified_kg_rag.domain.ingestion import cache_keys
from unified_kg_rag.domain.ingestion.cache_keys import (
    stage_cache_key,
    stage_input_fingerprint,
)
from unified_kg_rag.domain.models import (
    Config,
    Entity,
    InputDocument,
    LanguageModelId,
    ModelRole,
    PipelineContext,
    PipelineStageResult,
    PipelineStageStatus,
    PipelineStageType,
    Relationship,
    TextUnitExtraction,
)
from unified_kg_rag.shared.utils.files import list_files

pytestmark = pytest.mark.unit

PIPELINE_ID = "pid"
STAGE = "graph_extraction"


def _cache_manager(root: Path) -> CacheManager:
    return CacheManager(config=Config(), cache_directory=root)


def _context() -> PipelineContext:
    context = PipelineContext(
        pipeline_id=PIPELINE_ID,
        config={},
        status=PipelineStageStatus.RUNNING,
        start_time=datetime(2026, 1, 1),
        source_directory=Path("/tmp/src"),
    )
    context.unit_extractions = [
        TextUnitExtraction(
            text_unit_id="t1",
            entities=[Entity(id="e1", name="Vendor")],
            relationships=[
                Relationship(id="r1", source_id="e1", target_id="e2", type="REL")
            ],
        )
    ]
    context.stage_results = [
        PipelineStageResult(
            stage_name=STAGE,
            status=PipelineStageStatus.COMPLETED,
            start_time=datetime(2026, 1, 1),
        )
    ]
    return context


def _pipeline(config: Config, cache_manager: CacheManager) -> DataIngestionPipeline:
    """A pipeline with ``__init__`` bypassed, holding only what the save path reads.

    Avoids building adapters or a boto session; ``STAGE_OUTPUT_MAPPING`` is a
    class attribute and comes along for free.
    """
    pipeline = object.__new__(DataIngestionPipeline)
    pipeline.config = config
    pipeline.pipeline_config = SimpleNamespace(cache_enabled=True)
    pipeline.cache_manager = cache_manager
    pipeline.name_to_type_map = {STAGE: PipelineStageType.GRAPH_EXTRACTION}
    return pipeline


def _save_and_list_keys(config: Config, root: Path) -> set[str]:
    cache_manager = _cache_manager(root)
    _pipeline(config, cache_manager)._save_stage_outputs_to_cache(_context(), STAGE)
    return set(cache_manager.load_cache_index(PIPELINE_ID).entries)


def _changed_model_config() -> Config:
    config = Config()
    current = config.model_id(ModelRole.GRAPH_EXTRACTION)
    config.models.roles.graph_extraction = next(
        model for model in LanguageModelId if model != current
    )
    return config


def _changed_prompt_config() -> Config:
    config = Config()
    config.custom_prompts.graph_extraction_system = "Extract only monetary amounts."
    return config


class TestSavedKeyTracksInputs:
    """The key written to the cache index must move when the inputs move."""

    def test_unchanged_config_reuses_the_same_key(self, tmp_path) -> None:
        first = _save_and_list_keys(Config(), tmp_path / "first")
        second = _save_and_list_keys(Config(), tmp_path / "second")
        assert first
        assert first == second

    def test_changed_model_id_writes_a_different_key(self, tmp_path) -> None:
        baseline = _save_and_list_keys(Config(), tmp_path / "baseline")
        changed = _save_and_list_keys(_changed_model_config(), tmp_path / "changed")
        assert baseline and changed
        assert baseline.isdisjoint(changed)

    def test_changed_prompt_override_writes_a_different_key(self, tmp_path) -> None:
        baseline = _save_and_list_keys(Config(), tmp_path / "baseline")
        changed = _save_and_list_keys(_changed_prompt_config(), tmp_path / "changed")
        assert baseline and changed
        assert baseline.isdisjoint(changed)

    def test_throughput_knob_does_not_invalidate(self, tmp_path) -> None:
        # Concurrency and attempts change how long a stage takes, not what it
        # produces, so retuning them must not discard an expensive cache.
        retuned = Config()
        retuned.processing.max_concurrency += 7
        retuned.retry.ingestion_item.max_attempts += 1
        assert _save_and_list_keys(Config(), tmp_path / "base") == _save_and_list_keys(
            retuned, tmp_path / "retuned"
        )


class TestResumeRoundTrip:
    """Resume must load its own run's output and refuse another config's."""

    @staticmethod
    def _restore(config: Config, cache_manager: CacheManager) -> PipelineContext:
        state = PipelineStateManager(cache_manager)
        state.save_pipeline_metadata(_context())
        resume = PipelineResumeManager(state, config)
        return resume.restore_pipeline_context(PIPELINE_ID, [STAGE])

    def test_unchanged_config_resumes_from_cache(self, tmp_path) -> None:
        cache_manager = _cache_manager(tmp_path)
        _pipeline(Config(), cache_manager)._save_stage_outputs_to_cache(
            _context(), STAGE
        )

        restored = self._restore(Config(), cache_manager)
        assert [e.id for r in restored.unit_extractions for e in r.entities] == ["e1"]

    @pytest.mark.parametrize(
        "changed_config", [_changed_model_config(), _changed_prompt_config()]
    )
    def test_changed_inputs_do_not_resume_stale_output(
        self, tmp_path, changed_config: Config
    ) -> None:
        cache_manager = _cache_manager(tmp_path)
        _pipeline(Config(), cache_manager)._save_stage_outputs_to_cache(
            _context(), STAGE
        )

        restored = self._restore(changed_config, cache_manager)
        # Pins the key-level miss only: restore_pipeline_context is asked for
        # the stage directly, bypassing determine_resume_strategy, which is what
        # keeps a run from continuing on this empty context (see
        # test_resume_point_follows_cache for the orchestration-level cases).
        assert restored.unit_extractions == []

    def test_integrity_check_reports_the_stale_entry_as_missing(self, tmp_path) -> None:
        # validate_pipeline_integrity must judge against the same key the save
        # path wrote, or it would call every completed stage's cache missing.
        cache_manager = _cache_manager(tmp_path)
        _pipeline(Config(), cache_manager)._save_stage_outputs_to_cache(
            _context(), STAGE
        )
        state = PipelineStateManager(cache_manager)
        state.save_pipeline_metadata(_context())

        ok, errors = PipelineResumeManager(state, Config()).validate_pipeline_integrity(
            PIPELINE_ID
        )
        assert ok is True
        assert errors == []

        ok, errors = PipelineResumeManager(
            state, _changed_model_config()
        ).validate_pipeline_integrity(PIPELINE_ID)
        assert ok is False
        assert errors


class TestFingerprintScope:
    """A stage's fingerprint covers its own inputs and every upstream stage's."""

    def test_downstream_stage_sees_an_upstream_change(self) -> None:
        baseline, changed = Config(), Config()
        changed.processing.chunking.max_chunk_size += 100

        # Chunking is upstream of extraction, so both must move.
        assert stage_input_fingerprint(
            baseline, PipelineStageType.TEXT_CHUNKING
        ) != stage_input_fingerprint(changed, PipelineStageType.TEXT_CHUNKING)
        assert stage_input_fingerprint(
            baseline, PipelineStageType.GRAPH_EXTRACTION
        ) != stage_input_fingerprint(changed, PipelineStageType.GRAPH_EXTRACTION)

    def test_upstream_stage_ignores_a_downstream_change(self) -> None:
        # Otherwise editing a community-report prompt would force a re-parse and
        # re-chunk of the whole corpus.
        baseline, changed = Config(), Config()
        changed.custom_prompts.community_report_system = "Summarise in one line."

        assert stage_input_fingerprint(
            baseline, PipelineStageType.TEXT_CHUNKING
        ) == stage_input_fingerprint(changed, PipelineStageType.TEXT_CHUNKING)
        assert stage_input_fingerprint(
            baseline, PipelineStageType.COMMUNITY_DETECTION
        ) != stage_input_fingerprint(changed, PipelineStageType.COMMUNITY_DETECTION)

    def test_graph_analysis_knobs_change_no_stage_key(self) -> None:
        # Centrality settings shape only values no later stage
        # reads, so changing them must not discard the community reports
        # (LLM output) or the indexing cache.
        baseline = Config()
        changed = Config()
        changed.graph.visualization.centrality.pagerank_alpha = 0.5
        changed.graph.visualization.centrality.calculate_betweenness = (
            not baseline.graph.visualization.centrality.calculate_betweenness
        )

        for stage in (
            PipelineStageType.GRAPH_ANALYSIS,
            PipelineStageType.COMMUNITY_DETECTION,
            PipelineStageType.INDEXING,
        ):
            assert stage_input_fingerprint(baseline, stage) == (
                stage_input_fingerprint(changed, stage)
            ), stage

    def test_graph_analysis_key_follows_its_upstream_inputs(self) -> None:
        # The stage passes the resolved graph through, so its cached output
        # must still go stale when resolution changes.
        changed = Config()
        changed.processing.similarity_threshold = 0.5
        assert stage_input_fingerprint(
            Config(), PipelineStageType.GRAPH_ANALYSIS
        ) != stage_input_fingerprint(changed, PipelineStageType.GRAPH_ANALYSIS)

    # Every stage that caches output (indexing caches none).
    _CACHED_STAGES = tuple(
        stage for stage in PipelineStageType if stage is not PipelineStageType.INDEXING
    )

    def test_package_version_keys_every_stage(self, monkeypatch) -> None:
        # Built-in prompt templates and parsing rules are code: a release
        # that changes them must not resume from the previous one's output.
        config = Config()
        before = {
            stage: stage_input_fingerprint(config, stage)
            for stage in self._CACHED_STAGES
        }
        monkeypatch.setattr(cache_keys, "__version__", "0.0.0-other")
        for stage in self._CACHED_STAGES:
            assert stage_input_fingerprint(config, stage) != before[stage], stage

    def test_corpus_manifest_changes_every_cached_stage_key(self) -> None:
        config = Config()
        for stage in self._CACHED_STAGES:
            unchanged = stage_input_fingerprint(config, stage, "corpus-v1")
            assert unchanged == stage_input_fingerprint(config, stage, "corpus-v1")
            assert unchanged != stage_input_fingerprint(config, stage, "corpus-v2")
            assert unchanged != stage_input_fingerprint(config, stage)

    def test_source_scope_does_not_change_the_fingerprint(self) -> None:
        changed = Config()
        changed.processing.document_parsing.source_scope = "s3://example/corpus/"
        assert stage_input_fingerprint(
            changed, PipelineStageType.DOCUMENT_PARSING
        ) == stage_input_fingerprint(Config(), PipelineStageType.DOCUMENT_PARSING)

    @pytest.mark.parametrize(
        ("path", "value", "first_rekeyed"),
        [
            # The suffix is part of every document id (its registry namespace).
            ("indexing.additional_suffix", "v2", PipelineStageType.DOCUMENT_PARSING),
            # So are the index and label prefixes (store_namespace_tag).
            (
                "indexing.opensearch.text_units_index_prefix",
                "other-text-units",
                PipelineStageType.DOCUMENT_PARSING,
            ),
            (
                "indexing.neptune.entity_label_prefix",
                "OtherEntity",
                PipelineStageType.DOCUMENT_PARSING,
            ),
            # The scope names the registry records the loading stage diffs.
            (
                "processing.document_parsing.source_scope",
                "s3://example/corpus/",
                PipelineStageType.DOCUMENT_LOADING,
            ),
        ],
    )
    def test_document_identity_settings_re_key_from_their_stage(
        self, path: str, value: str, first_rekeyed: PipelineStageType
    ) -> None:
        from unified_kg_rag.domain.ingestion.cache_keys import extraction_fingerprint

        changed = Config()
        section, _, attribute = path.rpartition(".")
        node = changed
        for part in section.split("."):
            node = getattr(node, part)
        setattr(node, attribute, value)
        start = list(PipelineStageType).index(first_rekeyed)
        for position, stage in enumerate(PipelineStageType):
            same = stage_input_fingerprint(changed, stage) == stage_input_fingerprint(
                Config(), stage
            )
            assert same is (position < start), stage
        # A document's extracted artifacts do not depend on it.
        assert extraction_fingerprint(changed) == extraction_fingerprint(Config())

    def test_tier_efforts_fold_into_the_fingerprint(self) -> None:
        stage = PipelineStageType.DOCUMENT_PARSING

        def fingerprint(bedrock: dict[str, str]) -> str:
            config = Config.model_validate({"aws": {"bedrock": bedrock}})
            return stage_input_fingerprint(config, stage)

        baseline = fingerprint({})
        assert fingerprint({"default_effort": "medium"}) != baseline
        assert fingerprint({"fast_effort": "low"}) == baseline
        assert fingerprint({"fast_effort": "medium"}) != baseline
        # Unset ingestion_effort inherits default_effort: same key as before.
        assert fingerprint({"ingestion_effort": None}) == baseline
        assert fingerprint({"ingestion_effort": "medium"}) != baseline

    def test_reset_re_keys_the_loading_stage_and_every_later_one(self) -> None:
        # An incremental run caches only its delta documents; a reset run
        # resumed under the same pipeline id must reload the whole corpus
        # instead of rebuilding the stores from that delta.
        reset = Config()
        reset.indexing.reset = True
        assert stage_input_fingerprint(
            reset, PipelineStageType.DOCUMENT_PARSING
        ) == stage_input_fingerprint(Config(), PipelineStageType.DOCUMENT_PARSING)
        for stage in list(PipelineStageType)[
            list(PipelineStageType).index(PipelineStageType.DOCUMENT_LOADING) :
        ]:
            assert stage_input_fingerprint(reset, stage) != (
                stage_input_fingerprint(Config(), stage)
            ), stage

    def test_key_is_the_attribute_plus_the_fingerprint(self) -> None:
        config = Config()
        expected = stage_input_fingerprint(config, PipelineStageType.DOCUMENT_LOADING)
        key = stage_cache_key(config, PipelineStageType.DOCUMENT_LOADING, "documents")
        assert key == f"documents-{expected}"

    def test_the_guardrail_is_no_input(self) -> None:
        def fingerprint(**guardrail: object) -> str:
            config = Config.model_validate(
                {"aws": {"bedrock": {"guardrail": guardrail}}}
            )
            return stage_input_fingerprint(
                config, PipelineStageType.COMMUNITY_DETECTION
            )

        baseline = fingerprint()
        assert fingerprint(identifier="gr-1", version="2", trace=True) == baseline

    def test_target_language_keys_extraction_with_translation_off(self) -> None:
        def fingerprint(roles: dict | None = None, **translation: object) -> str:
            config = Config.model_validate(
                {
                    "processing": {"translation": {"enabled": False, **translation}},
                    "models": {"roles": roles or {}},
                }
            )
            return stage_input_fingerprint(config, PipelineStageType.GRAPH_EXTRACTION)

        assert fingerprint(target_language="ko") != fingerprint()
        # The translation model is only the (skipped) translator's.
        assert fingerprint({"translation": "amazon.nova-pro"}) == fingerprint()

    @pytest.mark.parametrize(
        ("enabled", "source", "target", "keyed"),
        [
            (False, "en", "en", False),
            (True, "ko", "en", False),
            (False, "ko", "ko", False),
            (False, "zh", "zh", False),
            (True, "en", "ko", False),
            # Indexed in the source language since #605, in the target
            # language before: the index language keys them.
            (False, "ja", "zh", True),
            (False, "ko", "en", True),
        ],
    )
    def test_the_index_language_keys_only_what_its_settings_do_not_say(
        self,
        monkeypatch: pytest.MonkeyPatch,
        enabled: bool,
        source: str,
        target: str,
        keyed: bool,
    ) -> None:
        from unified_kg_rag.domain.ingestion.cache_keys import (
            changed_settings,
            extraction_fingerprint,
            extraction_settings,
        )

        config = Config.model_validate(
            {
                "processing": {
                    "translation": {
                        "enabled": enabled,
                        "source_language": source,
                        "target_language": target,
                    }
                }
            }
        )

        def keys() -> list[str]:
            return [
                extraction_fingerprint(config),
                *(
                    stage_input_fingerprint(config, stage)
                    for stage in PipelineStageType
                ),
            ]

        settings = extraction_settings(config)
        current = keys()
        with monkeypatch.context() as earlier:
            earlier.setattr(cache_keys, "_language_input", lambda _config: {})
            before = keys()
            recorded = extraction_settings(config)
        # The stages before translation never read the language.
        assert current[1:4] == before[1:4]
        if keyed:
            assert current[0] != before[0] and current[4:] != before[4:]
            assert all(a != b for a, b in zip(current[4:], before[4:], strict=True))
            # A namespace recorded the earlier way re-extracts.
            assert changed_settings(recorded, settings) == ["index_language"]
        else:
            assert current == before
            assert changed_settings(recorded, settings) == []

    def test_report_entity_cap_shapes_communities_with_reports_off(self) -> None:
        def fingerprint(**reports: object) -> str:
            config = Config.model_validate(
                {
                    "graph": {
                        "community_detection": {
                            "report_generation": {"enabled": False, **reports}
                        }
                    }
                }
            )
            return stage_input_fingerprint(
                config, PipelineStageType.COMMUNITY_DETECTION
            )

        # Community objects list at most this many entity names.
        assert fingerprint(max_entities_per_report=5) != fingerprint()
        assert fingerprint(content_length="long") == fingerprint()

    def test_disabled_claim_extraction_settings_are_not_inputs(self) -> None:
        changed = Config()
        changed.processing.claim_extraction.max_entities_per_prompt = 5
        stage = PipelineStageType.CLAIM_EXTRACTION
        assert stage_input_fingerprint(changed, stage) == stage_input_fingerprint(
            Config(), stage
        )
        changed.processing.claim_extraction.enabled = True
        assert stage_input_fingerprint(changed, stage) != stage_input_fingerprint(
            Config(), stage
        )

    @pytest.mark.parametrize(
        "section, path, value",
        [
            ("models", "default_max_output_tokens", 1024),
            (
                "aws.bedrock",
                "model_overrides",
                {"vendor.synthetic-model": {"max_output_tokens": 1}},
            ),
        ],
    )
    def test_output_shaping_fields_are_inputs(self, section, path, value) -> None:
        changed = Config()
        owner = changed
        for name in section.split("."):
            owner = getattr(owner, name)
        setattr(owner, path, value)
        assert stage_input_fingerprint(
            Config(), PipelineStageType.DOCUMENT_LOADING
        ) != stage_input_fingerprint(changed, PipelineStageType.DOCUMENT_LOADING)


def _write_corpus(root: Path, files: dict[str, str]) -> Path:
    for relative, text in files.items():
        path = root / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8")
    return root


_EXTENSIONS = {".txt", ".json"}


class TestCorpusManifest:
    """A changed corpus must be a cache miss even under a fixed pipeline_id."""

    def _fingerprint(self, root: Path, exclude: tuple[Path, ...] = ()) -> str:
        return cache_keys.corpus_manifest_fingerprint(root, _EXTENSIONS, exclude)

    def test_content_edit_add_and_remove_change_the_fingerprint(self, tmp_path) -> None:
        root = _write_corpus(tmp_path, {"a.txt": "Vendor pays Buyer 100."})
        baseline = self._fingerprint(root)

        (root / "a.txt").write_text("Vendor pays Buyer 900.", encoding="utf-8")
        edited = self._fingerprint(root)  # same size, different bytes
        assert edited != baseline

        _write_corpus(root, {"sub/b.txt": "Buyer ships goods."})
        added = self._fingerprint(root)
        assert added != edited

        (root / "sub/b.txt").unlink()
        assert self._fingerprint(root) == edited

    def test_mtime_hidden_files_and_owned_dirs_do_not_count(self, tmp_path) -> None:
        import os

        root = _write_corpus(tmp_path / "src", {"a.txt": "Vendor pays Buyer."})
        baseline = self._fingerprint(root, (root / "cache",))

        os.utime(root / "a.txt", (1_000_000, 1_000_000))
        _write_corpus(
            root,
            {
                ".hidden/notes.txt": "scratch",
                "cache/pid/documents.json": "[]",
                "image.png": "binary",
            },
        )
        assert self._fingerprint(root, (root / "cache",)) == baseline

    def test_a_folder_that_cannot_be_listed_is_part_of_the_corpus(
        self, tmp_path, monkeypatch
    ) -> None:
        # What is read without its files is neither the corpus with them nor
        # the one whose folder was removed.
        root = _write_corpus(tmp_path / "src", {"a.txt": "A.", "team/b.txt": "B."})
        whole = self._fingerprint(root)
        with unlistable(monkeypatch, root / "team"):
            partial = self._fingerprint(root)
            listing = list_files(root)
        assert listing.unread == {"team": REASON}
        # A listing given is the one read.
        given = cache_keys.corpus_manifest_fingerprint(
            root, _EXTENSIONS, listing=listing
        )
        assert given == partial != whole
        given = cache_keys.corpus_manifest_fingerprint(
            root, _EXTENSIONS, listing=list_files(root)
        )
        assert given == whole
        shutil.rmtree(root / "team")
        assert self._fingerprint(root) not in (whole, partial)

    def test_the_changes_a_run_is_given_are_its_corpus(self) -> None:
        # A deletion by id stages no file: the empty corpus's fingerprint
        # alone keyed every deletion of a scope alike.
        keyed = cache_keys.changes_fingerprint
        changes = [
            ((), ()),
            ((), ("a",)),
            ((), ("b",)),
            ((), ("a", "b")),
            (("one",), ()),
            (("two",), ()),
            (("one", "two"), ()),
            (("two", "one"), ()),
            (("one",), ("a",)),
            (("a",), ("one",)),
        ]
        assert len({keyed(*given) for given in changes}) == len(changes)
        # A retry names the same ids in any order, however it holds them.
        assert keyed((), ["b", "a", "b"]) == keyed([], {"a": True, "b": False})

    def test_a_document_from_memory_is_keyed_apart_from_its_staging(
        self, tmp_path
    ) -> None:
        # Regression: the directory a call stages its documents in, another
        # one each time, was part of its corpus.
        pipeline = object.__new__(DataIngestionPipeline)
        pipeline.config = Config()

        def digest(root: str, number: int = 0, **changed: Any) -> str:
            given = {"id": "a/b.txt", "text": "Vendor pays Buyer.", **changed}
            (tmp_path / root).mkdir(exist_ok=True)
            return pipeline._stage_document(
                InputDocument(**given), tmp_path / root, number
            )

        first = digest("one")
        assert digest("two") == digest("two", number=7) == first
        # The staged file is found under its root.
        staged = json.loads((tmp_path / "two" / "000007.json").read_text())
        assert staged["file_path"] == str(tmp_path / "two" / "a" / "b.txt")
        others = [
            digest("one", id="b.txt"),
            digest("one", text="Vendor pays Buyer!"),
            digest("one", file_name="b.pdf"),
            digest("one", filters={"year": 2024}),
            digest("one", metadata={"year": 2024}),
        ]
        assert len({first, *others}) == len(others) + 1

    def test_each_file_is_resolved_once_whatever_the_excluded_dirs(
        self, tmp_path, monkeypatch
    ) -> None:
        # Regression (rv26 perf low): the file was resolved once per
        # excluded directory.
        root = _write_corpus(tmp_path / "src", {"a.txt": "A.", "b/c.txt": "C."})
        excluded = tuple(root / name for name in ("cache", "export", "parsed"))
        resolved: list[Path] = []
        real = cache_keys.real_source_path

        def counting(path: Path, *args: Any) -> Path:
            resolved.append(path)
            return real(path, *args)

        monkeypatch.setattr(cache_keys, "real_source_path", counting)
        self._fingerprint(root, excluded)
        assert sorted(p.name for p in resolved) == ["a.txt", "c.txt"]

    def test_changed_corpus_does_not_resume_stale_output(self, tmp_path) -> None:
        cache_manager = _cache_manager(tmp_path / "cache")
        pipeline = _pipeline(Config(), cache_manager)
        pipeline.corpus_fingerprint = "corpus-v1"
        pipeline._save_stage_outputs_to_cache(_context(), STAGE)

        state = PipelineStateManager(cache_manager)
        state.save_pipeline_metadata(_context())

        same = PipelineResumeManager(state, Config())
        same.corpus_fingerprint = "corpus-v1"
        restored = same.restore_pipeline_context(PIPELINE_ID, [STAGE])
        assert [e.id for r in restored.unit_extractions for e in r.entities] == ["e1"]

        changed = PipelineResumeManager(state, Config())
        changed.corpus_fingerprint = "corpus-v2"
        assert (
            changed.restore_pipeline_context(PIPELINE_ID, [STAGE]).unit_extractions
            == []
        )
        ok, errors = changed.validate_pipeline_integrity(PIPELINE_ID)
        assert ok is False and errors

    def test_pipeline_fingerprint_skips_its_cache_and_export_dirs(
        self, tmp_path
    ) -> None:
        root = _write_corpus(tmp_path, {"a.txt": "Vendor pays Buyer."})
        pipeline = object.__new__(DataIngestionPipeline)
        pipeline.config = Config()
        pipeline.pipeline_config = SimpleNamespace(local_directory=root / "cache")
        pipeline.target_directory = root / "parsed"
        baseline = pipeline._compute_corpus_fingerprint(root)

        # The pipeline's own JSON output (cache entries, parsed export) lives
        # under the source root here; it must not move the fingerprint mid-run.
        _write_corpus(root, {"cache/pid/entities.json": "[]", "parsed/a.json": "{}"})
        assert pipeline._compute_corpus_fingerprint(root) == baseline
        _write_corpus(root, {"b.json": "{}"})
        assert pipeline._compute_corpus_fingerprint(root) != baseline
