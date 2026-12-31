# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0
"""Unit tests for chunker pure logic (AWS-free).

ChunkQualityValidator, ChunkProcessor.merge_small_chunks and
LineBasedBoundaryProcessor are plain classes with no AWS dependency and are
tested directly. SimpleTextChunker is exercised end-to-end on a Document with
its Bedrock token counter and boto session patched out (deterministic
word-count token estimate). The heavy LLM IntelligentTextChunker boundary path
is not exercised here (needs Bedrock); only its structured markdown/HTML
splitter helper is tested as a pure static method.
"""

from __future__ import annotations

import pytest

import unified_kg_rag.adapters.ingestion.chunker as chunker_module
from unified_kg_rag.adapters.aws import bedrock as bedrock_module
from unified_kg_rag.adapters.ingestion.chunker import (
    ChunkerFactory,
    ChunkingStats,
    ChunkProcessor,
    ChunkQualityValidator,
    IntelligentTextChunker,
    LineBasedBoundaryProcessor,
    SimpleTextChunker,
)
from unified_kg_rag.adapters.llm.langchain import RobustXMLOutputParser
from unified_kg_rag.domain.ingestion.cache_keys import chunk_boundary_fingerprint
from unified_kg_rag.domain.ingestion.contributions import (
    CHUNKS_RECORD_KIND,
    RECORD_KEYS_ATTRIBUTE,
)
from unified_kg_rag.domain.ingestion.document_identity import text_unit_ids
from unified_kg_rag.domain.models import (
    ChunkingStrategy,
    ChunkLengthUnit,
    Config,
    Document,
)
from unified_kg_rag.domain.prompts.data_processing import TextChunkingPrompt
from unified_kg_rag.shared import DataProcessingError

pytestmark = pytest.mark.unit


# --------------------------------------------------------------------------- #
# ChunkQualityValidator
# --------------------------------------------------------------------------- #
class TestChunkQualityValidator:
    def test_no_chunks_invalid(self) -> None:
        v = ChunkQualityValidator(min_chunk_size=10, max_chunk_size=100)
        result = v.validate_chunks([])
        assert result["is_valid"] is False
        assert "No chunks generated" in result["issues"][0]

    def test_all_good_chunks_valid(self) -> None:
        v = ChunkQualityValidator(min_chunk_size=5, max_chunk_size=100)
        result = v.validate_chunks(["a" * 20, "b" * 30])
        assert result["is_valid"] is True
        assert result["issues"] == []
        assert result["metrics"]["total_chunks"] == 2

    def test_oversized_chunk_flagged(self) -> None:
        v = ChunkQualityValidator(min_chunk_size=5, max_chunk_size=10)
        result = v.validate_chunks(["a" * 50])
        assert result["is_valid"] is False
        assert result["metrics"]["oversized_chunks"] == 1
        assert any("exceed maximum" in i for i in result["issues"])

    def test_empty_chunk_flagged(self) -> None:
        v = ChunkQualityValidator(min_chunk_size=1, max_chunk_size=100)
        result = v.validate_chunks(["   ", "valid content"])
        assert result["metrics"]["empty_chunks"] == 1
        assert result["is_valid"] is False

    def test_single_short_chunk_is_not_undersized(self) -> None:
        # A short document's only chunk has nothing to merge with.
        v = ChunkQualityValidator(min_chunk_size=10, max_chunk_size=100)
        result = v.validate_chunks(["tiny"])
        assert result["metrics"]["undersized_chunks"] == 0
        assert result["is_valid"] is True

    def test_undersized_gate_only_trips_above_half(self) -> None:
        v = ChunkQualityValidator(min_chunk_size=10, max_chunk_size=100)
        # 1 of 3 undersized (< 50%): not flagged as a too-many-undersized issue.
        ok = v.validate_chunks(["x" * 5, "y" * 20, "z" * 30])
        assert ok["metrics"]["undersized_chunks"] == 1
        assert ok["is_valid"] is True
        # 2 of 3 undersized (> 50%): flagged.
        bad = v.validate_chunks(["x" * 5, "y" * 5, "z" * 30])
        assert bad["metrics"]["undersized_chunks"] == 2
        assert any("undersized" in i for i in bad["issues"])
        assert bad["is_valid"] is False


# --------------------------------------------------------------------------- #
# ChunkProcessor.merge_small_chunks
# --------------------------------------------------------------------------- #
class TestMergeSmallChunks:
    def _proc(self, min_size=10, max_size=100) -> ChunkProcessor:
        return ChunkProcessor(min_chunk_size=min_size, max_chunk_size=max_size)

    def test_empty_returns_empty(self) -> None:
        assert self._proc().merge_small_chunks([]) == []

    def test_internal_error_propagates(self, mocker) -> None:
        # Pure code: a bug must surface, not silently return the input.
        proc = self._proc()
        mocker.patch.object(proc, "_locate_spans", side_effect=RuntimeError("bug"))
        with pytest.raises(RuntimeError, match="bug"):
            proc.merge_small_chunks(["aaaaa", "bbbbb"], source="aaaaa bbbbb")

    def test_small_chunks_merged_when_within_max(self) -> None:
        proc = self._proc(min_size=10, max_size=100)
        # Two 5-char chunks (< min 10) merge; without a source they are joined
        # with a separator so the words at the seam are not fused.
        out = proc.merge_small_chunks(["aaaaa", "bbbbb"])
        assert out == ["aaaaa\nbbbbb"]

    def test_large_chunks_left_alone(self) -> None:
        proc = self._proc(min_size=10, max_size=100)
        chunks = ["a" * 20, "b" * 30]
        assert proc.merge_small_chunks(chunks) == chunks

    def test_merge_stops_at_max_size(self) -> None:
        proc = self._proc(min_size=10, max_size=12)
        # "aaaaa"(5) is small; joined with "bbbbb" = 11 ok and no longer small;
        # folding "ccccc" back in would give 17 > 12, so it stays separate.
        out = proc.merge_small_chunks(["aaaaa", "bbbbb", "ccccc"])
        assert out == ["aaaaa\nbbbbb", "ccccc"]

    def test_trailing_small_chunk_merged_into_previous(self) -> None:
        proc = self._proc(min_size=10, max_size=100)
        # last chunk (3 chars) is undersized -> merged into the previous.
        out = proc.merge_small_chunks(["a" * 20, "bbb"])
        assert out == ["a" * 20 + "\nbbb"]

    def test_trailing_small_chunk_kept_when_merge_overflows(self) -> None:
        proc = self._proc(min_size=10, max_size=22)
        out = proc.merge_small_chunks(["a" * 20, "bbb"])
        # 20 + 1 + 3 = 24 > max 22 -> last chunk stays separate.
        assert out == ["a" * 20, "bbb"]


def _words(n: int) -> str:
    """A single paragraph of distinct synthetic words (``w0000 w0001 ...``)."""
    return " ".join(f"w{i:04d}" for i in range(n))


class TestMergeOverlappingChunks:
    """Merging splitter chunks that overlap must not duplicate or fuse text."""

    def _split(self, text: str, size: int, overlap: int) -> list[str]:
        from unified_kg_rag.adapters.ingestion.chunker import BaseChunker

        return BaseChunker._create_splitter(size, overlap).split_text(text)

    def test_trailing_chunk_merge_with_source_is_the_original_span(self) -> None:
        # One ~5,100-char paragraph with the default sizes: the splitter yields
        # a full chunk plus a small tail that overlaps it by ~500 characters.
        text = _words(850)
        chunks = self._split(text, 4800, 500)
        assert len(chunks) == 2 and len(chunks[1]) < 1000
        proc = ChunkProcessor(1000, 8000, chunk_overlap=500)
        out = proc.merge_small_chunks(chunks, source=text)
        assert out == [text]

    def test_trailing_chunk_merge_without_source_drops_the_overlap(self) -> None:
        text = _words(850)
        chunks = self._split(text, 4800, 500)
        proc = ChunkProcessor(1000, 8000, chunk_overlap=500)
        (merged,) = proc.merge_small_chunks(chunks)
        words = merged.split()
        # No duplicated overlap and no fused tokens such as "w0799w0717".
        assert len(words) == len(set(words)) == 850
        assert all(len(w) == 5 for w in words)
        assert words == text.split()

    @staticmethod
    def _assert_contiguous_run(chunk: str, text: str) -> None:
        """``chunk`` is one span of ``text``: each word once, in order, unfused."""
        words, all_words = chunk.split(), text.split()
        start = all_words.index(words[0])
        assert words == all_words[start : start + len(words)]

    def test_forward_merge_of_small_chunks_keeps_text_once(self) -> None:
        text = _words(60)  # 299 chars
        chunks = self._split(text, 60, 20)
        assert len(chunks) > 2
        proc = ChunkProcessor(150, 400, chunk_overlap=20)
        with_source = proc.merge_small_chunks(chunks, source=text)
        without_source = proc.merge_small_chunks(chunks)
        assert len(with_source) < len(chunks)
        assert with_source == without_source
        for chunk in with_source:
            assert chunk in text
            self._assert_contiguous_run(chunk, text)

    def test_merged_length_respects_max_after_overlap_removal(self) -> None:
        text = _words(60)
        chunks = self._split(text, 60, 20)
        proc = ChunkProcessor(150, 160, chunk_overlap=20)
        out = proc.merge_small_chunks(chunks, source=text)
        assert all(len(c) <= 160 for c in out)
        for chunk in out:
            self._assert_contiguous_run(chunk, text)

    def test_coincidental_seam_match_inside_a_word_is_not_trimmed(self) -> None:
        # "...cat" / "tame" share "t" but not at a word boundary: keep both.
        proc = ChunkProcessor(10, 100, chunk_overlap=5)
        assert proc.merge_small_chunks(["a cat", "tame"]) == ["a cat\ntame"]

    def test_unlocatable_chunk_falls_back_to_separator_join(self) -> None:
        proc = ChunkProcessor(10, 100, chunk_overlap=5)
        out = proc.merge_small_chunks(["alpha", "beta"], source="something else")
        assert out == ["alpha\nbeta"]

    def test_non_overlapping_pieces_keep_source_whitespace(self) -> None:
        # Stripped line pieces (as the LLM boundary path produces) are joined
        # by their source span, so the line break between them survives.
        text = "first line\nsecond line"
        proc = ChunkProcessor(30, 100)
        out = proc.merge_small_chunks(["first line", "second line"], source=text)
        assert out == [text]

    @staticmethod
    def _signed_text() -> tuple[str, str]:
        body = "\n".join(
            f"Clause {i}. The parties agree to the terms in schedule {i}."
            for i in range(30)
        )
        signature = "Signed: ____________________"
        return body + "\n" + signature + "\n\n" + signature, signature

    def test_chunk_repeating_previous_tail_is_kept(self) -> None:
        # The second chunk equals the first chunk's last line verbatim; it must
        # not match that earlier copy and vanish from the merged span.
        text, signature = self._signed_text()
        cut = text.rindex(signature)
        chunks = [text[:cut].strip(), text[cut:].strip()]
        proc = ChunkProcessor(1000, 8000, chunk_overlap=500)
        assert proc.merge_small_chunks(chunks, source=text) == [text]
        assert proc.merge_small_chunks(chunks, source=text, overlap=0) == [text]

    def test_disjoint_pieces_without_source_keep_repeated_seam(self) -> None:
        text, signature = self._signed_text()
        cut = text.rindex(signature)
        chunks = [text[:cut].strip(), text[cut:].strip()]
        proc = ChunkProcessor(1000, 8000, chunk_overlap=500)
        (merged,) = proc.merge_small_chunks(chunks, overlap=0)
        assert merged.count(signature) == 2

    def test_overlapped_chunks_with_repeated_tail_merge_once(self) -> None:
        # Overlapped splitter chunks still merge without duplicating overlap.
        text = _words(200)
        chunks = self._split(text, 600, 100)
        assert len(chunks) > 1
        proc = ChunkProcessor(2000, 8000, chunk_overlap=100)
        assert proc.merge_small_chunks(chunks, source=text) == [text]


# --------------------------------------------------------------------------- #
# LineBasedBoundaryProcessor
# --------------------------------------------------------------------------- #
class TestLineBoundaryProcessor:
    def _p(self, miss_rate=0.1) -> LineBasedBoundaryProcessor:
        return LineBasedBoundaryProcessor(max_line_miss_rate=miss_rate)

    def test_empty_boundaries(self) -> None:
        assert self._p().extract_line_numbers({}) == []

    def test_single_chunk_request_returns_empty(self) -> None:
        assert self._p().extract_line_numbers({"single_chunk": "true"}) == []
        # The whole text is asked for; the lines beside it are no boundaries.
        both = {"single_chunk": "true", "line_number": ["4", "7"]}
        assert self._p().extract_line_numbers(both) == []

    def test_boundaries_are_sorted_and_deduped(self) -> None:
        nums = self._p().extract_line_numbers({"line_number": ["3", "2", "5", "3"]})
        # filtered to > 1, deduped and sorted.
        assert nums == [2, 3, 5]

    def test_line_number_one_filtered_out(self) -> None:
        assert self._p().extract_line_numbers({"line_number": ["1", "4"]}) == [4]

    def test_text_key_ints_parsed(self) -> None:
        nums = self._p().extract_line_numbers(
            {"line_number": [{"@reason": "a", "#text": "7"}, {"#text": "3"}]}
        )
        assert nums == [3, 7]

    @pytest.mark.parametrize(
        "response",
        [
            '<?xml version="1.0" encoding="UTF-8"?>\n<chunk_boundaries>\n'
            "<line_number>4</line_number>\n<line_number>7</line_number>\n"
            "</chunk_boundaries>",
            # The root element left out: every boundary still counts.
            "<line_number>4</line_number>\n<line_number>7</line_number>\n"
            "</chunk_boundaries>",
            # A section per boundary, under one root: the parser lists them.
            "<output><chunk_boundaries><line_number>4</line_number>"
            "</chunk_boundaries><chunk_boundaries><line_number>7</line_number>"
            "</chunk_boundaries></output>",
        ],
    )
    def test_parsed_response_yields_every_boundary(self, response) -> None:
        parsed = RobustXMLOutputParser(tags=["chunk_boundaries"]).parse(response)
        assert self._p().extract_line_numbers(parsed) == [4, 7]

    def test_prompt_does_not_leave_an_open_root_element(self) -> None:
        # The prompt asks the model to emit the whole XML document, so its
        # human turn must not end inside an opened <chunk_boundaries>.
        template = TextChunkingPrompt.human_prompt_template.rstrip()
        assert not template.endswith(("<chunk_boundaries>", "?>"))

    def test_convert_line_numbers_to_indices(self) -> None:
        lines = ["abc", "de", "fghi"]  # lengths 3,2,4 (+ newline between)
        indices, missed = self._p().convert_line_numbers_to_indices(lines, [2])
        # line 2 starts at index len("abc")+1 = 4
        assert indices == [4]
        assert missed == 0

    def test_convert_counts_missed_line_numbers(self) -> None:
        lines = ["a", "b"]
        _, missed = self._p().convert_line_numbers_to_indices(lines, [2, 9])
        assert missed == 1  # line 9 > 2 total lines

    def test_validate_error_rate(self) -> None:
        p = self._p(miss_rate=0.1)
        assert p.validate_error_rate(0, 0) is True  # no lines -> trivially ok
        assert p.validate_error_rate(0, 10) is True
        assert p.validate_error_rate(1, 10) is True  # 10% == threshold
        assert p.validate_error_rate(2, 10) is False  # 20% > threshold


# --------------------------------------------------------------------------- #
# SimpleTextChunker
# --------------------------------------------------------------------------- #
@pytest.fixture
def simple_chunker(config: Config) -> SimpleTextChunker:
    # Small sizes so a short test document actually splits, in characters.
    config.processing.chunking.length_unit = ChunkLengthUnit.CHARS
    config.processing.chunking.min_chunk_size = 20
    config.processing.chunking.max_chunk_size = 200
    config.processing.chunking.chunk_overlap = 0
    config.processing.chunking.fallback_chunk_size = 60
    config.processing.chunking.pre_chunk_size = 200
    return SimpleTextChunker(config, show_progress=False)


def _doc(text: str) -> Document:
    return Document(
        page_content=text,
        document_id="doc1",
        file_name="f.txt",
        file_path="/tmp/f.txt",
    )


class TestSimpleTextChunker:
    def test_chunks_a_document(self, simple_chunker) -> None:
        # ~180 chars, fallback_chunk_size 60 -> multiple chunks.
        body = "Sentence number {} here. ".format
        text = " ".join(body(i) for i in range(15))
        units = simple_chunker._chunk_single_document(_doc(text))
        assert len(units) >= 1
        joined = "".join(u.text for u in units)
        # All original content preserved across chunks.
        assert "Sentence number 0 here." in joined
        assert "Sentence number 14 here." in joined
        for u in units:
            assert u.attributes["chunking_method"] == "simple"
            assert u.document_ids == ["doc1"]

    def test_overlapping_tail_is_not_duplicated(self, simple_chunker) -> None:
        # Splitter overlap + a small tail chunk: the merged chunk must contain
        # every word exactly once (regression: overlap duplicated, words fused).
        simple_chunker.chunk_processor.chunk_overlap = 15
        simple_chunker.chunk_processor.min_chunk_size = 40
        simple_chunker.fallback_splitter = simple_chunker._create_splitter(60, 15)
        text = _words(13)  # 64 chars -> one full chunk + a tiny overlapping tail
        units = simple_chunker._chunk_single_document(_doc(text))
        assert [u.text for u in units] == [text]

    @pytest.mark.parametrize("unit", list(ChunkLengthUnit))
    def test_a_size_of_one_makes_no_blank_unit(self, config: Config, unit) -> None:
        # Regression (rv24 quality 9): fallback_chunk_size 1 (valid) cut the
        # spaces and line breaks into chunks of their own, kept as units, and
        # the run failed with "missing embeddings".
        chunking = config.processing.chunking
        chunking.length_unit = unit
        chunking.min_chunk_size = chunking.fallback_chunk_size = 1
        chunking.chunk_overlap = 0
        text = "Vendor ships.\n\nBuyer pays.\n \n공급자 납품."
        units = SimpleTextChunker(config, show_progress=False)._chunk_single_document(
            _doc(text)
        )
        assert units and all(u.text.strip() for u in units)
        assert [u.attributes["chunk_id"] for u in units] == list(
            range(1, len(units) + 1)
        )
        assert {u.id for u in units} == text_unit_ids(
            _doc(text).document_id, len(units)
        )
        assert {u.attributes["total_chunks"] for u in units} == {len(units)}
        assert "".join(u.text for u in units) == "".join(text.split())

    def test_empty_content_returns_no_units(self, simple_chunker) -> None:
        assert simple_chunker._chunk_single_document(_doc("")) == []

    def test_token_count_uses_patched_counter(self, simple_chunker) -> None:
        units = simple_chunker._chunk_single_document(_doc("one two three four"))
        # word-count stub -> n_tokens equals number of words in the chunk.
        assert units[0].n_tokens == len(units[0].text.split())

    def test_chunk_documents_updates_stats(self, simple_chunker) -> None:
        units = simple_chunker.chunk_documents([_doc("alpha beta gamma delta epsilon")])
        assert simple_chunker.stats.num_total_documents == 1
        assert simple_chunker.stats.num_successful_documents == 1
        assert simple_chunker.stats.total_chunks_created == len(units)

    def test_error_document_counted_as_failed(self, simple_chunker) -> None:
        bad = _doc("text")
        bad.error_info = "parse failed"
        simple_chunker.chunk_documents([bad])
        assert simple_chunker.stats.num_failed_documents == 1
        assert simple_chunker.stats.num_successful_documents == 0


# --------------------------------------------------------------------------- #
# ChunkingStats derived properties
# --------------------------------------------------------------------------- #
class TestChunkingStats:
    def test_success_rate_zero_documents(self) -> None:
        assert ChunkingStats().success_rate == 0.0

    def test_success_rate_partial(self) -> None:
        s = ChunkingStats(num_total_documents=4, num_successful_documents=3)
        assert s.success_rate == 75.0

    def test_average_processing_time_guards_zero(self) -> None:
        # No processed documents -> denominator floored at 1 (no ZeroDivision).
        assert ChunkingStats().average_processing_time == 0.0

    def test_llm_failure_rate_no_pre_chunks(self) -> None:
        assert ChunkingStats().llm_failure_rate == 0.0

    def test_llm_failure_rate_no_failures(self) -> None:
        s = ChunkingStats(num_pre_chunks_processed=10, llm_processing_failures=0)
        assert s.llm_failure_rate == 0.0

    def test_llm_failure_rate_computed(self) -> None:
        s = ChunkingStats(num_pre_chunks_processed=10, llm_processing_failures=3)
        assert s.llm_failure_rate == 30.0

    def test_chunk_stats_empty(self) -> None:
        assert ChunkingStats().chunk_stats == {
            "total": 0,
            "min": 0,
            "avg": 0.0,
            "median": 0.0,
            "max": 0,
        }

    def test_chunk_stats_computed(self) -> None:
        s = ChunkingStats(num_chunk_chars=[10, 20, 30])
        cs = s.chunk_stats
        assert cs["total"] == 60
        assert cs["min"] == 10
        assert cs["max"] == 30
        assert cs["avg"] == 20.0
        assert cs["median"] == 20.0

    def test_add_num_chunk_chars_appends(self) -> None:
        s = ChunkingStats()
        s.add_num_chunk_chars(42)
        s.add_num_chunk_chars(7)
        assert s.num_chunk_chars == [42, 7]


# --------------------------------------------------------------------------- #
# LineBasedBoundaryProcessor — uncovered extraction branches
# --------------------------------------------------------------------------- #
class TestLineBoundaryProcessorExtra:
    def _p(self, miss_rate=0.1) -> LineBasedBoundaryProcessor:
        return LineBasedBoundaryProcessor(max_line_miss_rate=miss_rate)

    def test_top_level_line_number_field_int(self) -> None:
        assert self._p().extract_line_numbers({"line_number": 5}) == [5]

    def test_line_number_field_list_of_mixed(self) -> None:
        # int, {#text}, and string forms all coerced to int.
        nums = self._p().extract_line_numbers(
            {"line_number": [2, {"#text": "4"}, "6", {"#text": "bad"}, "nope"]}
        )
        assert nums == [2, 4, 6]

    def test_line_number_field_text_dict(self) -> None:
        assert self._p().extract_line_numbers({"line_number": {"#text": "8"}}) == [8]

    def test_line_number_field_string(self) -> None:
        assert self._p().extract_line_numbers({"line_number": "9"}) == [9]

    def test_a_list_of_sections(self) -> None:
        nums = self._p().extract_line_numbers(
            [{"line_number": "3"}, {"line_number": ["5", "1"]}]
        )
        assert nums == [3, 5]  # 1 filtered (must be > 1)

    def test_chunk_boundaries_dict_with_line_number(self) -> None:
        nums = self._p().extract_line_numbers(
            {"chunk_boundaries": {"line_number": [2, 4]}}
        )
        assert nums == [2, 4]

    def test_chunk_boundaries_list_nested_line_number(self) -> None:
        nums = self._p().extract_line_numbers(
            {"chunk_boundaries": [{"line_number": 3}, {"line_number": 7}]}
        )
        assert nums == [3, 7]

    def test_text_field_non_numeric_ignored(self) -> None:
        # {#text} that is not parseable as int yields nothing, not a crash.
        assert (
            self._p().extract_line_numbers({"chunk_boundaries": [{"#text": "x"}]}) == []
        )

    def test_convert_empty_line_numbers(self) -> None:
        indices, missed = self._p().convert_line_numbers_to_indices(["a", "b"], [])
        assert indices == []
        assert missed == 0


# --------------------------------------------------------------------------- #
# ChunkProcessor — fallback splitter & trailing-merge exception path
# --------------------------------------------------------------------------- #
class TestChunkProcessorExtra:
    def test_merge_swallows_exception_returns_input(self, mocker) -> None:
        proc = ChunkProcessor(min_chunk_size=10, max_chunk_size=100)
        # Force the inner loop to raise (len() called on a non-sized object).
        bad = [object()]
        out = proc.merge_small_chunks(bad)  # type: ignore[arg-type]
        assert out == bad


# --------------------------------------------------------------------------- #
# ChunkerFactory dispatch
# --------------------------------------------------------------------------- #
@pytest.fixture
def _patch_bedrock(mocker):
    """Patch every AWS/Bedrock seam so chunker __init__ never touches AWS."""
    mocker.patch.object(bedrock_module, "BedrockLanguageModelFactory")
    mocker.patch.object(chunker_module, "create_robust_xml_output_parser")
    mocker.patch.object(chunker_module, "setup_chain")


class TestChunkerFactory:
    def test_creates_simple(self, config: Config, _patch_bedrock) -> None:
        chunker = ChunkerFactory.create_chunker(
            config, ChunkingStrategy.SIMPLE, show_progress=False
        )
        assert isinstance(chunker, SimpleTextChunker)

    def test_creates_intelligent(self, config: Config, _patch_bedrock) -> None:
        chunker = ChunkerFactory.create_chunker(
            config, ChunkingStrategy.INTELLIGENT, show_progress=False
        )
        assert isinstance(chunker, IntelligentTextChunker)

    def test_unknown_type_raises(self, config: Config, _patch_bedrock) -> None:
        class _Fake:
            value = "bogus"

        with pytest.raises(DataProcessingError, match="Unknown chunker type"):
            ChunkerFactory.create_chunker(config, _Fake())  # type: ignore[arg-type]


# --------------------------------------------------------------------------- #
# IntelligentTextChunker — LLM boundary pipeline (chain.invoke mocked)
# --------------------------------------------------------------------------- #
@pytest.fixture
def intelligent_chunker(config: Config, _patch_bedrock) -> IntelligentTextChunker:
    config.processing.chunking.length_unit = ChunkLengthUnit.CHARS
    config.processing.chunking.min_chunk_size = 10
    config.processing.chunking.max_chunk_size = 400
    config.processing.chunking.chunk_overlap = 0
    config.processing.chunking.fallback_chunk_size = 60
    config.processing.chunking.pre_chunk_size = 1000
    config.processing.chunking.pre_chunk_overlap = 0
    config.processing.chunking.max_marker_miss_rate = 0.5
    config.processing.ignore_errors = True
    chunker = IntelligentTextChunker(config, show_progress=False)
    return chunker


class TestIntelligentChunkerHelpers:
    def test_create_chain_inputs_numbers_lines(self, intelligent_chunker) -> None:
        inputs = intelligent_chunker._create_chain_inputs(["line a\nline b"])
        assert inputs[0]["numbered_text"] == "1: line a\n2: line b"
        assert inputs[0]["min_chunk_size"] == 10
        assert inputs[0]["max_chunk_size"] == 400

    def test_create_fallback_chunks_splits_and_merges(
        self, intelligent_chunker
    ) -> None:
        out = intelligent_chunker._create_fallback_chunks("x" * 200)
        assert all(isinstance(c, str) for c in out)
        assert "".join(out) == "x" * 200

    def test_get_chunks_from_response_none_when_no_response(
        self, intelligent_chunker
    ) -> None:
        assert intelligent_chunker._get_chunks_from_response("text", None) is None

    def test_chunk_with_no_boundaries_returns_whole(self, intelligent_chunker) -> None:
        # No chunk_boundaries key -> single chunk (the whole text).
        assert intelligent_chunker._chunk_with_llm_boundaries("body", {}) == ["body"]

    def test_chunk_with_empty_line_numbers_returns_whole(
        self, intelligent_chunker
    ) -> None:
        out = intelligent_chunker._chunk_with_llm_boundaries(
            "body", {"chunk_boundaries": []}
        )
        assert out == ["body"]

    def test_boundary_parsing_bug_falls_back_with_a_warning(
        self, intelligent_chunker, mocker, caplog
    ) -> None:
        # A bug in the boundary parsing was swallowed at debug level and the
        # pre-chunk kept whole as if the model had asked for no split. It
        # reaches the one boundary handler: WARNING and the size fallback.
        mocker.patch.object(
            LineBasedBoundaryProcessor,
            "extract_line_numbers",
            side_effect=RuntimeError("parser bug"),
        )
        with caplog.at_level("WARNING", logger=chunker_module.logger.name):
            out = intelligent_chunker._chunk_with_llm_boundaries(
                "body", {"chunk_boundaries": {"line_number": 2}}
            )
        assert out is None
        # Named by type and digest (log_failure); its text only at DEBUG.
        assert "Failed LLM line-based boundary chunking: RuntimeError" in caplog.text
        assert "parser bug" not in caplog.text

    def test_chunk_with_boundaries_splits(self, intelligent_chunker) -> None:
        text = "first line here\nsecond chunk begins now and is fairly long indeed"
        out = intelligent_chunker._chunk_with_llm_boundaries(
            text, {"chunk_boundaries": {"line_number": "2"}}
        )
        assert out is not None
        assert len(out) == 2
        assert out[0] == "first line here"
        assert out[1].startswith("second chunk")

    def test_merged_line_pieces_are_not_fused(self, intelligent_chunker) -> None:
        # A small piece merged across an LLM boundary keeps its line break
        # (regression: stripped pieces were concatenated with no separator).
        intelligent_chunker.chunk_processor.min_chunk_size = 30
        text = "short head\nthe body of the chunk follows here"
        out = intelligent_chunker._chunk_with_llm_boundaries(
            text, {"chunk_boundaries": {"line_number": "2"}}
        )
        assert out == [text]

    def test_high_miss_rate_returns_none(self, intelligent_chunker) -> None:
        intelligent_chunker.line_boundary_processor.max_line_miss_rate = 0.0
        # Line numbers far beyond the text -> all missed -> error rate > 0 -> None.
        out = intelligent_chunker._chunk_with_llm_boundaries(
            "a\nb", {"chunk_boundaries": {"line_number": [50, 60]}}
        )
        assert out is None

    def test_extract_chunks_from_line_indices_empty(self, intelligent_chunker) -> None:
        assert intelligent_chunker._extract_chunks_from_line_indices("hi", []) == ["hi"]

    def test_extract_chunks_blank_text_empty_indices(self, intelligent_chunker) -> None:
        assert intelligent_chunker._extract_chunks_from_line_indices("   ", []) == []

    def test_line_slices_keep_duplicate_trailing_lines(
        self, intelligent_chunker
    ) -> None:
        # An LLM boundary between two identical closing lines: the merged
        # chunk must keep both copies even with a splitter overlap configured.
        intelligent_chunker.config.processing.chunking.max_chunk_size = 8000
        intelligent_chunker.chunk_processor = ChunkProcessor(
            1000, 8000, chunk_overlap=500
        )
        body = "\n".join(
            f"Clause {i}. The parties agree to the terms in schedule {i}."
            for i in range(30)
        )
        signature = "Signed: ____________________"
        text = body + "\n" + signature + "\n\n" + signature
        out = intelligent_chunker._extract_chunks_from_line_indices(
            text, [text.rindex(signature)]
        )
        assert out == [text]

    def test_split_large_line_chunks_splits_oversized(
        self, intelligent_chunker
    ) -> None:
        intelligent_chunker.config.processing.chunking.max_chunk_size = 30
        out = intelligent_chunker._split_large_line_chunks(["x" * 100, "small"])
        # The oversized chunk is split; "small" passes through unchanged.
        assert "small" in out
        assert len(out) > 2

    def test_an_oversized_model_chunk_is_split_without_small_pieces(
        self, intelligent_chunker
    ) -> None:
        # A chunk the model's boundaries left over max_chunk_size was split by
        # size without folding the pieces under min_chunk_size back, as the
        # size fallback does: a three-character tail became a text unit.
        paragraph = "word " * 11
        chunk = "\n\n".join([paragraph.strip()] * 8 + ["end"])
        assert len(chunk) > 400

        out = intelligent_chunker._split_large_line_chunks([chunk, "small"])

        *pieces, last = out
        assert last == "small"
        assert len(pieces) > 1
        assert all(len(p) >= 10 for p in pieces)
        assert pieces[-1].endswith("end")
        assert pieces == intelligent_chunker._create_fallback_chunks(chunk)

    @pytest.mark.parametrize(("size", "asked"), [(15, False), (19, False), (20, True)])
    def test_a_pre_chunk_under_twice_the_minimum_is_not_asked(
        self, intelligent_chunker, size: int, asked: bool
    ) -> None:
        # Any cut of it leaves a piece under min_chunk_size (10), which the
        # merge folds back: the answer would be the pre-chunk itself.
        pre_chunk = "a" * (size // 2) + "\n" + "b" * (size - size // 2 - 1)
        assert len(pre_chunk) == size

        assert intelligent_chunker.needs_boundary_call(pre_chunk) is asked

    def test_create_pre_chunks_plain_text(self, intelligent_chunker) -> None:
        out = intelligent_chunker._create_pre_chunks("a b c d e f")
        assert out == ["a b c d e f"]

    def test_handle_llm_failure_records_stats(self, intelligent_chunker) -> None:
        final: list = []
        intelligent_chunker._handle_llm_failure("x" * 100, 0, final)
        assert intelligent_chunker.stats.llm_processing_failures == 1
        assert intelligent_chunker.stats.fallback_chunks_used is not None
        assert all(method == "fallback" for method, _, _ in final)


class TestIntelligentChunkerPipeline:
    def test_chunk_single_document_llm_path(self, intelligent_chunker, mocker) -> None:
        # The chain returns a boundary at line 2 for the single pre-chunk.
        intelligent_chunker.chunker.invoke = mocker.Mock(
            return_value={"chunk_boundaries": {"line_number": [2]}}
        )
        text = "alpha beta gamma delta\nepsilon zeta eta theta iota kappa lambda"
        units = intelligent_chunker._chunk_single_document(_doc(text))
        assert len(units) >= 1
        assert all(u.attributes["chunking_method"] == "llm" for u in units)
        assert intelligent_chunker.stats.num_pre_chunks_processed == 1

    def test_chunk_single_document_fallback_on_none(
        self, intelligent_chunker, mocker
    ) -> None:
        # LLM returns None -> fallback chunks are used.
        intelligent_chunker.chunker.invoke = mocker.Mock(return_value=None)
        text = "alpha beta gamma delta\nepsilon zeta eta theta"
        units = intelligent_chunker._chunk_single_document(_doc(text))
        assert len(units) >= 1
        assert all(u.attributes["chunking_method"] == "fallback" for u in units)
        assert intelligent_chunker.stats.llm_processing_failures == 1

    def test_a_blank_fallback_chunk_makes_no_unit(
        self, intelligent_chunker, mocker
    ) -> None:
        # rv24 quality 9: the size-based fallback at a size of one kept the
        # blanks between words as units.
        intelligent_chunker.chunker.invoke = mocker.Mock(return_value=None)
        intelligent_chunker.fallback_splitter = intelligent_chunker._create_splitter(
            1, 0
        )
        intelligent_chunker.chunk_processor.min_chunk_size = 1
        text = "alpha beta\n\ngamma delta\nepsilon"
        units = intelligent_chunker._chunk_single_document(_doc(text))
        assert units and all(u.text.strip() for u in units)
        assert [u.attributes["chunk_id"] for u in units] == list(
            range(1, len(units) + 1)
        )
        assert {u.id for u in units} == text_unit_ids(
            _doc(text).document_id, len(units)
        )

    def test_chunk_single_document_empty_content(self, intelligent_chunker) -> None:
        assert intelligent_chunker._chunk_single_document(_doc("")) == []

    def test_process_pre_chunks_exception_falls_back(
        self, intelligent_chunker, mocker
    ) -> None:
        # batch_processor raises -> every answer is None, so every pre-chunk
        # takes the size-based fallback.
        fake_bp = mocker.Mock()
        fake_bp.execute_with_fallback.side_effect = RuntimeError("boom")
        intelligent_chunker.batch_processor = fake_bp
        # Long enough (>= 2 * min_chunk_size) to be sent to the LLM.
        out = intelligent_chunker._process_pre_chunks(
            ["pre one\n" * 5, "pre two\n" * 5], "f.txt"
        )
        assert all(method == "fallback" for method, _, _ in out)

    def test_a_single_line_pre_chunk_skips_the_llm(
        self, intelligent_chunker, mocker
    ) -> None:
        # It has no line to cut at: the call was spent on "no cut" or on
        # lines that do not exist, counted as a failed call.
        intelligent_chunker.chunker.invoke = mocker.Mock(
            side_effect=AssertionError("LLM must not be called")
        )
        line = "pre one " * 5
        out = intelligent_chunker._process_pre_chunks([line, f"{line}\n  \n"], "f.txt")
        assert out == [("unsplit", line, 1), ("unsplit", f"{line}\n  \n", 2)]
        assert intelligent_chunker.stats.llm_processing_failures is None

    def test_an_oversized_single_line_is_split_by_size_without_a_failure(
        self, intelligent_chunker, mocker
    ) -> None:
        intelligent_chunker.chunker.invoke = mocker.Mock(
            side_effect=AssertionError("LLM must not be called")
        )
        size = intelligent_chunker.chunking_config.max_chunk_size
        line = "word " * size  # one line, five times the limit
        out = intelligent_chunker._process_pre_chunks([line], "f.txt")
        assert len(out) > 1 and {method for method, _, _ in out} == {"fallback"}
        assert all(len(text) <= size for _, text, _ in out)
        stats = intelligent_chunker.stats
        assert stats.fallback_chunks_used == len(out)
        assert stats.llm_processing_failures is None and stats.llm_failure_rate == 0

    def test_short_pre_chunk_skips_the_llm(self, intelligent_chunker, mocker) -> None:
        # Under 2 * min_chunk_size any split would be merged back into one
        # chunk, so the pre-chunk is kept whole without an LLM call.
        intelligent_chunker.chunker.invoke = mocker.Mock(
            side_effect=AssertionError("LLM must not be called")
        )
        out = intelligent_chunker._process_pre_chunks(["short text"], "f.txt")
        assert out == [("unsplit", "short text", 1)]

    def test_only_long_pre_chunks_reach_the_llm(
        self, intelligent_chunker, mocker
    ) -> None:
        long_text = "alpha beta gamma delta\nepsilon zeta eta theta iota kappa"
        intelligent_chunker.chunker.invoke = mocker.Mock(
            return_value={"chunk_boundaries": {"line_number": [2]}}
        )
        out = intelligent_chunker._process_pre_chunks(["tiny", long_text], "f.txt")
        sent = [c.args[0] for c in intelligent_chunker.chunker.invoke.call_args_list]
        assert len(sent) == 1 and "alpha beta" in sent[0]["numbered_text"]
        assert out[0] == ("unsplit", "tiny", 1)
        assert all(method == "llm" and src == 2 for method, _, src in out[1:])

    @pytest.mark.parametrize(
        "answer",
        [
            {},
            {"chunk_boundaries": []},
            {"chunk_boundaries": {"single_chunk": "true"}},
            {"chunk_boundaries": {"line_number": [1]}},
        ],
    )
    def test_llm_chunks_never_exceed_max_chunk_size(
        self, intelligent_chunker, mocker, answer
    ) -> None:
        # An answer that keeps the pre-chunk whole must still respect the cap.
        intelligent_chunker.chunker.invoke = mocker.Mock(return_value=answer)
        pre_chunk = "\n".join(f"line {i} of a long section" for i in range(60))
        assert len(pre_chunk) > 400
        out = intelligent_chunker._process_pre_chunks([pre_chunk], "f.txt")
        assert out and all(len(text) <= 400 for _, text, _ in out)

    def test_documents_share_one_boundary_batch(self, intelligent_chunker, mocker):
        batch = mocker.Mock()
        batch.execute_with_fallback.side_effect = lambda items_to_process, **kw: [
            {"chunk_boundaries": {"line_number": [2]}} for _ in items_to_process
        ]
        intelligent_chunker.batch_processor = batch
        text = "alpha beta gamma delta\nepsilon zeta eta theta iota kappa lambda"
        docs = [_doc(text), _doc(text.upper())]
        docs[1].document_id = "doc2"
        units = intelligent_chunker.chunk_documents(docs)
        assert batch.execute_with_fallback.call_count == 1
        assert (
            len(batch.execute_with_fallback.call_args.kwargs["items_to_process"]) == 2
        )
        assert {u.document_ids[0] for u in units} == {"doc1", "doc2"}
        # The stats cover the whole call, not its last document.
        assert intelligent_chunker.stats.num_successful_documents == 2
        assert intelligent_chunker.stats.num_pre_chunks_processed == 2

    def test_plain_text_is_not_header_split(self, intelligent_chunker, mocker) -> None:
        # Documents are chunked as plain text: blank lines and "#" lines stay
        # as written.
        intelligent_chunker.chunker.invoke = mocker.Mock(return_value={})
        text = "# not a heading, a comment line\n\n    indented line kept\nlast"
        units = intelligent_chunker.chunk_documents([_doc(text)])
        assert [u.text for u in units] == [text]


def test_default_chunk_sizes_fit_the_embedding_input() -> None:
    # Chunks are embedded whole: even at ~1 char/token (CJK) the default cap
    # must stay inside Titan Text Embeddings V2's 8,192-token input.
    chunking = Config().processing.chunking
    assert chunking.max_chunk_size <= 8192
    assert chunking.min_chunk_size < chunking.fallback_chunk_size
    assert chunking.fallback_chunk_size < chunking.max_chunk_size


class TestSplitterSeparators:
    def test_cjk_text_splits_at_sentence_ends(self) -> None:
        # No spaces or newlines: the splitter used to cut mid-sentence at the
        # character limit. It now ends chunks at "。", "！", "？" or "；".
        splitter = SimpleTextChunker._create_splitter(20, 0)
        text = "第一条の文章は短い。" * 3 + "本当ですか？" + "はい！" + "以上；終わり"
        chunks = splitter.split_text(text)
        assert all(len(c) <= 20 for c in chunks)
        assert all(c[-1] in "。！？；" for c in chunks[:-1]), chunks
        assert "".join(chunks) == text

    @pytest.mark.parametrize(
        "text",
        [
            "彼は「明日は雨が降るでしょう。」と言った。" * 3
            + "田中さんは「それは困りますね！」と答えた。" * 3,
            "他说：“明天会下雨。”我们都很担心。" * 6,
            "그는 『내일 비가 온다？』고 물었다。" * 6,
            "引用は『二重の「括弧」。』で終わる。" * 6,
        ],
    )
    def test_a_closing_quote_stays_with_its_sentence(self, text: str) -> None:
        # The splitter cut between "。" and the bracket closing its sentence,
        # so the next chunk began "」と言った。" (sentence_ends' closers).
        from unified_kg_rag.shared.utils.sentences import CLOSERS

        chunks = SimpleTextChunker._create_splitter(30, 0).split_text(text)
        assert len(chunks) > 1
        assert not [c for c in chunks if c[0] in CLOSERS], chunks
        assert "".join(chunks) == text

    def test_full_width_stop_is_a_sentence_end(self) -> None:
        splitter = SimpleTextChunker._create_splitter(12, 0)
        chunks = splitter.split_text("あいうえおかきく．さしすせそたちつ．")
        assert chunks == ["あいうえおかきく．", "さしすせそたちつ．"]

    def test_text_that_fits_its_paragraphs_splits_as_by_default(self) -> None:
        from langchain_text_splitters import RecursiveCharacterTextSplitter

        text = "Vendor ships widgets.\n\nBuyer pays on time. " * 20
        default = RecursiveCharacterTextSplitter(chunk_size=80, chunk_overlap=10)
        ours = SimpleTextChunker._create_splitter(80, 10)
        assert ours.split_text(text) == default.split_text(text)

    @pytest.mark.parametrize(
        "sentence",
        [
            "Vendor ships widgets to the Buyer on time.",
            "Le vendeur livre les pièces à l'acheteur !",
            "가나다 회사는 2020년에 설립되었다.",
        ],
    )
    def test_a_long_paragraph_splits_between_sentences(self, sentence: str) -> None:
        # One paragraph longer than a chunk was cut at the last space that
        # fit, mid-sentence; a "." inside a word or number splits nothing.
        splitter = SimpleTextChunker._create_splitter(100, 0)
        text = " ".join([sentence, "Version 3.5 e.g. holds."] * 8)
        chunks = splitter.split_text(text)
        assert len(chunks) > 1
        assert all(c.rstrip()[-1] in ".!?" for c in chunks), chunks

    @pytest.mark.parametrize(
        ("sentence", "stop"),
        [
            ("आपूर्तिकर्ता ने गोदाम में इकाइयाँ पहुँचाईं।", "।"),
            ("هل سلّم المورد الوحدات إلى المستودع؟", "؟"),
            ("سپلائر نے گودام میں سامان پہنچایا۔", "۔"),
        ],
    )
    def test_a_long_paragraph_splits_after_a_danda_or_an_arabic_stop(
        self, sentence: str, stop: str
    ) -> None:
        splitter = SimpleTextChunker._create_splitter(100, 0)
        chunks = splitter.split_text(" ".join([sentence] * 8))
        assert len(chunks) > 1
        assert all(c.rstrip()[-1] == stop for c in chunks), chunks


# --------------------------------------------------------------------------- #
# IntelligentTextChunker — boundary answers kept across runs
# --------------------------------------------------------------------------- #
class _Records:
    """In-memory ``BoundaryRecords``: (suffix, key) -> record."""

    def __init__(self) -> None:
        self.stored: dict[tuple[str, str], dict] = {}
        self.reads = 0

    def read_records(self, keys):
        self.reads += 1
        return {
            suffix: {
                k: self.stored[(suffix, k)] for k in found if (suffix, k) in self.stored
            }
            for suffix, found in keys.items()
        }

    def write_records(self, records) -> None:
        for suffix, by_key in records.items():
            for key, record in by_key.items():
                self.stored[(suffix, key)] = record


_LONG = "alpha beta gamma delta\nepsilon zeta eta theta\niota kappa lambda mu nu xi"


def _jittering(mocker):
    """A boundary model that answers otherwise on every call (no
    temperature control): line 2, then line 3, then line 2, ..."""
    calls = iter(range(1000))
    return mocker.Mock(
        side_effect=lambda _inputs: {
            "chunk_boundaries": {"line_number": 2 + next(calls) % 2}
        }
    )


class TestBoundaryRecords:
    @pytest.fixture
    def records(self, intelligent_chunker) -> _Records:
        records = _Records()
        intelligent_chunker.boundary_records = records
        return records

    def test_a_stored_answer_is_reused_and_named_by_the_units(
        self, intelligent_chunker, records, mocker
    ) -> None:
        intelligent_chunker.chunker.invoke = _jittering(mocker)
        first = intelligent_chunker.chunk_documents([_doc(_LONG)])
        assert intelligent_chunker.chunker.invoke.call_count == 1

        again = intelligent_chunker.chunk_documents([_doc(_LONG)])

        assert intelligent_chunker.chunker.invoke.call_count == 1
        assert [u.text for u in again] == [u.text for u in first]
        key = intelligent_chunker.boundary_key(_LONG)
        assert set(records.stored) == {("default", key)}
        assert all(
            u.attributes[RECORD_KEYS_ATTRIBUTE] == {CHUNKS_RECORD_KIND: key}
            for u in again
        )

    def test_a_stored_answer_counts_as_a_cache_hit(
        self, intelligent_chunker, records, mocker
    ) -> None:
        from unified_kg_rag.shared.usage import usage_scope

        intelligent_chunker.chunker.invoke = mocker.Mock(
            return_value={"chunk_boundaries": {"line_number": [2]}}
        )
        intelligent_chunker.chunk_documents([_doc(_LONG)])
        with usage_scope() as meter:
            intelligent_chunker.chunk_documents([_doc(_LONG)])
        snapshot = meter.snapshot()
        assert (snapshot["cache_hits"], snapshot["llm_calls"]) == (1, 0)
        assert snapshot["by_role"]["ingestion"]["cache_hits"] == 1

    def test_a_stored_answer_counts_under_the_resolved_model_id(
        self, intelligent_chunker, records, mocker
    ) -> None:
        # The Bedrock factory records its calls under the inference profile
        # it resolves; a hit under the configured id split the model's usage.
        from types import SimpleNamespace

        from unified_kg_rag.domain.models import ModelRole, model_id_value
        from unified_kg_rag.shared.usage import usage_scope

        intelligent_chunker.factory = SimpleNamespace(
            resolved_model_id=lambda model_id: f"global.{model_id}"
        )
        intelligent_chunker.chunker.invoke = mocker.Mock(
            return_value={"chunk_boundaries": {"line_number": [2]}}
        )
        intelligent_chunker.chunk_documents([_doc(_LONG)])
        with usage_scope() as meter:
            intelligent_chunker.chunk_documents([_doc(_LONG)])
        configured = model_id_value(
            intelligent_chunker.config.model_id(ModelRole.CHUNKING)
        )
        assert list(meter.snapshot()["by_model"]) == [f"global.{configured}"]

    def test_only_changed_pre_chunks_ask_the_model(
        self, intelligent_chunker, records, mocker
    ) -> None:
        intelligent_chunker.chunker.invoke = mocker.Mock(
            return_value={"chunk_boundaries": {"line_number": [2]}}
        )
        intelligent_chunker.chunk_documents([_doc(_LONG)])
        edited = _doc(_LONG.replace("kappa", "KAPPA"))
        other = _doc(_LONG)
        other.document_id = "doc2"

        intelligent_chunker.chunk_documents([edited, other])

        sent = [c.args[0] for c in intelligent_chunker.chunker.invoke.call_args_list]
        assert len(sent) == 2 and "KAPPA" in sent[1]["numbered_text"]

    def test_other_chunking_settings_ask_the_model_again(
        self, config, _patch_bedrock, mocker
    ) -> None:
        records = _Records()
        config.processing.chunking.length_unit = ChunkLengthUnit.CHARS
        config.processing.chunking.min_chunk_size = 10
        config.processing.chunking.pre_chunk_size = 1000
        sizes = (400, 300)
        chunkers = []
        for size in sizes:
            config.processing.chunking.max_chunk_size = size
            chunker = IntelligentTextChunker(
                config, show_progress=False, boundary_records=records
            )
            chunker.chunker.invoke = mocker.Mock(
                return_value={"chunk_boundaries": {"line_number": [2]}}
            )
            chunker.chunk_documents([_doc(_LONG)])
            chunkers.append(chunker)
        assert [c.chunker.invoke.call_count for c in chunkers] == [1, 1]
        assert len(records.stored) == 2

    def test_a_failed_answer_is_not_stored(
        self, intelligent_chunker, records, mocker
    ) -> None:
        intelligent_chunker.chunker.invoke = mocker.Mock(return_value=None)
        units = intelligent_chunker.chunk_documents([_doc(_LONG)])
        assert records.stored == {}
        assert all(RECORD_KEYS_ATTRIBUTE not in u.attributes for u in units)

    def test_an_answer_the_pre_chunk_falls_back_from_is_not_stored(
        self, intelligent_chunker, records, mocker
    ) -> None:
        # Lines that do not exist: rejected, the pre-chunk is split by size.
        intelligent_chunker.chunker.invoke = mocker.Mock(
            return_value={"chunk_boundaries": {"line_number": [40, 41, 42]}}
        )
        units = intelligent_chunker.chunk_documents([_doc(_LONG)])
        assert intelligent_chunker.stats.fallback_chunks_used
        assert records.stored == {}
        assert all(RECORD_KEYS_ATTRIBUTE not in u.attributes for u in units)

        intelligent_chunker.chunker.invoke = mocker.Mock(
            return_value={"chunk_boundaries": {"line_number": [2]}}
        )
        intelligent_chunker.chunk_documents([_doc(_LONG)])
        assert intelligent_chunker.chunker.invoke.call_count == 1

    def test_a_stored_answer_the_pre_chunk_falls_back_from_is_replaced(
        self, intelligent_chunker, records, mocker
    ) -> None:
        # An earlier release kept rejected answers.
        key = intelligent_chunker.boundary_key(_LONG)
        records.stored[("default", key)] = {
            "response": {"chunk_boundaries": {"line_number": [40]}}
        }
        intelligent_chunker.chunker.invoke = mocker.Mock(
            return_value={"chunk_boundaries": {"line_number": [2]}}
        )

        units = intelligent_chunker.chunk_documents([_doc(_LONG)])

        assert intelligent_chunker.chunker.invoke.call_count == 1
        assert records.stored == {
            ("default", key): {"response": {"chunk_boundaries": {"line_number": [2]}}}
        }
        assert all(
            u.attributes[RECORD_KEYS_ATTRIBUTE] == {CHUNKS_RECORD_KIND: key}
            for u in units
        )

    def test_without_records_nothing_is_read(self, intelligent_chunker, mocker) -> None:
        intelligent_chunker.chunker.invoke = mocker.Mock(
            return_value={"chunk_boundaries": {"line_number": [2]}}
        )
        intelligent_chunker.chunk_documents([_doc(_LONG)])
        intelligent_chunker.chunk_documents([_doc(_LONG)])
        assert intelligent_chunker.chunker.invoke.call_count == 2


class TestBoundaryFingerprint:
    def test_follows_the_chunking_settings_model_and_prompt(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        base = chunk_boundary_fingerprint(Config())
        sized = Config()
        sized.processing.chunking.max_chunk_size += 1
        model = Config(models={"roles": {"chunking": "another-model"}})
        fingerprints = {base, *map(chunk_boundary_fingerprint, (sized, model))}
        monkeypatch.setattr(
            TextChunkingPrompt, "system_prompt_template", "Split the text."
        )
        fingerprints.add(chunk_boundary_fingerprint(Config()))
        assert len(fingerprints) == 4

    def test_ignores_what_only_extraction_reads(self) -> None:
        other = Config()
        other.processing.graph_extraction.entity_types = ["VENDOR"]
        other.processing.gleaning.enabled = not other.processing.gleaning.enabled
        assert chunk_boundary_fingerprint(other) == chunk_boundary_fingerprint(Config())
