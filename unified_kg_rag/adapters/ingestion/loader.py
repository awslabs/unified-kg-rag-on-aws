# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0
import hashlib
import logging
import re
import stat
import time
import unicodedata
from collections.abc import Callable
from concurrent.futures import as_completed
from functools import partial
from pathlib import Path
from typing import NamedTuple

from datasketch import MinHash, MinHashLSH
from pydantic import ValidationError

from unified_kg_rag.domain.ingestion.base_resolver import jaccard, lsh_params
from unified_kg_rag.domain.ingestion.cache_keys import is_excluded_source_path
from unified_kg_rag.domain.ingestion.document_identity import (
    PRE_PARSED_SUFFIX,
    RELATIVE_PATH_KEY,
    keyed_relative_path,
)
from unified_kg_rag.domain.languages import profiles
from unified_kg_rag.domain.models import Constants, Document
from unified_kg_rag.domain.models.document import (
    IGNORED_METADATA_KEY,
    RUN_METADATA_KEYS,
    ignore_metadata_keys,
)
from unified_kg_rag.domain.retrieval.source_fields import (
    document_filter_keys_refusal,
    document_filter_values_refusal,
)
from unified_kg_rag.shared import get_logger
from unified_kg_rag.shared.exceptions import ConfigurationError
from unified_kg_rag.shared.logging import log_failure
from unified_kg_rag.shared.utils import (
    default_max_workers,
    first_names,
    lone_surrogate,
    strip_invisible,
)
from unified_kg_rag.shared.utils.common import ascii_digits
from unified_kg_rag.shared.utils.concurrency import (
    ContextThreadPoolExecutor,
    preload_in_forkserver,
    process_pool,
    shut_down_after,
)
from unified_kg_rag.shared.utils.files import FileListing, list_files
from unified_kg_rag.shared.utils.scripts import script_named, script_of
from unified_kg_rag.shared.utils.validation import format_validation_errors

logger = get_logger(__name__)

# Its pool's tasks live here: imported by the forkserver whichever pool of
# the run (document loading, graph resolution) starts it.
preload_in_forkserver(__name__)


def document_shingles(content: str, n_grams: int) -> frozenset[str]:
    """The character ``n_grams`` of ``content`` (empty for a text shorter
    than one): what deduplication compares."""
    return frozenset(
        content[j : j + n_grams] for j in range(len(content) - n_grams + 1)
    )


def compute_minhash(
    doc_info: tuple[int, str], num_permutations: int, n_grams: int
) -> tuple[int, MinHash, str] | None:
    """A document's MinHash of its character ``n_grams`` and the digest of
    its numbers (:func:`numbers_digest`), or None for a text shorter than
    one shingle."""
    doc_index, content = doc_info
    shingles = document_shingles(content or "", n_grams)
    if not shingles:
        return None

    minhash = MinHash(num_perm=num_permutations)
    minhash.update_batch([shingle.encode("utf8") for shingle in shingles])

    return doc_index, minhash, numbers_digest(content)


_HAN = script_named("han")


def _han_numerals() -> str:
    """The Han numerals of the language profiles (``counter_numerals``,
    ``numeral_multipliers``, ``sum_numerals``; 〇, a numeral of no script's letters, too).
    """
    return "".join(
        dict.fromkeys(
            ch
            for language in profiles()
            for ch in (
                *language.counter_numerals,
                *language.numeral_multipliers,
                *sorted(language.sum_numerals),
            )
            if len(ch) == 1 and script_of(ch) in (_HAN, None)
        )
    )


# A run of digits of any script, or of Han numerals (三万, 二〇二六, 三ヶ月,
# 壹拾万). One numeral alone is read too, whatever follows it: the units a
# number stands before are an open list (月, ヶ月, 平方米, 折, ...). It is
# also part of ordinary words (一起 "together", 统一 "unify"), so an edit of
# such a word keeps a copy: an extra document indexed, not one lost.
# Hangul number words (삼백만) are ordinary syllables and are not read.
_NUMBER = re.compile(rf"\d+|[{_han_numerals()}]+")


def numbers_digest(text: str) -> str:
    """A digest of the numbers ``text`` holds, in their order: two documents
    with the same numbers (amounts, dates, ids) in the same order share it.

    Template documents (two contracts of one form) differ in a few amounts
    and dates within a text of thousands of characters, so their shingle
    similarity alone reads them as copies of each other; two dates or line
    amounts swapped make another document too.
    """
    numbers = [
        ascii_digits(run)
        for run in _NUMBER.findall(unicodedata.normalize("NFKC", text))
    ]
    return hashlib.sha256("\x00".join(numbers).encode("utf-8")).hexdigest()


# Near-duplicate detection of ``processing.deduplicate``: an LSH index of
# 128-permutation MinHashes of the documents' character 3-gram sets proposes
# pairs (the resolver's layout, ``lsh_params``), their exact Jaccard
# similarity decides.
DEDUP_MINHASH_PERMUTATIONS = 128
DEDUP_N_GRAMS = 3
# The dropped documents a WARNING names at most (the rest are counted).
_DROPPED_NAMED = 20


class _Unloaded(NamedTuple):
    """A file the loader did not load, and the source path its JSON records
    (``file_path``), when it records one (``Document.recorded_file_path``)."""

    recorded_path: str | None


def _refusal(document: Document) -> str | None:
    """What of a pre-parsed ``document`` no store can hold, or its filters may
    not give, or that says it is no whole one (``error_info``), naming no key
    or value of it; ``None`` when all of it stands.

    The rules an ``InputDocument`` and a seed graph follow for the filter
    keys and for text that is not valid Unicode. The rest of its metadata is
    not checked: no store gets it."""
    if document.is_error:
        return "an error_info (what wrote it failed to process the document)"
    texts = {
        "page_content": document.page_content,
        "file_name": document.file_name,
        "file_path": document.file_path,
        f"metadata.{Constants.INDEX.value}": document.metadata.get(
            Constants.INDEX.value
        ),
    }
    for name, text in texts.items():
        if isinstance(text, str) and (found := lone_surrogate(text)):
            return f"a {name} that is not valid Unicode ({found})"
    filters = document.metadata.get(Constants.FILTERS.value)
    if not isinstance(filters, dict):
        return None
    return document_filter_keys_refusal(filters) or document_filter_values_refusal(
        filters.values()
    )


def _may_hold_one(path: Path) -> bool:
    """Whether the unread ``path`` may be or hold a pre-parsed file: one by
    its name, a folder, and what cannot be looked at (a mount that went away),
    which may be a folder. Nothing is at the path of a name that is not UTF-8
    (``utf8_path`` escapes it): no file below such a folder is read either."""
    if path.suffix.lower() == PRE_PARSED_SUFFIX:
        return True
    try:
        return stat.S_ISDIR(path.stat().st_mode)
    except FileNotFoundError:
        return False
    except OSError:
        return True


class DirectoryLoader:
    """Load pre-parsed ``Document`` JSON files from a directory (recursively).

    Used by the loading stage when the parsing stage did not run; the stage
    also calls :meth:`deduplicate_documents` on the run's documents.

    :attr:`failed_files` are the files it did not load, with the files and
    folders it could not read (:attr:`unread`), and
    :attr:`recorded_paths` what each of them records of its document: the
    source path (``file_path``) a pre-parsed document is keyed by when it
    lies under the corpus root, so an incremental run keeps the document
    that path keys (``incremental.run_registry_scope``), or ``None`` for one
    not read and for a file that records none (not JSON, no ``file_path``),
    which may hold any document keyed so
    (``delta_detector.detect_delta``'s ``unread_files``).
    """

    SUPPORTED_EXTENSIONS = frozenset({PRE_PARSED_SUFFIX})

    def __init__(self, source_directory: str | Path):
        self.source_directory = Path(source_directory).resolve()
        self.max_workers = default_max_workers()
        self.failed_files: list[str] = []
        self.recorded_paths: dict[str, str | None] = {}
        self.unread: list[str] = []

    def load(self, files: list[Path] | None = None) -> list[Document]:
        """The documents of ``files``, what :meth:`discover_files` returned
        (called here when not given)."""
        start_time = time.time()
        logger.info("Starting document loading from: '%s'", self.source_directory)

        self._validate_directory()
        discovered_files = self.discover_files() if files is None else files
        self.recorded_paths = dict.fromkeys(self.unread)
        self.failed_files = sorted(self.recorded_paths)

        if not discovered_files:
            logger.warning("No supported files found in '%s'.", self.source_directory)
            return []

        logger.info("Discovered %s files", len(discovered_files))

        docs, failed_paths = self._load_files_concurrently(discovered_files)
        docs = self._with_text(docs, failed_paths)
        self.recorded_paths.update(
            (str(path), recorded) for path, recorded in failed_paths.items()
        )
        self.failed_files = sorted(self.recorded_paths)

        success_rate = (
            (len(docs) / len(discovered_files)) * 100 if discovered_files else 0
        )
        elapsed_time = time.time() - start_time

        logger.info(
            "Document loading completed in %.2fs. Success: %s/%s (%.1f%%)",
            elapsed_time,
            len(docs),
            len(discovered_files),
            success_rate,
        )

        if failed_paths:
            logger.warning("Failed to load %s files", len(failed_paths))

        return docs

    def _validate_directory(self) -> None:
        if not self.source_directory.exists():
            raise FileNotFoundError(
                f"Directory does not exist: '{self.source_directory}'"
            )
        if not self.source_directory.is_dir():
            raise ConfigurationError(
                f"Path is not a valid directory: '{self.source_directory}'"
            )

    def discover_files(self, listing: FileListing | None = None) -> list[Path]:
        """The pre-parsed files below the directory, sorted (of ``listing``,
        the caller's of it, which may name other files too; listed here when
        not given), noting the folders and the pre-parsed files that could not
        be read (:attr:`unread`)."""
        root = self.source_directory
        files, unread = listing or list_files(root, suffixes=self.SUPPORTED_EXTENSIONS)
        self.unread = [str(p) for p in map(root.joinpath, unread) if _may_hold_one(p)]
        # Hidden paths and __pycache__ follow the rule discovery and the
        # corpus fingerprint use; only the part below the root is tested, so
        # a hidden ancestor of the source directory does not hide the corpus.
        return [
            path
            for path in map(root.joinpath, files)
            if path.suffix.lower() in self.SUPPORTED_EXTENSIONS
            and not is_excluded_source_path(path, root, root)
        ]

    def _load_files_concurrently(
        self, file_paths: list[Path]
    ) -> tuple[list[Document], dict[Path, str | None]]:
        """Load every file; documents come back in ``file_paths`` order,
        with the files not loaded and the source path each records
        (:class:`_Unloaded`).

        Completion order would make which copy deduplication keeps, and the
        order of everything downstream, vary from run to run.
        """
        documents: list[Document] = []
        failed_paths: dict[Path, str | None] = {}

        with ContextThreadPoolExecutor(max_workers=self.max_workers) as executor:
            futures = [
                (path, executor.submit(self._load_and_enrich_single, path))
                for path in file_paths
            ]
            for path, future in futures:
                try:
                    loaded = future.result()
                except Exception as e:  # noqa: BLE001 - isolate one file's failure
                    log_failure(
                        logger,
                        logging.ERROR,
                        "Error processing file '%s': %s",
                        path,
                        error=e,
                        traceback=True,
                    )
                    loaded = _Unloaded(Document.recorded_file_path(path))
                if isinstance(loaded, Document):
                    documents.append(loaded)
                else:
                    failed_paths[path] = loaded.recorded_path

        return documents, failed_paths

    def _with_text(
        self, documents: list[Document], failed_paths: dict[Path, str | None]
    ) -> list[Document]:
        """The ``documents`` that give text. One without has nothing to
        index, and loaded it replaced what its document had indexed by
        nothing.

        It is added to ``failed_paths``, as the parsing stage counts a file
        that parses to no text (an OCR that found none, say), unless another
        file gives text of the source it records (``file_path``, wherever
        that lies): then it is a blank page of that source. One that records
        none (null, blank) is a page of nothing."""
        with_text: list[Document] = []
        blank: list[Document] = []
        for document in documents:
            given = strip_invisible(document.page_content)
            (with_text if given else blank).append(document)
        if not blank:
            return documents
        root = self.source_directory
        sources = {keyed_relative_path(d.file_path, root) for d in with_text}
        pages = 0
        for document in blank:
            path = root / document.metadata[RELATIVE_PATH_KEY]
            recorded = Document.recorded_file_path(path)
            if recorded and keyed_relative_path(recorded, root) in sources:
                pages += 1
                continue
            failed_paths[path] = recorded
            logger.warning(
                "Pre-parsed document '%s' gives no text: not loaded; fix the "
                "file, or remove it when its document is gone",
                path,
            )
        if pages:
            logger.info(
                "%d pre-parsed files without text are blank pages: other files "
                "give the text of their source",
                pages,
            )
        return with_text

    def _load_and_enrich_single(self, file_path: Path) -> Document | _Unloaded:
        try:
            doc = self.load_single(file_path)
        except ValidationError as e:  # names the fields, not their values
            logger.warning(
                "Failed to load document '%s': %s",
                file_path,
                format_validation_errors("", e),
            )
            return _Unloaded(Document.recorded_file_path(file_path))
        except Exception as e:  # noqa: BLE001 - isolate one file's failure
            log_failure(
                logger,
                logging.WARNING,
                "Failed to load document '%s': %s",
                file_path,
                error=e,
            )
            return _Unloaded(Document.recorded_file_path(file_path))
        try:
            # A failed file, not a failed run, and its document keeps what it
            # indexed before.
            if refusal := _refusal(doc):
                logger.warning(
                    "Pre-parsed document '%s' gives %s: not loaded; fix the file",
                    file_path,
                    refusal,
                )
                return _Unloaded(Document.recorded_file_path(file_path))
            # Only the run makes a stand-in for a file it did not parse (the
            # run parses the file a stand-in's file_path names) or a seed
            # graph's shard; the document's own index and filters stand.
            if ignored := ignore_metadata_keys(doc.metadata, RUN_METADATA_KEYS):
                logger.warning(
                    "Pre-parsed document '%s' holds metadata keys that only a "
                    "run sets (%s): ignored, kept under its %r metadata",
                    file_path,
                    ", ".join(ignored),
                    IGNORED_METADATA_KEY,
                )
            doc.metadata.update(
                {
                    "source_directory": str(self.source_directory),
                    RELATIVE_PATH_KEY: str(
                        file_path.relative_to(self.source_directory)
                    ),
                    "file_extension": file_path.suffix,
                    "file_size": file_path.stat().st_size,
                }
            )
            return doc
        except Exception as e:  # noqa: BLE001 - isolate one file's failure
            log_failure(
                logger,
                logging.WARNING,
                "Failed to load document '%s': %s",
                file_path,
                error=e,
            )
            return _Unloaded(doc.file_path)

    def load_single(self, file_path: Path) -> Document:
        return Document.from_json_file(file_path)

    def deduplicate_documents(
        self,
        documents: list[Document],
        *,
        threshold: float,
        keep: Callable[[Document], bool] | None = None,
        avoid: Callable[[Document], bool] | None = None,
    ) -> list[Document]:
        """MinHash near-duplicate removal for documents loaded elsewhere.

        Two documents are near-duplicates when their 3-gram similarity is
        at least ``threshold`` and they hold the same numbers
        (:func:`numbers_digest`): a form filled in twice is two documents.
        Of two near-duplicates the earlier one is kept, except that a document
        ``keep`` accepts wins over one it rejects (an incremental run keeps
        the already-indexed copy) and one ``avoid`` accepts loses to any other
        (a copy whose indexing failed). The survivors keep their input order;
        a WARNING names each dropped document and the one it copies.
        """
        if len(documents) < 2:
            return documents

        logger.info("Starting deduplication for %s documents", len(documents))

        signatures = self._compute_minhashes(documents)
        if not signatures:
            logger.warning("No MinHashes computed, skipping deduplication")
            return documents

        # Rank = keep order: kept documents first, avoided ones last, then
        # input order.
        order = sorted(
            range(len(documents)),
            key=lambda i: (
                not (keep and keep(documents[i])),
                bool(avoid and avoid(documents[i])),
            ),
        )
        rank = {doc_index: position for position, doc_index in enumerate(order)}
        duplicates = self._find_duplicates(
            signatures, [d.page_content for d in documents], rank, threshold
        )
        if not duplicates:
            logger.info("No duplicates found")
            return documents
        duplicate_indices = set(duplicates)
        named = [
            f"'{_label(documents[index])}' (of '{_label(documents[original])}', "
            f"similarity {similarity:.2f})"
            for index, (original, similarity) in sorted(duplicates.items())
        ]
        logger.warning(
            "Deduplication dropped %d near-duplicate document(s) "
            "(processing.deduplicate_similarity_threshold %.2f): %s",
            len(named),
            threshold,
            first_names(named, _DROPPED_NAMED),
        )

        unique_docs = [
            doc for i, doc in enumerate(documents) if i not in duplicate_indices
        ]

        logger.info(
            "Deduplication completed: removed %s duplicates, kept %s unique documents",
            len(duplicate_indices),
            len(unique_docs),
        )

        return unique_docs

    def _compute_minhashes(
        self, documents: list[Document]
    ) -> dict[int, tuple[MinHash, str]]:
        """Each document's MinHash and numbers digest, by its index."""
        minhashes: dict[int, tuple[MinHash, str]] = {}
        compute_func = partial(
            compute_minhash,
            num_permutations=DEDUP_MINHASH_PERMUTATIONS,
            n_grams=DEDUP_N_GRAMS,
        )

        with shut_down_after(
            process_pool(self.max_workers, preload=(__name__,))
        ) as executor:
            tasks = {
                executor.submit(compute_func, (i, doc.page_content)): i
                for i, doc in enumerate(documents)
            }

            failures = 0
            for future in as_completed(tasks):
                try:
                    if result := future.result():
                        minhashes[result[0]] = (result[1], result[2])
                except Exception as e:  # noqa: BLE001 - isolate one document's failure
                    failures += 1
                    log_failure(
                        logger,
                        logging.WARNING,
                        "MinHash computation failed for document %s: %s",
                        tasks[future],
                        error=e,
                    )

        # A document with no MinHash is silently excluded from the LSH index and
        # can never be flagged as a duplicate, so a high failure rate means dedup
        # quietly under-removes. Surface the aggregate at error level (not just
        # per-doc warnings) so a half-failed pass does not read as successful.
        if failures and tasks:
            rate = failures / len(tasks)
            log = logger.error if rate >= 0.1 else logger.warning
            log(
                "MinHash computation failed for %s/%s documents (%.0f%%); "
                "those documents are excluded from deduplication",
                failures,
                len(tasks),
                rate * 100,
            )

        logger.debug("Computed MinHashes for %s documents", len(minhashes))
        return minhashes

    def _find_duplicates(
        self,
        signatures: dict[int, tuple[MinHash, str]],
        texts: list[str],
        rank: dict[int, int],
        threshold: float,
    ) -> dict[int, tuple[int, float]]:
        """The indices to drop, each with the index it copies and their
        similarity: of each near-duplicate pair, the later-ranked one.

        The LSH index proposes pairs, at the threshold 99% of them; the
        exact Jaccard similarity of their ``texts``' shingle sets decides
        (the MinHash estimate is off by a few hundredths either way). Only
        proposed documents' shingle sets are built, and each is freed once
        no later pair needs it: a dropped copy's when it is dropped, a kept
        document's after its own pairs (it ranks before every document left).
        """
        lsh = MinHashLSH(
            threshold=threshold,
            num_perm=DEDUP_MINHASH_PERMUTATIONS,
            params=lsh_params(threshold, DEDUP_MINHASH_PERMUTATIONS),
        )
        for doc_idx, (minhash, _) in signatures.items():
            lsh.insert(doc_idx, minhash)

        shingles: dict[int, frozenset[str]] = {}

        def shingles_of(index: int) -> frozenset[str]:
            if index not in shingles:
                shingles[index] = document_shingles(texts[index], DEDUP_N_GRAMS)
            return shingles[index]

        duplicates: dict[int, tuple[int, float]] = {}
        for doc_idx in sorted(signatures, key=rank.__getitem__):
            if doc_idx in duplicates:
                continue
            minhash, numbers = signatures[doc_idx]
            for other in lsh.query(minhash):
                if (
                    not isinstance(other, int)
                    or other in duplicates
                    or rank[doc_idx] >= rank[other]
                    or signatures[other][1] != numbers
                ):
                    continue
                similarity = jaccard(shingles_of(doc_idx), shingles_of(other))
                if similarity >= threshold:
                    duplicates[other] = (doc_idx, similarity)
                    shingles.pop(other, None)
            shingles.pop(doc_idx, None)
        return duplicates


def _label(document: Document) -> str:
    """How a WARNING names ``document``: its file name, else its path."""
    return document.file_name or document.file_path
