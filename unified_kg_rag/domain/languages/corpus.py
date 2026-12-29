# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0
"""Which language a corpus sample is in, against the configured
``processing.translation.source_language``.

Pure: the sample's letters are counted by script (``shared.utils.scripts``)
and its words kept, and each document's language is read by the rule a
query's is (:func:`~unified_kg_rag.domain.languages.detection.script_language`):
Han, Hangul and Kana by their shares (Korean written with Hanja is Korean),
a script one language writes as that language (Cyrillic, Arabic, Thai, ...),
and the languages of one script (Latin) by their function words. Each
document votes first for the script group most of its text is in (by what
its letters carry in tokens, ``ScriptCounts.share``: one measure for the
group and its majority), and
for a language only when that language is written in the group; the corpus
reads as the language of the group most documents are written in: pooled,
one Korean document's Hangul runs outweighed the function words of several
English ones, and an English document too terse to decide, or quoting a
Korean file name, voted for no language or for Korean. Wide margins keep a
technical corpus quoting another script from being judged by its quotes.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Iterable
from dataclasses import dataclass
from itertools import islice
from typing import TypeVar

from unified_kg_rag.domain.languages.codes import LanguageCode
from unified_kg_rag.domain.languages.detection import (
    TextEvidence,
    language_in_script,
    script_language,
    text_evidence,
)
from unified_kg_rag.domain.languages.registry import language_name, profile
from unified_kg_rag.shared.utils.scripts import (
    ScriptCounts,
    Spacing,
    script_named,
)

__all__ = [
    "CorpusSample",
    "corpus_language",
    "corpus_sample",
    "corpus_source_language",
    "sample_split",
    "source_language_mismatch",
]

# What is read of a sample: the first characters of its first documents.
SAMPLE_DOCUMENTS = 20
SAMPLE_CHARS = 2000
# Letters carrying fewer tokens than this (``ScriptCounts.carried``: forty
# Latin letters, ten Han characters or Hangul syllables) decide nothing (a
# corpus of tables, numbers); a two-sentence sample still decides. Counted
# in letters, one short Chinese document of 38 characters cast no vote.
_MIN_TOKENS = 10
# A corpus whose text (in tokens, ``ScriptCounts.share``) is less than
# this share in the configured language's script disagrees with the
# setting, and a language is read only from a script holding more than the
# majority of it. Wide margins:
# technical Korean or Japanese text carries Latin terms, and an English
# corpus may quote names in Han or Hangul.
_MINORITY = 0.2
_MAJORITY = 0.5
# The least share of a text's words that are function words of its language.
# A text in a language without a profile holds a few of a profiled one's
# (Polish reads as Portuguese). Of samples of public passages, those of some
# sixty such languages hold up to 0.11, but for Catalan (it reads as Spanish),
# and those of the profiled ones 0.15 and more. Tables of names hold less in
# any language, and are then read as none.
_FUNCTION_WORDS = 0.1

_T = TypeVar("_T")


@dataclass(frozen=True)
class CorpusSample:
    """What a corpus sample's texts tell of their language: the evidence of
    each (``detection.text_evidence``) and of all of them."""

    documents: tuple[TextEvidence, ...]
    pooled: TextEvidence

    @property
    def counts(self) -> ScriptCounts:
        """The letters of all the sampled texts, by script."""
        return self.pooled.counts


def corpus_sample(texts: Iterable[str]) -> CorpusSample:
    """The first :data:`SAMPLE_CHARS` characters of each of the first
    :data:`SAMPLE_DOCUMENTS` texts, as the evidence of their language."""
    sampled = [text[:SAMPLE_CHARS] for text in islice(texts, SAMPLE_DOCUMENTS)]
    return CorpusSample(
        tuple(text_evidence([text]) for text in sampled), text_evidence(sampled)
    )


def sample_split(read: int, unread: int) -> tuple[int, int]:
    """How many of a sample's :data:`SAMPLE_DOCUMENTS` texts are of the
    ``read`` documents (an incremental run's delta) and how many of the
    stored text of the ``unread`` ones (the unchanged): each part its share
    of the corpus, one at least of a part that has any. One short delta
    document is then not the sample of a corpus of thousands."""
    total = read + unread
    if not total:
        return 0, 0
    of_read = min(read, max(1 if read else 0, round(SAMPLE_DOCUMENTS * read / total)))
    return of_read, min(unread, SAMPLE_DOCUMENTS - of_read)


def _group(script: str | None) -> str | None:
    """``script`` as ``ScriptCounts.dominant`` groups it: the dense ones
    as ``"dense"``; ``None`` for no known script (a language without a
    profile)."""
    if script is None:
        return None
    return "dense" if script_named(script).spacing is Spacing.DENSE else script


def _script_label(group: str) -> str:
    return "Hangul, Kana or Han" if group == "dense" else group.capitalize()


def _evidence_vote(
    evidence: TextEvidence, fallback: LanguageCode | None
) -> tuple[str, LanguageCode | None] | None:
    """The script group ``evidence`` is written in (``ScriptCounts.dominant``)
    and the language it reads as (``script_language``; ``fallback`` breaks
    a function-word tie) when that language is written in the group, else
    ``None`` with the group (undecided: a terse English text of few
    function words, or one quoting a Korean file name, is still a Latin
    text); ``None`` when its letters are too few or no group holds the
    majority of what they carry."""
    counts = evidence.counts
    if counts.carried < _MIN_TOKENS:
        return None
    dominant = counts.dominant()
    if dominant is None or counts.share(dominant) <= _MAJORITY:
        return None
    language = script_language(evidence, fallback)
    if language is not None and _group(profile(language).script) != dominant:
        language = None
    return dominant, language


def _most(votes: Counter[_T], fallback: _T | None) -> tuple[_T | None, bool]:
    """The one of ``votes`` cast most (``fallback`` among those tied, else
    ``None``), and whether any vote was cast."""
    if not votes:
        return None, False
    most = max(votes.values())
    leaders = [vote for vote, count in votes.items() if count == most]
    if len(leaders) == 1:
        return leaders[0], True
    return (fallback if fallback in leaders else None), True


def corpus_language(
    sample: CorpusSample, fallback: LanguageCode | None = None
) -> LanguageCode | None:
    """The language of the script group most of ``sample``'s documents are
    written in (:func:`_evidence_vote`): the language most of that group's
    documents read as, else (none of them decided, a corpus of terse
    technical English) the one their group's letters read as pooled;
    ``fallback`` among those tied, else ``None``. When no document decides
    alone (a corpus of a few short sentences), the language all of them
    read as."""
    fallback_group = None if fallback is None else _group(profile(fallback).script)
    votes = [
        vote
        for document in sample.documents
        if (vote := _evidence_vote(document, fallback)) is not None
    ]
    if not votes:
        pooled = _evidence_vote(sample.pooled, fallback)
        return None if pooled is None else pooled[1]
    group, _ = _most(Counter(group for group, _ in votes), fallback_group)
    if group is None:
        return None
    language, decided = _most(
        Counter(
            language
            for voted, language in votes
            if voted == group and language is not None
        ),
        fallback,
    )
    if decided:
        return language
    return language_in_script(sample.pooled, group, fallback)


def _profiled_language(
    sample: CorpusSample, fallback: LanguageCode | None = None
) -> LanguageCode | None:
    """:func:`corpus_language`, or ``None`` when too few of the sample's words
    are function words of it (:data:`_FUNCTION_WORDS`): the text may be in a
    language without a profile."""
    language = corpus_language(sample, fallback)
    if language is None:
        return None
    own = profile(language).function_words
    words = sample.pooled.words
    if own and sum(word in own for word in words) < _FUNCTION_WORDS * len(words):
        return None
    return language


def source_language_mismatch(
    sample: CorpusSample, source_language: LanguageCode
) -> str | None:
    """Why ``sample`` disagrees with ``source_language``, or ``None``: little
    of its text is in that language's script, or it reads as another
    language; never when it reads as ``source_language`` (a Korean text
    that is mostly code). A language without a profile has no known
    script, so only the words of a profiled one (an English corpus under
    ``sw``) show it wrong (``detection.language_in_script``)."""
    counts = sample.counts
    if counts.carried < _MIN_TOKENS:
        return None
    group = _group(profile(source_language).script)
    detected = _profiled_language(sample, source_language)
    if detected is source_language:
        return None
    setting = (
        "processing.translation.source_language is "
        f"'{source_language.value}' ({language_name(source_language.value)})"
    )
    if group is None:
        if detected is None:
            return None
        return (
            f"the sampled text reads as {language_name(detected.value)}, but "
            f"{setting}: set it to '{detected.value}'{_INDEX_LANGUAGE_FIX}"
        )
    share = counts.share(group)
    if share < _MINORITY:
        fix = (
            f"set it to '{detected.value}'"
            if detected is not None
            else "set it to the corpus language"
        )
        return (
            f"only {share:.0%} of the sampled text is {_script_label(group)}, "
            f"but {setting}: {fix}{_INDEX_LANGUAGE_FIX}"
        )
    if detected is not None:
        return (
            f"the sampled text reads as {language_name(detected.value)} "
            f"({share:.0%} of it {_script_label(group)}), but {setting}: "
            f"set it to '{detected.value}'{_INDEX_LANGUAGE_FIX}"
        )
    return None


# The rest of the fix (index_language): the source language alone, with the
# default translation on, makes the next build translate the corpus into the
# target language, and queries are translated into that one; a namespace
# has one index language, so a corpus in several needs one per language.
_INDEX_LANGUAGE_FIX = (
    ", and processing.translation.enabled to false to index the corpus as "
    "written (with translation on, the next build translates it into "
    "processing.translation.target_language, and queries are searched in "
    "that language); a corpus in several languages takes one namespace per "
    "language, or translation (docs/guides/multilingual.md)"
)


def corpus_source_language(
    texts: Iterable[str], named: str | None = None
) -> LanguageCode | None:
    """The ``source_language`` a corpus sample reads as
    (:func:`_profiled_language`), else the supported language ``named`` (a
    profile's "Korean" or "ko"), else ``None``."""
    if (detected := _profiled_language(corpus_sample(texts))) is not None:
        return detected
    wanted = (named or "").strip().lower()
    for code in LanguageCode:
        if wanted in (code.value, language_name(code.value).lower()):
            return code
    return None
