# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0
"""Linking a name a query gives to the stored entities a search found.

One rule for every strategy that turns a name into graph entities (local
search's focus seeds, the structured strategy's mention nodes, the MCP
entity lookup): :func:`choose_links` keeps the hits that *are* the name
(:func:`exact_links`: the same ``entity_key``, else the same
``compact_name_key``, else the same :func:`link_key`), else follows its
policy: ``cover`` (structured) keeps the hits whose name covers every term
of it; ``rank`` (local, whose seeding is measured) keeps the top hit above
a score floor unless it is a one-word lookalike.

A search returns its nearest entities for any text (a kNN search always
does, and BM25 matches one shared word), so a score alone cannot tell
"Acme Supplies" from the absent "Zorblax Supplies", nor 가나다 상사 from the
absent 라마바 상사. Coverage can: each term of the name must be a term of
the entity's name, or one spelled alike (``similarity``: the ``difflib``
ratio entity resolution's ``processing.similarity_threshold`` sets, so
"Bexly" finds "Bexley" while "Supplies" never stands for "Zorblax
Supplies"). Terms are the words of the name's :func:`link_key`
(NFKC-casefolded, legal-form designators such as "Inc", "株式会社" or
"شركة" left out); a word is a run of letters, numbers and marks in any
script (``shared.utils.scripts.words``: "टाटा" is one word, not "ट" and
"ट"), and a word in Han, Hangul, Kana or a spaceless alphabet (Thai, Lao,
Myanmar, Khmer, Tai) is read as its character bigrams, since those scripts
write compounds without spaces ("东芝" is covered by "东芝电子", "กรุงเทพ" by
"ธนาคารกรุงเทพ", "라마바상사" is not by "가나다상사").

:func:`link_key` is the ``compact_name_key`` (which already drops the
marks a script writes at will, a middle dot between Han, Hangul or Kana
letters and leading and trailing designators) with the letters a script
writes for one another folded, for the comparison alone (stored keys and
ids keep them: ``Script.letter_variants``: "أ", "إ", "آ" as "ا", "ى" as
"ي", Russian "ё" as "е"). Coverage also leaves Latin accents out ("Cafe"
covers "Café", "Dang" "Đặng": ``shared.utils.scripts.without_latin_accents``).
"""

from __future__ import annotations

import re
from collections.abc import Sequence
from difflib import SequenceMatcher
from typing import Literal

from unified_kg_rag.domain.ingestion.names import compact_name_key
from unified_kg_rag.domain.languages.legal_forms import latin_legal_form
from unified_kg_rag.domain.models import RetrievalResult, SearchType
from unified_kg_rag.shared.utils import entity_key
from unified_kg_rag.shared.utils.scripts import (
    DENSE_SCRIPT_LETTERS,
    SPACELESS_SCRIPT_LETTERS,
    count_graphemes,
    fold_letter_variants,
    has_unspaced_script,
    without_latin_accents,
    word_terms,
    words,
)

__all__ = [
    "SEED_RATIO_VECTOR_WEIGHT",
    "LinkPolicy",
    "choose_links",
    "covers",
    "exact_links",
    "focus_names_anything",
    "focus_seeds",
    "hit_name",
    "link_key",
    "name_terms",
    "seed_floor",
]


def hit_name(hit: RetrievalResult) -> str:
    """The stored name of an entity hit (``""`` without one)."""
    return str((hit.metadata or {}).get("name") or "")


def link_key(name: str) -> str:
    """The key two names that are one are linked by (module docstring)."""
    return fold_letter_variants(compact_name_key(name))


def exact_links(mention: str, hits: Sequence[RetrievalResult]) -> list[RetrievalResult]:
    """The ``hits`` whose stored name is ``mention``: those with its
    ``entity_key``, else (none) those with its ``compact_name_key``, else
    those with its :func:`link_key`, so a folding a later key adds links
    no other entity when one is written as asked ("شركة النور" is the
    company, not "النور")."""
    for key_of in (entity_key, compact_name_key, link_key):
        key = key_of(mention)
        exact = [h for h in hits if key and key_of(hit_name(h)) == key]
        if exact:
            return exact
    return []


def name_terms(name: str) -> frozenset[str]:
    """The terms of ``name`` coverage compares (module docstring), its
    Latin accents left out before its words are told apart: a lowercased
    "İ" is an "i" and a combining dot, which would split "İzmir" ("Izmir"
    covers it)."""
    # A legal form is read as written, before the accents go ("Sá" is no
    # "SA", as ``latin_legal_form`` reads it).
    written = (w for w in link_key(name).split() if latin_legal_form(w) is None)
    return word_terms(without_latin_accents(" ".join(written)))


def covers(name: str, mention: str, similarity: float = 1.0) -> bool:
    """Whether the stored ``name`` covers every term of ``mention``: each
    is a term of ``name`` or, below a ``similarity`` of 1, as alike as that
    to one of them (``difflib`` ratio), compared without Latin accents
    (:func:`name_terms`: "Cafe Central" is covered by "Café Central
    Wien")."""
    wanted = name_terms(mention)
    if not wanted:
        return False
    held = name_terms(name)
    return all(
        term in held
        or (
            similarity < 1.0
            and any(SequenceMatcher(None, term, t).ratio() >= similarity for t in held)
        )
        for term in wanted
    )


def focus_names_anything(
    focus: Sequence[str],
    per_focus: Sequence[Sequence[RetrievalResult]],
    text: str,
) -> bool:
    """Whether an entity focus names anything: some ``focus`` name is a
    stored entity among its own hits ``per_focus`` (:func:`exact_links`),
    is written in the query ``text`` (every term of it a term of ``text``,
    as :func:`covers` compares terms, or the name as it stands,
    :func:`_written_in`), or holds its own top hit's whole name
    (:func:`_holds_name`: a name the model made explicit, "New York City"
    for the stored "New York", 東京都 for 東京, neither written in the
    query).

    A model asked for a query's entities answers a placeholder ("none",
    "N/A", "Empty", in any language) for a query that names none, whatever
    the prompt says: told to write nothing, a 3B model wrote "none" for
    each of 12 entity-free questions, and under three other wordings it
    left 1 of 36 answers empty. A placeholder is no stored name and no word
    of the query, and it holds the whole name of no entity but one spelled
    as it (an exact link), so the focus is read as no focus and the query
    itself is searched, without a word list of placeholders (it would hold
    one language's). A placeholder of several words, one of them a stored
    name, is kept ("N/A" holds a stored "A", 정보 없음 정보), as any focus
    that holds a shorter stored name is. A name a stored one only contains
    does not count: a
    placeholder is a word of many names ("Second to None", "None of the
    Above", 梨なし園), as a part of a name is of other entities' ("York" of
    "New York", 京都 of 東京都), so "Beatles" for the stored "The Beatles"
    is searched as the query, not seeded. A focus with one grounded name
    is kept whole."""
    return any(
        _grounded(name, [h for h in hits if h.source], text)
        for name, hits in zip(focus, per_focus, strict=True)
    )


def _grounded(name: str, hits: Sequence[RetrievalResult], text: str) -> bool:
    """Whether the focus ``name`` is grounded (:func:`focus_names_anything`)
    by its own ranked ``hits`` or the query ``text``."""
    if exact_links(name, hits) or covers(text, name) or _written_in(text, name):
        return True
    top = hit_name(hits[0]) if hits else ""
    return bool(top) and _holds_name(name, top)


def _name_words(name: str) -> list[str]:
    """The words of ``name`` in order, normalized as :func:`name_terms`
    reads them (its legal forms and Latin accents left out)."""
    written = (w for w in link_key(name).split() if latin_legal_form(w) is None)
    return words(without_latin_accents(" ".join(written)))


# A letter or digit of a script that spaces its words. Between two of them a
# word goes on: "5조" is not written in "15조", nor "A사" in "LGA사".
_SPACED = rf"[^\W_{DENSE_SCRIPT_LETTERS}{SPACELESS_SCRIPT_LETTERS}]"
_WORD_EDGE = rf"(?:(?<!{_SPACED})|(?!{_SPACED}))"


def _written_in(text: str, name: str) -> bool:
    """Whether ``text`` writes ``name``, one with a letter of a script
    written without spaces, as it stands, whatever word it is part of there:
    "제5조" in "제5조의". Its terms do not tell: one letter beside a digit or
    a Latin letter makes no bigram, and the next word takes it into one
    ("조의"). A name of one letter is no part of a longer word (金 of 金正恩,
    :func:`_holds_name`)."""
    written, whole = (" ".join(_name_words(t)) for t in (text, name))
    if not has_unspaced_script(whole) or count_graphemes(whole) == 1:
        return False
    return re.search(_WORD_EDGE + re.escape(whole) + _WORD_EDGE, written) is not None


def _holds_name(name: str, part: str) -> bool:
    """Whether ``name`` holds the whole name ``part``: each word of it is a
    word of ``name`` (whole words: "York" is no word of "Yorkshire"), and
    each run of its words in a script written without spaces (Han, Hangul,
    Kana, Thai, ...), joined, starts at a word of ``name`` (东芝 in 东芝电子,
    "아크메 로보틱스" in 아크메로보틱스), not inside one: 京都 is two
    letters of 東京都, not its start, as the bigrams :func:`covers` compares
    would read it. A run of one letter must be a whole word of ``name``: as
    a start it would hold any name that begins with it (金 of 金正恩, 이 of
    이순신, な of the placeholder なし), and it is a whole term of its own
    to :func:`covers` as well. A letter is a character with the marks that
    combine with it (``count_graphemes``: Thai ก็ and ดำ are one letter each,
    ไม่ two)."""
    held, wanted = _name_words(name), _name_words(part)
    if not wanted:
        return False
    tails = ["".join(held[i:]) for i in range(len(held))]
    runs: list[str] = []
    run: list[str] = []
    for word in wanted:
        if has_unspaced_script(word):
            run.append(word)
            continue
        if run:
            runs.append("".join(run))
            run = []
        if word not in held:
            return False
    if run:
        runs.append("".join(run))
    return all(
        (
            r in held
            if count_graphemes(r) == 1
            else any(tail.startswith(r) for tail in tails)
        )
        for r in runs
    )


LinkPolicy = Literal["cover", "rank"]


def _lookalike(name: str, mention: str) -> bool:
    """Whether ``name`` shares a term with ``mention`` but neither covers
    the other: a lexical hit on one shared word ("Acme Supplies" for
    "Zorblax Supplies"), not a semantic or alias hit (no shared term:
    "New York City" for "NYC") nor a part of the name ("Beatles"), the
    terms compared as :func:`covers` compares them ("Nguyen Van An" is
    "Nguyễn Văn An")."""
    held, wanted = name_terms(name), name_terms(mention)
    if not held & wanted:
        return False
    return not (wanted <= held or held <= wanted)


def choose_links(
    mention: str,
    hits: Sequence[RetrievalResult],
    *,
    policy: LinkPolicy,
    limit: int = 1,
    floor: float = 0.0,
    similarity: float = 1.0,
) -> list[RetrievalResult]:
    """The entities ``mention`` links to among a search's ``hits`` (best
    first): every hit that is the name (:func:`exact_links`); else, by
    ``policy``:

    - ``cover`` (the structured strategy's mentions, where an absent name
      must link nothing): at most ``limit`` (0: none) hits that score above
      0 and at least ``floor`` and whose name covers the mention
      (:func:`covers` at ``similarity``);
    - ``rank`` (local search's focus seeds, measured as is): the top hit
      when it scores at least ``floor`` (of the best ties, one whose name
      covers the mention), unless it is a one-word lookalike
      (:func:`_lookalike`); a semantic or alias hit still links.

    Hits without a source never link."""
    named = [h for h in hits if h.source]
    exact = exact_links(mention, named)
    if exact:
        return exact
    if policy == "rank":
        if not named or float(named[0].score or 0.0) < floor:
            return []
        top = float(named[0].score or 0.0)
        tied = [h for h in named if float(h.score or 0.0) == top]
        best = next(
            (h for h in tied if covers(hit_name(h), mention, similarity)), named[0]
        )
        return [] if _lookalike(hit_name(best), mention) else [best]
    chosen: list[RetrievalResult] = []
    for hit in named:
        if len(chosen) >= limit:
            break
        score = float(hit.score or 0.0)
        if (
            score > 0.0
            and score >= floor
            and covers(hit_name(hit), mention, similarity)
        ):
            chosen.append(hit)
    return chosen


# The vector weight the seed_score_ratio scale is set at (the default equal
# weights), where a hit only the vector search found scores at most this
# fraction of one found by both.
SEED_RATIO_VECTOR_WEIGHT = 0.5


def seed_floor(ratio: float, search_type: SearchType, vector_weight: float) -> float:
    """The fraction of the best hit a focus entity's top hit must score to
    seed: ``ratio`` (``search.local_search.seed_score_ratio``) read on the
    scale of equal hybrid weights.

    A hybrid search's fused score of a hit only the kNN search found is at
    most ``vector_weight`` (the weights sum to 1, each side min-max
    normalized to at most 1), against up to 1 for a hit both found. At equal
    weights that cap is 0.5, so a ratio above 0.5 drops such a hit when
    another focus entity matched both ways. The floor maps ``[0, 0.5]``
    linearly onto ``[0, vector_weight]`` and ``[0.5, 1]`` onto
    ``[vector_weight, 1]``: equal weights keep ``ratio`` as is, and any ratio
    above 0.5 stays above the cap at any weights (0.6 is 0.84 at a 0.8
    vector weight, where 0.6 let every vector-only hit seed). A vector or
    lexical search compares raw scores, so the floor is ``ratio`` there.
    """
    if search_type is not SearchType.HYBRID:
        return ratio
    half = SEED_RATIO_VECTOR_WEIGHT
    if ratio <= half:
        return ratio / half * vector_weight
    return vector_weight + (ratio - half) / half * (1.0 - vector_weight)


def focus_seeds(
    focus: Sequence[str], per_focus: Sequence[Sequence[RetrievalResult]], ratio: float
) -> list[RetrievalResult]:
    """The seeds of the focus entities ``focus`` from their own hits
    ``per_focus`` (best first), by ``choose_links``'s ``rank`` policy: a
    focus entity's exact name matches (every entity of that
    ``compact_name_key``), else its top hit if it scores at least ``ratio``
    times the best hit of all and is no one-word lookalike ("Acme Supplies"
    for "Zorblax Supplies"); each seed once, in focus order."""
    best = max((hit.score or 0.0 for hits in per_focus for hit in hits), default=0.0)
    seeds: dict[str, RetrievalResult] = {}
    for name, hits in zip(focus, per_focus, strict=True):
        for hit in choose_links(name, hits, policy="rank", floor=ratio * best):
            seeds.setdefault(str(hit.source), hit)
    return list(seeds.values())
