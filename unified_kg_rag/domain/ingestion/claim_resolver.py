# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0
import calendar
import functools
import re
import time
import unicodedata
from collections import defaultdict
from collections.abc import Callable, Collection, Iterable, Mapping
from datetime import date, datetime, timedelta
from typing import Any

from pydantic import BaseModel

from unified_kg_rag.domain.ingestion.base_processor import merge_attributes
from unified_kg_rag.domain.ingestion.base_resolver import BaseResolver, FuzzyMatcher
from unified_kg_rag.domain.ingestion.descriptions import by_frequency
from unified_kg_rag.domain.ingestion.names import compact_text_key
from unified_kg_rag.domain.languages import profiles
from unified_kg_rag.domain.models import Claim, Entity
from unified_kg_rag.shared import get_logger
from unified_kg_rag.shared.utils import entity_key, generate_stable_id
from unified_kg_rag.shared.utils.common import ascii_digits

# See graph_resolver: log progress every N items instead of pulling tqdm
# (a terminal-UI dependency) into the technology-agnostic domain layer.
_RESOLVE_PROGRESS_EVERY = 2000

logger = get_logger(__name__)


def placeholder_key(text: str | None) -> str:
    """``text`` as the placeholder sets hold it: casefolded, without
    whitespace, so "해당없음" is "해당 없음" and "N / A" is "n/a"."""
    return "".join((text or "").casefold().split())


# What a model writes for "no value", in every language of the registry
# (``LanguageProfile.no_value_words``) and as symbols: the claim prompt asks
# for NONE (an object) or UNKNOWN (a date), but a model writing descriptions
# in the corpus language writes the placeholder in it too.
_NO_VALUE = frozenset(
    {"", "-", "--"}
    | {word for language in profiles() for word in language.no_value_words}
)
# A claim's object when it states none (the claim prompt's NONE): one
# literal for every spelling of "no value", so an object-less claim is kept
# under one identity rather than dropped or split by the word chosen.
NO_OBJECT = "NONE"
# "NA" is also a name (sodium's symbol, say): kept as an object.
_NO_OBJECT_VALUES = _NO_VALUE - {"na"}


def claim_object_value(value: str | None) -> str:
    """A claim's object as extracted: :data:`NO_OBJECT` when absent or a
    placeholder of "no value" (``NONE``, ``UNKNOWN``, ``N/A``, ``없음``,
    ``なし``...), else as written."""
    text = (value or "").strip()
    return NO_OBJECT if placeholder_key(text) in _NO_OBJECT_VALUES else text


# Placeholders for an absent date: "no value" (see ``_NO_VALUE``), and an
# open period's end ("ongoing", "present"), which is no calendar date either
# (``LanguageProfile.open_date_words``).
_UNKNOWN_DATE_VALUES = _NO_VALUE | {
    word for language in profiles() for word in language.open_date_words
}
# An ISO 8601 week ("2024-W03", or with its weekday "2024-W03-2"):
# fromisoformat reads it as its Monday (or that weekday).
_ISO_WEEK = re.compile(r"\d{4}-?W\d{2}(?P<day>-?\d)?", re.IGNORECASE)
# A quarter ("Q3 2022", "Q4-2024", "2022-Q3").
_QUARTER = re.compile(
    r"Q(?P<q>[1-4])[\s,-]*(?P<y>\d{4})|(?P<y2>\d{4})[\s,-]*Q(?P<q2>[1-4])",
    re.IGNORECASE,
)
# What a written-out date may carry that strptime does not read: an ordinal
# suffix ("15th"), dropped, an abbreviation's dot ("Jan.", "Dec.31", "Jan .
# 2024"), read as a space, and a comma spaced otherwise than ", " ("Jan.,
# 2024", "Jan.,2024", "15 ,2024"), respaced.
_ORDINAL = re.compile(r"(?<=\d)(st|nd|rd|th)\b", re.IGNORECASE)
_ABBREVIATION_DOT = re.compile(r"(?<=[A-Za-z])\s*\.")
_COMMA = re.compile(r"\s*,\s*")
# "Sept" is no %b abbreviation.
_SEPT = re.compile(r"\bSept\b", re.IGNORECASE)
# The month names (and their usual abbreviations) of the languages that
# write dates with words (``LanguageProfile.month_words``), read as the
# English names strptime reads.
_MONTH_NAMES = {
    word: month
    for language in profiles()
    for month, words in language.month_words.items()
    for word in words
}
# Words a written-out date carries around its parts in those languages: the
# Spanish and Portuguese "de"/"del" ("15 de marzo de 2024"), the Russian
# year mark ("2024 г.", "2024 года").
_DATE_FILLERS = frozenset(
    word for language in profiles() for word in language.date_fillers
)
_DATE_WORD = re.compile(r"[^\W\d_]+\.?")
# A first-day ordinal: the French "1er", the Spanish and Portuguese "1º".
_FIRST_DAY = re.compile(r"(?<=\b1)(er|º|ª|°)", re.IGNORECASE)
# The day's dot of German ("15. März 2024"), before a month word.
_DAY_DOT = re.compile(r"(?<=\d)\.(?=\s*[^\W\d_])")


def _english_month_words(text: str) -> str:
    """``text`` with the month names of :data:`_MONTH_NAMES` in English and
    the filler words of :data:`_DATE_FILLERS` dropped."""

    def word(match: re.Match[str]) -> str:
        found = match.group(0)
        key = found.rstrip(".").casefold()
        if key in _DATE_FILLERS:
            return " "
        return _MONTH_NAMES.get(key, found)

    return _DATE_WORD.sub(word, _DAY_DOT.sub(" ", _FIRST_DAY.sub("", text)))


def _one_of(words: Iterable[str]) -> str:
    """A regex group matching any of ``words`` (the longest first)."""
    ordered = sorted(set(words), key=lambda word: (-len(word), word))
    return "(?:" + "|".join(map(re.escape, ordered)) + ")"


# A Chinese, Japanese or Korean date: a year, a year and month, or a full
# date written with their unit characters ("2024年3月15日", "2024년 3월 15일",
# "2024年3月"), and a quarter ("2024年第3四半期", "2024年第3季度",
# "2024년 3분기"): the date words of the languages that write them
# (``LanguageProfile.date_units``, ``weekday_words``, ``quarter_words``,
# ``eras``).
_YEAR_UNIT, _MONTH_UNIT, _DAY_UNIT = (
    _one_of(language.date_units[part] for language in profiles() if language.date_units)
    for part in range(3)
)
# A weekday in parentheses after a day: (金), (金曜日), (星期五), (周五), (금),
# (금요일).
_WEEKDAY = (
    r"(?:\s*\("
    + _one_of(word for language in profiles() for word in language.weekday_words)
    + r"\))?"
)
# The first year of each era, so era year n is that year plus n - 1.
_ERA_START = {
    era: start for language in profiles() for era, start in language.eras.items()
}
_FIRST_ERA_YEAR = frozenset(
    word for language in profiles() for word in language.first_era_year_words
)
# An era's year: 令和6年, 平成31年, 元年 its first, the Minguo calendar's 民國113年.
_ERA_YEAR = (
    rf"(?P<era>{_one_of(_ERA_START)})\s*(?P<ey>\d{{1,3}}|{_one_of(_FIRST_ERA_YEAR)})"
)
# A year written with its unit character: four digits, or an era's year.
_CJK_YEAR = rf"(?:{_ERA_YEAR}|(?P<y>\d{{4}}))"
_CJK_DATE = re.compile(
    _CJK_YEAR
    + rf"\s*{_YEAR_UNIT}"
    + rf"(?:\s*(?P<m>\d{{1,2}})\s*{_MONTH_UNIT}(?:\s*(?P<d>\d{{1,2}})\s*{_DAY_UNIT}"
    + _WEEKDAY
    + r")?)?"
)
# The Korean dotted form: 2024. 3. 15. (the last dot optional), and a month
# alone, 2024. 3. (the dot after it optional).
_DOTTED_DATE = re.compile(
    r"(?P<y>\d{4})\s*\.\s*(?P<m>\d{1,2})(?:\s*\.\s*(?P<d>\d{1,2}))?\s*\.?" + _WEEKDAY
)
_QUARTER_PREFIX = _one_of(
    word for language in profiles() for word in language.quarter_prefixes
)
_CJK_QUARTER = re.compile(
    rf"(?:{_ERA_YEAR}\s*{_YEAR_UNIT}|(?P<y>\d{{4}})\s*{_YEAR_UNIT}?)"
    rf"\s*{_QUARTER_PREFIX}?\s*(?P<q>[1-4])\s*"
    + _one_of(word for language in profiles() for word in language.quarter_words)
)


# Written-out dates read as calendar dates besides ISO 8601 (which the claim
# prompt asks for); a month or a year alone reads as its first day (as an
# end date, its last). An all-numeric day/month order is ambiguous and stays
# as written.
_DATE_FORMATS = (
    "%B %d, %Y",
    "%b %d, %Y",
    "%B %d %Y",
    "%b %d %Y",
    "%d %B %Y",
    "%d %b %Y",
    "%d %B, %Y",
    "%d %b, %Y",
    "%Y-%m-%d",
    "%Y/%m/%d",
    "%Y.%m.%d",
    "%B %Y",
    "%b %Y",
    "%B, %Y",
    "%b, %Y",
    "%Y-%m",
    "%Y/%m",
    "%Y",
)


def _last_day(year: int, month: int) -> date:
    return date(year, month, calendar.monthrange(year, month)[1])


@functools.lru_cache(maxsize=1 << 16)
def claim_date_value(value: str | None, *, end: bool = False) -> str | None:
    """A claim date as stored: None when absent or a placeholder such as
    UNKNOWN, TBD, 不明, 미상 or 해당없음 (``_UNKNOWN_DATE_VALUES``, however
    spaced), ``YYYY-MM-DD`` when it reads as a calendar date (ISO
    8601, a time dropped, unpadded ``2024-1-5``, or a written-out date such
    as "January 15th, 2024", "Jan. 15, 2024", "Sept. 3, 2024",
    "15. März 2024", "15 de marzo de 2024" (``_MONTH_NAMES``),
    "2024年3月15日", "2024年3月15日(金)", "令和6年3月15日", "2024년 3월 15일" or
    "2024. 3. 15."), or as a
    coarser period, stored as its first day (an ISO week ``2024-W03`` as its
    Monday, ``Q3 2022`` as 2022-07-01, ``March 2024``/``2024-03`` as
    2024-03-01, ``2024`` as 2024-01-01) or, as an ``end`` date, as its last
    (the week's Sunday, 2022-09-30, 2024-03-31, 2024-12-31: the claim prompt
    asks for ``YYYY-12-31`` for the end of a year), else as written
    (whitespace collapsed; ``10/08/2024``, whose day and month order is
    unknown, say). The decimal digits of every script read as ASCII digits
    ("٢٠٢٤-٠٣-١٥" is 2024-03-15). Applied to its own result (in the same mode) it returns
    it unchanged. Called for every statement of every claim, often with the
    same values: memoised (per mode)."""
    written = " ".join((value or "").split())
    if placeholder_key(written) in _UNKNOWN_DATE_VALUES:
        return None
    # Read in ASCII digits ("٢٠٢٤-٠٣-١٥", "१५ March २०२४"); kept as written
    # when it does not read as a date.
    text = ascii_digits(written)
    if (cjk := _cjk_date_value(text, end=end)) is not None:
        return cjk
    if week := _ISO_WEEK.fullmatch(text):
        text = text.upper()
        try:
            day = datetime.fromisoformat(text).date()
        except ValueError:
            pass
        else:
            if end and week["day"] is None:
                day += timedelta(days=6)
            return day.isoformat()
    try:
        return datetime.fromisoformat(text).date().isoformat()
    except ValueError:
        pass
    if quarter := _QUARTER.fullmatch(text):
        year = int(quarter["y"] or quarter["y2"])
        month = 3 * (int(quarter["q"] or quarter["q2"]) - 1) + 1
        if end:
            return _last_day(year, month + 2).isoformat()
        return f"{year:04d}-{month:02d}-01"
    cleaned = _COMMA.sub(
        ", ",
        " ".join(
            _SEPT.sub(
                "Sep",
                _ABBREVIATION_DOT.sub(
                    " ", _ORDINAL.sub("", _english_month_words(text))
                ),
            ).split()
        ),
    )
    for date_format in _DATE_FORMATS:
        try:
            parsed = datetime.strptime(cleaned, date_format).date()
        except ValueError:
            continue
        if end and "%d" not in date_format:
            # A month, or (no month either) a year: its last day.
            month = 12 if date_format == "%Y" else parsed.month
            parsed = _last_day(parsed.year, month)
        return parsed.isoformat()
    return written


def _cjk_date_value(text: str, *, end: bool) -> str | None:
    """``text`` as ``claim_date_value`` stores it when it is a Chinese,
    Japanese or Korean date or quarter (``_CJK_DATE``, ``_CJK_QUARTER``;
    fullwidth digits read as digits), else None."""
    normalized = unicodedata.normalize("NFKC", text)
    if quarter := _CJK_QUARTER.fullmatch(normalized):
        year, month = _cjk_year(quarter), 3 * (int(quarter["q"]) - 1) + 1
        if end:
            return _last_day(year, month + 2).isoformat()
        return f"{year:04d}-{month:02d}-01"
    found = _CJK_DATE.fullmatch(normalized) or _DOTTED_DATE.fullmatch(normalized)
    if found is None:
        return None
    year = _cjk_year(found)
    try:
        if found["d"] is not None:
            return date(year, int(found["m"]), int(found["d"])).isoformat()
        if found["m"] is None:
            return (date(year, 12, 31) if end else date(year, 1, 1)).isoformat()
        month = int(found["m"])
        return (_last_day(year, month) if end else date(year, month, 1)).isoformat()
    except ValueError:
        # No such day or month ("2024年13月"): kept as written.
        return None


# The claim prompt's statuses (TRUE, FALSE, SUSPECTED, DISPUTED, UNKNOWN),
# lowercase as claims are stored. SUSPECTED is MS GraphRAG's ("the claim is
# not verified"): an allegation a text reports, which a statement that it is
# true or false settles. A claim stated both true and false is disputed;
# unknown states nothing about the claim's truth (the prompt's
# "insufficient information"): it never disagrees with another.
TRUE_STATUS = "true"
FALSE_STATUS = "false"
SUSPECTED_STATUS = "suspected"
DISPUTED_STATUS = "disputed"
UNKNOWN_STATUS = "unknown"
CLAIM_STATUSES = (
    TRUE_STATUS,
    FALSE_STATUS,
    SUSPECTED_STATUS,
    DISPUTED_STATUS,
    UNKNOWN_STATUS,
)

# What a model writes for a status, in every language of the registry
# (``LanguageProfile.claim_statuses``; a model answering in the index
# language may translate the status): the prompt's words and the few words
# that state the same status plainly, casefolded and stripped of punctuation
# and spaces. MS GraphRAG's prompt defines TRUE as "the claim is confirmed"
# and SUSPECTED as "the claim is not verified", and ours DISPUTED as
# "contested by conflicting information": "confirmed" and "verified" are
# true, "denied" and "refuted" false, "uncertain" and "unverified"
# suspected, in every language. Any other word is read as unknown and
# counted (``claim_status_recognised``).
_STATUS_BY_WORD = {
    word: status
    for language in profiles()
    for status, words in language.claim_statuses.items()
    for word in words
}
_STATUS_NOISE = re.compile(r"[\W_]+")


def _status_word(raw: str | None) -> str:
    return _STATUS_NOISE.sub("", unicodedata.normalize("NFKC", raw or "")).casefold()


def claim_status(raw: str | None) -> str:
    """The stored claim status (one of ``CLAIM_STATUSES``) a model's
    ``raw`` status names: the prompt's ``TRUE``, ``FALSE``, ``SUSPECTED``,
    ``DISPUTED`` or ``UNKNOWN``, read case-, punctuation- and
    space-insensitively (``"True."`` is ``true``, ``"Suspected"`` is
    ``suspected``, ``"참"`` is ``true``, ``"불확실"`` is ``suspected``, see
    ``_STATUS_BY_WORD``); ``unknown`` for a missing or unrecognised one."""
    return _STATUS_BY_WORD.get(_status_word(raw), UNKNOWN_STATUS)


def claim_status_recognised(raw: str | None) -> bool:
    """Whether :func:`claim_status` reads ``raw`` as a word it knows (a
    missing status is not an unrecognised one): the claim extractor counts
    the others, read as ``unknown``."""
    word = _status_word(raw)
    return not word or word in _STATUS_BY_WORD


def merge_claim_statuses(statuses: Iterable[str | None]) -> str | None:
    """The status of one claim stated with ``statuses`` (each read with
    :func:`claim_status`; the statements of one claim are restatements of
    one statement, see ``claim_identity_suffix``): ``disputed`` when one says ``disputed`` or they
    state it both ``true`` and ``false``; else ``true`` or ``false`` when
    one states it, which settles a ``suspected`` claim; ``suspected`` when
    one says so; and ``unknown`` only when nothing else is stated (None
    when no status is given). An ``unknown`` status adds nothing to a
    known one.

    Independent of the statements' order and associative: merging a merged
    claim's status with more statements' gives what merging every statement
    gives, so an incremental run that folds a stored claim's status with a
    delta's (``merge_claims``) agrees with a full build.
    """
    present = {claim_status(s) for s in statuses if s}
    if not present:
        return None
    if DISPUTED_STATUS in present or {TRUE_STATUS, FALSE_STATUS} <= present:
        return DISPUTED_STATUS
    for status in (TRUE_STATUS, FALSE_STATUS, SUSPECTED_STATUS):
        if status in present:
            return status
    return UNKNOWN_STATUS


def _cjk_year(found: re.Match[str]) -> int:
    """The Gregorian year of a ``_CJK_YEAR`` match: its digits, or its era's
    first year plus the era year less one (元年 is the first)."""
    era = found.groupdict().get("era")
    if era is None:
        return int(found["y"])
    era_year = 1 if found["ey"] in _FIRST_ERA_YEAR else int(found["ey"])
    return _ERA_START[era] + era_year - 1


def claim_date_key(value: str | None, *, end: bool = False) -> str:
    """A claim date for identity: its stored value (``claim_date_value``,
    in the same mode) casefolded, "" when unknown. A stored date keys as the
    date it was."""
    return (claim_date_value(value, end=end) or "").casefold()


def claim_identity_suffix(
    start_date: str | None, end_date: str | None, description: str | None
) -> str:
    """Date and statement component of a claim's identity.

    Two claims with the same subject, object and type but different dates
    (e.g. two delivery obligations due on different days) are distinct facts;
    keying on the dates keeps them apart instead of collapsing them and keeping
    only one date. A coarse end date keys on the last day of its period
    (``claim_date_value``). The statement (the description's
    ``compact_text_key``) is keyed too: claims of one type about one subject with no object or no
    date (the prompt's NONE and UNKNOWN) are as many claims as statements, as
    MS GraphRAG keeps one row per statement, so "fined for pollution" (TRUE)
    and "accused of bribery" (SUSPECTED) do not merge into one claim of one
    status. A restatement (the same statement up to case, spacing, the
    spacing a dense script leaves optional and a closing stop) still merges.
    """
    start, end = claim_date_key(start_date), claim_date_key(end_date, end=True)
    dates = f":{start}:{end}" if start or end else ""
    statement = compact_text_key(description)
    return f"{dates}|{statement}" if statement else dates


def claim_description(descriptions: Iterable[str | None]) -> str:
    """The description of one claim stated as ``descriptions``: the
    non-empty one most of them write, the smallest on a tie ("" when none;
    ``by_frequency``). They key alike (``claim_identity_suffix``) and differ
    in case or spacing only; the choice is the same whatever their order."""
    return next(iter(by_frequency(descriptions)), "")


def resolved_claim_id(claim: Claim) -> str:
    """Stable id of a claim whose subject (and object) point at entities.

    Keyed on what makes two claims the same fact: the subject entity id, the
    object entity id (or, for a literal object such as an amount or a date,
    its ``entity_key``), the type, the known dates and the statement
    (``claim_identity_suffix``). The extractor's id
    hashes the names as written, so "Acme Inc" and "Acme" gave one claim two
    ids; keyed on the entities, the claim gets the same id whichever spelling
    or document came first, in a full build and across incremental runs.
    """
    object_key = claim.object_id or f"literal:{entity_key(claim.object_name)}"
    return generate_stable_id(
        f"claim:{claim.subject_id}:{object_key}:{(claim.type or '').casefold()}"
        f"{claim_identity_suffix(claim.start_date, claim.end_date, claim.description)}"
    )


def resolve_entity_reference(
    entity_reference: str,
    names_by_key: dict[str, str],
    fuzzy_matcher: FuzzyMatcher,
    stated_in: Callable[[str], bool],
    matches_memo: dict[str, list[tuple[str, float]]] | None = None,
) -> str | None:
    """Return the name of the entity ``entity_reference`` denotes, else None.

    Only an entity ``stated_in`` the claim's text units (extracted there)
    is a candidate, in a full build as in an incremental run, which derives
    a claim against its units' entities only: a claim's subject or object
    that its units' entity extraction did not list does not resolve, though
    another document states the entity. Tried in order: the same
    ``entity_key``, then the guarded fuzzy match of
    :meth:`FuzzyMatcher.find_all_matches` (spelling and legal-form variants
    share a ``compact_name_key`` and score 1.0; a candidate whose identifier
    tokens or head character differ is never returned), the best score
    winning, then the smallest name. The guards matter as much here as in
    entity grouping: "PO 1003" must not become "PO 1002", and a literal
    value must stay a literal value.

    ``matches_memo`` keeps the fuzzy matches of each reference across the
    calls of one resolution: they depend on the reference alone
    (``stated_in`` is applied after), and the same names recur in every
    statement.
    """
    key = entity_key(entity_reference)
    if not key:
        return None
    if key in names_by_key and stated_in(names_by_key[key]):
        return names_by_key[key]
    candidates = (
        matches_memo.get(entity_reference) if matches_memo is not None else None
    )
    if candidates is None:
        candidates = fuzzy_matcher.find_all_matches(entity_reference)
        if matches_memo is not None:
            matches_memo[entity_reference] = candidates
    matches = [match for match in candidates if stated_in(match[0])]
    if not matches:
        return None
    # Equal scores break on the name: the choice does not depend on the order
    # the LSH returns candidates in.
    return min(matches, key=lambda match: (-match[1], match[0]))[0]


def resolve_single_claim(
    claim: Claim,
    names_by_key: dict[str, str],
    ids_by_key: dict[str, str],
    fuzzy_matcher: FuzzyMatcher,
    units_by_name: Mapping[str, Collection[str]],
    matches_memo: dict[str, list[tuple[str, float]]] | None = None,
) -> Claim | None:
    """Point a claim's subject (required) and object (optional) at entities.

    ``names_by_key`` / ``ids_by_key`` map an ``entity_key`` to the entity's
    name and id; ``fuzzy_matcher`` holds the entity names as candidates;
    ``units_by_name`` the text units of each entity name: only an entity
    stated in one of the claim's text units is a candidate
    (:func:`resolve_entity_reference`). A subject that resolves to none
    drops the claim; an object that resolves to none is kept as the
    literal value the claim states. ``matches_memo``: see
    :func:`resolve_entity_reference`.
    """
    claim_units = set(claim.text_unit_ids or [])

    def stated_in(name: str) -> bool:
        return bool(claim_units.intersection(units_by_name.get(name, ())))

    resolved_subject_name = resolve_entity_reference(
        claim.subject_name, names_by_key, fuzzy_matcher, stated_in, matches_memo
    )

    # A claim is anchored to its SUBJECT entity. The object may legitimately be a
    # literal value (a date, amount, status, ...) rather than an extracted
    # entity — claim types like PERFORMANCE/ATTRIBUTE/FINANCIAL/TEMPORAL routinely
    # have non-entity objects. Dropping such claims discards most of the
    # extraction. So we only require the subject to resolve; if the object does
    # not resolve to an entity we keep the claim with object_id=None and the
    # original object text preserved as a literal value.
    if resolved_subject_name is None:
        logger.debug("Dropping claim: subject not an entity: '%s'", claim.subject_name)
        return None

    object_name = resolve_entity_reference(
        claim.object_name, names_by_key, fuzzy_matcher, stated_in, matches_memo
    )
    return claim.model_copy(
        update={
            "subject_id": ids_by_key[entity_key(resolved_subject_name)],
            "subject_name": resolved_subject_name,
            "object_id": ids_by_key[entity_key(object_name)] if object_name else None,
            "object_name": object_name or claim.object_name,
            # Lowercase, as stored and as entity types are; the status read
            # into the prompt's vocabulary (claim_status): a merge counts
            # "TRUE" and "true." as one status.
            "type": claim.type.lower(),
            "status": claim_status(claim.status) if claim.status else claim.status,
        }
    )


class ClaimResolutionStats(BaseModel):
    original_claims: int = 0
    resolved_claims: int = 0
    unresolved_claims: int = 0
    claim_groups_created: int = 0
    processing_time: float = 0.0

    @property
    def reduction_rate(self) -> float:
        if self.original_claims == 0:
            return 0.0
        return (
            (self.original_claims - self.resolved_claims) / self.original_claims
        ) * 100


class ClaimResolver(BaseResolver):
    def resolve(
        self, claims: list[Claim], entities: list[Entity], *args: Any, **kwargs: Any
    ) -> tuple[list[Claim], ClaimResolutionStats]:
        logger.info(
            "Starting claim resolution for %s claims against %s entities",
            len(claims),
            len(entities),
        )
        return self._resolve_claims(claims, entities)

    def _resolve_claims(
        self,
        claims: list[Claim],
        entities: list[Entity],
    ) -> tuple[list[Claim], ClaimResolutionStats]:
        start_time = time.time()
        stats = ClaimResolutionStats(original_claims=len(claims))

        method = self.config.processing.resolution_method.value
        logger.info("Using resolution method: '%s'", method)

        names_by_key: dict[str, str] = {}
        ids_by_key: dict[str, str] = {}
        units_by_name: dict[str, set[str]] = defaultdict(set)
        for entity in entities:
            key = entity_key(entity.name)
            if key:
                names_by_key[key] = entity.name
                ids_by_key[key] = entity.id
                units_by_name[entity.name].update(entity.text_unit_ids or ())

        logger.info("Created normalized entity map with %s entries.", len(ids_by_key))

        # The guarded similarity step stays on whatever
        # processing.fuzzy_entity_resolution says: that flag decides which
        # entities merge, while a claim only points at an existing entity
        # (bounded by processing.resolution_threshold).
        fuzzy_matcher = self._create_fuzzy_matcher(
            candidate_texts=list(names_by_key.values())
        )
        resolved_claims = self._resolve_all_claims(
            claims, names_by_key, ids_by_key, fuzzy_matcher, units_by_name
        )

        claim_groups = self._group_similar_claims(resolved_claims)
        stats.claim_groups_created = len(claim_groups)
        logger.info(
            "Grouped %s claims into %s groups", len(resolved_claims), len(claim_groups)
        )

        merged_claims = []
        for group in claim_groups:
            if group:
                merged_claim = self._merge_claims(group)
                claim_id = resolved_claim_id(merged_claim)
                merged_claims.append(
                    merged_claim.model_copy(
                        update={"id": claim_id, "short_id": claim_id[:8]}
                    )
                )

        stats.resolved_claims = len(merged_claims)
        stats.unresolved_claims = stats.original_claims - len(resolved_claims)
        stats.processing_time = time.time() - start_time

        self._log_completion_summary(stats)
        return merged_claims, stats

    def _resolve_all_claims(
        self,
        claims: list[Claim],
        names_by_key: dict[str, str],
        ids_by_key: dict[str, str],
        fuzzy_matcher: FuzzyMatcher,
        units_by_name: Mapping[str, Collection[str]],
    ) -> list[Claim]:
        """Resolve every claim in input order, in this process.

        A lookup is a dict hit or one guarded fuzzy query, so a worker pool
        costs more than it saves (each task would ship the matcher and the
        entity maps). Input order also fixes which claim of a group is the
        merge's primary.
        """
        resolved_claims = []
        # Per call: the matcher is this call's.
        matches_memo: dict[str, list[tuple[str, float]]] = {}
        total = len(claims)
        for done, claim in enumerate(claims, start=1):
            if self.show_progress and done % _RESOLVE_PROGRESS_EVERY == 0:
                logger.info("  ...resolved %s/%s claims", done, total)
            resolved_claim = resolve_single_claim(
                claim,
                names_by_key,
                ids_by_key,
                fuzzy_matcher,
                units_by_name,
                matches_memo,
            )
            if resolved_claim:
                resolved_claims.append(resolved_claim)

        unresolved_count = total - len(resolved_claims)
        if unresolved_count > 0:
            # DEBUG: a derivation resolves the same statements again on every
            # incremental run; the claim resolution stage warns once.
            logger.debug(
                "Failed to resolve %s out of %s claims", unresolved_count, total
            )
        return resolved_claims

    @staticmethod
    def _group_similar_claims(claims: list[Claim]) -> list[list[Claim]]:
        if not claims:
            return []

        # Grouped by the resolved id: a literal object (object_id None: an
        # amount, date, status) is keyed by its value, so "$100" and "$200"
        # claims stay distinct; dates are part of the identity for the same
        # reason.
        groups_dict: defaultdict[str, list[Claim]] = defaultdict(list)
        for claim in claims:
            groups_dict[resolved_claim_id(claim)].append(claim)

        return list(groups_dict.values())

    def _merge_claims(self, claims: list[Claim]) -> Claim:
        if len(claims) == 1:
            return claims[0]

        primary_claim = claims[0]
        return Claim(
            id=primary_claim.id,
            short_id=primary_claim.short_id,
            subject_id=primary_claim.subject_id,
            subject_name=primary_claim.subject_name,
            object_id=primary_claim.object_id,
            # The most frequent value, the smallest on a tie, and descriptions
            # in that order: the claims' order differs between namespaces.
            object_name=self._get_most_common_value([c.object_name for c in claims])
            or primary_claim.object_name,
            type=self._get_most_common_value([c.type for c in claims])
            or primary_claim.type,
            # Disputed when the statements disagree (merge_claim_statuses).
            status=merge_claim_statuses(c.status for c in claims) or "",
            # As stored, the smallest: the statements of one claim agree on
            # its dates only up to case (claim_date_key), and their order
            # varies.
            start_date=min(
                (v for c in claims if (v := claim_date_value(c.start_date))),
                default=primary_claim.start_date,
            ),
            end_date=min(
                (v for c in claims if (v := claim_date_value(c.end_date, end=True))),
                default=primary_claim.end_date,
            ),
            # One statement (part of the id): its most frequent spelling,
            # the smallest on a tie, as a merge with a stored claim keeps
            # (merge_claims).
            description=claim_description(c.description for c in claims),
            description_embedding=primary_claim.description_embedding,
            text_unit_ids=self._merge_lists(
                [c.text_unit_ids for c in claims if c.text_unit_ids]
            ),
            source_text=self._merge_descriptions(
                by_frequency(c.source_text for c in claims)
            ),
            attributes=merge_attributes([c.attributes for c in claims]),
            # Leave created_at None when unknown (see graph_resolver) so the
            # merge stays a pure function of its inputs.
            created_at=min(
                (c.created_at for c in claims if c.created_at),
                default=None,
            ),
            updated_at=datetime.now(),
        )

    @staticmethod
    def _log_completion_summary(stats: ClaimResolutionStats) -> None:
        logger.info(
            "Claim resolution completed - Processing time: %.2fs",
            stats.processing_time,
        )
        logger.info(
            "Results: %s -> %s claims (%.2f%% reduction, %s groups)",
            stats.original_claims,
            stats.resolved_claims,
            stats.reduction_rate,
            stats.claim_groups_created,
        )
