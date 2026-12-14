# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0
"""The language profiles, by code.

Adding a language: a module under ``profiles/`` with its ``PROFILE`` (read
from the package, no list to edit) and its code in ``LanguageCode``;
``tests/unit/test_languages.py`` lists what each profile holds and which
gaps are known.
"""

from __future__ import annotations

import importlib
import pkgutil
from collections.abc import Iterator, Mapping
from functools import cache
from pathlib import Path
from types import MappingProxyType

from unified_kg_rag.domain.languages.codes import LanguageCode
from unified_kg_rag.domain.languages.profile import LanguageProfile

__all__ = [
    "BUILT_IN_ANALYZERS",
    "PROFILES",
    "SEGMENTING_ANALYZERS",
    "language_name",
    "profile",
    "profiles",
]

# OpenSearch's built-in language analyzers of codes without a profile (the
# primary subtag): such a code's text fields get its language's stemming
# and stop words instead of ``standard``. Regions are dropped before
# (``pt-BR`` is ``pt``, a profile), so ``brazilian`` is not reached.
# OpenSearch has one Norwegian analyzer, whose stemmer and stop words are
# Bokmål's: Nynorsk (``nn``) takes it as the closest one OpenSearch has
# (unmeasured against ``standard``; docs/guides/multilingual.md).
BUILT_IN_ANALYZERS: Mapping[str, str] = MappingProxyType(
    {
        "bg": "bulgarian",
        "bn": "bengali",
        "ca": "catalan",
        "ckb": "sorani",
        "cs": "czech",
        "da": "danish",
        "el": "greek",
        "et": "estonian",
        "eu": "basque",
        "fa": "persian",
        "fi": "finnish",
        "ga": "irish",
        "gl": "galician",
        "hu": "hungarian",
        "hy": "armenian",
        "id": "indonesian",
        "lt": "lithuanian",
        "lv": "latvian",
        "nb": "norwegian",
        "nl": "dutch",
        "nn": "norwegian",
        "no": "norwegian",
        "ro": "romanian",
        "sv": "swedish",
        "tr": "turkish",
    }
)

# The codes without a profile whose script writes no space between words
# (Lao, Khmer, Myanmar), mapped to the indexer's ICU word segmentation
# (``icu_words``, adapters/storage/opensearch_analysis): ``standard`` keeps a
# whole run of their letters as one token, so a word inside it matched
# nothing lexically (measured on FLORES-200 dev; docs/guides/multilingual.md).
# Thai has a profile and OpenSearch's ``thai`` analyzer.
SEGMENTING_ANALYZERS: Mapping[str, str] = MappingProxyType(
    {"lo": "icu_words", "km": "icu_words", "my": "icu_words"}
)

# Every module of ``profiles/``, by code, in the order of their names (read
# from the directory: the package root binds ``profiles`` to the function
# below).
_PROFILE_MODULES = sorted(
    module.name
    for module in pkgutil.iter_modules([str(Path(__file__).parent / "profiles")])
)
PROFILES: Mapping[LanguageCode, LanguageProfile] = MappingProxyType(
    {
        profile.code: profile
        for profile in (
            # nosemgrep: python.lang.security.audit.non-literal-import.non-literal-import - module names listed from the package's own directory
            importlib.import_module(f"{__package__}.profiles.{name}").PROFILE
            for name in _PROFILE_MODULES
        )
    }
)


def profiles() -> Iterator[LanguageProfile]:
    """Every profile, in code order."""
    return iter(PROFILES.values())


def profile(code: LanguageCode | str) -> LanguageProfile:
    """The profile of ``code``: for a code without one (another BCP-47 tag,
    ``LanguageCode``), the defaults, named by the code, in no known script;
    English's for text that is no code."""
    try:
        language = LanguageCode(code)
    except ValueError:
        return PROFILES[LanguageCode.EN]
    return PROFILES.get(language) or _default_profile(language)


@cache
def _default_profile(code: LanguageCode) -> LanguageProfile:
    english = PROFILES[LanguageCode.EN]
    return LanguageProfile(
        code=code,
        name=code.value,
        # Its script is unknown: a Persian, Ukrainian or Kannada text is no
        # sign of a wrong code, nor is it Arabic, Russian or Latin text.
        script=None,
        analyzer=BUILT_IN_ANALYZERS.get(code.value, "standard"),
        decline=english.decline,
    )


def language_name(language: str) -> str:
    """The language as prompts name it: ``"ko"`` -> ``"Korean"``.

    A ``LanguageCode`` formats as ``LanguageCode.KO`` in a prompt template and
    a bare code is easy to misread, so prompts get the English name. Text that
    is not a supported code (e.g. a caller's ``"Brazilian Portuguese"``) is
    returned as given.
    """
    if isinstance(language, LanguageCode):
        return profile(language).name
    try:
        code = LanguageCode(language.strip().lower())
    except ValueError:
        return language
    # Another BCP-47 tag is named as given.
    return PROFILES[code].name if code in PROFILES else language
