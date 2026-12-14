# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0
"""Hebrew."""

from unified_kg_rag.domain.languages.codes import LanguageCode
from unified_kg_rag.domain.languages.profile import CLAUDE_TOKENIZER, LanguageProfile

PROFILE = LanguageProfile(
    code=LanguageCode.HE,
    name="Hebrew",
    script="hebrew",
    # OpenSearch has no built-in Hebrew analyzer: the Hebrew Analysis
    # plugin's (an optional Amazon OpenSearch Service package from 2.11)
    # can be named in language_analyzers (docs/guides/multilingual.md).
    analyzer="standard",
    decline="לא מצאתי מידע רלוונטי בנתונים הזמינים כדי לענות על שאלה זו.",
    # "unknown", "none", "not specified".
    no_value_words=("לאידוע", "אין", "לאצוין"),
    # Limited company (בע"מ, its quote mark dropped as entity keys drop it).
    legal_forms={"בעמ": "בעמ"},
    # The prefixed particles, one letter each: "in", "the", "and", "as",
    # "to", "from", "that".
    proclitics=tuple("בהוכלמש"),
    # "לא" is also the negation ("לא נמצא").
    polarity_words={"כן": "yes", "לא": "no"},
    ambiguous_polarity_words={"לא": ""},
    quote_pairs=(("„", "”"), ('"', '"')),
    chars_per_token={CLAUDE_TOKENIZER: 1.54},
)
