# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0
"""Whether a text writes a name (``domain/languages/reading.py``): what the
grounding of a relationship's endpoints asks of the passage, and an entity
focus of the question. The reader itself: ``test_text_matching.py``."""

from __future__ import annotations

import pytest

from unified_kg_rag.domain.languages.reading import name_in_text

pytestmark = pytest.mark.unit


@pytest.mark.parametrize(
    ("name", "text", "written"),
    [
        ("ACME Corp.", "acme corp signs", True),
        ("Vendor", "The Vendor's agent signs.", True),
        ("Vendor", "The Vendor-Buyer agreement.", True),
        ("Poker Game", "the episode ``The Poker Game'' aired", True),
        ("벤더", "벤더는 물품을 납품한다.", True),
        ("AB전자", "AB전자는 부품을 공급한다.", True),
        # A number beside a letter written without spaces.
        ("2004年", "契約は2004年に終わる。", True),
        # Cut out of a longer word, or not there.
        ("Ven", "The Vendor ships.", False),
        ("AB전자", "XAB전자는 부품을 공급한다.", False),
        ("ガス", "カスを納品した。", False),
        ("Vendor Agent", "The Vendor and the Agent.", False),
        # Of a name with an alias in brackets, either one.
        ("한빛전자(Hanbit Electronics)", "Hanbit Electronics supplies parts.", True),
        ("한빛전자(Hanbit Electronics)", "한빛전자는 부품을 공급한다.", True),
        ("한빛전자(Hanbit Electronics)", "The Buyer pays.", False),
        ("", "Vendor ships.", False),
        # One spelling: another plural, accent or legal form is not looked for.
        ("Vendors", "The Vendor ships.", False),
        ("Acme Corporation", "Acme Corp. signed.", False),
    ],
)
def test_a_text_writes_a_name_or_its_alias(name: str, text: str, written: bool) -> None:
    assert name_in_text(name, text) is written
