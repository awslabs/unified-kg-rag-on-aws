# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0
"""Unit tests for ClaimResolver orchestration (AWS-free, pure domain).

Covers the class-level resolve pipeline, entity-name-map construction, claim
grouping/dedup, and the merge helpers — complements test_claim_resolution.py,
which already covers `resolve_single_claim` and the FuzzyMatcher guard.
"""

from __future__ import annotations

from datetime import datetime

import pytest

from unified_kg_rag.domain.ingestion.claim_resolver import (
    CLAIM_STATUSES,
    ClaimResolutionStats,
    ClaimResolver,
    claim_date_value,
    claim_identity_suffix,
    claim_status,
    merge_claim_statuses,
    resolved_claim_id,
)
from unified_kg_rag.domain.models import Claim, Config, Entity

pytestmark = pytest.mark.unit


def _resolver() -> ClaimResolver:
    return ClaimResolver(Config())


def _claim(
    id_: str,
    subject: str,
    obj: str,
    *,
    type_: str = "PERFORMANCE",
    **kw: object,
) -> Claim:
    kw.setdefault("text_unit_ids", ["u1"])
    return Claim(
        id=id_,
        subject_id="",
        subject_name=subject,
        object_id="",
        object_name=obj,
        type=type_,
        **kw,
    )


def _entity(id_: str, name: str, units: tuple[str, ...] = ("u1",)) -> Entity:
    """An entity stated in ``units`` (by default the one ``_claim`` cites)."""
    return Entity(id=id_, name=name, text_unit_ids=list(units))


class TestReductionRate:
    def test_zero_original_claims_avoids_div_by_zero(self) -> None:
        # Guard branch: no claims -> 0% rather than ZeroDivisionError.
        assert ClaimResolutionStats(original_claims=0).reduction_rate == 0.0

    def test_reduction_rate_percentage(self) -> None:
        # 10 -> 6 claims is a 40% reduction.
        stats = ClaimResolutionStats(original_claims=10, resolved_claims=6)
        assert stats.reduction_rate == pytest.approx(40.0)


class TestResolvePipeline:
    def test_empty_claims_yields_empty_result(self) -> None:
        out, stats = _resolver().resolve([], [Entity(id="e1", name="Alice")])
        assert out == []
        assert stats.original_claims == 0
        assert stats.resolved_claims == 0
        assert stats.claim_groups_created == 0

    def test_both_entities_resolve_end_to_end(self) -> None:
        ents = [_entity("e-alice", "Alice"), _entity("e-acme", "Acme")]
        out, stats = _resolver().resolve(
            [_claim("c1", "Alice", "Acme", type_="WORKS_AT")], ents
        )
        assert len(out) == 1
        assert out[0].subject_id == "e-alice"
        assert out[0].object_id == "e-acme"
        assert stats.resolved_claims == 1
        assert stats.unresolved_claims == 0

    def test_literal_object_kept_with_no_object_id(self) -> None:
        # Object is a literal value: subject anchors, object stays as text.
        ents = [_entity("e-alice", "Alice")]
        out, _ = _resolver().resolve([_claim("c1", "Alice", "$100k revenue")], ents)
        assert len(out) == 1
        assert out[0].subject_id == "e-alice"
        assert out[0].object_id is None
        assert out[0].object_name == "$100k revenue"

    def test_an_entity_stated_only_in_another_unit_is_not_a_candidate(self) -> None:
        # A full build resolves a claim as an incremental run derives it:
        # against the entities its own text units stated. The subject's
        # entity stated elsewhere drops the claim; the object's leaves the
        # object a literal value.
        ents = [_entity("e-alice", "Alice"), _entity("e-acme", "Acme", ("u2",))]
        out, stats = _resolver().resolve(
            [
                _claim("c1", "Alice", "Acme", type_="WORKS_AT"),
                _claim("c2", "Acme", "Alice", type_="EMPLOYS"),
            ],
            ents,
        )
        assert [(c.subject_id, c.object_id, c.object_name) for c in out] == [
            ("e-alice", None, "Acme")
        ]
        assert stats.unresolved_claims == 1

    def test_unresolvable_subject_counts_as_unresolved(self) -> None:
        # Subject has no anchor entity -> claim dropped, counted unresolved.
        ents = [_entity("e-acme", "Acme")]
        out, stats = _resolver().resolve(
            [_claim("c1", "totally-unknown-subject-zzz", "Acme")], ents
        )
        assert out == []
        assert stats.original_claims == 1
        assert stats.resolved_claims == 0
        assert stats.unresolved_claims == 1


class TestEntityNameMapConstruction:
    def test_blank_name_entity_skipped_from_map(self) -> None:
        # An entity whose name normalizes to empty contributes no anchor, so a
        # claim referencing only it cannot resolve.
        ents = [_entity("e-blank", "   "), _entity("e-alice", "Alice")]
        out, _ = _resolver().resolve([_claim("c1", "   ", "Alice")], ents)
        # Subject "   " (blank) has no anchor -> dropped.
        assert out == []

    def test_resolution_uses_original_entity_name_not_query(self) -> None:
        # Subject given lowercase; resolves to entity, subject_name normalized to
        # the original entity name "Alice".
        ents = [_entity("e-alice", "Alice")]
        out, _ = _resolver().resolve([_claim("c1", "alice", "anything literal")], ents)
        assert len(out) == 1
        assert out[0].subject_id == "e-alice"
        assert out[0].subject_name == "Alice"


class TestGroupSimilarClaims:
    def test_empty_input_returns_empty(self) -> None:
        assert ClaimResolver._group_similar_claims([]) == []

    def test_same_subject_object_type_grouped_together(self) -> None:
        claims = [
            Claim(
                id="c1",
                subject_id="e1",
                subject_name="A",
                object_id="e2",
                object_name="B",
                type="WORKS_AT",
            ),
            Claim(
                id="c2",
                subject_id="e1",
                subject_name="A",
                object_id="e2",
                object_name="B",
                type="WORKS_AT",
            ),
        ]
        groups = ClaimResolver._group_similar_claims(claims)
        assert len(groups) == 1
        assert len(groups[0]) == 2

    def test_distinct_type_or_endpoints_stay_separate(self) -> None:
        # Grouping key is (subject_id, object_id, type): differing type or object
        # splits into separate groups.
        claims = [
            Claim(
                id="c1",
                subject_id="e1",
                subject_name="A",
                object_id="e2",
                object_name="B",
                type="WORKS_AT",
            ),
            Claim(
                id="c2",
                subject_id="e1",
                subject_name="A",
                object_id="e2",
                object_name="B",
                type="FOUNDED",
            ),
            Claim(
                id="c3",
                subject_id="e1",
                subject_name="A",
                object_id="e3",
                object_name="C",
                type="WORKS_AT",
            ),
        ]
        groups = ClaimResolver._group_similar_claims(claims)
        assert len(groups) == 3

    def test_literal_objects_group_by_value(self) -> None:
        # Literal-object claims (object_id=None) are keyed by the literal value,
        # so "$100" and "$200" stay distinct while a restatement merges.
        claims = [
            Claim(
                id="c1",
                subject_id="e1",
                subject_name="A",
                object_id=None,
                object_name="$100",
                type="FINANCIAL",
            ),
            Claim(
                id="c2",
                subject_id="e1",
                subject_name="A",
                object_id=None,
                object_name="$200",
                type="FINANCIAL",
            ),
            Claim(
                id="c3",
                subject_id="e1",
                subject_name="A",
                object_id=None,
                object_name="$100",
                type="FINANCIAL",
            ),
        ]
        groups = ClaimResolver._group_similar_claims(claims)
        assert sorted(len(g) for g in groups) == [1, 2]
        assert {c.object_name for c in max(groups, key=len)} == {"$100"}

    def test_distinct_dates_stay_separate(self) -> None:
        def _dated(id_: str, start: str | None) -> Claim:
            return Claim(
                id=id_,
                subject_id="e1",
                subject_name="Vendor",
                object_id="e2",
                object_name="Buyer",
                type="DELIVERY",
                start_date=start,
            )

        claims = [
            _dated("c1", "2024-01-01"),
            _dated("c2", "2024-06-01"),
            _dated("c3", "2024-01-01"),
            _dated("c4", None),
            _dated("c5", "UNKNOWN"),  # placeholder == no date
        ]
        groups = ClaimResolver._group_similar_claims(claims)
        assert sorted(sorted(c.id for c in g) for g in groups) == [
            ["c1", "c3"],
            ["c2"],
            ["c4", "c5"],
        ]


class TestMergeClaims:
    def test_single_claim_returned_as_is(self) -> None:
        # Singleton group is returned unchanged (same object identity).
        only = Claim(
            id="c1",
            subject_id="e1",
            subject_name="A",
            object_id="e2",
            object_name="B",
            type="WORKS_AT",
        )
        assert _resolver()._merge_claims([only]) is only

    def test_merge_picks_primary_identity_and_combines_fields(self) -> None:
        early = datetime(2020, 1, 1)
        late = datetime(2021, 6, 1)
        c1 = Claim(
            id="c-primary",
            short_id="1",
            subject_id="e1",
            subject_name="A",
            object_id="e2",
            object_name="B",
            type="WORKS_AT",
            status="TRUE",
            description="Works at B",
            text_unit_ids=["t1"],
            source_text="src one",
            attributes={"k1": "v1"},
            created_at=late,
        )
        c2 = Claim(
            id="c-secondary",
            short_id="2",
            subject_id="e1",
            subject_name="A",
            object_id="e2",
            object_name="B",
            type="WORKS_AT",
            status="TRUE",
            description="works at B.",
            text_unit_ids=["t2"],
            source_text="src two",
            attributes={"k2": "v2"},
            created_at=early,
        )
        merged = _resolver()._merge_claims([c1, c2])
        # Identity fields come from the primary (first) claim.
        assert merged.id == "c-primary"
        assert merged.short_id == "1"
        # One statement, its smallest spelling; source texts concatenated;
        # text_units unioned + sorted.
        assert merged.description == "Works at B"
        assert "src one" in merged.source_text and "src two" in merged.source_text
        assert merged.text_unit_ids == ["t1", "t2"]
        # Attributes merged; the status both state, as stored.
        assert merged.attributes == {"k1": "v1", "k2": "v2"}
        assert merged.status == "true"
        # created_at is the earliest across the group.
        assert merged.created_at == early

    def test_merge_status_is_disputed_when_statements_disagree(self) -> None:
        def _c(id_: str, status: str | None) -> Claim:
            return Claim(
                id=id_,
                subject_id="e1",
                subject_name="A",
                object_id="e2",
                object_name="B",
                type="WORKS_AT",
                status=status,
            )

        # Two documents state it true and one false: a majority vote read
        # it as true, and a TRUE+FALSE tie as false. The claim is disputed.
        merged = _resolver()._merge_claims(
            [_c("c1", "TRUE"), _c("c2", "FALSE"), _c("c3", "TRUE")]
        )
        assert merged.status == "disputed"
        # An unknown status adds nothing to a known one.
        merged = _resolver()._merge_claims(
            [_c("c1", "UNKNOWN"), _c("c2", "TRUE"), _c("c3", None)]
        )
        assert merged.status == "true"
        assert _resolver()._merge_claims([_c("c1", "UNKNOWN")] * 2).status == "unknown"

    @pytest.mark.parametrize("order", [("TRUE", "FALSE"), ("FALSE", "TRUE")])
    def test_merge_status_does_not_depend_on_order(
        self, order: tuple[str, str]
    ) -> None:
        # Not the first claim's: the claims' order follows the text units,
        # which differs between namespaces of the same text.
        claims = [
            Claim(
                id=f"c{n}",
                subject_id="e1",
                subject_name="A",
                object_id="e2",
                object_name="B",
                type="WORKS_AT",
                status=status,
            )
            for n, status in enumerate(order)
        ]

        assert _resolver()._merge_claims(claims).status == "disputed"

    def test_merge_with_all_none_optional_fields(self) -> None:
        # None description/status/text_units/source_text/attributes must not crash;
        # they collapse to empty defaults.
        def _c(id_: str) -> Claim:
            return Claim(
                id=id_,
                subject_id="e1",
                subject_name="A",
                object_id="e2",
                object_name="B",
                type="WORKS_AT",
            )

        merged = _resolver()._merge_claims([_c("c1"), _c("c2")])
        assert merged.id == "c1"
        assert merged.description == ""
        assert merged.source_text == ""
        assert merged.status == ""
        assert merged.text_unit_ids == []
        assert merged.attributes is None


class TestResolveDedupIntegration:
    def test_duplicate_claims_merge_into_one(self) -> None:
        # Two identical resolvable claims collapse to a single merged claim, so
        # resolved_claims (post-merge) is 1 while original_claims is 2.
        ents = [_entity("e-alice", "Alice"), _entity("e-acme", "Acme")]
        dup = [
            _claim("c1", "Alice", "Acme", type_="WORKS_AT", description="d1"),
            _claim("c2", "Alice", "Acme", type_="WORKS_AT", description="D1."),
        ]
        out, stats = _resolver().resolve(dup, ents)
        assert len(out) == 1
        assert stats.original_claims == 2
        assert stats.resolved_claims == 1
        assert stats.claim_groups_created == 1
        assert stats.reduction_rate == pytest.approx(50.0)


class TestResolvedClaimId:
    """The stored id is keyed on the resolved entities, not the raw names."""

    _UNITS = ("t-Acme Inc.", "t-Acme", "t-a", "t-b")
    _ENTITIES = [_entity("e-acme", "Acme", _UNITS), _entity("e-buyer", "Buyer", _UNITS)]

    def _resolve(self, *subjects: str) -> list[Claim]:
        claims = [
            _claim(
                f"raw-{subject}",
                subject,
                "Buyer",
                type_="OBLIGATION",
                text_unit_ids=[f"t-{subject}"],
            )
            for subject in subjects
        ]
        out, _ = _resolver().resolve(claims, self._ENTITIES)
        return out

    def test_spelling_variants_get_one_id_whatever_the_order(self) -> None:
        (first,) = self._resolve("Acme Inc.", "Acme")
        (second,) = self._resolve("Acme", "Acme Inc.")
        (alone,) = self._resolve("Acme Inc.")

        assert first.id == second.id == alone.id == resolved_claim_id(first)
        assert first.short_id == first.id[:8]
        assert first.subject_id == "e-acme"

    def test_type_case_and_unknown_dates_do_not_split_a_claim(self) -> None:
        base = Claim(
            id="x",
            subject_id="e-acme",
            subject_name="Acme",
            object_id="e-buyer",
            object_name="Buyer",
            type="OBLIGATION",
        )
        assert resolved_claim_id(base) == resolved_claim_id(
            base.model_copy(update={"type": "obligation", "start_date": "unknown"})
        )
        assert resolved_claim_id(base) != resolved_claim_id(
            base.model_copy(update={"start_date": "2024-01-01"})
        )

    def test_a_coarse_end_date_keys_on_the_last_day_of_its_period(self) -> None:
        # The claim prompt asks for YYYY-12-31 for the end of a year: "until
        # 2024" and "until 2024-12-31" are one claim, and not one with
        # "until 2024-01-01" (a coarse end read as its first day keyed both).
        base = Claim(
            id="x",
            subject_id="e-acme",
            subject_name="Acme",
            object_id="e-buyer",
            object_name="Buyer",
            type="obligation",
        )

        def ending(end: str, start: str | None = None) -> str:
            return resolved_claim_id(
                base.model_copy(update={"start_date": start, "end_date": end})
            )

        assert ending("2024") == ending("2024-12-31") == ending("December 2024")
        assert ending("2024") != ending("2024-01-01")
        assert ending("Q3 2022") == ending("2022-09-30")
        assert ending("2024-W03") == ending("2024-01-21")
        # A start date still keys on its first day.
        assert ending("2025", start="2024") == ending("2025", start="2024-01-01")

        (merged,) = _resolver().resolve(
            [
                _claim(
                    f"raw-{i}",
                    "Acme",
                    "Buyer",
                    type_="OBLIGATION",
                    text_unit_ids=["t-a"],
                ).model_copy(update={"end_date": end})
                for i, end in enumerate(("2024", "2024-12-31"))
            ],
            self._ENTITIES,
        )[0]
        assert merged.end_date == "2024-12-31"

    def test_merge_unions_document_filters(self) -> None:
        claims = [
            _claim(
                f"c-{tenant}",
                "Acme",
                "Buyer",
                text_unit_ids=[f"t-{tenant}"],
                attributes={"index": "default", "filters": {"tenant": tenant}},
            )
            for tenant in ("a", "b")
        ]
        (merged,), _ = _resolver().resolve(claims, self._ENTITIES)

        assert merged.attributes == {
            "index": "default",
            "filters": {"tenant": ["a", "b"]},
        }


def test_unresolved_claims_are_not_warned_of_on_every_resolution(caplog) -> None:
    # A derivation resolves the stored statements again on every incremental
    # run, so the resolver's WARNING repeated run after run; the claim
    # resolution stage warns once, with the reason.
    from unified_kg_rag.application.ingestion import pipeline_stages as ps
    from unified_kg_rag.domain.models import Entity, PipelineContext

    claims = [_claim("c1", "Ghost", "Buyer")]
    entities = [Entity(id="e-buyer", name="Buyer", text_unit_ids=["u1"])]
    caplog.set_level("WARNING")
    resolved, stats = _resolver().resolve(claims, entities)
    assert (resolved, stats.unresolved_claims) == ([], 1)
    assert caplog.records == []

    context = PipelineContext.model_construct(
        claims=claims, resolved_entities=entities, resolved_claims=[]
    )
    ps.ClaimResolutionStage(Config())._execute_core(context)
    # (Rendered by the structured formatter once a test configured it.)
    (record,) = caplog.records
    assert (
        "Dropped 1 of 1 claim statements: their subject is not an entity "
        "their own text units state" in record.getMessage()
    )


def test_each_reference_is_fuzzy_matched_once_per_resolution(mocker) -> None:
    # Regression: per-statement resolution ran the MinHash/LSH query for every
    # statement, though its result depends on the reference alone (100k
    # statements: 39.6 s against 6.3 s before per-statement resolution).
    resolver = _resolver()
    create = resolver._create_fuzzy_matcher
    calls: list[str] = []

    def counting(*args: object, **kwargs: object):
        matcher = create(*args, **kwargs)  # type: ignore[arg-type]
        find = matcher.find_all_matches

        def counted(query: str) -> list[tuple[str, float]]:
            calls.append(query)
            return find(query)

        matcher.find_all_matches = counted  # type: ignore[method-assign]
        return matcher

    mocker.patch.object(resolver, "_create_fuzzy_matcher", side_effect=counting)
    claims = [
        _claim(f"c{i}", "Vendor Inc.", "Buyer Ltd", text_unit_ids=[f"u{i}"])
        for i in range(5)
    ]
    entities = [
        _entity("e1", "Vendor", tuple(f"u{i}" for i in range(5))),
        _entity("e2", "Buyer", tuple(f"u{i}" for i in range(5))),
    ]
    resolved, _ = resolver.resolve(claims, entities)
    assert {c.subject_id for c in resolved} == {"e1"}
    assert sorted(calls) == ["Buyer Ltd", "Vendor Inc."]


def test_resolution_lowercases_type_and_status_before_the_merge() -> None:
    # Before the merge, not only at the store: "TRUE" and "true" are one
    # status, and "Employment" one type with "EMPLOYMENT".
    ents = [_entity("e1", "Alice"), _entity("e2", "Acme")]
    claims = [
        _claim("c1", "Alice", "Acme", type_="EMPLOYMENT", status="TRUE"),
        _claim("c2", "Alice", "Acme", type_="employment", status="true"),
        _claim("c3", "Alice", "Acme", type_="Employment", status="True"),
    ]
    out, _ = _resolver().resolve(claims, ents)
    assert [(c.type, c.status) for c in out] == [("employment", "true")]


@pytest.mark.parametrize("order", [(0, 1), (1, 0)])
def test_a_merged_claim_s_dates_do_not_depend_on_statement_order(
    order: tuple[int, int],
) -> None:
    # Statements of one claim agree on a non-calendar date only up to case.
    ents = [_entity("e1", "Alice"), _entity("e2", "Acme")]
    statements = [
        _claim("c1", "Alice", "Acme", start_date="Early 2024", end_date="tbd later"),
        _claim("c2", "Alice", "Acme", start_date="early 2024", end_date="TBD later"),
    ]
    out, _ = _resolver().resolve([statements[i] for i in order], ents)
    assert [(c.start_date, c.end_date) for c in out] == [("Early 2024", "TBD later")]


def test_a_reference_unmatched_in_one_statement_resolves_in_another() -> None:
    # The fuzzy-match memo is per reference string, its matches filtered by
    # each statement's own units: "Vendor Inc." not stated (as "Vendor") in
    # u0 is still resolved where u1 states it.
    claims = [
        _claim("c0", "Vendor Inc.", "Buyer", text_unit_ids=["u0"]),
        _claim("c1", "Vendor Inc.", "Buyer", text_unit_ids=["u1"]),
    ]
    entities = [_entity("e1", "Vendor", ("u1",)), _entity("e2", "Buyer", ("u0", "u1"))]
    resolved, _ = _resolver().resolve(claims, entities)
    assert [c.subject_id for c in resolved] == ["e1"]


def _coarse_statement(**update: str) -> Claim:
    """A raw claim with coarse dates, and the claim it resolves to now."""
    return Claim(
        id="raw",
        subject_id="",
        subject_name="Vendor",
        object_name="Net 30 Days",
        type="OBLIGATION",
        start_date="March 2024",
        end_date="2025",
    ).model_copy(update=update)


def _resolved_from(statement: Claim, object_id: str = "e-buyer") -> Claim:
    return statement.model_copy(
        update={
            "subject_id": "e-vendor",
            "object_id": object_id,
            "type": "obligation",
            "start_date": claim_date_value(statement.start_date),
            "end_date": claim_date_value(statement.end_date, end=True),
        }
    )


@pytest.mark.parametrize("text", ["15 January, 2024", "15 Jan, 2024", "15 Jan., 2024"])
def test_a_day_month_date_with_a_comma_is_a_calendar_date(text: str) -> None:
    assert claim_date_value(text) == "2024-01-15"


@pytest.mark.parametrize(
    ("text", "start", "end"),
    [
        ("2024年3月15日", "2024-03-15", "2024-03-15"),
        ("2024年3月", "2024-03-01", "2024-03-31"),
        ("2024年", "2024-01-01", "2024-12-31"),
        ("２０２４年１月５日", "2024-01-05", "2024-01-05"),
        ("2024년 3월 15일", "2024-03-15", "2024-03-15"),
        ("2024년 2월", "2024-02-01", "2024-02-29"),
        ("2024년", "2024-01-01", "2024-12-31"),
        ("2022年第3四半期", "2022-07-01", "2022-09-30"),
        ("2022年第3季度", "2022-07-01", "2022-09-30"),
        ("2022년 3분기", "2022-07-01", "2022-09-30"),
        # With the weekday, and the Korean dotted form.
        ("2024年3月15日(金)", "2024-03-15", "2024-03-15"),
        ("2024年3月15日（金曜日）", "2024-03-15", "2024-03-15"),
        ("2024年3月15日 (星期五)", "2024-03-15", "2024-03-15"),
        ("2024년 3월 15일 (금)", "2024-03-15", "2024-03-15"),
        ("2024. 3. 15.", "2024-03-15", "2024-03-15"),
        ("2024. 03. 15", "2024-03-15", "2024-03-15"),
        ("2024. 3. 15.(금요일)", "2024-03-15", "2024-03-15"),
        # A month alone in the dotted form.
        ("2024. 3.", "2024-03-01", "2024-03-31"),
        ("2024. 12", "2024-12-01", "2024-12-31"),
        # A Japanese era's year (元年 its first), and the Minguo calendar's.
        ("令和6年3月15日", "2024-03-15", "2024-03-15"),
        ("令和元年5月", "2019-05-01", "2019-05-31"),
        ("平成31年4月30日", "2019-04-30", "2019-04-30"),
        ("昭和64年", "1989-01-01", "1989-12-31"),
        ("㋿6年", "2024-01-01", "2024-12-31"),
        ("令和6年第3四半期", "2024-07-01", "2024-09-30"),
        ("民國113年1月", "2024-01-01", "2024-01-31"),
    ],
)
def test_a_chinese_japanese_or_korean_date_is_a_calendar_date(
    text: str, start: str, end: str
) -> None:
    assert claim_date_value(text) == start
    assert claim_date_value(text, end=True) == end
    # Its own result reads back unchanged.
    assert claim_date_value(start) == start


@pytest.mark.parametrize(
    "text", ["2024年13月", "2024년 2월 30일", "2024. 13. 15.", "2024年3月15日(x)"]
)
def test_an_impossible_cjk_date_stays_as_written(text: str) -> None:
    assert claim_date_value(text) == text


@pytest.mark.parametrize(
    ("text", "start", "end"),
    [
        ("15. März 2024", "2024-03-15", "2024-03-15"),
        ("15. Mär. 2024", "2024-03-15", "2024-03-15"),
        ("März 2024", "2024-03-01", "2024-03-31"),
        ("1er mars 2024", "2024-03-01", "2024-03-01"),
        ("15 février 2024", "2024-02-15", "2024-02-15"),
        ("15 de marzo de 2024", "2024-03-15", "2024-03-15"),
        ("marzo de 2024", "2024-03-01", "2024-03-31"),
        ("15 marzo 2024", "2024-03-15", "2024-03-15"),
        ("15 de março de 2024", "2024-03-15", "2024-03-15"),
        ("15 марта 2024 г.", "2024-03-15", "2024-03-15"),
        ("март 2024", "2024-03-01", "2024-03-31"),
        ("15. Dezember 2024", "2024-12-15", "2024-12-15"),
    ],
)
def test_a_date_written_with_another_language_s_month_is_a_calendar_date(
    text: str, start: str, end: str
) -> None:
    # The months of the supported languages that write dates with words.
    assert claim_date_value(text) == start
    assert claim_date_value(text, end=True) == end


@pytest.mark.parametrize("text", ["Out of scope", "Early 2024", "de 2024 x"])
def test_words_that_are_no_month_stay_as_written(text: str) -> None:
    assert claim_date_value(text) == text


@pytest.mark.parametrize(
    "text",
    [
        "不明",
        "未定",
        "なし",
        "未知",
        "不详",
        "未詳",
        "미상",
        "알 수 없음",
        "알수없음",
        "해당없음",
        "해당 없음",
        "진행중",
        "Unbekannt",
        "NONE",
        "N / A",
    ],
)
def test_a_placeholder_in_the_corpus_language_is_an_unknown_date(text: str) -> None:
    assert claim_date_value(text) is None
    assert claim_identity_suffix(text, text, None) == ""


def test_a_written_cjk_or_dotted_date_reads_as_a_calendar_date() -> None:
    statement = _coarse_statement(start_date="2024年3月", end_date="不明")
    claim = _resolved_from(statement)
    assert (claim.start_date, claim.end_date) == ("2024-03-01", None)
    # The Korean dotted form and a weekday after the day.
    for written in ("2024. 3. 15.", "2024年3月15日(金)"):
        statement = _coarse_statement(start_date=written, end_date="不明")
        claim = _resolved_from(statement)
        assert claim.start_date == "2024-03-15"


@pytest.mark.parametrize(
    ("raw", "status"),
    [
        ("TRUE", "true"),
        ("true.", "true"),
        (" True ", "true"),
        ("FALSE", "false"),
        ("**False**", "false"),
        ("Suspected", "suspected"),  # MS GraphRAG's word
        ("DISPUTED", "disputed"),
        ("UNKNOWN", "unknown"),
        ("N/A", "unknown"),
        ("", "unknown"),
        (None, "unknown"),
        ("probably", "unknown"),  # not a status
        ("참", "true"),
        ("거짓", "false"),
        ("알 수 없음", "unknown"),
        ("真実", "true"),
        ("事実", "true"),
        ("虚假", "false"),
        ("有争议", "disputed"),
        ("ＴＲＵＥ", "true"),  # full-width
        # Uncertain and unverified: suspected in every language (MS
        # GraphRAG's SUSPECTED is "not verified"); Korean read them as
        # unrecognised.
        ("Uncertain", "suspected"),
        ("unverified", "suspected"),
        ("불확실", "suspected"),
        ("미확인", "suspected"),
        ("未確認", "suspected"),
        ("不确定", "suspected"),
        # Suspected in every language, its own status.
        ("SUSPECTED", "suspected"),
        ("의심", "suspected"),
        ("疑い", "suspected"),
        ("涉嫌", "suspected"),
        # Disputed: conflicting information.
        ("Disputed", "disputed"),
        ("논란", "disputed"),
        ("係争", "disputed"),
        # MS GraphRAG's wording of its TRUE and FALSE: confirmed and
        # verified, denied and refuted, in every language.
        ("Confirmed", "true"),
        ("verified", "true"),
        ("확인됨", "true"),
        ("確認済み", "true"),
        ("已证实", "true"),
        ("Denied", "false"),
        ("refuted", "false"),
        ("부인됨", "false"),
        ("否定", "false"),
        ("已驳斥", "false"),
        # Not a status word.
        ("alleged", "unknown"),
    ],
)
def test_a_models_claim_status_is_read_into_the_prompts_vocabulary(
    raw: str | None, status: str
) -> None:
    assert claim_status(raw) == status
    assert status in CLAIM_STATUSES


def test_every_status_word_reads_as_itself_and_is_recognised() -> None:
    # A word of the table that the reader's normalisation changes (a space,
    # a punctuation mark, another case) would never match.
    from unified_kg_rag.domain.ingestion.claim_resolver import claim_status_recognised
    from unified_kg_rag.domain.languages import profiles

    for language in profiles():
        for status, words in language.claim_statuses.items():
            for word in words:
                assert claim_status(word) == status, word
                assert claim_status_recognised(word.upper())
    assert claim_status_recognised(None) and claim_status_recognised(" ")
    assert not claim_status_recognised("probably")


def test_off_vocabulary_statuses_merge_as_the_status_they_name() -> None:
    # A stored claim of an earlier build kept the model's word ("true.",
    # "Suspected"): merged as written, it disagreed with "true".
    assert merge_claim_statuses(["true.", "TRUE", "true"]) == "true"
    assert merge_claim_statuses(["Suspected", "disputed"]) == "disputed"
    assert merge_claim_statuses(["n/a", "false"]) == "false"
    assert merge_claim_statuses([None, ""]) is None


def test_claim_statuses_merge_as_a_join() -> None:
    # SUSPECTED is its own status (MS GraphRAG's "not verified"): TRUE or
    # FALSE settles it, TRUE and FALSE together dispute the claim, and the
    # merge is the same whatever the grouping or order of the statements, so
    # an incremental merge of a stored status agrees with a full build.
    from itertools import product

    statuses = ["TRUE", "FALSE", "SUSPECTED", "DISPUTED", "UNKNOWN"]
    assert merge_claim_statuses(["SUSPECTED"]) == "suspected"
    assert merge_claim_statuses(["SUSPECTED", "TRUE"]) == "true"
    assert merge_claim_statuses(["FALSE", "SUSPECTED"]) == "false"
    assert merge_claim_statuses(["TRUE", "SUSPECTED", "FALSE"]) == "disputed"
    assert merge_claim_statuses(["DISPUTED", "SUSPECTED"]) == "disputed"
    assert merge_claim_statuses(["UNKNOWN", "SUSPECTED"]) == "suspected"
    for a, b, c in product(statuses, repeat=3):
        whole = merge_claim_statuses([a, b, c])
        assert merge_claim_statuses([merge_claim_statuses([a, b]), c]) == whole
        assert merge_claim_statuses([a, merge_claim_statuses([c, b])]) == whole


# Undated, object-less claims of one type about one subject (the prompt's
# NONE / UNKNOWN): distinct statements, which MS GraphRAG keeps one row each
# for. Keyed without the statement they merged, and the merge mixed their
# statuses ("accused of bribery" read as confirmed).
_DISTINCT_STATEMENTS = {
    "en": (
        "Acme Corp",
        "LEGAL",
        [
            ("TRUE", "Acme Corp was fined for pollution by the regulator."),
            ("SUSPECTED", "Acme Corp is accused by a former employee of bribery."),
        ],
    ),
    "ko": (
        "가나전자",
        "LEGAL",
        [
            ("TRUE", "가나전자는 환경법 위반으로 과징금을 부과받았다."),
            ("SUSPECTED", "전 직원이 가나전자의 뇌물 제공 의혹을 제기했다."),
            ("FALSE", "가나전자는 담합 혐의에서 무죄 판결을 받았다."),
        ],
    ),
    "ja": (
        "山田商事",
        "FINANCIAL",
        [
            ("TRUE", "山田商事は2023年に黒字を計上した。"),
            ("FALSE", "山田商事が倒産したという噂は否定された。"),
        ],
    ),
    "zh": (
        "华东贸易",
        "LEGAL",
        [
            ("TRUE", "华东贸易因违反环保法规被罚款。"),
            ("SUSPECTED", "前员工指控华东贸易行贿。"),
        ],
    ),
}


@pytest.mark.parametrize("language", sorted(_DISTINCT_STATEMENTS))
def test_distinct_statements_of_one_subject_stay_distinct_claims(
    language: str,
) -> None:
    subject, type_, statements = _DISTINCT_STATEMENTS[language]
    units = tuple(f"u{i}" for i in range(len(statements)))
    claims = [
        _claim(
            str(i),
            subject,
            "NONE",
            type_=type_,
            status=status,
            description=description,
            start_date="UNKNOWN",
            end_date="UNKNOWN",
            text_unit_ids=[units[i]],
        )
        for i, (status, description) in enumerate(statements)
    ]
    resolved, _ = ClaimResolver(Config()).resolve(
        claims, [_entity("e1", subject, units)]
    )
    assert sorted((c.status, c.description) for c in resolved) == sorted(
        (claim_status(status), description) for status, description in statements
    )
    assert len({c.id for c in resolved}) == len(statements)


@pytest.mark.parametrize(
    ("first", "again"),
    [
        ("Acme Corp was fined for pollution.", "ACME CORP  was fined for pollution"),
        ("가나전자는 과징금을 부과받았다.", "가나전자는  과징금을 부과받았다"),
        ("山田商事は黒字を計上した。", "山田商事は黒字を計上した"),
        # Spacing a dense script leaves optional (as names key).
        (
            "가나전자는 환경법 위반으로 과징금을 받았다",
            "가나전자는 환경법위반으로 과징금을 받았다",
        ),
        ("山田商事は 黒字を 計上した", "山田商事は黒字を計上した"),
    ],
)
def test_a_restatement_merges_whatever_order_it_comes_in(
    first: str, again: str
) -> None:
    """The same statement (up to case, spacing and the closing stop) from two
    units is one claim, its status merged, its description the smallest
    spelling: the id the merged claim keeps is each statement's."""
    subject = first[:2] if not first.isascii() else "Acme Corp"

    def statement(i: str, status: str, description: str) -> Claim:
        return _claim(
            i,
            subject,
            "NONE",
            type_="LEGAL",
            status=status,
            description=description,
            text_unit_ids=[f"u{i}"],
        )

    entity = _entity("e1", subject, ("u1", "u2"))
    for order in ((first, again), (again, first)):
        resolved, _ = ClaimResolver(Config()).resolve(
            [statement("1", "TRUE", order[0]), statement("2", "FALSE", order[1])],
            [entity],
        )
        assert len(resolved) == 1
        (claim,) = resolved
        assert claim.status == "disputed"
        assert claim.description == min(first, again)
        assert claim.id == resolved_claim_id(claim)


def test_a_claim_s_description_is_its_most_frequent_spelling() -> None:
    """Of a claim's spellings, the one most of its statements write, then the
    smallest: the smallest alone took a capitalised, double-spaced one."""
    often, once = (
        "Acme Corp was fined for pollution.",
        "ACME CORP  was fined for pollution",
    )
    units = ("u1", "u2", "u3")
    for order in ((often, often, once), (once, often, often)):
        claims = [
            _claim(
                str(i),
                "Acme Corp",
                "NONE",
                type_="LEGAL",
                status="TRUE",
                description=description,
                text_unit_ids=[units[i]],
            )
            for i, description in enumerate(order)
        ]
        resolved, _ = ClaimResolver(Config()).resolve(
            claims, [_entity("e1", "Acme Corp", units)]
        )
        assert [c.description for c in resolved] == [often]


@pytest.mark.parametrize(
    ("text", "start", "end"),
    [
        ("٢٠٢٤-٠٣-١٥", "2024-03-15", "2024-03-15"),
        ("২০২৪-০৩-১৫", "2024-03-15", "2024-03-15"),
        ("15 March २०२४", "2024-03-15", "2024-03-15"),
        ("۲۰۲۴/۰۳", "2024-03-01", "2024-03-31"),
        ("٢٠٢٤", "2024-01-01", "2024-12-31"),
    ],
)
def test_a_date_in_native_digits_is_a_calendar_date(
    text: str, start: str, end: str
) -> None:
    # Regression (imp A6-10): native digits kept the date as written.
    assert claim_date_value(text) == start
    assert claim_date_value(text, end=True) == end


def test_an_unread_date_in_native_digits_stays_as_written() -> None:
    # Day and month order unknown: as written, not respelt in ASCII.
    assert claim_date_value("١٠/٠٨/٢٠٢٤") == "١٠/٠٨/٢٠٢٤"
