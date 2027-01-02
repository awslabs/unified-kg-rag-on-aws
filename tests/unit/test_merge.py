# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0
"""Unit tests for incremental merge logic (M2)."""

from __future__ import annotations

import pytest

from unified_kg_rag.domain.ingestion.merge import (
    merge_entities,
    merge_relationships,
    relationship_id_remap,
    remove_text_units,
)
from unified_kg_rag.domain.models import (
    Entity,
    Relationship,
)

pytestmark = pytest.mark.unit


def _entity(id_: str, name: str, **kw) -> Entity:
    return Entity(id=id_, name=name, **kw)


class TestMergeEntities:
    def test_new_entity_appended(self) -> None:
        old = [_entity("e1", "Alice", text_unit_ids=["t1"])]
        delta = [_entity("e9", "Bob", text_unit_ids=["t2"])]
        merged, remap = merge_entities(old, delta)
        assert {e.name for e in merged} == {"Alice", "Bob"}
        assert remap == {}

    def test_same_name_merges_into_old_id(self) -> None:
        old = [_entity("e1", "Alice", description="desc A", text_unit_ids=["t1"])]
        delta = [_entity("e9", "alice", description="desc B", text_unit_ids=["t2"])]
        merged, remap = merge_entities(old, delta)
        assert len(merged) == 1
        survivor = merged[0]
        assert survivor.id == "e1"  # old id preserved
        assert remap == {"e9": "e1"}
        assert set(survivor.text_unit_ids) == {"t1", "t2"}
        assert "desc A" in survivor.description and "desc B" in survivor.description

    def test_same_id_merge_is_not_reported_as_a_remap(self) -> None:
        # Nothing to remap when the delta entity keeps its stored id; a remap
        # entry would make the caller rewrite every edge of that entity.
        old = [_entity("e1", "Alice", text_unit_ids=["t1"])]
        delta = [_entity("e1", "Alice", text_unit_ids=["t2"])]
        merged, remap = merge_entities(old, delta)
        assert remap == {}
        assert merged[0].text_unit_ids == ["t1", "t2"]

    def test_a_renamed_delta_copy_keeps_the_stored_name(self) -> None:
        # Gleaning renamed the delta's copy in place (the id still derives
        # from "Acme"). The stored edges the delta does not rewrite name
        # "Acme", so the entity must too; a full rebuild applies the rename.
        old = [_entity("e1", "Acme", text_unit_ids=["t1"])]
        delta = [_entity("e1", "Acme Corporation", text_unit_ids=["t2"])]
        merged, remap = merge_entities(old, delta)
        assert [(e.id, e.name) for e in merged] == [("e1", "Acme")]
        assert remap == {}

    def test_text_units_unioned_and_rank_kept(self) -> None:
        old = [_entity("e1", "Alice", rank=5, text_unit_ids=["t1", "t2"])]
        delta = [_entity("e9", "Alice", text_unit_ids=["t2", "t3"])]
        merged, _ = merge_entities(old, delta)
        # union {t1,t2,t3}; rank (graph importance) is preserved.
        assert merged[0].text_unit_ids == ["t1", "t2", "t3"]
        assert merged[0].rank == 5

    def test_confidence_and_rank_take_max_on_merge(self) -> None:
        # Confidence/rank are monotonic in evidence and must converge with the
        # full-build resolver (which takes max over the group), so a more
        # confident / higher-ranked delta reinforces the survivor.
        old = [_entity("e1", "Alice", confidence=0.6, rank=3)]
        delta = [_entity("e9", "Alice", confidence=0.95, rank=8)]
        merged, _ = merge_entities(old, delta)
        assert merged[0].confidence == 0.95
        assert merged[0].rank == 8

    def test_confidence_rank_keep_old_when_delta_lower(self) -> None:
        old = [_entity("e1", "Alice", confidence=0.9, rank=7)]
        delta = [_entity("e9", "Alice", confidence=0.2, rank=1)]
        merged, _ = merge_entities(old, delta)
        assert merged[0].confidence == 0.9
        assert merged[0].rank == 7

    def test_type_backfilled_when_old_missing(self) -> None:
        old = [_entity("e1", "Alice", type=None)]
        delta = [_entity("e9", "Alice", type="PERSON")]
        merged, _ = merge_entities(old, delta)
        assert merged[0].type == "PERSON"

    @pytest.mark.parametrize(
        ("old_units", "delta_units"),
        [
            pytest.param(["t1"], ["t2"], id="document-over-document"),
            pytest.param(["sg-a"], ["sg-b"], id="seed-over-seed"),
            pytest.param(["t1"], ["sg-b"], id="document-over-seed"),
        ],
    )
    def test_surviving_type_kept_unless_documents_replace_a_seed_type(
        self, old_units: list[str], delta_units: list[str]
    ) -> None:
        # The surviving type stays; a delta's type only fills a missing one,
        # or replaces a seed-only survivor's when documents state the delta
        # (design.md "Document-first merge").
        old = [_entity("e1", "Alice", type="ORGANIZATION", text_unit_ids=old_units)]
        delta = [_entity("e9", "Alice", type="PERSON", text_unit_ids=delta_units)]
        merged, _ = merge_entities(old, delta)
        assert merged[0].type == "ORGANIZATION"

    def test_document_delta_replaces_a_seed_only_type(self) -> None:
        old = [_entity("e1", "Alice", type="ORGANIZATION", text_unit_ids=["sg-a"])]
        delta = [_entity("e9", "Alice", type="PERSON", text_unit_ids=["t2"])]
        merged, _ = merge_entities(old, delta)
        assert merged[0].type == "PERSON"

    def test_idempotent_merge_of_identical_delta(self) -> None:
        old = [_entity("e1", "Alice", text_unit_ids=["t1"])]
        delta = [_entity("e1", "Alice", text_unit_ids=["t1"])]
        merged, _ = merge_entities(old, delta)
        assert len(merged) == 1
        assert merged[0].text_unit_ids == ["t1"]

    def test_reapplying_a_delta_does_not_repeat_its_description(self) -> None:
        # The stored description is the newline join of earlier merges, so the
        # dedupe must compare lines, not the whole multi-line string.
        old = [_entity("e1", "Vendor", description="Vendor supplies parts.")]
        delta = [_entity("e1", "Vendor", description="Vendor invoices Buyer.")]
        once, _ = merge_entities(old, delta)
        twice, _ = merge_entities(once, delta)
        assert (
            once[0].description
            == twice[0].description
            == "Vendor supplies parts.\nVendor invoices Buyer."
        )

    def test_attributes_union_with_the_delta_winning(self) -> None:
        # Same rule as the full-build resolver (later attributes win), so the
        # surviving entity keeps its suffix and picks up the delta's filters.
        old = [
            _entity("e1", "Vendor", attributes={"index": "tenant-a", "sector": "parts"})
        ]
        delta = [
            _entity("e1", "Vendor", attributes={"index": "tenant-a", "region": "north"})
        ]
        merged, _ = merge_entities(old, delta)
        assert merged[0].attributes == {
            "index": "tenant-a",
            "sector": "parts",
            "region": "north",
        }

    def test_document_filters_are_unioned(self) -> None:
        # As in a full build: the merged entity cites both documents, so it
        # matches either document's filter value.
        old = [_entity("e1", "Vendor", attributes={"filters": {"category": "a"}})]
        delta = [_entity("e1", "Vendor", attributes={"filters": {"category": "b"}})]
        merged, _ = merge_entities(old, delta)
        assert merged[0].attributes == {"filters": {"category": ["a", "b"]}}

    def test_attributes_of_an_old_entity_without_any_come_from_the_delta(
        self,
    ) -> None:
        old = [_entity("e1", "Vendor")]
        delta = [_entity("e1", "Vendor", attributes={"index": "tenant-a"})]
        merged, _ = merge_entities(old, delta)
        assert merged[0].attributes == {"index": "tenant-a"}


class TestMergeEntitiesFuzzy:
    """Fuzzy cross-run merge: near-duplicate surface forms converge onto the
    existing entity when a FuzzyMatcher (built over old names) is supplied."""

    @staticmethod
    def _matcher(old_names: list[str]):
        from unified_kg_rag.domain.ingestion.base_resolver import FuzzyMatcher
        from unified_kg_rag.domain.models import ResolutionMethod

        return FuzzyMatcher(
            candidates=old_names,
            resolution_method=ResolutionMethod.SEQUENCE_MATCHER,
            similarity_threshold=0.5,
        )

    def test_near_duplicate_collapses_onto_old_without_matcher_stays_split(
        self,
    ) -> None:
        # Baseline: no matcher -> exact-name only -> two separate entities.
        old = [_entity("e1", "Acme Corp", text_unit_ids=["t1"])]
        delta = [_entity("e9", "Acme Corporation", text_unit_ids=["t2"])]
        merged, remap = merge_entities(old, delta)
        assert {e.name for e in merged} == {"Acme Corp", "Acme Corporation"}
        assert remap == {}

    def test_near_duplicate_collapses_onto_old_with_matcher(self) -> None:
        old = [_entity("e1", "Acme Corporation", text_unit_ids=["t1"])]
        delta = [_entity("e9", "Acme Corporatio", text_unit_ids=["t2"])]
        merged, remap = merge_entities(
            old, delta, fuzzy_matcher=self._matcher(["Acme Corporation"])
        )
        assert len(merged) == 1
        assert merged[0].id == "e1"  # collapsed onto the existing entity id
        assert remap == {"e9": "e1"}
        assert set(merged[0].text_unit_ids) == {"t1", "t2"}

    def test_dissimilar_delta_stays_separate_with_matcher(self) -> None:
        old = [_entity("e1", "Acme Corporation")]
        delta = [_entity("e9", "Globex Industries")]
        merged, remap = merge_entities(
            old, delta, fuzzy_matcher=self._matcher(["Acme Corporation"])
        )
        assert {e.name for e in merged} == {"Acme Corporation", "Globex Industries"}
        assert remap == {}

    def test_fuzzy_only_targets_old_never_delta_onto_delta(self) -> None:
        # Two near-duplicate DELTA entities with no matching old must NOT be
        # fuzzed together (matcher candidates are old names only) -> both kept.
        old = [_entity("e1", "Zzzz Unrelated")]
        delta = [
            _entity("d1", "Acme Corporation"),
            _entity("d2", "Acme Corporatio"),
        ]
        merged, remap = merge_entities(
            old, delta, fuzzy_matcher=self._matcher(["Zzzz Unrelated"])
        )
        names = sorted(e.name for e in merged)
        assert names == ["Acme Corporatio", "Acme Corporation", "Zzzz Unrelated"]
        assert remap == {}

    @pytest.mark.parametrize(
        ("matches", "chosen"),
        [
            # The higher score first, then the shorter name, then the
            # lexicographically smaller one (the docstring said only the
            # name broke a tie, and the code took the larger one).
            ([("Acme Corp", 0.8), ("Acme Corporation", 0.9)], "Acme Corporation"),
            ([("Acme Corporation", 0.9), ("Acme Corp", 0.9)], "Acme Corp"),
            ([("Acme Corb", 0.9), ("Acme Cora", 0.9)], "Acme Cora"),
            ([("Acme Cora", 0.9), ("Acme Corb", 0.9)], "Acme Cora"),
        ],
    )
    def test_the_best_of_several_stored_matches_is_taken(
        self, matches: list[tuple[str, float]], chosen: str
    ) -> None:
        class Matcher:
            def find_all_matches(self, name: str) -> list[tuple[str, float]]:
                return list(matches)

        old = [_entity(f"e-{n}", n, text_unit_ids=[n]) for n, _ in matches]
        delta = [_entity("d1", "Acme Co", text_unit_ids=["t9"])]
        _, remap = merge_entities(old, delta, fuzzy_matcher=Matcher())  # type: ignore[arg-type]
        assert remap == {"d1": f"e-{chosen}"}

    def test_fuzzy_merge_order_independent(self) -> None:
        old = [_entity("e1", "Acme Corporation", text_unit_ids=["t0"])]
        d_ab = [
            _entity("d1", "Acme Corporatio", text_unit_ids=["t1"]),
            _entity("d2", "Acme Corporation", text_unit_ids=["t2"]),
        ]
        m1, _ = merge_entities(
            old, d_ab, fuzzy_matcher=self._matcher(["Acme Corporation"])
        )
        m2, _ = merge_entities(
            old, list(reversed(d_ab)), fuzzy_matcher=self._matcher(["Acme Corporation"])
        )
        assert len(m1) == len(m2) == 1
        assert (
            set(m1[0].text_unit_ids) == set(m2[0].text_unit_ids) == {"t0", "t1", "t2"}
        )


class TestMergeRelationships:
    def test_attributes_union_with_the_delta_winning(self) -> None:
        old = [
            Relationship(
                id="r1",
                source_id="e1",
                target_id="e2",
                type="SUPPLIES",
                attributes={"index": "tenant-a", "term": "net-30"},
            )
        ]
        delta = [
            Relationship(
                id="r1",
                source_id="e1",
                target_id="e2",
                type="SUPPLIES",
                attributes={"term": "net-60"},
            )
        ]
        (merged,) = merge_relationships(old, delta)
        assert merged.attributes == {"index": "tenant-a", "term": "net-60"}

    def test_new_relationship_appended(self) -> None:
        old = [Relationship(id="r1", source_id="e1", target_id="e2")]
        delta = [Relationship(id="r2", source_id="e2", target_id="e3")]
        merged = merge_relationships(old, delta)
        assert len(merged) == 2

    def test_same_endpoints_merge_weight_sums_text_unit_strengths(self) -> None:
        # Weight is the sum of the strengths per supporting text unit, the same
        # rule as the full-build resolver: t1 (1.0) + t2 (3.0) -> 4.0.
        old = [
            Relationship(
                id="r1",
                source_id="e1",
                target_id="e2",
                weight=1.0,
                text_unit_ids=["t1"],
            )
        ]
        delta = [
            Relationship(
                id="r2",
                source_id="e1",
                target_id="e2",
                weight=3.0,
                text_unit_ids=["t2"],
            )
        ]
        merged = merge_relationships(old, delta)
        assert len(merged) == 1
        assert merged[0].weight == 4.0
        assert set(merged[0].text_unit_ids) == {"t1", "t2"}
        assert merged[0].attributes == {"text_unit_weights": [1.0, 3.0]}

    def test_relationship_merge_is_idempotent(self) -> None:
        # Re-applying the same delta must NOT inflate the weight (the prior
        # summed-weight semantics grew it without bound on re-application).
        old = [
            Relationship(id="r1", source_id="e1", target_id="e2", text_unit_ids=["t1"])
        ]
        delta = [
            Relationship(id="r2", source_id="e1", target_id="e2", text_unit_ids=["t2"])
        ]
        once = merge_relationships(old, delta)
        twice = merge_relationships(once, delta)
        assert once[0].weight == twice[0].weight == 2.0
        assert set(twice[0].text_unit_ids) == {"t1", "t2"}

    def test_reapplying_a_delta_does_not_repeat_its_description(self) -> None:
        old = [
            Relationship(
                id="r1", source_id="e1", target_id="e2", description="Ships parts."
            )
        ]
        delta = [
            Relationship(
                id="r1", source_id="e1", target_id="e2", description="Sends invoices."
            )
        ]
        once = merge_relationships(old, delta)
        twice = merge_relationships(once, delta)
        assert twice[0].description == "Ships parts.\nSends invoices."

    def test_remap_collapsing_endpoints_drops_self_loop(self) -> None:
        # When the entity remap collapses both endpoints onto one entity, the
        # resulting self-loop must be dropped (parity with the full-build
        # RelationshipResolver, which removes self-referencing edges).
        old: list[Relationship] = []
        delta = [Relationship(id="r2", source_id="e9", target_id="e2")]
        merged = merge_relationships(old, delta, entity_id_remap={"e9": "e2"})
        assert merged == []

    def test_endpoints_remapped_via_entity_remap(self) -> None:
        old = [Relationship(id="r1", source_id="e1", target_id="e2")]
        # delta edge references e9 which merged into e1.
        delta = [Relationship(id="r2", source_id="e9", target_id="e2")]
        merged = merge_relationships(old, delta, entity_id_remap={"e9": "e1"})
        # After remap, (e1,e2) collides with old -> merged into one.
        assert len(merged) == 1

    def test_id_remap_maps_a_merged_delta_edge_to_the_kept_id(self) -> None:
        old = [Relationship(id="r1", source_id="e1", target_id="e2", type="SUPPLIES")]
        delta = [
            # Merges into r1 once e9 is remapped onto e1.
            Relationship(id="r2", source_id="e9", target_id="e2", type="SUPPLIES"),
            # A new edge keeps its own id.
            Relationship(id="r3", source_id="e1", target_id="e3", type="SUPPLIES"),
            # Collapses into a self-loop and is dropped: no entry.
            Relationship(id="r4", source_id="e9", target_id="e1", type="SUPPLIES"),
        ]
        remap = {"e9": "e1"}
        merged = merge_relationships(old, delta, entity_id_remap=remap)
        assert relationship_id_remap(delta, merged, remap) == {"r2": "r1"}

    def test_same_id_wins_over_a_key_match(self) -> None:
        # r1 was corrected in place to PAYS (id kept); a stored r2 holds the
        # delta's key. The delta folds into its own id, not into r2.
        old = [
            Relationship(id="r1", source_id="e2", target_id="e1", type="PAYS"),
            Relationship(id="r2", source_id="e1", target_id="e2", type="SUPPLIES"),
        ]
        delta = [
            Relationship(
                id="r1",
                source_id="e1",
                target_id="e2",
                type="SUPPLIES",
                text_unit_ids=["t9"],
            )
        ]
        merged = merge_relationships(old, delta)
        by_id = {r.id: r for r in merged}
        assert set(by_id) == {"r1", "r2"}
        assert by_id["r1"].text_unit_ids == ["t9"]
        assert by_id["r2"].text_unit_ids is None
        assert relationship_id_remap(delta, merged) == {}

    def test_distinct_types_between_same_endpoints_kept_separate(self) -> None:
        # A delta edge of a DIFFERENT type between the same endpoints must stay
        # a distinct edge (merge key includes normalized type) — not collapse
        # into the old edge and silently drop the delta type.
        old = [Relationship(id="r1", source_id="e1", target_id="e2", type="WORKS_AT")]
        delta = [Relationship(id="r2", source_id="e1", target_id="e2", type="FOUNDED")]
        merged = merge_relationships(old, delta)
        assert len(merged) == 2
        assert {r.type for r in merged} == {"WORKS_AT", "FOUNDED"}

    def test_same_type_case_insensitive_merges(self) -> None:
        # Type matching is normalized (strip + lowercase): "WORKS_AT" and
        # " works_at " are the same edge and merge.
        old = [
            Relationship(
                id="r1", source_id="e1", target_id="e2", type="WORKS_AT", weight=1.0
            )
        ]
        delta = [
            Relationship(
                id="r2", source_id="e1", target_id="e2", type=" works_at ", weight=2.0
            )
        ]
        merged = merge_relationships(old, delta)
        assert len(merged) == 1
        # No text-unit lineage -> falls back to the surviving edge's own weight.
        assert merged[0].weight == 1.0

    @pytest.mark.parametrize("untyped", [None, "", "   "])
    def test_untyped_and_blank_types_merge_with_default_type(
        self, untyped: str | None
    ) -> None:
        old = [
            Relationship(
                id="r1",
                source_id="e1",
                target_id="e2",
                type=untyped,
                weight=2.0,
                text_unit_ids=["u1"],
            )
        ]
        delta = [
            Relationship(
                id="r2",
                source_id="e1",
                target_id="e2",
                type="RELATED_TO",
                weight=3.0,
                text_unit_ids=["u2"],
            )
        ]
        merged = merge_relationships(old, delta)
        assert len(merged) == 1
        assert merged[0].weight == 5.0
        assert set(merged[0].text_unit_ids) == {"u1", "u2"}


class TestRemoveTextUnits:
    def test_strips_units_and_recomputes_counts_of_affected_items_only(
        self,
    ) -> None:
        entities = [
            _entity("e1", "Vendor", description="d", text_unit_ids=["ta", "tb"]),
            _entity("e2", "Buyer", text_unit_ids=["ta"]),
        ]
        relationships = [
            Relationship(
                id="r1",
                source_id="e1",
                target_id="e2",
                weight=2.0,
                text_unit_ids=["ta", "tb"],
            ),
            Relationship(id="r2", source_id="e2", target_id="e1", text_unit_ids=["ta"]),
        ]

        kept_entities, kept_relationships = remove_text_units(
            entities, relationships, {"tb"}
        )

        assert [(e.id, e.text_unit_ids) for e in kept_entities] == [("e1", ["ta"])]
        assert kept_entities[0].description == "d"
        assert [(r.id, r.text_unit_ids, r.weight) for r in kept_relationships] == [
            ("r1", ["ta"], 1.0)
        ]
        # Inputs are not mutated.
        assert entities[0].text_unit_ids == ["ta", "tb"]


def test_entity_cached_with_the_removed_frequency_field_still_loads() -> None:
    # Stage caches written before `frequency` was removed carry the key; the
    # model ignores it rather than failing a resumed run.
    entity = Entity.model_validate_json(
        '{"id": "e1", "name": "Acme", "text_unit_ids": ["t1"], "frequency": 1}'
    )
    assert entity.text_unit_ids == ["t1"]
    assert "frequency" not in entity.model_dump()


def test_merged_relationships_share_no_state_with_the_stored_ones() -> None:
    # The merge returns copies: a caller changing a merged edge in place
    # (its attributes, its lineage) leaves the stored edges it read as they
    # were, the untouched ones included.
    stored = [
        Relationship(
            id="r1",
            source_id="e1",
            target_id="e2",
            type="SUPPLIES",
            text_unit_ids=["t1"],
            attributes={"filters": {"file": ["a.txt"]}},
        ),
        Relationship(
            id="r2",
            source_id="e2",
            target_id="e3",
            type="SHIPS",
            text_unit_ids=["t2"],
            attributes={"filters": {"file": ["b.txt"]}},
        ),
    ]
    snapshot = [r.model_dump() for r in stored]
    delta = [
        Relationship(
            id="r9",
            source_id="e1",
            target_id="e2",
            type="SUPPLIES",
            text_unit_ids=["t3"],
            attributes={"filters": {"file": ["c.txt"]}},
        )
    ]
    for merged in merge_relationships(stored, delta):
        assert merged.attributes is not None
        merged.attributes["filters"]["file"].append("changed.txt")
        merged.text_unit_ids.append("t-changed")
    assert [r.model_dump() for r in stored] == snapshot
