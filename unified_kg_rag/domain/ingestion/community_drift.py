# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0
"""How far incremental runs have moved the communities from a full build's.

An incremental run clusters only its delta and appends the communities next
to the stored ones (re-clustering the whole graph would cost a full build).
A delta entity that already existed then sits in two level-0 communities, and
its earlier communities' reports do not reflect what the delta added. Each
entity records the ids of the level-0 communities it belongs to
(``community_ids``); a full build gives a clustered entity one, and the
cross-run merge unions the stored ids with the delta's, so the count of an
entity's level-0 communities is the number of clusterings that placed it.

A run that removes text units (a deleted or edited document) deletes the
communities and reports citing only them, but keeps the ones citing other
text units too: their reports were written from the removed text and may
still state it. The removal flags them outdated in the stores and the
commit writes them again from what remains (``report_refresh``); those it
cannot are listed in the build record (``IndexBuildRecord.outdated_reports``,
a rebuild reason until a run writes them again).

Across runs, the build record's community counters (``CommunityCounters``)
count the incremental commits and the communities since the last full
build; ``reset_reasons`` tells when ``indexing.community_compaction``
recommends a rebuild.
"""

import json
from collections.abc import Collection, Iterable

from pydantic import BaseModel, Field

from unified_kg_rag.domain.models import (
    Community,
    CommunityCounters,
    DocumentDelta,
    Entity,
)
from unified_kg_rag.domain.models.config import CommunityCompactionConfig
from unified_kg_rag.shared.utils import compute_hash


class CommunityDrift(BaseModel):
    """Community drift an incremental run measured on the entities it wrote."""

    delta_communities: int = Field(
        description="Communities (all levels) this run appended"
    )
    clustered_entities: int = Field(
        description="Entities in this run's level-0 communities"
    )
    overlapping_entities: int = Field(
        description="Of those, entities that also belong to an earlier "
        "level-0 community"
    )
    stale_communities: int = Field(
        description="Earlier level-0 communities of the overlapping entities: "
        "their reports (and their parents') miss what this run added"
    )
    added_roots: int = Field(
        description="Communities of the first Leiden pass (depth 0) this run "
        "appended. Every cut of the hierarchy holds each, or its pieces, so "
        "global search maps at least this many more reports until a "
        "rebuild, however few entities they hold"
    )
    overlap_share: float = Field(
        description="overlapping_entities / clustered_entities"
    )
    outdated_reports: int = Field(
        default=0,
        description="Stored community reports kept although they cite a text "
        "unit this run removed, which it could not write again from what "
        "remains (report_refresh): they may state a deleted or edited "
        "document's text",
    )
    unclustered_entities: int = Field(
        default=0,
        description="Stored entities without a community that a small delta "
        "component this run clustered links to: a full build clusters them "
        "with it, an incremental run clusters only its delta",
    )
    rebuild_recommended: bool = Field(
        description="overlap_share reached indexing.community_drift_threshold, "
        "or a kept report cites removed text (outdated_reports)"
    )


def _level0(communities: Iterable[Community]) -> list[Community]:
    return [c for c in communities if str(c.level) == "0"]


def with_level0_community_ids(
    entities: list[Entity], communities: list[Community]
) -> list[Entity]:
    """``entities`` with the ids of their level-0 communities added.

    Copies only the entities that gain an id; the others are returned as is.
    """
    added: dict[str, list[str]] = {}
    for community in _level0(communities):
        for entity_id in community.entity_ids or []:
            added.setdefault(entity_id, []).append(community.id)
    result: list[Entity] = []
    for entity in entities:
        ids = added.get(entity.id)
        current = entity.community_ids or []
        new = [i for i in ids or [] if i not in current]
        result.append(
            entity.model_copy(update={"community_ids": [*current, *new]})
            if new
            else entity
        )
    return result


def measure_community_drift(
    entities: list[Entity],
    communities: list[Community],
    threshold: float,
    outdated_reports: Collection[str] = (),
    unclustered_entities: int = 0,
) -> CommunityDrift | None:
    """Drift of a delta run, from its merged entities and its communities.

    ``entities`` are the run's entities after the cross-run merge (their
    ``community_ids`` hold the stored ids too); ``outdated_reports`` the
    stored reports the run kept that cite a text unit it removed;
    ``unclustered_entities`` the stored entities left without a community
    that the run's clustered small components link to. ``None``
    when the run appended no communities and kept no outdated report.
    """
    if not communities and not outdated_reports:
        return None
    level0 = _level0(communities)
    delta_ids = {c.id for c in level0}
    members = {eid for c in level0 for eid in c.entity_ids or []}
    by_id = {e.id: e for e in entities}
    stale: set[str] = set()
    overlapping = 0
    for entity_id in members:
        entity = by_id.get(entity_id)
        earlier = set(entity.community_ids or []) - delta_ids if entity else set()
        if earlier:
            overlapping += 1
            stale |= earlier
    share = overlapping / len(members) if members else 0.0
    ids = {c.id for c in communities}
    return CommunityDrift(
        delta_communities=len(communities),
        clustered_entities=len(members),
        overlapping_entities=overlapping,
        stale_communities=len(stale),
        added_roots=sum(
            1
            for c in communities
            if (c.depth == 0 if c.depth is not None else c.parent not in ids)
        ),
        overlap_share=round(share, 4),
        outdated_reports=len(outdated_reports),
        unclustered_entities=unclustered_entities,
        rebuild_recommended=(bool(members) and share >= threshold)
        or bool(outdated_reports),
    )


def delta_key(delta: DocumentDelta, fingerprints: dict[str, str]) -> str:
    """The key of what a commit writes, its identity under a pipeline id
    (``commit_of``): the documents it processes, new or changed, and their
    content; the documents it deletes when it processes none. The run after
    one killed before its registry commit diffs that run's new documents
    changed (their write-ahead record) and no longer finds the records its
    removal deleted, yet commits the same delta
    (``CommunityChange.taken_over``)."""
    processed = sorted({*delta.new, *delta.changed})
    return compute_hash(
        json.dumps(
            (
                {
                    "processed": processed,
                    "content": {d: fingerprints.get(d) for d in processed},
                }
                if processed
                else {"deleted": sorted(delta.deleted)}
            ),
            sort_keys=True,
        )
    )


def reset_reasons(
    counters: CommunityCounters,
    compaction: CommunityCompactionConfig,
    drift_recommended: bool = False,
) -> list[str]:
    """Why ``counters`` call for re-clustering (``indexing.reset: true``),
    one phrase per threshold crossed; empty when none is, or without
    communities to compare."""
    if not (counters.communities_at_clustering or counters.communities_now):
        return []
    reasons: list[str] = []
    runs = compaction.max_runs_since_clustering
    if runs is not None and counters.runs_since >= runs:
        reasons.append(
            f"{counters.runs_since} incremental runs since the last full "
            f"clustering (max_runs_since_clustering: {runs})"
        )
    growth, ratio = compaction.max_community_growth, counters.growth_ratio
    if growth is not None and ratio is not None and ratio >= growth:
        reasons.append(
            f"{counters.communities_now} communities against the "
            f"{counters.communities_at_clustering} it clustered, {ratio:g}x "
            f"(max_community_growth: {growth:g})"
        )
    if compaction.on_drift_recommendation and drift_recommended:
        reasons.append("this run's community drift recommends a rebuild")
    return reasons
