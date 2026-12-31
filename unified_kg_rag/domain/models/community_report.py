# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0
from pydantic import BaseModel, Field

from .base import Named


class CommunityFinding(BaseModel):
    """One structured insight inside a community report (MS GraphRAG parity).

    MS GraphRAG community reports are not free text: each is a list of findings,
    where every finding has a one-line ``summary`` and a multi-sentence
    ``explanation``. Keeping findings structured (rather than baking them into a
    single prose blob) lets downstream search rank, truncate, and cite individual
    insights instead of an opaque paragraph.
    """

    summary: str = Field("", description="One-line headline for this insight")
    explanation: str = Field(
        "", description="Multi-sentence supporting detail for the finding"
    )
    entity_ids: list[str] = Field(
        default_factory=list,
        description="Ids of the entities the finding cites as its evidence "
        "(its [Data: Entities (...)] references, resolved against the "
        "report's input)",
    )
    relationship_ids: list[str] = Field(
        default_factory=list,
        description="Ids of the relationships the finding cites as its "
        "evidence ([Data: Relationships (...)])",
    )


class CommunityReport(Named):
    community_id: str = Field(
        description="The ID of the community this report is associated with"
    )
    summary: str = Field("", description="Summary of the report")
    full_content: str = Field("", description="Full content of the report")
    findings: list[CommunityFinding] = Field(
        default_factory=list,
        description="Structured insights (MS GraphRAG parity). ``full_content`` "
        "is rendered deterministically from these plus the summary/rating.",
    )
    rating: float = Field(
        0.0,
        ge=0.0,
        le=10.0,
        description="Importance/impact-severity rating 0-10 (MS GraphRAG parity)",
    )
    rating_explanation: str = Field(
        "", description="One-sentence justification for the rating"
    )
    rank: int | None = Field(
        1,
        description="Rank of the report, used for sorting. Higher means more important",
    )
    size: int | None = Field(
        None, description="The size of the report's community (how many entities)"
    )
    period: str | None = Field(None, description="The period of the report")
    # `default=` (not a positional default) so the fields are genuinely optional
    # at construction: existing call sites that predate them keep type-checking.
    #
    # Both fields record community MEMBERSHIP provenance, not report-input
    # provenance: they are the union over every member entity, so they may name
    # text units and documents that `max_entities_per_report` or the token
    # budget kept out of the report prompt, and they do not establish
    # sentence-level citation support. That is the useful contract: it is what a
    # consumer needs to filter reports by source or re-summarize them per reader.
    text_unit_ids: list[str] | None = Field(
        default=None,
        description="Candidate source text units associated with this report's "
        "community (the union of its member entities' text_unit_ids). Community "
        "membership provenance: may include units omitted from the report prompt "
        "by input limits such as max_entities_per_report, and does not establish "
        "sentence-level citation support",
    )
    document_ids: list[str] | None = Field(
        default=None,
        description="Candidate source documents of the community's text units. "
        "Community membership provenance for filtering reports by source "
        "document; may include documents omitted from the report prompt, and does "
        "not establish sentence-level citation support",
    )
    # The community's place in the hierarchy, which global search selects
    # reports by (``domain.ingestion.community_hierarchy``). Set when the
    # report is indexed, from the run's communities.
    level: int | None = Field(
        default=None,
        description="Community level, counted from the finest (0) up",
    )
    depth: int | None = Field(
        default=None,
        description="Depth below the first Leiden pass over the whole graph "
        "(0; one more per split, negative for the coarser levels above it), "
        "the level MS GraphRAG's community_level counts",
    )
    min_cut_depth: int | None = Field(
        default=None,
        description="The shallowest hierarchy cut the report belongs to: one "
        "below its parent's depth, or every shallower cut for a community "
        "without a parent (community_hierarchy.ROOT_CUT_DEPTH)",
    )
    parent_community_id: str | None = Field(
        default=None, description="The parent community's id; None for a root"
    )
    child_community_ids: list[str] = Field(
        default_factory=list, description="The child communities' ids"
    )

    def render_full_content(self) -> str:
        """Render a human/embedding-friendly report body from structured fields.

        Keeps the free-text ``full_content`` (used for embeddings, global-search
        map-reduce, and display) in sync with the structured ``findings``/``rating``
        so the new structure does not require a second LLM call or a separate
        index path.
        """
        lines: list[str] = []
        if self.name:
            lines.append(f"# {self.name}")
        if self.rating:
            rating_line = f"Importance rating: {self.rating:.1f}/10"
            if self.rating_explanation:
                rating_line += f" — {self.rating_explanation}"
            lines.append(rating_line)
        if self.summary:
            lines.append(self.summary)
        for finding in self.findings:
            if not (finding.summary or finding.explanation):
                continue
            if finding.summary and finding.explanation:
                lines.append(f"## {finding.summary}\n{finding.explanation}")
            else:
                lines.append(f"## {finding.summary or finding.explanation}")
        return "\n\n".join(lines)
