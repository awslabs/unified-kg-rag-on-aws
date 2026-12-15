# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0
"""The ``graph`` section: centrality, reports, community detection, visualization."""

from pathlib import Path

from pydantic import (
    Field,
    model_validator,
)

from unified_kg_rag.domain.models.evidence import ESSENTIAL, evidence

from ._common import ConfigSection


class CentralityConfig(ConfigSection):
    calculate_degree: bool = Field(
        default=True,
        description="Calculate degree centrality to measure node connectivity",
    )
    calculate_betweenness: bool = Field(
        default=False,
        description=(
            "Compute betweenness centrality (bridge nodes) for the "
            "visualization; ingestion itself computes no centrality. Off by "
            "default at every graph size, because its time grows with the "
            "graph whether it is exact or sampled. When it is off, the static "
            "centrality chart draws degree and PageRank only. On graphs larger "
            "than betweenness_auto_sample_threshold nodes it is sampled instead "
            "of computed exactly."
        ),
    )
    calculate_pagerank: bool = Field(
        default=True,
        description="Calculate PageRank centrality to rank node importance",
    )
    pagerank_alpha: float = Field(
        default=0.85,
        ge=0.0,
        le=1.0,
        description="PageRank damping factor",
        json_schema_extra=evidence("upstream", "NetworkX's PageRank alpha, 0.85"),
    )
    pagerank_max_iter: int = Field(
        default=100,
        ge=1,
        description="Maximum iterations for PageRank convergence",
        json_schema_extra=evidence("operational"),
    )
    betweenness_k: int | None = Field(
        default=None,
        ge=1,
        description="Sample size for betweenness calculation (None for all nodes)",
    )
    betweenness_auto_sample_threshold: int = Field(
        default=2000,
        ge=1,
        description="When betweenness_k is None (exact) AND the graph has more "
        "nodes than this, automatically switch to sampled betweenness (using "
        "this value as the pivot-sample size) instead of exact all-pairs "
        "shortest paths. Exact betweenness is O(V*E) and stalls on large real "
        "graphs; sampling bounds the number of source nodes, and the time "
        "still grows with the graph's nodes and edges. Raise this to "
        "force exact computation on larger graphs.",
        json_schema_extra=evidence("operational"),
    )
    betweenness_seed: int = Field(
        default=42,
        description="Random seed for sampled betweenness (a set betweenness_k, "
        "or the automatic sampling above betweenness_auto_sample_threshold). "
        "Fixed for reproducibility: sampled "
        "betweenness picks random pivots, so without a seed centrality is "
        "non-deterministic.",
        json_schema_extra=evidence("operational"),
    )


class ReportGenerationConfig(ConfigSection):
    enabled: bool = Field(
        default=True,
        description=(
            "Enable automatic community report generation. Off: global and "
            "drift search, which answer from the reports, are refused (local "
            "reads graphrag without them; a WARNING at load says so). A run "
            "turning it off for a namespace that holds reports is refused "
            "while the namespace holds other source scopes' documents."
        ),
    )
    max_entities_per_report: int = Field(
        default=50,
        ge=1,
        description="Maximum entities per community report",
        json_schema_extra=evidence(
            "deviation", "MS GraphRAG's reports have no entity cap"
        ),
    )
    max_report_context_tokens: int = Field(
        default=4000,
        ge=1,
        description="Token budget for the entity/relationship (and, with "
        "claim extraction on, claim) context packed into a community report "
        "prompt. As MS GraphRAG's sort_context, relationships are packed by "
        "combined endpoint degree (most connected first), each with its two "
        "entities and their claims, then the entities with no relationship "
        "in the community, up to this budget. max_entities_per_report remains "
        "an additional upper bound on entity count. MS GraphRAG's default is "
        "8000 with max_cluster_size 10: raise this (more report input tokens "
        "per call) when reports of large communities keep few relationships.",
        json_schema_extra=evidence(
            "deviation", "MS GraphRAG's community report max_input_length: 8000"
        ),
    )
    content_length: str = Field(
        default="medium",
        pattern="^(short|medium|long)$",
        description="Report length, as the number of findings the report asks "
        "for: short (5-7), medium (7-10), long (10-15)",
    )
    enable_sub_community_rollup: bool = Field(
        default=True,
        description="When a parent community's entity/relationship context is "
        "cut at max_report_context_tokens, add the summaries of its child "
        "communities' reports (largest first, within a budget of "
        "max_report_context_tokens of their own, so the prompt holds at most "
        "about twice it) after the context kept, so what was cut is still "
        "summarized. MS GraphRAG substitutes the child reports for raw "
        "context instead. Reports are then generated level by level, the "
        "finest first (a level waits for the one below); false generates "
        "every level at once and only cuts the context.",
    )


class CommunityDetectionConfig(ConfigSection):
    enabled: bool = Field(
        default=True,
        description=(
            "Run Leiden community detection + LLM community-report generation "
            "during indexing, when indexing.methodologies selects graphrag "
            "(its strategies need the reports). false leaves graphrag out of "
            "what ingestion builds, as indexing.methodologies: [lightrag] "
            "does: no Leiden pass and no report calls."
        ),
        json_schema_extra=ESSENTIAL,
    )
    resolution: float = Field(
        default=1.0,
        gt=0.0,
        le=10.0,
        description=(
            "Leiden modularity resolution: higher gives more, smaller "
            "communities (and more report calls); lower gives fewer, larger "
            "ones."
        ),
        json_schema_extra=evidence("upstream", "MS GraphRAG's Leiden resolution, 1.0"),
    )
    random_state: int = Field(
        default=42,
        ge=1,
        description="Leiden random seed (a positive integer; the native Leiden "
        "rejects 0). The same graph and seed give the same communities.",
        json_schema_extra=evidence("operational"),
    )
    max_levels: int = Field(
        default=5,
        ge=1,
        description=(
            "The most levels the community hierarchy holds: the first Leiden "
            "pass's splits and the coarser levels above it together. A "
            "first-pass community whose splits reach this many levels is "
            "dropped from the top, its pieces taking depth 0 (graspologic's "
            "hierarchical_leiden has no cap), so depth 0 is then finer than "
            "MS GraphRAG's level 0; at the defaults (max_cluster_size 20) the "
            "first pass of the test graphs keeps every level."
        ),
        json_schema_extra=evidence("unmeasured"),
    )
    trials: int = Field(
        default=3,
        ge=1,
        description="Number of independent Leiden runs to find best partition "
        "(MS GraphRAG runs 1).",
        json_schema_extra=evidence("deviation", "MS GraphRAG runs 1"),
    )
    extra_forced_iterations: int = Field(
        default=2,
        ge=0,
        description="Additional optimization iterations after convergence "
        "(MS GraphRAG runs 0).",
        json_schema_extra=evidence("deviation", "MS GraphRAG runs 0"),
    )
    max_cluster_size: int = Field(
        default=20,
        ge=2,
        description="Maximum members per community before it is split: "
        "entities at level 0, child communities above. A larger Leiden "
        "community is re-partitioned "
        "on its own subgraph, recursively, until every piece fits or Leiden "
        "finds no finer split, and stays the parent of its pieces (as in MS "
        "GraphRAG's hierarchical Leiden). Without the "
        "bound, modularity's resolution limit grows communities with the "
        "corpus beyond what one report's max_report_context_tokens can "
        "describe (or a parent's roll-up can summarize). MS GraphRAG's default "
        "is 10 with a larger report budget; 20 typically keeps a leaf's "
        "entities and relationships, or a parent's child summaries, within the "
        "default 4000-token report context.",
        json_schema_extra=evidence("deviation", "MS GraphRAG's max_cluster_size: 10"),
    )
    min_community_size: int = Field(
        default=3,
        ge=1,
        description=(
            "Minimum entities per level-0 community: a smaller one merges into"
            " the neighbour it shares the most edge weight with, unless that "
            "would exceed max_cluster_size. A connected component of fewer "
            "entities (an isolated entity, a pair) has no neighbour and gets "
            "no community or report. 1 = cluster every component. MS GraphRAG "
            "keeps every Leiden community whatever its size: a deliberate "
            "extension, as a one- or two-entity report restates its members "
            "at a report call each."
        ),
        json_schema_extra=evidence(
            "deviation", "MS GraphRAG keeps every community (no size floor)"
        ),
    )
    report_generation: ReportGenerationConfig = Field(
        default_factory=ReportGenerationConfig,
        description="Community report generation configuration",
    )

    @model_validator(mode="after")
    def _check_cluster_size_bounds(self) -> "CommunityDetectionConfig":
        if self.min_community_size > self.max_cluster_size:
            raise ValueError(
                f"min_community_size ({self.min_community_size}) must not exceed "
                f"max_cluster_size ({self.max_cluster_size})"
            )
        return self


class InteractiveGraphSettings(ConfigSection):
    """The interactive pyvis graph (``interactive_graph.html``)."""

    height: str = Field(default="900px", description="Canvas height (CSS).")
    width: str = Field(default="100%", description="Canvas width (CSS).")
    physics_enabled: bool = Field(
        default=False, description="Run the pyvis physics simulation."
    )
    cdn_resources: str = Field(
        default="in_line",
        description="pyvis cdn_resources: in_line, local or remote. Where vis.js "
        "comes from; pyvis's page links Bootstrap's CSS and JS from jsDelivr "
        "whatever it says, so a page opened offline loses that styling.",
    )
    background_color: str = Field(default="#f8fafc", description="Canvas colour.")
    font_family: str = Field(default="Arial", description="Label font.")
    tooltip_delay: int = Field(
        default=200,
        ge=0,
        description="Tooltip delay (ms).",
        json_schema_extra=evidence("operational"),
    )
    max_nodes: int | None = Field(
        default=600,
        ge=0,
        description="Nodes a drawn graph keeps, the top-N by degree: this "
        "page's and the console's Graph page's (the rest are listed and found "
        "by search there); 0 or null disables the cap. The layout is "
        "quadratic in them: 600 take about 1.4 s, 2000 about 15 s, on a "
        "sparse graph; a dense one takes longer (max_edges).",
        json_schema_extra=evidence(
            "operational",
            "spring layout on one core: a scale-free graph 600 nodes 1.4 s, "
            "1000 3.3 s, 2000 15.2 s; a dense one (density 0.11) 600 nodes "
            "2.1-2.9 s (docs/concepts/defaults-and-evidence.md#graph-page-size)",
        ),
    )
    max_edges: int | None = Field(
        default=3000,
        ge=0,
        description="Relationships a drawn graph keeps between its max_nodes, "
        "this page's and the console's Graph page's, by their links: each "
        "node's strongest link first (by weight, then the other end's "
        "degree), so every node keeps its own before any node a second; a "
        "link merging several relationships of one pair counts each, and one "
        "that no longer fits whole is drawn with its heaviest relationships "
        "that fit, one kept for each node's own strongest link. An entity's "
        "panel in the console still lists all of its links. 0 or null disables the cap. 3000 is "
        "5 per node at max_nodes 600: a sparse graph keeps all of them, and "
        "a dense one (the structural benchmark's large seed graph, 27,863 "
        "links between its 600 drawn nodes) went from 8.1 MB to 1.1 MB on "
        "the Graph page.",
        json_schema_extra=evidence(
            "operational",
            "payload of the console's Graph page at 600 nodes: 27,863 links "
            "8.1 MB, 3000 1.1 MB; a scale-free graph's 1,154 links kept "
            "(docs/concepts/defaults-and-evidence.md#graph-page-size)",
        ),
    )


class StaticChartSettings(ConfigSection):
    """The static charts (dependency-free HTML with inline SVG)."""

    figure_width: int = Field(
        default=900,
        ge=100,
        description="Chart width (px).",
        json_schema_extra=evidence("operational"),
    )
    figure_height: int = Field(
        default=600,
        ge=100,
        description="Chart height (px).",
        json_schema_extra=evidence("operational"),
    )
    font: str = Field(default="Arial, sans-serif", description="Chart font.")
    background_color: str = Field(default="#fdfdfd", description="Chart background.")
    log_scale_x: bool = Field(
        default=False, description="Logarithmic x axis on distributions."
    )


class VisualizationConfig(ConfigSection):
    centrality: CentralityConfig = Field(
        default_factory=CentralityConfig,
        description="Node centrality metrics the static renderer's centrality "
        "chart plots (computed at render time; no ingestion stage reads them). "
        "The interactive graph sizes nodes by degree, not by these.",
    )
    export_data: bool = Field(
        default=True,
        description="Write visualization_data.json (the index namespace's "
        "graph nodes, edges and community hierarchy, read from its stores) at "
        "the end of a full build, so run-visualization can render it, once "
        "the run gave up the namespace's lease. One pass over the stored "
        "items: no embedding or model call, no layout or centrality "
        "(run-visualization computes them). An incremental run writes none "
        "(run-visualization and the console build it from the stores); a "
        "run that wrote nothing keeps an export of the build the stores "
        "hold.",
    )
    outputs_directory: str | Path | None = Field(
        default=None,
        description="Directory ingestion writes visualization_data.json to. "
        "When unset, '<cache directory>/<pipeline_id>/visualization' "
        "(--cache-directory), so the file is synced to S3 with the cache, or "
        "'outputs/visualization' without a cache directory.",
    )
    interactive: InteractiveGraphSettings = Field(
        default_factory=InteractiveGraphSettings,
        description="Settings of the interactive pyvis graph.",
    )
    static: StaticChartSettings = Field(
        default_factory=StaticChartSettings,
        description="Settings of the static HTML/SVG charts.",
    )


class GraphConfig(ConfigSection):
    community_detection: CommunityDetectionConfig = Field(
        default_factory=CommunityDetectionConfig,
        description="Community detection configuration",
    )
    visualization: VisualizationConfig = Field(
        default_factory=VisualizationConfig,
        description="Visualization configuration",
    )
