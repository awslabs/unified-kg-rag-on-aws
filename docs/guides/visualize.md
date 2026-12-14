# Visualization (`run-visualization`)

A **standalone** renderer that draws from an exported visualization-data
JSON; it does **not** re-run ingestion or touch AWS. Every flag with its
default: [CLI Reference](../reference/cli.md#run-visualization).

## Examples

```bash
# Render the newest export of the default namespace (run-ingestion prints its path)
run-visualization --namespace default --output-directory ./viz --config-path config.yaml

# Render all renderers of one file
run-visualization --data-path visualization_data.json --output-directory ./viz --config-path config.yaml

# Only the interactive renderer
run-visualization --data-path visualization_data.json --renderers interactive --config-path config.yaml
```

The two renderers are **`interactive`** (pyvis; it needs the `viz` extra,
`uv sync --inexact --extra viz`,
[Install](../getting-started/aws.md#install)) and **`static`**
(dependency-free HTML with inline SVG; it runs on a core install). Without
`--renderers` every renderer runs, and one whose extra is missing is left
out with a WARNING (on a core install, `static` alone); a renderer
`--renderers` names exits 2 without its extra. Both are configured under
`graph.visualization` (`interactive.*`, `static.*`, `centrality.*`; every
key: [Configuration Reference](../reference/configuration.md)).
Ingestion itself renders nothing. Another renderer plugs in through
`@register_renderer` ([Design Doc §15](./extend.md#15-extension-guide)).

## Input and output

- **The input.** `run-ingestion` writes `visualization_data.json` at the end
  of a full build, read from the index namespace's stores, and prints its
  path (`visualization_data` in its JSON result): the whole graph as queries
  see it, also in a namespace other corpora share. An incremental run writes
  none (the export reads the whole graph, a cost in proportion to the
  namespace rather than to the delta): `run-visualization` builds it from
  the stores when asked. The entities, claims and community reports are read a page
  at a time from the vector store, each entity's communities from the graph
  store, and the relationships from the vector store (the graph store
  without a relationships index); a namespace without community detection
  (`indexing.methodologies` without `graphrag`) has an empty hierarchy. A
  failed export is logged and never fails the run. The file names its
  namespace first (`"namespace"`), then the build the stores held
  (`"built_at"`, the build record's). The export runs once the run gave up
  the namespace's lease (it only reads), and a run that wrote, deleted and
  re-annotated nothing keeps an export of the build the stores still hold:
  its own, else that of the run the build record names
  (`visualization_export_run`), on this disk or, with the S3 cache sync on,
  in the bucket (a deployed task starts on an empty disk: its first bytes
  are read to check the build), else the newest of the namespace where
  ingestion writes them (a run under a new pipeline id prints that one).
  A full build writes an export of an earlier build, or one that is gone,
  again.
- **Which file.** `--data-path`, else the namespace's (`--namespace`, else the
  config's) newest `visualization_data.json` under
  `graph.visualization.outputs_directory`, `outputs/visualization`,
  `--cache-directory` (default `cache`) and `--output-directory` when it
  names the build the stores hold, else one built from the stores into
  `--output-directory` (one pass over the stored items; `--config-path` and
  the provider flags name the stores). The JSON result's `data_path` names
  it. With the stores unreachable or not configured, the newest export is
  rendered with a WARNING (exit 1, or 2 for a missing setting, when there
  is none); a namespace that holds no graph exits 2.
- **Where.** `graph.visualization.outputs_directory`, by default
  `<cache directory>/<pipeline_id>/visualization/`. The command prints the
  directory and each file it wrote on stdout (the JSON result's
  `output_directory` and `files`). S3 cache sync uploads the
  `.json` only; re-render the HTML locally.
- **What.** Nodes (colored by their level-0 `community_id`), edges and the
  community hierarchy, without vectors. Writing it calls no model;
  `run-visualization` computes a seeded spring layout from the graph
  topology when it renders, and the `centrality` metrics only when `static`
  is among the renderers (the interactive page does not read them; on a
  5,000-node graph with betweenness on, an `interactive`-only run took 22 s
  instead of 71 s). Betweenness is off by default
  (`centrality.calculate_betweenness`): exact or sampled, its time grows with
  the graph. A metric that is off or failed to compute is left out of the
  centrality chart, not drawn as 0.
- **Files.** `interactive` writes `interactive_graph.html` and, with a
  community hierarchy, `community_hierarchy.html`. `static` writes
  `degree_distribution.html`, `centrality_comparison.html` (the top 25 nodes
  by degree, with their degree and PageRank, and their betweenness when
  `centrality.calculate_betweenness` is `true`) and
  `community_size_distribution.html` (level 0): each is one page with an
  SVG chart and a tooltip on every bar, which needs no script or network.
  The `interactive` pages carry vis.js inline
  (`graph.visualization.interactive.cdn_resources: in_line`, the default),
  but pyvis's page template links Bootstrap's CSS and JS from jsDelivr
  whatever that setting says: opened offline, or where jsDelivr is not
  reachable, a page loses Bootstrap's styling, and opening it sends a
  request to that host.
  They go to `--output-directory`, by default
  `visualization_outputs/<namespace>` (the namespace the data names, else
  `--namespace`'s), so two namespaces' pages never replace each other's. A
  renderer that runs removes each of its pages it does not draw this time
  (the hierarchy page of data without communities), so the directory never
  mixes its pages of an earlier render with this one's.
- **Size.** The interactive graph keeps the top `interactive.max_nodes` nodes
  by degree (default 600; 2000 take about 15 s to lay out) and the links
  between them that hold at most `interactive.max_edges` relationships
  (default 3000; a link merging several counts each), each node's
  strongest first, so a dense graph stays a page of about 1 MB
  ([measured](../concepts/defaults-and-evidence.md#graph-page-size)). It
  lays out only those, each connected component on its own, packed in rows
  largest first: the console's Graph page draws the same nodes and links at
  the same positions. A page that drew part of the graph says at its top how
  many of the entities and of their relationships it drew, as the Graph page
  does, and the run logs the same at WARNING.
- Edge width and opacity are log-scaled to the graph's own weight range.
- Only files a renderer wrote are reported (an earlier file of the same name
  is removed first); when nothing is rendered (an empty graph), or a
  renderer fails while others write their files, the command exits `1`
  (the JSON output names it in `failed_renderers`).
