The other names gone before 0.3.0 are unknown names too. The evaluator `langchain`, which
`evaluation.enabled_evaluators` dropped with a WARNING, is refused there and in `--evaluators`, naming the valid ones:
`ragas` scores the same (`answer_correctness`). `run-eval --from-results` refuses a saved run with its scores, which
only a version before 0.3.0 wrote. The flags `--enable-thinking` (`run-rag` and `run-eval`: use `--effort`),
`run-rag --use-memory` (use `--interactive`) and `run-eval --verbose` or `-v` (use `--log-level DEBUG`) stay usage
errors (exit 2), which now say `unrecognized arguments` only. A weight in `search.fusion.fusion_weights` on
`opensearch_all`, `vector_all`, `opensearch_community_reports`, `opensearch_candidate_community_reports` or
`opensearch_expanded_community_reports` loads without a WARNING; no strategy uses these buckets, so it still changes
nothing: delete it.
