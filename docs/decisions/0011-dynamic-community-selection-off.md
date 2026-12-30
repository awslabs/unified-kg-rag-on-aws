# 0011. Dynamic community selection stays off

Status: accepted (recorded 2026-12-29).

**Context.** MS GraphRAG's dynamic selection rates community reports for the
query before it maps them, and reports a lower cost than mapping a large
cut. Here the fixed cut is already capped at 99 reports
(`search.global_search.max_reports_per_level`), the most similar to the
query.

**Decision.** `search.global_search.use_dynamic_selection` is off by
default. Nothing bounds the number of ratings: raise
`search.query_timeout_seconds` when you turn it on.

**Rejected.** Turning it on by default.

**Evidence.** The 50 sensemaking questions with and without it on the
MuSiQue index of 1,895 paragraphs, one repeat, the default models (December
2026, package at commit `87529835`; the differential pairwise judge, Opus
5.5, both orders):

| | `global` (fixed cut) | `global`, dynamic selection |
|---|---|---|
| Model calls a query | 11.9 | 268.6 (about 260 report ratings at depth 0) |
| Input tokens a query | 131k | 520k (+298%) |
| Cost a query | $0.0631 | $0.1044 (+65%) |
| Latency (mean) | 78 s | 160 s; 24 of 50 failed at `search.query_timeout_seconds` (180) |
| Win rate of dynamic selection, the 26 answered | — | comprehensiveness 0.32 [0.20, 0.44], diversity 0.30, empowerment 0.19, directness 0.24 (Holm p <= 0.007); the two orders agreed on 82% |

Depth 0 holds about 260 reports to rate, so dynamic selection rated 2.6
times the reports the fixed cut mapped. The run was slow for both: in other
runs on this index the fixed cut took 21.5 to 29 s at the median, so part of
the timeouts is the load of that run. The cost and the lost comparisons are
not.
