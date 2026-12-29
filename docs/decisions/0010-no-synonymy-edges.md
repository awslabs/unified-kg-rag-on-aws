# 0010. No synonymy edges

Status: accepted (recorded 2026-12-29).

**Context.** HippoRAG 2 links similar phrases with synonymy edges: kNN over
the phrase embeddings, a score of at least a threshold, at most 100 per
node.

**Decision.** The graph build makes none. They did not raise recall, and
some join things that differ.

**Rejected.** Building them at any threshold from 0.95 to 0.80.

**Evidence.** Retrieval only (December 2026): built over the stored name
embeddings of the 19,668 entities of the MuSiQue index of 1,895 paragraphs,
by upstream's rule (with `\w` in place of its `[A-Za-z0-9]` name filter,
which skips every CJK name). Thresholds 0.95, 0.90, 0.85 and 0.80 gave 96,
293, 583 and 1,030 pairs (1.0-9.1% of the entities). Weighted by similarity
in the PageRank (2 to 24 synonym edges a query at 0.80), they left `ppr`
recall@5 at +0.0 at every threshold (0.85: -0.5 [-1.4, 0.0]) and `local` at
-0.7 to 0.0 (70 questions, intervals within 4 points).

A hand check of the pairs found 13 of 14 right at 0.95-1.0, 8 of 14 at
0.90-0.95 and 11 of 14 at 0.85-0.90. The false joins are numbers and ranges
("300,000 elevators" with "610,000 elevators", "$19 million" with "$19
billion"), and on a multilingual index almost every cross-script pair at 0.8
or more joined years and dates of two languages.
