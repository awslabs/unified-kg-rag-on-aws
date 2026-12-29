# 0009. The router's `global` entry claims overviews only

Status: accepted (recorded 2026-12-29).

**Context.** `auto` picks a strategy from a one-paragraph entry each has
(`STRATEGY_ROUTING_GUIDE`). `global`'s claims "Trend analysis, domain
overviews, comprehensive theme exploration", so thematic questions that also
name items mostly go to `mix`. A wider entry, which also claimed themes,
patterns, trends and comparisons that run through many documents, moved them
to `global` as intended.

**Decision.** The entry stays narrow. The `global` answers the wider entry
led to lose to `mix`'s in the same answer style and cite no document. The
routes alone do not show that: before you change the entry, compare the
answers of the questions it moves, with both strategies in the same style.

**Rejected.**

- The wider entry.
- Wider with "not for a single fact or a chain of facts about a named
  entity": it moved multi-hop questions from `iterative` to `local` (91, 89,
  92 of 100 against 95, 94, 97).
- Repairing `global` so that it earns the questions (GPT-6.2 Sol, against
  concise `mix`): without the map points that only say what one batch of
  reports lacks it won 0.24 [0.13, 0.35] (49 questions); with every report
  mapped instead of 99 at most, 0.46 [0.33, 0.60], and 0.33 [0.21, 0.45]
  against `mix` in the same style (42 questions), at 66 s at the median and
  $0.33 a question on the MuSiQue index.
- `mix` with the comprehensive style by default (`search.answer_prompt_style:
  {mix: comprehensive}`). It suits thematic questions: 0.68 [0.59, 0.78]
  against concise `mix` (GPT-6.2 Sol), with citations, for $0.010 and 7.8 s
  more a query. But it loses directness (0.06 [0.02, 0.11]) and applies to
  every question `mix` answers, narrow ones too, which no run compared.

**Evidence.** *The routes* (2026-12-20, the router call alone, Claude Haiku
5.5, the default candidates and `ppr` base, the router prompt of commit
`96034f6e`, three passes of each entry, interleaved, on the question sets of
the 1,895-paragraph MuSiQue index):

| Set | `global`, narrow entry | `global`, wider entry | Other routes, wider entry |
|---|---|---|---|
| 50 sensemaking | 14, 12, 16 of 50 | 44, 42, 44 of 50 | the rest `mix` |
| 100 multi-hop | 0, 0, 0 | 0, 0, 0 | `iterative` 96, 95, 95 (narrow 94, 94, 97), the rest `local` |
| 59 single-hop | 0, 0, 0 | 0, 0, 0 | `local` 56, 54, 56 (narrow 54, 52, 55), `mix` 2 to 4 (narrow 4 to 7), `iterative` 1, 1, 0 |

Of 88 thematic questions that a model wrote from the source text of four
corpora, not from the community reports, 40 went to `global` with the narrow
entry and 79 with the wider one (means of three passes); the routes of 88
look-up questions of the same corpora did not change significantly.

*The answers* (2026-12-28, one repeat, the default models). 78 questions
changed their majority route to `global`; 68 of them, 67 of which `mix` had
answered, were answered both ways: 39 on the MuSiQue index of 1,895
paragraphs, 9 on public documents in several formats, 13 on Korean, Japanese,
Chinese and English Wikipedia articles, 7 on long English Wikipedia articles.
Win rate of `global` on which answer is better overall (0.5 is a tie; both
orders, citation markers removed, 95% intervals over the questions):

| Judge | against `mix` in the same comprehensive style | against `mix` as shipped (concise) |
|---|---|---|
| Opus 5.5, told that length is no merit | 0.12 [0.05, 0.19] | 0.27 [0.18, 0.36] |
| GPT-6.2 Sol, told the same | 0.16 [0.09, 0.25] | 0.27 [0.18, 0.37] |
| GPT-6.2 Sol, the GraphRAG paper's criteria | 0.18 [0.10, 0.28] | 0.34 [0.24, 0.45] |
| Grok 4.7, the paper's criteria | 0.24 [0.15, 0.33] | 0.52 [0.40, 0.62] |
| Grok 4.7, told that length is no merit | not run | 0.37 [0.27, 0.47] |
| DeepSeek V3.2, the paper's criteria | 0.38 [0.30, 0.46] | 0.75 [0.66, 0.84] |
| DeepSeek V3.2, told that length is no merit | not run | 0.61 [0.52, 0.71] |

- In the same style all four judges prefer `mix`, at about the same length
  (`global` 1.1 times as long). By corpus the one tie is DeepSeek V3.2's on
  MuSiQue, 0.55 [0.46, 0.64]; on the other three corpora Opus 5.5 and GPT-6.2
  Sol preferred `mix` in every verdict.
- Against the concise default the judge decides: `global` answers 2.2 times
  as long, and the judges differ in what that is worth to them.
- Without any judge: all 68 `mix` answers cite their documents and no
  `global` answer does; the median answer took 21.5 s with `global` and 9.9 s
  with `mix`, for $0.050 and $0.069 a query.
- The narrow entry already tells the two kinds of question apart: on 33
  thematic questions that go to `global` under either entry, its answer and
  concise `mix`'s are level (0.50 [0.35, 0.65], GPT-6.2 Sol).

Limits: LLM judges and one repeat (a second run of `global` on 49 of the
questions won 0.20 [0.11, 0.31] against concise `mix`, GPT-6.2 Sol); more
than half of the questions from one corpus, and four corpora in all; 29 of
the 68 questions were written from the report summaries that `global` reads,
which favours it: 0.47 on those against 0.12 on the other 39 (Opus 5.5 and
GPT-6.2 Sol, against concise `mix`).
