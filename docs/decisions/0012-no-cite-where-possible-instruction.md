# 0012. No "cite where possible" instruction for `global` and `drift`

Status: accepted (recorded 2026-12-29).

**Context.** `global` and `drift` answers with citations are less
comprehensive than without
([Citations](../concepts/defaults-and-evidence.md#citations)). An extra
instruction was tried to win that back: cite where possible, and keep a
relevant point that has no marker. It departs from MS GraphRAG's global
reduce prompt ("Do not include information where the supporting evidence for
it is not provided").

**Decision.** Removed. With citations on, both use the plain citation
instruction of the other strategies.

**Rejected.** Keeping it: it won no comprehensiveness back and cost `global`
directness.

**Evidence.** The 50 sensemaking questions with and without it (four runs,
ABBA order, pooled), judged on 2026-11-12 (package at commit `ac77f33d`, the
symmetric differential judge: both split slots, both answer orders, Opus 5.5
judging and Haiku 5.5 splitting at `judge_effort: low`, Holm p over the 8
tests, 95% intervals). The answers without the instruction won
comprehensiveness 0.438 [0.360, 0.518] (`global`, Holm p 0.88) and 0.425
[0.320, 0.530] (`drift`, Holm p 0.99): both lean a little toward the
instruction, n.s. Without it `global` answers were more direct, 0.637 [0.568,
0.700], Holm p 0.008, with a slot effect of -0.005; diversity and empowerment
were n.s. for both. `drift` was judged on its first repeat only (50 pairs),
so its intervals are wider; it was n.s. on every criterion, and its
comprehensiveness slot effect was +0.230. `global` citation precision on
MuSiQue was 0.1225 against 0.1222. The saved answers are not kept.
