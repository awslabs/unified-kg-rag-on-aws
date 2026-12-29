# 0013. No question decomposition before retrieval

Status: accepted (recorded 2026-12-29).

**Context.** KAG plans a multi-hop question as sub-questions before it
retrieves. `iterative` instead reads what a first search found and lets a
controller name the bridge entities to follow.

**Decision.** `iterative` has the controller loop only. The decomposition,
built and measured beside it, was removed.

**Rejected.** Keeping it as a second mode of `iterative`.

**Evidence.** On 200 MuSiQue questions (2026-11-06, one repeat, both over
`mix`), the decomposition against the loop: token F1 -0.6 and
`answer_contains` -2.5, recall@5 +2.7, all n.s., for +$0.0009 a query at the
same latency. The saved answers are not kept. The loop itself:
[Iterative follow-up rounds](../concepts/defaults-and-evidence.md#iterative-follow-up-rounds).
