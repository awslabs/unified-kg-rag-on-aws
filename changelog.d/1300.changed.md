`auto`'s router reads `iterative` as wrapping the base it runs (`search.iterative_search.base`, `ppr` by default),
described by that base's own router entry, where it read "a local or mix search" whatever the base. Routed again on
Claude Haiku 5.5, the share of questions sent to `iterative` stayed within the router's pass-to-pass noise (MuSiQue
multi-hop 287 of 300 against 291, single-hop 0 of 177 against 2, sensemaking 0 either way)
([routing evidence](docs/concepts/defaults-and-evidence.md#iterative-follow-up-rounds)).
