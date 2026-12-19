`auto`'s router entry for `global` now describes what `global` reads (the community reports written over the whole
corpus) and claims questions about themes, patterns, trends and comparisons across many documents, also when the
question lists several of the items it surveys as examples. Under the old entry ("Trend analysis, domain overviews")
the router sent most such questions to `mix`. Routed again on Claude Haiku 5.5 (three passes): 44, 42 and 44 of 50
sensemaking questions went to `global` against 14, 12 and 16; none of 100 multi-hop or 59 single-hop questions did,
as before, and the multi-hop share of `iterative` stayed within pass-to-pass noise ([routing
evidence](docs/concepts/defaults-and-evidence.md#the-global-entry-and-thematic-questions-that-list-examples)).
