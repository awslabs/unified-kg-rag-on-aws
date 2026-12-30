`run-eval` and `prepare-benchmark assertions` check that they can write to their output directory before the first
model call and exit 2, naming it, when they cannot. A read-only directory was found out when the results were saved:
the calls were paid for and nothing was kept.
