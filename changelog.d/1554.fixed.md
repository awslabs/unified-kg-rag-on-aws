`run-eval` keeps each answer's result, not the chain's whole output with every source's metadata (about 1.4 MB for a
`mix` answer, five times the result), until the last answer: a comparison of thousands of answers takes a fraction of
the memory.
