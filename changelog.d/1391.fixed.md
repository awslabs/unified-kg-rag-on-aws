`answer_match` and `graph_aware` compare digits grouped in threes as one number whatever groups them: the gold
`12 500` matches `12,500`, `12500` and the same digits typed with no-break or thin spaces, in exact match and
token F1 too. A plain space still separates two numbers as well (`500` matches `12 500`).
