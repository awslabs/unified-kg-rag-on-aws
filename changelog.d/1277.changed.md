The Turkish dotted capital `İ` folds to `i` in entity keys, the resolver's name keys and `answer_contains`, as
Lucene's lowercase already read it in search: `İzmir`, `İZMİR` and `Izmir` are one entity (casefold wrote `i` and a
combining dot above, so a name in capitals keyed apart and became a second entity), and `İZMİR` contains the gold
`İzmir`. The dotless `ı` stays its own letter. Entity and relationship ids of such names change (*Upgrading*).
