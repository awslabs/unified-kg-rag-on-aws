`answer_match` and `graph_aware` read a word that ends in a combining mark, as most words of Hindi, Bengali and
Tamil do, as any other word: the hyphen after it was deleted or read as a minus sign, so neither `राज्य` nor
`संचालित` was found in `राज्य-संचालित`, and `धारा-370` stated -370. A number glued to such a word (`धारा370`) is
part of it, as in `Section370`, and `सी++` keeps its `++`. A zero-width joiner, which many Persian, Arabic and
Indic words hold, no longer keeps a word from matching the same one written without it.
