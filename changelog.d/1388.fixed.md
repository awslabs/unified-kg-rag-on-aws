`々` (`佐々木`, `代々木`), `〆` and the zero `〇` (`二〇二四年`) are read as Han letters. They belonged to no script, so a
Japanese name was cut at one: with `processing.graph_extraction.entity_grounding` on, a gleaned relationship to
`佐々木` was dropped where its chunk names but does not list the person; the embedded search engine read `佐`, `々` and
`木` for `佐々木`; and `answer_match` found neither `42` in `各々42名` nor `AWS` in `各々AWSを使う`. No token estimate
changes, so every stored extraction, summary and vector is kept; a chunk grounded before keeps its verdicts until
it is extracted again.
