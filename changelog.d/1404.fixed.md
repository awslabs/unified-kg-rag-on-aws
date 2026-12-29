`answer_match` and `graph_aware` read every currency sign as they read `$`: `1,250` was not found in `€1,250`,
`£1,250` or `₹1,250`, nor `€1,250` in `1,250 €`. A sum no longer matches one in another currency (`$1,250` matched
`1,250 €`, and `$5` `価格は¥5です`), nor a measure (`$5` in `5 km`).
