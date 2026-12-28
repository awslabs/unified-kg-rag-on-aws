`answer_match` and `graph_aware` find a Chinese or Japanese gold that a Han numeral stands next to, across a
punctuation mark or beside a Latin word or a number in decimal digits: the numeral was read as part of the number
or the word on the other side, so `1991年` was not found in `不足十分之一。1991年成立`, `三江平原` in `二、三江平原`, `三星` in
`Acme、三星`, nor `2001年` in `中國大陸2001年`. A multiplier that touches a number stays part of it (`3` is not found in
`3億円`, nor `5000円` in `3万5000円`).
