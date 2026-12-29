`answer_match` and `graph_aware` read answers with one general reader, so `answer_contains`, `exact_match`,
`token_f1` and coverage change and do not compare with a run of 0.4.0 or earlier. Both texts become tokens (a
number, a word, or a letter of a script written without spaces), and every score compares those. Found now, where
0.4.0 scored 0: a number however its digits are typed (`12 500`, `1.234.567`, `12,34,567`, `১৮১৫`), before a unit
or an ending (`5km`, `130테라와트`, `1817'de`) and with Korean 조; a name beside any mark (`iOS、Android`, `B-29`); a
word that differs in case folding, vowel marks or a soft hyphen (`STRASSE`, `مُحَمَّد`). Lost: token F1 counts a
Korean particle's letters (`서울은` against `서울` is 0.8), and `U.S.` is not `US`. A `number` item no longer reads
number words glued into one (`vierundzwanzig`), French seventies and nineties in words, formal Chinese numerals
(`壹拾万元`), a Korean numeral alone (`하나입니다`) or `not a single`. `LanguageProfile` loses the seven fields only the old
matcher read. [What counts as a match](docs/reference/evaluation-output.md#what-counts-as-a-match) has the rules.
