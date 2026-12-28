`answer_match` finds a phrase that holds a unit symbol inside Chinese, Japanese or Thai text again (`600 °C 以上` in
`600 °C 以上では`), and an amount beside a symbol there (`14mm` in `サイズは14mm×12mmです`): reading units in their
case had turned the search inside such text off for them. The case still counts (`5 m` is not in `長さは5Mです`).
