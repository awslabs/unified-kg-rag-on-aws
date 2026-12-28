`answer_match` finds an amount with a unit symbol in Chinese, Japanese and Thai text whatever word comes later in
that text: a Latin word anywhere after the amount hid it, so `5kg` scored 0 on `重量为5kg的产品，由AWS提供`, but 1 on
the same clause with a Chinese name in it.
