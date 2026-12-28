`answer_match` reads the signs of an Arabic number: the percent sign, the decimal and the thousands separator and
the comma were dropped or read as a break, so `51.6٪` did not match `51.6%`, `٣٫٥` was 35, and `1،770` stated 1
and 770. They now read as the ASCII signs, in every metric of the evaluator.
