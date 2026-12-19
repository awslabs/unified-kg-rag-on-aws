`answer_match` reads the numbers of a long answer in time linear in its length: a `number` item searched the whole
text before every number it read (0.7 s for a 48,000-character answer, half a minute for 80,000 characters of
numbers; now 0.07 s and 0.3 s), with the same scores.
