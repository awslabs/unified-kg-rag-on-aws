`answer_match` reads a number glued to text written without spaces by one rule in its normalization and its number
reader. A `number` item reads digits glued to Thai, Lao or Khmer text (`มีพนักงาน42คน`) or after a Hebrew or Arabic
proclitic (`ב-1990`, `و5`), where it read no number while `answer_contains` matched. A minus glued to a word of Han,
Kana or Thai is the number's sign in both (`增长率为-3.2%`, `気温は-5°Cです`), where a correct negative gold scored 0
and the opposite sign 1; a dash glued to Hangul is a hyphen in both, as Korean writes a space before a sign
(`코로나-19` and `기온은-5°C이다` state 19 and 5, where the number reader read -19 and -5). A number with a Korean,
Chinese or Japanese magnitude keeps its sign (`-3억 원` is -3×10⁸, not 3×10⁸), and a sum of money glued to Japanese,
Chinese, Thai or Korean text (`費用は$5mです`) matches its gold again, while `$5m` still does not match
`費用は$5m/sです`. A dash between two numbers that write the same unit stays a range (`2020年-2021年`,
`3억-5억 원`). A Chinese or Japanese name that writes a sign's dash before its number states that number signed: the
gold `19` no longer matches `新冠-19`, nor `新冠19` `新冠-19`
([answer_match](docs/reference/evaluation-output.md#answer_match)).
