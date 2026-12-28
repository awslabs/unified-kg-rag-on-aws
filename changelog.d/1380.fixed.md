`answer_match` and `graph_aware` find a name or a number that a punctuation mark sets off with no space after it,
as Chinese and Japanese write every mark: any mark but a bracket or a quotation mark was deleted, so `iOS、Android`
and `Tim Cook，2011年上任` were one word each and a correct list scored 0. A mark now separates two words in every
language (`Answer:42`, `|CEO|Tim Cook|`), except one written inside a word (`TCP/IP`, `AT&T`, `example.com`) or
inside a value or its unit (`12:45`, `5·18`, `5 N·m`); the marks typed for the middle dot (`•`, `∙`, the Korean
`ㆍ`) are read as it. A full-width comma between two numbers separates them (`42，2024年` states 42 and 2024) unless
it groups three digits (`1，200`), and the gold `$500` matches `US$500`.
