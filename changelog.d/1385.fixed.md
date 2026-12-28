`answer_match` and `graph_aware` find a name with a lone letter beside its hyphen (`B-29`, `K-POP`, `Type-A`) in
Chinese, Japanese and Thai text, which touches it, and before a Korean particle: the letter was read as part of
the other script's word, so `B-29` was not found in `美国的B-29轰炸机` nor `Type-A` in `Type-A입니다`. As between spaces, a
part of such a name (`29`) no longer matches it.
