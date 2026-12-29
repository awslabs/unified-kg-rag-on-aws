Text files (`.txt`, `.md`, `.csv`, `.json`, `.html`) that are not UTF-8 are read in the code page of their
language. Detection answered the first page whose text looks clean, often Central European Windows-1250: "España"
in Windows-1252 was indexed as "Espańa", Finnish, Turkish and Lithuanian files likewise, and an English text took
an East Asian page from one non-breaking space or a few typographic apostrophes. The page is now the one in which
the words of the whole file are written in the alphabet of one language, names from others apart. Of 3,132 public
passages in 28 Latin-script languages, each in its Windows page, 99.5% are read as written (71% before), and as
many Korean, Chinese, Japanese, Cyrillic, Greek, Hebrew, Arabic and Thai ones as before. A file of a few words can
still be read in a neighbouring page: set `processing.document_parsing.encoding`
([Files read](./docs/guides/ingest.md#large-and-heterogeneous-corpora)).
