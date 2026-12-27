The `cross-encoder` extra locks `transformers` 5.25.0, which fixes CVE-2026-145808 (with `huggingface-hub` 2.8.0). The
`pillow` advisory CVE-2026-137940 (`ImageMath`, no fixed release) is accepted until 2027-01-26: `pillow` comes only with
the `eval` extra, through `ragas`, and nothing here uses `ImageMath`.
