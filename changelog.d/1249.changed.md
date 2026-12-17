The core install no longer depends on `langchain-classic` (and through it SQLAlchemy, which nothing imports; about
20 MB): the output fixer that was its one use is the package's own, with its repair prompt in
`unified_kg_rag/domain/prompts/` (`OutputRepairPrompt`, worded anew, its inputs fenced as every prompt's) and one
repair of an answer the parser cannot read, as before. The `eval` extra still brings both in through ragas.
