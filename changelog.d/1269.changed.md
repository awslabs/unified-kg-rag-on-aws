The local token estimate counts a symbol of no script above Latin-1 (an emoji, a skin-tone modifier, a math operator,
an arrow, a shape) at 39 twelfths of a token, measured on Claude Haiku 5.5, Titan Text Embeddings v2 and Cohere Embed
v4 ([Token estimate](docs/concepts/defaults-and-evidence.md#token-estimate)): at the Latin rate emoji and math text
were estimated at a tenth to a quarter of their tokens, so chunks and context budgets of such text overfilled the
model's input. Such text now gets fewer characters per chunk and per budget; stored cache keys do not change.
