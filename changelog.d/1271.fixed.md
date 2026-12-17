A question that alone fills the answer's context budget (a document pasted as a question) is refused before any model
call, an `invalid_argument` naming its tokens and the budget (`run-rag` exits 2): `mix` and `local` sent the whole
question to their keyword or entity extraction, billed on Bedrock, before the context step found no room and the query
abstained with `no_context`. The MCP server and the console bound a question's characters before it gets there.
