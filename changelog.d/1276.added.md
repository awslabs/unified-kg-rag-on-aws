The package root exports `LLMContentFilteredError`, `ModelCapacityError`, `ModelConfigurationError` and
`RetrievalFailedError`, the classes the exit-code table names for `content_refused`, `resource_exhausted`, a refused
model or credentials, and a query whose every store search failed: a Python caller can catch them without importing
`unified_kg_rag.shared.exceptions` (`RetrievalFailedError` derives from `GraphRAGException` only, so no other
exported class caught it apart).
