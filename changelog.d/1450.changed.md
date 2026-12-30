`metadata.blocked` is also `true` when the guardrail blocked the answer, not only the question
([guardrail](./docs/guides/guardrail.md)): such a query was recorded as answered in `metadata.outcome`, the audit
record, the query span's `kg_rag.blocked` and the console's figures. Audit and dashboard counts move from `answered`
to `blocked` from the upgrade on; stored records keep what they say.
