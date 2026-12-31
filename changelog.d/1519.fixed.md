The `structured` strategy: `metadata.structured.schema_cut` is now true also when only relationship patterns were left
out of the schema the planner reads. The description of `search.structured.max_schema_tokens` names the counts that
cut first (50 entity types, 50 relationship types, 100 patterns, 30 properties), which no budget raises.
