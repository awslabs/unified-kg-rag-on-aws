`run-prompt-tuning` no longer writes another `processing.translation.source_language` over the one your configuration
sets: a Ukrainian or Bulgarian corpus under `uk` or `bg` was tuned with `ru`, the profiled language of its script. A
set language is left out of the tuned file, and a WARNING says when the sample reads as another, by the check
ingestion makes ([Prompt tuning](./docs/guides/domain-adaptation.md#prompt-tuning-run-prompt-tuning)).
