Every document filter's text value is stored in NFC, a document's own (`InputDocument.filters`, a pre-parsed
document's `filters`) as the stamped path filters already were, and a query's `attr_<key>` value matches its NFC form
too: a category or project name given decomposed (NFD Hangul from a macOS name or a metadata file) never matched the
value as typed, with no warning. A document whose own filters hold a decomposed value reads as changed on the next
incremental run, which re-stamps its items from the stored extractions (no model call).
