Three fields nothing read are gone from the models: `Community.period` and `CommunityReport.period`, which were always
empty, and `DocumentDelta.unchanged_suffixes`, with the `suffix` of the `StoredDocument` it was taken from. Stored
records and stage caches that hold one load as before. A custom doc-status registry that builds `StoredDocument` with
a suffix leaves that argument out, and one that assigns `delta.unchanged_suffixes` drops the line.
