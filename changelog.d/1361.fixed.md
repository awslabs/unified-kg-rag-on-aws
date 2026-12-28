One pre-parsed `Document` JSON whose text, file name, path or filter value is not valid Unicode (half of an
escaped emoji pair, say), or whose filter value is `NaN` on OpenSearch, no longer stops the whole run with an
error that names no file: that file is not loaded, a WARNING names it and the others are indexed.
`DataIngestionPipeline.insert_documents` raises `InvalidArgumentError`, naming the document's index and the field,
for text that is not valid Unicode, where a `UnicodeEncodeError` or a serialization error escaped.
