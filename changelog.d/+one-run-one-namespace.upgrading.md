If you ingest pre-parsed `Document` JSON files (a run without `document_parsing`), look at their `index` metadata
(*Breaking changes*). When a run stops because they name another namespace, put the files of each namespace into a
directory of their own and run each with its `--namespace`; the namespaces that one run wrote together can hold each
other's entities and community reports, so run each once with `--reset`. When the files name no namespace and you
ran them with a `--namespace`, their documents are in `default` and queries found them there: the next run indexes
them in the namespace you give (their text is extracted again), and queries must name it too. The old copies stay in
`default`: `run-describe --namespace default --documents processed` lists its documents, and a reset of `default`
from its own corpus (`--reset --confirm-reset`, whose question names the namespace of the runs that wrote them)
removes them. To keep the documents in `default` instead, leave `--namespace` out and run once with
`--reset --confirm-reset`: without the reset, the files you remove later stay indexed.
