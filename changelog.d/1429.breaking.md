One ingestion run writes one namespace. A pre-parsed `Document` JSON whose `index` metadata names another namespace
than the run's stops the run before any model call (exit 2, `error_class: configuration`), with the file, its
namespace and the run's in the message. Before, the run wrote each document under the namespace it named, but
resolved entities and clustered communities over all of them, so an entity name two namespaces shared carried the
text of both, and one of them lost entities, relationships and community reports to the other, without a warning.
A `Document` JSON that names no namespace is now written to the run's (`--namespace`), as a parsed file is; it went
to `default`, whatever the run was given ([Namespace](docs/concepts/scopes-and-namespaces.md#namespace)).
