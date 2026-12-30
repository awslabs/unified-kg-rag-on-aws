The console's Settings page sent a signed-in user a secret of its configuration file (`providers.llm.api_key`,
`aws.opensearch.password`) in three cases, since 0.3.0: the whole text of a file that is not valid YAML; the review
of a YAML text that no longer holds the secret, whose diff shows the removed line; and, in the error, a value without
quotes that starts with `*`, `&` or `!`, which the server's log and the error of every command quoted too. None is
sent now: such an error names the line and column only, the page shows it where it showed the text, and a file that
holds a secret is not reviewed. If someone who may use the console must not know a secret the file held, replace it
and set its environment variable instead
([What it reads and writes](./docs/guides/console.md#what-it-reads-and-writes)).
