On OpenSearch, a namespace that indexed a pre-parsed `Document` whose value for a filter key was an object maps
that filter as an object and takes no plain value for it (*Changed*). Give the key a string, a number, a boolean
or a list of them in the files (`team_name: blue` for `team: {name: blue}`), and run once with
`indexing.reset: true`: an incremental run whose documents give the key a plain value stops before any model call
and names the field. A namespace that indexed a key with a `.` needs no reset when the key is renamed as the
filter key step says.
