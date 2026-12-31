A top-level configuration key YAML does not read as text (`on:`, `yes:`, a number) is refused as an unknown key; it
ended the command with an unexpected error, and `run-console` with a traceback. `--allow-unknown-keys` drops such a
key anywhere in the file, and one written with dots (`search.top_k: 5`), which it still refused.
