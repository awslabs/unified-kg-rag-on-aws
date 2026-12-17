`--show-config --output-format json` (with or without `--origin`) prints the document every CLI prints: `version`
first, then `config` (or `settings`), `status` `completed` and `exit_code` `0`; it printed `config` or `settings`
alone, so a script that branches on `status` for every JSON document failed on it.
