Replace the names 0.4.0 deprecated (*Breaking changes*) while you still run 0.4.0: it takes the new names too, and
names each old one it meets, a configuration key or `UKR__` variable in a WARNING of the load, a flag on stderr, a
Python name in a `DeprecationWarning` (`python -W error::DeprecationWarning` stops at each). First the configuration
and its variables: a flat `retry` key governed several callers, so set each key its WARNING lists to its value; if
`evaluation.prices` and `models.prices` are both set, move the entries `models.prices` lacks into it. Then the
command lines (`--namespace` for `--suffix`, `namespace=` in `--arm`), the datasets (`metadata.namespace` for
`suffix`, `metadata.effort` for `enable_thinking`) and the Python code. With `RAGInput.enable_thinking=True` the
answer reasoned at its tier's effort: set `effort` to that level (`aws.bedrock.default_effort`, or `fast_effort` when
the answer model is the fast tier's; `low` on a Claude model before 4.6). After the upgrade, load the configuration
once: this release names every old key and variable still set (`python -c "from unified_kg_rag import get_config;
get_config('config.yaml')"`).
