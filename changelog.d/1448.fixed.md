A configuration file that is valid only together with a flag or a variable is loaded: one that names a local embedding
or rerank model, with `--backend local` or `UKR__BACKEND=local`, as the local guide describes. The file was validated
alone first, so every CLI refused it with exit code 2. An error names the layer that brings it, also when the file
needs another layer.
