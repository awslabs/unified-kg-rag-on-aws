Delete the configuration keys your release ignores (*Breaking changes* has the table) before you upgrade: 0.3.0 and
0.4.0 name each one, in the file or as a `UKR__` variable, in a WARNING of the load (`is removed and ignored`). This
release refuses them: every CLI and the MCP server stop with exit 2, and the console opens with the error.
