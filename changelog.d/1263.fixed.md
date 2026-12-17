`run-describe --export-format graphml` (and `export_graph(format="graphml")`) writes each character XML 1.0 forbids
(the C0 controls but tab, line feed and carriage return, such as a PDF page break's form feed) as U+FFFD: one in an
entity's name or description made the whole file fail to parse in Gephi or networkx, though the export succeeded.
