A `.csv` file is split at the separator its rows use: the comma, `;`, a tab or `|`, or the one that a first line
such as `sep=;` names. It was always split at commas, so the export of a spreadsheet whose decimal sign is the
comma lost its column names and was cut inside its numbers ("58.986,81" became "58.986" and "81"). A table that
reads as a comma-separated one stays one: the text of 1,254 public comma-separated files is unchanged.
