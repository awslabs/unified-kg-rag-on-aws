A run started under a new pipeline id after one killed before its registry commit no longer counts that commit twice
in the build record's `runs_since` (and with it the `max_runs_since_clustering` rebuild recommendation): the killed
run's record had counted it already, so the counter read one run over the never-killed value, and only on the indices
that record had reached. A run that takes over a killed run's write-ahead now counts its commit once, on every index;
a resumed run already did.
