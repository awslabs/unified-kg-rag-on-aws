`global` reports far less often what one batch of community reports leaves out as missing from the corpus: 9 instead
of 28 of 49 answers denied in one part what another part gave. A map call reads one batch, and a key point such as
"the reports do not mention X", scored as relevant, reached the answer model as a finding. The map prompt now says
that a batch is not the corpus and has the model flag such a point (`missing`), and a flagged point is dropped
whatever its score. A `custom_prompts.global_map_system` of your own works as before; its points are dropped the same
way once it asks for the flag.
