The response cache keys Ollama answers by model, temperature and token limits; before, a re-run with the same
pipeline id and another model or temperature was served the old answers, and the new model was not asked. An index
built that way keeps those answers until it is rebuilt (the *Upgrading* step for runs on Ollama).
