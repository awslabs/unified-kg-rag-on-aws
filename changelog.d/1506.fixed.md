The Dashboard's row of an evaluation counts every model call the job made. It left out the calls, tokens and cost of
the pairwise judge and the cost of the LLM judges, and an evaluation of one strategy without a comparison had no cost.
A judge without a price is now named with the other models that have none. The cost is read at the current
`models.prices`, so an evaluation shows none while a model it called has no price.
