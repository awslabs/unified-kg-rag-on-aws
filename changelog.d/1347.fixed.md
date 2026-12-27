The console's dashboard counts the questions answered or declined without a step that failed (a store search, a
model call of the strategy) as partial answers, in a tile and in a column of each strategy's row, not as whole
answers: a fault of one step on every question (a k-NN circuit breaker failing each vector search) read as every
question answered and no error. The dashboard's store keeps the names of those steps (`failed_steps`, with no reason,
index or error text); a workspace's existing store gains the column when the console opens it, its older questions
counted as whole. `/api/dashboard` has `partial` in its totals and in each strategy row.
