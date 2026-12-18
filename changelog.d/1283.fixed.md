On Neptune, a `structured` plan whose walk takes another hop after a hop range (an edge with `hops: [min, max]`,
`min` below `max`) no longer matches walks that revisit a vertex. "After" is in the order of the walk, which runs
from the plan's first node, or backwards from its last node when the last node has a `mention` and the first node
has none. On engine versions 1.4.8.0 and 1.5.0.1, a trailing `simplePath()` in such a walk does not filter. The
`simplePath()` at the end of each branch of a later range does not filter either. So such a plan could return
extra rows, counts and group counts that were too high, and `exists` true where it should be false. The embedded
graph and Gremlin Server gave the correct answer.
