The `iterative` strategy ends its follow-up rounds at the time kept for the answer when a model connection loses
that deadline's cancellation (a busy event loop); it could run its remaining rounds over that time and end the
query in its timeout.
