Every read of the DynamoDB document registry is strongly consistent, which takes twice the read units. The end of an
incremental run reads its records again right after it committed them and writes back those still open: a read that
came one write late could mark committed documents `pending`, so the next run indexed them again.
