On an OpenSearch index of several shards (`number_of_shards` above the default of 1), a search while one of them was
lost answered from the others: a question got an answer from a part of the index, and nothing said so. The search
now fails with OpenSearch's 503, as it does on one shard, and is retried like one.
