Clustering for the RAPTOR summary tree no longer decomposes a matrix of the embedding's dimensions squared for each
small tree and each cluster over `indexing.summary_tree.max_cluster_tokens`: about 0.25 s of CPU each at 1,024
dimensions and 6 s at 3,072, in every run that built the tree. The trees are the same.
