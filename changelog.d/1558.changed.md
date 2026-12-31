The lockfile holds the current release of the packages the dependencies bring in, not only of the declared ones, so a
clone (`uv sync`) and the container image run on versions close to those a new pip install gets. The `cross-encoder`
extra locks PyTorch 2.16.0, whose Linux build carries CUDA 13.2 libraries (13.0 before). A pip install of the package
is unchanged: its version ranges are the same. As after every upgrade of the package, the first ingestion parses every
file again once; a document whose text is unchanged is not extracted or indexed again.
