The data-plane image's `python:3.12-slim` base moves to the current digest (still Debian 13.8 and Python 3.12.16),
which ships the Debian security releases the image pinned (`libzstd1`, OpenSSL, glibc, and shadow's `login.defs` and
`passwd`): those apt pins go, and a default image build runs no `apt-get`. Only an image built with the `unstructured`
extra installs a package from Debian (`libgomp1`).
