On an Apple Silicon Mac with macOS 13 or earlier, and on Linux with glibc older than 2.28, the `cross-encoder`
extra of this release has no PyTorch to install (*Security*). There, an install with the extra fails, or it gets an
older release of the package and gives no error. To get this release, upgrade to macOS 14 or later, or to a Linux
distribution with glibc 2.28 or later. On an Apple Silicon Mac with macOS 12 or 13, you can also install the package
without the `cross-encoder` extra; queries in a new environment then keep the fused order
([Getting started locally](docs/getting-started/local.md)).
