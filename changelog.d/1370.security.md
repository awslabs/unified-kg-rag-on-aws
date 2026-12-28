The `cross-encoder` extra requires sentence-transformers 5.6.0, transformers 5.25.0 and PyTorch 2.13.0 or later. Each
floor is the first release that fixes all of that package's advisories with a patched release
([SECURITY.md](SECURITY.md#dependency-advisories)). The extra required only sentence-transformers 5.1.0 or later, so
a pip install of the extra kept the older releases that were already installed. Except on an Intel Mac, a pip install
of this release with the extra upgrades the ones below these floors. It also upgrades an older huggingface-hub,
because transformers 5.25.0 and later need huggingface-hub 2.4.0 or later. The lockfile already holds releases that
meet these floors. On an Intel Mac, where PyPI's newest PyTorch is 2.2.2, the extra now installs nothing, so queries
in a new environment keep the fused order. An install with the extra in a uv project or in a clone failed there and
now succeeds. The extra now needs macOS 14 or later on an Apple Silicon Mac, and glibc 2.28 or later on Linux
(*Upgrading*).
