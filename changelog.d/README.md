# Changelog fragments

One file per entry of the next release. [towncrier](https://towncrier.readthedocs.io/) builds them into
[CHANGELOG.md](../CHANGELOG.md) at a release (`towncrier build --version X.Y.Z`) and deletes them; until then
`## [Unreleased]` there holds only towncrier's start marker.

- Name: `<pull request number>.<type>.md` (`+<short-name>.<type>.md` until the number is known), the type one of
  `breaking`, `upgrading`, `added`, `changed`, `deprecated`, `removed`, `fixed`, `security`.
- Content: the entry's text only, wrapped at 118 characters (117 for `upgrading`), no bullet and no indent (the
  template, `template.md.j2`, adds them). Links are relative to the repository root.
- Preview: `uv run towncrier build --draft --version Unreleased`.

[CONTRIBUTING.md: Changelog entries](../CONTRIBUTING.md#changelog-entries) has the rules.
