Contributors: a changelog entry is a fragment in `changelog.d/` (`<pull request number>.<type>.md`, the entry's text
only), which towncrier builds into `CHANGELOG.md` at a release; `## [Unreleased]` holds only towncrier's start marker,
and a `changelog` CI job (`towncrier check`) asks each pull request for a fragment unless it carries the
`skip-changelog` label ([CONTRIBUTING.md: Changelog entries](CONTRIBUTING.md#changelog-entries)). In a replay of 98
pull requests, 42 conflicted on `CHANGELOG.md` and one would have with fragments.
