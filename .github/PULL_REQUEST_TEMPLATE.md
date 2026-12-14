## Summary

<!-- What does this change do? Link related issues (e.g. "Closes #123"). -->

## Why

<!-- The problem or motivation; the diff already shows the what. -->

## Testing

<!-- How was this verified? Note any real-AWS runs separately. -->

- [ ] `uv run pytest -m "not aws"` passes
- [ ] `uv run pre-commit run --all-files` passes
- [ ] A `changelog.d/` fragment for user-visible changes (breaking changes as `breaking`), or the `skip-changelog` label
- [ ] Docs and `config-template.yaml` updated if behaviour or configuration changed
- [ ] Tier-1 KO twin updated or lag note added (optional: when a Tier-1 page changed; CONTRIBUTING.md, Documentation)
- [ ] Tests, fixtures and examples use synthetic data only (no customer data)

## Breaking changes

<!-- Configuration, stored index data, or public interfaces affected; or "None". -->
