The `licenses` workflow runs on every pull request: a first step decides whether the pull request changes a licence
input (`pyproject.toml`, `uv.lock`, the check's script or workflow), and the job passes without syncing when it does
not. Its path filter kept it from being a required check, so a dependency bump merged with it failing.
