The `pip-audit` job audits the CDK app's lock (`iac/uv.lock`) too, and a pull request changing `iac/pyproject.toml` or
`iac/uv.lock` is one an advisory fails: the deployment toolchain, which runs with deploy credentials, reached no
advisory gate.
