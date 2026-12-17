CDK: `-c monthly_budget_usd=<USD>` adds a monthly AWS Budgets cost budget over the resources tagged
`env=<env_name>` that notifies the alarm topic at 85% and 100% actual and 100% forecast spend, with the topic and
topic-key policy statements Budgets needs to publish to the encrypted topic. Opt-in: unset, every template is
unchanged. The `env` cost-allocation tag must be active, and Bedrock model calls are not in it
([CDK README: Monthly budget](iac/README.md#monthly-budget)).
