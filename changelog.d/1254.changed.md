CDK: the stacks own every log group their resources write to, so `cdk destroy --all` leaves none (it left four): the
three Lambda functions CDK adds as custom-resource handlers (VPC default security group, S3 auto-delete, the
OpenSearch policy handler) log to a group beside each, and the compute stack creates the Container Insights
performance group before the cluster. Each has `log_retention_days`, the `use_cmk` key and the `removal_destroy`
policy; before, Lambda and Container Insights created them unencrypted and kept forever. Every Lambda function's role
is denied `logs:CreateLogGroup` on its group, so a log line delivered after a stack deletion removed the group is
dropped, not written to a group created again outside the stack. See Upgrading
([CDK README: Teardown](iac/README.md#teardown)).
