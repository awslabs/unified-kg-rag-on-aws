CDK: a deployed stack set's next deploy creates the cluster's Container Insights performance log group
(`/aws/ecs/containerinsights/<prefix>-cluster/performance`) and fails on the one Container Insights created there
before (*Changed*): delete it first (`aws logs delete-log-group --log-group-name <that name>`; its performance
events go, the metrics stay). The `/aws/lambda/<stack prefix>Storage-*` and `/aws/lambda/<stack prefix>Network-*`
groups that Lambda created for the CDK-provided functions stay unused: delete them by hand
([CDK README: Teardown](iac/README.md#teardown)).
