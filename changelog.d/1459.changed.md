With `aws.bedrock.enable_global_profile: false`, a model the region serves itself is invoked there by its own id:
after the inference profile of the region's country (`us.`, `jp.`, ...) and before the one of a geography of several
countries (`eu.`, `apac.`). Claude Opus 5.5, Opus 5 and Sonnet 5 were refused in Seoul, and Sonnet 5 in Singapore,
although Bedrock serves them in the region
([Seoul and Singapore](./docs/getting-started/aws.md#seoul-and-singapore)). An error names such models of the
provider. The default (`true`) is unchanged.
