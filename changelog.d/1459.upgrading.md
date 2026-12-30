With `aws.bedrock.enable_global_profile: false` in a region of Europe or Asia Pacific, or one of no geography, grant
the role `bedrock:ListFoundationModels` on `*` (deploy the CDK stack again): without it the region's own models are
not found and the profile of the geography is used, as before, with one WARNING. With it, a model the region serves
itself (in London, Claude Sonnet 5.5 and Haiku 5.5) moves from the `eu.` profile to the region: check its on-demand
quota there first, or name the profile's id under `models` to stay on it.
