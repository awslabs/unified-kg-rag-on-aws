With `aws.bedrock.enable_global_profile: false`, a model is invoked by the inference profile of the region's
country: `jp.` in Tokyo and Osaka, `au.` in Sydney and Melbourne, `in.` in India; and `us-gov.` in GovCloud.
Every `ap-*` region asked for `apac.` alone, under which Bedrock lists no current Claude model, so building the
model failed with the advice to turn the global profile on. When no profile resolves, the error says whether the
role may not list them, the region has none for the model, or which ones it has: one of another geography (`us.`
in Canada) is named, not used, since it takes the requests abroad.
