# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0
"""ComputeStack task-environment assertions (offline synth, no lookups)."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

import aws_cdk as cdk
import pytest
from aws_cdk.assertions import Template

from iac.config import DeploymentConfig
from iac.stacks.compute_stack import COLLECTOR_VOLUMES, WRITABLE_VOLUMES, ComputeStack
from iac.stacks.guardrail_stack import GuardrailAttachment
from iac.stacks.networking_stack import NetworkingStack
from iac.stacks.orchestration_stack import OrchestrationStack
from iac.stacks.storage_stack import StorageStack

_ENV = cdk.Environment(account="111111111111", region="us-west-2")


def _data_plane(compute: ComputeStack, orchestration: OrchestrationStack) -> Template:
    """The compute template plus the ingestion task definition (and its
    execution role), which the orchestration stack owns."""
    template = Template.from_stack(compute).to_json()
    ingestion = {
        logical_id: resource
        for logical_id, resource in Template.from_stack(orchestration)
        .to_json()["Resources"]
        .items()
        if logical_id.startswith("IngestionTask")
    }
    assert not set(ingestion) & set(template["Resources"])
    template["Resources"].update(ingestion)
    return Template.from_json(template)


def _compute_template(
    context: dict[str, Any] | None = None, guardrail_identifier: str | None = None
) -> Template:
    app = cdk.App(context=context or {})
    config = DeploymentConfig.from_context(app)
    networking = NetworkingStack(app, "Net", config=config, env=_ENV)
    storage = StorageStack(app, "Store", config=config, networking=networking, env=_ENV)
    compute = ComputeStack(
        app,
        "Compute",
        config=config,
        networking=networking,
        storage=storage,
        guardrail=(
            GuardrailAttachment(guardrail_identifier, config.guardrail_version)
            if guardrail_identifier
            else None
        ),
        env=_ENV,
    )
    orchestration = OrchestrationStack(
        app,
        "Orch",
        config=config,
        networking=networking,
        compute=compute,
        cache_bucket_name="example-bucket",
        env=_ENV,
    )
    return _data_plane(compute, orchestration)


def _task_environment(
    context: dict[str, Any] | None = None, guardrail_identifier: str | None = None
) -> dict[str, Any]:
    task_defs = _compute_template(context, guardrail_identifier).find_resources(
        "AWS::ECS::TaskDefinition"
    )
    (task_def,) = [v for k, v in task_defs.items() if k.startswith("IngestionTask")]
    (container,) = task_def["Properties"]["ContainerDefinitions"]
    return {e["Name"]: e["Value"] for e in container["Environment"]}


def _role_statements(template: Template, role_id: str) -> list[dict[str, Any]]:
    """The statements of the inline policies attached to ``role_id``'s role."""
    return [
        s
        for policy in template.find_resources("AWS::IAM::Policy").values()
        if any(
            r.get("Ref", "").startswith(role_id) for r in policy["Properties"]["Roles"]
        )
        for s in policy["Properties"]["PolicyDocument"]["Statement"]
    ]


def _actions(statements: list[dict[str, Any]]) -> set[str]:
    return {
        a
        for s in statements
        for a in ([s["Action"]] if isinstance(s["Action"], str) else s["Action"])
    }


def test_doc_status_env_targets_iac_table_and_disables_auto_create() -> None:
    env = _task_environment()
    # Both names must match unified_kg_rag.application.config env overrides.
    assert env["UKR__AWS__DYNAMODB__TABLE_NAME"] == "graphrag-doc-status-v2"
    assert env["UKR__AWS__DYNAMODB__CREATE_TABLE_IF_MISSING"] == "false"


def test_doc_status_env_follows_env_scoped_table_name() -> None:
    env = _task_environment({"env_name": "prod"})
    assert env["UKR__AWS__DYNAMODB__TABLE_NAME"] == "prod-graphrag-doc-status-v2"


def test_corpus_bucket_is_granted_read_only() -> None:
    app = cdk.App(context={"corpus_bucket_name": "my-corpus"})
    config = DeploymentConfig.from_context(app)
    networking = NetworkingStack(app, "Net", config=config, env=_ENV)
    storage = StorageStack(app, "Store", config=config, networking=networking, env=_ENV)
    compute = ComputeStack(
        app, "Compute", config=config, networking=networking, storage=storage, env=_ENV
    )
    policies = Template.from_stack(compute).find_resources("AWS::IAM::Policy")
    statements = [
        s
        for p in policies.values()
        for s in p["Properties"]["PolicyDocument"]["Statement"]
        if "my-corpus" in str(s["Resource"])
    ]
    # One read grant per task role: ingestion reads the corpus, run-eval may
    # read a dataset kept there.
    assert len(statements) == 2
    for statement in statements:
        assert "s3:GetObject*" in statement["Action"]
        assert not [
            a for a in statement["Action"] if a.startswith(("s3:Put", "s3:Del"))
        ]


@pytest.mark.parametrize(
    ("context", "replicas"),
    [({}, "0"), ({"env_name": "prod"}, "1"), ({"opensearch_count": 4}, "1")],
    ids=["dev-single-node", "prod-multi-node", "four-nodes"],
)
def test_opensearch_replicas_follow_node_count(
    context: dict[str, Any], replicas: str
) -> None:
    # Name must match the unified_kg_rag.application.config env override.
    assert (
        _task_environment(context)[
            "UKR__INDEXING__OPENSEARCH__INDEX_SETTINGS__NUMBER_OF_REPLICAS"
        ]
        == replicas
    )


@pytest.mark.parametrize(
    ("context", "analyzer"),
    [({}, "cjk_script_split"), ({"opensearch_korean_analyzer": "nori"}, "nori")],
    ids=["default-built-in", "nori-plugin-associated"],
)
def test_korean_analyzer_is_one_the_domain_has(
    context: dict[str, Any], analyzer: str
) -> None:
    # The domain has no nori unless its optional package is associated, so the
    # default maps Korean to cjk_script_split, which the indexer defines from
    # built-in components (opensearch_analysis). Name must match the
    # unified_kg_rag.application.config env override.
    assert (
        _task_environment(context)["UKR__INDEXING__OPENSEARCH__LANGUAGE_ANALYZERS__KO"]
        == analyzer
    )


def _query_environment(context: dict[str, Any] | None = None) -> dict[str, Any]:
    task_defs = _compute_template(context).find_resources("AWS::ECS::TaskDefinition")
    (task_def,) = [v for k, v in task_defs.items() if k.startswith("QueryTask")]
    (container,) = task_def["Properties"]["ContainerDefinitions"]
    return {e["Name"]: e["Value"] for e in container["Environment"]}


def test_a_methodology_profile_reaches_both_tasks() -> None:
    # Old behaviour: no context key set indexing.methodologies, so a profile
    # set by a one-off task was undone by the next state-machine run, and a
    # query of a namespace without a build record read the image default.
    # Name must match the unified_kg_rag.application.config env override.
    context = {"methodologies": "lightrag,raptor"}
    for env in (_task_environment(context), _query_environment(context)):
        assert json.loads(env["UKR__INDEXING__METHODOLOGIES"]) == [
            "lightrag",
            "raptor",
        ]


def test_the_query_task_alone_caps_the_malloc_arenas() -> None:
    # No deployment set it, and the query path's worker threads
    # grew RSS by +350 MB in 72 min under load without a leak.
    assert _query_environment()["MALLOC_ARENA_MAX"] == "2"
    # The ingestion task's threaded allocation was not measured with it.
    assert "MALLOC_ARENA_MAX" not in _task_environment()


def test_without_a_methodology_profile_the_image_config_decides() -> None:
    for env in (_task_environment(), _query_environment()):
        assert "UKR__INDEXING__METHODOLOGIES" not in env


def test_an_unpinned_guardrail_warns_that_the_tasks_apply_draft() -> None:
    from aws_cdk.assertions import Annotations, Match

    def compute(context: dict[str, Any]) -> ComputeStack:
        app = cdk.App(context=context)
        config = DeploymentConfig.from_context(app)
        net = NetworkingStack(app, "Net", config=config, env=_ENV)
        store = StorageStack(app, "Store", config=config, networking=net, env=_ENV)
        return ComputeStack(
            app,
            "Compute",
            config=config,
            networking=net,
            storage=store,
            guardrail=GuardrailAttachment(
                config.guardrail_identifier, config.guardrail_version
            ),
            env=_ENV,
        )

    draft = Match.string_like_regexp("without guardrail_version")
    unpinned = compute({"guardrail_identifier": "gr-1"})
    Annotations.from_stack(unpinned).has_warning("*", draft)
    pinned = compute({"guardrail_identifier": "gr-1", "guardrail_version": "3"})
    Annotations.from_stack(pinned).has_no_warning("*", draft)


def test_guardrail_version_is_injected_only_when_set() -> None:
    assert "UKR__AWS__BEDROCK__GUARDRAIL__VERSION" not in _task_environment()
    env = _task_environment({"guardrail_version": "2"}, "gr-1")
    assert env["UKR__AWS__BEDROCK__GUARDRAIL__VERSION"] == "2"


def test_contextual_grounding_is_turned_on_with_the_guardrail() -> None:
    def env(context: dict[str, Any], identifier: str | None) -> dict[str, Any]:
        task_defs = _compute_template(context, identifier).find_resources(
            "AWS::ECS::TaskDefinition"
        )
        (task_def,) = [v for k, v in task_defs.items() if k.startswith("IngestionTask")]
        (container,) = task_def["Properties"]["ContainerDefinitions"]
        return {e["Name"]: e["Value"] for e in container["Environment"]}

    key = "UKR__AWS__BEDROCK__GUARDRAIL__CONTEXTUAL_GROUNDING__ENABLED"
    grounding = {"guardrail_contextual_grounding": "true"}
    assert key not in env({}, "gr-1")
    # No guardrail attached: nothing to check the answers with.
    assert key not in env(grounding, None)
    assert env(grounding, "gr-1")[key] == "true"


def test_task_role_has_no_unused_delete_or_admin_actions() -> None:
    actions = _actions(_role_statements(_compute_template(), "TaskRole"))
    assert "s3:PutObject" in actions
    assert "neptune-db:WriteDataViaQuery" in actions
    # The app never deletes cache objects or manages Neptune queries.
    assert not [a for a in actions if a.startswith("s3:Delete")]
    assert not actions & {
        "neptune-db:GetEngineStatus",
        "neptune-db:GetQueryStatus",
        "neptune-db:CancelQuery",
    }


def test_ecr_lifecycle_never_expires_the_deployed_tag() -> None:
    (repo,) = (
        _compute_template({"image_tag": "v1.2.3"})
        .find_resources("AWS::ECR::Repository")
        .values()
    )
    rules = json.loads(repo["Properties"]["LifecyclePolicy"]["LifecyclePolicyText"])
    first, *_ = sorted(rules["rules"], key=lambda r: r["rulePriority"])
    assert first["selection"]["tagPatternList"] == ["v1.2.3"]


def _invoke_resources(context: dict[str, Any]) -> list[str]:
    """The InvokeModel statement's resources, tokens rendered as JSON."""
    template = _compute_template(context)
    (statement,) = [
        s
        for s in _role_statements(template, "TaskRole")
        if "bedrock:InvokeModel" in s["Action"]
    ]
    return [r if isinstance(r, str) else json.dumps(r) for r in statement["Resource"]]


_MODEL = "arn:aws:bedrock:*::foundation-model/vendor.model-a"
_PROFILE = "arn:aws:bedrock:us-west-2:111111111111:inference-profile/us.vendor.model-a"


def test_the_default_grant_covers_every_default_model_and_the_judge() -> None:
    # Unscoped by default: the answer and fast tiers, embeddings, rerank and
    # run-eval's Opus judge (called through a global inference profile) all
    # authorize without listing them.
    resources = _invoke_resources({})
    assert sum(r.endswith(':bedrock:*::foundation-model/*"]]}') for r in resources)
    # Both inference-profile resource types are account-scoped: system-defined
    # profiles (global ones too) and application profiles. No ARN without an
    # account names either (one once did, and matched nothing).
    assert sum(
        r.endswith(':bedrock:*:111111111111:inference-profile/*"]]}') for r in resources
    )
    assert sum(
        r.endswith(':bedrock:*:111111111111:application-inference-profile/*"]]}')
        for r in resources
    )
    assert not [r for r in resources if "::inference-profile/" in r]
    assert sum("inference-profile/*" in r for r in resources) == 2


def test_foundation_model_arns_keep_the_inference_profile_grants() -> None:
    # Profile-only models resolve to a profile id at runtime; a profile call
    # still needs the listed foundation-model ARN, so no other model is granted.
    resources = _invoke_resources({"bedrock_model_arns": _MODEL})
    assert resources[0] == _MODEL
    assert not [r for r in resources if "foundation-model/*" in r]
    assert sum("inference-profile/*" in r for r in resources) == 2


def test_listed_inference_profile_arns_are_used_exactly() -> None:
    resources = _invoke_resources({"bedrock_model_arns": f"{_MODEL},{_PROFILE}"})
    assert resources == [_MODEL, _PROFILE]


def test_count_tokens_is_granted_on_the_model_resources() -> None:
    # The app counts tokens with CountTokens for models that accept it; the
    # action authorizes against foundation-model ARNs, so it sits in the
    # InvokeModel statement. Without it every count silently degrades to an
    # estimate (AccessDenied is caught by the counter).
    (statement,) = [
        s
        for s in _role_statements(_compute_template(), "TaskRole")
        if "bedrock:InvokeModel" in s["Action"]
    ]
    assert "bedrock:CountTokens" in statement["Action"]


def _apply_guardrail_resources(template: Template) -> list[Any]:
    return [
        resource
        for s in _role_statements(template, "TaskRole")
        if "bedrock:ApplyGuardrail" in s["Action"]
        for resource in (
            s["Resource"] if isinstance(s["Resource"], list) else [s["Resource"]]
        )
    ]


def test_apply_guardrail_is_granted_on_the_one_guardrail_only() -> None:
    # No guardrail given, no grant (previously guardrail/* in every region).
    assert _apply_guardrail_resources(_compute_template()) == []
    resources = _apply_guardrail_resources(
        _compute_template({"bedrock_region": "us-east-1"}, guardrail_identifier="gr-1")
    )
    assert len(resources) == 1
    rendered = json.dumps(resources[0])
    assert ":bedrock:us-east-1:111111111111:guardrail/gr-1" in rendered
    assert "*" not in rendered


def test_apply_guardrail_accepts_a_guardrail_arn() -> None:
    arn = "arn:aws:bedrock:us-west-2:111111111111:guardrail/gr-2"
    template = _compute_template(guardrail_identifier=arn)
    assert _apply_guardrail_resources(template) == [arn]


def test_cluster_keeps_container_insights_on() -> None:
    # The only per-task CPU/memory source (README "Cost drivers"); cdk-nag
    # AwsSolutions-ECS4 requires it.
    (cluster,) = _compute_template().find_resources("AWS::ECS::Cluster").values()
    assert cluster["Properties"]["ClusterSettings"] == [
        {"Name": "containerInsights", "Value": "enabled"}
    ]


def test_app_container_gets_the_longest_stop_timeout() -> None:
    # run-ingestion checkpoints and unwinds on SIGTERM; the default 30 s
    # (StopTask, a Step Functions timeout) can cut that short.
    task_defs = _compute_template().find_resources("AWS::ECS::TaskDefinition")
    task_def = next(v for k, v in task_defs.items() if k.startswith("IngestionTask"))
    (container,) = task_def["Properties"]["ContainerDefinitions"]
    assert container["StopTimeout"] == 120


@pytest.mark.parametrize("task", ["IngestionTask", "QueryTask"])
def test_app_container_runs_under_an_init_process(task: str) -> None:
    # The image has no init, so the CLI ran as PID 1: the kernel drops a
    # signal PID 1 has no handler for (one during its imports) and nothing
    # reaped its orphaned children.
    task_defs = _compute_template().find_resources("AWS::ECS::TaskDefinition")
    task_def = next(v for k, v in task_defs.items() if k.startswith(task))
    (container,) = task_def["Properties"]["ContainerDefinitions"]
    assert container["LinuxParameters"]["InitProcessEnabled"] is True


def test_query_role_cannot_write_or_delete_any_store() -> None:
    statements = _role_statements(
        _compute_template(guardrail_identifier="gr-1"), "QueryTaskRole"
    )
    actions = _actions([s for s in statements if s["Effect"] == "Allow"])
    assert {"neptune-db:connect", "neptune-db:ReadDataViaQuery"} <= actions
    assert {
        "bedrock:InvokeModel",
        "bedrock:Rerank",
        "bedrock:ListInferenceProfiles",
        "bedrock:ListFoundationModels",
        "bedrock:ApplyGuardrail",
    } <= actions
    assert not [a for a in actions if a.startswith("dynamodb:")]
    assert not actions & {
        "neptune-db:WriteDataViaQuery",
        "neptune-db:DeleteDataViaQuery",
        "es:ESHttp*",
        "es:ESHttpPut",
        "es:ESHttpDelete",
        "es:ESHttpPatch",
    }


# Stand-ins for the cross-stack ARNs a policy names, so a statement resolves
# to the strings IAM would match.
_DOMAIN = "arn:aws:es:us-west-2:111111111111:domain/graphrag"
_BUCKET = "arn:aws:s3:::cache-bucket"


def _resolve(value: Any) -> str:
    if isinstance(value, str):
        return value
    if "Fn::Join" in value:
        separator, parts = value["Fn::Join"]
        return str(separator).join(_resolve(part) for part in parts)
    if "Ref" in value:
        return {"AWS::Partition": "aws"}.get(value["Ref"], value["Ref"])
    name = json.dumps(value)
    if "OpenSearch" in name:
        return _DOMAIN
    if "CacheBucket" in name:
        return _BUCKET
    return name


def _glob(pattern: str, value: str) -> bool:
    """IAM wildcard matching: ``*`` is any run of characters, ``/`` included,
    and ``?`` any one character."""
    regex = "".join(
        ".*" if c == "*" else "." if c == "?" else re.escape(c) for c in pattern
    )
    return re.fullmatch(regex, value) is not None


def _listed(value: Any) -> list[Any]:
    return value if isinstance(value, list) else [value]


def _matches(
    statement: dict[str, Any], action: str, resource: str, context: dict[str, str]
) -> bool:
    if not any(_glob(a, action) for a in _listed(statement["Action"])):
        return False
    if not any(_glob(_resolve(r), resource) for r in _listed(statement["Resource"])):
        return False
    for operator, keys in statement.get("Condition", {}).items():
        assert operator == "StringLike", operator
        for key, patterns in keys.items():
            if key not in context or not any(
                _glob(p, context[key]) for p in _listed(patterns)
            ):
                return False
    return True


def _allowed(
    statements: list[dict[str, Any]],
    action: str,
    resource: str,
    context: dict[str, str] | None = None,
) -> bool:
    """IAM's evaluation of one request against a role's own statements: an
    explicit deny wins, else any allow, else the implicit deny."""
    hits = [s for s in statements if _matches(s, action, resource, context or {})]
    if any(s["Effect"] == "Deny" for s in hits):
        return False
    return any(s["Effect"] == "Allow" for s in hits)


@pytest.fixture(scope="module")
def query_statements() -> list[dict[str, Any]]:
    return _role_statements(
        _compute_template(guardrail_identifier="gr-1"), "QueryTaskRole"
    )


# Every request the query strategies send (recorded against OpenSearch 2.13:
# HEAD on an index, GET mappings and aliases, POST <index>/_search, also over
# several indices).
_QUERY_REQUESTS = [
    ("HEAD", "/graphrag-entities-default"),
    ("GET", "/graphrag-entities-default/_mapping"),
    ("GET", "/_alias/graphrag-entities-default"),
    ("POST", "/graphrag-entities-default/_search"),
    ("POST", "/graphrag-text-units-default,graphrag-entities-default/_search"),
]
# Writes, including those OpenSearch serves on a path ending in `_search`
# (a document id `_search`, also percent-encoded) and admin requests.
_WRITE_REQUESTS = [
    ("POST", "/idx/_doc/_search"),
    ("POST", "/idx/_doc/%5Fsearch"),
    ("PUT", "/idx/_doc/_search"),
    ("POST", "/idx/_create/_search"),
    ("POST", "/idx/_update/_search"),
    ("POST", "/idx/_doc"),
    ("PUT", "/idx/_doc/1"),
    ("DELETE", "/idx/_doc/1"),
    ("POST", "/_bulk"),
    ("POST", "/idx/_bulk"),
    ("POST", "/idx/_delete_by_query"),
    ("POST", "/idx/_update_by_query"),
    ("POST", "/_reindex"),
    ("POST", "/_aliases"),
    ("PUT", "/idx"),
    ("PUT", "/idx/_mapping"),
    ("DELETE", "/idx"),
]


@pytest.mark.parametrize(("method", "path"), _QUERY_REQUESTS)
def test_query_role_may_send_the_query_requests(
    query_statements: list[dict[str, Any]], method: str, path: str
) -> None:
    action = f"es:ESHttp{method.title()}"
    assert _allowed(query_statements, action, f"{_DOMAIN}{path}")


@pytest.mark.parametrize(("method", "path"), _WRITE_REQUESTS)
def test_query_role_may_not_write_to_opensearch(
    query_statements: list[dict[str, Any]], method: str, path: str
) -> None:
    action = f"es:ESHttp{method.title()}"
    assert not _allowed(query_statements, action, f"{_DOMAIN}{path}")


# What ingestion sends (opensearch_indexer through OpenSearchClient): index
# creation and checks, mappings and settings, alias swaps, bulk writes,
# refreshes, deletes of its old indices and searches.
_INGESTION_REQUESTS = [
    ("HEAD", "/graphrag-entities-default-20260101"),
    ("PUT", "/graphrag-entities-default-20260101"),
    ("GET", "/graphrag-entities-default-20260101/_mapping"),
    ("PUT", "/graphrag-entities-default-20260101/_mapping"),
    ("GET", "/graphrag-entities-default-20260101/_settings"),
    ("POST", "/_aliases"),
    ("GET", "/_alias/graphrag-entities-default"),
    ("DELETE", "/graphrag-entities-default-20250101/_alias/graphrag-entities"),
    ("DELETE", "/graphrag-entities-default-20250101,graphrag-claims-default-1"),
    ("POST", "/_bulk"),
    ("POST", "/graphrag-entities-default-20260101/_refresh"),
    ("POST", "/graphrag-entities-default/_search"),
]
_CLUSTER_WRITES = [
    ("PUT", "/_cluster/settings"),
    ("POST", "/_cluster/reroute"),
    ("PUT", "/_plugins/_security/api/rolesmapping/all_access"),
    ("PATCH", "/_plugins/_security/api/internalusers"),
    ("PUT", "/_plugins/_ism/policies/p"),
    ("DELETE", "/_plugins/_ism/policies/p"),
    ("PUT", "/_opendistro/_security/api/rolesmapping/all_access"),
    ("PUT", "/_snapshot/repository"),
    ("POST", "/_snapshot/repository/snapshot/_restore"),
    ("PUT", "/_index_template/graphrag"),
    ("PUT", "/_component_template/graphrag"),
    ("PUT", "/_template/graphrag"),
    ("PUT", "/_ingest/pipeline/rewrite"),
    ("DELETE", "/_ingest/pipeline/rewrite"),
    ("PUT", "/_search/pipeline/rewrite"),
    ("DELETE", "/_search/pipeline/rewrite"),
    ("POST", "/_scripts/painless"),
]


@pytest.fixture(scope="module")
def ingestion_statements() -> list[dict[str, Any]]:
    return [
        s
        for s in _role_statements(_compute_template(), "TaskRole")
        if any("es:" in a for a in _listed(s["Action"]))
    ]


@pytest.mark.parametrize(("method", "path"), _INGESTION_REQUESTS)
def test_ingestion_role_may_send_the_indexing_requests(
    ingestion_statements: list[dict[str, Any]], method: str, path: str
) -> None:
    action = f"es:ESHttp{method.title()}"
    assert _allowed(ingestion_statements, action, f"{_DOMAIN}{path}")


@pytest.mark.parametrize(("method", "path"), _CLUSTER_WRITES)
def test_ingestion_role_may_not_change_the_cluster_or_its_plugins(
    ingestion_statements: list[dict[str, Any]], method: str, path: str
) -> None:
    action = f"es:ESHttp{method.title()}"
    assert not _allowed(ingestion_statements, action, f"{_DOMAIN}{path}")
    # Reads stay allowed (cluster health, a plugin's status).
    assert _allowed(ingestion_statements, "es:ESHttpGet", f"{_DOMAIN}/_cluster/health")


def test_query_role_reads_and_lists_only_the_eval_prefix(
    query_statements: list[dict[str, Any]],
) -> None:
    s = query_statements
    assert _allowed(s, "s3:GetObject", f"{_BUCKET}/eval/data.json")
    assert _allowed(s, "s3:PutObject", f"{_BUCKET}/eval/out/result.json")
    assert _allowed(s, "s3:ListBucket", _BUCKET, {"s3:prefix": "eval/data.json"})
    assert not _allowed(s, "s3:GetObject", f"{_BUCKET}/pipeline-runs/p/stage.json")
    assert not _allowed(s, "s3:PutObject", f"{_BUCKET}/pipeline-runs/p/stage.json")
    assert not _allowed(s, "s3:ListBucket", _BUCKET, {"s3:prefix": "pipeline-runs/"})
    assert not _allowed(s, "s3:ListBucket", _BUCKET)
    assert not _allowed(s, "s3:DeleteObject", f"{_BUCKET}/eval/data.json")


def test_query_task_definition_runs_the_same_app_with_the_query_role() -> None:
    template = _compute_template()
    task_defs = template.find_resources("AWS::ECS::TaskDefinition")
    query = next(v for k, v in task_defs.items() if k.startswith("QueryTask"))
    ingestion = next(v for k, v in task_defs.items() if k.startswith("IngestionTask"))
    assert query["Properties"]["TaskRoleArn"]["Fn::GetAtt"][0].startswith(
        "QueryTaskRole"
    )
    (q_app,) = query["Properties"]["ContainerDefinitions"]
    (i_app,) = ingestion["Properties"]["ContainerDefinitions"]
    assert q_app["Name"] == i_app["Name"] == "app"
    # Apart from the graph endpoint (the reader) and the query task's malloc
    # arenas (test_the_query_task_alone_caps_the_malloc_arenas).
    differ = {"UKR__AWS__NEPTUNE__ENDPOINT", "MALLOC_ARENA_MAX"}
    assert [e for e in q_app["Environment"] if e["Name"] not in differ] == [
        e for e in i_app["Environment"] if e["Name"] not in differ
    ]
    assert "EphemeralStorage" not in query["Properties"]
    outputs = template.find_outputs("*")
    assert {"QueryTaskDefinitionArn", "QueryTaskRoleArn"} <= set(outputs)


def test_queries_read_the_graph_through_the_reader_endpoint() -> None:
    # Ingestion writes through the writer (cluster) endpoint; the read-only
    # query task goes to the reader endpoint, which spreads its reads over
    # the replicas.
    task_defs = _compute_template().find_resources("AWS::ECS::TaskDefinition")

    def endpoint(prefix: str) -> str:
        task_def = next(v for k, v in task_defs.items() if k.startswith(prefix))
        (app,) = task_def["Properties"]["ContainerDefinitions"]
        (value,) = [
            e["Value"]
            for e in app["Environment"]
            if e["Name"] == "UKR__AWS__NEPTUNE__ENDPOINT"
        ]
        return json.dumps(value)

    assert "ReadEndpoint" in endpoint("QueryTask")
    ingestion = endpoint("IngestionTask")
    assert "Endpoint" in ingestion and "ReadEndpoint" not in ingestion


def test_tracing_adds_the_collector_to_both_task_definitions() -> None:
    template = _compute_template({"enable_cloudwatch_tracing": "true"})
    for task_def in template.find_resources("AWS::ECS::TaskDefinition").values():
        names = {c["Name"] for c in task_def["Properties"]["ContainerDefinitions"]}
        assert names == {"app", "otel-collector"}
    assert len(template.find_resources("AWS::ECR::PullThroughCacheRule")) == 1


@pytest.mark.parametrize(
    ("context", "gib"), [({}, 40), ({"ingestion_ephemeral_storage_gib": 150}, 150)]
)
def test_ingestion_disk_is_configurable(context: dict[str, Any], gib: int) -> None:
    task_defs = _compute_template(context).find_resources("AWS::ECS::TaskDefinition")
    sizes = {
        t["Properties"].get("Family", name): t["Properties"].get("EphemeralStorage")
        for name, t in task_defs.items()
    }
    assert {"SizeInGiB": gib} in sizes.values()


@pytest.mark.parametrize("gib", [20, 201])
def test_ingestion_disk_outside_fargate_range_is_rejected(gib: int) -> None:
    with pytest.raises(ValueError, match="ingestion_ephemeral_storage_gib"):
        DeploymentConfig.from_context(
            cdk.App(context={"ingestion_ephemeral_storage_gib": gib})
        )


@pytest.mark.parametrize("env", ["dev", "prod"])
def test_task_tags_its_metrics_with_the_environment(env: str) -> None:
    # Must match the CLI's env var and the observability stack's dimension.
    assert _task_environment({"env_name": env})["UKR_METRICS_ENVIRONMENT"] == env


def _runtime_platforms(context: dict[str, Any]) -> dict[str, Any]:
    task_defs = _compute_template(context).find_resources("AWS::ECS::TaskDefinition")
    return {
        logical_id: task_def["Properties"].get("RuntimePlatform")
        for logical_id, task_def in task_defs.items()
    }


def test_tasks_run_x86_64_by_default() -> None:
    # No RuntimePlatform at all: the default template is unchanged.
    assert set(_runtime_platforms({}).values()) == {None}
    assert set(_runtime_platforms({"fargate_cpu_architecture": "x86_64"}).values()) == {
        None
    }


@pytest.mark.parametrize("value", ["arm64", "ARM64"])
def test_arm64_runs_both_tasks_on_graviton(value: str) -> None:
    platforms = _runtime_platforms(
        {"fargate_cpu_architecture": value, "enable_cloudwatch_tracing": "true"}
    )
    assert len(platforms) == 2
    assert all(
        platform == {"CpuArchitecture": "ARM64", "OperatingSystemFamily": "LINUX"}
        for platform in platforms.values()
    )


def test_unknown_cpu_architecture_fails() -> None:
    with pytest.raises(ValueError, match="fargate_cpu_architecture must be"):
        DeploymentConfig.from_context(
            cdk.App(context={"fargate_cpu_architecture": "aarch64"})
        )


_SECRET_ARN = "arn:aws:secretsmanager:us-west-2:111111111111:secret:obs/langfuse-AbC123"


def test_observability_secret_keys_become_task_secrets_of_both_tasks() -> None:
    template = _compute_template(
        {
            "observability_secret_arn": _SECRET_ARN,
            "observability_secret_keys": "LANGFUSE_PUBLIC_KEY,OTEL_EXPORTER_OTLP_HEADERS",
        }
    )
    task_defs = template.find_resources("AWS::ECS::TaskDefinition")
    assert len(task_defs) == 2
    for task_def in task_defs.values():
        (container,) = task_def["Properties"]["ContainerDefinitions"]
        secrets = {s["Name"]: s["ValueFrom"] for s in container["Secrets"]}
        assert secrets == {
            "LANGFUSE_PUBLIC_KEY": f"{_SECRET_ARN}:LANGFUSE_PUBLIC_KEY::",
            "OTEL_EXPORTER_OTLP_HEADERS": f"{_SECRET_ARN}:OTEL_EXPORTER_OTLP_HEADERS::",
        }
        names = {e["Name"] for e in container["Environment"]}
        assert not names & set(secrets)  # never a plain-text copy
    # The execution roles read this one secret, nothing wider.
    reads = [
        s
        for policy in template.find_resources("AWS::IAM::Policy").values()
        for s in policy["Properties"]["PolicyDocument"]["Statement"]
        if "secretsmanager:GetSecretValue" in _actions([s])
    ]
    assert reads and all(s["Resource"] == _SECRET_ARN for s in reads)


def test_no_observability_secret_by_default() -> None:
    for task_def in (
        _compute_template().find_resources("AWS::ECS::TaskDefinition").values()
    ):
        (container,) = task_def["Properties"]["ContainerDefinitions"]
        assert "Secrets" not in container


def test_an_observability_secret_cannot_shadow_the_stack_environment() -> None:
    with pytest.raises(ValueError, match="UKR__AWS__NEPTUNE__ENDPOINT"):
        _compute_template(
            {
                "observability_secret_arn": _SECRET_ARN,
                "observability_secret_keys": "UKR__AWS__NEPTUNE__ENDPOINT",
            }
        )


@pytest.mark.parametrize(
    "context", [{}, {"enable_cloudwatch_tracing": True}], ids=["app", "with-collector"]
)
def test_every_container_drops_every_linux_capability(context: dict[str, Any]) -> None:
    # As docker/compose.local.yaml's cap_drop: [ALL]: neither the app (uid
    # 10001) nor the collector needs one, and the defaults left them all.
    task_defs = _compute_template(context).find_resources("AWS::ECS::TaskDefinition")
    for task_def in task_defs.values():
        for container in task_def["Properties"]["ContainerDefinitions"]:
            capabilities = container["LinuxParameters"]["Capabilities"]
            assert capabilities == {"Drop": ["ALL"]}, container["Name"]


def test_a_mutable_latest_tag_outside_dev_warns() -> None:
    from aws_cdk.assertions import Annotations, Match

    def compute(context: dict[str, Any]) -> ComputeStack:
        app = cdk.App(context=context)
        config = DeploymentConfig.from_context(app)
        net = NetworkingStack(app, "Net", config=config, env=_ENV)
        store = StorageStack(app, "Store", config=config, networking=net, env=_ENV)
        return ComputeStack(
            app, "Compute", config=config, networking=net, storage=store, env=_ENV
        )

    warning = Match.string_like_regexp("image_tag is 'latest' outside dev")
    stack = compute({"env_name": "prod"})
    Annotations.from_stack(stack).has_warning("*", warning)
    Template.from_stack(stack).has_resource_properties(
        "AWS::ECR::Repository", {"ImageTagMutability": "MUTABLE"}
    )
    for context in ({}, {"env_name": "prod", "image_tag": "v1.2.3"}):
        Annotations.from_stack(compute(context)).has_no_warning("*", warning)
    pinned = compute({"env_name": "prod", "image_tag": "v1.2.3"})
    Template.from_stack(pinned).has_resource_properties(
        "AWS::ECR::Repository", {"ImageTagMutability": "IMMUTABLE"}
    )


@pytest.mark.parametrize(
    "context", [{}, {"enable_cloudwatch_tracing": True}], ids=["app", "with-collector"]
)
def test_every_container_runs_on_a_read_only_root_filesystem(
    context: dict[str, Any],
) -> None:
    # Security Hub ECS.5: every container (the app and the trace collector
    # sidecar) writes only to task volumes, one per path.
    task_defs = _compute_template(context).find_resources("AWS::ECS::TaskDefinition")
    assert len(task_defs) == 2  # the ingestion and the query task
    writable = {
        "app": WRITABLE_VOLUMES,
        "otel-collector": COLLECTOR_VOLUMES,
    }
    for task_def in task_defs.values():
        properties = task_def["Properties"]
        containers = {c["Name"]: c for c in properties["ContainerDefinitions"]}
        assert set(containers) == ({"app", "otel-collector"} if context else {"app"})
        for name, container in containers.items():
            assert container["ReadonlyRootFilesystem"] is True, name
            mounts = {
                m["ContainerPath"]: m["SourceVolume"] for m in container["MountPoints"]
            }
            assert mounts == {path: v for v, path in writable[name].items()}, name
            assert all(m["ReadOnly"] is False for m in container["MountPoints"])
        # Bind mounts on the task's ephemeral storage: no host path, no EFS.
        volumes = {v for name in containers for v in writable[name]}
        assert sorted(properties["Volumes"], key=lambda v: v["Name"]) == [
            {"Name": name} for name in sorted(volumes)
        ]
        env = {e["Name"]: e["Value"] for e in containers["app"]["Environment"]}
        assert env["XDG_CACHE_HOME"].startswith(WRITABLE_VOLUMES["tmp"] + "/")


def test_the_image_declares_the_task_volumes() -> None:
    # A task volume starts with the content, owner and mode of the image's
    # VOLUME at its path; without one Fargate creates it root-owned (0755),
    # where the app user could write nothing.
    dockerfile = (
        Path(__file__).resolve().parents[2] / "docker" / "Dockerfile"
    ).read_text(encoding="utf-8")
    (line,) = [x for x in dockerfile.splitlines() if x.startswith("VOLUME ")]
    assert json.loads(line.removeprefix("VOLUME ")) == list(WRITABLE_VOLUMES.values())


@pytest.mark.parametrize(
    ("task", "options"),
    [
        ("IngestionTask", {"mode": "blocking"}),
        # 25 MiB
        ("QueryTask", {"mode": "non-blocking", "max-buffer-size": "26214400b"}),
    ],
)
def test_the_app_ships_stdout_and_stderr_through_awslogs_in_an_explicit_mode(
    task: str, options: dict[str, str]
) -> None:
    # The JSON-mode CLIs write their EMF records to stderr: awslogs ships
    # both streams (a stdout-only router would drop them). Its mode is set:
    # left out, ECS takes the account's default (non-blocking since 2025),
    # which drops lines past a buffer. Ingestion blocks rather than drop
    # the records its alarms read; queries do not wait on CloudWatch Logs.
    template = _compute_template({"enable_cloudwatch_tracing": "true"})
    task_defs = template.find_resources("AWS::ECS::TaskDefinition")
    task_def = next(v for k, v in task_defs.items() if k.startswith(task))
    containers = {c["Name"]: c for c in task_def["Properties"]["ContainerDefinitions"]}
    app = containers["app"]["LogConfiguration"]
    assert app["LogDriver"] == "awslogs"
    assert {k: app["Options"].get(k) for k in options} == options
    if options["mode"] == "blocking":
        assert "max-buffer-size" not in app["Options"]
    collector = containers["otel-collector"]["LogConfiguration"]
    assert collector["LogDriver"] == "awslogs"
    assert collector["Options"]["mode"] == "non-blocking"
    assert collector["Options"]["max-buffer-size"] == "26214400b"  # 25 MiB
