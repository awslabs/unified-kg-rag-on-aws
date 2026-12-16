# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0
"""The saved Logs Insights queries (iac/stacks/log_queries.py).

Why a run failed, what today's queries did and what the models cost took a
hand-written query over the task log group: the field lists were prose in
the runbook. The stack saves three, the failure notification names the
first, and every field they read is one the package writes, read from its
source (the IaC environment does not install the package).
"""

from __future__ import annotations

import ast
import re
from pathlib import Path

import aws_cdk as cdk
from aws_cdk.assertions import Template

from iac.config import DeploymentConfig
from iac.stacks.compute_stack import ComputeStack
from iac.stacks.log_queries import (
    AUDIT_EVENT,
    QUERIES,
    QUERY_OUTCOMES,
    RUN_ERRORS,
    SPEND_PER_DAY,
    query_name,
)
from iac.stacks.networking_stack import NetworkingStack
from iac.stacks.observability_stack import ObservabilityStack
from iac.stacks.orchestration_stack import OrchestrationStack
from iac.stacks.storage_stack import StorageStack

_ENV = cdk.Environment(account="111111111111", region="us-west-2")
_PACKAGE = Path(__file__).resolve().parents[2] / "unified_kg_rag"


def _templates() -> tuple[DeploymentConfig, Template, Template]:
    app = cdk.App()
    config = DeploymentConfig.from_context(app)
    networking = NetworkingStack(app, "Net", config=config, env=_ENV)
    storage = StorageStack(app, "Store", config=config, networking=networking, env=_ENV)
    compute = ComputeStack(
        app, "Compute", config=config, networking=networking, storage=storage, env=_ENV
    )
    orchestration = OrchestrationStack(
        app,
        "Orch",
        config=config,
        networking=networking,
        compute=compute,
        cache_bucket_name=storage.cache_bucket.bucket_name,
        env=_ENV,
    )
    observability = ObservabilityStack(
        app,
        "Obs",
        config=config,
        orchestration=orchestration,
        storage=storage,
        env=_ENV,
    )
    return (
        config,
        Template.from_stack(orchestration),
        Template.from_stack(observability),
    )


def _source(relative: str) -> str:
    return (_PACKAGE / relative).read_text(encoding="utf-8")


def _audit_fields() -> set[str]:
    tree = ast.parse(_source("domain/models/audit.py"))
    (record,) = (
        node
        for node in ast.walk(tree)
        if isinstance(node, ast.ClassDef) and node.name == "QueryAuditRecord"
    )
    return {
        node.target.id
        for node in record.body
        if isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name)
    }


def test_three_saved_queries_read_the_task_log_group() -> None:
    config, _, observability = _templates()
    definitions = observability.find_resources("AWS::Logs::QueryDefinition")
    by_name = {d["Properties"]["Name"]: d["Properties"] for d in definitions.values()}
    assert set(by_name) == {
        query_name(config.prefix, key)
        for key in (RUN_ERRORS, QUERY_OUTCOMES, SPEND_PER_DAY)
    }
    for key, query in QUERIES.items():
        saved = by_name[query_name(config.prefix, key)]
        assert saved["QueryString"] == query
        assert saved["LogGroupNames"] == [f"/{config.prefix}/tasks"]


def test_the_queries_read_only_fields_the_package_writes() -> None:
    # The audit record: its event and fields.
    audit = _source("application/retrieval/query_audit.py")
    assert f'AUDIT_EVENT = "{AUDIT_EVENT}"' in audit
    fields = _audit_fields()
    assert {"outcome", "error_class", "strategy", "cost_usd"} <= fields
    # The stages' EMF record of the run's model cost.
    assert 'LLM_COST_METRIC = "llm_cost_usd"' in _source(
        "application/ingestion/pipeline_metrics.py"
    )
    # Every log record of a run carries its pipeline_id, a stage's its
    # stage, and a failed stage's record its error class.
    assert "bind_contextvars(\n                pipeline_id=" in _source(
        "application/ingestion/pipeline.py"
    )
    stages = _source("application/ingestion/pipeline_stages.py")
    assert "bind_contextvars(stage=self.name)" in stages
    assert "bound_contextvars(error_class=error_class.value)" in stages
    # A structured record's own keys (shared/logging.py's JSON renderer).
    logging_source = _source("shared/logging.py")
    assert "add_log_level" in logging_source
    written = fields | {
        "event",
        "level",
        "pipeline_id",
        "stage",
        "llm_cost_usd",
    }
    for query in QUERIES.values():
        # Field names the query reads: identifiers outside strings, minus
        # the query language's own words and functions.
        # (@timestamp and the other @ fields are CloudWatch's own.)
        code = re.sub(r'"[^"]*"|@\w+', '""', query)
        names = set(re.findall(r"\b([a-z_][a-z0-9_]*)\b", code)) - {
            "fields",
            "filter",
            "sort",
            "limit",
            "stats",
            "by",
            "as",
            "and",
            "or",
            "in",
            "desc",
            "asc",
            "ispresent",
            "count",
            "sum",
            "bin",
            "queries",
            "usd",
            "query_usd",
            "ingestion_usd",
            "d",
        }
        assert names <= written, (query, names - written)


def test_the_failure_notification_names_the_run_errors_query() -> None:
    config, orchestration, _ = _templates()
    (machine,) = orchestration.find_resources(
        "AWS::StepFunctions::StateMachine"
    ).values()
    definition = str(machine["Properties"]["DefinitionString"])
    # The NotifyFailure state's message: the run's pipeline_id and the query.
    assert re.search(
        r'logs_insights_query\\?":\\?"'
        + re.escape(query_name(config.prefix, RUN_ERRORS)),
        definition,
    ), definition
