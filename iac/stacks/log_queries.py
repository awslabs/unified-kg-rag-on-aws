# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0
"""The saved CloudWatch Logs Insights queries over the task log group.

The ingestion and query tasks write structured log records (one JSON object
per line: ``UKR__LOGGING__LOG_FORMAT=structured``, compute_stack), the
per-query ``query_audit`` record (docs/reference/telemetry.md, Audit record)
and the EMF metric records to ``/<prefix>/tasks``. Three saved queries
(CloudWatch, Logs Insights, Saved queries; free) answer the questions an
incident starts with, without writing a query:

- ``RUN_ERRORS``: what failed runs logged at ERROR, newest first, with each
  record's ``pipeline_id``, ``stage`` and ``error_class`` (the failure
  notification names it, with the run's ``pipeline_id``);
- ``QUERY_OUTCOMES``: the queries in the chosen time range by ``outcome``,
  ``error_class`` and ``strategy``, from their audit records;
- ``SPEND_PER_DAY``: the model spend per day, of the queries (the audit
  record's ``cost_usd``) and of the ingestion runs (the stages'
  ``llm_cost_usd`` EMF records), each where ``models.prices`` prices it.

Every field they read is one the package writes; ``iac/tests`` checks the
names against its source.
"""

from __future__ import annotations

# The audit record's event (unified_kg_rag/application/retrieval/query_audit.py
# AUDIT_EVENT).
AUDIT_EVENT = "query_audit"

RUN_ERRORS = "run-errors"
QUERY_OUTCOMES = "query-outcomes"
SPEND_PER_DAY = "spend-per-day"

QUERIES: dict[str, str] = {
    RUN_ERRORS: (
        "fields @timestamp, pipeline_id, stage, error_class, event, @logStream\n"
        '| filter ispresent(pipeline_id) and level in ["error", "critical"]\n'
        "| sort @timestamp desc\n"
        "| limit 200"
    ),
    QUERY_OUTCOMES: (
        f'filter event = "{AUDIT_EVENT}"\n'
        "| stats count(*) as queries, sum(cost_usd) as usd"
        " by outcome, error_class, strategy\n"
        "| sort queries desc"
    ),
    SPEND_PER_DAY: (
        f'filter event = "{AUDIT_EVENT}" or ispresent(llm_cost_usd)\n'
        "| stats sum(cost_usd) as query_usd, sum(llm_cost_usd) as ingestion_usd"
        " by bin(1d)"
    ),
}


def query_name(prefix: str, key: str) -> str:
    """The saved query's name: under a folder named after the deployment
    (``<prefix>/<key>``), as the console lists them."""
    return f"{prefix}/{key}"
