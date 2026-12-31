# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0
"""Integration tests for the DynamoDB doc-status adapter (moto-mocked).

These run AWS-free via ``moto`` (no ``aws`` marker needed). The port behaviour
shared with the other registries lives in ``test_doc_status_conformance.py``;
this file keeps what is DynamoDB-specific: table creation, empty string sets,
projected per-namespace reads, batch sizes, unprocessed keys, the item
size limit and the key schema check.
"""

from __future__ import annotations

from typing import Any

import boto3
import pytest
from moto import mock_aws

from tests.fixtures.doc_status_records import all_records
from unified_kg_rag.adapters.doc_status import dynamodb as dynamodb_module
from unified_kg_rag.adapters.doc_status.dynamodb import DynamoDBDocStatusStore
from unified_kg_rag.domain.models import (
    PENDING_CONTENT_HASH,
    Config,
    DocStatus,
    DocStatusRecord,
)
from unified_kg_rag.shared import (
    ConfigurationError,
    DataProcessingError,
    DocStatusRegistryError,
)
from unified_kg_rag.shared.exceptions import DocStatusFormatError

pytestmark = pytest.mark.integration


@pytest.fixture
def ddb_store() -> DynamoDBDocStatusStore:
    with mock_aws():
        config = Config()
        config.providers.doc_status.enabled = True
        config.aws.dynamodb.table_name = "test-doc-status"
        # moto needs a region/session; profile_name None is fine under mock.
        session = boto3.Session(region_name="us-east-1")
        store = DynamoDBDocStatusStore(config, boto_session=session)
        # Touch the client to trigger lazy table creation under the mock.
        _ = store.client
        yield store


def test_table_auto_created(ddb_store: DynamoDBDocStatusStore) -> None:
    # On-demand: the creation passes no provisioned throughput, which any
    # other billing mode needs.
    table = ddb_store.client.describe_table(TableName="test-doc-status")["Table"]
    assert table["BillingModeSummary"]["BillingMode"] == "PAY_PER_REQUEST"


def test_roundtrip_all_empty_lists_and_none_scalars(
    ddb_store: DynamoDBDocStatusStore,
) -> None:
    record = DocStatusRecord(doc_id="empty", content_hash="h")
    ddb_store.put(record)
    fetched = ddb_store.get("empty")
    assert fetched is not None
    assert fetched.status is DocStatus.PENDING
    assert fetched.text_unit_ids == []
    assert fetched.file_path is None
    assert fetched.suffix == "default"


def test_roundtrip_failed_status(
    ddb_store: DynamoDBDocStatusStore,
) -> None:
    record = DocStatusRecord(
        doc_id="f1",
        content_hash="h",
        status=DocStatus.FAILED,
        error_info="boom",
        suffix="tenant-a",
    )
    ddb_store.put(record)
    fetched = ddb_store.get("f1")
    assert fetched is not None
    assert fetched.status is DocStatus.FAILED
    assert fetched.error_info == "boom"
    assert fetched.suffix == "tenant-a"


def test_stored_states_are_projected_and_read_per_namespace(
    ddb_store: DynamoDBDocStatusStore, mocker
) -> None:
    # The projected read backing diff() returns just {doc_id: (hash, scope,
    # status, extraction fingerprint)}, even for records listing text units,
    # and Queries the namespace's partition rather than scanning the table.
    ddb_store.put(
        DocStatusRecord(doc_id="ns#d1", content_hash="h1", text_unit_ids=["t1"])
    )
    ddb_store.put(DocStatusRecord(doc_id="ns#d2", content_hash="h2", status="failed"))
    ddb_store.put(
        DocStatusRecord(
            doc_id="ns#d3",
            content_hash="h3",
            status="processed",
            scope="ns|src",
            extraction_fingerprint="x1",
        )
    )
    ddb_store.put(DocStatusRecord(doc_id="other#d1", content_hash="h4"))
    scan = mocker.spy(ddb_store.client, "scan")

    assert ddb_store._stored_states("ns") == {
        "ns#d1": ("h1", None, "pending", None),
        "ns#d2": ("h2", None, "failed", None),
        "ns#d3": ("h3", "ns|src", "processed", "x1"),
    }
    assert ddb_store.diff({}, scope="ns|src").deleted == ["ns#d3"]
    scan.assert_not_called()
    assert set(ddb_store._stored_states(None)) == {
        "ns#d1",
        "ns#d2",
        "ns#d3",
        "other#d1",
    }


def test_get_many_reads_more_than_one_batch_and_skips_unknown_ids(
    ddb_store: DynamoDBDocStatusStore,
) -> None:
    ids = [f"d{i}" for i in range(230)]
    for doc_id in ids[:150]:
        ddb_store.put(DocStatusRecord(doc_id=doc_id, content_hash=f"h-{doc_id}"))
    calls: list[int] = []
    batch_get = ddb_store.client.batch_get_item

    def counting(**kwargs):
        calls.append(len(kwargs["RequestItems"]["test-doc-status"]["Keys"]))
        return batch_get(**kwargs)

    ddb_store.client.batch_get_item = counting  # type: ignore[method-assign]

    # Duplicates are requested once (BatchGetItem rejects repeated keys).
    records = ddb_store.get_many([*ids, "d0", "d1"])

    assert calls == [100, 100, 30]
    assert sorted(records) == sorted(ids[:150])
    assert records["d7"] == ddb_store.get("d7")
    assert ddb_store.get_many([]) == {}
    assert calls == [100, 100, 30]


def test_get_many_retries_unprocessed_keys(
    ddb_store: DynamoDBDocStatusStore, monkeypatch: pytest.MonkeyPatch
) -> None:
    for doc_id in ("a", "b", "c"):
        ddb_store.put(DocStatusRecord(doc_id=doc_id, content_hash="h"))
    monkeypatch.setattr(dynamodb_module, "_sleep", lambda _: None)
    batch_get = ddb_store.client.batch_get_item
    requests: list[list[str]] = []

    def throttled(**kwargs):
        keys = kwargs["RequestItems"]["test-doc-status"]["Keys"]
        requests.append([key["doc_id"]["S"] for key in keys])
        if len(requests) > 1:
            return batch_get(**kwargs)
        # First request: only the first key is served, the rest come back
        # unprocessed, as under throttling.
        served = batch_get(RequestItems={"test-doc-status": {"Keys": keys[:1]}})
        served["UnprocessedKeys"] = {"test-doc-status": {"Keys": keys[1:]}}
        return served

    ddb_store.client.batch_get_item = throttled  # type: ignore[method-assign]

    assert sorted(ddb_store.get_many(["a", "b", "c"])) == ["a", "b", "c"]
    assert requests == [["a", "b", "c"], ["b", "c"]]


def test_get_many_fails_when_keys_stay_unprocessed(
    ddb_store: DynamoDBDocStatusStore, monkeypatch: pytest.MonkeyPatch
) -> None:
    ddb_store.put(DocStatusRecord(doc_id="a", content_hash="h"))
    monkeypatch.setattr(dynamodb_module, "_sleep", lambda _: None)

    def never(**kwargs):
        return {"Responses": {}, "UnprocessedKeys": kwargs["RequestItems"]}

    ddb_store.client.batch_get_item = never  # type: ignore[method-assign]

    # A key that could not be read must not read as absent (a new document).
    with pytest.raises(DocStatusRegistryError, match="unprocessed"):
        ddb_store.get_many(["a"])


def test_string_sets_read_back_sorted(ddb_store: DynamoDBDocStatusStore) -> None:
    # String sets have no order: read back sorted, a record compares equal on
    # every read whatever order DynamoDB returns the members in.
    ddb_store.put(
        DocStatusRecord(
            doc_id="a",
            content_hash="h",
            text_unit_ids=["t3", "t1", "t2"],
        )
    )

    read = ddb_store.get("a")
    assert read.text_unit_ids == ["t1", "t2", "t3"]
    assert all_records(ddb_store) == [read]
    assert ddb_store.get_many(["a"]) == {"a": read}


def test_put_many_writes_in_batches_of_25_and_last_record_wins(
    ddb_store: DynamoDBDocStatusStore,
) -> None:
    records = [DocStatusRecord(doc_id=f"d{i}", content_hash="h") for i in range(60)]
    records.append(DocStatusRecord(doc_id="d0", content_hash="h-last"))
    calls: list[int] = []
    batch_write = ddb_store.client.batch_write_item

    def counting(**kwargs):
        calls.append(len(kwargs["RequestItems"]["test-doc-status"]))
        return batch_write(**kwargs)

    ddb_store.client.batch_write_item = counting  # type: ignore[method-assign]

    # A repeated key is written once (BatchWriteItem rejects repeated keys).
    ddb_store.put_many(records)
    ddb_store.put_many([])

    assert calls == [25, 25, 10]
    assert len(all_records(ddb_store)) == 60
    stored = ddb_store.get("d0")
    assert stored is not None and stored.content_hash == "h-last"


def test_put_many_retries_unprocessed_items(
    ddb_store: DynamoDBDocStatusStore, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(dynamodb_module, "_sleep", lambda _: None)
    batch_write = ddb_store.client.batch_write_item
    requests: list[list[str]] = []

    def throttled(**kwargs):
        items = kwargs["RequestItems"]["test-doc-status"]
        requests.append([i["PutRequest"]["Item"]["doc_id"]["S"] for i in items])
        if len(requests) > 1:
            return batch_write(**kwargs)
        # First request: only the first item is written, the rest come back
        # unprocessed, as under throttling.
        served = batch_write(RequestItems={"test-doc-status": items[:1]})
        served["UnprocessedItems"] = {"test-doc-status": items[1:]}
        return served

    ddb_store.client.batch_write_item = throttled  # type: ignore[method-assign]

    ddb_store.put_many(
        [DocStatusRecord(doc_id=doc_id, content_hash="h") for doc_id in "abc"]
    )

    assert requests == [["a", "b", "c"], ["b", "c"]]
    assert sorted(r.doc_id for r in all_records(ddb_store)) == ["a", "b", "c"]


def test_put_many_fails_when_items_stay_unprocessed(
    ddb_store: DynamoDBDocStatusStore, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(dynamodb_module, "_sleep", lambda _: None)

    def never(**kwargs):
        return {"UnprocessedItems": kwargs["RequestItems"]}

    ddb_store.client.batch_write_item = never  # type: ignore[method-assign]

    with pytest.raises(DocStatusRegistryError, match="unprocessed"):
        ddb_store.put_many([DocStatusRecord(doc_id="a", content_hash="h")])


def test_put_many_rejects_an_oversized_record_before_writing_any(
    ddb_store: DynamoDBDocStatusStore,
) -> None:
    huge = DocStatusRecord(
        doc_id="huge",
        content_hash="h",
        text_unit_ids=[f"unit-{i:08d}-{'x' * 40}" for i in range(9000)],
    )

    with pytest.raises(DataProcessingError, match="400 KB"):
        ddb_store.put_many([DocStatusRecord(doc_id="small", content_hash="h"), huge])

    assert all_records(ddb_store) == []


def test_write_ahead_record_round_trips_and_diffs_as_changed(
    ddb_store: DynamoDBDocStatusStore,
) -> None:
    pending = DocStatusRecord(
        doc_id="ns#d",
        content_hash=PENDING_CONTENT_HASH,
        status=DocStatus.PENDING,
        scope="ns|src",
        text_unit_ids=["t1"],
    )
    ddb_store.put_many([pending])

    assert ddb_store.get("ns#d") == pending
    assert ddb_store.diff({"ns#d": "any-hash"}, scope="ns|src").changed == ["ns#d"]
    assert ddb_store.diff({}, scope="ns|src").deleted == ["ns#d"]


@pytest.mark.parametrize("create_table_if_missing", [True, False])
def test_a_table_of_the_earlier_key_schema_is_rejected(
    create_table_if_missing: bool,
) -> None:
    # Keyed by doc_id alone, its records hold per-artifact lineage this
    # release does not read: fail before any read or write, naming the fix.
    with mock_aws():
        session = boto3.Session(region_name="us-east-1")
        session.client("dynamodb").create_table(
            TableName="old-doc-status",
            KeySchema=[{"AttributeName": "doc_id", "KeyType": "HASH"}],
            AttributeDefinitions=[{"AttributeName": "doc_id", "AttributeType": "S"}],
            BillingMode="PAY_PER_REQUEST",
        )
        config = Config()
        config.aws.dynamodb.table_name = "old-doc-status"
        config.aws.dynamodb.create_table_if_missing = create_table_if_missing
        store = DynamoDBDocStatusStore(config, boto_session=session)

        # A ConfigurationError (run-ingestion exits 2) of its own type, which
        # run-describe reports as a registry problem.
        with pytest.raises(DocStatusFormatError, match="indexing.reset") as exc:
            store.get("d")
        assert isinstance(exc.value, ConfigurationError)
        # A reader (run-describe) reports the reason without the run's step.
        assert "new table" in exc.value.reason  # type: ignore[attr-defined]
        assert "indexing.reset" not in exc.value.reason  # type: ignore[attr-defined]


def test_registry_attempts_are_bounded_as_the_takeover_wait_counts(
    ddb_store: DynamoDBDocStatusStore,
) -> None:
    # The takeover wait counts one registry attempt (connect + read timeout)
    # in the longest write request: an attempt without these bounds could
    # land after the next run's first write.
    from unified_kg_rag.shared import write_fence

    config = ddb_store.client.meta.config
    bounds = (config.connect_timeout, config.read_timeout)
    assert bounds == (
        write_fence.REGISTRY_CONNECT_TIMEOUT_SECONDS,
        write_fence.REGISTRY_READ_TIMEOUT_SECONDS,
    )
    assert bounds == (10.0, 60.0)
    assert config.retries == {"mode": "standard", "total_max_attempts": 10}


def test_lease_requests_use_short_timeouts_and_few_attempts(
    ddb_store: DynamoDBDocStatusStore,
) -> None:
    # A renewal must not hang on the registry client's long retries: the run
    # trusts the lease only for a third of its term without one.
    lease_client = ddb_store.lease_client
    assert lease_client is not ddb_store.client
    config = lease_client.meta.config
    assert (config.connect_timeout, config.read_timeout) == (5, 10)
    assert config.retries["total_max_attempts"] == 3
    assert ddb_store.try_acquire_lease("ns", "run-a", 60)
    assert not ddb_store.try_acquire_lease("ns", "run-b", 60)


class _FenceAfter:
    """A write fence that lets ``allowed`` checks through, then fails."""

    def __init__(self, allowed: int) -> None:
        self.allowed = allowed
        self.checks = 0

    def check(self) -> None:
        from unified_kg_rag.shared import NamespaceLeaseError

        self.checks += 1
        if self.checks > self.allowed:
            raise NamespaceLeaseError("lost")


def test_every_batch_write_request_checks_the_fence(
    ddb_store: DynamoDBDocStatusStore,
) -> None:
    # Regression: put_many sent a BatchWriteItem per 25 records after the
    # caller's one check, so a run that lost its lease meanwhile went on
    # writing the registry (with botocore's retries, up to ~10 minutes
    # later) over the records of the run that holds it now.
    from unified_kg_rag.shared import NamespaceLeaseError
    from unified_kg_rag.shared.write_fence import (
        install_write_fence,
        remove_write_fence,
    )

    records = [
        DocStatusRecord(doc_id=f"default#d{i:03d}", content_hash="h")
        for i in range(100)
    ]
    token = install_write_fence(_FenceAfter(allowed=1))
    try:
        with pytest.raises(NamespaceLeaseError):
            ddb_store.put_many(records)
        with pytest.raises(NamespaceLeaseError):
            ddb_store.put(records[0])
        with pytest.raises(NamespaceLeaseError):
            ddb_store.delete(records[0].doc_id)
    finally:
        remove_write_fence(token)
    # Only the first request (25 records) went out; the lease requests and
    # the reads are not fenced.
    assert len(all_records(ddb_store)) == 25


def test_a_retried_registry_write_checks_the_fence_per_attempt(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # botocore retries a write that got no answer; each attempt must check
    # the fence, not only the first.
    from botocore.awsrequest import AWSResponse
    from botocore.config import Config as BotoConfig

    from unified_kg_rag.shared import NamespaceLeaseError
    from unified_kg_rag.shared.write_fence import (
        install_write_fence,
        remove_write_fence,
    )

    client = boto3.Session(
        aws_access_key_id="x", aws_secret_access_key="x", region_name="us-east-1"
    ).client(
        "dynamodb",
        config=BotoConfig(retries={"mode": "standard", "total_max_attempts": 5}),
    )

    class _Body:
        def stream(self, **_: object):  # type: ignore[no-untyped-def]
            yield b'{"__type": "InternalServerError", "message": "busy"}'

    sent: list[int] = []

    def server_error(**_: object) -> AWSResponse:
        sent.append(1)  # the attempt reached the wire
        return AWSResponse("https://dynamodb", 500, {}, _Body())

    client.meta.events.register("before-send.dynamodb.PutItem", server_error)
    monkeypatch.setattr(
        "botocore.retries.standard.ExponentialBackoff.delay_amount",
        lambda *a, **k: 0,
    )
    dynamodb_module.fence_registry_writes(client)
    fence = _FenceAfter(allowed=2)
    token = install_write_fence(fence)
    try:
        with pytest.raises(NamespaceLeaseError):
            client.put_item(TableName="t", Item={"namespace": {"S": "x"}})
    finally:
        remove_write_fence(token)
    # Two attempts went out (and were retried); the third was stopped.
    assert (fence.checks, len(sent)) == (3, 2)


def test_the_annotation_record_is_read_strongly_consistent(
    ddb_store: DynamoDBDocStatusStore, mocker
) -> None:
    # A run decides from it whether the stores need a pass: an eventually
    # consistent read may miss the mark a stopped run left.
    spy = mocker.spy(ddb_store.client, "get_item")
    ddb_store.put_annotation_digest("ns", "d")
    assert ddb_store.get_annotation_digest("ns") == "d"
    assert spy.call_args_list
    assert all(c.kwargs.get("ConsistentRead") is True for c in spy.call_args_list)


def test_records_are_read_strongly_consistent(
    ddb_store: DynamoDBDocStatusStore,
) -> None:
    # The end of a run writes back the open attempts it reads right after the
    # commit: the record of a moment before would undo the commit.
    ddb_store.put(DocStatusRecord(doc_id="ns#a", content_hash="h"))
    read: list[bool] = []

    def note(params: dict[str, Any], model: Any, **_: Any) -> None:
        if model.name in ("GetItem", "Query", "Scan"):
            read.append(params.get("ConsistentRead", False))
        elif model.name == "BatchGetItem":
            read.extend(
                r.get("ConsistentRead", False) for r in params["RequestItems"].values()
            )

    ddb_store.client.meta.events.register("provide-client-params.dynamodb.*", note)
    ddb_store.get("ns#a")
    ddb_store.get_many(["ns#a"])
    ddb_store.diff({"ns#a": "h"})
    ddb_store.list_namespace("ns")
    assert len(read) == 4 and all(read)


@pytest.mark.parametrize("environment_region", [None, "us-east-1"])
def test_the_bundles_registry_and_s3_sync_call_aws_region_name(
    monkeypatch: pytest.MonkeyPatch, environment_region: str | None
) -> None:
    # Built the production way (the provider bundle's session), the registry
    # and the stage-cache sync go to aws.region_name: neither a missing
    # environment region nor AWS_DEFAULT_REGION moves them.
    from unified_kg_rag.adapters.aws.s3_cache import S3CacheManager
    from unified_kg_rag.application.bootstrap import (
        build_checkpoint_sync,
        build_providers,
    )
    from unified_kg_rag.domain.models import PipelineConfig

    for name in ("AWS_REGION", "AWS_DEFAULT_REGION", "AWS_PROFILE"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("AWS_CONFIG_FILE", "/dev/null")
    if environment_region is not None:
        monkeypatch.setenv("AWS_DEFAULT_REGION", environment_region)
    config = Config()
    config.aws.region_name = "ap-northeast-2"
    config.providers.doc_status.enabled = True
    config.aws.dynamodb.table_name = "test-doc-status"
    with mock_aws():
        providers = build_providers(config)
        registry = providers.build_doc_status()
        assert isinstance(registry, DynamoDBDocStatusStore)
        assert registry.client.meta.region_name == "ap-northeast-2"
        assert registry.lease_client.meta.region_name == "ap-northeast-2"
        boto3.client("s3", region_name="ap-northeast-2").create_bucket(
            Bucket="bucket",
            CreateBucketConfiguration={"LocationConstraint": "ap-northeast-2"},
        )
        sync = build_checkpoint_sync(
            config,
            PipelineConfig(s3_sync_enabled=True, s3_bucket_name="bucket"),
            providers,
        )
        assert isinstance(sync, S3CacheManager)
        assert sync.s3_client.meta.region_name == "ap-northeast-2"
