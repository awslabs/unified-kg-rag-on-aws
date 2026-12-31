# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0
"""DynamoDB adapter implementing the document-status registry (DocStatusPort).

Persists, across indexing runs, each document's content hash, processing status,
and the ids of the graph artifacts it produced. An incremental run diffs the
incoming corpus against this registry to compute a :class:`DocumentDelta`
(new / changed / unchanged / deleted) and merges instead of re-indexing wholesale.

The reference diff behaviour matches the in-memory ``FakeDocStatusStore`` used in
tests; both conform structurally to ``unified_kg_rag.ports.DocStatusPort``.
"""

from __future__ import annotations

import time
from collections.abc import Iterable, Iterator
from contextlib import contextmanager
from typing import TYPE_CHECKING, Any

import boto3
from botocore.config import Config as BotoConfig
from botocore.exceptions import BotoCoreError, ClientError

from unified_kg_rag.adapters.aws.session import config_boto_session
from unified_kg_rag.adapters.llm.retry import retry_wait
from unified_kg_rag.domain.ingestion.delta_detector import scope_namespace
from unified_kg_rag.domain.ingestion.document_identity import doc_id_namespace
from unified_kg_rag.domain.models import (
    Config,
    DocStatusRecord,
    DocumentDelta,
    ExtractionSettings,
    StoredDocument,
)
from unified_kg_rag.domain.models.config import RetryPolicy
from unified_kg_rag.domain.retrieval.store_names import namespace_suffix
from unified_kg_rag.shared import (
    DataProcessingError,
    DocStatusRegistryError,
    get_logger,
)
from unified_kg_rag.shared.exceptions import DocStatusFormatError
from unified_kg_rag.shared.utils import error_name
from unified_kg_rag.shared.write_fence import (
    REGISTRY_CONNECT_TIMEOUT_SECONDS,
    REGISTRY_READ_TIMEOUT_SECONDS,
    check_write_fence,
)

if TYPE_CHECKING:
    from types_boto3_dynamodb import DynamoDBClient

logger = get_logger(__name__)

# The index namespace (the doc_id's prefix, doc_id_namespace) is the partition
# key and the doc_id the sort key, so a run reads its own namespace with one
# Query instead of scanning every tenant's records.
_PARTITION_KEY = "namespace"
_SORT_KEY = "doc_id"
_SCOPE_ATTRIBUTE = "registry_scope"
# The namespace's write lease is an item of its partition under this sort key
# (no doc_id is "#lease": registry keys are "<namespace>#<hash>"). Its expiry
# is the table's TTL attribute, so DynamoDB drops a lease its run abandoned.
_LEASE_KEY = "#lease"
# A scope's extraction settings are an item of its namespace's partition
# under "#settings|<scope>". Items whose sort key starts with "#" are never
# listed as documents.
_SETTINGS_KEY_PREFIX = "#settings|"
# Which schema annotations the namespace's stores hold, under this sort key.
_ANNOTATIONS_KEY = "#annotations"
LEASE_EXPIRY_ATTRIBUTE = "lease_expires_at"
# What an indexing run can do about an unreadable registry (a reader, such
# as run-describe, reports the error without it).
_INDEXING_HINT = (
    "Incremental indexing needs the registry; set "
    "providers.doc_status.enabled: false to run without it (every run then "
    "rebuilds the stores from its own documents)."
)
# DynamoDB rejects an item over 400 KB (attribute names plus values).
_MAX_ITEM_BYTES = 400 * 1024
# botocore's standard retry mode backs off and retries throttling
# (ThrottlingException, ProvisionedThroughputExceededException,
# RequestLimitExceeded) and transient 5xx/connection errors. Ten attempts ride
# out a throttling burst; an error that outlasts them fails the run.
# Each attempt is bounded (write_fence.REGISTRY_*_TIMEOUT_SECONDS), and each
# attempt of a write checks the run's write fence first (_fence_writes), so a
# write of a run that lost its lease lands no later than one attempt after.
_RETRY_CONFIG = BotoConfig(
    connect_timeout=REGISTRY_CONNECT_TIMEOUT_SECONDS,
    read_timeout=REGISTRY_READ_TIMEOUT_SECONDS,
    retries={"mode": "standard", "total_max_attempts": 10},
)
# The registry writes: every attempt of each (botocore's retries and the
# re-sends of unprocessed batch items included) checks the write fence.
_FENCED_OPERATIONS = ("PutItem", "BatchWriteItem", "DeleteItem")
# The lease requests answer fast or not at all: a renewal stuck in retries
# (10 attempts of 60 s by default) would outlive the lease it renews. A
# renewal that fails is retried by the next heartbeat.
_LEASE_CONFIG = BotoConfig(
    connect_timeout=5,
    read_timeout=10,
    retries={"mode": "standard", "total_max_attempts": 3},
)
# BatchGetItem reads at most 100 keys per request, BatchWriteItem writes at
# most 25 items. Keys and items either returns unprocessed (throttling, or the
# 16 MB response limit) are sent again under the retry.registry_batch profile.
_BATCH_GET_SIZE = 100
_BATCH_WRITE_SIZE = 25
# The backoff's sleep, a name of this module so a test can stub it without
# stubbing every thread's time.sleep.
_sleep = time.sleep

_MISSING_TABLE_CODES = frozenset({"ResourceNotFoundException"})
_ACCESS_CODES = frozenset(
    {
        "AccessDeniedException",
        "UnrecognizedClientException",
        "ExpiredTokenException",
        "KMSAccessDeniedException",
    }
)
_THROTTLING_CODES = frozenset(
    {
        "ThrottlingException",
        "ProvisionedThroughputExceededException",
        "RequestLimitExceeded",
    }
)


def _fence_write_request(**_: Any) -> None:
    """botocore ``before-send`` hook of the registry writes: raise if the run
    lost its write lease (or was stopped) before this attempt goes out. It
    runs in the calling thread, whose context holds the run's fences."""
    check_write_fence()


def fence_registry_writes(client: DynamoDBClient) -> None:
    """Check the write fence before every attempt of ``client``'s registry
    writes (``_FENCED_OPERATIONS``): a ``put_many`` sends a request per 25
    records and re-sends unprocessed items, and botocore retries each, all
    after the caller's one check. First among the ``before-send`` handlers,
    so nothing answers the request before the fence was checked."""
    for operation in _FENCED_OPERATIONS:
        client.meta.events.register_first(
            f"before-send.dynamodb.{operation}", _fence_write_request
        )


class DynamoDBDocStatusStore:
    """DynamoDB-backed implementation of :class:`DocStatusPort`."""

    def __init__(
        self, config: Config, boto_session: boto3.Session | None = None
    ) -> None:
        self.config = config
        self.ddb_config = config.aws.dynamodb
        self.table_name = self.ddb_config.table_name
        self.boto_session = boto_session or config_boto_session(config)
        self._client: DynamoDBClient | None = None
        self._lease_client: DynamoDBClient | None = None

    @property
    def client(self) -> DynamoDBClient:
        if self._client is None:
            client = self.boto_session.client("dynamodb", config=_RETRY_CONFIG)
            if self.ddb_config.create_table_if_missing:
                with self._registry_errors("create the table"):
                    self._ensure_table(client)
            with self._registry_errors("describe the table"):
                self._check_key_schema(client)
            fence_registry_writes(client)
            self._client = client
        return self._client

    @property
    def lease_client(self) -> DynamoDBClient:
        """The client of the lease requests: short timeouts, few retries
        (``_LEASE_CONFIG``). Built after :attr:`client` checked the table."""
        if self._lease_client is None:
            _ = self.client
            self._lease_client = self.boto_session.client(
                "dynamodb", config=_LEASE_CONFIG
            )
        return self._lease_client

    @contextmanager
    def _registry_errors(self, operation: str) -> Iterator[None]:
        """Re-raise AWS errors as :class:`DocStatusRegistryError` with a fix hint."""
        try:
            yield
        except (ClientError, BotoCoreError) as e:
            raise DocStatusRegistryError(
                self._describe_error(operation, e), indexing_hint=_INDEXING_HINT
            ) from e

    def _describe_error(self, operation: str, error: Exception) -> str:
        code = (
            str(error.response.get("Error", {}).get("Code", ""))
            if isinstance(error, ClientError)
            else type(error).__name__
        )
        if code in _MISSING_TABLE_CODES:
            hint = (
                "The table does not exist in this account and region. Create it "
                "(the CDK stack does), point aws.dynamodb.table_name (env "
                "UKR__AWS__DYNAMODB__TABLE_NAME) at the existing table, or set "
                "aws.dynamodb.create_table_if_missing: true."
            )
        elif code in _ACCESS_CODES:
            hint = (
                "Refresh the credentials, or grant the caller dynamodb:Query, "
                "Scan, GetItem, BatchGetItem, PutItem, BatchWriteItem, DeleteItem and "
                "DescribeTable on "
                "the table "
                "(and the use of the table's KMS key, if it has one)."
            )
        elif code in _THROTTLING_CODES:
            hint = (
                "Still throttled after the client's retries. Raise the table's "
                "capacity or switch it to on-demand billing, then re-run."
            )
        else:
            hint = "Check the table and the connection to DynamoDB, then re-run."
        region = self.boto_session.region_name or "unset"
        return (
            f"Doc-status registry: could not {operation} on DynamoDB table "
            f"'{self.table_name}' (region {region}): {error_name(error)}. {hint}"
        )

    def _check_key_schema(self, client: DynamoDBClient) -> None:
        """Raise :class:`DocStatusFormatError` for a table of the earlier
        registry format (keyed by ``doc_id`` alone): its records hold
        per-artifact lineage this release does not read. A missing table is
        left to the first read, which names the fix."""
        try:
            table = client.describe_table(TableName=self.table_name)["Table"]
        except ClientError as e:
            if e.response.get("Error", {}).get("Code") in _MISSING_TABLE_CODES:
                return
            raise
        keys = {k["AttributeName"]: k["KeyType"] for k in table.get("KeySchema", [])}
        if keys != {_PARTITION_KEY: "HASH", _SORT_KEY: "RANGE"}:
            raise DocStatusFormatError(
                f"Doc-status registry: DynamoDB table '{self.table_name}' has "
                f"the key schema {keys} of an earlier release; this release "
                f"keys records by '{_PARTITION_KEY}' (partition) and "
                f"'{_SORT_KEY}' (sort). Point aws.dynamodb.table_name (env "
                "UKR__AWS__DYNAMODB__TABLE_NAME) at a new table, or deploy the CDK "
                "stack's new table.",
                indexing_hint="Then re-run with indexing.reset: true.",
            )

    def _ensure_table(self, client: DynamoDBClient) -> None:
        """Create the doc-status table on first use if it does not exist."""
        try:
            client.describe_table(TableName=self.table_name)
            return
        except ClientError as e:
            if e.response.get("Error", {}).get("Code") != "ResourceNotFoundException":
                raise

        logger.info("Creating DynamoDB doc-status table '%s'", self.table_name)
        client.create_table(
            TableName=self.table_name,
            KeySchema=[
                {"AttributeName": _PARTITION_KEY, "KeyType": "HASH"},
                {"AttributeName": _SORT_KEY, "KeyType": "RANGE"},
            ],
            AttributeDefinitions=[
                {"AttributeName": _PARTITION_KEY, "AttributeType": "S"},
                {"AttributeName": _SORT_KEY, "AttributeType": "S"},
            ],
            BillingMode="PAY_PER_REQUEST",
        )
        client.get_waiter("table_exists").wait(TableName=self.table_name)
        # An abandoned namespace lease expires by itself (a live one is
        # renewed long before this matters; see try_acquire_lease).
        client.update_time_to_live(
            TableName=self.table_name,
            TimeToLiveSpecification={
                "Enabled": True,
                "AttributeName": LEASE_EXPIRY_ATTRIBUTE,
            },
        )

    def get(self, doc_id: str) -> DocStatusRecord | None:
        with self._registry_errors("read a record"):
            response = self.client.get_item(
                TableName=self.table_name, Key=_key(doc_id), ConsistentRead=True
            )
        item = response.get("Item")
        return self._deserialize(item) if item else None

    def get_many(self, doc_ids: Iterable[str]) -> dict[str, DocStatusRecord]:
        """Read the stored ``doc_ids`` with ``BatchGetItem``, 100 keys per call.

        Keys DynamoDB returns as ``UnprocessedKeys`` are re-requested with
        exponential backoff; keys still unprocessed after
        ``retry.registry_batch.max_attempts`` requests raise
        :class:`DocStatusRegistryError` rather than reading as absent (an
        absent record means a new document).
        """
        unique = list(dict.fromkeys(doc_ids))
        records: dict[str, DocStatusRecord] = {}
        for start in range(0, len(unique), _BATCH_GET_SIZE):
            batch = unique[start : start + _BATCH_GET_SIZE]
            for item in self._batch_get(batch):
                record = self._deserialize(item)
                records[record.doc_id] = record
        return records

    def _batch_get(self, keys: list[str]) -> list[dict[str, Any]]:
        # Consistent, as every read here: the end of a run writes back the open
        # attempts it reads right after the commit, and a stale one would turn
        # a committed record into a pending one.
        request: dict[str, Any] = {
            self.table_name: {"Keys": [_key(k) for k in keys], "ConsistentRead": True}
        }
        items: list[dict[str, Any]] = []
        resend = _Resends(self.config.retry.registry_batch)
        while True:
            with self._registry_errors("read records"):
                response = self.client.batch_get_item(RequestItems=request)
            items.extend(response.get("Responses", {}).get(self.table_name, []))
            request = dict(response.get("UnprocessedKeys") or {})
            if not request.get(self.table_name, {}).get("Keys"):
                return items
            if not resend.wait():
                break
        remaining = len(request[self.table_name]["Keys"])
        raise DocStatusRegistryError(
            f"Doc-status registry: DynamoDB table '{self.table_name}' left "
            f"{remaining} of {len(keys)} keys unprocessed after "
            f"{resend.requests} BatchGetItem requests. Raise the table's "
            "capacity or switch it to on-demand billing, then re-run."
        )

    def put(self, record: DocStatusRecord) -> None:
        """Write ``record``; raise ``DataProcessingError`` if it is over 400 KB.

        The record holds the document's text-unit ids (~36 bytes each), so one
        item fits roughly 10,000 of them; a larger document must be split
        into smaller files.
        """
        item = self._sized_item(record)
        with self._registry_errors("write a record"):
            self.client.put_item(TableName=self.table_name, Item=item)

    def put_many(self, records: Iterable[DocStatusRecord]) -> None:
        """Write ``records`` with ``BatchWriteItem``, 25 items per call.

        The last record per ``doc_id`` wins (a batch must not repeat a key).
        Every record is size-checked before the first request, so an
        oversized one (see :meth:`put`) fails the call without writing any.
        Items returned as ``UnprocessedItems`` are re-sent with exponential
        backoff; items still unprocessed after
        ``retry.registry_batch.max_attempts`` requests raise :class:`DocStatusRegistryError`.
        """
        unique = {record.doc_id: record for record in records}
        items = [self._sized_item(record) for record in unique.values()]
        for start in range(0, len(items), _BATCH_WRITE_SIZE):
            self._batch_write(items[start : start + _BATCH_WRITE_SIZE])

    def _batch_write(self, items: list[dict[str, Any]]) -> None:
        request: dict[str, Any] = {
            self.table_name: [{"PutRequest": {"Item": item}} for item in items]
        }
        resend = _Resends(self.config.retry.registry_batch)
        while True:
            with self._registry_errors("write records"):
                response = self.client.batch_write_item(RequestItems=request)
            request = dict(response.get("UnprocessedItems") or {})
            if not request.get(self.table_name):
                return
            if not resend.wait():
                break
        remaining = len(request[self.table_name])
        raise DocStatusRegistryError(
            f"Doc-status registry: DynamoDB table '{self.table_name}' left "
            f"{remaining} of {len(items)} items unprocessed after "
            f"{resend.requests} BatchWriteItem requests. Raise the "
            "table's capacity or switch it to on-demand billing, then re-run."
        )

    def _sized_item(self, record: DocStatusRecord) -> dict[str, Any]:
        item = self._serialize(record)
        size = self._item_size(item)
        if size > _MAX_ITEM_BYTES:
            raise DataProcessingError(
                f"Doc-status record for '{record.file_path or record.doc_id}' "
                f"lists {len(record.text_unit_ids)} text units ({size} bytes), "
                "over the DynamoDB 400 KB item limit: the document has more "
                "chunks than one registry item holds (roughly 10,000). Split "
                "the document into smaller files"
            )
        return item

    def record_fits(self, record: DocStatusRecord) -> bool:
        """Whether ``record`` is within the DynamoDB 400 KB item limit."""
        return self._item_size(self._serialize(record)) <= _MAX_ITEM_BYTES

    @staticmethod
    def _item_size(item: dict[str, Any]) -> int:
        """Item size as DynamoDB counts it: names plus UTF-8 values."""
        size = 0
        for name, cell in item.items():
            size += len(name.encode())
            if "S" in cell:
                size += len(cell["S"].encode())
            elif "SS" in cell:
                size += sum(len(value.encode()) for value in cell["SS"])
            elif "N" in cell:
                size += len(cell["N"])
            else:  # NULL, BOOL
                size += 1
        return size

    def delete(self, doc_id: str) -> None:
        with self._registry_errors("delete a record"):
            self.client.delete_item(TableName=self.table_name, Key=_key(doc_id))

    def _items(self, namespace: str | None, **kwargs: Any) -> Iterator[dict[str, Any]]:
        """The items of ``namespace`` (one paginated Query), or of the whole
        table (a Scan) for ``None``."""
        kwargs["ConsistentRead"] = True
        if namespace is None:
            paginator = self.client.get_paginator("scan")
            pages = paginator.paginate(TableName=self.table_name, **kwargs)
        else:
            names = {
                **kwargs.pop("ExpressionAttributeNames", {}),
                "#ns": _PARTITION_KEY,
            }
            pages = self.client.get_paginator("query").paginate(
                TableName=self.table_name,
                KeyConditionExpression="#ns = :ns",
                ExpressionAttributeNames=names,
                ExpressionAttributeValues={":ns": {"S": namespace}},
                **kwargs,
            )
        for page in pages:
            for item in page.get("Items", []):
                if not item.get(_SORT_KEY, {}).get("S", "").startswith("#"):
                    yield item

    # --- the namespace write lease -------------------------------------------

    @staticmethod
    def _lease_key(namespace: str) -> dict[str, Any]:
        return {_PARTITION_KEY: {"S": namespace}, _SORT_KEY: {"S": _LEASE_KEY}}

    def try_acquire_lease(self, namespace: str, owner: str, seconds: float) -> bool:
        """A conditional put: it succeeds only when no lease is held, the held
        one expired, or ``owner`` holds it."""
        now = time.time()
        with self._registry_errors("take the namespace lease"):
            try:
                self.lease_client.put_item(
                    TableName=self.table_name,
                    Item={
                        **self._lease_key(namespace),
                        "lease_owner": {"S": owner},
                        LEASE_EXPIRY_ATTRIBUTE: {"N": f"{now + seconds:.3f}"},
                    },
                    ConditionExpression=(
                        "attribute_not_exists(#id) OR #expiry < :now "
                        "OR #owner = :owner"
                    ),
                    ExpressionAttributeNames={
                        "#id": _SORT_KEY,
                        "#expiry": LEASE_EXPIRY_ATTRIBUTE,
                        "#owner": "lease_owner",
                    },
                    ExpressionAttributeValues={
                        ":now": {"N": f"{now:.3f}"},
                        ":owner": {"S": owner},
                    },
                )
            except ClientError as e:
                code = e.response.get("Error", {}).get("Code")
                if code == "ConditionalCheckFailedException":
                    return False
                raise
        return True

    def lease_holder(self, namespace: str) -> tuple[str, float] | None:
        with self._registry_errors("read the namespace lease"):
            item = self.lease_client.get_item(
                TableName=self.table_name,
                Key=self._lease_key(namespace),
                ConsistentRead=True,
            ).get("Item")
        if not item:
            return None
        return (
            item.get("lease_owner", {}).get("S", ""),
            float(item.get(LEASE_EXPIRY_ATTRIBUTE, {}).get("N", "0")),
        )

    def release_lease(self, namespace: str, owner: str) -> None:
        with self._registry_errors("release the namespace lease"):
            try:
                self.lease_client.delete_item(
                    TableName=self.table_name,
                    Key=self._lease_key(namespace),
                    ConditionExpression="#owner = :owner",
                    ExpressionAttributeNames={"#owner": "lease_owner"},
                    ExpressionAttributeValues={":owner": {"S": owner}},
                )
            except ClientError as e:
                code = e.response.get("Error", {}).get("Code")
                if code != "ConditionalCheckFailedException":
                    raise

    # --- the extraction settings of a scope's last commit ---------------------

    @staticmethod
    def _settings_key(scope: str) -> dict[str, Any]:
        return {
            _PARTITION_KEY: {"S": scope_namespace(scope) or scope},
            _SORT_KEY: {"S": f"{_SETTINGS_KEY_PREFIX}{scope}"},
        }

    def get_extraction_settings(
        self, scope: str
    ) -> tuple[str, ExtractionSettings] | None:
        with self._registry_errors("read the extraction settings"):
            item = self.client.get_item(
                TableName=self.table_name,
                Key=self._settings_key(scope),
                ConsistentRead=True,
            ).get("Item")
        if not item:
            return None
        return (
            item["extraction_fingerprint"]["S"],
            ExtractionSettings.model_validate_json(item["extraction_settings"]["S"]),
        )

    def put_extraction_settings(
        self, scope: str, fingerprint: str, settings: ExtractionSettings
    ) -> None:
        with self._registry_errors("record the extraction settings"):
            self.client.put_item(
                TableName=self.table_name,
                Item={
                    **self._settings_key(scope),
                    "extraction_fingerprint": {"S": fingerprint},
                    "extraction_settings": {"S": settings.model_dump_json()},
                },
            )

    # --- the schema annotations the stores hold, per namespace ----------------

    @staticmethod
    def _annotations_key(namespace: str) -> dict[str, Any]:
        return {
            _PARTITION_KEY: {"S": namespace},
            _SORT_KEY: {"S": _ANNOTATIONS_KEY},
        }

    def get_annotation_digest(self, namespace: str) -> str | None:
        with self._registry_errors("read the annotation digest"):
            item = self.client.get_item(
                TableName=self.table_name,
                Key=self._annotations_key(namespace),
                ConsistentRead=True,
            ).get("Item")
        return item["annotation_digest"]["S"] if item else None

    def put_annotation_digest(self, namespace: str, digest: str) -> None:
        with self._registry_errors("record the annotation digest"):
            self.client.put_item(
                TableName=self.table_name,
                Item={
                    **self._annotations_key(namespace),
                    "annotation_digest": {"S": digest},
                },
            )

    def list_namespace(self, namespace: str) -> list[DocStatusRecord]:
        with self._registry_errors("query the records"):
            return [self._deserialize(item) for item in self._items(namespace)]

    def _stored_states(self, namespace: str | None) -> dict[str, StoredDocument]:
        """The records of ``namespace`` (every namespace for ``None``) as the
        delta rule reads them, projected: ``diff`` needs no text units."""
        states: dict[str, StoredDocument] = {}
        for item in self._items(
            namespace,
            # Attribute-name placeholders keep the projection clear of
            # DynamoDB reserved words.
            ProjectionExpression="#id, #hash, #scope, #status, #extraction",
            ExpressionAttributeNames={
                "#id": _SORT_KEY,
                "#hash": "content_hash",
                "#extraction": "extraction_fingerprint",
                "#scope": _SCOPE_ATTRIBUTE,
                "#status": "status",
            },
        ):
            doc_id = item.get(_SORT_KEY, {}).get("S")
            if doc_id is not None:
                states[doc_id] = StoredDocument(
                    item.get("content_hash", {}).get("S", ""),
                    item.get(_SCOPE_ATTRIBUTE, {}).get("S"),
                    item.get("status", {}).get("S"),
                    item.get("extraction_fingerprint", {}).get("S"),
                )
        return states

    def diff(
        self,
        incoming: dict[str, str],
        scope: str | None = None,
        extraction_fingerprint: str | None = None,
    ) -> DocumentDelta:
        """Classify ``{doc_id: content_hash}`` against persisted state.

        With ``scope``, only the scope's namespace is queried; the partition
        is ``DocumentDelta.classify``, as for every registry.
        """
        namespace = scope_namespace(scope) if scope is not None else None
        operation = "scan the records" if namespace is None else "query the records"
        with self._registry_errors(operation):
            stored = self._stored_states(namespace)
        return DocumentDelta.classify(incoming, stored, scope, extraction_fingerprint)

    @staticmethod
    def _serialize(record: DocStatusRecord) -> dict[str, Any]:
        """Convert a record into a DynamoDB item (low-level attribute format)."""
        item: dict[str, Any] = {
            _PARTITION_KEY: {"S": doc_id_namespace(record.doc_id)},
            _SORT_KEY: {"S": record.doc_id},
            "content_hash": {"S": record.content_hash},
            "status": {"S": record.status.value},
            "suffix": {"S": record.suffix},
            _SCOPE_ATTRIBUTE: (
                {"S": record.scope} if record.scope is not None else {"NULL": True}
            ),
            "text_unit_ids": (
                {"SS": record.text_unit_ids} if record.text_unit_ids else {"NULL": True}
            ),
        }
        # Optional scalar string attributes.
        for attr in (
            "file_path",
            "error_info",
            "attempted_hash",
            "extraction_fingerprint",
            "report_settings_fingerprint",
            "source_digest",
            "written_by",
            "created_at",
            "updated_at",
        ):
            value = getattr(record, attr)
            item[attr] = {"S": value} if value is not None else {"NULL": True}
        item["failure_count"] = {"N": str(record.failure_count)}
        item["retry_count"] = {"N": str(record.retry_count)}
        item["attempt_count"] = {"N": str(record.attempt_count)}
        item["crash_batch"] = {"N": str(record.crash_batch)}
        item["attempt_batch"] = (
            {"N": str(record.attempt_batch)}
            if record.attempt_batch is not None
            else {"NULL": True}
        )
        item["removing"] = {"BOOL": record.removing}
        return item

    @staticmethod
    def _deserialize(item: dict[str, Any]) -> DocStatusRecord:
        def _str(attr: str) -> str | None:
            cell = item.get(attr)
            return cell["S"] if cell and "S" in cell else None

        def _str_set(attr: str) -> list[str]:
            cell = item.get(attr)
            # A string set has no order: sort it so a record reads back the
            # same on every scan (and compares equal to its written copy).
            return sorted(cell["SS"]) if cell and "SS" in cell else []

        def _int(attr: str) -> int:
            cell = item.get(attr)
            return int(cell["N"]) if cell and "N" in cell else 0

        return DocStatusRecord(
            doc_id=item[_SORT_KEY]["S"],
            content_hash=item["content_hash"]["S"],
            status=item["status"]["S"],
            suffix=namespace_suffix(_str("suffix")),
            scope=_str(_SCOPE_ATTRIBUTE),
            file_path=_str("file_path"),
            text_unit_ids=_str_set("text_unit_ids"),
            error_info=_str("error_info"),
            extraction_fingerprint=_str("extraction_fingerprint"),
            report_settings_fingerprint=_str("report_settings_fingerprint"),
            source_digest=_str("source_digest"),
            failure_count=_int("failure_count"),
            retry_count=_int("retry_count"),
            attempt_count=_int("attempt_count"),
            attempted_hash=_str("attempted_hash"),
            crash_batch=_int("crash_batch"),
            written_by=_str("written_by"),
            attempt_batch=_int("attempt_batch") or None,
            # Absent on a record of an earlier release.
            removing=item.get("removing", {}).get("BOOL", False),
            created_at=_str("created_at"),
            updated_at=_str("updated_at"),
        )


class _Resends:
    """The resends of one batch's unprocessed keys or items under
    ``policy`` (``retry.registry_batch``): its attempts and budget."""

    def __init__(self, policy: RetryPolicy) -> None:
        self.policy = policy
        self.requests = 1
        self._started_at = time.monotonic()

    def wait(self) -> bool:
        """Wait before the next request; False when none is left."""
        delay = retry_wait(self.policy, self.requests, self._started_at)
        if delay is None:
            return False
        _sleep(delay)
        self.requests += 1
        return True


def _key(doc_id: str) -> dict[str, Any]:
    """The item key of ``doc_id``: its namespace and itself."""
    return {
        _PARTITION_KEY: {"S": doc_id_namespace(doc_id)},
        _SORT_KEY: {"S": doc_id},
    }
