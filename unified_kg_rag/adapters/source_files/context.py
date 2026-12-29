# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0
"""What every source registry shares: the context a loader is given and the
kind -> loader registry (a source names invalid settings with
:func:`unified_kg_rag.shared.utils.validation.format_validation_errors`).

The schema-source registry (:mod:`.schema_sources.registry`) and the
seed-source registry (:mod:`.seed_sources.registry`) build on these and keep
their own public names, docstrings and messages.
"""

from __future__ import annotations

import threading
from collections.abc import Callable
from typing import TYPE_CHECKING, Any, Generic, Protocol, TypeVar

from unified_kg_rag.domain.models.config import Config

from .locations import redact_location

if TYPE_CHECKING:
    import boto3


# The form a source kind takes (SchemaSourceConfig.kind, SeedGraphConfig.kind).
class _Located(Protocol):
    @property
    def path(self) -> str | None: ...


SourceT = TypeVar("SourceT", bound=_Located)
LoaderT = TypeVar("LoaderT", bound=Callable[..., Any])


def _config_session(config: Config) -> boto3.Session:
    # Imported on use: a loader of local files loads no AWS adapter.
    from unified_kg_rag.adapters.aws.session import config_boto_session

    return config_boto_session(config)


class SourceContextBase(Generic[SourceT]):
    """What a loader of any source kind is given: its settings, the run's
    config and the run's AWS session, built on first use; a
    :class:`.locations.SourceClientProvider`, so the shared location readers
    read its S3 objects.

    Attributes:
        source: The source's settings. Never log ``path`` as is
            (:attr:`location` is the printable form) or a secret.
        config: The run's config.
    """

    def __init__(
        self,
        source: SourceT,
        config: Config,
        *,
        session_factory: Callable[[], boto3.Session] | None = None,
    ) -> None:
        """``session_factory`` builds the AWS session, once, on the first
        :meth:`boto_session` (by default from ``aws.profile_name`` and
        ``aws.region_name``), so a loader that makes no AWS call builds
        none."""
        self.source = source
        self.config = config
        self._session_factory = session_factory or (lambda: _config_session(config))
        self._session: boto3.Session | None = None
        self._lock = threading.Lock()

    @property
    def location(self) -> str:
        """``source.path`` as logs and errors may show it
        (:func:`redact_location`)."""
        return redact_location(self.source.path)

    def boto_session(self) -> boto3.Session:
        """The run's AWS session, built on the first call."""
        with self._lock:
            if self._session is None:
                self._session = self._session_factory()
            return self._session

    def client(self, service_name: str, **kwargs: Any) -> Any:
        """A client of the run's session in the region the config sends
        ``service_name`` to: ``aws.bedrock.region_name`` for the Bedrock
        services (when set), ``aws.region_name`` for every other one."""
        region = (
            self.config.aws.bedrock_region
            if service_name.startswith("bedrock")
            else self.config.aws.region_name
        )
        kwargs.setdefault("region_name", region)
        # Any: the service name is only known at run time.
        session: Any = self.boto_session()
        return session.client(service_name, **kwargs)
