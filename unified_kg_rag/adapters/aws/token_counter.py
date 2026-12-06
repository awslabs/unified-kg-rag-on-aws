# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0
from __future__ import annotations

import threading
import weakref
from functools import lru_cache
from typing import Any

from unified_kg_rag.adapters.llm.token_estimate import (
    budget_token_count,
    truncate_to_count,
)
from unified_kg_rag.shared import get_logger

logger = get_logger(__name__)

# Bedrock error codes meaning "this model/operation will never accept
# CountTokens" (no IAM permission, unknown operation on an old endpoint, unknown
# model). Throttling, 5xx, model-not-ready and timeouts are transient and
# deliberately absent: they must not permanently disable the API for a model.
_UNSUPPORTED_ERROR_CODES: frozenset[str] = frozenset(
    {
        "AccessDeniedException",
        "UnknownOperationException",
        "ResourceNotFoundException",
    }
)

# ``ValidationException`` is ambiguous: Bedrock returns it both for a model that
# does not support CountTokens and for a bad *input* (e.g. a blank text block).
# Only the former is permanent, so it is recognised by its message; any other
# ValidationException fails just the current call.
_VALIDATION_UNSUPPORTED_MARKERS: tuple[str, ...] = (
    "doesn't support",
    "does not support",
    "not supported",
    "unsupported",
)

# Of those, the codes that say something of the client's credentials or
# region, not of the model: a denial is the role's (another profile may
# hold bedrock:CountTokens), a missing resource the region's or the
# profile's. They turn the API off for that client only.
_CLIENT_SCOPED_ERROR_CODES: frozenset[str] = frozenset(
    {"AccessDeniedException", "ResourceNotFoundException"}
)

# Negative caches of model ids whose CountTokens call failed with a
# non-transient error. ``lru_cache`` does not memoize exceptions, so without
# them every count for such a model paid a failing network round trip.
# Process-wide for an error of the model or the SDK (no client counts it);
# per client for one of its credentials or region (_CLIENT_SCOPED_ERROR_CODES).
_unsupported_model_ids: set[str] = set()
_unsupported_by_client: weakref.WeakKeyDictionary[Any, set[str]] = (
    weakref.WeakKeyDictionary()
)
_unsupported_lock = threading.Lock()


def is_count_tokens_unsupported_error(error: BaseException) -> bool:
    """Whether a CountTokens failure means the model will never support it.

    Client-side request-shape errors and a client lacking the operation
    (botocore too old) are deterministic too, so they count as unsupported. A
    ``ValidationException`` counts only when its message says the model or
    operation is unsupported; otherwise it is an input problem for that call.
    """
    # Only a Bedrock call raises these, so botocore is already loaded here.
    from botocore.exceptions import ClientError, ParamValidationError

    if isinstance(error, ClientError):
        err = error.response.get("Error", {})
        code = str(err.get("Code", ""))
        if code == "ValidationException":
            message = str(err.get("Message", "")).lower()
            return any(marker in message for marker in _VALIDATION_UNSUPPORTED_MARKERS)
        return code in _UNSUPPORTED_ERROR_CODES
    return isinstance(error, (ParamValidationError, AttributeError))


def _is_client_scoped(error: BaseException) -> bool:
    """Whether a CountTokens failure is the client's (its credentials or
    region), not the model's."""
    from botocore.exceptions import ClientError

    return (
        isinstance(error, ClientError)
        and str(error.response.get("Error", {}).get("Code", ""))
        in _CLIENT_SCOPED_ERROR_CODES
    )


def _client_marks(client: Any) -> set[str] | None:
    """The model ids ``client`` was refused CountTokens for (None for a
    client that cannot be weakly referenced: nothing is recorded for it)."""
    try:
        return _unsupported_by_client.get(client)
    except TypeError:
        return None


def is_count_tokens_known_unsupported(model_id: str, client: Any = None) -> bool:
    """Whether ``model_id`` is known to reject CountTokens, for any client
    or (given) for ``client``."""
    with _unsupported_lock:
        if model_id in _unsupported_model_ids:
            return True
        marks = None if client is None else _client_marks(client)
        return marks is not None and model_id in marks


def mark_count_tokens_unsupported(
    model_id: str, reason: object, client: Any = None
) -> None:
    """Record that ``model_id`` rejects CountTokens, process-wide or (given)
    for ``client``; logs only the first time."""
    with _unsupported_lock:
        if client is None:
            if model_id in _unsupported_model_ids:
                return
            _unsupported_model_ids.add(model_id)
        else:
            try:
                marks = _unsupported_by_client.setdefault(client, set())
            except TypeError:
                return
            if model_id in marks:
                return
            marks.add(model_id)
    # nosemgrep: python.lang.security.audit.logging.logger-credential-leak.python-logger-credential-disclosure - LLM token counts, not credentials
    logger.info(
        "Bedrock count_tokens is unsupported for model '%s' (%s); using the "
        "script-aware estimate for the rest of this process%s.",
        model_id,
        reason,
        "" if client is None else " with these credentials and region",
    )


class BedrockTokenCounter:
    """Token counter using the Bedrock count_tokens API for accurate token measurement.

    The Bedrock ``count_tokens`` API is the single source of truth. If a call
    fails (e.g. transient error or a model that does not support the API), it
    degrades to a script-aware estimate purely to keep the pipeline running — no
    third-party tokenizer is used, so counting stays consistent with the model.

    A non-transient failure (see ``is_count_tokens_unsupported_error``) marks the
    model unsupported, so later counts skip the API entirely: process-wide
    for a failure of the model or the SDK, for this client only for a denial
    or a missing resource (its credentials' or region's: a counter with
    another client still calls the API).
    Callers that already know the model cannot be counted (embedding and rerank
    models do not accept the Converse input this counter sends) pass
    ``api_supported=False`` and may pass ``client=None``.

    ``estimate_multiplier`` scales the local estimate for a model whose
    tokenizer counts more tokens than the one the estimate is calibrated to
    (``LanguageModelInfo.token_estimate_multiplier``), and ``tokenizer``
    (``LanguageModelInfo.tokenizer``) floors it at the text's language's
    measured rate (``token_estimate.budget_token_count``); API counts are
    exact and never scaled.
    """

    def __init__(
        self,
        model_id: str,
        client: Any,
        cache_maxsize: int = 1024,
        *,
        api_supported: bool = True,
        estimate_multiplier: float = 1.0,
        tokenizer: str | None = None,
    ) -> None:
        self.model_id = model_id
        self._client = client
        self._api_supported = api_supported and client is not None
        self._estimate_multiplier = estimate_multiplier
        self._tokenizer = tokenizer

        @lru_cache(maxsize=cache_maxsize)
        def _cached_count(text: str) -> int:
            return self._call_bedrock_count_tokens(text)

        # The estimate tells the text's language for its rate: counted once
        # per text, as a budget counts a section more than once.
        @lru_cache(maxsize=cache_maxsize)
        def _cached_estimate(text: str) -> int:
            return budget_token_count(text, self._tokenizer, self._estimate_multiplier)

        self._cached_count = _cached_count
        self._cached_estimate = _cached_estimate

    @property
    def counts_via_api(self) -> bool:
        """Whether a count is a CountTokens round trip (not a local estimate).

        False from the start for a counter built without API support, and once
        the model is known to reject CountTokens.
        """
        return self._api_supported and not is_count_tokens_known_unsupported(
            self.model_id, self._client
        )

    def count_tokens(self, text: str) -> int:
        """Count tokens via the Bedrock count_tokens API (LRU-cached).

        Degrades to the script-aware estimate if the API call fails, so the
        pipeline never crashes on an unsupported model or transient error. Once
        the model is known to be unsupported, the API is no longer called.
        """
        if not text:
            return 0
        # Converse rejects blank text blocks with a ValidationException; never
        # send one (it would also be indistinguishable from a model rejection).
        if not text.strip():
            return self._estimate(text)
        if not self.counts_via_api:
            return self._estimate(text)
        try:
            return self._cached_count(text)
        except Exception as e:  # noqa: BLE001 - the count falls back to the estimate
            if is_count_tokens_unsupported_error(e):
                mark_count_tokens_unsupported(
                    self.model_id, e, self._client if _is_client_scoped(e) else None
                )
                return self._estimate(text)
            # nosemgrep: python.lang.security.audit.logging.logger-credential-leak.python-logger-credential-disclosure - LLM token counts, not credentials
            logger.debug(
                "Bedrock count_tokens failed for model '%s': %s. Degrading to "
                "script-aware estimate.",
                self.model_id,
                e,
            )
            return self._estimate(text)

    def _estimate(self, text: str) -> int:
        return int(self._cached_estimate(text))

    def truncate_to_token_limit(self, text: str, max_tokens: int) -> tuple[str, int]:
        """The longest prefix of ``text`` that :meth:`count_tokens` puts
        within ``max_tokens`` (``token_estimate.truncate_to_count``), and
        its count. The ratio search before this returned text over the
        limit for mixed-script text (the estimate's rate changes with the
        prefix's script).

        Returns:
            A tuple of (truncated_text, final_token_count).
        """
        if not text:
            return text, 0
        truncated = truncate_to_count(text, max_tokens, self.count_tokens)
        return truncated, self.count_tokens(truncated)

    def _call_bedrock_count_tokens(self, text: str) -> int:
        # The request nests the payload under `input` and the response returns
        # `inputTokens`. A top-level `converse=` raises ParamValidationError and
        # `totalTokens` raises KeyError — both were silently swallowed by the
        # estimate fallback, so every count degraded rather than failing loudly.
        response = self._client.count_tokens(
            modelId=self.model_id,
            input={
                "converse": {
                    "messages": [
                        {
                            "role": "user",
                            "content": [{"text": text}],
                        }
                    ]
                }
            },
        )
        return int(response["inputTokens"])
