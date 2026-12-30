# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0
"""The Settings page's server side: the config file, validated as a run
loads it, diffed before it is written, secrets never shown or written.

Secrets are the ``SecretStr`` fields of :class:`Config` (found from its JSON
schema: ``format: password``). Every response masks them; a file or an edit
that sets one is refused, naming the ``UKR__`` environment variable that
should hold it instead, so the console never writes a credential to disk.
"""

from __future__ import annotations

import copy
import difflib
import functools
import hashlib
import importlib.util
import io
import os
from collections.abc import Iterator, Mapping
from pathlib import Path
from typing import Any

import yaml

from unified_kg_rag.application.config import (
    AWS_ENV_FALLBACKS,
    ConfigLoader,
    env_var,
    environment_keys,
    yaml_error_text,
)
from unified_kg_rag.domain.models import Config, Methodology
from unified_kg_rag.domain.models.config import (
    REMOVED_KEYS,
    removed_key_warning,
    removed_keys,
    unknown_key_note,
    unknown_keys,
)
from unified_kg_rag.shared import get_logger
from unified_kg_rag.shared.exceptions import ConfigurationError, InvalidArgumentError
from unified_kg_rag.shared.utils.files import atomic_write_text

logger = get_logger(__name__)

MASK = "********"
# The tracing variables the observability panel reports as set or not.
TRACING_VARIABLES = (
    "LANGFUSE_HOST",
    "LANGFUSE_BASE_URL",
    "LANGFUSE_PUBLIC_KEY",
    "LANGFUSE_SECRET_KEY",
    "PHOENIX_COLLECTOR_ENDPOINT",
    "PHOENIX_API_KEY",
    "OTEL_EXPORTER_OTLP_ENDPOINT",
    "OTEL_EXPORTER_OTLP_TRACES_ENDPOINT",
    "OTEL_EXPORTER_OTLP_HEADERS",
    "OTEL_EXPORTER_OTLP_PROTOCOL",
    "OTEL_SERVICE_NAME",
    "OTEL_SDK_DISABLED",
)


# The keys that name where a provider sends its requests (and with them the
# credentials the environment holds for it: an API key, a store password,
# signed AWS requests). Changing one is confirmed on Save.
ENDPOINT_KEYS = frozenset({"base_url", "endpoint", "host", "port", "url"})
ENDPOINT_SECTIONS = ("providers", "aws")


class EndpointNotConfirmed(InvalidArgumentError):
    """A save that changes a provider endpoint without confirming it."""

    def __init__(self, paths: list[str]) -> None:
        super().__init__(
            "the change sends requests to another address ("
            + ", ".join(paths)
            + "), with the credentials the environment holds for it: confirm "
            "the endpoints to save it"
        )
        self.paths = paths


# A config key whose last segment is one of these, or ends in ``_`` and one,
# names a file or directory on this machine: the directories the console
# serves (evaluation.outputs_directory, graph.visualization.outputs_directory)
# and the files and directories its jobs read and write (the SQLite stores,
# the log file, schema and seed graph files, the parsing directories).
# Changing one opens another path to the page. Confirmed on Save.
PATH_KEY_WORDS = ("path", "directory")


class DirectoriesNotConfirmed(InvalidArgumentError):
    """A save that moves a file or directory the console or its jobs use
    without confirming it."""

    def __init__(self, paths: list[str]) -> None:
        super().__init__(
            "the change moves a file or directory the console serves or its "
            "jobs read and write ("
            + ", ".join(paths)
            + "): it opens that path to anyone with this console's address; "
            "confirm the paths to save it"
        )
        self.paths = paths


def _flat(data: Any, prefix: str = "") -> dict[str, Any]:
    if not isinstance(data, dict):
        return {prefix: data}
    flat: dict[str, Any] = {}
    for key, value in data.items():
        path = f"{prefix}.{key}" if prefix else str(key)
        flat.update(_flat(value, path) if isinstance(value, dict) else {path: value})
    return flat


def endpoint_changes(old: dict[str, Any], new: dict[str, Any]) -> list[dict[str, Any]]:
    """The provider endpoints ``new`` changes from ``old``: where requests,
    and the credentials sent with them, would go."""
    before, after = _flat(old), _flat(new)
    changes = []
    for path in sorted(set(before) | set(after)):
        if path.split(".")[0] not in ENDPOINT_SECTIONS:
            continue
        if path.rsplit(".", 1)[-1] not in ENDPOINT_KEYS:
            continue
        if before.get(path) != after.get(path):
            changes.append(
                {"path": path, "from": before.get(path), "to": after.get(path)}
            )
    return changes


def _changed_environment_keys(
    old: dict[str, Any], new: dict[str, Any], *, fallbacks: bool
) -> list[dict[str, str]]:
    """The keys ``new`` changes from ``old`` that an environment variable
    sets once ``new`` is written (:func:`environment_keys`): those of the
    variables that only fill a key the file leaves unset
    (``AWS_ENV_FALLBACKS``) with ``fallbacks``, else the others'."""
    before, after = _flat(old), _flat(new)
    changed = [
        p for p in sorted(set(before) | set(after)) if before.get(p) != after.get(p)
    ]
    return [
        {"path": path, "variable": variable}
        for path, variable in sorted(environment_keys(new).items())
        if (variable in AWS_ENV_FALLBACKS) is fallbacks
        and any(
            c == path or c.startswith(f"{path}.") or path.startswith(f"{c}.")
            for c in changed
        )
    ]


def environment_overrides(
    old: dict[str, Any], new: dict[str, Any]
) -> list[dict[str, str]]:
    """The keys ``new`` changes from ``old`` that an environment variable
    sets over the file: the variable's value stays in force, so the change
    has no effect while it is set."""
    return _changed_environment_keys(old, new, fallbacks=False)


def environment_fills(old: dict[str, Any], new: dict[str, Any]) -> list[dict[str, str]]:
    """The keys ``new`` removes that a variable filling an unset key
    (``AWS_REGION``, ``AWS_PROFILE``) then sets: the change takes effect,
    the value in force becoming the variable's rather than the default."""
    return _changed_environment_keys(old, new, fallbacks=True)


def directory_changes(old: dict[str, Any], new: dict[str, Any]) -> list[dict[str, Any]]:
    """The files and directories (:func:`path_keys`) ``new`` moves from
    ``old``."""
    before: dict[str, Any] = {}
    after: dict[str, Any] = {}
    for pattern in path_keys():
        before.update((".".join(p), v) for p, v in _matches(old, pattern))
        after.update((".".join(p), v) for p, v in _matches(new, pattern))
    return [
        {"path": path, "from": before.get(path), "to": after.get(path)}
        for path in sorted(set(before) | set(after))
        if before.get(path) != after.get(path)
    ]


class SecretRefused(InvalidArgumentError):
    """A config file or edit sets a secret: not written, not shown."""


def schema() -> dict[str, Any]:
    """The JSON schema of :class:`Config`: types, defaults and each field's
    description, which the page shows as help."""
    return Config.model_json_schema()


def _resolve(schema_doc: dict[str, Any], node: dict[str, Any]) -> dict[str, Any]:
    ref = node.get("$ref")
    if isinstance(ref, str) and ref.startswith("#/$defs/"):
        return dict(schema_doc["$defs"][ref.removeprefix("#/$defs/")])
    return node


def _secret_paths(
    schema_doc: dict[str, Any],
    node: dict[str, Any],
    prefix: tuple[str, ...],
    depth: int = 0,
) -> Iterator[tuple[str, ...]]:
    node = _resolve(schema_doc, node)
    if depth > 12:
        return
    if node.get("format") == "password":
        yield prefix
        return
    for option in node.get("anyOf") or node.get("allOf") or []:
        yield from _secret_paths(schema_doc, option, prefix, depth + 1)
    for name, child in (node.get("properties") or {}).items():
        yield from _secret_paths(schema_doc, child, (*prefix, name), depth + 1)
    if isinstance(node.get("items"), dict):
        yield from _secret_paths(schema_doc, node["items"], (*prefix, "*"), depth + 1)
    if isinstance(node.get("additionalProperties"), dict):
        yield from _secret_paths(
            schema_doc, node["additionalProperties"], (*prefix, "*"), depth + 1
        )


def _is_path_key(name: str) -> bool:
    return any(name == w or name.endswith(f"_{w}") for w in PATH_KEY_WORDS)


def _takes_text(schema_doc: dict[str, Any], node: dict[str, Any]) -> bool:
    node = _resolve(schema_doc, node)
    return node.get("type") == "string" or any(
        _takes_text(schema_doc, option) for option in node.get("anyOf") or []
    )


def _path_keys(
    schema_doc: dict[str, Any],
    node: dict[str, Any],
    prefix: tuple[str, ...],
    depth: int = 0,
) -> Iterator[tuple[str, ...]]:
    node = _resolve(schema_doc, node)
    if depth > 12:
        return
    for option in node.get("anyOf") or node.get("allOf") or []:
        yield from _path_keys(schema_doc, option, prefix, depth + 1)
    for name, child in (node.get("properties") or {}).items():
        if _is_path_key(name) and _takes_text(schema_doc, child):
            yield (*prefix, name)
        else:
            yield from _path_keys(schema_doc, child, (*prefix, name), depth + 1)
    if isinstance(node.get("items"), dict):
        yield from _path_keys(schema_doc, node["items"], (*prefix, "*"), depth + 1)
    if isinstance(node.get("additionalProperties"), dict):
        yield from _path_keys(
            schema_doc, node["additionalProperties"], (*prefix, "*"), depth + 1
        )


@functools.cache
def path_keys() -> tuple[tuple[str, ...], ...]:
    """The paths of every config key that names a file or directory
    (``PATH_KEY_WORDS``; ``*`` for a list item or map key), from the
    schema, so a new one is confirmed on Save without a list to keep."""
    doc = schema()
    return tuple(sorted(set(_path_keys(doc, doc, ()))))


def secret_paths() -> list[tuple[str, ...]]:
    """The paths of every secret field (``*`` for a list item or map key)."""
    doc = schema()
    return sorted(set(_secret_paths(doc, doc, ())))


def _matches(
    data: Any, pattern: tuple[str, ...], at: tuple[str, ...] = ()
) -> Iterator[tuple[tuple[str, ...], Any]]:
    """The values of ``data`` at ``pattern`` (``*`` matches any key/index)."""
    if not pattern:
        yield at, data
        return
    head, rest = pattern[0], pattern[1:]
    if isinstance(data, dict):
        keys = list(data) if head == "*" else [head] if head in data else []
        for key in keys:
            yield from _matches(data[key], rest, (*at, str(key)))
    elif isinstance(data, list) and head == "*":
        for index, item in enumerate(data):
            yield from _matches(item, rest, (*at, str(index)))


def set_secrets(data: Any) -> list[str]:
    """The dotted paths of the secrets ``data`` (a config mapping) sets."""
    found = []
    for pattern in secret_paths():
        for path, value in _matches(data, pattern):
            if value not in (None, ""):
                found.append(".".join(path))
    return sorted(found)


def masked(data: Any) -> Any:
    """``data`` with every secret replaced by :data:`MASK`."""
    if not isinstance(data, dict):
        return data
    result: Any = copy.deepcopy(data)
    for pattern in secret_paths():
        for path, value in list(_matches(result, pattern)):
            if value in (None, ""):
                continue
            target = result
            for key in path[:-1]:
                target = target[int(key)] if isinstance(target, list) else target[key]
            last = path[-1]
            if isinstance(target, list):
                target[int(last)] = MASK
            else:
                target[last] = MASK
    return result


def _secret_error(paths: list[str]) -> SecretRefused:
    variables = ", ".join(f"{p} ({env_var(p)})" for p in paths)
    return SecretRefused(
        f"the config sets a secret: {variables}. The console does not show or "
        "write secrets: remove it from the file and set the environment "
        "variable instead, then restart the console"
    )


def digest(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def parse(text: str) -> dict[str, Any]:
    """The mapping ``text`` holds.

    Raises:
        InvalidArgumentError: Not YAML, or not a mapping.
    """
    try:
        data = yaml.safe_load(io.StringIO(text)) if text.strip() else {}
    except yaml.YAMLError as e:
        raise InvalidArgumentError(f"not valid YAML: {yaml_error_text(e)}") from e
    if data is None:
        return {}
    if not isinstance(data, dict):
        raise InvalidArgumentError("the config file must hold a mapping")
    return data


def _load(
    data: dict[str, Any],
    config_path: Path | None,
    flags: Mapping[str, Any] | None,
    allow_unknown_keys: bool,
) -> Config:
    """``data`` loaded as the file at ``config_path`` would be (relative
    paths resolve against its directory), with the same layers, checks and
    errors as a run: a loader whose file read returns ``data``, under
    ``flags`` and ``allow_unknown_keys`` (the console's own flags). It logs
    no setting nothing reads: the page lists its own warnings
    (:func:`validate`), and the console logs those of the config it runs
    with when it loads it."""

    class _DataLoader(ConfigLoader):
        @staticmethod
        def _read_file(config_path: Path) -> dict[str, Any]:  # noqa: ARG004
            return data

    # Without a path the base loader reads no file: name one in the working
    # directory, as a run without --config-path resolves against it.
    return _DataLoader(
        config_path or Path("console-config.yaml"),
        allow_unknown_keys=allow_unknown_keys,
        warn_ineffective=False,
        flags=flags,
    ).load_config()


def validate(
    data: dict[str, Any],
    config_path: Path | None,
    flags: Mapping[str, Any] | None = None,
    allow_unknown_keys: bool = False,
) -> dict[str, Any]:
    """Whether ``data`` loads as a run would load it (unknown keys and the
    ``UKR__`` environment included), with the errors and warnings; the
    settings nothing reads are judged under ``flags`` (the console's own: a
    ``base_url`` under ``--backend local`` is read), as the CLIs judge them.

    The removed keys it sets (ignored) are listed apart
    (:func:`removed_key_notes`)."""
    errors: list[str] = []
    warnings: list[str] = []
    unknown = unknown_keys(data, Config)
    try:
        config = _load(data, config_path, flags, allow_unknown_keys)
    except ConfigurationError as e:
        errors.append(str(e))
    else:
        warnings.extend(
            f"Unknown config key '{p}'{unknown_key_note(p, Config)} is ignored"
            for p in unknown
        )
        warnings.extend(
            f"'{p}' is ignored: its provider is not the one selected"
            for p in config.inactive_provider_settings()
        )
        warnings.extend(config.ineffective_settings())
    return {
        "valid": not errors,
        "errors": errors,
        "warnings": warnings,
        "unknown_keys": unknown,
        "removed_keys": removed_key_notes(data),
    }


def removed_key_notes(data: dict[str, Any]) -> list[dict[str, str]]:
    """The removed keys ``data`` sets, each with the warning the loader logs
    (``message``) and its reason's id, so the page words them in its
    language."""
    return [
        {
            "key": path,
            "reason": REMOVED_KEYS[path],
            "reason_id": removed_reason_id(path),
            "message": removed_key_warning(path),
        }
        for path in removed_keys(data)
    ]


def removed_reason_id(path: str) -> str:
    """The id the page words the reason the removed ``path`` is gone by
    (``settings.removedReason.<id>``): the first removed key with the same
    reason, so the keys of one removed section share their message."""
    reason = REMOVED_KEYS[path]
    return next(key for key, why in REMOVED_KEYS.items() if why == reason)


def apply_changes(
    data: dict[str, Any], changes: list[dict[str, Any]]
) -> dict[str, Any]:
    """``data`` with each change applied: ``{"path": "a.b", "value": v}``
    sets a key, ``"value": None`` with ``"unset": true`` removes it.

    Raises:
        InvalidArgumentError: A malformed path.
    """
    # A copy in the file's key order (a YAML round trip would sort it).
    result = copy.deepcopy(data)
    for change in changes:
        path = str(change.get("path") or "")
        keys = [k for k in path.split(".") if k]
        if not keys or any(not k.replace("_", "").isalnum() for k in keys):
            raise InvalidArgumentError(f"'{path}' is not a config key")
        target = result
        for key in keys[:-1]:
            child = target.get(key)
            if not isinstance(child, dict):
                child = {}
                target[key] = child
            target = child
        if change.get("unset"):
            target.pop(keys[-1], None)
        else:
            target[keys[-1]] = change.get("value")
    pruned: dict[str, Any] = _prune(result)
    return pruned


def _prune(data: Any) -> Any:
    """``data`` without the empty mappings unsetting keys left behind."""
    if isinstance(data, dict):
        pruned = {k: _prune(v) for k, v in data.items()}
        return {k: v for k, v in pruned.items() if v != {}}
    return data


def dump(data: dict[str, Any]) -> str:
    return yaml.safe_dump(data, sort_keys=False, allow_unicode=True) if data else ""


class SettingsFile:
    """The config file the console was started with (or none); a
    run's configuration has ``flags`` and ``allow_unknown_keys`` (the
    console's own) applied."""

    def __init__(
        self,
        path: Path | None,
        flags: Mapping[str, Any] | None = None,
        *,
        allow_unknown_keys: bool = False,
    ) -> None:
        self.path = path
        self.flags = flags
        self.allow_unknown_keys = allow_unknown_keys

    def read(self) -> str:
        if self.path is None or not self.path.exists():
            return ""
        return self.path.read_text(encoding="utf-8")

    def view(self) -> dict[str, Any]:
        """The file (masked) and its digest, the effective config (masked),
        the removed keys it sets (:func:`removed_key_notes`), the
        methodologies and the tracing environment.
        """
        text = self.read()
        secrets: list[str] = []
        data: dict[str, Any] = {}
        parse_error = None
        try:
            data = parse(text)
            secrets = set_secrets(data)
        except InvalidArgumentError as e:
            parse_error = str(e)
        effective: dict[str, Any] | None = None
        load_error = None
        try:
            effective = _load(
                data, self.path, self.flags, self.allow_unknown_keys
            ).model_dump(mode="json")
        except ConfigurationError as e:
            load_error = str(e)
        return {
            "path": str(self.path) if self.path else None,
            "writable": self.path is not None,
            "sha": digest(text),
            # The text itself only when it holds no secret, which one that
            # does not parse may: masking YAML text in place could not be
            # trusted to catch every form.
            "text": None if secrets or parse_error else text,
            "data": masked(data),
            "secrets_in_file": secrets,
            "parse_error": parse_error,
            "load_error": load_error,
            "effective": masked(effective) if effective else None,
            # Shown on load, not only in a review.
            "removed_keys": removed_key_notes(data),
            # The Fields form marks the fields a variable sets (its value wins
            # over the file's).
            "environment_keys": environment_keys(data),
            # The variables that only fill a key the file leaves unset (the
            # AWS SDK's own), where the others win over the file.
            "environment_fallbacks": sorted(AWS_ENV_FALLBACKS),
            "methodologies": [m.value for m in Methodology],
            "tracing_environment": {
                name: name in os.environ for name in TRACING_VARIABLES
            },
            "otel_installed": importlib.util.find_spec("opentelemetry") is not None,
        }

    def preview(
        self, *, text: str | None, changes: list[dict[str, Any]] | None
    ) -> dict[str, Any]:
        """The file as it would be written, its diff and its validation.

        Raises:
            SecretRefused: The file or the result sets a secret.
            InvalidArgumentError: The text is not a YAML mapping.
        """
        current = self.read()
        base = parse(current)
        if secrets := set_secrets(base):  # the diff would show it
            raise _secret_error(secrets)
        if text is not None:
            new_data = parse(text)
            new_text = text
        else:
            new_data = apply_changes(base, changes or [])
            new_text = dump(new_data)
        if secrets := set_secrets(new_data):
            raise _secret_error(secrets)
        diff = "".join(
            difflib.unified_diff(
                current.splitlines(keepends=True),
                new_text.splitlines(keepends=True),
                fromfile=f"{self.path.name if self.path else 'config'} (on disk)",
                tofile=f"{self.path.name if self.path else 'config'} (edited)",
            )
        )
        comments_dropped = text is None and any(
            line.lstrip().startswith("#") for line in current.splitlines()
        )
        return {
            "text": new_text,
            "diff": diff,
            "environment_overrides": environment_overrides(base, new_data),
            "environment_fills": environment_fills(base, new_data),
            "endpoint_changes": endpoint_changes(base, new_data),
            "directory_changes": directory_changes(base, new_data),
            "changed": new_text != current,
            "comments_dropped": comments_dropped,
            **validate(new_data, self.path, self.flags, self.allow_unknown_keys),
        }

    def save(
        self,
        *,
        text: str,
        base_sha: str,
        confirm_endpoints: list[str] | None = None,
        confirm_directories: list[str] | None = None,
    ) -> dict[str, Any]:
        """Write ``text`` to the file if it validates, the file did not
        change since ``base_sha`` was read, every provider endpoint it
        changes is in ``confirm_endpoints`` and every served directory it
        moves (:func:`path_keys`) in ``confirm_directories``.

        Raises:
            SecretRefused: ``text`` sets a secret.
            ConfigurationError: No file to write.
            InvalidArgumentError: A changed file, or a config that does not
                validate.
        """
        if self.path is None:
            raise ConfigurationError(
                "the console was started without --config-path: there is no file to save to"
            )
        current = self.read()
        if digest(current) != base_sha:
            raise InvalidArgumentError(
                f"'{self.path.name}' changed on disk since it was loaded; reload it and redo the change"
            )
        data = parse(text)
        if secrets := set_secrets(data):
            raise _secret_error(secrets)
        result = validate(data, self.path, self.flags, self.allow_unknown_keys)
        if not result["valid"]:
            raise InvalidArgumentError("; ".join(result["errors"]))
        changed = [c["path"] for c in endpoint_changes(parse(current), data)]
        if changed and sorted(confirm_endpoints or []) != changed:
            raise EndpointNotConfirmed(changed)
        moved = [c["path"] for c in directory_changes(parse(current), data)]
        if moved and sorted(confirm_directories or []) != sorted(moved):
            raise DirectoriesNotConfirmed(moved)
        atomic_write_text(self.path, text)
        sha = digest(text)
        # What changed, when (the log line's time): key paths, never values.
        logger.info(
            "Saved the config file '%s' (sha %s, was %s); endpoints changed: "
            "%s; directories changed: %s",
            self.path.name,
            sha[:12],
            base_sha[:12],
            ", ".join(changed) or "none",
            ", ".join(moved) or "none",
        )
        return {"sha": sha, **result}
