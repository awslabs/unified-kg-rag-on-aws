# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0
import copy
import json
import logging
import os
from collections.abc import Callable, Collection, Iterable, Mapping
from pathlib import Path
from typing import TYPE_CHECKING, Annotated, Any, cast, get_args, get_origin

import yaml
from dotenv import load_dotenv
from pydantic import BaseModel, SecretStr, TypeAdapter, ValidationError

from unified_kg_rag.domain.models import Config
from unified_kg_rag.domain.models.config import (
    DEPRECATED_KEYS,
    MOVED_KEYS,
    REMOVED_KEYS,
    _warn_deprecated,
    deprecated_targets,
    merge_over,
    migrate_deprecated_keys,
    moved_key_hint,
    nested_model,
    removed_key_warning,
    removed_keys,
    subclass_keys,
    unknown_key_note,
    unknown_keys,
    without_keys,
)
from unified_kg_rag.domain.models.provider_config import SQLITE, apply_backend_preset
from unified_kg_rag.shared.exceptions import ConfigurationError
from unified_kg_rag.shared.utils.deprecation import deprecation_message
from unified_kg_rag.shared.utils.validation import format_validation_errors

if TYPE_CHECKING:
    from typing_extensions import TypeForm

# Stdlib logger, as the config models log (domain.models.config).
_logger = logging.getLogger(__name__)


DOTENV_FILENAME = ".env"


def resolve_relative_paths(
    config: Config, config_path: str | Path, *, set_in: Mapping[str, Any] | None = None
) -> None:
    """Resolve relative SQLite store paths, the extraction schema source's
    path and the seed graphs' paths against ``config_path``'s directory;
    with ``set_in`` (the file's raw mapping merged over another config: a
    ``run-eval --arm`` overlay), only the ones it sets, so a path the
    config inherited keeps what it was relative to.

    A store must be the same file on every run against it; relative to the
    working directory, a run started elsewhere would silently use an empty
    registry or store. Applies to each of the doc-status registry and the
    graph and vector stores whose kind is SQLite, so a caller that switches
    the config to it afterwards (``--backend local`` over an ``aws`` config
    file) calls this again. A schema source path that is a URL
    (``scheme://...``) is left as written, and so is a seed graph's.
    """

    def sets(*keys: str) -> bool:
        section: Any = set_in
        if section is None:
            return True  # every path is the file's own
        for key in keys:
            if not isinstance(section, Mapping) or key not in section:
                return False
            section = section[key]
        return True

    schema_source = config.processing.graph_extraction.schema_source
    if (
        sets("processing", "graph_extraction", "schema_source", "path")
        and schema_source.path is not None
        and "://" not in schema_source.path
        and not Path(schema_source.path).is_absolute()
    ):
        schema_source.path = str(
            (Path(config_path).parent / schema_source.path).resolve()
        )
    processing = config.processing
    seeds = [
        (
            seed
            if "://" in seed.path or Path(seed.path).is_absolute()
            else seed.model_copy(
                update={"path": str((Path(config_path).parent / seed.path).resolve())}
            )
        )
        for seed in processing.seed_graphs
    ]
    if seeds != processing.seed_graphs and sets("processing", "seed_graphs"):
        processing.seed_graphs = seeds
    providers = config.providers
    for name in ("doc_status", "graph", "vector"):
        section = getattr(providers, name)
        path = Path(section.sqlite_path)
        if (
            sets("providers", name, "sqlite_path")
            and section.kind == SQLITE
            and section.sqlite_path != ":memory:"
            and not path.is_absolute()
        ):
            section.sqlite_path = str((Path(config_path).parent / path).resolve())


def load_cli_dotenv(directory: Path | None = None) -> Path | None:
    """Load ``.env`` from the current directory into ``os.environ`` (CLIs only).

    Only the file in ``directory`` (default: the current working directory)
    is read, never one found by walking up parent directories: a ``.env`` in
    the home directory setting ``AWS_PROFILE`` would otherwise silently switch
    accounts. A variable already set in the environment is never overridden.
    Importing the package loads no ``.env``; library users load their own.

    Returns:
        The file loaded, or ``None`` when there is none.
    """
    path = (directory or Path.cwd()) / DOTENV_FILENAME
    if not path.is_file():
        return None
    load_dotenv(path, override=False)
    _logger.debug("Loaded environment variables from '%s'", path)
    return path


# Environment overrides: UKR__<SECTION>__<KEY>... sets the config key at that
# path (double underscores between path segments, any case), e.g.
# UKR__AWS__NEPTUNE__ENDPOINT or UKR__INDEXING__OPENSEARCH__LANGUAGE_ANALYZERS__KO
# (a segment past a free-form mapping names one of its keys). Every key can be
# set this way; docs/operations.md lists the ones a deployment sets.
ENV_PREFIX = "UKR__"
# The AWS SDK's own variables fill the AWS keys a config file leaves unset; an
# explicit value in the file wins, as an explicit client setting wins over the
# environment in the SDKs.
AWS_ENV_FALLBACKS: dict[str, tuple[str, ...]] = {
    "AWS_PROFILE": ("aws", "profile_name"),
    "AWS_REGION": ("aws", "region_name"),
}


def env_var(path: str) -> str:
    """The environment variable that sets the config key ``path``."""
    return ENV_PREFIX + path.replace(".", "__").upper()


def _takes_json(annotation: Any) -> bool:
    """Whether a field of ``annotation`` holds a list or a mapping (bare or
    ``| None``): its variable's value is JSON, whatever its current value
    (``None`` for one that defaults to it)."""
    return any(
        get_origin(arg) in (list, dict, tuple, set, frozenset) or arg in (list, dict)
        for arg in (annotation, *get_args(annotation))
    )


def _is_mapping(annotation: Any) -> bool:
    return any(
        get_origin(arg) is dict or arg is dict
        for arg in (annotation, *get_args(annotation))
    )


def _env_path(name: str) -> tuple[str, ...] | None:
    """The config path a ``UKR__`` variable names, or ``None`` if none."""
    segments = tuple(name[len(ENV_PREFIX) :].lower().split("__"))
    model: type[BaseModel] = Config
    for position, segment in enumerate(segments):
        field = model.model_fields.get(segment)
        if field is None:
            return None
        nested = nested_model(field.annotation)
        rest = len(segments) - position - 1
        if nested is not None:
            model = nested
            continue
        if rest == 0 or (rest == 1 and _is_mapping(field.annotation)):
            return segments
        return None
    return None


def _unknown_variable(name: str) -> str:
    """How an unknown variable ``name`` is reported: one naming a moved key
    (``MOVED_KEYS``) or a nested ``index`` segment of an index setting names
    the variable to set instead, one naming a key other sections take
    (``subclass_keys``) names them."""
    for old, new in MOVED_KEYS.items():
        if name.upper() == env_var(old):
            hint = moved_key_hint(old, env_var(new))
            return f"environment variable {name} (moved: set {hint})"
    for path in subclass_keys(Config):
        if name.upper() == env_var(path):
            return f"environment variable {name}{unknown_key_note(path, Config)}"
    settings = env_var("indexing.opensearch.index_settings")
    nested = f"{settings}__INDEX__"
    if name.upper().startswith(nested):
        bare = f"{settings}__{name[len(nested):].upper()}"
        return (
            f"environment variable {name} (a variable names an index setting "
            f"without the index segment: set {bare})"
        )
    return f"environment variable {name}"


def _deprecated_variables(name: str) -> tuple[str, ...]:
    """The variables that set what the ``UKR__`` variable ``name`` sets
    under a deprecated key (``DEPRECATED_KEYS``): one per key it loads into
    (``deprecated_targets``), or none."""
    upper = name.upper()
    for old in DEPRECATED_KEYS:
        variable = env_var(old)
        if upper == variable or upper.startswith(f"{variable}__"):
            suffix = upper[len(variable) :]
            return tuple(env_var(new) + suffix for new in deprecated_targets(old))
    return ()


def _removed_path(name: str) -> str | None:
    """The removed key a ``UKR__`` variable sets, itself or under a removed
    section (``REMOVED_KEYS``), if any. A moved key under a removed section
    (``fixing.fixing_model_id``) is reported as moved instead."""
    upper = name.upper()
    if any(upper == env_var(old) for old in MOVED_KEYS):
        return None
    for path in REMOVED_KEYS:
        variable = env_var(path)
        if upper == variable or upper.startswith(f"{variable}__"):
            return path
    return None


def _warn_removed(where: str, path: str) -> None:
    _logger.warning("%s", removed_key_warning(path, where))


def warn_ineffective_settings(config: Config) -> None:
    """Log a WARNING for each setting ``config`` sets that nothing reads: a
    provider's setting while another provider is selected
    (``Config.inactive_provider_settings``) and the others
    ``Config.ineffective_settings`` names."""
    for path in config.inactive_provider_settings():
        _logger.warning(
            "Config key '%s' is ignored: its provider is not the one selected "
            "(see providers.*.kind)",
            path,
        )
    for message in config.ineffective_settings():
        _logger.warning("Config: %s", message)


class ConfigLoader:
    """Loads the config from its layers: defaults < ``backend`` preset < file
    < environment (``UKR__`` variables; ``AWS_PROFILE`` / ``AWS_REGION`` only
    under a file that leaves those keys unset) < ``flags`` (the keys a
    command line sets, dotted).

    The layers are merged as input and validated once, together: a model the
    file names is judged on the provider a variable or a flag selects, and
    all of them are the input the config keeps (``Config.as_input``).
    Unknown keys, in the file or as ``UKR__`` variables, are an error unless
    ``allow_unknown_keys`` (then a WARNING each).
    """

    def __init__(
        self,
        config_path: Path | None = None,
        *,
        allow_unknown_keys: bool = False,
        warn_ineffective: bool = True,
        flags: Mapping[str, Any] | None = None,
    ) -> None:
        self.config_path = Path(config_path) if config_path else None
        self.allow_unknown_keys = allow_unknown_keys
        # Off for the console's Settings, which lists them on its page.
        self.warn_ineffective = warn_ineffective
        self.flags = flags or {}
        self._config: Config | None = None
        # The file's data as read (its unknown keys dropped), once loaded:
        # config_origins tells the file's keys from the others by it.
        self.file_data: dict[str, Any] = {}

        # Debug, not print: a module-level ConfigLoader() runs this on every
        # import, and a bare print() to stdout corrupts `run-rag --output-format
        # json` (machine-parseable stdout) and violates the print-vs-logging rule.
        _logger.debug(
            "Config path: '%s'",
            self.config_path.resolve() if self.config_path else None,
        )

    def load_config(self) -> Config:
        if self._config is not None:
            return self._config

        config_data = (
            self._read_file(self.config_path) if self.config_path is not None else {}
        )
        where = f" (in '{self.config_path}')" if self.config_path else ""
        unknown = unknown_keys(config_data, Config)
        # Refused or warned on below (_check_unknown), after the errors the
        # rest of the config has; the model refuses them too.
        config_data = without_keys(config_data, unknown)
        self.file_data = config_data
        for path in removed_keys(config_data):
            _warn_removed(f"'{path}'{where}", path)
        env_data, unknown_env, env_paths = self._environment_layer(
            _under_current_keys(config_data)[0]
        )
        try:
            config = _layered(config_data, env_data, env_paths, self.flags)
        except ValidationError as e:
            raise self._refusal(e, config_data, env_data, env_paths) from e
        self._check_unknown(
            [f"'{path}'{where}{unknown_key_note(path, Config)}" for path in unknown]
            + [_unknown_variable(name) for name in unknown_env]
        )
        if self.warn_ineffective:
            warn_ineffective_settings(config)
        if self.config_path is not None:
            resolve_relative_paths(config, self.config_path)
        self._config = config
        return config

    def _refusal(
        self,
        error: ValidationError,
        file_data: dict[str, Any],
        env_data: dict[str, Any],
        env_paths: dict[str, tuple[str, ...]],
    ) -> ConfigurationError:
        """``error``, which the layers have together, with the layer that
        brings it: the first one under which it reads the same."""
        message = format_validation_errors("", error)

        def brought_by(load: Callable[[], Config]) -> bool:
            try:
                load()
            except ValidationError as e:
                return format_validation_errors("", e) == message
            return False

        if brought_by(lambda: Config(**file_data)):
            where = f" (in '{self.config_path}')" if self.config_path else ""
        elif brought_by(lambda: _layered(file_data, env_data, env_paths, {})):
            where = f" (set by environment variable {_variables_at(error, env_paths)})"
        else:
            return ConfigurationError(f"Invalid provider settings: {message}")
        return ConfigurationError(f"Configuration validation error: {message}{where}")

    def _check_unknown(self, unknown: list[str]) -> None:
        """Refuse unknown keys, or warn on them with ``allow_unknown_keys``.

        A misspelled key would otherwise leave its setting at the default
        (a guardrail identifier under the wrong key leaves queries
        unscreened).
        """
        if not unknown:
            return
        if not self.allow_unknown_keys:
            raise ConfigurationError(
                "Unknown config keys: "
                + ", ".join(unknown)
                + " (fix or remove them, or pass --allow-unknown-keys to "
                "ignore them)"
            )
        for item in unknown:
            _logger.warning("Unknown config key %s is ignored", item)

    @staticmethod
    def _read_file(config_path: Path) -> dict[str, Any]:
        """The raw mapping in the config file ``config_path``.

        Raises:
            FileNotFoundError: The file does not exist.
            ConfigurationError: It cannot be read or is not a YAML mapping.
        """
        if not config_path.exists():
            raise FileNotFoundError(f"Configuration file not found: '{config_path}'")
        try:
            with open(config_path, encoding="utf-8") as file:
                config_data = yaml.safe_load(file) or {}
        except UnicodeDecodeError as e:
            raise ConfigurationError(
                f"Configuration file '{config_path}' is not valid UTF-8 "
                f"(byte offset {e.start})"
            ) from e
        except OSError as e:
            raise ConfigurationError(
                f"Cannot read configuration file '{config_path}': {e.strerror or e}"
            ) from e
        except yaml.YAMLError as e:
            # One line: the YAML error names the file, line and column.
            raise ConfigurationError(
                f"Invalid YAML in configuration file: {' '.join(str(e).split())}"
            ) from e
        if not isinstance(config_data, dict):
            raise ConfigurationError(
                f"Configuration file '{config_path}' must be a YAML "
                f"mapping, got {type(config_data).__name__}"
            )
        return config_data

    @staticmethod
    def _environment_layer(
        file_data: dict[str, Any],
    ) -> tuple[dict[str, Any], list[str], dict[str, tuple[str, ...]]]:
        """The set environment overrides as raw config data, the ``UKR__``
        variables that name no config key, and the config path each applied
        variable sets (a deprecated key's variable is listed once per key it
        loads into, as ``NAME -> REPLACEMENT``).

        Each value is converted and checked against its field, so an invalid
        one is reported by variable. ``AWS_PROFILE`` / ``AWS_REGION`` fill
        only the keys ``file_data`` leaves unset.

        Raises:
            ConfigurationError: An environment variable holds an invalid value.
        """
        overrides, variables, unknown = _variable_paths(file_data)
        layer: dict[str, Any] = {}
        defaults = Config()
        for name, path in overrides.items():
            value = _variable_text(path, os.environ[variables.get(name, name)])
            try:
                _set_env_value(layer, defaults, path, value, file_data)
            except (ValueError, ValidationError) as e:
                # The value is left out: it may be a secret.
                reason = (
                    "; ".join(
                        detail["msg"]
                        for detail in e.errors(include_url=False, include_input=False)
                    )
                    if isinstance(e, ValidationError)
                    else "not a valid value"
                )
                raise ConfigurationError(
                    f"Invalid environment variable {name} "
                    f"(overrides {'.'.join(path)}): {reason}"
                ) from e
        return layer, unknown, overrides

    @property
    def config(self) -> Config:
        return self._config if self._config is not None else self.load_config()


def _variable_paths(
    file_data: dict[str, Any], *, warn: bool = True
) -> tuple[dict[str, tuple[str, ...]], dict[str, str], list[str]]:
    """The config path each set environment variable applies to (keyed by
    variable; a deprecated key's variable once per key it loads into, as
    ``NAME -> REPLACEMENT``), the variable each such key reads, and the
    ``UKR__`` variables that name no config key. ``AWS_PROFILE`` /
    ``AWS_REGION`` only where ``file_data`` leaves their key unset. With
    ``warn``, a WARNING for each deprecated or removed variable. A
    deprecated variable and its replacement set to different values are a
    ``ConfigurationError``."""
    overrides: dict[str, tuple[str, ...]] = {}
    # The variable each override reads (a deprecated key's sets several).
    variables: dict[str, str] = {}
    unknown: list[str] = []
    for name in sorted(os.environ):
        if name.upper().startswith(ENV_PREFIX):
            path = _env_path(name)
            replaced: list[tuple[str, tuple[str, ...]]] = []
            if path is None:
                for replacement in _deprecated_variables(name):
                    if (target := _env_path(replacement)) is not None:
                        replaced.append((replacement, target))
                if replaced and warn:
                    _logger.warning(
                        "%s",
                        deprecation_message(
                            f"Environment variable {name}",
                            "set "
                            + ", ".join(replacement for replacement, _ in replaced),
                        ),
                    )
            removed = _removed_path(name)
            if removed is not None:
                if warn:
                    _warn_removed(f"environment variable {name}", removed)
            elif replaced:
                for replacement, target in replaced:
                    key = name if len(replaced) == 1 else f"{name} -> {replacement}"
                    overrides[key] = target
                    variables[key] = name
            elif path is None:
                unknown.append(name)
            else:
                overrides[name] = path
    # A deprecated variable and its replacement's both set: refused when
    # their values differ as loaded (``3`` and ``03`` agree), as an old and a
    # new name of a key are everywhere else (a file's pair, a flag's), else
    # the replacement's alone.
    direct = {path: name for name, path in overrides.items() if name not in variables}
    for key in [key for key in overrides if key in variables]:
        if (current := direct.get(overrides[key])) is not None:
            if not _load_the_same(
                overrides[key], os.environ[variables[key]], os.environ[current]
            ):
                # Their names only: a value may be a secret.
                raise ConfigurationError(
                    f"Environment variables {variables[key]} (deprecated) and "
                    f"{current} both set {'.'.join(overrides[key])}, to "
                    f"different values: unset {variables[key]}"
                )
            del overrides[key]
    for name, path in AWS_ENV_FALLBACKS.items():
        if (
            name in os.environ
            and path not in overrides.values()
            and not _is_set(file_data, path)
        ):
            overrides[name] = path
    return overrides, variables, unknown


def _variable_text(path: tuple[str, ...], value: str) -> str:
    """A variable's value as the loader reads it into ``path``."""
    if path == ("logging", "level"):
        return value.upper()  # logging accepts any case
    return value


def _load_the_same(path: tuple[str, ...], first: str, second: str) -> bool:
    """Whether two variables' values load as one value of ``path``, read as
    the loader reads a variable (``3`` and ``03`` do). One that does not load
    is compared by its text: the load then reports it, by name."""
    loaded = []
    for value in (first, second):
        layer: dict[str, Any] = {}
        try:
            _set_env_value(layer, Config(), path, _variable_text(path, value))
        except (ValueError, ValidationError):
            return first == second
        loaded.append(layer)
    return loaded[0] == loaded[1]


def environment_keys(file_data: dict[str, Any]) -> dict[str, str]:
    """The config keys the environment sets over a file holding
    ``file_data``, dotted, each with the variable that sets it (names only,
    never values): the value in force there is the variable's."""
    overrides, variables, _ = _variable_paths(file_data, warn=False)
    return {
        ".".join(path): variables.get(name, name) for name, path in overrides.items()
    }


def _flat(data: Any, prefix: str = "") -> dict[str, Any]:
    """``data`` (nested mappings) as ``{dotted key: value}`` of its leaves."""
    if not isinstance(data, Mapping) or not data:
        return {prefix: data} if prefix else {}
    flat: dict[str, Any] = {}
    for key, value in data.items():
        flat.update(_flat(value, f"{prefix}.{key}" if prefix else str(key)))
    return flat


def config_origins(
    config: Config,
    *,
    file_data: Mapping[str, Any],
    config_path: str | Path | None = None,
    flag_keys: Collection[str] = (),
) -> list[tuple[str, Any, str]]:
    """``(dotted key, value, origin)`` of every setting of ``config`` that
    a layer sets or that is not at its default, in the order of the
    configuration tree: the
    layer that set it, the last one that applies (``flag``: a provider flag
    of ``flag_keys``; ``env <variable>``: a ``UKR__`` variable over
    ``file_data``; ``file <path>``; ``preset backend=<backend>``: what the
    preset filled in under them). ``value`` is as the config dumps it
    (secrets masked by the dump).

    A setting no layer names but that differs from the defaults (one a
    validator derives, a path resolved against the config file's
    directory) reads ``derived``."""
    effective = _flat(config.model_dump(mode="json"))
    defaults = _flat(Config().model_dump(mode="json"))
    given = config.as_input()
    preset_keys = set(_flat(apply_backend_preset(copy.deepcopy(given)))) - set(
        _flat(given)
    )
    env = environment_keys(dict(file_data))
    file_keys = set(_flat(file_data))
    flags = set(flag_keys)

    def origin(key: str) -> str:
        if key in flags:
            return "flag"
        if key in env:
            return f"env {env[key]}"
        if key in file_keys:
            return f"file {config_path}" if config_path else "file"
        if key in preset_keys:
            return f"preset backend={config.backend.value}"
        return "derived"

    named = flags | set(env) | file_keys
    return [
        (key, value, origin(key))
        for key, value in effective.items()
        if key in named or key not in defaults or value != defaults[key]
    ]


def _layered(
    file_data: dict[str, Any],
    env_data: dict[str, Any],
    env_paths: dict[str, tuple[str, ...]],
    flags: Mapping[str, Any],
) -> Config:
    """The config of the file, the environment over it and the flags over
    both.

    Raises:
        pydantic.ValidationError: It is invalid.
    """
    data = _merged(
        _file_under_variables(file_data, env_paths), env_data, env_paths.values()
    )
    return Config(**Config.with_keys(data, flags))


def _under_current_keys(
    file_data: dict[str, Any],
) -> tuple[dict[str, Any], list[str]]:
    """``migrate_deprecated_keys`` of ``file_data``; itself when an old and a
    new key disagree, which the validation refuses."""
    try:
        return migrate_deprecated_keys(file_data)
    except ValueError:
        return file_data, []


def _file_under_variables(
    file_data: dict[str, Any], paths: dict[str, tuple[str, ...]]
) -> dict[str, Any]:
    """``file_data`` with its deprecated keys moved into the keys that
    replace them, so a variable or a flag that sets one of those keys wins
    over the file's deprecated key as over any file key, with a WARNING
    naming a variable and the key."""
    migrated, deprecated = _under_current_keys(file_data)
    for old in deprecated:
        _warn_deprecated(old)
        for target in deprecated_targets(old):
            for name, path in paths.items():
                if ".".join(path) == target:
                    _logger.warning(
                        "Environment variable %s sets %s over the file's "
                        "deprecated %s",
                        name.split(" -> ")[0],
                        target,
                        old,
                    )
    return migrated


def _merged(
    file_data: dict[str, Any],
    env_data: dict[str, Any],
    paths: Iterable[tuple[str, ...]],
) -> dict[str, Any]:
    """``env_data`` over ``file_data``. A free-form mapping a variable of
    ``paths`` sets replaces the file's: the layer holds it whole (the
    file's or the default one with the variable's key set, or a whole-map
    variable's JSON), and merging would bring back what the variable left
    out (the other spelling of an index setting, the keys a whole map
    omits)."""
    merged = merge_over(file_data, env_data)
    mappings = {mapping for path in paths if (mapping := _mapping_path(path))}
    for path in mappings:
        source, target = env_data, merged
        for key in path[:-1]:
            source, target = source[key], target[key]
        target[path[-1]] = source[path[-1]]
    return merged


def _mapping_path(path: tuple[str, ...]) -> tuple[str, ...] | None:
    """The path of the free-form mapping ``path`` is or lies in, if any."""
    model: type[BaseModel] = Config
    for position, segment in enumerate(path):
        field = model.model_fields[segment]
        if _is_mapping(field.annotation):
            return path[: position + 1]
        nested = nested_model(field.annotation)
        if nested is None:
            return None
        model = nested
    return None


def _variables_at(error: ValidationError, paths: dict[str, tuple[str, ...]]) -> str:
    """The environment variables setting a key ``error`` reports (inside it,
    or a section around it); all of them when none does."""
    locations = [
        tuple(str(part) for part in detail["loc"])
        for detail in error.errors(include_url=False, include_input=False)
    ]
    named = [
        name
        for name, path in paths.items()
        if any(path[: len(loc)] == loc or loc[: len(path)] == path for loc in locations)
    ]
    return ", ".join(named or paths)


def _is_set(data: Any, path: tuple[str, ...]) -> bool:
    for key in path:
        if not isinstance(data, dict) or data.get(key) is None:
            return False
        data = data[key]
    return True


_ENV_TRUE = frozenset({"true", "1", "yes", "on"})
_ENV_FALSE = frozenset({"false", "0", "no", "off"})


def _set_env_value(
    layer: dict[str, Any],
    config: Config,
    path_tuple: tuple[str, ...],
    value: str,
    file_data: Mapping[str, Any] | None = None,
) -> None:
    """Write the environment value ``value`` for ``path_tuple`` into ``layer``.

    ``value`` is converted to the type of the field in ``config`` and checked
    against its constraints, as the same value in the file would be. A key of a
    free-form mapping (``indexing.opensearch.index_settings``) is coerced from
    the type of the value it already holds, and the whole mapping is written
    (the file's or the default one with that key replaced), since a mapping in
    the input replaces the default rather than merging into it.

    Raises:
        ValueError: ``value`` is not a number for a numeric setting, or not
            a boolean word for a boolean one.
        ValidationError: ``value`` breaks the field's constraints.
    """
    current: Any = config
    given: Any = file_data
    target = layer
    for key in path_tuple[:-1]:
        current = getattr(current, key)
        given = given.get(key) if isinstance(given, Mapping) else None
        if isinstance(current, dict):
            # The free-form mapping (the last step): written whole.
            current = given if isinstance(given, dict) else current
            target = target.setdefault(key, dict(current))
            break
        target = target.setdefault(key, {})

    final_key = path_tuple[-1]
    is_mapping = isinstance(current, dict)
    # An index setting has two spellings (with and without "index."): the
    # variable replaces the one the file or default used.
    other_spelling = (
        final_key.removeprefix("index.")
        if final_key.startswith("index.")
        else f"index.{final_key}"
    )
    spelled = is_mapping and path_tuple[-2] == "index_settings"
    current_value = (
        current.get(final_key, current.get(other_spelling) if spelled else None)
        if is_mapping
        else getattr(current, final_key)
    )

    # Coerce the string env value to the field's declared type. SecretStr is
    # handled by field annotation (current_value may be None at default) so a
    # value set from the environment stays masked and exposes
    # .get_secret_value().
    annotation = (
        None if is_mapping else type(current).model_fields[final_key].annotation
    )
    is_secret = current_value is not None and isinstance(current_value, SecretStr)
    if not is_secret and annotation is not None:
        is_secret = SecretStr in getattr(annotation, "__args__", (annotation,))

    if (
        annotation is not None
        and value.strip() == "null"
        and type(None) in get_args(annotation)
    ):
        # ``null`` is None for a key that takes it, as in the file: a
        # variable can clear what the file sets (models.fast, a guardrail id).
        target[final_key] = None
        return

    parsed_value: bool | int | float | str | SecretStr
    if is_secret:
        parsed_value = SecretStr(value)
    elif isinstance(current_value, bool):
        # Anything else fails: a typo ("ture") must not read as false.
        word = value.strip().lower()
        if word not in _ENV_TRUE | _ENV_FALSE:
            raise ValueError("expected true/false, 1/0, yes/no or on/off")
        parsed_value = word in _ENV_TRUE
    elif isinstance(current_value, int):
        parsed_value = int(value)
    elif isinstance(current_value, float):
        parsed_value = float(value)
    elif isinstance(current_value, (list, dict)) or (
        current_value is None and annotation is not None and _takes_json(annotation)
    ):
        # A list or mapping setting takes JSON: UKR__X__Y='["a", "b"]', also
        # one that defaults to null (mcp.strategies).
        parsed_value = json.loads(value)
    else:
        parsed_value = value

    if is_mapping:
        if spelled:
            target.pop(other_spelling, None)
        target[final_key] = parsed_value
        return
    # Checked against the field's type and constraints here, so an invalid
    # value is reported by variable. The Annotated form is built at runtime
    # from the field, so a type checker cannot see it as the TypeForm that
    # TypeAdapter is typed to take (pydantic >= 2.14); it is one, hence the
    # cast.
    field = type(current).model_fields[final_key]
    field_type = cast("TypeForm[Any]", Annotated[field.annotation, field])
    target[final_key] = TypeAdapter(field_type).validate_python(parsed_value)


def get_config(
    config_path: str | Path | None = None, *, allow_unknown_keys: bool = False
) -> Config:
    """A new config of ``config_path`` (and the environment); without a
    path, of the defaults and the environment. Loaded on every call (a
    fraction of a millisecond), so a ``UKR__`` variable set since is read,
    and a change one caller makes to its config is not another's.

    Raises:
        ConfigurationError: An unknown key is set (unless
            ``allow_unknown_keys``) or a value is invalid.
    """
    return ConfigLoader(
        Path(config_path) if config_path is not None else None,
        allow_unknown_keys=allow_unknown_keys,
    ).load_config()
