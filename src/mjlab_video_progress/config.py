"""Config: load and validate the TOML config file.

Contract:

- ``load_config(path)`` returns a frozen ``Config`` or raises ``ConfigError``.
- A missing file or a TOML syntax error raises ``ConfigError`` naming the file.
- Unknown keys, wrong types, missing required keys and non-positive integers raise
  ``ConfigError`` naming the full key path (for example ``render.timeout_seconds``).
- Integers must be ``int`` (not ``bool``) and strictly positive.
- Empty strings are rejected (``watch.task``, paths, ``render.command`` elements), except
  inside ``render.extra_args``.
- A leading ``~`` or ``~user`` in a path expands to that home directory, the way a shell expands
  ``--log-root ~/x`` before mjlab sees it (mjlab itself never expands ``~``). An unknown user or
  a missing home directory raises ``ConfigError`` naming the key. A ``~`` elsewhere is literal.
- ``render.min_free_gpu_mib`` (positive int, default 2048) is the free memory the GPU gate in
  ``watch.poll_run`` requires before a render (a real render peaked at 1289 MiB).
- Relative paths resolve against the config file's directory; absolute paths are unchanged.
- Loading never touches the filesystem under ``watch.log_root`` (hard rule 1).

- ``[sinks.telegram]`` is optional; without it ``Config.sinks.telegram`` is ``None``. Its keys:
  ``chat_id`` (required: an int, which may be negative, or a non-empty string, never a bool),
  ``token_file`` (optional path, ``~`` expanded, relative paths resolved against the config file)
  and ``token_env`` (non-empty string, default ``TELEGRAM_BOT_TOKEN``). Both token keys may be
  set; the sink uses ``token_file`` if set, else the environment variable. Loading never reads
  the token file or the environment.
- ``[sinks.docs]`` is optional; without it ``Config.sinks.docs`` is ``None``. Its keys: ``path``
  (required path template of the markdown log), ``section`` (optional heading template, must
  start with 1 to 6 ``#`` and a space), ``index`` (optional path) and ``media_dir`` (optional
  path template). ``path``, ``section`` and ``media_dir`` may use only the placeholders
  ``{experiment}``, ``{run}`` and ``{run_name}`` (a literal brace is ``{{``); anything else
  raises ``ConfigError``. What they mean is ``docs``'s contract.
  Any other sink table is rejected until that sink exists.
- Every sink table also takes a trigger, stored as ``<sink>.trigger``: ``every`` (positive int),
  ``count`` (positive int) and ``last`` (bool, default false). ``every`` and ``count`` together
  raise ``ConfigError``; ``last = true`` may stand alone or join either. None of them set (or
  only ``last = false``) gives ``trigger = None``: the sink follows ``watch.every``. What a
  trigger means is ``scan.is_due``'s contract.

Tables: ``[watch]``, ``[render]``, ``[output]`` and ``[sinks]``. Any other key is rejected.
"""

from __future__ import annotations

import re
import tomllib
from dataclasses import dataclass
from pathlib import Path

from mjlab_video_progress.exceptions import ConfigError


@dataclass(frozen=True)
class WatchConfig:
    every: int
    poll_seconds: int = 60
    log_root: Path | None = None
    task: str | None = None


@dataclass(frozen=True)
class RenderConfig:
    command: tuple[str, ...]
    timeout_seconds: int
    num_envs: int = 1
    video_length: int = 200
    extra_args: tuple[str, ...] = ()
    cwd: Path | None = None
    min_free_gpu_mib: int = 2048


@dataclass(frozen=True)
class OutputConfig:
    dir: Path


@dataclass(frozen=True)
class Trigger:
    every: int | None = None
    count: int | None = None
    last: bool = False


@dataclass(frozen=True)
class TelegramConfig:
    chat_id: int | str
    token_file: Path | None = None
    token_env: str = "TELEGRAM_BOT_TOKEN"
    trigger: Trigger | None = None  # None: watch.every


@dataclass(frozen=True)
class DocsConfig:
    path: Path
    section: str | None = None
    index: Path | None = None
    media_dir: Path | None = None
    trigger: Trigger | None = None  # None: watch.every


@dataclass(frozen=True)
class SinksConfig:
    telegram: TelegramConfig | None = None
    docs: DocsConfig | None = None


@dataclass(frozen=True)
class Config:
    watch: WatchConfig
    render: RenderConfig
    output: OutputConfig
    sinks: SinksConfig = SinksConfig()


_REQUIRED = object()


def _int(value, key, base):
    if type(value) is not int or value <= 0:
        raise ConfigError(f"{key}: must be a positive integer, got {value!r}")
    return value


def _str(value, key, base):
    if not isinstance(value, str) or not value:
        raise ConfigError(f"{key}: must be a non-empty string, got {value!r}")
    return value


def _path(value, key, base):
    try:
        path = Path(_str(value, key, base)).expanduser()
    except RuntimeError as e:  # ~user of an unknown user, or no home directory
        raise ConfigError(f"{key}: cannot expand ~ in {value!r}") from e
    return base / path  # joining an absolute path keeps it unchanged


def _bool(value, key, base):
    if type(value) is not bool:
        raise ConfigError(f"{key}: must be true or false, got {value!r}")
    return value


def _strs(value, key, base):
    if not isinstance(value, list) or not all(isinstance(v, str) for v in value):
        raise ConfigError(f"{key}: must be a list of strings, got {value!r}")
    return tuple(value)


def _chat_id(value, key, base):
    if type(value) is int or (isinstance(value, str) and value):  # not bool; ids can be negative
        return value
    raise ConfigError(f"{key}: must be an integer or a non-empty string, got {value!r}")


def _command(value, key, base):
    if not _strs(value, key, base) or "" in value:
        raise ConfigError(f"{key}: must be a non-empty list of non-empty strings")
    return tuple(value)


_PLACEHOLDERS = {"experiment": "e", "run": "r", "run_name": "n"}


def _template(value, key):
    try:
        value.format(**_PLACEHOLDERS)
    except (KeyError, IndexError, ValueError) as e:
        names = ", ".join(f"{{{n}}}" for n in _PLACEHOLDERS)
        raise ConfigError(f"{key}: bad placeholder ({e}); use {names}, {{{{ for a brace") from e
    return value


def _path_template(value, key, base):
    _template(_str(value, key, base), key)
    return _path(value, key, base)


def _section(value, key, base):
    if not re.match(r"#{1,6}[ \t]", _str(value, key, base)):
        raise ConfigError(f"{key}: must be a markdown heading such as '## {{run_name}}'")
    return _template(value, key)


# Schema: table -> key -> (validator, default or _REQUIRED).
_SPEC = {
    "watch": {
        "every": (_int, _REQUIRED),
        "poll_seconds": (_int, 60),
        "log_root": (_path, None),
        "task": (_str, None),
    },
    "render": {
        "command": (_command, _REQUIRED),
        "timeout_seconds": (_int, _REQUIRED),
        "num_envs": (_int, 1),
        "video_length": (_int, 200),
        "extra_args": (_strs, ()),
        "cwd": (_path, None),
        "min_free_gpu_mib": (_int, 2048),
    },
    "output": {"dir": (_path, _REQUIRED)},
    "sinks.telegram": {
        "chat_id": (_chat_id, _REQUIRED),
        "token_file": (_path, None),
        "token_env": (_str, "TELEGRAM_BOT_TOKEN"),
    },
    "sinks.docs": {
        "path": (_path_template, _REQUIRED),
        "section": (_section, None),
        "index": (_path, None),
        "media_dir": (_path_template, None),
    },
}
_TRIGGER = {"every": (_int, None), "count": (_int, None), "last": (_bool, False)}
for _name in _SPEC:
    if _name.startswith("sinks."):
        _SPEC[_name].update(_TRIGGER)


def _table(data: dict, name: str, base: Path) -> dict:
    raw = data.get(name.rpartition(".")[2], {})  # "sinks.telegram" is data["telegram"] here
    if not isinstance(raw, dict):
        raise ConfigError(f"{name}: must be a table")
    spec = _SPEC[name]
    for key in raw:
        if key not in spec:
            raise ConfigError(f"unknown key {name}.{key}")
    out = {}
    for key, (check, default) in spec.items():
        if key in raw:
            out[key] = check(raw[key], f"{name}.{key}", base)
        elif default is _REQUIRED:
            raise ConfigError(f"missing required key {name}.{key}")
        else:
            out[key] = default
    return out


def _sinks(raw, base: Path) -> SinksConfig:
    if not isinstance(raw, dict):
        raise ConfigError("sinks: must be a table")
    for key in raw:
        if key not in ("telegram", "docs"):
            raise ConfigError(f"unknown key sinks.{key}")
    telegram = docs = None
    if "telegram" in raw:
        telegram = TelegramConfig(**_with_trigger(raw, "sinks.telegram", base))
    if "docs" in raw:
        docs = DocsConfig(**_with_trigger(raw, "sinks.docs", base))
    return SinksConfig(telegram=telegram, docs=docs)


def _with_trigger(raw: dict, name: str, base: Path) -> dict:
    values = _table(raw, name, base)
    every, count, last = (values.pop(key) for key in _TRIGGER)
    if every is not None and count is not None:
        raise ConfigError(f"{name}: set every or count, not both")
    if every is not None or count is not None or last:
        values["trigger"] = Trigger(every, count, last)
    return values


def load_config(path: Path) -> Config:
    path = Path(path)
    try:
        with path.open("rb") as f:
            data = tomllib.load(f)
    except OSError as e:
        raise ConfigError(f"cannot read config {path}: {e}") from e
    except ValueError as e:  # covers TOMLDecodeError and UnicodeDecodeError
        raise ConfigError(f"invalid TOML in {path}: {e}") from e
    for key in data:
        if key not in ("watch", "render", "output", "sinks"):
            raise ConfigError(f"unknown key {key} in {path}")
    base = path.absolute().parent
    return Config(
        watch=WatchConfig(**_table(data, "watch", base)),
        render=RenderConfig(**_table(data, "render", base)),
        output=OutputConfig(**_table(data, "output", base)),
        sinks=_sinks(data["sinks"], base) if "sinks" in data else SinksConfig(),
    )
