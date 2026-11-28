"""Scan: list the finished checkpoints in a run dir and decide when a sink wants a video.

Contract:

- ``scan_checkpoints(run_dir)`` returns a ``Checkpoint(iteration, path)`` for every regular file
  named exactly ``model_<int>.pt`` directly in ``run_dir``, sorted by iteration (numerically;
  ``model_0.pt`` counts). Everything else is ignored: other names (``*.onnx``, ``policy.pt``,
  ``model_5.pt.tmp``), directories (even one named ``model_7.pt``) and subdirectories.
- Only finished files are returned. mjlab writes a checkpoint in place with ``torch.save``
  (a zip whose end record is written last), so a file without a valid zip end record is still
  being written and is skipped; the next scan sees it once complete.
- A missing or unreadable ``run_dir`` raises ``OSError`` (``FileNotFoundError`` if missing).
- Read-only on the run dir (hard rule 1): lists the directory and reads the tail of each
  matching file; never writes or changes mtimes.
- ``run_span(run_dir)`` returns ``(start, end)``, the first and the final iteration of the run,
  from ``<run_dir>/params/agent.yaml`` (read-only): ``end = start + max_iterations - 1``, with
  ``start`` 0, or the ``N`` of ``load_checkpoint: model_N.pt`` when ``resume: true``. Checked
  against real fresh and resumed runs: their final checkpoint is ``model_<end>.pt``. Only
  top-level unquoted scalars are read (no yaml parser). A missing file raises ``OSError``; no
  ``max_iterations``, or a resume from a checkpoint pattern (``model_.*.pt``), raises
  ``ValueError``.
- ``is_due(trigger, last_rendered, newest, span)`` is pure: True when ``trigger`` has a target
  iteration ``t`` with ``last_rendered < t <= newest`` (``last_rendered=None`` means nothing yet).
  Targets: ``every`` N gives N, 2N, 3N, ... (a fixed grid, so the first render waits for
  iteration N, and a resumed run with nothing rendered is due at once); ``count`` K gives
  ``start + k * (end - start) // K`` for k = 1..K (the K-th is ``end``); ``last`` gives ``end``.
  ``span`` is ``run_span``'s ``(start, end)``; ``None`` (unknown) means ``count`` and ``last``
  have no targets. A target between two checkpoints is met by the first checkpoint after it.
  Several targets passed at once still mean one render, of ``newest``.
"""

from __future__ import annotations

import re
import zipfile
from dataclasses import dataclass
from pathlib import Path

from mjlab_video_progress.config import Trigger

_NAME = re.compile(r"model_([0-9]+)\.pt")


@dataclass(frozen=True)
class Checkpoint:
    iteration: int
    path: Path


def scan_checkpoints(run_dir: Path) -> list[Checkpoint]:
    found = []
    for path in Path(run_dir).iterdir():
        m = _NAME.fullmatch(path.name)
        # is_zipfile reads only the file's tail and is False for a file still being written.
        if m and path.is_file() and zipfile.is_zipfile(path):
            found.append(Checkpoint(int(m[1]), path))
    return sorted(found, key=lambda c: c.iteration)


_AGENT_KEY = re.compile(r"^(max_iterations|resume|load_checkpoint):[ \t]*(\S*)[ \t]*$", re.M)


def run_span(run_dir: Path) -> tuple[int, int]:
    path = Path(run_dir) / "params" / "agent.yaml"
    # ponytail: top-level scalar lines only; a yaml parser once mjlab writes these differently
    keys = dict(_AGENT_KEY.findall(path.read_text()))
    total = keys.get("max_iterations", "")
    if not total.isdigit():
        raise ValueError(f"no max_iterations in {path}")
    start = 0
    if keys.get("resume") == "true":
        m = _NAME.fullmatch(keys.get("load_checkpoint", ""))
        if m is None:
            raise ValueError(
                f"{path} resumes from {keys.get('load_checkpoint')!r}, not one model_<N>.pt"
            )
        start = int(m[1])
    return start, start + int(total) - 1


def is_due(
    trigger: Trigger, last_rendered: int | None, newest: int, span: tuple[int, int] | None
) -> bool:
    low = -1 if last_rendered is None else last_rendered
    every = trigger.every
    if every is not None and newest // every > max(low, 0) // every:
        return True
    if span is None:
        return False
    start, end = span
    targets = [end] if trigger.last else []
    if trigger.count is not None:
        targets += [start + k * (end - start) // trigger.count for k in range(1, trigger.count + 1)]
    return any(low < t <= newest for t in targets)
