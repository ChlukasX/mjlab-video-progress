"""Sinks: what a sink is and what it is handed for one stored video.

Contract:

- ``Delivery(video, task, run_dir, iteration)`` is frozen. ``video`` is the stored mp4 (see
  ``store``), ``task`` the mjlab task name, ``run_dir`` the run's dir in the logs (a sink uses
  only its last two names, experiment and run, and never touches it) and ``iteration`` the
  checkpoint iteration the video shows.
- ``Sink(name, send, trigger=None)`` is frozen. ``send(delivery)`` delivers; ``trigger`` says
  which iterations the sink wants (``config.Trigger``; ``None`` means ``watch.every``); ``name``
  is used in log lines. ``send`` is left out of the repr (a closure can hold a token).
- A sink delivers the video only (v1). It raises ``SinkError`` when it cannot deliver and never
  writes under ``logs/`` or ``wandb/``.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path

from mjlab_video_progress.config import Trigger


@dataclass(frozen=True)
class Delivery:
    video: Path
    task: str
    run_dir: Path
    iteration: int


@dataclass(frozen=True)
class Sink:
    name: str
    send: Callable[[Delivery], None] = field(repr=False)
    trigger: Trigger | None = None  # None: watch.every
