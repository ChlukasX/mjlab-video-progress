"""Watch: find the runs, then poll them, render what is due, store it and hand it to the sinks.

Contract:

- ``start(cfg, environ=None, proc_root=Path("/proc"), post=urlopen_post)`` returns a
  ``Session(runs, state, sinks, locks, discover)``. In this order it: reads the Telegram token if
  ``cfg.sinks.telegram`` is set (``read_token``; a problem raises ``ConfigError``) and, when the
  token came from the environment (no ``token_file``), removes that variable from ``environ``
  (``os.environ`` by default) so ``play`` never inherits it; sets ``discover`` to
  ``discover_runs(cfg.watch.log_root, cfg.watch.task, proc_root)`` and calls it once. A
  ``DiscoveryError`` is logged and the session starts with no run (it waits for a training);
  otherwise it takes each run's lock (``watchers.lock_run`` on its output dir; if another watcher
  holds one, it releases the ones it took and raises ``WatcherConflict`` naming the run and the
  holder's pid from ``watchers.find_watchers``) and seeds ``state[run_dir]`` with
  ``last_stored_iteration(cfg.output.dir, run_dir)`` (``None`` when nothing is stored). It builds
  the sinks list: ``Sink("telegram", ...)`` (using ``post``) and ``Sink("docs", ...)``
  (``docs.deliver_docs``), each with its table's trigger, for each table configured.
  ``Session.locks`` maps each run dir to its open lock file, held while the run is watched.
  The Telegram sink is a closure, not a ``functools.partial``, so ``repr(session)`` never contains
  the token.
- ``refresh(cfg, session)`` calls ``session.discover()`` (nothing when it is ``None``, as in a
  hand-built session) and adds each run not yet watched whose lock it gets, seeded as in
  ``start``. A run another watcher holds is skipped (warned once per run) and tried again on the
  next refresh. It returns the watched runs discovery no longer finds (their training ended)
  without removing them. A ``DiscoveryError`` (no training, or one still building its env) means
  no change and returns ``[]``; it is logged at INFO when its message changes.
- ``watch(cfg, session, sleep=time.sleep, render=render_checkpoint)`` loops forever: each pass
  calls ``refresh``, then ``poll_run`` for every run in ``session.runs`` order, one at a time
  (renders never overlap), then drops the runs ``refresh`` returned (after that last poll, so a
  checkpoint saved just before the training ended is not missed; state and lock released), then
  ``sleep(cfg.watch.poll_seconds)``. An ``Exception`` from ``refresh`` or one run's pass is logged
  with its traceback and the loop goes on; nothing else is caught, so ``KeyboardInterrupt`` and
  ``SystemExit`` (Ctrl-C, SIGTERM) end it, and ``render_checkpoint`` stops its ``play`` on the
  way out. It never returns normally.

- ``poll_run(cfg, run, state, sinks, render=render_checkpoint)`` does one pass for one run.
  ``state`` maps ``run.run_dir`` to the last iteration handled (a missing key means none yet) and
  is updated in place. It scans the run dir and takes the newest checkpoint. The due sinks are
  those whose trigger (``None``: ``Trigger(every=cfg.watch.every)``) ``scan.is_due`` accepts for
  it; without sinks, ``Trigger(every=cfg.watch.every)`` alone decides whether to render and
  store. The run's ``run_span`` is read only when a trigger uses ``count`` or ``last``, once per
  run dir for the life of the process (``agent.yaml`` is written before the first checkpoint);
  a failure is logged once as a warning and those targets are skipped (``span=None``). Nothing
  due: it returns. Otherwise, for that newest checkpoint:
  0. the GPU gate: ``gpu.free_mib(cfg.render.extra_args)`` (looked up on this module at call
     time, so tests can replace ``watch.free_mib``). Below ``cfg.render.min_free_gpu_mib`` it
     logs and returns without touching ``state``, so the next pass tries again (the checkpoint
     is deferred, not lost; a newer due one may replace it). ``None`` (no ``nvidia-smi``) means
     no gate. A ``GpuError`` is logged as a warning and the render goes ahead;
  1. it records that iteration in ``state`` **before** rendering, so whatever fails afterwards the
     same checkpoint is never tried again (no retry storm; the next attempt is the next due
     checkpoint);
  2. it removes the run's work dir ``<cfg.output.dir>/<experiment>/<run>/.work`` and calls
     ``render(cfg.render, run.task, checkpoint, <that work dir>)``, which recreates it; the work
     dir is left behind afterwards, so the run's last ``play.log`` can be read after a success or
     a failure. One work dir per run, so watchers sharing an output dir never touch each other's;
     two watchers on the same run still would;
  3. it stores the video with ``store_video(video, cfg.output.dir, run.run_dir, iteration)``;
  4. it calls ``send`` of each due sink (only those) with ``Delivery(stored video, run.task,
     run.run_dir, iteration)``. One render serves every due sink.
  A ``RenderError`` or ``OSError`` from steps 2-3 is logged as a warning (run, iteration, the
  error) and the pass ends: nothing is delivered. A ``SinkError`` or ``OSError`` from one sink is
  logged and the other sinks still run; the stored video stays. Any other exception (a bug) and
  an ``OSError`` from scanning (the run dir vanished) propagate; the loop that calls this decides.
- Logging is stdlib ``logging``.
- Read-only on the run dir; writes only under ``cfg.output.dir`` (hard rule 1).
"""

from __future__ import annotations

import functools
import logging
import os
import shutil
import time
from collections.abc import Callable, MutableMapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import IO

from mjlab_video_progress.config import Config, RenderConfig, Trigger
from mjlab_video_progress.discovery import Run, discover_runs
from mjlab_video_progress.docs import deliver_docs
from mjlab_video_progress.exceptions import (
    DiscoveryError,
    GpuError,
    RenderError,
    SinkError,
    WatcherConflict,
)
from mjlab_video_progress.gpu import free_mib
from mjlab_video_progress.render import render_checkpoint
from mjlab_video_progress.scan import Checkpoint, is_due, run_span, scan_checkpoints
from mjlab_video_progress.sinks import Delivery, Sink
from mjlab_video_progress.store import last_stored_iteration, run_output_dir, store_video
from mjlab_video_progress.telegram import Post, deliver_telegram, read_token, urlopen_post
from mjlab_video_progress.watchers import LOCK_NAME, find_watchers, lock_run

log = logging.getLogger(__name__)


def run_name(run: Run) -> str:
    return f"{run.run_dir.parent.name}/{run.run_dir.name}"


Render = Callable[[RenderConfig, str, Checkpoint, Path], Path]


@functools.cache  # ponytail: never invalidated, failures too; agent.yaml is written once
def _span(run_dir: Path) -> tuple[int, int] | None:
    try:
        return run_span(run_dir)
    except (OSError, ValueError) as e:
        log.warning("cannot tell where %s ends, skipping its count/last targets: %s", run_dir, e)
        return None


def poll_run(
    cfg: Config,
    run: Run,
    state: dict[Path, int | None],
    sinks: Sequence[Sink],
    render: Render = render_checkpoint,
) -> None:
    checkpoints = scan_checkpoints(run.run_dir)
    if not checkpoints:
        return
    due, last = checkpoints[-1], state.get(run.run_dir)
    default = Trigger(every=cfg.watch.every)
    triggers = [sink.trigger or default for sink in sinks] or [default]  # no sink: store only
    span = _span(run.run_dir) if any(t.count or t.last for t in triggers) else None
    hits = [is_due(t, last, due.iteration, span) for t in triggers]
    if not any(hits):
        return
    due_sinks = [sink for sink, hit in zip(sinks, hits, strict=False) if hit]
    name = run_name(run)
    try:
        free = free_mib(cfg.render.extra_args)
    except GpuError as e:  # ponytail: fail open, a broken nvidia-smi must not stop all renders
        log.warning("GPU check for %s failed, rendering anyway: %s", name, e)
        free = None
    if free is not None and free < cfg.render.min_free_gpu_mib:
        # ponytail: logged every pass while deferred; log once per checkpoint if it gets noisy
        log.info(
            "deferring %s iteration %d: %d MiB free on the GPU, need %d",
            name,
            due.iteration,
            free,
            cfg.render.min_free_gpu_mib,
        )
        return
    state[run.run_dir] = due.iteration  # before the render: whatever fails, never tried again
    work_dir = run_output_dir(cfg.output.dir, run.run_dir) / ".work"  # per run: watchers can share
    try:
        shutil.rmtree(work_dir, ignore_errors=True)
        video = render(cfg.render, run.task, due, work_dir)
        stored = store_video(video, cfg.output.dir, run.run_dir, due.iteration)
    except (RenderError, OSError) as e:
        log.warning("render of %s iteration %d failed: %s", name, due.iteration, e)
        return
    log.info("stored %s iteration %d at %s", name, due.iteration, stored)
    delivery = Delivery(stored, run.task, run.run_dir, due.iteration)
    delivered = 0
    for sink in due_sinks:
        try:
            sink.send(delivery)
        except (SinkError, OSError) as e:
            log.warning(
                "delivery of %s iteration %d to %s failed: %s", name, due.iteration, sink.name, e
            )
        else:
            delivered += 1
    if delivered:
        log.info(
            "delivered %s iteration %d to %d of %d sink(s)",
            name,
            due.iteration,
            delivered,
            len(due_sinks),
        )


@dataclass
class Session:
    runs: list[Run]
    state: dict[Path, int | None]
    sinks: list[Sink]
    locks: dict[Path, IO[bytes]] = field(default_factory=dict)  # closing one frees its run
    discover: Callable[[], list[Run]] | None = None  # None: the runs never change
    last_error: str | None = field(default=None, repr=False)  # discovery, logged when it changes
    refused: set[Path] = field(default_factory=set, repr=False)  # held elsewhere, warned once


def start(
    cfg: Config,
    environ: MutableMapping[str, str] | None = None,
    proc_root: Path = Path("/proc"),
    post: Post = urlopen_post,
) -> Session:
    environ = os.environ if environ is None else environ
    sinks: list[Sink] = []
    telegram = cfg.sinks.telegram
    if telegram is not None:
        token = read_token(telegram, environ)
        if telegram.token_file is None:
            environ.pop(telegram.token_env, None)  # play, started later, must not inherit it

        def send(delivery: Delivery) -> None:  # a closure, not a partial: its repr hides the token
            deliver_telegram(telegram, token, delivery, post)

        sinks.append(Sink("telegram", send, telegram.trigger))
    if cfg.sinks.docs is not None:
        docs = cfg.sinks.docs
        sinks.append(Sink("docs", functools.partial(deliver_docs, docs), docs.trigger))

    def discover() -> list[Run]:
        return discover_runs(cfg.watch.log_root, cfg.watch.task, proc_root)

    session = Session([], {}, sinks, discover=discover)
    try:
        runs = discover()
    except DiscoveryError as e:
        log.info("no run to watch yet, waiting for a training: %s", e)
        session.last_error = str(e)
        return session
    for run in runs:
        if not _take(cfg, session, run):
            for held in session.locks.values():
                held.close()
            raise WatcherConflict(_conflict(run_output_dir(cfg.output.dir, run.run_dir), run))
    return session


def _take(cfg: Config, session: Session, run: Run) -> bool:
    """Lock, seed and add the run; False when another watcher holds it."""
    lock = lock_run(run_output_dir(cfg.output.dir, run.run_dir))
    if lock is None:
        return False
    session.runs.append(run)
    session.locks[run.run_dir] = lock
    session.state[run.run_dir] = last_stored_iteration(cfg.output.dir, run.run_dir)
    return True


def _conflict(run_out: Path, run: Run) -> str:
    lock = run_out / LOCK_NAME
    pids = [str(w.pid) for w in find_watchers() if lock in w.locks]
    by = f" by pid {', '.join(pids)}" if pids else ""
    return f"{run_name(run)} is already watched{by} (see `mjlab-video-progress ps`)"


def refresh(cfg: Config, session: Session) -> list[Run]:
    if session.discover is None:
        return []
    try:
        found = session.discover()
    except DiscoveryError as e:
        if str(e) != session.last_error:
            log.info("no new run: %s", e)
            session.last_error = str(e)
        return []
    session.last_error = None
    watched = {run.run_dir for run in session.runs}
    for run in found:
        if run.run_dir in watched:
            continue
        if _take(cfg, session, run):
            session.refused.discard(run.run_dir)
            log.info("now watching %s", run_name(run))
        elif run.run_dir not in session.refused:
            session.refused.add(run.run_dir)
            log.warning("skipping %s", _conflict(run_output_dir(cfg.output.dir, run.run_dir), run))
    found_dirs = {run.run_dir for run in found}
    return [run for run in session.runs if run.run_dir not in found_dirs]


def _drop(session: Session, run: Run) -> None:
    session.runs.remove(run)
    session.state.pop(run.run_dir, None)
    lock = session.locks.pop(run.run_dir, None)
    if lock is not None:
        lock.close()
    log.info("stopped watching %s: its training is no longer found", run_name(run))


def watch(
    cfg: Config,
    session: Session,
    sleep: Callable[[float], None] = time.sleep,
    render: Render = render_checkpoint,
) -> None:
    while True:
        try:
            gone = refresh(cfg, session)
        except Exception:  # e.g. an output dir it cannot create: try again next pass
            log.exception("looking for new runs failed")
            gone = []
        for run in session.runs:
            try:
                poll_run(cfg, run, session.state, session.sinks, render)
            except Exception:  # a bug costs this pass of this run, not the watcher
                log.exception("pass for %s failed", run_name(run))
        for run in gone:  # after their last poll: a checkpoint saved at the end still counts
            _drop(session, run)
        sleep(cfg.watch.poll_seconds)
