"""Contract tests for watch: poll_run, with a fake render and fake sinks."""

from __future__ import annotations

import logging
import os
from dataclasses import replace

import pytest
from helpers import snapshot, zip_bytes

from mjlab_video_progress import watch
from mjlab_video_progress.config import (
    Config,
    DocsConfig,
    OutputConfig,
    RenderConfig,
    SinksConfig,
    TelegramConfig,
    Trigger,
    WatchConfig,
)
from mjlab_video_progress.discovery import Run
from mjlab_video_progress.exceptions import (
    ConfigError,
    DiscoveryError,
    GpuError,
    RenderError,
    SinkError,
    WatcherConflict,
)
from mjlab_video_progress.scan import Checkpoint
from mjlab_video_progress.sinks import Delivery
from mjlab_video_progress.store import store_video
from mjlab_video_progress.watch import Session, poll_run, start
from mjlab_video_progress.watch import watch as watch_loop
from mjlab_video_progress.watchers import lock_run

RUN_NAME = "exp/2026-11-09_12-00-00"


class Bug(Exception):
    """Stands for any exception poll_run does not expect."""


@pytest.fixture
def cfg(tmp_path):
    return Config(
        watch=WatchConfig(every=100),
        render=RenderConfig(command=("play",), timeout_seconds=60),
        output=OutputConfig(dir=tmp_path / "out"),
    )


@pytest.fixture
def run(tmp_path):
    run_dir = tmp_path / "logs/rsl_rl" / RUN_NAME
    run_dir.mkdir(parents=True)
    return Run(run_dir=run_dir, task="Task-X")


def add_checkpoints(run, *iterations):
    for it in iterations:
        (run.run_dir / f"model_{it}.pt").write_bytes(zip_bytes())


class FakeRender:
    """Stands in for render_checkpoint: writes a video in the work dir, or raises."""

    def __init__(self, raises=None, on_call=None):
        self.raises, self.on_call, self.calls = raises, on_call, []

    def __call__(self, render_cfg, task, checkpoint, work_dir):
        self.calls.append((render_cfg, task, checkpoint, work_dir))
        if self.on_call:
            self.on_call(work_dir)
        if self.raises:
            raise self.raises
        video = work_dir / "videos/play/rl-video-step-0.mp4"
        video.parent.mkdir(parents=True, exist_ok=True)
        video.write_bytes(b"video")
        return video


class FakeSink:
    """Quacks like sinks.Sink: name, trigger, send."""

    def __init__(self, raises=None, trigger=None, name="fake"):
        self.raises, self.trigger, self.name, self.deliveries = raises, trigger, name, []

    def send(self, delivery):
        self.deliveries.append(delivery)
        if self.raises:
            raise self.raises


def stored_video(cfg, iteration):
    return cfg.output.dir / RUN_NAME / f"iter_{iteration:06d}" / "video.mp4"


def test_nothing_is_done_without_checkpoints(cfg, run):
    render, state = FakeRender(), {}
    poll_run(cfg, run, state, [FakeSink()], render)
    assert render.calls == [] and state == {}


@pytest.mark.parametrize(("last", "iterations"), [(None, (0, 50)), (100, (0, 50, 100, 150))])
def test_nothing_is_done_before_the_next_checkpoint_is_due(cfg, run, last, iterations):
    add_checkpoints(run, *iterations)
    render, state = FakeRender(), {run.run_dir: last}
    poll_run(cfg, run, state, [FakeSink()], render)
    assert render.calls == [] and state == {run.run_dir: last}


def test_due_checkpoint_is_rendered_stored_and_delivered(cfg, run):
    add_checkpoints(run, 0, 50, 100, 150)
    render, sink, state = FakeRender(), FakeSink(), {}
    poll_run(cfg, run, state, [sink], render)
    assert render.calls == [
        (
            cfg.render,
            "Task-X",
            Checkpoint(150, run.run_dir / "model_150.pt"),
            cfg.output.dir / RUN_NAME / ".work",
        )
    ]
    video = stored_video(cfg, 150)
    assert video.read_bytes() == b"video"
    assert sink.deliveries == [Delivery(video, "Task-X", run.run_dir, 150)]
    assert state == {run.run_dir: 150}


def test_several_due_renders_only_the_newest(cfg, run):
    add_checkpoints(run, *range(0, 501, 100))
    render = FakeRender()
    poll_run(cfg, run, {}, [FakeSink()], render)
    assert [call[2].iteration for call in render.calls] == [500]


# --- per-sink triggers --------------------------------------------------------------------------


def test_only_the_due_sinks_get_the_video(cfg, run):  # cfg.watch.every is 100
    add_checkpoints(run, 500)
    every_500, every_1000 = (
        FakeSink(trigger=Trigger(every=500)),
        FakeSink(trigger=Trigger(every=1000)),
    )
    inherits, render, state = FakeSink(), FakeRender(), {run.run_dir: 400}
    poll_run(cfg, run, state, [every_500, every_1000, inherits], render)
    assert len(render.calls) == 1
    assert [len(s.deliveries) for s in (every_500, every_1000, inherits)] == [1, 0, 1]
    add_checkpoints(run, 1000)
    poll_run(cfg, run, state, [every_500, every_1000, inherits], render)
    assert len(render.calls) == 2  # one render serves all three
    assert [len(s.deliveries) for s in (every_500, every_1000, inherits)] == [2, 1, 2]


def test_nothing_is_rendered_while_no_sink_is_due(cfg, run):
    add_checkpoints(run, 100, 200)
    render = FakeRender()
    poll_run(cfg, run, {}, [FakeSink(trigger=Trigger(every=1000))], render)
    assert render.calls == []  # watch.every (100) does not render for a sink that set its own


def test_without_sinks_watch_every_still_renders_and_stores(cfg, run):
    add_checkpoints(run, 100)
    poll_run(cfg, run, {}, [], FakeRender())
    assert stored_video(cfg, 100).exists()


def write_agent(run, text):
    (run.run_dir / "params").mkdir()
    (run.run_dir / "params/agent.yaml").write_text(text)


def test_count_and_last_use_the_run_span(cfg, run):
    write_agent(run, "max_iterations: 1000\nresume: false\n")  # targets 199, ..., 999
    add_checkpoints(run, 150)
    count, last, render, state = (
        FakeSink(trigger=Trigger(count=5)),
        FakeSink(trigger=Trigger(last=True)),
        FakeRender(),
        {run.run_dir: 0},
    )
    poll_run(cfg, run, state, [count, last], render)
    assert render.calls == []
    add_checkpoints(run, 200)
    poll_run(cfg, run, state, [count, last], render)
    assert (len(count.deliveries), len(last.deliveries)) == (1, 0)
    add_checkpoints(run, 999)
    poll_run(cfg, run, state, [count, last], render)
    assert (len(count.deliveries), len(last.deliveries)) == (2, 1)


def test_unknown_span_is_warned_once_and_every_still_works(cfg, run, caplog):
    add_checkpoints(run, 100)  # no params/agent.yaml
    last, inherits, state = FakeSink(trigger=Trigger(last=True)), FakeSink(), {}
    with caplog.at_level(logging.WARNING):
        poll_run(cfg, run, state, [last, inherits], FakeRender())
        add_checkpoints(run, 200)
        poll_run(cfg, run, state, [last, inherits], FakeRender())
    assert (len(last.deliveries), len(inherits.deliveries)) == (0, 2)
    assert caplog.text.count("cannot tell where") == 1


def test_a_failing_sink_is_named_in_the_warning(cfg, run, caplog):
    add_checkpoints(run, 100)
    with caplog.at_level(logging.WARNING):
        poll_run(cfg, run, {}, [FakeSink(raises=SinkError("boom"), name="telegram")], FakeRender())
    assert "iteration 100 to telegram failed: boom" in caplog.text


def test_state_is_per_run(cfg, run, tmp_path):
    add_checkpoints(run, 0, 100)
    render, other = FakeRender(), tmp_path / "logs/rsl_rl/exp/other-run"
    poll_run(cfg, run, {other: 5000}, [FakeSink()], render)
    assert len(render.calls) == 1


def test_iteration_is_marked_handled_before_the_render_starts(cfg, run):
    add_checkpoints(run, 0, 100)
    state, seen = {}, []
    render = FakeRender(on_call=lambda work_dir: seen.append(dict(state)))
    poll_run(cfg, run, state, [], render)
    assert seen == [{run.run_dir: 100}]


@pytest.mark.parametrize("error", [RenderError("play timed out"), FileNotFoundError("gone")])
def test_render_failure_is_logged_and_nothing_is_stored_or_delivered(cfg, run, caplog, error):
    add_checkpoints(run, 0, 100)
    sink, state = FakeSink(), {}
    with caplog.at_level(logging.WARNING):
        poll_run(cfg, run, state, [sink], FakeRender(raises=error))
    assert state == {run.run_dir: 100}  # consumed: not tried again
    assert sink.deliveries == [] and not stored_video(cfg, 100).exists()
    assert all(s in caplog.text for s in (RUN_NAME, "100", str(error)))


def test_store_failure_is_logged_and_nothing_is_delivered(cfg, run, caplog, monkeypatch):
    def full_disk(*args):
        raise OSError("no space left on device")

    monkeypatch.setattr(watch, "store_video", full_disk)
    add_checkpoints(run, 0, 100)
    sink = FakeSink()
    with caplog.at_level(logging.WARNING):
        poll_run(cfg, run, {}, [sink], FakeRender())
    assert sink.deliveries == [] and "no space left" in caplog.text


@pytest.mark.parametrize("error", [SinkError("telegram is down"), OSError("video vanished")])
def test_sink_failure_is_logged_and_the_other_sinks_still_run(cfg, run, caplog, error):
    add_checkpoints(run, 0, 100)
    failing, working, state = FakeSink(raises=error), FakeSink(), {}
    with caplog.at_level(logging.INFO):
        poll_run(cfg, run, state, [failing, working], FakeRender())
    assert len(working.deliveries) == 1 and stored_video(cfg, 100).exists()
    assert str(error) in caplog.text and state == {run.run_dir: 100}
    assert "delivered" in caplog.text and "1 of 2 sink(s)" in caplog.text


def test_success_is_logged(cfg, run, caplog):
    add_checkpoints(run, 0, 100)
    with caplog.at_level(logging.INFO):
        poll_run(cfg, run, {}, [FakeSink()], FakeRender())
    assert f"delivered {RUN_NAME} iteration 100 to 1 of 1 sink(s)" in caplog.text


def test_a_bug_in_a_sink_propagates_after_the_iteration_is_marked_handled(cfg, run):
    add_checkpoints(run, 0, 100)
    state = {}
    with pytest.raises(Bug):
        poll_run(cfg, run, state, [FakeSink(raises=Bug("bug"))], FakeRender())
    assert state == {run.run_dir: 100}


def test_work_dir_is_emptied_before_the_render_and_left_afterwards(cfg, run):
    add_checkpoints(run, 0, 100)
    work = cfg.output.dir / RUN_NAME / ".work"
    work.mkdir(parents=True)
    (work / "old.log").write_text("from the last render")
    seen = []
    poll_run(cfg, run, {}, [], FakeRender(on_call=lambda w: seen.append((w / "old.log").exists())))
    assert seen == [False]
    assert (work / "videos/play/rl-video-step-0.mp4").exists()


def test_work_dir_is_per_run_so_another_runs_play_log_survives(cfg, run, tmp_path):
    other = Run(run_dir=tmp_path / "logs/rsl_rl/exp/2026-11-10_08-00-00", task="Task-Y")
    other.run_dir.mkdir(parents=True)
    add_checkpoints(other, 100)
    add_checkpoints(run, 100)
    render = FakeRender()
    poll_run(cfg, other, {}, [], render)
    other_work = render.calls[0][3]
    (other_work / "play.log").write_text("other run")
    poll_run(cfg, run, {}, [], render)
    assert render.calls[1][3] != other_work
    assert (other_work / "play.log").read_text() == "other run"


def test_run_dir_that_vanished_propagates_without_rendering(cfg, run):
    run.run_dir.rmdir()
    render = FakeRender()
    with pytest.raises(FileNotFoundError):
        poll_run(cfg, run, {}, [FakeSink()], render)
    assert render.calls == []


def test_poll_leaves_the_logs_tree_identical(cfg, run, tmp_path):
    add_checkpoints(run, 0, 50, 100)
    logs = tmp_path / "logs"
    before = snapshot(logs)
    poll_run(cfg, run, {}, [FakeSink()], FakeRender())
    assert snapshot(logs) == before


# --- start ---------------------------------------------------------------------------------------

TOKEN = "123456:SECRET-token_value"


@pytest.fixture
def wcfg(cfg, tmp_path):
    """cfg with what start needs: the log root (for the directory fallback), a task, a poll time."""
    watch_cfg = replace(cfg.watch, poll_seconds=7, log_root=tmp_path / "logs/rsl_rl", task="Task-X")
    return replace(cfg, watch=watch_cfg)


def telegram_cfg(wcfg, **kwargs):
    return replace(wcfg, sinks=SinksConfig(telegram=TelegramConfig(chat_id=42, **kwargs)))


def no_processes(tmp_path):
    proc_root = tmp_path / "proc"
    proc_root.mkdir()
    return proc_root


def test_start_builds_a_docs_sink_with_its_trigger(wcfg, run, tmp_path, monkeypatch):
    docs = DocsConfig(path=tmp_path / "log.md", trigger=Trigger(last=True))
    got = []
    monkeypatch.setattr(watch, "deliver_docs", lambda cfg, delivery: got.append((cfg, delivery)))
    session = start(replace(wcfg, sinks=SinksConfig(docs=docs)), {}, no_processes(tmp_path))
    [sink] = session.sinks
    assert (sink.name, sink.trigger) == ("docs", Trigger(last=True))
    sink.send("delivery")
    assert got == [(docs, "delivery")]


def test_start_discovers_the_run_and_has_no_sinks_without_config(wcfg, run, tmp_path):
    session = start(wcfg, {}, no_processes(tmp_path))
    assert session.runs == [Run(run.run_dir, "Task-X")]
    assert session.state == {run.run_dir: None}
    assert session.sinks == []


def test_start_seeds_the_state_from_the_stored_videos(wcfg, run, tmp_path):
    video = tmp_path / "video.mp4"
    video.write_bytes(b"video")
    for iteration in (200, 300):
        store_video(video, wcfg.output.dir, run.run_dir, iteration)
    assert start(wcfg, {}, no_processes(tmp_path)).state == {run.run_dir: 300}


def test_start_without_a_run_waits_for_one(wcfg, tmp_path, caplog):  # no log root, no process
    with caplog.at_level(logging.INFO):
        session = start(wcfg, {}, no_processes(tmp_path))
    assert session.runs == [] and session.state == {} and session.locks == {}
    assert "waiting for a training" in caplog.text


def test_start_builds_a_telegram_sink_that_posts_with_the_token(wcfg, run, tmp_path):
    urls = []

    def post(url, headers, body):
        urls.append(url)
        return 200, b'{"ok": true}'

    session = start(telegram_cfg(wcfg), {"TELEGRAM_BOT_TOKEN": TOKEN}, no_processes(tmp_path), post)
    video = tmp_path / "video.mp4"
    video.write_bytes(b"video")
    assert len(session.sinks) == 1 and session.sinks[0].name == "telegram"
    session.sinks[0].send(Delivery(video, "Task-X", run.run_dir, 100))
    assert urls == [f"https://api.telegram.org/bot{TOKEN}/sendVideo"]


def test_start_gives_the_telegram_sink_its_trigger(wcfg, run, tmp_path):
    trigger = Trigger(count=5)
    cfg = telegram_cfg(wcfg, trigger=trigger)
    session = start(cfg, {"TELEGRAM_BOT_TOKEN": TOKEN}, no_processes(tmp_path))
    assert session.sinks[0].trigger == trigger


def test_session_repr_never_contains_the_token(wcfg, run, tmp_path):
    session = start(telegram_cfg(wcfg), {"TELEGRAM_BOT_TOKEN": TOKEN}, no_processes(tmp_path))
    assert TOKEN not in repr(session)


@pytest.mark.parametrize("name", ["TELEGRAM_BOT_TOKEN", "MY_BOT"])
def test_start_removes_the_token_variable_from_the_environment(wcfg, run, tmp_path, name):
    environ = {name: TOKEN, "OTHER": "x"}
    start(telegram_cfg(wcfg, token_env=name), environ, no_processes(tmp_path))
    assert environ == {"OTHER": "x"}


def test_start_empties_os_environ_by_default(wcfg, run, tmp_path, monkeypatch):
    monkeypatch.setenv("TELEGRAM_BOT_TOKEN", TOKEN)  # what a child process such as play inherits
    start(telegram_cfg(wcfg), proc_root=no_processes(tmp_path))
    assert "TELEGRAM_BOT_TOKEN" not in os.environ


def test_start_leaves_the_environment_alone_when_the_token_comes_from_a_file(wcfg, run, tmp_path):
    token_file = tmp_path / "token"
    token_file.write_text(TOKEN + "\n")
    token_file.chmod(0o600)
    environ = {"TELEGRAM_BOT_TOKEN": "unrelated"}
    start(telegram_cfg(wcfg, token_file=token_file), environ, no_processes(tmp_path))
    assert environ == {"TELEGRAM_BOT_TOKEN": "unrelated"}


def test_start_refuses_a_missing_token(wcfg, run, tmp_path):
    with pytest.raises(ConfigError, match="TELEGRAM_BOT_TOKEN"):
        start(telegram_cfg(wcfg), {}, no_processes(tmp_path))


# --- watch ---------------------------------------------------------------------------------------


class Stop(Exception):
    """Ends the endless loop in a test."""


def stopping_after(passes, sleeps, between=lambda n: None):
    """A fake sleep: records its argument, runs `between(n)`, raises Stop on the last call."""

    def sleep(seconds):
        sleeps.append(seconds)
        between(len(sleeps))
        if len(sleeps) >= passes:
            raise Stop

    return sleep


def second_run(run):
    run_dir = run.run_dir.parent / "2026-11-09_13-00-00"
    run_dir.mkdir()
    return Run(run_dir, "Task-X")


def test_watch_polls_then_sleeps_poll_seconds_until_stopped(wcfg, run):
    add_checkpoints(run, 0, 100)
    render, sleeps = FakeRender(), []
    session = Session([run], {run.run_dir: None}, [FakeSink()])

    def new_checkpoint_after_the_first_pass(n):
        if n == 1:
            add_checkpoints(run, 200)

    sleep = stopping_after(3, sleeps, new_checkpoint_after_the_first_pass)
    with pytest.raises(Stop):
        watch_loop(wcfg, session, sleep, render)
    assert sleeps == [7, 7, 7]
    assert [call[2].iteration for call in render.calls] == [100, 200]  # nothing new in pass 3


def test_watch_handles_the_runs_in_order_and_one_at_a_time(wcfg, run):
    other = second_run(run)
    add_checkpoints(run, 0, 100)
    add_checkpoints(other, 0, 100)
    events, fake = [], FakeRender()

    def render(render_cfg, task, checkpoint, work_dir):
        events.append(("enter", checkpoint.path.parent.name))
        video = fake(render_cfg, task, checkpoint, work_dir)
        events.append(("exit", checkpoint.path.parent.name))
        return video

    session = Session([run, other], {run.run_dir: None, other.run_dir: None}, [])
    with pytest.raises(Stop):
        watch_loop(wcfg, session, stopping_after(1, []), render)
    first, second = run.run_dir.name, other.run_dir.name
    assert events == [("enter", first), ("exit", first), ("enter", second), ("exit", second)]


def test_a_bug_in_one_run_is_logged_and_the_other_runs_and_later_passes_go_on(wcfg, run, caplog):
    other = second_run(run)
    add_checkpoints(run, 0, 100)
    add_checkpoints(other, 0, 100)
    fake, sink, rendered = FakeRender(), FakeSink(), []

    def render(render_cfg, task, checkpoint, work_dir):
        rendered.append(checkpoint.path.parent.name)
        if checkpoint.path.parent == run.run_dir:
            raise Bug("render blew up")
        return fake(render_cfg, task, checkpoint, work_dir)

    session = Session([run, other], {run.run_dir: None, other.run_dir: None}, [sink])
    with caplog.at_level(logging.ERROR), pytest.raises(Stop):
        watch_loop(wcfg, session, stopping_after(2, []), render)
    assert [d.run_dir for d in sink.deliveries] == [other.run_dir]  # the other run still ran
    assert rendered == [run.run_dir.name, other.run_dir.name]  # and nothing was retried in pass 2
    assert "render blew up" in caplog.text and run.run_dir.name in caplog.text
    assert all(record.exc_info for record in caplog.records)  # with the traceback


@pytest.mark.parametrize("where", ["sleep", "render"])
def test_watch_does_not_swallow_ctrl_c(wcfg, run, where):
    add_checkpoints(run, 0, 100)
    session = Session([run], {run.run_dir: None}, [])

    def interrupt(*args):
        raise KeyboardInterrupt

    sleep = interrupt if where == "sleep" else stopping_after(5, [])
    render = interrupt if where == "render" else FakeRender()
    with pytest.raises(KeyboardInterrupt):
        watch_loop(wcfg, session, sleep, render)


# --- GPU gate ------------------------------------------------------------------------------------


def test_too_little_free_gpu_memory_defers_the_render(cfg, run, monkeypatch, caplog):
    add_checkpoints(run, 100)
    seen = []
    monkeypatch.setattr(watch, "free_mib", lambda args: seen.append(args) or 2047)
    render, state = FakeRender(), {}
    with caplog.at_level(logging.INFO):
        poll_run(cfg, run, state, [FakeSink()], render)
    assert seen == [cfg.render.extra_args]
    assert render.calls == [] and state == {}  # not marked handled: the next pass tries again
    assert "deferring exp/2026-11-09_12-00-00 iteration 100: 2047 MiB free" in caplog.text
    monkeypatch.setattr(watch, "free_mib", lambda args: 2048)
    poll_run(cfg, run, state, [FakeSink()], render)
    assert len(render.calls) == 1 and state == {run.run_dir: 100}


def test_gate_is_not_asked_when_nothing_is_due(cfg, run, monkeypatch):
    monkeypatch.setattr(watch, "free_mib", lambda args: pytest.fail("asked"))
    poll_run(cfg, run, {}, [], FakeRender())


def test_a_failing_gpu_check_renders_anyway(cfg, run, monkeypatch, caplog):
    add_checkpoints(run, 100)

    def broken(args):
        raise GpuError("nvidia-smi could not read the free memory of GPU 0: boom")

    monkeypatch.setattr(watch, "free_mib", broken)
    render = FakeRender()
    with caplog.at_level(logging.WARNING):
        poll_run(cfg, run, {}, [], render)
    assert len(render.calls) == 1
    assert "rendering anyway" in caplog.text and "boom" in caplog.text


# --- one watcher per run ------------------------------------------------------------------------


def test_start_holds_the_run_lock_for_the_session(wcfg, run, tmp_path):
    session = start(wcfg, {}, no_processes(tmp_path))
    run_out = wcfg.output.dir / RUN_NAME
    assert lock_run(run_out) is None
    for lock in session.locks.values():
        lock.close()
    assert lock_run(run_out) is not None


def test_start_refuses_a_run_another_watcher_holds(wcfg, run, tmp_path):
    held = lock_run(wcfg.output.dir / RUN_NAME)
    try:
        with pytest.raises(WatcherConflict, match=f"{RUN_NAME} is already watched"):
            start(wcfg, {}, no_processes(tmp_path))
    finally:
        held.close()


# --- picking up and dropping runs ----------------------------------------------------------------


class FakeDiscover:
    """Stands in for discover_runs: returns (or raises) the next item, then repeats the last."""

    def __init__(self, *results):
        self.results = list(results)

    def __call__(self):
        result = self.results.pop(0) if len(self.results) > 1 else self.results[0]
        if isinstance(result, Exception):
            raise result
        return result


@pytest.fixture
def sessions():
    """Sessions a test registers here have their locks closed afterwards (they are per process)."""
    made = []
    yield made
    for session in made:
        for lock in session.locks.values():
            lock.close()


def test_watch_picks_up_a_new_run_and_drops_an_ended_one_after_its_last_poll(wcfg, run, sessions):
    other = second_run(run)
    add_checkpoints(run, 100)
    add_checkpoints(other, 100)
    session = Session([], {}, [], discover=FakeDiscover([run], [other]))
    sessions.append(session)
    render = FakeRender()
    with pytest.raises(Stop):
        watch_loop(wcfg, session, stopping_after(2, []), render)
    rendered = [call[2].path.parent for call in render.calls]
    assert rendered == [run.run_dir, other.run_dir]  # pass 2 still polled `run`, then dropped it
    assert session.runs == [other] and list(session.state) == [other.run_dir]
    assert list(session.locks) == [other.run_dir]
    assert lock_run(wcfg.output.dir / RUN_NAME) is not None  # the dropped run's lock is free


def test_refresh_seeds_a_new_run_from_its_stored_videos(wcfg, run, tmp_path, sessions):
    video = tmp_path / "video.mp4"
    video.write_bytes(b"video")
    store_video(video, wcfg.output.dir, run.run_dir, 300)
    session = Session([], {}, [], discover=FakeDiscover([run]))
    sessions.append(session)
    assert watch.refresh(wcfg, session) == []
    assert session.state == {run.run_dir: 300}


def test_refresh_keeps_the_runs_while_discovery_fails_and_logs_a_message_once(
    wcfg, run, caplog, sessions
):
    session = Session([], {}, [], discover=FakeDiscover([run], DiscoveryError("no training")))
    sessions.append(session)
    watch.refresh(wcfg, session)
    with caplog.at_level(logging.INFO):
        assert watch.refresh(wcfg, session) == [] and watch.refresh(wcfg, session) == []
    assert session.runs == [run]
    assert caplog.text.count("no training") == 1


def test_refresh_skips_a_run_another_watcher_holds_until_it_is_free(wcfg, run, caplog, sessions):
    held = lock_run(wcfg.output.dir / RUN_NAME)
    session = Session([], {}, [], discover=FakeDiscover([run]))
    sessions.append(session)
    with caplog.at_level(logging.WARNING):
        watch.refresh(wcfg, session)
        watch.refresh(wcfg, session)
    assert session.runs == []
    assert caplog.text.count(f"{RUN_NAME} is already watched") == 1
    held.close()
    watch.refresh(wcfg, session)
    assert session.runs == [run]


def test_a_failing_refresh_is_logged_and_the_runs_are_still_polled(wcfg, run, caplog):
    def broken():
        raise Bug("discovery blew up")

    add_checkpoints(run, 100)
    session = Session([run], {run.run_dir: None}, [], discover=broken)
    render = FakeRender()
    with caplog.at_level(logging.ERROR), pytest.raises(Stop):
        watch_loop(wcfg, session, stopping_after(1, []), render)
    assert len(render.calls) == 1 and "discovery blew up" in caplog.text
