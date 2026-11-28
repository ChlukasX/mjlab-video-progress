"""Contract tests for scan: scan_checkpoints, run_span and is_due."""

from __future__ import annotations

import pytest
from helpers import snapshot, zip_bytes

from mjlab_video_progress.config import Trigger
from mjlab_video_progress.scan import Checkpoint, is_due, run_span, scan_checkpoints


def add_ckpt(run_dir, name, data=None):
    path = run_dir / name
    path.write_bytes(zip_bytes() if data is None else data)
    return path


def test_empty_run_dir_returns_empty_list(tmp_path):
    assert scan_checkpoints(tmp_path) == []


def test_sorted_numerically_and_includes_iteration_zero(tmp_path):
    for it in (100, 0, 50, 1000, 9):  # lexical order would put 1000 before 9
        add_ckpt(tmp_path, f"model_{it}.pt")
    assert scan_checkpoints(tmp_path) == [
        Checkpoint(it, tmp_path / f"model_{it}.pt") for it in (0, 9, 50, 100, 1000)
    ]


def test_ignores_entries_that_are_not_model_n_pt(tmp_path):
    add_ckpt(tmp_path, "model_50.pt")
    for name in [
        "model_5.pt.tmp",
        "model_x.pt",
        "model_1_backup.pt",
        "model_.pt",
        "policy.pt",
        "run.onnx",
    ]:
        add_ckpt(tmp_path, name)  # complete files: only the name rules them out
    for name in ["model_7.pt", "params", "videos"]:
        (tmp_path / name).mkdir()
    assert scan_checkpoints(tmp_path) == [Checkpoint(50, tmp_path / "model_50.pt")]


@pytest.mark.parametrize("cut", [0, 10, "half", "all but last byte"])
def test_incomplete_checkpoint_is_skipped(tmp_path, cut):
    data = zip_bytes()
    cut = {"half": len(data) // 2, "all but last byte": len(data) - 1}.get(cut, cut)
    add_ckpt(tmp_path, "model_50.pt")
    add_ckpt(tmp_path, "model_100.pt", data[:cut])  # still being written
    assert scan_checkpoints(tmp_path) == [Checkpoint(50, tmp_path / "model_50.pt")]


def test_scan_leaves_logs_tree_identical(tmp_path):
    add_ckpt(tmp_path, "model_0.pt")
    add_ckpt(tmp_path, "model_50.pt", zip_bytes()[:100])
    (tmp_path / "videos/play").mkdir(parents=True)
    before = snapshot(tmp_path)
    scan_checkpoints(tmp_path)
    assert snapshot(tmp_path) == before


def test_missing_run_dir_raises(tmp_path):
    with pytest.raises(FileNotFoundError):
        scan_checkpoints(tmp_path / "gone")


# --- run_span ------------------------------------------------------------------------------------


def write_agent(run_dir, text):
    (run_dir / "params").mkdir(parents=True, exist_ok=True)
    (run_dir / "params/agent.yaml").write_text(text)


# Shapes copied from real mjlab runs (fresh: final model_999; resumed: final model_56197).
FRESH = "seed: 42\nmax_iterations: 1000\nsave_interval: 50\nresume: false\nload_run: .*\n"
RESUMED = (
    "max_iterations: 6000\nobs_groups:\n  actor: !!python/tuple\n  - actor\n"
    "resume: true\nload_run: 2026-11-23_00-00-00_init\nload_checkpoint: model_50198.pt\n"
)


@pytest.mark.parametrize(("text", "span"), [(FRESH, (0, 999)), (RESUMED, (50198, 56197))])
def test_run_span_from_agent_yaml(tmp_path, text, span):
    write_agent(tmp_path, text)
    assert run_span(tmp_path) == span


def test_run_span_ignores_nested_keys(tmp_path):
    write_agent(tmp_path, "algorithm:\n  max_iterations: 5\nmax_iterations: 10\n")
    assert run_span(tmp_path) == (0, 9)


@pytest.mark.parametrize(
    "text",
    [
        "seed: 1\n",  # no max_iterations
        "max_iterations: many\n",
        "max_iterations: 10\nresume: true\nload_checkpoint: model_.*.pt\n",  # a pattern
        "max_iterations: 10\nresume: true\n",
    ],
)
def test_run_span_unknown_raises_value_error(tmp_path, text):
    write_agent(tmp_path, text)
    with pytest.raises(ValueError):
        run_span(tmp_path)


def test_run_span_missing_file_raises_os_error(tmp_path):
    with pytest.raises(FileNotFoundError):
        run_span(tmp_path)


def test_run_span_leaves_logs_tree_identical(tmp_path):
    write_agent(tmp_path, FRESH)
    before = snapshot(tmp_path)
    run_span(tmp_path)
    assert snapshot(tmp_path) == before


# --- is_due --------------------------------------------------------------------------------------

EVERY_100 = Trigger(every=100)


@pytest.mark.parametrize(
    ("last", "newest", "due"),
    [
        (None, 50, False),  # the first target is 100
        (None, 100, True),
        (0, 50, False),
        (0, 100, True),
        (100, 150, False),
        (100, 200, True),
        (150, 199, False),  # a fixed grid: after 150 the next target is 200, not 250
        (150, 200, True),
        (100, 100, False),  # the one just rendered is never due again
        (500, 100, False),
        (None, 56200, True),  # a resumed run with nothing rendered is due at once
    ],
)
def test_every_is_a_fixed_grid(last, newest, due):
    assert is_due(EVERY_100, last, newest, None) is due


def test_every_not_a_multiple_of_save_interval_fires_at_the_next_checkpoint():
    assert is_due(EVERY_100, None, 150, None)  # save_interval 150: target 100 met at 150
    assert is_due(EVERY_100, 150, 300, None)  # targets 200 and 300, one render


@pytest.mark.parametrize(
    ("last", "newest", "due"),
    [
        (None, 150, False),
        (None, 199, True),  # targets 199, 399, 599, 799, 999
        (199, 350, False),
        (350, 400, True),
        (950, 999, True),  # the 5th target is the final checkpoint
        (999, 999, False),
    ],
)
def test_count_spreads_targets_over_the_run(last, newest, due):
    assert is_due(Trigger(count=5), last, newest, (0, 999)) is due


def test_count_starts_at_a_resumed_run():
    span = (50198, 56197)  # targets 51397, 52596, ..., 56197
    assert not is_due(Trigger(count=5), None, 51350, span)
    assert is_due(Trigger(count=5), None, 51400, span)


@pytest.mark.parametrize(("last", "newest", "due"), [(None, 950, False), (None, 999, True)])
def test_last_is_the_final_checkpoint(last, newest, due):
    assert is_due(Trigger(last=True), last, newest, (0, 999)) is due


def test_last_adds_the_final_checkpoint_to_every():
    trigger = Trigger(every=400, last=True)
    assert is_due(trigger, 800, 999, (0, 999))
    assert not is_due(Trigger(every=400), 800, 999, (0, 999))


def test_unknown_span_means_no_count_or_last_targets():
    assert not is_due(Trigger(count=5, last=True), None, 999, None)
    assert is_due(Trigger(every=100, last=True), None, 999, None)  # every still works


def test_no_trigger_set_is_never_due():
    assert not is_due(Trigger(), None, 999, (0, 999))
