"""Contract tests for docs.py: the docs sink writes one markdown entry per stored video."""

from __future__ import annotations

import shutil
import subprocess
from datetime import datetime
from pathlib import Path

import pytest

from mjlab_video_progress.config import DocsConfig
from mjlab_video_progress.docs import (
    GIF_FPS,
    GIF_SECONDS,
    GIF_WIDTH,
    MP4_WIDTH,
    deliver_docs,
    index_experiment,
    insert_entry,
    run_name,
)
from mjlab_video_progress.exceptions import SinkError
from mjlab_video_progress.sinks import Delivery

NOW = datetime(2026, 11, 8, 14, 2)
RUN = Path("/logs/rsl_rl/piplus_accel/2026-11-28_12-31-38_ia1c-slowdown")

INDEX = """\
# Experiment docs

| Experiment | Status | Task IDs | Run ID prefix | Docs |
|---|---|---|---|---|
| upright | finished | `Mjlab-Upright` | — | [upright](upright/upright.md) |
| mount_contact_info | active | `Mjlab-Rebase` | `ci`, `c` | [log](x.md) |
| mount_imu_accel | active | `Mjlab-Accel` | `ia` | [log](y.md) |

| Other | Run ID prefix |
|---|---|
| wrong | `i` |
"""

LOG = """\
# mount_imu_accel run log

## `ia1b`

**Run.** b.

## `ia1c-slowdown`

**Run.** c.

```
# a shell comment, not a heading
uv run train
```

### Outcome

done.

## `ia1d`

**Run.** d.
"""


def fake_ffmpeg(calls):
    def run(cmd, **kwargs):
        calls.append(cmd)
        Path(cmd[-1]).write_bytes(b"png")
        return subprocess.CompletedProcess(cmd, 0, "", "")

    return run


@pytest.fixture
def delivery(tmp_path):
    video = tmp_path / "out/piplus_accel" / RUN.name / "iter_074500/video.mp4"
    video.parent.mkdir(parents=True)
    video.write_bytes(b"mp4")
    return Delivery(video, "Mjlab-Accel", RUN, 74500)


ENTRY = (
    "**Video** `model_74500` (Nov 8 2026 14:02): "
    "[video.mp4](../out/piplus_accel/2026-11-28_12-31-38_ia1c-slowdown/iter_074500/video.mp4)\n\n"
    "![ia1c-slowdown model_74500]"
    "(../out/piplus_accel/2026-11-28_12-31-38_ia1c-slowdown/iter_074500/frame.png)"
)


@pytest.mark.parametrize(
    ("name", "expected"),
    [
        ("2026-11-28_12-31-38_ia1c-slowdown", "ia1c-slowdown"),
        ("2026-11-28_12-31-38", ""),
        ("custom", "custom"),
    ],
)
def test_run_name(name, expected):
    assert run_name(Path("/x") / name) == expected


def test_index_picks_the_longest_prefix_in_the_right_table(tmp_path):
    index = tmp_path / "README.md"
    index.write_text(INDEX)
    assert index_experiment(index, "ia1c-slowdown") == "mount_imu_accel"  # not "wrong" (`i`)
    assert index_experiment(index, "ci3-damp20") == "mount_contact_info"
    assert index_experiment(index, "cx1") == "mount_contact_info"
    with pytest.raises(SinkError, match="'zz1'"):
        index_experiment(index, "zz1")


def test_append_without_a_section():
    assert insert_entry("", None, "E") == "E\n"
    assert insert_entry("# log\n\n\n", None, "E") == "# log\n\nE\n"


def test_entry_goes_at_the_end_of_its_section_past_fences_and_subheadings():
    got = insert_entry(LOG, "## `ia1c-slowdown`", "E")
    assert got == LOG.replace("done.\n\n## `ia1d`", "done.\n\nE\n\n## `ia1d`")


def test_entry_in_the_last_section_ends_the_file():
    assert insert_entry(LOG, "## `ia1d`", "E") == LOG + "\nE\n"
    assert insert_entry("## `ia1d`", "## `ia1d`", "E") == "## `ia1d`\n\nE\n"


def test_missing_section_gives_none():
    assert insert_entry(LOG, "## `ia1e`", "E") is None
    assert insert_entry(LOG, "### `ia1d`", "E") is None  # the level is part of the heading


def test_deliver_into_the_mapped_section(tmp_path, delivery):
    (tmp_path / "docs/mount_imu_accel").mkdir(parents=True)
    log = tmp_path / "docs/mount_imu_accel/mount_imu_accel_log.md"
    log.write_text(LOG)
    log.chmod(0o640)
    (tmp_path / "docs/README.md").write_text(INDEX)
    cfg = DocsConfig(
        path=tmp_path / "docs/{experiment}/{experiment}_log.md",
        section="## `{run_name}`",
        index=tmp_path / "docs/README.md",
    )
    calls = []
    assert deliver_docs(cfg, delivery, fake_ffmpeg(calls), lambda: NOW) == log
    entry = ENTRY.replace("../out", "../../out")
    assert log.read_text() == LOG.replace("done.\n\n## `ia1d`", f"done.\n\n{entry}\n\n## `ia1d`")
    assert log.stat().st_mode & 0o777 == 0o640
    assert delivery.video.with_name("frame.png").read_bytes() == b"png"
    assert sorted(p.name for p in log.parent.iterdir()) == ["mount_imu_accel_log.md"]


def test_deliver_without_index_uses_the_mjlab_experiment_and_creates_the_log(tmp_path, delivery):
    cfg = DocsConfig(path=tmp_path / "docs/{experiment}/{run}.md")
    log = deliver_docs(cfg, delivery, fake_ffmpeg([]), lambda: NOW)
    assert log == tmp_path / "docs/piplus_accel" / f"{RUN.name}.md"
    assert log.read_text() == ENTRY.replace("../out", "../../out") + "\n"


@pytest.mark.parametrize("text", [None, "# log\n"])
def test_missing_log_or_section_raises_before_ffmpeg(tmp_path, delivery, text):
    log = tmp_path / "log.md"
    if text is not None:
        log.write_text(text)
    cfg = DocsConfig(path=log, section="## `{run_name}`")
    with pytest.raises(SinkError, match="ia1c-slowdown"):
        deliver_docs(cfg, delivery, lambda *a, **k: pytest.fail("ffmpeg ran"), lambda: NOW)
    assert (log.read_text() if log.exists() else None) == text


def test_failing_ffmpeg_leaves_the_log_alone(tmp_path, delivery):
    log = tmp_path / "log.md"
    log.write_text("# log\n")

    def failing(cmd, **kwargs):
        return subprocess.CompletedProcess(cmd, 1, "", "moov atom not found")

    with pytest.raises(SinkError, match="moov atom not found"):
        deliver_docs(DocsConfig(path=log), delivery, failing, lambda: NOW)
    assert log.read_text() == "# log\n"
    assert [p.name for p in tmp_path.iterdir() if p.name.endswith(".tmp")] == []


def test_media_dir_gets_a_gif_and_a_small_mp4_and_the_entry_links_them(tmp_path, delivery):
    log = tmp_path / "repo/docs/log.md"
    cfg = DocsConfig(path=log, media_dir=tmp_path / "repo/docs/media/{experiment}")
    calls = []
    deliver_docs(cfg, delivery, fake_ffmpeg(calls), lambda: NOW)
    media = tmp_path / "repo/docs/media/piplus_accel"
    assert sorted(p.name for p in media.iterdir()) == [
        "ia1c-slowdown_74500.gif",
        "ia1c-slowdown_74500.mp4",
    ]
    assert log.read_text() == (
        "**Video** `model_74500` (Nov 8 2026 14:02): "
        "[video.mp4](media/piplus_accel/ia1c-slowdown_74500.mp4)\n\n"
        "![ia1c-slowdown model_74500](media/piplus_accel/ia1c-slowdown_74500.gif)\n"
    )
    assert not delivery.video.with_name("frame.png").exists()
    assert all(c[c.index("-i") + 1] == str(delivery.video) for c in calls)


def test_failing_ffmpeg_leaves_no_temp_file_in_the_media_dir(tmp_path, delivery):
    def failing(cmd, **kwargs):
        Path(cmd[-1]).write_bytes(b"half")
        return subprocess.CompletedProcess(cmd, 1, "", "Unknown encoder")

    cfg = DocsConfig(path=tmp_path / "log.md", media_dir=tmp_path / "media")
    with pytest.raises(SinkError, match="Unknown encoder"):
        deliver_docs(cfg, delivery, failing, lambda: NOW)
    assert list((tmp_path / "media").iterdir()) == []
    assert not (tmp_path / "log.md").exists()


@pytest.fixture
def real_video(delivery):
    ffmpeg = shutil.which("ffmpeg")
    if ffmpeg is None:
        pytest.skip("ffmpeg not installed")
    src = ["-f", "lavfi", "-i", "testsrc=size=64x64:rate=10", "-t", "4", "-pix_fmt", "yuv420p"]
    subprocess.run([ffmpeg, "-v", "error", "-y", *src, str(delivery.video)], check=True)
    return delivery


def test_real_ffmpeg_takes_a_frame(tmp_path, real_video):
    deliver_docs(DocsConfig(path=tmp_path / "log.md"), real_video, now=lambda: NOW)
    assert real_video.video.with_name("frame.png").read_bytes()[:8] == b"\x89PNG\r\n\x1a\n"


def test_real_ffmpeg_makes_a_short_gif_and_a_small_mp4(tmp_path, real_video):
    cfg = DocsConfig(path=tmp_path / "log.md", media_dir=tmp_path / "media")
    deliver_docs(cfg, real_video, now=lambda: NOW)
    probe = ["ffprobe", "-v", "error", "-count_frames", "-of", "csv=p=0", "-show_entries"]
    gif = subprocess.run(
        [*probe, "stream=width,nb_read_frames", str(tmp_path / "media/ia1c-slowdown_74500.gif")],
        capture_output=True,
        text=True,
        check=True,
    ).stdout.strip()
    assert gif == f"{GIF_WIDTH},{GIF_SECONDS * GIF_FPS}"  # the last GIF_SECONDS of 4 s
    mp4 = subprocess.run(
        [*probe, "stream=codec_name,width", str(tmp_path / "media/ia1c-slowdown_74500.mp4")],
        capture_output=True,
        text=True,
        check=True,
    ).stdout.strip()
    assert mp4 == f"h264,{MP4_WIDTH}"
