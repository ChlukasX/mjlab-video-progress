"""Docs sink: add an entry for a stored video to a markdown run log.

Contract:

- ``deliver_docs(cfg, delivery, run=subprocess.run, now=datetime.now)`` writes one entry for
  ``delivery`` into the log file ``cfg.path`` names, and returns that file's path.
- Names: ``{experiment}`` is the mjlab experiment (``run_dir.parent.name``), ``{run}`` the run
  dir name and ``{run_name}`` its name part (``2026-11-28_12-31-38_ia1c`` gives ``ia1c``; a dir
  without a name gives ``""``, a dir not named like mjlab's gives the whole name). With
  ``cfg.index`` set, ``{experiment}`` is read from that markdown file instead, on every
  delivery: in a table with the columns ``Experiment`` and ``Run ID prefix``, the row with the
  longest prefix (each `` `...` `` in the cell is one) that starts ``{run_name}``. No such row
  (or no such table) raises ``SinkError``; an unreadable index raises ``OSError``.
- ``cfg.path`` and ``cfg.section`` are ``str.format`` templates over those names; config
  checks the placeholders.
- The entry is the markdown
  ``**Video** `model_<N>` (<Mon> <D> <YYYY> <HH:MM>): [video.mp4](<video>)``, a blank line and
  ``![<label> model_<N>](<image>)``, where ``<label>`` is ``{run_name}``, or ``{run}`` when that
  is empty. Without ``cfg.media_dir``, ``<video>`` is the stored video and ``<image>`` its last
  frame, saved as ``frame.png`` next to it. With ``cfg.media_dir`` (a template over the same
  names, created if missing; meant to be inside a git repo so GitHub shows the files),
  ``<image>`` is ``<media_dir>/<label>_<N>.gif``, the last ``GIF_SECONDS`` of the video
  (``GIF_WIDTH`` px wide, ``GIF_FPS`` fps, loops: GitHub plays a GIF inline, not an mp4), and
  ``<video>`` is ``<media_dir>/<label>_<N>.mp4``, the video scaled to ``MP4_WIDTH`` px (H.264,
  no audio, faststart). Each file is written by ``ffmpeg`` to a temp name in its dir and
  ``os.replace``d, so it is whole or absent. Links are relative to the log's dir and
  percent-quoted. A failing ``ffmpeg`` raises ``SinkError`` (with its stderr tail), a missing
  one ``OSError``; nothing is written to the log then. The tool never runs git: committing the
  media is the user's.
- Placement: without ``cfg.section`` the entry is appended to the end of the file, which is
  created (with its dirs) when missing. With it, the entry goes at the end of the first section
  whose heading line is exactly ``cfg.section``: before the next heading of the same or a
  higher level, or at the end of the file. Lines inside ``` fences are never headings. A missing
  file or section raises ``SinkError`` and the log is not touched.
- The log is rewritten through a temp file in its dir and ``os.replace`` (mode kept), so it is
  whole at every moment. Writes only the log, ``frame.png`` and the files in ``media_dir``;
  reads the index.
"""

from __future__ import annotations

import os
import re
import shutil
import subprocess
import urllib.parse
from collections.abc import Callable
from datetime import datetime
from pathlib import Path

from mjlab_video_progress.config import DocsConfig
from mjlab_video_progress.exceptions import SinkError
from mjlab_video_progress.sinks import Delivery

FFMPEG_TIMEOUT_SECONDS = 60
GIF_SECONDS, GIF_WIDTH, GIF_FPS = 3, 240, 10  # a 720x1280 render gave a 1.2 MB GIF
MP4_WIDTH = 360  # the same render: 0.3 MB (the stored one is 1.6 MB)
_GIF = (
    f"fps={GIF_FPS},scale={GIF_WIDTH}:-1:flags=lanczos,"
    "split[a][b];[a]palettegen=max_colors=128[p];[b][p]paletteuse=dither=bayer"
)
_RUN_DIR = re.compile(r"\d{4}-\d{2}-\d{2}_\d{2}-\d{2}-\d{2}(?:_(.+))?")
_HEADING = re.compile(r"(#{1,6})[ \t]")


def run_name(run_dir: Path) -> str:
    m = _RUN_DIR.fullmatch(run_dir.name)
    return run_dir.name if m is None else m[1] or ""


def _cells(line: str) -> list[str]:
    # ponytail: a "|" inside a cell shifts the columns; fine while those cells hold none
    return [c.strip() for c in line.strip().strip("|").split("|")]


def index_experiment(index: Path, name: str) -> str:
    best, cols = None, None
    for line in Path(index).read_text().splitlines():
        if not line.lstrip().startswith("|"):
            cols = None
            continue
        cells = _cells(line)
        if "Experiment" in cells and "Run ID prefix" in cells:
            cols = cells.index("Experiment"), cells.index("Run ID prefix")
        elif cols and len(cells) > max(cols):
            for prefix in re.findall(r"`([^`]+)`", cells[cols[1]]):
                if name.startswith(prefix) and (best is None or len(prefix) > len(best[0])):
                    best = prefix, cells[cols[0]].strip("`")
    if best is None:
        raise SinkError(f"no experiment in {index} has a run ID prefix of {name!r}")
    return best[1]


def _names(cfg: DocsConfig, run_dir: Path) -> dict[str, str]:
    name = run_name(run_dir)
    experiment = run_dir.parent.name if cfg.index is None else index_experiment(cfg.index, name)
    return {"experiment": experiment, "run": run_dir.name, "run_name": name}


def _ffmpeg(video: Path, dest: Path, before: list[str], after: list[str], run: Callable) -> None:
    """``ffmpeg <before> -i video <after> dest``, through a temp file in dest's dir."""
    tmp = dest.with_name(f".{dest.stem}.tmp{dest.suffix}")  # ffmpeg picks the format by suffix
    cmd = ["ffmpeg", "-v", "error", "-y", *before, "-i", str(video), *after, str(tmp)]
    try:
        try:
            done = run(cmd, capture_output=True, text=True, timeout=FFMPEG_TIMEOUT_SECONDS)
        except subprocess.TimeoutExpired:
            raise SinkError(f"ffmpeg took over {FFMPEG_TIMEOUT_SECONDS} s on {video}") from None
        if done.returncode != 0 or not tmp.is_file():
            err = done.stderr[-500:].strip()
            raise SinkError(f"ffmpeg could not make {dest.name} from {video}: {err}")
        os.replace(tmp, dest)
    finally:
        tmp.unlink(missing_ok=True)


def extract_frame(video: Path, dest: Path, run: Callable = subprocess.run) -> None:
    # -update 1 keeps overwriting one image, so the last frame of the last second stays
    _ffmpeg(video, dest, ["-sseof", "-1"], ["-update", "1"], run)


def make_gif(video: Path, dest: Path, run: Callable = subprocess.run) -> None:
    _ffmpeg(video, dest, ["-sseof", f"-{GIF_SECONDS}"], ["-vf", _GIF, "-loop", "0"], run)


def make_small_mp4(video: Path, dest: Path, run: Callable = subprocess.run) -> None:
    after = ["-vf", f"scale={MP4_WIDTH}:-2", "-c:v", "libx264", "-crf", "30", "-preset", "slow"]
    _ffmpeg(video, dest, [], [*after, "-an", "-movflags", "+faststart"], run)


def insert_entry(text: str, section: str | None, entry: str) -> str | None:
    """``text`` with ``entry`` added (see the contract), or None when ``section`` is missing."""
    lines = text.splitlines(keepends=True)
    if section is None:
        return (text.rstrip("\n") + "\n\n" if text.strip() else "") + entry + "\n"
    level = len(_HEADING.match(section)[1])
    start, end, fenced = None, len(lines), False
    for i, line in enumerate(lines):
        if line.lstrip().startswith("```"):
            fenced = not fenced
            continue
        m = None if fenced else _HEADING.match(line)
        if start is None:
            if m and line.rstrip() == section:
                start = i
        elif m and len(m[1]) <= level:
            end = i
            break
    if start is None:
        return None
    cut = end
    while cut > start + 1 and not lines[cut - 1].strip():
        cut -= 1
    before = "".join(lines[:cut])
    if not before.endswith("\n"):
        before += "\n"
    after = "".join(lines[end:])
    return before + "\n" + entry + "\n" + ("\n" + after if after else "")


def _link(target: Path, base: Path) -> str:
    return urllib.parse.quote(os.path.relpath(target, base))


def deliver_docs(
    cfg: DocsConfig,
    delivery: Delivery,
    run: Callable = subprocess.run,
    now: Callable[[], datetime] = datetime.now,
) -> Path:
    names = _names(cfg, delivery.run_dir)
    log = Path(str(cfg.path).format(**names))
    section = None if cfg.section is None else cfg.section.format(**names)
    if section is not None and not log.is_file():
        raise SinkError(f"no run log {log} (it needs the section {section!r})")
    text = log.read_text() if log.is_file() else ""
    if section is not None and insert_entry(text, section, "") is None:  # before ffmpeg runs
        raise SinkError(f"no section {section!r} in {log}")
    label, model = names["run_name"] or names["run"], f"model_{delivery.iteration}"
    if cfg.media_dir is None:
        video, image = delivery.video, delivery.video.with_name("frame.png")
        extract_frame(delivery.video, image, run)
    else:
        media = Path(str(cfg.media_dir).format(**names))
        media.mkdir(parents=True, exist_ok=True)
        stem = f"{label}_{delivery.iteration}"
        video, image = media / f"{stem}.mp4", media / f"{stem}.gif"
        make_gif(delivery.video, image, run)
        make_small_mp4(delivery.video, video, run)
    t, base = now(), log.parent
    entry = (
        f"**Video** `{model}` ({t:%b} {t.day} {t:%Y %H:%M}): "
        f"[video.mp4]({_link(video, base)})\n\n"
        f"![{label} {model}]({_link(image, base)})"
    )
    # ponytail: read-modify-replace without a lock; a hand edit saved in between loses one side
    new = insert_entry(log.read_text() if log.is_file() else "", section, entry)
    if new is None:
        raise SinkError(f"no section {section!r} in {log}")
    log.parent.mkdir(parents=True, exist_ok=True)
    tmp = log.with_name(f".{log.name}.tmp")
    try:
        tmp.write_text(new)
        if log.exists():
            shutil.copymode(log, tmp)
        os.replace(tmp, log)
    finally:
        tmp.unlink(missing_ok=True)
    return log
