# mjlab-video-progress

Get videos of your [mjlab](https://github.com/mujocolab/mjlab) training on the go. Every X
iterations it renders the newest checkpoint with mjlab's own `play --video`, sends the video to
Telegram and adds it, with a still frame, to a markdown run log. Both are optional.

It never touches the training: it only reads `logs/`, and renders a copy of the checkpoint in a
separate process with `--num-envs 1` and a hard timeout. Linux only. Plans are in
[TODO.md](TODO.md).

## Setup

You need Linux, Python 3.11+, [uv](https://docs.astral.sh/uv/), `ffmpeg` and `ffprobe` on
`PATH`, and an mjlab checkout in which `play` works.

### 1. Install

```bash
uv tool install git+ssh://git@github.com/ChlukasX/mjlab-video-progress.git
```

If the command is not found afterwards, run `uv tool update-shell` and open a new shell.

### 2. Check that `play` renders

From your mjlab checkout:

```bash
uv run play <task> --checkpoint-file logs/rsl_rl/<experiment>/<run>/model_<N>.pt \
    --video True --video-length 200 --num-envs 1
```

When `videos/play/rl-video-step-0.mp4` appears next to the checkpoint, press Ctrl-C (`play` keeps
running after the video; the tool stops it for you). If this fails, the tool fails too. Variables
`play` needs, such as `MUJOCO_GL=egl` on a headless server, must be set where you start `watch`.

### 3. Write the config

`~/.config/mjlab-video-progress/progress.toml`:

```toml
[watch]
every = 500                  # render every 500 iterations (each sink can set its own)

[render]
command = ["uv", "run", "--frozen", "--no-sync", "play"]   # --frozen --no-sync: leave the training's env alone
cwd = "~/mjlab"              # your mjlab checkout
timeout_seconds = 600

[output]
dir = "~/mjlab-progress"     # videos are stored here
```

Relative paths are relative to the config file. Optional keys:

| Key | Default | Meaning |
| --- | --- | --- |
| `watch.poll_seconds` | `60` | How often to look for new checkpoints. |
| `watch.log_root`, `watch.task` | none | Fallback when no `train` process is found: the newest run under `log_root` (e.g. `"~/mjlab/logs/rsl_rl"`), with this task. |
| `render.num_envs` | `1` | |
| `render.video_length` | `200` | Frames per video. |
| `render.extra_args` | `[]` | Appended to the `play` command, e.g. `["--device", "cuda:0"]`. |
| `render.min_free_gpu_mib` | `2048` | With `nvidia-smi` on `PATH`, a render waits for the next poll while the GPU from `--device` (default `cuda:0`) has less free memory. A render used about 1.3 GB. |

### 4. Telegram (optional)

1. Message [@BotFather](https://t.me/BotFather), send `/newbot` and copy the token (`/revoke` if
   it ever leaks).
2. Save it in a file only you can read (the tool refuses any other):

   ```bash
   install -m 600 /dev/null ~/.config/mjlab-video-progress/telegram_token
   $EDITOR ~/.config/mjlab-video-progress/telegram_token
   ```

3. Send your bot any message, then print your chat id:

   ```bash
   mjlab-video-progress chat-id --token-file ~/.config/mjlab-video-progress/telegram_token
   ```

   If it finds no chat, it says where else to get the id.

4. Add to the config, then check it with `mjlab-video-progress test --config <config>` (prints
   `telegram: ok` or the error):

   ```toml
   [sinks.telegram]
   chat_id = 123456789
   token_file = "~/.config/mjlab-video-progress/telegram_token"
   ```

For a group use its (negative) id; for a channel make the bot an admin and use
`chat_id = "@channelname"`. Instead of `token_file` you can set `TELEGRAM_BOT_TOKEN` (or the
variable named in `token_env`); `play` never sees it. Videos over 50 MB are not sent.

### 5. Run log (optional)

Adds an entry per video to a markdown file:

```markdown
**Video** `model_74900` (Nov 28 2026 13:48): [video.mp4](../../progress/.../iter_074900/video.mp4)

![ia1c-slowdown model_74900](../../progress/.../iter_074900/frame.png)
```

The frame is the video's last frame, saved as `frame.png` next to the video. Both links are
relative and point into `output.dir`, so they work on your machine, not on GitHub (see
`media_dir` below).

The simplest setup gives each run its own file, created on the first video:

```toml
[sinks.docs]
path = "~/notes/{experiment}/{run}.md"
```

| Placeholder | Example | Meaning |
| --- | --- | --- |
| `{experiment}` | `g1_velocity` | mjlab's experiment name (the parent dir of the run). |
| `{run}` | `2026-11-28_12-31-38_ia1c` | The run dir. |
| `{run_name}` | `ia1c` | The name part of the run dir (`--agent.run-name`). |

Without `section`, an entry is appended to the end of the file. For a hand-written log with a
section per run, add `section`: the entry goes at the end of that section. If the file or the
section does not exist yet, the video gets no entry and a warning is logged; the tool never writes
a heading.

If your docs use their own experiment names, add `index`, a markdown file with a table that has
the columns `Experiment` and `Run ID prefix`. `{experiment}` is then the row whose prefix starts
the run name (the longest one wins; a cell may list several, each in backticks):

```toml
[sinks.docs]
path = "~/mjlab/docs/{experiment}/{experiment}_log.md"
section = "## `{run_name}`"
index = "~/mjlab/docs/README.md"   # | Experiment | ... | Run ID prefix | ... |
```

To watch the videos on GitHub, set `media_dir` to a dir inside the repo (a template like
`path`, created if missing):

```toml
media_dir = "~/mjlab/docs/media/{experiment}"
```

Each entry then embeds `<run_name>_<N>.gif`, the last 3 s of the video at 240 px and 10 fps
(GitHub plays a GIF inline, not an mp4), and links `<run_name>_<N>.mp4`, the video at 360 px.
A 720x1280 render gave 1.2 MB + 0.3 MB, and git keeps every one. The tool never runs git: commit
and push the media and the log yourself.

`test` does not write to the log (it prints `docs: not tested`). The tool rewrites the file in
place, so save your own edits to it before a render lands, or your editor may overwrite the entry.
To try it on a copy first, point `path`, `index` and `output.dir` at a scratch dir.

### When each sink gets a video

A sink table may set its own trigger; without one it follows `watch.every`. One render serves
every sink due at that checkpoint.

```toml
[sinks.telegram]
every = 500        # iterations 500, 1000, 1500, ...
# count = 5        # 5 videos spread over the run, the last one at the final checkpoint
# last = true      # the final checkpoint only; or add it to every / count
```

`count` and `last` read the run length from the run's `params/agent.yaml`. A training stopped
early never reaches its final checkpoint, so `last` does not fire for it.

### 6. Run

Start it once; it keeps running across trainings:

```bash
mjlab-video-progress watch --config ~/.config/mjlab-video-progress/progress.toml -d
mjlab-video-progress ps          # PID, uptime, config, run, log of every running watcher
mjlab-video-progress stop PID    # or --all
```

`-d` runs it in the background with its log in
`~/.local/state/mjlab-video-progress/<config name>.log` (`--log PATH` to change). Without `-d` it
keeps the terminal; Ctrl-C or SIGTERM stops it, including a render in progress. A second watcher
on the same run is refused.

- Every poll it looks for your running `train` processes (falling back to the newest run under
  `watch.log_root`): a new training is picked up once its run directory exists, an ended one is
  dropped. It can be started before any training.
- Videos land in `<output.dir>/<experiment>/<run>/iter_000500/video.mp4` (with `frame.png` when
  the run log is on); after a restart it continues after the last one.
- Failures are logged as warnings and not retried. A run's last `play` output is in
  `<output.dir>/<experiment>/<run>/.work/play.log`.

### Other install options

To pin it in your mjlab project instead (it has no dependencies of its own), run this **while no
training is running**, since `uv add` re-syncs the training's environment:

```bash
uv add --dev "git+ssh://git@github.com/ChlukasX/mjlab-video-progress.git"
uv run --frozen --no-sync mjlab-video-progress watch --config progress.toml
```

To work on the tool: clone it, `uv sync`, `uv run mjlab-video-progress ...`. Git installs need
SSH access to the GitHub repository.

## Status

Early development. Has run against real mjlab trainings, delivered videos to Telegram and written
run-log entries (into a copy of a real docs tree); failure paths (timeouts, Telegram errors, a
missing section) are only tested with fakes.
