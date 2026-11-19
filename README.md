# DIASTOLE

Real-time music generation driven by a heartbeat and by the song
*“If I Only Had a Heart”* (The Wizard of Oz), using **Magenta RealTime 2** on
Apple Silicon.

The CLI has three commands:

| Command | Purpose |
|---|---|
| `diastole run` | Live session (audio device, dashboard, interactive BPM/scenario control). |
| `diastole dev` | Tests + a short model-free smoke session. |
| `diastole rec` | Record a short WAV segment without opening an audio device. |

See `docs/architecture.md` for the signal chain, `docs/commands.md` for every
option, `docs/mapping.md` for the BPM → tempo mapping, `docs/testing.md` for
verification and `docs/limitations.md` for what is not claimed.

## Quick start (macOS Apple Silicon, Python 3.12)

```bash
# 1. Link the already-downloaded Magenta assets (symlinks, no downloads).
./scripts/link_assets.sh

# 2. Install the environment with uv.
uv sync --extra dev

# 3. Check the installation.
uv run diastole dev

# 4. Run it live.
uv run diastole run

# 5. Record a short segment to outputs/rec/.
uv run diastole rec --duration 12 --bpm 70
```

## `run`

```bash
uv run diastole run                                  # live, simulated heart rate at rest
uv run diastole run --scenario workout --duration 60
uv run diastole run --bpm 120 --no-dashboard
uv run diastole run --interactive                    # type bpm/scenario/stop
uv run diastole run --half-time                      # heavier, slower groove
uv run diastole run --style rock                     # free-form MusicCoCa style prompt
uv run diastole run --style acoustic                 # any genre/text you want
```

While running interactively:

```
bpm 120
scenario sudden
status
stop
```

`--style TEXT` is a free-form prompt passed to MusicCoCa (e.g. `rock`,
`acoustic`, `electronic`, `jazz in a smoky bar`). With no `--style`, the current
dark-minor deep-house prompt is used unchanged. `--text-style` remains as an
alias.

`--no-audio` keeps the full generation and WAV recording but does not open an
audio device. All heartbeat, harmony, percussion, MRT2 and mix options are
listed in `docs/commands.md`.

## `dev`

```bash
uv run diastole dev             # pytest + mock session in a temp dir
uv run diastole dev --no-smoke  # tests only
```

## `rec`

```bash
uv run diastole rec                                  # 8 s, outputs/rec/
uv run diastole rec --duration 20 --bpm 70 --out outputs/my_take
uv run diastole rec --mock                           # no model, fast pipeline check
```

Each run creates a timestamped directory with `audio.wav` (48 kHz stereo),
`score.mid`, `midi_analysis.json`, `report.json` and `report.md`.

## Configuration

The defaults use the `hybrid` mode: a deterministic heartbeat plus an
electronic eight-bar arrangement, with MRT2 providing a filtered atmosphere.
`--harmonic-mode dark-minor` (default) uses an original C-minor progression;
`--harmonic-mode analysis` uses the transcribed loop harmony. Per-layer gains,
the MRT2 noise gate, the groove and all model controls are exposed as run
options; see `docs/commands.md`.

## Repository layout

```
src/diastole/     source package
tests/            pytest suite
docs/             architecture, commands, mapping, testing, limitations
music/            reference audio and MIDI transcription
scripts/          asset symlink helper
assets/           symlinked Magenta models/resources (not in git)
outputs/          generated sessions (git-ignored)
```
