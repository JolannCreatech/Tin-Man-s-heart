# DIASTOLE
![](<Interface.png>)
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
uv run diastole run --connection garmin              # BPM from a Garmin BLE strap
uv run diastole run --no-gui                         # force the old terminal dashboard
```

`run` opens the fullscreen PyQt5 console when started from a terminal. Use
`--gui` / `--no-gui` to force either mode. Scripts and tests without a TTY keep
the terminal dashboard.

While running interactively:

```
bpm 120
scenario sudden
status
stop
```

`--connection garmin` uses a Bluetooth Low Energy heart-rate strap instead of
the simulated source. The script from `src/hr/garmin_connection.py` now lives in
`src/diastole/connection/garmin.py` as a proper sensor: notifications are parsed
into BPM samples and fed through the same processing, mapping and heartbeat as
the simulator. The BLE address can be overridden with
`GARMIN_HEART_RATE_ADDRESS` or `--garmin-address`. If the strap is not reachable
within 10 s, `run` stops with a clear error instead of silently falling back to
simulated BPM. Nothing is phase-locked to individual sensor beats: the mapped
tempo drives the internal heartbeat clock, as before.

`--style TEXT` is a free-form prompt passed to MusicCoCa (e.g. `rock`,
`acoustic`, `electronic`, `jazz in a smoky bar`). With no `--style`, the current
dark-minor deep-house prompt is used unchanged. `--text-style` remains as an
alias.

`--no-audio` keeps the full generation and WAV recording but does not open an
audio device. All heartbeat, harmony, percussion, MRT2 and mix options are
listed in `docs/commands.md`.

## Live console (Qt)

The console opens fullscreen and is the normal way to drive `run`. The session
**starts automatically** on launch, so the visualizer is live immediately (an
animated standby sweep is shown while the model loads). There is one transport
control: `PLAY / PAUSE` in the control deck (or `Space`). It reads `PAUSE` while
music is playing; clicking it freezes generation, playback and recording in
place, and clicking again resumes at the exact same point. The session, model
state and WAV are never restarted.

- **INPUT** (top right, just left of `FULLSCREEN`): choose `Manual` or `Garmin`.
  `Manual` drives the BPM from the slider through the simulated source; `Garmin`
  uses the BLE heart-rate strap. Switching is live: the pipeline swaps the
  sensor without restarting the session. If the strap cannot connect, the
  selector reverts to the last working source and the error is shown in the
  engine panel. `--connection garmin` simply preselects `Garmin` on launch.
- **Performance pad** (left): eight large, titled pads — Techno, Acoustic,
  Rock, RnB, Pop, Hip hop, Jazz and Metal. Click one (or press `1`–`8`) to change
  the style of the music: the pad swaps the instrument palette of the
  accompaniment/percussion voices (upright bass for acoustic/jazz, plucked leads
  for rock/metal, softer brushed percussion, brighter or darker tone, drive) and
  swaps the MusicCoCa prompt fed to MRT2 on the next frames. New notes use the
  new instruments immediately; voices already ringing finish naturally. It never
  touches the heartbeat, the BPM mapping or any gain — the boum-boums follow the
  heart rate alone and their level is set by the `BOUM // HEART` slider. The
  selected pad lights up and the `STYLE` readout follows it. Clicking the active
  pad again clears it and returns live to the built-in dark-minor default (same
  with keys `1`–`8`).
- **Spectrum** (centre): a narrower 64-band real-time FFT analyser with a CRT
  grid and gradient bars. It reads the final mixed block after the heartbeat,
  accompaniment and limiter, so what you see is what you hear.
- **Control deck** (right): a big BPM readout, a **manual BPM slider**
  (30–220), an `AUTO` checkbox to hand control back to the sensor, a
  **model-temperature slider**, a master-gain slider, a **heartbeat slider**
  (`BOUM // HEART`, 0–200 %) to turn the thump up or down, and a scenario
  selector. Moving the BPM slider automatically disables `AUTO`.
- **Vital signs / Music / Engine** (bottom): every value formerly printed in
  the terminal dashboard, plus live inference, buffer, output and style info.
- Shortcuts: `Space` play/pause, `F` fullscreen toggle, `Q` quit.

The sliders act on the running pipeline, so changes are heard in the next
frames. Start with `uv run diastole run --mock --no-audio` to explore the UI
without loading the model or opening an audio device.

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

## macOS .app packaging (prepared, not built here)

PyInstaller is resolved on demand so the existing lockfile and development
workflow stay unchanged:

```bash
scripts/first_launch.sh          # sync dev env, relink assets, check model files
scripts/build_app.sh             # build dist/Diastole.app when needed
scripts/clean.sh                 # remove packaging build outputs
```

`build_app.sh` calls `uv run --with 'pyinstaller>=6.10' pyinstaller`, so
PyInstaller is only resolved when a build is actually requested. It places
`music/` and `assets/` symlinks beside `Diastole.app` in `dist/`; the MRT2 weights stay in
the external Magenta checkout through the existing `assets/magenta-rt-v2`
symlinks and are never copied into the `.app`.

The app resolves `assets/`, `music/`, `.cache/` and `outputs/` from the
directory next to the `.app`. Set `DIASTOLE_RESOURCE_ROOT` to point at a
different companion folder, or `MAGENTA_HOME` to use an external Magenta
checkout directly. Development runs still resolve everything from the repo.

## Repository layout

```
src/diastole/     source package
tests/            pytest suite
docs/             architecture, commands, mapping, testing, limitations
music/            reference audio and MIDI transcription
scripts/          asset link, first-launch check and packaging helpers
packaging/        PyInstaller spec and packaged app entry point
assets/           symlinked Magenta models/resources (not in git)
outputs/          generated sessions (git-ignored)
```
