# Testing and reproduction

## `diastole dev` (recommended)

```bash
uv run diastole dev             # pytest + 1.6 s mock smoke session
uv run diastole dev --no-smoke  # tests only
```

The smoke session uses the mock engine, no audio device, no model load and a
temporary output directory. It exercises the signal chain, scheduler, adapter,
buffers, reporting and WAV/MIDI writing without leaving files behind.

## Unit suite

```bash
uv run pytest -q          # 116 tests, ~19 s, no model load
uv run pytest --cov       # optional coverage
uv run pytest tests/test_music_layers.py -q
```

The default suite uses `-m 'not integration'` (configured in `pyproject.toml`),
so it never loads the 435 MB model or touches an audio device.

| File | Coverage |
|---|---|
| `test_processing.py` | BPM range/outlier rejection, median spike suppression, staleness, slew limit. |
| `test_mapping.py` | monotonic BPM → parameters, bounds, drum gate, subdivision. |
| `test_sensors.py` | scenarios, manual override, reset clock, status, determinism. |
| `test_timeline.py` | notes/drums, tempo map, tick conversion, atomic MIDI, scheduler continuity. |
| `test_adapter.py` | note on/off/sustain/onset tokens, drum token, style validation. |
| `test_ring_buffer.py` | wraparound, capacity, underruns, clear, fill. |
| `test_engine.py` | conditioning layout/offset/masks, mock engine determinism. |
| `test_reference.py` | cache index/digest determinism, style window selection, texture-specific caches, live text-style cache repointing and token activation. |
| `test_styles.py` | the eight pad labels/prompts, ordering, distinct prompts and instrument palettes, level-safe colouring, and `--style` key/label/prompt lookup. |
| `test_pipeline.py` | end-to-end mock session (WAV/MIDI/JSON), manual BPM changes, concurrent stop, hybrid mix. |
| `test_music_layers.py` | MIDI analysis, deterministic acoustic/electronic renders, voicings, percussion calibration, eight-bar pattern, half-time, style instrument swaps with level preservation and routing to the accompaniment/percussion buses, heartbeat timing/variation/tail, mixer/gains/filters/noise gate, cache identity. |
| `test_cli.py` | the CLI exposes exactly `run`, `dev` and `rec`, each with working help; CLI options are wired into the config. |
| `test_packaging.py` | resource root resolution in development, via `DIASTOLE_RESOURCE_ROOT`, and from a packaged `.app` layout. |
| `test_connection.py` | BLE payload decoding, connection factory, Garmin connect/stop lifecycle with a fake Bleak client, manual override, CLI wiring/failure, and a pipeline driven by a Garmin BPM sample. |
| `test_gui.py` | headless Qt (`QT_QPA_PLATFORM=offscreen`): pipeline live controls including heartbeat gain, live style-token swapping and preset application to the layer buses, live reset to the built-in default style (including token/palette reset and before the session starts), style isolation from all mixer gains and the heartbeat, genuine pause/resume that freezes frames/audio time/ring/recorder and resumes the same session, live sensor swapping with rollback when a new source fails to start, the `INPUT` Manual/Garmin selector (placement, successful switch, and failed-Garmin revert with an error message), eight titled pads left of the spectrum, fullscreen window construction with a single PLAY/PAUSE control (no status/connection chatter), spectrum painting, a regression check that no leftover painter brush fills the scope with solid colour, and a complete mock session that streams snapshots, accepts slider changes, switches style and clears the active pad back to default. |
| `test_audio_monitor.py` | the spectrum display's data source: silence, FFT/level extraction from a stereo sine, band energies, mono input and ring-buffer wraparound. |

The suite includes real 1.2 s mock pipeline sessions that assert continuous
frames, non-silence, exact WAV length, MIDI presence and report contents.

## Real-model checks

The first `run` or `rec` builds the reference style, pitch profile and
SpectroStream prefill, then caches them in `.cache/`. The first build costs
roughly 30 s for encoding plus 26 s for the 650-frame prefill; later runs load
the state in ~0.01 s.

```bash
uv run diastole rec --duration 24 --bpm 70 --out outputs/check
uv run diastole run --duration 24 --bpm 70 --no-dashboard --out outputs/check_live
```

Expected in the report: peak well above 0.01, no NaN, 0 clipped samples,
0 underruns, mean inference around 25 ms/frame (40 ms budget), all validation
flags true.

## What to verify in the report

```python
import glob, json
r = json.load(open(sorted(glob.glob("outputs/check/*/report.json"))[-1]))
print(r["latency_ms"])    # mean ~25 ms, p95 < 30 ms, budget 40 ms
print(r["buffer"])        # underruns 0, dropped 0
print(r["audio"])         # peak > 0.01, no NaN, clipped 0
print(r["validation"])    # all true
print(r["musical"])       # tempo/density/onset rates
print(r["prefill"])       # used, cache_hit, compute/load seconds
print(r["arrangement"])   # mode, key, loop, chords, mixer layer stats
```

## Live manual BPM check

Type `bpm 120` in an interactive `run` session, or use `Pipeline.set_manual_bpm()`
directly. Both paths are identical. The smoothed BPM follows the new value under
the 12 BPM/s slew limit, and the mapped tempo drives the arrangement and the
heartbeat.

## Heartbeat timing check

With a fixed BPM, the heartbeat intervals equal `60 / mapped_tempo`, not
`60 / raw_bpm`. At raw BPM 70 the mapping gives tempo 75.5, so the expected
period is 0.79470 s; a verified capture measured 0.79467 s. The heartbeat is
generated from the mapped tempo and is not phase-locked to an external sensor.
