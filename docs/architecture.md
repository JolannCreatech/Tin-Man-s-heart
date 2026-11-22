# Architecture

DIASTOLE has one job: keep a single MRT2 stream alive while physiological and
reference-song signals change the **conditioning** of that stream. It never
restarts the model per BPM measurement.

## Data flow

```
HeartRateSensor (4 Hz thread)
    -> PhysiologicalSample(bpm, timestamp, valid)
BpmProcessor
    -> validate -> median -> slew-limited EMA -> PhysiologicalState
BpmMapper
    -> MusicalParameters(tempo, density, activity, dynamics, intensity, ...)
┌────────────────────────── generation thread ──────────────────────────┐
│ MusicalTimeline (full, written to MIDI)                               │
│   hybrid: MidiArranger walks the beat clock                          │
│           shared 8-bar pattern -> harmony/bass + percussion events   │
│   legacy: TimelineScheduler on a 16th-note grid                       │
│ MRT2 conditioning timeline (hybrid: harmonic voices only)             │
│   -> FrameAdapter -> style[12] + notes[128] + drum[1] at 25 Hz        │
│ MRT2Engine (persistent streaming state)                               │
│   -> 1920x2 float32 @ 48 kHz per frame -> RingBuffer                  │
└───────────────────────────────────────────────────────────────────────┘
RingBuffer -> AudioPlayer thread
    HeartbeatSynth (live BPM, low-pass + drive, cross-block tail)
    + AccompanimentSynth x2 (harmony/bass and percussion buses)
    -> LayerMixer (MRT2 band-pass, per-layer gains, dual sidechain duck,
                   limiter, clip guard)
    -> CoreAudio
    -> WavRecorder -> audio.wav (actual mixed output)
```

`MusicalTimeline` is the single source of truth for the full arrangement. The
MIDI writer and the 25 Hz adapter read the same event objects, so the score on
disk and the tensors sent to the model cannot drift apart. In `hybrid` mode a
second, reduced conditioning timeline carries the harmonic/bass voices
(acoustic `bass`/`pad`, or electronic `ebass`/`sub`/`stab`); the lead theme and
the heartbeat pulse are deliberately kept away from MRT2. The electronic default
uses `harmonic_mode=dark_minor`, an original eight-bar C-minor-family progression
(`Cm9–Abmaj7–Fm9–G7b9–Cm9–Abmaj7–Dbmaj7–G7b9`) with extended voicings, instead of
the analysed Eb-major loop; `--harmonic-mode analysis` restores the transcribed
harmony for comparison.

## Four layers

| Layer | Implementation | Thread | Depends on inference? |
|---|---|---|---|
| A. Heartbeat | `audio/synth.py::HeartbeatSynth` | playback | no |
| B. MRT2 | `generation/engine.py` | generation | yes |
| C. Harmony/bass | `music/arranger.py` + `audio/synth.py::AccompanimentSynth` | generation schedules; playback renders | no (the playback thread keeps adding pre-rendered voices) |
| D. Percussion | `music/arranger.py` + dedicated `AccompanimentSynth` | generation schedules; playback renders | no |

The heartbeat advances an absolute beat counter from the current BPM, so it
stays exact across inference stalls and tempo changes. In the electronic
texture the heartbeat is the only low four-on-the-floor pulse in the live mix:
the percussion bus emits layered snare/clap backbeats, hats, shaker and toms
but no kick. The percussion bus is rendered separately from the harmony/bass
bus so it can be mixed and ducked independently.

## Threading and real-time behaviour

| Thread | Rate | Responsibility |
|---|---|---|
| sensor | 4 Hz (simulated) or BLE notifications (Garmin) | Acquisition; timestamps each reading. `src/diastole/connection/` provides both sources through the same `HeartRateSensor` interface. |
| generation | up to 25 Hz | Owns the MRT2 state, arranger/scheduler, synth voice scheduling, metrics and MIDI snapshots. |
| playback | 20 ms blocks | Drains the ring buffer, renders heartbeat + accompaniment, mixes/limits, writes the device and the WAV. Never runs inference. |
| CLI/dashboard | 5 Hz | Reads immutable snapshots, sends commands. With `--gui`, the Qt thread polls snapshots at ~16 Hz and sends slider/combo changes into the pipeline; it never runs inference. |

- Ring buffer capacity: **1.6 s**. Target fill 85%; pre-roll fills at least
  0.75 s (19 frames at 40 ms) before the playback thread starts.
- The generation loop yields with a short wait when the buffer is full and does
  not dump a burst of past notes after a stall.
- Underruns are faded in/out over 64 samples instead of producing a hard click.
- A slow first inference cannot create an audible startup gap because playback
  starts only after pre-roll.

`AudioPlayer.mode` records the backend selected for the session
(`sounddevice` or `simulated`). It is not overwritten on stop, and
`was_audible` records whether a real output device was ever opened, so reports
describe how the session played rather than only how it ended.

## Dance visualizer

The centre panel is now an ordinary `QWidget` (`ui/dance.py`) embedded in the
same fullscreen `MainWindow`; there is no Blender window, renderer process or
second GUI. `ui/dance_fbx.py` contains a small read-only binary FBX parser that
loads both bundled files in place. `Snake Hip Hop Dance.fbx` is the skinned
donor: it supplies the surface mesh, bone bind matrices/weights, hierarchy and
hip-hop animation. `Samba Dancing.fbx` has no geometry, so its 52 `mixamorig7:*`
animation bones are matched by suffix to the donor's `mixamorig:*` rig. Each
Samba rotation is converted to a delta from the source bind pose and applied to
the donor rest pose before being converted back to FBX order-0 Euler angles;
root translation is offset by the difference between the two rest positions.
The animation-only clip then reuses the donor mesh and bind matrices exactly.
Each frame the active clip computes world-space vertices with NumPy and
`QPainter` fills the projected polygons with solid black over a light animated
magenta/cyan/yellow wash. The clip's lowest point is pinned to the widget's
bottom edge so the panel acts as the ground plane. All clips share one framing
span, so the model keeps the same 3D scale when the dance switches.
No materials, textures, lights or shadows are used, and no asset is converted
or duplicated. Playback time is read from the FBX version/timecode definition:
these 7700 files use the FBX 7 ktime base (46_186_158_000 ktimes/s), and their
`TimeMode` 6 means the baked keys land on 30 fps frames. The clips therefore
loop in 15.27 s and 19.8 s rather than at the earlier misread 100 fps.
Skinning uses FBX order-0 Euler rotations (`Rz @ Ry @ Rx`) and the clusters'
`TransformLink` matrices as bone bind poses; their `Transform` values are the
per-bone skinning offsets, not a mesh transform. Sampled hip-hop vertices match
Blender's FBX importer to within a few micrometres.

`DanceWidget` holds both clips and switches to the next one whenever the current
loop wraps, so the panel alternates automatically. `animation_names()` lists the
clips and `set_animation()` selects one manually; the scope label follows the
active clip through the `clipChanged` signal.

Each clip carries a `beats_per_loop` value (24 for the hip-hop loop, 31 for the
Samba loop), chosen so both dances run at a comparable speed across the engine's
50–180 BPM range. `Pipeline.snapshot()` publishes a small read-only
`music_clock` with the mapped musical tempo, the arranger's absolute beat
position (heartbeat beat in legacy mode), audio time and paused state. The
visualizer consumes it through `MusicTiming`/`set_music_timing()`; `push()`
does the same for normal session snapshots. No engine type crosses into the
dance panel.

Beat increments drive the pose directly, so tempo changes follow the actual
musical timeline and cannot accumulate drift. When only BPM is available, the
target speed (`clip duration × BPM / (60 × beats_per_loop)`) is EMA-smoothed; if
timing disappears, the last good speed is held instead of freezing. A paused
transport holds the current pose, a restarted beat clock re-anchors without a
jump, and loop wraps still alternate clips. `set_phase()`, `set_speed()` and
`set_beats_per_loop()` remain extension points for future features.

## MRT2 integration

`generation/engine.py` wraps the exported `.mlxfn` directly through MLX:

- Arguments: `[cond, temperature, top_k, cfg_musiccoca, cfg_notes, cfg_drums,
  neg_musiccoca, neg_notes, forced_tokens, *state]`.
- Conditioning width 141 = 12 MusicCoCa style tokens + 128 note tokens + 1 drum
  token. Raw mask is `-1`; the export offset is `+7`.
- Each call returns audio plus the next 165 state arrays; the engine keeps them,
  so generation is one continuous stream.
- The cold model emits a silent first frame. When no prefill is installed the
  pipeline performs one fully masked priming step and discards that frame.
- `mrt2_small` is used because it fits 8 GB and runs well inside the 40 ms frame
  budget. `MockEngine` provides a deterministic model-free path for tests.

### SpectroStream prefill

MRT2's Python API does not expose audio continuation, but the exported function
accepts `forced_tokens`. The engine implements the same mechanism as the C++
runtime's `prefill_state`:

1. Encode a 28 s excerpt of the conditioning source (by default the MIDI
   render; with `--conditioning audio`, the MP3 from 15 s) with
   `spectrostream_encoder.mlxfn` at 25 Hz -> `(650, 12)` RVQ codes.
2. Make each forced code unique across the 12 codebooks with
   `raw + k*1024 + 6`, shape `(1, 1, 12)`.
3. Run 649 forced frames through the transformer, then inject the last frame
   into the state slot that represents the previous frame.
4. Cache the 165-array state as `.cache/prefill_state_<model>_<digest>.safetensors`
   with a JSON sidecar recording the original compute time.

A cold start and a prefilled start produce materially different audio (earlier
comparison: correlation 0.011, peak 0.816 vs 0.434), confirming that the
recording changes generation rather than merely playing alongside it.

### Reference conditioning

- By default the conditioning source is an **instrumental rendering of the MIDI
  transcription**, not the MP3 (`ReferenceConfig.conditioning_source="midi"`).
  The 4/4 120 BPM transcription is analysed, a 16-bar loop is selected
  (bars 44–59, Eb–Ab–Bb–Eb), and a 48 s deterministic render is cached under
  `.cache/reference/`.
- `--texture electronic` (default) renders that loop with the shared eight-bar
  electronic pattern (deep and punch bass, offbeat stabs, sub pad, arpeggio,
  shimmer, and layered snare/clap/hats/shaker/toms, plus a four-on-the-floor
  kick for the conditioning render only). `--texture acoustic` restores the
  iteration-2 bass/pad/lead render. The texture, percussion flag, half-time
  flag and render version are part of the render, style-token and prefill cache
  identities, so the model always hears the same genre as the live arrangement.
- MusicCoCa embeds 10 s windows with a 5 s hop across that render, producing 10
  style windows of 12 RVQ tokens; the active window advances with session time
  (`fixed`, `drift` or `loop` modes). A text embedding can be blended in before
  tokenisation (`--text-style`, `--text-blend`) so the model is nudged toward
  "punchy electronic house, syncopated percussion, prominent snare backbeat,
  deep analog bass, arpeggiated synths, dark atmospheric pads, driving,
  instrumental, no vocals, no acoustic guitar".
- The prefill excerpt is taken from the same render, so the transformer state
  continues the intended electronic texture rather than a vocal recording or
  the older acoustic arrangement.
- The MP3 remains available for the `--conditioning audio` ablation and is
  still analysed for comparison; it is never mixed into the output.
- The pitch-class profile for the legacy note scheduler comes from
  `music/basic_pitch_transcription.mid`, voiced in MIDI register 48–76.

### Mixing and atmosphere

`LayerMixer` applies, in order:

1. a stateful 2nd-order high-pass at **250 Hz** and low-pass at **6 kHz** to
   the MRT2 layer, so it cannot fight the heartbeat/bass or add brittle highs;
2. a soft downward expander on the MRT2 bus (threshold −26 dBFS, 4:1,
   0.15 s release). Diagnostics showed MRT2 was the source of the continuous
   background bed between events; the expander attenuates that bed while leaving
   the active atmosphere untouched;
3. smoothed per-layer gains (default heartbeat 1.05, harmony/bass 0.44,
   percussion 0.95, MRT2 0.26, master 0.86);
4. a heartbeat-triggered sidechain duck on MRT2/harmony (depth 0.35, 8 ms
   attack-like envelope, 220 ms release) plus an extra percussion-triggered
   duck on MRT2 only (depth 0.35, faster release). The percussion bus itself is
   never ducked, so the backbeat stays punchy;
5. an instant-attack / smooth-release limiter at 0.94 and a hard clip guard.

The heartbeat itself is shaped in `HeartbeatSynth`: a 72→36 Hz lub and 60→32 Hz
dub, four deterministic per-beat variants, a low-passed noise transient, a
longer decay, a second-harmonic "body" term that adds presence without lowering
the 140 Hz low-pass, no offbeat tick by default, and soft tanh saturation on the
summed thump bus. Percussion voices are peak-calibrated per kind so no single
drum can dominate the limiter.

## Session artifacts

Every session directory contains:

| File | Contents |
|---|---|
| `audio.wav` | 16-bit stereo 48 kHz recording of the **mixed** output (playback thread). |
| `score.mid` | Type-1 SMF with tempo map, notes and drums; atomically rewritten every 2 audio seconds and at shutdown. |
| `midi_analysis.json` | Key, chords, bars, loop, theme, diagnostics and stats (non-legacy modes). |
| `report.json` | Configuration, measurements, validation and per-frame time series. |
| `report.md` | Human-readable summary of the same report. |

## Shutdown

`Pipeline.stop()` stops the generation loop, joins it, stops playback (draining
the ring and recording the tail because `AudioConfig.drain_on_stop=True`), stops
the sensor, closes the WAV, writes the final MIDI and both reports. Ctrl-C
follows the same path.
