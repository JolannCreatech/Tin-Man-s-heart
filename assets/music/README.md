# Music assets

Small reference material used to condition generation and to analyse the
source song:

| File | Role |
|---|---|
| `The Wizard Of Oz - If I Only Had A Heart.mp3` | Original reference recording (never mixed into output) |
| `basic_pitch_transcription.mid` | Basic Pitch transcription used for pitch profile/harmony |
| `major-scale.mid` | Small MIDI fixture used by analysis tests |

The default conditioning source is an instrumental **render of the MIDI**, not
the MP3. Cached renders and prefill states live under `.cache/` and are ignored.

These files are referenced by `server/src/diastole/config.py` as
`RESOURCE_ROOT / "assets" / "music"`. A packaged app reaches them through the
companion `assets` symlink.
