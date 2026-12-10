# Glossary

| Term | Meaning |
|---|---|
| **BPM** | Beats per minute of the heart rate, 30–220 in this system |
| **Physiological state** | Smoothed, validated BPM plus arousal, trend and variability |
| **Musical parameters** | Tempo, density, activity, dynamics and intensity derived from the physiological state |
| **Conditioning** | The 141-token MRT2 input: 12 style + 128 note + 1 drum token |
| **Style token** | One MusicCoCa embedding token (12 per frame) |
| **Prefill** | SpectroStream state injection that seeds MRT2 from a reference excerpt |
| **Session** | One continuous generation/playback run with a WAV, MIDI and report |
| **Zone** | A named BPM range used for training and adaptation |
| **Preset** | A named generation + mix configuration |
| **Track** | A playable audio item in the library |
| **Player** | The ESP32 hardware device |
| **Server** | The macOS backend that owns MRT2 and session state |
| **Desktop** | The PyQt5 macOS console |
| **Garmin source** | A watch/strap exposing the standard BLE Heart Rate Service |
| **Manifest** | Versioned list of tracks/files the player should hold |
| **Artifact** | A file produced by a session (WAV, MIDI, JSON/Markdown report) |
