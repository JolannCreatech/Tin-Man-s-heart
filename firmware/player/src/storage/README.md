# Storage

Planned local storage.

- Library manifest with track metadata and SHA-256 digests.
- Audio files, playlists and presets.
- Session buffer for outdoor workouts, uploaded when Wi-Fi returns.
- Atomic writes: a power loss must not corrupt the manifest or the current
  track.
- USB mass-storage mode exposes a documented directory layout for recovery.

No model weights or server-generated reports are stored if they do not fit the
device budget; the device keeps summaries and optional audio recordings.
