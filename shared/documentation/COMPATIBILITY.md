# Compatibility and migration rules

Status: draft. Applies once the server/iOS/player implementations begin.

## Supported baselines

| Component | Baseline | Notes |
|---|---|---|
| Python | 3.12 | `.python-version`; do not change without a measured reason |
| MLX | 0.31.1 | 0.32.x cannot import the shipped `.mlxfn`; pinned in `server/pyproject.toml` |
| Magenta RealTime | 2.0.3 | `magenta-rt[mlx]`; model files remain external |
| macOS | Apple Silicon | MRT2/MLX path is verified there |
| Desktop | PyQt5 5.15+ | UI framework is intentionally preserved |
| iOS | TBD | Swift/SwiftUI; minimum deployment target not chosen |
| ESP32 | TBD | ESP-IDF or PlatformIO; board not chosen |

## Migration rules

1. The working desktop command `uv run diastole run` must keep working through
   every milestone.
2. Engine behavior is preserved before it is moved behind HTTP: compare WAV,
   MIDI and report for the same seed/BPM/scenario.
3. Wire schemas are additive within a version. A breaking change needs a new
   `schema_version` and a migration function.
4. Model weights are never committed. `assets/magenta-rt-v2/{models,resources}`
   stay ignored and symlinked.
5. A client that cannot reach the server degrades explicitly; it never silently
   simulates a server response.
6. No component may rewrite another component's persisted data without a
   documented migration.

## Deprecation

- Announce a deprecation in `docs/architecture/DEVELOPMENT_ROADMAP.md` and the
  API changelog.
- Keep the old endpoint/field for at least one minor release after clients have
  a replacement.
- Remove only with a tested migration path for stored sessions and settings.
