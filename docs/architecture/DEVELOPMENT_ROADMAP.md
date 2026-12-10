# Diastole² — Development Roadmap

Status: planning document. The order is chosen to keep the working desktop app
alive while each boundary becomes real.

## Guiding principles

1. **The current app is the acceptance test.** The desktop must keep launching,
   the mock pipeline must keep passing, and a real-model session must keep
   producing the same kind of WAV/MIDI/report after every milestone.
2. **Extract, do not rewrite.** The engine is moved behind a process boundary
   with its behavior unchanged; the UI keeps its framework and visual design.
3. **Contracts before clients.** Wire schemas and endpoint shapes are agreed
   before iOS or firmware code depends on them.
4. **Offline first for the player.** Outdoor training must not require the Mac
   or a phone.
5. **No speculative abstractions.** A directory or interface appears when a
   milestone needs it, with a test or a documented contract.

## Phase 0 — Foundation (this repository state)

Delivered by the cleanup:

- `main` is the consolidated baseline; `dev` is retained; `DIASTO²` is the
  architecture branch.
- Existing engine, desktop UI, dance visualizer, Garmin BLE client, assets,
  scripts and tests are preserved.
- Monorepo split into `server/` and `desktop/` Python packages with a workspace
  lockfile.
- Shared schemas, protocols and architecture docs are in place.

Exit criteria: `uv sync --extra dev`, `uv run diastole --help`,
`uv run diastole dev --no-smoke` and a headless desktop construction work.

## Phase 1 — Server architecture and engine integration

Goal: a headless `diastole-server` process that owns the existing engine and
session runtime, with no UI.

Work:

1. Add a FastAPI application under `server/src/diastole/api/` with `/health`,
   `/configuration` and the session commands from `API_CONTRACTS.md`.
2. Wrap the existing `Pipeline` in a session manager that owns its lifecycle,
   emits snapshots and serializes commands on one event loop.
3. Replace the desktop's direct `Pipeline` construction with a server client
   behind the existing `SessionController` signal contract; keep a local
   in-process mode as a fallback for development and emergency use.
4. Add a WebSocket snapshot stream and verify 5–20 Hz delivery under a real
   model session.
5. Add API tests: health, create/start/pause/stop, invalid commands, reconnect,
   report download.
6. Keep the engine startup path, model cache and asset resolution unchanged.
7. Add a server launcher script and a macOS `launchd`/menu-bar supervision
   option only after the process is stable.

Exit criteria:

- Desktop runs a complete session entirely through HTTP/WS.
- A server-only headless session produces the same artifacts as today.
- Mock API tests pass without loading the model.
- No regression in inference latency, buffer behavior or audio output.

## Phase 2 — ESP32 player and BLE heart-rate reception

Goal: a standalone player that plays local audio and reacts to a Garmin strap.

Work:

1. Choose ESP-IDF or PlatformIO and commit the project configuration only after
   the board and audio codec are selected.
2. Implement the BLE central for the standard Heart Rate Service (0x180D /
   0x2A37), with reconnect and staleness handling.
3. Implement local storage and a simple library manifest; verify checksums.
4. Implement playback with the selected DAC/I2S path; no network required.
5. Implement buttons, display and battery reporting.
6. Implement a first local adaptation policy (tempo/energy/playlist selection)
   that is explicitly less capable than the server engine.
7. Add a host-side unit test for the heart-rate parser and manifest logic; add
   hardware-in-the-loop tests for BLE and playback.

Exit criteria:

- A 30-minute outdoor session runs with no phone or Mac.
- Garmin disconnect/reconnect does not stop playback.
- A local session summary can be exported over Wi-Fi or USB.
- Audio glitches are measured, not assumed (buffer/underrun counters).

## Phase 3 — Desktop application integration

Goal: the preserved console becomes a polished server client.

Work:

1. Server supervision: start/stop/health, port, model folder, log tail.
2. Model management: installed models, validation, prefill cache status.
3. Library and preset management using the API contracts.
4. Device management: pair player, Wi-Fi setup, firmware channel.
5. Training session visualization: zone timeline, HR chart, session history.
6. Keep the current dance/spectrum/control deck behavior; only the data source
   changes.
7. Add UI tests with a fake server transport so no model is needed.

Exit criteria:

- The desktop can run against a local server and against a fake server.
- Closing/reopening the desktop does not kill an active server session.
- All existing Qt tests pass with the client adapter.

## Phase 4 — iOS companion application

Goal: configure, browse and review without duplicating the engine.

Work:

1. Create the Xcode project under `mobile/ios/Diastole/` (SwiftUI, iOS target).
2. Implement profile/zone editing and training-profile management.
3. Implement library browsing, playlist editing and sync status.
4. Implement device setup (player pairing, Wi-Fi credentials, firmware).
5. Implement session history and statistics with local caching.
6. Add a remote-view WebSocket client for a live session.
7. Add unit tests for models, API decoding and offline cache behavior.

Exit criteria:

- Core screens work against the local server.
- The app never downloads model weights or generates audio.
- Offline mode shows cached history without errors.
- Accessibility and Dynamic Type pass a first review.

## Phase 5 — Cross-platform synchronization

Goal: one coherent ecosystem rather than four demos.

Work:

1. Versioned library manifests and atomic player sync.
2. Session upload with idempotency and conflict resolution.
3. Preset/profile propagation across desktop, iOS and player.
4. Firmware update channel and rollback.
5. Telemetry/health dashboards with privacy controls.
6. End-to-end test: desktop creates preset → iOS edits zones → player syncs →
   outdoor session → server ingests → desktop/iOS display it.

Exit criteria:

- A full round trip works with the network unplugged at the player for the
  workout and reconnected afterwards.
- No duplicate sessions or tracks after retries.
- Schema migrations are tested with old fixtures.

## Milestone dependencies

```
Phase 0 ──► Phase 1 ──► Phase 3 ──► Phase 5
                │                       ▲
                ├──► Phase 2 ───────────┤
                └──► Phase 4 ───────────┘
```

- Phase 2 can start in parallel with Phase 1 once the BLE and storage contracts
  are stable; it must not block the server extraction.
- Phase 4 depends on the API being usable, not on the final desktop polish.
- Phase 5 starts only when at least one client and the player can exchange a
  session.

## Risks and mitigations

| Risk | Mitigation |
|---|---|
| Engine extraction changes audio | Keep the in-process path and compare artifacts/latency before switching the default |
| MLX/MLXFN incompatibility | Pin `mlx==0.31.1`; keep the existing import test; never upgrade casually |
| ESP32 audio quality/underruns | Choose the codec early; measure with a logic analyzer and a real speaker; keep a local buffer |
| BLE disconnects outdoors | Last-known BPM with bounded hold; never stop playback on disconnect |
| API drift between clients | Shared JSON Schemas + generated/validated clients; contract tests |
| Scope creep into cloud | Local-first default; cloud is an explicit adapter, not a requirement |
| Model files in git | Keep `assets/magenta-rt-v2/{models,resources}` ignored and symlinked |

## Non-goals for the next phase

- No Garmin Connect IQ app.
- No cloud account or streaming service.
- No rewrite of the PyQt5 UI.
- No replacement of the Magenta RealTime 2 engine.
- No audio streaming over BLE.
- No iOS or firmware feature implementation beyond the documented skeletons.
