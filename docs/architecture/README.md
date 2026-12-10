# Architecture

| Document | Purpose |
|---|---|
| [`SYSTEM_ARCHITECTURE.md`](SYSTEM_ARCHITECTURE.md) | Components, ownership, processes, interactions and failure rules |
| [`DATA_FLOW.md`](DATA_FLOW.md) | Implemented and planned data paths between Garmin, player, server, desktop and iOS |
| [`API_CONTRACTS.md`](API_CONTRACTS.md) | Preliminary HTTP/WebSocket endpoint groups |
| [`DATA_MODELS.md`](DATA_MODELS.md) | Shared wire structures and their relationship to current Python types |
| [`DEVELOPMENT_ROADMAP.md`](DEVELOPMENT_ROADMAP.md) | Implementation order, exit criteria and risks |
| [`ENGINE_ARCHITECTURE.md`](ENGINE_ARCHITECTURE.md) | Detailed current signal chain: MRT2, heartbeat, arrangement, mixer, dance visualizer |

The first five documents describe the DIASTO² target. `ENGINE_ARCHITECTURE.md`
is the preserved, implementation-level description of the working product and
must remain true after every refactor.
