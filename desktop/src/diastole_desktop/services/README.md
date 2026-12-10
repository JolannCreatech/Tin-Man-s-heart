# Desktop services (future)

This directory is the planned integration seam between the PyQt5 desktop and
the Diastole Server.

The current desktop already has that seam in
`../ui/controller.py::SessionController`: views never own a pipeline or run
inference. The next step is to add a server-backed implementation with the same
signal contract:

- `snapshotReady(dict)` — session snapshots from `GET /api/v1/sessions/{id}` or
  a WebSocket subscription;
- `sessionFinished(dict)` / `sessionFailed(str)`;
- `sourceReady(str)` / `sourceFailed(str)` for the Manual/Garmin input selector.

Command methods (`start`, `pause`, `set_bpm`, `set_style`, `set_gain`, ...) map
to the endpoint groups in `docs/architecture/API_CONTRACTS.md`.

Nothing is implemented here yet: the local pipeline remains the production path
until the server endpoints exist and pass the same GUI tests.
