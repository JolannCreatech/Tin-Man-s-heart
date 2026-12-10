# Shared architecture layer

`shared/` is the single home for contracts that cross a process or device
boundary. It contains no application code.

| Directory | Contents | Status |
|---|---|---|
| `schemas/` | JSON Schemas for heart rate, zones, sessions, tracks, presets, devices, users | Draft v1 |
| `protocols/` | BLE service, device identity, HTTP/WebSocket conventions | Draft |
| `documentation/` | Glossary, compatibility notes, migration rules | Draft |

## Rules

1. A field used by two platforms is defined here first.
2. Schemas are additive; breaking changes require a version bump.
3. Generated clients (Swift, C++, Python) are welcome later, but the schema is
   the source of truth, not a generated file checked in by hand.
4. Secrets are never part of a shared schema.
5. The current Python types remain authoritative inside the server until the
   wire models are implemented and round-trip tested.

See [`schemas/README.md`](schemas/README.md), [`protocols/README.md`](protocols/README.md)
and [`documentation/README.md`](documentation/README.md).
