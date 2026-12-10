# HTTP and WebSocket transport conventions

Status: planned. See `docs/architecture/API_CONTRACTS.md` for endpoint groups.

## HTTP

- Base path `/api/v1`; JSON UTF-8; binary only for audio artifacts.
- `Authorization: Bearer <token>` for every non-loopback request.
- `Content-Type: application/json` for control bodies.
- `Idempotency-Key` on mutating requests that a client may retry.
- Errors: RFC 9457 `application/problem+json` with `type`, `title`, `status`,
  `detail`, `instance`.
- Pagination: `limit` + opaque `cursor`; responses include `next_cursor`.
- Conditional library downloads: `ETag` / `If-None-Match`; audio supports Range.
- Timeouts: clients use 10 s for commands, 60 s for file transfers; the server
  never holds a command open while inference runs.

## WebSocket

- URL: `/api/v1/ws/sessions/{id}` and `/api/v1/ws/devices/{id}`.
- First server frame is `hello` with `server_version`, `protocol_version` and
  `heartbeat_interval_s`.
- Client subscribes to topics; the server sends only those.
- Snapshots are coalesced. `seq` is monotonic; a gap means "request a full
  snapshot", not "replay everything".
- Ping/pong every 15 s; close after 45 s without a pong.
- Reconnect with exponential backoff and jitter; re-subscribe, then fetch state.
- No command is replayed automatically after reconnect.
- Binary frames are reserved for future audio/telemetry; v1 uses JSON text.

## Versioning

- Additive fields are allowed within v1.
- Removing or changing a field requires `/api/v2` and a migration plan.
- Clients must ignore unknown fields (schemas use `additionalProperties: false`
  at write boundaries, but readers stay forward-compatible).
- The server reports its protocol version in `/health` and `hello`.

## Time and ordering

- Wire timestamps are RFC 3339 UTC.
- Session ordering uses the server's audio clock, not wall time.
- Device telemetry is best-effort; a late packet never rewinds session state.
- A client that reconnects receives the latest snapshot plus a new `seq`; it
  must not assume the missed events can be reconstructed.

## Security

- TLS is required for non-loopback connections; localhost may use plain HTTP
  during development only.
- CORS is denied by default; the desktop and iOS clients are native, not browser
  apps.
- Rate-limit pairing and command endpoints.
- Log metadata, not heart-rate payloads or tokens.
