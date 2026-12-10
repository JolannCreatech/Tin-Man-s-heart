# Shared protocols

| Document | Purpose | Status |
|---|---|---|
| [`BLE_HEART_RATE.md`](BLE_HEART_RATE.md) | Garmin/standard BLE Heart Rate Service | macOS implemented; ESP32 planned |
| [`DEVICE_IDENTITY.md`](DEVICE_IDENTITY.md) | IDs, pairing, trust and revocation | Planned |
| [`TRANSPORT.md`](TRANSPORT.md) | HTTP/WebSocket conventions, versioning, errors | Planned |

Protocol changes that affect a shipped client must be additive or versioned.
See [`../../docs/architecture/API_CONTRACTS.md`](../../docs/architecture/API_CONTRACTS.md)
for endpoint groups.
