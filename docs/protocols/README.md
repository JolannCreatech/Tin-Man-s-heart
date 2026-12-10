# Protocols

The canonical protocol documents live with the shared layer so firmware, iOS,
desktop and server can consume the same text:

| Protocol | Canonical document | Status |
|---|---|---|
| BLE Heart Rate Service (Garmin → Mac/ESP32) | [`../../shared/protocols/BLE_HEART_RATE.md`](../../shared/protocols/BLE_HEART_RATE.md) | macOS implemented; ESP32 planned |
| Device identity and pairing | [`../../shared/protocols/DEVICE_IDENTITY.md`](../../shared/protocols/DEVICE_IDENTITY.md) | Planned |
| HTTP/WebSocket transport conventions | [`../../shared/protocols/TRANSPORT.md`](../../shared/protocols/TRANSPORT.md) | Planned |
| API endpoint groups | [`../architecture/API_CONTRACTS.md`](../architecture/API_CONTRACTS.md) | Design only |
| Shared data models | [`../architecture/DATA_MODELS.md`](../architecture/DATA_MODELS.md) | Design only |

`docs/protocols/` exists as the discoverable index for protocol decisions; the
actual contracts live in `shared/` to avoid duplicating them across platforms.
