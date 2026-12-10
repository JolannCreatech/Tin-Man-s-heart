# BLE Heart Rate Service

Canonical contract for Garmin (and any standard BLE strap) as a heart-rate
source.

## Service and characteristic

| Item | UUID | Properties |
|---|---|---|
| Heart Rate Service | `0000180d-0000-1000-8000-00805f9b34fb` | primary service |
| Heart Rate Measurement | `00002a37-0000-1000-8000-00805f9b34fb` | notify |

Short forms `0x180D` and `0x2A37` are used in documentation; implementations
must use the full 128-bit UUIDs.

## Measurement payload

Byte 0 is a flags field:

| Bit | Meaning |
|---|---|
| 0 | BPM value size: 0 = uint8 at byte 1, 1 = uint16 little-endian at bytes 1–2 |
| 1 | Sensor contact status supported |
| 2 | Sensor contact detected (valid when bit 1 is set) |
| 3 | Energy expended present (uint16 kJ) |
| 4 | RR intervals present (uint16 units of 1/1024 s) |

Parsing rules:

1. Reject an empty payload.
2. Read the BPM according to bit 0.
3. Reject BPM outside **30–220** (same bound as the current server processor).
4. Optional fields are parsed only when their flag is set; do not assume a
   fixed payload length.
5. RR intervals, when present, are converted to milliseconds:
   `round(raw * 1000 / 1024)`.
6. Timestamp the sample on receipt; the BLE packet carries no wall clock.

## Connection behaviour

- Scan by service UUID, not by device name.
- Connect, discover the service, subscribe to `0x2A37`.
- Wait for the first notification with a bounded timeout (the current Mac client
  uses 10 s and fails loudly instead of silently simulating).
- Reconnect with exponential backoff (1, 2, 4, 8 s, capped at 30 s).
- A disconnect is not fatal: mark the sample stream stale and keep playback
  running.
- The device may be a Garmin watch or a chest strap; both expose the standard
  service.

## Current implementation

`server/src/diastole/connection/garmin.py`:

- `parse_heart_rate(data)` handles 8/16-bit payloads and range rejection.
- `GarminHeartRateSensor` runs the BLE loop on a background thread and exposes
  the same `HeartRateSensor` interface as the simulator.
- Tests use a fake Bleak client, so no hardware is required in CI.

## ESP32 implementation notes

- The player is a BLE **central** for this service.
- It may simultaneously be a BLE **peripheral** for iOS configuration; use a
  separate GATT server and do not block the HR notification callback.
- Keep the BLE stack off the audio render thread; publish the latest sample
  through a lock-free/locked snapshot.
- No Garmin Connect IQ application is required or planned.
