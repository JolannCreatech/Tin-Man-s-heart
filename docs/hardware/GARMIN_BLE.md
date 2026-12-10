# Garmin as a heart-rate source

Status: **implemented on macOS, planned on ESP32**.

## Decision

For the first version, Garmin is exclusively a heart-rate data source. The watch
broadcasts the standard Bluetooth Low Energy Heart Rate Service; the Mac (today)
or the ESP32 player (planned) acts as a BLE client.

No Garmin Connect IQ application is developed at this stage.

## BLE contract

| Item | Value |
|---|---|
| Service | `0x180D` — Heart Rate |
| Characteristic | `0x2A37` — Heart Rate Measurement |
| Notification | required |
| BPM encoding | flags bit 0: `0` = uint8 at byte 1, `1` = uint16 little-endian at bytes 1–2 |
| Optional fields | sensor contact, energy expended, RR intervals (flags bits 1–4) |

The current implementation is
`server/src/diastole/connection/garmin.py`; it parses 8/16-bit payloads and
rejects values outside 30–220 BPM. The ESP32 implementation must use the same
validation and expose the same `HeartRateSample` shape.

## Behaviour

- Connect on demand; retry with backoff on failure.
- A disconnect marks the stream stale but does not stop music.
- The server/player holds the last valid BPM for a bounded period, then falls
  back to the configured manual/simulated source.
- The heartbeat layer is generated from the mapped tempo, not phase-locked to
  individual strap beats.

## Why not Connect IQ

- The standard service already works with Garmin watches and straps.
- A Connect IQ app adds watch-side installation, permissions and battery cost
  without changing the data.
- The player must also work with non-Garmin straps that expose `0x180D`.

If Garmin-specific data (body battery, stress, running dynamics) becomes a
product requirement later, it will be a separate, explicit integration, not a
prerequisite for heart-rate-driven music.
