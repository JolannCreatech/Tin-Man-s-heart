# Diastole Player firmware

Planned ESP32 firmware for the dedicated portable player. **No firmware is
implemented in this phase.**

## Responsibilities

- Audio playback from local storage.
- BLE client for the Garmin/standard Heart Rate Service (0x180D / 0x2A37).
- Wi-Fi sync with the Mac server and optional live telemetry.
- Display, physical buttons and battery management.
- Firmware update with rollback.
- A local adaptation policy that works with no Mac and no phone.

## Toolchain decision (open)

ESP-IDF or PlatformIO will be chosen after the board, audio codec and memory
budget are selected. Do not assume Wi-Fi, BLE and audio can all run without
measured coexistence work.

## Layout

```
player/
├── src/
│   ├── bluetooth/     BLE HR client, phone configuration peripheral
│   ├── audio/         decode, I2S/DAC, ring buffer, volume
│   ├── display/       status/track/zone rendering
│   ├── storage/       library manifest, session buffer
│   ├── connectivity/  Wi-Fi provisioning, sync, firmware update
│   └── controls/      buttons, debounce, shortcuts
├── include/           board and shared headers (future)
└── test/              host-side unit tests (future)
```

Each `src/` subdirectory has its own README describing its boundary. No source
files are created until the hardware decision is recorded.
