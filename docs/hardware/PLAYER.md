# Diastole Player — hardware requirements (draft)

Status: **requirements only**. No board, codec or enclosure is committed.

## Product constraints

- Portable, wearable, one-hand operation with physical buttons.
- Works outdoors without a phone or Mac.
- Battery life target: at least 6 hours of continuous playback + BLE heart rate;
  stretch target 10 hours.
- Light enough to clip or strap; no fragile touch-only interaction.
- Local storage for a meaningful library (target 32 GB minimum, 64 GB preferred).
- USB mass-storage recovery mode and Wi-Fi sync.

## Subsystems

| Subsystem | Responsibility | Open decision |
|---|---|---|
| MCU | BLE central, audio decode/playback, UI, storage | ESP32-S3 vs ESP32-C6 (BLE 5, memory, I2S) |
| Audio | I2S DAC/amp, headphone output, volume | Codec/amp choice, output power, jack vs USB-C |
| Storage | microSD or eMMC, filesystem | microSD for serviceability; wear/performance check |
| Display | status, track, BPM/zone, battery | Small monochrome/colour LCD; sunlight readability |
| Controls | play/pause, next/prev, volume, mode | 4–6 tactile buttons; no touch requirement |
| BLE | Garmin HR service client; phone configuration peripheral | Antenna keep-out and coexistence with Wi-Fi |
| Wi-Fi | library/firmware sync; optional live telemetry | 2.4 GHz only; provisioning flow |
| Power | battery, charging, fuel gauge | USB-C charging; safe discharge cutoff |
| Enclosure | wearability, buttons, display window | Clip/armband; repairability |

## Non-functional requirements

- Audio underruns are counted and exposed; a dropout must not reboot the player.
- Garmin disconnect/reconnect must not interrupt playback.
- Firmware update is atomic with rollback; a failed update leaves a bootable
  image.
- USB mode exposes a documented directory layout; no proprietary tool required.
- The device ID is stable and printed/displayed for pairing.

## Not in this phase

- No schematic, PCB, BOM, firmware implementation or enclosure model.
- No audio codec selection without a listening and power measurement.
- No claim that the current desktop audio path fits the MCU; the server engine
  stays on macOS, the player gets a reduced local policy.
