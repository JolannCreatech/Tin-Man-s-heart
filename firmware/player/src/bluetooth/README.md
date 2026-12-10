# Bluetooth

Planned BLE layer.

- **Central role**: scan/connect to the standard Heart Rate Service
  `0x180D`, subscribe to `0x2A37`, parse 8/16-bit BPM, reconnect with backoff.
- **Peripheral role**: configuration service for iOS (pairing code, Wi-Fi
  credentials, profile/sync commands).
- Publish the latest heart-rate sample to the audio/adaptation layer without
  blocking the BLE callback.
- Never stop playback because the strap disconnected.

See `../../../shared/protocols/BLE_HEART_RATE.md`.
