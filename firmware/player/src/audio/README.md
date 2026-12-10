# Audio

Planned playback path.

- Local file decode (format TBD after codec selection).
- I2S/DAC output; volume control; headphone detection if hardware supports it.
- A local ring buffer with explicit underrun counting.
- No network dependency for playback; sync happens before/after a workout.
- Audio work must not run on the BLE callback or Wi-Fi event thread.

The Mac server's `server/src/diastole/audio/` is the reference for mixing and
heartbeat behavior, not code to copy onto the MCU.
