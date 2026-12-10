# Diastole Mobile

Planned iOS companion application. **No application code exists in this
repository yet.**

## Scope

- User profile and training profiles.
- Heart-rate zones and zone editing.
- Music library browsing and synchronisation from the Diastole Server.
- Playlist management.
- Device configuration (player pairing, Wi-Fi provisioning, firmware channel).
- Session history and statistics.
- Optional live remote view of a Mac session.

## Non-goals

- No MRT2 generation on the phone.
- No audio streaming over BLE.
- No cloud account requirement.
- No Garmin Connect IQ app.

## Layout

```
ios/
├── Diastole/        SwiftUI application target (placeholder)
└── DiastoleTests/   unit tests target (placeholder)
```

The project will be created when the server API is usable. See
[`../docs/architecture/SYSTEM_ARCHITECTURE.md`](../docs/architecture/SYSTEM_ARCHITECTURE.md),
[`../docs/architecture/API_CONTRACTS.md`](../docs/architecture/API_CONTRACTS.md)
and [`../shared/schemas/`](../shared/schemas/).
