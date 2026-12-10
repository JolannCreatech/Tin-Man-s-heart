# Device identity and pairing

Status: planned. This document defines the vocabulary; the registry is not
implemented.

## Identifiers

| Entity | Prefix | Example | Stability |
|---|---|---|---|
| User | `usr_` | `usr_default` | stable across devices |
| Server install | `srv_` | `srv_mac_studio` | created once per install |
| Player | `dev_` | `dev_player_01` | burned/derived from hardware, stable |
| Phone | `dev_` | `dev_iphone_01` | per app install |
| Desktop | `dev_` | `dev_desktop_01` | per app install |
| Heart-rate sensor | `hr_` | `hr_garmin_01` | BLE address + user alias |
| Session | `ses_` | `ses_20261210_173000` | unique per session |
| Track | `trk_` | `trk_01` | content-addressed recommendation |
| Preset | `prs_` | `prs_default` | user-visible stable id |
| Zone set | `zones_` | `zones_default` | stable |

IDs are opaque to clients: never parse meaning from an ID. Prefixes exist for
debugging and log readability.

## Pairing flow (player)

1. Desktop/iOS requests `POST /api/v1/devices/pair`.
2. Server returns a short code (six digits) and a 2-minute expiry.
3. The player displays the same code (or receives it over BLE configuration).
4. The client confirms with `POST /api/v1/devices/{id}/confirm`.
5. Server issues a per-device token; the token is stored in the platform secure
   store (Keychain / ESP32 NVS with encryption).
6. Revoking a device invalidates its token and removes it from the user's
   device list; the player keeps local playback but loses sync.

## Trust rules

- The local server binds to localhost/LAN by default; pairing is required for
  any non-loopback client.
- Tokens are bearer credentials; never put them in URLs or logs.
- Wi-Fi credentials are write-only: the server/iOS may send them to a player,
  but no API returns them.
- A player may be paired to one user at a time; unpair before transferring
  ownership.
- Session uploads are scoped to the device token and user.

## Open questions

- Hardware-rooted player identity (secure element vs eFuse MAC derivation).
- Token rotation interval and offline grace period.
- Whether the iOS app talks to the player over BLE for initial Wi-Fi
  provisioning only, or also for settings after pairing.
