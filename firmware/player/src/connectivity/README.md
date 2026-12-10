# Connectivity

Planned Wi-Fi and firmware-update layer.

- Provisioning (BLE from iOS or USB configuration file).
- Sync with the Mac server: manifest reconciliation, track download, session
  upload, optional live WebSocket telemetry.
- Firmware update: download, verify digest/signature, write inactive slot,
  reboot, confirm, roll back on failure.
- Wi-Fi credentials are write-only and never logged.

See `../../../shared/protocols/TRANSPORT.md` and
`../../../docs/architecture/API_CONTRACTS.md`.
