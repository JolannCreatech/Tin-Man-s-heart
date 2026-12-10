# Shared schemas (draft v1)

JSON Schema 2020-12 documents for data that crosses a process or device
boundary. They are contracts, not generated code.

| File | Model |
|---|---|
| `heart_rate_sample.schema.json` | One BPM/RR measurement |
| `training_zone.schema.json` | Ordered zone set for a user |
| `training_session.schema.json` | Session index, summary and artifacts |
| `music_track.schema.json` | Playable library track |
| `generation_preset.schema.json` | MRT2 generation + mix preset |
| `device_state.schema.json` | Player/phone/desktop/server state |
| `user_config.schema.json` | Profile and preferences (no secrets) |

## Validation

When a server endpoint is added, validate requests with these schemas and add a
round-trip test. Python's `jsonschema` package is not a current dependency; add
it to `server/pyproject.toml` only when the API layer is implemented.

## Compatibility

- Adding an optional property is backward compatible.
- Removing/renaming a property or changing a type requires `schema_version: 2`.
- `additionalProperties: false` is intentional at the boundary: unknown fields
  must be added to the schema first, not silently ignored.
- Persisted files record the schema version they were written with.

See [`../../docs/architecture/DATA_MODELS.md`](../../docs/architecture/DATA_MODELS.md)
for examples and the relationship to the current Python types.
