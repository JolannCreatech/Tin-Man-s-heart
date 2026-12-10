# Presets

Future home for persisted generation presets (style, model, CFG/mix, zone
policy). Today the eight performance pads and their prompts/instrument palettes
are defined in code:

`server/src/diastole/music/styles.py`

The wire format is defined by
`shared/schemas/generation_preset.schema.json`. No JSON preset is committed
until the server preset API exists, so there is no second source of truth to
drift from the working code.
