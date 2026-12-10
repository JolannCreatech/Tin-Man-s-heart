# Diastole Desktop (macOS)

The existing PyQt5 console is preserved here, with its UI framework and visual
design unchanged. It is the current, working desktop application.

## Layout

```
src/diastole_desktop/
├── interface/        CLI (run/dev/rec), terminal dashboard, server launcher
├── ui/               PyQt5 fullscreen console, views, dance visualizer
└── services/         integration seam for the future server client (documented,
                      not implemented yet)
```

`SessionController` in `ui/controller.py` is the only place that owns a
`Pipeline`; all widgets receive immutable snapshots through Qt signals. That is
the seam that will later be replaced by an HTTP/WebSocket client to the Diastole
Server without rewriting the views.

## Running

```bash
# From the repository root:
uv run diastole run                 # fullscreen console with the real model
uv run diastole run --mock --no-audio
uv run diastole run --no-gui        # terminal dashboard
```

The command name is unchanged. The package can also be launched with
`uv run python -m diastole_desktop run`.

## Relationship to the server

Today the controller constructs `diastole.runtime.pipeline.Pipeline` in-process.
That is intentional during the migration: the desktop remains fully usable while
the server API is built. The future path is documented in
[`../docs/architecture/DEVELOPMENT_ROADMAP.md`](../docs/architecture/DEVELOPMENT_ROADMAP.md)
and [`../docs/architecture/API_CONTRACTS.md`](../docs/architecture/API_CONTRACTS.md).

## Assets

The dance visualizer still reads the bundled FBX files from the repository-level
`3D_assets/` directory (and from a `3D_assets/` companion folder beside a
packaged `.app`). `desktop/assets/` documents the intended future home of
desktop-specific media; nothing is duplicated or moved yet.
