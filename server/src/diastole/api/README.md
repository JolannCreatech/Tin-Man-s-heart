# API layer (future)

This directory will contain the FastAPI application and the WebSocket streams
described in `docs/architecture/API_CONTRACTS.md`.

Planned modules:

```
api/
├── app.py            FastAPI factory, lifespan, dependency wiring
├── routes/
│   ├── generation.py
│   ├── audio.py
│   ├── heart_rate.py
│   ├── training.py
│   ├── sessions.py
│   ├── devices.py
│   └── configuration.py
├── websockets/
│   ├── session_stream.py
│   └── device_stream.py
└── schemas/          request/response models (shared schemas first)
```

It is intentionally empty in this foundation phase: the working desktop talks
to `diastole.runtime.pipeline.Pipeline` in-process, and the extraction is
Phase 1 of `docs/architecture/DEVELOPMENT_ROADMAP.md`.
