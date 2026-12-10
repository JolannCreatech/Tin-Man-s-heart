# Models

Model weights are **not** stored in Git.

Current layout:

```
assets/magenta-rt-v2/          symlink to the external Magenta checkout
├── models/
│   └── mrt2_small/
│       ├── mrt2_small.mlxfn
│       └── mrt2_small_state.safetensors
└── resources/
    ├── musiccoca/
    └── spectrostream/
```

`scripts/link_assets.sh` creates the symlinks; `MAGENTA_HOME` can point at a
different checkout. The engine resolves `paths.models_dir() / model_size`, so
moving weights requires changing the link target, not the code.

Future model management (desktop/server) will list, validate and download model
packages, but the runtime contract stays: a model directory contains
`<name>.mlxfn`, `<name>_state.safetensors` and any prefill caches under
`.cache/`.
