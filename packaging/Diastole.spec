# -*- mode: python ; coding: utf-8 -*-
"""PyInstaller spec for the DIASTOLE macOS .app.

The MRT2 weights are deliberately not bundled: they are read at runtime from
$MAGENTA_HOME/magenta-rt-v2/models.  In a packaged build MAGENTA_HOME defaults
to the assets/ directory beside Diastole.app, created by scripts/build_app.sh.
"""

from pathlib import Path

from PyInstaller.utils.hooks import collect_all

ROOT = Path(SPECPATH).resolve().parent.parent
ENTRYPOINT = ROOT / "packaging" / "entrypoint.py"

# Collect native/MLX pieces and the Python modules that PyInstaller hooks may
# not follow from static imports.  Model files live outside the package tree,
# but filter them anyway so a future layout cannot duplicate the weights.
PACKAGES = ("mlx", "magenta_rt", "sounddevice", "soundfile", "mido", "bleak")
datas: list[tuple[str, str]] = []
binaries: list[tuple[str, str]] = []
hiddenimports: list[str] = [
    "diastole_desktop.interface.cli",
    "diastole_desktop.ui",
]


def keep_model_free(item: tuple[str, str]) -> bool:
    source = str(item[0]).replace("\\", "/")
    return not any(
        marker in source for marker in (".mlxfn", ".safetensors", "/models/")
    )


for package in PACKAGES:
    package_datas, package_binaries, package_hidden = collect_all(package)
    datas.extend(item for item in package_datas if keep_model_free(item))
    binaries.extend(item for item in package_binaries if keep_model_free(item))
    hiddenimports.extend(package_hidden)

hiddenimports = sorted(set(hiddenimports))

a = Analysis(
    [str(ENTRYPOINT)],
    pathex=[str(ROOT / "server" / "src"), str(ROOT / "desktop" / "src")],
    binaries=binaries,
    datas=datas,
    hiddenimports=hiddenimports,
    hookspath=[],
    hooksconfig={},
    runtime_hooks=[],
    excludes=[
        "jax",
        "jaxlib",
        "magenta_rt.jax",
        "pytest",
        "pytest_cov",
        "pytest_timeout",
        "tensorflow",
        "torch",
    ],
    noarchive=False,
)
pyz = PYZ(a.pure)

exe = EXE(
    pyz,
    a.scripts,
    [],
    exclude_binaries=True,
    name="Diastole",
    debug=False,
    bootloader_ignore_signals=False,
    strip=False,
    upx=False,
    console=False,
)

coll = COLLECT(
    exe,
    a.binaries,
    a.datas,
    strip=False,
    upx=False,
    name="Diastole",
)

app = BUNDLE(
    coll,
    name="Diastole.app",
    icon=None,
    bundle_identifier="com.diastole.app",
    info_plist={
        "NSHighResolutionCapable": True,
    },
)
