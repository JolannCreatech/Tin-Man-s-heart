"""Minimal binary FBX reader for the bundled dance clips.

The supplied assets are binary Kaydara FBX files (version 7700).  Instead of adding
an FBX SDK, a converter or a second application, this module reads just enough
of that format to obtain:

* the skinned mesh vertices and polygon indices,
* the skin clusters (bone bind matrices and vertex weights),
* the model hierarchy and local transforms, and
* the animation curves of the dance take.

The original ``.fbx`` is read in place.  Nothing is converted, renamed or
copied, and no texture or material data is used.  The Tin Man character
(``3D_assets/tin_man/tin_man.fbx``) supplies the skinned surface used by the
HMI; the bundled dance files supply animation, which is retargeted onto the Tin
Man's rig.  A small QPainter renderer in :mod:`diastole_desktop.ui.dance` turns the
resulting vertices into a black silhouette.
"""

from __future__ import annotations

import bisect
import math
import struct
import zlib
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Any, Iterable, Sequence

import numpy as np

from diastole.config import RESOURCE_ROOT

# FBX animation time is stored in integer "ktimes", not frames.  FBX 7.x uses
# 46_186_158_000 ktimes per second; FBX 8.x switched to 141_120_000, with 7.7
# files opting in through ``TCDefinition``.  ``TimeMode`` in GlobalSettings
# records the authoring frame rate (this Mixamo asset uses 6 = 30 fps), which is
# why its 1_539_538_600-ktime key step is one 30 fps frame.  The old
# 153_953_860_000 constant was 100 frames' worth of ktimes and played the clip
# at 100 fps.
_FBX_KTIME_V7 = 46_186_158_000
_FBX_KTIME_V8 = 141_120_000
_FBX_FRAME_RATES = {
    1: 120.0,
    2: 100.0,
    3: 60.0,
    4: 50.0,
    5: 48.0,
    6: 30.0,
    7: 30.0,
    8: 30_000 / 1_001,
    9: 30_000 / 1_001,
    10: 25.0,
    11: 24.0,
    12: 1.0,
    13: 24_000 / 1_001,
    15: 96.0,
    16: 72.0,
    17: 60_000 / 1_001,
    18: 120_000 / 1_001,
}
_IDENTITY_BONE = "__diastole_identity__"
_ZERO3 = (0.0, 0.0, 0.0)
_ONE3 = (1.0, 1.0, 1.0)

# The directory name in the brief is ``3D_assests``; the supplied directory is
# ``3D_assets``.  Both are checked so the documented path and the real path work.
_ASSET_DIRNAMES = ("3D_assets", "3D_assests")

# The Tin Man is the HMI character.  It lives in its own folder so the dance
# clips can stay animation sources instead of being discovered as the donor.
_TIN_MAN_RELPATH = Path("tin_man") / "tin_man.fbx"

_Float3 = tuple[float, float, float]


# ---------------------------------------------------------------------------
# FBX node reader
# ---------------------------------------------------------------------------


class _Reader:
    """Cursor over the binary FBX byte buffer."""

    def __init__(self, data: bytes) -> None:
        self.data = data
        self.pos = 0
        version = struct.unpack_from("<I", data, 23)[0]
        self.long_headers = version >= 7500

    def take(self, count: int) -> bytes:
        chunk = self.data[self.pos : self.pos + count]
        self.pos += count
        return chunk

    def u8(self) -> int:
        return self.take(1)[0]

    def u16(self) -> int:
        return struct.unpack("<H", self.take(2))[0]

    def u32(self) -> int:
        return struct.unpack("<I", self.take(4))[0]

    def u64(self) -> int:
        return struct.unpack("<Q", self.take(8))[0]

    def i32(self) -> int:
        return struct.unpack("<i", self.take(4))[0]

    def i64(self) -> int:
        return struct.unpack("<q", self.take(8))[0]

    def f32(self) -> float:
        return struct.unpack("<f", self.take(4))[0]

    def f64(self) -> float:
        return struct.unpack("<d", self.take(8))[0]

    def string(self) -> str:
        return self.take(self.u32()).decode("utf-8", "replace")

    def array(self, subtype: str) -> list[float]:
        count = self.u32()
        encoding = self.u32()
        length = self.u32()
        blob = self.take(length)
        if encoding == 1:
            blob = zlib.decompress(blob)
        fmt = {"f": "f", "d": "d", "i": "i", "l": "q", "b": "B"}[subtype]
        width = struct.calcsize(fmt)
        return list(struct.unpack("<" + fmt * count, blob[: count * width]))

    def prop(self) -> Any:
        code = chr(self.u8())
        # Uppercase codes are scalars in the exporter used by this asset;
        # lowercase numeric codes introduce an array header.
        if code == "Y":
            return self.u16()
        if code == "I":
            return self.i32()
        if code == "F":
            return self.f32()
        if code == "D":
            return self.f64()
        if code == "L":
            return self.i64()
        if code in ("B", "C"):
            return self.u8() != 0
        if code == "S":
            return self.string()
        if code == "R":
            return self.take(self.u32())
        if code in "fdilb":
            return self.array(code)
        if code == "a":
            return self.array(chr(self.u8()))
        raise ValueError(f"unsupported FBX property code {code!r} at byte {self.pos}")

    def node(self) -> tuple[str, list[Any], list[Any]] | None:
        if self.long_headers:
            end = self.u64()
            prop_count = self.u64()
            prop_len = self.u64()
        else:
            end = self.u32()
            prop_count = self.u32()
            prop_len = self.u32()
        name_len = self.u8()
        if end == 0:
            return None
        name = self.take(name_len).decode("ascii", "replace")
        props = [self.prop() for _ in range(prop_count)]
        children: list[Any] = []
        while self.pos < end:
            child = self.node()
            if child is not None:
                children.append(child)
        return name, props, children


def _parse_nodes(path: Path) -> list[Any]:
    data = path.read_bytes()
    reader = _Reader(data)
    reader.pos = 27  # 23-byte magic + 4-byte version
    roots: list[Any] = []
    while reader.pos < len(data):
        node = reader.node()
        if node is None:
            break
        roots.append(node)
    return roots


def _find(nodes: Sequence[Any], name: str) -> list[Any]:
    return [node for node in nodes if node[0] == name]


def _child(node: Any, name: str) -> Any | None:
    for item in node[2]:
        if item[0] == name:
            return item
    return None


def _value(node: Any, name: str) -> Any | None:
    item = _child(node, name)
    return item[1][0] if item and item[1] else None


def _clean(name: str) -> str:
    return name.split("\x00")[0]


def _bone_short_name(name: str) -> str:
    """Drop the Mixamo namespace so ``mixamorig7:Hips`` matches ``mixamorig:Hips``."""

    return name.split(":", 1)[1] if ":" in name else name


# ---------------------------------------------------------------------------
# FBX time base
# ---------------------------------------------------------------------------


def _global_setting(roots: Sequence[Any], name: str) -> Any | None:
    """Read a named scalar from GlobalSettings/Properties70."""

    for settings in _find(roots, "GlobalSettings"):
        properties = _child(settings, "Properties70")
        if properties is None:
            continue
        for item in properties[2]:
            values = item[1]
            if values and values[0] == name:
                return values[-1]
    return None


def _header_setting(roots: Sequence[Any], name: str) -> Any | None:
    """Read a header scalar, including FBX 7.7 ``OtherFlags`` values."""

    for header in _find(roots, "FBXHeaderExtension"):
        value = _value(header, name)
        if value is not None:
            return value
        flags = _child(header, "OtherFlags")
        if flags is not None:
            nested = _value(flags, name)
            if nested is not None:
                return nested
    return None


def _time_mode_fps(roots: Sequence[Any]) -> float | None:
    """Return the authoring frame rate recorded in ``TimeMode``."""

    time_mode = _global_setting(roots, "TimeMode")
    if not isinstance(time_mode, (int, float)) or isinstance(time_mode, bool):
        return None
    mode = int(time_mode)
    if mode == 14:  # CustomFrameRate
        custom = _global_setting(roots, "CustomFrameRate")
        if (
            isinstance(custom, (int, float))
            and not isinstance(custom, bool)
            and custom > 0
        ):
            return float(custom)
        return None
    return _FBX_FRAME_RATES.get(mode)


def _key_step(curves: Iterable[_Curve]) -> float | None:
    """Median ktime spacing of the baked keys, used as a last-resort timebase."""

    steps = [
        float(curve.times[1]) - float(curve.times[0])
        for curve in curves
        if len(curve.times) > 1
    ]
    return float(np.median(steps)) if steps else None


def _ticks_per_second(roots: Sequence[Any], curves: Iterable[_Curve]) -> int:
    """Ktimes per second for this FBX, from its version/timecode definition."""

    version = _header_setting(roots, "FBXVersion")
    if isinstance(version, (int, float)) and not isinstance(version, bool):
        version = int(version)
        if version >= 8000:
            return _FBX_KTIME_V8
        if version >= 7700:
            timecode = _header_setting(roots, "TCDefinition")
            if isinstance(timecode, (int, float)) and not isinstance(timecode, bool):
                return _FBX_KTIME_V8 if int(timecode) == 0 else _FBX_KTIME_V7
            return _FBX_KTIME_V7
        return _FBX_KTIME_V7

    frame_rate = _time_mode_fps(roots)
    step = _key_step(curves)
    if frame_rate and step and step > 0:
        return int(round(step * frame_rate))
    raise ValueError("cannot determine the FBX animation time scale")


# ---------------------------------------------------------------------------
# Public data model
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class _Curve:
    times: np.ndarray
    values: np.ndarray

    def at(self, tick: float) -> float:
        times = self.times
        values = self.values
        index = bisect.bisect_right(times, tick) - 1
        if index < 0:
            return float(values[0])
        if index >= len(times) - 1:
            return float(values[-1])
        span = int(times[index + 1]) - int(times[index])
        if span <= 0:
            return float(values[index])
        alpha = (float(tick) - float(times[index])) / span
        return float(values[index] * (1.0 - alpha) + values[index + 1] * alpha)


@dataclass(frozen=True)
class _Model:
    name: str
    props: dict[str, _Float3]
    parent: str | None


@dataclass(frozen=True)
class _Mesh:
    vertices: np.ndarray
    polygons: tuple[tuple[int, ...], ...]
    bone_indices: np.ndarray
    weights: np.ndarray
    mesh_model: str


@dataclass(frozen=True)
class _SkinSlot:
    """Only the vertices that actually use one skinning slot."""

    rows: np.ndarray
    bones: np.ndarray
    weights: np.ndarray


@dataclass(frozen=True)
class _ModelStatic:
    """Per-model data that never changes during a clip."""

    pre: np.ndarray
    post_inverse: np.ndarray
    scale: np.ndarray
    right: np.ndarray
    animated_scale: bool


@dataclass(frozen=True)
class _ClipCache:
    """Precomputed, immutable skinning data for one clip."""

    model_order: tuple[str, ...]
    parents: tuple[int, ...]
    statics: tuple[_ModelStatic, ...]
    bone_rows: tuple[int, ...]
    inverse_bind: np.ndarray
    mesh_world_row: int
    homogeneous: np.ndarray
    slots: tuple[_SkinSlot, ...]


@dataclass(frozen=True)
class DanceClip:
    """One skinned mesh plus one looping animation, ready for QPainter."""

    name: str
    mesh: _Mesh
    models: dict[str, _Model]
    channels: dict[str, dict[str, dict[str, _Curve]]]
    bone_names: tuple[str, ...]
    inverse_bind: tuple[np.ndarray, ...]
    start_tick: int
    end_tick: int
    ticks_per_second: int
    bounds: tuple[float, float, float, float]
    beats_per_loop: float = 4.0
    _cache: _ClipCache | None = None

    @property
    def duration_ticks(self) -> int:
        return self.end_tick - self.start_tick

    @property
    def duration_seconds(self) -> float:
        return self.duration_ticks / self.ticks_per_second

    @property
    def animation_names(self) -> tuple[str, ...]:
        return (self.name,)

    def loop_tick(self, tick: float) -> float:
        """Wrap an absolute tick into this clip's clean loop."""

        span = self.duration_ticks
        if span <= 0:
            return float(self.start_tick)
        return self.start_tick + (float(tick) - self.start_tick) % span

    def pose(self, tick: float) -> np.ndarray:
        """Return world-space vertices for ``tick`` as an ``(N, 3)`` array."""

        tick = self.loop_tick(tick)
        cache = self._cache
        if cache is None:
            cache = _build_clip_cache(self)
            object.__setattr__(self, "_cache", cache)

        worlds = _world_matrices(self, tick, cache)
        bone_worlds = np.stack([worlds[row] for row in cache.bone_rows])
        deltas = np.matmul(bone_worlds, cache.inverse_bind).astype(np.float32, copy=False)

        total = np.zeros_like(cache.homogeneous, dtype=np.float32)
        for slot in cache.slots:
            if slot.rows.size == 0:
                continue
            transform = deltas[slot.bones]
            source = cache.homogeneous[slot.rows]
            transformed = np.matmul(transform, source[:, :, None])[..., 0]
            total[slot.rows] += transformed * slot.weights[:, None]

        if cache.mesh_world_row >= 0:
            mesh_world = worlds[cache.mesh_world_row].astype(np.float32, copy=False)
        else:
            mesh_world = np.eye(4, dtype=np.float32)
        final = total @ mesh_world.T
        return np.ascontiguousarray(final[:, :3], dtype=np.float32)


# ---------------------------------------------------------------------------
# Matrix helpers
# ---------------------------------------------------------------------------


def _euler_into(values: Sequence[float], matrix: np.ndarray) -> np.ndarray:
    """Write FBX order-0 Euler (``Rz @ Ry @ Rx``) into ``matrix`` in place."""

    x, y, z = (math.radians(float(value)) for value in values[:3])
    cx, sx = math.cos(x), math.sin(x)
    cy, sy = math.cos(y), math.sin(y)
    cz, sz = math.cos(z), math.sin(z)
    matrix.fill(0.0)
    matrix[3, 3] = 1.0
    matrix[0, 0] = cz * cy
    matrix[0, 1] = cz * sy * sx - sz * cx
    matrix[0, 2] = cz * sy * cx + sz * sx
    matrix[1, 0] = sz * cy
    matrix[1, 1] = sz * sy * sx + cz * cx
    matrix[1, 2] = sz * sy * cx - cz * sx
    matrix[2, 0] = -sy
    matrix[2, 1] = cy * sx
    matrix[2, 2] = cy * cx
    return matrix


def _euler(values: Sequence[float]) -> np.ndarray:
    """FBX order-0 Euler rotation: extrinsic XYZ, i.e. ``Rz @ Ry @ Rx``."""

    return _euler_into(values, np.empty((4, 4), dtype=np.float64))


def _euler_from_matrix(matrix: np.ndarray) -> _Float3:
    """Inverse of :func:`_euler` for FBX order-0 XYZ Euler angles."""

    rotation = np.asarray(matrix, dtype=np.float64)[:3, :3]
    sin_y = float(np.clip(-rotation[2, 0], -1.0, 1.0))
    y = math.asin(sin_y)
    cosine = math.cos(y)
    if abs(cosine) > 1e-6:
        x = math.atan2(rotation[2, 1], rotation[2, 2])
        z = math.atan2(rotation[1, 0], rotation[0, 0])
    else:  # Gimbal lock: keep z at zero and fold the twist into x.
        x = math.atan2(-rotation[1, 2], rotation[1, 1])
        z = 0.0
    return (math.degrees(x), math.degrees(y), math.degrees(z))


def _matrix_from_fbx(values: Sequence[float]) -> np.ndarray:
    """FBX stores 4x4 matrices row-major with translation in the last row."""

    return np.asarray(values, dtype=np.float64).reshape(4, 4).T


def _channel_value(
    model: _Model,
    channels: dict[str, dict[str, dict[str, _Curve]]],
    prop: str,
    default: _Float3,
    tick: float,
) -> _Float3:
    axes = channels.get(model.name, {}).get(prop)
    if not axes:
        return default
    return (
        axes["X"].at(tick) if "X" in axes else default[0],
        axes["Y"].at(tick) if "Y" in axes else default[1],
        axes["Z"].at(tick) if "Z" in axes else default[2],
    )


def _local_matrix(model: _Model, channels: dict[str, dict[str, dict[str, _Curve]]], tick: float) -> np.ndarray:
    translation = _channel_value(model, channels, "Lcl Translation", model.props.get("Lcl Translation", _ZERO3), tick)
    rotation = _channel_value(model, channels, "Lcl Rotation", model.props.get("Lcl Rotation", _ZERO3), tick)
    scale = _channel_value(model, channels, "Lcl Scaling", model.props.get("Lcl Scaling", _ONE3), tick)

    transform = np.eye(4, dtype=np.float64)
    transform[:3, 3] = translation
    pre = _euler(model.props.get("PreRotation", _ZERO3))
    spin = _euler(rotation)
    # FBX applies PostRotation inverted (the 2011 docs omit that inversion).
    post = np.linalg.inv(_euler(model.props.get("PostRotation", _ZERO3)))
    scaling = np.diag([scale[0], scale[1], scale[2], 1.0])
    return transform @ pre @ spin @ post @ scaling


def _global_matrices(clip: DanceClip, tick: float) -> dict[str, np.ndarray]:
    result: dict[str, np.ndarray] = {}

    def walk(name: str) -> np.ndarray:
        if name in result:
            return result[name]
        model = clip.models[name]
        local = _local_matrix(model, clip.channels, tick)
        parent = model.parent
        world = local if parent is None or parent not in clip.models else walk(parent) @ local
        result[name] = world
        return world

    for name in clip.models:
        walk(name)
    return result


def _build_clip_cache(clip: DanceClip) -> _ClipCache:
    """Precompute everything in a clip that does not depend on the animation."""

    model_order = tuple(clip.models)
    index = {name: row for row, name in enumerate(model_order)}
    parents = tuple(
        index[model.parent] if model.parent in index else -1
        for model in (clip.models[name] for name in model_order)
    )

    statics: list[_ModelStatic] = []
    for name in model_order:
        model = clip.models[name]
        pre = _euler(model.props.get("PreRotation", _ZERO3))
        post_inverse = np.linalg.inv(_euler(model.props.get("PostRotation", _ZERO3)))
        scale_values = model.props.get("Lcl Scaling", _ONE3)
        scale = np.diag([scale_values[0], scale_values[1], scale_values[2], 1.0])
        statics.append(
            _ModelStatic(
                pre=pre,
                post_inverse=post_inverse,
                scale=scale,
                right=post_inverse @ scale,
                animated_scale=bool(clip.channels.get(name, {}).get("Lcl Scaling")),
            )
        )

    mesh = clip.mesh
    homogeneous = np.concatenate(
        [mesh.vertices, np.ones((len(mesh.vertices), 1), dtype=np.float32)], axis=1
    ).astype(np.float32, copy=False)
    slots: list[_SkinSlot] = []
    for slot in range(mesh.bone_indices.shape[1]):
        rows = np.flatnonzero(mesh.weights[:, slot] > 0)
        slots.append(
            _SkinSlot(
                rows=rows,
                bones=mesh.bone_indices[rows, slot].astype(np.int32, copy=False),
                weights=mesh.weights[rows, slot].astype(np.float32, copy=False),
            )
        )

    return _ClipCache(
        model_order=model_order,
        parents=parents,
        statics=tuple(statics),
        bone_rows=tuple(index[name] for name in clip.bone_names),
        inverse_bind=np.stack(clip.inverse_bind).astype(np.float32, copy=False),
        mesh_world_row=index.get(mesh.mesh_model, -1),
        homogeneous=homogeneous,
        slots=tuple(slots),
    )


def _world_matrices(
    clip: DanceClip, tick: float, cache: _ClipCache
) -> list[np.ndarray]:
    """World matrices using cached static transforms and direct Euler math."""

    worlds: list[np.ndarray | None] = [None] * len(cache.model_order)
    spin = np.empty((4, 4), dtype=np.float64)

    def ensure(row: int) -> np.ndarray:
        world = worlds[row]
        if world is not None:
            return world
        name = cache.model_order[row]
        model = clip.models[name]
        static = cache.statics[row]
        channels = clip.channels

        translation = _channel_value(
            model, channels, "Lcl Translation", model.props.get("Lcl Translation", _ZERO3), tick
        )
        rotation = _channel_value(
            model, channels, "Lcl Rotation", model.props.get("Lcl Rotation", _ZERO3), tick
        )
        _euler_into(rotation, spin)

        # translate @ pre is just pre with the translation added to its last
        # column, which avoids building and multiplying another 4x4 matrix.
        left = static.pre.copy()
        left[:3, 3] += translation
        if static.animated_scale:
            scale = _channel_value(
                model, channels, "Lcl Scaling", model.props.get("Lcl Scaling", _ONE3), tick
            )
            right = static.post_inverse @ np.diag([scale[0], scale[1], scale[2], 1.0])
        else:
            right = static.right

        local = left @ spin @ right
        parent = cache.parents[row]
        world = ensure(parent) @ local if parent >= 0 else local
        worlds[row] = world
        return world

    for row in range(len(cache.model_order)):
        ensure(row)
    return [matrix for matrix in worlds if matrix is not None]


# ---------------------------------------------------------------------------
# Animation retargeting
# ---------------------------------------------------------------------------


def _donor_bone_name(
    name: str, donor_names: set[str] | frozenset[str]
) -> str | None:
    """Resolve an animation-only bone name against the skinned donor rig."""

    if name in donor_names:
        return name
    matches = [
        candidate
        for candidate in donor_names
        if _bone_short_name(candidate) == _bone_short_name(name)
    ]
    return matches[0] if len(matches) == 1 else None


def _unwrap_euler(values: np.ndarray) -> np.ndarray:
    """Unwrap Euler keys so linear interpolation takes the short path."""

    if len(values) < 2:
        return values
    steps = np.diff(values, axis=0)
    steps = (steps + 180.0) % 360.0 - 180.0
    unwrapped = np.empty_like(values)
    unwrapped[0] = values[0]
    unwrapped[1:] = values[0] + np.cumsum(steps, axis=0)
    return unwrapped


# ---------------------------------------------------------------------------
# Skeleton-aware retargeting helpers
# ---------------------------------------------------------------------------

_LEG_SIDES = ("Left", "Right")
_LEG_CHAIN = ("UpLeg", "Leg", "Foot")


def _bone_world_matrix(
    models: dict[str, _Model],
    channels: dict[str, dict[str, dict[str, _Curve]]],
    name: str,
    tick: float,
) -> np.ndarray:
    """World matrix of one model, walking up its parent chain."""

    model = models[name]
    local = _local_matrix(model, channels, tick)
    parent = model.parent
    if parent is None or parent not in models:
        return local
    return _bone_world_matrix(models, channels, parent, tick) @ local


def _rotation_only(matrix: np.ndarray) -> np.ndarray:
    """Orthonormal 3x3 rotation part of a world matrix."""

    rotation = np.asarray(matrix, dtype=np.float64)[:3, :3]
    left, _, right = np.linalg.svd(rotation)
    return left @ right


def _rest_bone_position(models: dict[str, _Model], name: str) -> np.ndarray:
    return _bone_world_matrix(models, {}, name, 0.0)[:3, 3]


def _leg_length(models: dict[str, _Model], side: str) -> float:
    """Rest length of one thigh-plus-shin chain, in world units."""

    names = []
    for short in _LEG_CHAIN:
        resolved = _donor_bone_name(f"mixamorig:{side}{short}", set(models))
        if resolved is None:
            return 0.0
        names.append(resolved)
    up, leg, foot = (_rest_bone_position(models, name) for name in names)
    return float(np.linalg.norm(leg - up) + np.linalg.norm(foot - leg))


def _leg_length_ratio(
    source_models: dict[str, _Model], donor_models: dict[str, _Model]
) -> float:
    """How much shorter the donor's legs are than the source's."""

    ratios = []
    for side in _LEG_SIDES:
        source = _leg_length(source_models, side)
        donor = _leg_length(donor_models, side)
        if source > 1e-6 and donor > 1e-6:
            ratios.append(donor / source)
    return float(np.mean(ratios)) if ratios else 1.0


def _hip_offset_residual(
    source_models: dict[str, _Model],
    donor_models: dict[str, _Model],
    ratio: float,
) -> np.ndarray:
    """Hip-joint offsets that do not scale with the legs.

    The donor's pelvis is a different width, so its hip joints are not an exact
    scaled copy of the source's.  The Hips rotation swings that mismatch around;
    the root translation compensates for it so the feet do not drift with every
    hip turn.
    """

    residuals = []
    for side in _LEG_SIDES:
        source_name = _donor_bone_name(f"mixamorig:{side}UpLeg", set(source_models))
        donor_name = _donor_bone_name(f"mixamorig:{side}UpLeg", set(donor_models))
        if source_name is None or donor_name is None:
            continue
        source_offset = np.asarray(
            source_models[source_name].props.get("Lcl Translation", _ZERO3),
            dtype=np.float64,
        )
        donor_offset = np.asarray(
            donor_models[donor_name].props.get("Lcl Translation", _ZERO3),
            dtype=np.float64,
        )
        residuals.append(ratio * source_offset - donor_offset)
    return np.mean(residuals, axis=0) if residuals else np.zeros(3, dtype=np.float64)


def _shortest_arc(source: np.ndarray, target: np.ndarray) -> np.ndarray:
    """Rotation matrix taking unit vector ``source`` onto ``target``."""

    source = source / np.linalg.norm(source)
    target = target / np.linalg.norm(target)
    cross = np.cross(source, target)
    dot = float(np.clip(np.dot(source, target), -1.0, 1.0))
    length = float(np.linalg.norm(cross))
    if length < 1e-9:
        if dot > 0.0:
            return np.eye(3, dtype=np.float64)
        axis = np.cross(source, (1.0, 0.0, 0.0))
        if np.linalg.norm(axis) < 1e-6:
            axis = np.cross(source, (0.0, 0.0, 1.0))
        axis /= np.linalg.norm(axis)
        angle = math.pi
    else:
        axis = cross / length
        angle = math.acos(dot)
    skew = np.array(
        [
            [0.0, -axis[2], axis[1]],
            [axis[2], 0.0, -axis[0]],
            [-axis[1], axis[0], 0.0],
        ]
    )
    return np.eye(3) + math.sin(angle) * skew + (1.0 - math.cos(angle)) * (skew @ skew)


def _spin_from_world(
    model: _Model, parent_rotation: np.ndarray, world_rotation: np.ndarray
) -> _Float3:
    """Euler spin that gives ``world_rotation`` under ``parent_rotation``."""

    pre = _euler(model.props.get("PreRotation", _ZERO3))[:3, :3]
    post = _euler(model.props.get("PostRotation", _ZERO3))[:3, :3]
    local = parent_rotation.T @ world_rotation
    return _euler_from_matrix(pre.T @ local @ post)


def _foot_local_vertices(
    mesh: _Mesh,
    bone_names: tuple[str, ...],
    inverse_bind: tuple[np.ndarray, ...],
    bone_name: str,
) -> np.ndarray | None:
    """Vertices skinned to one foot, expressed in that bone's local frame."""

    try:
        slot = bone_names.index(bone_name)
    except ValueError:
        return None
    rows = np.flatnonzero(
        (mesh.bone_indices == slot).any(axis=1) & (mesh.weights > 0.5).any(axis=1)
    )
    if rows.size == 0:
        return None
    vertices = mesh.vertices[rows]
    homogeneous = np.concatenate(
        [vertices, np.ones((rows.size, 1), dtype=np.float64)], axis=1
    )
    return (inverse_bind[slot] @ homogeneous.T).T[:, :3]


def _smooth_floor(values: np.ndarray, window: int = 15) -> np.ndarray:
    """Median-filter a looping floor curve to remove single-foot spikes.

    A swinging boot corner can dip below the planted foot for a few keys.
    Grounding on that corner would jerk the whole character upwards, so the
    target floor is the local median instead.
    """

    if window <= 1 or len(values) < window:
        return values.copy()
    pad = window // 2
    padded = np.concatenate([values[-pad:], values, values[:pad]])
    return np.array(
        [np.median(padded[index : index + window]) for index in range(len(values))]
    )


def _lock_feet(
    source_models: dict[str, _Model],
    source_channels: dict[str, dict[str, dict[str, _Curve]]],
    donor: DanceClip,
    donor_channels: dict[str, dict[str, dict[str, _Curve]]],
    reference_tick: float,
    ratio: float,
) -> None:
    """Plant the donor's feet on a scaled copy of the source's foot motion.

    Copying world orientations alone makes the feet follow the source's angles,
    not its positions: the Tin Man's shorter legs then skate across the floor.
    Each ankle is therefore driven to the source ankle's world position scaled
    by ``ratio`` (with a constant offset that preserves the first pose), and a
    two-bone IK solve writes the thigh, shin and foot rotations that reach it.
    The foot keeps its source world orientation so the sole stays flat.

    The Tin Man's boots are much deeper than the source's feet, so a swinging
    boot corner would otherwise dip below the planted sole and make the whole
    character bob when the panel grounds each frame.  The foot targets are
    therefore raised whenever a boot would fall below a median-filtered floor.
    """

    donor_models = donor.models
    chains: dict[str, dict[str, tuple[str, str]]] = {}
    for side in _LEG_SIDES:
        names: dict[str, tuple[str, str]] = {}
        for short in _LEG_CHAIN:
            source_name = _donor_bone_name(f"mixamorig:{side}{short}", set(source_models))
            donor_name = _donor_bone_name(f"mixamorig:{side}{short}", set(donor_models))
            if source_name is None or donor_name is None:
                names = {}
                break
            names[short] = (source_name, donor_name)
        if names:
            chains[side] = names
    if not chains:
        return

    ticks = sorted(
        {
            int(tick)
            for names in chains.values()
            for short in _LEG_CHAIN
            for curve in donor_channels.get(names[short][1], {})
            .get("Lcl Rotation", {})
            .values()
            for tick in curve.times
        }
    )
    if not ticks:
        return

    # Anchor each foot so the reference pose is unchanged and every later
    # ankle position is a scaled copy of the source's.
    anchors: dict[str, np.ndarray] = {}
    for side, names in chains.items():
        source_hip = _bone_world_matrix(
            source_models, source_channels, names["UpLeg"][0], reference_tick
        )[:3, 3]
        donor_hip = _bone_world_matrix(
            donor_models, donor_channels, names["UpLeg"][1], reference_tick
        )[:3, 3]
        anchors[side] = donor_hip - ratio * source_hip

    # Target ankle positions, before the reach clamp, for every key.
    targets: dict[str, np.ndarray] = {}
    for side, names in chains.items():
        source_foot = names["Foot"][0]
        targets[side] = np.array(
            [
                anchors[side]
                + ratio
                * _bone_world_matrix(
                    source_models, source_channels, source_foot, tick
                )[:3, 3]
                for tick in ticks
            ],
            dtype=np.float64,
        )

    # The lowest boot point follows the ankle translation, so it can be
    # predicted from the preserved foot rotation without skinning the mesh.
    foot_vertices = {
        side: _foot_local_vertices(
            donor.mesh, donor.bone_names, donor.inverse_bind, names["Foot"][1]
        )
        for side, names in chains.items()
    }
    floor = np.empty(len(ticks), dtype=np.float64)
    for row, tick in enumerate(ticks):
        low = float("inf")
        for side, names in chains.items():
            local = foot_vertices.get(side)
            if local is None:
                continue
            rotation = _rotation_only(
                _bone_world_matrix(
                    donor_models, donor_channels, names["Foot"][1], tick
                )
            )
            low = min(
                low,
                float(
                    targets[side][row, 1]
                    + (local @ rotation[1, :]).min()
                ),
            )
        floor[row] = low if math.isfinite(low) else 0.0
    floor = _smooth_floor(floor)

    spins: dict[str, np.ndarray] = {
        names[short][1]: np.empty((len(ticks), 3), dtype=np.float64)
        for names in chains.values()
        for short in _LEG_CHAIN
    }

    for row, tick in enumerate(ticks):
        for side, names in chains.items():
            source_up, donor_up = names["UpLeg"]
            source_leg, donor_leg = names["Leg"]
            source_foot, donor_foot = names["Foot"]

            source_ankle = _bone_world_matrix(
                source_models, source_channels, source_foot, tick
            )[:3, 3]
            donor_hip = _bone_world_matrix(
                donor_models, donor_channels, donor_up, tick
            )[:3, 3]
            donor_knee = _bone_world_matrix(
                donor_models, donor_channels, donor_leg, tick
            )[:3, 3]
            donor_ankle = _bone_world_matrix(
                donor_models, donor_channels, donor_foot, tick
            )[:3, 3]

            thigh = float(np.linalg.norm(donor_knee - donor_hip))
            shin = float(np.linalg.norm(donor_ankle - donor_knee))
            if thigh < 1e-6 or shin < 1e-6:
                continue

            target = targets[side][row].copy()
            local = foot_vertices.get(side)
            if local is not None:
                foot_rotation = _rotation_only(
                    _bone_world_matrix(
                        donor_models, donor_channels, donor_foot, tick
                    )
                )
                lowest = float(target[1] + (local @ foot_rotation[1, :]).min())
                if lowest < floor[row]:
                    target[1] += floor[row] - lowest
            direction = target - donor_hip
            distance = float(np.linalg.norm(direction))
            if distance < 1e-9:
                direction = donor_knee - donor_hip
                distance = float(np.linalg.norm(direction))
            if distance < 1e-9:
                continue
            unit = direction / distance
            distance = float(
                np.clip(distance, abs(thigh - shin) + 1e-6, (thigh + shin) * 0.999)
            )
            target = donor_hip + unit * distance

            knee_offset = donor_knee - donor_hip
            pole = knee_offset - np.dot(knee_offset, unit) * unit
            if np.linalg.norm(pole) < 1e-6:
                source_knee = _bone_world_matrix(
                    source_models, source_channels, source_leg, tick
                )[:3, 3]
                source_hip = _bone_world_matrix(
                    source_models, source_channels, source_up, tick
                )[:3, 3]
                source_direction = source_ankle - source_hip
                source_direction /= np.linalg.norm(source_direction)
                knee_offset = source_knee - source_hip
                pole = knee_offset - np.dot(knee_offset, source_direction) * source_direction
            pole /= np.linalg.norm(pole)

            along = (thigh * thigh - shin * shin + distance * distance) / (
                2.0 * distance
            )
            across = math.sqrt(max(thigh * thigh - along * along, 0.0))
            new_knee = donor_hip + unit * along + pole * across

            thigh_rotation = _rotation_only(
                _bone_world_matrix(donor_models, donor_channels, donor_up, tick)
            )
            thigh_axis = thigh_rotation.T @ (
                (donor_knee - donor_hip) / np.linalg.norm(donor_knee - donor_hip)
            )
            thigh_direction = (new_knee - donor_hip) / np.linalg.norm(new_knee - donor_hip)
            new_thigh_rotation = (
                _shortest_arc(thigh_rotation @ thigh_axis, thigh_direction)
                @ thigh_rotation
            )
            parent = donor_models[donor_up].parent
            parent_rotation = (
                _rotation_only(
                    _bone_world_matrix(donor_models, donor_channels, parent, tick)
                )
                if parent is not None and parent in donor_models
                else np.eye(3, dtype=np.float64)
            )
            spins[donor_up][row] = _spin_from_world(
                donor_models[donor_up], parent_rotation, new_thigh_rotation
            )

            shin_rotation = _rotation_only(
                _bone_world_matrix(donor_models, donor_channels, donor_leg, tick)
            )
            shin_axis = shin_rotation.T @ (
                (donor_ankle - donor_knee) / np.linalg.norm(donor_ankle - donor_knee)
            )
            shin_direction = (target - new_knee) / np.linalg.norm(target - new_knee)
            new_shin_rotation = (
                _shortest_arc(shin_rotation @ shin_axis, shin_direction) @ shin_rotation
            )
            spins[donor_leg][row] = _spin_from_world(
                donor_models[donor_leg], new_thigh_rotation, new_shin_rotation
            )

            foot_rotation = _rotation_only(
                _bone_world_matrix(donor_models, donor_channels, donor_foot, tick)
            )
            spins[donor_foot][row] = _spin_from_world(
                donor_models[donor_foot], new_shin_rotation, foot_rotation
            )

    for donor_name, values in spins.items():
        values = _unwrap_euler(values)
        axes = donor_channels.setdefault(donor_name, {}).setdefault("Lcl Rotation", {})
        for index, axis in enumerate("XYZ"):
            axes[axis] = _Curve(
                times=np.asarray(ticks, dtype=np.int64),
                values=values[:, index].copy(),
            )


def _retarget_channels(
    source_models: dict[str, _Model],
    source_channels: dict[str, dict[str, dict[str, _Curve]]],
    donor_models: dict[str, _Model],
    reference_tick: float,
) -> dict[str, dict[str, dict[str, _Curve]]]:
    """Re-express source animation on the donor rig.

    Source and donor bone local axes differ: the Mixamo files carry most of
    their rest orientation in ``PreRotation``, while the Tin Man uses plain
    Euler rotations.  Copying Euler values directly would twist the mesh, so
    each source local rotation is treated as a rotation in the parent's frame
    and written into the donor's Euler channels.  Because every bone is
    retargeted this way, the donor's world-space bone orientations match the
    source's and the limbs follow the dance regardless of the two rigs' bind
    poses.

    Root translation is scaled by the leg-length ratio so the Tin Man takes
    steps that match its own size, and a small rotating correction cancels the
    pelvis-width mismatch.  Child bones keep the donor's own bone lengths;
    :func:`_lock_feet` then solves the legs so the feet land on the scaled
    source foot positions.
    """

    result: dict[str, dict[str, dict[str, _Curve]]] = {}
    donor_names = set(donor_models)
    ratio = _leg_length_ratio(source_models, donor_models)
    hip_residual = _hip_offset_residual(source_models, donor_models, ratio)
    for source_name, properties in source_channels.items():
        donor_name = _donor_bone_name(source_name, donor_names)
        if donor_name is None:
            continue
        source_model = source_models[source_name]
        donor_model = donor_models[donor_name]
        source_pre = _euler(source_model.props.get("PreRotation", _ZERO3))[:3, :3]
        source_post = _euler(source_model.props.get("PostRotation", _ZERO3))[:3, :3]
        donor_pre = _euler(donor_model.props.get("PreRotation", _ZERO3))[:3, :3]
        donor_post = _euler(donor_model.props.get("PostRotation", _ZERO3))[:3, :3]

        for prop, axes in properties.items():
            ticks = sorted(
                {int(tick) for curve in axes.values() for tick in curve.times}
            )
            retargeted: dict[str, _Curve] = {}
            if prop == "Lcl Rotation":
                values = np.empty((len(ticks), 3), dtype=np.float64)
                for row, tick in enumerate(ticks):
                    spin = _euler(
                        _channel_value(
                            source_model,
                            source_channels,
                            prop,
                            source_model.props.get(prop, _ZERO3),
                            tick,
                        )
                    )[:3, :3]
                    source_local = source_pre @ spin @ source_post.T
                    donor_local = donor_pre.T @ source_local @ donor_post
                    values[row] = _euler_from_matrix(donor_local)
                values = _unwrap_euler(values)
                for index, axis in enumerate("XYZ"):
                    retargeted[axis] = _Curve(
                        times=np.asarray(ticks, dtype=np.int64),
                        values=values[:, index].copy(),
                    )
            elif prop == "Lcl Translation":
                reference_translation = np.asarray(
                    _channel_value(
                        source_model,
                        source_channels,
                        prop,
                        source_model.props.get(prop, _ZERO3),
                        reference_tick,
                    ),
                    dtype=np.float64,
                )
                if _bone_short_name(donor_name) == "Hips":
                    # Scale the root's travel to the donor's leg length and
                    # cancel the rotating hip-width mismatch.  This keeps the
                    # pelvis and the feet moving as one scaled copy of the
                    # source instead of letting the short legs skate.
                    donor_rest = np.asarray(
                        donor_model.props.get(prop, _ZERO3), dtype=np.float64
                    )
                    reference_rotation = _rotation_only(
                        _bone_world_matrix(
                            source_models, source_channels, source_name, reference_tick
                        )
                    )
                    values = np.empty((len(ticks), 3), dtype=np.float64)
                    for row, tick in enumerate(ticks):
                        source_translation = np.asarray(
                            _channel_value(
                                source_model,
                                source_channels,
                                prop,
                                source_model.props.get(prop, _ZERO3),
                                tick,
                            ),
                            dtype=np.float64,
                        )
                        rotation = _rotation_only(
                            _bone_world_matrix(
                                source_models, source_channels, source_name, tick
                            )
                        )
                        values[row] = (
                            donor_rest
                            + ratio * (source_translation - reference_translation)
                            + (rotation - reference_rotation) @ hip_residual
                        )
                    for index, axis in enumerate("XYZ"):
                        retargeted[axis] = _Curve(
                            times=np.asarray(ticks, dtype=np.int64),
                            values=values[:, index].copy(),
                        )
                else:
                    offset = (
                        np.asarray(
                            donor_model.props.get(prop, _ZERO3), dtype=np.float64
                        )
                        - reference_translation
                    )
                    for index, (axis, curve) in enumerate(axes.items()):
                        retargeted[axis] = _Curve(
                            times=curve.times.copy(), values=curve.values + offset[index]
                        )
            else:
                for axis, curve in axes.items():
                    retargeted[axis] = _Curve(
                        times=curve.times.copy(), values=curve.values.copy()
                    )
            result.setdefault(donor_name, {})[prop] = retargeted
    return result


# ---------------------------------------------------------------------------
# Asset discovery and loading
# ---------------------------------------------------------------------------


@lru_cache(maxsize=8)
def _has_mesh(path: Path) -> bool:
    """Whether an FBX object table contains a skinned geometry."""

    objects = _find(_parse_nodes(path), "Objects")
    return bool(
        objects
        and any(
            obj[0] == "Geometry" and _value(obj, "Vertices")
            for obj in objects[0][2]
        )
    )


def find_clip_paths() -> tuple[Path, ...]:
    """Find every bundled dance FBX, with mesh-bearing files first.

    The Tin Man lives in a subfolder and is deliberately not listed here; it is
    resolved by :func:`find_mesh_donor_path` and used as the shared skin.
    """

    for dirname in _ASSET_DIRNAMES:
        directory = RESOURCE_ROOT / dirname
        if not directory.is_dir():
            continue
        candidates = sorted(
            (
                path
                for path in directory.iterdir()
                if path.suffix.lower() == ".fbx"
            ),
            key=lambda path: path.name.lower(),
        )
        if not candidates:
            continue
        return tuple(
            sorted(
                candidates,
                key=lambda path: (not _has_mesh(path), path.name.lower()),
            )
        )
    return ()


def find_mesh_donor_path() -> Path | None:
    """Find the FBX whose skin drives the dance panel.

    The Tin Man is the intended HMI character.  If its asset is unavailable,
    fall back to the first mesh-bearing dance so the panel still has a
    character instead of failing outright.
    """

    for dirname in _ASSET_DIRNAMES:
        candidate = RESOURCE_ROOT / dirname / _TIN_MAN_RELPATH
        if candidate.is_file() and _has_mesh(candidate):
            return candidate
    for path in find_clip_paths():
        if _has_mesh(path):
            return path
    return None


def find_clip_path() -> Path | None:
    """Find the FBX whose skin drives the panel, without modifying it."""

    donor = find_mesh_donor_path()
    if donor is not None:
        return donor
    paths = find_clip_paths()
    return paths[0] if paths else None


_CLIP_CACHE: dict[tuple[Path, str | None, float | None], DanceClip] = {}

# A loop's musical length is per-animation metadata, not a global assumption.
# These values keep both bundled dances at a comparable speed across the
# engine's 50..180 BPM range (~0.53x at 50 BPM, ~1.9x at 180 BPM).
_BUNDLED_BEATS_PER_LOOP = {
    "Snake Hip Hop Dance": 24.0,
    "Samba Dancing": 31.0,
}
_DEFAULT_SYNC_TEMPO_BPM = 75.0


def load_clip(
    path: Path,
    mesh_donor: DanceClip | None = None,
    *,
    beats_per_loop: float | None = None,
) -> DanceClip:
    """Load one FBX, optionally borrowing the skin from another clip.

    ``beats_per_loop`` declares the musical length of one animation cycle.  When
    omitted, it is estimated from the clip duration at a reference tempo so a
    newly bundled animation still gets a sane starting relationship.
    """

    key = (Path(path), mesh_donor.name if mesh_donor else None, beats_per_loop)
    clip = _CLIP_CACHE.get(key)
    if clip is None:
        clip = _load_clip(path, mesh_donor, beats_per_loop=beats_per_loop)
        _CLIP_CACHE[key] = clip
    return clip


def _load_clip(
    path: Path,
    mesh_donor: DanceClip | None = None,
    *,
    beats_per_loop: float | None = None,
) -> DanceClip:
    """Parse one FBX into an immutable, reusable dance clip."""

    path = Path(path)
    roots = _parse_nodes(path)
    objects = _find(roots, "Objects")[0][2]
    connections = _find(roots, "Connections")[0][2]
    by_id = {obj[1][0]: obj for obj in objects if obj[1]}

    outgoing: dict[int, list[tuple[str, int, list[Any]]]] = {}
    incoming: dict[int, list[tuple[str, int, list[Any]]]] = {}
    for conn in connections:
        kind, source, destination, *extra = conn[1]
        outgoing.setdefault(source, []).append((kind, destination, extra))
        incoming.setdefault(destination, []).append((kind, source, extra))

    # -- models ------------------------------------------------------------
    model_names = {obj[1][0]: _clean(obj[1][1]) for obj in objects if obj[0] == "Model"}
    models: dict[str, _Model] = {}
    for obj in objects:
        if obj[0] != "Model":
            continue
        name = model_names[obj[1][0]]
        props: dict[str, _Float3] = {}
        properties = _child(obj, "Properties70")
        if properties:
            for item in properties[2]:
                values = item[1]
                numbers = [
                    float(number)
                    for number in values[4:]
                    if isinstance(number, (int, float)) and not isinstance(number, bool)
                ]
                if len(numbers) >= 3:
                    props[str(values[0])] = (numbers[0], numbers[1], numbers[2])
        parent = None
        for connection in connections:
            kind, source, destination, *_ = connection[1]
            if kind == "OO" and source == obj[1][0] and destination in model_names:
                parent = model_names[destination]
                break
        models[name] = _Model(name=name, props=props, parent=parent)
    models[_IDENTITY_BONE] = _Model(_IDENTITY_BONE, {}, None)

    # -- animation ---------------------------------------------------------
    curves: dict[int, _Curve] = {}
    for obj in objects:
        if obj[0] != "AnimationCurve":
            continue
        times = _value(obj, "KeyTime")
        values = _value(obj, "KeyValueFloat")
        if times and values:
            curves[obj[1][0]] = _Curve(
                times=np.asarray(times, dtype=np.int64),
                values=np.asarray(values, dtype=np.float64),
            )

    layer_id = None
    for obj in objects:
        if obj[0] == "AnimationStack" and "mixamo" in _clean(obj[1][1]).lower():
            for connection in connections:
                kind, source, destination, *_ = connection[1]
                if kind == "OO" and source != obj[1][0] and destination == obj[1][0]:
                    if by_id.get(source, (None,))[0] == "AnimationLayer":
                        layer_id = source
                        break
            break
    if layer_id is None:
        for obj in objects:
            if obj[0] != "AnimationLayer":
                continue
            if any(
                kind == "OO" and by_id.get(source, (None,))[0] == "AnimationCurveNode"
                for kind, source, _, *_ in incoming.get(obj[1][0], [])
            ):
                layer_id = obj[1][0]
                break
    if layer_id is None or not curves:
        raise ValueError(f"{path.name} does not contain a usable animation layer")

    channels: dict[str, dict[str, dict[str, _Curve]]] = {}
    used: list[_Curve] = []
    for obj in objects:
        if obj[0] != "AnimationCurveNode":
            continue
        node_id = obj[1][0]
        if not any(
            kind == "OO" and destination == layer_id
            for kind, destination, _ in outgoing.get(node_id, [])
        ):
            continue
        target = None
        prop = None
        for kind, destination, extra in outgoing.get(node_id, []):
            if (
                kind == "OP"
                and destination in model_names
                and extra
                and str(extra[0]).startswith("Lcl ")
            ):
                target = model_names[destination]
                prop = str(extra[0])
                break
        if target is None or prop is None:
            continue
        for kind, source, extra in incoming.get(node_id, []):
            if (
                kind != "OP"
                or source not in curves
                or not extra
            ):
                continue
            axis = str(extra[0]).split("|")[-1]
            if axis not in "XYZ":
                continue
            curve = curves[source]
            channels.setdefault(target, {}).setdefault(prop, {})[axis] = curve
            used.append(curve)
    if not used:
        raise ValueError(f"{path.name} animation layer has no translation/rotation curves")

    start_tick = min(int(curve.times[0]) for curve in used)
    end_tick = max(int(curve.times[-1]) for curve in used)
    ticks_per_second = _ticks_per_second(roots, curves.values())

    # -- geometry and skin -------------------------------------------------
    # Keep the source models for retargeting before a clip adopts the donor's
    # skinned rig.
    source_models = models
    geometries = [obj for obj in objects if obj[0] == "Geometry" and _value(obj, "Vertices")]

    def build_mesh(geometry: Any) -> tuple[_Mesh, dict[str, np.ndarray]]:
        vertices = np.asarray(_value(geometry, "Vertices"), dtype=np.float32).reshape(-1, 3)
        raw_indices = np.asarray(_value(geometry, "PolygonVertexIndex"), dtype=np.int32)
        polygons: list[tuple[int, ...]] = []
        current: list[int] = []
        for index in raw_indices:
            if index < 0:
                current.append(int(~index))
                polygons.append(tuple(current))
                current = []
            else:
                current.append(int(index))

        mesh_model = None
        for kind, destination, _ in outgoing.get(geometry[1][0], []):
            if kind == "OO" and destination in model_names:
                mesh_model = model_names[destination]
                break
        if mesh_model is None:
            mesh_model = _IDENTITY_BONE

        skin_id = None
        for kind, source, _ in incoming.get(geometry[1][0], []):
            obj = by_id.get(source)
            if kind == "OO" and obj and obj[0] == "Deformer" and obj[1][2] == "Skin":
                skin_id = source
                break
        if skin_id is None:
            raise ValueError(f"{path.name} geometry {geometry[1][1]!r} has no skin")

        links: dict[str, np.ndarray] = {}
        influences: list[list[tuple[str, float]]] = [[] for _ in range(len(vertices))]
        for kind, cluster_id, _ in incoming.get(skin_id, []):
            cluster = by_id.get(cluster_id)
            if kind != "OO" or not cluster or cluster[1][2] != "Cluster":
                continue
            bone_name = None
            for parent_kind, source, _ in incoming.get(cluster_id, []):
                if parent_kind == "OO" and source in model_names:
                    bone_name = model_names[source]
                    break
            if bone_name is None:
                continue
            # TransformLink is the bone's global bind matrix.  The cluster's
            # Transform is its inverse (the skinning offset), not a mesh bind
            # matrix, so it must not be applied as a global post-transform.
            link = _value(cluster, "TransformLink")
            if not link:
                continue
            links[bone_name] = _matrix_from_fbx(link)
            indices = _value(cluster, "Indexes")
            weights = _value(cluster, "Weights")
            if not indices or not weights:
                continue
            for vertex_index, weight in zip(indices, weights):
                influences[int(vertex_index)].append((bone_name, float(weight)))
        if not links:
            raise ValueError(f"{path.name} geometry has no skin clusters")

        # Preserve the bone order from the clusters so array indices are stable.
        bone_order = list(links)
        identity_index = len(bone_order)
        max_influences = max((len(item) for item in influences), default=0) or 1
        bone_indices = np.zeros((len(vertices), max_influences), dtype=np.int32)
        weight_array = np.zeros((len(vertices), max_influences), dtype=np.float32)
        bone_lookup = {name: index for index, name in enumerate(bone_order)}
        for vertex_index, items in enumerate(influences):
            if not items:
                bone_indices[vertex_index, 0] = identity_index
                weight_array[vertex_index, 0] = 1.0
                continue
            for slot, (name, weight) in enumerate(items[:max_influences]):
                bone_indices[vertex_index, slot] = bone_lookup.get(name, identity_index)
                weight_array[vertex_index, slot] = weight
        totals = weight_array.sum(axis=1, keepdims=True)
        weight_array = np.divide(
            weight_array, totals, out=np.zeros_like(weight_array), where=totals > 0
        )

        mesh = _Mesh(
            vertices=vertices,
            polygons=tuple(polygons),
            bone_indices=bone_indices,
            weights=weight_array,
            mesh_model=mesh_model,
        )
        return mesh, links

    if mesh_donor is not None:
        # The HMI character (the Tin Man) supplies the surface, bind matrices
        # and hierarchy.  The source file only supplies animation, which is
        # re-expressed as deltas from its own bind pose onto the donor's rig.
        mesh = mesh_donor.mesh
        bone_names = list(mesh_donor.bone_names)
        inverse_bind = list(mesh_donor.inverse_bind)
        source_channels = channels
        channels = _retarget_channels(
            source_models, source_channels, mesh_donor.models, start_tick
        )
        _lock_feet(
            source_models,
            source_channels,
            mesh_donor,
            channels,
            start_tick,
            _leg_length_ratio(source_models, mesh_donor.models),
        )
        models = mesh_donor.models
    else:
        if not geometries:
            raise ValueError(
                f"{path.name} does not contain a mesh and no skin donor was supplied"
            )
        # The surface is the visible character; the second Mixamo mesh is the
        # internal joint helper.  Pick the largest skinned geometry generically.
        geometry = max(geometries, key=lambda item: len(_value(item, "Vertices")) // 3)
        mesh, links = build_mesh(geometry)

        bone_names = list(links)
        inverse_bind = [np.linalg.inv(links[name]) for name in bone_names]
        inverse_bind.append(np.eye(4, dtype=np.float64))
        bone_names.append(_IDENTITY_BONE)

    if beats_per_loop is None:
        beats_per_loop = max(
            4.0,
            round(
                (end_tick - start_tick)
                / max(ticks_per_second, 1)
                * _DEFAULT_SYNC_TEMPO_BPM
                / 60.0,
                1,
            ),
        )
    beats_per_loop = max(1.0, float(beats_per_loop))

    clip = DanceClip(
        name=path.stem,
        mesh=mesh,
        models=models,
        channels=channels,
        bone_names=tuple(bone_names),
        inverse_bind=tuple(inverse_bind),
        start_tick=start_tick,
        end_tick=end_tick,
        ticks_per_second=ticks_per_second,
        bounds=(0.0, 0.0, 1.0, 1.0),
        beats_per_loop=beats_per_loop,
    )

    object.__setattr__(clip, "_cache", _build_clip_cache(clip))

    # A stable framing envelope avoids camera jitter during the dance.
    min_x = min_y = float("inf")
    max_x = max_y = float("-inf")
    for sample in range(12):
        tick = start_tick + clip.duration_ticks * sample / 11
        points = clip.pose(tick)
        min_x = min(min_x, float(points[:, 0].min()))
        max_x = max(max_x, float(points[:, 0].max()))
        min_y = min(min_y, float(points[:, 1].min()))
        max_y = max(max_y, float(points[:, 1].max()))
    object.__setattr__(clip, "bounds", (min_x, min_y, max_x, max_y))
    return clip


@lru_cache(maxsize=1)
def load_default_clips() -> tuple[DanceClip, ...]:
    """Load the bundled dances on the Tin Man's skin.

    ``3D_assets/tin_man/tin_man.fbx`` is the HMI character and the only mesh
    donor.  Each dance file supplies animation only; its rotations and root
    translation are retargeted onto the Tin Man rig.  When the Tin Man is
    missing, the first mesh-bearing dance is used as the donor so the panel
    still works.
    """

    paths = find_clip_paths()
    if not paths:
        searched = ", ".join(str(RESOURCE_ROOT / name) for name in _ASSET_DIRNAMES)
        raise FileNotFoundError(f"no .fbx dance asset found in {searched}")

    donor_path = find_mesh_donor_path()
    donor = load_clip(donor_path) if donor_path is not None else None

    clips: list[DanceClip] = []
    for path in paths:
        if donor is None and clips:
            donor = clips[0]
        clip = (
            donor
            if donor is not None and path == donor_path
            else load_clip(
                path,
                mesh_donor=donor,
                beats_per_loop=_BUNDLED_BEATS_PER_LOOP.get(path.stem),
            )
        )
        clips.append(clip)
    return tuple(clips)


@lru_cache(maxsize=1)
def load_default_clip() -> DanceClip:
    """Load the first bundled dance (on the Tin Man skin) for compatibility."""

    return load_default_clips()[0]
