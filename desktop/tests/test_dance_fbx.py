"""Regression checks for the bundled FBX dance and Tin Man pipeline."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from diastole_desktop.ui import dance_fbx as fbx


@pytest.fixture(scope="module")
def snake_path() -> Path:
    """The raw hip-hop file, before it borrows the Tin Man's skin."""

    return fbx.find_clip_paths()[0]


@pytest.fixture(scope="module")
def clip(snake_path: Path) -> fbx.DanceClip:
    """The raw Mixamo clip with its own mesh, used as the Blender reference."""

    return fbx.load_clip(snake_path)


def _static_globals(clip: fbx.DanceClip) -> dict[str, np.ndarray]:
    """World matrices from the models' static properties, without animation."""

    result: dict[str, np.ndarray] = {}

    def walk(name: str) -> np.ndarray:
        if name in result:
            return result[name]
        model = clip.models[name]
        local = fbx._local_matrix(model, {}, 0.0)
        world = (
            local
            if model.parent is None or model.parent not in clip.models
            else walk(model.parent) @ local
        )
        result[name] = world
        return world

    for name in clip.models:
        walk(name)
    return result


def _transform_links(path: Path) -> dict[str, np.ndarray]:
    """Global bind matrices recorded in the FBX skin clusters."""

    roots = fbx._parse_nodes(path)
    objects = fbx._find(roots, "Objects")[0][2]
    connections = fbx._find(roots, "Connections")[0][2]
    model_names = {
        obj[1][0]: fbx._clean(obj[1][1])
        for obj in objects
        if obj[0] == "Model"
    }
    links: dict[str, np.ndarray] = {}
    for obj in objects:
        if obj[0] != "Deformer" or len(obj[1]) < 3 or obj[1][2] != "Cluster":
            continue
        values = fbx._value(obj, "TransformLink")
        if not values:
            continue
        for connection in connections:
            kind, source, destination, *_ = connection[1]
            if kind == "OO" and source in model_names and destination == obj[1][0]:
                links[model_names[source]] = np.asarray(values, dtype=np.float64).reshape(
                    4, 4
                ).T
                break
    return links


# Vertices sampled from Blender's FBX importer at frames 1, 91 and 181 and
# converted back to FBX coordinates.  These pin the full skinning pipeline to a
# real reference without requiring Blender when the tests run.
_REFERENCE_VERTICES = {
    1: np.array(
        [
            [6.8543, 4.7909, 15.2578],
            [-5.8916, 81.7745, 3.5854],
            [19.9012, 83.6178, 11.9909],
            [-10.0457, 76.3910, 12.1513],
        ]
    ),
    91: np.array(
        [
            [6.9359, 4.7692, 15.4246],
            [-12.7512, 88.8457, 8.2156],
            [37.1741, 96.7523, 4.4648],
            [-9.8082, 94.5714, 35.9692],
        ]
    ),
    181: np.array(
        [
            [15.6274, 5.1206, 14.8391],
            [-26.9146, 86.5206, 18.8690],
            [5.8548, 89.7646, 16.1480],
            [-34.8336, 100.1182, 20.1369],
        ]
    ),
}
_REFERENCE_INDICES = (0, 5000, 10000, 15000)


def test_static_bone_transforms_match_fbx_bind_pose(
    clip: fbx.DanceClip, snake_path: Path
) -> None:
    """The extrinsic-XYZ fix must reconstruct every FBX bind matrix."""

    rest = _static_globals(clip)
    links = _transform_links(snake_path)
    assert links
    for name, bind_matrix in links.items():
        assert np.allclose(rest[name], bind_matrix, atol=1e-3), name


def test_animated_vertices_match_blender_reference(clip: fbx.DanceClip) -> None:
    """Skinning must match a real Mixamo import frame by frame."""

    frame_ticks = clip.ticks_per_second / 30.0
    for frame, expected in _REFERENCE_VERTICES.items():
        tick = clip.start_tick + (frame - 1) * frame_ticks
        actual = clip.pose(tick)[list(_REFERENCE_INDICES)]
        assert np.allclose(actual, expected, atol=1e-2), frame


@pytest.mark.parametrize(
    "angles",
    [(12.3, -45.6, 78.9), (0.0, 0.0, 0.0), (179.9, -0.1, 45.0)],
)
def test_direct_euler_matches_reference(angles: tuple[float, float, float]) -> None:
    """The allocation-free Euler path must stay identical to the reference."""

    target = np.empty((4, 4), dtype=np.float64)
    assert np.allclose(fbx._euler_into(angles, target), fbx._euler(angles), atol=1e-12)


@pytest.mark.parametrize(
    "angles",
    [(12.3, -45.6, 78.9), (0.0, 0.0, 0.0), (179.9, -0.1, 45.0)],
)
def test_order_zero_euler_round_trip(angles: tuple[float, float, float]) -> None:
    """Retargeting needs an exact inverse for FBX's Rz @ Ry @ Rx convention."""

    actual = fbx._euler_from_matrix(fbx._euler(angles))
    assert np.allclose(actual, angles, atol=1e-6)


def test_clips_declare_their_beat_relationship() -> None:
    """Musical loop length is per-animation metadata, not a global constant."""

    snake, samba = fbx.load_default_clips()
    assert snake.beats_per_loop == pytest.approx(24.0)
    assert samba.beats_per_loop == pytest.approx(31.0)
    assert snake.beats_per_loop != samba.beats_per_loop


def test_tin_man_is_the_default_mesh_donor() -> None:
    """The HMI character is the Tin Man, not either Mixamo dance file."""

    donor_path = fbx.find_mesh_donor_path()
    assert donor_path is not None
    assert donor_path.name == "tin_man.fbx"
    assert donor_path.parent.name == "tin_man"
    assert fbx.find_clip_path() == donor_path

    clips = fbx.load_default_clips()
    assert [clip.name for clip in clips] == ["Snake Hip Hop Dance", "Samba Dancing"]
    assert clips[0].mesh is clips[1].mesh, "both dances must share one skin"
    assert fbx.load_default_clip() is clips[0]


def test_tin_man_asset_has_its_expected_rig() -> None:
    """The bundled Tin Man keeps the geometry and bones the HMI renders."""

    donor_path = fbx.find_mesh_donor_path()
    assert donor_path is not None
    tin_man = fbx.load_clip(donor_path)
    assert len(tin_man.mesh.vertices) == 42_152
    assert len(tin_man.mesh.polygons) == 41_200
    assert len(tin_man.bone_names) == 26
    assert "mixamorig:Hips" in tin_man.bone_names
    assert np.isfinite(tin_man.pose(tin_man.start_tick)).all()
    assert tin_man.duration_seconds > 0.0


def _bone_direction(
    clip: fbx.DanceClip, tick: float, parent: str, child: str
) -> np.ndarray:
    """Unit vector from one bone's world position to its child's."""

    worlds = fbx._global_matrices(clip, tick)
    direction = worlds[child][:3, 3] - worlds[parent][:3, 3]
    return direction / np.linalg.norm(direction)


def test_retargeted_arms_follow_the_source_animation() -> None:
    """The Tin Man's arms must follow the source dance exactly.

    This catches a wrong local-axis conversion (arms pointing sideways) and
    Euler keys that interpolate the long way around.  The legs are deliberately
    excluded: :func:`_lock_feet` adjusts them so the feet can reach the scaled
    source foot positions.
    """

    raw = fbx.load_clip(fbx.find_clip_paths()[0])
    retargeted = fbx.load_default_clips()[0]
    chains = (
        ("mixamorig:LeftShoulder", "mixamorig:LeftArm"),
        ("mixamorig:LeftArm", "mixamorig:LeftForeArm"),
        ("mixamorig:RightShoulder", "mixamorig:RightArm"),
        ("mixamorig:RightArm", "mixamorig:RightForeArm"),
    )
    for sample in range(33):
        fraction = sample / 32
        source_tick = raw.start_tick + raw.duration_ticks * fraction
        donor_tick = retargeted.start_tick + retargeted.duration_ticks * fraction
        for parent, child in chains:
            source = _bone_direction(raw, source_tick, parent, child)
            donor = _bone_direction(retargeted, donor_tick, parent, child)
            angle = float(
                np.degrees(
                    np.arccos(np.clip(np.dot(source, donor), -1.0, 1.0))
                )
            )
            assert angle < 2.0, f"{parent}->{child} at {fraction:.2f}: {angle:.1f} deg"


def _source_clips() -> tuple[fbx.DanceClip, fbx.DanceClip]:
    snake_path, samba_path = fbx.find_clip_paths()
    snake = fbx.load_clip(snake_path)
    # The Samba file carries animation only; use the Mixamo mesh from the
    # Snake clip as a visual reference for its foot motion.
    samba = fbx.load_clip(samba_path, mesh_donor=snake)
    return snake, samba


def _toe_positions(
    clip: fbx.DanceClip, side: str, samples: int = 129
) -> np.ndarray:
    name = f"mixamorig:{side}ToeBase"
    points = np.empty((samples, 3))
    for index in range(samples):
        tick = clip.start_tick + clip.duration_ticks * index / (samples - 1)
        points[index] = fbx._global_matrices(clip, tick)[name][:3, 3]
    return points


def test_retargeted_feet_stay_anchored_to_the_source() -> None:
    """The Tin Man's feet must not skate while the source foot is planted."""

    sources = _source_clips()
    for source, retargeted in zip(sources, fbx.load_default_clips()):
        for side in ("Left", "Right"):
            source_toe = _toe_positions(source, side)
            donor_toe = _toe_positions(retargeted, side)
            source_speed = np.linalg.norm(
                np.diff(source_toe[:, [0, 2]], axis=0), axis=1
            )
            donor_speed = np.linalg.norm(
                np.diff(donor_toe[:, [0, 2]], axis=0), axis=1
            )
            contact = (source_toe[:-1, 1] < 8.0) & (source_speed < 1.0)
            assert contact.any()
            assert donor_speed[contact].mean() < 0.5
            assert donor_speed[contact].max() < 3.0


def test_tin_man_stays_near_the_floor() -> None:
    """Grounding must not add a large vertical bob on top of the dance."""

    for clip in fbx.load_default_clips():
        floors = []
        for index in range(129):
            tick = clip.start_tick + clip.duration_ticks * index / 128
            floors.append(float(clip.pose(tick)[:, 1].min()))
        assert max(floors) - min(floors) < 3.0


def test_samba_animation_is_retargeted_onto_the_donor_rig() -> None:
    """Samba drives the Tin Man's mesh without carrying its own skeleton."""

    snake, samba = fbx.load_default_clips()
    assert samba.mesh is snake.mesh
    assert samba.models is snake.models
    assert samba.bone_names == snake.bone_names
    for name, inverse in zip(samba.bone_names, samba.inverse_bind):
        donor_inverse = snake.inverse_bind[snake.bone_names.index(name)]
        assert np.allclose(inverse, donor_inverse)

    assert all(not name.startswith("mixamorig7:") for name in samba.channels)
    assert len(samba.channels) >= 20
    assert samba.duration_seconds == pytest.approx(19.8, abs=0.01)
    assert np.allclose(
        samba.pose(samba.start_tick), samba.pose(samba.end_tick), atol=1e-2
    ), "the retargeted clip must still loop cleanly"
    assert not np.allclose(
        samba.pose(samba.start_tick), snake.pose(snake.start_tick), atol=1.0
    ), "Samba must animate the shared mesh differently"
