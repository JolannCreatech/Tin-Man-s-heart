"""Regression checks for the bundled Mixamo FBX animation pipeline."""

from __future__ import annotations

import numpy as np
import pytest

from diastole.ui import dance_fbx as fbx


@pytest.fixture(scope="module")
def clip() -> fbx.DanceClip:
    return fbx.load_default_clip()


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


def _transform_links() -> dict[str, np.ndarray]:
    """Global bind matrices recorded in the FBX skin clusters."""

    roots = fbx._parse_nodes(fbx.find_clip_path())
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


def test_static_bone_transforms_match_fbx_bind_pose(clip: fbx.DanceClip) -> None:
    """The extrinsic-XYZ fix must reconstruct every FBX bind matrix."""

    rest = _static_globals(clip)
    links = _transform_links()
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
