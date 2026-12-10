"""Build the Tin Man character from ``ref_image/image.png`` in Blender.

The model is a hard-surface, mechanically jointed interpretation of the
reference sheet: funnel hat with a ring handle, riveted box torso, ball-jointed
limbs, articulated-looking hands, and oversized rounded shoes.

It is rigged with Mixamo-style bone names (``mixamorig:*``) so the dance
pipeline in ``desktop/src/diastole_desktop/ui/dance_fbx.py`` can use it as a mesh
donor.  The
rest pose is the reference's arms-down stance, not a T-pose.

Run inside Blender (the MCP add-on or ``blender --python``)::

    blender --background --python scripts/build_tin_man.py

Outputs:
    outputs/tin_man/tin_man.blend
    outputs/tin_man/preview_front.png
    outputs/tin_man/preview_three_quarter.png
    3D_assets/tin_man/tin_man.fbx

The script is idempotent: it removes and rebuilds the ``TinMan`` scene, leaving
the default ``Scene`` untouched.
"""

from __future__ import annotations

import math
import struct
from pathlib import Path

import bmesh
import bpy
from mathutils import Vector

REPO = Path(__file__).resolve().parents[1]
OUT_DIR = REPO / "outputs" / "tin_man"
FBX_PATH = REPO / "3D_assets" / "tin_man" / "tin_man.fbx"
BLEND_PATH = OUT_DIR / "tin_man.blend"
REFERENCE_PATH = REPO / "ref_image" / "image.png"

# ---------------------------------------------------------------------------
# Proportions (metres)
# ---------------------------------------------------------------------------

HEIGHT = 1.80
GROUND = 0.0

# Proportions measured from ref_image/image.png (front and right views),
# normalised so the hat tip sits at 1.80 m.  The Tin Man has a big head,
# a short, deep, nearly straight torso, and long legs with bell-shaped
# shins and oversized flat clogs.
HEAD_BOTTOM = 1.300
HEAD_TOP = 1.525
HEAD_CENTER_Z = (HEAD_BOTTOM + HEAD_TOP) * 0.5
HEAD_WIDTH = 0.270
HEAD_DEPTH = 0.265
HEAD_HEIGHT = HEAD_TOP - HEAD_BOTTOM

TORSO_BOTTOM = 0.790
TORSO_TOP = 1.232
TORSO_CENTER_Z = (TORSO_BOTTOM + TORSO_TOP) * 0.5
TORSO_WIDTH = 0.370
TORSO_DEPTH = 0.272
TORSO_BOTTOM_WIDTH = 0.348
TORSO_BOTTOM_DEPTH = 0.252
TORSO_HEIGHT = TORSO_TOP - TORSO_BOTTOM

# Spine joints shared by the rig and the torso skin weights.  The torso is one
# continuous shell, but its vertices blend between these bones across a narrow
# band so the body bends at the waist and chest instead of swinging as one box.
SPINE_Z = 0.800
SPINE1_Z = 0.944
SPINE2_Z = 1.088
TORSO_BLEND = 0.045
TORSO_CUTS = (
    SPINE1_Z - TORSO_BLEND,
    SPINE1_Z,
    SPINE1_Z + TORSO_BLEND,
    SPINE2_Z - TORSO_BLEND,
    SPINE2_Z,
    SPINE2_Z + TORSO_BLEND,
)

# The arms hang in a shallow A-pose: they drift outward from the shoulder
# socket to the wrist, as in the reference front view.
SHOULDER_X = 0.245
SHOULDER_Z = 1.196
ELBOW_X = 0.292
ELBOW_Z = 0.881
WRIST_X = 0.320
WRIST_Z = 0.618
HIP_X = 0.094
HIP_Z = 0.712
KNEE_X = 0.108
KNEE_Z = 0.433
ANKLE_X = 0.122
ANKLE_Z = 0.140
SHOE_X = 0.125

HAT_BRIM_Z = 1.528
HAT_TIP_Z = 1.800
HAT_RADIUS = 0.150

MAT_TIN = "TinMan_Tin"
MAT_DARK = "TinMan_DarkMetal"
MAT_EYE = "TinMan_Eye"
MAT_SOLE = "TinMan_Sole"
MAT_SEAM = "TinMan_Seam"


# ---------------------------------------------------------------------------
# Scene / material helpers
# ---------------------------------------------------------------------------


def _remove_old_scene() -> None:
    old = bpy.data.scenes.get("TinMan")
    if old is None:
        return
    if bpy.context.window and bpy.context.window.scene == old:
        fallback = bpy.data.scenes.get("Scene") or bpy.data.scenes[0]
        bpy.context.window.scene = fallback
    for obj in list(old.objects):
        bpy.data.objects.remove(obj, do_unlink=True)
    bpy.data.scenes.remove(old)
    bpy.data.orphans_purge(do_recursive=True)


def _new_scene() -> bpy.types.Scene:
    scene = bpy.data.scenes.new("TinMan")
    scene.unit_settings.system = "METRIC"
    scene.unit_settings.scale_length = 1.0
    scene.render.fps = 30
    if bpy.context.window:
        bpy.context.window.scene = scene
    return scene


def _material(
    name: str,
    color: tuple[float, float, float],
    metallic: float,
    roughness: float,
    *,
    brushed: bool = False,
) -> bpy.types.Material:
    mat = bpy.data.materials.get(name)
    if mat is None:
        mat = bpy.data.materials.new(name)
    mat.use_nodes = True
    nodes = mat.node_tree.nodes
    links = mat.node_tree.links
    bsdf = next(n for n in nodes if n.type == "BSDF_PRINCIPLED")
    bsdf.inputs["Base Color"].default_value = (*color, 1.0)
    bsdf.inputs["Metallic"].default_value = metallic
    bsdf.inputs["Roughness"].default_value = roughness
    mat.diffuse_color = (*color, 1.0)

    # Remove a previous bump chain if the script is re-run.
    for node in list(nodes):
        if node.type in {"TEX_NOISE", "BUMP", "MAPPING", "TEX_COORD", "VALTORGB"}:
            nodes.remove(node)
    if brushed:
        coord = nodes.new("ShaderNodeTexCoord")
        mapping = nodes.new("ShaderNodeMapping")
        mapping.inputs["Scale"].default_value = (1.0, 1.0, 0.06)
        noise = nodes.new("ShaderNodeTexNoise")
        noise.inputs["Scale"].default_value = 170.0
        noise.inputs["Detail"].default_value = 2.0
        noise.inputs["Roughness"].default_value = 0.65
        fine_bump = nodes.new("ShaderNodeBump")
        fine_bump.inputs["Strength"].default_value = 0.13
        fine_bump.inputs["Distance"].default_value = 0.0016

        patina = nodes.new("ShaderNodeTexNoise")
        patina.inputs["Scale"].default_value = 7.5
        patina.inputs["Detail"].default_value = 6.0
        patina.inputs["Roughness"].default_value = 0.62
        patina_bump = nodes.new("ShaderNodeBump")
        patina_bump.inputs["Strength"].default_value = 0.22
        patina_bump.inputs["Distance"].default_value = 0.0040

        links.new(coord.outputs["Generated"], mapping.inputs["Vector"])
        links.new(mapping.outputs["Vector"], noise.inputs["Vector"])
        links.new(mapping.outputs["Vector"], patina.inputs["Vector"])
        links.new(noise.outputs["Fac"], fine_bump.inputs["Height"])
        links.new(patina.outputs["Fac"], patina_bump.inputs["Height"])
        links.new(fine_bump.outputs["Normal"], patina_bump.inputs["Normal"])
        links.new(patina_bump.outputs["Normal"], bsdf.inputs["Normal"])

        # Slightly uneven patina makes the roughness mottle instead of reading
        # as uniform plastic.
        rough = nodes.new("ShaderNodeValToRGB")
        rough.color_ramp.elements[0].position = 0.30
        rough.color_ramp.elements[0].color = (0.46, 0.46, 0.46, 1.0)
        rough.color_ramp.elements[1].position = 0.70
        rough.color_ramp.elements[1].color = (0.60, 0.60, 0.60, 1.0)
        links.new(patina.outputs["Fac"], rough.inputs["Fac"])
        links.new(rough.outputs["Color"], bsdf.inputs["Roughness"])
    return mat


def _make_materials() -> dict[str, bpy.types.Material]:
    return {
        MAT_TIN: _material(MAT_TIN, (0.146, 0.142, 0.138), 0.48, 0.52, brushed=True),
        MAT_DARK: _material(MAT_DARK, (0.070, 0.072, 0.080), 0.60, 0.52),
        MAT_EYE: _material(MAT_EYE, (0.006, 0.007, 0.008), 0.15, 0.24),
        MAT_SOLE: _material(MAT_SOLE, (0.035, 0.035, 0.040), 0.35, 0.68),
        MAT_SEAM: _material(MAT_SEAM, (0.045, 0.046, 0.052), 0.60, 0.56),
    }


# ---------------------------------------------------------------------------
# Object helpers
# ---------------------------------------------------------------------------


def _select_only(obj: bpy.types.Object) -> None:
    bpy.ops.object.select_all(action="DESELECT")
    obj.select_set(True)
    bpy.context.view_layer.objects.active = obj


def _apply_transform(obj: bpy.types.Object) -> None:
    _select_only(obj)
    bpy.ops.object.transform_apply(location=True, rotation=True, scale=True)


def _finish(
    obj: bpy.types.Object,
    mat: bpy.types.Material,
    bone: str,
    *,
    bevel: float = 0.0,
    bevel_segments: int = 3,
    smooth: bool = True,
    smooth_angle: float = 35.0,
) -> bpy.types.Object:
    _apply_transform(obj)
    if bevel > 0.0:
        mod = obj.modifiers.new("Edge Bevel", "BEVEL")
        mod.width = bevel
        mod.segments = bevel_segments
        mod.limit_method = "ANGLE"
        mod.angle_limit = math.radians(30.0)
        _select_only(obj)
        bpy.ops.object.modifier_apply(modifier=mod.name)
    if smooth:
        _select_only(obj)
        if bevel > 0.0:
            bpy.ops.object.shade_smooth_by_angle(
                angle=math.radians(smooth_angle), keep_sharp_edges=True
            )
        else:
            bpy.ops.object.shade_smooth()
    obj.data.materials.clear()
    obj.data.materials.append(mat)
    group = obj.vertex_groups.get(bone)
    if group is None:
        group = obj.vertex_groups.new(name=bone)
    group.add(range(len(obj.data.vertices)), 1.0, "REPLACE")
    return obj


def _move_to_collection(obj: bpy.types.Object, coll: bpy.types.Collection) -> None:
    for collection in list(obj.users_collection):
        collection.objects.unlink(obj)
    coll.objects.link(obj)


def add_box(
    name: str,
    dims: tuple[float, float, float],
    location: tuple[float, float, float],
    mat: bpy.types.Material,
    bone: str,
    *,
    bevel: float = 0.02,
    bevel_segments: int = 5,
    rotation: tuple[float, float, float] = (0.0, 0.0, 0.0),
    smooth_angle: float = 35.0,
) -> bpy.types.Object:
    bpy.ops.mesh.primitive_cube_add(size=1.0, location=location, rotation=rotation)
    obj = bpy.context.object
    obj.name = name
    obj.dimensions = dims
    return _finish(
        obj,
        mat,
        bone,
        bevel=bevel,
        bevel_segments=bevel_segments,
        smooth_angle=smooth_angle,
    )


def add_tapered_box(
    name: str,
    top: tuple[float, float],
    bottom: tuple[float, float],
    height: float,
    location: tuple[float, float, float],
    mat: bpy.types.Material,
    bone: str,
    *,
    bevel: float = 0.04,
    bevel_segments: int = 7,
    smooth_angle: float = 35.0,
    rotation: tuple[float, float, float] = (0.0, 0.0, 0.0),
) -> bpy.types.Object:
    """A rounded box whose width and depth taper from top to bottom."""

    width_top, depth_top = top
    width_bottom, depth_bottom = bottom
    half_height = height * 0.5
    verts = [
        (-width_top * 0.5, -depth_top * 0.5, half_height),
        (width_top * 0.5, -depth_top * 0.5, half_height),
        (width_top * 0.5, depth_top * 0.5, half_height),
        (-width_top * 0.5, depth_top * 0.5, half_height),
        (-width_bottom * 0.5, -depth_bottom * 0.5, -half_height),
        (width_bottom * 0.5, -depth_bottom * 0.5, -half_height),
        (width_bottom * 0.5, depth_bottom * 0.5, -half_height),
        (-width_bottom * 0.5, depth_bottom * 0.5, -half_height),
    ]
    faces = [
        (0, 1, 2, 3),
        (4, 7, 6, 5),
        (0, 4, 5, 1),
        (1, 5, 6, 2),
        (2, 6, 7, 3),
        (3, 7, 4, 0),
    ]
    mesh = bpy.data.meshes.new(name)
    mesh.from_pydata(verts, [], faces)
    mesh.update()
    obj = bpy.data.objects.new(name, mesh)
    bpy.context.collection.objects.link(obj)
    obj.location = location
    obj.rotation_euler = rotation
    return _finish(
        obj,
        mat,
        bone,
        bevel=bevel,
        bevel_segments=bevel_segments,
        smooth_angle=smooth_angle,
    )


def _smoothstep(t: float) -> float:
    t = min(max(t, 0.0), 1.0)
    return t * t * (3.0 - 2.0 * t)


def _spine_weights(z: float) -> dict[str, float]:
    """Blend the torso bones by height so the shell bends at the spine joints."""

    lower = _smoothstep((z - (SPINE1_Z - TORSO_BLEND)) / (2.0 * TORSO_BLEND))
    upper = _smoothstep((z - (SPINE2_Z - TORSO_BLEND)) / (2.0 * TORSO_BLEND))
    return {
        "mixamorig:Spine": 1.0 - lower,
        "mixamorig:Spine1": lower * (1.0 - upper),
        "mixamorig:Spine2": lower * upper,
    }


def _set_spine_weights(
    obj: bpy.types.Object, weights: dict[str, float]
) -> None:
    """Replace a small rigid part's groups with one uniform spine blend."""

    for group in list(obj.vertex_groups):
        obj.vertex_groups.remove(group)
    for bone, weight in weights.items():
        if weight > 1e-4:
            group = obj.vertex_groups.new(name=bone)
            group.add(range(len(obj.data.vertices)), weight, "REPLACE")


def _bisect_and_weight(
    obj: bpy.types.Object, cuts: tuple[float, ...]
) -> None:
    """Cut horizontal loops into a finished part and blend its spine weights.

    The torso is one continuous shell.  Horizontal cuts at the spine joints
    give the shell geometry to bend with, and the vertex weights blend between
    ``Spine``, ``Spine1`` and ``Spine2`` across a narrow band around each
    joint.  The result pivots at the waist and chest instead of swinging from
    the shoulders as a single rigid box.
    """

    bm = bmesh.new()
    bm.from_mesh(obj.data)
    for z in cuts:
        bmesh.ops.bisect_plane(
            bm,
            geom=bm.verts[:] + bm.edges[:] + bm.faces[:],
            dist=1e-5,
            plane_co=(0.0, 0.0, z),
            plane_no=(0.0, 0.0, 1.0),
            clear_outer=False,
            clear_inner=False,
        )
    bm.to_mesh(obj.data)
    bm.free()
    obj.data.update()

    for group in list(obj.vertex_groups):
        obj.vertex_groups.remove(group)
    groups = {
        bone: obj.vertex_groups.new(name=bone)
        for bone in ("mixamorig:Spine", "mixamorig:Spine1", "mixamorig:Spine2")
    }
    for vertex in obj.data.vertices:
        for bone, weight in _spine_weights(vertex.co.z).items():
            if weight > 1e-4:
                groups[bone].add([vertex.index], weight, "REPLACE")


def add_sphere(
    name: str,
    radius: float,
    location: tuple[float, float, float],
    mat: bpy.types.Material,
    bone: str,
    *,
    scale: tuple[float, float, float] = (1.0, 1.0, 1.0),
    segments: int = 48,
    rings: int = 24,
) -> bpy.types.Object:
    bpy.ops.mesh.primitive_uv_sphere_add(
        segments=segments, ring_count=rings, radius=radius, location=location
    )
    obj = bpy.context.object
    obj.name = name
    obj.scale = scale
    return _finish(obj, mat, bone, smooth=True)


def add_cylinder(
    name: str,
    radius: float,
    depth: float,
    location: tuple[float, float, float],
    mat: bpy.types.Material,
    bone: str,
    *,
    rotation: tuple[float, float, float] = (0.0, 0.0, 0.0),
    vertices: int = 48,
    bevel: float = 0.003,
    bevel_segments: int = 2,
    smooth_angle: float = 35.0,
    scale: tuple[float, float, float] = (1.0, 1.0, 1.0),
) -> bpy.types.Object:
    bpy.ops.mesh.primitive_cylinder_add(
        vertices=vertices,
        radius=radius,
        depth=depth,
        end_fill_type="NGON",
        location=location,
        rotation=rotation,
    )
    obj = bpy.context.object
    obj.name = name
    obj.scale = scale
    return _finish(
        obj,
        mat,
        bone,
        bevel=bevel,
        bevel_segments=bevel_segments,
        smooth_angle=smooth_angle,
    )


def add_dome(
    name: str,
    radii: tuple[float, float, float],
    location: tuple[float, float, float],
    mat: bpy.types.Material,
    bone: str,
    *,
    segments: int = 64,
    rings: int = 32,
) -> bpy.types.Object:
    """Upper half of an ellipsoid, with an open equator for a base to cap."""

    bpy.ops.mesh.primitive_uv_sphere_add(
        segments=segments, ring_count=rings, radius=1.0, location=location
    )
    obj = bpy.context.object
    obj.name = name
    bm = bmesh.new()
    bm.from_mesh(obj.data)
    bmesh.ops.delete(
        bm,
        geom=[vertex for vertex in bm.verts if vertex.co.z < -1.0e-6],
        context="VERTS",
    )
    bm.to_mesh(obj.data)
    bm.free()
    obj.data.update()
    obj.scale = radii
    return _finish(obj, mat, bone, smooth=True)


def add_cone(
    name: str,
    radius_bottom: float,
    radius_top: float,
    depth: float,
    location: tuple[float, float, float],
    mat: bpy.types.Material,
    bone: str,
    *,
    vertices: int = 48,
    bevel: float = 0.003,
    bevel_segments: int = 2,
    smooth_angle: float = 35.0,
) -> bpy.types.Object:
    bpy.ops.mesh.primitive_cone_add(
        vertices=vertices,
        radius1=radius_bottom,
        radius2=radius_top,
        depth=depth,
        end_fill_type="NGON",
        location=location,
    )
    obj = bpy.context.object
    obj.name = name
    return _finish(
        obj,
        mat,
        bone,
        bevel=bevel,
        bevel_segments=bevel_segments,
        smooth_angle=smooth_angle,
    )


def add_tapered_limb(
    name: str,
    p0: tuple[float, float, float],
    p1: tuple[float, float, float],
    radius0: float,
    radius1: float,
    mat: bpy.types.Material,
    bone: str,
    *,
    vertices: int = 48,
    bevel: float = 0.003,
    bevel_segments: int = 2,
    smooth_angle: float = 35.0,
) -> bpy.types.Object:
    """A truncated cone running from p0 (radius0) to p1 (radius1)."""

    start = Vector(p0)
    end = Vector(p1)
    direction = end - start
    length = direction.length
    rotation = direction.to_track_quat("Z", "Y").to_euler()
    bpy.ops.mesh.primitive_cone_add(
        vertices=vertices,
        radius1=radius0,
        radius2=radius1,
        depth=length,
        end_fill_type="NGON",
        location=tuple((start + end) * 0.5),
        rotation=tuple(rotation),
    )
    obj = bpy.context.object
    obj.name = name
    return _finish(
        obj,
        mat,
        bone,
        bevel=bevel,
        bevel_segments=bevel_segments,
        smooth_angle=smooth_angle,
    )


def add_shoe_upper(
    name: str,
    stations: list[tuple[float, float, float]],
    bottom_z: float,
    mat: bpy.types.Material,
    bone: str,
    *,
    x_offset: float = 0.0,
    arc_steps: int = 28,
) -> bpy.types.Object:
    """Loft a clog upper from (y, half_width, height) cross-sections.

    Each section is a half-ellipse sitting on ``bottom_z``; lofting them
    gives a shoe that is tall at the ankle and low at the toe and heel.
    """

    cols = arc_steps + 1
    verts: list[tuple[float, float, float]] = []
    for y, half_width, height in stations:
        for index in range(cols):
            theta = math.pi * index / arc_steps
            verts.append(
                (
                    x_offset + half_width * math.cos(theta),
                    y,
                    bottom_z + height * math.sin(theta),
                )
            )

    faces: list[tuple[int, ...]] = []
    for station in range(len(stations) - 1):
        base = station * cols
        nxt = (station + 1) * cols
        for index in range(arc_steps):
            faces.append(
                (base + index, base + index + 1, nxt + index + 1, nxt + index)
            )
    faces.append(tuple(range(cols)))
    last = (len(stations) - 1) * cols
    faces.append(tuple(reversed(range(last, last + cols))))

    mesh = bpy.data.meshes.new(name)
    mesh.from_pydata(verts, [], faces)
    mesh.update()
    bm = bmesh.new()
    bm.from_mesh(mesh)
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    bm.to_mesh(mesh)
    bm.free()
    mesh.update()

    obj = bpy.data.objects.new(name, mesh)
    bpy.context.collection.objects.link(obj)
    return _finish(obj, mat, bone, smooth=True, smooth_angle=42.0)


def add_ellipse_loft(
    name: str,
    stations: list[tuple[float, float, float, float, float]],
    mat: bpy.types.Material,
    bone: str,
    *,
    segments: int = 48,
    smooth_angle: float = 45.0,
) -> bpy.types.Object:
    """Loft a closed surface through full ellipse cross-sections.

    Each station is ``(z, center_x, center_y, half_width, half_depth)``.
    """

    verts: list[tuple[float, float, float]] = []
    for z, center_x, center_y, half_width, half_depth in stations:
        for index in range(segments):
            angle = 2.0 * math.pi * index / segments
            verts.append(
                (
                    center_x + half_width * math.cos(angle),
                    center_y + half_depth * math.sin(angle),
                    z,
                )
            )

    faces: list[tuple[int, ...]] = []
    for station in range(len(stations) - 1):
        base = station * segments
        nxt = (station + 1) * segments
        for index in range(segments):
            following = (index + 1) % segments
            faces.append((base + index, base + following, nxt + following, nxt + index))
    faces.append(tuple(range(segments)))
    last = (len(stations) - 1) * segments
    faces.append(tuple(reversed(range(last, last + segments))))

    mesh = bpy.data.meshes.new(name)
    mesh.from_pydata(verts, [], faces)
    mesh.update()
    bm = bmesh.new()
    bm.from_mesh(mesh)
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    bm.to_mesh(mesh)
    bm.free()
    mesh.update()

    obj = bpy.data.objects.new(name, mesh)
    bpy.context.collection.objects.link(obj)
    return _finish(obj, mat, bone, smooth=True, smooth_angle=smooth_angle)


def add_torus(
    name: str,
    major_radius: float,
    minor_radius: float,
    location: tuple[float, float, float],
    mat: bpy.types.Material,
    bone: str,
    *,
    rotation: tuple[float, float, float] = (0.0, 0.0, 0.0),
    major_segments: int = 64,
    minor_segments: int = 16,
) -> bpy.types.Object:
    bpy.ops.mesh.primitive_torus_add(
        major_radius=major_radius,
        minor_radius=minor_radius,
        major_segments=major_segments,
        minor_segments=minor_segments,
        location=location,
        rotation=rotation,
    )
    obj = bpy.context.object
    obj.name = name
    return _finish(obj, mat, bone, smooth=True)


def add_capsule(
    name: str,
    start: tuple[float, float, float],
    end: tuple[float, float, float],
    radius: float,
    mat: bpy.types.Material,
    bone: str,
    *,
    bevel: float = 0.002,
) -> bpy.types.Object:
    a = Vector(start)
    b = Vector(end)
    direction = b - a
    length = direction.length
    rotation = direction.to_track_quat("Z", "Y").to_euler()
    obj = add_cylinder(
        name,
        radius,
        length,
        tuple((a + b) * 0.5),
        mat,
        bone,
        rotation=tuple(rotation),
        vertices=24,
        bevel=bevel,
        bevel_segments=2,
    )
    start_cap = add_sphere(
        name + "_start",
        radius,
        tuple(a),
        mat,
        bone,
        segments=20,
        rings=12,
    )
    end_cap = add_sphere(
        name + "_end",
        radius,
        tuple(b),
        mat,
        bone,
        segments=20,
        rings=12,
    )

    # Join the caps so the capsule stays one skinned object (otherwise the caps
    # would be left out of the exported mesh and the fingers would end flat).
    bpy.ops.object.select_all(action="DESELECT")
    for part in (obj, start_cap, end_cap):
        part.select_set(True)
    bpy.context.view_layer.objects.active = obj
    bpy.ops.object.join()
    obj.name = name
    return obj


def add_lathe(
    name: str,
    profile: list[tuple[float, float]],
    mat: bpy.types.Material,
    bone: str,
    *,
    segments: int = 64,
    smooth_angle: float = 40.0,
) -> bpy.types.Object:
    """Surface of revolution around Z from ``(radius, z)`` rings."""

    verts: list[tuple[float, float, float]] = []
    for index in range(segments):
        angle = 2.0 * math.pi * index / segments
        c = math.cos(angle)
        s = math.sin(angle)
        for radius, z in profile:
            verts.append((radius * c, radius * s, z))

    faces: list[tuple[int, ...]] = []
    count = len(profile)
    for index in range(segments):
        nxt = (index + 1) % segments
        for ring in range(count - 1):
            faces.append(
                (
                    index * count + ring,
                    nxt * count + ring,
                    nxt * count + ring + 1,
                    index * count + ring + 1,
                )
            )

    # Bottom cap.
    bottom_center = len(verts)
    verts.append((0.0, 0.0, profile[0][1]))
    for index in range(segments):
        nxt = (index + 1) % segments
        faces.append((bottom_center, nxt * count, index * count))

    # Top cap.
    top_center = len(verts)
    verts.append((0.0, 0.0, profile[-1][1]))
    for index in range(segments):
        nxt = (index + 1) % segments
        faces.append(
            (top_center, index * count + count - 1, nxt * count + count - 1)
        )

    mesh = bpy.data.meshes.new(name)
    mesh.from_pydata(verts, [], faces)
    mesh.update()
    obj = bpy.data.objects.new(name, mesh)
    bpy.context.collection.objects.link(obj)
    return _finish(obj, mat, bone, smooth=True, smooth_angle=smooth_angle)


# ---------------------------------------------------------------------------
# Character
# ---------------------------------------------------------------------------


def build_character(
    coll: bpy.types.Collection, mats: dict[str, bpy.types.Material]
) -> list[bpy.types.Object]:
    tin = mats[MAT_TIN]
    dark = mats[MAT_DARK]
    eye = mats[MAT_EYE]
    sole = mats[MAT_SOLE]
    seam = mats[MAT_SEAM]
    parts: list[bpy.types.Object] = []

    def keep(obj: bpy.types.Object) -> bpy.types.Object:
        _move_to_collection(obj, coll)
        parts.append(obj)
        return obj

    # -- torso -------------------------------------------------------------
    def torso_depth_at(z: float) -> float:
        t = (z - TORSO_BOTTOM) / TORSO_HEIGHT
        return TORSO_BOTTOM_DEPTH + (TORSO_DEPTH - TORSO_BOTTOM_DEPTH) * t

    def torso_width_at(z: float) -> float:
        t = (z - TORSO_BOTTOM) / TORSO_HEIGHT
        return TORSO_BOTTOM_WIDTH + (TORSO_WIDTH - TORSO_BOTTOM_WIDTH) * t

    torso = keep(
        add_tapered_box(
            "Torso",
            (TORSO_WIDTH, TORSO_DEPTH),
            (TORSO_BOTTOM_WIDTH, TORSO_BOTTOM_DEPTH),
            TORSO_HEIGHT,
            (0.0, 0.0, TORSO_CENTER_Z),
            tin,
            "mixamorig:Spine2",
            bevel=0.032,
            bevel_segments=8,
        )
    )
    _bisect_and_weight(torso, TORSO_CUTS)
    # Rounded shoulder yoke: the reference torso swells up around the neck
    # instead of ending in a flat top.  The equator matches the torso width so
    # the join hides under the lid's overhang.
    keep(
        add_sphere(
            "TorsoLid",
            1.0,
            (0.0, 0.0, 1.232),
            tin,
            "mixamorig:Spine2",
            scale=(0.185, 0.138, 0.028),
            segments=64,
            rings=32,
        )
    )
    front_seam = keep(
        add_box(
            "TorsoFrontSeam",
            (0.004, 0.004, TORSO_HEIGHT - 0.035),
            (0.004, -(TORSO_DEPTH + TORSO_BOTTOM_DEPTH) * 0.25, TORSO_CENTER_Z),
            seam,
            "mixamorig:Spine2",
            bevel=0.0008,
            bevel_segments=1,
        )
    )
    _bisect_and_weight(front_seam, TORSO_CUTS)
    back_seam = keep(
        add_box(
            "TorsoBackSeam",
            (0.004, 0.004, TORSO_HEIGHT - 0.045),
            (0.002, (TORSO_DEPTH + TORSO_BOTTOM_DEPTH) * 0.25, TORSO_CENTER_Z),
            seam,
            "mixamorig:Spine2",
            bevel=0.0008,
            bevel_segments=1,
        )
    )
    _bisect_and_weight(back_seam, TORSO_CUTS)
    for index, z in enumerate((1.135, 1.030, 0.925, 0.820), start=1):
        rivet = keep(
            add_sphere(
                f"TorsoRivet{index}",
                0.015,
                (0.006, -torso_depth_at(z) * 0.5 - 0.002, z),
                tin,
                "mixamorig:Spine2",
                scale=(1.0, 0.35, 1.0),
                segments=32,
                rings=16,
            )
        )
        _set_spine_weights(rivet, _spine_weights(z))
    for side, sign in (("L", 1.0), ("R", -1.0)):
        side_rivet = keep(
            add_sphere(
                f"TorsoSideRivet{side}",
                0.014,
                (
                    sign * 0.126,
                    -torso_depth_at(1.045) * 0.5 - 0.002,
                    1.045,
                ),
                tin,
                "mixamorig:Spine2",
                scale=(1.0, 0.35, 1.0),
                segments=32,
                rings=16,
            )
        )
        _set_spine_weights(side_rivet, _spine_weights(1.045))

    # -- waist / pelvis ----------------------------------------------------
    keep(
        add_cylinder(
            "Waist",
            0.118,
            0.040,
            (0.0, 0.0, 0.778),
            dark,
            "mixamorig:Hips",
            vertices=48,
            bevel=0.004,
        )
    )
    keep(
        add_cylinder(
            "Pelvis",
            0.103,
            0.056,
            (0.0, 0.0, 0.742),
            tin,
            "mixamorig:Hips",
            vertices=48,
            bevel=0.018,
            bevel_segments=6,
            scale=(1.0, 0.80, 1.0),
        )
    )

    # -- neck / head -------------------------------------------------------
    keep(
        add_cylinder(
            "Neck",
            0.050,
            0.060,
            (0.0, 0.0, 1.270),
            dark,
            "mixamorig:Neck",
            vertices=48,
            bevel=0.002,
        )
    )
    # Head: a straight-sided tin can with a tight rounded lower edge, like the
    # reference.  The face is nearly cylindrical, not bucket-shaped.
    keep(
        add_lathe(
            "Head",
            [
                (0.1350, 1.525),
                (0.1350, 1.332),
                (0.1343, 1.319),
                (0.1318, 1.309),
                (0.1260, 1.302),
                (0.1150, 1.298),
                (0.0990, 1.296),
            ],
            tin,
            "mixamorig:Head",
            segments=96,
            smooth_angle=44.0,
        )
    )
    for side, sign in (("L", 1.0), ("R", -1.0)):
        keep(
            add_box(
                f"HeadSeam{side}",
                (0.002, 0.0022, HEAD_HEIGHT - 0.030),
                (sign * (HEAD_WIDTH * 0.5 + 0.0005), 0.0, HEAD_CENTER_Z),
                seam,
                "mixamorig:Head",
                bevel=0.0004,
                bevel_segments=1,
            )
        )
    for side, sign in (("L", 1.0), ("R", -1.0)):
        eye_surface_y = -math.sqrt(0.135**2 - 0.057**2)
        keep(
            add_sphere(
                f"Eye{side}",
                0.0205,
                (
                    sign * 0.0570,
                    eye_surface_y + 0.0030,
                    1.436,
                ),
                eye,
                "mixamorig:Head",
                scale=(1.0, 0.30, 1.15),
                segments=40,
                rings=20,
            )
        )

    # Nose: a small, soft tin cone between the eyes, pointing down and only
    # slightly forward, matching the reference.
    nose_base_y = -(0.135 - 0.002)
    nose_base_z = 1.426
    nose_radius = 0.020
    nose_segments = 48
    nose_verts: list[tuple[float, float, float]] = []
    for index in range(nose_segments):
        angle = 2.0 * math.pi * index / nose_segments
        nose_verts.append(
            (
                nose_radius * math.cos(angle),
                nose_base_y,
                nose_base_z + nose_radius * math.sin(angle),
            )
        )
    nose_verts.append((0.0, -0.159, 1.371))
    nose_apex = nose_segments
    nose_faces: list[tuple[int, ...]] = []
    for index in range(nose_segments):
        nxt = (index + 1) % nose_segments
        nose_faces.append((index, nxt, nose_apex))
        nose_faces.append((nose_apex + 1, index, nxt))
    nose_verts.append((0.0, nose_base_y, nose_base_z))
    nose_mesh = bpy.data.meshes.new("Nose")
    nose_mesh.from_pydata(nose_verts, [], nose_faces)
    nose_mesh.update()
    nose_obj = bpy.data.objects.new("Nose", nose_mesh)
    bpy.context.collection.objects.link(nose_obj)
    keep(
        _finish(
            nose_obj,
            tin,
            "mixamorig:Head",
            smooth=True,
            smooth_angle=40.0,
        )
    )

    # -- hat ---------------------------------------------------------------
    # Straight-sided cone, sloping brim skirt and tall spout, as measured on
    # the reference sheet.
    keep(
        add_lathe(
            "HatCone",
            [
                (0.124, 1.548),
                (0.030, 1.718),
            ],
            tin,
            "mixamorig:Head",
            segments=64,
        )
    )
    keep(
        add_torus(
            "HatBrim",
            0.135,
            0.0145,
            (0.0, 0.0, 1.535),
            tin,
            "mixamorig:Head",
            major_segments=80,
            minor_segments=18,
        )
    )
    keep(
        add_cylinder(
            "HatSpout",
            0.021,
            0.086,
            (0.0, 0.0, 1.760),
            tin,
            "mixamorig:Head",
            vertices=40,
            bevel=0.0015,
        )
    )
    keep(
        add_torus(
            "HatSpoutLip",
            0.021,
            0.0026,
            (0.0, 0.0, 1.801),
            tin,
            "mixamorig:Head",
            major_segments=40,
            minor_segments=10,
        )
    )
    keep(
        add_cylinder(
            "HatSpoutOpening",
            0.0175,
            0.0015,
            (0.0, 0.0, 1.800),
            dark,
            "mixamorig:Head",
            vertices=40,
            bevel=0.0,
        )
    )
    keep(
        add_torus(
            "HatHandle",
            0.044,
            0.0068,
            (0.137, 0.0, 1.596),
            tin,
            "mixamorig:Head",
            rotation=(math.pi * 0.5, 0.0, 0.0),
            major_segments=56,
            minor_segments=14,
        )
    )

    # -- shoulders / arms --------------------------------------------------
    arm_tilt = math.atan2(ELBOW_X - SHOULDER_X, SHOULDER_Z - ELBOW_Z)
    forearm_tilt = math.atan2(WRIST_X - ELBOW_X, ELBOW_Z - WRIST_Z)
    for side, sign in (("L", 1.0), ("R", -1.0)):
        shoulder_bone = f"mixamorig:{'Left' if sign > 0 else 'Right'}Shoulder"
        arm_bone = f"mixamorig:{'Left' if sign > 0 else 'Right'}Arm"
        forearm_bone = f"mixamorig:{'Left' if sign > 0 else 'Right'}ForeArm"
        hand_bone = f"mixamorig:{'Left' if sign > 0 else 'Right'}Hand"
        inward = -sign

        # Shoulder shell: a broad, flattened pauldron dome that laps over the
        # torso corner, with a rolled rim band around its open lower edge.
        keep(
            add_dome(
                f"ShoulderCap{side}",
                (0.072, 0.068, 0.086),
                (sign * 0.236, 0.0, 1.157),
                tin,
                shoulder_bone,
                segments=56,
                rings=28,
            )
        )
        keep(
            add_cylinder(
                f"ShoulderBase{side}",
                0.069,
                0.008,
                (sign * 0.236, 0.0, 1.157),
                tin,
                shoulder_bone,
                vertices=56,
                bevel=0.003,
            )
        )
        keep(
            add_torus(
                f"ShoulderRim{side}",
                0.070,
                0.0085,
                (sign * 0.236, 0.0, 1.153),
                tin,
                shoulder_bone,
                rotation=(0.0, sign * 0.26, 0.0),
                major_segments=56,
                minor_segments=14,
            )
        )
        keep(
            add_tapered_limb(
                f"UpperArm{side}",
                (sign * (SHOULDER_X + 0.007), 0.0, SHOULDER_Z - 0.040),
                (sign * (SHOULDER_X + 0.044), 0.0, ELBOW_Z + 0.019),
                0.045,
                0.041,
                tin,
                arm_bone,
            )
        )
        keep(
            add_cylinder(
                f"ElbowGap{side}",
                0.039,
                0.009,
                (sign * (ELBOW_X - 0.002), 0.0, ELBOW_Z + 0.014),
                dark,
                arm_bone,
                rotation=(0.0, -sign * arm_tilt, 0.0),
                vertices=40,
                bevel=0.001,
            )
        )
        keep(
            add_sphere(
                f"ElbowBall{side}",
                0.043,
                (sign * ELBOW_X, 0.0, ELBOW_Z),
                tin,
                forearm_bone,
                segments=40,
                rings=20,
            )
        )
        for cap_side, cap_sign in (("In", -1.0), ("Out", 1.0)):
            cap_x = sign * ELBOW_X + cap_sign * 0.041
            keep(
                add_cylinder(
                    f"ElbowDisc{side}{cap_side}",
                    0.027,
                    0.014,
                    (cap_x, 0.0, ELBOW_Z),
                    tin,
                    forearm_bone,
                    rotation=(0.0, math.pi * 0.5, 0.0),
                    vertices=32,
                    bevel=0.002,
                )
            )
            keep(
                add_torus(
                    f"ElbowDiscRim{side}{cap_side}",
                    0.025,
                    0.0020,
                    (cap_x + cap_sign * 0.007, 0.0, ELBOW_Z),
                    tin,
                    forearm_bone,
                    rotation=(0.0, math.pi * 0.5, 0.0),
                    major_segments=40,
                    minor_segments=10,
                )
            )
        keep(
            add_torus(
                f"ForearmCuff{side}",
                0.046,
                0.004,
                (sign * (ELBOW_X + 0.004), 0.0, ELBOW_Z - 0.038),
                tin,
                forearm_bone,
                rotation=(0.0, -sign * forearm_tilt, 0.0),
                major_segments=48,
                minor_segments=12,
            )
        )
        keep(
            add_tapered_limb(
                f"Forearm{side}",
                (sign * (ELBOW_X + 0.003), 0.0, ELBOW_Z - 0.026),
                (sign * (WRIST_X - 0.002), 0.0, WRIST_Z + 0.020),
                0.043,
                0.048,
                tin,
                forearm_bone,
            )
        )
        keep(
            add_cylinder(
                f"WristCuff{side}",
                0.049,
                0.018,
                (sign * WRIST_X, 0.0, WRIST_Z + 0.012),
                tin,
                forearm_bone,
                rotation=(0.0, -sign * forearm_tilt, 0.0),
                vertices=48,
                bevel=0.003,
            )
        )
        keep(
            add_torus(
                f"WristCuffRim{side}",
                0.0465,
                0.0026,
                (sign * WRIST_X, 0.0, WRIST_Z + 0.002),
                tin,
                forearm_bone,
                rotation=(0.0, -sign * forearm_tilt, 0.0),
                major_segments=48,
                minor_segments=12,
            )
        )
        keep(
            add_cylinder(
                f"WristGap{side}",
                0.041,
                0.010,
                (sign * (WRIST_X + 0.001), 0.0, WRIST_Z - 0.005),
                dark,
                hand_bone,
                rotation=(0.0, -sign * forearm_tilt, 0.0),
                vertices=32,
                bevel=0.001,
            )
        )
        # Mitten hand: a short wide palm that flows into a soft, rounded finger
        # mass, with a stubby thumb lobe on the inner side and a shallow
        # U-shaped notch between them.
        keep(
            add_tapered_box(
                f"Palm{side}",
                (0.100, 0.054),
                (0.096, 0.052),
                0.054,
                (sign * 0.320, -0.002, 0.586),
                tin,
                hand_bone,
                bevel=0.019,
                bevel_segments=7,
            )
        )
        keep(
            add_ellipse_loft(
                f"Fingers{side}",
                [
                    (0.588, sign * 0.331, -0.004, 0.044, 0.026),
                    (0.570, sign * 0.337, -0.004, 0.042, 0.026),
                    (0.550, sign * 0.341, -0.005, 0.039, 0.025),
                    (0.530, sign * 0.343, -0.006, 0.036, 0.024),
                    (0.510, sign * 0.343, -0.008, 0.033, 0.022),
                    (0.490, sign * 0.341, -0.010, 0.030, 0.020),
                    (0.474, sign * 0.338, -0.012, 0.027, 0.018),
                    (0.461, sign * 0.334, -0.014, 0.023, 0.016),
                    (0.450, sign * 0.330, -0.016, 0.019, 0.013),
                    (0.441, sign * 0.326, -0.017, 0.014, 0.010),
                    (0.434, sign * 0.323, -0.018, 0.008, 0.006),
                ],
                tin,
                hand_bone,
                segments=48,
                smooth_angle=60.0,
            )
        )
        keep(
            add_tapered_limb(
                f"Thumb{side}",
                (sign * 0.288, -0.020, 0.582),
                (sign * 0.272, -0.034, 0.496),
                0.022,
                0.017,
                tin,
                hand_bone,
                vertices=40,
                bevel=0.009,
                bevel_segments=6,
                smooth_angle=50.0,
            )
        )

    # -- hips / legs -------------------------------------------------------
    for side, sign in (("L", 1.0), ("R", -1.0)):
        upleg_bone = f"mixamorig:{'Left' if sign > 0 else 'Right'}UpLeg"
        leg_bone = f"mixamorig:{'Left' if sign > 0 else 'Right'}Leg"
        foot_bone = f"mixamorig:{'Left' if sign > 0 else 'Right'}Foot"

        keep(
            add_sphere(
                f"HipBall{side}",
                0.048,
                (sign * HIP_X, 0.0, HIP_Z),
                tin,
                upleg_bone,
                segments=40,
                rings=20,
            )
        )
        keep(
            add_cylinder(
                f"HipGap{side}",
                0.043,
                0.010,
                (sign * (HIP_X + 0.001), 0.0, HIP_Z - 0.030),
                dark,
                upleg_bone,
                vertices=40,
                bevel=0.001,
            )
        )
        keep(
            add_tapered_limb(
                f"Thigh{side}",
                (sign * (HIP_X + 0.002), 0.0, HIP_Z - 0.028),
                (sign * (KNEE_X - 0.002), 0.0, KNEE_Z + 0.034),
                0.051,
                0.047,
                tin,
                upleg_bone,
            )
        )
        keep(
            add_cylinder(
                f"KneeGap{side}",
                0.031,
                0.076,
                (sign * KNEE_X, 0.0, KNEE_Z),
                dark,
                leg_bone,
                vertices=40,
                bevel=0.001,
            )
        )
        keep(
            add_sphere(
                f"KneeBall{side}",
                0.040,
                (sign * KNEE_X, 0.0, KNEE_Z),
                tin,
                leg_bone,
                scale=(1.0, 1.0, 0.90),
                segments=40,
                rings=20,
            )
        )
        for cap_side, cap_sign in (("In", -1.0), ("Out", 1.0)):
            keep(
                add_sphere(
                    f"KneeCap{side}{cap_side}",
                    0.026,
                    (sign * KNEE_X + cap_sign * 0.047, 0.0, KNEE_Z),
                    tin,
                    leg_bone,
                    scale=(0.55, 1.0, 1.0),
                    segments=32,
                    rings=16,
                )
            )
        for collar, collar_sign in (("Top", 1.0), ("Bottom", -1.0)):
            keep(
                add_torus(
                    f"KneeCollar{collar}{side}",
                    0.039,
                    0.010,
                    (sign * KNEE_X, 0.0, KNEE_Z + collar_sign * 0.032),
                    tin,
                    leg_bone,
                    major_segments=48,
                    minor_segments=12,
                )
            )
        keep(
            add_tapered_limb(
                f"Shin{side}",
                (sign * (KNEE_X + 0.001), 0.0, KNEE_Z - 0.030),
                (sign * (ANKLE_X - 0.001), 0.0, ANKLE_Z + 0.002),
                0.048,
                0.066,
                tin,
                leg_bone,
            )
        )
        keep(
            add_torus(
                f"AnkleCuff{side}",
                0.061,
                0.005,
                (sign * ANKLE_X, 0.0, ANKLE_Z - 0.001),
                tin,
                leg_bone,
                major_segments=56,
                minor_segments=12,
            )
        )
        keep(
            add_cylinder(
                f"AnkleGap{side}",
                0.054,
                0.012,
                (sign * ANKLE_X, 0.0, ANKLE_Z - 0.008),
                dark,
                foot_bone,
                vertices=40,
                bevel=0.001,
            )
        )
        keep(
            add_tapered_limb(
                f"AnkleStem{side}",
                (sign * ANKLE_X, 0.0, ANKLE_Z + 0.006),
                (sign * ANKLE_X, 0.0, 0.098),
                0.050,
                0.046,
                tin,
                foot_bone,
                vertices=40,
                bevel=0.002,
            )
        )

        # Flat oversized clog: thin elliptical sole with a lip, and a lofted
        # upper that is tall at the ankle and low at the toe and heel.
        keep(
            add_cylinder(
                f"Sole{side}",
                1.0,
                0.012,
                (sign * SHOE_X, -0.056, 0.006),
                sole,
                foot_bone,
                vertices=64,
                bevel=0.004,
                bevel_segments=3,
                scale=(0.096, 0.161, 1.0),
            )
        )
        keep(
            add_cylinder(
                f"SoleLip{side}",
                1.0,
                0.014,
                (sign * SHOE_X, -0.056, 0.019),
                tin,
                foot_bone,
                vertices=64,
                bevel=0.003,
                bevel_segments=3,
                scale=(0.0975, 0.1625, 1.0),
            )
        )
        keep(
            add_shoe_upper(
                f"ShoeUpper{side}",
                [
                    (0.100, 0.047, 0.052),
                    (0.078, 0.068, 0.086),
                    (0.040, 0.081, 0.107),
                    (-0.010, 0.089, 0.111),
                    (-0.070, 0.091, 0.101),
                    (-0.125, 0.088, 0.088),
                    (-0.170, 0.082, 0.082),
                    (-0.200, 0.072, 0.066),
                    (-0.220, 0.056, 0.050),
                ],
                0.024,
                tin,
                foot_bone,
                x_offset=sign * SHOE_X,
            )
        )

    return parts


# ---------------------------------------------------------------------------
# Rig
# ---------------------------------------------------------------------------


def _add_bone(
    arm: bpy.types.Armature,
    name: str,
    head: tuple[float, float, float],
    tail: tuple[float, float, float],
    parent: str | None = None,
    *,
    connect: bool = False,
    roll_axis: tuple[float, float, float] | None = None,
    deform: bool = True,
) -> bpy.types.EditBone:
    bone = arm.edit_bones.new(name)
    bone.head = head
    bone.tail = tail
    bone.use_deform = deform
    if parent is not None:
        bone.parent = arm.edit_bones[parent]
        bone.use_connect = connect
    if roll_axis is not None:
        bone.align_roll(Vector(roll_axis))
    return bone


def build_rig(coll: bpy.types.Collection) -> bpy.types.Object:
    arm = bpy.data.armatures.new("TinMan_Rig")
    rig = bpy.data.objects.new("TinMan_Rig", arm)
    coll.objects.link(rig)
    rig.show_in_front = True
    rig.data.display_type = "OCTAHEDRAL"
    rig.hide_render = True
    rig["reference"] = "ref_image/image.png"
    rig["rest_pose"] = "arms down, matching the reference sheet"

    bpy.context.view_layer.objects.active = rig
    rig.select_set(True)
    bpy.ops.object.mode_set(mode="EDIT")

    forward = (0.0, -1.0, 0.0)
    up = (0.0, 0.0, 1.0)

    _add_bone(arm, "mixamorig:Hips", (0, 0, HIP_Z), (0, 0, SPINE_Z), roll_axis=forward)
    _add_bone(
        arm,
        "mixamorig:Spine",
        (0, 0, SPINE_Z),
        (0, 0, SPINE1_Z),
        "mixamorig:Hips",
        connect=True,
        roll_axis=forward,
    )
    _add_bone(
        arm,
        "mixamorig:Spine1",
        (0, 0, SPINE1_Z),
        (0, 0, SPINE2_Z),
        "mixamorig:Spine",
        connect=True,
        roll_axis=forward,
    )
    _add_bone(
        arm,
        "mixamorig:Spine2",
        (0, 0, SPINE2_Z),
        (0, 0, TORSO_TOP),
        "mixamorig:Spine1",
        connect=True,
        roll_axis=forward,
    )
    _add_bone(
        arm,
        "mixamorig:Neck",
        (0, 0, TORSO_TOP),
        (0, 0, HEAD_BOTTOM),
        "mixamorig:Spine2",
        connect=True,
        roll_axis=forward,
    )
    _add_bone(
        arm,
        "mixamorig:Head",
        (0, 0, HEAD_BOTTOM),
        (0, 0, HEAD_TOP),
        "mixamorig:Neck",
        connect=True,
        roll_axis=forward,
    )
    _add_bone(
        arm,
        "mixamorig:HeadTop_End",
        (0, 0, HEAD_TOP),
        (0, 0, 1.800),
        "mixamorig:Head",
        connect=True,
        roll_axis=forward,
        deform=False,
    )

    for side, sign in (("Left", 1.0), ("Right", -1.0)):
        _add_bone(
            arm,
            f"mixamorig:{side}Shoulder",
            (sign * 0.040, 0, 1.225),
            (sign * SHOULDER_X, 0, SHOULDER_Z),
            "mixamorig:Spine2",
            roll_axis=up,
        )
        _add_bone(
            arm,
            f"mixamorig:{side}Arm",
            (sign * SHOULDER_X, 0, SHOULDER_Z),
            (sign * ELBOW_X, 0, ELBOW_Z),
            f"mixamorig:{side}Shoulder",
            connect=True,
            roll_axis=(-sign, 0.0, 0.0),
        )
        _add_bone(
            arm,
            f"mixamorig:{side}ForeArm",
            (sign * ELBOW_X, 0, ELBOW_Z),
            (sign * WRIST_X, 0, WRIST_Z),
            f"mixamorig:{side}Arm",
            connect=True,
            roll_axis=(-sign, 0.0, 0.0),
        )
        _add_bone(
            arm,
            f"mixamorig:{side}Hand",
            (sign * WRIST_X, 0, WRIST_Z),
            (sign * 0.325, 0, 0.480),
            f"mixamorig:{side}ForeArm",
            connect=True,
            roll_axis=(-sign, 0.0, 0.0),
        )
        _add_bone(
            arm,
            f"mixamorig:{side}UpLeg",
            (sign * HIP_X, 0, HIP_Z),
            (sign * KNEE_X, 0, KNEE_Z),
            "mixamorig:Hips",
            roll_axis=forward,
        )
        _add_bone(
            arm,
            f"mixamorig:{side}Leg",
            (sign * KNEE_X, 0, KNEE_Z),
            (sign * ANKLE_X, 0, ANKLE_Z),
            f"mixamorig:{side}UpLeg",
            connect=True,
            roll_axis=forward,
        )
        _add_bone(
            arm,
            f"mixamorig:{side}Foot",
            (sign * ANKLE_X, 0, ANKLE_Z),
            (sign * SHOE_X, -0.115, 0.045),
            f"mixamorig:{side}Leg",
            connect=True,
            roll_axis=up,
        )
        _add_bone(
            arm,
            f"mixamorig:{side}ToeBase",
            (sign * SHOE_X, -0.115, 0.045),
            (sign * SHOE_X, -0.225, 0.045),
            f"mixamorig:{side}Foot",
            connect=True,
            roll_axis=up,
        )
        _add_bone(
            arm,
            f"mixamorig:{side}Toe_End",
            (sign * SHOE_X, -0.225, 0.045),
            (sign * SHOE_X, -0.262, 0.045),
            f"mixamorig:{side}ToeBase",
            connect=True,
            roll_axis=up,
            deform=False,
        )

    bpy.ops.object.mode_set(mode="OBJECT")
    return rig


def join_character(
    parts: list[bpy.types.Object], coll: bpy.types.Collection
) -> bpy.types.Object:
    bpy.ops.object.select_all(action="DESELECT")
    for obj in parts:
        obj.select_set(True)
    bpy.context.view_layer.objects.active = parts[0]
    bpy.ops.object.join()
    mesh_obj = bpy.context.object
    mesh_obj.name = "TinMan_Mesh"
    mesh_obj.data.name = "TinMan_Mesh"

    # De-duplicate material slots while preserving each polygon's material.
    old_materials = [
        mesh_obj.material_slots[p.material_index].material
        for p in mesh_obj.data.polygons
    ]
    unique: list[bpy.types.Material] = []
    indices: dict[bpy.types.Material, int] = {}
    for mat in old_materials:
        if mat not in indices:
            indices[mat] = len(unique)
            unique.append(mat)
    mesh_obj.data.materials.clear()
    for mat in unique:
        mesh_obj.data.materials.append(mat)
    for polygon, mat in zip(mesh_obj.data.polygons, old_materials):
        polygon.material_index = indices[mat]

    # All parts were created with applied transforms at the world origin.
    mesh_obj.location = (0.0, 0.0, 0.0)
    mesh_obj.rotation_euler = (0.0, 0.0, 0.0)
    mesh_obj.scale = (1.0, 1.0, 1.0)
    mesh_obj["asset"] = "Tin Man"
    mesh_obj["reference"] = "ref_image/image.png"
    mesh_obj["units"] = "metres, feet on z=0"
    return mesh_obj


def bind(mesh_obj: bpy.types.Object, rig: bpy.types.Object) -> None:
    mesh_obj.parent = rig
    mesh_obj.matrix_parent_inverse = rig.matrix_world.inverted()
    modifier = mesh_obj.modifiers.new("Armature", "ARMATURE")
    modifier.object = rig
    modifier.use_vertex_groups = True

    # Keep the rig from rendering and make the mesh easy to select.
    rig.hide_render = True
    mesh_obj.data.update()


def add_rest_animation(rig: bpy.types.Object, scene: bpy.types.Scene) -> None:
    """Give the asset a tiny static animation layer.

    The project's FBX reader only builds a clip when an animation layer is
    present, even for a mesh donor.  Keying the rest pose keeps the delivered
    character static while making it directly usable by ``dance_fbx``.
    """

    action = bpy.data.actions.new("TinMan_Rest")
    action.use_fake_user = True
    rig.animation_data_create()
    rig.animation_data.action = action
    scene.frame_start = 1
    scene.frame_end = 30
    scene.frame_set(1)

    for pose_bone in rig.pose.bones:
        pose_bone.rotation_mode = "QUATERNION"
        pose_bone.location = (0.0, 0.0, 0.0)
        pose_bone.rotation_quaternion = (1.0, 0.0, 0.0, 0.0)
        pose_bone.scale = (1.0, 1.0, 1.0)
        for frame in (1, 30):
            pose_bone.keyframe_insert(
                data_path="location", frame=frame, group=pose_bone.name
            )
            pose_bone.keyframe_insert(
                data_path="rotation_quaternion", frame=frame, group=pose_bone.name
            )
            pose_bone.keyframe_insert(
                data_path="scale", frame=frame, group=pose_bone.name
            )
    scene.frame_set(1)


# ---------------------------------------------------------------------------
# Studio / preview
# ---------------------------------------------------------------------------


def _studio_material() -> bpy.types.Material:
    mat = bpy.data.materials.get("TinMan_Studio")
    if mat is None:
        mat = bpy.data.materials.new("TinMan_Studio")
    mat.use_nodes = True
    bsdf = next(n for n in mat.node_tree.nodes if n.type == "BSDF_PRINCIPLED")
    bsdf.inputs["Base Color"].default_value = (0.550, 0.555, 0.570, 1.0)
    bsdf.inputs["Roughness"].default_value = 0.90
    bsdf.inputs["Metallic"].default_value = 0.0
    bsdf.inputs["Emission Color"].default_value = (0.550, 0.555, 0.570, 1.0)
    bsdf.inputs["Emission Strength"].default_value = 0.14
    return mat


def _add_cyclorama(coll: bpy.types.Collection, mat: bpy.types.Material) -> None:
    """Seamless floor-to-wall studio curve, extruded across X."""

    profile: list[tuple[float, float]] = [(-12.0, -0.002), (2.0, -0.002)]
    radius = 2.2
    for index in range(1, 17):
        t = (math.pi * 0.5) * index / 16.0
        profile.append(
            (
                2.0 + radius * math.sin(t),
                radius * (1.0 - math.cos(t)) - 0.002,
            )
        )
    profile.append((2.0 + radius, 6.0))

    xs = (-12.0, 12.0)
    verts = [(x, y, z) for x in xs for y, z in profile]
    count = len(profile)
    faces = []
    for side in range(len(xs) - 1):
        base = side * count
        nxt = (side + 1) * count
        for index in range(count - 1):
            faces.append(
                (
                    base + index,
                    nxt + index,
                    nxt + index + 1,
                    base + index + 1,
                )
            )

    mesh = bpy.data.meshes.new("Studio_Cyclorama")
    mesh.from_pydata(verts, [], faces)
    mesh.update()
    obj = bpy.data.objects.new("Studio_Cyclorama", mesh)
    coll.objects.link(obj)
    obj.data.materials.append(mat)
    _select_only(obj)
    bpy.ops.object.shade_smooth_by_angle(
        angle=math.radians(50.0), keep_sharp_edges=True
    )


def setup_studio(scene: bpy.types.Scene, coll: bpy.types.Collection) -> None:
    studio = _studio_material()
    _add_cyclorama(coll, studio)

    # World: soft grey studio.
    world = bpy.data.worlds.get("TinMan_World")
    if world is None:
        world = bpy.data.worlds.new("TinMan_World")
    world.use_nodes = True
    bg = next(n for n in world.node_tree.nodes if n.type == "BACKGROUND")
    bg.inputs["Color"].default_value = (0.600, 0.610, 0.630, 1.0)
    bg.inputs["Strength"].default_value = 0.10
    scene.world = world

    def area(
        name: str,
        location: tuple[float, float, float],
        energy: float,
        size: float,
        color: tuple[float, float, float],
    ) -> None:
        data = bpy.data.lights.new(name, "AREA")
        data.energy = energy
        data.shape = "DISK"
        data.size = size
        data.color = color
        obj = bpy.data.objects.new(name, data)
        coll.objects.link(obj)
        obj.location = location
        direction = Vector((0.0, 0.0, 0.95)) - Vector(location)
        obj.rotation_euler = direction.to_track_quat("-Z", "Y").to_euler()

    area("Key", (3.4, -3.2, 2.5), 820.0, 3.2, (1.0, 0.96, 0.90))
    area("Fill", (-4.2, -1.2, 2.0), 230.0, 5.0, (0.88, 0.94, 1.0))
    area("Rim", (0.8, 3.0, 3.8), 250.0, 3.0, (1.0, 1.0, 1.0))
    area("Top", (0.0, 0.2, 5.5), 45.0, 4.0, (1.0, 1.0, 1.0))

    # Camera and target.
    target = bpy.data.objects.new("Camera_Target", None)
    coll.objects.link(target)
    target.location = (0.0, 0.0, 0.92)

    cam_data = bpy.data.cameras.new("TinMan_Camera")
    cam_data.lens = 75.0
    cam_data.sensor_width = 36.0
    cam = bpy.data.objects.new("TinMan_Camera", cam_data)
    coll.objects.link(cam)
    cam.location = (-2.5, -3.5, 1.60)
    track = cam.constraints.new("TRACK_TO")
    track.target = target
    track.track_axis = "TRACK_NEGATIVE_Z"
    track.up_axis = "UP_Y"
    scene.camera = cam

    # Render settings.
    scene.render.engine = "BLENDER_EEVEE"
    scene.render.resolution_x = 800
    scene.render.resolution_y = 1000
    scene.render.resolution_percentage = 100
    scene.render.image_settings.file_format = "PNG"
    scene.render.film_transparent = False
    scene.render.filepath = str(OUT_DIR / "preview_three_quarter.png")
    try:
        scene.eevee.taa_render_samples = 64
    except AttributeError:
        pass
    try:
        scene.eevee.use_raytracing = True
    except AttributeError:
        pass
    scene.view_settings.view_transform = "AgX"
    scene.view_settings.look = "AgX - Medium High Contrast"
    scene.view_settings.exposure = 0.0


def render_preview(scene: bpy.types.Scene, camera: bpy.types.Object, path: Path) -> None:
    scene.camera = camera
    scene.render.filepath = str(path)
    bpy.ops.render.render(write_still=True)


# ---------------------------------------------------------------------------
# Export
# ---------------------------------------------------------------------------


def _duplicate_scaled_for_export(
    mesh_obj: bpy.types.Object, rig: bpy.types.Object
) -> tuple[bpy.types.Object, bpy.types.Object]:
    """Make a centimetre-scale, Y-up copy that matches the bundled Mixamo assets.

    The working scene is in metres for the previews.  Mixamo's FBX files store
    a 180 cm character with bone translations around 70 cm and no object-level
    scale.  Scaling the copy and applying the transform gives the project's
    FBX reader the same units as its existing skinned donor.

    The copy is also rotated -90 degrees around X and baked.  This converts the
    Blender Z-up mesh and rest skeleton to FBX Y-up data with identity object
    rotations, which is what ``dance_fbx`` expects when it combines the mesh
    with retargeted bone matrices.
    """

    bpy.ops.object.select_all(action="DESELECT")
    mesh_obj.select_set(True)
    rig.select_set(True)
    bpy.context.view_layer.objects.active = rig
    bpy.ops.object.duplicate()
    duplicates = list(bpy.context.selected_objects)
    dup_mesh = next(obj for obj in duplicates if obj.type == "MESH")
    dup_rig = next(obj for obj in duplicates if obj.type == "ARMATURE")

    # Unparent before scaling so the child does not inherit the rig scale twice.
    world = dup_mesh.matrix_world.copy()
    dup_mesh.parent = None
    dup_mesh.matrix_world = world

    for obj in (dup_mesh, dup_rig):
        obj.scale = tuple(value * 100.0 for value in obj.scale)
        obj.location = tuple(value * 100.0 for value in obj.location)
    bpy.context.view_layer.update()

    bpy.ops.object.select_all(action="DESELECT")
    dup_mesh.select_set(True)
    dup_rig.select_set(True)
    bpy.context.view_layer.objects.active = dup_rig
    bpy.ops.object.transform_apply(location=True, rotation=True, scale=True)

    # Bake the Blender Z-up to FBX Y-up conversion into the mesh and skeleton.
    for obj in (dup_mesh, dup_rig):
        obj.rotation_euler = (math.radians(-90.0), 0.0, 0.0)
    bpy.context.view_layer.update()

    bpy.ops.object.select_all(action="DESELECT")
    dup_mesh.select_set(True)
    dup_rig.select_set(True)
    bpy.context.view_layer.objects.active = dup_rig
    bpy.ops.object.transform_apply(location=True, rotation=True, scale=True)

    for modifier in dup_mesh.modifiers:
        if modifier.type == "ARMATURE":
            modifier.object = dup_rig
    dup_mesh.parent = dup_rig
    dup_mesh.matrix_parent_inverse = dup_rig.matrix_world.inverted()
    bpy.context.view_layer.update()
    return dup_mesh, dup_rig


def _patch_fbx_y_up_metadata() -> None:
    """Relabel the exported Y-up data as Y-up.

    The exporter can either leave the baked Y-up data untouched (when told the
    scene is Z-up) or insert a model-level -90 degree rotation.  The first
    option keeps ``dance_fbx``'s skinning and retargeting correct; the second
    double-rotates the mesh.  We take the first option and fix the metadata so
    Blender's importer still applies the standard Y-up to Z-up conversion.

    FBX stores property values at fixed offsets in its binary node tree, so
    these integer updates do not change any node lengths.
    """

    data = bytearray(FBX_PATH.read_bytes())
    expected = {
        "UpAxis": 1,
        "UpAxisSign": 1,
        "FrontAxis": 2,
        "FrontAxisSign": 1,
        "CoordAxis": 0,
        "CoordAxisSign": 1,
        "OriginalUpAxis": 1,
        "OriginalUpAxisSign": 1,
    }
    for name, value in expected.items():
        key = struct.pack("<I", len(name)) + name.encode("ascii")
        start = 0
        while True:
            index = data.find(key, start)
            if index < 0:
                raise RuntimeError(f"FBX GlobalSettings is missing {name!r}")
            position = index + len(key)
            valid = True
            for _ in range(3):
                if data[position : position + 1] != b"S":
                    valid = False
                    break
                length = struct.unpack_from("<I", data, position + 1)[0]
                position += 5 + length
            if valid and data[position : position + 1] == b"I":
                struct.pack_into("<i", data, position + 1, value)
                break
            start = index + 1
    FBX_PATH.write_bytes(data)


def export_fbx(mesh_obj: bpy.types.Object, rig: bpy.types.Object) -> None:
    FBX_PATH.parent.mkdir(parents=True, exist_ok=True)
    original_mesh_name = mesh_obj.name
    original_rig_name = rig.name
    original_mesh_data = mesh_obj.data.name
    original_rig_data = rig.data.name
    original_unit_scale = bpy.context.scene.unit_settings.scale_length
    dup_mesh: bpy.types.Object | None = None
    dup_rig: bpy.types.Object | None = None
    try:
        dup_mesh, dup_rig = _duplicate_scaled_for_export(mesh_obj, rig)

        # Export the copies under the clean asset names.
        mesh_obj.name = original_mesh_name + "_Source"
        rig.name = original_rig_name + "_Source"
        mesh_obj.data.name = original_mesh_data + "_Source"
        rig.data.name = original_rig_data + "_Source"
        dup_mesh.name = original_mesh_name
        dup_rig.name = original_rig_name
        dup_mesh.data.name = original_mesh_data
        dup_rig.data.name = original_rig_data

        # Centimetre scene units make the exporter write Mixamo's
        # ``UnitScaleFactor = 1`` while keeping the 180-unit body.
        bpy.context.scene.unit_settings.scale_length = 0.01
        bpy.ops.object.select_all(action="DESELECT")
        dup_mesh.select_set(True)
        dup_rig.select_set(True)
        bpy.context.view_layer.objects.active = dup_rig
        bpy.ops.export_scene.fbx(
            filepath=str(FBX_PATH),
            use_selection=True,
            object_types={"ARMATURE", "MESH"},
            global_scale=1.0,
            apply_unit_scale=True,
            apply_scale_options="FBX_SCALE_NONE",
            # The duplicate is already baked to Y-up; tell the exporter not to
            # add another axis conversion.  The metadata is corrected below.
            axis_forward="Y",
            axis_up="Z",
            add_leaf_bones=False,
            bake_anim=True,
            bake_anim_use_all_bones=True,
            bake_anim_use_nla_strips=False,
            bake_anim_use_all_actions=False,
            bake_anim_force_startend_keying=True,
            bake_anim_simplify_factor=0.0,
            bake_anim_step=1.0,
            mesh_smooth_type="SMOOTH_GROUP",
            use_mesh_modifiers=True,
            use_armature_deform_only=False,
            path_mode="AUTO",
            embed_textures=False,
        )
        _patch_fbx_y_up_metadata()
    finally:
        bpy.context.scene.unit_settings.scale_length = original_unit_scale
        if dup_mesh is not None:
            bpy.data.objects.remove(dup_mesh, do_unlink=True)
        if dup_rig is not None:
            bpy.data.objects.remove(dup_rig, do_unlink=True)
        mesh_obj.name = original_mesh_name
        rig.name = original_rig_name
        mesh_obj.data.name = original_mesh_data
        rig.data.name = original_rig_data
        bpy.context.view_layer.objects.active = rig
        rig.select_set(True)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    _remove_old_scene()
    scene = _new_scene()

    coll = bpy.data.collections.new("TinMan")
    scene.collection.children.link(coll)
    layer = bpy.context.view_layer.layer_collection.children[coll.name]
    bpy.context.view_layer.active_layer_collection = layer

    mats = _make_materials()
    parts = build_character(coll, mats)
    mesh_obj = join_character(parts, coll)

    # Move the mesh/rig work into the character collection.
    rig = build_rig(coll)
    bind(mesh_obj, rig)
    add_rest_animation(rig, scene)

    studio_coll = bpy.data.collections.new("Studio")
    scene.collection.children.link(studio_coll)
    bpy.context.view_layer.active_layer_collection = (
        bpy.context.view_layer.layer_collection.children[studio_coll.name]
    )
    setup_studio(scene, studio_coll)

    # Front camera for the reference-style comparison.
    front_data = bpy.data.cameras.new("Front_Camera")
    front_data.lens = 75.0
    front_data.sensor_width = 36.0
    front_cam = bpy.data.objects.new("Front_Camera", front_data)
    studio_coll.objects.link(front_cam)
    front_cam.location = (0.0, -4.2, 0.95)
    track = front_cam.constraints.new("TRACK_TO")
    track.target = bpy.data.objects["Camera_Target"]
    track.track_axis = "TRACK_NEGATIVE_Z"
    track.up_axis = "UP_Y"

    # Side camera for checking depth and the reference's profile silhouette.
    side_data = bpy.data.cameras.new("Side_Camera")
    side_data.lens = 75.0
    side_data.sensor_width = 36.0
    side_cam = bpy.data.objects.new("Side_Camera", side_data)
    studio_coll.objects.link(side_cam)
    side_cam.location = (4.2, 0.0, 0.95)
    side_track = side_cam.constraints.new("TRACK_TO")
    side_track.target = bpy.data.objects["Camera_Target"]
    side_track.track_axis = "TRACK_NEGATIVE_Z"
    side_track.up_axis = "UP_Y"

    # Save a copy of the working file (does not repoint the live session).
    bpy.ops.wm.save_as_mainfile(filepath=str(BLEND_PATH), copy=True)

    export_fbx(mesh_obj, rig)
    render_preview(scene, front_cam, OUT_DIR / "preview_front.png")
    render_preview(scene, side_cam, OUT_DIR / "preview_side.png")
    render_preview(
        scene,
        bpy.data.objects["TinMan_Camera"],
        OUT_DIR / "preview_three_quarter.png",
    )

    bpy.ops.wm.save_as_mainfile(filepath=str(BLEND_PATH), copy=True)

    bounds = [mesh_obj.matrix_world @ Vector(corner) for corner in mesh_obj.bound_box]
    mins = Vector((min(v.x for v in bounds), min(v.y for v in bounds), min(v.z for v in bounds)))
    maxs = Vector((max(v.x for v in bounds), max(v.y for v in bounds), max(v.z for v in bounds)))
    print("Tin Man built")
    print(f"  vertices : {len(mesh_obj.data.vertices)}")
    print(f"  polygons : {len(mesh_obj.data.polygons)}")
    print(f"  bones    : {len(rig.data.bones)}")
    print(f"  materials: {len(mesh_obj.data.materials)}")
    print(
        "  bounds   : "
        f"({mins.x:.3f}, {mins.y:.3f}, {mins.z:.3f}) .. "
        f"({maxs.x:.3f}, {maxs.y:.3f}, {maxs.z:.3f})"
    )
    print(f"  blend    : {BLEND_PATH}")
    print(f"  fbx      : {FBX_PATH}")
    print(f"  previews : {OUT_DIR / 'preview_front.png'}")
    print(f"             {OUT_DIR / 'preview_side.png'}")
    print(f"             {OUT_DIR / 'preview_three_quarter.png'}")


if __name__ == "__main__":
    main()
