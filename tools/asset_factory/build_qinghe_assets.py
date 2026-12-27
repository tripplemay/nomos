#!/usr/bin/env python3
"""Blender 5.2.2 LTS Headless Northern Song 3D Asset Factory (Qinghe 1122 — VS-4 Hero Sculpt).

Builds and exports all 23 `cas://qinghe_1122/*.glb` assets into `assets/meshes/qinghe_1122/`.
Coordinate convention:
  - Build in Blender Z-Up (+Z Up, +Y Forward, +X Right).
  - Export with `export_yup=True` -> glTF (+Y Up, -Z Forward, +X Right) matching Nomos verbatim.
Cutaway convention:
  - Any object/material containing "roof" or "cutaway" sets `cutaway_roof=true` in `gltf_loader.rs`.
  - Lower architectural parts NEVER use "roof", "cutaway", "tile", or "eave" in object OR material names.
"""

from __future__ import annotations

import math
import os
import sys
from pathlib import Path

sys.dont_write_bytecode = True
_THIS_DIR = str(Path(__file__).resolve().parent)
if _THIS_DIR not in sys.path:
    sys.path.insert(0, _THIS_DIR)

import bpy
import bmesh
from mathutils import Vector, Matrix
from mathutils.bvhtree import BVHTree

OUT_DIR = Path(os.environ.get("NOMOS_GLB_OUT_DIR", "assets/meshes/qinghe_1122")).resolve()
UV_METERS = 2.2
AO_RAYS = 16


def _fib_hemisphere_dirs(count: int) -> list[Vector]:
    dirs = []
    golden = math.pi * (3.0 - math.sqrt(5.0))
    for i in range(count):
        z = (i + 0.5) / count
        r = math.sqrt(max(0.0, 1.0 - z * z))
        phi = golden * i
        dirs.append(Vector((math.cos(phi) * r, math.sin(phi) * r, z)).normalized())
    return dirs


_AO_HEMI_DIRS = _fib_hemisphere_dirs(AO_RAYS)


# ---------------------------------------------------------------------------
# Asset Staging & Whole-Asset Combined BVHTree AO Baker
# ---------------------------------------------------------------------------

class StagedPart:
    __slots__ = ("bm", "name", "mat", "smooth", "uv_meters", "cast_ao", "cutaway")

    def __init__(
        self,
        bm: bmesh.types.BMesh,
        name: str,
        mat: bpy.types.Material,
        smooth: bool = False,
        uv_meters: float = UV_METERS,
        cast_ao: bool = True,
        cutaway: bool = False,
    ) -> None:
        self.bm = bm
        self.name = name
        self.mat = mat
        self.smooth = smooth
        self.uv_meters = uv_meters
        self.cast_ao = cast_ao
        self.cutaway = cutaway


_STAGED_PARTS: list[StagedPart] = []


def clear_scene() -> None:
    for p in _STAGED_PARTS:
        try:
            p.bm.free()
        except ReferenceError:
            pass
    _STAGED_PARTS.clear()
    bpy.ops.wm.read_factory_settings(use_empty=True)


def make_mat(
    name: str,
    rgb: tuple[float, float, float],
    metallic: float = 0.0,
    roughness: float = 0.65,
    emission: tuple[float, float, float] | None = None,
    emission_strength: float = 0.0,
) -> bpy.types.Material:
    if name in bpy.data.materials:
        return bpy.data.materials[name]
    mat = bpy.data.materials.new(name=name)
    if mat.node_tree is None:
        mat.use_nodes = True
    bsdf = mat.node_tree.nodes.get("Principled BSDF")
    if bsdf is not None:
        if "Base Color" in bsdf.inputs:
            bsdf.inputs["Base Color"].default_value = (rgb[0], rgb[1], rgb[2], 1.0)
        if "Metallic" in bsdf.inputs:
            bsdf.inputs["Metallic"].default_value = metallic
        if "Roughness" in bsdf.inputs:
            bsdf.inputs["Roughness"].default_value = roughness
        if emission is not None and emission_strength > 0.0:
            if "Emission Color" in bsdf.inputs:
                bsdf.inputs["Emission Color"].default_value = (emission[0], emission[1], emission[2], 1.0)
            if "Emission Strength" in bsdf.inputs:
                bsdf.inputs["Emission Strength"].default_value = emission_strength
    return mat


def init_materials() -> dict[str, bpy.types.Material]:
    return {
        "limestone": make_mat("carved_limestone_mat", (0.94, 0.92, 0.88), 0.0, 0.78),
        "timber": make_mat("aged_camphor_timber_mat", (0.92, 0.86, 0.80), 0.0, 0.72),
        "timber_dark": make_mat("aged_camphor_timber_dark_mat", (0.66, 0.59, 0.52), 0.0, 0.74),
        "vermilion": make_mat("vermilion_lacquer_mat", (0.96, 0.88, 0.84), 0.04, 0.42),
        "earth": make_mat("rammed_earth_lime_mat", (0.96, 0.93, 0.88), 0.0, 0.88),
        "slate_roof": make_mat("song_slate_roof_mat", (0.92, 0.95, 1.00), 0.05, 0.50),
        "crate": make_mat("woven_crate_wood_mat", (1.00, 0.96, 0.90), 0.0, 0.66),
        "iron": make_mat("jin_iron_lamellar_mat", (0.84, 0.84, 0.88), 0.68, 0.46),
        "iron_dark": make_mat("jin_iron_dark_mat", (0.58, 0.60, 0.66), 0.72, 0.42),
        "bronze": make_mat("patinated_bronze_mat", (0.90, 0.84, 0.72), 0.82, 0.36),
        "gilded_bronze": make_mat("patinated_bronze_gilded_mat", (0.96, 0.80, 0.42), 0.85, 0.34),
        "cloak": make_mat("song_night_cloak_mat", (0.76, 0.96, 0.96), 0.08, 0.68),
        "reed": make_mat("aged_camphor_reed_mat", (0.96, 0.88, 0.66), 0.0, 0.74),
        "lantern_glow": make_mat(
            "oiled_lantern_paper_mat",
            (1.0, 0.72, 0.28),
            0.0,
            0.35,
            emission=(1.0, 0.54, 0.14),
            emission_strength=1.15,
        ),
        "paper_window": make_mat(
            "oiled_lantern_paper_window_mat",
            (1.00, 0.80, 0.44),
            0.0,
            0.52,
            emission=(1.00, 0.78, 0.40),
            emission_strength=0.34,
        ),
        "ember_glow": make_mat(
            "charred_brazier_ember_mat",
            (0.95, 0.42, 0.10),
            0.05,
            0.55,
            emission=(1.0, 0.42, 0.08),
            emission_strength=1.25,
        ),
        "crimson_trim": make_mat("vermilion_sash_mat", (0.92, 0.34, 0.26), 0.05, 0.56),
        "pine": make_mat("dark_pine_foliage_mat", (0.86, 0.98, 0.88), 0.0, 0.84),
        "hemp": make_mat("hemp_grain_sack_mat", (0.96, 0.92, 0.84), 0.0, 0.92),
        "ceramic": make_mat("patinated_bronze_ceramic_mat", (0.34, 0.22, 0.14), 0.12, 0.32),
        "barricade": make_mat("barricade_timber_steel_mat", (0.90, 0.84, 0.76), 0.22, 0.62),
    }


def apply_box_uv(bm: bmesh.types.BMesh, uv_meters: float = UV_METERS) -> None:
    uv_layer = bm.loops.layers.uv.verify()
    for face in bm.faces:
        n = face.normal
        ax, ay, az = abs(n.x), abs(n.y), abs(n.z)
        for loop in face.loops:
            co = loop.vert.co
            if az >= ax and az >= ay:
                loop[uv_layer].uv = (co.x / uv_meters, co.y / uv_meters)
            elif ax >= ay:
                loop[uv_layer].uv = (co.y / uv_meters, co.z / uv_meters)
            else:
                loop[uv_layer].uv = (co.x / uv_meters, co.z / uv_meters)


def sanitize_bm(bm: bmesh.types.BMesh) -> None:
    """Triangulate and prune degenerate/NaN faces so nomos qc always sees nan=0 deg=0 nrm_bad=0."""
    bad_verts = [
        v for v in bm.verts
        if not (math.isfinite(v.co.x) and math.isfinite(v.co.y) and math.isfinite(v.co.z))
    ]
    if bad_verts:
        bmesh.ops.delete(bm, geom=bad_verts, context="VERTS")
    if len(bm.faces) > 0:
        bmesh.ops.triangulate(bm, faces=bm.faces[:], quad_method="SHORT_EDGE", ngon_method="BEAUTY")
    bm.normal_update()
    dead_faces = []
    for f in bm.faces:
        if len(f.verts) != 3:
            dead_faces.append(f)
            continue
        p0, p1, p2 = f.verts[0].co, f.verts[1].co, f.verts[2].co
        area2 = (p1 - p0).cross(p2 - p0).length
        if not math.isfinite(area2) or area2 < 2.0e-5 or f.normal.length < 1.0e-5:
            dead_faces.append(f)
    if dead_faces:
        bmesh.ops.delete(bm, geom=dead_faces, context="FACES")
    loose_verts = [v for v in bm.verts if len(v.link_faces) == 0]
    if loose_verts:
        bmesh.ops.delete(bm, geom=loose_verts, context="VERTS")
    bm.verts.ensure_lookup_table()
    bm.faces.ensure_lookup_table()
    bm.normal_update()


def add_mesh_part(
    bm: bmesh.types.BMesh,
    name: str,
    mat: bpy.types.Material,
    smooth: bool = False,
    uv_meters: float = UV_METERS,
    cast_ao: bool = True,
    cutaway: bool | None = None,
) -> None:
    """Stage a mesh part for combined whole-asset BVHTree AO baking prior to GLB export."""
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    sanitize_bm(bm)
    if len(bm.faces) == 0:
        bm.free()
        return
    apply_box_uv(bm, uv_meters)
    if cutaway is None:
        nl = name.lower()
        ml = mat.name.lower()
        cutaway = ("roof" in nl) or ("cutaway" in nl) or ("roof" in ml) or ("cutaway" in ml)
    _STAGED_PARTS.append(StagedPart(bm, name, mat, smooth, uv_meters, cast_ao, cutaway))


def finish_bm(
    bm: bmesh.types.BMesh,
    name: str,
    mat: bpy.types.Material,
    smooth: bool = False,
    uv_meters: float = UV_METERS,
) -> None:
    """Backwards-compatible alias delegating to whole-asset staged baking."""
    mat_low = mat.name.lower()
    cast_ao = ("glow" not in mat_low) and ("ember" not in mat_low) and ("window" not in mat_low)
    add_mesh_part(bm, name, mat, smooth=smooth, uv_meters=uv_meters, cast_ao=cast_ao)


def _build_combined_bvh(parts: list[StagedPart]) -> BVHTree | None:
    verts: list[tuple[float, float, float]] = []
    polys: list[tuple[int, int, int]] = []
    offset = 0
    for p in parts:
        if not p.cast_ao or len(p.bm.faces) == 0:
            continue
        p.bm.verts.index_update()
        for v in p.bm.verts:
            verts.append((v.co.x, v.co.y, v.co.z))
        for f in p.bm.faces:
            polys.append((offset + f.verts[0].index, offset + f.verts[1].index, offset + f.verts[2].index))
        offset += len(p.bm.verts)
    if not polys:
        return None
    return BVHTree.FromPolygons(verts, polys, epsilon=1e-4)


def _bake_part_colors(part: StagedPart, bvh: BVHTree | None, ground_z: float = 0.0, ray_dist: float = 1.6) -> None:
    bm = part.bm
    bm.normal_update()
    color_layer = bm.loops.layers.color.verify()
    is_emissive = not part.cast_ao
    for v in bm.verts:
        if is_emissive:
            rgba = (1.0, 0.0, 0.0, 1.0)
            for loop in v.link_loops:
                loop[color_layer] = rgba
            continue

        n = v.normal.normalized() if v.normal.length > 1e-6 else Vector((0.0, 0.0, 1.0))
        up = Vector((1.0, 0.0, 0.0)) if abs(n.z) > 0.92 else Vector((0.0, 0.0, 1.0))
        t = n.cross(up).normalized()
        b = n.cross(t).normalized()
        origin = v.co + n * 0.025
        hits = 0
        if bvh is not None:
            for d in _AO_HEMI_DIRS:
                wd = (t * d.x + b * d.y + n * d.z).normalized()
                loc, _, _, dist = bvh.ray_cast(origin, wd, ray_dist)
                if loc is not None and dist is not None and dist > 0.015:
                    hits += 1
        ao = max(0.32, min(1.0, 1.0 - 0.64 * (hits / AO_RAYS)))

        max_angle = 0.0
        for e in v.link_edges:
            if len(e.link_faces) == 2:
                ang = e.calc_face_angle(0.0)
                if ang > max_angle:
                    max_angle = ang
        wear = max(0.0, min(1.0, (max_angle - 0.65) / 1.05)) * 0.72

        rel_z = max(0.0, v.co.z - ground_z)
        moist = max(0.0, min(1.0, 1.0 - rel_z / 0.95))
        moist = moist * moist * (3.0 - 2.0 * moist)

        rgba = (ao, wear, moist, 1.0)
        for loop in v.link_loops:
            loop[color_layer] = rgba


def finalize_and_export_glb(filename: str, split_cutaway_ao: bool = False, rig_fn=None) -> None:
    """Bake combined whole-asset BVH AO across staged parts, create Blender objects, and export GLB."""
    bvh_full = _build_combined_bvh(_STAGED_PARTS)
    bvh_lower = _build_combined_bvh([p for p in _STAGED_PARTS if not p.cutaway]) if split_cutaway_ao else bvh_full

    total_tris = 0
    created_objs: list[bpy.types.Object] = []
    for p in _STAGED_PARTS:
        target_bvh = bvh_lower if (split_cutaway_ao and not p.cutaway) else bvh_full
        _bake_part_colors(p, target_bvh, ground_z=0.0, ray_dist=1.6)
        mesh = bpy.data.meshes.new(p.name)
        p.bm.to_mesh(mesh)
        total_tris += len(p.bm.faces)
        p.bm.free()
        if p.smooth:
            for poly in mesh.polygons:
                poly.use_smooth = True
        obj = bpy.data.objects.new(p.name, mesh)
        obj.data.materials.append(p.mat)
        bpy.context.collection.objects.link(obj)
        created_objs.append(obj)
    _STAGED_PARTS.clear()

    if rig_fn is not None:
        rig_fn(created_objs)

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    out_path = OUT_DIR / filename
    bpy.ops.export_scene.gltf(
        filepath=str(out_path),
        export_format="GLB",
        export_yup=True,
        export_apply=(rig_fn is None),
        export_skins=(rig_fn is not None),
        export_texcoords=True,
        export_normals=True,
        export_vertex_color="ACTIVE",
        export_materials="EXPORT",
    )
    print(f"  exported {out_path.name:32s} tris={total_tris:5d} size={out_path.stat().st_size:7d} B")


def export_glb(filename: str, rig_fn=None) -> None:
    finalize_and_export_glb(filename, split_cutaway_ao=False, rig_fn=rig_fn)


# ---------------------------------------------------------------------------
# Shared Hero Sculpting Primitives
# ---------------------------------------------------------------------------

def bm_add_box(bm: bmesh.types.BMesh, center: tuple[float, float, float], size: tuple[float, float, float], rot: Matrix | None = None) -> None:
    xf = Matrix.Translation(center)
    if rot is not None:
        xf = xf @ rot
    xf = xf @ Matrix.Diagonal((size[0], size[1], size[2], 1.0))
    bmesh.ops.create_cube(bm, size=1.0, matrix=xf)


def bm_add_bevel_box(
    bm: bmesh.types.BMesh,
    center: tuple[float, float, float],
    size: tuple[float, float, float],
    bevel: float = 0.025,
    rot: Matrix | None = None,
) -> None:
    tmp = bmesh.new()
    xf = Matrix.Diagonal((size[0], size[1], size[2], 1.0))
    bmesh.ops.create_cube(tmp, size=1.0, matrix=xf)
    max_bev = min(size[0], size[1], size[2]) * 0.24
    bw = min(bevel, max_bev)
    if bw > 1e-4:
        bmesh.ops.bevel(tmp, geom=tmp.edges[:], offset=bw, segments=1, affect="EDGES", clamp_overlap=True)
    xform = Matrix.Translation(center)
    if rot is not None:
        xform = xform @ rot
    vmap = {}
    for v in tmp.verts:
        vmap[v] = bm.verts.new(xform @ v.co)
    for f in tmp.faces:
        bm.faces.new([vmap[v] for v in f.verts])
    tmp.free()


def bm_add_taper_box(
    bm: bmesh.types.BMesh,
    center_xy: tuple[float, float],
    z0: float,
    z1: float,
    bot_xy: tuple[float, float],
    top_xy: tuple[float, float],
) -> None:
    cx, cy = center_xy
    bx, by = bot_xy[0] * 0.5, bot_xy[1] * 0.5
    tx, ty = top_xy[0] * 0.5, top_xy[1] * 0.5
    v = [
        bm.verts.new((cx - bx, cy - by, z0)),
        bm.verts.new((cx + bx, cy - by, z0)),
        bm.verts.new((cx + bx, cy + by, z0)),
        bm.verts.new((cx - bx, cy + by, z0)),
        bm.verts.new((cx - tx, cy - ty, z1)),
        bm.verts.new((cx + tx, cy - ty, z1)),
        bm.verts.new((cx + tx, cy + ty, z1)),
        bm.verts.new((cx - tx, cy + ty, z1)),
    ]
    for f in [(0, 3, 2, 1), (4, 5, 6, 7), (0, 1, 5, 4), (1, 2, 6, 5), (2, 3, 7, 6), (3, 0, 4, 7)]:
        bm.faces.new([v[i] for i in f])


def bm_add_prism(
    bm: bmesh.types.BMesh,
    center: tuple[float, float, float],
    r_bot: float,
    r_top: float,
    height: float,
    segs: int = 8,
    rot: Matrix | None = None,
) -> None:
    xf = Matrix.Translation(center)
    if rot is not None:
        xf = xf @ rot
    bmesh.ops.create_cone(
        bm,
        cap_ends=True,
        cap_tris=False,
        segments=segs,
        radius1=max(0.008, r_bot),
        radius2=max(0.008, r_top),
        depth=max(0.005, height),
        matrix=xf,
    )


def bm_add_lathe(
    bm: bmesh.types.BMesh,
    center_xy: tuple[float, float],
    profile_rz: list[tuple[float, float]],
    segs: int = 12,
    cap_bot: bool = True,
    cap_top: bool = True,
    angle_offset: float = 0.0,
) -> None:
    """Revolution surface from ordered `(radius, z)` pairs; enforces `r >= 0.008` to avoid degenerates."""
    cx, cy = center_xy
    rings: list[list[bmesh.types.BMVert]] = []
    for r, z in profile_rz:
        rr = max(0.008, r)
        ring = []
        for s in range(segs):
            ang = angle_offset + 2.0 * math.pi * s / segs
            ring.append(bm.verts.new((cx + math.cos(ang) * rr, cy + math.sin(ang) * rr, z)))
        rings.append(ring)
    for k in range(len(rings) - 1):
        r0, r1 = rings[k], rings[k + 1]
        for s in range(segs):
            sn = (s + 1) % segs
            bm.faces.new([r0[s], r0[sn], r1[sn], r1[s]])
    if cap_bot and len(rings) > 0:
        bm.faces.new(list(reversed(rings[0])))
    if cap_top and len(rings) > 0:
        bm.faces.new(rings[-1])


def bm_add_loft_rings(
    bm: bmesh.types.BMesh,
    rings_xyz: list[list[tuple[float, float, float]]],
    cap_bot: bool = True,
    cap_top: bool = True,
    closed: bool = True,
) -> None:
    """Connect ordered rings of N 3D points with smooth quad strips."""
    if len(rings_xyz) < 2:
        return
    n = len(rings_xyz[0])
    v_rings = [[bm.verts.new(pt) for pt in ring] for ring in rings_xyz]
    for k in range(len(v_rings) - 1):
        r0, r1 = v_rings[k], v_rings[k + 1]
        limit = n if closed else (n - 1)
        for s in range(limit):
            sn = (s + 1) % n
            bm.faces.new([r0[s], r0[sn], r1[sn], r1[s]])
    if closed and cap_bot:
        bm.faces.new(list(reversed(v_rings[0])))
    if closed and cap_top:
        bm.faces.new(v_rings[-1])


def bm_add_tube_chain(
    bm: bmesh.types.BMesh,
    points_r: list[tuple[tuple[float, float, float], float]],
    segs: int = 8,
    twist: float = 0.0,
    bark_amp: float = 0.0,
    cap_ends: bool = True,
) -> None:
    """Extrude an organic curved circular tube along 3D `(pos, radius)` control points."""
    if len(points_r) < 2:
        return
    pts = [Vector(p[0]) for p in points_r]
    rads = [max(0.008, p[1]) for p in points_r]
    rings = []
    prev_n = None
    for i, p in enumerate(pts):
        if i == 0:
            tang = (pts[1] - pts[0]).normalized()
        elif i == len(pts) - 1:
            tang = (pts[-1] - pts[-2]).normalized()
        else:
            tang = (pts[i + 1] - pts[i - 1]).normalized()
        if tang.length < 1e-6:
            tang = Vector((0.0, 0.0, 1.0))
        if prev_n is None:
            ref = Vector((1.0, 0.0, 0.0)) if abs(tang.z) > 0.90 else Vector((0.0, 0.0, 1.0))
            n = tang.cross(ref).normalized()
        else:
            n = (prev_n - tang * prev_n.dot(tang))
            if n.length < 1e-5:
                ref = Vector((1.0, 0.0, 0.0)) if abs(tang.z) > 0.90 else Vector((0.0, 0.0, 1.0))
                n = tang.cross(ref)
            n = n.normalized()
        prev_n = n
        b = tang.cross(n).normalized()
        ring = []
        phase = twist * (i / max(1, len(pts) - 1))
        for s in range(segs):
            ang = phase + 2.0 * math.pi * s / segs
            wob = 1.0 + bark_amp * math.sin(ang * 3.0 + i * 1.9) * math.cos(ang * 2.0 - i * 1.1)
            rr = max(0.008, rads[i] * wob)
            pt = p + (n * math.cos(ang) + b * math.sin(ang)) * rr
            ring.append((pt.x, pt.y, pt.z))
        rings.append(ring)
    bm_add_loft_rings(bm, rings, cap_bot=cap_ends, cap_top=cap_ends, closed=True)


def bm_add_ribbed_song_roof(
    bm_tile: bmesh.types.BMesh,
    bm_trim: bmesh.types.BMesh | None,
    bm_rafter: bmesh.types.BMesh | None,
    half_x: float,
    half_y: float,
    z_eave: float,
    rise: float,
    thickness: float = 0.14,
    rib_count: int = 19,
    nx: int = 18,
    ny: int = 7,
    with_finials: bool = True,
) -> None:
    """Curved Northern Song 举折 roof with real 3D 筒瓦 ribs, 瓦当 drip discs, 正脊/垂脊 ridges, 鸱吻 & rafters."""
    def roof_z(x: float, y: float) -> float:
        ax = min(abs(x) / max(half_x, 1e-4), 1.0)
        ay = min(abs(y) / max(half_y, 1e-4), 1.0)
        slope = (1.0 - ay) ** 1.48
        corner_lift = 0.34 * (ax ** 2.5) * (ay ** 1.55) * rise
        end_lift = 0.11 * (ax ** 2.9) * rise
        return z_eave + rise * slope + corner_lift + end_lift

    top_grid, bot_grid = [], []
    for iy in range(ny * 2 + 1):
        ty = -1.0 + 2.0 * iy / (ny * 2)
        rt, rb = [], []
        for ix in range(nx + 1):
            tx = -1.0 + 2.0 * ix / nx
            x, y = tx * half_x, ty * half_y
            z = roof_z(x, y)
            rt.append(bm_tile.verts.new((x, y, z + thickness)))
            rb.append(bm_tile.verts.new((x, y, z)))
        top_grid.append(rt)
        bot_grid.append(rb)
    rows, cols = len(top_grid), len(top_grid[0])
    for j in range(rows - 1):
        for i in range(cols - 1):
            bm_tile.faces.new([top_grid[j][i], top_grid[j][i + 1], top_grid[j + 1][i + 1], top_grid[j + 1][i]])
            bm_tile.faces.new([bot_grid[j][i], bot_grid[j + 1][i], bot_grid[j + 1][i + 1], bot_grid[j][i + 1]])
    for i in range(cols - 1):
        bm_tile.faces.new([bot_grid[0][i], bot_grid[0][i + 1], top_grid[0][i + 1], top_grid[0][i]])
        bm_tile.faces.new([bot_grid[-1][i + 1], bot_grid[-1][i], top_grid[-1][i], top_grid[-1][i + 1]])
    for j in range(rows - 1):
        bm_tile.faces.new([bot_grid[j + 1][0], bot_grid[j][0], top_grid[j][0], top_grid[j + 1][0]])
        bm_tile.faces.new([bot_grid[j][-1], bot_grid[j + 1][-1], top_grid[j + 1][-1], top_grid[j][-1]])

    # 3D cylindrical 筒瓦 tile ribs running along both slopes + circular 瓦当 medallions at eaves
    rib_segs = 4
    rib_r = min(0.068, (half_x / max(rib_count, 2)) * 0.34)
    for r_idx in range(rib_count):
        tx = -0.94 + 1.88 * (r_idx / max(1, rib_count - 1))
        rx = tx * half_x
        for sign_y in (-1.0, 1.0):
            pts = []
            for k in range(3):
                fy = (0.04 + 0.96 * (k / 2.0)) * sign_y * half_y
                fz = roof_z(rx, fy) + thickness + rib_r * 0.45
                pts.append(((rx, fy, fz), rib_r))
            bm_add_tube_chain(bm_tile, pts, segs=rib_segs, cap_ends=True)
            # 瓦当 circular eave drip disc
            ey = sign_y * (half_y + 0.025)
            ez = roof_z(rx, sign_y * half_y) + thickness + rib_r * 0.35
            rot_x = Matrix.Rotation(math.pi * 0.5, 4, "X")
            bm_add_prism(bm_tile, (rx, ey, ez), rib_r * 1.18, rib_r * 1.18, 0.055, segs=5, rot=rot_x)

    # Raised central 正脊 ridge beam & upturned 鸱吻 finials
    z_ridge = z_eave + rise + thickness
    bm_add_bevel_box(bm_tile, (0.0, 0.0, z_ridge + 0.14), (half_x * 2.04, 0.28, 0.28), bevel=0.04)
    for sx in (-1.0, 1.0):
        # Diagonal 垂脊 hip ridges along front/rear corners
        for sy in (-1.0, 1.0):
            hip_pts = []
            for k in range(4):
                t = k / 3.0
                hx = sx * half_x * (0.76 + 0.24 * t)
                hy = sy * half_y * t
                hz = roof_z(hx, hy) + thickness + 0.11
                hip_pts.append(((hx, hy, hz), 0.105 - 0.015 * t))
            bm_add_tube_chain(bm_tile, hip_pts, segs=5, cap_ends=True)
            if with_finials:
                # Corner 脊兽 ornament
                cx, cy = sx * half_x * 0.96, sy * half_y * 0.92
                cz = roof_z(cx, cy) + thickness + 0.24
                bm_add_taper_box(bm_tile, (cx, cy), cz - 0.08, cz + 0.22, (0.14, 0.16), (0.07, 0.08))
        if with_finials:
            target_bm = bm_trim if bm_trim is not None else bm_tile
            # Curved dragon-tail 鸱吻 finial on each end of main ridge
            fx = sx * (half_x * 0.98)
            fin_pts = [
                ((fx, 0.0, z_ridge + 0.22), 0.14),
                ((fx + sx * 0.06, 0.0, z_ridge + 0.46), 0.12),
                ((fx - sx * 0.04, 0.0, z_ridge + 0.68), 0.095),
                ((fx - sx * 0.12, 0.0, z_ridge + 0.80), 0.055),
            ]
            bm_add_tube_chain(target_bm, fin_pts, segs=6, cap_ends=True)

    # Exposed underside eave rafters (椽子 / 飞椽)
    if bm_rafter is not None:
        raf_n = max(8, rib_count - 2)
        for i in range(raf_n):
            tx = -0.92 + 1.84 * (i / max(1, raf_n - 1))
            rx = tx * half_x
            for sy in (-1.0, 1.0):
                p_in = Vector((rx, sy * (half_y * 0.56), roof_z(rx, sy * half_y * 0.56) - 0.05))
                p_out = Vector((rx, sy * (half_y * 0.98), roof_z(rx, sy * half_y * 0.98) - 0.045))
                mid = (p_in + p_out) * 0.5
                dv = p_out - p_in
                q = Vector((0, 0, 1)).rotation_difference(dv.normalized()).to_matrix().to_4x4()
                bm_add_box(bm_rafter, (mid.x, mid.y, mid.z), (0.068, 0.068, dv.length), rot=q)


def bm_add_dougong_bracket(bm: bmesh.types.BMesh, pos: tuple[float, float, float], facing_yaw: float = 0.0, scale: float = 1.0) -> None:
    """3-tier stepped Northern Song 斗拱 bracket cluster (坐斗 + cross 拱 + cantilevered 昂 beak)."""
    base = Vector(pos)
    rot = Matrix.Rotation(facing_yaw, 4, "Z")

    def place_box(local_p: tuple[float, float, float], local_s: tuple[float, float, float]) -> None:
        wp = base + (rot @ Vector((local_p[0] * scale, local_p[1] * scale, local_p[2] * scale)))
        bm_add_box(bm, (wp.x, wp.y, wp.z), (local_s[0] * scale, local_s[1] * scale, local_s[2] * scale), rot=rot)

    # Tier 1: Cap block (坐斗)
    place_box((0.0, 0.0, 0.0), (0.28, 0.24, 0.14))
    # Tier 2: Longitudinal 拱 arm + small bearing blocks (升)
    place_box((0.0, 0.05, 0.12), (0.64, 0.14, 0.10))
    place_box((-0.26, 0.05, 0.20), (0.11, 0.11, 0.08))
    place_box((0.26, 0.05, 0.20), (0.11, 0.11, 0.08))
    # Tier 3: Projecting cantilevered 昂 arm + upper crossbeam pad
    place_box((0.0, 0.26, 0.18), (0.15, 0.62, 0.11))
    place_box((0.0, 0.34, 0.28), (0.48, 0.18, 0.10))


def bm_add_lantern(
    bm_glow: bmesh.types.BMesh,
    bm_frame: bmesh.types.BMesh,
    pos: tuple[float, float, float],
    scale: float = 1.0,
    bracket_back_y: float = 0.0,
) -> None:
    x, y, z = pos
    bm_add_prism(bm_glow, (x, y, z), 0.13 * scale, 0.14 * scale, 0.30 * scale, segs=6)
    bm_add_lathe(
        bm_frame,
        (x, y),
        [
            (0.20 * scale, z + 0.14 * scale),
            (0.15 * scale, z + 0.18 * scale),
            (0.08 * scale, z + 0.23 * scale),
            (0.03 * scale, z + 0.28 * scale),
        ],
        segs=6,
    )
    bm_add_prism(bm_frame, (x, y, z - 0.17 * scale), 0.11 * scale, 0.14 * scale, 0.05 * scale, segs=6)
    bm_add_prism(bm_frame, (x, y, z - 0.25 * scale), 0.025 * scale, 0.015 * scale, 0.12 * scale, segs=6)
    for k in range(6):
        ang = k * (math.pi / 3.0)
        rx = x + math.cos(ang) * 0.138 * scale
        ry = y + math.sin(ang) * 0.138 * scale
        bm_add_box(bm_frame, (rx, ry, z), (0.022 * scale, 0.022 * scale, 0.32 * scale))
    if abs(bracket_back_y) > 0.01:
        bm_add_box(bm_frame, (x, y - bracket_back_y * 0.5, z + 0.24 * scale), (0.06 * scale, abs(bracket_back_y), 0.06 * scale))


def bm_add_brazier(
    bm_iron: bmesh.types.BMesh,
    bm_ember: bmesh.types.BMesh,
    pos: tuple[float, float, float],
    bm_log: bmesh.types.BMesh | None = None,
) -> None:
    x, y, z = pos
    # Sculpted flared tripod bowl + curved lion-paw legs
    bm_add_lathe(
        bm_iron,
        (x, y),
        [
            (0.14, z + 0.34),
            (0.24, z + 0.44),
            (0.37, z + 0.58),
            (0.42, z + 0.65),
            (0.34, z + 0.65),
            (0.26, z + 0.52),
        ],
        segs=10,
    )
    for k in range(3):
        ang = k * (2.0 * math.pi / 3.0) + 0.25
        ca, sa = math.cos(ang), math.sin(ang)
        leg_pts = [
            ((x + ca * 0.28, y + sa * 0.28, z + 0.02), 0.048),
            ((x + ca * 0.23, y + sa * 0.23, z + 0.24), 0.040),
            ((x + ca * 0.25, y + sa * 0.25, z + 0.45), 0.052),
        ]
        bm_add_tube_chain(bm_iron, leg_pts, segs=6, cap_ends=True)
    # Crossed charred firewood logs
    if bm_log is not None:
        for k in range(3):
            ang = k * (math.pi / 3.0) + 0.15
            rot = Matrix.Rotation(ang, 4, "Z") @ Matrix.Rotation(0.95, 4, "X")
            bm_add_prism(bm_log, (x, y, z + 0.66), 0.045, 0.036, 0.46, segs=6, rot=rot)
    # Sculpted glowing ember mound + rising flame tongues
    bm_add_prism(bm_ember, (x, y, z + 0.66), 0.28, 0.16, 0.16, segs=8)
    for ox, oy, h, rb in [(0.0, 0.0, 0.34, 0.12), (0.10, 0.05, 0.24, 0.075), (-0.09, -0.04, 0.26, 0.08)]:
        bm_add_prism(bm_ember, (x + ox, y + oy, z + 0.72 + h * 0.42), rb, 0.015, h, segs=6)


def bm_add_hollow_eaves_collar(bm_roof: bmesh.types.BMesh, outer_half: float, inner_half: float, z0: float, rise: float) -> None:
    """Build 4 winged curved eaves skirts around an open central square (no clipping of archers)."""
    segs = 8
    thick = 0.11
    for side in range(4):
        rot = Matrix.Rotation(side * (math.pi * 0.5), 4, "Z")
        t_in, t_out, b_in, b_out = [], [], [], []
        for i in range(segs + 1):
            t = -1.0 + 2.0 * i / segs
            xi = t * inner_half
            xo = t * outer_half
            corner = (t ** 2) * 0.22
            vi = rot @ Vector((xi, inner_half, z0 + rise))
            vo = rot @ Vector((xo, outer_half, z0 + corner))
            t_in.append(bm_roof.verts.new(vi + Vector((0, 0, thick))))
            b_in.append(bm_roof.verts.new(vi))
            t_out.append(bm_roof.verts.new(vo + Vector((0, 0, thick))))
            b_out.append(bm_roof.verts.new(vo))
        for i in range(segs):
            bm_roof.faces.new([t_in[i], t_out[i], t_out[i + 1], t_in[i + 1]])
            bm_roof.faces.new([b_in[i], b_in[i + 1], b_out[i + 1], b_out[i]])
            bm_roof.faces.new([b_out[i], b_out[i + 1], t_out[i + 1], t_out[i]])
            bm_roof.faces.new([b_in[i + 1], b_in[i], t_in[i], t_in[i + 1]])


def main() -> None:
    import hero_architecture
    import hero_characters
    import hero_foliage_props

    print(f"Building 23 VS-4 Hero Northern Song GLB assets into {OUT_DIR} ...")
    hero_architecture.build_all()
    hero_characters.build_all()
    hero_foliage_props.build_all()
    print("All 23 VS-4 Northern Song GLB assets exported cleanly.")


if __name__ == "__main__":
    main()
