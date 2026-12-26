#!/usr/bin/env python3
"""Blender 5.2.2 LTS Headless Northern Song 3D Asset Factory (Qinghe 1122).

Builds and exports all 12 `cas://qinghe_1122/*.glb` assets into `assets/meshes/qinghe_1122/`.
Coordinate convention:
  - Build in Blender Z-Up (+Z Up, +Y Forward, +X Right).
  - Export with `export_yup=True` -> glTF (+Y Up, -Z Forward, +X Right) matching Nomos verbatim.
Cutaway convention:
  - Any object/material containing "roof" or "cutaway" sets `cutaway_roof=true` in `gltf_loader.rs`.
  - Lower architectural parts NEVER use "roof" or "cutaway" in object OR material names.
"""

from __future__ import annotations

import math
import os
from pathlib import Path
import bpy
import bmesh
from mathutils import Vector, Matrix

OUT_DIR = Path(os.environ.get("NOMOS_GLB_OUT_DIR", "assets/meshes/qinghe_1122")).resolve()
UV_METERS = 2.2


def clear_scene() -> None:
    bpy.ops.wm.read_factory_settings(use_empty=True)


def make_mat(name: str, rgb: tuple[float, float, float], metallic: float = 0.0, roughness: float = 0.65, emission: tuple[float, float, float] | None = None, emission_strength: float = 0.0) -> bpy.types.Material:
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
        "timber_dark": make_mat("aged_camphor_timber_dark_mat", (0.68, 0.62, 0.56), 0.0, 0.74),
        "vermilion": make_mat("vermilion_lacquer_mat", (0.95, 0.88, 0.84), 0.04, 0.42),
        "earth": make_mat("rammed_earth_lime_mat", (0.96, 0.93, 0.88), 0.0, 0.88),
        "slate_roof": make_mat("song_slate_roof_mat", (0.92, 0.95, 1.00), 0.05, 0.52),
        "crate": make_mat("woven_crate_wood_mat", (1.00, 0.96, 0.90), 0.0, 0.66),
        "iron": make_mat("jin_iron_lamellar_mat", (0.86, 0.84, 0.86), 0.74, 0.38),
        "iron_dark": make_mat("jin_iron_dark_mat", (0.64, 0.66, 0.72), 0.76, 0.36),
        "bronze": make_mat("patinated_bronze_mat", (0.90, 0.86, 0.76), 0.82, 0.36),
        "cloak": make_mat("song_night_cloak_mat", (0.78, 1.00, 0.98), 0.10, 0.66),
        "reed": make_mat("aged_camphor_reed_mat", (0.98, 0.92, 0.72), 0.0, 0.74),
        "lantern_glow": make_mat(
            "oiled_lantern_paper_mat",
            (1.0, 0.72, 0.28),
            0.0,
            0.35,
            emission=(1.0, 0.54, 0.14),
            emission_strength=1.15,
        ),
        "ember_glow": make_mat(
            "charred_brazier_ember_mat",
            (0.95, 0.42, 0.10),
            0.05,
            0.55,
            emission=(1.0, 0.42, 0.08),
            emission_strength=1.25,
        ),
        "crimson_trim": make_mat("vermilion_sash_mat", (0.92, 0.38, 0.30), 0.05, 0.58),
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


def finish_bm(bm: bmesh.types.BMesh, name: str, mat: bpy.types.Material, smooth: bool = False, uv_meters: float = UV_METERS) -> bpy.types.Object:
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    apply_box_uv(bm, uv_meters)
    mesh = bpy.data.meshes.new(name)
    bm.to_mesh(mesh)
    bm.free()
    if smooth:
        for p in mesh.polygons:
            p.use_smooth = True
    obj = bpy.data.objects.new(name, mesh)
    obj.data.materials.append(mat)
    bpy.context.collection.objects.link(obj)
    return obj


def bm_add_box(bm: bmesh.types.BMesh, center: tuple[float, float, float], size: tuple[float, float, float], rot: Matrix | None = None) -> None:
    xf = Matrix.Translation(center)
    if rot is not None:
        xf = xf @ rot
    xf = xf @ Matrix.Diagonal((size[0], size[1], size[2], 1.0))
    bmesh.ops.create_cube(bm, size=1.0, matrix=xf)


def bm_add_taper_box(bm: bmesh.types.BMesh, center_xy: tuple[float, float], z0: float, z1: float, bot_xy: tuple[float, float], top_xy: tuple[float, float]) -> None:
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


def bm_add_prism(bm: bmesh.types.BMesh, center: tuple[float, float, float], r_bot: float, r_top: float, height: float, segs: int = 8, rot: Matrix | None = None) -> None:
    xf = Matrix.Translation(center)
    if rot is not None:
        xf = xf @ rot
    bmesh.ops.create_cone(
        bm,
        cap_ends=True,
        cap_tris=False,
        segments=segs,
        radius1=r_bot,
        radius2=r_top,
        depth=height,
        matrix=xf,
    )


def bm_add_curved_hip_gable_roof(
    bm: bmesh.types.BMesh,
    half_x: float,
    half_y: float,
    z_eave: float,
    rise: float,
    thickness: float = 0.14,
    ridge_half_x: float | None = None,
    nx: int = 10,
    ny: int = 6,
) -> None:
    """Build a solid thick curved Northern Song hip-and-gable roof with upturned winged eaves (飞檐)."""
    if ridge_half_x is None:
        ridge_half_x = half_x * 0.72

    def roof_z(x: float, y: float) -> float:
        ax = min(abs(x) / max(half_x, 1e-4), 1.0)
        ay = min(abs(y) / max(half_y, 1e-4), 1.0)
        # Concave Song举折 slope from ridge (y=0) down to eaves (y=half_y).
        slope = (1.0 - ay) ** 1.48
        # Slight upward curve along X toward corners (起翘飞檐).
        corner_lift = 0.34 * (ax ** 2.6) * (ay ** 1.6) * rise
        end_lift = 0.10 * (ax ** 3.0) * rise
        return z_eave + rise * slope + corner_lift + end_lift

    # Top and bottom shells
    top_grid = []
    bot_grid = []
    for iy in range(ny * 2 + 1):
        ty = -1.0 + 2.0 * iy / (ny * 2)
        row_t = []
        row_b = []
        for ix in range(nx + 1):
            tx = -1.0 + 2.0 * ix / nx
            x = tx * half_x
            y = ty * half_y
            z = roof_z(x, y)
            row_t.append(bm.verts.new((x, y, z + thickness)))
            row_b.append(bm.verts.new((x, y, z)))
        top_grid.append(row_t)
        bot_grid.append(row_b)

    rows = len(top_grid)
    cols = len(top_grid[0])
    for j in range(rows - 1):
        for i in range(cols - 1):
            bm.faces.new([top_grid[j][i], top_grid[j][i + 1], top_grid[j + 1][i + 1], top_grid[j + 1][i]])
            bm.faces.new([bot_grid[j][i], bot_grid[j + 1][i], bot_grid[j + 1][i + 1], bot_grid[j][i + 1]])
    # Perimeter thickness skirts
    for i in range(cols - 1):
        bm.faces.new([bot_grid[0][i], bot_grid[0][i + 1], top_grid[0][i + 1], top_grid[0][i]])
        bm.faces.new([bot_grid[-1][i + 1], bot_grid[-1][i], top_grid[-1][i], top_grid[-1][i + 1]])
    for j in range(rows - 1):
        bm.faces.new([bot_grid[j + 1][0], bot_grid[j][0], top_grid[j][0], top_grid[j + 1][0]])
        bm.faces.new([bot_grid[j][-1], bot_grid[j + 1][-1], top_grid[j + 1][-1], top_grid[j][-1]])

    # Raised central ridge beam (正脊) and upturned end finials (鸱吻)
    z_ridge = z_eave + rise + thickness
    bm_add_box(bm, (0.0, 0.0, z_ridge + 0.14), (half_x * 2.04, 0.28, 0.28))
    for sx in (-1.0, 1.0):
        bm_add_taper_box(bm, (sx * (half_x * 0.98), 0.0), z_ridge + 0.24, z_ridge + 0.68, (0.28, 0.26), (0.14, 0.14))


def bm_add_lantern(bm_glow: bmesh.types.BMesh, bm_frame: bmesh.types.BMesh, pos: tuple[float, float, float], scale: float = 1.0, bracket_back_y: float = 0.0) -> None:
    x, y, z = pos
    # Glowing hexagonal oiled-paper core
    bm_add_prism(bm_glow, (x, y, z), 0.13 * scale, 0.14 * scale, 0.30 * scale, segs=6)
    # Bronze top canopy & bottom base + ribs
    bm_add_prism(bm_frame, (x, y, z + 0.18 * scale), 0.19 * scale, 0.08 * scale, 0.08 * scale, segs=6)
    bm_add_prism(bm_frame, (x, y, z - 0.17 * scale), 0.11 * scale, 0.14 * scale, 0.05 * scale, segs=6)
    bm_add_prism(bm_frame, (x, y, z - 0.25 * scale), 0.025 * scale, 0.015 * scale, 0.12 * scale, segs=6)
    for k in range(6):
        ang = k * (math.pi / 3.0)
        rx = x + math.cos(ang) * 0.135 * scale
        ry = y + math.sin(ang) * 0.135 * scale
        bm_add_box(bm_frame, (rx, ry, z), (0.02 * scale, 0.02 * scale, 0.32 * scale))
    if abs(bracket_back_y) > 0.01:
        bm_add_box(bm_frame, (x, y - bracket_back_y * 0.5, z + 0.24 * scale), (0.06 * scale, abs(bracket_back_y), 0.06 * scale))


def bm_add_brazier(bm_iron: bmesh.types.BMesh, bm_ember: bmesh.types.BMesh, pos: tuple[float, float, float]) -> None:
    x, y, z = pos
    # Elevated tripod brazier bowl so warm embers peek visibly above the z=7.22m parapet.
    bm_add_prism(bm_iron, (x, y, z + 0.54), 0.22, 0.38, 0.22, segs=8)
    bm_add_prism(bm_iron, (x, y, z + 0.40), 0.10, 0.18, 0.12, segs=8)
    for k in range(3):
        ang = k * (2.0 * math.pi / 3.0)
        lx = x + math.cos(ang) * 0.22
        ly = y + math.sin(ang) * 0.22
        bm_add_box(bm_iron, (lx, ly, z + 0.22), (0.07, 0.07, 0.44))
    bm_add_prism(bm_ember, (x, y, z + 0.70), 0.29, 0.14, 0.22, segs=6)


def bm_add_hollow_eaves_collar(bm_roof: bmesh.types.BMesh, outer_half: float, inner_half: float, z0: float, rise: float) -> None:
    """Build 4 winged curved eaves skirts around an open central square (no clipping of archers)."""
    segs = 8
    thick = 0.11
    for side in range(4):
        rot = Matrix.Rotation(side * (math.pi * 0.5), 4, "Z")
        t_in = []
        t_out = []
        b_in = []
        b_out = []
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


def export_glb(filename: str) -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    out_path = OUT_DIR / filename
    bpy.ops.export_scene.gltf(
        filepath=str(out_path),
        export_format="GLB",
        export_yup=True,
        export_apply=True,
        export_texcoords=True,
        export_normals=True,
        export_materials="EXPORT",
    )
    print(f"  exported {out_path.name} ({out_path.stat().st_size} bytes)")


# ---------------------------------------------------------------------------
# Asset Builders (12 Northern Song Prefabs)
# ---------------------------------------------------------------------------

def build_relay_gatehouse(mats: dict[str, bpy.types.Material]) -> None:
    clear_scene()
    mats = init_materials()
    # Lower story (non-cutaway, z: 0..2.62m)
    bm_stone = bmesh.new()
    bm_add_box(bm_stone, (0.0, 0.0, 0.16), (9.8, 4.0, 0.32))
    for cx in (-4.4, -1.6, 1.6, 4.4):
        for cy in (-1.65, 1.65):
            bm_add_prism(bm_stone, (cx, cy, 0.44), 0.30, 0.25, 0.24, segs=8)
    finish_bm(bm_stone, "gatehouse_plinth", mats["limestone"])

    bm_verm = bmesh.new()
    for cx in (-4.4, -1.6, 1.6, 4.4):
        for cy in (-1.65, 1.65):
            bm_add_prism(bm_verm, (cx, cy, 1.58), 0.19, 0.17, 2.04, segs=10)
    # Side doorway arch lintel framing courtyard-facing +Y (glTF -Z)
    bm_add_box(bm_verm, (0.0, 1.65, 2.46), (3.4, 0.36, 0.28))
    finish_bm(bm_verm, "gatehouse_columns", mats["vermilion"], smooth=True)

    bm_wood = bmesh.new()
    # Solid flanking bay walls leaving open central gateway passage (x in [-1.4..1.4])
    for side in (-1.0, 1.0):
        bm_add_box(bm_wood, (side * 3.15, 0.0, 1.46), (3.1, 3.25, 2.28))
        # Courtyard-facing lattice window frames (+Y)
        bm_add_box(bm_wood, (side * 3.15, 1.66, 1.56), (1.45, 0.12, 1.05))
    # Rear passage lintel frame
    bm_add_box(bm_wood, (0.0, -1.60, 1.46), (2.9, 0.24, 2.28))
    finish_bm(bm_wood, "gatehouse_lower_walls", mats["timber"])

    # Hanging courtyard-facing lanterns at glTF (±2.8, 2.45, -2.35) -> Blender (±2.8, +2.35, 2.45)
    bm_lglow, bm_lframe = bmesh.new(), bmesh.new()
    for lx in (-2.8, 2.8):
        bm_add_lantern(bm_lglow, bm_lframe, (lx, 2.25, 2.42), scale=1.18, bracket_back_y=0.68)
    finish_bm(bm_lglow, "gatehouse_lantern_glow", mats["lantern_glow"])
    finish_bm(bm_lframe, "gatehouse_lantern_frame", mats["bronze"])

    # Upper story & upturned curved roof (cutaway_roof = true)
    bm_up = bmesh.new()
    bm_add_box(bm_up, (0.0, 0.0, 4.10), (9.4, 3.65, 2.95))
    # Inscribed signboard plaque facing courtyard
    bm_add_box(bm_up, (0.0, 1.92, 4.25), (2.8, 0.14, 0.92))
    finish_bm(bm_up, "gatehouse_upper_cutaway", mats["timber_dark"])

    bm_dg = bmesh.new()
    # Layered dougong bracket collar
    bm_add_box(bm_dg, (0.0, 0.0, 5.42), (10.1, 4.25, 0.26))
    for bx in (-4.4, -3.1, -1.8, -0.6, 0.6, 1.8, 3.1, 4.4):
        for by in (-2.05, 2.05):
            bm_add_box(bm_dg, (bx, by, 5.64), (0.30, 0.56, 0.24))
    finish_bm(bm_dg, "gatehouse_dougong_cutaway", mats["vermilion"])

    bm_roof = bmesh.new()
    bm_add_curved_hip_gable_roof(bm_roof, half_x=5.65, half_y=2.85, z_eave=5.72, rise=1.42, thickness=0.14)
    finish_bm(bm_roof, "gatehouse_main_roof", mats["slate_roof"], uv_meters=2.0)
    export_glb("song_relay_gatehouse_v1.glb")


def build_watchtower(mats: dict[str, bpy.types.Material], double_eave: bool, filename: str) -> None:
    clear_scene()
    mats = init_materials()
    # Lower base (non-cutaway, z: 0..2.6m)
    bm_stone = bmesh.new()
    bm_add_taper_box(bm_stone, (0.0, 0.0), 0.0, 0.65, (3.1, 3.1), (2.85, 2.85))
    finish_bm(bm_stone, "watchtower_plinth", mats["limestone"])

    bm_low = bmesh.new()
    bm_add_box(bm_low, (0.0, 0.0, 1.62), (2.42, 2.42, 1.96))
    for sx in (-1.28, 1.28):
        for sy in (-1.28, 1.28):
            bm_add_box(bm_low, (sx, sy, 1.32), (0.28, 0.28, 2.64))
    finish_bm(bm_low, "watchtower_lower_timber", mats["timber"])

    # Upper shaft + observation deck at z=6.50m (cutaway_roof = true)
    bm_up = bmesh.new()
    bm_add_box(bm_up, (0.0, 0.0, 4.45), (2.28, 2.28, 3.70))
    for sx in (-1.22, 1.22):
        for sy in (-1.22, 1.22):
            bm_add_box(bm_up, (sx, sy, 4.55), (0.24, 0.24, 3.90))
    # Deck platform (top precisely at z = 6.50m for archer!)
    bm_add_box(bm_up, (0.0, 0.0, 6.40), (3.08, 3.08, 0.20))
    # Wooden battlement railings leaving slight corner gaps
    for side in (-1.45, 1.45):
        bm_add_box(bm_up, (side, 0.0, 6.86), (0.14, 2.75, 0.72))
        bm_add_box(bm_up, (0.0, side, 6.86), (2.75, 0.14, 0.72))
    finish_bm(bm_up, "watchtower_upper_cutaway", mats["timber_dark"])

    bm_dg = bmesh.new()
    bm_add_box(bm_dg, (0.0, 0.0, 6.08), (3.42, 3.42, 0.24))
    if double_eave:
        bm_add_box(bm_dg, (0.0, 0.0, 3.36), (3.22, 3.22, 0.22))
    finish_bm(bm_dg, "watchtower_dougong_cutaway", mats["vermilion"])

    if double_eave:
        bm_waist = bmesh.new()
        bm_add_hollow_eaves_collar(bm_waist, outer_half=2.20, inner_half=1.18, z0=3.40, rise=0.38)
        finish_bm(bm_waist, "watchtower_waist_roof", mats["slate_roof"], uv_meters=2.0)

    bm_iron, bm_ember = bmesh.new(), bmesh.new()
    bm_add_brazier(bm_iron, bm_ember, (-0.58, 0.0, 6.50))
    finish_bm(bm_iron, "watchtower_brazier_cutaway", mats["iron_dark"])
    finish_bm(bm_ember, "watchtower_ember_cutaway", mats["ember_glow"])
    export_glb(filename)


def build_eaves_canopy() -> None:
    clear_scene()
    mats = init_materials()
    bm_roof = bmesh.new()
    bm_add_hollow_eaves_collar(bm_roof, outer_half=2.25, inner_half=1.35, z0=0.0, rise=0.38)
    finish_bm(bm_roof, "canopy_eaves_roof", mats["slate_roof"], uv_meters=2.0)
    bm_verm = bmesh.new()
    bm_add_box(bm_verm, (0.0, 1.48, 0.04), (3.08, 0.16, 0.18))
    bm_add_box(bm_verm, (0.0, -1.48, 0.04), (3.08, 0.16, 0.18))
    bm_add_box(bm_verm, (1.48, 0.0, 0.04), (0.16, 3.08, 0.18))
    bm_add_box(bm_verm, (-1.48, 0.0, 0.04), (0.16, 3.08, 0.18))
    finish_bm(bm_verm, "canopy_trim_roof", mats["vermilion"])
    export_glb("song_eaves_canopy_v1.glb")


def build_granary_hall() -> None:
    clear_scene()
    mats = init_materials()
    bm_stone = bmesh.new()
    bm_add_box(bm_stone, (0.0, 0.0, 0.22), (10.0, 5.0, 0.44))
    for cx in (-4.5, -1.6, 1.6, 4.5):
        bm_add_prism(bm_stone, (cx, 2.25, 0.56), 0.28, 0.24, 0.24, segs=8)
    finish_bm(bm_stone, "granary_foundation", mats["limestone"])

    bm_low = bmesh.new()
    bm_add_box(bm_low, (0.0, -0.1, 1.52), (9.4, 4.4, 2.16))
    # Heavy studded double granary doors facing courtyard (+Y)
    bm_add_box(bm_low, (0.0, 2.16, 1.38), (2.5, 0.16, 1.92))
    finish_bm(bm_low, "granary_lower_timber", mats["timber"])

    bm_verm = bmesh.new()
    for cx in (-4.5, -1.6, 1.6, 4.5):
        bm_add_prism(bm_verm, (cx, 2.25, 1.64), 0.18, 0.16, 1.96, segs=10)
    finish_bm(bm_verm, "granary_columns", mats["vermilion"], smooth=True)

    bm_lglow, bm_lframe = bmesh.new(), bmesh.new()
    for lx in (-2.8, 2.8):
        bm_add_lantern(bm_lglow, bm_lframe, (lx, 2.82, 2.45), scale=1.18, bracket_back_y=0.68)
    finish_bm(bm_lglow, "granary_lantern_glow", mats["lantern_glow"])
    finish_bm(bm_lframe, "granary_lantern_frame", mats["bronze"])

    bm_up = bmesh.new()
    bm_add_box(bm_up, (0.0, 0.0, 3.85), (9.6, 4.7, 2.55))
    finish_bm(bm_up, "granary_upper_cutaway", mats["earth"])

    bm_dg = bmesh.new()
    bm_add_box(bm_dg, (0.0, 0.0, 5.10), (10.3, 5.3, 0.26))
    finish_bm(bm_dg, "granary_cornice_cutaway", mats["vermilion"])
    export_glb("song_granary_hall_v1.glb")


def build_granary_roof() -> None:
    clear_scene()
    mats = init_materials()
    bm_roof = bmesh.new()
    bm_add_curved_hip_gable_roof(bm_roof, half_x=5.65, half_y=3.15, z_eave=0.0, rise=1.45, thickness=0.16)
    finish_bm(bm_roof, "granary_pitched_roof", mats["slate_roof"], uv_meters=2.0)
    export_glb("song_granary_roof_v1.glb")


def build_rammed_earth_wall() -> None:
    clear_scene()
    mats = init_materials()
    bm_stone = bmesh.new()
    bm_add_box(bm_stone, (0.0, 0.0, 0.24), (8.0, 1.04, 0.48))
    finish_bm(bm_stone, "wall_footing", mats["limestone"])

    bm_earth = bmesh.new()
    bm_add_taper_box(bm_earth, (0.0, 0.0), 0.48, 2.60, (7.94, 0.94), (7.86, 0.80))
    finish_bm(bm_earth, "wall_body_earth", mats["earth"], uv_meters=2.6)

    bm_trim = bmesh.new()
    for bx in (-3.85, 0.0, 3.85):
        bm_add_box(bm_trim, (bx, 0.0, 1.54), (0.20, 0.96, 2.16))
    finish_bm(bm_trim, "wall_timber_braces", mats["timber_dark"])

    bm_cap = bmesh.new()
    bm_add_curved_hip_gable_roof(bm_cap, half_x=4.16, half_y=0.72, z_eave=2.60, rise=0.40, thickness=0.10, nx=8, ny=3)
    finish_bm(bm_cap, "wall_coping_roof", mats["slate_roof"], uv_meters=1.8)
    export_glb("rammed_earth_wall_v1.glb")


def build_courtyard_gate_pillar() -> None:
    clear_scene()
    mats = init_materials()
    bm_stone = bmesh.new()
    bm_add_box(bm_stone, (0.0, 0.0, 0.34), (2.0, 1.52, 0.68))
    bm_add_taper_box(bm_stone, (0.0, 0.0), 0.68, 2.95, (1.76, 1.32), (1.58, 1.18))
    finish_bm(bm_stone, "pillar_stone_base", mats["limestone"])

    bm_verm = bmesh.new()
    bm_add_box(bm_verm, (0.0, 0.0, 3.05), (1.92, 1.48, 0.24))
    finish_bm(bm_verm, "pillar_vermilion_collar", mats["vermilion"])

    bm_cap = bmesh.new()
    bm_add_curved_hip_gable_roof(bm_cap, half_x=1.28, half_y=1.02, z_eave=3.16, rise=0.52, thickness=0.10, nx=6, ny=3)
    finish_bm(bm_cap, "pillar_cap_roof", mats["slate_roof"], uv_meters=1.6)
    export_glb("courtyard_gate_pillar_v1.glb")


def build_oil_lantern() -> None:
    clear_scene()
    mats = init_materials()
    bm_glow, bm_frame = bmesh.new(), bmesh.new()
    bm_add_lantern(bm_glow, bm_frame, (0.0, 0.0, 0.0), scale=1.05, bracket_back_y=0.0)
    finish_bm(bm_glow, "oil_lantern_paper_glow", mats["lantern_glow"])
    finish_bm(bm_frame, "oil_lantern_bronze_frame", mats["bronze"])
    export_glb("oil_lantern_v1.glb")


def build_supply_crate() -> None:
    clear_scene()
    mats = init_materials()
    bm_wood = bmesh.new()
    # Core slightly inset for plank/frame depth, top flush at z = +0.50m for clean stacking!
    bm_add_box(bm_wood, (0.0, 0.0, 0.0), (0.94, 0.94, 0.96))
    for sx in (-0.46, 0.46):
        for sy in (-0.46, 0.46):
            bm_add_box(bm_wood, (sx, sy, 0.0), (0.08, 0.08, 1.00))
    for sz in (-0.46, 0.46):
        bm_add_box(bm_wood, (0.0, -0.46, sz), (1.00, 0.08, 0.08))
        bm_add_box(bm_wood, (0.0, 0.46, sz), (1.00, 0.08, 0.08))
        bm_add_box(bm_wood, (-0.46, 0.0, sz), (0.08, 1.00, 0.08))
        bm_add_box(bm_wood, (0.46, 0.0, sz), (0.08, 1.00, 0.08))
    finish_bm(bm_wood, "crate_timber", mats["crate"], uv_meters=1.0)

    bm_iron = bmesh.new()
    for sz in (-0.30, 0.30):
        bm_add_box(bm_iron, (0.0, 0.0, sz), (1.01, 1.01, 0.05))
    finish_bm(bm_iron, "crate_iron_straps", mats["iron_dark"], uv_meters=1.0)
    export_glb("supply_crate_v1.glb")


def build_jin_heavy_sentry() -> None:
    clear_scene()
    mats = init_materials()
    # Facing Blender +Y -> glTF -Z Forward!
    bm_armor = bmesh.new()
    # Armored legs & boots (0..0.82m)
    for sx in (-0.12, 0.12):
        bm_add_taper_box(bm_armor, (sx, 0.0), 0.0, 0.14, (0.14, 0.24), (0.12, 0.18))
        bm_add_prism(bm_armor, (sx, 0.0, 0.46), 0.085, 0.095, 0.66, segs=8)
    # Flared iron lamellar skirt / tassets
    bm_add_taper_box(bm_armor, (0.0, 0.0), 0.66, 0.98, (0.50, 0.38), (0.40, 0.28))
    # Broad armored chest & pauldrons
    bm_add_taper_box(bm_armor, (0.0, 0.0), 0.98, 1.44, (0.40, 0.26), (0.48, 0.30))
    for sx in (-0.30, 0.30):
        bm_add_prism(bm_armor, (sx, 0.0, 1.38), 0.14, 0.10, 0.16, segs=8)
    # Upper arms (left arm reaching forward +Y to hold lantern, right arm holding spear)
    bm_add_box(bm_armor, (-0.28, 0.22, 1.25), (0.11, 0.40, 0.11))
    bm_add_box(bm_armor, (-0.28, 0.38, 1.24), (0.08, 0.12, 0.09))
    bm_add_box(bm_armor, (0.28, 0.10, 1.18), (0.11, 0.26, 0.11))
    # Armored gorget / neck collar connecting chest (1.44m) into helmet (1.54m)
    bm_add_prism(bm_armor, (0.0, 0.0, 1.50), 0.115, 0.105, 0.16, segs=8)
    # Conical iron helmet (兜鍪) with neck guard
    bm_add_prism(bm_armor, (0.0, 0.0, 1.62), 0.16, 0.14, 0.16, segs=10)
    bm_add_prism(bm_armor, (0.0, 0.0, 1.72), 0.17, 0.04, 0.12, segs=10)
    finish_bm(bm_armor, "sentry_lamellar_armor", mats["iron"], smooth=True, uv_meters=1.1)

    bm_sash = bmesh.new()
    bm_add_box(bm_sash, (0.0, 0.0, 0.96), (0.44, 0.32, 0.10))
    bm_add_prism(bm_sash, (0.0, -0.02, 1.79), 0.045, 0.02, 0.14, segs=6)
    finish_bm(bm_sash, "sentry_vermilion_sash", mats["crimson_trim"])

    # Vertical halberd / spear on right side (+X)
    bm_spear = bmesh.new()
    bm_add_prism(bm_spear, (0.34, 0.16, 1.02), 0.022, 0.022, 1.98, segs=6)
    finish_bm(bm_spear, "sentry_spear_shaft", mats["timber_dark"])
    bm_blade = bmesh.new()
    bm_add_taper_box(bm_blade, (0.34, 0.16), 1.98, 2.26, (0.06, 0.025), (0.008, 0.01))
    finish_bm(bm_blade, "sentry_spear_blade", mats["bronze"])

    # Left hand extended glowing oil lantern hung directly from gauntlet at (-0.28, +0.38, 1.11)
    bm_lglow, bm_lframe = bmesh.new(), bmesh.new()
    bm_add_box(bm_lframe, (-0.28, 0.38, 1.23), (0.03, 0.03, 0.08))
    bm_add_lantern(bm_lglow, bm_lframe, (-0.28, 0.38, 1.07), scale=0.70, bracket_back_y=0.0)
    finish_bm(bm_lglow, "sentry_lantern_glow", mats["lantern_glow"])
    finish_bm(bm_lframe, "sentry_lantern_frame", mats["bronze"])
    export_glb("jin_heavy_sentry_v1.glb")


def build_operative_scout() -> None:
    clear_scene()
    mats = init_materials()
    # Facing Blender +Y -> glTF -Z Forward!
    bm_cloak = bmesh.new()
    # Dark agile boots & legs
    for sx in (-0.11, 0.11):
        bm_add_taper_box(bm_cloak, (sx, 0.0), 0.0, 0.14, (0.12, 0.22), (0.10, 0.16))
        bm_add_prism(bm_cloak, (sx, 0.0, 0.45), 0.075, 0.085, 0.64, segs=8)
    # Tapered indigo-teal stealth cloak + shoulder mantle
    bm_add_taper_box(bm_cloak, (0.0, -0.02), 0.50, 1.38, (0.48, 0.36), (0.38, 0.26))
    bm_add_taper_box(bm_cloak, (0.0, -0.06), 1.18, 1.44, (0.56, 0.38), (0.34, 0.24))
    bm_add_prism(bm_cloak, (0.0, 0.0, 1.54), 0.12, 0.11, 0.20, segs=10)
    finish_bm(bm_cloak, "scout_night_cloak", mats["cloak"], smooth=True, uv_meters=1.6)

    # Iconic wide-brimmed Northern Song conical bamboo rain hat (斗笠)
    bm_hat = bmesh.new()
    bm_add_prism(bm_hat, (0.0, 0.0, 1.70), 0.44, 0.05, 0.20, segs=14)
    finish_bm(bm_hat, "scout_bamboo_hat", mats["reed"], smooth=True, uv_meters=1.0)

    # Modern suppressed tactical carbine aimed straight forward (+Y -> glTF -Z)
    bm_gun = bmesh.new()
    bm_add_box(bm_gun, (0.19, 0.30, 1.18), (0.07, 0.46, 0.11))
    bm_add_prism(bm_gun, (0.19, 0.66, 1.20), 0.026, 0.026, 0.30, segs=8, rot=Matrix.Rotation(math.pi * 0.5, 4, "X"))
    bm_add_box(bm_gun, (0.19, 0.28, 1.26), (0.05, 0.14, 0.05))  # optic
    finish_bm(bm_gun, "scout_suppressed_rifle", mats["iron_dark"], uv_meters=0.8)
    export_glb("operative_scout_v1.glb")


def main() -> None:
    print(f"Building 12 Northern Song GLB assets into {OUT_DIR} ...")
    mats = init_materials()
    build_relay_gatehouse(mats)
    build_watchtower(mats, double_eave=False, filename="song_watchtower_v1.glb")
    build_watchtower(mats, double_eave=True, filename="song_double_watchtower_v1.glb")
    build_eaves_canopy()
    build_granary_hall()
    build_granary_roof()
    build_rammed_earth_wall()
    build_courtyard_gate_pillar()
    build_oil_lantern()
    build_supply_crate()
    build_jin_heavy_sentry()
    build_operative_scout()
    print("All 12 Northern Song GLB assets exported cleanly.")


if __name__ == "__main__":
    main()
