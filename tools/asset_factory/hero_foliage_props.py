"""VS-4 Organic Northern Song Foliage (gnarled pines, bamboo blades) & Hero Courtyard Props."""

from __future__ import annotations

import math
import bmesh
from mathutils import Vector, Matrix

import build_qinghe_assets as core


def _add_pine_needle_rosette(
    bm: bmesh.types.BMesh,
    center: tuple[float, float, float],
    radius_xy: float,
    thickness: float,
    seed: int,
    tilt_x: float = 0.0,
    tilt_y: float = 0.0,
) -> None:
    """Organic multi-lobed starburst pine needle-tuft cluster (NO UFO discs!)."""
    rot = Matrix.Rotation(tilt_x, 4, "X") @ Matrix.Rotation(tilt_y, 4, "Y")
    c = Vector(center)
    segs = 9
    rings = []
    # 3 ruffled irregular rings for spiky horizontal pine bough silhouette
    for k, (rz_f, z_f, amp) in enumerate([(0.52, -0.42, 0.24), (1.00, 0.04, 0.36), (0.48, 0.56, 0.28)]):
        ring = []
        for s in range(segs):
            ang = 2.0 * math.pi * s / segs + seed * 0.43 + k * 0.18
            # Sharp spiky lobe modulation
            lobe = 1.0 + amp * math.sin(ang * 4.0 + seed * 1.7) + 0.16 * math.cos(ang * 7.0 - seed * 0.9)
            r = radius_xy * rz_f * lobe
            dz = thickness * 1.35 * (z_f + 0.14 * math.sin(ang * 5.0 + seed * 2.1))
            pt = c + (rot @ Vector((math.cos(ang) * r, math.sin(ang) * r, dz)))
            ring.append((pt.x, pt.y, pt.z))
        rings.append(ring)
    core.bm_add_loft_rings(bm, rings, cap_bot=True, cap_top=True)


def build_pine_tree() -> None:
    core.clear_scene()
    mats = core.init_materials()
    bm_trunk = bmesh.new()
    bm_fol = bmesh.new()

    # Flared grasping mountain roots
    for ang, rlen in [(0.2, 0.95), (1.9, 0.85), (3.4, 0.92), (5.0, 0.82)]:
        ca, sa = math.cos(ang), math.sin(ang)
        core.bm_add_tube_chain(
            bm_trunk,
            [((ca * 0.12, sa * 0.12, 0.46), 0.14), ((ca * rlen * 0.55, sa * rlen * 0.55, 0.14), 0.09), ((ca * rlen, sa * rlen, 0.01), 0.042)],
            segs=5,
        )

    # Gnarled sweeping trunk spline with subtle organic bark displacement
    trunk_pts = [
        ((0.0, 0.0, 0.0), 0.28),
        ((0.18, 0.06, 1.15), 0.23),
        ((0.28, -0.05, 2.25), 0.19),
        ((-0.14, 0.12, 3.45), 0.155),
        ((0.10, 0.06, 4.70), 0.115),
        ((0.22, -0.08, 5.75), 0.075),
        ((0.04, 0.02, 6.45), 0.042),
    ]
    core.bm_add_tube_chain(bm_trunk, trunk_pts, segs=7, twist=0.8, bark_amp=0.14)

    # 5 sweeping asymmetric main limbs + crooked sub-branches + 28 spiky needle rosettes
    boughs = [
        ((0.10, 0.02, 2.95), (-0.85, 0.22, 3.25), (-1.65, 0.36, 3.48), 0.92),
        ((-0.05, 0.08, 3.65), (0.92, -0.18, 3.92), (1.72, -0.35, 4.18), 0.98),
        ((-0.10, 0.06, 4.35), (-0.68, -0.45, 4.68), (-1.28, -0.78, 4.92), 0.88),
        ((0.12, 0.04, 5.00), (0.55, 0.56, 5.26), (1.02, 0.92, 5.45), 0.82),
        ((0.08, -0.02, 5.85), (0.04, 0.04, 6.32), (0.0, 0.02, 6.62), 0.90),
    ]
    seed = 1
    for p0, p1, p2, sc in boughs:
        core.bm_add_tube_chain(bm_trunk, [(p0, 0.092 * sc), (p1, 0.062 * sc), (p2, 0.032 * sc)], segs=5)
        v1, v2 = Vector(p1), Vector(p2)
        for dx, dy, dz, rxy, thk, tx, ty in [
            (0.0, 0.0, 0.14, 0.72 * sc, 0.26 * sc, 0.08, -0.06),
            (-0.46 * sc, 0.26 * sc, 0.04, 0.62 * sc, 0.22 * sc, -0.14, 0.10),
            (0.44 * sc, -0.24 * sc, 0.08, 0.60 * sc, 0.22 * sc, 0.10, 0.14),
            (-0.22 * sc, -0.42 * sc, -0.06, 0.56 * sc, 0.20 * sc, -0.12, -0.12),
            (0.28 * sc, 0.36 * sc, 0.20, 0.54 * sc, 0.22 * sc, 0.08, -0.10),
        ]:
            # Small twig connecting limb to cluster
            if abs(dx) > 0.2:
                core.bm_add_tube_chain(bm_trunk, [(tuple(v1.lerp(v2, 0.55)), 0.028), ((v2.x + dx * 0.75, v2.y + dy * 0.75, v2.z + dz - 0.04), 0.015)], segs=4)
            _add_pine_needle_rosette(bm_fol, (v2.x + dx, v2.y + dy, v2.z + dz), rxy, thk, seed, tx, ty)
            seed += 1
        # Extra inner filler rosette along mid-limb
        _add_pine_needle_rosette(bm_fol, (v1.x, v1.y, v1.z + 0.18), 0.58 * sc, 0.22 * sc, seed, 0.05, 0.08)
        seed += 1

    core.add_mesh_part(bm_trunk, "pine_trunk", mats["timber_dark"], smooth=True, uv_meters=1.6)
    core.add_mesh_part(bm_fol, "pine_canopy", mats["pine"], smooth=False, uv_meters=1.8)
    core.export_glb("song_pine_tree_v1.glb")


def _add_bamboo_leaf_blade(bm: bmesh.types.BMesh, origin: Vector, yaw: float, droop: float, length: float, width: float) -> None:
    rot = Matrix.Rotation(yaw, 4, "Z") @ Matrix.Rotation(droop, 4, "X")
    v0 = bm.verts.new(origin + (rot @ Vector((0.0, 0.0, 0.0))))
    v1 = bm.verts.new(origin + (rot @ Vector((-width * 0.5, length * 0.38, 0.03))))
    v2 = bm.verts.new(origin + (rot @ Vector((width * 0.5, length * 0.38, 0.03))))
    v3 = bm.verts.new(origin + (rot @ Vector((0.0, length, -length * 0.18))))
    bm.faces.new([v0, v2, v3, v1])


def build_bamboo_clump() -> None:
    core.clear_scene()
    mats = core.init_materials()
    bm_stalk = bmesh.new()
    bm_leaf = bmesh.new()

    culms = [
        (0.0, 0.0, 4.9, 0.18, 0.10),
        (0.36, 0.22, 4.2, -0.22, 0.16),
        (-0.34, 0.18, 5.1, 0.24, -0.14),
        (0.18, -0.34, 3.8, -0.16, -0.24),
        (-0.22, -0.28, 4.5, 0.14, 0.20),
        (0.48, -0.10, 3.6, -0.25, 0.10),
        (-0.46, -0.08, 4.3, 0.20, 0.18),
    ]
    for ci, (sx, sy, h, bx, by) in enumerate(culms):
        pts = []
        for k in range(6):
            t = k / 5.0
            bend = t * t
            pts.append(((sx + bx * bend * 2.2, sy + by * bend * 2.2, h * t), 0.052 * (1.0 - 0.42 * t)))
        core.bm_add_tube_chain(bm_stalk, pts, segs=6)
        # Raised bamboo node rings (竹节) & cascading lanceolate leaf sprays on upper tiers
        for k in range(1, 6):
            px, py, pz = pts[k][0]
            rr = pts[k][1]
            core.bm_add_prism(bm_stalk, (px, py, pz), rr * 1.24, rr * 1.24, 0.045, segs=6)
            if k >= 3:
                node_v = Vector((px, py, pz))
                for s in range(3):
                    yaw = ci * 1.1 + k * 1.4 + s * (2.0 * math.pi / 3.0)
                    twig_end = node_v + Vector((math.cos(yaw) * 0.42, math.sin(yaw) * 0.42, 0.22))
                    core.bm_add_tube_chain(bm_stalk, [(tuple(node_v), 0.012), (tuple(twig_end), 0.008)], segs=4)
                    # Spray of 5 tapered curved lanceolate leaf blades per twig
                    for bi in range(5):
                        lyaw = yaw + (bi - 2) * 0.42
                        droop = 0.28 + abs(bi - 2) * 0.14
                        _add_bamboo_leaf_blade(bm_leaf, twig_end, lyaw, droop, 0.56 - abs(bi - 2) * 0.06, 0.115)

    core.add_mesh_part(bm_stalk, "bamboo_stalks", mats["pine"], smooth=True, uv_meters=1.2)
    core.add_mesh_part(bm_leaf, "bamboo_leaves", mats["pine"], smooth=False, uv_meters=1.2)
    core.export_glb("song_bamboo_clump_v1.glb")


def build_moss_rock() -> None:
    core.clear_scene()
    mats = core.init_materials()
    bm = bmesh.new()
    specs = [
        ((0.0, 0.0, 0.34), (0.85, 0.62, 0.44), 1),
        ((0.36, -0.18, 0.48), (0.52, 0.44, 0.56), 2),
        ((-0.44, 0.22, 0.26), (0.46, 0.40, 0.34), 3),
    ]
    for (cx, cy, cz), (sx, sy, sz), sd in specs:
        rings = []
        for zf, rf in [(-0.78, 0.85), (-0.25, 1.05), (0.35, 0.90), (0.85, 0.44)]:
            ring = []
            for s in range(9):
                ang = 2.0 * math.pi * s / 9.0 + sd * 0.7
                j = 1.0 + 0.24 * math.sin(ang * 3.0 + zf * 3.5 + sd) + 0.12 * math.cos(ang * 5.0 - sd)
                ring.append((cx + math.cos(ang) * sx * rf * j, cy + math.sin(ang) * sy * rf * j, max(0.0, cz + zf * sz)))
            rings.append(ring)
        core.bm_add_loft_rings(bm, rings, cap_bot=True, cap_top=True)
    core.add_mesh_part(bm, "moss_rock_stone", mats["limestone"], uv_meters=1.4)
    core.export_glb("song_moss_rock_v1.glb")


def build_wooden_cart() -> None:
    core.clear_scene()
    mats = core.init_materials()
    bm_wood = bmesh.new()
    bm_iron = bmesh.new()
    bm_sacks = bmesh.new()

    # Slatted flatbed + corner posts + rails + pulling shafts (+Y forward -> glTF -Z)
    for px in (-0.42, -0.21, 0.0, 0.21, 0.42):
        core.bm_add_bevel_box(bm_wood, (px, 0.0, 0.56), (0.17, 1.88, 0.08), bevel=0.01)
    for sx in (-0.48, 0.48):
        core.bm_add_box(bm_wood, (sx, 0.0, 0.90), (0.07, 1.84, 0.07))
        core.bm_add_box(bm_wood, (sx, 0.0, 0.72), (0.07, 1.84, 0.06))
        for sy in (-0.86, -0.28, 0.28, 0.86):
            core.bm_add_box(bm_wood, (sx, sy, 0.74), (0.07, 0.07, 0.36))
        core.bm_add_box(bm_wood, (sx, 1.40, 0.52), (0.075, 1.08, 0.075))
    core.bm_add_box(bm_wood, (0.0, -0.88, 0.82), (0.96, 0.07, 0.28))

    # Real hollow 10-spoke wooden wheels with curved felloes + iron tire bands
    rot_y = Matrix.Rotation(math.pi * 0.5, 4, "Y")
    for sx in (-0.64, 0.64):
        # Outer rim felloe ring built from 12 bevel segments
        segs = 12
        r_out, r_in = 0.46, 0.39
        for k in range(segs):
            a0 = 2.0 * math.pi * k / segs
            am = a0 + math.pi / segs
            seg_len = 2.0 * math.pi * r_out / segs + 0.02
            wrot = Matrix.Rotation(am, 4, "X")
            core.bm_add_box(bm_wood, (sx, math.cos(am) * (r_out + r_in) * 0.5, 0.46 + math.sin(am) * (r_out + r_in) * 0.5), (0.10, 0.07, seg_len), rot=wrot)
            core.bm_add_box(bm_iron, (sx, math.cos(am) * (r_out + 0.012), 0.46 + math.sin(am) * (r_out + 0.012)), (0.106, 0.024, seg_len + 0.01), rot=wrot)
        # Hub + 10 spokes
        core.bm_add_prism(bm_wood, (sx, 0.0, 0.46), 0.11, 0.11, 0.16, segs=10, rot=rot_y)
        for sp in range(10):
            ang = 2.0 * math.pi * sp / 10.0
            core.bm_add_box(bm_wood, (sx, math.cos(ang) * 0.23, 0.46 + math.sin(ang) * 0.23), (0.048, 0.34, 0.048), rot=Matrix.Rotation(ang, 4, "X"))
    core.bm_add_prism(bm_wood, (0.0, 0.0, 0.46), 0.06, 0.06, 1.44, segs=8, rot=rot_y)

    # Slumped pillowy grain sacks on cart bed
    for cx, cy, z0, r in [(-0.20, -0.26, 0.60, 0.28), (0.20, 0.08, 0.60, 0.27), (0.0, -0.06, 0.96, 0.26)]:
        core.bm_add_lathe(bm_sacks, (cx, cy), [(r * 0.88, z0), (r * 1.12, z0 + 0.16), (r * 0.96, z0 + 0.34), (r * 0.35, z0 + 0.44)], segs=10)

    core.add_mesh_part(bm_wood, "cart_timber_body", mats["crate"], uv_meters=1.4)
    core.add_mesh_part(bm_iron, "cart_iron_tires", mats["iron_dark"])
    core.add_mesh_part(bm_sacks, "cart_grain_sacks", mats["hemp"], smooth=True, uv_meters=1.0)
    core.export_glb("song_wooden_cart_v1.glb")


def build_grain_sack_stack() -> None:
    core.clear_scene()
    mats = core.init_materials()
    bm_sack = bmesh.new()
    bm_rope = bmesh.new()
    sacks = [
        ((-0.34, 0.0), 0.0, 0.48, 0.30, 1.15),
        ((0.30, 0.08), 0.0, 0.46, 0.29, 1.12),
        ((-0.02, -0.04), 0.38, 0.84, 0.28, 1.14),
        ((0.06, 0.12), 0.72, 1.14, 0.24, 1.08),
    ]
    for (cx, cy), z0, z1, r, sx_stretch in sacks:
        h = z1 - z0
        rings = []
        for zf, rf in [(0.0, 0.84), (0.28, 1.10), (0.62, 0.94), (0.84, 0.36), (1.0, 0.48)]:
            ring = []
            for s in range(10):
                ang = 2.0 * math.pi * s / 10.0
                w = 1.0 + 0.08 * math.sin(ang * 3.0 + cx * 4.0)
                ring.append((cx + math.cos(ang) * r * rf * sx_stretch * w, cy + math.sin(ang) * r * rf * w, z0 + h * zf))
            rings.append(ring)
        core.bm_add_loft_rings(bm_sack, rings, cap_bot=True, cap_top=True)
        core.bm_add_prism(bm_rope, (cx, cy, z0 + h * 0.84), r * 0.42, r * 0.42, 0.045, segs=8)
    core.add_mesh_part(bm_sack, "grain_sack_pile", mats["hemp"], smooth=True, uv_meters=1.0)
    core.add_mesh_part(bm_rope, "grain_sack_ropes", mats["timber_dark"])
    core.export_glb("song_grain_sack_stack_v1.glb")


def build_wine_jar_cluster() -> None:
    core.clear_scene()
    mats = core.init_materials()
    bm_jar = bmesh.new()
    bm_cap = bmesh.new()
    bm_rope = bmesh.new()
    jars = [
        ((0.0, 0.0), 0.34, 0.46, 0.21, 0.84),
        ((0.68, 0.26), 0.22, 0.32, 0.14, 0.62),
        ((-0.58, 0.30), 0.20, 0.28, 0.13, 0.54),
        ((0.26, -0.58), 0.24, 0.34, 0.15, 0.66),
    ]
    for (jx, jy), rb, rm, rt, h in jars:
        core.bm_add_lathe(
            bm_jar,
            (jx, jy),
            [
                (rb, 0.0),
                (rb * 1.18, h * 0.22),
                (rm, h * 0.48),
                (rm * 0.92, h * 0.68),
                (rt * 1.05, h * 0.84),
                (rt * 0.96, h * 0.92),
                (rt * 1.16, h * 0.98),
                (rt * 1.10, h * 1.02),
            ],
            segs=14,
        )
        # 2 shoulder lug handles
        for sx in (-1.0, 1.0):
            core.bm_add_box(bm_jar, (jx + sx * rm * 0.86, jy, h * 0.72), (0.06, 0.05, 0.11))
        # Crimson cloth seal cap tied with hemp cord (红布封口)
        core.bm_add_lathe(
            bm_cap,
            (jx, jy),
            [(rt * 1.24, h * 0.90), (rt * 1.20, h * 1.01), (rt * 0.96, h * 1.045), (0.02, h * 1.05)],
            segs=12,
        )
        core.bm_add_prism(bm_rope, (jx, jy, h * 0.91), rt * 1.27, rt * 1.27, 0.032, segs=12)

    core.add_mesh_part(bm_jar, "wine_jar_glazed", mats["ceramic"], smooth=True, uv_meters=1.0)
    core.add_mesh_part(bm_cap, "wine_jar_seal_caps", mats["crimson_trim"], smooth=True)
    core.add_mesh_part(bm_rope, "wine_jar_cords", mats["hemp"])
    core.export_glb("song_wine_jar_cluster_v1.glb")


def build_hitching_post() -> None:
    core.clear_scene()
    mats = core.init_materials()
    bm_stone = bmesh.new()
    core.bm_add_bevel_box(bm_stone, (0.0, 0.0, 0.08), (0.46, 0.46, 0.16), bevel=0.02)
    core.bm_add_taper_box(bm_stone, (0.0, 0.0), 0.16, 1.38, (0.28, 0.28), (0.22, 0.22))
    core.bm_add_lathe(bm_stone, (0.0, 0.0), [(0.16, 1.38), (0.14, 1.50), (0.06, 1.62)], segs=8)
    core.add_mesh_part(bm_stone, "hitching_pillar_stone", mats["limestone"], uv_meters=1.2)
    bm_trough = bmesh.new()
    core.bm_add_bevel_box(bm_trough, (1.15, 0.0, 0.28), (1.42, 0.64, 0.44), bevel=0.025)
    core.bm_add_bevel_box(bm_trough, (1.15, 0.0, 0.52), (1.50, 0.72, 0.08), bevel=0.015)
    core.add_mesh_part(bm_trough, "watering_trough_wood", mats["timber_dark"], uv_meters=1.3)
    core.export_glb("song_hitching_post_v1.glb")


def build_stone_lantern() -> None:
    core.clear_scene()
    mats = core.init_materials()
    bm_stone = bmesh.new()
    bm_glow = bmesh.new()

    # Hexagonal lotus-petal plinth & column
    core.bm_add_lathe(
        bm_stone,
        (0.0, 0.0),
        [
            (0.44, 0.0),
            (0.42, 0.16),
            (0.32, 0.26),
            (0.20, 0.34),
            (0.17, 0.96),
            (0.26, 1.04),
            (0.36, 1.12),
            (0.34, 1.18),
        ],
        segs=6,
    )
    # Carved pierced firebox posts + horizontal sill bar
    for k in range(6):
        ang = k * (math.pi / 3.0)
        px, py = math.cos(ang) * 0.22, math.sin(ang) * 0.22
        core.bm_add_box(bm_stone, (px, py, 1.36), (0.068, 0.068, 0.36))
    core.bm_add_prism(bm_stone, (0.0, 0.0, 1.54), 0.30, 0.30, 0.055, segs=6)

    # Curved upturned hexagonal pagoda capstone (宝盖) + corner scrolls (蕨手) + lotus finial (宝珠)
    core.bm_add_lathe(
        bm_stone,
        (0.0, 0.0),
        [(0.58, 1.56), (0.48, 1.62), (0.28, 1.72), (0.14, 1.80)],
        segs=6,
    )
    for k in range(6):
        ang = k * (math.pi / 3.0)
        ca, sa = math.cos(ang), math.sin(ang)
        core.bm_add_tube_chain(
            bm_stone,
            [((ca * 0.44, sa * 0.44, 1.60), 0.036), ((ca * 0.56, sa * 0.56, 1.62), 0.030), ((ca * 0.58, sa * 0.58, 1.71), 0.022)],
            segs=5,
        )
    core.bm_add_lathe(bm_stone, (0.0, 0.0), [(0.12, 1.80), (0.14, 1.87), (0.08, 1.95), (0.02, 2.02)], segs=8)

    core.bm_add_prism(bm_glow, (0.0, 0.0, 1.36), 0.145, 0.145, 0.30, segs=6)
    core.add_mesh_part(bm_stone, "stone_lantern_body", mats["limestone"], uv_meters=1.2)
    core.add_mesh_part(bm_glow, "stone_lantern_paper_glow", mats["lantern_glow"], cast_ao=False)
    core.export_glb("song_stone_lantern_v1.glb")


def build_banner_pole() -> None:
    core.clear_scene()
    mats = core.init_materials()
    bm_stone = bmesh.new()
    core.bm_add_lathe(bm_stone, (0.0, 0.0), [(0.44, 0.0), (0.40, 0.24), (0.30, 0.48), (0.20, 0.56)], segs=8)
    core.add_mesh_part(bm_stone, "banner_base_stone", mats["limestone"], uv_meters=1.2)

    bm_pole = bmesh.new()
    core.bm_add_lathe(bm_pole, (0.0, 0.0), [(0.088, 0.46), (0.072, 2.60), (0.056, 5.20)], segs=8)
    core.bm_add_box(bm_pole, (0.48, 0.0, 4.92), (0.98, 0.07, 0.07))
    core.add_mesh_part(bm_pole, "banner_timber_pole", mats["timber_dark"], smooth=True, uv_meters=1.4)

    bm_tip = bmesh.new()
    core.bm_add_lathe(bm_tip, (0.0, 0.0), [(0.068, 5.20), (0.078, 5.30), (0.016, 5.72)], segs=8)
    for rz in (1.6, 3.2, 4.86):
        core.bm_add_prism(bm_tip, (0.0, 0.0, rz), 0.088, 0.088, 0.055, segs=8)
    core.add_mesh_part(bm_tip, "banner_bronze_finial", mats["gilded_bronze"], smooth=True)

    # Multi-segment wind-rippled undulating crimson banner cloth with forked swallowtail tips
    bm_cloth = bmesh.new()
    rows = 9
    cols = 4
    w = 0.78
    z_top, z_bot = 4.88, 2.52
    front_grid, back_grid = [], []
    for r in range(rows):
        t = r / (rows - 1)  # 0 at top -> 1 at bottom swallowtail
        z = z_top + (z_bot - z_top) * t
        sway_y = 0.22 * (t ** 1.35) + 0.09 * math.sin(t * 7.2)
        f_row, b_row = [], []
        for c in range(cols):
            u = c / (cols - 1)
            x = 0.12 + u * w
            # Forked swallowtail notch on bottom row
            zc = z
            if r == rows - 1 and c in (1, 2):
                zc = z + 0.34
            wave = sway_y + 0.045 * math.sin(u * 4.5 + t * 5.0)
            f_row.append(bm_cloth.verts.new((x, wave + 0.022, zc)))
            b_row.append(bm_cloth.verts.new((x, wave - 0.022, zc)))
        front_grid.append(f_row)
        back_grid.append(b_row)
    for r in range(rows - 1):
        for c in range(cols - 1):
            bm_cloth.faces.new([front_grid[r][c], front_grid[r][c + 1], front_grid[r + 1][c + 1], front_grid[r + 1][c]])
            bm_cloth.faces.new([back_grid[r][c + 1], back_grid[r][c], back_grid[r + 1][c], back_grid[r + 1][c + 1]])
    for r in range(rows - 1):
        bm_cloth.faces.new([back_grid[r][0], front_grid[r][0], front_grid[r + 1][0], back_grid[r + 1][0]])
        bm_cloth.faces.new([front_grid[r][-1], back_grid[r][-1], back_grid[r + 1][-1], front_grid[r + 1][-1]])
    for c in range(cols - 1):
        bm_cloth.faces.new([front_grid[0][c], back_grid[0][c], back_grid[0][c + 1], front_grid[0][c + 1]])
        bm_cloth.faces.new([back_grid[-1][c], front_grid[-1][c], front_grid[-1][c + 1], back_grid[-1][c + 1]])
    core.add_mesh_part(bm_cloth, "banner_crimson_cloth", mats["crimson_trim"], smooth=True, uv_meters=1.2)
    core.export_glb("song_banner_pole_v1.glb")


def build_barricade_chevaux() -> None:
    core.clear_scene()
    mats = core.init_materials()
    bm = bmesh.new()
    core.bm_add_bevel_box(bm, (0.0, 0.0, 0.72), (3.44, 0.16, 0.16), bevel=0.02)
    for sx in (-1.35, -0.45, 0.45, 1.35):
        core.bm_add_prism(bm, (sx, 0.0, 0.72), 0.068, 0.018, 1.88, segs=6, rot=Matrix.Rotation(0.76, 4, "X"))
        core.bm_add_prism(bm, (sx, 0.0, 0.72), 0.068, 0.018, 1.88, segs=6, rot=Matrix.Rotation(-0.76, 4, "X"))
    core.add_mesh_part(bm, "chevaux_timber", mats["barricade"], uv_meters=1.3)
    core.export_glb("song_barricade_chevaux_v1.glb")


def build_stone_steps() -> None:
    core.clear_scene()
    mats = core.init_materials()
    bm = bmesh.new()
    # Beveled carved limestone steps + cheek walls + spiral scroll 抱鼓石 drum-stones
    core.bm_add_bevel_box(bm, (0.0, 0.0, 0.07), (4.62, 1.48, 0.14), bevel=0.02)
    core.bm_add_bevel_box(bm, (0.0, -0.24, 0.18), (4.22, 1.02, 0.12), bevel=0.02)
    core.bm_add_bevel_box(bm, (0.0, -0.48, 0.28), (3.82, 0.58, 0.10), bevel=0.02)
    rot_y = Matrix.Rotation(math.pi * 0.5, 4, "Y")
    for sx in (-2.05, 2.05):
        core.bm_add_bevel_box(bm, (sx, 0.20, 0.28), (0.46, 0.80, 0.56), bevel=0.03)
        core.bm_add_prism(bm, (sx, 0.24, 0.72), 0.24, 0.24, 0.30, segs=12, rot=rot_y)
        core.bm_add_prism(bm, (sx + 0.16, 0.24, 0.72), 0.12, 0.10, 0.05, segs=10, rot=rot_y)
        core.bm_add_prism(bm, (sx - 0.16, 0.24, 0.72), 0.12, 0.10, 0.05, segs=10, rot=rot_y)
    core.add_mesh_part(bm, "gatehouse_stone_steps", mats["limestone"], uv_meters=1.6)
    core.export_glb("song_stone_steps_v1.glb")


def build_supply_crate() -> None:
    core.clear_scene()
    mats = core.init_materials()
    bm_wood = bmesh.new()
    bm_iron = bmesh.new()
    # Core strictly within [-0.5..+0.5] for flush stacking!
    core.bm_add_box(bm_wood, (0.0, 0.0, 0.0), (0.86, 0.86, 0.88))
    # Corner framing stiles
    for sx in (-0.46, 0.46):
        for sy in (-0.46, 0.46):
            core.bm_add_box(bm_wood, (sx, sy, 0.0), (0.08, 0.08, 1.00))
    # Individual recessed wooden slats on 4 faces + top/bottom rims
    for sz in (-0.46, 0.46):
        for fy in (-0.46, 0.46):
            core.bm_add_box(bm_wood, (0.0, fy, sz), (1.00, 0.08, 0.08))
        for fx in (-0.46, 0.46):
            core.bm_add_box(bm_wood, (fx, 0.0, sz), (0.08, 1.00, 0.08))
    for sz in (-0.28, 0.0, 0.28):
        for fy in (-0.445, 0.445):
            core.bm_add_box(bm_wood, (0.0, fy, sz), (0.86, 0.04, 0.18))
        for fx in (-0.445, 0.445):
            core.bm_add_box(bm_wood, (fx, 0.0, sz), (0.04, 0.86, 0.18))
    # Forged iron straps + corner brackets
    for sz in (-0.34, 0.34):
        core.bm_add_box(bm_iron, (0.0, 0.0, sz), (0.995, 0.995, 0.048))
    for sx in (-0.475, 0.475):
        for sy in (-0.475, 0.475):
            for sz in (-0.475, 0.475):
                core.bm_add_box(bm_iron, (sx, sy, sz), (0.05, 0.05, 0.05))
    core.add_mesh_part(bm_wood, "crate_timber", mats["crate"], uv_meters=1.0)
    core.add_mesh_part(bm_iron, "crate_iron_straps", mats["iron_dark"], uv_meters=1.0)
    core.export_glb("supply_crate_v1.glb")


def build_oil_lantern() -> None:
    core.clear_scene()
    mats = core.init_materials()
    bm_glow, bm_frame = bmesh.new(), bmesh.new()
    core.bm_add_lantern(bm_glow, bm_frame, (0.0, 0.0, 0.0), scale=1.05, bracket_back_y=0.0)
    core.add_mesh_part(bm_glow, "oil_lantern_paper_glow", mats["lantern_glow"], cast_ao=False)
    core.add_mesh_part(bm_frame, "oil_lantern_bronze_frame", mats["bronze"])
    core.export_glb("oil_lantern_v1.glb")


def build_all() -> None:
    build_pine_tree()
    build_bamboo_clump()
    build_moss_rock()
    build_wooden_cart()
    build_grain_sack_stack()
    build_wine_jar_cluster()
    build_hitching_post()
    build_stone_lantern()
    build_banner_pole()
    build_barricade_chevaux()
    build_stone_steps()
    build_supply_crate()
    build_oil_lantern()
