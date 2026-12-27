"""VS-4 Sculpted Hero Characters: Operative Scout & Jin Heavy Sentry (facing Blender +Y -> glTF -Z)."""

from __future__ import annotations

import math
import bpy
import bmesh
from mathutils import Vector, Matrix

import build_qinghe_assets as core


_BONE_SPECS = [
    ("root", None, (0.0, 0.0, 0.0), (0.0, 0.0, 0.22)),
    ("pelvis", "root", (0.0, 0.0, 0.72), (0.0, 0.0, 0.94)),
    ("spine", "pelvis", (0.0, 0.0, 0.94), (0.0, 0.0, 1.18)),
    ("chest", "spine", (0.0, 0.0, 1.18), (0.0, 0.0, 1.44)),
    ("head", "chest", (0.0, 0.0, 1.44), (0.0, 0.0, 1.82)),
    ("arm_l", "chest", (-0.22, 0.0, 1.34), (-0.26, 0.14, 1.18)),
    ("forearm_l", "arm_l", (-0.26, 0.14, 1.18), (-0.24, 0.36, 1.18)),
    ("arm_r", "chest", (0.22, 0.0, 1.34), (0.28, 0.12, 1.18)),
    ("forearm_r", "arm_r", (0.28, 0.12, 1.18), (0.26, 0.30, 1.18)),
    ("leg_l", "pelvis", (-0.12, 0.0, 0.70), (-0.12, 0.02, 0.04)),
    ("leg_r", "pelvis", (0.12, 0.0, 0.70), (0.12, -0.02, 0.04)),
]


def _smoothstep(a: float, b: float, x: float) -> float:
    t = max(0.0, min(1.0, (x - a) / max(b - a, 1e-5)))
    return t * t * (3.0 - 2.0 * t)


def _attach_humanoid_rig(objs: list[bpy.types.Object], rig_name: str, fixed_map: dict[str, str]) -> None:
    arm_data = bpy.data.armatures.new(rig_name)
    arm_obj = bpy.data.objects.new(rig_name, arm_data)
    bpy.context.collection.objects.link(arm_obj)
    bpy.ops.object.select_all(action="DESELECT")
    arm_obj.select_set(True)
    bpy.context.view_layer.objects.active = arm_obj
    bpy.ops.object.mode_set(mode="EDIT")
    created_bones = {}
    for bname, parent_name, head, tail in _BONE_SPECS:
        b = arm_data.edit_bones.new(bname)
        b.head = Vector(head)
        b.tail = Vector(tail)
        if parent_name is not None:
            b.parent = created_bones[parent_name]
        created_bones[bname] = b
    bpy.ops.object.mode_set(mode="OBJECT")

    for obj in objs:
        obj.parent = arm_obj
        mod = obj.modifiers.new(name="Armature", type="ARMATURE")
        mod.object = arm_obj
        vgroups = {bname: obj.vertex_groups.new(name=bname) for bname, _, _, _ in _BONE_SPECS}
        fixed_bone = fixed_map.get(obj.name)
        for v in obj.data.vertices:
            if fixed_bone is not None:
                vgroups[fixed_bone].add([v.index], 1.0, "REPLACE")
                continue
            x, y, z = v.co.x, v.co.y, v.co.z
            weights: dict[str, float] = {}
            if z < 0.72:
                leg = "leg_l" if x < 0.0 else "leg_r"
                hip_blend = _smoothstep(0.54, 0.74, z)
                weights[leg] = 1.0 - hip_blend * 0.45
                weights["pelvis"] = hip_blend * 0.45
            elif z >= 1.44:
                neck_blend = _smoothstep(1.44, 1.54, z)
                weights["head"] = neck_blend
                weights["chest"] = 1.0 - neck_blend
            elif abs(x) > 0.215 and z > 1.06 and z < 1.42:
                is_l = x < 0.0
                fa_blend = _smoothstep(0.08, 0.24, y)
                weights["forearm_l" if is_l else "forearm_r"] = fa_blend
                weights["arm_l" if is_l else "arm_r"] = 1.0 - fa_blend
            elif z < 0.98:
                sp = _smoothstep(0.84, 0.98, z)
                weights["pelvis"] = 1.0 - sp
                weights["spine"] = sp
            elif z < 1.22:
                ch = _smoothstep(1.08, 1.22, z)
                weights["spine"] = 1.0 - ch
                weights["chest"] = ch
            else:
                weights["chest"] = 1.0
            total = sum(weights.values())
            for bname, w in weights.items():
                if w > 1e-4:
                    vgroups[bname].add([v.index], w / max(total, 1e-5), "REPLACE")


def build_operative_scout() -> None:
    core.clear_scene()
    mats = core.init_materials()

    bm_cloak = bmesh.new()
    bm_wrap = bmesh.new()
    bm_gun = bmesh.new()
    bm_bronze = bmesh.new()
    bm_hat = bmesh.new()

    # Staggered athletic combat stance (boots flush at z = 0.0)
    legs = [
        (-0.115, 0.055, -0.095, 0.03),  # left forward foot
        (0.115, -0.055, 0.095, -0.02),  # right braced foot
    ]
    for fx, fy, hx, hy in legs:
        core.bm_add_bevel_box(bm_gun, (fx, fy + 0.04, 0.055), (0.115, 0.24, 0.11), bevel=0.02)
        core.bm_add_tube_chain(
            bm_cloak,
            [
                ((fx, fy, 0.09), 0.068),
                ((fx * 0.96, fy * 0.65 + 0.03, 0.36), 0.078),  # calf w/ cloth shin wraps
                ((hx, hy, 0.66), 0.088),
            ],
            segs=8,
        )
        # Shin-wrap cross bands (绑腿)
        for wz in (0.18, 0.26, 0.34):
            core.bm_add_prism(bm_wrap, (fx, fy * 0.8 + 0.02, wz), 0.082, 0.080, 0.035, segs=8)

    # Sculpted lofted flowing night cloak (7 rings with vertical drapery folds & wind-swept rear flare)
    cloak_specs = [
        (0.46, 0.30, 0.25, -0.10, 0.032),
        (0.64, 0.27, 0.22, -0.08, 0.026),
        (0.84, 0.23, 0.18, -0.04, 0.018),
        (1.02, 0.21, 0.16, -0.01, 0.012),
        (1.22, 0.24, 0.17, 0.00, 0.014),
        (1.38, 0.22, 0.15, 0.00, 0.010),
        (1.48, 0.13, 0.12, 0.01, 0.006),
    ]
    n_seg = 16
    rings = []
    for z, rx, ry, y_off, fold_amp in cloak_specs:
        ring = []
        for s in range(n_seg):
            ang = 2.0 * math.pi * s / n_seg
            fold = fold_amp * math.sin(ang * 7.0 + z * 1.4) + fold_amp * 0.45 * math.cos(ang * 5.0)
            # Slight back wind sweep (-Y)
            sweep = max(0.0, -math.sin(ang)) * (0.06 if z < 0.85 else 0.015)
            ring.append(((rx + fold) * math.cos(ang), y_off - sweep + (ry + fold) * math.sin(ang), z))
        rings.append(ring)
    core.bm_add_loft_rings(bm_cloak, rings, cap_bot=True, cap_top=True)

    # Layered shoulder capelet / mantle (披肩)
    mantle_rings = []
    for z, rx, ry, y_off, amp in [
        (1.14, 0.33, 0.24, -0.04, 0.020),
        (1.28, 0.29, 0.21, -0.02, 0.014),
        (1.43, 0.20, 0.16, 0.00, 0.008),
    ]:
        ring = []
        for s in range(14):
            ang = 2.0 * math.pi * s / 14
            dr = amp * math.sin(ang * 6.0)
            ring.append(((rx + dr) * math.cos(ang), y_off + (ry + dr) * math.sin(ang), z))
        mantle_rings.append(ring)
    core.bm_add_loft_rings(bm_cloak, mantle_rings, cap_bot=True, cap_top=True)

    # Raised collar scarf + hooded head
    core.bm_add_lathe(
        bm_cloak,
        (0.0, 0.0),
        [(0.135, 1.44), (0.128, 1.54), (0.118, 1.66), (0.088, 1.73)],
        segs=10,
    )
    # Utility belt, buckle, hip pouch & angled dagger scabbard
    core.bm_add_prism(bm_gun, (0.0, -0.01, 0.94), 0.228, 0.228, 0.075, segs=12)
    core.bm_add_box(bm_bronze, (0.0, 0.215, 0.94), (0.075, 0.04, 0.068))
    core.bm_add_bevel_box(bm_wrap, (-0.23, 0.02, 0.90), (0.09, 0.15, 0.14), bevel=0.015)
    core.bm_add_bevel_box(bm_wrap, (0.0, -0.22, 0.90), (0.18, 0.09, 0.12), bevel=0.015)
    drot = Matrix.Rotation(0.55, 4, "X") @ Matrix.Rotation(0.22, 4, "Y")
    core.bm_add_bevel_box(bm_gun, (-0.20, -0.14, 0.80), (0.045, 0.06, 0.36), bevel=0.008, rot=drot)

    # Articulated two-handed low-ready arms gripping suppressed carbine
    core.bm_add_tube_chain(
        bm_cloak,
        [((0.22, 0.0, 1.34), 0.072), ((0.27, 0.14, 1.17), 0.062), ((0.18, 0.27, 1.16), 0.052)],
        segs=7,
    )
    core.bm_add_tube_chain(
        bm_cloak,
        [((-0.22, 0.02, 1.34), 0.072), ((-0.16, 0.24, 1.18), 0.060), ((0.14, 0.44, 1.18), 0.048)],
        segs=7,
    )

    # Detailed suppressed tactical carbine (aimed straight +Y -> glTF -Z)
    core.bm_add_bevel_box(bm_gun, (0.17, 0.14, 1.18), (0.055, 0.20, 0.11), bevel=0.008)  # buttstock
    core.bm_add_bevel_box(bm_gun, (0.17, 0.34, 1.20), (0.068, 0.28, 0.095), bevel=0.009)  # receiver
    core.bm_add_box(bm_gun, (0.17, 0.25, 1.11), (0.042, 0.06, 0.12), rot=Matrix.Rotation(-0.32, 4, "X"))  # pistol grip
    core.bm_add_box(bm_gun, (0.17, 0.37, 1.08), (0.036, 0.075, 0.17), rot=Matrix.Rotation(0.24, 4, "X"))  # curved mag
    core.bm_add_bevel_box(bm_gun, (0.17, 0.56, 1.20), (0.054, 0.24, 0.068), bevel=0.008)  # rail handguard
    core.bm_add_prism(bm_gun, (0.17, 0.80, 1.20), 0.026, 0.026, 0.28, segs=8, rot=Matrix.Rotation(math.pi * 0.5, 4, "X"))  # suppressor
    core.bm_add_bevel_box(bm_gun, (0.17, 0.33, 1.275), (0.048, 0.11, 0.055), bevel=0.006)  # reflex optic

    # Woven conical Northern Song bamboo rain hat (斗笠) with raised radial ribs
    hat_profile = [(0.45, 1.615), (0.37, 1.665), (0.24, 1.735), (0.11, 1.795), (0.028, 1.825)]
    core.bm_add_lathe(bm_hat, (0.0, 0.0), hat_profile, segs=16, cap_bot=True, cap_top=True)
    core.bm_add_lathe(bm_hat, (0.0, 0.0), [(0.055, 1.815), (0.040, 1.842), (0.015, 1.848)], segs=10)
    for k in range(12):
        ang = 2.0 * math.pi * k / 12.0
        ca, sa = math.cos(ang), math.sin(ang)
        rib_pts = [((r * ca, r * sa, z + 0.008), 0.011) for r, z in hat_profile]
        core.bm_add_tube_chain(bm_hat, rib_pts, segs=4, cap_ends=True)

    core.add_mesh_part(bm_cloak, "scout_night_cloak", mats["cloak"], smooth=True, uv_meters=1.6)
    core.add_mesh_part(bm_wrap, "scout_pouches_wraps", mats["timber_dark"], uv_meters=0.8)
    core.add_mesh_part(bm_hat, "scout_bamboo_hat", mats["reed"], smooth=True, uv_meters=1.0)
    core.add_mesh_part(bm_gun, "scout_suppressed_rifle", mats["iron_dark"], uv_meters=0.8)
    core.add_mesh_part(bm_bronze, "scout_belt_buckle", mats["gilded_bronze"], uv_meters=0.6)
    core.export_glb(
        "operative_scout_v1.glb",
        rig_fn=lambda objs: _attach_humanoid_rig(
            objs,
            "scout_armature",
            {
                "scout_bamboo_hat": "head",
                "scout_belt_buckle": "pelvis",
                "scout_pouches_wraps": "pelvis",
                "scout_suppressed_rifle": "chest",
            },
        ),
    )


def build_jin_heavy_sentry() -> None:
    core.clear_scene()
    mats = core.init_materials()

    bm_armor = bmesh.new()
    bm_gold = bmesh.new()
    bm_sash = bmesh.new()
    bm_spear = bmesh.new()
    bm_blade = bmesh.new()
    bm_lglow = bmesh.new()
    bm_lframe = bmesh.new()

    # Grounded heavy stance: armored leather boots, contoured greaves (护胫) & knee poleyns
    for sx in (-0.13, 0.13):
        core.bm_add_bevel_box(bm_armor, (sx, 0.04, 0.06), (0.135, 0.25, 0.12), bevel=0.02)
        core.bm_add_tube_chain(
            bm_armor,
            [((sx, 0.0, 0.10), 0.082), ((sx, 0.01, 0.36), 0.094), ((sx, 0.0, 0.66), 0.102)],
            segs=8,
        )
        core.bm_add_bevel_box(bm_gold, (sx, 0.095, 0.48), (0.095, 0.045, 0.11), bevel=0.015)

    # 3-tier flared overlapping lamellar skirt (甲裙)
    for z0, z1, bot_xy, top_xy in [
        (0.56, 0.72, (0.56, 0.42), (0.48, 0.36)),
        (0.70, 0.85, (0.50, 0.38), (0.43, 0.32)),
        (0.83, 0.98, (0.44, 0.34), (0.39, 0.29)),
    ]:
        core.bm_add_taper_box(bm_armor, (0.0, 0.0), z0, z1, bot_xy, top_xy)

    # Anatomically contoured chest cuirass (胸甲)
    cuirass_rings = []
    for z, rx, ry in [(0.96, 0.20, 0.145), (1.14, 0.23, 0.165), (1.32, 0.26, 0.172), (1.45, 0.22, 0.145)]:
        ring = []
        for s in range(12):
            ang = 2.0 * math.pi * s / 12.0
            ring.append((rx * math.cos(ang), ry * math.sin(ang), z))
        cuirass_rings.append(ring)
    core.bm_add_loft_rings(bm_armor, cuirass_rings, cap_bot=True, cap_top=True)

    # Front & back gilded bronze breastplate mirrors (护心镜)
    rot_x = Matrix.Rotation(math.pi * 0.5, 4, "X")
    for fy in (0.168, -0.168):
        core.bm_add_prism(bm_gold, (0.0, fy, 1.24), 0.095, 0.088, 0.032, segs=10, rot=rot_x)

    # Layered curved shoulder pauldrons (披膊)
    for sx in (-1.0, 1.0):
        for off_z, r_b, r_t in [(1.39, 0.16, 0.11), (1.30, 0.15, 0.12)]:
            core.bm_add_prism(
                bm_armor,
                (sx * 0.29, 0.0, off_z),
                r_b,
                r_t,
                0.11,
                segs=8,
                rot=Matrix.Rotation(sx * -0.35, 4, "Y"),
            )

    # Articulated arms: left reaching forward (+Y) to lantern, right holding halberd
    core.bm_add_tube_chain(
        bm_armor,
        [((-0.26, 0.02, 1.32), 0.072), ((-0.29, 0.20, 1.24), 0.064), ((-0.28, 0.38, 1.24), 0.056)],
        segs=7,
    )
    core.bm_add_tube_chain(
        bm_armor,
        [((0.26, 0.0, 1.32), 0.072), ((0.32, 0.09, 1.19), 0.064), ((0.34, 0.16, 1.18), 0.056)],
        segs=7,
    )

    # Armored gorget / neck collar seamlessly bridging chest -> helmet (ZERO neck gap!)
    core.bm_add_lathe(bm_armor, (0.0, 0.0), [(0.135, 1.43), (0.125, 1.50), (0.120, 1.56)], segs=10)
    # Fluted Song/Jin conical iron helmet (兜鍪) + brow visor + flared 顿项 neck curtain
    core.bm_add_lathe(
        bm_armor,
        (0.0, 0.0),
        [(0.185, 1.54), (0.175, 1.61), (0.155, 1.68), (0.115, 1.75), (0.055, 1.80)],
        segs=12,
    )
    # Rear/side lamellar cheek & neck guard (顿项)
    curtain_rings = []
    for z, r in [(1.46, 0.195), (1.56, 0.172)]:
        ring = []
        for s in range(9):
            ang = math.pi * 0.72 + (math.pi * 1.56) * (s / 8.0)  # wraps back & sides
            ring.append((r * math.cos(ang), r * math.sin(ang) - 0.02, z))
        curtain_rings.append(ring)
    core.bm_add_loft_rings(bm_armor, curtain_rings, cap_bot=False, cap_top=False, closed=False)
    # Brow visor ridge + bronze helmet spire
    core.bm_add_bevel_box(bm_gold, (0.0, 0.16, 1.61), (0.19, 0.055, 0.036), bevel=0.008)
    core.bm_add_lathe(bm_gold, (0.0, 0.0), [(0.048, 1.79), (0.032, 1.84), (0.015, 1.89)], segs=8)

    # Thick crimson silk waist sash (红锦束带) + front waist flap + bronze belt plaque + flowing helmet plume (红缨)
    core.bm_add_prism(bm_sash, (0.0, 0.0, 0.96), 0.242, 0.232, 0.105, segs=12)
    core.bm_add_box(bm_gold, (0.0, 0.228, 0.96), (0.09, 0.04, 0.075))
    core.bm_add_bevel_box(bm_sash, (0.0, 0.195, 0.78), (0.18, 0.038, 0.28), bevel=0.008)
    core.bm_add_tube_chain(
        bm_sash,
        [((0.0, -0.02, 1.86), 0.042), ((0.0, -0.09, 1.79), 0.052), ((0.0, -0.14, 1.66), 0.034)],
        segs=7,
    )

    # Song hooked halberd (钩镰枪) in right hand (x=0.34, y=0.16)
    core.bm_add_prism(bm_blade, (0.34, 0.16, 0.05), 0.030, 0.022, 0.10, segs=6)  # butt ferrule
    core.bm_add_prism(bm_spear, (0.34, 0.16, 1.04), 0.023, 0.022, 1.92, segs=6)
    # Curved side hook blade + leaf-shaped spearhead
    core.bm_add_taper_box(bm_blade, (0.34, 0.16), 1.96, 2.30, (0.068, 0.028), (0.009, 0.010))
    core.bm_add_tube_chain(
        bm_blade,
        [((0.34, 0.16, 1.94), 0.022), ((0.44, 0.16, 2.02), 0.018), ((0.47, 0.16, 2.12), 0.010)],
        segs=5,
    )
    # Crimson shaft tassel (枪缨)
    core.bm_add_prism(bm_sash, (0.34, 0.16, 1.88), 0.055, 0.024, 0.16, segs=7)

    # Left gauntlet bronze carrying hook + hexagonal oiled-paper patrol lantern at (-0.28, 0.38, 1.07)
    core.bm_add_tube_chain(
        bm_lframe,
        [((-0.28, 0.38, 1.25), 0.016), ((-0.28, 0.42, 1.21), 0.014), ((-0.28, 0.38, 1.18), 0.014)],
        segs=5,
    )
    core.bm_add_lantern(bm_lglow, bm_lframe, (-0.28, 0.38, 1.07), scale=0.70, bracket_back_y=0.0)

    core.add_mesh_part(bm_armor, "sentry_lamellar_armor", mats["iron"], smooth=True, uv_meters=1.1)
    core.add_mesh_part(bm_gold, "sentry_gilded_accents", mats["gilded_bronze"], smooth=True, uv_meters=0.8)
    core.add_mesh_part(bm_sash, "sentry_vermilion_sash", mats["crimson_trim"], smooth=True)
    core.add_mesh_part(bm_spear, "sentry_spear_shaft", mats["timber_dark"])
    core.add_mesh_part(bm_blade, "sentry_spear_blade", mats["bronze"])
    core.add_mesh_part(bm_lglow, "sentry_lantern_glow", mats["lantern_glow"], cast_ao=False)
    core.add_mesh_part(bm_lframe, "sentry_lantern_frame", mats["bronze"])
    core.export_glb(
        "jin_heavy_sentry_v1.glb",
        rig_fn=lambda objs: _attach_humanoid_rig(
            objs,
            "sentry_armature",
            {
                "sentry_spear_shaft": "forearm_r",
                "sentry_spear_blade": "forearm_r",
                "sentry_lantern_glow": "forearm_l",
                "sentry_lantern_frame": "forearm_l",
            },
        ),
    )


def build_all() -> None:
    build_operative_scout()
    build_jin_heavy_sentry()
