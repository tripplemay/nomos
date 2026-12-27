"""VS-4 Hero Northern Song Architecture Builders (with cutaway interiors, 斗拱, 3D 筒瓦 ribs)."""

from __future__ import annotations

import math
import bmesh
from mathutils import Vector, Matrix

import build_qinghe_assets as core


def _add_lattice_window(
    bm_frame: bmesh.types.BMesh,
    bm_paper: bmesh.types.BMesh,
    center: tuple[float, float, float],
    width: float,
    height: float,
    facing_y: float = 1.0,
    depth: float = 0.14,
    bars: int = 5,
) -> None:
    """Recessed Northern Song vertical-bar 直棂窗 lattice window backed by soft oiled paper."""
    cx, cy, cz = center
    # Outer chamfered frame
    core.bm_add_box(bm_frame, (cx, cy, cz + height * 0.5), (width + 0.12, depth, 0.08))
    core.bm_add_box(bm_frame, (cx, cy, cz - height * 0.5), (width + 0.12, depth, 0.08))
    for sx in (-1.0, 1.0):
        core.bm_add_box(bm_frame, (cx + sx * width * 0.5, cy, cz), (0.08, depth, height))
    # Horizontal sill rail
    core.bm_add_box(bm_frame, (cx, cy + facing_y * 0.02, cz + height * 0.18), (width - 0.04, 0.05, 0.04))
    # Vertical mullions
    for i in range(bars):
        tx = -0.40 + 0.80 * (i / max(1, bars - 1))
        core.bm_add_box(bm_frame, (cx + tx * width, cy + facing_y * 0.02, cz), (0.036, 0.045, height - 0.08))
    # Subtle warm oiled-paper infill recessed behind bars
    core.bm_add_box(bm_paper, (cx, cy - facing_y * 0.035, cz), (width - 0.08, 0.025, height - 0.08))


def _add_studded_door_leaf(
    bm_leaf: bmesh.types.BMesh,
    bm_gold: bmesh.types.BMesh,
    bm_iron: bmesh.types.BMesh,
    hinge_xy: tuple[float, float],
    z_bot: float,
    width: float,
    height: float,
    yaw_rad: float,
    knocker_side: float,
) -> None:
    """Vermilion lacquered palace/relay door leaf with gilded bronze 门钉 studs, 铺首 ring & hinges."""
    rot = Matrix.Rotation(yaw_rad, 4, "Z")
    hinge = Vector((hinge_xy[0], hinge_xy[1], z_bot + height * 0.5))

    def put_box(target: bmesh.types.BMesh, lp: tuple[float, float, float], ls: tuple[float, float, float]) -> None:
        wp = hinge + (rot @ Vector(lp))
        core.bm_add_box(target, (wp.x, wp.y, wp.z), ls, rot=rot)

    dir_x = 1.0 if knocker_side > 0.0 else -1.0
    cx = dir_x * width * 0.5
    put_box(bm_leaf, (cx, 0.0, 0.0), (width, 0.09, height))
    # Raised perimeter frame stiles
    put_box(bm_leaf, (dir_x * 0.06, 0.02, 0.0), (0.10, 0.12, height))
    put_box(bm_leaf, (dir_x * (width - 0.06), 0.02, 0.0), (0.10, 0.12, height))
    # Forged iron hinge straps
    for hz in (-height * 0.34, height * 0.34):
        put_box(bm_iron, (dir_x * 0.24, 0.055, hz), (0.44, 0.03, 0.065))
        put_box(bm_iron, (dir_x * 0.24, -0.055, hz), (0.44, 0.03, 0.065))
    # Rows of gilded bronze door studs (门钉) on outer courtyard side (+Y local)
    for row in (-0.64, -0.22, 0.24, 0.66):
        for col in (0.24, 0.50, 0.76):
            for fy in (-0.058, 0.058):
                wp = hinge + (rot @ Vector((dir_x * col * width, fy, row)))
                core.bm_add_box(bm_gold, (wp.x, wp.y, wp.z), (0.054, 0.032, 0.054), rot=rot)
    # Bronze 铺首衔环 ring knocker
    kx = dir_x * (width * 0.78)
    for fy in (-0.068, 0.068):
        wp = hinge + (rot @ Vector((kx, fy, -0.02)))
        core.bm_add_prism(bm_gold, (wp.x, wp.y, wp.z), 0.085, 0.072, 0.030, segs=8, rot=rot @ Matrix.Rotation(math.pi * 0.5, 4, "X"))
        put_box(bm_gold, (kx, fy + (0.02 if fy > 0 else -0.02), -0.10), (0.10, 0.025, 0.09))


def build_relay_gatehouse() -> None:
    core.clear_scene()
    mats = core.init_materials()

    # ------------------------------------------------------------------
    # Lower Story (NON-CUTAWAY, z: 0..2.66m — zero "roof"/"cutaway" names)
    # ------------------------------------------------------------------
    bm_stone = bmesh.new()
    # 2-step beveled limestone 台基 plinth
    core.bm_add_bevel_box(bm_stone, (0.0, 0.0, 0.10), (10.0, 4.18, 0.20), bevel=0.03)
    core.bm_add_bevel_box(bm_stone, (0.0, 0.0, 0.26), (9.68, 3.88, 0.14), bevel=0.025)
    # Raised stone doorway threshold (门槛)
    core.bm_add_bevel_box(bm_stone, (0.0, 1.62, 0.39), (3.05, 0.28, 0.14), bevel=0.02)
    # 8 lathe-carved octagonal lotus column bases (柱础)
    for cx in (-4.4, -1.62, 1.62, 4.4):
        for cy in (-1.65, 1.65):
            core.bm_add_lathe(
                bm_stone,
                (cx, cy),
                [(0.31, 0.32), (0.29, 0.44), (0.23, 0.56)],
                segs=6,
            )
    core.add_mesh_part(bm_stone, "gatehouse_plinth", mats["limestone"], cast_ao=True, cutaway=False)

    bm_verm = bmesh.new()
    bm_gold = bmesh.new()
    bm_iron = bmesh.new()
    # Entasis-tapered vermilion columns
    for cx in (-4.4, -1.62, 1.62, 4.4):
        for cy in (-1.65, 1.65):
            core.bm_add_lathe(
                bm_verm,
                (cx, cy),
                [(0.195, 0.56), (0.200, 1.40), (0.172, 2.58)],
                segs=8,
            )
    # Gateway arch lintel + openwork 挂落 decorative valance
    core.bm_add_bevel_box(bm_verm, (0.0, 1.65, 2.48), (3.44, 0.34, 0.24), bevel=0.02)
    core.bm_add_box(bm_verm, (0.0, 1.65, 2.26), (2.92, 0.10, 0.08))
    for vx in (-1.15, -0.78, -0.40, 0.40, 0.78, 1.15):
        core.bm_add_box(bm_verm, (vx, 1.65, 2.34), (0.06, 0.08, 0.16))
    # Studded vermilion double gateway doors swung inward ~58° leaving clean central corridor
    _add_studded_door_leaf(bm_verm, bm_gold, bm_iron, (-1.42, 1.56), 0.35, 1.24, 2.02, -1.01, +1.0)
    _add_studded_door_leaf(bm_verm, bm_gold, bm_iron, (1.42, 1.56), 0.35, 1.24, 2.02, +1.01, -1.0)
    core.add_mesh_part(bm_verm, "gatehouse_columns_doors", mats["vermilion"], smooth=True, cast_ao=True, cutaway=False)

    # Lower interior floor + hollow East/West rooms + recessed lattice windows
    bm_wood = bmesh.new()
    bm_earth_low = bmesh.new()
    bm_paper_win = bmesh.new()
    # Continuous timber threshold floor & skirting beams (outer rooms open at top under cutaway!)
    core.bm_add_box(bm_wood, (0.0, 0.0, 0.335), (9.10, 3.44, 0.04))
    for side in (-1.0, 1.0):
        # Back wall, outer gable wall, and inner hallway partition wall
        core.bm_add_box(bm_earth_low, (side * 3.05, -1.62, 1.46), (2.96, 0.20, 2.22))
        core.bm_add_box(bm_earth_low, (side * 4.42, 0.0, 1.46), (0.20, 3.24, 2.22))
        core.bm_add_box(bm_wood, (side * 1.60, -0.35, 1.46), (0.18, 2.50, 2.22))
        # Front courtyard lower bay wall left/right of lattice window
        core.bm_add_box(bm_earth_low, (side * 3.05, 1.62, 0.72), (2.88, 0.20, 0.74))
        core.bm_add_box(bm_earth_low, (side * 3.05, 1.62, 2.28), (2.88, 0.20, 0.56))
        core.bm_add_box(bm_earth_low, (side * 2.02, 1.62, 1.56), (0.86, 0.20, 0.96))
        core.bm_add_box(bm_earth_low, (side * 4.08, 1.62, 1.56), (0.86, 0.20, 0.96))
        # Structural timber 额枋 beam frame
        core.bm_add_box(bm_wood, (side * 3.05, 1.66, 2.56), (2.98, 0.26, 0.16))
        core.bm_add_box(bm_wood, (side * 3.05, -1.66, 2.56), (2.98, 0.26, 0.16))
        _add_lattice_window(bm_wood, bm_paper_win, (side * 3.05, 1.64, 1.56), 1.24, 0.92, facing_y=1.0, bars=5)
    # Rear passage flank lintels
    core.bm_add_box(bm_wood, (0.0, -1.62, 2.48), (3.12, 0.28, 0.24))

    # --- Cutaway Interior Props: East Guard Room (x in [1.7..4.3]) ---
    # Wooden dispatch desk (案几) + stool + scroll/inkstone
    core.bm_add_bevel_box(bm_wood, (3.10, -0.45, 1.02), (1.35, 0.72, 0.08), bevel=0.015)
    for lx in (2.52, 3.68):
        for ly in (-0.72, -0.18):
            core.bm_add_box(bm_wood, (lx, ly, 0.66), (0.08, 0.08, 0.68))
    core.bm_add_box(bm_wood, (3.10, 0.28, 0.60), (0.48, 0.34, 0.06))
    for lx in (2.92, 3.28):
        core.bm_add_box(bm_wood, (lx, 0.28, 0.46), (0.06, 0.28, 0.28))
    # Scroll & inkstone on desk
    core.bm_add_prism(bm_paper_win, (2.82, -0.42, 1.09), 0.036, 0.036, 0.36, segs=6, rot=Matrix.Rotation(math.pi * 0.5, 4, "Y"))
    core.bm_add_box(bm_iron, (3.35, -0.48, 1.08), (0.18, 0.14, 0.04))
    # Wooden weapon rack (兵器架) along east wall with 3 upright spears
    core.bm_add_box(bm_wood, (3.95, 0.55, 0.38), (0.28, 1.15, 0.08))
    for ry in (0.05, 1.05):
        core.bm_add_box(bm_wood, (3.95, ry, 0.92), (0.08, 0.08, 1.10))
    core.bm_add_box(bm_wood, (3.95, 0.55, 1.24), (0.10, 1.15, 0.08))
    for sy in (0.25, 0.55, 0.85):
        core.bm_add_prism(bm_wood, (3.90, sy, 1.28), 0.024, 0.022, 1.92, segs=6)
        core.bm_add_taper_box(bm_iron, (3.90, sy), 2.18, 2.42, (0.055, 0.024), (0.01, 0.01))

    # --- Cutaway Interior Props: West Store Room (x in [-4.3..-1.7]) ---
    bm_crate = bmesh.new()
    bm_sack = bmesh.new()
    bm_jar = bmesh.new()
    core.bm_add_bevel_box(bm_crate, (-3.65, -0.78, 0.72), (0.82, 0.82, 0.76), bevel=0.02)
    core.bm_add_bevel_box(bm_crate, (-2.68, -0.82, 0.64), (0.72, 0.72, 0.60), bevel=0.02)
    # Slumped grain sacks inside store room
    for sx, sy, z0, r in [(-2.45, 0.55, 0.35, 0.28), (-2.95, 0.42, 0.35, 0.26), (-2.68, 0.50, 0.72, 0.24)]:
        core.bm_add_lathe(bm_sack, (sx, sy), [(r * 0.88, z0), (r * 1.06, z0 + 0.16), (r * 0.94, z0 + 0.34), (r * 0.40, z0 + 0.46)], segs=8)
    # Wine jars inside store room
    for jx, jy in [(-3.75, 0.45), (-3.50, 0.92)]:
        core.bm_add_lathe(bm_jar, (jx, jy), [(0.16, 0.35), (0.26, 0.56), (0.20, 0.78), (0.11, 0.88), (0.13, 0.94)], segs=10)

    core.add_mesh_part(bm_wood, "gatehouse_lower_timber", mats["timber"], cast_ao=True, cutaway=False)
    core.add_mesh_part(bm_earth_low, "gatehouse_lower_plaster", mats["earth"], uv_meters=2.6, cast_ao=True, cutaway=False)
    core.add_mesh_part(bm_crate, "gatehouse_interior_crates", mats["crate"], uv_meters=1.0, cast_ao=True, cutaway=False)
    core.add_mesh_part(bm_sack, "gatehouse_interior_sacks", mats["hemp"], smooth=True, uv_meters=1.0, cast_ao=True, cutaway=False)
    core.add_mesh_part(bm_jar, "gatehouse_interior_jars", mats["ceramic"], smooth=True, uv_meters=1.0, cast_ao=True, cutaway=False)
    core.add_mesh_part(bm_iron, "gatehouse_lower_hardware", mats["iron_dark"], cast_ao=True, cutaway=False)
    core.add_mesh_part(bm_gold, "gatehouse_lower_gilded", mats["gilded_bronze"], smooth=True, cast_ao=True, cutaway=False)

    # Courtyard flanking bronze-framed hanging oil lanterns + interior store-room hanging lantern
    bm_lglow, bm_lframe = bmesh.new(), bmesh.new()
    for lx in (-2.8, 2.8):
        core.bm_add_lantern(bm_lglow, bm_lframe, (lx, 2.28, 2.42), scale=1.18, bracket_back_y=0.68)
    core.bm_add_lantern(bm_lglow, bm_lframe, (-2.85, -0.05, 1.92), scale=0.82, bracket_back_y=0.0)
    core.add_mesh_part(bm_lglow, "gatehouse_lantern_glow", mats["lantern_glow"], cast_ao=False, cutaway=False)
    core.add_mesh_part(bm_paper_win, "gatehouse_window_paper", mats["paper_window"], cast_ao=False, cutaway=False)
    core.add_mesh_part(bm_lframe, "gatehouse_lantern_frame", mats["bronze"], cast_ao=True, cutaway=False)

    # ------------------------------------------------------------------
    # Upper Story & Curved Ribbed Roof (CUTAWAY = True)
    # ------------------------------------------------------------------
    bm_up_earth = bmesh.new()
    bm_up_wood = bmesh.new()
    bm_up_paper = bmesh.new()
    bm_up_gold = bmesh.new()
    bm_dg = bmesh.new()

    # Recessed whitewashed lime-plaster upper story core
    core.bm_add_box(bm_up_earth, (0.0, 0.0, 4.02), (9.08, 3.48, 2.66))
    # Exposed dark camphor corner/bay timber columns & horizontal beams (露明木构)
    for cx in (-4.52, -1.60, 1.60, 4.52):
        for cy in (-1.74, 1.74):
            core.bm_add_box(bm_up_wood, (cx, cy, 4.02), (0.24, 0.24, 2.74))
    for bz in (2.74, 3.48, 5.26):
        core.bm_add_box(bm_up_wood, (0.0, 1.75, bz), (9.32, 0.26, 0.18))
        core.bm_add_box(bm_up_wood, (0.0, -1.75, bz), (9.32, 0.26, 0.18))
        for sx in (-4.55, 4.55):
            core.bm_add_box(bm_up_wood, (sx, 0.0, bz), (0.26, 3.68, 0.18))

    # Projecting front gallery balustrade (寻杖栏杆) along upper ledge z=2.74..3.32m
    core.bm_add_box(bm_up_wood, (0.0, 2.02, 2.72), (9.52, 0.56, 0.14))
    core.bm_add_box(bm_up_wood, (0.0, 2.24, 3.24), (9.52, 0.10, 0.08))
    for bx in (-4.55, -3.55, -2.55, -1.60, -0.60, 0.60, 1.60, 2.55, 3.55, 4.55):
        core.bm_add_box(bm_up_wood, (bx, 2.24, 2.98), (0.07, 0.07, 0.52))

    # 2 flanking carved upper lattice windows on front facade (+Y) — center bay reserved cleanly for signboard plaque
    for wx in (-3.05, 3.05):
        _add_lattice_window(bm_up_wood, bm_up_paper, (wx, 1.78, 4.38), 1.24, 0.92, facing_y=1.0, bars=5)

    # Ornate downward-angled signboard plaque (清河驿) with gilded border & bright gilded calligraphy strokes
    tilt = Matrix.Rotation(0.14, 4, "X")
    plaque_pos = Vector((0.0, 2.02, 4.36))
    core.bm_add_bevel_box(bm_up_wood, (plaque_pos.x, plaque_pos.y, plaque_pos.z), (2.56, 0.12, 0.88), bevel=0.02, rot=tilt)
    for sx, sy, bx, bz in [(0.0, 0.42, 2.66, 0.08), (0.0, -0.42, 2.66, 0.08), (-1.28, 0.0, 0.08, 0.92), (1.28, 0.0, 0.08, 0.92)]:
        wp = plaque_pos + (tilt @ Vector((sx, 0.06, sy)))
        core.bm_add_box(bm_up_gold, (wp.x, wp.y, wp.z), (bx, 0.055, bz), rot=tilt)
    # Minimal luminous-gilded calligraphy glyph bars suggesting「清 河 驛」
    glyph_bars = [
        # 清
        (-0.84, 0.16, 0.06, 0.06), (-0.86, 0.00, 0.06, 0.06), (-0.82, -0.16, 0.06, 0.06),
        (-0.62, 0.14, 0.24, 0.05), (-0.62, 0.04, 0.20, 0.045), (-0.62, -0.12, 0.22, 0.18),
        # 河
        (-0.18, 0.16, 0.06, 0.06), (-0.20, 0.00, 0.06, 0.06), (-0.16, -0.16, 0.06, 0.06),
        (0.06, 0.16, 0.26, 0.055), (0.00, -0.02, 0.14, 0.14), (0.14, -0.04, 0.055, 0.34),
        # 驛
        (0.56, 0.00, 0.14, 0.36), (0.78, 0.12, 0.22, 0.12), (0.78, -0.08, 0.24, 0.055), (0.78, -0.20, 0.20, 0.055),
    ]
    for gx, gz, gw, gh in glyph_bars:
        wp = plaque_pos + (tilt @ Vector((gx, 0.075, gz)))
        core.bm_add_box(bm_up_paper, (wp.x, wp.y, wp.z), (gw, 0.026, gh), rot=tilt)

    # 3-tier stepped Northern Song 斗拱 bracket clusters around perimeter
    core.bm_add_box(bm_dg, (0.0, 0.0, 5.34), (9.96, 4.10, 0.20))
    for bx in (-4.4, -2.93, -1.47, 0.0, 1.47, 2.93, 4.4):
        core.bm_add_dougong_bracket(bm_dg, (bx, 1.98, 5.42), facing_yaw=0.0, scale=0.95)
        core.bm_add_dougong_bracket(bm_dg, (bx, -1.98, 5.42), facing_yaw=math.pi, scale=0.95)
    for by in (-1.0, 1.0):
        core.bm_add_dougong_bracket(bm_dg, (4.86, by, 5.42), facing_yaw=-math.pi * 0.5, scale=0.92)
        core.bm_add_dougong_bracket(bm_dg, (-4.86, by, 5.42), facing_yaw=math.pi * 0.5, scale=0.92)

    bm_roof = bmesh.new()
    bm_rafter = bmesh.new()
    core.bm_add_ribbed_song_roof(
        bm_roof,
        bm_roof,
        bm_rafter,
        half_x=5.65,
        half_y=2.85,
        z_eave=5.72,
        rise=1.42,
        thickness=0.14,
        rib_count=13,
        nx=10,
        ny=3,
        with_finials=True,
    )

    core.add_mesh_part(bm_up_earth, "gatehouse_upper_plaster_cutaway", mats["earth"], uv_meters=2.6, cast_ao=True, cutaway=True)
    core.add_mesh_part(bm_up_wood, "gatehouse_upper_timber_cutaway", mats["timber_dark"], cast_ao=True, cutaway=True)
    core.add_mesh_part(bm_up_paper, "gatehouse_upper_window_cutaway", mats["paper_window"], cast_ao=False, cutaway=True)
    core.add_mesh_part(bm_up_gold, "gatehouse_plaque_gilded_cutaway", mats["gilded_bronze"], cast_ao=True, cutaway=True)
    core.add_mesh_part(bm_dg, "gatehouse_dougong_cutaway", mats["vermilion"], cast_ao=True, cutaway=True)
    core.add_mesh_part(bm_rafter, "gatehouse_rafters_cutaway", mats["timber_dark"], cast_ao=True, cutaway=True)
    core.add_mesh_part(bm_roof, "gatehouse_main_roof", mats["slate_roof"], uv_meters=2.0, cast_ao=True, cutaway=True)
    core.finalize_and_export_glb("song_relay_gatehouse_v1.glb", split_cutaway_ao=True)


def build_watchtower(double_eave: bool, filename: str) -> None:
    core.clear_scene()
    mats = core.init_materials()

    # Lower story (NON-CUTAWAY, z: 0..2.64m)
    bm_stone = bmesh.new()
    core.bm_add_taper_box(bm_stone, (0.0, 0.0), 0.0, 0.65, (3.12, 3.12), (2.86, 2.86))
    # Corner stone quoins
    for sx in (-1.42, 1.42):
        for sy in (-1.42, 1.42):
            core.bm_add_bevel_box(bm_stone, (sx, sy, 0.36), (0.34, 0.34, 0.56), bevel=0.02)
    core.add_mesh_part(bm_stone, "watchtower_plinth", mats["limestone"], cast_ao=True, cutaway=False)

    bm_low_earth = bmesh.new()
    bm_low_wood = bmesh.new()
    bm_low_iron = bmesh.new()
    # Hollow lower base walls leaving clean interior under cutaway
    for sx in (-1.14, 1.14):
        core.bm_add_box(bm_low_earth, (sx, 0.0, 1.62), (0.20, 2.38, 1.94))
    core.bm_add_box(bm_low_earth, (0.0, -1.14, 1.62), (2.40, 0.20, 1.94))
    # Front wall (+Y) framing recessed arched wooden door
    core.bm_add_box(bm_low_earth, (-0.82, 1.14, 1.62), (0.76, 0.20, 1.94))
    core.bm_add_box(bm_low_earth, (0.82, 1.14, 1.62), (0.76, 0.20, 1.94))
    core.bm_add_box(bm_low_earth, (0.0, 1.14, 2.36), (1.02, 0.20, 0.46))
    # Timber door + iron straps
    core.bm_add_box(bm_low_wood, (0.0, 1.06, 1.42), (0.94, 0.10, 1.56))
    for hz in (1.02, 1.82):
        core.bm_add_box(bm_low_iron, (-0.18, 1.12, hz), (0.50, 0.03, 0.06))
    # Corner timber posts + horizontal cross braces
    for sx in (-1.28, 1.28):
        for sy in (-1.28, 1.28):
            core.bm_add_box(bm_low_wood, (sx, sy, 1.64), (0.26, 0.26, 1.98))
    core.bm_add_box(bm_low_wood, (0.0, 0.0, 0.68), (2.30, 2.30, 0.06))
    # Cutaway interior wooden ladder leaning inside
    lrot = Matrix.Rotation(-0.22, 4, "X")
    for lx in (-0.24, 0.24):
        core.bm_add_box(bm_low_wood, (lx, -0.45, 1.62), (0.065, 0.065, 2.02), rot=lrot)
    for k in range(6):
        rz = 0.90 + k * 0.28
        ry = -0.32 - k * 0.06
        core.bm_add_box(bm_low_wood, (0.0, ry, rz), (0.50, 0.05, 0.04))
    core.add_mesh_part(bm_low_earth, "watchtower_lower_plaster", mats["earth"], uv_meters=2.4, cast_ao=True, cutaway=False)
    core.add_mesh_part(bm_low_wood, "watchtower_lower_timber", mats["timber"], cast_ao=True, cutaway=False)
    core.add_mesh_part(bm_low_iron, "watchtower_lower_iron", mats["iron_dark"], cast_ao=True, cutaway=False)

    # Upper shaft & battlement deck precisely at z=6.50m (CUTAWAY = True)
    bm_up_earth = bmesh.new()
    bm_up_wood = bmesh.new()
    bm_dg = bmesh.new()
    core.bm_add_box(bm_up_earth, (0.0, 0.0, 4.44), (2.22, 2.22, 3.64))
    for sx in (-1.18, 1.18):
        for sy in (-1.18, 1.18):
            core.bm_add_box(bm_up_wood, (sx, sy, 4.48), (0.24, 0.24, 3.74))
    for bz in (2.82, 4.35, 5.90):
        core.bm_add_box(bm_up_wood, (0.0, 0.0, bz), (2.46, 2.46, 0.16))
    # Deck platform (top precisely at z = 6.50m for archer!)
    core.bm_add_bevel_box(bm_up_wood, (0.0, 0.0, 6.40), (3.12, 3.12, 0.20), bevel=0.025)
    # Crenellated parapet (女墙) with archer embrasures + corner finials
    for side in (-1.46, 1.46):
        core.bm_add_box(bm_up_wood, (side, 0.0, 6.72), (0.16, 2.94, 0.44))
        core.bm_add_box(bm_up_wood, (0.0, side, 6.72), (2.94, 0.16, 0.44))
        for m in (-0.95, 0.0, 0.95):
            core.bm_add_bevel_box(bm_up_wood, (side, m, 7.06), (0.18, 0.56, 0.30), bevel=0.02)
            core.bm_add_bevel_box(bm_up_wood, (m, side, 7.06), (0.56, 0.18, 0.30), bevel=0.02)
    for sx in (-1.46, 1.46):
        for sy in (-1.46, 1.46):
            core.bm_add_bevel_box(bm_dg, (sx, sy, 7.16), (0.24, 0.24, 0.28), bevel=0.025)

    # Cantilevered 平坐 斗拱 support brackets beneath observation deck
    core.bm_add_box(bm_dg, (0.0, 0.0, 6.08), (3.32, 3.32, 0.18))
    for off in (-0.85, 0.0, 0.85):
        core.bm_add_dougong_bracket(bm_dg, (off, 1.24, 6.10), facing_yaw=0.0, scale=0.72)
        core.bm_add_dougong_bracket(bm_dg, (off, -1.24, 6.10), facing_yaw=math.pi, scale=0.72)
        core.bm_add_dougong_bracket(bm_dg, (1.24, off, 6.10), facing_yaw=-math.pi * 0.5, scale=0.72)
        core.bm_add_dougong_bracket(bm_dg, (-1.24, off, 6.10), facing_yaw=math.pi * 0.5, scale=0.72)
    if double_eave:
        core.bm_add_box(bm_dg, (0.0, 0.0, 3.36), (3.22, 3.22, 0.22))
        bm_waist = bmesh.new()
        core.bm_add_hollow_eaves_collar(bm_waist, outer_half=2.20, inner_half=1.18, z0=3.40, rise=0.38)
        core.add_mesh_part(bm_waist, "watchtower_waist_roof", mats["slate_roof"], uv_meters=2.0, cast_ao=True, cutaway=True)

    bm_iron, bm_ember, bm_log = bmesh.new(), bmesh.new(), bmesh.new()
    core.bm_add_brazier(bm_iron, bm_ember, (-0.58, 0.0, 6.50), bm_log=bm_log)

    core.add_mesh_part(bm_up_earth, "watchtower_upper_plaster_cutaway", mats["earth"], uv_meters=2.4, cast_ao=True, cutaway=True)
    core.add_mesh_part(bm_up_wood, "watchtower_upper_timber_cutaway", mats["timber_dark"], cast_ao=True, cutaway=True)
    core.add_mesh_part(bm_dg, "watchtower_dougong_cutaway", mats["vermilion"], cast_ao=True, cutaway=True)
    core.add_mesh_part(bm_iron, "watchtower_brazier_cutaway", mats["iron_dark"], smooth=True, cast_ao=True, cutaway=True)
    core.add_mesh_part(bm_log, "watchtower_logs_cutaway", mats["timber_dark"], cast_ao=True, cutaway=True)
    core.add_mesh_part(bm_ember, "watchtower_ember_cutaway", mats["ember_glow"], cast_ao=False, cutaway=True)
    core.finalize_and_export_glb(filename, split_cutaway_ao=True)


def build_rammed_earth_wall() -> None:
    core.clear_scene()
    mats = core.init_materials()
    bm_stone = bmesh.new()
    core.bm_add_bevel_box(bm_stone, (0.0, 0.0, 0.24), (8.04, 1.06, 0.48), bevel=0.03)
    for bx in (-3.85, -1.92, 0.0, 1.92, 3.85):
        core.bm_add_bevel_box(bm_stone, (bx, 0.0, 0.50), (0.34, 1.08, 0.14), bevel=0.02)
    core.add_mesh_part(bm_stone, "wall_footing", mats["limestone"], cast_ao=True, cutaway=False)

    bm_earth = bmesh.new()
    core.bm_add_taper_box(bm_earth, (0.0, 0.0), 0.48, 2.60, (7.94, 0.94), (7.86, 0.80))
    core.add_mesh_part(bm_earth, "wall_body_earth", mats["earth"], uv_meters=2.6, cast_ao=True, cutaway=False)

    bm_trim = bmesh.new()
    for bx in (-3.85, -1.92, 0.0, 1.92, 3.85):
        core.bm_add_box(bm_trim, (bx, 0.0, 1.56), (0.20, 0.98, 2.08))
    core.bm_add_box(bm_trim, (0.0, 0.0, 1.18), (7.96, 0.94, 0.10))
    core.bm_add_box(bm_trim, (0.0, 0.0, 2.48), (7.98, 0.92, 0.14))
    core.add_mesh_part(bm_trim, "wall_timber_braces", mats["timber_dark"], cast_ao=True, cutaway=False)

    bm_cap = bmesh.new()
    core.bm_add_ribbed_song_roof(
        bm_cap,
        bm_cap,
        None,
        half_x=4.16,
        half_y=0.74,
        z_eave=2.60,
        rise=0.40,
        thickness=0.10,
        rib_count=15,
        nx=12,
        ny=3,
        with_finials=True,
    )
    core.add_mesh_part(bm_cap, "wall_coping_roof", mats["slate_roof"], uv_meters=1.8, cast_ao=True, cutaway=True)
    core.finalize_and_export_glb("rammed_earth_wall_v1.glb", split_cutaway_ao=True)


def build_eaves_canopy() -> None:
    core.clear_scene()
    mats = core.init_materials()
    bm_roof = bmesh.new()
    core.bm_add_hollow_eaves_collar(bm_roof, outer_half=2.25, inner_half=1.35, z0=0.0, rise=0.38)
    core.add_mesh_part(bm_roof, "canopy_eaves_roof", mats["slate_roof"], uv_meters=2.0, cast_ao=True, cutaway=True)
    bm_verm = bmesh.new()
    for sx, sy, bx, by in [(0.0, 1.48, 3.08, 0.16), (0.0, -1.48, 3.08, 0.16), (1.48, 0.0, 0.16, 3.08), (-1.48, 0.0, 0.16, 3.08)]:
        core.bm_add_box(bm_verm, (sx, sy, 0.04), (bx, by, 0.18))
    core.add_mesh_part(bm_verm, "canopy_trim_roof", mats["vermilion"], cast_ao=True, cutaway=True)
    core.finalize_and_export_glb("song_eaves_canopy_v1.glb", split_cutaway_ao=False)


def build_granary_hall() -> None:
    core.clear_scene()
    mats = core.init_materials()
    bm_stone = bmesh.new()
    core.bm_add_bevel_box(bm_stone, (0.0, 0.0, 0.22), (10.0, 5.0, 0.44), bevel=0.03)
    for cx in (-4.5, -1.6, 1.6, 4.5):
        core.bm_add_lathe(bm_stone, (cx, 2.25), [(0.29, 0.44), (0.26, 0.56), (0.23, 0.68)], segs=8)
    core.add_mesh_part(bm_stone, "granary_foundation", mats["limestone"], cast_ao=True, cutaway=False)

    bm_low = bmesh.new()
    core.bm_add_box(bm_low, (0.0, -0.1, 1.52), (9.4, 4.4, 2.16))
    core.bm_add_bevel_box(bm_low, (0.0, 2.16, 1.38), (2.5, 0.16, 1.92), bevel=0.02)
    core.add_mesh_part(bm_low, "granary_lower_timber", mats["timber"], cast_ao=True, cutaway=False)

    bm_verm = bmesh.new()
    for cx in (-4.5, -1.6, 1.6, 4.5):
        core.bm_add_lathe(bm_verm, (cx, 2.25), [(0.19, 0.68), (0.18, 1.60), (0.16, 2.60)], segs=10)
    core.add_mesh_part(bm_verm, "granary_columns", mats["vermilion"], smooth=True, cast_ao=True, cutaway=False)

    bm_lglow, bm_lframe = bmesh.new(), bmesh.new()
    for lx in (-2.8, 2.8):
        core.bm_add_lantern(bm_lglow, bm_lframe, (lx, 2.82, 2.45), scale=1.18, bracket_back_y=0.68)
    core.add_mesh_part(bm_lglow, "granary_lantern_glow", mats["lantern_glow"], cast_ao=False, cutaway=False)
    core.add_mesh_part(bm_lframe, "granary_lantern_frame", mats["bronze"], cast_ao=True, cutaway=False)

    bm_up = bmesh.new()
    core.bm_add_box(bm_up, (0.0, 0.0, 3.85), (9.6, 4.7, 2.55))
    core.add_mesh_part(bm_up, "granary_upper_cutaway", mats["earth"], uv_meters=2.6, cast_ao=True, cutaway=True)
    bm_dg = bmesh.new()
    core.bm_add_box(bm_dg, (0.0, 0.0, 5.10), (10.3, 5.3, 0.26))
    for bx in (-4.2, -2.5, -0.8, 0.8, 2.5, 4.2):
        core.bm_add_dougong_bracket(bm_dg, (bx, 2.50, 5.20), facing_yaw=0.0, scale=0.82)
    core.add_mesh_part(bm_dg, "granary_cornice_cutaway", mats["vermilion"], cast_ao=True, cutaway=True)
    core.finalize_and_export_glb("song_granary_hall_v1.glb", split_cutaway_ao=True)


def build_granary_roof() -> None:
    core.clear_scene()
    mats = core.init_materials()
    bm_roof = bmesh.new()
    core.bm_add_ribbed_song_roof(
        bm_roof,
        bm_roof,
        None,
        half_x=5.65,
        half_y=3.15,
        z_eave=0.0,
        rise=1.45,
        thickness=0.16,
        rib_count=13,
        nx=14,
        ny=6,
        with_finials=True,
    )
    core.add_mesh_part(bm_roof, "granary_pitched_roof", mats["slate_roof"], uv_meters=2.0, cast_ao=True, cutaway=True)
    core.finalize_and_export_glb("song_granary_roof_v1.glb", split_cutaway_ao=False)


def build_courtyard_gate_pillar() -> None:
    core.clear_scene()
    mats = core.init_materials()
    bm_stone = bmesh.new()
    core.bm_add_bevel_box(bm_stone, (0.0, 0.0, 0.34), (2.0, 1.52, 0.68), bevel=0.03)
    core.bm_add_taper_box(bm_stone, (0.0, 0.0), 0.68, 2.95, (1.76, 1.32), (1.58, 1.18))
    core.add_mesh_part(bm_stone, "pillar_stone_base", mats["limestone"], cast_ao=True, cutaway=False)
    bm_verm = bmesh.new()
    core.bm_add_bevel_box(bm_verm, (0.0, 0.0, 3.05), (1.92, 1.48, 0.24), bevel=0.02)
    core.add_mesh_part(bm_verm, "pillar_vermilion_collar", mats["vermilion"], cast_ao=True, cutaway=False)
    bm_cap = bmesh.new()
    core.bm_add_ribbed_song_roof(bm_cap, bm_cap, None, half_x=1.28, half_y=1.02, z_eave=3.16, rise=0.52, thickness=0.10, rib_count=7, nx=8, ny=3, with_finials=False)
    core.add_mesh_part(bm_cap, "pillar_cap_roof", mats["slate_roof"], uv_meters=1.6, cast_ao=True, cutaway=True)
    core.finalize_and_export_glb("courtyard_gate_pillar_v1.glb", split_cutaway_ao=True)


def build_all() -> None:
    build_relay_gatehouse()
    build_watchtower(double_eave=False, filename="song_watchtower_v1.glb")
    build_watchtower(double_eave=True, filename="song_double_watchtower_v1.glb")
    build_eaves_canopy()
    build_granary_hall()
    build_granary_roof()
    build_rammed_earth_wall()
    build_courtyard_gate_pillar()
