#!/usr/bin/env python3
"""Blender 5.2.2 LTS Commercial Scan & AI-Sculpt Asset Ingest Pipeline (VS-5 Pro).

Converts raw Poly Haven CC0 photogrammetry / botanical alpha-cards and Tencent Hunyuan3D-2
sculpted GLBs into repo-healthy, QC-clean, PBR-embedded `cas://qinghe_1122/*.glb` assets.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

sys.dont_write_bytecode = True

import bpy
import bmesh
from mathutils import Vector, Matrix

RAW_DIR = Path(os.environ.get("NOMOS_RAW_SCANS_DIR", "target/nomos_preview/raw_scans")).resolve()
OUT_DIR = Path(os.environ.get("NOMOS_GLB_OUT_DIR", "assets/meshes/qinghe_1122")).resolve()


def _reset_scene() -> None:
    bpy.ops.wm.read_factory_settings(use_empty=True)


def _mesh_objs() -> list[bpy.types.Object]:
    return [o for o in bpy.context.scene.objects if o.type == "MESH"]


def _apply_transforms(objs: list[bpy.types.Object]) -> None:
    bpy.ops.object.select_all(action="DESELECT")
    for o in objs:
        o.select_set(True)
    if objs:
        bpy.context.view_layer.objects.active = objs[0]
        bpy.ops.object.transform_apply(location=True, rotation=True, scale=True)


def _ground_and_center(objs: list[bpy.types.Object], target_height: float | None = None, sink_z: float = 0.0) -> None:
    if not objs:
        return
    min_v = Vector((1e9, 1e9, 1e9))
    max_v = Vector((-1e9, -1e9, -1e9))
    for o in objs:
        mw = o.matrix_world
        for v in o.data.vertices:
            wc = mw @ v.co
            min_v.x = min(min_v.x, wc.x)
            min_v.y = min(min_v.y, wc.y)
            min_v.z = min(min_v.z, wc.z)
            max_v.x = max(max_v.x, wc.x)
            max_v.y = max(max_v.y, wc.y)
            max_v.z = max(max_v.z, wc.z)
    cx = (min_v.x + max_v.x) * 0.5
    cy = (min_v.y + max_v.y) * 0.5
    h = max(max_v.z - min_v.z, 1e-4)
    scale = (target_height / h) if target_height is not None else 1.0
    for o in objs:
        o.location.x -= cx
        o.location.y -= cy
        o.location.z -= min_v.z
        if abs(scale - 1.0) > 1e-4:
            o.scale = o.scale * scale
            o.location = o.location * scale
    _apply_transforms(objs)
    if abs(sink_z) > 1e-5:
        for o in objs:
            o.location.z -= sink_z
        _apply_transforms(objs)


def _decimate_obj(obj: bpy.types.Object, target_tris: int) -> None:
    cur_tris = sum(max(0, len(p.vertices) - 2) for p in obj.data.polygons)
    if cur_tris <= target_tris or cur_tris <= 0:
        return
    ratio = max(0.01, min(1.0, target_tris / float(cur_tris)))
    mod = obj.modifiers.new(name="Decimate", type="DECIMATE")
    mod.ratio = ratio
    mod.use_collapse_triangulate = True
    bpy.ops.object.select_all(action="DESELECT")
    obj.select_set(True)
    bpy.context.view_layer.objects.active = obj
    bpy.ops.object.modifier_apply(modifier=mod.name)


def _weld_uv_seams_watertight(obj: bpy.types.Object, merge_dist: float = 1e-4) -> tuple[int, int]:
    """Welds coincident UV-seam vertices while preserving per-loop UV0 and fills tiny pinholes."""
    bm = bmesh.new()
    bm.from_mesh(obj.data)
    bnd_before = sum(1 for e in bm.edges if e.is_boundary)
    bmesh.ops.remove_doubles(bm, verts=bm.verts[:], dist=merge_dist)
    bnd_edges = [e for e in bm.edges if e.is_boundary]
    if bnd_edges:
        bmesh.ops.holes_fill(bm, edges=bnd_edges, sides=16)
        ngons = [f for f in bm.faces if len(f.verts) > 3]
        if ngons:
            bmesh.ops.triangulate(bm, faces=ngons)
    bnd_after = sum(1 for e in bm.edges if e.is_boundary)
    bm.to_mesh(obj.data)
    bm.free()
    if obj.data.color_attributes:
        obj.data.color_attributes.active_color_index = 0
        obj.data.color_attributes.render_color_index = 0
    obj.data.update()
    print(f"  [weld] boundary edges: {bnd_before} -> {bnd_after}")
    return bnd_before, bnd_after


def _clean_degenerate_tris(obj: bpy.types.Object, recalc_normals: bool = True) -> None:
    bm = bmesh.new()
    bm.from_mesh(obj.data)
    bmesh.ops.triangulate(bm, faces=bm.faces[:])
    bmesh.ops.dissolve_degenerate(bm, dist=1e-5, edges=bm.edges[:])
    # Preserve watertightness when recalc_normals=False (tiny sliver removal must not punch cracks).
    area_eps = 1e-7 if recalc_normals else 1e-9
    bad_faces = [f for f in bm.faces if f.calc_area() < area_eps]
    if bad_faces:
        bmesh.ops.delete(bm, geom=bad_faces, context="FACES")
        if not recalc_normals:
            bnd_edges = [e for e in bm.edges if e.is_boundary]
            if bnd_edges:
                bmesh.ops.holes_fill(bm, edges=bnd_edges, sides=16)
                ngons = [f for f in bm.faces if len(f.verts) > 3]
                if ngons:
                    bmesh.ops.triangulate(bm, faces=ngons)
    if recalc_normals:
        bmesh.ops.recalc_face_normals(bm, faces=bm.faces[:])
    else:
        bnd_final = sum(1 for e in bm.edges if e.is_boundary)
        print(f"  [clean] final boundary edges: {bnd_final}")
    bm.to_mesh(obj.data)
    bm.free()
    if obj.data.color_attributes:
        obj.data.color_attributes.active_color_index = 0
        obj.data.color_attributes.render_color_index = 0
    obj.data.update()
    for p in obj.data.polygons:
        p.use_smooth = True


def _resize_image_in_place(img: bpy.types.Image, max_dim: int) -> None:
    w, h = img.size[0], img.size[1]
    if max(w, h) > max_dim and w > 0 and h > 0:
        s = max_dim / float(max(w, h))
        img.scale(max(1, int(round(w * s))), max(1, int(round(h * s))))


def _wire_pbr_textures(
    mat: bpy.types.Material,
    diff_path: Path,
    arm_path: Path,
    nor_path: Path,
    alpha_path: Path | None = None,
    max_dim: int = 1024,
    double_sided: bool = False,
    alpha_cutoff: float = 0.0,
    zero_metallic: bool = False,
    normal_strength: float = 1.0,
) -> None:
    mat.use_nodes = True
    nt = mat.node_tree
    nt.nodes.clear()
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    bsdf = nt.nodes.new("ShaderNodeBsdfPrincipled")
    nt.links.new(bsdf.outputs["BSDF"], out.inputs["Surface"])

    # Base color (expects pre-merged RGBA PNG when alpha cutout is requested).
    tex_d = nt.nodes.new("ShaderNodeTexImage")
    img_d = bpy.data.images.load(str(diff_path), check_existing=False)
    img_d.colorspace_settings.name = "sRGB"
    img_d.pack()
    tex_d.image = img_d
    nt.links.new(tex_d.outputs["Color"], bsdf.inputs["Base Color"])
    if alpha_cutoff > 0.001:
        nt.links.new(tex_d.outputs["Alpha"], bsdf.inputs["Alpha"])
        if hasattr(mat, "blend_method"):
            mat.blend_method = "CLIP"
        if hasattr(mat, "alpha_threshold"):
            mat.alpha_threshold = alpha_cutoff

    # ARM (R = AO, G = Roughness, B = Metallic) wired for glTF exporter ORM packing.
    tex_arm = nt.nodes.new("ShaderNodeTexImage")
    img_arm = bpy.data.images.load(str(arm_path), check_existing=False)
    img_arm.colorspace_settings.name = "Non-Color"
    img_arm.pack()
    tex_arm.image = img_arm
    sep = nt.nodes.new("ShaderNodeSeparateColor")
    nt.links.new(tex_arm.outputs["Color"], sep.inputs["Color"])
    nt.links.new(sep.outputs["Green"], bsdf.inputs["Roughness"])
    if zero_metallic:
        bsdf.inputs["Metallic"].default_value = 0.0
    else:
        nt.links.new(sep.outputs["Blue"], bsdf.inputs["Metallic"])

    # Explicit glTF occlusion socket so Khronos exporter emits occlusionTexture sharing ARM.
    gltf_grp = bpy.data.node_groups.new(f"glTF Material Output_{mat.name}", "ShaderNodeTree")
    gltf_grp.interface.new_socket("Occlusion", in_out="INPUT", socket_type="NodeSocketFloat")
    gltf_node = nt.nodes.new("ShaderNodeGroup")
    gltf_node.name = "glTF Material Output"
    gltf_node.node_tree = gltf_grp
    nt.links.new(sep.outputs["Red"], gltf_node.inputs["Occlusion"])

    # Tangent-space OpenGL normal map.
    tex_n = nt.nodes.new("ShaderNodeTexImage")
    img_n = bpy.data.images.load(str(nor_path), check_existing=False)
    img_n.colorspace_settings.name = "Non-Color"
    img_n.pack()
    tex_n.image = img_n
    nmap = nt.nodes.new("ShaderNodeNormalMap")
    nmap.inputs["Strength"].default_value = normal_strength
    nt.links.new(tex_n.outputs["Color"], nmap.inputs["Color"])
    nt.links.new(nmap.outputs["Normal"], bsdf.inputs["Normal"])

    mat.use_backface_culling = not double_sided


def _export_glb(filename: str, jpeg_quality: int = 85) -> None:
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
        export_image_format="JPEG",
        export_jpeg_quality=jpeg_quality,
        export_keep_originals=False,
    )
    tris = sum(sum(max(0, len(p.vertices) - 2) for p in o.data.polygons) for o in _mesh_objs())
    print(f"  exported {out_path.name:32s} tris={tris:6d} size={out_path.stat().st_size:8d} B")


def _export_glb_preserve_alpha(filename: str) -> None:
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
        export_image_format="AUTO",
        export_keep_originals=False,
    )
    tris = sum(sum(max(0, len(p.vertices) - 2) for p in o.data.polygons) for o in _mesh_objs())
    print(f"  exported {out_path.name:32s} tris={tris:6d} size={out_path.stat().st_size:8d} B")


def ingest_boulder() -> None:
    _reset_scene()
    src = RAW_DIR / "namaqualand_boulder_02"
    bpy.ops.import_scene.gltf(filepath=str(src / "namaqualand_boulder_02.gltf"))
    objs = _mesh_objs()
    _ground_and_center(objs, target_height=1.18, sink_z=0.08)
    for o in objs:
        _decimate_obj(o, 18000)
        _clean_degenerate_tris(o)
        o.name = "scan_moss_boulder"
        mat = bpy.data.materials.new("scan_moss_boulder_mat")
        _wire_pbr_textures(
            mat,
            src / "textures" / ("namaqualand_boulder_02_diff_1280.jpg" if (src / "textures" / "namaqualand_boulder_02_diff_1280.jpg").exists() else "namaqualand_boulder_02_diff_2k.jpg"),
            src / "textures" / ("namaqualand_boulder_02_arm_1280.jpg" if (src / "textures" / "namaqualand_boulder_02_arm_1280.jpg").exists() else "namaqualand_boulder_02_arm_2k.jpg"),
            src / "textures" / ("namaqualand_boulder_02_nor_gl_1280.jpg" if (src / "textures" / "namaqualand_boulder_02_nor_gl_1280.jpg").exists() else "namaqualand_boulder_02_nor_gl_2k.jpg"),
            double_sided=False,
        )
        o.data.materials.clear()
        o.data.materials.append(mat)
    _export_glb("scan_moss_boulder_v1.glb", jpeg_quality=85)


def ingest_antique_jar() -> None:
    _reset_scene()
    src = RAW_DIR / "antique_ceramic_vase_01"
    bpy.ops.import_scene.gltf(filepath=str(src / "antique_ceramic_vase_01.gltf"))
    objs = _mesh_objs()
    _ground_and_center(objs, target_height=0.82, sink_z=0.005)
    for o in objs:
        _clean_degenerate_tris(o)
        o.name = "scan_antique_jar"
        mat = bpy.data.materials.new("scan_antique_jar_mat")
        _wire_pbr_textures(
            mat,
            src / "textures" / "antique_ceramic_vase_01_diff_2k.jpg",
            src / "textures" / "antique_ceramic_vase_01_arm_2k.jpg",
            src / "textures" / "antique_ceramic_vase_01_nor_gl_2k.jpg",
            max_dim=1024,
            double_sided=False,
        )
        o.data.materials.clear()
        o.data.materials.append(mat)
    _export_glb("scan_antique_jar_v1.glb", jpeg_quality=86)


def ingest_stone_statue() -> None:
    _reset_scene()
    src = RAW_DIR / "concrete_cat_statue"
    bpy.ops.import_scene.gltf(filepath=str(src / "concrete_cat_statue.gltf"))
    objs = _mesh_objs()
    _ground_and_center(objs, target_height=1.18, sink_z=0.008)
    for o in objs:
        _clean_degenerate_tris(o)
        o.name = "scan_stone_statue"
        mat = bpy.data.materials.new("scan_stone_statue_mat")
        tex = src / "textures"
        diff_p = tex / "concrete_cat_statue_diff_1536.jpg"
        arm_p = tex / "concrete_cat_statue_arm_1536.jpg"
        nor_p = tex / "concrete_cat_statue_nor_gl_1536.jpg"
        if not (diff_p.exists() and arm_p.exists() and nor_p.exists()):
            diff_p = tex / "concrete_cat_statue_diff_2k.jpg"
            arm_p = tex / "concrete_cat_statue_arm_2k.jpg"
            nor_p = tex / "concrete_cat_statue_nor_gl_2k.jpg"
        _wire_pbr_textures(
            mat,
            diff_p,
            arm_p,
            nor_p,
            double_sided=True,
            zero_metallic=True,
            normal_strength=1.0,
        )
        o.data.materials.clear()
        o.data.materials.append(mat)
    _export_glb("scan_stone_statue_v1.glb", jpeg_quality=86)


def ingest_fern() -> None:
    _reset_scene()
    src = RAW_DIR / "fern_02"
    bpy.ops.import_scene.gltf(filepath=str(src / "fern_02.gltf"))
    objs = _mesh_objs()
    # Combine the two lush fronds (`fern_02_b`, `fern_02_a`) into a tight courtyard fern clump.
    keep = []
    for o in objs:
        if o.name in ("fern_02_b", "fern_02_a"):
            keep.append(o)
        else:
            bpy.data.objects.remove(o, do_unlink=True)
    if not keep:
        keep = _mesh_objs()
    for i, o in enumerate(keep):
        o.location = (0.14 if i == 1 else -0.06, -0.08 if i == 1 else 0.04, 0.0)
        o.rotation_euler = (0.0, 0.0, 1.35 * i)
        o.scale = (1.15 if i == 1 else 1.25, 1.15 if i == 1 else 1.25, 1.25)
    _apply_transforms(keep)
    _ground_and_center(keep, target_height=0.66, sink_z=0.02)

    fern_rgba = src / "textures" / "fern_02_rgba_1k.png"
    mat = bpy.data.materials.new("scan_courtyard_fern_mat")
    _wire_pbr_textures(
        mat,
        fern_rgba if fern_rgba.exists() else (src / "textures" / "fern_02_diff_1k.jpg"),
        src / "textures" / "fern_02_arm_1k.jpg",
        src / "textures" / "fern_02_nor_gl_1k.jpg",
        double_sided=True,
        alpha_cutoff=0.45,
    )
    # Explicit glTF alphaMode=MASK support via Principled BSDF Alpha link + material flags.
    for o in keep:
        _clean_degenerate_tris(o)
        o.data.materials.clear()
        o.data.materials.append(mat)
    _export_glb_preserve_alpha("scan_courtyard_fern_v1.glb")
    # Also ensure alphaMode="MASK" and alphaCutoff=0.45 are explicitly set in GLB JSON if Blender 5.2 emits BLEND.
    _patch_glb_alpha_mask(OUT_DIR / "scan_courtyard_fern_v1.glb", 0.45)


def _patch_glb_alpha_mask(glb_path: Path, cutoff: float) -> None:
    import json, struct
    data = glb_path.read_bytes()
    magic, version, total_len = struct.unpack_from("<III", data, 0)
    assert magic == 0x46546C67 and version == 2
    jlen, jtype = struct.unpack_from("<II", data, 12)
    assert jtype == 0x4E4F534A
    doc = json.loads(data[20:20 + jlen].decode("utf-8"))
    for m in doc.get("materials", []):
        m["alphaMode"] = "MASK"
        m["alphaCutoff"] = cutoff
        m["doubleSided"] = True
    bin_chunk = data[20 + jlen:]
    jbytes = json.dumps(doc, separators=(",", ":")).encode("utf-8")
    pad = (4 - (len(jbytes) % 4)) % 4
    jbytes += b" " * pad
    new_total = 12 + 8 + len(jbytes) + len(bin_chunk)
    out = struct.pack("<III", magic, version, new_total) + struct.pack("<II", len(jbytes), jtype) + jbytes + bin_chunk
    glb_path.write_bytes(out)


def _build_weathered_granite_maps(dst_dir: Path, size: int = 1280) -> tuple[Path, Path, Path]:
    """Deterministic weathered carved dark Song granite PBR map trio for shape-only AI sculpts."""
    import numpy as np
    from PIL import Image
    rng = np.random.default_rng(1122)
    y, x = np.mgrid[0:size, 0:size].astype(np.float32) / float(size)
    # Multi-octave crystalline granite grain + chisel micro-pitting + rainwater patina & dark moss.
    speck = rng.normal(0.0, 1.0, (size, size)).astype(np.float32)
    coarse = (
        0.50 + 0.22 * np.sin(x * 18.8 + np.sin(y * 12.6) * 1.4)
        + 0.14 * np.cos(y * 31.4 - np.cos(x * 25.1) * 1.1)
        + 0.09 * np.sin((x + y) * 56.5)
        + 0.05 * np.cos((x * 2.0 - y) * 75.4)
    )
    streak = 0.5 + 0.5 * np.sin(x * 62.8 + np.sin(y * 6.28) * 2.2)
    base = np.clip(0.30 + coarse * 0.18 + speck * 0.048 - streak * 0.032, 0.12, 0.68)
    moss = np.clip((coarse - 0.58) * 2.5, 0.0, 1.0) * 0.34
    r = base * (1.0 - moss) + 0.19 * moss
    g = base * 1.03 * (1.0 - moss) + 0.28 * moss
    b = base * 1.07 * (1.0 - moss) + 0.18 * moss
    diff = np.stack([r, g, b], axis=-1)
    diff_p = dst_dir / "_granite_diff_1280.jpg"
    Image.fromarray(np.clip(diff * 255.0, 0, 255).astype(np.uint8)).save(diff_p, quality=86, optimize=True)

    hfield = np.clip(coarse * 0.58 + speck * 0.20 + 0.22, 0.0, 1.0)
    dx = (np.roll(hfield, -1, axis=1) - np.roll(hfield, 1, axis=1)) * 2.6
    dy = (np.roll(hfield, -1, axis=0) - np.roll(hfield, 1, axis=0)) * 2.6
    nz = np.ones_like(dx)
    inv_l = 1.0 / np.sqrt(dx * dx + dy * dy + nz * nz)
    nrm = np.stack([(-dx * inv_l) * 0.5 + 0.5, (dy * inv_l) * 0.5 + 0.5, (nz * inv_l) * 0.5 + 0.5], axis=-1)
    nor_p = dst_dir / "_granite_nor_1280.jpg"
    Image.fromarray(np.clip(nrm * 255.0, 0, 255).astype(np.uint8)).save(nor_p, quality=86, optimize=True)

    ao = np.clip(0.74 + coarse * 0.24 - np.abs(speck) * 0.035, 0.42, 1.0)
    rough = np.clip(0.66 - coarse * 0.16 + moss * 0.26 + speck * 0.04, 0.34, 0.94)
    metal = np.full_like(ao, 0.04)
    arm = np.stack([ao, rough, metal], axis=-1)
    arm_p = dst_dir / "_granite_arm_1280.jpg"
    Image.fromarray(np.clip(arm * 255.0, 0, 255).astype(np.uint8)).save(arm_p, quality=86, optimize=True)
    return diff_p, arm_p, nor_p


def _apply_box_project_uvs(obj: bpy.types.Object, tiles_per_meter: float = 1.35) -> None:
    """Assigns uniform-scale triplanar box-projection UVs in local meters."""
    bm = bmesh.new()
    bm.from_mesh(obj.data)
    bm.faces.ensure_lookup_table()
    bm.normal_update()
    uv_layer = bm.loops.layers.uv.verify()
    for f in bm.faces:
        n = f.normal
        ax, ay, az = abs(n.x), abs(n.y), abs(n.z)
        for loop in f.loops:
            p = loop.vert.co
            if az >= ax and az >= ay:
                u, v = p.x * tiles_per_meter, p.y * tiles_per_meter
            elif ax >= ay:
                u, v = p.y * tiles_per_meter, p.z * tiles_per_meter
            else:
                u, v = p.x * tiles_per_meter, p.z * tiles_per_meter
            loop[uv_layer].uv = (u, v)
    bm.to_mesh(obj.data)
    bm.free()
    if obj.data.color_attributes:
        obj.data.color_attributes.active_color_index = 0
        obj.data.color_attributes.render_color_index = 0
    obj.data.update()


def _bake_bvh_vertex_colors(obj: bpy.types.Object, ray_count: int = 24, ray_dist: float = 0.55) -> None:
    """Bakes whole-mesh BVH ambient occlusion (R), convex ridge wear (G), and basal moisture (B)."""
    import math
    from mathutils.bvhtree import BVHTree

    golden = math.pi * (3.0 - math.sqrt(5.0))
    hemi_dirs = []
    for i in range(ray_count):
        z = (i + 0.5) / ray_count
        r = math.sqrt(max(0.0, 1.0 - z * z))
        phi = golden * i
        hemi_dirs.append(Vector((math.cos(phi) * r, math.sin(phi) * r, z)).normalized())

    # Remove any preexisting vertex color attributes (POINT or CORNER) so our baked layer exports as COLOR_0.
    while obj.data.color_attributes:
        obj.data.color_attributes.remove(obj.data.color_attributes[0])
    bm = bmesh.new()
    bm.from_mesh(obj.data)
    bm.verts.ensure_lookup_table()
    bm.normal_update()
    for existing in list(bm.loops.layers.color):
        bm.loops.layers.color.remove(existing)
    for existing in list(bm.loops.layers.float_color):
        bm.loops.layers.float_color.remove(existing)
    bvh = BVHTree.FromBMesh(bm, epsilon=1e-5)
    # Use float_color (linear space) so Khronos glTF exporter does not apply sRGB-to-linear gamma crushing.
    color_layer = bm.loops.layers.float_color.new("Col")

    ao_vals = []
    wear_vals = []
    moist_vals = []
    for v in bm.verts:
        n = v.normal.normalized() if v.normal.length > 1e-6 else Vector((0.0, 0.0, 1.0))
        up = Vector((0.0, 0.0, 1.0)) if abs(n.z) < 0.9 else Vector((1.0, 0.0, 0.0))
        t = up.cross(n).normalized()
        b = n.cross(t)
        origin = v.co + n * 0.008
        hits = 0
        for d in hemi_dirs:
            wd = (t * d.x + b * d.y + n * d.z).normalized()
            hit = bvh.ray_cast(origin, wd, ray_dist)
            if hit[0] is not None:
                hits += 1
        ao = max(0.18, 1.0 - (hits / float(ray_count)) * 0.92)
        if v.co.z < 0.14:
            ao *= 0.58 + 0.42 * max(0.0, v.co.z / 0.14)

        # Strictly convex ridge curvature: protruding edges > 0, cavities clamped to 0.
        nbs = [e.other_vert(v).co for e in v.link_edges]
        if nbs:
            avg_nb = sum(nbs, Vector((0.0, 0.0, 0.0))) / float(len(nbs))
            convex = n.dot(v.co - avg_nb)
        else:
            convex = 0.0
        wear = max(0.0, min(1.0, (convex - 0.001) / 0.009))

        moist = max(0.0, min(1.0, 1.0 - max(0.0, v.co.z) / 0.55))
        moist = moist * moist * (3.0 - 2.0 * moist)

        ao_vals.append(ao)
        wear_vals.append(wear)
        moist_vals.append(moist)
        rgba = (ao, wear, moist, 1.0)
        for loop in v.link_loops:
            loop[color_layer] = rgba

    if ao_vals:
        n_v = float(len(ao_vals))
        print(
            f"  [bvh-vc] verts={len(ao_vals)} "
            f"AO=[{min(ao_vals):.2f},{sum(ao_vals)/n_v:.2f},{max(ao_vals):.2f}] "
            f"Wear=[{min(wear_vals):.2f},{sum(wear_vals)/n_v:.2f},{max(wear_vals):.2f}] "
            f"Moist=[{min(moist_vals):.2f},{sum(moist_vals)/n_v:.2f},{max(moist_vals):.2f}]"
        )

    bm.to_mesh(obj.data)
    bm.free()
    if obj.data.color_attributes:
        obj.data.color_attributes.active_color_index = 0
        obj.data.color_attributes.render_color_index = 0
    obj.data.update()


def _export_glb_with_vc(filename: str, jpeg_quality: int = 86) -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    out_path = OUT_DIR / filename
    bpy.ops.export_scene.gltf(
        filepath=str(out_path),
        export_format="GLB",
        export_yup=True,
        export_apply=True,
        export_texcoords=True,
        export_normals=True,
        export_vertex_color="ACTIVE",
        export_all_vertex_colors=False,
        export_materials="EXPORT",
        export_image_format="JPEG",
        export_jpeg_quality=jpeg_quality,
        export_keep_originals=False,
    )
    tris = sum(sum(max(0, len(p.vertices) - 2) for p in o.data.polygons) for o in _mesh_objs())
    print(f"  exported {out_path.name:32s} tris={tris:6d} size={out_path.stat().st_size:8d} B")


def _keep_largest_island(obj: bpy.types.Object) -> None:
    bm = bmesh.new()
    bm.from_mesh(obj.data)
    bm.verts.ensure_lookup_table()
    visited = set()
    components = []
    for v in bm.verts:
        if v.index in visited:
            continue
        comp = []
        stack = [v]
        visited.add(v.index)
        while stack:
            cur = stack.pop()
            comp.append(cur)
            for e in cur.link_edges:
                nb = e.other_vert(cur)
                if nb.index not in visited:
                    visited.add(nb.index)
                    stack.append(nb)
        components.append(comp)
    if len(components) > 1:
        components.sort(key=len, reverse=True)
        drop_verts = [v for comp in components[1:] for v in comp]
        print(f"  [lion] dropping {len(components) - 1} stray island(s) ({len(drop_verts)} verts)")
        bmesh.ops.delete(bm, geom=drop_verts, context="VERTS")
        bm.to_mesh(obj.data)
        obj.data.update()
    bm.free()


def _make_bake_target_image(name: str, size: int) -> bpy.types.Image:
    if name in bpy.data.images:
        bpy.data.images.remove(bpy.data.images[name])
    img = bpy.data.images.new(name, width=size, height=size, alpha=False, float_buffer=True)
    img.colorspace_settings.name = "Non-Color"
    return img


def _save_raw_png16(img: bpy.types.Image, out_path: Path, scene: bpy.types.Scene) -> None:
    scene.render.image_settings.file_format = "PNG"
    scene.render.image_settings.color_depth = "16"
    scene.render.image_settings.color_mode = "RGB"
    scene.view_settings.view_transform = "Raw"
    scene.view_settings.look = "None"
    img.save_render(str(out_path), scene=scene)


def _assign_emit_material(obj: bpy.types.Object, builder) -> bpy.types.Material:
    mat = bpy.data.materials.new(f"_tmp_bake_{obj.name}")
    mat.use_nodes = True
    nt = mat.node_tree
    nt.nodes.clear()
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    emit = nt.nodes.new("ShaderNodeEmission")
    nt.links.new(emit.outputs["Emission"], out.inputs["Surface"])
    builder(nt, emit)
    obj.data.materials.clear()
    obj.data.materials.append(mat)
    return mat


def _bake_selected_to_active(hp: bpy.types.Object, lp: bpy.types.Object, lp_tex_node, img: bpy.types.Image, bake_type: str, samples: int, scene: bpy.types.Scene, normal_space: str = "TANGENT") -> None:
    scene.cycles.samples = samples
    lp_tex_node.image = img
    lp.data.materials[0].node_tree.nodes.active = lp_tex_node
    bpy.ops.object.select_all(action="DESELECT")
    hp.select_set(True)
    lp.select_set(True)
    bpy.context.view_layer.objects.active = lp
    kwargs = {"type": bake_type, "margin": 16, "use_clear": True}
    if bake_type == "NORMAL":
        kwargs["normal_space"] = normal_space
    bpy.ops.object.bake(**kwargs)


def _find_linked_tex_image(sock) -> bpy.types.Image | None:
    """Walks upstream shader links from a BSDF socket to locate a packed/loaded TEX_IMAGE."""
    if not sock or not sock.is_linked:
        return None
    visited = set()
    stack = [sock.links[0].from_node]
    while stack:
        node = stack.pop()
        if node in visited:
            continue
        visited.add(node)
        if node.type == "TEX_IMAGE" and node.image is not None:
            return node.image
        for inp in node.inputs:
            if inp.is_linked:
                stack.append(inp.links[0].from_node)
    return None


def _dump_blender_image(img: bpy.types.Image, out_stem: Path) -> Path:
    if img.packed_file is not None and img.packed_file.data:
        ext = ".jpg" if img.file_format == "JPEG" or img.packed_file.data[:3] == b"\xff\xd8\xff" else ".png"
        out_p = out_stem.with_suffix(ext)
        out_p.write_bytes(bytes(img.packed_file.data))
        return out_p
    out_p = out_stem.with_suffix(".png")
    img.filepath_raw = str(out_p)
    img.file_format = "PNG"
    img.save()
    return out_p


def _set_constant_linear_color0(obj: bpy.types.Object, rgba: tuple[float, float, float, float]) -> None:
    while obj.data.color_attributes:
        obj.data.color_attributes.remove(obj.data.color_attributes[0])
    bm = bmesh.new()
    bm.from_mesh(obj.data)
    cl = bm.loops.layers.float_color.new("Col")
    for f in bm.faces:
        for loop in f.loops:
            loop[cl] = rgba
    bm.to_mesh(obj.data)
    bm.free()
    if obj.data.color_attributes:
        obj.data.color_attributes.active_color_index = 0
        obj.data.color_attributes.render_color_index = 0
    obj.data.update()


def _ingest_native_pbr_lion(obj: bpy.types.Object, lion_glb: Path, stone_roughness_floor: float) -> None:
    """Ingests a native PBR-textured GLB (e.g. Hunyuan3D 3.6 `hy-3d-3.6`) preserving UV0 & maps."""
    import subprocess

    mat_src = next((m for m in obj.data.materials if m and m.use_nodes), None)
    bsdf = next((n for n in mat_src.node_tree.nodes if n.type == "BSDF_PRINCIPLED"), None) if mat_src else None
    diff_img = _find_linked_tex_image(bsdf.inputs["Base Color"]) if bsdf else None
    nor_img = _find_linked_tex_image(bsdf.inputs["Normal"]) if bsdf else None
    orm_img = _find_linked_tex_image(bsdf.inputs["Roughness"]) if bsdf else None
    occ_img = None
    if mat_src:
        for n in mat_src.node_tree.nodes:
            if n.type == "GROUP" and "glTF Material Output" in n.name and "Occlusion" in n.inputs:
                occ_img = _find_linked_tex_image(n.inputs["Occlusion"])
                break

    print(f"  [lion-v36] native PBR detected ({lion_glb.name}) -> welding UV seams, preserving UV0 & textures (rough_floor={stone_roughness_floor:.2f})")
    _weld_uv_seams_watertight(obj, merge_dist=1e-4)
    _decimate_obj(obj, 48000)
    # Preserve upstream outward winding on welded multi-island glTFs and avoid opening cracks.
    _clean_degenerate_tris(obj, recalc_normals=False)
    _ground_and_center([obj], target_height=1.52, sink_z=0.01)

    native_dir = RAW_DIR / "lion_v36_native"
    native_dir.mkdir(parents=True, exist_ok=True)
    assert diff_img is not None
    diff_raw = _dump_blender_image(diff_img, native_dir / "native_diff")
    nor_raw = _dump_blender_image(nor_img, native_dir / "native_nor") if nor_img else None
    orm_raw = _dump_blender_image(orm_img, native_dir / "native_orm") if orm_img else None
    occ_raw = _dump_blender_image(occ_img, native_dir / "native_occ") if occ_img else None

    if occ_raw is None:
        print("  [lion-v36] no native occlusionTexture -> baking fast 1024px Cycles 0.55m AO on UV0 ...")
        scene = bpy.context.scene
        scene.render.engine = "CYCLES"
        scene.cycles.device = "CPU"
        scene.cycles.use_denoising = False
        scene.cycles.samples = 2
        scene.render.bake.use_selected_to_active = False
        scene.render.bake.margin = 12
        scene.render.bake.margin_type = "EXTEND"
        scene.render.bake.use_clear = True
        bake_mat = bpy.data.materials.new("_tmp_v36_ao_bake")
        bake_mat.use_nodes = True
        nt = bake_mat.node_tree
        nt.nodes.clear()
        out = nt.nodes.new("ShaderNodeOutputMaterial")
        emit = nt.nodes.new("ShaderNodeEmission")
        ao = nt.nodes.new("ShaderNodeAmbientOcclusion")
        ao.samples = 16
        ao.inputs["Distance"].default_value = 0.55
        nt.links.new(ao.outputs["AO"], emit.inputs["Color"])
        nt.links.new(emit.outputs["Emission"], out.inputs["Surface"])
        tex = nt.nodes.new("ShaderNodeTexImage")
        img_ao = _make_bake_target_image("lion_v36_ao_1k", 1024)
        tex.image = img_ao
        nt.nodes.active = tex
        obj.data.materials.clear()
        obj.data.materials.append(bake_mat)
        bpy.ops.object.select_all(action="DESELECT")
        obj.select_set(True)
        bpy.context.view_layer.objects.active = obj
        bpy.ops.object.bake(type="EMIT", margin=12, use_clear=True)
        occ_raw = native_dir / "native_ao_1k.png"
        _save_raw_png16(img_ao, occ_raw, scene)

    # Preprocess maps to <= 1536px q88/q90 and enforce matte stone floor + zero metallic when enabled.
    diff_out = native_dir / "lion_v36_diff_1536.jpg"
    arm_out = native_dir / "lion_v36_arm_1536.jpg"
    nor_out = native_dir / "lion_v36_nor_1536.jpg"
    prep_code = r"""
import sys
from pathlib import Path
import numpy as np
from PIL import Image

diff_in, orm_in, occ_in, nor_in, diff_out, arm_out, nor_out, r_floor = sys.argv[1:]
r_floor = float(r_floor)
def load_resize(p, sz):
    im = Image.open(p).convert("RGB")
    if max(im.size) > sz:
        s = sz / float(max(im.size))
        im = im.resize((max(1, int(round(im.size[0]*s))), max(1, int(round(im.size[1]*s)))), Image.Resampling.LANCZOS)
    return im

d_im = load_resize(diff_in, 1536)
d_im.save(diff_out, quality=88, optimize=True)
w, h = d_im.size

if orm_in != "-":
    orm = np.asarray(Image.open(orm_in).convert("RGB").resize((w, h), Image.Resampling.LANCZOS), dtype=np.float32) / 255.0
    rough = orm[..., 1]
    metal = orm[..., 2]
else:
    rough = np.full((h, w), 0.85, dtype=np.float32)
    metal = np.zeros((h, w), dtype=np.float32)
if r_floor > 0.0:
    rough = np.clip(rough, r_floor, 0.98)
    metal = np.zeros_like(rough)

if occ_in != "-":
    occ_arr = np.asarray(Image.open(occ_in))
    if occ_arr.dtype == np.uint16:
        occ_f = occ_arr.astype(np.float32) / 65535.0
    else:
        occ_f = occ_arr.astype(np.float32) / 255.0
    if occ_f.ndim == 3:
        occ_f = occ_f[..., 0]
    ao = np.asarray(Image.fromarray((np.clip(occ_f, 0, 1)*255).astype(np.uint8)).resize((w, h), Image.Resampling.LANCZOS), dtype=np.float32) / 255.0
elif orm_in != "-":
    ao = orm[..., 0]
else:
    ao = np.ones((h, w), dtype=np.float32)
ao = np.clip(ao, 0.14, 1.0)
arm = np.stack([ao, np.clip(rough, 0.04, 1.0), np.clip(metal, 0.0, 1.0)], axis=-1)
Image.fromarray(np.clip(arm * 255.0 + 0.5, 0, 255).astype(np.uint8)).save(arm_out, quality=90, optimize=True)

if nor_in != "-":
    n_im = load_resize(nor_in, 1536)
else:
    n_im = Image.new("RGB", (w, h), (128, 128, 255))
n_im.save(nor_out, quality=90, optimize=True)
print(f"  [lion-v36] prepped {w}x{h} rough=[{rough.min():.2f},{rough.mean():.2f},{rough.max():.2f}] metal_mean={metal.mean():.3f}")
"""
    subprocess.run(
        [
            "python3", "-c", prep_code,
            str(diff_raw),
            str(orm_raw) if orm_raw else "-",
            str(occ_raw) if occ_raw else "-",
            str(nor_raw) if nor_raw else "-",
            str(diff_out), str(arm_out), str(nor_out),
            str(stone_roughness_floor),
        ],
        check=True,
    )

    # Set linear COLOR_0=(1,0,0,1) so 1.5K native ARM.R owns AO without double-darkening.
    _set_constant_linear_color0(obj, (1.0, 0.0, 0.0, 1.0))
    mat = bpy.data.materials.new("ai_song_guardian_lion_v36_mat")
    _wire_pbr_textures(
        mat, diff_out, arm_out, nor_out,
        double_sided=False,
        zero_metallic=(stone_roughness_floor > 0.0),
        normal_strength=1.0,
    )
    obj.data.materials.clear()
    obj.data.materials.append(mat)
    _export_glb_with_vc("ai_song_guardian_lion_v1.glb", jpeg_quality=88)


def ingest_ai_lion(lion_glb: Path, force_retexture: bool = False, stone_roughness_floor: float = 0.76) -> None:
    import json, subprocess
    _reset_scene()
    bpy.ops.import_scene.gltf(filepath=str(lion_glb))
    objs = _mesh_objs()
    if not objs:
        raise RuntimeError(f"No mesh objects in {lion_glb}")
    bpy.ops.object.select_all(action="DESELECT")
    for o in objs:
        o.select_set(True)
    bpy.context.view_layer.objects.active = objs[0]
    if len(objs) > 1:
        bpy.ops.object.join()
    hp = _mesh_objs()[0]
    hp.name = "ai_song_guardian_lion_hp"
    _apply_transforms([hp])
    for p in hp.data.polygons:
        p.use_smooth = True

    has_embedded_pbr = any(
        (
            m
            and m.use_nodes
            and any(
                n.type == "BSDF_PRINCIPLED" and _find_linked_tex_image(n.inputs["Base Color"]) is not None
                for n in m.node_tree.nodes
            )
        )
        for m in hp.data.materials
    )
    if has_embedded_pbr and not force_retexture:
        # Skip `_keep_largest_island` on UV-unwrapped commercial GLBs: UV seams split
        # vertices into disconnected mesh islands, so deleting non-largest islands strips 95%+ of the model.
        _ingest_native_pbr_lion(hp, lion_glb, stone_roughness_floor)
        return

    _keep_largest_island(hp)

    _ground_and_center([hp], target_height=1.52, sink_z=0.01)
    hp_tris = sum(max(0, len(p.vertices) - 2) for p in hp.data.polygons)
    print(f"  [lion-a2] high-poly sculpt kept intact: {hp_tris} tris ({lion_glb.name})")

    # Duplicate high-poly -> low-poly game mesh (~38K tris) with unique non-overlapping UV0.
    lp = hp.copy()
    lp.data = hp.data.copy()
    lp.name = "ai_song_guardian_lion"
    bpy.context.scene.collection.objects.link(lp)
    _decimate_obj(lp, 38000)
    _clean_degenerate_tris(lp)
    while lp.data.uv_layers:
        lp.data.uv_layers.remove(lp.data.uv_layers[0])
    lp.data.uv_layers.new(name="UVMap")
    bpy.ops.object.select_all(action="DESELECT")
    lp.select_set(True)
    bpy.context.view_layer.objects.active = lp
    bpy.ops.object.mode_set(mode="EDIT")
    bpy.ops.mesh.select_all(action="SELECT")
    bpy.ops.uv.smart_project(angle_limit=1.32, island_margin=0.006)
    bpy.ops.object.mode_set(mode="OBJECT")

    # Compute exact bounding box of high-poly for lossless 16-bit PNG world-pos encoding.
    bmin = Vector((1e9, 1e9, 1e9))
    bmax = Vector((-1e9, -1e9, -1e9))
    for corner in hp.bound_box:
        wc = hp.matrix_world @ Vector(corner)
        bmin.x, bmin.y, bmin.z = min(bmin.x, wc.x), min(bmin.y, wc.y), min(bmin.z, wc.z)
        bmax.x, bmax.y, bmax.z = max(bmax.x, wc.x), max(bmax.y, wc.y), max(bmax.z, wc.z)
    bsize = Vector((max(bmax.x - bmin.x, 1e-4), max(bmax.y - bmin.y, 1e-4), max(bmax.z - bmin.z, 1e-4)))

    bake_dir = RAW_DIR / "lion_a2_bake"
    bake_dir.mkdir(parents=True, exist_ok=True)
    (bake_dir / "bake_meta.json").write_text(
        json.dumps({"bmin": [bmin.x, bmin.y, bmin.z], "bmax": [bmax.x, bmax.y, bmax.z]}, indent=2),
        encoding="utf-8",
    )

    # Configure Blender Cycles CPU selected-to-active 2K baking.
    scene = bpy.context.scene
    scene.render.engine = "CYCLES"
    scene.cycles.device = "CPU"
    scene.cycles.use_denoising = False
    scene.render.bake.use_selected_to_active = True
    scene.render.bake.cage_extrusion = 0.018
    scene.render.bake.max_ray_distance = 0.05
    scene.render.bake.margin = 16
    scene.render.bake.margin_type = "EXTEND"
    scene.render.bake.use_clear = True

    lp_mat = bpy.data.materials.new("_lp_bake_target")
    lp_mat.use_nodes = True
    lp_nt = lp_mat.node_tree
    lp_tex = lp_nt.nodes.new("ShaderNodeTexImage")
    lp.data.materials.clear()
    lp.data.materials.append(lp_mat)

    bake_size = 2048
    print("  [lion-a2] baking 2K Tangent Normal from high-poly -> low-poly ...")
    img_nrm = _make_bake_target_image("lion_hp_normal_2k", bake_size)
    _bake_selected_to_active(hp, lp, lp_tex, img_nrm, "NORMAL", 4, scene)
    _save_raw_png16(img_nrm, bake_dir / "lion_hp_normal_2k.png", scene)

    print("  [lion-a2] baking 2K Cycles Ray-Traced AO (distance=0.55m) ...")
    def _build_ao(nt, emit):
        ao = nt.nodes.new("ShaderNodeAmbientOcclusion")
        ao.samples = 16
        ao.inputs["Distance"].default_value = 0.55
        nt.links.new(ao.outputs["AO"], emit.inputs["Color"])
    _assign_emit_material(hp, _build_ao)
    img_ao = _make_bake_target_image("lion_hp_ao_2k", bake_size)
    _bake_selected_to_active(hp, lp, lp_tex, img_ao, "EMIT", 2, scene)
    _save_raw_png16(img_ao, bake_dir / "lion_hp_ao_2k.png", scene)

    print("  [lion-a2] baking 2K World Position (16-bit PNG bbox-normalized) ...")
    def _build_wpos(nt, emit):
        geom = nt.nodes.new("ShaderNodeNewGeometry")
        sub = nt.nodes.new("ShaderNodeVectorMath")
        sub.operation = "SUBTRACT"
        sub.inputs[1].default_value = (bmin.x, bmin.y, bmin.z)
        div = nt.nodes.new("ShaderNodeVectorMath")
        div.operation = "DIVIDE"
        div.inputs[1].default_value = (bsize.x, bsize.y, bsize.z)
        nt.links.new(geom.outputs["Position"], sub.inputs[0])
        nt.links.new(sub.outputs["Vector"], div.inputs[0])
        nt.links.new(div.outputs["Vector"], emit.inputs["Color"])
    _assign_emit_material(hp, _build_wpos)
    img_wp = _make_bake_target_image("lion_hp_wpos_2k", bake_size)
    _bake_selected_to_active(hp, lp, lp_tex, img_wp, "EMIT", 1, scene)
    _save_raw_png16(img_wp, bake_dir / "lion_hp_wpos_2k.png", scene)

    print("  [lion-a2] baking 2K World Normal (16-bit PNG) ...")
    def _build_wnrm(nt, emit):
        geom = nt.nodes.new("ShaderNodeNewGeometry")
        mad = nt.nodes.new("ShaderNodeVectorMath")
        mad.operation = "MULTIPLY_ADD"
        mad.inputs[1].default_value = (0.5, 0.5, 0.5)
        mad.inputs[2].default_value = (0.5, 0.5, 0.5)
        nt.links.new(geom.outputs["Normal"], mad.inputs[0])
        nt.links.new(mad.outputs["Vector"], emit.inputs["Color"])
    _assign_emit_material(hp, _build_wnrm)
    img_wn = _make_bake_target_image("lion_hp_wnrm_2k", bake_size)
    _bake_selected_to_active(hp, lp, lp_tex, img_wn, "EMIT", 1, scene)
    _save_raw_png16(img_wn, bake_dir / "lion_hp_wnrm_2k.png", scene)

    # Drop high-poly before exporting low-poly game mesh.
    bpy.data.objects.remove(hp, do_unlink=True)

    # Synthesize final 1536px multi-scale weathered Song granite PBR trio with system python3.
    synth_script = Path(__file__).resolve().parent / "bake_lion_pbr.py"
    ph_dir = RAW_DIR / "polyhaven_granite"
    subprocess.run(["python3", str(synth_script), str(bake_dir), str(ph_dir), "1536"], check=True)

    # Set linear FLOAT_COLOR COLOR_0 = (1.0, 0.0, 0.0, 1.0): 2K ARM.R carries exact Cycles AO,
    # and 2K unique albedo/ARM carries pixel-level edge wear & basal moss (avoiding double-darkening).
    _set_constant_linear_color0(lp, (1.0, 0.0, 0.0, 1.0))

    mat = bpy.data.materials.new("ai_song_guardian_lion_granite_a2_mat")
    _wire_pbr_textures(
        mat,
        bake_dir / "lion_a2_diff.jpg",
        bake_dir / "lion_a2_arm.jpg",
        bake_dir / "lion_a2_nor.jpg",
        double_sided=False,
        zero_metallic=True,
        normal_strength=1.0,
    )
    lp.data.materials.clear()
    lp.data.materials.append(mat)
    _export_glb_with_vc("ai_song_guardian_lion_v1.glb", jpeg_quality=88)


def main() -> None:
    args = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
    only_lion = "--only-lion" in args
    only_statue = "--only-statue" in args
    force_retexture = "--force-retexture" in args
    stone_roughness_floor = 0.76
    if "--stone-roughness-floor" in args:
        idx = args.index("--stone-roughness-floor")
        stone_roughness_floor = float(args[idx + 1])
    if only_statue:
        print("Ingesting Poly Haven CC0 stone statue (concrete_cat_statue) -> assets/meshes/qinghe_1122/ ...")
        ingest_stone_statue()
        return
    if not only_lion:
        print("Ingesting Poly Haven CC0 commercial scans -> assets/meshes/qinghe_1122/ ...")
        ingest_boulder()
        ingest_antique_jar()
        ingest_fern()
        ingest_stone_statue()
    lion_path = RAW_DIR / "ai_lion_v36_raw.glb"
    if not lion_path.exists():
        lion_path = RAW_DIR / "ai_lion_a2_raw.glb"
    if not lion_path.exists():
        lion_path = RAW_DIR / "ai_lion_raw.glb"
    if "--lion" in args:
        idx = args.index("--lion")
        lion_path = Path(args[idx + 1]).resolve()
    if lion_path.exists():
        print(f"Ingesting AI-generated guardian lion ({lion_path.name}) ...")
        ingest_ai_lion(lion_path, force_retexture=force_retexture, stone_roughness_floor=stone_roughness_floor)


if __name__ == "__main__":
    main()
