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
        for corner in o.bound_box:
            wc = o.matrix_world @ Vector(corner)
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
    _apply_transforms(objs)
    if abs(sink_z) > 1e-5:
        for o in objs:
            o.location.z -= sink_z
        _apply_transforms(objs)


def _decimate_obj(obj: bpy.types.Object, target_tris: int) -> None:
    cur_tris = sum(max(0, len(p.vertices) - 2) for p in obj.data.polygons)
    if cur_tris <= target_tris or cur_tris <= 0:
        return
    ratio = max(0.05, min(1.0, target_tris / float(cur_tris)))
    mod = obj.modifiers.new(name="Decimate", type="DECIMATE")
    mod.ratio = ratio
    mod.use_collapse_triangulate = True
    bpy.ops.object.select_all(action="DESELECT")
    obj.select_set(True)
    bpy.context.view_layer.objects.active = obj
    bpy.ops.object.modifier_apply(modifier=mod.name)


def _clean_degenerate_tris(obj: bpy.types.Object) -> None:
    bm = bmesh.new()
    bm.from_mesh(obj.data)
    bmesh.ops.triangulate(bm, faces=bm.faces[:])
    bmesh.ops.dissolve_degenerate(bm, dist=1e-5, edges=bm.edges[:])
    # Drop any zero-area sliver triangles that could trip `inspect_glb_qc`.
    bad_faces = [f for f in bm.faces if f.calc_area() < 1e-7]
    if bad_faces:
        bmesh.ops.delete(bm, geom=bad_faces, context="FACES")
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces[:])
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


def ingest_ai_lion(lion_glb: Path) -> None:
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
    obj = _mesh_objs()[0]
    obj.name = "ai_song_guardian_lion"
    _apply_transforms([obj])
    _keep_largest_island(obj)
    _decimate_obj(obj, 28000)
    _clean_degenerate_tris(obj)
    _ground_and_center([obj], target_height=1.52, sink_z=0.01)
    _bake_bvh_vertex_colors(obj, ray_count=24, ray_dist=0.55)

    has_embedded_tex = any(
        (m and m.use_nodes and any(n.type == "TEX_IMAGE" and n.image is not None for n in m.node_tree.nodes))
        for m in obj.data.materials
    )
    if not has_embedded_tex:
        print("  [lion] shape-only Hunyuan3D-2mini GLB -> BVH AO/convex wear + Box UVs + Poly Haven rock_01 granite PBR")
        _apply_box_project_uvs(obj, tiles_per_meter=1.35)
        ph_dir = RAW_DIR / "polyhaven_granite"
        diff_p = ph_dir / "rock_01_diff_prep_1k.jpg"
        arm_p = ph_dir / "rock_01_arm_prep_1k.jpg"
        nor_p = ph_dir / "rock_01_nor_prep_1k.jpg"
        if not (diff_p.exists() and arm_p.exists() and nor_p.exists()):
            raise RuntimeError(f"Missing preprocessed Poly Haven rock_01 maps in {ph_dir}")
        mat = bpy.data.materials.new("ai_song_guardian_lion_granite_mat")
        _wire_pbr_textures(
            mat,
            diff_p,
            arm_p,
            nor_p,
            double_sided=False,
            zero_metallic=True,
            normal_strength=0.85,
        )
        obj.data.materials.clear()
        obj.data.materials.append(mat)
    else:
        print("  [lion] preserving embedded painted PBR textures!")
    _export_glb_with_vc("ai_song_guardian_lion_v1.glb", jpeg_quality=86)


def main() -> None:
    args = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
    only_lion = "--only-lion" in args
    if not only_lion:
        print("Ingesting Poly Haven CC0 commercial scans -> assets/meshes/qinghe_1122/ ...")
        ingest_boulder()
        ingest_antique_jar()
        ingest_fern()
    lion_path = RAW_DIR / "ai_lion_raw.glb"
    if "--lion" in args:
        idx = args.index("--lion")
        lion_path = Path(args[idx + 1]).resolve()
    if lion_path.exists():
        print(f"Ingesting AI-generated guardian lion ({lion_path.name}) ...")
        ingest_ai_lion(lion_path)


if __name__ == "__main__":
    main()
