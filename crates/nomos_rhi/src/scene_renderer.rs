//! Camera-relative PBR scene snapshot, deterministic projection, and PNG frame readback.

use std::fs::File;
use std::io::BufWriter;
use std::path::Path;

use bytemuck::{Pod, Zeroable};
use glam::{Mat4, Vec3, Vec4};
use nomos_core::{math::DetMath, WorldPos, MICROMETERS_PER_METER};
use nomos_world_ir::{IrValue, ResolvedEntityRecord, ResolvedSceneLockfile};
use serde::{Deserialize, Serialize};

use crate::graph::{
    CompiledRenderGraph, RenderGraphBuilder, RenderPassDecl, ResourceAccess, ResourceKind,
};
use crate::{RenderResourceState, RhiBackendTrack, RhiError};

/// Shared twilight clear color across Metal and WebGPU tracks (`Rgba8Unorm`).
pub const CLEAR_COLOR_RGBA: [f64; 4] = [0.055, 0.075, 0.125, 1.0];

/// Number of vertices in the built-in unit cube stored at the front of [`SceneRenderSnapshot::vertices`].
pub const UNIT_CUBE_VERTEX_COUNT: u32 = 36;

/// Vertex-pulled geometry record matching `shaders/pbr_basic.slang` (`32` bytes).
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Pod, Zeroable)]
pub struct VertexData {
    pub pos_u: [f32; 4],
    pub norm_v: [f32; 4],
}

/// Per-frame constant buffer matching `g_frame` (`112` bytes, `std140` / `natural`).
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Pod, Zeroable)]
pub struct FrameUniforms {
    pub view_proj: [[f32; 4]; 4],
    pub sun_dir_intensity: [f32; 4],
    pub sun_color: [f32; 4],
    pub camera_pos_rel: [f32; 4],
}

/// Per-draw constant buffer matching `g_draw` (`96` bytes, `std140` / `natural`).
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Pod, Zeroable)]
pub struct DrawUniforms {
    pub model: [[f32; 4]; 4],
    pub base_color: [f32; 4],
    pub metallic_roughness_mat_id: [f32; 4],
}

/// Single rendered unit-cube draw command in camera-relative meters.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SceneDrawItem {
    pub uniforms: DrawUniforms,
}

/// Custom mesh draw command referencing a vertex sub-range inside [`SceneRenderSnapshot::vertices`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CustomDrawItem {
    pub uniforms: DrawUniforms,
    pub vertex_start: u32,
    pub vertex_count: u32,
}

/// Camera-relative view specification (`WorldPos` in micrometers + deterministic clip planes).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SceneCameraView {
    pub origin: WorldPos,
    pub target: WorldPos,
    pub fov_y_rad: f32,
    pub z_near: f32,
    pub z_far: f32,
}

impl Default for SceneCameraView {
    fn default() -> Self {
        Self {
            origin: WorldPos::from_micrometers(18 * MICROMETERS_PER_METER, 14 * MICROMETERS_PER_METER, 14 * MICROMETERS_PER_METER),
            target: WorldPos::from_micrometers(0, 2 * MICROMETERS_PER_METER, -12 * MICROMETERS_PER_METER),
            fov_y_rad: 0.85,
            z_near: 0.05,
            z_far: 250.0,
        }
    }
}

/// Platform-agnostic frame submission consumed verbatim by Metal and WebGPU backends.
#[derive(Clone, Debug)]
pub struct SceneRenderSnapshot {
    pub width: u32,
    pub height: u32,
    pub frame_uniforms: FrameUniforms,
    pub view_matrix: [[f32; 4]; 4],
    pub proj_matrix: [[f32; 4]; 4],
    pub vertices: Vec<VertexData>,
    pub albedo_rgba8: Vec<u8>,
    pub albedo_size: u32,
    pub draws: Vec<SceneDrawItem>,
    pub custom_draws: Vec<CustomDrawItem>,
    pub render_graph: CompiledRenderGraph,
}

/// Readback RGBA8 frame with deterministic BLAKE3 digest and parity comparison helpers.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct RenderedFrame {
    pub track: RhiBackendTrack,
    pub width: u32,
    pub height: u32,
    pub rgba8: Vec<u8>,
    pub pixel_blake3: String,
    pub non_background_pixels: u32,
    pub render_graph_blake3: [u8; 32],
}

impl RenderedFrame {
    /// Builds a [`RenderedFrame`] from tightly packed RGBA8 pixels.
    pub fn from_rgba8(
        track: RhiBackendTrack,
        width: u32,
        height: u32,
        rgba8: Vec<u8>,
        render_graph_blake3: [u8; 32],
    ) -> Self {
        let pixel_blake3 = blake3::hash(&rgba8).to_hex().to_string();
        let bg_r = (CLEAR_COLOR_RGBA[0] * 255.0) as i32;
        let bg_g = (CLEAR_COLOR_RGBA[1] * 255.0) as i32;
        let bg_b = (CLEAR_COLOR_RGBA[2] * 255.0) as i32;

        let mut non_background_pixels = 0_u32;
        for px in rgba8.as_chunks::<4>().0 {
            let dr = (i32::from(px[0]) - bg_r).abs();
            let dg = (i32::from(px[1]) - bg_g).abs();
            let db = (i32::from(px[2]) - bg_b).abs();
            if dr > 6 || dg > 6 || db > 6 {
                non_background_pixels += 1;
            }
        }

        Self {
            track,
            width,
            height,
            rgba8,
            pixel_blake3,
            non_background_pixels,
            render_graph_blake3,
        }
    }

    /// Writes this frame as an RGBA8 PNG file.
    pub fn write_png(&self, path: &Path) -> Result<(), RhiError> {
        if let Some(parent) = path.parent() {
            std::fs::create_dir_all(parent).map_err(|e| RhiError::Io(e.to_string()))?;
        }
        let file = File::create(path).map_err(|e| RhiError::Io(e.to_string()))?;
        let writer = BufWriter::new(file);
        let mut encoder = png::Encoder::new(writer, self.width, self.height);
        encoder.set_color(png::ColorType::Rgba);
        encoder.set_depth(png::BitDepth::Eight);
        encoder.set_compression(png::Compression::Fast);
        encoder.set_filter(png::Filter::NoFilter);
        let mut png_writer = encoder
            .write_header()
            .map_err(|e| RhiError::Io(e.to_string()))?;
        png_writer
            .write_image_data(&self.rgba8)
            .map_err(|e| RhiError::Io(e.to_string()))?;
        Ok(())
    }

    /// Mean absolute RGB difference normalized to `[0.0, 1.0]` (`< 5/255` verifies parity).
    pub fn mean_abs_rgb_diff(&self, other: &Self) -> f32 {
        assert_eq!(self.width, other.width);
        assert_eq!(self.height, other.height);
        let mut sum: u64 = 0;
        let pixel_count = (self.width as u64) * (self.height as u64);
        for (a, b) in self
            .rgba8
            .as_chunks::<4>()
            .0
            .iter()
            .zip(other.rgba8.as_chunks::<4>().0.iter())
        {
            sum += u64::from(a[0].abs_diff(b[0]));
            sum += u64::from(a[1].abs_diff(b[1]));
            sum += u64::from(a[2].abs_diff(b[2]));
        }
        (sum as f64 / (pixel_count as f64 * 3.0 * 255.0)) as f32
    }
}

/// Generates a CCW outward-wound 36-vertex unit cube centered at `(0, 0, 0)` spanning `[-0.5, 0.5]^3`.
pub fn unit_cube_vertices() -> Vec<VertexData> {
    let push_face = |out: &mut Vec<VertexData>, p: [[f32; 3]; 4], n: [f32; 3]| {
        let uv = [[0.0, 1.0], [1.0, 1.0], [1.0, 0.0], [0.0, 0.0]];
        for idx in [0usize, 1, 2, 0, 2, 3] {
            out.push(VertexData {
                pos_u: [p[idx][0], p[idx][1], p[idx][2], uv[idx][0]],
                norm_v: [n[0], n[1], n[2], uv[idx][1]],
            });
        }
    };

    let mut out = Vec::with_capacity(36);
    // +Z front
    push_face(
        &mut out,
        [
            [-0.5, -0.5, 0.5],
            [0.5, -0.5, 0.5],
            [0.5, 0.5, 0.5],
            [-0.5, 0.5, 0.5],
        ],
        [0.0, 0.0, 1.0],
    );
    // -Z back
    push_face(
        &mut out,
        [
            [0.5, -0.5, -0.5],
            [-0.5, -0.5, -0.5],
            [-0.5, 0.5, -0.5],
            [0.5, 0.5, -0.5],
        ],
        [0.0, 0.0, -1.0],
    );
    // +X right
    push_face(
        &mut out,
        [
            [0.5, -0.5, 0.5],
            [0.5, -0.5, -0.5],
            [0.5, 0.5, -0.5],
            [0.5, 0.5, 0.5],
        ],
        [1.0, 0.0, 0.0],
    );
    // -X left
    push_face(
        &mut out,
        [
            [-0.5, -0.5, -0.5],
            [-0.5, -0.5, 0.5],
            [-0.5, 0.5, 0.5],
            [-0.5, 0.5, -0.5],
        ],
        [-1.0, 0.0, 0.0],
    );
    // +Y top
    push_face(
        &mut out,
        [
            [-0.5, 0.5, 0.5],
            [0.5, 0.5, 0.5],
            [0.5, 0.5, -0.5],
            [-0.5, 0.5, -0.5],
        ],
        [0.0, 1.0, 0.0],
    );
    // -Y bottom
    push_face(
        &mut out,
        [
            [-0.5, -0.5, -0.5],
            [0.5, -0.5, -0.5],
            [0.5, -0.5, 0.5],
            [-0.5, -0.5, 0.5],
        ],
        [0.0, -1.0, 0.0],
    );
    out
}

/// Deterministic 64×64 RGBA8 procedural Northern Song timber-and-stone masonry texture.
pub fn procedural_song_timber_albedo_64x64() -> Vec<u8> {
    let size = 64_usize;
    let mut pixels = Vec::with_capacity(size * size * 4);
    for y in 0..size {
        for x in 0..size {
            let plank = ((y / 8) % 2) as u8;
            let seam_y = y % 8 == 0;
            let seam_x = (x + usize::from(plank) * 16) % 32 == 0;
            let grain = (((x * 13 + y * 7) ^ (y * 31)) & 0x1F) as f32 / 31.0;
            let base = if seam_y || seam_x {
                0.56
            } else {
                0.80 + grain * 0.18
            };
            let warm = if plank == 0 { 1.0 } else { 0.94 };
            let r = (base * warm * 255.0).clamp(0.0, 255.0) as u8;
            let g = (base * 0.96 * 255.0).clamp(0.0, 255.0) as u8;
            let b = (base * 0.90 * 255.0).clamp(0.0, 255.0) as u8;
            pixels.extend_from_slice(&[r, g, b, 255]);
        }
    }
    pixels
}

/// Deterministic right-handed `0..1` clip-depth perspective matrix using `DetMath::tan_f32`.
pub fn perspective_rh_zero_to_one(fov_y_rad: f32, aspect: f32, z_near: f32, z_far: f32) -> Mat4 {
    let f = 1.0_f32 / DetMath::tan_f32(fov_y_rad * 0.5_f32);
    let nf = 1.0_f32 / (z_near - z_far);
    Mat4::from_cols(
        Vec4::new(f / aspect, 0.0, 0.0, 0.0),
        Vec4::new(0.0, f, 0.0, 0.0),
        Vec4::new(0.0, 0.0, z_far * nf, -1.0),
        Vec4::new(0.0, 0.0, z_far * z_near * nf, 0.0),
    )
}

fn normalize_det(v: Vec3) -> Vec3 {
    let len_sq = v.x * v.x + v.y * v.y + v.z * v.z;
    let inv = 1.0_f32 / DetMath::sqrt_f32(len_sq.max(1e-12));
    Vec3::new(v.x * inv, v.y * inv, v.z * inv)
}

/// Deterministic right-handed look-at view matrix using `DetMath::sqrt_f32`.
pub fn look_at_rh_deterministic(eye: Vec3, target: Vec3, up: Vec3) -> Mat4 {
    let f = normalize_det(target - eye);
    let s = normalize_det(f.cross(up));
    let u = s.cross(f);
    Mat4::from_cols(
        Vec4::new(s.x, u.x, -f.x, 0.0),
        Vec4::new(s.y, u.y, -f.y, 0.0),
        Vec4::new(s.z, u.z, -f.z, 0.0),
        Vec4::new(-s.dot(eye), -u.dot(eye), f.dot(eye), 1.0),
    )
}

fn classify_entity_material(rec: &ResolvedEntityRecord) -> ([f32; 4], [f32; 4]) {
    let uri = rec.prefab.0.as_str();
    let is_lit = matches!(rec.merged_fields.get("lit"), Some(IrValue::Bool(true)))
        || matches!(rec.merged_fields.get("torch_lit"), Some(IrValue::Bool(true)));

    if uri.contains("oil_lantern") {
        if is_lit {
            ([1.8, 1.15, 0.35, 1.0], [0.05, 0.25, 0.0, 5.0])
        } else {
            ([0.16, 0.14, 0.12, 1.0], [0.6, 0.55, 0.0, 5.0])
        }
    } else if uri.contains("granary_roof") || uri.contains("eaves") || uri.contains("tile_roof") {
        ([0.28, 0.30, 0.34, 1.0], [0.05, 0.72, 0.85, 8.0])
    } else if uri.contains("granary") {
        ([0.56, 0.38, 0.22, 1.0], [0.0, 0.78, 0.82, 1.0])
    } else if uri.contains("pillar") {
        ([0.64, 0.60, 0.54, 1.0], [0.0, 0.88, 0.70, 3.0])
    } else if uri.contains("gatehouse") {
        ([0.46, 0.33, 0.23, 1.0], [0.0, 0.80, 0.85, 1.0])
    } else if uri.contains("watchtower") {
        let warm = if is_lit { 1.15 } else { 0.85 };
        ([0.52 * warm, 0.38 * warm, 0.24 * warm, 1.0], [0.05, 0.72, 0.85, 2.0])
    } else if uri.contains("wall") {
        ([0.58, 0.54, 0.46, 1.0], [0.0, 0.92, 0.75, 3.0])
    } else if uri.contains("supply_crate") {
        ([0.66, 0.48, 0.26, 1.0], [0.0, 0.78, 0.65, 4.0])
    } else if uri.contains("jin_heavy_sentry") {
        ([0.74, 0.22, 0.18, 1.0], [0.45, 0.42, 0.15, 6.0])
    } else if uri.contains("operative_scout") {
        ([0.18, 0.62, 0.56, 1.0], [0.25, 0.48, 0.10, 7.0])
    } else {
        ([0.62, 0.62, 0.62, 1.0], [0.1, 0.6, 0.5, 0.0])
    }
}

fn build_forward_render_graph(width: u32, height: u32, albedo_size: u32) -> CompiledRenderGraph {
    let mut builder = RenderGraphBuilder::new();
    let vertex_buf = builder.add_resource(
        "cube_vertices",
        ResourceKind::Buffer,
        RenderResourceState::ComputeShaderRead,
    );
    let albedo_tex = builder.add_resource(
        "song_timber_albedo",
        ResourceKind::ColorTexture2D {
            width: albedo_size,
            height: albedo_size,
        },
        RenderResourceState::ComputeShaderRead,
    );
    let color_rt = builder.add_resource(
        "color_rt",
        ResourceKind::ColorTexture2D { width, height },
        RenderResourceState::Undefined,
    );
    let depth_rt = builder.add_resource(
        "depth_rt",
        ResourceKind::DepthTexture2D { width, height },
        RenderResourceState::Undefined,
    );
    builder.add_pass(RenderPassDecl {
        name: "pbr_whitebox_forward".to_owned(),
        reads: vec![
            ResourceAccess {
                resource: vertex_buf,
                state: RenderResourceState::ComputeShaderRead,
            },
            ResourceAccess {
                resource: albedo_tex,
                state: RenderResourceState::ComputeShaderRead,
            },
        ],
        writes: vec![
            ResourceAccess {
                resource: color_rt,
                state: RenderResourceState::RasterColorAttachment,
            },
            ResourceAccess {
                resource: depth_rt,
                state: RenderResourceState::RasterDepthReadWrite,
            },
        ],
    });
    builder.add_pass(RenderPassDecl {
        name: "present_readback".to_owned(),
        reads: vec![ResourceAccess {
            resource: color_rt,
            state: RenderResourceState::PresentSrc,
        }],
        writes: vec![],
    });
    builder
        .compile()
        .expect("default whitebox RenderGraph compiles cleanly")
}

fn build_frame_uniforms(camera: SceneCameraView, width: u32, height: u32) -> (FrameUniforms, [[f32; 4]; 4], [[f32; 4]; 4]) {
    let target_rel = camera.target.camera_relative_meters_f32(camera.origin);
    let forward = normalize_det(target_rel);
    let up = if forward.cross(Vec3::Y).length_squared() > 1e-6 { Vec3::Y } else { Vec3::Z };
    let view = look_at_rh_deterministic(Vec3::ZERO, target_rel, up);
    let z_near = camera.z_near.max(1e-4);
    let proj = perspective_rh_zero_to_one(camera.fov_y_rad, (width.max(1) as f32) / (height.max(1) as f32), z_near, camera.z_far.max(z_near + 0.1));
    let sun_dir = normalize_det(Vec3::new(0.55, 0.72, 0.42));
    let uniforms = FrameUniforms {
        view_proj: (proj * view).to_cols_array_2d(),
        sun_dir_intensity: [sun_dir.x, sun_dir.y, sun_dir.z, 3.2],
        sun_color: [1.0, 0.89, 0.74, 0.95],
        camera_pos_rel: [0.0, 0.0, 0.0, 1.0],
    };
    (uniforms, view.to_cols_array_2d(), proj.to_cols_array_2d())
}

impl SceneRenderSnapshot {
    /// Builds an empty camera-relative snapshot (unit cube + procedural albedo + RenderGraph)
    /// for custom cartridge scenes such as 10cm FPS inspection at 5,000km LWC coordinates.
    pub fn build_empty_with_camera(camera: SceneCameraView, width: u32, height: u32) -> Self {
        let (w, h, albedo_size) = (width.max(1), height.max(1), 64_u32);
        let (frame_uniforms, view_matrix, proj_matrix) = build_frame_uniforms(camera, w, h);
        Self {
            width: w,
            height: h,
            frame_uniforms,
            view_matrix,
            proj_matrix,
            vertices: unit_cube_vertices(),
            albedo_rgba8: procedural_song_timber_albedo_64x64(),
            albedo_size,
            draws: Vec::new(),
            custom_draws: Vec::new(),
            render_graph: build_forward_render_graph(w, h, albedo_size),
        }
    }

    /// Appends arbitrary triangle vertices and records a [`CustomDrawItem`] over their exact range.
    pub fn append_custom_mesh(&mut self, vertices: &[VertexData], uniforms: DrawUniforms) {
        if vertices.is_empty() {
            return;
        }
        let vertex_start = self.vertices.len() as u32;
        self.vertices.extend_from_slice(vertices);
        self.custom_draws.push(CustomDrawItem { uniforms, vertex_start, vertex_count: vertices.len() as u32 });
    }

    /// Appends a camera-relative oriented box draw item via [`WorldPos::camera_relative_transform_f32`].
    #[allow(clippy::too_many_arguments)]
    pub fn append_world_box(
        &mut self,
        camera_origin: WorldPos,
        world_pos: WorldPos,
        yaw_micro_rad: i32,
        size_m: Vec3,
        center_offset_m: Vec3,
        base_color: [f32; 4],
        mr_mat: [f32; 4],
    ) {
        let model = world_pos.camera_relative_transform_f32(camera_origin, yaw_micro_rad, 0)
            * Mat4::from_translation(center_offset_m)
            * Mat4::from_scale(size_m);
        self.draws.push(SceneDrawItem {
            uniforms: DrawUniforms { model: model.to_cols_array_2d(), base_color, metallic_roughness_mat_id: mr_mat },
        });
    }

    /// Builds a camera-relative PBR snapshot strictly using `WorldPos::camera_relative_transform_f32`.
    pub fn from_resolved_scene(lockfile: &ResolvedSceneLockfile, width: u32, height: u32) -> Self {
        let cam = SceneCameraView { z_near: 0.2, z_far: 200.0, ..SceneCameraView::default() };
        Self::from_resolved_scene_with_camera(lockfile, cam, width, height, false, None)
    }

    /// Builds an interactive camera-relative PBR snapshot with roof cutaway and gold selection highlight.
    pub fn from_resolved_scene_with_camera(
        lockfile: &ResolvedSceneLockfile,
        camera: SceneCameraView,
        width: u32,
        height: u32,
        roof_cutaway_active: bool,
        selected_entity_id: Option<&str>,
    ) -> Self {
        let mut snapshot = Self::build_empty_with_camera(camera, width, height);
        snapshot.draws.reserve(lockfile.entities.len() + 4);
        snapshot.append_world_box(
            camera.origin,
            WorldPos::from_micrometers(0, -100_000, -10 * MICROMETERS_PER_METER),
            0,
            Vec3::new(42.0, 0.2, 42.0),
            Vec3::ZERO,
            [0.24, 0.25, 0.23, 1.0],
            [0.0, 0.95, 0.55, 0.0],
        );
        let diamond_rot = WorldPos::ZERO.camera_relative_transform_f32(WorldPos::ZERO, 785_398, 615_480);

        for rec in &lockfile.entities {
            if roof_cutaway_active
                && (matches!(rec.merged_fields.get("cutaway_layer"), Some(IrValue::Int(l)) if *l > 0)
                    || rec.id.to_ascii_lowercase().contains("roof"))
            {
                continue;
            }
            let size = rec.bounds_um.size_um();
            let (sx, sz) = ((size[0].max(100_000) as f64 / 1e6) as f32, (size[2].max(100_000) as f64 / 1e6) as f32);
            let mut sy = (size[1].max(100_000) as f64 / 1e6) as f32;
            let (min_y_m, max_y_m) = ((rec.bounds_um.min_um[1] as f64 / 1e6) as f32, (rec.bounds_um.max_um[1] as f64 / 1e6) as f32);
            let cx = ((rec.bounds_um.min_um[0] + rec.bounds_um.max_um[0]) as f64 / 2e6) as f32;
            let mut cy = ((rec.bounds_um.min_um[1] + rec.bounds_um.max_um[1]) as f64 / 2e6) as f32;
            let cz = ((rec.bounds_um.min_um[2] + rec.bounds_um.max_um[2]) as f64 / 2e6) as f32;

            let sliced = roof_cutaway_active && rec.bounds_um.max_um[1] > 2_800_000 && min_y_m < 2.55;
            let effective_max_y = if sliced {
                sy = (2.6_f32 - min_y_m).max(0.1);
                cy = (min_y_m + 2.6_f32) * 0.5;
                2.6_f32
            } else {
                max_y_m
            };

            let base_tf = rec.world_pos.camera_relative_transform_f32(camera.origin, rec.yaw_micro_rad, 0);
            let model = base_tf * Mat4::from_translation(Vec3::new(cx, cy, cz)) * Mat4::from_scale(Vec3::new(sx, sy, sz));
            let (mut base_color, mut mr_mat) = classify_entity_material(rec);
            let is_selected = selected_entity_id == Some(rec.id.as_str());
            if is_selected {
                base_color = [1.65, 1.30, 0.28, 1.0];
                mr_mat = [0.25, 0.28, 0.10, mr_mat[3]];
            }
            snapshot.draws.push(SceneDrawItem {
                uniforms: DrawUniforms { model: model.to_cols_array_2d(), base_color, metallic_roughness_mat_id: mr_mat },
            });
            if sliced {
                let rim = base_tf * Mat4::from_translation(Vec3::new(cx, effective_max_y + 0.04, cz)) * Mat4::from_scale(Vec3::new(sx + 0.06, 0.08, sz + 0.06));
                snapshot.draws.push(SceneDrawItem {
                    uniforms: DrawUniforms { model: rim.to_cols_array_2d(), base_color: [1.35, 0.78, 0.30, 1.0], metallic_roughness_mat_id: [0.05, 0.45, 0.0, 9.0] },
                });
            }
            if is_selected {
                let marker = base_tf * Mat4::from_translation(Vec3::new(cx, effective_max_y + 0.85, cz)) * diamond_rot * Mat4::from_scale(Vec3::splat(0.65));
                snapshot.draws.push(SceneDrawItem {
                    uniforms: DrawUniforms { model: marker.to_cols_array_2d(), base_color: [2.10, 1.65, 0.32, 1.0], metallic_roughness_mat_id: [0.15, 0.22, 0.0, 8.0] },
                });
            }
        }
        snapshot
    }
}
