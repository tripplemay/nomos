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

/// Single rendered draw command in camera-relative meters.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SceneDrawItem {
    pub uniforms: DrawUniforms,
}

/// Platform-agnostic frame submission consumed verbatim by Metal and WebGPU backends.
#[derive(Clone, Debug)]
pub struct SceneRenderSnapshot {
    pub width: u32,
    pub height: u32,
    pub frame_uniforms: FrameUniforms,
    pub vertices: Vec<VertexData>,
    pub albedo_rgba8: Vec<u8>,
    pub albedo_size: u32,
    pub draws: Vec<SceneDrawItem>,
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

impl SceneRenderSnapshot {
    /// Builds a camera-relative PBR snapshot strictly using `WorldPos::camera_relative_transform_f32`.
    pub fn from_resolved_scene(lockfile: &ResolvedSceneLockfile, width: u32, height: u32) -> Self {
        let camera_origin = WorldPos::from_meters_i64(18, 14, 14).expect("camera origin");
        let target_world = WorldPos::from_meters_i64(0, 2, -12).expect("camera target");
        let target_rel = target_world.camera_relative_meters_f32(camera_origin);

        let view = look_at_rh_deterministic(Vec3::ZERO, target_rel, Vec3::Y);
        let aspect = (width as f32) / (height.max(1) as f32);
        let proj = perspective_rh_zero_to_one(0.85, aspect, 0.2, 200.0);
        let view_proj = proj * view;

        let sun_dir = normalize_det(Vec3::new(0.55, 0.72, 0.42));
        let frame_uniforms = FrameUniforms {
            view_proj: view_proj.to_cols_array_2d(),
            sun_dir_intensity: [sun_dir.x, sun_dir.y, sun_dir.z, 3.2],
            sun_color: [1.0, 0.89, 0.74, 0.95],
            camera_pos_rel: [0.0, 0.0, 0.0, 1.0],
        };

        let mut draws = Vec::with_capacity(lockfile.entities.len() + 1);

        // Courtyard ground plane anchored via WorldPos::camera_relative_transform_f32.
        let ground_world = WorldPos::from_micrometers(0, -100_000, -10 * MICROMETERS_PER_METER);
        let ground_tf = ground_world.camera_relative_transform_f32(camera_origin, 0, 0);
        let ground_model = ground_tf * Mat4::from_scale(Vec3::new(42.0, 0.2, 42.0));
        draws.push(SceneDrawItem {
            uniforms: DrawUniforms {
                model: ground_model.to_cols_array_2d(),
                base_color: [0.24, 0.25, 0.23, 1.0],
                metallic_roughness_mat_id: [0.0, 0.95, 0.55, 0.0],
            },
        });

        for rec in &lockfile.entities {
            let size = rec.bounds_um.size_um();
            let sx = (size[0].max(100_000) as f64 / 1_000_000.0) as f32;
            let sy = (size[1].max(100_000) as f64 / 1_000_000.0) as f32;
            let sz = (size[2].max(100_000) as f64 / 1_000_000.0) as f32;

            let cx = ((rec.bounds_um.min_um[0] + rec.bounds_um.max_um[0]) as f64 / 2_000_000.0) as f32;
            let cy = ((rec.bounds_um.min_um[1] + rec.bounds_um.max_um[1]) as f64 / 2_000_000.0) as f32;
            let cz = ((rec.bounds_um.min_um[2] + rec.bounds_um.max_um[2]) as f64 / 2_000_000.0) as f32;

            let base_tf = rec
                .world_pos
                .camera_relative_transform_f32(camera_origin, rec.yaw_micro_rad, 0);
            let local_box = Mat4::from_translation(Vec3::new(cx, cy, cz))
                * Mat4::from_scale(Vec3::new(sx, sy, sz));
            let model = base_tf * local_box;
            let (base_color, mr_mat) = classify_entity_material(rec);

            draws.push(SceneDrawItem {
                uniforms: DrawUniforms {
                    model: model.to_cols_array_2d(),
                    base_color,
                    metallic_roughness_mat_id: mr_mat,
                },
            });
        }

        let albedo_size = 64_u32;
        let render_graph = build_forward_render_graph(width, height, albedo_size);

        Self {
            width,
            height,
            frame_uniforms,
            vertices: unit_cube_vertices(),
            albedo_rgba8: procedural_song_timber_albedo_64x64(),
            albedo_size,
            draws,
            render_graph,
        }
    }
}
