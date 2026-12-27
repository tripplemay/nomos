//! Camera-relative PBR scene snapshot, deterministic projection, and PNG frame readback.

use std::fs::File;
use std::io::BufWriter;
use std::path::Path;
use std::sync::Arc;

use bytemuck::{Pod, Zeroable};
use glam::{Mat4, Vec3, Vec4};
use nomos_core::{math::DetMath, WorldPos, MICROMETERS_PER_METER};
use nomos_world_ir::{IrValue, ResolvedEntityRecord, ResolvedSceneLockfile};
use serde::{Deserialize, Serialize};

use crate::env_hdri::EnvHdriMap;
use crate::gltf_loader::{CasAssetRegistry, EmbeddedTextureRgba8, GltfAlphaMode, LoadedGltfSubmesh};
use crate::graph::{
    CompiledRenderGraph, RenderGraphBuilder, RenderPassDecl, ResourceAccess, ResourceKind,
};
use crate::material_bank::{PbrMaterialBank, SongMaterialId};
use crate::{RenderResourceState, RhiBackendTrack, RhiError};

/// Maximum number of active local dynamic point lights packed into [`FrameUniforms`].
pub const MAX_POINT_LIGHTS: usize = 16;

/// Shared twilight clear color across Metal and WebGPU tracks (`Rgba8Unorm`).
pub const CLEAR_COLOR_RGBA: [f64; 4] = [0.055, 0.075, 0.125, 1.0];

/// Number of vertices in the built-in unit cube stored at the front of [`SceneRenderSnapshot::vertices`].
pub const UNIT_CUBE_VERTEX_COUNT: u32 = 36;

/// Vertex-pulled geometry record matching `shaders/pbr_basic.slang` (`48` bytes).
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Pod, Zeroable)]
pub struct VertexData {
    pub pos_u: [f32; 4],
    pub norm_v: [f32; 4],
    /// Baked per-vertex weathering (`r = baked_ao`, `g = edge_wear`, `b = ground_moisture`, `a = mask/alpha`).
    pub color_ao: [f32; 4],
}

const _: () = assert!(core::mem::size_of::<VertexData>() == 48);

/// Volumetric additive lantern / brazier halo billboard record (`32` bytes).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Pod, Zeroable)]
pub struct HaloSpriteGpu {
    /// `xyz` = camera-relative world position (m), `w` = billboard radius (m).
    pub pos_radius: [f32; 4],
    /// `rgb` = linear RGB glow color, `w` = glow intensity multiplier.
    pub color_intensity: [f32; 4],
}

/// Instanced atmospheric particle record (`48` bytes: rain streaks, splashes, brazier embers).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Pod, Zeroable)]
pub struct ParticleGpu {
    /// `xyz` = camera-relative world pos (m), `w` = width/radius (m).
    pub pos_size: [f32; 4],
    /// `xyz` = world velocity / stretch direction, `w` = streak length multiplier.
    pub vel_stretch: [f32; 4],
    /// `rgb` = linear HDR tint, `w` = opacity `[0..1]`.
    pub color_alpha: [f32; 4],
}

/// Per-asset embedded PBR material binding (2K/4K textures + alpha cutout + double-sided).
#[derive(Clone, Debug)]
pub struct AssetMaterialOverride {
    pub albedo: Option<Arc<EmbeddedTextureRgba8>>,
    pub normal: Option<Arc<EmbeddedTextureRgba8>>,
    pub orm: Option<Arc<EmbeddedTextureRgba8>>,
    pub emissive: Option<Arc<EmbeddedTextureRgba8>>,
    pub alpha_cutoff: f32,
    pub double_sided: bool,
    pub normal_scale: f32,
}

impl AssetMaterialOverride {
    /// Constructs a per-asset PBR override from a glTF submesh when it carries embedded maps,
    /// alpha-cutout masking, or double-sided foliage flags.
    pub fn from_submesh(sm: &LoadedGltfSubmesh) -> Option<Self> {
        if !sm.has_embedded_material() {
            return None;
        }
        Some(Self {
            albedo: sm.albedo_tex.clone(),
            normal: sm.normal_tex.clone(),
            orm: sm.orm_tex.clone(),
            emissive: sm.emissive_tex.clone(),
            alpha_cutoff: match sm.alpha_mode {
                GltfAlphaMode::Mask { cutoff } => cutoff,
                _ => 0.0,
            },
            double_sided: sm.double_sided,
            normal_scale: sm.normal_scale,
        })
    }
}

/// Static GPU-resident & Metal 4 BLAS-cached draw item keyed deterministically by `mesh_key`.
#[derive(Clone, Debug)]
pub struct ResidentMeshDraw {
    pub mesh_key: [u8; 32],
    pub vertices: Arc<Vec<VertexData>>,
    pub uniforms: DrawUniforms,
    pub material: Option<AssetMaterialOverride>,
    pub cast_shadows: bool,
}

/// Camera-relative dynamic point light (`32` bytes, WGSL/MSL/SPIR-V 16-byte stride aligned).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Pod, Zeroable)]
pub struct PointLightGpu {
    /// `xyz` = camera-relative position in meters, `w` = attenuation radius in meters.
    pub pos_radius: [f32; 4],
    /// `rgb` = linear RGB color, `w` = radiant intensity.
    pub color_intensity: [f32; 4],
}

/// Per-frame constant buffer matching `g_frame` (`688` bytes, `std140` / `natural`).
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Pod, Zeroable)]
pub struct FrameUniforms {
    pub view_proj: [[f32; 4]; 4],
    pub sun_dir_intensity: [f32; 4],
    pub sun_color: [f32; 4],
    pub camera_pos_rel: [f32; 4],
    /// `rgb` = linear mist/fog color, `w` = fog density (`0.0` disables fog).
    pub fog_color_density: [f32; 4],
    /// `rgb` = sky zenith color, `w` = exposure multiplier (`1.0` default).
    pub sky_zenith_exposure: [f32; 4],
    /// `rgb` = sky horizon color, `w` = global surface wetness `[0..1]`.
    pub sky_horizon_wetness: [f32; 4],
    /// `x` = active point lights, `y` = material array layers, `z` = post flags, `w` = frame counter.
    pub light_counts_flags: [u32; 4],
    pub point_lights: [PointLightGpu; MAX_POINT_LIGHTS],
}

const _: () = assert!(core::mem::size_of::<FrameUniforms>() == 688);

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

/// Platform-agnostic frame submission consumed verbatim by Metal, Vulkan, and WebGPU backends.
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
    pub material_bank: Arc<PbrMaterialBank>,
    pub draws: Vec<SceneDrawItem>,
    pub custom_draws: Vec<CustomDrawItem>,
    /// Presentation-only alpha-blended tactical stealth decals (soft vision cones).
    pub decals: Vec<CustomDrawItem>,
    /// Presentation-only world-space weathering decals (moss rings, mud ruts, water stains, soot).
    pub weather_decals: Vec<CustomDrawItem>,
    /// Presentation-only additive volumetric lantern & brazier halo billboards.
    pub halos: Vec<HaloSpriteGpu>,
    /// Presentation-only atmospheric rain streaks, splashes, & rising embers.
    pub particles: Vec<ParticleGpu>,
    /// Static GPU-resident / BLAS-cached draws (supports per-asset 2K PBR textures & alpha-mask).
    pub resident_draws: Vec<ResidentMeshDraw>,
    /// Optional decoded equirectangular Radiance `.hdr` environment map with 6 prefiltered mips.
    pub env_hdri: Option<Arc<EnvHdriMap>>,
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
                color_ao: [1.0, 0.0, 0.0, 1.0],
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
            ([2.65, 1.48, 0.42, 1.0], [0.02, 0.28, 0.80, SongMaterialId::OiledLanternPaper as u32 as f32])
        } else {
            ([0.45, 0.40, 0.36, 1.0], [0.50, 0.55, 0.85, SongMaterialId::OiledLanternPaper as u32 as f32])
        }
    } else if uri.contains("granary_roof") || uri.contains("eaves") || uri.contains("tile_roof") {
        ([0.95, 0.97, 1.00, 1.0], [0.04, 0.52, -0.92, SongMaterialId::SongSlateRoofTile as u32 as f32])
    } else if uri.contains("granary") {
        ([0.98, 0.94, 0.88, 1.0], [0.0, 0.72, -0.90, SongMaterialId::AgedCamphorTimber as u32 as f32])
    } else if uri.contains("pillar") {
        ([0.96, 0.95, 0.92, 1.0], [0.0, 0.78, -0.88, SongMaterialId::CarvedLimestone as u32 as f32])
    } else if uri.contains("gatehouse") {
        ([0.96, 0.92, 0.86, 1.0], [0.0, 0.72, -0.90, SongMaterialId::AgedCamphorTimber as u32 as f32])
    } else if uri.contains("watchtower") {
        let warm = if is_lit { 0.98 } else { 0.84 };
        ([warm, warm * 0.95, warm * 0.88, 1.0], [0.04, 0.68, -0.90, SongMaterialId::AgedCamphorTimber as u32 as f32])
    } else if uri.contains("wall") {
        ([0.96, 0.94, 0.90, 1.0], [0.0, 0.86, -0.90, SongMaterialId::RammedEarthLime as u32 as f32])
    } else if uri.contains("supply_crate") {
        ([0.96, 0.92, 0.86, 1.0], [0.0, 0.74, 0.90, SongMaterialId::WovenCrateWood as u32 as f32])
    } else if uri.contains("jin_heavy_sentry") {
        ([0.92, 0.42, 0.36, 1.0], [0.78, 0.34, -0.85, SongMaterialId::JinIronLamellar as u32 as f32])
    } else if uri.contains("operative_scout") {
        ([0.42, 0.88, 0.86, 1.0], [0.10, 0.72, 0.45, SongMaterialId::SongNightCloak as u32 as f32])
    } else {
        ([0.90, 0.90, 0.90, 1.0], [0.05, 0.68, 0.75, SongMaterialId::CarvedLimestone as u32 as f32])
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

fn build_frame_uniforms(camera: SceneCameraView, width: u32, height: u32, material_layers: u32) -> (FrameUniforms, [[f32; 4]; 4], [[f32; 4]; 4]) {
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
        fog_color_density: [0.065, 0.085, 0.135, 0.0],
        sky_zenith_exposure: [0.24, 0.34, 0.54, 1.0],
        sky_horizon_wetness: [0.065, 0.085, 0.135, 0.0],
        light_counts_flags: [0, material_layers.max(1), 0, 0],
        point_lights: [PointLightGpu::default(); MAX_POINT_LIGHTS],
    };
    (uniforms, view.to_cols_array_2d(), proj.to_cols_array_2d())
}

impl SceneRenderSnapshot {
    /// Builds an empty camera-relative snapshot (unit cube + procedural albedo + 16-layer PBR bank)
    /// for custom cartridge scenes such as 10cm FPS inspection at 5,000km LWC coordinates.
    pub fn build_empty_with_camera(camera: SceneCameraView, width: u32, height: u32) -> Self {
        let (w, h, albedo_size) = (width.max(1), height.max(1), 64_u32);
        let material_bank = PbrMaterialBank::default_song_night_bank();
        let (frame_uniforms, view_matrix, proj_matrix) = build_frame_uniforms(camera, w, h, material_bank.layer_count);
        Self {
            width: w,
            height: h,
            frame_uniforms,
            view_matrix,
            proj_matrix,
            vertices: unit_cube_vertices(),
            albedo_rgba8: procedural_song_timber_albedo_64x64(),
            albedo_size,
            material_bank,
            draws: Vec::new(),
            custom_draws: Vec::new(),
            decals: Vec::new(),
            weather_decals: Vec::new(),
            halos: Vec::new(),
            particles: Vec::new(),
            resident_draws: Vec::new(),
            env_hdri: None,
            render_graph: build_forward_render_graph(w, h, albedo_size),
        }
    }

    /// Replaces the bound 16-layer OpenPBR texture bank and updates `light_counts_flags.y`.
    pub fn set_material_bank(&mut self, bank: Arc<PbrMaterialBank>) {
        self.frame_uniforms.light_counts_flags[1] = bank.layer_count.max(1);
        self.material_bank = bank;
    }

    /// Appends a camera-relative dynamic point light (clamped to [`MAX_POINT_LIGHTS`]).
    pub fn push_point_light(
        &mut self,
        world_pos: WorldPos,
        camera_origin: WorldPos,
        radius_m: f32,
        color_rgb: [f32; 3],
        intensity: f32,
    ) {
        let count = self.frame_uniforms.light_counts_flags[0] as usize;
        if count >= MAX_POINT_LIGHTS || radius_m <= 0.05 || intensity <= 0.0 {
            return;
        }
        let rel = world_pos.camera_relative_meters_f32(camera_origin);
        self.frame_uniforms.point_lights[count] = PointLightGpu {
            pos_radius: [rel.x, rel.y, rel.z, radius_m],
            color_intensity: [color_rgb[0], color_rgb[1], color_rgb[2], intensity],
        };
        self.frame_uniforms.light_counts_flags[0] = (count + 1) as u32;
    }

    /// Applies the Northern Song cold-night cinematic lighting, wet flagstone, & mist profile.
    pub fn apply_song_cold_night_atmosphere(&mut self, wetness: f32, fog_density: f32, frame_counter: u32) {
        let moon_dir = normalize_det(Vec3::new(-0.46, 0.56, 0.68));
        self.frame_uniforms.sun_dir_intensity = [moon_dir.x, moon_dir.y, moon_dir.z, 0.88];
        self.frame_uniforms.sun_color = [0.38, 0.56, 0.98, 0.24];
        self.frame_uniforms.fog_color_density = [0.008, 0.014, 0.028, fog_density.max(0.0)];
        self.frame_uniforms.sky_zenith_exposure = [0.004, 0.009, 0.024, 1.18];
        self.frame_uniforms.sky_horizon_wetness = [0.012, 0.020, 0.040, wetness.clamp(0.0, 1.0)];
        self.frame_uniforms.light_counts_flags[2] = 0b111;
        self.frame_uniforms.light_counts_flags[3] = frame_counter;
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

    /// Appends alpha-blended presentation-only decal triangles (soft translucent vision cones).
    pub fn append_decal_mesh(&mut self, vertices: &[VertexData], uniforms: DrawUniforms) {
        if vertices.is_empty() {
            return;
        }
        let vertex_start = self.vertices.len() as u32;
        self.vertices.extend_from_slice(vertices);
        self.decals.push(CustomDrawItem { uniforms, vertex_start, vertex_count: vertices.len() as u32 });
    }

    /// Appends alpha-blended weathering decal triangles (moss, mud, water stains, soot).
    pub fn append_weather_decal_mesh(&mut self, vertices: &[VertexData], uniforms: DrawUniforms) {
        if vertices.is_empty() {
            return;
        }
        let vertex_start = self.vertices.len() as u32;
        self.vertices.extend_from_slice(vertices);
        self.weather_decals.push(CustomDrawItem { uniforms, vertex_start, vertex_count: vertices.len() as u32 });
    }

    /// Appends a camera-relative volumetric additive lantern/brazier halo sprite.
    pub fn push_halo_sprite(
        &mut self,
        world_pos: WorldPos,
        camera_origin: WorldPos,
        radius_m: f32,
        color_rgb: [f32; 3],
        intensity: f32,
    ) {
        if radius_m <= 0.05 || intensity <= 0.0 {
            return;
        }
        let rel = world_pos.camera_relative_meters_f32(camera_origin);
        self.halos.push(HaloSpriteGpu {
            pos_radius: [rel.x, rel.y, rel.z, radius_m],
            color_intensity: [color_rgb[0], color_rgb[1], color_rgb[2], intensity],
        });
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
        Self::from_resolved_scene_with_assets(
            lockfile,
            camera,
            width,
            height,
            roof_cutaway_active,
            selected_entity_id,
            None,
            None,
        )
    }

    /// Builds a camera-relative multi-material PBR snapshot binding optional [`CasAssetRegistry`]
    /// `.glb` meshes and an optional [`PbrMaterialBank`] 16-layer OpenPBR texture bank.
    #[allow(clippy::too_many_arguments)]
    pub fn from_resolved_scene_with_assets(
        lockfile: &ResolvedSceneLockfile,
        camera: SceneCameraView,
        width: u32,
        height: u32,
        roof_cutaway_active: bool,
        selected_entity_id: Option<&str>,
        assets: Option<&CasAssetRegistry>,
        material_bank: Option<Arc<PbrMaterialBank>>,
    ) -> Self {
        let mut snapshot = Self::build_empty_with_camera(camera, width, height);
        if let Some(bank) = material_bank {
            snapshot.set_material_bank(bank);
        }
        snapshot.draws.reserve(lockfile.entities.len() + 4);
        snapshot.append_world_box(
            camera.origin,
            WorldPos::from_micrometers(0, -100_000, -10 * MICROMETERS_PER_METER),
            0,
            Vec3::new(42.0, 0.2, 42.0),
            Vec3::ZERO,
            [0.92, 0.95, 1.00, 1.0],
            [0.02, 0.42, -0.92, SongMaterialId::WetBlueFlagstone as u32 as f32],
        );
        let diamond_rot = WorldPos::ZERO.camera_relative_transform_f32(WorldPos::ZERO, 785_398, 615_480);
        // Deduplicate shared .glb submesh vertex slices so BLAS builds & GPU buffers cache cleanly.
        let mut glb_ranges: std::collections::BTreeMap<(String, usize), (u32, u32)> =
            std::collections::BTreeMap::new();
        let mut glb_arcs: std::collections::BTreeMap<(String, usize), Arc<Vec<VertexData>>> =
            std::collections::BTreeMap::new();

        for rec in &lockfile.entities {
            let glb_asset = assets.and_then(|reg| reg.get(&rec.prefab.0));
            let has_glb = glb_asset.is_some();
            let is_cutaway_entity = matches!(rec.merged_fields.get("cutaway_layer"), Some(IrValue::Int(l)) if *l > 0)
                || rec.id.to_ascii_lowercase().contains("roof");
            let glb_has_lower_and_roof = glb_asset.is_some_and(|a| {
                a.submeshes.iter().any(|s| !s.cutaway_roof)
                    && a.submeshes.iter().any(|s| s.cutaway_roof)
            });
            let is_elevated_upper_actor = rec.world_pos.0.y >= 2_700_000;
            if roof_cutaway_active
                && ((is_cutaway_entity && !glb_has_lower_and_roof) || is_elevated_upper_actor)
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

            let uri = rec.prefab.0.as_str();
            let is_downed_sentry = uri.contains("sentry") && rec.bounds_um.max_um[1] <= 500_000;
            let is_crouched_scout = uri.contains("scout") && rec.bounds_um.max_um[1] < 1_500_000;
            let base_tf = if has_glb && is_downed_sentry {
                rec.world_pos.camera_relative_transform_f32(camera.origin, rec.yaw_micro_rad, 1_570_796)
                    * Mat4::from_translation(Vec3::new(0.0, 0.22, 0.0))
            } else if has_glb && is_crouched_scout {
                rec.world_pos.camera_relative_transform_f32(camera.origin, rec.yaw_micro_rad, 0)
                    * Mat4::from_scale(Vec3::new(1.02, 0.68, 1.02))
            } else if has_glb && uri == "cas://qinghe_1122/song_relay_gatehouse_v1" && sx < 9.5 {
                rec.world_pos.camera_relative_transform_f32(camera.origin, rec.yaw_micro_rad, 0)
                    * Mat4::from_scale(Vec3::new((sx / 10.0).clamp(0.75, 1.0), (sy / 6.0).clamp(0.85, 1.0), 1.0))
            } else {
                rec.world_pos.camera_relative_transform_f32(camera.origin, rec.yaw_micro_rad, 0)
            };
            let is_selected = selected_entity_id == Some(rec.id.as_str());

            if let Some(asset) = glb_asset {
                for (sm_idx, sm) in asset.submeshes.iter().enumerate() {
                    if roof_cutaway_active && sm.cutaway_roof {
                        continue;
                    }
                    if sm.vertices.is_empty() {
                        continue;
                    }
                    let (base_color, mr_mat) = if is_selected {
                        ([1.65, 1.30, 0.28, 1.0], [0.25, 0.28, 0.0, SongMaterialId::TacticalOverlayClean as u32 as f32])
                    } else if is_downed_sentry {
                        (
                            [sm.base_color[0].min(0.45), sm.base_color[1].min(0.45), sm.base_color[2].min(0.45), sm.base_color[3]],
                            [sm.metallic, sm.roughness, sm.tex_weight, sm.material_id as f32],
                        )
                    } else {
                        (sm.base_color, [sm.metallic, sm.roughness, sm.tex_weight, sm.material_id as f32])
                    };
                    if sm.skin_weights.is_empty() {
                        let verts_arc = glb_arcs
                            .entry((rec.prefab.0.clone(), sm_idx))
                            .or_insert_with(|| Arc::new(sm.vertices.clone()));
                        snapshot.resident_draws.push(ResidentMeshDraw {
                            mesh_key: sm.mesh_blake3,
                            vertices: Arc::clone(verts_arc),
                            uniforms: DrawUniforms {
                                model: base_tf.to_cols_array_2d(),
                                base_color,
                                metallic_roughness_mat_id: mr_mat,
                            },
                            material: if is_selected { None } else { AssetMaterialOverride::from_submesh(sm) },
                            cast_shadows: sm.material_id != SongMaterialId::OiledLanternPaper as u32
                                && sm.material_id != SongMaterialId::TacticalOverlayClean as u32,
                        });
                    } else {
                        let (vstart, vcount) = *glb_ranges
                            .entry((rec.prefab.0.clone(), sm_idx))
                            .or_insert_with(|| {
                                let start = snapshot.vertices.len() as u32;
                                snapshot.vertices.extend_from_slice(&sm.vertices);
                                (start, sm.vertices.len() as u32)
                            });
                        snapshot.custom_draws.push(CustomDrawItem {
                            uniforms: DrawUniforms {
                                model: base_tf.to_cols_array_2d(),
                                base_color,
                                metallic_roughness_mat_id: mr_mat,
                            },
                            vertex_start: vstart,
                            vertex_count: vcount,
                        });
                    }
                }
            } else {
                let model = base_tf * Mat4::from_translation(Vec3::new(cx, cy, cz)) * Mat4::from_scale(Vec3::new(sx, sy, sz));
                let (mut base_color, mut mr_mat) = classify_entity_material(rec);
                if is_selected {
                    base_color = [1.65, 1.30, 0.28, 1.0];
                    mr_mat = [0.25, 0.28, 0.0, SongMaterialId::TacticalOverlayClean as u32 as f32];
                }
                snapshot.draws.push(SceneDrawItem {
                    uniforms: DrawUniforms { model: model.to_cols_array_2d(), base_color, metallic_roughness_mat_id: mr_mat },
                });
            }

            if sliced && !has_glb {
                let rim = base_tf * Mat4::from_translation(Vec3::new(cx, effective_max_y + 0.04, cz)) * Mat4::from_scale(Vec3::new(sx + 0.06, 0.08, sz + 0.06));
                snapshot.draws.push(SceneDrawItem {
                    uniforms: DrawUniforms {
                        model: rim.to_cols_array_2d(),
                        base_color: [0.96, 0.62, 0.24, 1.0],
                        metallic_roughness_mat_id: [0.05, 0.45, 0.0, SongMaterialId::TacticalOverlayClean as u32 as f32],
                    },
                });
            }
            if is_selected {
                let marker = base_tf * Mat4::from_translation(Vec3::new(cx, effective_max_y + 0.85, cz)) * diamond_rot * Mat4::from_scale(Vec3::splat(0.65));
                snapshot.draws.push(SceneDrawItem {
                    uniforms: DrawUniforms {
                        model: marker.to_cols_array_2d(),
                        base_color: [2.10, 1.65, 0.32, 1.0],
                        metallic_roughness_mat_id: [0.15, 0.22, 0.0, SongMaterialId::TacticalOverlayClean as u32 as f32],
                    },
                });
            }
        }
        snapshot
    }
}
