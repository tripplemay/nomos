//! Safe Metal-backed `wgpu` window surface presenter with commercial HDR rendering:
//! - Pass 0A: `2048x2048` Texel-Snapped Directional Moonlight Shadow Map (`Depth32Float`, alpha-mask aware)
//! - Pass 0B: `512x512x4` Dynamic Local Lantern Shadow Map Array (`Depth32Float`, 4-tap PCF)
//! - Pass 1:  Depth Pre-Pass (`Depth32Float`, opaque + alpha-mask discard)
//! - Pass 2:  Half-Res Screen-Space GTAO + Bilateral Depth-Aware Blur
//! - Pass 3:  Equirectangular Radiance `.hdr` Sky Dome + Cloud Wisps + Mountain Silhouettes (`Rgba16Float`)
//! - Pass 4: Main HDR OpenPBR Forward Pass (bank materials + 3-layer Height-Lerp ground blending
//!   + per-asset 2K/4K glTF PBR textures, `ALPHA_MASK`, `double_sided` foliage SSS,
//!     6-mip prefiltered HDRI IBL, GTAO contact occlusion, 9-tap moon PCF + 4 lantern PCF)
//! - Pass 5:  Weathering Decals + Tactical Vision Cone Decals + Additive Lantern Halos + GPU Particles
//! - Pass 6:  4-Level Dual-Kawase HDR Bloom + Split-Toning + ACES + Vignette + Dither
//! - Pass 7:  Crisp 2D RGBA8 HUD Alpha-Composite (zero bloom bleed on typography)
//!
//! Zero `unsafe` code: accepts any [`wgpu::SurfaceTarget<'static>`] without adding windowing deps.

use std::collections::BTreeMap;
use std::sync::Arc;

use bytemuck::{Pod, Zeroable};
use glam::{Mat4, Vec3};
use wgpu::util::{BufferInitDescriptor, DeviceExt};
use wgpu::*;

use crate::env_hdri::{EnvHdriMap, ENV_HDRI_MIP_COUNT};
use crate::gltf_loader::EmbeddedTextureRgba8;
use crate::material_bank::{PbrMaterialBank, PbrMaterialBankMipLevel};
use crate::scene_renderer::{
    DrawUniforms, RenderedFrame, SceneRenderSnapshot, VertexData, CLEAR_COLOR_RGBA,
    UNIT_CUBE_VERTEX_COUNT,
};
use crate::shader::CompiledShaderPair;
use crate::{RhiBackendTrack, RhiError};

const MOON_CASCADE_COUNT: usize = 2;
const SHADOW_MAP_SIZE: u32 = 2048;
const LOCAL_SHADOW_SIZE: u32 = 512;
const LOCAL_SHADOW_COUNT: usize = 4;
const BLOOM_LEVELS: usize = 4;

#[repr(C)]
#[derive(Clone, Copy, Debug, Default, Pod, Zeroable)]
struct ShadowUniforms {
    moon_vp: [[[f32; 4]; 4]; MOON_CASCADE_COUNT],
    shadow_params: [f32; 4], // x = inv_moon_sz, y = near_depth_bias, z = far_depth_bias, w = enabled
    local_view_proj: [[[f32; 4]; 4]; LOCAL_SHADOW_COUNT],
    local_light_indices: [u32; 4], // index into frame.point_lights or 0xFFFFFFFF if unused
    local_light_params: [f32; 4],  // x = active_count as f32, y = local_bias, z = inv_local_size, w = pad
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default, Pod, Zeroable)]
struct AssetMatUniforms {
    params: [f32; 4], // x = alpha_cutoff, y = normal_scale, z = double_sided, w = has_emissive
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default, Pod, Zeroable)]
struct SkyUniforms {
    inv_view_proj: [[f32; 4]; 4],
    sun_dir_intensity: [f32; 4],
    sky_zenith_exposure: [f32; 4],
    sky_horizon_time: [f32; 4], // w = animation time
    fog_color_density: [f32; 4],
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default, Pod, Zeroable)]
struct GtaoUniforms {
    proj: [[f32; 4]; 4],
    inv_proj: [[f32; 4]; 4],
    params: [f32; 4], // x = full_w, y = full_h, z = radius_m, w = strength
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default, Pod, Zeroable)]
struct HaloFrameUniforms {
    view_proj: [[f32; 4]; 4],
    cam_right_pad: [f32; 4],
    cam_up_pad: [f32; 4],
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default, Pod, Zeroable)]
struct PostUniforms {
    texel_size: [f32; 4], // xy = 1 / src_size, z = param (threshold or bloom_intensity), w = mode
}

const HUD_COMPOSITE_WGSL: &str = r#"
@group(0) @binding(0) var hud_tex: texture_2d<f32>;
@group(0) @binding(1) var hud_sampler: sampler;
struct HudVsOut { @builtin(position) clip_pos: vec4<f32>, @location(0) uv: vec2<f32> };
@vertex
fn vs_hud(@builtin(vertex_index) vid: u32) -> HudVsOut {
    var pos = vec2<f32>(-1.0, 1.0);
    if (vid == 0u) { pos = vec2<f32>(-1.0, -3.0); } else if (vid == 1u) { pos = vec2<f32>(3.0, 1.0); }
    return HudVsOut(vec4<f32>(pos, 0.0, 1.0), vec2<f32>((pos.x + 1.0) * 0.5, (1.0 - pos.y) * 0.5));
}
@fragment
fn fs_hud(in: HudVsOut) -> @location(0) vec4<f32> { return textureSample(hud_tex, hud_sampler, in.uv); }
"#;

const SHADOW_WGSL: &str = r#"
struct VertexData { pos_u: vec4<f32>, norm_v: vec4<f32>, color_ao: vec4<f32> };
struct ShadowMatU { light_vp: mat4x4<f32> };
struct DrawU { model: mat4x4<f32>, base_color: vec4<f32>, mr_mat: vec4<f32> };
@group(0) @binding(0) var<uniform> g_light: ShadowMatU;
@group(0) @binding(1) var<uniform> g_draw: DrawU;
@group(0) @binding(2) var<storage, read> g_verts: array<VertexData>;
@vertex
fn vs_shadow(@builtin(vertex_index) vid: u32) -> @builtin(position) vec4<f32> {
    let p = g_verts[vid].pos_u.xyz;
    return g_light.light_vp * (g_draw.model * vec4<f32>(p, 1.0));
}
"#;

const SHADOW_ALPHA_WGSL: &str = r#"
struct VertexData { pos_u: vec4<f32>, norm_v: vec4<f32>, color_ao: vec4<f32> };
struct ShadowMatU { light_vp: mat4x4<f32> };
struct DrawU { model: mat4x4<f32>, base_color: vec4<f32>, mr_mat: vec4<f32> };
struct AssetMatU { params: vec4<f32> };
@group(0) @binding(0) var<uniform> g_light: ShadowMatU;
@group(0) @binding(1) var<uniform> g_draw: DrawU;
@group(0) @binding(2) var<storage, read> g_verts: array<VertexData>;
@group(0) @binding(3) var<uniform> g_mat: AssetMatU;
@group(0) @binding(4) var g_albedo: texture_2d<f32>;
@group(0) @binding(5) var g_smp: sampler;
struct SOut { @builtin(position) clip_pos: vec4<f32>, @location(0) uv: vec2<f32> };
@vertex
fn vs_shadow_a(@builtin(vertex_index) vid: u32) -> SOut {
    let v = g_verts[vid];
    return SOut(g_light.light_vp * (g_draw.model * vec4<f32>(v.pos_u.xyz, 1.0)), vec2<f32>(v.pos_u.w, v.norm_v.w));
}
@fragment
fn fs_shadow_a(in: SOut) {
    let a = textureSample(g_albedo, g_smp, in.uv).a * g_draw.base_color.a;
    if (g_mat.params.x > 0.001 && a < g_mat.params.x) {
        discard;
    }
}
"#;

const GTAO_WGSL: &str = r#"
struct GtaoU {
    proj: mat4x4<f32>,
    inv_proj: mat4x4<f32>,
    params: vec4<f32>, // x = full_w, y = full_h, z = radius_m, w = strength
};
@group(0) @binding(0) var<uniform> g_ao: GtaoU;
@group(0) @binding(1) var g_depth: texture_depth_2d;
struct AoOut { @builtin(position) clip_pos: vec4<f32>, @location(0) uv: vec2<f32> };
@vertex
fn vs_ao(@builtin(vertex_index) vid: u32) -> AoOut {
    var pos = vec2<f32>(-1.0, 1.0);
    if (vid == 0u) { pos = vec2<f32>(-1.0, -3.0); } else if (vid == 1u) { pos = vec2<f32>(3.0, 1.0); }
    return AoOut(vec4<f32>(pos, 0.0, 1.0), vec2<f32>((pos.x + 1.0) * 0.5, (1.0 - pos.y) * 0.5));
}
fn load_depth(px: vec2<i32>, dims: vec2<i32>) -> f32 {
    let c = clamp(px, vec2<i32>(0), dims - vec2<i32>(1));
    return textureLoad(g_depth, c, 0);
}
fn view_pos_at(px: vec2<i32>, dims: vec2<i32>) -> vec3<f32> {
    let d = load_depth(px, dims);
    let uv = (vec2<f32>(px) + 0.5) / vec2<f32>(dims);
    let ndc = vec2<f32>(uv.x * 2.0 - 1.0, 1.0 - uv.y * 2.0);
    let h = g_ao.inv_proj * vec4<f32>(ndc, d, 1.0);
    return h.xyz / max(abs(h.w), 1e-6);
}
@fragment
fn fs_gtao(in: AoOut) -> @location(0) vec4<f32> {
    let dims = vec2<i32>(i32(g_ao.params.x), i32(g_ao.params.y));
    let px = clamp(vec2<i32>(in.uv * vec2<f32>(dims)), vec2<i32>(0), dims - vec2<i32>(1));
    let d0 = load_depth(px, dims);
    if (d0 >= 0.9999) {
        return vec4<f32>(1.0, 1.0, 1.0, 1.0);
    }
    let p0 = view_pos_at(px, dims);
    let pr = view_pos_at(px + vec2<i32>(1, 0), dims);
    let pl = view_pos_at(px + vec2<i32>(-1, 0), dims);
    let pu = view_pos_at(px + vec2<i32>(0, -1), dims);
    let pd = view_pos_at(px + vec2<i32>(0, 1), dims);
    let dx = select(p0 - pl, pr - p0, abs(pr.z - p0.z) < abs(p0.z - pl.z));
    let dy = select(p0 - pu, pd - p0, abs(pd.z - p0.z) < abs(p0.z - pu.z));
    var n = normalize(cross(dy, dx));
    let v = normalize(-p0);
    if (dot(n, v) < 0.0) { n = -n; }

    let dist = max(-p0.z, 0.35);
    let near_r = 0.28;
    let far_r = g_ao.params.z;
    let proj_scale = g_ao.proj[1].y * 0.5 * f32(dims.y) / dist;
    let sr_near = clamp(near_r * proj_scale, 2.0, 18.0);
    let sr_far = clamp(far_r * proj_scale, 4.0, 38.0);
    let hash = fract(sin(dot(in.clip_pos.xy, vec2<f32>(12.9898, 78.233))) * 43758.5453);
    let rot = hash * 6.2831853;

    var occ_near = 0.0;
    var occ_far = 0.0;
    let n_dirs = 4;
    for (var i = 0; i < n_dirs; i++) {
        let ang = rot + f32(i) * 1.5707963;
        let dir2 = vec2<f32>(cos(ang), sin(ang));
        var mh_n = 0.0;
        for (var s = 1; s <= 2; s++) {
            let f = f32(s) * 0.5;
            let sp = px + vec2<i32>(dir2 * (sr_near * f + 1.0));
            let sd = load_depth(sp, dims);
            if (sd >= 0.9999) { continue; }
            let delta = view_pos_at(sp, dims) - p0;
            let dl = length(delta);
            if (dl > 0.015 && dl < near_r * 1.9) {
                let fall = 1.0 - saturate(dl / (near_r * 1.9));
                mh_n = max(mh_n, max(dot(n, delta / dl) - 0.12, 0.0) * fall);
            }
        }
        var mh_f = 0.0;
        for (var s = 1; s <= 2; s++) {
            let f = f32(s) * 0.5;
            let sp = px + vec2<i32>(dir2 * (sr_far * f * f + 2.0));
            let sd = load_depth(sp, dims);
            if (sd >= 0.9999) { continue; }
            let delta = view_pos_at(sp, dims) - p0;
            let dl = length(delta);
            if (dl > 0.04 && dl < far_r * 1.85) {
                let fall = 1.0 - saturate(dl / (far_r * 1.85));
                mh_f = max(mh_f, max(dot(n, delta / dl) - 0.14, 0.0) * fall);
            }
        }
        occ_near += mh_n;
        occ_far += mh_f;
    }
    let occ = (occ_near * 0.58 + occ_far * 0.42) / f32(n_dirs);
    let ao = clamp(1.0 - occ * g_ao.params.w, 0.22, 1.0);
    return vec4<f32>(ao, ao, ao, 1.0);
}
"#;

const GTAO_BLUR_WGSL: &str = r#"
struct BlurU { texel_size: vec4<f32> }; // xy = 1/half_res, z = full_w, w = full_h
@group(0) @binding(0) var g_ao_in: texture_2d<f32>;
@group(0) @binding(1) var g_depth: texture_depth_2d;
@group(0) @binding(2) var g_smp: sampler;
@group(0) @binding(3) var<uniform> g_u: BlurU;
struct BOut { @builtin(position) clip_pos: vec4<f32>, @location(0) uv: vec2<f32> };
@vertex
fn vs_blur(@builtin(vertex_index) vid: u32) -> BOut {
    var pos = vec2<f32>(-1.0, 1.0);
    if (vid == 0u) { pos = vec2<f32>(-1.0, -3.0); } else if (vid == 1u) { pos = vec2<f32>(3.0, 1.0); }
    return BOut(vec4<f32>(pos, 0.0, 1.0), vec2<f32>((pos.x + 1.0) * 0.5, (1.0 - pos.y) * 0.5));
}
@fragment
fn fs_blur(in: BOut) -> @location(0) vec4<f32> {
    let dims = vec2<i32>(i32(g_u.texel_size.z), i32(g_u.texel_size.w));
    let cpx = clamp(vec2<i32>(in.uv * vec2<f32>(dims)), vec2<i32>(0), dims - vec2<i32>(1));
    let d0 = textureLoad(g_depth, cpx, 0);
    var sum = 0.0;
    var wsum = 0.0;
    for (var y = -2; y <= 2; y++) {
        for (var x = -2; x <= 2; x++) {
            let suv = in.uv + vec2<f32>(f32(x), f32(y)) * g_u.texel_size.xy;
            let spx = clamp(vec2<i32>(suv * vec2<f32>(dims)), vec2<i32>(0), dims - vec2<i32>(1));
            let ds = textureLoad(g_depth, spx, 0);
            let w_d = exp(-abs(ds - d0) * 260.0);
            let w_s = exp(-f32(x * x + y * y) * 0.25);
            let w = w_d * w_s;
            sum += textureSampleLevel(g_ao_in, g_smp, suv, 0.0).r * w;
            wsum += w;
        }
    }
    let ao = select(1.0, sum / wsum, wsum > 1e-4);
    return vec4<f32>(ao, ao, ao, 1.0);
}
"#;

const SKY_DOME_WGSL: &str = r#"
const PI: f32 = 3.14159265359;
struct SkyU {
    inv_vp: mat4x4<f32>,
    sun_dir_int: vec4<f32>,
    sky_zenith_exp: vec4<f32>,
    sky_horizon_time: vec4<f32>,
    fog_color_dens: vec4<f32>,
};
@group(0) @binding(0) var<uniform> g_sky: SkyU;
@group(0) @binding(1) var g_env_hdri: texture_2d<f32>;
@group(0) @binding(2) var g_clamp_smp: sampler;
struct SkyOut { @builtin(position) clip_pos: vec4<f32>, @location(0) ndc: vec2<f32> };
@vertex
fn vs_sky(@builtin(vertex_index) vid: u32) -> SkyOut {
    var pos = vec2<f32>(-1.0, 1.0);
    if (vid == 0u) { pos = vec2<f32>(-1.0, -3.0); } else if (vid == 1u) { pos = vec2<f32>(3.0, 1.0); }
    return SkyOut(vec4<f32>(pos, 0.9999, 1.0), pos);
}
fn dir_to_equirect(dir: vec3<f32>) -> vec2<f32> {
    let d = normalize(dir);
    let u = fract(atan2(d.x, -d.z) / (2.0 * PI) + 0.5);
    let v = acos(clamp(d.y, -1.0, 1.0)) / PI;
    return vec2<f32>(u, v);
}
fn hash21(p: vec2<f32>) -> f32 {
    return fract(sin(dot(p, vec2<f32>(127.1, 311.7))) * 43758.5453);
}
fn noise2(p: vec2<f32>) -> f32 {
    let i = floor(p);
    let f = fract(p);
    let u = f * f * (3.0 - 2.0 * f);
    return mix(
        mix(hash21(i), hash21(i + vec2<f32>(1.0, 0.0)), u.x),
        mix(hash21(i + vec2<f32>(0.0, 1.0)), hash21(i + vec2<f32>(1.0, 1.0)), u.x),
        u.y
    );
}
fn fbm(p: vec2<f32>) -> f32 {
    var s = 0.0;
    var a = 0.5;
    var q = p;
    for (var i = 0; i < 4; i++) {
        s += a * noise2(q);
        q = q * 2.03 + vec2<f32>(17.1, 9.7);
        a *= 0.5;
    }
    return s;
}
@fragment
fn fs_sky(in: SkyOut) -> @location(0) vec4<f32> {
    let np = g_sky.inv_vp * vec4<f32>(in.ndc, 0.0, 1.0);
    let fp = g_sky.inv_vp * vec4<f32>(in.ndc, 1.0, 1.0);
    let dir = normalize(fp.xyz / max(abs(fp.w), 1e-6) - np.xyz / max(abs(np.w), 1e-6));

    // Real equirectangular moonlit Radiance HDRI sky dome (tuned for moody Northern Song rain-night).
    let euv = dir_to_equirect(dir);
    let hdri = min(textureSampleLevel(g_env_hdri, g_clamp_smp, euv, 0.0).rgb, vec3<f32>(3.0));
    var col = hdri * 0.42 + vec3<f32>(0.006, 0.013, 0.028) * smoothstep(-0.1, 0.65, dir.y);

    // Subtle drifting nocturnal cloud wisps layered over HDRI stars/sky.
    if (dir.y > -0.02) {
        let t = g_sky.sky_horizon_time.w * 0.012;
        let cuv = (dir.xz / max(dir.y + 0.16, 0.12)) * 1.15 + vec2<f32>(t, t * 0.35);
        let c = fbm(cuv);
        let cloud_mask = smoothstep(0.48, 0.84, c) * smoothstep(0.0, 0.28, dir.y);
        col += vec3<f32>(0.016, 0.030, 0.056) * cloud_mask;
    }

    // Pale silver-blue moon disc & atmospheric scattering halo.
    let mdir = normalize(g_sky.sun_dir_int.xyz);
    let mdot = max(dot(dir, mdir), 0.0);
    col += vec3<f32>(0.06, 0.12, 0.24) * pow(mdot, 12.0) * smoothstep(-0.05, 0.15, dir.y);
    col += vec3<f32>(0.24, 0.38, 0.64) * pow(mdot, 160.0) * 0.55;
    let moon_disc = smoothstep(0.9986, 0.9993, mdot);
    col += vec3<f32>(1.25, 1.45, 1.85) * moon_disc * smoothstep(0.0, 0.08, dir.y);

    // Layered misty Northern Song mountain silhouettes blending into horizon mist.
    let az = atan2(dir.x, dir.z);
    let m_far = 0.072 + 0.048 * sin(az * 3.1 + 0.5) + 0.030 * cos(az * 7.4 - 1.1) + 0.014 * sin(az * 13.7);
    let m_near = 0.025 + 0.028 * cos(az * 5.2 + 1.8) + 0.018 * sin(az * 11.3 + 0.4);
    if (dir.y < m_far) {
        let haze = smoothstep(m_far, m_far - 0.028, dir.y);
        col = mix(col, g_sky.fog_color_dens.rgb * 1.18 + vec3<f32>(0.008, 0.015, 0.028), haze * 0.88);
    }
    if (dir.y < m_near) {
        let near_m = smoothstep(m_near, m_near - 0.018, dir.y);
        col = mix(col, g_sky.fog_color_dens.rgb * 0.52 + vec3<f32>(0.004, 0.008, 0.016), near_m * 0.94);
    }
    return vec4<f32>(max(col, vec3<f32>(0.0)), 1.0);
}
"#;

const SHARED_PBR_HEADER_WGSL: &str = r#"
const PI: f32 = 3.14159265359;
const INV_PI: f32 = 0.31830988618;
struct VertexData { pos_u: vec4<f32>, norm_v: vec4<f32>, color_ao: vec4<f32> };
struct PointLightGpu { pos_radius: vec4<f32>, color_intensity: vec4<f32> };
struct FrameU {
    view_proj: mat4x4<f32>,
    sun_dir_intensity: vec4<f32>,
    sun_color: vec4<f32>,
    camera_pos_rel: vec4<f32>,
    fog_color_density: vec4<f32>,
    sky_zenith_exposure: vec4<f32>,
    sky_horizon_wetness: vec4<f32>,
    light_counts_flags: vec4<u32>,
    point_lights: array<PointLightGpu, 16>,
};
struct ShadowU {
    moon_vp: array<mat4x4<f32>, 2>,
    shadow_params: vec4<f32>, // x = inv_moon_sz, y = near_depth_bias, z = far_depth_bias, w = enabled
    local_vp: array<mat4x4<f32>, 4>,
    local_indices: vec4<u32>,
    local_params: vec4<f32>,  // x = active_count, y = local_bias, z = inv_local_sz
};
struct DrawU { model: mat4x4<f32>, base_color: vec4<f32>, mr_mat: vec4<f32> };

@group(0) @binding(0) var<uniform> g_frame: FrameU;
@group(0) @binding(1) var<uniform> g_shadow: ShadowU;
@group(0) @binding(2) var g_shadow_map: texture_depth_2d_array;
@group(0) @binding(3) var g_shadow_smp: sampler_comparison;
@group(0) @binding(4) var g_local_shadow_arr: texture_depth_2d_array;
@group(0) @binding(5) var g_env_hdri: texture_2d<f32>;
@group(0) @binding(6) var g_gtao_tex: texture_2d<f32>;
@group(0) @binding(7) var g_linear_smp: sampler;
@group(0) @binding(8) var g_clamp_smp: sampler;

fn dir_to_equirect(dir: vec3<f32>) -> vec2<f32> {
    let d = normalize(dir);
    let u = fract(atan2(d.x, -d.z) / (2.0 * PI) + 0.5);
    let v = acos(clamp(d.y, -1.0, 1.0)) / PI;
    return vec2<f32>(u, v);
}
fn cofactor_n(m: mat4x4<f32>, n: vec3<f32>) -> vec3<f32> {
    let r0 = vec3<f32>(m[0].x, m[1].x, m[2].x);
    let r1 = vec3<f32>(m[0].y, m[1].y, m[2].y);
    let r2 = vec3<f32>(m[0].z, m[1].z, m[2].z);
    let c0 = cross(r1, r2);
    let c1 = cross(r2, r0);
    let c2 = cross(r0, r1);
    let det = dot(r0, c0);
    var out_n = (m * vec4<f32>(n, 0.0)).xyz;
    if (abs(det) > 1e-10) {
        let sgn = select(-1.0, 1.0, det >= 0.0);
        out_n = vec3<f32>(dot(c0, n), dot(c1, n), dot(c2, n)) * sgn;
    }
    return out_n * inverseSqrt(max(dot(out_n, out_n), 1e-12));
}
fn d_ggx(ndh: f32, r: f32) -> f32 {
    let a = r * r;
    let a2 = a * a;
    let d = ndh * ndh * (a2 - 1.0) + 1.0;
    return a2 / max(PI * d * d, 1e-5);
}
fn g_schlick(ndv: f32, r: f32) -> f32 {
    let k = (r + 1.0) * (r + 1.0) / 8.0;
    return ndv / max(ndv * (1.0 - k) + k, 1e-5);
}
fn f_schlick(ct: f32, f0: vec3<f32>) -> vec3<f32> {
    return f0 + (1.0 - f0) * pow(clamp(1.0 - ct, 0.0, 1.0), 5.0);
}
fn f_schlick_r(ct: f32, f0: vec3<f32>, r: f32) -> vec3<f32> {
    return f0 + (max(vec3<f32>(1.0 - r), f0) - f0) * pow(clamp(1.0 - ct, 0.0, 1.0), 5.0);
}
fn eval_light(n: vec3<f32>, v: vec3<f32>, l: vec3<f32>, alb: vec3<f32>, met: f32, r: f32, rad: vec3<f32>) -> vec3<f32> {
    let ndl = max(dot(n, l), 0.0);
    let h = normalize(v + l);
    let ndv = max(dot(n, v), 1e-4);
    let ndh = max(dot(n, h), 0.0);
    let hdv = max(dot(h, v), 0.0);
    let f0 = mix(vec3<f32>(0.04), alb, met);
    let f = f_schlick(hdv, f0);
    let spec = min((d_ggx(ndh, r) * g_schlick(ndv, r) * g_schlick(ndl, r) * f) / max(4.0 * ndv * ndl, 1e-4), vec3<f32>(6.0));
    let diff = (1.0 - f) * (1.0 - met) * alb * INV_PI;
    return (diff + spec) * rad * ndl;
}
fn sample_moon_cascade(layer: i32, vp: mat4x4<f32>, world_pos: vec3<f32>, n: vec3<f32>, normal_bias: f32, depth_bias: f32) -> vec2<f32> {
    let biased_wp = world_pos + n * normal_bias;
    let lc = vp * vec4<f32>(biased_wp, 1.0);
    let ndc = lc.xyz / max(abs(lc.w), 1e-6);
    let suv = vec2<f32>(ndc.x * 0.5 + 0.5, 0.5 - ndc.y * 0.5);
    let edge = min(min(suv.x, 1.0 - suv.x), min(suv.y, 1.0 - suv.y));
    let in_b = edge >= 0.01 && ndc.z >= 0.0 && ndc.z <= 1.0;
    let ref_z = clamp(ndc.z - depth_bias, 0.0, 1.0);
    let texel = g_shadow.shadow_params.x * 1.15;
    let s0 = textureSampleCompareLevel(g_shadow_map, g_shadow_smp, suv + vec2<f32>(-1.0, -1.0) * texel, layer, ref_z);
    let s1 = textureSampleCompareLevel(g_shadow_map, g_shadow_smp, suv + vec2<f32>( 0.0, -1.0) * texel, layer, ref_z);
    let s2 = textureSampleCompareLevel(g_shadow_map, g_shadow_smp, suv + vec2<f32>( 1.0, -1.0) * texel, layer, ref_z);
    let s3 = textureSampleCompareLevel(g_shadow_map, g_shadow_smp, suv + vec2<f32>(-1.0,  0.0) * texel, layer, ref_z);
    let s4 = textureSampleCompareLevel(g_shadow_map, g_shadow_smp, suv, layer, ref_z);
    let s5 = textureSampleCompareLevel(g_shadow_map, g_shadow_smp, suv + vec2<f32>( 1.0,  0.0) * texel, layer, ref_z);
    let s6 = textureSampleCompareLevel(g_shadow_map, g_shadow_smp, suv + vec2<f32>(-1.0,  1.0) * texel, layer, ref_z);
    let s7 = textureSampleCompareLevel(g_shadow_map, g_shadow_smp, suv + vec2<f32>( 0.0,  1.0) * texel, layer, ref_z);
    let s8 = textureSampleCompareLevel(g_shadow_map, g_shadow_smp, suv + vec2<f32>( 1.0,  1.0) * texel, layer, ref_z);
    let pcf = (s0 + s1 + s2 + s3 + s4 * 2.0 + s5 + s6 + s7 + s8) * 0.1;
    let cov = select(0.0, smoothstep(0.02, 0.10, edge), in_b);
    return vec2<f32>(select(1.0, pcf, in_b), cov);
}
fn sample_shadow_pcf(world_pos: vec3<f32>, n: vec3<f32>) -> f32 {
    let c0 = sample_moon_cascade(0, g_shadow.moon_vp[0], world_pos, n, 0.012, g_shadow.shadow_params.y);
    if (c0.y >= 0.999) {
        return mix(1.0, c0.x, g_shadow.shadow_params.w);
    }
    let c1 = sample_moon_cascade(1, g_shadow.moon_vp[1], world_pos, n, 0.048, g_shadow.shadow_params.z);
    let vis = mix(c1.x, c0.x, c0.y);
    return mix(1.0, vis, g_shadow.shadow_params.w);
}
fn sample_local_shadow(slot: u32, world_pos: vec3<f32>, n: vec3<f32>) -> f32 {
    let biased = world_pos + n * 0.018;
    let lc = g_shadow.local_vp[slot] * vec4<f32>(biased, 1.0);
    if (lc.w <= 0.1) { return 1.0; }
    let ndc = lc.xyz / lc.w;
    let suv = vec2<f32>(ndc.x * 0.5 + 0.5, 0.5 - ndc.y * 0.5);
    if (suv.x <= 0.01 || suv.x >= 0.99 || suv.y <= 0.01 || suv.y >= 0.99 || ndc.z <= 0.0 || ndc.z >= 1.0) {
        return 1.0;
    }
    let ref_z = clamp(ndc.z - g_shadow.local_params.y, 0.0, 1.0);
    let t = g_shadow.local_params.z * 1.15;
    let s0 = textureSampleCompareLevel(g_local_shadow_arr, g_shadow_smp, suv + vec2<f32>(-t, -t), i32(slot), ref_z);
    let s1 = textureSampleCompareLevel(g_local_shadow_arr, g_shadow_smp, suv + vec2<f32>( t, -t), i32(slot), ref_z);
    let s2 = textureSampleCompareLevel(g_local_shadow_arr, g_shadow_smp, suv + vec2<f32>(-t,  t), i32(slot), ref_z);
    let s3 = textureSampleCompareLevel(g_local_shadow_arr, g_shadow_smp, suv + vec2<f32>( t,  t), i32(slot), ref_z);
    let pcf = (s0 + s1 + s2 + s3) * 0.25;
    let edge = min(min(suv.x, 1.0 - suv.x), min(suv.y, 1.0 - suv.y));
    let fade = smoothstep(0.01, 0.14, edge);
    return mix(1.0, pcf, fade);
}
fn local_shadow_for_light(light_idx: u32, world_pos: vec3<f32>, n: vec3<f32>) -> f32 {
    if (light_idx == g_shadow.local_indices.x) { return sample_local_shadow(0u, world_pos, n); }
    if (light_idx == g_shadow.local_indices.y) { return sample_local_shadow(1u, world_pos, n); }
    if (light_idx == g_shadow.local_indices.z) { return sample_local_shadow(2u, world_pos, n); }
    if (light_idx == g_shadow.local_indices.w) { return sample_local_shadow(3u, world_pos, n); }
    return 1.0;
}
fn sample_hdri_ibl(n: vec3<f32>, v: vec3<f32>, alb: vec3<f32>, met: f32, rough: f32, ao: f32, gtao: f32) -> vec3<f32> {
    let f0 = mix(vec3<f32>(0.04), alb, met);
    let ndv = max(dot(n, v), 1e-4);
    let f_env = f_schlick_r(ndv, f0, rough);
    let kd_env = (1.0 - f_env) * (1.0 - met);

    let irr_hdr = min(textureSampleLevel(g_env_hdri, g_clamp_smp, dir_to_equirect(n), 5.0).rgb, vec3<f32>(1.4));
    let sky_base = mix(g_frame.sky_horizon_wetness.rgb, g_frame.sky_zenith_exposure.rgb, 0.65) * 1.15;
    let gnd_bounce = vec3<f32>(0.014, 0.019, 0.028);
    let irr = irr_hdr * 0.42 + mix(gnd_bounce, sky_base, 0.5 * n.y + 0.5) * 0.48;
    let diff_ibl = irr * alb * kd_env * (0.48 + 0.85 * g_frame.sun_color.w);

    let rdir = reflect(-v, n);
    let mip = clamp(rough * 5.0, 0.0, 5.0);
    let spec_hdr = min(textureSampleLevel(g_env_hdri, g_clamp_smp, dir_to_equirect(rdir), mip).rgb, vec3<f32>(1.8));
    let spec_ibl = (spec_hdr * 0.68 + sky_base * 0.36) * f_env * (1.0 - rough * 0.68);

    let occ = ao * gtao;
    return diff_ibl * occ + spec_ibl * mix(1.0, occ, 0.60);
}
fn apply_night_fog(lin_in: vec3<f32>, world_pos: vec3<f32>) -> vec3<f32> {
    let fog_d = max(g_frame.fog_color_density.w, 0.0);
    var lin = lin_in;
    if (fog_d > 0.0) {
        let cam_d = length(world_pos - g_frame.camera_pos_rel.xyz);
        let h_fall = exp(-max(world_pos.y, 0.0) * 0.14);
        let fog_t = 1.0 - exp(-cam_d * fog_d * (0.52 + 0.48 * h_fall));
        lin = mix(lin, g_frame.fog_color_density.rgb * 1.35, saturate(fog_t * 0.85));
    }
    return lin;
}
fn perturb_normal(base_n: vec3<f32>, wp: vec3<f32>, uv: vec2<f32>, tn: vec3<f32>) -> vec3<f32> {
    let dp1 = dpdx(wp);
    let dp2 = dpdy(wp);
    let duv1 = dpdx(uv);
    let duv2 = dpdy(uv);
    let det = duv1.x * duv2.y - duv1.y * duv2.x;
    if (dot(tn.xy, tn.xy) >= 1e-5 && abs(det) >= 1e-8) {
        var t = (dp1 * duv2.y - dp2 * duv1.y) * (1.0 / det);
        t = t - base_n * dot(base_n, t);
        let tl = length(t);
        if (tl >= 1e-6) {
            t /= tl;
            let b = cross(base_n, t) * select(-1.0, 1.0, det >= 0.0);
            return normalize(t * tn.x + b * tn.y + base_n * max(tn.z, 0.1));
        }
    }
    return base_n;
}
fn sample_gtao(clip_xy: vec2<f32>) -> f32 {
    let full_dims = vec2<f32>(textureDimensions(g_gtao_tex)) * 2.0;
    let uv = clamp(clip_xy / max(full_dims, vec2<f32>(1.0)), vec2<f32>(0.0), vec2<f32>(1.0));
    return textureSampleLevel(g_gtao_tex, g_clamp_smp, uv, 0.0).r;
}
fn hash21_p(p: vec2<f32>) -> f32 {
    return fract(sin(dot(p, vec2<f32>(127.1, 311.7))) * 43758.5453);
}
fn vnoise(p: vec2<f32>) -> f32 {
    let i = floor(p);
    let f = fract(p);
    let u = f * f * (3.0 - 2.0 * f);
    return mix(
        mix(hash21_p(i), hash21_p(i + vec2<f32>(1.0, 0.0)), u.x),
        mix(hash21_p(i + vec2<f32>(0.0, 1.0)), hash21_p(i + vec2<f32>(1.0, 1.0)), u.x),
        u.y
    );
}
"#;

const SURFACE_PBR_HDR_BODY_WGSL: &str = r#"
@group(1) @binding(0) var<uniform> g_draw: DrawU;
@group(1) @binding(1) var<storage, read> g_verts: array<VertexData>;
@group(1) @binding(2) var g_albedo_arr: texture_2d_array<f32>;
@group(1) @binding(3) var g_normal_arr: texture_2d_array<f32>;
@group(1) @binding(4) var g_orm_arr: texture_2d_array<f32>;

struct VOut {
    @builtin(position) clip_pos: vec4<f32>,
    @location(0) world_pos: vec3<f32>,
    @location(1) world_n: vec3<f32>,
    @location(2) uv: vec2<f32>,
    @location(3) color_ao: vec4<f32>,
};
fn tile_m(layer: u32) -> f32 {
    if (layer == 0u) { return 3.2; }
    if (layer == 1u) { return 2.4; }
    if (layer == 2u) { return 2.2; }
    if (layer == 3u) { return 3.4; }
    if (layer == 6u) { return 1.1; }
    if (layer == 8u) { return 2.2; }
    if (layer == 9u) { return 2.4; }
    return 2.0;
}
@vertex
fn vs_hdr(@builtin(vertex_index) vid: u32) -> VOut {
    let v = g_verts[vid];
    let wp = g_draw.model * vec4<f32>(v.pos_u.xyz, 1.0);
    let layer = u32(max(g_draw.mr_mat.w, 0.0) + 0.5);
    var uv_scale = vec2<f32>(1.0, 1.0);
    if (g_draw.mr_mat.z < 0.0) {
        let sx = length((g_draw.model * vec4<f32>(1.0, 0.0, 0.0, 0.0)).xyz);
        let sy = length((g_draw.model * vec4<f32>(0.0, 1.0, 0.0, 0.0)).xyz);
        let sz = length((g_draw.model * vec4<f32>(0.0, 0.0, 1.0, 0.0)).xyz);
        let an = abs(v.norm_v.xyz);
        let dims = select(select(vec2<f32>(sz, sy), vec2<f32>(sx, sy), an.z > an.x), vec2<f32>(sx, sz), an.y > an.x && an.y > an.z);
        uv_scale = max(dims / tile_m(layer), vec2<f32>(0.25, 0.25));
    } else if (layer == 8u) {
        uv_scale = vec2<f32>(0.36, 0.36);
    } else if (layer == 6u) {
        uv_scale = vec2<f32>(0.50, 0.50);
    }
    return VOut(g_frame.view_proj * wp, wp.xyz, cofactor_n(g_draw.model, v.norm_v.xyz), vec2<f32>(v.pos_u.w, v.norm_v.w) * uv_scale, v.color_ao);
}
@fragment
fn fs_hdr(in: VOut) -> @location(0) vec4<f32> {
    let max_l = max(g_frame.light_counts_flags.y, 1u) - 1u;
    let layer = min(u32(max(g_draw.mr_mat.w, 0.0) + 0.5), max_l);
    let tex_w = saturate(abs(g_draw.mr_mat.z));
    let tex_rgb = textureSample(g_albedo_arr, g_linear_smp, in.uv, i32(layer)).rgb;
    let nrm_rgb = textureSample(g_normal_arr, g_linear_smp, in.uv, i32(layer)).rgb;
    let orm = textureSample(g_orm_arr, g_linear_smp, in.uv, i32(layer));

    let raw_c = g_draw.base_color.rgb;
    var alb = min(raw_c, vec3<f32>(1.0)) * mix(vec3<f32>(1.0), tex_rgb, tex_w);
    let emissive = max(raw_c - vec3<f32>(1.0), vec3<f32>(0.0)) * 2.85;
    var tn = mix(vec3<f32>(0.0, 0.0, 1.0), nrm_rgb * 2.0 - 1.0, tex_w);
    if (layer == 8u) { tn.x *= 1.45; tn.y *= 1.45; }
    else if (layer == 6u) { tn.x *= 0.26; tn.y *= 0.26; }

    var base_n = normalize(in.world_n);
    var n = perturb_normal(base_n, in.world_pos, in.uv, tn);
    let wetness = saturate(g_frame.sky_horizon_wetness.w);
    var ao = mix(1.0, orm.r, tex_w) * saturate(mix(0.32, 1.0, in.color_ao.r));
    var rough = clamp(mix(g_draw.mr_mat.y, orm.g, tex_w * 0.72), 0.045, 1.0);
    var met = saturate(mix(g_draw.mr_mat.x, orm.b, tex_w * 0.55));
    let wear = saturate(in.color_ao.g);
    let moist = saturate(in.color_ao.b);

    // 3-Layer Height-Lerp Ground Blending for courtyard flagstones (layer 0) & valley terrain (layer 3).
    if (layer == 0u) {
        let mud_alb = textureSample(g_albedo_arr, g_linear_smp, in.uv * 0.72, 3).rgb * vec3<f32>(0.36, 0.31, 0.26);
        let moss_alb = textureSample(g_albedo_arr, g_linear_smp, in.uv * 0.95, 12).rgb * vec3<f32>(0.24, 0.38, 0.22);
        let macro_n = vnoise(in.world_pos.xz * 0.26) * 0.65 + vnoise(in.world_pos.xz * 0.85) * 0.35;
        let h_stone = orm.r;
        let mud_w = smoothstep(0.56, 0.76, macro_n + (1.0 - h_stone) * 0.38 - 0.14) * smoothstep(0.55, 0.85, base_n.y);
        let edge_r = length(in.world_pos.xz - vec2<f32>(0.0, -10.0)) / 21.0;
        let moss_w = smoothstep(0.58, 0.86, vnoise(in.world_pos.xz * 0.42 + vec2<f32>(4.1, -2.3)) + smoothstep(0.55, 1.0, edge_r) * 0.46 + (1.0 - h_stone) * 0.26)
                   * smoothstep(0.60, 0.88, base_n.y);
        alb = mix(alb, mud_alb, mud_w * 0.65);
        rough = mix(rough, 0.78, mud_w * 0.55);
        alb = mix(alb, moss_alb, moss_w * 0.72);
        rough = mix(rough, 0.88, moss_w * 0.65);
    } else if (layer == 3u) {
        let moss_alb = textureSample(g_albedo_arr, g_linear_smp, in.uv * 0.55, 12).rgb * vec3<f32>(0.28, 0.42, 0.26);
        let rock_alb = textureSample(g_albedo_arr, g_linear_smp, in.uv * 0.45, 2).rgb * vec3<f32>(0.34, 0.37, 0.42);
        let slope = 1.0 - saturate(base_n.y);
        let valley_n = vnoise(in.world_pos.xz * 0.11);
        let moss_mask = smoothstep(0.32, 0.72, valley_n) * (1.0 - smoothstep(0.18, 0.48, slope));
        let rock_mask = smoothstep(0.14, 0.42, slope);
        alb = mix(alb, moss_alb, moss_mask * 0.68);
        alb = mix(alb, rock_alb, rock_mask * 0.78);
        rough = mix(rough, 0.86, max(moss_mask, rock_mask) * 0.45);
    }

    if (layer != 11u) {
        alb *= (1.0 + wear * 0.16);
        rough = max(0.12, rough - wear * 0.14);
        if (wetness > 0.05 && moist > 0.01) {
            alb = mix(alb, alb * vec3<f32>(0.46, 0.54, 0.44), moist * wetness * 0.65);
            rough = mix(rough, 0.34, moist * wetness * 0.45);
        }
        if (layer == 12u) {
            alb *= vec3<f32>(0.36, 0.52, 0.38);
            rough = clamp(rough, 0.68, 0.96);
        } else if (layer == 8u) {
            alb *= vec3<f32>(1.22, 1.28, 1.42);
            rough = clamp(rough * 0.72, 0.24, 0.56);
        } else if (layer == 6u) {
            rough = clamp(rough, 0.46, 0.72);
            met = min(met, 0.68);
        }
    }

    let macro_p = 0.5 + 0.5 * sin(in.uv.x * 1.15 + sin(in.uv.y * 0.93) * 1.3) * cos(in.uv.y * 1.27 - cos(in.uv.x * 0.89) * 1.1);
    let puddle = saturate(orm.a * tex_w * wetness * (0.45 + 0.95 * smoothstep(0.28, 0.72, macro_p))) * smoothstep(0.55, 0.85, n.y);
    if (puddle > 0.01) {
        alb *= mix(1.0, 0.48, puddle);
        rough = mix(rough, 0.055, puddle);
        var pn = vec3<f32>(0.0, 1.0, 0.0);
        if (puddle > 0.12 && wetness > 0.2) {
            let ta = f32(g_frame.light_counts_flags.w) * 0.16;
            let pc = in.world_pos.xz * 1.35;
            let r0 = fract(sin(dot(floor(pc), vec2<f32>(127.1, 311.7))) * 43758.5453);
            let lc2 = fract(pc) - (0.3 + 0.4 * vec2<f32>(r0, fract(r0 * 17.3)));
            let dl = length(lc2);
            let ph = fract(ta * 0.18 + r0 * 6.283);
            let ring = sin((dl - ph * 0.55) * 38.0) * exp(-abs(dl - ph * 0.55) * 14.0) * (1.0 - ph);
            let d2 = select(vec2<f32>(0.0), lc2 / max(dl, 1e-4), dl > 1e-4);
            pn = normalize(vec3<f32>(d2.x * ring * 0.055, 1.0, d2.y * ring * 0.055));
        }
        n = normalize(mix(n, pn, puddle * 0.84));
    }

    let dndu = dpdx(n);
    let dndv = dpdy(n);
    rough = sqrt(clamp(rough * rough + clamp(0.55 * (dot(dndu, dndu) + dot(dndv, dndv)), 0.0, 0.28), 0.002025, 1.0));

    let v = normalize(g_frame.camera_pos_rel.xyz - in.world_pos);
    let l = normalize(g_frame.sun_dir_intensity.xyz);
    let shadow_vis = sample_shadow_pcf(in.world_pos, base_n);
    var direct = eval_light(n, v, l, alb, met, rough, g_frame.sun_color.rgb * g_frame.sun_dir_intensity.w) * shadow_vis;

    let pl_cnt = min(g_frame.light_counts_flags.x, 16u);
    for (var i = 0u; i < pl_cnt; i++) {
        let pl = g_frame.point_lights[i];
        let to_l = pl.pos_radius.xyz - in.world_pos;
        let d2 = dot(to_l, to_l);
        let rad = max(pl.pos_radius.w, 0.1);
        if (d2 < rad * rad) {
            let d = sqrt(max(d2, 1e-6));
            let ratio = d / rad;
            let r4 = ratio * ratio * ratio * ratio;
            let win = saturate(1.0 - r4);
            let atten = (win * win) / (d2 + 0.35);
            let lvis = local_shadow_for_light(i, in.world_pos, base_n);
            direct += eval_light(n, v, to_l / d, alb, met, rough, pl.color_intensity.rgb * (pl.color_intensity.w * atten)) * lvis;
        }
    }

    let gtao = sample_gtao(in.clip_pos.xy);
    let ibl = sample_hdri_ibl(n, v, alb, met, rough, ao, gtao);
    let contact_ao = mix(0.68, 1.0, shadow_vis);
    var lin = emissive + direct + ibl * mix(1.0, contact_ao, 0.38);

    if (layer == 4u || layer == 6u || layer == 7u || layer == 12u || layer == 13u) {
        let ndv = max(dot(n, v), 1e-4);
        let rim = pow(clamp(1.0 - ndv, 0.0, 1.0), 4.4);
        let rim_col = select(vec3<f32>(0.08, 0.14, 0.28), vec3<f32>(0.03, 0.07, 0.12), layer == 12u);
        lin += rim * rim_col * (0.35 + 0.65 * max(n.y, 0.0));
    }

    lin = apply_night_fog(lin, in.world_pos);
    return vec4<f32>(max(lin * max(g_frame.sky_zenith_exposure.w, 0.01), vec3<f32>(0.0)), g_draw.base_color.a);
}
"#;

const SURFACE_ASSET_PBR_HDR_BODY_WGSL: &str = r#"
struct AssetMatU { params: vec4<f32> }; // x = alpha_cutoff, y = normal_scale, z = double_sided, w = has_emissive
@group(1) @binding(0) var<uniform> g_draw: DrawU;
@group(1) @binding(1) var<uniform> g_mat: AssetMatU;
@group(1) @binding(2) var<storage, read> g_verts: array<VertexData>;
@group(1) @binding(3) var g_albedo: texture_2d<f32>;
@group(1) @binding(4) var g_normal: texture_2d<f32>;
@group(1) @binding(5) var g_orm: texture_2d<f32>;
@group(1) @binding(6) var g_emissive: texture_2d<f32>;

struct VOut {
    @builtin(position) clip_pos: vec4<f32>,
    @location(0) world_pos: vec3<f32>,
    @location(1) world_n: vec3<f32>,
    @location(2) uv: vec2<f32>,
    @location(3) color_ao: vec4<f32>,
};
@vertex
fn vs_asset(@builtin(vertex_index) vid: u32) -> VOut {
    let v = g_verts[vid];
    let wp = g_draw.model * vec4<f32>(v.pos_u.xyz, 1.0);
    return VOut(g_frame.view_proj * wp, wp.xyz, cofactor_n(g_draw.model, v.norm_v.xyz), vec2<f32>(v.pos_u.w, v.norm_v.w), v.color_ao);
}
@fragment
fn fs_asset(in: VOut, @builtin(front_facing) is_front: bool) -> @location(0) vec4<f32> {
    let alb_s = textureSample(g_albedo, g_linear_smp, in.uv);
    let alpha = alb_s.a * g_draw.base_color.a;
    if (g_mat.params.x > 0.001 && alpha < g_mat.params.x) {
        discard;
    }
    let nrm_s = textureSample(g_normal, g_linear_smp, in.uv).rgb;
    let orm = textureSample(g_orm, g_linear_smp, in.uv);
    let em_s = textureSample(g_emissive, g_linear_smp, in.uv).rgb;

    var base_n = normalize(in.world_n);
    if (g_mat.params.z > 0.5 && !is_front) {
        base_n = -base_n;
    }
    var tn = nrm_s * 2.0 - 1.0;
    tn.x *= g_mat.params.y;
    tn.y *= g_mat.params.y;
    let is_foliage = g_mat.params.z > 0.5 && g_mat.params.x > 0.001;
    let cam_dist = length(g_frame.camera_pos_rel.xyz - in.world_pos);
    let pre_rough = clamp(g_draw.mr_mat.y * orm.g, 0.06, 1.0);
    let pre_met = saturate(g_draw.mr_mat.x * orm.b);
    if (!is_foliage && pre_rough >= 0.72 && pre_met < 0.08 && cam_dist < 8.5) {
        // Distance-faded RNM micro-granite crystal & chisel grain (zero distant glitter).
        let fade = 1.0 - smoothstep(2.0, 8.5, cam_dist);
        let q = in.world_pos * 48.0;
        let gx = vnoise(q.yz + vec2<f32>(3.1, 7.4)) - vnoise(q.yz - vec2<f32>(0.5, 0.5));
        let gy = vnoise(q.xz + vec2<f32>(11.7, 2.3)) - vnoise(q.xz - vec2<f32>(0.5, 0.5));
        let micro_n = normalize(vec3<f32>(gx * 0.16 * fade, gy * 0.16 * fade, 1.0));
        let rt = vec3<f32>(tn.xy, tn.z + 1.0);
        let ru = vec3<f32>(-micro_n.xy, micro_n.z);
        tn = normalize(rt * (dot(rt, ru) / max(rt.z, 1e-4)) - ru);
    }
    var n = perturb_normal(base_n, in.world_pos, in.uv, tn);

    let wetness = saturate(g_frame.sky_horizon_wetness.w);
    let raw_c = g_draw.base_color.rgb;
    var alb = min(raw_c, vec3<f32>(1.0)) * alb_s.rgb;
    let emissive = max(raw_c - vec3<f32>(1.0), vec3<f32>(0.0)) * 2.5 + em_s * g_mat.params.w * 2.4;
    let ao = orm.r * saturate(mix(0.20, 1.0, in.color_ao.r));
    let wear = saturate(in.color_ao.g);
    let moist = saturate(in.color_ao.b);
    var rough = pre_rough;
    let met = pre_met;

    if (!is_foliage && wear > 0.01) {
        alb *= (1.0 + wear * 0.24);
        rough = clamp(rough + wear * 0.06, 0.06, 0.98);
    }
    if (!is_foliage && moist > 0.01) {
        alb = mix(alb, alb * vec3<f32>(0.54, 0.62, 0.50), moist * (0.28 + 0.34 * wetness));
    }

    // Rain darkening on exposed upward-facing surfaces without turning porous stone into plastic.
    if (wetness > 0.1) {
        let up_wet = smoothstep(0.25, 0.90, n.y) * wetness * 0.42;
        alb *= mix(1.0, 0.66, up_wet);
        let is_porous = smoothstep(0.58, 0.80, rough);
        let wet_floor = mix(0.24, 0.68, is_porous);
        let wet_target = max(wet_floor, rough * mix(0.68, 0.86, is_porous));
        rough = mix(rough, wet_target, up_wet);
    }

    // Toksvig/Kaplanyan normal-derivative specular anti-aliasing suppresses micro-normal glitter.
    let dndu = dpdx(n);
    let dndv = dpdy(n);
    rough = sqrt(clamp(rough * rough + clamp(0.65 * (dot(dndu, dndu) + dot(dndv, dndv)), 0.0, 0.36), 0.0036, 1.0));

    let v = normalize(g_frame.camera_pos_rel.xyz - in.world_pos);
    let l = normalize(g_frame.sun_dir_intensity.xyz);
    let shadow_vis = sample_shadow_pcf(in.world_pos, base_n);
    var direct = eval_light(n, v, l, alb, met, rough, g_frame.sun_color.rgb * g_frame.sun_dir_intensity.w) * shadow_vis;

    // Two-sided foliage backlit subsurface scatter (ferns & alpha-cards catching moon/lanterns).
    if (is_foliage) {
        let moon_sss = pow(clamp(dot(v, -l), 0.0, 1.0), 3.0) * 0.28;
        direct += alb * g_frame.sun_color.rgb * moon_sss * g_frame.sun_dir_intensity.w * mix(0.4, 1.0, shadow_vis);
    }

    let pl_cnt = min(g_frame.light_counts_flags.x, 16u);
    for (var i = 0u; i < pl_cnt; i++) {
        let pl = g_frame.point_lights[i];
        let to_l = pl.pos_radius.xyz - in.world_pos;
        let d2 = dot(to_l, to_l);
        let rad = max(pl.pos_radius.w, 0.1);
        if (d2 < rad * rad) {
            let d = sqrt(max(d2, 1e-6));
            let ratio = d / rad;
            let r4 = ratio * ratio * ratio * ratio;
            let win = saturate(1.0 - r4);
            let atten = (win * win) / (d2 + 0.35);
            let lvis = local_shadow_for_light(i, in.world_pos, base_n);
            let ldir = to_l / d;
            direct += eval_light(n, v, ldir, alb, met, rough, pl.color_intensity.rgb * (pl.color_intensity.w * atten)) * lvis;
            if (is_foliage) {
                let sss = pow(clamp(dot(v, -ldir), 0.0, 1.0), 2.5) * 0.38;
                direct += alb * pl.color_intensity.rgb * (pl.color_intensity.w * atten * sss) * lvis;
            }
        }
    }

    let gtao = sample_gtao(in.clip_pos.xy);
    let ibl = sample_hdri_ibl(n, v, alb, met, rough, ao, gtao);
    let contact_ao = mix(0.72, 1.0, shadow_vis);
    var lin = emissive + direct + ibl * mix(1.0, contact_ao, 0.32);

    // Roughness-attenuated cool moon rim so matte carved stone stays chalky while glazes read crisp.
    let ndv = max(dot(n, v), 1e-4);
    let rim_atten = clamp(1.0 - rough * 0.85, 0.08, 1.0);
    let rim = pow(clamp(1.0 - ndv, 0.0, 1.0), 5.2) * rim_atten;
    lin += rim * vec3<f32>(0.04, 0.075, 0.15) * (0.25 + 0.75 * max(n.y, 0.0));

    lin = apply_night_fog(lin, in.world_pos);
    return vec4<f32>(max(lin * max(g_frame.sky_zenith_exposure.w, 0.01), vec3<f32>(0.0)), 1.0);
}
"#;

const WEATHER_DECAL_WGSL: &str = r#"
struct VertexData { pos_u: vec4<f32>, norm_v: vec4<f32>, color_ao: vec4<f32> };
struct FrameU {
    view_proj: mat4x4<f32>,
    sun_dir_intensity: vec4<f32>,
    sun_color: vec4<f32>,
    camera_pos_rel: vec4<f32>,
    fog_color_density: vec4<f32>,
    sky_zenith_exposure: vec4<f32>,
    sky_horizon_wetness: vec4<f32>,
    light_counts_flags: vec4<u32>,
};
struct DrawU { model: mat4x4<f32>, base_color: vec4<f32>, mr_mat: vec4<f32> };
@group(0) @binding(0) var<uniform> g_frame: FrameU;
@group(0) @binding(1) var<uniform> g_draw: DrawU;
@group(0) @binding(2) var<storage, read> g_verts: array<VertexData>;
struct WOut {
    @builtin(position) clip_pos: vec4<f32>,
    @location(0) world_pos: vec3<f32>,
    @location(1) uv: vec2<f32>,
    @location(2) alpha_kind: vec2<f32>,
};
@vertex
fn vs_wdecal(@builtin(vertex_index) vid: u32) -> WOut {
    let v = g_verts[vid];
    let wp = g_draw.model * vec4<f32>(v.pos_u.xyz, 1.0);
    return WOut(g_frame.view_proj * wp, wp.xyz, vec2<f32>(v.pos_u.w, v.norm_v.w), vec2<f32>(v.color_ao.a, g_draw.mr_mat.w));
}
fn whash(p: vec2<f32>) -> f32 { return fract(sin(dot(p, vec2<f32>(127.1, 311.7))) * 43758.5453); }
fn wnoise(p: vec2<f32>) -> f32 {
    let i = floor(p); let f = fract(p); let u = f * f * (3.0 - 2.0 * f);
    return mix(mix(whash(i), whash(i + vec2<f32>(1.0, 0.0)), u.x), mix(whash(i + vec2<f32>(0.0, 1.0)), whash(i + vec2<f32>(1.0, 1.0)), u.x), u.y);
}
@fragment
fn fs_wdecal(in: WOut) -> @location(0) vec4<f32> {
    let centered = in.uv * 2.0 - vec2<f32>(1.0);
    let r2 = dot(centered, centered);
    let n = wnoise(in.uv * 7.5 + in.world_pos.xz * 0.4) * 0.65 + wnoise(in.uv * 16.0) * 0.35;
    let soft = smoothstep(1.05, 0.25, r2 + (n - 0.5) * 0.42);
    let a = clamp(g_draw.base_color.a * in.alpha_kind.x * soft * (0.65 + 0.55 * n), 0.0, 0.88);
    if (a < 0.01) { discard; }
    var col = g_draw.base_color.rgb * (0.72 + 0.55 * n) * 0.32;
    let cam_d = length(in.world_pos - g_frame.camera_pos_rel.xyz);
    let fog_t = 1.0 - exp(-cam_d * max(g_frame.fog_color_density.w, 0.0) * 0.75);
    col = mix(col, g_frame.fog_color_density.rgb * 1.15, saturate(fog_t * 0.82));
    return vec4<f32>(col * max(g_frame.sky_zenith_exposure.w, 0.01), a);
}
"#;

const TACTICAL_DECAL_WGSL: &str = r#"
struct VertexData { pos_u: vec4<f32>, norm_v: vec4<f32>, color_ao: vec4<f32> };
struct FrameU { view_proj: mat4x4<f32> };
struct DrawU { model: mat4x4<f32>, base_color: vec4<f32>, mr_mat: vec4<f32> };
@group(0) @binding(0) var<uniform> g_frame: FrameU;
@group(0) @binding(1) var<uniform> g_draw: DrawU;
@group(0) @binding(2) var<storage, read> g_verts: array<VertexData>;
struct DOut { @builtin(position) clip_pos: vec4<f32>, @location(0) color: vec4<f32> };
@vertex
fn vs_decal(@builtin(vertex_index) vid: u32) -> DOut {
    let v = g_verts[vid];
    let wp = g_draw.model * vec4<f32>(v.pos_u.xyz, 1.0);
    return DOut(g_frame.view_proj * wp, vec4<f32>(g_draw.base_color.rgb, g_draw.base_color.a * v.color_ao.a));
}
@fragment
fn fs_decal(in: DOut) -> @location(0) vec4<f32> {
    return vec4<f32>(in.color.rgb, clamp(in.color.a, 0.0, 0.85));
}
"#;

const HALO_SPRITE_WGSL: &str = r#"
struct HaloU { view_proj: mat4x4<f32>, cam_right: vec4<f32>, cam_up: vec4<f32> };
struct HaloInst { pos_radius: vec4<f32>, color_intensity: vec4<f32> };
@group(0) @binding(0) var<uniform> g_halo: HaloU;
@group(0) @binding(1) var<storage, read> g_sprites: array<HaloInst>;
struct HOut { @builtin(position) clip_pos: vec4<f32>, @location(0) uv: vec2<f32>, @location(1) col: vec3<f32> };
@vertex
fn vs_halo(@builtin(vertex_index) vid: u32, @builtin(instance_index) iid: u32) -> HOut {
    let sp = g_sprites[iid];
    var corners = array<vec2<f32>, 6>(
        vec2<f32>(-1.0, -1.0), vec2<f32>(1.0, -1.0), vec2<f32>(1.0, 1.0),
        vec2<f32>(-1.0, -1.0), vec2<f32>(1.0, 1.0), vec2<f32>(-1.0, 1.0)
    );
    let q = corners[vid];
    let wp = sp.pos_radius.xyz + (g_halo.cam_right.xyz * q.x + g_halo.cam_up.xyz * q.y) * sp.pos_radius.w;
    return HOut(g_halo.view_proj * vec4<f32>(wp, 1.0), q, sp.color_intensity.rgb * sp.color_intensity.w);
}
@fragment
fn fs_halo(in: HOut) -> @location(0) vec4<f32> {
    let r2 = dot(in.uv, in.uv);
    let fall = exp(-r2 * 4.6) * smoothstep(1.0, 0.25, r2);
    return vec4<f32>(in.col * fall, 1.0);
}
"#;

const PARTICLE_WGSL: &str = r#"
struct HaloU { view_proj: mat4x4<f32>, cam_right: vec4<f32>, cam_up: vec4<f32> };
struct ParticleInst { pos_size: vec4<f32>, vel_stretch: vec4<f32>, color_alpha: vec4<f32> };
@group(0) @binding(0) var<uniform> g_u: HaloU;
@group(0) @binding(1) var<storage, read> g_parts: array<ParticleInst>;
struct POut { @builtin(position) clip_pos: vec4<f32>, @location(0) uv: vec2<f32>, @location(1) col: vec4<f32>, @location(2) mode: f32 };
@vertex
fn vs_part(@builtin(vertex_index) vid: u32, @builtin(instance_index) iid: u32) -> POut {
    let p = g_parts[iid];
    var corners = array<vec2<f32>, 6>(
        vec2<f32>(-1.0, -1.0), vec2<f32>(1.0, -1.0), vec2<f32>(1.0, 1.0),
        vec2<f32>(-1.0, -1.0), vec2<f32>(1.0, 1.0), vec2<f32>(-1.0, 1.0)
    );
    let q = corners[vid];
    let vlen = length(p.vel_stretch.xyz);
    var wp = p.pos_size.xyz;
    var mode = 0.0; // 0 = ember dot, 1 = rain streak, 2 = horizontal splash ring
    if (p.vel_stretch.w < 0.0) {
        mode = 2.0;
        let r = p.pos_size.w;
        wp = wp + vec3<f32>(q.x * r, 0.015, q.y * r);
    } else if (vlen > 0.25 && p.vel_stretch.w > 0.01) {
        mode = 1.0;
        let dir = p.vel_stretch.xyz / vlen;
        let side = normalize(cross(dir, cross(g_u.cam_right.xyz, g_u.cam_up.xyz)) + g_u.cam_right.xyz * 0.15);
        wp = wp + side * (q.x * p.pos_size.w) + dir * (q.y * p.vel_stretch.w);
    } else {
        wp = wp + (g_u.cam_right.xyz * q.x + g_u.cam_up.xyz * q.y) * p.pos_size.w;
    }
    return POut(g_u.view_proj * vec4<f32>(wp, 1.0), q, p.color_alpha, mode);
}
@fragment
fn fs_part(in: POut) -> @location(0) vec4<f32> {
    var a = 0.0;
    if (in.mode > 1.5) {
        let r = length(in.uv);
        a = exp(-abs(r - 0.72) * 10.0) * smoothstep(1.0, 0.85, r);
    } else if (in.mode > 0.5) {
        let ax = smoothstep(1.0, 0.15, abs(in.uv.x));
        let ay = smoothstep(1.0, 0.05, abs(in.uv.y));
        a = ax * ay;
    } else {
        let r2 = dot(in.uv, in.uv);
        a = exp(-r2 * 5.2) * smoothstep(1.0, 0.2, r2);
    }
    return vec4<f32>(in.col.rgb * (a * in.col.a), 1.0);
}
"#;

const BLOOM_WGSL: &str = r#"
struct PostU { texel_size: vec4<f32> };
@group(0) @binding(0) var src_tex: texture_2d<f32>;
@group(0) @binding(1) var src_smp: sampler;
@group(0) @binding(2) var<uniform> g_post: PostU;
struct POut { @builtin(position) clip_pos: vec4<f32>, @location(0) uv: vec2<f32> };
@vertex
fn vs_post(@builtin(vertex_index) vid: u32) -> POut {
    var pos = vec2<f32>(-1.0, 1.0);
    if (vid == 0u) { pos = vec2<f32>(-1.0, -3.0); } else if (vid == 1u) { pos = vec2<f32>(3.0, 1.0); }
    return POut(vec4<f32>(pos, 0.0, 1.0), vec2<f32>((pos.x + 1.0) * 0.5, (1.0 - pos.y) * 0.5));
}
@fragment
fn fs_bloom(in: POut) -> @location(0) vec4<f32> {
    let hp = g_post.texel_size.xy * 0.5;
    let c0 = textureSample(src_tex, src_smp, in.uv).rgb * 4.0;
    let c1 = textureSample(src_tex, src_smp, in.uv - hp).rgb;
    let c2 = textureSample(src_tex, src_smp, in.uv + hp).rgb;
    let c3 = textureSample(src_tex, src_smp, in.uv + vec2<f32>(hp.x, -hp.y)).rgb;
    let c4 = textureSample(src_tex, src_smp, in.uv + vec2<f32>(-hp.x, hp.y)).rgb;
    var rgb = (c0 + c1 + c2 + c3 + c4) * 0.125;
    if (g_post.texel_size.w < 0.5) {
        let thr = g_post.texel_size.z;
        let l = dot(rgb, vec3<f32>(0.2126, 0.7152, 0.0722));
        let soft = clamp(l - thr + 0.35, 0.0, 0.70);
        let contrib = max(l - thr, (soft * soft) / 1.4) / max(l, 1e-4);
        rgb *= max(contrib, 0.0);
    }
    return vec4<f32>(max(rgb, vec3<f32>(0.0)), 1.0);
}
"#;

const POST_TONEMAP_WGSL: &str = r#"
struct PostU { texel_size: vec4<f32> };
@group(0) @binding(0) var hdr_tex: texture_2d<f32>;
@group(0) @binding(1) var bloom_tex: texture_2d<f32>;
@group(0) @binding(2) var lin_smp: sampler;
@group(0) @binding(3) var<uniform> g_post: PostU;
struct POut { @builtin(position) clip_pos: vec4<f32>, @location(0) uv: vec2<f32> };
@vertex
fn vs_tm(@builtin(vertex_index) vid: u32) -> POut {
    var pos = vec2<f32>(-1.0, 1.0);
    if (vid == 0u) { pos = vec2<f32>(-1.0, -3.0); } else if (vid == 1u) { pos = vec2<f32>(3.0, 1.0); }
    return POut(vec4<f32>(pos, 0.0, 1.0), vec2<f32>((pos.x + 1.0) * 0.5, (1.0 - pos.y) * 0.5));
}
fn aces(x: vec3<f32>) -> vec3<f32> {
    return clamp((x * (2.51 * x + 0.03)) / (x * (2.43 * x + 0.59) + 0.14), vec3<f32>(0.0), vec3<f32>(1.0));
}
@fragment
fn fs_tm(in: POut) -> @location(0) vec4<f32> {
    let scene_rgb = max(textureSample(hdr_tex, lin_smp, in.uv).rgb, vec3<f32>(0.0));
    let bloom_rgb = max(textureSample(bloom_tex, lin_smp, in.uv).rgb, vec3<f32>(0.0));
    var hdr = scene_rgb + bloom_rgb * g_post.texel_size.z;
    let luma = dot(hdr, vec3<f32>(0.2126, 0.7152, 0.0722));
    hdr *= mix(vec3<f32>(0.92, 0.97, 1.08), vec3<f32>(1.06, 1.01, 0.93), smoothstep(0.18, 1.4, luma));
    let d = in.uv - vec2<f32>(0.5, 0.5);
    hdr *= (1.0 - clamp(dot(d, d) * 0.45, 0.0, 1.0) * 0.14);
    let mapped = aces(hdr);
    let srgb = pow(max(mapped, vec3<f32>(0.0)), vec3<f32>(1.0 / 2.2));
    let dither = (fract(sin(dot(in.clip_pos.xy, vec2<f32>(12.9898, 78.233))) * 43758.5453) - 0.5) / 255.0;
    let out_rgb = saturate(srgb + dither);
    let fxaa_luma = dot(out_rgb, vec3<f32>(0.299, 0.587, 0.114));
    return vec4<f32>(out_rgb, fxaa_luma);
}
"#;

const FXAA_WGSL: &str = r#"
struct PostU { texel_size: vec4<f32> };
@group(0) @binding(0) var ldr_tex: texture_2d<f32>;
@group(0) @binding(1) var lin_smp: sampler;
@group(0) @binding(2) var<uniform> g_post: PostU;
struct POut { @builtin(position) clip_pos: vec4<f32>, @location(0) uv: vec2<f32> };
@vertex
fn vs_fxaa(@builtin(vertex_index) vid: u32) -> POut {
    var pos = vec2<f32>(-1.0, 1.0);
    if (vid == 0u) { pos = vec2<f32>(-1.0, -3.0); } else if (vid == 1u) { pos = vec2<f32>(3.0, 1.0); }
    return POut(vec4<f32>(pos, 0.0, 1.0), vec2<f32>((pos.x + 1.0) * 0.5, (1.0 - pos.y) * 0.5));
}
fn sample_luma(uv: vec2<f32>) -> vec4<f32> {
    return textureSampleLevel(ldr_tex, lin_smp, uv, 0.0);
}
@fragment
fn fs_fxaa(in: POut) -> @location(0) vec4<f32> {
    let inv = g_post.texel_size.xy;
    let uv = in.uv;
    let cM = sample_luma(uv);
    let lM = cM.a;
    let lN = sample_luma(uv + vec2<f32>(0.0, -inv.y)).a;
    let lS = sample_luma(uv + vec2<f32>(0.0,  inv.y)).a;
    let lE = sample_luma(uv + vec2<f32>( inv.x, 0.0)).a;
    let lW = sample_luma(uv + vec2<f32>(-inv.x, 0.0)).a;
    let range_min = min(lM, min(min(lN, lS), min(lE, lW)));
    let range_max = max(lM, max(max(lN, lS), max(lE, lW)));
    let range = range_max - range_min;
    if (range < max(0.0312, range_max * 0.0625)) {
        return vec4<f32>(cM.rgb, 1.0);
    }
    let lNW = sample_luma(uv + vec2<f32>(-inv.x, -inv.y)).a;
    let lNE = sample_luma(uv + vec2<f32>( inv.x, -inv.y)).a;
    let lSW = sample_luma(uv + vec2<f32>(-inv.x,  inv.y)).a;
    let lSE = sample_luma(uv + vec2<f32>( inv.x,  inv.y)).a;
    let lNS = lN + lS;
    let lEW = lE + lW;
    let lCornersH = abs((-2.0 * lW) + lNW + lSW) + abs((-2.0 * lM) + lNS) * 2.0 + abs((-2.0 * lE) + lNE + lSE);
    let lCornersV = abs((-2.0 * lN) + lNW + lNE) + abs((-2.0 * lM) + lEW) * 2.0 + abs((-2.0 * lS) + lSW + lSE);
    let is_horz = lCornersH >= lCornersV;
    let step_len = select(inv.x, inv.y, is_horz);
    let l1 = select(lW, lN, is_horz);
    let l2 = select(lE, lS, is_horz);
    let g1 = abs(l1 - lM);
    let g2 = abs(l2 - lM);
    let is_1_steepest = g1 >= g2;
    let grad_scaled = 0.25 * max(g1, g2);
    let signed_step = select(step_len, -step_len, is_1_steepest);
    let l_local_avg = 0.5 * (select(l2, l1, is_1_steepest) + lM);

    var cur_uv = uv;
    if (is_horz) { cur_uv.y += signed_step * 0.5; } else { cur_uv.x += signed_step * 0.5; }
    let offset = select(vec2<f32>(0.0, inv.y), vec2<f32>(inv.x, 0.0), is_horz);
    var uv1 = cur_uv - offset;
    var uv2 = cur_uv + offset;
    var l_end1 = sample_luma(uv1).a - l_local_avg;
    var l_end2 = sample_luma(uv2).a - l_local_avg;
    var reached1 = abs(l_end1) >= grad_scaled;
    var reached2 = abs(l_end2) >= grad_scaled;
    for (var i = 0; i < 6; i++) {
        if (!reached1) { uv1 -= offset * 1.5; l_end1 = sample_luma(uv1).a - l_local_avg; reached1 = abs(l_end1) >= grad_scaled; }
        if (!reached2) { uv2 += offset * 1.5; l_end2 = sample_luma(uv2).a - l_local_avg; reached2 = abs(l_end2) >= grad_scaled; }
        if (reached1 && reached2) { break; }
    }
    let d1 = select(uv.y - uv1.y, uv.x - uv1.x, is_horz);
    let d2 = select(uv2.y - uv.y, uv2.x - uv.x, is_horz);
    let is_dir1 = d1 < d2;
    let d_min = min(d1, d2);
    let edge_len = max(d1 + d2, 1e-5);
    let l_end_near = select(l_end2, l_end1, is_dir1);
    let correct_var = (l_end_near < 0.0) != ((lM - l_local_avg) < 0.0);
    var px_off = select(0.0, 0.5 - d_min / edge_len, correct_var);

    // Sub-pixel aliasing filter (0.75 strength for razor-clean hair/window edges).
    let l_avg = (2.0 * (lNS + lEW) + (lNW + lNE + lSW + lSE)) * (1.0 / 12.0);
    let sub1 = clamp(abs(l_avg - lM) / max(range, 1e-5), 0.0, 1.0);
    let sub2 = (-2.0 * sub1 + 3.0) * sub1 * sub1;
    let sub_off = sub2 * sub2 * 0.75;
    let final_off = max(px_off, sub_off);

    var final_uv = uv;
    if (is_horz) { final_uv.y += final_off * signed_step; } else { final_uv.x += final_off * signed_step; }
    let aa_rgb = sample_luma(final_uv).rgb;
    return vec4<f32>(aa_rgb, 1.0);
}
"#;

/// Telemetry returned after presenting a 3D PBR + 2D HUD frame onto a window surface.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SurfacePresentInfo {
    pub width: u32,
    pub height: u32,
    pub draw_count: usize,
    pub hud_composited: bool,
    pub backend_name: String,
    pub adapter_name: String,
}

struct CachedPipe {
    key: String,
    fmt: TextureFormat,
    bgl: BindGroupLayout,
    pipe: RenderPipeline,
}

struct CachedDualPipe {
    shared_bgl: BindGroupLayout,
    mat_bgl: BindGroupLayout,
    pipe: RenderPipeline,
}

struct CachedTex {
    w: u32,
    h: u32,
    tex: Texture,
    view: TextureView,
}

struct CachedBankTex {
    blake3: [u8; 32],
    albedo_view: TextureView,
    normal_view: TextureView,
    orm_view: TextureView,
}

struct CachedEnvHdri {
    blake3: [u8; 32],
    view: TextureView,
}

struct FallbackAssetTextures {
    white_srgb: TextureView,
    flat_normal: TextureView,
    white_orm: TextureView,
    black_emissive: TextureView,
}

struct PipeSpec<'a> {
    label: &'a str,
    wgsl: &'a str,
    vs: &'a str,
    fs: Option<&'a str>,
    entries: &'a [BindGroupLayoutEntry],
    fmt: Option<TextureFormat>,
    depth_format: Option<TextureFormat>,
    depth_write: bool,
    depth_compare: CompareFunction,
    depth_bias: DepthBiasState,
    cull_mode: Option<Face>,
    blend: Option<BlendState>,
    key: String,
}

/// Interactive window swapchain & offscreen commercial 3D+HUD GPU compositor backed by `wgpu`.
pub struct WindowSurfaceBackend {
    device: Device,
    queue: Queue,
    surface: Option<Surface<'static>>,
    surface_config: Option<SurfaceConfiguration>,
    target_format: TextureFormat,
    width: u32,
    height: u32,
    adapter_name: String,
    backend_name: String,
    depth_view: TextureView,
    moon_shadow_array_view: TextureView,
    moon_shadow_layer_views: [TextureView; MOON_CASCADE_COUNT],
    local_shadow_array_view: TextureView,
    local_shadow_layer_views: [TextureView; LOCAL_SHADOW_COUNT],
    shadow_sampler: Sampler,
    albedo_sampler: Sampler,
    hud_sampler: Sampler,
    fallback_tex: FallbackAssetTextures,
    bank_cache: Option<CachedBankTex>,
    env_cache: Option<CachedEnvHdri>,
    fallback_env: Arc<EnvHdriMap>,
    mesh_cache: BTreeMap<[u8; 32], (u32, Buffer)>,
    asset_tex_cache: BTreeMap<[u8; 32], TextureView>,
    hud_cache: Option<CachedTex>,
    frame_cache: Option<CachedTex>,
    hdr_cache: Option<CachedTex>,
    gtao_raw_cache: Option<CachedTex>,
    gtao_blur_cache: Option<CachedTex>,
    bloom_cache: Vec<CachedTex>,
    ldr_aa_cache: Option<CachedTex>,
    pbr_pipe: Option<CachedPipe>,
    shadow_pipe: CachedPipe,
    shadow_alpha_pipe: CachedPipe,
    depth_pre_pipe: CachedPipe,
    depth_pre_alpha_pipe: CachedPipe,
    gtao_pipe: CachedPipe,
    gtao_blur_pipe: CachedPipe,
    sky_pipe: CachedPipe,
    hdr_pbr_pipe: CachedDualPipe,
    hdr_asset_pipe: CachedDualPipe,
    hdr_asset_ds_pipe: CachedDualPipe,
    weather_decal_pipe: CachedPipe,
    decal_pipe: CachedPipe,
    halo_pipe: CachedPipe,
    particle_pipe: CachedPipe,
    bloom_pipe: CachedPipe,
    bloom_up_pipe: CachedPipe,
    tm_pipe: Option<CachedPipe>,
    fxaa_pipe: Option<CachedPipe>,
    hud_pipe: Option<CachedPipe>,
    blit_pipe: Option<CachedPipe>,
}

impl std::fmt::Debug for WindowSurfaceBackend {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("WindowSurfaceBackend")
            .field("adapter", &self.adapter_name)
            .field("backend", &self.backend_name)
            .field("format", &self.target_format)
            .field("size", &(self.width, self.height))
            .field("has_surface", &self.surface.is_some())
            .field("cached_meshes", &self.mesh_cache.len())
            .field("cached_asset_textures", &self.asset_tex_cache.len())
            .finish()
    }
}

fn select_non_srgb_format(formats: &[TextureFormat]) -> Result<TextureFormat, RhiError> {
    for pref in [TextureFormat::Bgra8Unorm, TextureFormat::Rgba8Unorm] {
        if formats.contains(&pref) {
            return Ok(pref);
        }
    }
    formats
        .iter()
        .copied()
        .find(|f| *f == f.remove_srgb_suffix())
        .or_else(|| formats.first().copied())
        .ok_or_else(|| RhiError::Backend("surface reports no supported pixel formats".to_owned()))
}

fn tex_2d(device: &Device, label: &str, w: u32, h: u32, format: TextureFormat, usage: TextureUsages) -> (Texture, TextureView) {
    let tex = device.create_texture(&TextureDescriptor {
        label: Some(label),
        size: Extent3d { width: w.max(1), height: h.max(1), depth_or_array_layers: 1 },
        mip_level_count: 1, sample_count: 1, dimension: TextureDimension::D2,
        format, usage, view_formats: &[], texture_binding_view_dimension: None,
    });
    let view = tex.create_view(&TextureViewDescriptor::default());
    (tex, view)
}

fn bgl(binding: u32, visibility: ShaderStages, ty: BindingType) -> BindGroupLayoutEntry {
    BindGroupLayoutEntry { binding, visibility, ty, count: None }
}

fn build_pipe(device: &Device, spec: PipeSpec<'_>) -> CachedPipe {
    let module = device.create_shader_module(ShaderModuleDescriptor {
        label: Some(spec.label),
        source: ShaderSource::Wgsl(spec.wgsl.into()),
    });
    let bgl = device.create_bind_group_layout(&BindGroupLayoutDescriptor { label: Some(spec.label), entries: spec.entries });
    let layout = device.create_pipeline_layout(&PipelineLayoutDescriptor {
        label: Some(spec.label), bind_group_layouts: &[Some(&bgl)], immediate_size: 0,
    });
    let targets_arr;
    let fragment = match (spec.fs, spec.fmt) {
        (Some(fs), Some(fmt)) => {
            targets_arr = [Some(ColorTargetState { format: fmt, blend: spec.blend, write_mask: ColorWrites::ALL })];
            Some(FragmentState {
                module: &module, entry_point: Some(fs), compilation_options: PipelineCompilationOptions::default(),
                targets: &targets_arr,
            })
        }
        (Some(fs), None) => Some(FragmentState {
            module: &module, entry_point: Some(fs), compilation_options: PipelineCompilationOptions::default(),
            targets: &[],
        }),
        _ => None,
    };
    let pipe = device.create_render_pipeline(&RenderPipelineDescriptor {
        label: Some(spec.label),
        layout: Some(&layout),
        vertex: VertexState { module: &module, entry_point: Some(spec.vs), buffers: &[], compilation_options: PipelineCompilationOptions::default() },
        primitive: PrimitiveState { front_face: FrontFace::Ccw, cull_mode: spec.cull_mode, ..Default::default() },
        depth_stencil: spec.depth_format.map(|df| DepthStencilState {
            format: df, depth_write_enabled: Some(spec.depth_write),
            depth_compare: Some(spec.depth_compare), stencil: StencilState::default(), bias: spec.depth_bias,
        }),
        multisample: MultisampleState::default(),
        fragment,
        multiview_mask: None,
        cache: None,
    });
    CachedPipe { key: spec.key, fmt: spec.fmt.unwrap_or(TextureFormat::Depth32Float), bgl, pipe }
}

#[allow(clippy::too_many_arguments)]
fn build_dual_pipe(
    device: &Device, label: &str, wgsl: &str, vs: &str, fs: &str,
    shared_bgl: BindGroupLayout, mat_entries: &[BindGroupLayoutEntry],
    cull_mode: Option<Face>, depth_write: bool, depth_compare: CompareFunction,
) -> CachedDualPipe {
    let module = device.create_shader_module(ShaderModuleDescriptor {
        label: Some(label),
        source: ShaderSource::Wgsl(wgsl.into()),
    });
    let mat_bgl = device.create_bind_group_layout(&BindGroupLayoutDescriptor { label: Some(label), entries: mat_entries });
    let layout = device.create_pipeline_layout(&PipelineLayoutDescriptor {
        label: Some(label), bind_group_layouts: &[Some(&shared_bgl), Some(&mat_bgl)], immediate_size: 0,
    });
    let targets = [Some(ColorTargetState { format: TextureFormat::Rgba16Float, blend: None, write_mask: ColorWrites::ALL })];
    let pipe = device.create_render_pipeline(&RenderPipelineDescriptor {
        label: Some(label),
        layout: Some(&layout),
        vertex: VertexState { module: &module, entry_point: Some(vs), buffers: &[], compilation_options: PipelineCompilationOptions::default() },
        primitive: PrimitiveState { front_face: FrontFace::Ccw, cull_mode, ..Default::default() },
        depth_stencil: Some(DepthStencilState {
            format: TextureFormat::Depth32Float, depth_write_enabled: Some(depth_write),
            depth_compare: Some(depth_compare), stencil: StencilState::default(), bias: Default::default(),
        }),
        multisample: MultisampleState::default(),
        fragment: Some(FragmentState {
            module: &module, entry_point: Some(fs), compilation_options: PipelineCompilationOptions::default(),
            targets: &targets,
        }),
        multiview_mask: None,
        cache: None,
    });
    CachedDualPipe { shared_bgl, mat_bgl, pipe }
}

fn build_pbr_pipe(device: &Device, shaders: &CompiledShaderPair, fmt: TextureFormat) -> CachedPipe {
    let ubo = BindingType::Buffer { ty: BufferBindingType::Uniform, has_dynamic_offset: false, min_binding_size: None };
    let ssbo = BindingType::Buffer { ty: BufferBindingType::Storage { read_only: true }, has_dynamic_offset: false, min_binding_size: None };
    let tex_arr = BindingType::Texture { sample_type: TextureSampleType::Float { filterable: true }, view_dimension: TextureViewDimension::D2Array, multisampled: false };
    let smp = BindingType::Sampler(SamplerBindingType::Filtering);
    build_pipe(device, PipeSpec {
        label: "nomos_surface_pbr", wgsl: &shaders.wgsl_source, vs: "vs_main", fs: Some("fs_main"),
        fmt: Some(fmt), depth_format: Some(TextureFormat::Depth32Float), depth_write: true, depth_compare: CompareFunction::Less,
        depth_bias: Default::default(), cull_mode: Some(Face::Back), blend: None,
        key: shaders.source_blake3.clone(),
        entries: &[
            bgl(0, ShaderStages::VERTEX_FRAGMENT, ubo), bgl(1, ShaderStages::VERTEX_FRAGMENT, ubo),
            bgl(2, ShaderStages::VERTEX, ssbo), bgl(3, ShaderStages::FRAGMENT, tex_arr), bgl(4, ShaderStages::FRAGMENT, smp),
            bgl(5, ShaderStages::FRAGMENT, tex_arr), bgl(6, ShaderStages::FRAGMENT, tex_arr),
        ],
    })
}

#[allow(clippy::too_many_arguments)]
fn build_quad_pipe(device: &Device, label: &str, wgsl: &str, vs: &str, fs: &str, fmt: TextureFormat, blend: Option<BlendState>, entries: &[BindGroupLayoutEntry]) -> CachedPipe {
    build_pipe(device, PipeSpec {
        label, wgsl, vs, fs: Some(fs), fmt: Some(fmt), depth_format: None, depth_write: false,
        depth_compare: CompareFunction::Always, depth_bias: Default::default(), cull_mode: None, blend, key: String::new(), entries,
    })
}

fn build_hud_pipe(device: &Device, fmt: TextureFormat) -> CachedPipe {
    let tex = BindingType::Texture { sample_type: TextureSampleType::Float { filterable: true }, view_dimension: TextureViewDimension::D2, multisampled: false };
    let smp = BindingType::Sampler(SamplerBindingType::Filtering);
    build_quad_pipe(device, "nomos_surface_hud", HUD_COMPOSITE_WGSL, "vs_hud", "fs_hud", fmt, Some(BlendState::ALPHA_BLENDING), &[
        bgl(0, ShaderStages::FRAGMENT, tex), bgl(1, ShaderStages::FRAGMENT, smp),
    ])
}

fn build_blit_pipe(device: &Device, fmt: TextureFormat) -> CachedPipe {
    let tex = BindingType::Texture { sample_type: TextureSampleType::Float { filterable: true }, view_dimension: TextureViewDimension::D2, multisampled: false };
    let smp = BindingType::Sampler(SamplerBindingType::Filtering);
    build_quad_pipe(device, "nomos_surface_blit", HUD_COMPOSITE_WGSL, "vs_hud", "fs_hud", fmt, None, &[
        bgl(0, ShaderStages::FRAGMENT, tex), bgl(1, ShaderStages::FRAGMENT, smp),
    ])
}

fn build_tm_pipe(device: &Device, fmt: TextureFormat) -> CachedPipe {
    let ubo = BindingType::Buffer { ty: BufferBindingType::Uniform, has_dynamic_offset: false, min_binding_size: None };
    let tex = BindingType::Texture { sample_type: TextureSampleType::Float { filterable: true }, view_dimension: TextureViewDimension::D2, multisampled: false };
    let smp = BindingType::Sampler(SamplerBindingType::Filtering);
    build_quad_pipe(device, "nomos_surface_tm", POST_TONEMAP_WGSL, "vs_tm", "fs_tm", fmt, None, &[
        bgl(0, ShaderStages::FRAGMENT, tex), bgl(1, ShaderStages::FRAGMENT, tex),
        bgl(2, ShaderStages::FRAGMENT, smp), bgl(3, ShaderStages::FRAGMENT, ubo),
    ])
}

fn build_fxaa_pipe(device: &Device, fmt: TextureFormat) -> CachedPipe {
    let ubo = BindingType::Buffer { ty: BufferBindingType::Uniform, has_dynamic_offset: false, min_binding_size: None };
    let tex = BindingType::Texture { sample_type: TextureSampleType::Float { filterable: true }, view_dimension: TextureViewDimension::D2, multisampled: false };
    let smp = BindingType::Sampler(SamplerBindingType::Filtering);
    build_quad_pipe(device, "nomos_surface_fxaa", FXAA_WGSL, "vs_fxaa", "fs_fxaa", fmt, None, &[
        bgl(0, ShaderStages::FRAGMENT, tex), bgl(1, ShaderStages::FRAGMENT, smp),
        bgl(2, ShaderStages::FRAGMENT, ubo),
    ])
}

fn upload_1x1(device: &Device, queue: &Queue, label: &str, format: TextureFormat, rgba: [u8; 4]) -> TextureView {
    let (tex, view) = tex_2d(device, label, 1, 1, format, TextureUsages::TEXTURE_BINDING | TextureUsages::COPY_DST);
    queue.write_texture(
        TexelCopyTextureInfo { texture: &tex, mip_level: 0, origin: Origin3d::ZERO, aspect: TextureAspect::All },
        &rgba,
        TexelCopyBufferLayout { offset: 0, bytes_per_row: Some(4), rows_per_image: Some(1) },
        Extent3d { width: 1, height: 1, depth_or_array_layers: 1 },
    );
    view
}

fn generate_rgba8_mips(src: &[u8], w: u32, h: u32, srgb: bool, boost_alpha: bool) -> Vec<(u32, u32, Vec<u8>)> {
    let mut levels = vec![(w, h, src.to_vec())];
    let (mut cw, mut ch) = (w, h);
    while (cw > 1 || ch > 1) && levels.len() < 7 {
        let nw = (cw / 2).max(1);
        let nh = (ch / 2).max(1);
        let prev = &levels.last().expect("level").2;
        let mut out = vec![0_u8; (nw * nh * 4) as usize];
        for dy in 0..nh {
            for dx in 0..nw {
                let mut acc = [0.0_f32; 4];
                for oy in 0..2_u32 {
                    let sy = (dy * 2 + oy).min(ch - 1);
                    for ox in 0..2_u32 {
                        let sx = (dx * 2 + ox).min(cw - 1);
                        let i = ((sy * cw + sx) * 4) as usize;
                        if srgb {
                            for c in 0..3 {
                                let v = f32::from(prev[i + c]) / 255.0;
                                acc[c] += v * v;
                            }
                        } else {
                            for c in 0..3 {
                                acc[c] += f32::from(prev[i + c]) / 255.0;
                            }
                        }
                        acc[3] += f32::from(prev[i + 3]) / 255.0;
                    }
                }
                let o = ((dy * nw + dx) * 4) as usize;
                for c in 0..3 {
                    let avg = acc[c] * 0.25;
                    let v = if srgb { avg.sqrt() } else { avg };
                    out[o + c] = (v.clamp(0.0, 1.0) * 255.0 + 0.5) as u8;
                }
                let mut a = acc[3] * 0.25;
                if boost_alpha {
                    a = (a * 1.15).min(1.0);
                }
                out[o + 3] = (a.clamp(0.0, 1.0) * 255.0 + 0.5) as u8;
            }
        }
        levels.push((nw, nh, out));
        cw = nw;
        ch = nh;
    }
    levels
}

fn upload_embedded_texture(device: &Device, queue: &Queue, img: &EmbeddedTextureRgba8, boost_alpha: bool) -> TextureView {
    let format = if img.srgb { TextureFormat::Rgba8UnormSrgb } else { TextureFormat::Rgba8Unorm };
    let levels = generate_rgba8_mips(&img.rgba8, img.width, img.height, img.srgb, boost_alpha);
    let tex = device.create_texture(&TextureDescriptor {
        label: Some("nomos_asset_tex"),
        size: Extent3d { width: img.width.max(1), height: img.height.max(1), depth_or_array_layers: 1 },
        mip_level_count: levels.len() as u32, sample_count: 1, dimension: TextureDimension::D2,
        format, usage: TextureUsages::TEXTURE_BINDING | TextureUsages::COPY_DST,
        view_formats: &[], texture_binding_view_dimension: None,
    });
    for (mip_idx, (mw, mh, data)) in levels.iter().enumerate() {
        queue.write_texture(
            TexelCopyTextureInfo { texture: &tex, mip_level: mip_idx as u32, origin: Origin3d::ZERO, aspect: TextureAspect::All },
            data,
            TexelCopyBufferLayout { offset: 0, bytes_per_row: Some(mw * 4), rows_per_image: Some(*mh) },
            Extent3d { width: *mw, height: *mh, depth_or_array_layers: 1 },
        );
    }
    tex.create_view(&TextureViewDescriptor::default())
}

fn upload_env_hdri(device: &Device, queue: &Queue, env: &EnvHdriMap) -> TextureView {
    let mip_count = (env.mips.len() as u32).clamp(1, ENV_HDRI_MIP_COUNT);
    let tex = device.create_texture(&TextureDescriptor {
        label: Some("nomos_env_hdri"),
        size: Extent3d { width: env.width.max(1), height: env.height.max(1), depth_or_array_layers: 1 },
        mip_level_count: mip_count, sample_count: 1, dimension: TextureDimension::D2,
        format: TextureFormat::Rgba16Float, usage: TextureUsages::TEXTURE_BINDING | TextureUsages::COPY_DST,
        view_formats: &[], texture_binding_view_dimension: None,
    });
    for (mip_idx, lvl) in env.mips.iter().take(mip_count as usize).enumerate() {
        queue.write_texture(
            TexelCopyTextureInfo { texture: &tex, mip_level: mip_idx as u32, origin: Origin3d::ZERO, aspect: TextureAspect::All },
            &lvl.rgba16f_bytes,
            TexelCopyBufferLayout { offset: 0, bytes_per_row: Some(lvl.width * 8), rows_per_image: Some(lvl.height) },
            Extent3d { width: lvl.width, height: lvl.height, depth_or_array_layers: 1 },
        );
    }
    tex.create_view(&TextureViewDescriptor::default())
}

fn upload_bank_mip_arrays(device: &Device, queue: &Queue, bank: &PbrMaterialBank) -> (TextureView, TextureView, TextureView) {
    let mips = bank.build_mip_chains();
    let mip_count = mips.levels.len() as u32;
    let base_size = mips.levels[0].size;
    let upload = |label: &str, pick: fn(&PbrMaterialBankMipLevel) -> &[u8]| -> TextureView {
        let tex = device.create_texture(&TextureDescriptor {
            label: Some(label),
            size: Extent3d { width: base_size, height: base_size, depth_or_array_layers: mips.layer_count },
            mip_level_count: mip_count, sample_count: 1, dimension: TextureDimension::D2,
            format: TextureFormat::Rgba8Unorm, usage: TextureUsages::TEXTURE_BINDING | TextureUsages::COPY_DST,
            view_formats: &[], texture_binding_view_dimension: Some(TextureViewDimension::D2Array),
        });
        for (mip_idx, lvl) in mips.levels.iter().enumerate() {
            queue.write_texture(
                TexelCopyTextureInfo { texture: &tex, mip_level: mip_idx as u32, origin: Origin3d::ZERO, aspect: TextureAspect::All },
                pick(lvl),
                TexelCopyBufferLayout { offset: 0, bytes_per_row: Some(lvl.size * 4), rows_per_image: Some(lvl.size) },
                Extent3d { width: lvl.size, height: lvl.size, depth_or_array_layers: mips.layer_count },
            );
        }
        tex.create_view(&TextureViewDescriptor { dimension: Some(TextureViewDimension::D2Array), ..Default::default() })
    };
    (
        upload("nomos_surf_albedo_arr", |l| &l.albedo_rgba8),
        upload("nomos_surf_normal_arr", |l| &l.normal_rgba8),
        upload("nomos_surf_orm_arr", |l| &l.orm_rgba8),
    )
}

fn upload_rgba8_cached<'a>(
    device: &Device, queue: &Queue, cache: &'a mut Option<CachedTex>, label: &str, w: u32, h: u32, rgba8: &[u8],
) -> Result<&'a TextureView, RhiError> {
    let expected = (w as usize).saturating_mul(h as usize).saturating_mul(4);
    if rgba8.len() != expected {
        return Err(RhiError::Validation(format!("{label} length mismatch: expected {expected}, got {}", rgba8.len())));
    }
    if cache.as_ref().is_none_or(|c| c.w != w || c.h != h) {
        let (tex, view) = tex_2d(device, label, w, h, TextureFormat::Rgba8Unorm, TextureUsages::TEXTURE_BINDING | TextureUsages::COPY_DST);
        *cache = Some(CachedTex { w, h, tex, view });
    }
    let entry = cache.as_ref().expect("cached tex");
    queue.write_texture(
        TexelCopyTextureInfo { texture: &entry.tex, mip_level: 0, origin: Origin3d::ZERO, aspect: TextureAspect::All },
        rgba8,
        TexelCopyBufferLayout { offset: 0, bytes_per_row: Some(w * 4), rows_per_image: Some(h) },
        Extent3d { width: w, height: h, depth_or_array_layers: 1 },
    );
    Ok(&entry.view)
}

fn compute_shadow_uniforms(snapshot: &SceneRenderSnapshot) -> ShadowUniforms {
    let sd = snapshot.frame_uniforms.sun_dir_intensity;
    let sun_dir = Vec3::new(sd[0], sd[1], sd[2]).normalize_or(Vec3::Y);
    let view = Mat4::from_cols_array_2d(&snapshot.view_matrix);
    let cam_fwd = -Vec3::new(view.x_axis.z, view.y_axis.z, view.z_axis.z).normalize_or(Vec3::NEG_Z);
    let cam_pos = Vec3::from_slice(&snapshot.frame_uniforms.camera_pos_rel[0..3]);
    let up = if sun_dir.cross(Vec3::Y).length_squared() > 1e-4 { Vec3::Y } else { Vec3::Z };

    let build_cascade = |dist_ahead: f32, half_ext: f32, y_min: f32, y_max: f32| -> [[f32; 4]; 4] {
        let mut center = cam_pos + cam_fwd * dist_ahead;
        center.y = center.y.clamp(y_min, y_max);
        let eye = center + sun_dir * 45.0;
        let lview = Mat4::look_at_rh(eye, center, up);
        let c_ls = lview.transform_point3(center);
        let texel_world = (half_ext * 2.0) / (SHADOW_MAP_SIZE as f32);
        let snap_x = (c_ls.x / texel_world).round() * texel_world;
        let snap_y = (c_ls.y / texel_world).round() * texel_world;
        let lproj = Mat4::orthographic_rh(
            snap_x - half_ext, snap_x + half_ext,
            snap_y - half_ext, snap_y + half_ext,
            1.0, 120.0,
        );
        (lproj * lview).to_cols_array_2d()
    };
    // Cascade 0: close hero zone (~9.3 mm/texel); Cascade 1: courtyard (~33.2 mm/texel).
    let moon_vp = [
        build_cascade(6.0, 9.5, -4.0, 2.5),
        build_cascade(18.0, 34.0, -10.0, 2.0),
    ];

    // Pick top 4 brightest dynamic point lights for real 512x512x4 Depth32Float local shadows.
    let pl_cnt = (snapshot.frame_uniforms.light_counts_flags[0] as usize).min(16);
    let mut candidates: Vec<(usize, f32)> = (0..pl_cnt)
        .filter_map(|i| {
            let pl = snapshot.frame_uniforms.point_lights[i];
            let rad = pl.pos_radius[3];
            let intensity = pl.color_intensity[3];
            let p = Vec3::from_slice(&pl.pos_radius[0..3]);
            // Prioritize bright close courtyard lanterns over distant faint markers.
            if intensity >= 3.5 && rad >= 5.0 {
                let score = intensity / (1.0 + p.length() * 0.04);
                Some((i, score))
            } else {
                None
            }
        })
        .collect();
    candidates.sort_by(|a, b| b.1.total_cmp(&a.1));

    let mut local_view_proj = [[[0.0_f32; 4]; 4]; LOCAL_SHADOW_COUNT];
    let mut local_light_indices = [u32::MAX; 4];
    let active_local = candidates.len().min(LOCAL_SHADOW_COUNT);
    for (slot, &(li, _)) in candidates.iter().take(active_local).enumerate() {
        let pl = snapshot.frame_uniforms.point_lights[li];
        let pos = Vec3::from_slice(&pl.pos_radius[0..3]);
        // Aim downward toward the lit ground pool; near plane 0.42m skips the lantern bulb itself.
        let target = pos + Vec3::new(0.0, -3.6, 0.25);
        let lv = Mat4::look_at_rh(pos, target, Vec3::Z);
        let lp = Mat4::perspective_rh(2.12_f32, 1.0, 0.42, pl.pos_radius[3].clamp(4.0, 20.0));
        local_view_proj[slot] = (lp * lv).to_cols_array_2d();
        local_light_indices[slot] = li as u32;
    }

    ShadowUniforms {
        moon_vp,
        shadow_params: [1.0 / (SHADOW_MAP_SIZE as f32), 0.00045, 0.0009, 1.0],
        local_view_proj,
        local_light_indices,
        local_light_params: [active_local as f32, 0.0011, 1.0 / (LOCAL_SHADOW_SIZE as f32), 0.0],
    }
}

impl WindowSurfaceBackend {
    fn init_from_instance(instance: Instance, surface: Option<Surface<'static>>, width: u32, height: u32) -> Result<Self, RhiError> {
        let (w, h) = (width.max(1), height.max(1));
        let adapter = pollster::block_on(instance.request_adapter(&RequestAdapterOptions {
            power_preference: PowerPreference::HighPerformance, compatible_surface: surface.as_ref(),
            force_fallback_adapter: false, apply_limit_buckets: false,
        })).map_err(|e| RhiError::Backend(format!("wgpu request_adapter failed: {e}")))?;

        let info = adapter.get_info();
        let (device, queue) = pollster::block_on(adapter.request_device(&DeviceDescriptor::default()))
            .map_err(|e| RhiError::Backend(format!("wgpu request_device failed: {e}")))?;

        let (target_format, surface_config) = if let Some(surf) = surface.as_ref() {
            let format = select_non_srgb_format(&surf.get_capabilities(&adapter).formats)?;
            let cfg = SurfaceConfiguration {
                usage: TextureUsages::RENDER_ATTACHMENT, format, color_space: SurfaceColorSpace::Auto,
                width: w, height: h, present_mode: PresentMode::AutoVsync,
                desired_maximum_frame_latency: 2, alpha_mode: CompositeAlphaMode::Auto, view_formats: vec![],
            };
            surf.configure(&device, &cfg);
            (format, Some(cfg))
        } else {
            (TextureFormat::Rgba8Unorm, None)
        };

        let depth_view = tex_2d(&device, "nomos_surface_depth", w, h, TextureFormat::Depth32Float, TextureUsages::RENDER_ATTACHMENT | TextureUsages::TEXTURE_BINDING).1;
        let moon_shadow_tex = device.create_texture(&TextureDescriptor {
            label: Some("nomos_moon_shadow_arr"),
            size: Extent3d { width: SHADOW_MAP_SIZE, height: SHADOW_MAP_SIZE, depth_or_array_layers: MOON_CASCADE_COUNT as u32 },
            mip_level_count: 1, sample_count: 1, dimension: TextureDimension::D2,
            format: TextureFormat::Depth32Float,
            usage: TextureUsages::RENDER_ATTACHMENT | TextureUsages::TEXTURE_BINDING,
            view_formats: &[], texture_binding_view_dimension: Some(TextureViewDimension::D2Array),
        });
        let moon_shadow_array_view = moon_shadow_tex.create_view(&TextureViewDescriptor {
            dimension: Some(TextureViewDimension::D2Array), ..Default::default()
        });
        let moon_shadow_layer_views = std::array::from_fn(|i| {
            moon_shadow_tex.create_view(&TextureViewDescriptor {
                dimension: Some(TextureViewDimension::D2),
                base_array_layer: i as u32,
                array_layer_count: Some(1),
                ..Default::default()
            })
        });

        let local_shadow_tex = device.create_texture(&TextureDescriptor {
            label: Some("nomos_local_shadow_arr"),
            size: Extent3d { width: LOCAL_SHADOW_SIZE, height: LOCAL_SHADOW_SIZE, depth_or_array_layers: LOCAL_SHADOW_COUNT as u32 },
            mip_level_count: 1, sample_count: 1, dimension: TextureDimension::D2,
            format: TextureFormat::Depth32Float,
            usage: TextureUsages::RENDER_ATTACHMENT | TextureUsages::TEXTURE_BINDING,
            view_formats: &[], texture_binding_view_dimension: Some(TextureViewDimension::D2Array),
        });
        let local_shadow_array_view = local_shadow_tex.create_view(&TextureViewDescriptor {
            dimension: Some(TextureViewDimension::D2Array), ..Default::default()
        });
        let local_shadow_layer_views = std::array::from_fn(|i| {
            local_shadow_tex.create_view(&TextureViewDescriptor {
                dimension: Some(TextureViewDimension::D2),
                base_array_layer: i as u32,
                array_layer_count: Some(1),
                ..Default::default()
            })
        });

        let shadow_sampler = device.create_sampler(&SamplerDescriptor {
            label: Some("nomos_shadow_smp"),
            address_mode_u: AddressMode::ClampToEdge, address_mode_v: AddressMode::ClampToEdge,
            mag_filter: FilterMode::Linear, min_filter: FilterMode::Linear,
            compare: Some(CompareFunction::LessEqual), ..Default::default()
        });
        let albedo_sampler = device.create_sampler(&SamplerDescriptor {
            label: Some("nomos_albedo_smp"),
            address_mode_u: AddressMode::Repeat, address_mode_v: AddressMode::Repeat,
            mag_filter: FilterMode::Linear, min_filter: FilterMode::Linear,
            mipmap_filter: MipmapFilterMode::Linear, anisotropy_clamp: 16, ..Default::default()
        });
        let hud_sampler = device.create_sampler(&SamplerDescriptor {
            label: Some("nomos_hud_smp"),
            address_mode_u: AddressMode::ClampToEdge, address_mode_v: AddressMode::ClampToEdge,
            mag_filter: FilterMode::Linear, min_filter: FilterMode::Linear,
            mipmap_filter: MipmapFilterMode::Linear, ..Default::default()
        });

        let fallback_tex = FallbackAssetTextures {
            white_srgb: upload_1x1(&device, &queue, "fb_white_srgb", TextureFormat::Rgba8UnormSrgb, [255, 255, 255, 255]),
            flat_normal: upload_1x1(&device, &queue, "fb_flat_nrm", TextureFormat::Rgba8Unorm, [128, 128, 255, 255]),
            white_orm: upload_1x1(&device, &queue, "fb_white_orm", TextureFormat::Rgba8Unorm, [255, 255, 255, 0]),
            black_emissive: upload_1x1(&device, &queue, "fb_black_em", TextureFormat::Rgba8UnormSrgb, [0, 0, 0, 255]),
        };

        let ubo = BindingType::Buffer { ty: BufferBindingType::Uniform, has_dynamic_offset: false, min_binding_size: None };
        let ssbo = BindingType::Buffer { ty: BufferBindingType::Storage { read_only: true }, has_dynamic_offset: false, min_binding_size: None };
        let tex_arr = BindingType::Texture { sample_type: TextureSampleType::Float { filterable: true }, view_dimension: TextureViewDimension::D2Array, multisampled: false };
        let tex_2d_t = BindingType::Texture { sample_type: TextureSampleType::Float { filterable: true }, view_dimension: TextureViewDimension::D2, multisampled: false };
        let tex_depth = BindingType::Texture { sample_type: TextureSampleType::Depth, view_dimension: TextureViewDimension::D2, multisampled: false };
        let tex_depth_arr = BindingType::Texture { sample_type: TextureSampleType::Depth, view_dimension: TextureViewDimension::D2Array, multisampled: false };
        let smp_f = BindingType::Sampler(SamplerBindingType::Filtering);
        let smp_c = BindingType::Sampler(SamplerBindingType::Comparison);

        let shadow_pipe = build_pipe(&device, PipeSpec {
            label: "nomos_shadow_pipe", wgsl: SHADOW_WGSL, vs: "vs_shadow", fs: None, fmt: None,
            depth_format: Some(TextureFormat::Depth32Float), depth_write: true, depth_compare: CompareFunction::Less,
            depth_bias: DepthBiasState { constant: 2, slope_scale: 2.0, clamp: 0.0 },
            cull_mode: Some(Face::Back), blend: None, key: String::new(),
            entries: &[bgl(0, ShaderStages::VERTEX, ubo), bgl(1, ShaderStages::VERTEX, ubo), bgl(2, ShaderStages::VERTEX, ssbo)],
        });
        let shadow_alpha_pipe = build_pipe(&device, PipeSpec {
            label: "nomos_shadow_alpha_depth", wgsl: SHADOW_ALPHA_WGSL, vs: "vs_shadow_a", fs: Some("fs_shadow_a"), fmt: None,
            depth_format: Some(TextureFormat::Depth32Float), depth_write: true, depth_compare: CompareFunction::Less,
            depth_bias: DepthBiasState { constant: 2, slope_scale: 2.0, clamp: 0.0 },
            cull_mode: None, blend: None, key: String::new(),
            entries: &[
                bgl(0, ShaderStages::VERTEX, ubo), bgl(1, ShaderStages::VERTEX_FRAGMENT, ubo),
                bgl(2, ShaderStages::VERTEX, ssbo), bgl(3, ShaderStages::FRAGMENT, ubo),
                bgl(4, ShaderStages::FRAGMENT, tex_2d_t), bgl(5, ShaderStages::FRAGMENT, smp_f),
            ],
        });
        let depth_pre_pipe = build_pipe(&device, PipeSpec {
            label: "nomos_depth_pre_pipe", wgsl: SHADOW_WGSL, vs: "vs_shadow", fs: None, fmt: None,
            depth_format: Some(TextureFormat::Depth32Float), depth_write: true, depth_compare: CompareFunction::Less,
            depth_bias: Default::default(), cull_mode: Some(Face::Back), blend: None, key: String::new(),
            entries: &[bgl(0, ShaderStages::VERTEX, ubo), bgl(1, ShaderStages::VERTEX, ubo), bgl(2, ShaderStages::VERTEX, ssbo)],
        });
        let depth_pre_alpha_pipe = build_pipe(&device, PipeSpec {
            label: "nomos_depth_pre_alpha_pipe",
            wgsl: SHADOW_ALPHA_WGSL,
            vs: "vs_shadow_a", fs: Some("fs_shadow_a"), fmt: None,
            depth_format: Some(TextureFormat::Depth32Float), depth_write: true, depth_compare: CompareFunction::Less,
            depth_bias: Default::default(), cull_mode: None, blend: None, key: String::new(),
            entries: &[
                bgl(0, ShaderStages::VERTEX, ubo), bgl(1, ShaderStages::VERTEX_FRAGMENT, ubo),
                bgl(2, ShaderStages::VERTEX, ssbo), bgl(3, ShaderStages::FRAGMENT, ubo),
                bgl(4, ShaderStages::FRAGMENT, tex_2d_t), bgl(5, ShaderStages::FRAGMENT, smp_f),
            ],
        });

        let gtao_pipe = build_quad_pipe(&device, "nomos_gtao_pipe", GTAO_WGSL, "vs_ao", "fs_gtao", TextureFormat::Rgba8Unorm, None, &[
            bgl(0, ShaderStages::FRAGMENT, ubo),
            bgl(1, ShaderStages::FRAGMENT, tex_depth),
        ]);
        let gtao_blur_pipe = build_quad_pipe(&device, "nomos_gtao_blur_pipe", GTAO_BLUR_WGSL, "vs_blur", "fs_blur", TextureFormat::Rgba8Unorm, None, &[
            bgl(0, ShaderStages::FRAGMENT, tex_2d_t),
            bgl(1, ShaderStages::FRAGMENT, tex_depth),
            bgl(2, ShaderStages::FRAGMENT, smp_f),
            bgl(3, ShaderStages::FRAGMENT, ubo),
        ]);

        let sky_pipe = build_quad_pipe(&device, "nomos_sky_pipe", SKY_DOME_WGSL, "vs_sky", "fs_sky", TextureFormat::Rgba16Float, None, &[
            bgl(0, ShaderStages::FRAGMENT, ubo),
            bgl(1, ShaderStages::FRAGMENT, tex_2d_t),
            bgl(2, ShaderStages::FRAGMENT, smp_f),
        ]);

        let shared_bgl = device.create_bind_group_layout(&BindGroupLayoutDescriptor {
            label: Some("nomos_hdr_shared_bgl"),
            entries: &[
                bgl(0, ShaderStages::VERTEX_FRAGMENT, ubo),
                bgl(1, ShaderStages::FRAGMENT, ubo),
                bgl(2, ShaderStages::FRAGMENT, tex_depth_arr),
                bgl(3, ShaderStages::FRAGMENT, smp_c),
                bgl(4, ShaderStages::FRAGMENT, tex_depth_arr),
                bgl(5, ShaderStages::FRAGMENT, tex_2d_t),
                bgl(6, ShaderStages::FRAGMENT, tex_2d_t),
                bgl(7, ShaderStages::FRAGMENT, smp_f),
                bgl(8, ShaderStages::FRAGMENT, smp_f),
            ],
        });
        let hdr_bank_wgsl = format!("{SHARED_PBR_HEADER_WGSL}\n{SURFACE_PBR_HDR_BODY_WGSL}");
        let hdr_pbr_pipe = build_dual_pipe(
            &device, "nomos_hdr_pbr_pipe", &hdr_bank_wgsl, "vs_hdr", "fs_hdr",
            shared_bgl.clone(),
            &[
                bgl(0, ShaderStages::VERTEX_FRAGMENT, ubo),
                bgl(1, ShaderStages::VERTEX, ssbo),
                bgl(2, ShaderStages::FRAGMENT, tex_arr),
                bgl(3, ShaderStages::FRAGMENT, tex_arr),
                bgl(4, ShaderStages::FRAGMENT, tex_arr),
            ],
            Some(Face::Back), true, CompareFunction::LessEqual,
        );
        let hdr_asset_wgsl = format!("{SHARED_PBR_HEADER_WGSL}\n{SURFACE_ASSET_PBR_HDR_BODY_WGSL}");
        let asset_mat_entries = [
            bgl(0, ShaderStages::VERTEX_FRAGMENT, ubo),
            bgl(1, ShaderStages::FRAGMENT, ubo),
            bgl(2, ShaderStages::VERTEX, ssbo),
            bgl(3, ShaderStages::FRAGMENT, tex_2d_t),
            bgl(4, ShaderStages::FRAGMENT, tex_2d_t),
            bgl(5, ShaderStages::FRAGMENT, tex_2d_t),
            bgl(6, ShaderStages::FRAGMENT, tex_2d_t),
        ];
        let hdr_asset_pipe = build_dual_pipe(
            &device, "nomos_hdr_asset_pipe", &hdr_asset_wgsl, "vs_asset", "fs_asset",
            shared_bgl.clone(), &asset_mat_entries, Some(Face::Back), true, CompareFunction::LessEqual,
        );
        let hdr_asset_ds_pipe = build_dual_pipe(
            &device, "nomos_hdr_asset_ds_pipe", &hdr_asset_wgsl, "vs_asset", "fs_asset",
            shared_bgl, &asset_mat_entries, None, true, CompareFunction::LessEqual,
        );

        let weather_decal_pipe = build_pipe(&device, PipeSpec {
            label: "nomos_weather_decal_pipe", wgsl: WEATHER_DECAL_WGSL, vs: "vs_wdecal", fs: Some("fs_wdecal"),
            fmt: Some(TextureFormat::Rgba16Float), depth_format: Some(TextureFormat::Depth32Float),
            depth_write: false, depth_compare: CompareFunction::LessEqual, depth_bias: Default::default(),
            cull_mode: None, blend: Some(BlendState::ALPHA_BLENDING), key: String::new(),
            entries: &[bgl(0, ShaderStages::VERTEX_FRAGMENT, ubo), bgl(1, ShaderStages::VERTEX_FRAGMENT, ubo), bgl(2, ShaderStages::VERTEX, ssbo)],
        });
        let decal_pipe = build_pipe(&device, PipeSpec {
            label: "nomos_decal_pipe", wgsl: TACTICAL_DECAL_WGSL, vs: "vs_decal", fs: Some("fs_decal"),
            fmt: Some(TextureFormat::Rgba16Float), depth_format: Some(TextureFormat::Depth32Float),
            depth_write: false, depth_compare: CompareFunction::LessEqual, depth_bias: Default::default(),
            cull_mode: None, blend: Some(BlendState::ALPHA_BLENDING), key: String::new(),
            entries: &[bgl(0, ShaderStages::VERTEX, ubo), bgl(1, ShaderStages::VERTEX, ubo), bgl(2, ShaderStages::VERTEX, ssbo)],
        });
        let additive = BlendState {
            color: BlendComponent { src_factor: BlendFactor::One, dst_factor: BlendFactor::One, operation: BlendOperation::Add },
            alpha: BlendComponent { src_factor: BlendFactor::One, dst_factor: BlendFactor::One, operation: BlendOperation::Add },
        };
        let halo_pipe = build_pipe(&device, PipeSpec {
            label: "nomos_halo_pipe", wgsl: HALO_SPRITE_WGSL, vs: "vs_halo", fs: Some("fs_halo"),
            fmt: Some(TextureFormat::Rgba16Float), depth_format: Some(TextureFormat::Depth32Float),
            depth_write: false, depth_compare: CompareFunction::LessEqual, depth_bias: Default::default(),
            cull_mode: None, blend: Some(additive), key: String::new(),
            entries: &[bgl(0, ShaderStages::VERTEX, ubo), bgl(1, ShaderStages::VERTEX, ssbo)],
        });
        let particle_pipe = build_pipe(&device, PipeSpec {
            label: "nomos_particle_pipe", wgsl: PARTICLE_WGSL, vs: "vs_part", fs: Some("fs_part"),
            fmt: Some(TextureFormat::Rgba16Float), depth_format: Some(TextureFormat::Depth32Float),
            depth_write: false, depth_compare: CompareFunction::LessEqual, depth_bias: Default::default(),
            cull_mode: None, blend: Some(additive), key: String::new(),
            entries: &[bgl(0, ShaderStages::VERTEX, ubo), bgl(1, ShaderStages::VERTEX, ssbo)],
        });
        let bloom_pipe = build_quad_pipe(&device, "nomos_bloom_pipe", BLOOM_WGSL, "vs_post", "fs_bloom", TextureFormat::Rgba16Float, None, &[
            bgl(0, ShaderStages::FRAGMENT, tex_2d_t), bgl(1, ShaderStages::FRAGMENT, smp_f), bgl(2, ShaderStages::FRAGMENT, ubo),
        ]);
        let bloom_up_pipe = build_quad_pipe(&device, "nomos_bloom_up_pipe", BLOOM_WGSL, "vs_post", "fs_bloom", TextureFormat::Rgba16Float, Some(additive), &[
            bgl(0, ShaderStages::FRAGMENT, tex_2d_t), bgl(1, ShaderStages::FRAGMENT, smp_f), bgl(2, ShaderStages::FRAGMENT, ubo),
        ]);

        let hud_pipe = Some(build_hud_pipe(&device, target_format));
        let blit_pipe = Some(build_blit_pipe(&device, target_format));
        let tm_pipe = Some(build_tm_pipe(&device, TextureFormat::Rgba8Unorm));
        let fxaa_pipe = Some(build_fxaa_pipe(&device, target_format));

        Ok(Self {
            device, queue, surface, surface_config, target_format, width: w, height: h,
            adapter_name: info.name, backend_name: format!("{:?}", info.backend),
            depth_view, moon_shadow_array_view, moon_shadow_layer_views, local_shadow_array_view, local_shadow_layer_views,
            shadow_sampler, albedo_sampler, hud_sampler, fallback_tex,
            bank_cache: None, env_cache: None, fallback_env: Arc::new(EnvHdriMap::fallback_night()),
            mesh_cache: BTreeMap::new(), asset_tex_cache: BTreeMap::new(),
            hud_cache: None, frame_cache: None, hdr_cache: None, gtao_raw_cache: None, gtao_blur_cache: None, bloom_cache: Vec::new(), ldr_aa_cache: None,
            pbr_pipe: None, shadow_pipe, shadow_alpha_pipe,
            depth_pre_pipe, depth_pre_alpha_pipe, gtao_pipe, gtao_blur_pipe,
            sky_pipe, hdr_pbr_pipe, hdr_asset_pipe, hdr_asset_ds_pipe,
            weather_decal_pipe, decal_pipe, halo_pipe, particle_pipe, bloom_pipe, bloom_up_pipe,
            tm_pipe, fxaa_pipe, hud_pipe, blit_pipe,
        })
    }

    pub fn new_for_surface(target: impl Into<SurfaceTarget<'static>>, width: u32, height: u32) -> Result<Self, RhiError> {
        let instance = Instance::default();
        let surface = instance.create_surface(target).map_err(|e| RhiError::Backend(format!("wgpu create_surface failed: {e}")))?;
        Self::init_from_instance(instance, Some(surface), width, height)
    }

    pub fn new_offscreen(width: u32, height: u32) -> Result<Self, RhiError> {
        Self::init_from_instance(Instance::default(), None, width, height)
    }

    pub fn adapter_name(&self) -> &str { &self.adapter_name }
    pub fn backend_name(&self) -> &str { &self.backend_name }
    pub fn size(&self) -> (u32, u32) { (self.width, self.height) }

    pub fn resize(&mut self, width: u32, height: u32) {
        let (w, h) = (width.max(1), height.max(1));
        self.width = w;
        self.height = h;
        if let (Some(s), Some(cfg)) = (self.surface.as_ref(), self.surface_config.as_mut()) {
            cfg.width = w;
            cfg.height = h;
            s.configure(&self.device, cfg);
        }
        self.depth_view = tex_2d(&self.device, "nomos_surface_depth", w, h, TextureFormat::Depth32Float, TextureUsages::RENDER_ATTACHMENT | TextureUsages::TEXTURE_BINDING).1;
    }

    fn ensure_hdr_gtao_and_bloom(&mut self, w: u32, h: u32) {
        if self.hdr_cache.as_ref().is_none_or(|c| c.w != w || c.h != h) {
            let (tex, view) = tex_2d(&self.device, "nomos_hdr_rt", w, h, TextureFormat::Rgba16Float, TextureUsages::RENDER_ATTACHMENT | TextureUsages::TEXTURE_BINDING);
            self.hdr_cache = Some(CachedTex { w, h, tex, view });
            let gw = (w / 2).max(1);
            let gh = (h / 2).max(1);
            let (gt, gv) = tex_2d(&self.device, "nomos_gtao_raw", gw, gh, TextureFormat::Rgba8Unorm, TextureUsages::RENDER_ATTACHMENT | TextureUsages::TEXTURE_BINDING);
            self.gtao_raw_cache = Some(CachedTex { w: gw, h: gh, tex: gt, view: gv });
            let (bt, bv) = tex_2d(&self.device, "nomos_gtao_blur", gw, gh, TextureFormat::Rgba8Unorm, TextureUsages::RENDER_ATTACHMENT | TextureUsages::TEXTURE_BINDING);
            self.gtao_blur_cache = Some(CachedTex { w: gw, h: gh, tex: bt, view: bv });
            self.bloom_cache.clear();
            let mut bw = (w / 2).max(1);
            let mut bh = (h / 2).max(1);
            for i in 0..BLOOM_LEVELS {
                let (btex, bview) = tex_2d(&self.device, &format!("nomos_bloom_{i}"), bw, bh, TextureFormat::Rgba16Float, TextureUsages::RENDER_ATTACHMENT | TextureUsages::TEXTURE_BINDING);
                self.bloom_cache.push(CachedTex { w: bw, h: bh, tex: btex, view: bview });
                bw = (bw / 2).max(1);
                bh = (bh / 2).max(1);
            }
            let (lt, lv) = tex_2d(&self.device, "nomos_ldr_aa_src", w, h, TextureFormat::Rgba8Unorm, TextureUsages::RENDER_ATTACHMENT | TextureUsages::TEXTURE_BINDING);
            self.ldr_aa_cache = Some(CachedTex { w, h, tex: lt, view: lv });
        }
    }

    fn ensure_asset_tex_cached(&mut self, img: &EmbeddedTextureRgba8, boost_alpha: bool) -> TextureView {
        if let Some(v) = self.asset_tex_cache.get(&img.blake3) {
            return v.clone();
        }
        let view = upload_embedded_texture(&self.device, &self.queue, img, boost_alpha);
        self.asset_tex_cache.insert(img.blake3, view.clone());
        view
    }

    fn ensure_mesh_cached(&mut self, key: [u8; 32], verts: &[VertexData]) -> (u32, Buffer) {
        if let Some((cnt, buf)) = self.mesh_cache.get(&key) {
            return (*cnt, buf.clone());
        }
        let cnt = verts.len() as u32;
        let buf = self.device.create_buffer_init(&BufferInitDescriptor {
            label: Some("nomos_resident_vbuf"),
            contents: bytemuck::cast_slice(verts),
            usage: BufferUsages::STORAGE,
        });
        self.mesh_cache.insert(key, (cnt, buf.clone()));
        (cnt, buf)
    }

    fn encode_hud_pass(&mut self, encoder: &mut CommandEncoder, color_view: &TextureView, fmt: TextureFormat, hud_rgba8: Option<(&[u8], u32, u32)>) -> Result<bool, RhiError> {
        let Some((hud_bytes, hud_w, hud_h)) = hud_rgba8.filter(|(_, w, h)| *w > 0 && *h > 0) else { return Ok(false); };
        if self.hud_pipe.as_ref().is_none_or(|c| c.fmt != fmt) {
            self.hud_pipe = Some(build_hud_pipe(&self.device, fmt));
        }
        let hud_view = upload_rgba8_cached(&self.device, &self.queue, &mut self.hud_cache, "nomos_hud", hud_w, hud_h, hud_bytes)?;
        let hud = self.hud_pipe.as_ref().expect("HUD cached");
        let hud_bg = self.device.create_bind_group(&BindGroupDescriptor {
            label: Some("nomos_hud_bg"), layout: &hud.bgl,
            entries: &[
                BindGroupEntry { binding: 0, resource: BindingResource::TextureView(hud_view) },
                BindGroupEntry { binding: 1, resource: BindingResource::Sampler(&self.hud_sampler) },
            ],
        });
        let mut hp = encoder.begin_render_pass(&RenderPassDescriptor {
            label: Some("nomos_surface_hud"),
            color_attachments: &[Some(RenderPassColorAttachment {
                view: color_view, depth_slice: None, resolve_target: None,
                ops: Operations { load: LoadOp::Load, store: StoreOp::Store },
            })],
            depth_stencil_attachment: None, timestamp_writes: None, occlusion_query_set: None, multiview_mask: None,
        });
        hp.set_pipeline(&hud.pipe);
        hp.set_bind_group(0, &hud_bg, &[]);
        hp.draw(0..3, 0..1);
        Ok(true)
    }

    #[allow(clippy::too_many_arguments)]
    fn encode_cinematic_night_and_hud(
        &mut self, encoder: &mut CommandEncoder, color_view: &TextureView, depth_override: Option<&TextureView>,
        target_w: u32, target_h: u32, fmt: TextureFormat, snapshot: &SceneRenderSnapshot, hud_rgba8: Option<(&[u8], u32, u32)>,
    ) -> Result<(usize, bool), RhiError> {
        self.ensure_hdr_gtao_and_bloom(target_w, target_h);
        if self.tm_pipe.as_ref().is_none_or(|c| c.fmt != TextureFormat::Rgba8Unorm) {
            self.tm_pipe = Some(build_tm_pipe(&self.device, TextureFormat::Rgba8Unorm));
        }
        if self.fxaa_pipe.as_ref().is_none_or(|c| c.fmt != fmt) {
            self.fxaa_pipe = Some(build_fxaa_pipe(&self.device, fmt));
        }

        let fallback = [VertexData::zeroed()];
        let verts: &[VertexData] = if snapshot.vertices.is_empty() { &fallback } else { &snapshot.vertices };
        let vbuf = self.device.create_buffer_init(&BufferInitDescriptor { label: Some("nomos_verts"), contents: bytemuck::cast_slice(verts), usage: BufferUsages::STORAGE });
        let fbuf = self.device.create_buffer_init(&BufferInitDescriptor { label: Some("nomos_frame"), contents: bytemuck::bytes_of(&snapshot.frame_uniforms), usage: BufferUsages::UNIFORM });
        let shadow_u = compute_shadow_uniforms(snapshot);
        let sbuf = self.device.create_buffer_init(&BufferInitDescriptor { label: Some("nomos_shadow_u"), contents: bytemuck::bytes_of(&shadow_u), usage: BufferUsages::UNIFORM });
        let moon_mat_bufs: [Buffer; MOON_CASCADE_COUNT] = std::array::from_fn(|i| {
            self.device.create_buffer_init(&BufferInitDescriptor {
                label: Some("nomos_moon_vp"),
                contents: bytemuck::bytes_of(&shadow_u.moon_vp[i]),
                usage: BufferUsages::UNIFORM,
            })
        });
        let cam_vp_buf = self.device.create_buffer_init(&BufferInitDescriptor { label: Some("nomos_cam_vp"), contents: bytemuck::bytes_of(&snapshot.frame_uniforms.view_proj), usage: BufferUsages::UNIFORM });
        let local_mat_bufs: [Buffer; LOCAL_SHADOW_COUNT] = std::array::from_fn(|i| {
            self.device.create_buffer_init(&BufferInitDescriptor {
                label: Some("nomos_local_vp"),
                contents: bytemuck::bytes_of(&shadow_u.local_view_proj[i]),
                usage: BufferUsages::UNIFORM,
            })
        });

        if self.bank_cache.as_ref().is_none_or(|b| b.blake3 != snapshot.material_bank.content_blake3) {
            let (albedo_view, normal_view, orm_view) = upload_bank_mip_arrays(&self.device, &self.queue, &snapshot.material_bank);
            self.bank_cache = Some(CachedBankTex { blake3: snapshot.material_bank.content_blake3, albedo_view, normal_view, orm_view });
        }
        let env_ref: &EnvHdriMap = snapshot.env_hdri.as_deref().unwrap_or(&self.fallback_env);
        if self.env_cache.as_ref().is_none_or(|e| e.blake3 != env_ref.blake3) {
            let view = upload_env_hdri(&self.device, &self.queue, env_ref);
            self.env_cache = Some(CachedEnvHdri { blake3: env_ref.blake3, view });
        }

        // Pre-populate static GPU-resident mesh buffers & embedded per-asset PBR textures.
        struct PreparedResident {
            vcount: u32,
            vbuf: Buffer,
            dbuf: Buffer,
            mat_buf: Buffer,
            albedo_v: TextureView,
            normal_v: TextureView,
            orm_v: TextureView,
            em_v: TextureView,
            has_alpha_cutout: bool,
            double_sided: bool,
            cast_shadows: bool,
            is_bank_fallback: bool,
        }
        let mut prepared_res: Vec<PreparedResident> = Vec::with_capacity(snapshot.resident_draws.len());
        for rd in &snapshot.resident_draws {
            if rd.vertices.is_empty() { continue; }
            let (vcount, rbuf) = self.ensure_mesh_cached(rd.mesh_key, &rd.vertices);
            let dbuf = self.device.create_buffer_init(&BufferInitDescriptor { label: Some("nomos_res_draw"), contents: bytemuck::bytes_of(&rd.uniforms), usage: BufferUsages::UNIFORM });
            let is_bank_fallback = rd.material.is_none();
            let (mat_u, alb_v, nrm_v, orm_v, em_v, has_alpha_cutout, double_sided) = if let Some(mat) = rd.material.as_ref() {
                let cutout = mat.alpha_cutoff > 0.001;
                let av = mat.albedo.as_deref().map(|t| self.ensure_asset_tex_cached(t, cutout)).unwrap_or_else(|| self.fallback_tex.white_srgb.clone());
                let nv = mat.normal.as_deref().map(|t| self.ensure_asset_tex_cached(t, false)).unwrap_or_else(|| self.fallback_tex.flat_normal.clone());
                let ov = mat.orm.as_deref().map(|t| self.ensure_asset_tex_cached(t, false)).unwrap_or_else(|| self.fallback_tex.white_orm.clone());
                let ev = mat.emissive.as_deref().map(|t| self.ensure_asset_tex_cached(t, false)).unwrap_or_else(|| self.fallback_tex.black_emissive.clone());
                let mu = AssetMatUniforms {
                    params: [mat.alpha_cutoff, mat.normal_scale, if mat.double_sided { 1.0 } else { 0.0 }, if mat.emissive.is_some() { 1.0 } else { 0.0 }],
                };
                (mu, av, nv, ov, ev, cutout, mat.double_sided)
            } else {
                (
                    AssetMatUniforms::default(),
                    self.fallback_tex.white_srgb.clone(),
                    self.fallback_tex.flat_normal.clone(),
                    self.fallback_tex.white_orm.clone(),
                    self.fallback_tex.black_emissive.clone(),
                    false,
                    false,
                )
            };
            let mat_buf = self.device.create_buffer_init(&BufferInitDescriptor { label: Some("nomos_asset_mat_u"), contents: bytemuck::bytes_of(&mat_u), usage: BufferUsages::UNIFORM });
            prepared_res.push(PreparedResident {
                vcount, vbuf: rbuf, dbuf, mat_buf, albedo_v: alb_v, normal_v: nrm_v, orm_v, em_v,
                has_alpha_cutout, double_sided, cast_shadows: rd.cast_shadows, is_bank_fallback,
            });
        }

        let bank_tex = self.bank_cache.as_ref().expect("bank cached");
        let env_view = &self.env_cache.as_ref().expect("env cached").view;
        let cube_verts = UNIT_CUBE_VERTEX_COUNT.min(snapshot.vertices.len() as u32);

        let mut draw_bufs: Vec<(Buffer, std::ops::Range<u32>, bool, bool)> = Vec::with_capacity(snapshot.draws.len() + snapshot.custom_draws.len());
        let mut push_d = |u: &DrawUniforms, range: std::ops::Range<u32>| {
            let mat_id = u.metallic_roughness_mat_id[3];
            let is_overlay = (mat_id - 11.0).abs() < 0.5;
            let is_bulb = (mat_id - 7.0).abs() < 0.5;
            let dbuf = self.device.create_buffer_init(&BufferInitDescriptor { label: Some("nomos_draw"), contents: bytemuck::bytes_of(u), usage: BufferUsages::UNIFORM });
            draw_bufs.push((dbuf, range, is_overlay, is_bulb));
        };
        if cube_verts > 0 {
            for d in &snapshot.draws { push_d(&d.uniforms, 0..cube_verts); }
        }
        for d in &snapshot.custom_draws {
            if d.vertex_count > 0 { push_d(&d.uniforms, d.vertex_start..d.vertex_start.saturating_add(d.vertex_count)); }
        }

        let encode_depth_pass = |enc: &mut CommandEncoder, label: &str, target: &TextureView, vp_buf: &Buffer, skip_bulbs: bool, depth_pipe: &CachedPipe, alpha_pipe: &CachedPipe| {
            let std_bgs: Vec<BindGroup> = draw_bufs.iter()
                .filter(|(_, _, ov, bulb)| !*ov && !(skip_bulbs && *bulb))
                .map(|(dbuf, _, _, _)| {
                    self.device.create_bind_group(&BindGroupDescriptor {
                        label: Some("nomos_d_bg"), layout: &depth_pipe.bgl,
                        entries: &[
                            BindGroupEntry { binding: 0, resource: vp_buf.as_entire_binding() },
                            BindGroupEntry { binding: 1, resource: dbuf.as_entire_binding() },
                            BindGroupEntry { binding: 2, resource: vbuf.as_entire_binding() },
                        ],
                    })
                }).collect();
            let res_bgs: Vec<(BindGroup, u32, bool)> = prepared_res.iter()
                .filter(|r| if skip_bulbs { r.cast_shadows } else { true })
                .map(|r| {
                    if r.has_alpha_cutout {
                        let bg = self.device.create_bind_group(&BindGroupDescriptor {
                            label: Some("nomos_da_bg"), layout: &alpha_pipe.bgl,
                            entries: &[
                                BindGroupEntry { binding: 0, resource: vp_buf.as_entire_binding() },
                                BindGroupEntry { binding: 1, resource: r.dbuf.as_entire_binding() },
                                BindGroupEntry { binding: 2, resource: r.vbuf.as_entire_binding() },
                                BindGroupEntry { binding: 3, resource: r.mat_buf.as_entire_binding() },
                                BindGroupEntry { binding: 4, resource: BindingResource::TextureView(&r.albedo_v) },
                                BindGroupEntry { binding: 5, resource: BindingResource::Sampler(&self.albedo_sampler) },
                            ],
                        });
                        (bg, r.vcount, true)
                    } else {
                        let bg = self.device.create_bind_group(&BindGroupDescriptor {
                            label: Some("nomos_dr_bg"), layout: &depth_pipe.bgl,
                            entries: &[
                                BindGroupEntry { binding: 0, resource: vp_buf.as_entire_binding() },
                                BindGroupEntry { binding: 1, resource: r.dbuf.as_entire_binding() },
                                BindGroupEntry { binding: 2, resource: r.vbuf.as_entire_binding() },
                            ],
                        });
                        (bg, r.vcount, false)
                    }
                }).collect();

            let mut dp = enc.begin_render_pass(&RenderPassDescriptor {
                label: Some(label), color_attachments: &[],
                depth_stencil_attachment: Some(RenderPassDepthStencilAttachment {
                    view: target,
                    depth_ops: Some(Operations { load: LoadOp::Clear(1.0), store: StoreOp::Store }), stencil_ops: None,
                }),
                timestamp_writes: None, occlusion_query_set: None, multiview_mask: None,
            });
            dp.set_pipeline(&depth_pipe.pipe);
            let mut idx = 0_usize;
            for (_, range, ov, bulb) in &draw_bufs {
                if *ov || (skip_bulbs && *bulb) { continue; }
                dp.set_bind_group(0, &std_bgs[idx], &[]);
                dp.draw(range.clone(), 0..1);
                idx += 1;
            }
            for (bg, vc, is_alpha) in &res_bgs {
                if *is_alpha { continue; }
                dp.set_bind_group(0, bg, &[]);
                dp.draw(0..*vc, 0..1);
            }
            dp.set_pipeline(&alpha_pipe.pipe);
            for (bg, vc, is_alpha) in &res_bgs {
                if !*is_alpha { continue; }
                dp.set_bind_group(0, bg, &[]);
                dp.draw(0..*vc, 0..1);
            }
        };

        // Pass 0A: 2-Cascade Directional Moonlight Shadow Map (near hero 9.3mm/texel + far courtyard 33.2mm/texel).
        for c_idx in 0..MOON_CASCADE_COUNT {
            encode_depth_pass(encoder, "nomos_pass_shadow_moon", &self.moon_shadow_layer_views[c_idx], &moon_mat_bufs[c_idx], false, &self.shadow_pipe, &self.shadow_alpha_pipe);
        }

        // Pass 0B: 4 Local Lantern Shadow Maps (512x512x4 Depth32Float; skips bulb cores).
        let active_local = shadow_u.local_light_params[0] as usize;
        for slot in 0..LOCAL_SHADOW_COUNT {
            if slot < active_local {
                encode_depth_pass(encoder, "nomos_pass_shadow_local", &self.local_shadow_layer_views[slot], &local_mat_bufs[slot], true, &self.shadow_pipe, &self.shadow_alpha_pipe);
            } else {
                let _cp = encoder.begin_render_pass(&RenderPassDescriptor {
                    label: Some("nomos_clear_local_shadow"), color_attachments: &[],
                    depth_stencil_attachment: Some(RenderPassDepthStencilAttachment {
                        view: &self.local_shadow_layer_views[slot],
                        depth_ops: Some(Operations { load: LoadOp::Clear(1.0), store: StoreOp::Store }), stencil_ops: None,
                    }),
                    timestamp_writes: None, occlusion_query_set: None, multiview_mask: None,
                });
            }
        }

        // Pass 1: Depth Pre-Pass for Screen-Space GTAO & Zero-Overdraw PBR.
        let active_depth_view = depth_override.unwrap_or(&self.depth_view);
        encode_depth_pass(encoder, "nomos_pass_depth_pre", active_depth_view, &cam_vp_buf, false, &self.depth_pre_pipe, &self.depth_pre_alpha_pipe);

        // Pass 2: Half-Res Screen-Space GTAO + Bilateral Depth-Aware Blur.
        let gtao_raw = self.gtao_raw_cache.as_ref().expect("gtao raw");
        let gtao_blur = self.gtao_blur_cache.as_ref().expect("gtao blur");
        {
            let proj = Mat4::from_cols_array_2d(&snapshot.proj_matrix);
            let ao_u = GtaoUniforms {
                proj: snapshot.proj_matrix,
                inv_proj: proj.inverse().to_cols_array_2d(),
                params: [target_w as f32, target_h as f32, 0.95, 1.35],
            };
            let ao_buf = self.device.create_buffer_init(&BufferInitDescriptor { label: Some("nomos_gtao_u"), contents: bytemuck::bytes_of(&ao_u), usage: BufferUsages::UNIFORM });
            let ao_bg = self.device.create_bind_group(&BindGroupDescriptor {
                label: Some("nomos_gtao_bg"), layout: &self.gtao_pipe.bgl,
                entries: &[
                    BindGroupEntry { binding: 0, resource: ao_buf.as_entire_binding() },
                    BindGroupEntry { binding: 1, resource: BindingResource::TextureView(active_depth_view) },
                ],
            });
            let mut ap = encoder.begin_render_pass(&RenderPassDescriptor {
                label: Some("nomos_pass_gtao_raw"),
                color_attachments: &[Some(RenderPassColorAttachment {
                    view: &gtao_raw.view, depth_slice: None, resolve_target: None,
                    ops: Operations { load: LoadOp::Clear(Color::WHITE), store: StoreOp::Store },
                })],
                depth_stencil_attachment: None, timestamp_writes: None, occlusion_query_set: None, multiview_mask: None,
            });
            ap.set_pipeline(&self.gtao_pipe.pipe);
            ap.set_bind_group(0, &ao_bg, &[]);
            ap.draw(0..3, 0..1);
        }
        {
            let bu = PostUniforms { texel_size: [1.0 / (gtao_raw.w as f32), 1.0 / (gtao_raw.h as f32), target_w as f32, target_h as f32] };
            let bbuf = self.device.create_buffer_init(&BufferInitDescriptor { label: Some("nomos_gtao_blur_u"), contents: bytemuck::bytes_of(&bu), usage: BufferUsages::UNIFORM });
            let b_bg = self.device.create_bind_group(&BindGroupDescriptor {
                label: Some("nomos_gtao_blur_bg"), layout: &self.gtao_blur_pipe.bgl,
                entries: &[
                    BindGroupEntry { binding: 0, resource: BindingResource::TextureView(&gtao_raw.view) },
                    BindGroupEntry { binding: 1, resource: BindingResource::TextureView(active_depth_view) },
                    BindGroupEntry { binding: 2, resource: BindingResource::Sampler(&self.hud_sampler) },
                    BindGroupEntry { binding: 3, resource: bbuf.as_entire_binding() },
                ],
            });
            let mut bp = encoder.begin_render_pass(&RenderPassDescriptor {
                label: Some("nomos_pass_gtao_blur"),
                color_attachments: &[Some(RenderPassColorAttachment {
                    view: &gtao_blur.view, depth_slice: None, resolve_target: None,
                    ops: Operations { load: LoadOp::Clear(Color::WHITE), store: StoreOp::Store },
                })],
                depth_stencil_attachment: None, timestamp_writes: None, occlusion_query_set: None, multiview_mask: None,
            });
            bp.set_pipeline(&self.gtao_blur_pipe.pipe);
            bp.set_bind_group(0, &b_bg, &[]);
            bp.draw(0..3, 0..1);
        }

        let hdr_view = &self.hdr_cache.as_ref().expect("hdr cached").view;

        // Pass 3: Equirectangular Radiance HDRI Sky Dome + Clouds + Mountain Silhouettes.
        {
            let view = Mat4::from_cols_array_2d(&snapshot.view_matrix);
            let proj = Mat4::from_cols_array_2d(&snapshot.proj_matrix);
            let sky_u = SkyUniforms {
                inv_view_proj: (proj * view).inverse().to_cols_array_2d(),
                sun_dir_intensity: snapshot.frame_uniforms.sun_dir_intensity,
                sky_zenith_exposure: snapshot.frame_uniforms.sky_zenith_exposure,
                sky_horizon_time: [
                    snapshot.frame_uniforms.sky_horizon_wetness[0],
                    snapshot.frame_uniforms.sky_horizon_wetness[1],
                    snapshot.frame_uniforms.sky_horizon_wetness[2],
                    snapshot.frame_uniforms.light_counts_flags[3] as f32,
                ],
                fog_color_density: snapshot.frame_uniforms.fog_color_density,
            };
            let sky_buf = self.device.create_buffer_init(&BufferInitDescriptor { label: Some("nomos_sky_u"), contents: bytemuck::bytes_of(&sky_u), usage: BufferUsages::UNIFORM });
            let sky_bg = self.device.create_bind_group(&BindGroupDescriptor {
                label: Some("nomos_sky_bg"), layout: &self.sky_pipe.bgl,
                entries: &[
                    BindGroupEntry { binding: 0, resource: sky_buf.as_entire_binding() },
                    BindGroupEntry { binding: 1, resource: BindingResource::TextureView(env_view) },
                    BindGroupEntry { binding: 2, resource: BindingResource::Sampler(&self.hud_sampler) },
                ],
            });
            let mut kp = encoder.begin_render_pass(&RenderPassDescriptor {
                label: Some("nomos_pass_sky"),
                color_attachments: &[Some(RenderPassColorAttachment {
                    view: hdr_view, depth_slice: None, resolve_target: None,
                    ops: Operations { load: LoadOp::Clear(Color::BLACK), store: StoreOp::Store },
                })],
                depth_stencil_attachment: None, timestamp_writes: None, occlusion_query_set: None, multiview_mask: None,
            });
            kp.set_pipeline(&self.sky_pipe.pipe);
            kp.set_bind_group(0, &sky_bg, &[]);
            kp.draw(0..3, 0..1);
        }

        // Pass 4: Main HDR OpenPBR Scene Pass (bank + resident bank + per-asset 2K PBR).
        {
            let shared_bg = self.device.create_bind_group(&BindGroupDescriptor {
                label: Some("nomos_hdr_shared_bg"), layout: &self.hdr_pbr_pipe.shared_bgl,
                entries: &[
                    BindGroupEntry { binding: 0, resource: fbuf.as_entire_binding() },
                    BindGroupEntry { binding: 1, resource: sbuf.as_entire_binding() },
                    BindGroupEntry { binding: 2, resource: BindingResource::TextureView(&self.moon_shadow_array_view) },
                    BindGroupEntry { binding: 3, resource: BindingResource::Sampler(&self.shadow_sampler) },
                    BindGroupEntry { binding: 4, resource: BindingResource::TextureView(&self.local_shadow_array_view) },
                    BindGroupEntry { binding: 5, resource: BindingResource::TextureView(env_view) },
                    BindGroupEntry { binding: 6, resource: BindingResource::TextureView(&gtao_blur.view) },
                    BindGroupEntry { binding: 7, resource: BindingResource::Sampler(&self.albedo_sampler) },
                    BindGroupEntry { binding: 8, resource: BindingResource::Sampler(&self.hud_sampler) },
                ],
            });
            let pbr_bgs: Vec<BindGroup> = draw_bufs.iter().map(|(dbuf, _, _, _)| {
                self.device.create_bind_group(&BindGroupDescriptor {
                    label: Some("nomos_hdr_mat_bg"), layout: &self.hdr_pbr_pipe.mat_bgl,
                    entries: &[
                        BindGroupEntry { binding: 0, resource: dbuf.as_entire_binding() },
                        BindGroupEntry { binding: 1, resource: vbuf.as_entire_binding() },
                        BindGroupEntry { binding: 2, resource: BindingResource::TextureView(&bank_tex.albedo_view) },
                        BindGroupEntry { binding: 3, resource: BindingResource::TextureView(&bank_tex.normal_view) },
                        BindGroupEntry { binding: 4, resource: BindingResource::TextureView(&bank_tex.orm_view) },
                    ],
                })
            }).collect();
            let res_bank_bgs: Vec<(BindGroup, u32)> = prepared_res.iter().filter(|r| r.is_bank_fallback).map(|r| {
                let bg = self.device.create_bind_group(&BindGroupDescriptor {
                    label: Some("nomos_res_bank_bg"), layout: &self.hdr_pbr_pipe.mat_bgl,
                    entries: &[
                        BindGroupEntry { binding: 0, resource: r.dbuf.as_entire_binding() },
                        BindGroupEntry { binding: 1, resource: r.vbuf.as_entire_binding() },
                        BindGroupEntry { binding: 2, resource: BindingResource::TextureView(&bank_tex.albedo_view) },
                        BindGroupEntry { binding: 3, resource: BindingResource::TextureView(&bank_tex.normal_view) },
                        BindGroupEntry { binding: 4, resource: BindingResource::TextureView(&bank_tex.orm_view) },
                    ],
                });
                (bg, r.vcount)
            }).collect();
            let res_asset_bgs: Vec<(BindGroup, u32, bool)> = prepared_res.iter().filter(|r| !r.is_bank_fallback).map(|r| {
                let bg = self.device.create_bind_group(&BindGroupDescriptor {
                    label: Some("nomos_res_asset_bg"), layout: &self.hdr_asset_pipe.mat_bgl,
                    entries: &[
                        BindGroupEntry { binding: 0, resource: r.dbuf.as_entire_binding() },
                        BindGroupEntry { binding: 1, resource: r.mat_buf.as_entire_binding() },
                        BindGroupEntry { binding: 2, resource: r.vbuf.as_entire_binding() },
                        BindGroupEntry { binding: 3, resource: BindingResource::TextureView(&r.albedo_v) },
                        BindGroupEntry { binding: 4, resource: BindingResource::TextureView(&r.normal_v) },
                        BindGroupEntry { binding: 5, resource: BindingResource::TextureView(&r.orm_v) },
                        BindGroupEntry { binding: 6, resource: BindingResource::TextureView(&r.em_v) },
                    ],
                });
                (bg, r.vcount, r.double_sided)
            }).collect();

            let mut rp = encoder.begin_render_pass(&RenderPassDescriptor {
                label: Some("nomos_pass_hdr_pbr"),
                color_attachments: &[Some(RenderPassColorAttachment {
                    view: hdr_view, depth_slice: None, resolve_target: None,
                    ops: Operations { load: LoadOp::Load, store: StoreOp::Store },
                })],
                depth_stencil_attachment: Some(RenderPassDepthStencilAttachment {
                    view: active_depth_view,
                    depth_ops: Some(Operations { load: LoadOp::Load, store: StoreOp::Store }), stencil_ops: None,
                }),
                timestamp_writes: None, occlusion_query_set: None, multiview_mask: None,
            });
            rp.set_pipeline(&self.hdr_pbr_pipe.pipe);
            rp.set_bind_group(0, &shared_bg, &[]);
            for (idx, (_, range, _, _)) in draw_bufs.iter().enumerate() {
                rp.set_bind_group(1, &pbr_bgs[idx], &[]);
                rp.draw(range.clone(), 0..1);
            }
            for (bg, vc) in &res_bank_bgs {
                rp.set_bind_group(1, bg, &[]);
                rp.draw(0..*vc, 0..1);
            }
            rp.set_pipeline(&self.hdr_asset_pipe.pipe);
            rp.set_bind_group(0, &shared_bg, &[]);
            for (bg, vc, ds) in &res_asset_bgs {
                if *ds { continue; }
                rp.set_bind_group(1, bg, &[]);
                rp.draw(0..*vc, 0..1);
            }
            rp.set_pipeline(&self.hdr_asset_ds_pipe.pipe);
            rp.set_bind_group(0, &shared_bg, &[]);
            for (bg, vc, ds) in &res_asset_bgs {
                if !*ds { continue; }
                rp.set_bind_group(1, bg, &[]);
                rp.draw(0..*vc, 0..1);
            }
        }

        // Pass 5: Weathering Decals + Vision Cone Decals + Additive Halos + GPU Rain/Splash/Ember Particles.
        if !snapshot.weather_decals.is_empty() || !snapshot.decals.is_empty() || !snapshot.halos.is_empty() || !snapshot.particles.is_empty() {
            let wdecal_bgs: Vec<(BindGroup, std::ops::Range<u32>)> = snapshot.weather_decals.iter().filter(|d| d.vertex_count > 0).map(|d| {
                let dbuf = self.device.create_buffer_init(&BufferInitDescriptor { label: Some("nomos_wdecal_u"), contents: bytemuck::bytes_of(&d.uniforms), usage: BufferUsages::UNIFORM });
                let bg = self.device.create_bind_group(&BindGroupDescriptor {
                    label: Some("nomos_wdecal_bg"), layout: &self.weather_decal_pipe.bgl,
                    entries: &[
                        BindGroupEntry { binding: 0, resource: fbuf.as_entire_binding() },
                        BindGroupEntry { binding: 1, resource: dbuf.as_entire_binding() },
                        BindGroupEntry { binding: 2, resource: vbuf.as_entire_binding() },
                    ],
                });
                (bg, d.vertex_start..d.vertex_start.saturating_add(d.vertex_count))
            }).collect();

            let decal_bgs: Vec<(BindGroup, std::ops::Range<u32>)> = snapshot.decals.iter().filter(|d| d.vertex_count > 0).map(|d| {
                let dbuf = self.device.create_buffer_init(&BufferInitDescriptor { label: Some("nomos_decal_u"), contents: bytemuck::bytes_of(&d.uniforms), usage: BufferUsages::UNIFORM });
                let bg = self.device.create_bind_group(&BindGroupDescriptor {
                    label: Some("nomos_decal_bg"), layout: &self.decal_pipe.bgl,
                    entries: &[
                        BindGroupEntry { binding: 0, resource: fbuf.as_entire_binding() },
                        BindGroupEntry { binding: 1, resource: dbuf.as_entire_binding() },
                        BindGroupEntry { binding: 2, resource: vbuf.as_entire_binding() },
                    ],
                });
                (bg, d.vertex_start..d.vertex_start.saturating_add(d.vertex_count))
            }).collect();

            let view = Mat4::from_cols_array_2d(&snapshot.view_matrix);
            let hu = HaloFrameUniforms {
                view_proj: snapshot.frame_uniforms.view_proj,
                cam_right_pad: [view.x_axis.x, view.y_axis.x, view.z_axis.x, 0.0],
                cam_up_pad: [view.x_axis.y, view.y_axis.y, view.z_axis.y, 0.0],
            };
            let h_ubuf = (!snapshot.halos.is_empty() || !snapshot.particles.is_empty()).then(|| {
                self.device.create_buffer_init(&BufferInitDescriptor { label: Some("nomos_halo_u"), contents: bytemuck::bytes_of(&hu), usage: BufferUsages::UNIFORM })
            });

            let halo_bundle = if let (false, Some(ub)) = (snapshot.halos.is_empty(), h_ubuf.as_ref()) {
                let h_sbuf = self.device.create_buffer_init(&BufferInitDescriptor { label: Some("nomos_halo_ssbo"), contents: bytemuck::cast_slice(&snapshot.halos), usage: BufferUsages::STORAGE });
                let h_bg = self.device.create_bind_group(&BindGroupDescriptor {
                    label: Some("nomos_halo_bg"), layout: &self.halo_pipe.bgl,
                    entries: &[BindGroupEntry { binding: 0, resource: ub.as_entire_binding() }, BindGroupEntry { binding: 1, resource: h_sbuf.as_entire_binding() }],
                });
                Some((h_bg, snapshot.halos.len() as u32))
            } else { None };

            let part_bundle = if let (false, Some(ub)) = (snapshot.particles.is_empty(), h_ubuf.as_ref()) {
                let p_sbuf = self.device.create_buffer_init(&BufferInitDescriptor { label: Some("nomos_part_ssbo"), contents: bytemuck::cast_slice(&snapshot.particles), usage: BufferUsages::STORAGE });
                let p_bg = self.device.create_bind_group(&BindGroupDescriptor {
                    label: Some("nomos_part_bg"), layout: &self.particle_pipe.bgl,
                    entries: &[BindGroupEntry { binding: 0, resource: ub.as_entire_binding() }, BindGroupEntry { binding: 1, resource: p_sbuf.as_entire_binding() }],
                });
                Some((p_bg, snapshot.particles.len() as u32))
            } else { None };

            let mut tp = encoder.begin_render_pass(&RenderPassDescriptor {
                label: Some("nomos_pass_transparent"),
                color_attachments: &[Some(RenderPassColorAttachment {
                    view: hdr_view, depth_slice: None, resolve_target: None,
                    ops: Operations { load: LoadOp::Load, store: StoreOp::Store },
                })],
                depth_stencil_attachment: Some(RenderPassDepthStencilAttachment {
                    view: active_depth_view,
                    depth_ops: Some(Operations { load: LoadOp::Load, store: StoreOp::Store }), stencil_ops: None,
                }),
                timestamp_writes: None, occlusion_query_set: None, multiview_mask: None,
            });
            if !wdecal_bgs.is_empty() {
                tp.set_pipeline(&self.weather_decal_pipe.pipe);
                for (bg, range) in &wdecal_bgs {
                    tp.set_bind_group(0, bg, &[]);
                    tp.draw(range.clone(), 0..1);
                }
            }
            if !decal_bgs.is_empty() {
                tp.set_pipeline(&self.decal_pipe.pipe);
                for (bg, range) in &decal_bgs {
                    tp.set_bind_group(0, bg, &[]);
                    tp.draw(range.clone(), 0..1);
                }
            }
            if let Some((ref h_bg, count)) = halo_bundle {
                tp.set_pipeline(&self.halo_pipe.pipe);
                tp.set_bind_group(0, h_bg, &[]);
                tp.draw(0..6, 0..count);
            }
            if let Some((ref p_bg, count)) = part_bundle {
                tp.set_pipeline(&self.particle_pipe.pipe);
                tp.set_bind_group(0, p_bg, &[]);
                tp.draw(0..6, 0..count);
            }
        }

        // Pass 6A: 4-Level Dual-Kawase HDR Bloom Downsample + Upsample.
        let bloom_levels = self.bloom_cache.len();
        for i in 0..bloom_levels {
            let (src_view, src_w, src_h, mode, thr) = if i == 0 {
                let hc = self.hdr_cache.as_ref().expect("hdr");
                (&hc.view, hc.w, hc.h, 0.0_f32, 1.18_f32)
            } else {
                let prev = &self.bloom_cache[i - 1];
                (&prev.view, prev.w, prev.h, 1.0_f32, 0.0_f32)
            };
            let pu = PostUniforms { texel_size: [1.0 / (src_w as f32), 1.0 / (src_h as f32), thr, mode] };
            let pbuf = self.device.create_buffer_init(&BufferInitDescriptor { label: Some("nomos_bloom_u"), contents: bytemuck::bytes_of(&pu), usage: BufferUsages::UNIFORM });
            let bg = self.device.create_bind_group(&BindGroupDescriptor {
                label: Some("nomos_bloom_bg"), layout: &self.bloom_pipe.bgl,
                entries: &[
                    BindGroupEntry { binding: 0, resource: BindingResource::TextureView(src_view) },
                    BindGroupEntry { binding: 1, resource: BindingResource::Sampler(&self.hud_sampler) },
                    BindGroupEntry { binding: 2, resource: pbuf.as_entire_binding() },
                ],
            });
            let mut bp = encoder.begin_render_pass(&RenderPassDescriptor {
                label: Some("nomos_bloom_down"),
                color_attachments: &[Some(RenderPassColorAttachment {
                    view: &self.bloom_cache[i].view, depth_slice: None, resolve_target: None,
                    ops: Operations { load: LoadOp::Clear(Color::BLACK), store: StoreOp::Store },
                })],
                depth_stencil_attachment: None, timestamp_writes: None, occlusion_query_set: None, multiview_mask: None,
            });
            bp.set_pipeline(&self.bloom_pipe.pipe);
            bp.set_bind_group(0, &bg, &[]);
            bp.draw(0..3, 0..1);
        }
        for i in (1..bloom_levels).rev() {
            let src = &self.bloom_cache[i];
            let dst = &self.bloom_cache[i - 1];
            let pu = PostUniforms { texel_size: [1.5 / (src.w as f32), 1.5 / (src.h as f32), 0.0, 1.0] };
            let pbuf = self.device.create_buffer_init(&BufferInitDescriptor { label: Some("nomos_bloom_up_u"), contents: bytemuck::bytes_of(&pu), usage: BufferUsages::UNIFORM });
            let bg = self.device.create_bind_group(&BindGroupDescriptor {
                label: Some("nomos_bloom_up_bg"), layout: &self.bloom_up_pipe.bgl,
                entries: &[
                    BindGroupEntry { binding: 0, resource: BindingResource::TextureView(&src.view) },
                    BindGroupEntry { binding: 1, resource: BindingResource::Sampler(&self.hud_sampler) },
                    BindGroupEntry { binding: 2, resource: pbuf.as_entire_binding() },
                ],
            });
            let mut bp = encoder.begin_render_pass(&RenderPassDescriptor {
                label: Some("nomos_bloom_up"),
                color_attachments: &[Some(RenderPassColorAttachment {
                    view: &dst.view, depth_slice: None, resolve_target: None,
                    ops: Operations { load: LoadOp::Load, store: StoreOp::Store },
                })],
                depth_stencil_attachment: None, timestamp_writes: None, occlusion_query_set: None, multiview_mask: None,
            });
            bp.set_pipeline(&self.bloom_up_pipe.pipe);
            bp.set_bind_group(0, &bg, &[]);
            bp.draw(0..3, 0..1);
        }

        // Pass 6B: Cinematic Tonemap (HDR + Bloom + Split-Toning + ACES + Vignette + luma in .a -> ldr_aa_cache).
        let ldr_aa_view = &self.ldr_aa_cache.as_ref().expect("ldr_aa cached").view;
        {
            let tm = self.tm_pipe.as_ref().expect("tm cached");
            let pu = PostUniforms { texel_size: [1.0 / (target_w as f32), 1.0 / (target_h as f32), 0.16, 0.0] };
            let pbuf = self.device.create_buffer_init(&BufferInitDescriptor { label: Some("nomos_tm_u"), contents: bytemuck::bytes_of(&pu), usage: BufferUsages::UNIFORM });
            let bg = self.device.create_bind_group(&BindGroupDescriptor {
                label: Some("nomos_tm_bg"), layout: &tm.bgl,
                entries: &[
                    BindGroupEntry { binding: 0, resource: BindingResource::TextureView(hdr_view) },
                    BindGroupEntry { binding: 1, resource: BindingResource::TextureView(&self.bloom_cache[0].view) },
                    BindGroupEntry { binding: 2, resource: BindingResource::Sampler(&self.hud_sampler) },
                    BindGroupEntry { binding: 3, resource: pbuf.as_entire_binding() },
                ],
            });
            let mut tp = encoder.begin_render_pass(&RenderPassDescriptor {
                label: Some("nomos_pass_tonemap"),
                color_attachments: &[Some(RenderPassColorAttachment {
                    view: ldr_aa_view, depth_slice: None, resolve_target: None,
                    ops: Operations { load: LoadOp::Clear(Color::BLACK), store: StoreOp::Store },
                })],
                depth_stencil_attachment: None, timestamp_writes: None, occlusion_query_set: None, multiview_mask: None,
            });
            tp.set_pipeline(&tm.pipe);
            tp.set_bind_group(0, &bg, &[]);
            tp.draw(0..3, 0..1);
        }

        // Pass 6C: FXAA 3.11 Edge Anti-Aliasing (ldr_aa_cache -> color_view before sharp HUD pass).
        {
            let fxaa = self.fxaa_pipe.as_ref().expect("fxaa cached");
            let pu = PostUniforms { texel_size: [1.0 / (target_w as f32), 1.0 / (target_h as f32), 0.0, 0.0] };
            let pbuf = self.device.create_buffer_init(&BufferInitDescriptor { label: Some("nomos_fxaa_u"), contents: bytemuck::bytes_of(&pu), usage: BufferUsages::UNIFORM });
            let bg = self.device.create_bind_group(&BindGroupDescriptor {
                label: Some("nomos_fxaa_bg"), layout: &fxaa.bgl,
                entries: &[
                    BindGroupEntry { binding: 0, resource: BindingResource::TextureView(ldr_aa_view) },
                    BindGroupEntry { binding: 1, resource: BindingResource::Sampler(&self.hud_sampler) },
                    BindGroupEntry { binding: 2, resource: pbuf.as_entire_binding() },
                ],
            });
            let mut fp = encoder.begin_render_pass(&RenderPassDescriptor {
                label: Some("nomos_pass_fxaa"),
                color_attachments: &[Some(RenderPassColorAttachment {
                    view: color_view, depth_slice: None, resolve_target: None,
                    ops: Operations { load: LoadOp::Clear(Color::BLACK), store: StoreOp::Store },
                })],
                depth_stencil_attachment: None, timestamp_writes: None, occlusion_query_set: None, multiview_mask: None,
            });
            fp.set_pipeline(&fxaa.pipe);
            fp.set_bind_group(0, &bg, &[]);
            fp.draw(0..3, 0..1);
        }

        // Pass 7: Crisp 2D HUD Alpha-Composite.
        let hud_composited = self.encode_hud_pass(encoder, color_view, fmt, hud_rgba8)?;
        Ok((draw_bufs.len() + prepared_res.len() + snapshot.decals.len() + snapshot.weather_decals.len(), hud_composited))
    }

    #[allow(clippy::too_many_arguments)]
    fn encode_scene_and_hud(
        &mut self, encoder: &mut CommandEncoder, color_view: &TextureView, depth_override: Option<&TextureView>,
        target_w: u32, target_h: u32, fmt: TextureFormat, shaders: &CompiledShaderPair, snapshot: &SceneRenderSnapshot, hud_rgba8: Option<(&[u8], u32, u32)>,
    ) -> Result<(usize, bool), RhiError> {
        if snapshot.frame_uniforms.fog_color_density[3] > 0.0 {
            return self.encode_cinematic_night_and_hud(encoder, color_view, depth_override, target_w, target_h, fmt, snapshot, hud_rgba8);
        }
        if self.pbr_pipe.as_ref().is_none_or(|c| c.key != shaders.source_blake3 || c.fmt != fmt) {
            self.pbr_pipe = Some(build_pbr_pipe(&self.device, shaders, fmt));
        }

        let fallback = [VertexData::zeroed()];
        let verts: &[VertexData] = if snapshot.vertices.is_empty() { &fallback } else { &snapshot.vertices };
        let vbuf = self.device.create_buffer_init(&BufferInitDescriptor { label: Some("nomos_verts"), contents: bytemuck::cast_slice(verts), usage: BufferUsages::STORAGE });
        let fbuf = self.device.create_buffer_init(&BufferInitDescriptor { label: Some("nomos_frame"), contents: bytemuck::bytes_of(&snapshot.frame_uniforms), usage: BufferUsages::UNIFORM });
        if self.bank_cache.as_ref().is_none_or(|b| b.blake3 != snapshot.material_bank.content_blake3) {
            let (albedo_view, normal_view, orm_view) = upload_bank_mip_arrays(&self.device, &self.queue, &snapshot.material_bank);
            self.bank_cache = Some(CachedBankTex { blake3: snapshot.material_bank.content_blake3, albedo_view, normal_view, orm_view });
        }
        let bank_tex = self.bank_cache.as_ref().expect("bank cached");
        let pbr = self.pbr_pipe.as_ref().expect("PBR cached");
        let cube_verts = UNIT_CUBE_VERTEX_COUNT.min(snapshot.vertices.len() as u32);
        let mut draw_calls = Vec::with_capacity(snapshot.draws.len() + snapshot.custom_draws.len());
        let make_bg = |u: &DrawUniforms| {
            let dbuf = self.device.create_buffer_init(&BufferInitDescriptor { label: Some("nomos_draw"), contents: bytemuck::bytes_of(u), usage: BufferUsages::UNIFORM });
            self.device.create_bind_group(&BindGroupDescriptor {
                label: Some("nomos_draw_bg"), layout: &pbr.bgl,
                entries: &[
                    BindGroupEntry { binding: 0, resource: fbuf.as_entire_binding() },
                    BindGroupEntry { binding: 1, resource: dbuf.as_entire_binding() },
                    BindGroupEntry { binding: 2, resource: vbuf.as_entire_binding() },
                    BindGroupEntry { binding: 3, resource: BindingResource::TextureView(&bank_tex.albedo_view) },
                    BindGroupEntry { binding: 4, resource: BindingResource::Sampler(&self.albedo_sampler) },
                    BindGroupEntry { binding: 5, resource: BindingResource::TextureView(&bank_tex.normal_view) },
                    BindGroupEntry { binding: 6, resource: BindingResource::TextureView(&bank_tex.orm_view) },
                ],
            })
        };
        if cube_verts > 0 {
            for d in &snapshot.draws { draw_calls.push((make_bg(&d.uniforms), 0..cube_verts)); }
        }
        for d in &snapshot.custom_draws {
            if d.vertex_count > 0 { draw_calls.push((make_bg(&d.uniforms), d.vertex_start..d.vertex_start.saturating_add(d.vertex_count))); }
        }
        let draw_count = draw_calls.len();
        {
            let mut rp = encoder.begin_render_pass(&RenderPassDescriptor {
                label: Some("nomos_surface_3d"),
                color_attachments: &[Some(RenderPassColorAttachment {
                    view: color_view, depth_slice: None, resolve_target: None,
                    ops: Operations { load: LoadOp::Clear(Color { r: CLEAR_COLOR_RGBA[0], g: CLEAR_COLOR_RGBA[1], b: CLEAR_COLOR_RGBA[2], a: CLEAR_COLOR_RGBA[3] }), store: StoreOp::Store },
                })],
                depth_stencil_attachment: Some(RenderPassDepthStencilAttachment {
                    view: depth_override.unwrap_or(&self.depth_view),
                    depth_ops: Some(Operations { load: LoadOp::Clear(1.0), store: StoreOp::Store }), stencil_ops: None,
                }),
                timestamp_writes: None, occlusion_query_set: None, multiview_mask: None,
            });
            rp.set_pipeline(&pbr.pipe);
            for (bg, range) in &draw_calls { rp.set_bind_group(0, bg, &[]); rp.draw(range.clone(), 0..1); }
        }
        let hud_composited = self.encode_hud_pass(encoder, color_view, fmt, hud_rgba8)?;
        Ok((draw_count, hud_composited))
    }

    fn readback_offscreen_rgba8(&self, color_tex: &Texture, mut encoder: CommandEncoder, w: u32, h: u32, graph_blake3: [u8; 32]) -> Result<RenderedFrame, RhiError> {
        let unpadded = w * 4;
        let padded = unpadded.div_ceil(COPY_BYTES_PER_ROW_ALIGNMENT) * COPY_BYTES_PER_ROW_ALIGNMENT;
        let readback = self.device.create_buffer(&BufferDescriptor {
            label: Some("nomos_off_readback"), size: u64::from(padded) * u64::from(h),
            usage: BufferUsages::COPY_DST | BufferUsages::MAP_READ, mapped_at_creation: false,
        });
        encoder.copy_texture_to_buffer(
            TexelCopyTextureInfo { texture: color_tex, mip_level: 0, origin: Origin3d::ZERO, aspect: TextureAspect::All },
            TexelCopyBufferInfo { buffer: &readback, layout: TexelCopyBufferLayout { offset: 0, bytes_per_row: Some(padded), rows_per_image: Some(h) } },
            Extent3d { width: w, height: h, depth_or_array_layers: 1 },
        );
        self.queue.submit(std::iter::once(encoder.finish()));
        let slice = readback.slice(..);
        let (tx, rx) = std::sync::mpsc::channel();
        slice.map_async(MapMode::Read, move |res| { let _ = tx.send(res); });
        let _ = self.device.poll(PollType::wait_indefinitely());
        rx.recv().map_err(|e| RhiError::Backend(format!("readback recv: {e}")))?
            .map_err(|e| RhiError::Backend(format!("map_async: {e}")))?;
        let mapped = slice.get_mapped_range().map_err(|e| RhiError::Backend(format!("mapped_range: {e}")))?;
        let mut rgba8 = Vec::with_capacity((unpadded * h) as usize);
        for row in 0..h {
            let start = (row * padded) as usize;
            rgba8.extend_from_slice(&mapped[start..start + unpadded as usize]);
        }
        drop(mapped);
        readback.unmap();
        let track = if self.backend_name.contains("Metal") { RhiBackendTrack::MacOsMetal } else { RhiBackendTrack::WebGpuDistilled };
        Ok(RenderedFrame::from_rgba8(track, w, h, rgba8, graph_blake3))
    }

    fn acquire_surface_frame(&self, caller: &str) -> Result<Option<(SurfaceTexture, bool)>, RhiError> {
        let Some(surface) = self.surface.as_ref() else {
            return Err(RhiError::Validation(format!("{caller} requires a windowed surface")));
        };
        let mut acquired = surface.get_current_texture();
        if matches!(acquired, CurrentSurfaceTexture::Lost | CurrentSurfaceTexture::Outdated) {
            if let Some(cfg) = self.surface_config.as_ref() { surface.configure(&self.device, cfg); }
            acquired = surface.get_current_texture();
        }
        match acquired {
            CurrentSurfaceTexture::Success(tex) => Ok(Some((tex, false))),
            CurrentSurfaceTexture::Suboptimal(tex) => Ok(Some((tex, true))),
            CurrentSurfaceTexture::Timeout | CurrentSurfaceTexture::Occluded => Ok(None),
            other => Err(RhiError::Backend(format!("surface acquire failed: {other:?}"))),
        }
    }

    fn finish_present(&self, encoder: CommandEncoder, output: SurfaceTexture, suboptimal: bool, draw_count: usize, hud_composited: bool) -> SurfacePresentInfo {
        self.queue.submit(std::iter::once(encoder.finish()));
        self.queue.present(output);
        if suboptimal {
            if let (Some(s), Some(cfg)) = (self.surface.as_ref(), self.surface_config.as_ref()) { s.configure(&self.device, cfg); }
        }
        SurfacePresentInfo {
            width: self.width, height: self.height, draw_count, hud_composited,
            backend_name: self.backend_name.clone(), adapter_name: self.adapter_name.clone(),
        }
    }

    pub fn render_and_present(&mut self, shaders: &CompiledShaderPair, snapshot: &SceneRenderSnapshot, hud_rgba8: Option<(&[u8], u32, u32)>) -> Result<SurfacePresentInfo, RhiError> {
        let Some((output, suboptimal)) = self.acquire_surface_frame("render_and_present")? else {
            return Ok(SurfacePresentInfo {
                width: self.width, height: self.height, draw_count: 0, hud_composited: false,
                backend_name: self.backend_name.clone(), adapter_name: self.adapter_name.clone(),
            });
        };
        let color_view = output.texture.create_view(&TextureViewDescriptor::default());
        let (tw, th) = (self.width, self.height);
        let mut encoder = self.device.create_command_encoder(&CommandEncoderDescriptor { label: Some("nomos_present") });
        let (draw_count, hud_composited) = self.encode_scene_and_hud(&mut encoder, &color_view, None, tw, th, self.target_format, shaders, snapshot, hud_rgba8)?;
        Ok(self.finish_present(encoder, output, suboptimal, draw_count, hud_composited))
    }

    pub fn render_offscreen_with_hud(&mut self, shaders: &CompiledShaderPair, snapshot: &SceneRenderSnapshot, hud_rgba8: Option<(&[u8], u32, u32)>) -> Result<RenderedFrame, RhiError> {
        let (w, h) = (snapshot.width.max(1), snapshot.height.max(1));
        let local_depth = (w != self.width || h != self.height)
            .then(|| tex_2d(&self.device, "nomos_off_depth", w, h, TextureFormat::Depth32Float, TextureUsages::RENDER_ATTACHMENT | TextureUsages::TEXTURE_BINDING).1);
        let (color_tex, color_view) = tex_2d(&self.device, "nomos_off_color", w, h, TextureFormat::Rgba8Unorm, TextureUsages::RENDER_ATTACHMENT | TextureUsages::COPY_SRC);
        let mut encoder = self.device.create_command_encoder(&CommandEncoderDescriptor { label: Some("nomos_off_enc") });
        self.encode_scene_and_hud(&mut encoder, &color_view, local_depth.as_ref(), w, h, TextureFormat::Rgba8Unorm, shaders, snapshot, hud_rgba8)?;
        self.readback_offscreen_rgba8(&color_tex, encoder, w, h, snapshot.render_graph.graph_blake3)
    }

    #[allow(clippy::too_many_arguments)]
    fn encode_rgba8_and_hud(&mut self, encoder: &mut CommandEncoder, color_view: &TextureView, fmt: TextureFormat, frame_rgba8: &[u8], frame_w: u32, frame_h: u32, hud_rgba8: Option<(&[u8], u32, u32)>) -> Result<bool, RhiError> {
        if self.blit_pipe.as_ref().is_none_or(|c| c.fmt != fmt) {
            self.blit_pipe = Some(build_blit_pipe(&self.device, fmt));
        }
        let frame_view = upload_rgba8_cached(&self.device, &self.queue, &mut self.frame_cache, "nomos_rt_frame", frame_w.max(1), frame_h.max(1), frame_rgba8)?;
        let blit = self.blit_pipe.as_ref().expect("blit cached");
        let frame_bg = self.device.create_bind_group(&BindGroupDescriptor {
            label: Some("nomos_rt_frame_bg"), layout: &blit.bgl,
            entries: &[
                BindGroupEntry { binding: 0, resource: BindingResource::TextureView(frame_view) },
                BindGroupEntry { binding: 1, resource: BindingResource::Sampler(&self.hud_sampler) },
            ],
        });
        {
            let mut bp = encoder.begin_render_pass(&RenderPassDescriptor {
                label: Some("nomos_surface_rt_blit"),
                color_attachments: &[Some(RenderPassColorAttachment {
                    view: color_view, depth_slice: None, resolve_target: None,
                    ops: Operations { load: LoadOp::Clear(Color::BLACK), store: StoreOp::Store },
                })],
                depth_stencil_attachment: None, timestamp_writes: None, occlusion_query_set: None, multiview_mask: None,
            });
            bp.set_pipeline(&blit.pipe);
            bp.set_bind_group(0, &frame_bg, &[]);
            bp.draw(0..3, 0..1);
        }
        self.encode_hud_pass(encoder, color_view, fmt, hud_rgba8)
    }

    pub fn present_rgba8_with_hud(&mut self, frame_rgba8: &[u8], frame_w: u32, frame_h: u32, hud_rgba8: Option<(&[u8], u32, u32)>) -> Result<SurfacePresentInfo, RhiError> {
        let Some((output, suboptimal)) = self.acquire_surface_frame("present_rgba8_with_hud")? else {
            return Ok(SurfacePresentInfo {
                width: self.width, height: self.height, draw_count: 0, hud_composited: false,
                backend_name: self.backend_name.clone(), adapter_name: self.adapter_name.clone(),
            });
        };
        let color_view = output.texture.create_view(&TextureViewDescriptor::default());
        let mut encoder = self.device.create_command_encoder(&CommandEncoderDescriptor { label: Some("nomos_present_rt") });
        let hud_composited = self.encode_rgba8_and_hud(&mut encoder, &color_view, self.target_format, frame_rgba8, frame_w, frame_h, hud_rgba8)?;
        Ok(self.finish_present(encoder, output, suboptimal, 1, hud_composited))
    }

    pub fn composite_rgba8_with_hud_offscreen(&mut self, frame_rgba8: &[u8], frame_w: u32, frame_h: u32, hud_rgba8: Option<(&[u8], u32, u32)>) -> Result<RenderedFrame, RhiError> {
        let (w, h) = (frame_w.max(1), frame_h.max(1));
        let (color_tex, color_view) = tex_2d(&self.device, "nomos_rt_off_color", w, h, TextureFormat::Rgba8Unorm, TextureUsages::RENDER_ATTACHMENT | TextureUsages::COPY_SRC);
        let mut encoder = self.device.create_command_encoder(&CommandEncoderDescriptor { label: Some("nomos_rt_off_enc") });
        self.encode_rgba8_and_hud(&mut encoder, &color_view, TextureFormat::Rgba8Unorm, frame_rgba8, w, h, hud_rgba8)?;
        self.readback_offscreen_rgba8(&color_tex, encoder, w, h, [0u8; 32])
    }
}
