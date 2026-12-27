//! Safe Metal-backed `wgpu` window surface presenter with:
//! - Pass 0: `2048x2048` Texel-Snapped Directional Moonlight Shadow Map (`Depth32Float`)
//! - Pass 1: Cold-Night Procedural Sky Dome + Moon Halo + Distant Mountain Horizon (`Rgba16Float`)
//! - Pass 2: HDR OpenPBR Forward Pass (9-tap PCF soft shadows, baked `color_ao` AO/wear/moisture,
//!   animated raindrop puddle ripples, moonlight Fresnel rim, 16 dynamic 2400K point lights)
//! - Pass 3: Soft Alpha-Blended Vision Cone Decals + Additive Volumetric Lantern/Brazier Halos
//! - Pass 4: 4-Level Dual-Kawase HDR Bloom + Split-Toning + ACES + Vignette + Dither
//! - Pass 5: Crisp 2D RGBA8 HUD Alpha-Composite (zero bloom bleed on typography)
//!
//! Zero `unsafe` code: accepts any [`wgpu::SurfaceTarget<'static>`] without adding windowing deps.

use bytemuck::{Pod, Zeroable};
use glam::{Mat4, Vec3};
use wgpu::util::{BufferInitDescriptor, DeviceExt};
use wgpu::*;

use crate::material_bank::{PbrMaterialBank, PbrMaterialBankMipLevel};
use crate::scene_renderer::{
    DrawUniforms, RenderedFrame, SceneRenderSnapshot, VertexData, CLEAR_COLOR_RGBA,
    UNIT_CUBE_VERTEX_COUNT,
};
use crate::shader::CompiledShaderPair;
use crate::{RhiBackendTrack, RhiError};

const SHADOW_MAP_SIZE: u32 = 2048;
const BLOOM_LEVELS: usize = 4;

#[repr(C)]
#[derive(Clone, Copy, Debug, Default, Pod, Zeroable)]
struct ShadowUniforms {
    light_view_proj: [[f32; 4]; 4],
    shadow_params: [f32; 4], // x = inv_map_size, y = bias, z = strength, w = enabled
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
struct ShadowU { light_vp: mat4x4<f32>, params: vec4<f32> };
struct DrawU { model: mat4x4<f32>, base_color: vec4<f32>, mr_mat: vec4<f32> };
@group(0) @binding(0) var<uniform> g_shadow: ShadowU;
@group(0) @binding(1) var<uniform> g_draw: DrawU;
@group(0) @binding(2) var<storage, read> g_verts: array<VertexData>;
@vertex
fn vs_shadow(@builtin(vertex_index) vid: u32) -> @builtin(position) vec4<f32> {
    let p = g_verts[vid].pos_u.xyz;
    return g_shadow.light_vp * (g_draw.model * vec4<f32>(p, 1.0));
}
"#;

const SKY_DOME_WGSL: &str = r#"
struct SkyU {
    inv_vp: mat4x4<f32>,
    sun_dir_int: vec4<f32>,
    sky_zenith_exp: vec4<f32>,
    sky_horizon_time: vec4<f32>,
    fog_color_dens: vec4<f32>,
};
@group(0) @binding(0) var<uniform> g_sky: SkyU;
struct SkyOut { @builtin(position) clip_pos: vec4<f32>, @location(0) ndc: vec2<f32> };
@vertex
fn vs_sky(@builtin(vertex_index) vid: u32) -> SkyOut {
    var pos = vec2<f32>(-1.0, 1.0);
    if (vid == 0u) { pos = vec2<f32>(-1.0, -3.0); } else if (vid == 1u) { pos = vec2<f32>(3.0, 1.0); }
    return SkyOut(vec4<f32>(pos, 0.9999, 1.0), pos);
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
    let elev = clamp(dir.y, -0.2, 1.0);
    let horizon = max(g_sky.sky_horizon_time.rgb * 1.45, vec3<f32>(0.020, 0.036, 0.068));
    let zenith = max(g_sky.sky_zenith_exp.rgb * 1.65, vec3<f32>(0.008, 0.017, 0.040));
    var col = mix(horizon, zenith, pow(clamp(elev, 0.0, 1.0), 0.55));

    // Drifting nocturnal layered clouds.
    if (dir.y > -0.02) {
        let t = g_sky.sky_horizon_time.w * 0.012;
        let cuv = (dir.xz / max(dir.y + 0.16, 0.12)) * 1.15 + vec2<f32>(t, t * 0.35);
        let c = fbm(cuv);
        let cloud_mask = smoothstep(0.42, 0.80, c) * smoothstep(-0.01, 0.24, dir.y);
        col += vec3<f32>(0.024, 0.042, 0.072) * cloud_mask;
    }

    // Pale silver-blue moon disc & soft atmospheric scattering halo.
    let mdir = normalize(g_sky.sun_dir_int.xyz);
    let mdot = max(dot(dir, mdir), 0.0);
    col += vec3<f32>(0.08, 0.14, 0.26) * pow(mdot, 12.0) * smoothstep(-0.05, 0.15, dir.y);
    col += vec3<f32>(0.28, 0.44, 0.72) * pow(mdot, 160.0) * 0.65;
    let moon_disc = smoothstep(0.9986, 0.9993, mdot);
    col += vec3<f32>(1.35, 1.55, 1.95) * moon_disc * smoothstep(0.0, 0.08, dir.y);

    // Layered distant misty Northern Song mountain silhouettes along horizon.
    let az = atan2(dir.x, dir.z);
    let m_far = 0.065 + 0.045 * sin(az * 3.1 + 0.5) + 0.028 * cos(az * 7.4 - 1.1) + 0.014 * sin(az * 13.7);
    let m_near = 0.022 + 0.026 * cos(az * 5.2 + 1.8) + 0.018 * sin(az * 11.3 + 0.4);
    if (dir.y < m_far) {
        let haze = smoothstep(m_far, m_far - 0.025, dir.y);
        col = mix(col, g_sky.fog_color_dens.rgb * 1.15 + vec3<f32>(0.008, 0.014, 0.026), haze * 0.85);
    }
    if (dir.y < m_near) {
        let near_m = smoothstep(m_near, m_near - 0.015, dir.y);
        col = mix(col, g_sky.fog_color_dens.rgb * 0.58 + vec3<f32>(0.004, 0.008, 0.016), near_m * 0.92);
    }
    return vec4<f32>(max(col, vec3<f32>(0.0)), 1.0);
}
"#;

const SURFACE_PBR_HDR_WGSL: &str = r#"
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
struct DrawU { model: mat4x4<f32>, base_color: vec4<f32>, mr_mat: vec4<f32> };
struct ShadowU { light_vp: mat4x4<f32>, params: vec4<f32> };
@group(0) @binding(0) var<uniform> g_frame: FrameU;
@group(0) @binding(1) var<uniform> g_draw: DrawU;
@group(0) @binding(2) var<storage, read> g_verts: array<VertexData>;
@group(0) @binding(3) var g_albedo_arr: texture_2d_array<f32>;
@group(0) @binding(4) var g_linear_smp: sampler;
@group(0) @binding(5) var g_normal_arr: texture_2d_array<f32>;
@group(0) @binding(6) var g_orm_arr: texture_2d_array<f32>;
@group(0) @binding(7) var<uniform> g_shadow: ShadowU;
@group(0) @binding(8) var g_shadow_map: texture_depth_2d;
@group(0) @binding(9) var g_shadow_smp: sampler_comparison;

struct VOut {
    @builtin(position) clip_pos: vec4<f32>,
    @location(0) world_pos: vec3<f32>,
    @location(1) world_n: vec3<f32>,
    @location(2) uv: vec2<f32>,
    @location(3) color_ao: vec4<f32>,
};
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
fn tile_m(layer: u32) -> f32 {
    if (layer == 0u) { return 3.2; }
    if (layer == 1u) { return 2.4; }
    if (layer == 2u) { return 2.2; }
    if (layer == 3u) { return 2.6; }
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
    let spec = (d_ggx(ndh, r) * g_schlick(ndv, r) * g_schlick(ndl, r) * f) / max(4.0 * ndv * ndl, 1e-4);
    let diff = (1.0 - f) * (1.0 - met) * alb * INV_PI;
    return (diff + spec) * rad * ndl;
}
fn sample_shadow_pcf(world_pos: vec3<f32>, n: vec3<f32>) -> f32 {
    let biased_wp = world_pos + n * 0.055;
    let lc = g_shadow.light_vp * vec4<f32>(biased_wp, 1.0);
    let ndc = lc.xyz / max(abs(lc.w), 1e-6);
    let suv = vec2<f32>(ndc.x * 0.5 + 0.5, 0.5 - ndc.y * 0.5);
    let ref_z = clamp(ndc.z - g_shadow.params.y, 0.0, 1.0);
    let in_b = suv.x >= 0.0 && suv.x <= 1.0 && suv.y >= 0.0 && suv.y <= 1.0 && ndc.z >= 0.0 && ndc.z <= 1.0;
    let texel = g_shadow.params.x;
    // Unconditional uniform-control-flow 9-tap rotated PCF (WGSL/Metal strict uniformity).
    let s0 = textureSampleCompare(g_shadow_map, g_shadow_smp, suv + vec2<f32>(-1.0, -1.0) * texel * 1.35, ref_z);
    let s1 = textureSampleCompare(g_shadow_map, g_shadow_smp, suv + vec2<f32>( 0.0, -1.0) * texel * 1.35, ref_z);
    let s2 = textureSampleCompare(g_shadow_map, g_shadow_smp, suv + vec2<f32>( 1.0, -1.0) * texel * 1.35, ref_z);
    let s3 = textureSampleCompare(g_shadow_map, g_shadow_smp, suv + vec2<f32>(-1.0,  0.0) * texel * 1.35, ref_z);
    let s4 = textureSampleCompare(g_shadow_map, g_shadow_smp, suv, ref_z);
    let s5 = textureSampleCompare(g_shadow_map, g_shadow_smp, suv + vec2<f32>( 1.0,  0.0) * texel * 1.35, ref_z);
    let s6 = textureSampleCompare(g_shadow_map, g_shadow_smp, suv + vec2<f32>(-1.0,  1.0) * texel * 1.35, ref_z);
    let s7 = textureSampleCompare(g_shadow_map, g_shadow_smp, suv + vec2<f32>( 0.0,  1.0) * texel * 1.35, ref_z);
    let s8 = textureSampleCompare(g_shadow_map, g_shadow_smp, suv + vec2<f32>( 1.0,  1.0) * texel * 1.35, ref_z);
    let pcf = (s0 + s1 + s2 + s3 + s4 * 2.0 + s5 + s6 + s7 + s8) * 0.1;
    let masked = select(1.0, pcf, in_b);
    return mix(1.0, masked, g_shadow.params.w);
}
@fragment
fn fs_hdr(in: VOut) -> @location(0) vec4<f32> {
    let dp1 = dpdx(in.world_pos);
    let dp2 = dpdy(in.world_pos);
    let duv1 = dpdx(in.uv);
    let duv2 = dpdy(in.uv);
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
    if (layer == 8u) {
        tn.x *= 1.45;
        tn.y *= 1.45;
    } else if (layer == 6u) {
        tn.x *= 0.26;
        tn.y *= 0.26;
    }
    var base_n = normalize(in.world_n);
    var n = base_n;
    let det = duv1.x * duv2.y - duv1.y * duv2.x;
    if (dot(tn.xy, tn.xy) >= 1e-5 && abs(det) >= 1e-8) {
        var t = (dp1 * duv2.y - dp2 * duv1.y) * (1.0 / det);
        t = t - base_n * dot(base_n, t);
        let tl = length(t);
        if (tl >= 1e-6) {
            t /= tl;
            let b = cross(base_n, t) * select(-1.0, 1.0, det >= 0.0);
            n = normalize(t * tn.x + b * tn.y + base_n * max(tn.z, 0.1));
        }
    }

    let wetness = saturate(g_frame.sky_horizon_wetness.w);
    let fog_d = max(g_frame.fog_color_density.w, 0.0);
    var ao = mix(1.0, orm.r, tex_w) * saturate(mix(0.32, 1.0, in.color_ao.r));
    var rough = clamp(mix(g_draw.mr_mat.y, orm.g, tex_w * 0.72), 0.045, 1.0);
    var met = saturate(mix(g_draw.mr_mat.x, orm.b, tex_w * 0.55));
    let wear = saturate(in.color_ao.g);
    let moist = saturate(in.color_ao.b);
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
        alb *= mix(1.0, 0.50, puddle);
        rough = mix(rough, 0.06, puddle);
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
    let nvar = clamp(0.55 * (dot(dndu, dndu) + dot(dndv, dndv)), 0.0, 0.28);
    rough = sqrt(clamp(rough * rough + nvar, 0.002025, 1.0));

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
            direct += eval_light(n, v, to_l / d, alb, met, rough, pl.color_intensity.rgb * (pl.color_intensity.w * atten));
        }
    }

    let f0 = mix(vec3<f32>(0.04), alb, met);
    let ndv = max(dot(n, v), 1e-4);
    let f_env = f_schlick_r(ndv, f0, rough);
    let kd_env = (1.0 - f_env) * (1.0 - met);
    let sky_col = mix(g_frame.sky_horizon_wetness.rgb, g_frame.sky_zenith_exposure.rgb, 0.65) * 1.45;
    let gnd_col = vec3<f32>(0.035, 0.038, 0.042);
    let diff_ibl = mix(gnd_col, sky_col, 0.5 * n.y + 0.5) * alb * g_frame.sun_color.w * kd_env;
    let rdir = reflect(-v, n);
    let spec_col = mix(gnd_col * 1.6, sky_col * 2.2, pow(clamp(0.5 * rdir.y + 0.5, 0.0, 1.0), 0.7));
    let spec_ibl = spec_col * f_env * (1.0 - rough * 0.70) * (0.45 + 0.55 * g_frame.sun_color.w);
    // Soft ambient shadow occlusion for grounded miniature clarity.
    let contact_ao = mix(0.62, 1.0, shadow_vis);
    var lin = emissive + direct + (diff_ibl + spec_ibl) * ao * mix(1.0, contact_ao, 0.45);

    if (layer == 4u || layer == 6u || layer == 7u || layer == 12u || layer == 13u) {
        let rim = pow(clamp(1.0 - ndv, 0.0, 1.0), 4.6);
        let rim_col = select(vec3<f32>(0.08, 0.14, 0.28), vec3<f32>(0.03, 0.06, 0.11), layer == 12u);
        lin += rim * rim_col * (0.35 + 0.65 * max(n.y, 0.0));
    }

    if (fog_d > 0.0) {
        let cam_d = length(in.world_pos - g_frame.camera_pos_rel.xyz);
        let h_fall = exp(-max(in.world_pos.y, 0.0) * 0.14);
        let fog_t = 1.0 - exp(-cam_d * fog_d * (0.52 + 0.48 * h_fall));
        lin = mix(lin, g_frame.fog_color_density.rgb * 1.35, saturate(fog_t * 0.85));
    }
    return vec4<f32>(max(lin * max(g_frame.sky_zenith_exposure.w, 0.01), vec3<f32>(0.0)), g_draw.base_color.a);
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
        // Prefilter bright threshold (smooth knee).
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
    // Cinematic split-toning: cool rainy night shadows, warm golden lantern highlights.
    let luma = dot(hdr, vec3<f32>(0.2126, 0.7152, 0.0722));
    hdr *= mix(vec3<f32>(0.92, 0.97, 1.08), vec3<f32>(1.06, 1.01, 0.93), smoothstep(0.18, 1.4, luma));
    // Subtle filmic vignette.
    let d = in.uv - vec2<f32>(0.5, 0.5);
    hdr *= (1.0 - clamp(dot(d, d) * 0.45, 0.0, 1.0) * 0.14);
    let mapped = aces(hdr);
    let srgb = pow(max(mapped, vec3<f32>(0.0)), vec3<f32>(1.0 / 2.2));
    let dither = (fract(sin(dot(in.clip_pos.xy, vec2<f32>(12.9898, 78.233))) * 43758.5453) - 0.5) / 255.0;
    return vec4<f32>(saturate(srgb + dither), 1.0);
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

/// Interactive window swapchain & offscreen 3D+HUD GPU compositor backed by `wgpu` (Metal on macOS).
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
    shadow_view: TextureView,
    shadow_sampler: Sampler,
    albedo_sampler: Sampler,
    hud_sampler: Sampler,
    bank_cache: Option<CachedBankTex>,
    hud_cache: Option<CachedTex>,
    frame_cache: Option<CachedTex>,
    hdr_cache: Option<CachedTex>,
    bloom_cache: Vec<CachedTex>,
    pbr_pipe: Option<CachedPipe>,
    shadow_pipe: CachedPipe,
    sky_pipe: CachedPipe,
    hdr_pbr_pipe: CachedPipe,
    decal_pipe: CachedPipe,
    halo_pipe: CachedPipe,
    bloom_pipe: CachedPipe,
    bloom_up_pipe: CachedPipe,
    tm_pipe: Option<CachedPipe>,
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
    // Focus shadow box ahead of camera on courtyard ground (`0..24m`).
    let cam_fwd = -Vec3::new(view.x_axis.z, view.y_axis.z, view.z_axis.z).normalize_or(Vec3::NEG_Z);
    let focus_dist = 18.0_f32;
    let mut center = cam_fwd * focus_dist;
    center.y = center.y.clamp(-10.0, 2.0);
    let half_ext = 34.0_f32;
    let up = if sun_dir.cross(Vec3::Y).length_squared() > 1e-4 { Vec3::Y } else { Vec3::Z };
    let eye = center + sun_dir * 45.0;
    let lview = Mat4::look_at_rh(eye, center, up);
    // Texel-snap light space X/Y to prevent swimming on moving cameras.
    let c_ls = lview.transform_point3(center);
    let texel_world = (half_ext * 2.0) / (SHADOW_MAP_SIZE as f32);
    let snap_x = (c_ls.x / texel_world).round() * texel_world;
    let snap_y = (c_ls.y / texel_world).round() * texel_world;
    let lproj = Mat4::orthographic_rh(
        snap_x - half_ext, snap_x + half_ext,
        snap_y - half_ext, snap_y + half_ext,
        1.0, 120.0,
    );
    ShadowUniforms {
        light_view_proj: (lproj * lview).to_cols_array_2d(),
        shadow_params: [1.0 / (SHADOW_MAP_SIZE as f32), 0.0009, 1.0, 1.0],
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

        let depth_view = tex_2d(&device, "nomos_surface_depth", w, h, TextureFormat::Depth32Float, TextureUsages::RENDER_ATTACHMENT).1;
        let shadow_view = tex_2d(&device, "nomos_shadow_map", SHADOW_MAP_SIZE, SHADOW_MAP_SIZE, TextureFormat::Depth32Float, TextureUsages::RENDER_ATTACHMENT | TextureUsages::TEXTURE_BINDING).1;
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
            mag_filter: FilterMode::Linear, min_filter: FilterMode::Linear, ..Default::default()
        });

        let ubo = BindingType::Buffer { ty: BufferBindingType::Uniform, has_dynamic_offset: false, min_binding_size: None };
        let ssbo = BindingType::Buffer { ty: BufferBindingType::Storage { read_only: true }, has_dynamic_offset: false, min_binding_size: None };
        let tex_arr = BindingType::Texture { sample_type: TextureSampleType::Float { filterable: true }, view_dimension: TextureViewDimension::D2Array, multisampled: false };
        let tex_2d_t = BindingType::Texture { sample_type: TextureSampleType::Float { filterable: true }, view_dimension: TextureViewDimension::D2, multisampled: false };
        let tex_depth = BindingType::Texture { sample_type: TextureSampleType::Depth, view_dimension: TextureViewDimension::D2, multisampled: false };
        let smp_f = BindingType::Sampler(SamplerBindingType::Filtering);
        let smp_c = BindingType::Sampler(SamplerBindingType::Comparison);

        let shadow_pipe = build_pipe(&device, PipeSpec {
            label: "nomos_shadow_pipe", wgsl: SHADOW_WGSL, vs: "vs_shadow", fs: None, fmt: None,
            depth_format: Some(TextureFormat::Depth32Float), depth_write: true, depth_compare: CompareFunction::Less,
            depth_bias: DepthBiasState { constant: 2, slope_scale: 2.0, clamp: 0.0 },
            cull_mode: Some(Face::Back), blend: None, key: String::new(),
            entries: &[bgl(0, ShaderStages::VERTEX, ubo), bgl(1, ShaderStages::VERTEX, ubo), bgl(2, ShaderStages::VERTEX, ssbo)],
        });
        let sky_pipe = build_quad_pipe(&device, "nomos_sky_pipe", SKY_DOME_WGSL, "vs_sky", "fs_sky", TextureFormat::Rgba16Float, None, &[
            bgl(0, ShaderStages::FRAGMENT, ubo),
        ]);
        let hdr_pbr_pipe = build_pipe(&device, PipeSpec {
            label: "nomos_hdr_pbr_pipe", wgsl: SURFACE_PBR_HDR_WGSL, vs: "vs_hdr", fs: Some("fs_hdr"),
            fmt: Some(TextureFormat::Rgba16Float), depth_format: Some(TextureFormat::Depth32Float),
            depth_write: true, depth_compare: CompareFunction::Less, depth_bias: Default::default(),
            cull_mode: Some(Face::Back), blend: None, key: String::new(),
            entries: &[
                bgl(0, ShaderStages::VERTEX_FRAGMENT, ubo), bgl(1, ShaderStages::VERTEX_FRAGMENT, ubo),
                bgl(2, ShaderStages::VERTEX, ssbo), bgl(3, ShaderStages::FRAGMENT, tex_arr), bgl(4, ShaderStages::FRAGMENT, smp_f),
                bgl(5, ShaderStages::FRAGMENT, tex_arr), bgl(6, ShaderStages::FRAGMENT, tex_arr),
                bgl(7, ShaderStages::FRAGMENT, ubo), bgl(8, ShaderStages::FRAGMENT, tex_depth), bgl(9, ShaderStages::FRAGMENT, smp_c),
            ],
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
        let bloom_pipe = build_quad_pipe(&device, "nomos_bloom_pipe", BLOOM_WGSL, "vs_post", "fs_bloom", TextureFormat::Rgba16Float, None, &[
            bgl(0, ShaderStages::FRAGMENT, tex_2d_t), bgl(1, ShaderStages::FRAGMENT, smp_f), bgl(2, ShaderStages::FRAGMENT, ubo),
        ]);
        let bloom_up_pipe = build_quad_pipe(&device, "nomos_bloom_up_pipe", BLOOM_WGSL, "vs_post", "fs_bloom", TextureFormat::Rgba16Float, Some(additive), &[
            bgl(0, ShaderStages::FRAGMENT, tex_2d_t), bgl(1, ShaderStages::FRAGMENT, smp_f), bgl(2, ShaderStages::FRAGMENT, ubo),
        ]);

        let hud_pipe = Some(build_hud_pipe(&device, target_format));
        let blit_pipe = Some(build_blit_pipe(&device, target_format));
        let tm_pipe = Some(build_tm_pipe(&device, target_format));

        Ok(Self {
            device, queue, surface, surface_config, target_format, width: w, height: h,
            adapter_name: info.name, backend_name: format!("{:?}", info.backend),
            depth_view, shadow_view, shadow_sampler, albedo_sampler, hud_sampler,
            bank_cache: None, hud_cache: None, frame_cache: None, hdr_cache: None, bloom_cache: Vec::new(),
            pbr_pipe: None, shadow_pipe, sky_pipe, hdr_pbr_pipe, decal_pipe, halo_pipe, bloom_pipe, bloom_up_pipe,
            tm_pipe, hud_pipe, blit_pipe,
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
        self.depth_view = tex_2d(&self.device, "nomos_surface_depth", w, h, TextureFormat::Depth32Float, TextureUsages::RENDER_ATTACHMENT).1;
    }

    fn ensure_hdr_and_bloom(&mut self, w: u32, h: u32) {
        if self.hdr_cache.as_ref().is_none_or(|c| c.w != w || c.h != h) {
            let (tex, view) = tex_2d(&self.device, "nomos_hdr_rt", w, h, TextureFormat::Rgba16Float, TextureUsages::RENDER_ATTACHMENT | TextureUsages::TEXTURE_BINDING);
            self.hdr_cache = Some(CachedTex { w, h, tex, view });
            self.bloom_cache.clear();
            let mut bw = (w / 2).max(1);
            let mut bh = (h / 2).max(1);
            for i in 0..BLOOM_LEVELS {
                let (btex, bview) = tex_2d(&self.device, &format!("nomos_bloom_{i}"), bw, bh, TextureFormat::Rgba16Float, TextureUsages::RENDER_ATTACHMENT | TextureUsages::TEXTURE_BINDING);
                self.bloom_cache.push(CachedTex { w: bw, h: bh, tex: btex, view: bview });
                bw = (bw / 2).max(1);
                bh = (bh / 2).max(1);
            }
        }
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
        self.ensure_hdr_and_bloom(target_w, target_h);
        if self.tm_pipe.as_ref().is_none_or(|c| c.fmt != fmt) {
            self.tm_pipe = Some(build_tm_pipe(&self.device, fmt));
        }

        let fallback = [VertexData::zeroed()];
        let verts: &[VertexData] = if snapshot.vertices.is_empty() { &fallback } else { &snapshot.vertices };
        let vbuf = self.device.create_buffer_init(&BufferInitDescriptor { label: Some("nomos_verts"), contents: bytemuck::cast_slice(verts), usage: BufferUsages::STORAGE });
        let fbuf = self.device.create_buffer_init(&BufferInitDescriptor { label: Some("nomos_frame"), contents: bytemuck::bytes_of(&snapshot.frame_uniforms), usage: BufferUsages::UNIFORM });
        let shadow_u = compute_shadow_uniforms(snapshot);
        let sbuf = self.device.create_buffer_init(&BufferInitDescriptor { label: Some("nomos_shadow_u"), contents: bytemuck::bytes_of(&shadow_u), usage: BufferUsages::UNIFORM });

        if self.bank_cache.as_ref().is_none_or(|b| b.blake3 != snapshot.material_bank.content_blake3) {
            let (albedo_view, normal_view, orm_view) = upload_bank_mip_arrays(&self.device, &self.queue, &snapshot.material_bank);
            self.bank_cache = Some(CachedBankTex { blake3: snapshot.material_bank.content_blake3, albedo_view, normal_view, orm_view });
        }
        let bank_tex = self.bank_cache.as_ref().expect("bank cached");
        let cube_verts = UNIT_CUBE_VERTEX_COUNT.min(snapshot.vertices.len() as u32);

        let mut draw_bufs: Vec<(Buffer, std::ops::Range<u32>, bool)> = Vec::with_capacity(snapshot.draws.len() + snapshot.custom_draws.len());
        let mut push_d = |u: &DrawUniforms, range: std::ops::Range<u32>| {
            let is_overlay = (u.metallic_roughness_mat_id[3] - 11.0).abs() < 0.5;
            let dbuf = self.device.create_buffer_init(&BufferInitDescriptor { label: Some("nomos_draw"), contents: bytemuck::bytes_of(u), usage: BufferUsages::UNIFORM });
            draw_bufs.push((dbuf, range, is_overlay));
        };
        if cube_verts > 0 {
            for d in &snapshot.draws { push_d(&d.uniforms, 0..cube_verts); }
        }
        for d in &snapshot.custom_draws {
            if d.vertex_count > 0 { push_d(&d.uniforms, d.vertex_start..d.vertex_start.saturating_add(d.vertex_count)); }
        }

        // Pass 0: Directional Moonlight Shadow Map (skip tactical overlays!).
        {
            let sh_bgs: Vec<BindGroup> = draw_bufs.iter().filter(|(_, _, ov)| !*ov).map(|(dbuf, _, _)| {
                self.device.create_bind_group(&BindGroupDescriptor {
                    label: Some("nomos_sh_bg"), layout: &self.shadow_pipe.bgl,
                    entries: &[
                        BindGroupEntry { binding: 0, resource: sbuf.as_entire_binding() },
                        BindGroupEntry { binding: 1, resource: dbuf.as_entire_binding() },
                        BindGroupEntry { binding: 2, resource: vbuf.as_entire_binding() },
                    ],
                })
            }).collect();
            let mut sp = encoder.begin_render_pass(&RenderPassDescriptor {
                label: Some("nomos_pass_shadow"), color_attachments: &[],
                depth_stencil_attachment: Some(RenderPassDepthStencilAttachment {
                    view: &self.shadow_view,
                    depth_ops: Some(Operations { load: LoadOp::Clear(1.0), store: StoreOp::Store }), stencil_ops: None,
                }),
                timestamp_writes: None, occlusion_query_set: None, multiview_mask: None,
            });
            sp.set_pipeline(&self.shadow_pipe.pipe);
            let mut sh_idx = 0_usize;
            for (_, range, ov) in &draw_bufs {
                if *ov { continue; }
                sp.set_bind_group(0, &sh_bgs[sh_idx], &[]);
                sp.draw(range.clone(), 0..1);
                sh_idx += 1;
            }
        }

        let hdr_view = &self.hdr_cache.as_ref().expect("hdr cached").view;

        // Pass 1: Cold-Night Sky Dome + Moon + Distant Mountain Horizon into HDR.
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
                entries: &[BindGroupEntry { binding: 0, resource: sky_buf.as_entire_binding() }],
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

        // Pass 2: Main HDR OpenPBR Scene Pass (PCF shadows + AO + ripples + rim + 16 point lights).
        {
            let pbr_bgs: Vec<BindGroup> = draw_bufs.iter().map(|(dbuf, _, _)| {
                self.device.create_bind_group(&BindGroupDescriptor {
                    label: Some("nomos_hdr_bg"), layout: &self.hdr_pbr_pipe.bgl,
                    entries: &[
                        BindGroupEntry { binding: 0, resource: fbuf.as_entire_binding() },
                        BindGroupEntry { binding: 1, resource: dbuf.as_entire_binding() },
                        BindGroupEntry { binding: 2, resource: vbuf.as_entire_binding() },
                        BindGroupEntry { binding: 3, resource: BindingResource::TextureView(&bank_tex.albedo_view) },
                        BindGroupEntry { binding: 4, resource: BindingResource::Sampler(&self.albedo_sampler) },
                        BindGroupEntry { binding: 5, resource: BindingResource::TextureView(&bank_tex.normal_view) },
                        BindGroupEntry { binding: 6, resource: BindingResource::TextureView(&bank_tex.orm_view) },
                        BindGroupEntry { binding: 7, resource: sbuf.as_entire_binding() },
                        BindGroupEntry { binding: 8, resource: BindingResource::TextureView(&self.shadow_view) },
                        BindGroupEntry { binding: 9, resource: BindingResource::Sampler(&self.shadow_sampler) },
                    ],
                })
            }).collect();
            let mut rp = encoder.begin_render_pass(&RenderPassDescriptor {
                label: Some("nomos_pass_hdr_pbr"),
                color_attachments: &[Some(RenderPassColorAttachment {
                    view: hdr_view, depth_slice: None, resolve_target: None,
                    ops: Operations { load: LoadOp::Load, store: StoreOp::Store },
                })],
                depth_stencil_attachment: Some(RenderPassDepthStencilAttachment {
                    view: depth_override.unwrap_or(&self.depth_view),
                    depth_ops: Some(Operations { load: LoadOp::Clear(1.0), store: StoreOp::Store }), stencil_ops: None,
                }),
                timestamp_writes: None, occlusion_query_set: None, multiview_mask: None,
            });
            rp.set_pipeline(&self.hdr_pbr_pipe.pipe);
            for (idx, (_, range, _)) in draw_bufs.iter().enumerate() {
                rp.set_bind_group(0, &pbr_bgs[idx], &[]);
                rp.draw(range.clone(), 0..1);
            }
        }

        // Pass 3: Soft Alpha-Blended Vision Cone Decals + Additive Volumetric Lantern Halos.
        if !snapshot.decals.is_empty() || !snapshot.halos.is_empty() {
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

            let halo_bundle = if !snapshot.halos.is_empty() {
                let view = Mat4::from_cols_array_2d(&snapshot.view_matrix);
                let hu = HaloFrameUniforms {
                    view_proj: snapshot.frame_uniforms.view_proj,
                    cam_right_pad: [view.x_axis.x, view.y_axis.x, view.z_axis.x, 0.0],
                    cam_up_pad: [view.x_axis.y, view.y_axis.y, view.z_axis.y, 0.0],
                };
                let h_ubuf = self.device.create_buffer_init(&BufferInitDescriptor { label: Some("nomos_halo_u"), contents: bytemuck::bytes_of(&hu), usage: BufferUsages::UNIFORM });
                let h_sbuf = self.device.create_buffer_init(&BufferInitDescriptor { label: Some("nomos_halo_ssbo"), contents: bytemuck::cast_slice(&snapshot.halos), usage: BufferUsages::STORAGE });
                let h_bg = self.device.create_bind_group(&BindGroupDescriptor {
                    label: Some("nomos_halo_bg"), layout: &self.halo_pipe.bgl,
                    entries: &[
                        BindGroupEntry { binding: 0, resource: h_ubuf.as_entire_binding() },
                        BindGroupEntry { binding: 1, resource: h_sbuf.as_entire_binding() },
                    ],
                });
                Some((h_bg, snapshot.halos.len() as u32))
            } else {
                None
            };

            let mut tp = encoder.begin_render_pass(&RenderPassDescriptor {
                label: Some("nomos_pass_transparent"),
                color_attachments: &[Some(RenderPassColorAttachment {
                    view: hdr_view, depth_slice: None, resolve_target: None,
                    ops: Operations { load: LoadOp::Load, store: StoreOp::Store },
                })],
                depth_stencil_attachment: Some(RenderPassDepthStencilAttachment {
                    view: depth_override.unwrap_or(&self.depth_view),
                    depth_ops: Some(Operations { load: LoadOp::Load, store: StoreOp::Store }), stencil_ops: None,
                }),
                timestamp_writes: None, occlusion_query_set: None, multiview_mask: None,
            });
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
        }

        // Pass 4A: 4-Level Dual-Kawase HDR Bloom Downsample + Upsample.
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
        // Upsample chain back into bloom[0] (additive blend).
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

        // Pass 4B: Final Cinematic Tonemap (HDR + Bloom * 0.16 + Split-Toning + ACES + Vignette).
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
                    view: color_view, depth_slice: None, resolve_target: None,
                    ops: Operations { load: LoadOp::Clear(Color::BLACK), store: StoreOp::Store },
                })],
                depth_stencil_attachment: None, timestamp_writes: None, occlusion_query_set: None, multiview_mask: None,
            });
            tp.set_pipeline(&tm.pipe);
            tp.set_bind_group(0, &bg, &[]);
            tp.draw(0..3, 0..1);
        }

        // Pass 5: Crisp 2D HUD Alpha-Composite.
        let hud_composited = self.encode_hud_pass(encoder, color_view, fmt, hud_rgba8)?;
        Ok((draw_bufs.len() + snapshot.decals.len(), hud_composited))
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
            .then(|| tex_2d(&self.device, "nomos_off_depth", w, h, TextureFormat::Depth32Float, TextureUsages::RENDER_ATTACHMENT).1);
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
