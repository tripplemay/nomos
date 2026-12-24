// Nomos Engine v2.0 — Unified Slang PBR Shader (Day 4-5 Dual-Track Specification)
//
// Enforces architectural invariants:
// 1. Separated `Texture2D<float4>` + static `SamplerState` (zero combined sampler2D).
// 2. Compile-time `IMaterialFetch` specialization:
//      - `NOMOS_MATERIAL_BINDLESS == 1` -> macOS Metal 4/3 track
//      - `NOMOS_MATERIAL_BINDLESS == 0` -> WebGPU distilled atlas track
// 3. Vertex pulling via `StructuredBuffer<VertexData>` to eliminate vertex-layout drift.
// 4. Compiled with `-matrix-layout-column-major` to match `glam::Mat4` verbatim.

#ifndef NOMOS_MATERIAL_BINDLESS
#define NOMOS_MATERIAL_BINDLESS 0
#endif

static const float PI = 3.14159265359;

struct VertexData {
    float4 pos_u;  // xyz = local position, w = u
    float4 norm_v; // xyz = local normal,   w = v
};

struct FrameUniforms {
    float4x4 view_proj;
    float4 sun_dir_intensity; // xyz = normalized direction toward sun, w = intensity
    float4 sun_color;         // rgb = linear sun color, w = ambient intensity
    float4 camera_pos_rel;    // xyz = camera-relative eye position (0,0,0 in LWC)
};

struct DrawUniforms {
    float4x4 model;
    float4 base_color;                 // rgb = linear albedo multiplier, w = alpha
    float4 metallic_roughness_mat_id;  // x = metallic, y = roughness, z = tex_weight, w = material_id
};

struct MaterialSample {
    float3 albedo;
    float metallic;
    float roughness;
};

interface IMaterialFetch {
    MaterialSample fetch(float2 uv, float4 baseColor, float4 mrMatId);
};

[[vk::binding(0, 0)]]
ConstantBuffer<FrameUniforms> g_frame;

[[vk::binding(1, 0)]]
ConstantBuffer<DrawUniforms> g_draw;

[[vk::binding(2, 0)]]
StructuredBuffer<VertexData> g_vertices;

[[vk::binding(3, 0)]]
Texture2D<float4> g_albedo_tex;

[[vk::binding(4, 0)]]
SamplerState g_linear_sampler;

struct DesktopBindlessMaterialFetch : IMaterialFetch {
    MaterialSample fetch(float2 uv, float4 baseColor, float4 mrMatId) {
        float3 tex_rgb = g_albedo_tex.Sample(g_linear_sampler, uv).rgb;
        float tex_weight = saturate(mrMatId.z);
        MaterialSample s;
        s.albedo = baseColor.rgb * lerp(float3(1.0, 1.0, 1.0), tex_rgb, tex_weight);
        s.metallic = saturate(mrMatId.x);
        s.roughness = clamp(mrMatId.y, 0.045, 1.0);
        return s;
    }
};

struct WebGpuAtlasMaterialFetch : IMaterialFetch {
    MaterialSample fetch(float2 uv, float4 baseColor, float4 mrMatId) {
        // Sub-atlas transform hooks here during Phase 2 WebGPU baking distillation.
        float2 atlas_uv = frac(uv);
        float3 tex_rgb = g_albedo_tex.Sample(g_linear_sampler, atlas_uv).rgb;
        float tex_weight = saturate(mrMatId.z);
        MaterialSample s;
        s.albedo = baseColor.rgb * lerp(float3(1.0, 1.0, 1.0), tex_rgb, tex_weight);
        s.metallic = saturate(mrMatId.x);
        s.roughness = clamp(mrMatId.y, 0.045, 1.0);
        return s;
    }
};

MaterialSample evaluate_material<T : IMaterialFetch>(
    T fetcher,
    float2 uv,
    float4 baseColor,
    float4 mrMatId
) {
    return fetcher.fetch(uv, baseColor, mrMatId);
}

struct VertexOut {
    float4 clip_pos : SV_Position;
    float3 world_pos : TEXCOORD0;
    float3 world_normal : TEXCOORD1;
    float2 uv : TEXCOORD2;
};

[shader("vertex")]
VertexOut vs_main(uint vid : SV_VertexID) {
    VertexData v = g_vertices[vid];
    float4 world_p = mul(g_draw.model, float4(v.pos_u.xyz, 1.0));
    float3 world_n = mul((float3x3)g_draw.model, v.norm_v.xyz);

    VertexOut out_v;
    out_v.clip_pos = mul(g_frame.view_proj, world_p);
    out_v.world_pos = world_p.xyz;
    out_v.world_normal = normalize(world_n);
    out_v.uv = float2(v.pos_u.w, v.norm_v.w);
    return out_v;
}

float distribution_ggx(float n_dot_h, float roughness) {
    float a = roughness * roughness;
    float a2 = a * a;
    float denom = n_dot_h * n_dot_h * (a2 - 1.0) + 1.0;
    return a2 / max(PI * denom * denom, 1e-5);
}

float geometry_schlick_ggx(float n_dot_v, float roughness) {
    float r = roughness + 1.0;
    float k = (r * r) / 8.0;
    return n_dot_v / max(n_dot_v * (1.0 - k) + k, 1e-5);
}

float3 fresnel_schlick(float cos_theta, float3 f0) {
    return f0 + (1.0 - f0) * pow(clamp(1.0 - cos_theta, 0.0, 1.0), 5.0);
}

float3 aces_filmic_tonemap(float3 x) {
    const float a = 2.51;
    const float b = 0.03;
    const float c = 2.43;
    const float d = 0.59;
    const float e = 0.14;
    return clamp((x * (a * x + b)) / (x * (c * x + d) + e), 0.0, 1.0);
}

[shader("fragment")]
float4 fs_main(VertexOut input) : SV_Target {
#if NOMOS_MATERIAL_BINDLESS
    DesktopBindlessMaterialFetch fetcher;
#else
    WebGpuAtlasMaterialFetch fetcher;
#endif
    MaterialSample mat = evaluate_material(
        fetcher,
        input.uv,
        g_draw.base_color,
        g_draw.metallic_roughness_mat_id
    );

    float3 n = normalize(input.world_normal);
    float3 v = normalize(g_frame.camera_pos_rel.xyz - input.world_pos);
    float3 l = normalize(g_frame.sun_dir_intensity.xyz);
    float3 h = normalize(v + l);

    float n_dot_l = max(dot(n, l), 0.0);
    float n_dot_v = max(dot(n, v), 1e-4);
    float n_dot_h = max(dot(n, h), 0.0);
    float h_dot_v = max(dot(h, v), 0.0);

    float3 f0 = lerp(float3(0.04, 0.04, 0.04), mat.albedo, mat.metallic);
    float ndf = distribution_ggx(n_dot_h, mat.roughness);
    float g = geometry_schlick_ggx(n_dot_v, mat.roughness)
            * geometry_schlick_ggx(n_dot_l, mat.roughness);
    float3 f = fresnel_schlick(h_dot_v, f0);

    float3 spec = (ndf * g * f) / max(4.0 * n_dot_v * n_dot_l, 1e-4);
    float3 kd = (1.0 - f) * (1.0 - mat.metallic);
    float3 diffuse = kd * mat.albedo / PI;

    float3 radiance = g_frame.sun_color.rgb * g_frame.sun_dir_intensity.w;
    float3 direct = (diffuse + spec) * radiance * n_dot_l;

    // Hemisphere sky/ground fill matching Northern Song twilight palette.
    float sky_mix = 0.5 * n.y + 0.5;
    float3 sky_col = float3(0.24, 0.31, 0.45);
    float3 ground_col = float3(0.09, 0.08, 0.07);
    float3 ambient = lerp(ground_col, sky_col, sky_mix) * mat.albedo * g_frame.sun_color.w;

    float3 linear_rgb = direct + ambient;
    float3 mapped = aces_filmic_tonemap(linear_rgb);
    float3 srgb = pow(max(mapped, 0.0), float3(1.0 / 2.2, 1.0 / 2.2, 1.0 / 2.2));
    return float4(srgb, g_draw.base_color.a);
}
