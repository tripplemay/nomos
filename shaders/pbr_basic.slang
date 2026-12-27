// Nomos Engine v2.0 — Unified Slang Multi-Material OpenPBR Shader (Phase A1)
//
// Enforces architectural invariants:
// 1. Separated `Texture2DArray<float4>` (Albedo / Normal / ORM) + static `SamplerState`.
// 2. Compile-time `IMaterialFetch` specialization:
//      - `NOMOS_MATERIAL_BINDLESS == 1` -> macOS Metal 4/3 track
//      - `NOMOS_MATERIAL_BINDLESS == 0` -> WebGPU distilled atlas track
// 3. Vertex pulling via `StructuredBuffer<VertexData>` to eliminate vertex-layout drift.
// 4. Compiled with `-matrix-layout-column-major` to match `glam::Mat4` verbatim.

#ifndef NOMOS_MATERIAL_BINDLESS
#define NOMOS_MATERIAL_BINDLESS 0
#endif

static const float PI = 3.14159265359;
static const float INV_PI = 0.31830988618;
static const uint MAX_POINT_LIGHTS = 16u;

struct VertexData {
    float4 pos_u;    // xyz = local position, w = u
    float4 norm_v;   // xyz = local normal,   w = v
    float4 color_ao; // r = baked_ao, g = edge_wear, b = ground_moisture, a = mask/alpha
};

struct PointLightGpu {
    float4 pos_radius;      // xyz = camera-relative position (m), w = radius (m)
    float4 color_intensity; // rgb = linear color, w = intensity
};

struct FrameUniforms {
    float4x4 view_proj;
    float4 sun_dir_intensity;   // xyz = normalized direction toward sun/moon, w = intensity
    float4 sun_color;           // rgb = linear sun/moon color, w = ambient intensity
    float4 camera_pos_rel;      // xyz = camera-relative eye position (0,0,0 in LWC)
    float4 fog_color_density;   // rgb = linear mist color, w = density (0 = off)
    float4 sky_zenith_exposure; // rgb = sky zenith, w = exposure multiplier
    float4 sky_horizon_wetness; // rgb = sky horizon, w = global wetness [0..1]
    uint4 light_counts_flags;   // x = point_light_count, y = material_layers, z = post_flags, w = frame_counter
    PointLightGpu point_lights[MAX_POINT_LIGHTS];
};

struct DrawUniforms {
    float4x4 model;
    float4 base_color;                 // rgb = linear albedo multiplier / HDR emissive (>1), w = alpha
    float4 metallic_roughness_mat_id;  // x = metallic, y = roughness, z = tex_weight, w = material_id
};

struct MaterialSample {
    float3 albedo;
    float3 emissive;
    float3 tangent_normal;
    float ao;
    float metallic;
    float roughness;
    float puddle;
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
Texture2DArray<float4> g_albedo_array;

[[vk::binding(4, 0)]]
SamplerState g_linear_sampler;

[[vk::binding(5, 0)]]
Texture2DArray<float4> g_normal_array;

[[vk::binding(6, 0)]]
Texture2DArray<float4> g_orm_array;

MaterialSample sample_openpbr_layer(float2 uv, float4 baseColor, float4 mrMatId) {
    uint max_layer = max(g_frame.light_counts_flags.y, 1u) - 1u;
    uint layer = min(uint(max(mrMatId.w, 0.0) + 0.5), max_layer);
    float3 uvw = float3(uv, float(layer));

    float tex_weight = saturate(abs(mrMatId.z));
    float3 tex_rgb = g_albedo_array.Sample(g_linear_sampler, uvw).rgb;
    float3 nrm_rgb = g_normal_array.Sample(g_linear_sampler, uvw).rgb;
    float4 orm = g_orm_array.Sample(g_linear_sampler, uvw);

    float3 raw_color = baseColor.rgb;
    float3 base_albedo = min(raw_color, float3(1.0, 1.0, 1.0))
                       * lerp(float3(1.0, 1.0, 1.0), tex_rgb, tex_weight);
    float3 emissive = max(raw_color - float3(1.0, 1.0, 1.0), float3(0.0, 0.0, 0.0)) * 2.5;

    MaterialSample s;
    s.albedo = base_albedo;
    s.emissive = emissive;
    s.tangent_normal = lerp(float3(0.0, 0.0, 1.0), nrm_rgb * 2.0 - 1.0, tex_weight);
    s.ao = lerp(1.0, orm.r, tex_weight);
    s.roughness = clamp(lerp(mrMatId.y, orm.g, tex_weight * 0.72), 0.045, 1.0);
    s.metallic = saturate(lerp(mrMatId.x, orm.b, tex_weight * 0.55));
    s.puddle = orm.a * tex_weight;
    return s;
}

struct DesktopBindlessMaterialFetch : IMaterialFetch {
    MaterialSample fetch(float2 uv, float4 baseColor, float4 mrMatId) {
        return sample_openpbr_layer(uv, baseColor, mrMatId);
    }
};

struct WebGpuAtlasMaterialFetch : IMaterialFetch {
    MaterialSample fetch(float2 uv, float4 baseColor, float4 mrMatId) {
        return sample_openpbr_layer(uv, baseColor, mrMatId);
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

float3 transform_normal_cofactor(float4x4 m, float3 n) {
    float3x3 a = (float3x3)m;
    float3 r0 = a[0];
    float3 r1 = a[1];
    float3 r2 = a[2];
    float3 c0 = cross(r1, r2);
    float3 c1 = cross(r2, r0);
    float3 c2 = cross(r0, r1);
    float det = dot(r0, c0);
    float3 out_n = (abs(det) > 1e-10)
        ? (float3(dot(c0, n), dot(c1, n), dot(c2, n)) * (det >= 0.0 ? 1.0 : -1.0))
        : mul(a, n);
    float len_sq = dot(out_n, out_n);
    return (len_sq > 1e-12) ? (out_n * rsqrt(len_sq)) : float3(0.0, 1.0, 0.0);
}

float tile_meters_for_material(uint layer) {
    if (layer == 0u) return 3.2;
    if (layer == 1u) return 2.4;
    if (layer == 2u) return 2.2;
    if (layer == 3u) return 2.6;
    if (layer == 6u) return 1.1;
    if (layer == 8u) return 2.2;
    if (layer == 9u) return 2.4;
    return 2.0;
}

float2 compute_box_uv_scale(float4x4 model, float3 local_n, float mr_z, float mat_id) {
    if (mr_z >= 0.0) {
        return float2(1.0, 1.0);
    }
    float3x3 a = (float3x3)model;
    float sx = length(mul(a, float3(1.0, 0.0, 0.0)));
    float sy = length(mul(a, float3(0.0, 1.0, 0.0)));
    float sz = length(mul(a, float3(0.0, 0.0, 1.0)));
    float3 an = abs(local_n);
    float2 dims = (an.y > an.x && an.y > an.z) ? float2(sx, sz)
                : ((an.z > an.x) ? float2(sx, sy) : float2(sz, sy));
    uint layer = uint(max(mat_id, 0.0) + 0.5);
    float tile_m = tile_meters_for_material(layer);
    return max(dims / tile_m, float2(0.25, 0.25));
}

struct VertexOut {
    float4 clip_pos : SV_Position;
    float3 world_pos : TEXCOORD0;
    float3 world_normal : TEXCOORD1;
    float2 uv : TEXCOORD2;
    float4 color_ao : TEXCOORD3;
};

[shader("vertex")]
VertexOut vs_main(uint vid : SV_VertexID) {
    VertexData v = g_vertices[vid];
    float4 world_p = mul(g_draw.model, float4(v.pos_u.xyz, 1.0));
    float2 uv_scale = compute_box_uv_scale(
        g_draw.model,
        v.norm_v.xyz,
        g_draw.metallic_roughness_mat_id.z,
        g_draw.metallic_roughness_mat_id.w
    );
    uint v_layer = uint(max(g_draw.metallic_roughness_mat_id.w, 0.0) + 0.5);
    if (g_draw.metallic_roughness_mat_id.z >= 0.0) {
        if (v_layer == 8u) { uv_scale *= 0.36; }
        else if (v_layer == 6u) { uv_scale *= 0.50; }
    }

    VertexOut out_v;
    out_v.clip_pos = mul(g_frame.view_proj, world_p);
    out_v.world_pos = world_p.xyz;
    out_v.world_normal = transform_normal_cofactor(g_draw.model, v.norm_v.xyz);
    out_v.uv = float2(v.pos_u.w, v.norm_v.w) * uv_scale;
    out_v.color_ao = v.color_ao;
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

float3 fresnel_schlick_roughness(float cos_theta, float3 f0, float roughness) {
    float3 max_r = max(float3(1.0 - roughness, 1.0 - roughness, 1.0 - roughness), f0);
    return f0 + (max_r - f0) * pow(clamp(1.0 - cos_theta, 0.0, 1.0), 5.0);
}

float3 apply_cotangent_normal(float3 world_pos, float2 uv, float3 base_n, float3 tn) {
    // Evaluate screen-space derivatives in uniform control flow (WGSL/Dawn uniformity requirement).
    float3 dp1 = ddx(world_pos);
    float3 dp2 = ddy(world_pos);
    float2 duv1 = ddx(uv);
    float2 duv2 = ddy(uv);
    if (dot(tn.xy, tn.xy) < 1e-5) {
        return base_n;
    }
    float det = duv1.x * duv2.y - duv1.y * duv2.x;
    if (abs(det) < 1e-8) {
        return base_n;
    }
    float inv_det = 1.0 / det;
    float3 t = (dp1 * duv2.y - dp2 * duv1.y) * inv_det;
    t = t - base_n * dot(base_n, t);
    float t_len = length(t);
    if (t_len < 1e-6) {
        return base_n;
    }
    t /= t_len;
    float3 b = cross(base_n, t) * (det >= 0.0 ? 1.0 : -1.0);
    return normalize(t * tn.x + b * tn.y + base_n * max(tn.z, 0.1));
}

float3 eval_ggx_light(
    float3 n,
    float3 v,
    float3 l,
    float3 albedo,
    float metallic,
    float roughness,
    float3 radiance
) {
    float n_dot_l = max(dot(n, l), 0.0);
    if (n_dot_l <= 0.0) {
        return float3(0.0, 0.0, 0.0);
    }
    float3 h = normalize(v + l);
    float n_dot_v = max(dot(n, v), 1e-4);
    float n_dot_h = max(dot(n, h), 0.0);
    float h_dot_v = max(dot(h, v), 0.0);

    float3 f0 = lerp(float3(0.04, 0.04, 0.04), albedo, metallic);
    float ndf = distribution_ggx(n_dot_h, roughness);
    float g = geometry_schlick_ggx(n_dot_v, roughness)
            * geometry_schlick_ggx(n_dot_l, roughness);
    float3 f = fresnel_schlick(h_dot_v, f0);

    float3 spec = (ndf * g * f) / max(4.0 * n_dot_v * n_dot_l, 1e-4);
    float3 kd = (1.0 - f) * (1.0 - metallic);
    float3 diffuse = kd * albedo * INV_PI;
    return (diffuse + spec) * radiance * n_dot_l;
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

    float3 base_n = normalize(input.world_normal);
    uint mat_layer = uint(max(g_draw.metallic_roughness_mat_id.w, 0.0) + 0.5);
    if (mat_layer == 8u) {
        mat.tangent_normal.x *= 1.45;
        mat.tangent_normal.y *= 1.45;
    } else if (mat_layer == 6u) {
        mat.tangent_normal.x *= 0.26;
        mat.tangent_normal.y *= 0.26;
    }
    float3 n = apply_cotangent_normal(input.world_pos, input.uv, base_n, mat.tangent_normal);
    float wetness = saturate(g_frame.sky_horizon_wetness.w);
    float fog_density = max(g_frame.fog_color_density.w, 0.0);

    // Baked per-vertex AO (R), edge wear (G), and ground-height moisture/moss (B).
    float baked_ao = saturate(lerp(0.32, 1.0, input.color_ao.r));
    float edge_wear = saturate(input.color_ao.g);
    float moisture = saturate(input.color_ao.b);
    mat.ao *= baked_ao;
    if (mat_layer != 11u) {
        if (edge_wear > 0.01) {
            mat.albedo *= (1.0 + edge_wear * 0.16);
            mat.roughness = max(0.12, mat.roughness - edge_wear * 0.14);
        }
        if (wetness > 0.05 && moisture > 0.01) {
            mat.albedo = lerp(mat.albedo, mat.albedo * float3(0.46, 0.54, 0.44), moisture * wetness * 0.65);
            mat.roughness = lerp(mat.roughness, 0.34, moisture * wetness * 0.45);
        }
        if (mat_layer == 12u) {
            mat.albedo *= float3(0.36, 0.52, 0.38);
            mat.roughness = clamp(mat.roughness, 0.68, 0.96);
        } else if (mat_layer == 8u) {
            mat.albedo *= float3(1.22, 1.28, 1.42);
            mat.roughness = clamp(mat.roughness * 0.72, 0.24, 0.56);
        } else if (mat_layer == 6u) {
            mat.roughness = clamp(mat.roughness, 0.46, 0.72);
            mat.metallic = min(mat.metallic, 0.68);
        }
    }

    float macro_pool = 0.5 + 0.5 * sin(input.uv.x * 1.15 + sin(input.uv.y * 0.93) * 1.3)
                                 * cos(input.uv.y * 1.27 - cos(input.uv.x * 0.89) * 1.1);
    float puddle = saturate(mat.puddle * wetness * (0.45 + 0.95 * smoothstep(0.28, 0.72, macro_pool)))
                 * smoothstep(0.55, 0.85, n.y);
    if (puddle > 0.01) {
        mat.albedo *= lerp(1.0, 0.52, puddle);
        mat.roughness = lerp(mat.roughness, 0.065, puddle);
        float3 puddle_n = float3(0.0, 1.0, 0.0);
        // Subtle deterministic raindrop puddle ripples driven by frame counter.
        if (puddle > 0.12 && wetness > 0.2) {
            float t_anim = float(g_frame.light_counts_flags.w) * 0.16;
            float2 p_cell = input.world_pos.xz * 1.35;
            float r0 = frac(sin(dot(floor(p_cell), float2(127.1, 311.7))) * 43758.5453);
            float2 local = frac(p_cell) - (0.3 + 0.4 * float2(r0, frac(r0 * 17.3)));
            float d = length(local);
            float phase = frac(t_anim * 0.18 + r0 * 6.283);
            float ring = sin((d - phase * 0.55) * 38.0) * exp(-abs(d - phase * 0.55) * 14.0) * (1.0 - phase);
            float2 dir2 = (d > 1e-4) ? (local / d) : float2(0.0, 0.0);
            puddle_n = normalize(float3(dir2.x * ring * 0.055, 1.0, dir2.y * ring * 0.055));
        }
        n = normalize(lerp(n, puddle_n, puddle * 0.82));
    }

    // Soft outer courtyard earth/mist transition on wet blue flagstones.
    if (fog_density > 0.0 && mat_layer == 0u) {
        float2 courtyard_d = input.world_pos.xz - g_frame.camera_pos_rel.xz;
        float r_dist = length(courtyard_d);
        float outer_fade = smoothstep(28.0, 62.0, r_dist);
        mat.albedo = lerp(mat.albedo, mat.albedo * float3(0.55, 0.58, 0.62), outer_fade * 0.45);
    }

    // Screen-space Geometric + Normal-Map Specular Anti-Aliasing (Kaplanyan/Hill).
    float3 dndu = ddx(n);
    float3 dndv = ddy(n);
    float normal_variance = clamp(0.55 * (dot(dndu, dndu) + dot(dndv, dndv)), 0.0, 0.28);
    mat.roughness = sqrt(clamp(mat.roughness * mat.roughness + normal_variance, 0.002025, 1.0));

    float3 v = normalize(g_frame.camera_pos_rel.xyz - input.world_pos);
    float3 l = normalize(g_frame.sun_dir_intensity.xyz);
    float3 sun_rad = g_frame.sun_color.rgb * g_frame.sun_dir_intensity.w;
    float3 direct = eval_ggx_light(n, v, l, mat.albedo, mat.metallic, mat.roughness, sun_rad);

    // Dynamic local point lights (2400K oil lanterns, braziers, patrol torches).
    uint light_count = min(g_frame.light_counts_flags.x, MAX_POINT_LIGHTS);
    for (uint i = 0u; i < light_count; ++i) {
        PointLightGpu pl = g_frame.point_lights[i];
        float3 to_l = pl.pos_radius.xyz - input.world_pos;
        float dist_sq = dot(to_l, to_l);
        float radius = max(pl.pos_radius.w, 0.1);
        if (dist_sq < radius * radius) {
            float dist = sqrt(max(dist_sq, 1e-6));
            float ratio = dist / radius;
            float r4 = ratio * ratio * ratio * ratio;
            float win = saturate(1.0 - r4);
            float atten = (win * win) / (dist_sq + 0.35);
            direct += eval_ggx_light(
                n,
                v,
                to_l / dist,
                mat.albedo,
                mat.metallic,
                mat.roughness,
                pl.color_intensity.rgb * (pl.color_intensity.w * atten)
            );
        }
    }

    // Roughness-aware Fresnel Split-Sum analytic sky/ground IBL modulated by AO.
    float3 f0 = lerp(float3(0.04, 0.04, 0.04), mat.albedo, mat.metallic);
    float n_dot_v = max(dot(n, v), 1e-4);
    float3 f_env = fresnel_schlick_roughness(n_dot_v, f0, mat.roughness);
    float3 kd_env = (1.0 - f_env) * (1.0 - mat.metallic);

    float sky_mix = 0.5 * n.y + 0.5;
    float3 sky_col = (g_frame.fog_color_density.w > 0.0)
        ? lerp(g_frame.sky_horizon_wetness.rgb, g_frame.sky_zenith_exposure.rgb, 0.65)
        : float3(0.24, 0.31, 0.45);
    float3 ground_col = float3(0.06, 0.055, 0.05);
    float3 diffuse_ibl = lerp(ground_col, sky_col, sky_mix) * mat.albedo * g_frame.sun_color.w * kd_env;

    float3 r = reflect(-v, n);
    float r_mix = clamp(0.5 * r.y + 0.5, 0.0, 1.0);
    float3 refl_col = lerp(ground_col * 1.4, sky_col * 1.8, pow(r_mix, 0.7));
    float3 spec_ibl = refl_col * f_env * (1.0 - mat.roughness * 0.72) * (0.45 + 0.55 * g_frame.sun_color.w);
    float3 ambient = (diffuse_ibl + spec_ibl) * mat.ao;

    float3 linear_rgb = mat.emissive + direct + ambient;

    // Subtle cold-moon Fresnel silhouette rim light on dark hero/prop materials.
    if (fog_density > 0.0 && (mat_layer == 4u || mat_layer == 6u || mat_layer == 7u || mat_layer == 12u || mat_layer == 13u)) {
        float rim = pow(clamp(1.0 - n_dot_v, 0.0, 1.0), 4.6);
        float3 rim_col = (mat_layer == 12u) ? float3(0.03, 0.06, 0.11) : float3(0.08, 0.14, 0.28);
        linear_rgb += rim * rim_col * (0.35 + 0.65 * max(n.y, 0.0));
    }

    // Height-exponential atmospheric mist.
    if (fog_density > 0.0) {
        float cam_dist = length(input.world_pos - g_frame.camera_pos_rel.xyz);
        float height_falloff = exp(-max(input.world_pos.y, 0.0) * 0.14);
        float fog_t = 1.0 - exp(-cam_dist * fog_density * (0.55 + 0.45 * height_falloff));
        linear_rgb = lerp(linear_rgb, g_frame.fog_color_density.rgb, saturate(fog_t * 0.85));
    }

    linear_rgb *= max(g_frame.sky_zenith_exposure.w, 0.01);
    float3 mapped = aces_filmic_tonemap(linear_rgb);
    float3 srgb = pow(max(mapped, 0.0), float3(1.0 / 2.2, 1.0 / 2.2, 1.0 / 2.2));
    return float4(srgb, g_draw.base_color.a);
}
