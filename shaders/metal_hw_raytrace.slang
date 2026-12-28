// Nomos Engine v2.0 — Apple M4 Metal 4 Hardware Ray Tracing + MetalFX Denoiser G-Buffer Shader
//
// Phase A1 OpenPBR Multi-Material Edition:
// 1. 16-layer `Texture2DArray<float4>` (Albedo / Normal / ORM) + analytic tangent-space normal maps.
// 2. Smooth interpolated vertex normals via cofactor matrix + geometric normal shadow-bias offset.
// 3. Up to 16 local point lights (`2400K` oil lanterns / braziers) with real hardware `RayQuery` shadows.
// 4. Rain-puddle wetness physics, cold-night sky & height-exponential atmospheric mist, exposure.
// 5. Preserves hardware TLAS `ROOF_CUTAWAY_NO_LEAK` (`0b10`) zero indoor light leak.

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

struct RtFrameUniforms {
    float4x4 view_proj;
    float4x4 inv_view_proj;
    float4x4 prev_view_proj;
    float4 camera_pos_rel;      // xyz = LWC camera-relative eye (0,0,0), w = z_far
    float4 sun_dir_intensity;   // xyz = normalized direction toward sun/moon, w = intensity
    float4 sun_color_ambient;   // rgb = linear sun/moon color, w = sky ambient intensity
    float4 rt_params;           // x = sun_softness_rad, y = gi_bounce_intensity, z = jitter_x, w = jitter_y
    uint4 frame_dims_masks;     // x = width, y = height, z = frame_index, w = (primary_mask | (shadow_gi_mask << 8))
    float4 fog_color_density;   // rgb = linear mist color, w = density (0 = off)
    float4 sky_zenith_exposure; // rgb = sky zenith, w = exposure multiplier
    float4 sky_horizon_wetness; // rgb = sky horizon, w = global wetness [0..1]
    uint4 light_counts_flags;   // x = point_light_count, y = material_layers, z = post_flags, w = frame_counter
    PointLightGpu point_lights[MAX_POINT_LIGHTS];
};

struct RtInstanceData {
    float4x4 model;
    float4 base_color;                 // rgb = linear albedo / emissive (>1), w = alpha
    float4 metallic_roughness_mat_id;  // x = metallic, y = roughness, z = tex_weight, w = material_id
    uint4 mesh_meta;                   // x = vertex_start, y = vertex_count, z = visibility_mask, w = flags
};

uint pcg_hash(uint v) {
    uint state = v * 747796405u + 2891336453u;
    uint word = ((state >> ((state >> 28u) + 4u)) ^ state) * 277803737u;
    return (word >> 22u) ^ word;
}

float2 spatio_temporal_rand2(uint2 px, uint frame_idx, uint salt) {
    uint h = pcg_hash(px.x * 1973u ^ px.y * 9277u ^ (salt * 26699u + 1013904223u));
    float2 base = float2(float(h & 0xFFFFu), float((h >> 16u) & 0xFFFFu)) / 65536.0;
    float f = float(frame_idx);
    return frac(base + float2(f * 0.7548776662, f * 0.5698402910));
}

void build_onb(float3 n, out float3 t, out float3 b) {
    float3 up = abs(n.y) < 0.999 ? float3(0.0, 1.0, 0.0) : float3(1.0, 0.0, 0.0);
    t = normalize(cross(up, n));
    b = cross(n, t);
}

float3 sample_cosine_hemisphere(float3 n, float2 u) {
    float r = sqrt(clamp(u.x, 0.0, 1.0));
    float phi = 2.0 * PI * u.y;
    float x = r * cos(phi);
    float y = r * sin(phi);
    float z = sqrt(max(0.0, 1.0 - u.x));
    float3 t, b;
    build_onb(n, t, b);
    return normalize(t * x + b * y + n * z);
}

float3 sample_cone_direction(float3 axis, float half_angle_rad, float2 u) {
    if (half_angle_rad <= 1e-5) {
        return axis;
    }
    float r = sqrt(clamp(u.x, 0.0, 1.0)) * half_angle_rad;
    float phi = 2.0 * PI * u.y;
    float3 t, b;
    build_onb(axis, t, b);
    return normalize(axis + (t * cos(phi) + b * sin(phi)) * r);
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

float3 perturb_normal_from_map(
    float3 base_n,
    float3 wp0,
    float3 wp1,
    float3 wp2,
    float2 uv0,
    float2 uv1,
    float2 uv2,
    float3 tn
) {
    if (dot(tn.xy, tn.xy) < 1e-5) {
        return base_n;
    }
    float3 e1 = wp1 - wp0;
    float3 e2 = wp2 - wp0;
    float2 d1 = uv1 - uv0;
    float2 d2 = uv2 - uv0;
    float det = d1.x * d2.y - d1.y * d2.x;
    if (abs(det) < 1e-8) {
        return base_n;
    }
    float inv_det = 1.0 / det;
    float3 t = (e1 * d2.y - e2 * d1.y) * inv_det;
    t = t - base_n * dot(base_n, t);
    float t_len = length(t);
    if (t_len < 1e-6) {
        return base_n;
    }
    t /= t_len;
    float3 b = cross(base_n, t) * (det >= 0.0 ? 1.0 : -1.0);
    return normalize(t * tn.x + b * tn.y + base_n * max(tn.z, 0.1));
}

float3 clamp_radiance(float3 c, float max_luma) {
    float luma = dot(c, float3(0.2126, 0.7152, 0.0722));
    if (luma > max_luma && luma > 1e-5) {
        return c * (max_luma / luma);
    }
    return max(c, float3(0.0, 0.0, 0.0));
}

float2 dir_to_equirect(float3 dir) {
    float3 d = normalize(dir);
    float u = frac(atan2(d.x, -d.z) / (2.0 * PI) + 0.5);
    float v = acos(clamp(d.y, -1.0, 1.0)) / PI;
    return float2(u, v);
}

float3 eval_sky_radiance(float3 dir, RtFrameUniforms frame, Texture2D<float4> env_hdri, SamplerState linear_sampler, bool clamp_stars) {
    float t = clamp(dir.y, 0.0, 1.0);
    float2 euv = dir_to_equirect(dir);
    float3 hdri = env_hdri.SampleLevel(linear_sampler, euv, clamp_stars ? 3.0 : 0.0).rgb;
    if (clamp_stars) {
        hdri = clamp_radiance(hdri, 0.45);
    } else {
        hdri = clamp_radiance(hdri, 2.2);
    }
    float3 horizon = (frame.fog_color_density.w > 0.0) ? frame.sky_horizon_wetness.rgb : float3(0.065, 0.085, 0.135);
    float3 zenith = (frame.fog_color_density.w > 0.0) ? frame.sky_zenith_exposure.rgb : float3(0.24, 0.34, 0.54);
    float3 base_sky = lerp(horizon, zenith, pow(t, 0.65));
    float3 sun_dir = normalize(frame.sun_dir_intensity.xyz);
    float sdot = max(dot(dir, sun_dir), 0.0);
    float sun_glow = pow(sdot, 42.0) * 0.48 + smoothstep(0.9965, 0.9985, sdot) * 1.5;
    float amb = max(frame.sun_color_ambient.w, 0.0);
    return hdri * 0.36 + base_sky * (0.42 + 0.42 * amb) + frame.sun_color_ambient.rgb * sun_glow * 0.36;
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

struct HitSurface {
    float3 world_pos;
    float3 normal;
    float3 geo_normal;
    float3 albedo;
    float3 emissive;
    float ao;
    float metallic;
    float roughness;
    float mat_id;
};

HitSurface unpack_triangle_hit(
    StructuredBuffer<VertexData> vertices,
    StructuredBuffer<RtInstanceData> instances,
    Texture2DArray<float4> albedo_array,
    Texture2DArray<float4> normal_array,
    Texture2DArray<float4> orm_array,
    Texture2DArray<float4> asset_albedo_array,
    Texture2DArray<float4> asset_normal_array,
    Texture2DArray<float4> asset_orm_array,
    SamplerState linear_sampler,
    RtFrameUniforms frame,
    uint inst_idx,
    uint prim_idx,
    float2 bary,
    float3 ray_origin,
    float3 ray_dir,
    float hit_t
) {
    RtInstanceData inst = instances[inst_idx];
    uint vbase = inst.mesh_meta.x + prim_idx * 3u;
    VertexData v0 = vertices[vbase + 0u];
    VertexData v1 = vertices[vbase + 1u];
    VertexData v2 = vertices[vbase + 2u];

    float w0 = 1.0 - bary.x - bary.y;
    float w1 = bary.x;
    float w2 = bary.y;

    float3 wp0 = mul(inst.model, float4(v0.pos_u.xyz, 1.0)).xyz;
    float3 wp1 = mul(inst.model, float4(v1.pos_u.xyz, 1.0)).xyz;
    float3 wp2 = mul(inst.model, float4(v2.pos_u.xyz, 1.0)).xyz;

    float3 raw_geo = cross(wp1 - wp0, wp2 - wp0);
    float n_len = length(raw_geo);
    float3 geo_n = (n_len > 1e-7) ? (raw_geo / n_len) : float3(0.0, 1.0, 0.0);
    if (dot(geo_n, -ray_dir) < 0.0) {
        geo_n = -geo_n;
    }

    float3 interp_n = v0.norm_v.xyz * w0 + v1.norm_v.xyz * w1 + v2.norm_v.xyz * w2;
    float3 smooth_n = (dot(interp_n, interp_n) > 1e-6) ? transform_normal_cofactor(inst.model, interp_n) : geo_n;
    if (dot(smooth_n, -ray_dir) < 0.0) {
        smooth_n = -smooth_n;
    }

    uint flags = inst.mesh_meta.w & 0xFFFFu;
    bool use_asset_tex = flags >= 100u;
    float2 uv0;
    float2 uv1;
    float2 uv2;
    float2 uv;
    uint max_layer = max(frame.light_counts_flags.y, 1u) - 1u;
    uint layer = min(uint(max(inst.metallic_roughness_mat_id.w, 0.0) + 0.5), max_layer);
    float3 tex_rgb;
    float3 nrm_rgb;
    float4 orm;
    float tex_weight;
    if (use_asset_tex) {
        uint aslice = flags - 100u;
        uv0 = float2(v0.pos_u.w, v0.norm_v.w);
        uv1 = float2(v1.pos_u.w, v1.norm_v.w);
        uv2 = float2(v2.pos_u.w, v2.norm_v.w);
        uv = uv0 * w0 + uv1 * w1 + uv2 * w2;
        float3 auvw = float3(uv, float(aslice));
        tex_rgb = asset_albedo_array.SampleLevel(linear_sampler, auvw, 0.0).rgb;
        nrm_rgb = asset_normal_array.SampleLevel(linear_sampler, auvw, 0.0).rgb;
        orm = asset_orm_array.SampleLevel(linear_sampler, auvw, 0.0);
        tex_weight = 1.0;
    } else {
        float2 uv_scale = compute_box_uv_scale(
            inst.model,
            v0.norm_v.xyz,
            inst.metallic_roughness_mat_id.z,
            inst.metallic_roughness_mat_id.w
        );
        if (inst.metallic_roughness_mat_id.z >= 0.0) {
            if (layer == 8u) { uv_scale *= 0.36; }
            else if (layer == 6u) { uv_scale *= 0.50; }
        }
        uv0 = float2(v0.pos_u.w, v0.norm_v.w) * uv_scale;
        uv1 = float2(v1.pos_u.w, v1.norm_v.w) * uv_scale;
        uv2 = float2(v2.pos_u.w, v2.norm_v.w) * uv_scale;
        uv = uv0 * w0 + uv1 * w1 + uv2 * w2;
        float3 uvw = float3(uv, float(layer));
        tex_weight = saturate(abs(inst.metallic_roughness_mat_id.z));
        tex_rgb = albedo_array.SampleLevel(linear_sampler, uvw, 0.0).rgb;
        nrm_rgb = normal_array.SampleLevel(linear_sampler, uvw, 0.0).rgb;
        orm = orm_array.SampleLevel(linear_sampler, uvw, 0.0);
    }

    float3 raw_color = inst.base_color.rgb;
    float3 base_albedo = min(raw_color, float3(1.0, 1.0, 1.0)) * lerp(float3(1.0, 1.0, 1.0), tex_rgb, tex_weight);
    float3 emissive = max(raw_color - float3(1.0, 1.0, 1.0), float3(0.0, 0.0, 0.0)) * 2.5;
    float3 tn = lerp(float3(0.0, 0.0, 1.0), nrm_rgb * 2.0 - 1.0, tex_weight);
    if (!use_asset_tex) {
        if (layer == 8u) {
            tn.x *= 1.45;
            tn.y *= 1.45;
        } else if (layer == 6u) {
            tn.x *= 0.26;
            tn.y *= 0.26;
        } else if (layer == 12u) {
            tn.x *= 0.35;
            tn.y *= 0.35;
        } else if (layer == 0u) {
            tn.x *= 0.70;
            tn.y *= 0.70;
        }
    }
    float3 n = perturb_normal_from_map(smooth_n, wp0, wp1, wp2, uv0, uv1, uv2, tn);

    float4 vcolor = v0.color_ao * w0 + v1.color_ao * w1 + v2.color_ao * w2;
    float baked_ao = saturate(lerp(use_asset_tex ? 0.20 : 0.32, 1.0, vcolor.r));
    float edge_wear = saturate(vcolor.g);
    float moisture = saturate(vcolor.b);
    float wetness = saturate(frame.sky_horizon_wetness.w);

    float ao = lerp(1.0, orm.r, tex_weight) * baked_ao;
    float roughness = use_asset_tex
        ? clamp(inst.metallic_roughness_mat_id.y * orm.g, 0.06, 1.0)
        : clamp(lerp(inst.metallic_roughness_mat_id.y, orm.g, tex_weight * 0.72), 0.045, 1.0);
    float metallic = use_asset_tex
        ? saturate(inst.metallic_roughness_mat_id.x * orm.b)
        : saturate(lerp(inst.metallic_roughness_mat_id.x, orm.b, tex_weight * 0.55));
    if (use_asset_tex) {
        if (roughness >= 0.72 && metallic < 0.08 && hit_t < 8.5) {
            float fade = 1.0 - smoothstep(2.0, 8.5, hit_t);
            float3 hp_det = ray_origin + ray_dir * hit_t;
            float3 q = hp_det * 48.0;
            float gx = sin(q.y * 1.7 + cos(q.z * 2.3)) * cos(q.z * 1.9 - sin(q.y * 1.3));
            float gy = cos(q.x * 2.1 - sin(q.z * 1.5)) * sin(q.z * 1.7 + cos(q.x * 1.1));
            float3 mn = normalize(float3(gx * 0.085 * fade, gy * 0.085 * fade, 1.0));
            n = normalize(n + float3(mn.x, 0.0, mn.y) * 0.28);
        }
        if (edge_wear > 0.01) {
            base_albedo *= (1.0 + edge_wear * 0.24);
            roughness = clamp(roughness + edge_wear * 0.06, 0.06, 0.98);
        }
        if (moisture > 0.01) {
            base_albedo = lerp(base_albedo, base_albedo * float3(0.54, 0.62, 0.50), moisture * (0.28 + 0.34 * wetness));
        }
        if (wetness > 0.1) {
            float up_wet = smoothstep(0.25, 0.90, n.y) * wetness * 0.42;
            base_albedo *= lerp(1.0, 0.66, up_wet);
            float is_porous = smoothstep(0.58, 0.80, roughness);
            float wet_floor = lerp(0.24, 0.68, is_porous);
            float wet_target = max(wet_floor, roughness * lerp(0.68, 0.86, is_porous));
            roughness = lerp(roughness, wet_target, up_wet);
        }
    } else if (layer != 11u) {
        if (edge_wear > 0.01) {
            base_albedo *= (1.0 + edge_wear * 0.16);
            roughness = max(0.12, roughness - edge_wear * 0.14);
        }
        if (wetness > 0.05 && moisture > 0.01) {
            base_albedo = lerp(base_albedo, base_albedo * float3(0.46, 0.54, 0.44), moisture * wetness * 0.65);
            roughness = lerp(roughness, 0.34, moisture * wetness * 0.45);
        }
        if (layer == 12u) {
            base_albedo *= float3(0.36, 0.52, 0.38);
            roughness = clamp(roughness, 0.68, 0.96);
        } else if (layer == 8u) {
            base_albedo *= float3(1.22, 1.28, 1.42);
            roughness = clamp(roughness * 0.72, 0.24, 0.56);
        } else if (layer == 6u) {
            roughness = clamp(roughness, 0.46, 0.72);
            metallic = min(metallic, 0.68);
        }
    }

    if (!use_asset_tex) {
        float macro_pool = 0.5 + 0.5 * sin(uv.x * 1.15 + sin(uv.y * 0.93) * 1.3)
                                     * cos(uv.y * 1.27 - cos(uv.x * 0.89) * 1.1);
        float puddle = saturate(orm.a * tex_weight * wetness * (0.45 + 0.95 * smoothstep(0.28, 0.72, macro_pool)))
                     * smoothstep(0.55, 0.85, n.y);
        if (puddle > 0.01) {
            base_albedo *= lerp(1.0, 0.52, puddle);
            roughness = lerp(roughness, 0.065, puddle);
            float3 puddle_n = float3(0.0, 1.0, 0.0);
            if (puddle > 0.12 && wetness > 0.2) {
                float3 hp = ray_origin + ray_dir * hit_t;
                float t_anim = float(frame.light_counts_flags.w) * 0.16;
                float2 p_cell = hp.xz * 1.35;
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
    }

    HitSurface s;
    s.world_pos = ray_origin + ray_dir * hit_t;
    s.normal = n;
    s.geo_normal = geo_n;
    s.albedo = base_albedo;
    s.emissive = emissive;
    s.ao = ao;
    s.metallic = metallic;
    s.roughness = roughness;
    s.mat_id = inst.metallic_roughness_mat_id.w;
    return s;
}

bool trace_shadow_occluded(
    RaytracingAccelerationStructure tlas,
    float3 origin,
    float3 dir,
    float max_dist,
    uint mask
) {
    RayDesc ray;
    ray.Origin = origin;
    ray.Direction = dir;
    ray.TMin = 0.004;
    ray.TMax = max_dist;

    RayQuery<RAY_FLAG_ACCEPT_FIRST_HIT_AND_END_SEARCH | RAY_FLAG_FORCE_OPAQUE> q;
    q.TraceRayInline(tlas, RAY_FLAG_ACCEPT_FIRST_HIT_AND_END_SEARCH | RAY_FLAG_FORCE_OPAQUE, mask, ray);
    while (q.Proceed()) {}
    return q.CommittedStatus() == COMMITTED_TRIANGLE_HIT;
}

float3 eval_ggx_light(HitSurface surf, float3 view_dir, float3 light_dir, float3 radiance) {
    float n_dot_l = max(dot(surf.normal, light_dir), 0.0);
    if (n_dot_l <= 0.0) {
        return float3(0.0, 0.0, 0.0);
    }
    float3 h = normalize(view_dir + light_dir);
    float n_dot_v = max(dot(surf.normal, view_dir), 1e-4);
    float n_dot_h = max(dot(surf.normal, h), 0.0);
    float h_dot_v = max(dot(h, view_dir), 0.0);

    float3 f0 = lerp(float3(0.04, 0.04, 0.04), surf.albedo, surf.metallic);
    float ndf = distribution_ggx(n_dot_h, surf.roughness);
    float g = geometry_schlick_ggx(n_dot_v, surf.roughness)
            * geometry_schlick_ggx(n_dot_l, surf.roughness);
    float3 f = fresnel_schlick(h_dot_v, f0);

    float3 spec = clamp_radiance((ndf * g * f) / max(4.0 * n_dot_v * n_dot_l, 1e-4), 2.2);
    float3 kd = (1.0 - f) * (1.0 - surf.metallic);
    float3 diffuse = kd * surf.albedo * INV_PI;
    return (diffuse + spec) * radiance * n_dot_l;
}

float3 eval_direct_point_lights_rt(
    RaytracingAccelerationStructure tlas,
    HitSurface surf,
    RtFrameUniforms frame,
    float3 view_dir,
    float3 bias_origin,
    uint shadow_gi_mask
) {
    uint count = min(frame.light_counts_flags.x, MAX_POINT_LIGHTS);
    float3 sum = float3(0.0, 0.0, 0.0);
    for (uint i = 0u; i < count; ++i) {
        PointLightGpu pl = frame.point_lights[i];
        float3 to_l = pl.pos_radius.xyz - surf.world_pos;
        float dist_sq = dot(to_l, to_l);
        float radius = max(pl.pos_radius.w, 0.1);
        if (dist_sq >= radius * radius || dist_sq < 1e-4) {
            continue;
        }
        float dist = sqrt(dist_sq);
        float3 ldir = to_l / dist;
        if (dot(surf.normal, ldir) <= 0.0) {
            continue;
        }
        if (trace_shadow_occluded(tlas, bias_origin, ldir, max(dist - 0.10, 0.02), shadow_gi_mask)) {
            continue;
        }
        float ratio = dist / radius;
        float r4 = ratio * ratio * ratio * ratio;
        float win = saturate(1.0 - r4);
        float atten = (win * win) / (dist_sq + 0.35);
        sum += eval_ggx_light(surf, view_dir, ldir, pl.color_intensity.rgb * (pl.color_intensity.w * atten));
    }
    return sum;
}

float3 eval_unshadowed_point_lights_diffuse(HitSurface surf, RtFrameUniforms frame) {
    uint count = min(frame.light_counts_flags.x, MAX_POINT_LIGHTS);
    float3 sum = float3(0.0, 0.0, 0.0);
    for (uint i = 0u; i < count; ++i) {
        PointLightGpu pl = frame.point_lights[i];
        float3 to_l = pl.pos_radius.xyz - surf.world_pos;
        float dist_sq = dot(to_l, to_l);
        float radius = max(pl.pos_radius.w, 0.1);
        if (dist_sq >= radius * radius || dist_sq < 1e-4) {
            continue;
        }
        float dist = sqrt(dist_sq);
        float3 ldir = to_l / dist;
        float ndl = max(dot(surf.normal, ldir), 0.0);
        if (ndl <= 0.0) {
            continue;
        }
        float ratio = dist / radius;
        float r4 = ratio * ratio * ratio * ratio;
        float win = saturate(1.0 - r4);
        float atten = (win * win) / (dist_sq + 0.35);
        sum += (surf.albedo * INV_PI) * pl.color_intensity.rgb * (pl.color_intensity.w * atten * ndl);
    }
    return sum;
}

[shader("compute")]
[numthreads(8, 8, 1)]
void cs_hw_raytrace(
    uint3 tid : SV_DispatchThreadID,
    uniform ConstantBuffer<RtFrameUniforms> g_frame,
    uniform RaytracingAccelerationStructure g_tlas,
    uniform StructuredBuffer<VertexData> g_vertices,
    uniform StructuredBuffer<RtInstanceData> g_instances,
    uniform Texture2DArray<float4> g_albedo_array,
    uniform SamplerState g_linear_sampler,
    uniform WTexture2D<float4> g_out_noisy_radiance,
    uniform WTexture2D<float> g_out_depth,
    uniform WTexture2D<float2> g_out_motion,
    uniform WTexture2D<float4> g_out_diffuse_albedo,
    uniform WTexture2D<float4> g_out_specular_albedo,
    uniform WTexture2D<float4> g_out_normal,
    uniform WTexture2D<float> g_out_roughness,
    uniform WTexture2D<float> g_out_spec_hit_dist,
    uniform WTexture2D<float> g_out_reactive,
    uniform Texture2DArray<float4> g_normal_array,
    uniform Texture2DArray<float4> g_orm_array,
    uniform Texture2DArray<float4> g_asset_albedo_array,
    uniform Texture2DArray<float4> g_asset_normal_array,
    uniform Texture2DArray<float4> g_asset_orm_array,
    uniform Texture2D<float4> g_env_hdri
) {
    RtFrameUniforms frame = g_frame;
    uint width = frame.frame_dims_masks.x;
    uint height = frame.frame_dims_masks.y;
    if (tid.x >= width || tid.y >= height) {
        return;
    }

    uint frame_idx = frame.frame_dims_masks.z;
    uint primary_mask = frame.frame_dims_masks.w & 0xFFu;
    uint shadow_gi_mask = (frame.frame_dims_masks.w >> 8u) & 0xFFu;
    float max_dist = max(frame.camera_pos_rel.w, 200.0);
    float exposure = max(frame.sky_zenith_exposure.w, 0.01);

    float2 jitter = frame.rt_params.zw;
    float2 px_center = float2(tid.xy) + 0.5 + jitter;
    float2 uv = px_center / float2(float(width), float(height));
    float2 ndc = float2(uv.x * 2.0 - 1.0, 1.0 - uv.y * 2.0);

    float4 near_h = mul(frame.inv_view_proj, float4(ndc, 0.0, 1.0));
    float4 far_h = mul(frame.inv_view_proj, float4(ndc, 1.0, 1.0));
    float3 near_p = near_h.xyz / max(abs(near_h.w), 1e-6);
    float3 far_p = far_h.xyz / max(abs(far_h.w), 1e-6);

    float3 ray_origin = frame.camera_pos_rel.xyz;
    float3 ray_dir = normalize(far_p - near_p);

    RayDesc primary_ray;
    primary_ray.Origin = ray_origin;
    primary_ray.Direction = ray_dir;
    primary_ray.TMin = 0.01;
    primary_ray.TMax = max_dist;

    RayQuery<RAY_FLAG_NONE> q_primary;
    q_primary.TraceRayInline(g_tlas, RAY_FLAG_NONE, primary_mask, primary_ray);
    while (q_primary.Proceed()) {
        if (q_primary.CandidateType() == CANDIDATE_NON_OPAQUE_TRIANGLE) {
            uint ci = q_primary.CandidateInstanceIndex();
            uint cp = q_primary.CandidatePrimitiveIndex();
            float2 cb = q_primary.CandidateTriangleBarycentrics();
            RtInstanceData cinst = g_instances[ci];
            uint cflags = cinst.mesh_meta.w & 0xFFFFu;
            if (cflags >= 100u && (cinst.mesh_meta.w & 0x10000u) != 0u) {
                uint vbase = cinst.mesh_meta.x + cp * 3u;
                float2 uv0 = float2(g_vertices[vbase + 0u].pos_u.w, g_vertices[vbase + 0u].norm_v.w);
                float2 uv1 = float2(g_vertices[vbase + 1u].pos_u.w, g_vertices[vbase + 1u].norm_v.w);
                float2 uv2 = float2(g_vertices[vbase + 2u].pos_u.w, g_vertices[vbase + 2u].norm_v.w);
                float2 cuv = uv0 * (1.0 - cb.x - cb.y) + uv1 * cb.x + uv2 * cb.y;
                float ca = g_asset_albedo_array.SampleLevel(g_linear_sampler, float3(cuv, float(cflags - 100u)), 0.0).a;
                if (ca >= 0.45) {
                    q_primary.CommitNonOpaqueTriangleHit();
                }
            } else {
                q_primary.CommitNonOpaqueTriangleHit();
            }
        }
    }

    if (q_primary.CommittedStatus() != COMMITTED_TRIANGLE_HIT) {
        float3 sky = eval_sky_radiance(ray_dir, frame, g_env_hdri, g_linear_sampler, false) * exposure;
        g_out_noisy_radiance.Store(tid.xy, float4(sky, 1.0));
        g_out_depth.Store(tid.xy, 1.0);
        g_out_motion.Store(tid.xy, float2(0.0, 0.0));
        g_out_diffuse_albedo.Store(tid.xy, float4(0.0, 0.0, 0.0, 1.0));
        g_out_specular_albedo.Store(tid.xy, float4(0.0, 0.0, 0.0, 1.0));
        g_out_normal.Store(tid.xy, float4(0.0, 1.0, 0.0, 1.0));
        g_out_roughness.Store(tid.xy, 1.0);
        g_out_spec_hit_dist.Store(tid.xy, 0.0);
        g_out_reactive.Store(tid.xy, 0.0);
        return;
    }

    HitSurface surf = unpack_triangle_hit(
        g_vertices,
        g_instances,
        g_albedo_array,
        g_normal_array,
        g_orm_array,
        g_asset_albedo_array,
        g_asset_normal_array,
        g_asset_orm_array,
        g_linear_sampler,
        frame,
        q_primary.CommittedInstanceIndex(),
        q_primary.CommittedPrimitiveIndex(),
        q_primary.CommittedTriangleBarycentrics(),
        ray_origin,
        ray_dir,
        q_primary.CommittedRayT()
    );

    float3 view_dir = -ray_dir;
    float3 bias_origin = surf.world_pos + surf.geo_normal * 0.012;
    float3 sun_dir = normalize(frame.sun_dir_intensity.xyz);
    float3 sun_rad = frame.sun_color_ambient.rgb * frame.sun_dir_intensity.w;

    // 1) Hardware Soft Sun/Moon Shadow RayQuery (mask = shadow_gi_mask = 0x02)
    float2 u_sun = spatio_temporal_rand2(tid.xy, frame_idx, 1u);
    float3 jittered_sun = sample_cone_direction(sun_dir, frame.rt_params.x, u_sun);
    float3 direct_radiance = float3(0.0, 0.0, 0.0);
    if (dot(surf.normal, jittered_sun) > 0.0) {
        if (!trace_shadow_occluded(g_tlas, bias_origin, jittered_sun, max_dist, shadow_gi_mask)) {
            direct_radiance = eval_ggx_light(surf, view_dir, jittered_sun, sun_rad);
        }
    }
    direct_radiance += eval_direct_point_lights_rt(g_tlas, surf, frame, view_dir, bias_origin, shadow_gi_mask);

    // 2) Hardware 1-Bounce Indirect GI RayQuery (4 stratified samples; suppress emissive double-count fireflies)
    float fog_density_gi = max(frame.fog_color_density.w, 0.0);
    float gi_cap = (fog_density_gi > 0.0) ? 0.50 : 3.2;
    float gi_emissive_w = (fog_density_gi > 0.0) ? 0.0 : 1.0;
    float3 indirect_incoming = float3(0.0, 0.0, 0.0);
    for (uint s_idx = 0u; s_idx < 4u; ++s_idx) {
        float2 u_gi = spatio_temporal_rand2(tid.xy, frame_idx, 2u + s_idx * 7u);
        u_gi.x = clamp((u_gi.x + float(s_idx)) * 0.25, 0.0, 1.0);
        float3 gi_dir = sample_cosine_hemisphere(surf.normal, u_gi);
        RayDesc gi_ray;
        gi_ray.Origin = bias_origin;
        gi_ray.Direction = gi_dir;
        gi_ray.TMin = 0.004;
        gi_ray.TMax = max_dist;

        RayQuery<RAY_FLAG_FORCE_OPAQUE> q_gi;
        q_gi.TraceRayInline(g_tlas, RAY_FLAG_FORCE_OPAQUE, shadow_gi_mask, gi_ray);
        while (q_gi.Proceed()) {}

        float3 sample_inc = float3(0.0, 0.0, 0.0);
        if (q_gi.CommittedStatus() == COMMITTED_TRIANGLE_HIT) {
            HitSurface bsurf = unpack_triangle_hit(
                g_vertices,
                g_instances,
                g_albedo_array,
                g_normal_array,
                g_orm_array,
                g_asset_albedo_array,
                g_asset_normal_array,
                g_asset_orm_array,
                g_linear_sampler,
                frame,
                q_gi.CommittedInstanceIndex(),
                q_gi.CommittedPrimitiveIndex(),
                q_gi.CommittedTriangleBarycentrics(),
                bias_origin,
                gi_dir,
                q_gi.CommittedRayT()
            );
            float3 b_direct = float3(0.0, 0.0, 0.0);
            float b_ndl = max(dot(bsurf.normal, sun_dir), 0.0);
            if (b_ndl > 0.0 && !trace_shadow_occluded(g_tlas, bsurf.world_pos + bsurf.geo_normal * 0.012, sun_dir, max_dist, shadow_gi_mask)) {
                b_direct = (bsurf.albedo * INV_PI) * sun_rad * b_ndl;
            }
            b_direct += clamp_radiance(eval_unshadowed_point_lights_diffuse(bsurf, frame), (fog_density_gi > 0.0) ? 0.45 : 3.2);
            sample_inc = bsurf.emissive * gi_emissive_w + b_direct;
        } else {
            sample_inc = eval_sky_radiance(gi_dir, frame, g_env_hdri, g_linear_sampler, true);
        }
        indirect_incoming += clamp_radiance(sample_inc, gi_cap);
    }
    indirect_incoming *= 0.25;

    float3 diff_albedo = surf.albedo * (1.0 - surf.metallic);
    float3 spec_f0 = lerp(float3(0.04, 0.04, 0.04), surf.albedo, surf.metallic);
    float3 gi_radiance = diff_albedo * indirect_incoming * frame.rt_params.y * surf.ao;

    // 3) Hardware Specular Reflection RayQuery (tightly roughness-gated; clamp emissive reflection spikes)
    float rough_fade = smoothstep(0.55, 0.24, surf.roughness);
    float3 refl_ideal = reflect(ray_dir, surf.normal);
    float spec_hit_dist = 0.0;
    float3 spec_incoming = eval_sky_radiance(refl_ideal, frame, g_env_hdri, g_linear_sampler, true);
    if (rough_fade > 0.02) {
        float2 u_spec = spatio_temporal_rand2(tid.xy, frame_idx, 3u);
        float3 spec_dir = sample_cone_direction(refl_ideal, surf.roughness * surf.roughness * 0.28, u_spec);
        if (dot(spec_dir, surf.normal) <= 0.0) {
            spec_dir = surf.normal;
        }
        RayDesc spec_ray;
        spec_ray.Origin = bias_origin;
        spec_ray.Direction = spec_dir;
        spec_ray.TMin = 0.004;
        spec_ray.TMax = max_dist;

        RayQuery<RAY_FLAG_FORCE_OPAQUE> q_spec;
        q_spec.TraceRayInline(g_tlas, RAY_FLAG_FORCE_OPAQUE, shadow_gi_mask, spec_ray);
        while (q_spec.Proceed()) {}

        float3 traced_spec = float3(0.0, 0.0, 0.0);
        if (q_spec.CommittedStatus() == COMMITTED_TRIANGLE_HIT) {
            spec_hit_dist = q_spec.CommittedRayT();
            HitSurface rsurf = unpack_triangle_hit(
                g_vertices,
                g_instances,
                g_albedo_array,
                g_normal_array,
                g_orm_array,
                g_asset_albedo_array,
                g_asset_normal_array,
                g_asset_orm_array,
                g_linear_sampler,
                frame,
                q_spec.CommittedInstanceIndex(),
                q_spec.CommittedPrimitiveIndex(),
                q_spec.CommittedTriangleBarycentrics(),
                bias_origin,
                spec_dir,
                spec_hit_dist
            );
            float r_ndl = max(dot(rsurf.normal, sun_dir), 0.0);
            float3 r_direct = float3(0.0, 0.0, 0.0);
            if (r_ndl > 0.0 && !trace_shadow_occluded(g_tlas, rsurf.world_pos + rsurf.geo_normal * 0.012, sun_dir, max_dist, shadow_gi_mask)) {
                r_direct = (rsurf.albedo * INV_PI) * sun_rad * r_ndl;
            }
            r_direct += clamp_radiance(eval_unshadowed_point_lights_diffuse(rsurf, frame), (fog_density_gi > 0.0) ? 0.55 : 3.2);
            float3 r_em = clamp_radiance(rsurf.emissive, (fog_density_gi > 0.0) ? 0.55 : 4.2);
            traced_spec = r_em + r_direct;
        } else {
            traced_spec = eval_sky_radiance(spec_dir, frame, g_env_hdri, g_linear_sampler, true);
        }
        float spec_cap = (fog_density_gi > 0.0) ? 1.15 : 4.2;
        spec_incoming = lerp(spec_incoming, clamp_radiance(traced_spec, spec_cap), rough_fade);
    }

    float n_dot_v = max(dot(surf.normal, view_dir), 1e-4);
    float3 f_env = fresnel_schlick(n_dot_v, spec_f0);
    float3 spec_radiance = f_env * spec_incoming * (1.0 - surf.roughness * 0.72) * frame.rt_params.y;

    float direct_cap = (fog_density_gi > 0.0) ? 2.6 : 6.0;
    float3 total_radiance = surf.emissive + clamp_radiance(direct_radiance, direct_cap) + gi_radiance + spec_radiance;
    uint mat_layer = uint(max(surf.mat_id, 0.0) + 0.5);
    float fog_density = max(frame.fog_color_density.w, 0.0);
    if (fog_density > 0.0 && (mat_layer == 4u || mat_layer == 6u || mat_layer == 7u || mat_layer == 12u || mat_layer == 13u)) {
        float rim = pow(clamp(1.0 - n_dot_v, 0.0, 1.0), 4.6);
        float3 rim_col = (mat_layer == 12u) ? float3(0.03, 0.06, 0.11) : float3(0.08, 0.14, 0.28);
        total_radiance += rim * rim_col * (0.35 + 0.65 * max(surf.normal.y, 0.0));
    }

    // Height-exponential atmospheric mist.
    if (fog_density > 0.0) {
        float cam_dist = length(surf.world_pos - frame.camera_pos_rel.xyz);
        float height_falloff = exp(-max(surf.world_pos.y, 0.0) * 0.14);
        float fog_t = 1.0 - exp(-cam_dist * fog_density * (0.55 + 0.45 * height_falloff));
        total_radiance = lerp(total_radiance, frame.fog_color_density.rgb, saturate(fog_t * 0.85));
    }
    total_radiance *= exposure;

    float4 curr_clip = mul(frame.view_proj, float4(surf.world_pos, 1.0));
    float ndc_depth = clamp(curr_clip.z / max(curr_clip.w, 1e-6), 0.0, 1.0);

    float4 prev_clip = mul(frame.prev_view_proj, float4(surf.world_pos, 1.0));
    float2 prev_ndc = prev_clip.xy / max(abs(prev_clip.w), 1e-6);
    float2 prev_uv = float2(prev_ndc.x * 0.5 + 0.5, 0.5 - prev_ndc.y * 0.5);
    float2 prev_px = prev_uv * float2(float(width), float(height));
    float2 curr_px = float2(tid.xy) + 0.5;
    float2 motion_px = prev_px - curr_px;

    float emissive_luma = dot(surf.emissive, float3(0.2126, 0.7152, 0.0722));
    float reactive = clamp(emissive_luma * 0.35, 0.0, 1.0);

    g_out_noisy_radiance.Store(tid.xy, float4(total_radiance, 1.0));
    g_out_depth.Store(tid.xy, ndc_depth);
    g_out_motion.Store(tid.xy, motion_px);
    g_out_diffuse_albedo.Store(tid.xy, float4(diff_albedo, 1.0));
    g_out_specular_albedo.Store(tid.xy, float4(spec_f0, 1.0));
    g_out_normal.Store(tid.xy, float4(surf.normal, 1.0));
    g_out_roughness.Store(tid.xy, surf.roughness);
    g_out_spec_hit_dist.Store(tid.xy, spec_hit_dist);
    g_out_reactive.Store(tid.xy, reactive);
}

float3 aces_filmic_tonemap(float3 x) {
    const float a = 2.51;
    const float b = 0.03;
    const float c = 2.43;
    const float d = 0.59;
    const float e = 0.14;
    return clamp((x * (a * x + b)) / (x * (c * x + d) + e), 0.0, 1.0);
}

[shader("compute")]
[numthreads(8, 8, 1)]
void cs_tonemap_to_rgba8(
    uint3 tid : SV_DispatchThreadID,
    uniform Texture2D<float4> g_hdr_in,
    uniform WTexture2D<float4> g_ldr_out
) {
    uint w, h;
    g_ldr_out.GetDimensions(w, h);
    if (tid.x >= w || tid.y >= h) {
        return;
    }
    int2 px = int2(tid.xy);
    int2 max_px = int2(int(w) - 1, int(h) - 1);
    float3 hdr = max(g_hdr_in.Load(int3(px, 0)).rgb, float3(0.0, 0.0, 0.0));

    // Subtle 5-tap local HDR glow bloom over bright lantern/brazier highlights.
    float3 bloom = float3(0.0, 0.0, 0.0);
    const int2 offsets[4] = { int2(-2, 0), int2(2, 0), int2(0, -2), int2(0, 2) };
    for (int i = 0; i < 4; ++i) {
        int2 sp = clamp(px + offsets[i], int2(0, 0), max_px);
        float3 s = max(g_hdr_in.Load(int3(sp, 0)).rgb, float3(0.0, 0.0, 0.0));
        float l = dot(s, float3(0.2126, 0.7152, 0.0722));
        float knee = max(l - 0.95, 0.0) / max(l, 1e-4);
        bloom += s * knee * 0.25;
    }
    hdr += bloom * 0.34;

    // Cinematic nocturnal split-toning: cool slate shadows, warm golden lantern highlights.
    float h_luma = dot(hdr, float3(0.2126, 0.7152, 0.0722));
    float hi_w = smoothstep(0.18, 1.35, h_luma);
    hdr *= lerp(float3(0.92, 0.97, 1.07), float3(1.06, 1.01, 0.93), hi_w);

    // Subtle filmic vignette.
    float2 uv = (float2(tid.xy) + 0.5) / float2(float(w), float(h));
    float2 d = uv - 0.5;
    hdr *= (1.0 - saturate(dot(d, d) * 0.48) * 0.14);

    float3 mapped = aces_filmic_tonemap(hdr);
    float3 srgb = pow(max(mapped, 0.0), float3(1.0 / 2.2, 1.0 / 2.2, 1.0 / 2.2));
    float dither = (frac(sin(dot(float2(tid.xy), float2(12.9898, 78.233))) * 43758.5453) - 0.5) / 255.0;
    g_ldr_out.Store(tid.xy, float4(saturate(srgb + dither), 1.0));
}
