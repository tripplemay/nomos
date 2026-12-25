// Nomos Engine v2.0 — Vulkan 1.4 Ada Lovelace / Blackwell Frontier HW RT Shaders (SPIR-V 1.6)
//
// Pipelines contained in this module:
// 1. `VK_EXT_mesh_shader` Hybrid G-Buffer (`ms_meshlet_gbuffer` + `fs_meshlet_gbuffer`):
//      - Dispatches <=21-triangle (<=63-vertex) meshlets straight from vertex/instance buffers.
//      - Performs GPU-side `ROOF_CUTAWAY_NO_LEAK` primary culling (`SetMeshOutputCounts(0, 0)`).
//      - Flips Vulkan clip Y (`clip.y = -clip.y`) so rasterized screen coordinates match
//        `cs_hw_raytrace` 1:1.
// 2. Deferred Compute Inline `VK_KHR_ray_query` (`cs_hw_deferred_rt`):
//      - Reads 4 MRT G-Buffer targets (zero primary ray tracing!), traces soft sun shadow,
//        1-bounce GI, and specular reflections with `mask = shadow_gi_mask` (0x02).
// 3. `VK_NV_ray_tracing_invocation_reorder` (Hardware SER) HitObject RayGen (`rg_ser_hw_raytrace`
//    + trivial no-op `rmiss_ser_noop` / `rchit_ser_noop`):
//      - Uses `HitObject::TraceRay` + `ReorderThread` on BOTH primary hit AND 1-bounce GI ray,
//        preserving Nomos's zero-dynamic-SBT architecture while activating Ada/Blackwell SER cores.
//
// Strictly uses explicit `[[vk::binding(N, 0)]]` and `[[vk::image_format(...)]]` with zero D3D
// register attributes and `-matrix-layout-column-major`.

static const float PI = 3.14159265359;
static const float INV_PI = 0.31830988618;

struct VertexData {
    float4 pos_u;  // xyz = local position, w = u
    float4 norm_v; // xyz = local normal,   w = v
};

struct RtFrameUniforms {
    float4x4 view_proj;
    float4x4 inv_view_proj;
    float4x4 prev_view_proj;
    float4 camera_pos_rel;    // xyz = LWC camera-relative eye (0,0,0), w = z_far
    float4 sun_dir_intensity; // xyz = normalized direction toward sun, w = intensity
    float4 sun_color_ambient; // rgb = linear sun color, w = sky ambient intensity
    float4 rt_params;         // x = sun_softness_rad, y = gi_bounce_intensity, z = jitter_x, w = jitter_y
    uint4 frame_dims_masks;   // x = width, y = height, z = frame_index, w = (primary_mask | (shadow_gi_mask << 8))
};

struct RtInstanceData {
    float4x4 model;
    float4 base_color;                 // rgb = linear albedo / emissive (>1), w = alpha
    float4 metallic_roughness_mat_id;  // x = metallic, y = roughness, z = tex_weight, w = material_id
    uint4 mesh_meta;                   // x = vertex_start, y = vertex_count, z = visibility_mask, w = cluster_tri_stride (0 for standard BLAS, >0 for Multi-Cluster CLAS)
};

struct GpuMeshletDrawDesc {
    uint instance_idx;
    uint vertex_start;
    uint tri_count;
    uint visibility_mask;
};

struct HitSurface {
    float3 world_pos;
    float3 normal;
    float3 albedo;
    float3 emissive;
    float metallic;
    float roughness;
    float mat_id;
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

float3 eval_sky_radiance(float3 dir, RtFrameUniforms frame) {
    float t = clamp(0.5 * dir.y + 0.5, 0.0, 1.0);
    float3 horizon = float3(0.065, 0.085, 0.135);
    float3 zenith = float3(0.24, 0.34, 0.54);
    float3 base_sky = lerp(horizon, zenith, pow(t, 0.75));
    float3 sun_dir = normalize(frame.sun_dir_intensity.xyz);
    float sun_glow = pow(max(dot(dir, sun_dir), 0.0), 48.0);
    float amb = max(frame.sun_color_ambient.w, 0.0);
    return (base_sky + frame.sun_color_ambient.rgb * sun_glow * 0.65) * amb;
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

HitSurface unpack_triangle_hit(
    StructuredBuffer<VertexData> vertices,
    StructuredBuffer<RtInstanceData> instances,
    Texture2D<float4> albedo_tex,
    SamplerState linear_sampler,
    uint inst_idx,
    uint geom_idx,
    uint prim_idx,
    float2 bary,
    float3 ray_origin,
    float3 ray_dir,
    float hit_t
) {
    RtInstanceData inst = instances[inst_idx];
    uint tri_idx = geom_idx * inst.mesh_meta.w + prim_idx;
    uint vbase = inst.mesh_meta.x + tri_idx * 3u;
    VertexData v0 = vertices[vbase + 0u];
    VertexData v1 = vertices[vbase + 1u];
    VertexData v2 = vertices[vbase + 2u];

    float w0 = 1.0 - bary.x - bary.y;
    float w1 = bary.x;
    float w2 = bary.y;

    float3 wp0 = mul(inst.model, float4(v0.pos_u.xyz, 1.0)).xyz;
    float3 wp1 = mul(inst.model, float4(v1.pos_u.xyz, 1.0)).xyz;
    float3 wp2 = mul(inst.model, float4(v2.pos_u.xyz, 1.0)).xyz;

    float3 geo_n = cross(wp1 - wp0, wp2 - wp0);
    float n_len = length(geo_n);
    float3 n = (n_len > 1e-7) ? (geo_n / n_len) : float3(0.0, 1.0, 0.0);
    if (dot(n, -ray_dir) < 0.0) {
        n = -n;
    }

    float2 uv0 = float2(v0.pos_u.w, v0.norm_v.w);
    float2 uv1 = float2(v1.pos_u.w, v1.norm_v.w);
    float2 uv2 = float2(v2.pos_u.w, v2.norm_v.w);
    float2 uv = uv0 * w0 + uv1 * w1 + uv2 * w2;

    float3 tex_rgb = albedo_tex.SampleLevel(linear_sampler, uv, 0.0).rgb;
    float tex_weight = saturate(inst.metallic_roughness_mat_id.z);
    float3 raw_color = inst.base_color.rgb;
    float3 base_albedo = min(raw_color, float3(1.0, 1.0, 1.0)) * lerp(float3(1.0, 1.0, 1.0), tex_rgb, tex_weight);
    float3 emissive = max(raw_color - float3(1.0, 1.0, 1.0), float3(0.0, 0.0, 0.0)) * 2.5;

    HitSurface s;
    s.world_pos = ray_origin + ray_dir * hit_t;
    s.normal = n;
    s.albedo = base_albedo;
    s.emissive = emissive;
    s.metallic = saturate(inst.metallic_roughness_mat_id.x);
    s.roughness = clamp(inst.metallic_roughness_mat_id.y, 0.045, 1.0);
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

float3 eval_direct_sun_pbr(HitSurface surf, RtFrameUniforms frame, float3 view_dir, float3 light_dir) {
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

    float3 spec = (ndf * g * f) / max(4.0 * n_dot_v * n_dot_l, 1e-4);
    float3 kd = (1.0 - f) * (1.0 - surf.metallic);
    float3 diffuse = kd * surf.albedo * INV_PI;
    float3 sun_rad = frame.sun_color_ambient.rgb * frame.sun_dir_intensity.w;
    return (diffuse + spec) * sun_rad * n_dot_l;
}

float3 compute_primary_ray_dir(uint2 px, uint width, uint height, RtFrameUniforms frame) {
    float2 jitter = frame.rt_params.zw;
    float2 px_center = float2(px) + 0.5 + jitter;
    float2 uv = px_center / float2(float(width), float(height));
    float2 ndc = float2(uv.x * 2.0 - 1.0, 1.0 - uv.y * 2.0);
    float4 near_h = mul(frame.inv_view_proj, float4(ndc, 0.0, 1.0));
    float4 far_h = mul(frame.inv_view_proj, float4(ndc, 1.0, 1.0));
    float3 near_p = near_h.xyz / max(abs(near_h.w), 1e-6);
    float3 far_p = far_h.xyz / max(abs(far_h.w), 1e-6);
    return normalize(far_p - near_p);
}

struct MeshVertOut {
    float4 clip_pos : SV_Position;
    float3 world_pos : TEXCOORD0;
    nointerpolation float3 geo_normal : TEXCOORD1;
    float2 uv : TEXCOORD2;
    nointerpolation uint inst_idx : TEXCOORD3;
};

struct GBufferFragOut {
    float4 rt0_pos_hit : SV_Target0;       // RGBA32F: xyz = world_pos, w = 1.0 (hit)
    float4 rt1_norm_rough : SV_Target1;    // RGBA16F: xyz = oriented normal, w = roughness
    float4 rt2_albedo_metal : SV_Target2;  // RGBA16F: rgb = albedo, w = metallic
    float4 rt3_emissive_depth : SV_Target3;// RGBA16F: rgb = emissive, w = ndc_depth
};

// ============================================================================
// 1A) VK_EXT_mesh_shader G-Buffer (<=21 tris / <=63 verts per meshlet)
// ============================================================================
[shader("mesh")]
[outputtopology("triangle")]
[numthreads(32, 1, 1)]
void ms_meshlet_gbuffer(
    uint3 gid : SV_GroupID,
    uint3 gtid : SV_GroupThreadID,
    out vertices MeshVertOut out_verts[64],
    out indices uint3 out_tris[21],
    [[vk::binding(0, 0)]] uniform ConstantBuffer<RtFrameUniforms> g_ms_frame,
    [[vk::binding(1, 0)]] uniform StructuredBuffer<VertexData> g_ms_vertices,
    [[vk::binding(2, 0)]] uniform StructuredBuffer<RtInstanceData> g_ms_instances,
    [[vk::binding(3, 0)]] uniform StructuredBuffer<GpuMeshletDrawDesc> g_ms_meshlets
) {
    GpuMeshletDrawDesc desc = g_ms_meshlets[gid.x];
    uint primary_mask = g_ms_frame.frame_dims_masks.w & 0xFFu;
    // GPU-side ROOF_CUTAWAY_NO_LEAK primary culling: mask=0b10 roofs emit 0 vertices/primitives.
    if ((desc.visibility_mask & primary_mask) == 0u || desc.tri_count == 0u) {
        SetMeshOutputCounts(0, 0);
        return;
    }

    uint tri_count = min(desc.tri_count, 21u);
    uint vert_count = tri_count * 3u;
    SetMeshOutputCounts(vert_count, tri_count);

    RtInstanceData inst = g_ms_instances[desc.instance_idx];
    if (gtid.x < tri_count) {
        uint vbase = desc.vertex_start + gtid.x * 3u;
        VertexData v0 = g_ms_vertices[vbase + 0u];
        VertexData v1 = g_ms_vertices[vbase + 1u];
        VertexData v2 = g_ms_vertices[vbase + 2u];

        float3 wp0 = mul(inst.model, float4(v0.pos_u.xyz, 1.0)).xyz;
        float3 wp1 = mul(inst.model, float4(v1.pos_u.xyz, 1.0)).xyz;
        float3 wp2 = mul(inst.model, float4(v2.pos_u.xyz, 1.0)).xyz;

        float3 geo_n = cross(wp1 - wp0, wp2 - wp0);
        float n_len = length(geo_n);
        float3 flat_n = (n_len > 1e-7) ? (geo_n / n_len) : float3(0.0, 1.0, 0.0);

        float3 wps[3] = { wp0, wp1, wp2 };
        float2 uvs[3] = {
            float2(v0.pos_u.w, v0.norm_v.w),
            float2(v1.pos_u.w, v1.norm_v.w),
            float2(v2.pos_u.w, v2.norm_v.w)
        };

        uint out_base = gtid.x * 3u;
        [unroll]
        for (uint k = 0u; k < 3u; ++k) {
            float4 clip = mul(g_ms_frame.view_proj, float4(wps[k], 1.0));
            // Flip Vulkan clip-space Y so rasterized pixels match OpenGL/glam +Y-Up RayQuery 1:1.
            clip.y = -clip.y;
            MeshVertOut mv;
            mv.clip_pos = clip;
            mv.world_pos = wps[k];
            mv.geo_normal = flat_n;
            mv.uv = uvs[k];
            mv.inst_idx = desc.instance_idx;
            out_verts[out_base + k] = mv;
        }
        out_tris[gtid.x] = uint3(out_base + 0u, out_base + 1u, out_base + 2u);
    }
}

// ============================================================================
// 1B) Dynamic Rendering 4-MRT G-Buffer Fragment Shader
// ============================================================================
[shader("fragment")]
GBufferFragOut fs_meshlet_gbuffer(
    MeshVertOut inp,
    [[vk::binding(0, 0)]] uniform ConstantBuffer<RtFrameUniforms> g_ms_frame,
    [[vk::binding(2, 0)]] uniform StructuredBuffer<RtInstanceData> g_ms_instances,
    [[vk::binding(4, 0)]] uniform Texture2D<float4> g_ms_albedo_tex,
    [[vk::binding(5, 0)]] uniform SamplerState g_ms_linear_sampler
) {
    RtInstanceData inst = g_ms_instances[inp.inst_idx];
    float3 to_cam = normalize(g_ms_frame.camera_pos_rel.xyz - inp.world_pos);
    float3 n = inp.geo_normal;
    if (dot(n, to_cam) < 0.0) {
        n = -n;
    }

    float3 tex_rgb = g_ms_albedo_tex.SampleLevel(g_ms_linear_sampler, inp.uv, 0.0).rgb;
    float tex_weight = saturate(inst.metallic_roughness_mat_id.z);
    float3 raw_color = inst.base_color.rgb;
    float3 base_albedo = min(raw_color, float3(1.0, 1.0, 1.0)) * lerp(float3(1.0, 1.0, 1.0), tex_rgb, tex_weight);
    float3 emissive = max(raw_color - float3(1.0, 1.0, 1.0), float3(0.0, 0.0, 0.0)) * 2.5;
    float metallic = saturate(inst.metallic_roughness_mat_id.x);
    float roughness = clamp(inst.metallic_roughness_mat_id.y, 0.045, 1.0);

    GBufferFragOut out_g;
    out_g.rt0_pos_hit = float4(inp.world_pos, 1.0);
    out_g.rt1_norm_rough = float4(n, roughness);
    out_g.rt2_albedo_metal = float4(base_albedo, metallic);
    out_g.rt3_emissive_depth = float4(emissive, clamp(inp.clip_pos.z, 0.0, 1.0));
    return out_g;
}

// ============================================================================
// 2) Deferred Compute Inline RayQuery (Zero Primary Rays; Reads Mesh G-Buffer)
// ============================================================================
[shader("compute")]
[numthreads(8, 8, 1)]
void cs_hw_deferred_rt(
    uint3 tid : SV_DispatchThreadID,
    [[vk::binding(0, 0)]] uniform ConstantBuffer<RtFrameUniforms> g_frame,
    [[vk::binding(1, 0)]] uniform RaytracingAccelerationStructure g_tlas,
    [[vk::binding(2, 0)]] uniform StructuredBuffer<VertexData> g_vertices,
    [[vk::binding(3, 0)]] uniform StructuredBuffer<RtInstanceData> g_instances,
    [[vk::binding(4, 0)]] uniform Texture2D<float4> g_albedo_tex,
    [[vk::binding(5, 0)]] uniform SamplerState g_linear_sampler,
    [[vk::binding(6, 0)]] [[vk::image_format("rgba16f")]] uniform RWTexture2D<float4> g_out_noisy_radiance,
    [[vk::binding(7, 0)]] [[vk::image_format("r32f")]] uniform RWTexture2D<float> g_out_depth,
    [[vk::binding(8, 0)]] [[vk::image_format("rg16f")]] uniform RWTexture2D<float2> g_out_motion,
    [[vk::binding(9, 0)]] [[vk::image_format("rgba16f")]] uniform RWTexture2D<float4> g_out_diffuse_albedo,
    [[vk::binding(10, 0)]] [[vk::image_format("rgba16f")]] uniform RWTexture2D<float4> g_out_specular_albedo,
    [[vk::binding(11, 0)]] [[vk::image_format("rgba16f")]] uniform RWTexture2D<float4> g_out_normal,
    [[vk::binding(12, 0)]] [[vk::image_format("r16f")]] uniform RWTexture2D<float> g_out_roughness,
    [[vk::binding(13, 0)]] [[vk::image_format("r16f")]] uniform RWTexture2D<float> g_out_spec_hit_dist,
    [[vk::binding(14, 0)]] [[vk::image_format("r8")]] uniform RWTexture2D<float> g_out_reactive,
    [[vk::binding(15, 0)]] uniform Texture2D<float4> g_gb_pos_hit,
    [[vk::binding(16, 0)]] uniform Texture2D<float4> g_gb_norm_rough,
    [[vk::binding(17, 0)]] uniform Texture2D<float4> g_gb_albedo_metal,
    [[vk::binding(18, 0)]] uniform Texture2D<float4> g_gb_emissive_depth
) {
    RtFrameUniforms frame = g_frame;
    uint width = frame.frame_dims_masks.x;
    uint height = frame.frame_dims_masks.y;
    if (tid.x >= width || tid.y >= height) {
        return;
    }

    uint frame_idx = frame.frame_dims_masks.z;
    uint shadow_gi_mask = (frame.frame_dims_masks.w >> 8u) & 0xFFu;
    float max_dist = max(frame.camera_pos_rel.w, 200.0);

    float3 ray_dir = compute_primary_ray_dir(tid.xy, width, height, frame);
    float4 gb_pos = g_gb_pos_hit.Load(int3(tid.xy, 0));
    if (gb_pos.w < 0.5) {
        float3 sky = eval_sky_radiance(ray_dir, frame);
        g_out_noisy_radiance[tid.xy] = float4(sky, 1.0);
        g_out_depth[tid.xy] = 1.0;
        g_out_motion[tid.xy] = float2(0.0, 0.0);
        g_out_diffuse_albedo[tid.xy] = float4(0.0, 0.0, 0.0, 1.0);
        g_out_specular_albedo[tid.xy] = float4(0.0, 0.0, 0.0, 1.0);
        g_out_normal[tid.xy] = float4(0.0, 1.0, 0.0, 1.0);
        g_out_roughness[tid.xy] = 1.0;
        g_out_spec_hit_dist[tid.xy] = 0.0;
        g_out_reactive[tid.xy] = 0.0;
        return;
    }

    float4 gb_nr = g_gb_norm_rough.Load(int3(tid.xy, 0));
    float4 gb_am = g_gb_albedo_metal.Load(int3(tid.xy, 0));
    float4 gb_ed = g_gb_emissive_depth.Load(int3(tid.xy, 0));

    HitSurface surf;
    surf.world_pos = gb_pos.xyz;
    surf.normal = normalize(gb_nr.xyz);
    surf.roughness = clamp(gb_nr.w, 0.045, 1.0);
    surf.albedo = gb_am.rgb;
    surf.metallic = saturate(gb_am.w);
    surf.emissive = gb_ed.rgb;
    surf.mat_id = 0.0;

    float3 view_dir = -ray_dir;
    float3 bias_origin = surf.world_pos + surf.normal * 0.004;
    float3 sun_dir = normalize(frame.sun_dir_intensity.xyz);

    // 1) Hardware Soft Sun Shadow RayQuery (mask = shadow_gi_mask = 0x02)
    float2 u_sun = spatio_temporal_rand2(tid.xy, frame_idx, 1u);
    float3 jittered_sun = sample_cone_direction(sun_dir, frame.rt_params.x, u_sun);
    float3 direct_radiance = float3(0.0, 0.0, 0.0);
    if (dot(surf.normal, jittered_sun) > 0.0) {
        if (!trace_shadow_occluded(g_tlas, bias_origin, jittered_sun, max_dist, shadow_gi_mask)) {
            direct_radiance = eval_direct_sun_pbr(surf, frame, view_dir, jittered_sun);
        }
    }

    // 2) Hardware 1-Bounce Indirect GI + Emissive Bounce RayQuery
    float2 u_gi = spatio_temporal_rand2(tid.xy, frame_idx, 2u);
    float3 gi_dir = sample_cosine_hemisphere(surf.normal, u_gi);
    RayDesc gi_ray;
    gi_ray.Origin = bias_origin;
    gi_ray.Direction = gi_dir;
    gi_ray.TMin = 0.004;
    gi_ray.TMax = max_dist;

    RayQuery<RAY_FLAG_FORCE_OPAQUE> q_gi;
    q_gi.TraceRayInline(g_tlas, RAY_FLAG_FORCE_OPAQUE, shadow_gi_mask, gi_ray);
    while (q_gi.Proceed()) {}

    float3 indirect_incoming = float3(0.0, 0.0, 0.0);
    if (q_gi.CommittedStatus() == COMMITTED_TRIANGLE_HIT) {
        HitSurface bsurf = unpack_triangle_hit(
            g_vertices,
            g_instances,
            g_albedo_tex,
            g_linear_sampler,
            q_gi.CommittedInstanceIndex(),
            q_gi.CommittedGeometryIndex(),
            q_gi.CommittedPrimitiveIndex(),
            q_gi.CommittedTriangleBarycentrics(),
            bias_origin,
            gi_dir,
            q_gi.CommittedRayT()
        );
        float3 b_direct = float3(0.0, 0.0, 0.0);
        float b_ndl = max(dot(bsurf.normal, sun_dir), 0.0);
        if (b_ndl > 0.0) {
            if (!trace_shadow_occluded(g_tlas, bsurf.world_pos + bsurf.normal * 0.004, sun_dir, max_dist, shadow_gi_mask)) {
                b_direct = (bsurf.albedo * INV_PI)
                         * (frame.sun_color_ambient.rgb * frame.sun_dir_intensity.w)
                         * b_ndl;
            }
        }
        indirect_incoming = bsurf.emissive + b_direct;
    } else {
        indirect_incoming = eval_sky_radiance(gi_dir, frame);
    }

    float3 diff_albedo = surf.albedo * (1.0 - surf.metallic);
    float3 spec_f0 = lerp(float3(0.04, 0.04, 0.04), surf.albedo, surf.metallic);
    float3 gi_radiance = diff_albedo * indirect_incoming * frame.rt_params.y;

    // 3) Hardware Specular Reflection RayQuery
    float2 u_spec = spatio_temporal_rand2(tid.xy, frame_idx, 3u);
    float3 refl_ideal = reflect(ray_dir, surf.normal);
    float3 spec_dir = sample_cone_direction(refl_ideal, surf.roughness * surf.roughness * 0.45, u_spec);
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

    float spec_hit_dist = 0.0;
    float3 spec_incoming = float3(0.0, 0.0, 0.0);
    if (q_spec.CommittedStatus() == COMMITTED_TRIANGLE_HIT) {
        spec_hit_dist = q_spec.CommittedRayT();
        HitSurface rsurf = unpack_triangle_hit(
            g_vertices,
            g_instances,
            g_albedo_tex,
            g_linear_sampler,
            q_spec.CommittedInstanceIndex(),
            q_spec.CommittedGeometryIndex(),
            q_spec.CommittedPrimitiveIndex(),
            q_spec.CommittedTriangleBarycentrics(),
            bias_origin,
            spec_dir,
            spec_hit_dist
        );
        float r_ndl = max(dot(rsurf.normal, sun_dir), 0.0);
        float3 r_direct = float3(0.0, 0.0, 0.0);
        if (r_ndl > 0.0 && !trace_shadow_occluded(g_tlas, rsurf.world_pos + rsurf.normal * 0.004, sun_dir, max_dist, shadow_gi_mask)) {
            r_direct = (rsurf.albedo * INV_PI)
                     * (frame.sun_color_ambient.rgb * frame.sun_dir_intensity.w)
                     * r_ndl;
        }
        spec_incoming = rsurf.emissive + r_direct;
    } else {
        spec_incoming = eval_sky_radiance(spec_dir, frame);
    }

    float n_dot_v = max(dot(surf.normal, view_dir), 1e-4);
    float3 f_env = fresnel_schlick(n_dot_v, spec_f0);
    float3 spec_radiance = f_env * spec_incoming * (1.0 - surf.roughness * 0.72) * frame.rt_params.y;
    float3 total_radiance = surf.emissive + direct_radiance + gi_radiance + spec_radiance;

    float4 prev_clip = mul(frame.prev_view_proj, float4(surf.world_pos, 1.0));
    float2 prev_ndc = prev_clip.xy / max(abs(prev_clip.w), 1e-6);
    float2 prev_uv = float2(prev_ndc.x * 0.5 + 0.5, 0.5 - prev_ndc.y * 0.5);
    float2 prev_px = prev_uv * float2(float(width), float(height));
    float2 curr_px = float2(tid.xy) + 0.5;
    float2 motion_px = prev_px - curr_px;
    float emissive_luma = dot(surf.emissive, float3(0.2126, 0.7152, 0.0722));
    float reactive = clamp(emissive_luma * 0.35, 0.0, 1.0);

    g_out_noisy_radiance[tid.xy] = float4(total_radiance, 1.0);
    g_out_depth[tid.xy] = gb_ed.w;
    g_out_motion[tid.xy] = motion_px;
    g_out_diffuse_albedo[tid.xy] = float4(diff_albedo, 1.0);
    g_out_specular_albedo[tid.xy] = float4(spec_f0, 1.0);
    g_out_normal[tid.xy] = float4(surf.normal, 1.0);
    g_out_roughness[tid.xy] = surf.roughness;
    g_out_spec_hit_dist[tid.xy] = spec_hit_dist;
    g_out_reactive[tid.xy] = reactive;
}

// ============================================================================
// 3) Ada/Blackwell Hardware SER HitObject RayGen Pipeline (Exact Set 0: 0..14)
// ============================================================================
struct TriBaryAttrs {
    float2 bary;
};

[shader("raygeneration")]
void rg_ser_hw_raytrace(
    [[vk::binding(0, 0)]] uniform ConstantBuffer<RtFrameUniforms> g_ser_frame,
    [[vk::binding(1, 0)]] uniform RaytracingAccelerationStructure g_ser_tlas,
    [[vk::binding(2, 0)]] uniform StructuredBuffer<VertexData> g_ser_vertices,
    [[vk::binding(3, 0)]] uniform StructuredBuffer<RtInstanceData> g_ser_instances,
    [[vk::binding(4, 0)]] uniform Texture2D<float4> g_ser_albedo_tex,
    [[vk::binding(5, 0)]] uniform SamplerState g_ser_linear_sampler,
    [[vk::binding(6, 0)]] [[vk::image_format("rgba16f")]] uniform RWTexture2D<float4> g_ser_out_noisy_radiance,
    [[vk::binding(7, 0)]] [[vk::image_format("r32f")]] uniform RWTexture2D<float> g_ser_out_depth,
    [[vk::binding(8, 0)]] [[vk::image_format("rg16f")]] uniform RWTexture2D<float2> g_ser_out_motion,
    [[vk::binding(9, 0)]] [[vk::image_format("rgba16f")]] uniform RWTexture2D<float4> g_ser_out_diffuse_albedo,
    [[vk::binding(10, 0)]] [[vk::image_format("rgba16f")]] uniform RWTexture2D<float4> g_ser_out_specular_albedo,
    [[vk::binding(11, 0)]] [[vk::image_format("rgba16f")]] uniform RWTexture2D<float4> g_ser_out_normal,
    [[vk::binding(12, 0)]] [[vk::image_format("r16f")]] uniform RWTexture2D<float> g_ser_out_roughness,
    [[vk::binding(13, 0)]] [[vk::image_format("r16f")]] uniform RWTexture2D<float> g_ser_out_spec_hit_dist,
    [[vk::binding(14, 0)]] [[vk::image_format("r8")]] uniform RWTexture2D<float> g_ser_out_reactive
) {
    uint2 px = DispatchRaysIndex().xy;
    RtFrameUniforms frame = g_ser_frame;
    uint width = frame.frame_dims_masks.x;
    uint height = frame.frame_dims_masks.y;
    if (px.x >= width || px.y >= height) {
        return;
    }

    uint frame_idx = frame.frame_dims_masks.z;
    uint primary_mask = frame.frame_dims_masks.w & 0xFFu;
    uint shadow_gi_mask = (frame.frame_dims_masks.w >> 8u) & 0xFFu;
    float max_dist = max(frame.camera_pos_rel.w, 200.0);

    float3 ray_origin = frame.camera_pos_rel.xyz;
    float3 ray_dir = compute_primary_ray_dir(px, width, height, frame);

    RayDesc primary_ray;
    primary_ray.Origin = ray_origin;
    primary_ray.Direction = ray_dir;
    primary_ray.TMin = 0.01;
    primary_ray.TMax = max_dist;

    // SER Pass 1: Primary ray HitObject + warp coherence reorder by hit/miss, material & roughness.
    uint primary_payload = 0u;
    HitObject primary_hit = HitObject::TraceRay(
        g_ser_tlas,
        RAY_FLAG_FORCE_OPAQUE,
        primary_mask,
        0u,
        0u,
        0u,
        primary_ray,
        primary_payload
    );
    uint primary_hint = 0u;
    if (primary_hit.IsHit()) {
        RtInstanceData hint_inst = g_ser_instances[primary_hit.GetInstanceIndex()];
        uint mat_bucket = uint(max(hint_inst.metallic_roughness_mat_id.w, 0.0)) & 0xFu;
        uint gloss_bit = (hint_inst.metallic_roughness_mat_id.y < 0.35) ? 1u : 0u;
        primary_hint = 32u | (mat_bucket << 1u) | gloss_bit;
    }
    ReorderThread(primary_hit, primary_hint, 6u);

    if (!primary_hit.IsHit()) {
        float3 sky = eval_sky_radiance(ray_dir, frame);
        g_ser_out_noisy_radiance[px] = float4(sky, 1.0);
        g_ser_out_depth[px] = 1.0;
        g_ser_out_motion[px] = float2(0.0, 0.0);
        g_ser_out_diffuse_albedo[px] = float4(0.0, 0.0, 0.0, 1.0);
        g_ser_out_specular_albedo[px] = float4(0.0, 0.0, 0.0, 1.0);
        g_ser_out_normal[px] = float4(0.0, 1.0, 0.0, 1.0);
        g_ser_out_roughness[px] = 1.0;
        g_ser_out_spec_hit_dist[px] = 0.0;
        g_ser_out_reactive[px] = 0.0;
        return;
    }

    TriBaryAttrs primary_attrs = primary_hit.GetAttributes<TriBaryAttrs>();
    float primary_t = primary_hit.GetRayDesc().TMax;
    HitSurface surf = unpack_triangle_hit(
        g_ser_vertices,
        g_ser_instances,
        g_ser_albedo_tex,
        g_ser_linear_sampler,
        primary_hit.GetInstanceIndex(),
        primary_hit.GetGeometryIndex(),
        primary_hit.GetPrimitiveIndex(),
        primary_attrs.bary,
        ray_origin,
        ray_dir,
        primary_t
    );

    float3 view_dir = -ray_dir;
    float3 bias_origin = surf.world_pos + surf.normal * 0.004;
    float3 sun_dir = normalize(frame.sun_dir_intensity.xyz);

    // 1) Hardware Soft Sun Shadow RayQuery (mask = shadow_gi_mask = 0x02)
    float2 u_sun = spatio_temporal_rand2(px, frame_idx, 1u);
    float3 jittered_sun = sample_cone_direction(sun_dir, frame.rt_params.x, u_sun);
    float3 direct_radiance = float3(0.0, 0.0, 0.0);
    if (dot(surf.normal, jittered_sun) > 0.0) {
        if (!trace_shadow_occluded(g_ser_tlas, bias_origin, jittered_sun, max_dist, shadow_gi_mask)) {
            direct_radiance = eval_direct_sun_pbr(surf, frame, view_dir, jittered_sun);
        }
    }

    // 2) SER Pass 2: 1-Bounce GI HitObject + warp reorder before inline bounce shading!
    float2 u_gi = spatio_temporal_rand2(px, frame_idx, 2u);
    float3 gi_dir = sample_cosine_hemisphere(surf.normal, u_gi);
    RayDesc gi_ray;
    gi_ray.Origin = bias_origin;
    gi_ray.Direction = gi_dir;
    gi_ray.TMin = 0.004;
    gi_ray.TMax = max_dist;

    uint gi_payload = 0u;
    HitObject gi_hit = HitObject::TraceRay(
        g_ser_tlas,
        RAY_FLAG_FORCE_OPAQUE,
        shadow_gi_mask,
        0u,
        0u,
        0u,
        gi_ray,
        gi_payload
    );
    uint gi_hint = 0u;
    if (gi_hit.IsHit()) {
        RtInstanceData b_inst = g_ser_instances[gi_hit.GetInstanceIndex()];
        uint b_bucket = uint(max(b_inst.metallic_roughness_mat_id.w, 0.0)) & 0xFu;
        gi_hint = 16u | b_bucket;
    }
    ReorderThread(gi_hit, gi_hint, 5u);

    float3 indirect_incoming = float3(0.0, 0.0, 0.0);
    if (gi_hit.IsHit()) {
        TriBaryAttrs gi_attrs = gi_hit.GetAttributes<TriBaryAttrs>();
        float gi_t = gi_hit.GetRayDesc().TMax;
        HitSurface bsurf = unpack_triangle_hit(
            g_ser_vertices,
            g_ser_instances,
            g_ser_albedo_tex,
            g_ser_linear_sampler,
            gi_hit.GetInstanceIndex(),
            gi_hit.GetGeometryIndex(),
            gi_hit.GetPrimitiveIndex(),
            gi_attrs.bary,
            bias_origin,
            gi_dir,
            gi_t
        );
        float3 b_direct = float3(0.0, 0.0, 0.0);
        float b_ndl = max(dot(bsurf.normal, sun_dir), 0.0);
        if (b_ndl > 0.0) {
            if (!trace_shadow_occluded(g_ser_tlas, bsurf.world_pos + bsurf.normal * 0.004, sun_dir, max_dist, shadow_gi_mask)) {
                b_direct = (bsurf.albedo * INV_PI)
                         * (frame.sun_color_ambient.rgb * frame.sun_dir_intensity.w)
                         * b_ndl;
            }
        }
        indirect_incoming = bsurf.emissive + b_direct;
    } else {
        indirect_incoming = eval_sky_radiance(gi_dir, frame);
    }

    float3 diff_albedo = surf.albedo * (1.0 - surf.metallic);
    float3 spec_f0 = lerp(float3(0.04, 0.04, 0.04), surf.albedo, surf.metallic);
    float3 gi_radiance = diff_albedo * indirect_incoming * frame.rt_params.y;

    // 3) Hardware Specular Reflection RayQuery
    float2 u_spec = spatio_temporal_rand2(px, frame_idx, 3u);
    float3 refl_ideal = reflect(ray_dir, surf.normal);
    float3 spec_dir = sample_cone_direction(refl_ideal, surf.roughness * surf.roughness * 0.45, u_spec);
    if (dot(spec_dir, surf.normal) <= 0.0) {
        spec_dir = surf.normal;
    }

    RayDesc spec_ray;
    spec_ray.Origin = bias_origin;
    spec_ray.Direction = spec_dir;
    spec_ray.TMin = 0.004;
    spec_ray.TMax = max_dist;

    RayQuery<RAY_FLAG_FORCE_OPAQUE> q_spec;
    q_spec.TraceRayInline(g_ser_tlas, RAY_FLAG_FORCE_OPAQUE, shadow_gi_mask, spec_ray);
    while (q_spec.Proceed()) {}

    float spec_hit_dist = 0.0;
    float3 spec_incoming = float3(0.0, 0.0, 0.0);
    if (q_spec.CommittedStatus() == COMMITTED_TRIANGLE_HIT) {
        spec_hit_dist = q_spec.CommittedRayT();
        HitSurface rsurf = unpack_triangle_hit(
            g_ser_vertices,
            g_ser_instances,
            g_ser_albedo_tex,
            g_ser_linear_sampler,
            q_spec.CommittedInstanceIndex(),
            q_spec.CommittedGeometryIndex(),
            q_spec.CommittedPrimitiveIndex(),
            q_spec.CommittedTriangleBarycentrics(),
            bias_origin,
            spec_dir,
            spec_hit_dist
        );
        float r_ndl = max(dot(rsurf.normal, sun_dir), 0.0);
        float3 r_direct = float3(0.0, 0.0, 0.0);
        if (r_ndl > 0.0 && !trace_shadow_occluded(g_ser_tlas, rsurf.world_pos + rsurf.normal * 0.004, sun_dir, max_dist, shadow_gi_mask)) {
            r_direct = (rsurf.albedo * INV_PI)
                     * (frame.sun_color_ambient.rgb * frame.sun_dir_intensity.w)
                     * r_ndl;
        }
        spec_incoming = rsurf.emissive + r_direct;
    } else {
        spec_incoming = eval_sky_radiance(spec_dir, frame);
    }

    float n_dot_v = max(dot(surf.normal, view_dir), 1e-4);
    float3 f_env = fresnel_schlick(n_dot_v, spec_f0);
    float3 spec_radiance = f_env * spec_incoming * (1.0 - surf.roughness * 0.72) * frame.rt_params.y;
    float3 total_radiance = surf.emissive + direct_radiance + gi_radiance + spec_radiance;

    float4 curr_clip = mul(frame.view_proj, float4(surf.world_pos, 1.0));
    float ndc_depth = clamp(curr_clip.z / max(curr_clip.w, 1e-6), 0.0, 1.0);

    float4 prev_clip = mul(frame.prev_view_proj, float4(surf.world_pos, 1.0));
    float2 prev_ndc = prev_clip.xy / max(abs(prev_clip.w), 1e-6);
    float2 prev_uv = float2(prev_ndc.x * 0.5 + 0.5, 0.5 - prev_ndc.y * 0.5);
    float2 prev_px = prev_uv * float2(float(width), float(height));
    float2 curr_px = float2(px) + 0.5;
    float2 motion_px = prev_px - curr_px;
    float emissive_luma = dot(surf.emissive, float3(0.2126, 0.7152, 0.0722));
    float reactive = clamp(emissive_luma * 0.35, 0.0, 1.0);

    g_ser_out_noisy_radiance[px] = float4(total_radiance, 1.0);
    g_ser_out_depth[px] = ndc_depth;
    g_ser_out_motion[px] = motion_px;
    g_ser_out_diffuse_albedo[px] = float4(diff_albedo, 1.0);
    g_ser_out_specular_albedo[px] = float4(spec_f0, 1.0);
    g_ser_out_normal[px] = float4(surf.normal, 1.0);
    g_ser_out_roughness[px] = surf.roughness;
    g_ser_out_spec_hit_dist[px] = spec_hit_dist;
    g_ser_out_reactive[px] = reactive;
}

// Static trivial SBT stubs (zero dynamic per-material SBT!).
[shader("miss")]
void rmiss_ser_noop(inout uint payload) {}

[shader("closesthit")]
void rchit_ser_noop(inout uint payload, in BuiltInTriangleIntersectionAttributes attr) {}
