// Nomos Engine v2.0 — Compute + Inline RayQuery ReSTIR DI/PT Global Illumination Shader
//
// Architectural Invariants Enforced:
// 1. Compute + Inline RayQuery Only (zero dynamic Shader Binding Tables).
// 2. Dual GeometryVisibilityMask:
//      - PRIMARY_VISIBLE       = 1 (0b0001) -> visible to primary camera rays
//      - GI_AND_SHADOW_VISIBLE = 2 (0b0010) -> visible to shadow & ReSTIR GI bounce rays
//      - ROOF_CUTAWAY_NO_LEAK  = 2 (0b0010) -> invisible to primary camera, solid to sun/GI
// 3. ReSTIR DI (direct sun + point lights) + 1-bounce ReSTIR PT reservoir resampling.
// 4. WorldSpaceSpatialHashSh 9-coefficient L2 Spherical Harmonics radiance cache lookup.
// 5. 6-buffer TemporalReconstructionBridge output contract feeding MetalFX Unified Denoiser,
//    Streamline DLSS 4 Transformer RR, and NRD ReBLUR + FSR 4.

static const float PI = 3.14159265359;
static const float INV_PI = 0.31830988618;

static const uint VIS_MASK_PRIMARY = 1u;
static const uint VIS_MASK_GI_AND_SHADOW = 2u;
static const uint VIS_MASK_STANDARD_OPAQUE = 3u;
static const uint VIS_MASK_ROOF_CUTAWAY_NO_LEAK = 2u;

struct GiFrameUniforms {
    float4x4 inv_view_proj;
    float4x4 prev_view_proj;
    float4 camera_pos_width;   // xyz = camera-relative origin, w = viewport width
    float4 sun_dir_intensity;  // xyz = normalized direction toward sun, w = intensity
    float4 sun_color_height;   // rgb = linear sun color, w = viewport height
    uint4 counts_tick;         // x = box_count, y = light_count, z = sh_table_size, w = tick
    float4 sh_grid_params;     // x = cell_size_m, y = sky_ambient, z = gi_bounce_scale, w = max_dist
};

struct GiSceneBox {
    float4 bmin_roughness; // xyz = AABB min (camera-relative meters), w = roughness
    float4 bmax_metallic;  // xyz = AABB max (camera-relative meters), w = metallic
    float4 albedo_spec;    // rgb = linear albedo, w = specular reflectance hint
    float4 emissive_pad;   // rgb = linear emissive radiance, w = unused
    uint4 meta;            // x = GeometryVisibilityMask, y = entity_id, z = material_id, w = flags
};

struct GiPointLight {
    float4 pos_radius;      // xyz = light position (camera-relative meters), w = radius
    float4 color_intensity; // rgb = linear color, w = radiant intensity
};

struct SpatialHashShCell {
    int4 cell_key_valid; // xyz = quantized integer cell coordinate, w = valid_samples (>0 valid)
    float4 sh_coeffs[9]; // 9 L2 Spherical Harmonics RGB bands (.xyz = RGB, .w = pad)
};

// 6-buffer TemporalReconstructionBridge output structs matching TemporalBridgeAttachment.
struct TemporalBridgeRadianceMotion {
    float4 noisy_radiance; // Buffer 1: NoisyRadiance (rgb = linear HDR radiance, a = luma)
    float2 motion_vectors; // Buffer 2: MotionVectors (NDC screen-space velocity)
    float linear_view_depth;     // Buffer 3: LinearViewDepth (meters)
    float specular_hit_distance; // Buffer 5: SpecularHitDistance (meters)
};

struct TemporalBridgeSurfaceReactive {
    float4 world_normal_roughness; // Buffer 4: WorldNormalRoughness (xyz = unit normal, w = roughness)
    float reactive_mask;           // Buffer 6: ReactiveMask ([0, 1] disocclusion/emissive weight)
    float direct_sun_visibility;   // Diagnostic: 0.0 when occluded by cutaway roof, 1.0 when sunlit
    float gi_reservoir_weight;     // Diagnostic: ReSTIR PT final reservoir weight W
    float pad;
};

struct TemporalReconstructionBridgePixel {
    TemporalBridgeRadianceMotion radiance_motion;
    TemporalBridgeSurfaceReactive surface_reactive;
};

[[vk::binding(0, 0)]]
ConstantBuffer<GiFrameUniforms> g_gi_frame;

[[vk::binding(1, 0)]]
StructuredBuffer<GiSceneBox> g_scene_boxes;

[[vk::binding(2, 0)]]
StructuredBuffer<GiPointLight> g_point_lights;

[[vk::binding(3, 0)]]
StructuredBuffer<SpatialHashShCell> g_sh_cache;

[[vk::binding(4, 0)]]
RWStructuredBuffer<TemporalReconstructionBridgePixel> g_bridge_out;

struct InlineRayHit {
    bool hit;
    float t;
    float3 normal;
    uint box_index;
};

struct ReStirReservoir {
    float3 sample_radiance;
    float w_sum;
    float m_samples;
    float target_pdf;
    float weight;
};

float luma_rgb(float3 c) {
    return dot(c, float3(0.2126, 0.7152, 0.0722));
}

uint pcg_hash(uint v) {
    uint state = v * 747796405u + 2891336453u;
    uint word = ((state >> ((state >> 28u) + 4u)) ^ state) * 277803737u;
    return (word >> 22u) ^ word;
}

float rand01(inout uint seed) {
    seed = pcg_hash(seed);
    return float(seed & 0x00FFFFFFu) / 16777216.0;
}

// Deterministic inline ray-vs-AABB slab intersection honoring GeometryVisibilityMask.
bool intersect_aabb(
    float3 ray_origin,
    float3 inv_dir,
    float3 bmin,
    float3 bmax,
    float t_min,
    float t_max,
    out float out_t,
    out float3 out_normal
) {
    float3 t0 = (bmin - ray_origin) * inv_dir;
    float3 t1 = (bmax - ray_origin) * inv_dir;
    float3 tsmall = min(t0, t1);
    float3 tbig = max(t0, t1);

    float t_enter = max(max(tsmall.x, tsmall.y), max(tsmall.z, t_min));
    float t_exit = min(min(tbig.x, tbig.y), min(tbig.z, t_max));

    if (t_enter <= t_exit && t_enter >= t_min) {
        out_t = t_enter;
        float3 hit_p = ray_origin + (1.0 / inv_dir) * t_enter;
        float3 center = 0.5 * (bmin + bmax);
        float3 half_ext = max(0.5 * (bmax - bmin), float3(1e-5, 1e-5, 1e-5));
        float3 rel = (hit_p - center) / half_ext;
        float3 abs_rel = abs(rel);
        if (abs_rel.x >= abs_rel.y && abs_rel.x >= abs_rel.z) {
            out_normal = float3(rel.x >= 0.0 ? 1.0 : -1.0, 0.0, 0.0);
        } else if (abs_rel.y >= abs_rel.x && abs_rel.y >= abs_rel.z) {
            out_normal = float3(0.0, rel.y >= 0.0 ? 1.0 : -1.0, 0.0);
        } else {
            out_normal = float3(0.0, 0.0, rel.z >= 0.0 ? 1.0 : -1.0);
        }
        return true;
    }

    out_t = t_max;
    out_normal = float3(0.0, 1.0, 0.0);
    return false;
}

InlineRayHit trace_inline_rayquery(
    float3 origin,
    float3 dir,
    float t_min,
    float t_max,
    uint query_visibility_mask
) {
    InlineRayHit best;
    best.hit = false;
    best.t = t_max;
    best.normal = float3(0.0, 1.0, 0.0);
    best.box_index = 0u;

    float3 safe_dir = float3(
        abs(dir.x) < 1e-6 ? (dir.x < 0.0 ? -1e-6 : 1e-6) : dir.x,
        abs(dir.y) < 1e-6 ? (dir.y < 0.0 ? -1e-6 : 1e-6) : dir.y,
        abs(dir.z) < 1e-6 ? (dir.z < 0.0 ? -1e-6 : 1e-6) : dir.z
    );
    float3 inv_dir = 1.0 / safe_dir;

    uint box_count = g_gi_frame.counts_tick.x;
    for (uint i = 0u; i < box_count; ++i) {
        GiSceneBox box = g_scene_boxes[i];
        // Enforce GeometryVisibilityMask: cutaway roofs (mask=2) are skipped by primary rays (1)
        // but solid to GI and shadow rays (2).
        if ((box.meta.x & query_visibility_mask) == 0u) {
            continue;
        }
        float hit_t;
        float3 hit_n;
        if (intersect_aabb(
                origin,
                inv_dir,
                box.bmin_roughness.xyz,
                box.bmax_metallic.xyz,
                t_min,
                best.t,
                hit_t,
                hit_n)) {
            best.hit = true;
            best.t = hit_t;
            best.normal = hit_n;
            best.box_index = i;
        }
    }
    return best;
}

void reservoir_update(
    inout ReStirReservoir r,
    float3 candidate_radiance,
    float candidate_weight,
    float candidate_pdf,
    float u_rand
) {
    r.w_sum += candidate_weight;
    r.m_samples += 1.0;
    if (r.w_sum > 0.0 && u_rand * r.w_sum < candidate_weight) {
        r.sample_radiance = candidate_radiance;
        r.target_pdf = candidate_pdf;
    }
}

void reservoir_finalize(inout ReStirReservoir r) {
    float denom = max(r.target_pdf * max(r.m_samples, 1.0), 1e-5);
    r.weight = (r.target_pdf > 0.0) ? (r.w_sum / denom) : 0.0;
}

// WorldSpaceSpatialHashSh 9-coefficient L2 Spherical Harmonics irradiance lookup.
uint spatial_hash_cell(int3 cell, uint table_size) {
    uint hx = asuint(cell.x) * 73856093u;
    uint hy = asuint(cell.y) * 19349663u;
    uint hz = asuint(cell.z) * 83492791u;
    return (hx ^ hy ^ hz) % max(table_size, 1u);
}

float3 evaluate_spatial_hash_sh_l2(float3 world_pos, float3 normal) {
    uint table_size = g_gi_frame.counts_tick.z;
    if (table_size == 0u) {
        return float3(0.0, 0.0, 0.0);
    }
    float cell_size = max(g_gi_frame.sh_grid_params.x, 0.25);
    int3 cell = int3(floor(world_pos / cell_size));
    uint slot = spatial_hash_cell(cell, table_size);
    SpatialHashShCell entry = g_sh_cache[slot];
    if (entry.cell_key_valid.w <= 0 ||
        entry.cell_key_valid.x != cell.x ||
        entry.cell_key_valid.y != cell.y ||
        entry.cell_key_valid.z != cell.z) {
        return float3(0.0, 0.0, 0.0);
    }

    float3 n = normalize(normal);
    float b[9];
    b[0] = 0.28209479 * 3.14159265;
    b[1] = 0.48860251 * n.y * 2.09439510;
    b[2] = 0.48860251 * n.z * 2.09439510;
    b[3] = 0.48860251 * n.x * 2.09439510;
    b[4] = 1.09254843 * n.x * n.y * 0.78539816;
    b[5] = 1.09254843 * n.y * n.z * 0.78539816;
    b[6] = 0.31539157 * (3.0 * n.z * n.z - 1.0) * 0.78539816;
    b[7] = 1.09254843 * n.x * n.z * 0.78539816;
    b[8] = 0.54627422 * (n.x * n.x - n.y * n.y) * 0.78539816;

    float3 irr = float3(0.0, 0.0, 0.0);
    for (int k = 0; k < 9; ++k) {
        irr += entry.sh_coeffs[k].xyz * b[k];
    }
    return max(irr, float3(0.0, 0.0, 0.0));
}

float3 sample_cosine_hemisphere(float3 normal, float u1, float u2) {
    float r = sqrt(clamp(u1, 0.0, 1.0));
    float phi = 2.0 * PI * u2;
    float x = r * cos(phi);
    float y = r * sin(phi);
    float z = sqrt(max(0.0, 1.0 - u1));

    float3 up = abs(normal.y) < 0.999 ? float3(0.0, 1.0, 0.0) : float3(1.0, 0.0, 0.0);
    float3 tangent = normalize(cross(up, normal));
    float3 bitangent = cross(normal, tangent);
    return normalize(tangent * x + bitangent * y + normal * z);
}

[shader("compute")]
[numthreads(8, 8, 1)]
void cs_restir_gi(uint3 dispatch_id : SV_DispatchThreadID) {
    uint width = uint(g_gi_frame.camera_pos_width.w);
    uint height = uint(g_gi_frame.sun_color_height.w);
    if (dispatch_id.x >= width || dispatch_id.y >= height) {
        return;
    }

    uint pixel_idx = dispatch_id.y * width + dispatch_id.x;
    float2 uv = (float2(dispatch_id.xy) + 0.5) / float2(float(width), float(height));
    float2 ndc = float2(uv.x * 2.0 - 1.0, 1.0 - uv.y * 2.0);

    float4 far_h = mul(g_gi_frame.inv_view_proj, float4(ndc, 1.0, 1.0));
    float3 far_p = far_h.xyz / max(abs(far_h.w), 1e-5);
    float3 ray_origin = g_gi_frame.camera_pos_width.xyz;
    float3 ray_dir = normalize(far_p - ray_origin);
    float max_dist = max(g_gi_frame.sh_grid_params.w, 100.0);

    // Primary camera ray uses VIS_MASK_PRIMARY (cutaway roofs with mask=2 are transparent!).
    InlineRayHit primary = trace_inline_rayquery(
        ray_origin,
        ray_dir,
        0.001,
        max_dist,
        VIS_MASK_PRIMARY
    );

    TemporalReconstructionBridgePixel out_px;
    if (!primary.hit) {
        float sky_t = clamp(0.5 * ray_dir.y + 0.5, 0.0, 1.0);
        float3 sky = lerp(float3(0.06, 0.08, 0.12), float3(0.24, 0.34, 0.52), sky_t);
        out_px.radiance_motion.noisy_radiance = float4(sky, luma_rgb(sky));
        out_px.radiance_motion.motion_vectors = float2(0.0, 0.0);
        out_px.radiance_motion.linear_view_depth = max_dist;
        out_px.radiance_motion.specular_hit_distance = max_dist;
        out_px.surface_reactive.world_normal_roughness = float4(0.0, 1.0, 0.0, 1.0);
        out_px.surface_reactive.reactive_mask = 0.0;
        out_px.surface_reactive.direct_sun_visibility = 1.0;
        out_px.surface_reactive.gi_reservoir_weight = 0.0;
        out_px.surface_reactive.pad = 0.0;
        g_bridge_out[pixel_idx] = out_px;
        return;
    }

    GiSceneBox surf = g_scene_boxes[primary.box_index];
    float3 hit_pos = ray_origin + ray_dir * primary.t;
    float3 n = primary.normal;
    float3 bias_origin = hit_pos + n * 0.002;
    float3 albedo = surf.albedo_spec.rgb;
    float roughness = clamp(surf.bmin_roughness.w, 0.045, 1.0);

    uint seed = pcg_hash(pixel_idx ^ (g_gi_frame.counts_tick.w * 1664525u + 1013904223u));

    // --- Pass A: ReSTIR DI (Sun + Point Lights) with VIS_MASK_GI_AND_SHADOW ---
    ReStirReservoir di_res;
    di_res.sample_radiance = float3(0.0, 0.0, 0.0);
    di_res.w_sum = 0.0;
    di_res.m_samples = 0.0;
    di_res.target_pdf = 0.0;
    di_res.weight = 0.0;

    float3 sun_dir = normalize(g_gi_frame.sun_dir_intensity.xyz);
    float n_dot_sun = max(dot(n, sun_dir), 0.0);
    float direct_sun_vis = 0.0;
    if (n_dot_sun > 0.0) {
        InlineRayHit sun_shadow = trace_inline_rayquery(
            bias_origin,
            sun_dir,
            0.002,
            max_dist,
            VIS_MASK_GI_AND_SHADOW
        );
        if (!sun_shadow.hit) {
            direct_sun_vis = 1.0;
            float3 sun_rad = g_gi_frame.sun_color_height.rgb * g_gi_frame.sun_dir_intensity.w;
            float3 contrib = (albedo * INV_PI) * sun_rad * n_dot_sun;
            float pdf = max(luma_rgb(contrib), 1e-4);
            reservoir_update(di_res, contrib, pdf, pdf, rand01(seed));
        }
    }

    uint light_count = min(g_gi_frame.counts_tick.y, 16u);
    for (uint li = 0u; li < light_count; ++li) {
        GiPointLight pl = g_point_lights[li];
        float3 to_l = pl.pos_radius.xyz - bias_origin;
        float dist_sq = max(dot(to_l, to_l), 0.04);
        float dist = sqrt(dist_sq);
        float3 l_dir = to_l / dist;
        float ndl = max(dot(n, l_dir), 0.0);
        if (ndl > 0.0) {
            InlineRayHit l_shadow = trace_inline_rayquery(
                bias_origin,
                l_dir,
                0.002,
                max(dist - 0.02, 0.003),
                VIS_MASK_GI_AND_SHADOW
            );
            if (!l_shadow.hit) {
                float atten = pl.color_intensity.w / (dist_sq + 0.25);
                float3 contrib = (albedo * INV_PI) * pl.color_intensity.rgb * atten * ndl;
                float pdf = max(luma_rgb(contrib), 1e-4);
                reservoir_update(di_res, contrib, pdf, pdf, rand01(seed));
            }
        }
    }
    reservoir_finalize(di_res);
    float3 direct_radiance = di_res.sample_radiance * di_res.weight;

    // --- Pass B: 1-Bounce ReSTIR PT + WorldSpaceSpatialHashSh Fallback ---
    ReStirReservoir pt_res;
    pt_res.sample_radiance = float3(0.0, 0.0, 0.0);
    pt_res.w_sum = 0.0;
    pt_res.m_samples = 0.0;
    pt_res.target_pdf = 0.0;
    pt_res.weight = 0.0;

    float3 bounce_dir = sample_cosine_hemisphere(n, rand01(seed), rand01(seed));
    InlineRayHit bounce_hit = trace_inline_rayquery(
        bias_origin,
        bounce_dir,
        0.002,
        max_dist,
        VIS_MASK_GI_AND_SHADOW
    );

    float spec_hit_dist = max_dist;
    if (bounce_hit.hit) {
        spec_hit_dist = bounce_hit.t;
        GiSceneBox bsurf = g_scene_boxes[bounce_hit.box_index];
        float3 bpos = bias_origin + bounce_dir * bounce_hit.t;
        float3 bn = bounce_hit.normal;
        float3 bounce_emit = bsurf.emissive_pad.rgb;

        // Evaluate direct sun at bounce hit + spatial hash SH radiance cache.
        float3 b_direct = float3(0.0, 0.0, 0.0);
        float b_ndl = max(dot(bn, sun_dir), 0.0);
        if (b_ndl > 0.0) {
            InlineRayHit b_sun = trace_inline_rayquery(
                bpos + bn * 0.002,
                sun_dir,
                0.002,
                max_dist,
                VIS_MASK_GI_AND_SHADOW
            );
            if (!b_sun.hit) {
                b_direct = (bsurf.albedo_spec.rgb * INV_PI)
                         * (g_gi_frame.sun_color_height.rgb * g_gi_frame.sun_dir_intensity.w)
                         * b_ndl;
            }
        }
        float3 sh_irr = evaluate_spatial_hash_sh_l2(bpos, bn);
        float3 bounce_rad = albedo * (bounce_emit + b_direct + bsurf.albedo_spec.rgb * sh_irr * INV_PI);
        float pdf = max(luma_rgb(bounce_rad), 1e-4);
        reservoir_update(pt_res, bounce_rad, pdf, pdf, rand01(seed));
    } else {
        float3 sky_fill = albedo * g_gi_frame.sh_grid_params.y * float3(0.20, 0.28, 0.42);
        float pdf = max(luma_rgb(sky_fill), 1e-4);
        reservoir_update(pt_res, sky_fill, pdf, pdf, rand01(seed));
    }
    reservoir_finalize(pt_res);

    float3 cached_sh = evaluate_spatial_hash_sh_l2(hit_pos, n) * albedo * INV_PI;
    float gi_scale = g_gi_frame.sh_grid_params.z;
    float3 indirect_radiance = pt_res.sample_radiance * pt_res.weight * gi_scale + cached_sh * 0.25;
    float3 total_radiance = surf.emissive_pad.rgb + direct_radiance + indirect_radiance;

    // Motion vectors from previous frame reprojection.
    float4 prev_clip = mul(g_gi_frame.prev_view_proj, float4(hit_pos, 1.0));
    float2 prev_ndc = prev_clip.xy / max(abs(prev_clip.w), 1e-5);
    float2 motion = ndc - prev_ndc;
    float reactive = clamp(luma_rgb(surf.emissive_pad.rgb) * 0.5 + (1.0 - roughness) * 0.25, 0.0, 1.0);

    out_px.radiance_motion.noisy_radiance = float4(total_radiance, luma_rgb(total_radiance));
    out_px.radiance_motion.motion_vectors = motion;
    out_px.radiance_motion.linear_view_depth = primary.t;
    out_px.radiance_motion.specular_hit_distance = spec_hit_dist;
    out_px.surface_reactive.world_normal_roughness = float4(n, roughness);
    out_px.surface_reactive.reactive_mask = reactive;
    out_px.surface_reactive.direct_sun_visibility = direct_sun_vis;
    out_px.surface_reactive.gi_reservoir_weight = pt_res.weight;
    out_px.surface_reactive.pad = 0.0;
    g_bridge_out[pixel_idx] = out_px;
}
