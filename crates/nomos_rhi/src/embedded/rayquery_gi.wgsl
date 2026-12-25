struct _MatrixStorage_float4x4_ColMajorstd140_0
{
    @align(16) data_0 : array<vec4<f32>, i32(4)>,
};

struct GiFrameUniforms_std140_0
{
    @align(16) inv_view_proj_0 : _MatrixStorage_float4x4_ColMajorstd140_0,
    @align(16) prev_view_proj_0 : _MatrixStorage_float4x4_ColMajorstd140_0,
    @align(16) camera_pos_width_0 : vec4<f32>,
    @align(16) sun_dir_intensity_0 : vec4<f32>,
    @align(16) sun_color_height_0 : vec4<f32>,
    @align(16) counts_tick_0 : vec4<u32>,
    @align(16) sh_grid_params_0 : vec4<f32>,
};

@binding(0) @group(0) var<uniform> g_gi_frame_0 : GiFrameUniforms_std140_0;
struct GiSceneBox_std430_0
{
    @align(16) bmin_roughness_0 : vec4<f32>,
    @align(16) bmax_metallic_0 : vec4<f32>,
    @align(16) albedo_spec_0 : vec4<f32>,
    @align(16) emissive_pad_0 : vec4<f32>,
    @align(16) meta_0 : vec4<u32>,
};

@binding(1) @group(0) var<storage, read> g_scene_boxes_0 : array<GiSceneBox_std430_0>;

struct TemporalBridgeRadianceMotion_std430_0
{
    @align(16) noisy_radiance_0 : vec4<f32>,
    @align(16) motion_vectors_0 : vec2<f32>,
    @align(8) linear_view_depth_0 : f32,
    @align(4) specular_hit_distance_0 : f32,
};

struct TemporalBridgeSurfaceReactive_std430_0
{
    @align(16) world_normal_roughness_0 : vec4<f32>,
    @align(16) reactive_mask_0 : f32,
    @align(4) direct_sun_visibility_0 : f32,
    @align(8) gi_reservoir_weight_0 : f32,
    @align(4) pad_0 : f32,
};

struct TemporalReconstructionBridgePixel_std430_0
{
    @align(16) radiance_motion_0 : TemporalBridgeRadianceMotion_std430_0,
    @align(16) surface_reactive_0 : TemporalBridgeSurfaceReactive_std430_0,
};

@binding(4) @group(0) var<storage, read_write> g_bridge_out_0 : array<TemporalReconstructionBridgePixel_std430_0>;

struct GiPointLight_std430_0
{
    @align(16) pos_radius_0 : vec4<f32>,
    @align(16) color_intensity_0 : vec4<f32>,
};

@binding(2) @group(0) var<storage, read> g_point_lights_0 : array<GiPointLight_std430_0>;

struct SpatialHashShCell_std430_0
{
    @align(16) cell_key_valid_0 : vec4<i32>,
    @align(16) sh_coeffs_0 : array<vec4<f32>, i32(9)>,
};

@binding(3) @group(0) var<storage, read> g_sh_cache_0 : array<SpatialHashShCell_std430_0>;

fn intersect_aabb_0( ray_origin_0 : vec3<f32>,  inv_dir_0 : vec3<f32>,  bmin_0 : vec3<f32>,  bmax_0 : vec3<f32>,  t_min_0 : f32,  t_max_0 : f32,  out_t_0 : ptr<function, f32>,  out_normal_0 : ptr<function, vec3<f32>>) -> bool
{
    var t0_0 : vec3<f32> = (bmin_0 - ray_origin_0) * inv_dir_0;
    var t1_0 : vec3<f32> = (bmax_0 - ray_origin_0) * inv_dir_0;
    var _S1 : vec3<f32> = min(t0_0, t1_0);
    var _S2 : vec3<f32> = max(t0_0, t1_0);
    var _S3 : f32 = max(max(_S1.x, _S1.y), max(_S1.z, t_min_0));
    var _S4 : bool;
    if((_S3 <= (min(min(_S2.x, _S2.y), min(_S2.z, t_max_0)))))
    {
        _S4 = (_S3 >= t_min_0);
    }
    else
    {
        _S4 = false;
    }
    if(_S4)
    {
        (*out_t_0) = _S3;
        var _S5 : vec3<f32> = vec3<f32>(0.5f);
        var rel_0 : vec3<f32> = (ray_origin_0 + vec3<f32>(1.0f) / inv_dir_0 * vec3<f32>(_S3) - _S5 * (bmin_0 + bmax_0)) / max(_S5 * (bmax_0 - bmin_0), vec3<f32>(9.9999997473787516e-06f, 9.9999997473787516e-06f, 9.9999997473787516e-06f));
        var abs_rel_0 : vec3<f32> = abs(rel_0);
        var _S6 : f32 = abs_rel_0.x;
        var _S7 : f32 = abs_rel_0.y;
        if((_S6 >= _S7))
        {
            _S4 = (_S6 >= (abs_rel_0.z));
        }
        else
        {
            _S4 = false;
        }
        var _S8 : f32;
        if(_S4)
        {
            if(((rel_0.x) >= 0.0f))
            {
                _S8 = 1.0f;
            }
            else
            {
                _S8 = -1.0f;
            }
            (*out_normal_0) = vec3<f32>(_S8, 0.0f, 0.0f);
        }
        else
        {
            if((_S7 >= _S6))
            {
                _S4 = (_S7 >= (abs_rel_0.z));
            }
            else
            {
                _S4 = false;
            }
            if(_S4)
            {
                if(((rel_0.y) >= 0.0f))
                {
                    _S8 = 1.0f;
                }
                else
                {
                    _S8 = -1.0f;
                }
                (*out_normal_0) = vec3<f32>(0.0f, _S8, 0.0f);
            }
            else
            {
                if(((rel_0.z) >= 0.0f))
                {
                    _S8 = 1.0f;
                }
                else
                {
                    _S8 = -1.0f;
                }
                (*out_normal_0) = vec3<f32>(0.0f, 0.0f, _S8);
            }
        }
        return true;
    }
    (*out_t_0) = t_max_0;
    (*out_normal_0) = vec3<f32>(0.0f, 1.0f, 0.0f);
    return false;
}

struct InlineRayHit_0
{
     hit_0 : bool,
     t_0 : f32,
     normal_0 : vec3<f32>,
     box_index_0 : u32,
};

fn trace_inline_rayquery_0( origin_0 : vec3<f32>,  dir_0 : vec3<f32>,  t_min_1 : f32,  t_max_1 : f32,  query_visibility_mask_0 : u32) -> InlineRayHit_0
{
    var best_0 : InlineRayHit_0;
    best_0.hit_0 = false;
    best_0.t_0 = t_max_1;
    best_0.normal_0 = vec3<f32>(0.0f, 1.0f, 0.0f);
    best_0.box_index_0 = u32(0);
    var _S9 : f32 = dir_0.x;
    var _S10 : f32;
    if(((abs(_S9)) < 9.99999997475242708e-07f))
    {
        if((_S9 < 0.0f))
        {
            _S10 = -9.99999997475242708e-07f;
        }
        else
        {
            _S10 = 9.99999997475242708e-07f;
        }
    }
    else
    {
        _S10 = _S9;
    }
    var _S11 : f32 = dir_0.y;
    var _S12 : f32;
    if(((abs(_S11)) < 9.99999997475242708e-07f))
    {
        if((_S11 < 0.0f))
        {
            _S12 = -9.99999997475242708e-07f;
        }
        else
        {
            _S12 = 9.99999997475242708e-07f;
        }
    }
    else
    {
        _S12 = _S11;
    }
    var _S13 : f32 = dir_0.z;
    var _S14 : f32;
    if(((abs(_S13)) < 9.99999997475242708e-07f))
    {
        if((_S13 < 0.0f))
        {
            _S14 = -9.99999997475242708e-07f;
        }
        else
        {
            _S14 = 9.99999997475242708e-07f;
        }
    }
    else
    {
        _S14 = _S13;
    }
    var _S15 : vec3<f32> = vec3<f32>(1.0f) / vec3<f32>(_S10, _S12, _S14);
    var _S16 : u32 = g_gi_frame_0.counts_tick_0.x;
    var i_0 : u32 = u32(0);
    loop
    {
        if((i_0 < _S16))
        {
        }
        else
        {
            break;
        }
        var box_0 : GiSceneBox_std430_0 = g_scene_boxes_0[i_0];
        if((((box_0.meta_0.x) & (query_visibility_mask_0))) == u32(0))
        {
            i_0 = i_0 + u32(1);
            continue;
        }
        var hit_t_0 : f32;
        var hit_n_0 : vec3<f32>;
        var _S17 : bool = intersect_aabb_0(origin_0, _S15, box_0.bmin_roughness_0.xyz, box_0.bmax_metallic_0.xyz, t_min_1, best_0.t_0, &(hit_t_0), &(hit_n_0));
        if(_S17)
        {
            best_0.hit_0 = true;
            best_0.t_0 = hit_t_0;
            best_0.normal_0 = hit_n_0;
            best_0.box_index_0 = i_0;
        }
        i_0 = i_0 + u32(1);
    }
    return best_0;
}

fn luma_rgb_0( c_0 : vec3<f32>) -> f32
{
    return dot(c_0, vec3<f32>(0.2125999927520752f, 0.71520000696182251f, 0.072200000286102295f));
}

fn pcg_hash_0( v_0 : u32) -> u32
{
    var state_0 : u32 = v_0 * u32(747796405) + u32(2891336453);
    var word_0 : u32 = ((((state_0 >> ((((state_0 >> (u32(28)))) + u32(4))))) ^ (state_0))) * u32(277803737);
    return (((word_0 >> (u32(22)))) ^ (word_0));
}

fn rand01_0( seed_0 : ptr<function, u32>) -> f32
{
    var _S18 : u32 = pcg_hash_0((*seed_0));
    (*seed_0) = _S18;
    return f32((_S18 & (u32(16777215)))) / 1.6777216e+07f;
}

struct ReStirReservoir_0
{
     sample_radiance_0 : vec3<f32>,
     w_sum_0 : f32,
     m_samples_0 : f32,
     target_pdf_0 : f32,
     weight_0 : f32,
};

fn reservoir_update_0( r_0 : ptr<function, ReStirReservoir_0>,  candidate_radiance_0 : vec3<f32>,  candidate_weight_0 : f32,  candidate_pdf_0 : f32,  u_rand_0 : f32)
{
    var _S19 : f32 = (*r_0).w_sum_0 + candidate_weight_0;
    (*r_0).w_sum_0 = _S19;
    (*r_0).m_samples_0 = (*r_0).m_samples_0 + 1.0f;
    var _S20 : bool;
    if((_S19 > 0.0f))
    {
        _S20 = ((u_rand_0 * (*r_0).w_sum_0) < candidate_weight_0);
    }
    else
    {
        _S20 = false;
    }
    if(_S20)
    {
        (*r_0).sample_radiance_0 = candidate_radiance_0;
        (*r_0).target_pdf_0 = candidate_pdf_0;
    }
    return;
}

fn reservoir_finalize_0( r_1 : ptr<function, ReStirReservoir_0>)
{
    var _S21 : f32 = max((*r_1).target_pdf_0 * max((*r_1).m_samples_0, 1.0f), 9.9999997473787516e-06f);
    var _S22 : f32;
    if((((*r_1).target_pdf_0) > 0.0f))
    {
        _S22 = (*r_1).w_sum_0 / _S21;
    }
    else
    {
        _S22 = 0.0f;
    }
    (*r_1).weight_0 = _S22;
    return;
}

fn sample_cosine_hemisphere_0( normal_1 : vec3<f32>,  u1_0 : f32,  u2_0 : f32) -> vec3<f32>
{
    var r_2 : f32 = sqrt(clamp(u1_0, 0.0f, 1.0f));
    var phi_0 : f32 = 6.2831854820251465f * u2_0;
    var x_0 : f32 = r_2 * cos(phi_0);
    var y_0 : f32 = r_2 * sin(phi_0);
    var z_0 : f32 = sqrt(max(0.0f, 1.0f - u1_0));
    var up_0 : vec3<f32>;
    if(((abs(normal_1.y)) < 0.99900001287460327f))
    {
        up_0 = vec3<f32>(0.0f, 1.0f, 0.0f);
    }
    else
    {
        up_0 = vec3<f32>(1.0f, 0.0f, 0.0f);
    }
    var tangent_0 : vec3<f32> = normalize(cross(up_0, normal_1));
    return normalize(tangent_0 * vec3<f32>(x_0) + cross(normal_1, tangent_0) * vec3<f32>(y_0) + normal_1 * vec3<f32>(z_0));
}

fn spatial_hash_cell_0( cell_0 : vec3<i32>,  table_size_0 : u32) -> u32
{
    var _S23 : u32 = ((((((bitcast<u32>((cell_0.x))) * u32(73856093)) ^ (((bitcast<u32>((cell_0.y))) * u32(19349663))))) ^ (((bitcast<u32>((cell_0.z))) * u32(83492791))))) % max(table_size_0, u32(1));
    return _S23;
}

fn evaluate_spatial_hash_sh_l2_0( world_pos_0 : vec3<f32>,  normal_2 : vec3<f32>) -> vec3<f32>
{
    var table_size_1 : u32 = g_gi_frame_0.counts_tick_0.z;
    if(table_size_1 == u32(0))
    {
        return vec3<f32>(0.0f, 0.0f, 0.0f);
    }
    var _S24 : vec3<i32> = vec3<i32>(floor(world_pos_0 / vec3<f32>(max(g_gi_frame_0.sh_grid_params_0.x, 0.25f))));
    var slot_0 : u32 = spatial_hash_cell_0(_S24, table_size_1);
    var _S25 : vec4<i32> = g_sh_cache_0[slot_0].cell_key_valid_0;
    var _S26 : bool;
    if(((g_sh_cache_0[slot_0].cell_key_valid_0.w) <= i32(0)))
    {
        _S26 = true;
    }
    else
    {
        _S26 = (_S25.x) != (_S24.x);
    }
    if(_S26)
    {
        _S26 = true;
    }
    else
    {
        _S26 = (_S25.y) != (_S24.y);
    }
    if(_S26)
    {
        _S26 = true;
    }
    else
    {
        _S26 = (_S25.z) != (_S24.z);
    }
    if(_S26)
    {
        return vec3<f32>(0.0f, 0.0f, 0.0f);
    }
    var n_0 : vec3<f32> = normalize(normal_2);
    var b_0 : array<f32, i32(9)>;
    b_0[i32(0)] = 0.88622689247131348f;
    var _S27 : f32 = n_0.y;
    b_0[i32(1)] = 0.48860251903533936f * _S27 * 2.0943951606750488f;
    var _S28 : f32 = n_0.z;
    b_0[i32(2)] = 0.48860251903533936f * _S28 * 2.0943951606750488f;
    var _S29 : f32 = n_0.x;
    b_0[i32(3)] = 0.48860251903533936f * _S29 * 2.0943951606750488f;
    var _S30 : f32 = 1.0925484895706177f * _S29;
    b_0[i32(4)] = _S30 * _S27 * 0.78539818525314331f;
    b_0[i32(5)] = 1.0925484895706177f * _S27 * _S28 * 0.78539818525314331f;
    b_0[i32(6)] = 0.31539157032966614f * (3.0f * _S28 * _S28 - 1.0f) * 0.78539818525314331f;
    b_0[i32(7)] = _S30 * _S28 * 0.78539818525314331f;
    b_0[i32(8)] = 0.54627424478530884f * (_S29 * _S29 - _S27 * _S27) * 0.78539818525314331f;
    const _S31 : vec3<f32> = vec3<f32>(0.0f, 0.0f, 0.0f);
    var k_0 : i32 = i32(0);
    var irr_0 : vec3<f32> = _S31;
    loop
    {
        if((k_0 < i32(9)))
        {
        }
        else
        {
            break;
        }
        var irr_1 : vec3<f32> = irr_0 + g_sh_cache_0[slot_0].sh_coeffs_0[k_0].xyz * vec3<f32>(b_0[k_0]);
        k_0 = k_0 + i32(1);
        irr_0 = irr_1;
    }
    return max(irr_0, _S31);
}

struct TemporalBridgeRadianceMotion_0
{
     noisy_radiance_0 : vec4<f32>,
     motion_vectors_0 : vec2<f32>,
     linear_view_depth_0 : f32,
     specular_hit_distance_0 : f32,
};

struct TemporalBridgeSurfaceReactive_0
{
     world_normal_roughness_0 : vec4<f32>,
     reactive_mask_0 : f32,
     direct_sun_visibility_0 : f32,
     gi_reservoir_weight_0 : f32,
     pad_0 : f32,
};

struct TemporalReconstructionBridgePixel_0
{
     radiance_motion_0 : TemporalBridgeRadianceMotion_0,
     surface_reactive_0 : TemporalBridgeSurfaceReactive_0,
};

@compute
@workgroup_size(8, 8, 1)
fn cs_restir_gi(@builtin(global_invocation_id) dispatch_id_0 : vec3<u32>)
{
    var width_0 : u32 = u32(g_gi_frame_0.camera_pos_width_0.w);
    var height_0 : u32 = u32(g_gi_frame_0.sun_color_height_0.w);
    var _S32 : u32 = dispatch_id_0.x;
    var _S33 : bool;
    if((_S32 >= width_0))
    {
        _S33 = true;
    }
    else
    {
        _S33 = ((dispatch_id_0.y) >= height_0);
    }
    if(_S33)
    {
        return;
    }
    var pixel_idx_0 : u32 = dispatch_id_0.y * width_0 + _S32;
    var uv_0 : vec2<f32> = (vec2<f32>(dispatch_id_0.xy) + vec2<f32>(0.5f)) / vec2<f32>(f32(width_0), f32(height_0));
    var ndc_0 : vec2<f32> = vec2<f32>(uv_0.x * 2.0f - 1.0f, 1.0f - uv_0.y * 2.0f);
    var far_h_0 : vec4<f32> = (((vec4<f32>(ndc_0, 1.0f, 1.0f)) * (mat4x4<f32>(g_gi_frame_0.inv_view_proj_0.data_0[i32(0)][i32(0)], g_gi_frame_0.inv_view_proj_0.data_0[i32(1)][i32(0)], g_gi_frame_0.inv_view_proj_0.data_0[i32(2)][i32(0)], g_gi_frame_0.inv_view_proj_0.data_0[i32(3)][i32(0)], g_gi_frame_0.inv_view_proj_0.data_0[i32(0)][i32(1)], g_gi_frame_0.inv_view_proj_0.data_0[i32(1)][i32(1)], g_gi_frame_0.inv_view_proj_0.data_0[i32(2)][i32(1)], g_gi_frame_0.inv_view_proj_0.data_0[i32(3)][i32(1)], g_gi_frame_0.inv_view_proj_0.data_0[i32(0)][i32(2)], g_gi_frame_0.inv_view_proj_0.data_0[i32(1)][i32(2)], g_gi_frame_0.inv_view_proj_0.data_0[i32(2)][i32(2)], g_gi_frame_0.inv_view_proj_0.data_0[i32(3)][i32(2)], g_gi_frame_0.inv_view_proj_0.data_0[i32(0)][i32(3)], g_gi_frame_0.inv_view_proj_0.data_0[i32(1)][i32(3)], g_gi_frame_0.inv_view_proj_0.data_0[i32(2)][i32(3)], g_gi_frame_0.inv_view_proj_0.data_0[i32(3)][i32(3)]))));
    var ray_origin_1 : vec3<f32> = g_gi_frame_0.camera_pos_width_0.xyz;
    var ray_dir_0 : vec3<f32> = normalize(far_h_0.xyz / vec3<f32>(max(abs(far_h_0.w), 9.9999997473787516e-06f)) - ray_origin_1);
    var _S34 : f32 = max(g_gi_frame_0.sh_grid_params_0.w, 100.0f);
    var primary_0 : InlineRayHit_0 = trace_inline_rayquery_0(ray_origin_1, ray_dir_0, 0.0010000000474974513f, _S34, u32(1));
    var out_px_0 : TemporalReconstructionBridgePixel_0;
    if(!primary_0.hit_0)
    {
        var sky_0 : vec3<f32> = mix(vec3<f32>(0.059999998658895493f, 0.079999998211860657f, 0.11999999731779099f), vec3<f32>(0.23999999463558197f, 0.34000000357627869f, 0.51999998092651367f), vec3<f32>(clamp(0.5f * ray_dir_0.y + 0.5f, 0.0f, 1.0f)));
        out_px_0.radiance_motion_0.noisy_radiance_0 = vec4<f32>(sky_0, luma_rgb_0(sky_0));
        out_px_0.radiance_motion_0.motion_vectors_0 = vec2<f32>(0.0f, 0.0f);
        out_px_0.radiance_motion_0.linear_view_depth_0 = _S34;
        out_px_0.radiance_motion_0.specular_hit_distance_0 = _S34;
        out_px_0.surface_reactive_0.world_normal_roughness_0 = vec4<f32>(0.0f, 1.0f, 0.0f, 1.0f);
        out_px_0.surface_reactive_0.reactive_mask_0 = 0.0f;
        out_px_0.surface_reactive_0.direct_sun_visibility_0 = 1.0f;
        out_px_0.surface_reactive_0.gi_reservoir_weight_0 = 0.0f;
        out_px_0.surface_reactive_0.pad_0 = 0.0f;
        g_bridge_out_0[pixel_idx_0].radiance_motion_0.noisy_radiance_0 = out_px_0.radiance_motion_0.noisy_radiance_0;
        g_bridge_out_0[pixel_idx_0].radiance_motion_0.motion_vectors_0 = out_px_0.radiance_motion_0.motion_vectors_0;
        g_bridge_out_0[pixel_idx_0].radiance_motion_0.linear_view_depth_0 = out_px_0.radiance_motion_0.linear_view_depth_0;
        g_bridge_out_0[pixel_idx_0].radiance_motion_0.specular_hit_distance_0 = out_px_0.radiance_motion_0.specular_hit_distance_0;
        g_bridge_out_0[pixel_idx_0].surface_reactive_0.world_normal_roughness_0 = out_px_0.surface_reactive_0.world_normal_roughness_0;
        g_bridge_out_0[pixel_idx_0].surface_reactive_0.reactive_mask_0 = out_px_0.surface_reactive_0.reactive_mask_0;
        g_bridge_out_0[pixel_idx_0].surface_reactive_0.direct_sun_visibility_0 = out_px_0.surface_reactive_0.direct_sun_visibility_0;
        g_bridge_out_0[pixel_idx_0].surface_reactive_0.gi_reservoir_weight_0 = out_px_0.surface_reactive_0.gi_reservoir_weight_0;
        g_bridge_out_0[pixel_idx_0].surface_reactive_0.pad_0 = out_px_0.surface_reactive_0.pad_0;
        return;
    }
    var surf_0 : GiSceneBox_std430_0 = g_scene_boxes_0[primary_0.box_index_0];
    var hit_pos_0 : vec3<f32> = ray_origin_1 + ray_dir_0 * vec3<f32>(primary_0.t_0);
    var _S35 : vec3<f32> = vec3<f32>(0.0020000000949949026f);
    var bias_origin_0 : vec3<f32> = hit_pos_0 + primary_0.normal_0 * _S35;
    var albedo_0 : vec3<f32> = surf_0.albedo_spec_0.xyz;
    var roughness_0 : f32 = clamp(surf_0.bmin_roughness_0.w, 0.045000001788139343f, 1.0f);
    var seed_1 : u32 = pcg_hash_0((pixel_idx_0 ^ ((g_gi_frame_0.counts_tick_0.w * u32(1664525) + u32(1013904223)))));
    var di_res_0 : ReStirReservoir_0;
    const _S36 : vec3<f32> = vec3<f32>(0.0f, 0.0f, 0.0f);
    di_res_0.sample_radiance_0 = _S36;
    di_res_0.w_sum_0 = 0.0f;
    di_res_0.m_samples_0 = 0.0f;
    di_res_0.target_pdf_0 = 0.0f;
    di_res_0.weight_0 = 0.0f;
    var sun_dir_0 : vec3<f32> = normalize(g_gi_frame_0.sun_dir_intensity_0.xyz);
    var _S37 : f32 = max(dot(primary_0.normal_0, sun_dir_0), 0.0f);
    var direct_sun_vis_0 : f32;
    if((_S37 > 0.0f))
    {
        if(!trace_inline_rayquery_0(bias_origin_0, sun_dir_0, 0.0020000000949949026f, _S34, u32(2)).hit_0)
        {
            var contrib_0 : vec3<f32> = albedo_0 * vec3<f32>(0.31830987334251404f) * (g_gi_frame_0.sun_color_height_0.xyz * vec3<f32>(g_gi_frame_0.sun_dir_intensity_0.w)) * vec3<f32>(_S37);
            var _S38 : f32 = max(luma_rgb_0(contrib_0), 9.9999997473787516e-05f);
            var _S39 : f32 = rand01_0(&(seed_1));
            reservoir_update_0(&(di_res_0), contrib_0, _S38, _S38, _S39);
            direct_sun_vis_0 = 1.0f;
        }
        else
        {
            direct_sun_vis_0 = 0.0f;
        }
    }
    else
    {
        direct_sun_vis_0 = 0.0f;
    }
    var _S40 : u32 = min(g_gi_frame_0.counts_tick_0.y, u32(16));
    var li_0 : u32 = u32(0);
    loop
    {
        if((li_0 < _S40))
        {
        }
        else
        {
            break;
        }
        var pl_0 : GiPointLight_std430_0 = g_point_lights_0[li_0];
        var to_l_0 : vec3<f32> = pl_0.pos_radius_0.xyz - bias_origin_0;
        var _S41 : f32 = max(dot(to_l_0, to_l_0), 0.039999999105930328f);
        var dist_0 : f32 = sqrt(_S41);
        var l_dir_0 : vec3<f32> = to_l_0 / vec3<f32>(dist_0);
        var _S42 : f32 = max(dot(primary_0.normal_0, l_dir_0), 0.0f);
        if((_S42 > 0.0f))
        {
            if(!trace_inline_rayquery_0(bias_origin_0, l_dir_0, 0.0020000000949949026f, max(dist_0 - 0.019999999552965164f, 0.0030000000260770321f), u32(2)).hit_0)
            {
                var contrib_1 : vec3<f32> = albedo_0 * vec3<f32>(0.31830987334251404f) * pl_0.color_intensity_0.xyz * vec3<f32>((pl_0.color_intensity_0.w / (_S41 + 0.25f))) * vec3<f32>(_S42);
                var _S43 : f32 = max(luma_rgb_0(contrib_1), 9.9999997473787516e-05f);
                var _S44 : f32 = rand01_0(&(seed_1));
                reservoir_update_0(&(di_res_0), contrib_1, _S43, _S43, _S44);
            }
        }
        li_0 = li_0 + u32(1);
    }
    reservoir_finalize_0(&(di_res_0));
    var direct_radiance_0 : vec3<f32> = di_res_0.sample_radiance_0 * vec3<f32>(di_res_0.weight_0);
    var pt_res_0 : ReStirReservoir_0;
    pt_res_0.sample_radiance_0 = _S36;
    pt_res_0.w_sum_0 = 0.0f;
    pt_res_0.m_samples_0 = 0.0f;
    pt_res_0.target_pdf_0 = 0.0f;
    pt_res_0.weight_0 = 0.0f;
    var _S45 : f32 = rand01_0(&(seed_1));
    var _S46 : f32 = rand01_0(&(seed_1));
    var bounce_dir_0 : vec3<f32> = sample_cosine_hemisphere_0(primary_0.normal_0, _S45, _S46);
    var bounce_hit_0 : InlineRayHit_0 = trace_inline_rayquery_0(bias_origin_0, bounce_dir_0, 0.0020000000949949026f, _S34, u32(2));
    var spec_hit_dist_0 : f32;
    if(bounce_hit_0.hit_0)
    {
        var bsurf_0 : GiSceneBox_std430_0 = g_scene_boxes_0[bounce_hit_0.box_index_0];
        var bpos_0 : vec3<f32> = bias_origin_0 + bounce_dir_0 * vec3<f32>(bounce_hit_0.t_0);
        var bounce_emit_0 : vec3<f32> = bsurf_0.emissive_pad_0.xyz;
        var _S47 : f32 = max(dot(bounce_hit_0.normal_0, sun_dir_0), 0.0f);
        var b_direct_0 : vec3<f32>;
        if((_S47 > 0.0f))
        {
            if(!trace_inline_rayquery_0(bpos_0 + bounce_hit_0.normal_0 * _S35, sun_dir_0, 0.0020000000949949026f, _S34, u32(2)).hit_0)
            {
                b_direct_0 = bsurf_0.albedo_spec_0.xyz * vec3<f32>(0.31830987334251404f) * (g_gi_frame_0.sun_color_height_0.xyz * vec3<f32>(g_gi_frame_0.sun_dir_intensity_0.w)) * vec3<f32>(_S47);
            }
            else
            {
                b_direct_0 = _S36;
            }
        }
        else
        {
            b_direct_0 = _S36;
        }
        var sh_irr_0 : vec3<f32> = evaluate_spatial_hash_sh_l2_0(bpos_0, bounce_hit_0.normal_0);
        var bounce_rad_0 : vec3<f32> = albedo_0 * (bounce_emit_0 + b_direct_0 + bsurf_0.albedo_spec_0.xyz * sh_irr_0 * vec3<f32>(0.31830987334251404f));
        var _S48 : f32 = max(luma_rgb_0(bounce_rad_0), 9.9999997473787516e-05f);
        var _S49 : f32 = rand01_0(&(seed_1));
        reservoir_update_0(&(pt_res_0), bounce_rad_0, _S48, _S48, _S49);
        spec_hit_dist_0 = bounce_hit_0.t_0;
    }
    else
    {
        var sky_fill_0 : vec3<f32> = albedo_0 * vec3<f32>(g_gi_frame_0.sh_grid_params_0.y) * vec3<f32>(0.20000000298023224f, 0.2800000011920929f, 0.41999998688697815f);
        var _S50 : f32 = max(luma_rgb_0(sky_fill_0), 9.9999997473787516e-05f);
        var _S51 : f32 = rand01_0(&(seed_1));
        reservoir_update_0(&(pt_res_0), sky_fill_0, _S50, _S50, _S51);
        spec_hit_dist_0 = _S34;
    }
    reservoir_finalize_0(&(pt_res_0));
    var _S52 : vec3<f32> = evaluate_spatial_hash_sh_l2_0(hit_pos_0, primary_0.normal_0);
    var _S53 : vec3<f32> = surf_0.emissive_pad_0.xyz;
    var total_radiance_0 : vec3<f32> = _S53 + direct_radiance_0 + (pt_res_0.sample_radiance_0 * vec3<f32>(pt_res_0.weight_0) * vec3<f32>(g_gi_frame_0.sh_grid_params_0.z) + _S52 * albedo_0 * vec3<f32>(0.31830987334251404f) * vec3<f32>(0.25f));
    var prev_clip_0 : vec4<f32> = (((vec4<f32>(hit_pos_0, 1.0f)) * (mat4x4<f32>(g_gi_frame_0.prev_view_proj_0.data_0[i32(0)][i32(0)], g_gi_frame_0.prev_view_proj_0.data_0[i32(1)][i32(0)], g_gi_frame_0.prev_view_proj_0.data_0[i32(2)][i32(0)], g_gi_frame_0.prev_view_proj_0.data_0[i32(3)][i32(0)], g_gi_frame_0.prev_view_proj_0.data_0[i32(0)][i32(1)], g_gi_frame_0.prev_view_proj_0.data_0[i32(1)][i32(1)], g_gi_frame_0.prev_view_proj_0.data_0[i32(2)][i32(1)], g_gi_frame_0.prev_view_proj_0.data_0[i32(3)][i32(1)], g_gi_frame_0.prev_view_proj_0.data_0[i32(0)][i32(2)], g_gi_frame_0.prev_view_proj_0.data_0[i32(1)][i32(2)], g_gi_frame_0.prev_view_proj_0.data_0[i32(2)][i32(2)], g_gi_frame_0.prev_view_proj_0.data_0[i32(3)][i32(2)], g_gi_frame_0.prev_view_proj_0.data_0[i32(0)][i32(3)], g_gi_frame_0.prev_view_proj_0.data_0[i32(1)][i32(3)], g_gi_frame_0.prev_view_proj_0.data_0[i32(2)][i32(3)], g_gi_frame_0.prev_view_proj_0.data_0[i32(3)][i32(3)]))));
    var motion_0 : vec2<f32> = ndc_0 - prev_clip_0.xy / vec2<f32>(max(abs(prev_clip_0.w), 9.9999997473787516e-06f));
    var reactive_0 : f32 = clamp(luma_rgb_0(_S53) * 0.5f + (1.0f - roughness_0) * 0.25f, 0.0f, 1.0f);
    out_px_0.radiance_motion_0.noisy_radiance_0 = vec4<f32>(total_radiance_0, luma_rgb_0(total_radiance_0));
    out_px_0.radiance_motion_0.motion_vectors_0 = motion_0;
    out_px_0.radiance_motion_0.linear_view_depth_0 = primary_0.t_0;
    out_px_0.radiance_motion_0.specular_hit_distance_0 = spec_hit_dist_0;
    out_px_0.surface_reactive_0.world_normal_roughness_0 = vec4<f32>(primary_0.normal_0, roughness_0);
    out_px_0.surface_reactive_0.reactive_mask_0 = reactive_0;
    out_px_0.surface_reactive_0.direct_sun_visibility_0 = direct_sun_vis_0;
    out_px_0.surface_reactive_0.gi_reservoir_weight_0 = pt_res_0.weight_0;
    out_px_0.surface_reactive_0.pad_0 = 0.0f;
    g_bridge_out_0[pixel_idx_0].radiance_motion_0.noisy_radiance_0 = out_px_0.radiance_motion_0.noisy_radiance_0;
    g_bridge_out_0[pixel_idx_0].radiance_motion_0.motion_vectors_0 = out_px_0.radiance_motion_0.motion_vectors_0;
    g_bridge_out_0[pixel_idx_0].radiance_motion_0.linear_view_depth_0 = out_px_0.radiance_motion_0.linear_view_depth_0;
    g_bridge_out_0[pixel_idx_0].radiance_motion_0.specular_hit_distance_0 = out_px_0.radiance_motion_0.specular_hit_distance_0;
    g_bridge_out_0[pixel_idx_0].surface_reactive_0.world_normal_roughness_0 = out_px_0.surface_reactive_0.world_normal_roughness_0;
    g_bridge_out_0[pixel_idx_0].surface_reactive_0.reactive_mask_0 = out_px_0.surface_reactive_0.reactive_mask_0;
    g_bridge_out_0[pixel_idx_0].surface_reactive_0.direct_sun_visibility_0 = out_px_0.surface_reactive_0.direct_sun_visibility_0;
    g_bridge_out_0[pixel_idx_0].surface_reactive_0.gi_reservoir_weight_0 = out_px_0.surface_reactive_0.gi_reservoir_weight_0;
    g_bridge_out_0[pixel_idx_0].surface_reactive_0.pad_0 = out_px_0.surface_reactive_0.pad_0;
    return;
}

