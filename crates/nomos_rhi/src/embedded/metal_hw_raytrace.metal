#include <metal_stdlib>
#include <metal_math>
#include <metal_texture>
using namespace metal;

            raytracing::intersection_params _slang_ray_flags_to_intersection_params(uint flags){
                raytracing::intersection_params params;
                if (flags & 0x01) /* RAY_FLAG_FORCE_OPAQUE */
                    params.force_opacity(raytracing::forced_opacity::opaque);
                if (flags & 0x02) /* RAY_FLAG_FORCE_NON_OPAQUE */
                    params.force_opacity(raytracing::forced_opacity::non_opaque);
                if (flags & 0x10) /* RAY_FLAG_CULL_BACK_FACING_TRIANGLES */
                    params.set_triangle_cull_mode(raytracing::triangle_cull_mode::back);
                if (flags & 0x20) /* RAY_FLAG_CULL_FRONT_FACING_TRIANGLES */
                    params.set_triangle_cull_mode(raytracing::triangle_cull_mode::front);
                if (flags & 0x40) /* RAY_FLAG_CULL_OPAQUE */
                    params.set_opacity_cull_mode(raytracing::opacity_cull_mode::opaque);
                if (flags & 0x80) /* RAY_FLAG_CULL_NON_OPAQUE */
                    params.set_opacity_cull_mode(raytracing::opacity_cull_mode::non_opaque);
                if (flags & 0x100) /* RAY_FLAG_SKIP_TRIANGLES */
                    params.set_geometry_cull_mode(raytracing::geometry_cull_mode::triangle);
                if (flags & 0x200) /* RAY_FLAG_SKIP_PROCEDURAL_PRIMITIVES */
                    params.set_geometry_cull_mode(raytracing::geometry_cull_mode::bounding_box);
                return params;
            }
        

                uint _slang_committed_intersection_type_to_uint(raytracing::intersection_type type){
                    switch(type){
                        case raytracing::intersection_type::none:
                            return 0; /* COMMITTED_NOTHING */
                        case raytracing::intersection_type::triangle:
                            return 1; /* COMMITTED_TRIANGLE_HIT */
                        case raytracing::intersection_type::bounding_box:
                            return 2; /* COMMITTED_PROCEDURAL_PRIMITIVE_HIT */
                        default:
                            return 0xFFFFFFFF; // Invalid value to indicate error case, should never be returned by the API
                    }
                }
            

                uint _slang_candidate_intersection_type_to_uint(raytracing::intersection_type type){
                    switch(type){
                        case raytracing::intersection_type::triangle:
                            return 0; /* CANDIDATE_NON_OPAQUE_TRIANGLE */
                        case raytracing::intersection_type::bounding_box:
                            return 1; /* CANDIDATE_PROCEDURAL_PRIMITIVE */
                        default:
                            return 0xFFFFFFFF; // Invalid value to indicate error case, should never be returned by the API
                    }
                }
            

#line 146 "shaders/metal_hw_raytrace.slang"
float2 dir_to_equirect_0(float3 dir_0)
{

#line 147
    float3 d_0 = normalize(dir_0);


    return float2(fract(atan2(d_0.x, - d_0.z) / 6.2831854820251465f + 0.5f), acos(clamp(d_0.y, -1.0f, 1.0f)) / 3.1415927410125732f);
}


#line 138
float3 clamp_radiance_0(float3 c_0, float max_luma_0)
{

#line 139
    float luma_0 = dot(c_0, float3(0.2125999927520752f, 0.71520000696182251f, 0.072200000286102295f));

#line 139
    bool _S1;
    if(luma_0 > max_luma_0)
    {

#line 140
        _S1 = luma_0 > 9.9999997473787516e-06f;

#line 140
    }
    else
    {

#line 140
        _S1 = false;

#line 140
    }

#line 140
    if(_S1)
    {

#line 141
        return c_0 * float3((max_luma_0 / luma_0)) ;
    }
    return max(c_0, float3(0.0f, 0.0f, 0.0f));
}


#line 89
float3 transform_normal_cofactor_0(matrix<float,int(4),int(4)>  m_0, float3 n_0)
{

#line 90
    matrix<float,int(3),int(3)>  _S2 = matrix<float,int(3),int(3)> (m_0[int(0)].xyz, m_0[int(1)].xyz, m_0[int(2)].xyz);



    float3 c0_0 = cross(_S2[int(1)], _S2[int(2)]);
    float3 c1_0 = cross(_S2[int(2)], _S2[int(0)]);
    float3 c2_0 = cross(_S2[int(0)], _S2[int(1)]);
    float det_0 = dot(_S2[int(0)], c0_0);

#line 97
    float3 out_n_0;

    if((abs(det_0)) > 1.00000001335143196e-10f)
    {

#line 99
        float3 _S3 = float3(dot(c0_0, n_0), dot(c1_0, n_0), dot(c2_0, n_0));

#line 99
        float _S4;

#line 99
        if(det_0 >= 0.0f)
        {

#line 99
            _S4 = 1.0f;

#line 99
        }
        else
        {

#line 99
            _S4 = -1.0f;

#line 99
        }

#line 99
        out_n_0 = _S3 * float3(_S4) ;

#line 99
    }
    else
    {

#line 99
        out_n_0 = (((n_0) * (_S2)));

#line 99
    }

    float len_sq_0 = dot(out_n_0, out_n_0);
    if(len_sq_0 > 9.999999960041972e-13f)
    {

#line 102
        out_n_0 = out_n_0 * float3(rsqrt(len_sq_0)) ;

#line 102
    }
    else
    {

#line 102
        out_n_0 = float3(0.0f, 1.0f, 0.0f);

#line 102
    }

#line 102
    return out_n_0;
}


#line 189
float tile_meters_for_material_0(uint layer_0)
{

#line 190
    if(layer_0 == 0U)
    {

#line 190
        return 3.2000000476837158f;
    }

#line 191
    if(layer_0 == 1U)
    {

#line 191
        return 2.4000000953674316f;
    }

#line 192
    if(layer_0 == 2U)
    {

#line 192
        return 2.2000000476837158f;
    }

#line 193
    if(layer_0 == 3U)
    {

#line 193
        return 2.5999999046325684f;
    }

#line 194
    if(layer_0 == 6U)
    {

#line 194
        return 1.1000000238418579f;
    }

#line 195
    if(layer_0 == 8U)
    {

#line 195
        return 2.2000000476837158f;
    }

#line 196
    if(layer_0 == 9U)
    {

#line 196
        return 2.4000000953674316f;
    }

#line 197
    return 2.0f;
}

float2 compute_box_uv_scale_0(matrix<float,int(4),int(4)>  model_0, float3 local_n_0, float mr_z_0, float mat_id_0)
{

#line 201
    if(mr_z_0 >= 0.0f)
    {

#line 202
        return float2(1.0f, 1.0f);
    }
    matrix<float,int(3),int(3)>  _S5 = matrix<float,int(3),int(3)> (model_0[int(0)].xyz, model_0[int(1)].xyz, model_0[int(2)].xyz);
    float sx_0 = length((((float3(1.0f, 0.0f, 0.0f)) * (_S5))));
    float sy_0 = length((((float3(0.0f, 1.0f, 0.0f)) * (_S5))));
    float sz_0 = length((((float3(0.0f, 0.0f, 1.0f)) * (_S5))));
    float3 an_0 = abs(local_n_0);
    float _S6 = an_0.y;

#line 209
    float _S7 = an_0.x;

#line 209
    bool _S8;

#line 209
    if(_S6 > _S7)
    {

#line 209
        _S8 = _S6 > (an_0.z);

#line 209
    }
    else
    {

#line 209
        _S8 = false;

#line 209
    }

#line 209
    float2 dims_0;

#line 209
    if(_S8)
    {

#line 209
        dims_0 = float2(sx_0, sz_0);

#line 209
    }
    else
    {

#line 210
        if((an_0.z) > _S7)
        {

#line 210
            dims_0 = float2(sx_0, sy_0);

#line 210
        }
        else
        {

#line 210
            dims_0 = float2(sz_0, sy_0);

#line 210
        }

#line 209
    }



    return max(dims_0 / float2(tile_meters_for_material_0(uint(max(mat_id_0, 0.0f) + 0.5f))) , float2(0.25f, 0.25f));
}


#line 105
float3 perturb_normal_from_map_0(float3 base_n_0, float3 wp0_0, float3 wp1_0, float3 wp2_0, float2 uv0_0, float2 uv1_0, float2 uv2_0, float3 tn_0)
{

#line 115
    float2 _S9 = tn_0.xy;

#line 115
    if((dot(_S9, _S9)) < 9.9999997473787516e-06f)
    {

#line 116
        return base_n_0;
    }
    float3 e1_0 = wp1_0 - wp0_0;
    float3 e2_0 = wp2_0 - wp0_0;
    float2 d1_0 = uv1_0 - uv0_0;
    float2 d2_0 = uv2_0 - uv0_0;
    float _S10 = d2_0.y;

#line 122
    float _S11 = d1_0.y;

#line 122
    float det_1 = d1_0.x * _S10 - _S11 * d2_0.x;
    if((abs(det_1)) < 9.99999993922529029e-09f)
    {

#line 124
        return base_n_0;
    }

    float3 t_0 = (e1_0 * float3(_S10)  - e2_0 * float3(_S11) ) * float3((1.0f / det_1)) ;
    float3 t_1 = t_0 - base_n_0 * float3(dot(base_n_0, t_0)) ;
    float t_len_0 = length(t_1);
    if(t_len_0 < 9.99999997475242708e-07f)
    {

#line 131
        return base_n_0;
    }
    float3 t_2 = t_1 / float3(t_len_0) ;
    float3 _S12 = cross(base_n_0, t_2);

#line 134
    float _S13;

#line 134
    if(det_1 >= 0.0f)
    {

#line 134
        _S13 = 1.0f;

#line 134
    }
    else
    {

#line 134
        _S13 = -1.0f;

#line 134
    }
    return normalize(t_2 * float3(tn_0.x)  + _S12 * float3(_S13)  * float3(tn_0.y)  + base_n_0 * float3(max(tn_0.z, 0.10000000149011612f)) );
}


#line 48
uint pcg_hash_0(uint v_0)
{

#line 49
    uint state_0 = v_0 * 747796405U + 2891336453U;
    uint word_0 = ((state_0 >> ((state_0 >> 28U) + 4U)) ^ state_0) * 277803737U;
    return (word_0 >> 22U) ^ word_0;
}

float2 spatio_temporal_rand2_0(uint2 px_0, uint frame_idx_0, uint salt_0)
{

#line 55
    uint h_0 = pcg_hash_0(((px_0.x * 1973U) ^ (px_0.y * 9277U)) ^ (salt_0 * 26699U + 1013904223U));

    float f_0 = float(frame_idx_0);
    return fract(float2(float(h_0 & 65535U), float((h_0 >> 16U) & 65535U)) / float2(6.5536e+04f)  + float2(f_0 * 0.75487768650054932f, f_0 * 0.56984031200408936f));
}

void build_onb_0(float3 n_1, float3 thread* t_3, float3 thread* b_0)
{

#line 61
    float3 up_0;
    if((abs(n_1.y)) < 0.99900001287460327f)
    {

#line 62
        up_0 = float3(0.0f, 1.0f, 0.0f);

#line 62
    }
    else
    {

#line 62
        up_0 = float3(1.0f, 0.0f, 0.0f);

#line 62
    }
    float3 _S14 = normalize(cross(up_0, n_1));

#line 63
    *t_3 = _S14;
    *b_0 = cross(n_1, _S14);
    return;
}


#line 78
float3 sample_cone_direction_0(float3 axis_0, float half_angle_rad_0, float2 u_0)
{

#line 79
    if(half_angle_rad_0 <= 9.9999997473787516e-06f)
    {

#line 80
        return axis_0;
    }
    float r_0 = sqrt(clamp(u_0.x, 0.0f, 1.0f)) * half_angle_rad_0;
    float phi_0 = 6.2831854820251465f * u_0.y;
    thread float3 t_4;

#line 84
    thread float3 b_1;
    build_onb_0(axis_0, &t_4, &b_1);
    return normalize(axis_0 + (t_4 * float3(cos(phi_0))  + b_1 * float3(sin(phi_0)) ) * float3(r_0) );
}


#line 21251 "hlsl.meta.slang"
struct RayDesc_0
{
    float3 Origin_0;
    float TMin_0;
    float3 Direction_0;
    float TMax_0;
};


#line 436 "shaders/metal_hw_raytrace.slang"
bool trace_shadow_occluded_0(metal::raytracing::acceleration_structure<metal::raytracing::instancing> tlas_0, float3 origin_0, float3 dir_1, float max_dist_0, uint mask_0)
{

#line 443
    thread RayDesc_0 ray_0;
    (&ray_0)->Origin_0 = origin_0;
    (&ray_0)->Direction_0 = dir_1;
    (&ray_0)->TMin_0 = 0.0040000001899898052f;
    (&ray_0)->TMax_0 = max_dist_0;

    thread raytracing::intersection_query<raytracing::triangle_data, raytracing::instancing> q_0;
    (&q_0)->reset({ (ray_0.Origin_0), (ray_0.Direction_0), (ray_0.TMin_0), (ray_0.TMax_0) }, (tlas_0), (mask_0), _slang_ray_flags_to_intersection_params((5U)));
    for(;;)
    {

#line 451
        bool _S15 = ((&q_0)->next());

#line 451
        if(_S15)
        {
        }
        else
        {

#line 451
            break;
        }

#line 451
    }
    uint _S16 = (_slang_committed_intersection_type_to_uint((&q_0)->get_committed_intersection_type()));

#line 452
    return _S16 == 1U;
}


#line 172
float distribution_ggx_0(float n_dot_h_0, float roughness_0)
{

#line 173
    float a_0 = roughness_0 * roughness_0;
    float a2_0 = a_0 * a_0;
    float denom_0 = n_dot_h_0 * n_dot_h_0 * (a2_0 - 1.0f) + 1.0f;
    return a2_0 / max(3.1415927410125732f * denom_0 * denom_0, 9.9999997473787516e-06f);
}

float geometry_schlick_ggx_0(float n_dot_v_0, float roughness_1)
{

#line 180
    float r_1 = roughness_1 + 1.0f;
    float k_0 = r_1 * r_1 / 8.0f;
    return n_dot_v_0 / max(n_dot_v_0 * (1.0f - k_0) + k_0, 9.9999997473787516e-06f);
}

float3 fresnel_schlick_0(float cos_theta_0, float3 f0_0)
{

#line 186
    return f0_0 + (float3(1.0f)  - f0_0) * float3(pow(clamp(1.0f - cos_theta_0, 0.0f, 1.0f), 5.0f)) ;
}


#line 216
struct HitSurface_0
{
    float3 world_pos_0;
    float3 normal_0;
    float3 geo_normal_0;
    float3 albedo_0;
    float3 emissive_0;
    float ao_0;
    float metallic_0;
    float roughness_2;
    float mat_id_1;
};


#line 455
float3 eval_ggx_light_0(const HitSurface_0 thread* surf_0, float3 view_dir_0, float3 light_dir_0, float3 radiance_0)
{

#line 455
    float3 _S17 = surf_0->normal_0;
    float _S18 = max(dot(surf_0->normal_0, light_dir_0), 0.0f);
    if(_S18 <= 0.0f)
    {

#line 458
        return float3(0.0f, 0.0f, 0.0f);
    }
    float3 h_1 = normalize(view_dir_0 + light_dir_0);
    float _S19 = max(dot(_S17, view_dir_0), 9.9999997473787516e-05f);

#line 469
    float3 f_1 = fresnel_schlick_0(max(dot(h_1, view_dir_0), 0.0f), mix(float3(0.039999999105930328f, 0.039999999105930328f, 0.039999999105930328f), surf_0->albedo_0, float3(surf_0->metallic_0) ));

#line 474
    return ((float3(1.0f)  - f_1) * float3((1.0f - surf_0->metallic_0))  * surf_0->albedo_0 * float3(0.31830987334251404f)  + clamp_radiance_0(float3((distribution_ggx_0(max(dot(_S17, h_1), 0.0f), surf_0->roughness_2) * (geometry_schlick_ggx_0(_S19, surf_0->roughness_2) * geometry_schlick_ggx_0(_S18, surf_0->roughness_2))))  * f_1 / float3(max(4.0f * _S19 * _S18, 9.9999997473787516e-05f)) , 2.2000000476837158f)) * radiance_0 * float3(_S18) ;
}


#line 67
float3 sample_cosine_hemisphere_0(float3 n_2, float2 u_1)
{

#line 68
    float _S20 = u_1.x;

#line 68
    float r_2 = sqrt(clamp(_S20, 0.0f, 1.0f));
    float phi_1 = 6.2831854820251465f * u_1.y;
    float x_0 = r_2 * cos(phi_1);
    float y_0 = r_2 * sin(phi_1);
    float z_0 = sqrt(max(0.0f, 1.0f - _S20));
    thread float3 t_5;

#line 73
    thread float3 b_2;
    build_onb_0(n_2, &t_5, &b_2);
    return normalize(t_5 * float3(x_0)  + b_2 * float3(y_0)  + n_2 * float3(z_0) );
}


#line 3023 "core.meta.slang"
struct _MatrixStorage_float4x4_ColMajornatural_0
{
    array<float4, int(4)> data_0;
};


#line 20 "shaders/metal_hw_raytrace.slang"
struct PointLightGpu_0
{
    float4 pos_radius_0;
    float4 color_intensity_0;
};


#line 25
struct RtFrameUniforms_natural_0
{
    _MatrixStorage_float4x4_ColMajornatural_0 view_proj_0;
    _MatrixStorage_float4x4_ColMajornatural_0 inv_view_proj_0;
    _MatrixStorage_float4x4_ColMajornatural_0 prev_view_proj_0;
    float4 camera_pos_rel_0;
    float4 sun_dir_intensity_0;
    float4 sun_color_ambient_0;
    float4 rt_params_0;
    uint4 frame_dims_masks_0;
    float4 fog_color_density_0;
    float4 sky_zenith_exposure_0;
    float4 sky_horizon_wetness_0;
    uint4 light_counts_flags_0;
    array<PointLightGpu_0, int(16)> point_lights_0;
};


#line 25
struct VertexData_natural_0
{
    packed_float4 pos_u_0;
    packed_float4 norm_v_0;
    packed_float4 color_ao_0;
};


#line 25
struct _MatrixStorage_float4x4_ColMajornatural_1
{
    array<packed_float4, int(4)> data_1;
};


#line 25
struct RtInstanceData_natural_0
{
    _MatrixStorage_float4x4_ColMajornatural_1 model_1;
    packed_float4 base_color_0;
    packed_float4 metallic_roughness_mat_id_0;
    packed_uint4 mesh_meta_0;
};


#line 842
struct KernelContext_0
{
    RtFrameUniforms_natural_0 constant* entryPointParams_g_frame_0;
    metal::raytracing::acceleration_structure<metal::raytracing::instancing> entryPointParams_g_tlas_0;
    const VertexData_natural_0 device* entryPointParams_g_vertices_0;
    const RtInstanceData_natural_0 device* entryPointParams_g_instances_0;
    texture2d_array<float, access::sample> entryPointParams_g_albedo_array_0;
    sampler entryPointParams_g_linear_sampler_0;
    texture2d<float, access::write> entryPointParams_g_out_noisy_radiance_0;
    texture2d<float, access::write> entryPointParams_g_out_depth_0;
    texture2d<float, access::write> entryPointParams_g_out_motion_0;
    texture2d<float, access::write> entryPointParams_g_out_diffuse_albedo_0;
    texture2d<float, access::write> entryPointParams_g_out_specular_albedo_0;
    texture2d<float, access::write> entryPointParams_g_out_normal_0;
    texture2d<float, access::write> entryPointParams_g_out_roughness_0;
    texture2d<float, access::write> entryPointParams_g_out_spec_hit_dist_0;
    texture2d<float, access::write> entryPointParams_g_out_reactive_0;
    texture2d_array<float, access::sample> entryPointParams_g_normal_array_0;
    texture2d_array<float, access::sample> entryPointParams_g_orm_array_0;
    texture2d_array<float, access::sample> entryPointParams_g_asset_albedo_array_0;
    texture2d_array<float, access::sample> entryPointParams_g_asset_normal_array_0;
    texture2d_array<float, access::sample> entryPointParams_g_asset_orm_array_0;
    texture2d<float, access::sample> entryPointParams_g_env_hdri_0;
    texture2d<float, access::sample> entryPointParams_g_hdr_in_0;
    texture2d<float, access::write> entryPointParams_g_ldr_out_0;
};


#line 842
float3 eval_sky_radiance_0(float3 _S21, texture2d<float, access::sample> _S22, sampler _S23, bool _S24, KernelContext_0 thread* kernelContext_0)
{

#line 154
    float t_6 = clamp(_S21.y, 0.0f, 1.0f);
    float2 euv_0 = dir_to_equirect_0(_S21);

#line 155
    float _S25;
    if(_S24)
    {

#line 156
        _S25 = 3.0f;

#line 156
    }
    else
    {

#line 156
        _S25 = 0.0f;

#line 156
    }

#line 156
    float3 hdri_0 = ((_S22).sample((_S23), (euv_0), level((_S25)))).xyz;

#line 156
    float3 hdri_1;
    if(_S24)
    {

#line 157
        hdri_1 = clamp_radiance_0(hdri_0, 0.44999998807907104f);

#line 157
    }
    else
    {

#line 157
        hdri_1 = clamp_radiance_0(hdri_0, 2.2000000476837158f);

#line 157
    }

#line 162
    bool _S26 = (kernelContext_0->entryPointParams_g_frame_0->fog_color_density_0.w) > 0.0f;

#line 162
    float3 horizon_0;

#line 162
    if(_S26)
    {

#line 162
        horizon_0 = kernelContext_0->entryPointParams_g_frame_0->sky_horizon_wetness_0.xyz;

#line 162
    }
    else
    {

#line 162
        horizon_0 = float3(0.064999997615814209f, 0.085000000894069672f, 0.13500000536441803f);

#line 162
    }

#line 162
    float3 zenith_0;
    if(_S26)
    {

#line 163
        zenith_0 = kernelContext_0->entryPointParams_g_frame_0->sky_zenith_exposure_0.xyz;

#line 163
    }
    else
    {

#line 163
        zenith_0 = float3(0.23999999463558197f, 0.34000000357627869f, 0.54000002145767212f);

#line 163
    }


    float _S27 = max(dot(_S21, normalize(kernelContext_0->entryPointParams_g_frame_0->sun_dir_intensity_0.xyz)), 0.0f);

#line 166
    float3 _S28 = float3(0.36000001430511475f) ;


    return hdri_1 * _S28 + mix(horizon_0, zenith_0, float3(pow(t_6, 0.64999997615814209f)) ) * float3((0.41999998688697815f + 0.41999998688697815f * max(kernelContext_0->entryPointParams_g_frame_0->sun_color_ambient_0.w, 0.0f)))  + kernelContext_0->entryPointParams_g_frame_0->sun_color_ambient_0.xyz * float3((pow(_S27, 42.0f) * 0.47999998927116394f + smoothstep(0.99650001525878906f, 0.99849998950958252f, _S27) * 1.5f))  * _S28;
}


#line 169
HitSurface_0 unpack_triangle_hit_0(const VertexData_natural_0 device* _S29, const RtInstanceData_natural_0 device* _S30, texture2d_array<float, access::sample> _S31, texture2d_array<float, access::sample> _S32, texture2d_array<float, access::sample> _S33, texture2d_array<float, access::sample> _S34, texture2d_array<float, access::sample> _S35, texture2d_array<float, access::sample> _S36, sampler _S37, uint _S38, uint _S39, float2 _S40, float3 _S41, float3 _S42, float _S43, KernelContext_0 thread* kernelContext_1)
{

#line 246
    RtInstanceData_natural_0 inst_0 = _S30[_S38];

#line 246
    uint4 _S44 = uint4(inst_0.mesh_meta_0) ;
    uint vbase_0 = _S44.x + _S39 * 3U;
    VertexData_natural_0 v0_0 = _S29[vbase_0];
    VertexData_natural_0 v1_0 = _S29[vbase_0 + 1U];
    VertexData_natural_0 v2_0 = _S29[vbase_0 + 2U];

    float _S45 = _S40.x;

#line 252
    float _S46 = _S40.y;

#line 252
    float w0_0 = 1.0f - _S45 - _S46;

#line 252
    matrix<float,int(4),int(4)>  _S47 = matrix<float,int(4),int(4)> (inst_0.model_1.data_1[int(0)][int(0)], inst_0.model_1.data_1[int(1)][int(0)], inst_0.model_1.data_1[int(2)][int(0)], inst_0.model_1.data_1[int(3)][int(0)], inst_0.model_1.data_1[int(0)][int(1)], inst_0.model_1.data_1[int(1)][int(1)], inst_0.model_1.data_1[int(2)][int(1)], inst_0.model_1.data_1[int(3)][int(1)], inst_0.model_1.data_1[int(0)][int(2)], inst_0.model_1.data_1[int(1)][int(2)], inst_0.model_1.data_1[int(2)][int(2)], inst_0.model_1.data_1[int(3)][int(2)], inst_0.model_1.data_1[int(0)][int(3)], inst_0.model_1.data_1[int(1)][int(3)], inst_0.model_1.data_1[int(2)][int(3)], inst_0.model_1.data_1[int(3)][int(3)]);

#line 252
    float4 _S48 = float4(v0_0.pos_u_0) ;



    float3 wp0_1 = (((float4(_S48.xyz, 1.0f)) * (_S47))).xyz;

#line 256
    float4 _S49 = float4(v1_0.pos_u_0) ;
    float3 wp1_1 = (((float4(_S49.xyz, 1.0f)) * (_S47))).xyz;

#line 257
    float4 _S50 = float4(v2_0.pos_u_0) ;
    float3 wp2_1 = (((float4(_S50.xyz, 1.0f)) * (_S47))).xyz;

    float3 raw_geo_0 = cross(wp1_1 - wp0_1, wp2_1 - wp0_1);
    float n_len_0 = length(raw_geo_0);

#line 261
    float3 geo_n_0;
    if(n_len_0 > 1.00000001168609742e-07f)
    {

#line 262
        geo_n_0 = raw_geo_0 / float3(n_len_0) ;

#line 262
    }
    else
    {

#line 262
        geo_n_0 = float3(0.0f, 1.0f, 0.0f);

#line 262
    }
    float3 _S51 = - _S42;

#line 263
    if((dot(geo_n_0, _S51)) < 0.0f)
    {

#line 263
        geo_n_0 = - geo_n_0;

#line 263
    }

#line 263
    float4 _S52 = float4(v0_0.norm_v_0) ;



    float3 _S53 = _S52.xyz;

#line 267
    float4 _S54 = float4(v1_0.norm_v_0) ;

#line 267
    float4 _S55 = float4(v2_0.norm_v_0) ;

#line 267
    float3 interp_n_0 = _S53 * float3(w0_0)  + _S54.xyz * float3(_S45)  + _S55.xyz * float3(_S46) ;

#line 267
    float3 smooth_n_0;
    if((dot(interp_n_0, interp_n_0)) > 9.99999997475242708e-07f)
    {

#line 268
        smooth_n_0 = transform_normal_cofactor_0(_S47, interp_n_0);

#line 268
    }
    else
    {

#line 268
        smooth_n_0 = geo_n_0;

#line 268
    }
    if((dot(smooth_n_0, _S51)) < 0.0f)
    {

#line 269
        smooth_n_0 = - smooth_n_0;

#line 269
    }



    uint flags_0 = (_S44.w) & 65535U;
    bool use_asset_tex_0 = flags_0 >= 100U;

#line 274
    uint4 _S56 = kernelContext_1->entryPointParams_g_frame_0->light_counts_flags_0;

#line 274
    float4 _S57 = float4(inst_0.metallic_roughness_mat_id_0) ;

#line 280
    float _S58 = _S57.w;

#line 280
    uint _S59 = min(uint(max(_S58, 0.0f) + 0.5f), max(kernelContext_1->entryPointParams_g_frame_0->light_counts_flags_0.y, 1U) - 1U);

#line 280
    float3 tex_rgb_0;

#line 280
    float3 nrm_rgb_0;

#line 280
    float2 uv0_1;

#line 280
    float2 uv1_1;

#line 280
    float2 uv2_1;

#line 280
    float2 uv_0;

#line 280
    float tex_weight_0;

#line 280
    float4 orm_0;

#line 285
    if(use_asset_tex_0)
    {
        float2 uv0_2 = float2(_S48.w, _S52.w);
        float2 uv1_2 = float2(_S49.w, _S54.w);
        float2 uv2_2 = float2(_S50.w, _S55.w);
        float2 uv_1 = uv0_2 * float2(w0_0)  + uv1_2 * float2(_S45)  + uv2_2 * float2(_S46) ;
        float3 auvw_0 = float3(uv_1, float(flags_0 - 100U));

        float3 _S60 = ((_S35).sample((_S37), ((auvw_0)).xy, uint(((auvw_0)).z), level((0.0f)))).xyz;
        float4 _S61 = ((_S36).sample((_S37), ((auvw_0)).xy, uint(((auvw_0)).z), level((0.0f))));

#line 294
        tex_rgb_0 = ((_S34).sample((_S37), ((auvw_0)).xy, uint(((auvw_0)).z), level((0.0f)))).xyz;

#line 294
        tex_weight_0 = 1.0f;

#line 294
        nrm_rgb_0 = _S60;

#line 294
        uv0_1 = uv0_2;

#line 294
        uv1_1 = uv1_2;

#line 294
        uv2_1 = uv2_2;

#line 294
        orm_0 = _S61;

#line 294
        uv_0 = uv_1;

#line 285
    }
    else
    {

#line 300
        float _S62 = _S57.z;

#line 297
        float2 uv_scale_0 = compute_box_uv_scale_0(_S47, _S53, _S62, _S58);

#line 303
        if(_S62 >= 0.0f)
        {

#line 304
            if(_S59 == 8U)
            {

#line 304
                uv0_1 = uv_scale_0 * float2(0.36000001430511475f) ;

#line 304
            }
            else
            {

#line 305
                if(_S59 == 6U)
                {

#line 305
                    uv0_1 = uv_scale_0 * float2(0.5f) ;

#line 305
                }
                else
                {

#line 305
                    uv0_1 = uv_scale_0;

#line 305
                }

#line 304
            }

#line 303
        }
        else
        {

#line 303
            uv0_1 = uv_scale_0;

#line 303
        }



        float2 uv0_3 = float2(_S48.w, _S52.w) * uv0_1;
        float2 uv1_3 = float2(_S49.w, _S54.w) * uv0_1;
        float2 uv2_3 = float2(_S50.w, _S55.w) * uv0_1;
        float2 uv_2 = uv0_3 * float2(w0_0)  + uv1_3 * float2(_S45)  + uv2_3 * float2(_S46) ;
        float3 uvw_0 = float3(uv_2, float(_S59));
        float _S63 = saturate(abs(_S62));

        float3 _S64 = ((_S32).sample((_S37), ((uvw_0)).xy, uint(((uvw_0)).z), level((0.0f)))).xyz;
        float4 _S65 = ((_S33).sample((_S37), ((uvw_0)).xy, uint(((uvw_0)).z), level((0.0f))));

#line 315
        tex_rgb_0 = ((_S31).sample((_S37), ((uvw_0)).xy, uint(((uvw_0)).z), level((0.0f)))).xyz;

#line 315
        tex_weight_0 = _S63;

#line 315
        nrm_rgb_0 = _S64;

#line 315
        uv0_1 = uv0_3;

#line 315
        uv1_1 = uv1_3;

#line 315
        uv2_1 = uv2_3;

#line 315
        orm_0 = _S65;

#line 315
        uv_0 = uv_2;

#line 285
    }

#line 318
    float3 raw_color_0 = (float4(inst_0.base_color_0) ).xyz;
    float3 _S66 = float3(1.0f, 1.0f, 1.0f);

#line 319
    float3 _S67 = float3(tex_weight_0) ;

#line 319
    float3 base_albedo_0 = min(raw_color_0, _S66) * mix(_S66, tex_rgb_0, _S67);
    float3 emissive_1 = max(raw_color_0 - _S66, float3(0.0f, 0.0f, 0.0f)) * float3(2.5f) ;
    thread float3 tn_1 = mix(float3(0.0f, 0.0f, 1.0f), nrm_rgb_0 * float3(2.0f)  - float3(1.0f) , _S67);
    bool _S68 = !use_asset_tex_0;

#line 322
    if(_S68)
    {

#line 323
        if(_S59 == 8U)
        {

#line 324
            tn_1.x = tn_1.x * 1.4500000476837158f;
            tn_1.y = tn_1.y * 1.4500000476837158f;

#line 323
        }
        else
        {
            if(_S59 == 6U)
            {

#line 327
                tn_1.x = tn_1.x * 0.25999999046325684f;
                tn_1.y = tn_1.y * 0.25999999046325684f;

#line 326
            }
            else
            {
                if(_S59 == 12U)
                {

#line 330
                    tn_1.x = tn_1.x * 0.34999999403953552f;
                    tn_1.y = tn_1.y * 0.34999999403953552f;

#line 329
                }
                else
                {
                    if(_S59 == 0U)
                    {

#line 333
                        tn_1.x = tn_1.x * 0.69999998807907104f;
                        tn_1.y = tn_1.y * 0.69999998807907104f;

#line 332
                    }

#line 329
                }

#line 326
            }

#line 323
        }

#line 322
    }

#line 337
    float3 n_3 = perturb_normal_from_map_0(smooth_n_0, wp0_1, wp1_1, wp2_1, uv0_1, uv1_1, uv2_1, tn_1);

    float4 vcolor_0 = float4(v0_0.color_ao_0)  * float4(w0_0)  + float4(v1_0.color_ao_0)  * float4(_S45)  + float4(v2_0.color_ao_0)  * float4(_S46) ;

#line 339
    float roughness_3;
    if(use_asset_tex_0)
    {

#line 340
        roughness_3 = 0.20000000298023224f;

#line 340
    }
    else
    {

#line 340
        roughness_3 = 0.31999999284744263f;

#line 340
    }
    float edge_wear_0 = saturate(vcolor_0.y);
    float moisture_0 = saturate(vcolor_0.z);
    float wetness_0 = saturate(kernelContext_1->entryPointParams_g_frame_0->sky_horizon_wetness_0.w);

    float ao_1 = mix(1.0f, orm_0.x, tex_weight_0) * saturate(mix(roughness_3, 1.0f, vcolor_0.x));

    if(use_asset_tex_0)
    {

#line 347
        roughness_3 = clamp(_S57.y * orm_0.y, 0.059999998658895493f, 1.0f);

#line 347
    }
    else
    {

#line 347
        roughness_3 = clamp(mix(_S57.y, orm_0.y, tex_weight_0 * 0.72000002861022949f), 0.045000001788139343f, 1.0f);

#line 347
    }

#line 347
    float metallic_1;


    if(use_asset_tex_0)
    {

#line 350
        metallic_1 = saturate(_S57.x * orm_0.z);

#line 350
    }
    else
    {

#line 350
        metallic_1 = saturate(mix(_S57.x, orm_0.z, tex_weight_0 * 0.55000001192092896f));

#line 350
    }

#line 350
    float3 n_4;

#line 350
    float3 base_albedo_1;

#line 350
    bool _S69;

    if(use_asset_tex_0)
    {

#line 353
        if(roughness_3 >= 0.72000002861022949f)
        {

#line 353
            _S69 = metallic_1 < 0.079999998211860657f;

#line 353
        }
        else
        {

#line 353
            _S69 = false;

#line 353
        }

#line 353
        if(_S69)
        {

#line 353
            _S69 = _S43 < 8.5f;

#line 353
        }
        else
        {

#line 353
            _S69 = false;

#line 353
        }

#line 353
        if(_S69)
        {

#line 354
            float fade_0 = 1.0f - smoothstep(2.0f, 8.5f, _S43);

            float3 q_1 = (_S41 + _S42 * float3(_S43) ) * float3(48.0f) ;
            float _S70 = q_1.y;

#line 357
            float _S71 = q_1.z;
            float _S72 = q_1.x;
            float3 mn_0 = normalize(float3(sin(_S70 * 1.7000000476837158f + cos(_S71 * 2.2999999523162842f)) * cos(_S71 * 1.8999999761581421f - sin(_S70 * 1.2999999523162842f)) * 0.085000000894069672f * fade_0, cos(_S72 * 2.0999999046325684f - sin(_S71 * 1.5f)) * sin(_S71 * 1.7000000476837158f + cos(_S72 * 1.1000000238418579f)) * 0.085000000894069672f * fade_0, 1.0f));

#line 359
            n_4 = normalize(n_3 + float3(mn_0.x, 0.0f, mn_0.y) * float3(0.2800000011920929f) );

#line 353
        }
        else
        {

#line 353
            n_4 = n_3;

#line 353
        }

#line 362
        if(edge_wear_0 > 0.0099999997764825821f)
        {

#line 363
            float3 base_albedo_2 = base_albedo_0 * float3((1.0f + edge_wear_0 * 0.23999999463558197f)) ;

#line 363
            roughness_3 = clamp(roughness_3 + edge_wear_0 * 0.059999998658895493f, 0.059999998658895493f, 0.98000001907348633f);

#line 363
            base_albedo_1 = base_albedo_2;

#line 362
        }
        else
        {

#line 362
            base_albedo_1 = base_albedo_0;

#line 362
        }



        if(moisture_0 > 0.0099999997764825821f)
        {

#line 366
            base_albedo_1 = mix(base_albedo_1, base_albedo_1 * float3(0.54000002145767212f, 0.62000000476837158f, 0.5f), float3((moisture_0 * (0.2800000011920929f + 0.34000000357627869f * wetness_0))) );

#line 366
        }


        if(wetness_0 > 0.10000000149011612f)
        {

#line 370
            float up_wet_0 = smoothstep(0.25f, 0.89999997615814209f, n_4.y) * wetness_0 * 0.41999998688697815f;
            float3 base_albedo_3 = base_albedo_1 * float3(mix(1.0f, 0.6600000262260437f, up_wet_0)) ;
            float is_porous_0 = smoothstep(0.57999998331069946f, 0.80000001192092896f, roughness_3);

#line 372
            roughness_3 = mix(roughness_3, max(mix(0.23999999463558197f, 0.68000000715255737f, is_porous_0), roughness_3 * mix(0.68000000715255737f, 0.86000001430511475f, is_porous_0)), up_wet_0);

#line 372
            base_albedo_1 = base_albedo_3;

#line 369
        }

#line 352
    }
    else
    {

#line 377
        if(_S59 != 11U)
        {

#line 378
            if(edge_wear_0 > 0.0099999997764825821f)
            {

#line 379
                float3 base_albedo_4 = base_albedo_0 * float3((1.0f + edge_wear_0 * 0.15999999642372131f)) ;

#line 379
                roughness_3 = max(0.11999999731779099f, roughness_3 - edge_wear_0 * 0.14000000059604645f);

#line 379
                n_4 = base_albedo_4;

#line 378
            }
            else
            {

#line 378
                n_4 = base_albedo_0;

#line 378
            }



            if(wetness_0 > 0.05000000074505806f)
            {

#line 382
                _S69 = moisture_0 > 0.0099999997764825821f;

#line 382
            }
            else
            {

#line 382
                _S69 = false;

#line 382
            }

#line 382
            if(_S69)
            {

#line 383
                float _S73 = moisture_0 * wetness_0;

#line 383
                float3 _S74 = mix(n_4, n_4 * float3(0.46000000834465027f, 0.54000002145767212f, 0.43999999761581421f), float3((_S73 * 0.64999997615814209f)) );

#line 383
                roughness_3 = mix(roughness_3, 0.34000000357627869f, _S73 * 0.44999998807907104f);

#line 383
                n_4 = _S74;

#line 382
            }



            if(_S59 == 12U)
            {

#line 387
                float3 base_albedo_5 = n_4 * float3(0.36000001430511475f, 0.51999998092651367f, 0.37999999523162842f);

#line 387
                roughness_3 = clamp(roughness_3, 0.68000000715255737f, 0.95999997854232788f);

#line 387
                n_4 = base_albedo_5;

#line 386
            }
            else
            {
                if(_S59 == 8U)
                {

#line 390
                    float3 base_albedo_6 = n_4 * float3(1.2200000286102295f, 1.2799999713897705f, 1.4199999570846558f);

#line 390
                    roughness_3 = clamp(roughness_3 * 0.72000002861022949f, 0.23999999463558197f, 0.56000000238418579f);

#line 390
                    n_4 = base_albedo_6;

#line 389
                }
                else
                {
                    if(_S59 == 6U)
                    {
                        float _S75 = min(metallic_1, 0.68000000715255737f);

#line 394
                        roughness_3 = clamp(roughness_3, 0.46000000834465027f, 0.72000002861022949f);

#line 394
                        metallic_1 = _S75;

#line 392
                    }

#line 389
                }

#line 386
            }

#line 377
        }
        else
        {

#line 377
            n_4 = base_albedo_0;

#line 377
        }

#line 319
        float3 _S76 = n_4;

#line 319
        n_4 = n_3;

#line 319
        base_albedo_1 = _S76;

#line 352
    }

#line 398
    if(_S68)
    {

#line 399
        float _S77 = uv_0.x;

#line 399
        float _S78 = uv_0.y;


        float puddle_0 = saturate(orm_0.w * tex_weight_0 * wetness_0 * (0.44999998807907104f + 0.94999998807907104f * smoothstep(0.2800000011920929f, 0.72000002861022949f, 0.5f + 0.5f * sin(_S77 * 1.1499999761581421f + sin(_S78 * 0.93000000715255737f) * 1.2999999523162842f) * cos(_S78 * 1.2699999809265137f - cos(_S77 * 0.88999998569488525f) * 1.1000000238418579f)))) * smoothstep(0.55000001192092896f, 0.85000002384185791f, n_4.y);
        if(puddle_0 > 0.0099999997764825821f)
        {

#line 404
            float3 base_albedo_7 = base_albedo_1 * float3(mix(1.0f, 0.51999998092651367f, puddle_0)) ;
            float _S79 = mix(roughness_3, 0.064999997615814209f, puddle_0);
            float3 _S80 = float3(0.0f, 1.0f, 0.0f);
            if(puddle_0 > 0.11999999731779099f)
            {

#line 407
                _S69 = wetness_0 > 0.20000000298023224f;

#line 407
            }
            else
            {

#line 407
                _S69 = false;

#line 407
            }

#line 407
            float3 puddle_n_0;

#line 407
            if(_S69)
            {

                float2 p_cell_0 = (_S41 + _S42 * float3(_S43) ).xz * float2(1.3500000238418579f) ;
                float r0_0 = fract(sin(dot(floor(p_cell_0), float2(127.09999847412109f, 311.70001220703125f))) * 43758.546875f);
                float2 local_0 = fract(p_cell_0) - (float2(0.30000001192092896f)  + float2(0.40000000596046448f)  * float2(r0_0, fract(r0_0 * 17.299999237060547f)));
                float d_1 = length(local_0);
                float phase_0 = fract(float(_S56.w) * 0.15999999642372131f * 0.18000000715255737f + r0_0 * 6.2829999923706055f);
                float _S81 = d_1 - phase_0 * 0.55000001192092896f;

#line 415
                float ring_0 = sin(_S81 * 38.0f) * exp(- abs(_S81) * 14.0f) * (1.0f - phase_0);

#line 415
                float2 dir2_0;
                if(d_1 > 9.9999997473787516e-05f)
                {

#line 416
                    dir2_0 = local_0 / float2(d_1) ;

#line 416
                }
                else
                {

#line 416
                    dir2_0 = float2(0.0f, 0.0f);

#line 416
                }

#line 416
                puddle_n_0 = normalize(float3(dir2_0.x * ring_0 * 0.054999999701976776f, 1.0f, dir2_0.y * ring_0 * 0.054999999701976776f));

#line 407
            }
            else
            {

#line 407
                puddle_n_0 = _S80;

#line 407
            }

#line 407
            n_4 = normalize(mix(n_4, puddle_n_0, float3((puddle_0 * 0.81999999284744263f)) ));

#line 407
            roughness_3 = _S79;

#line 407
            base_albedo_1 = base_albedo_7;

#line 403
        }

#line 398
    }

#line 423
    thread HitSurface_0 s_0;
    (&s_0)->world_pos_0 = _S41 + _S42 * float3(_S43) ;
    (&s_0)->normal_0 = n_4;
    (&s_0)->geo_normal_0 = geo_n_0;
    (&s_0)->albedo_0 = base_albedo_1;
    (&s_0)->emissive_0 = emissive_1;
    (&s_0)->ao_0 = ao_1;
    (&s_0)->metallic_0 = metallic_1;
    (&s_0)->roughness_2 = roughness_3;
    (&s_0)->mat_id_1 = _S58;
    return s_0;
}


#line 433
float3 eval_direct_point_lights_rt_0(metal::raytracing::acceleration_structure<metal::raytracing::instancing> _S82, const HitSurface_0 thread* _S83, float3 _S84, float3 _S85, uint _S86, KernelContext_0 thread* kernelContext_2)
{

#line 485
    uint _S87 = min(kernelContext_2->entryPointParams_g_frame_0->light_counts_flags_0.x, 16U);
    float3 _S88 = float3(0.0f, 0.0f, 0.0f);

#line 486
    uint i_0 = 0U;

#line 486
    float3 sum_0 = _S88;
    for(;;)
    {

#line 487
        if(i_0 < _S87)
        {
        }
        else
        {

#line 487
            break;
        }

#line 487
        PointLightGpu_0 _S89 = kernelContext_2->entryPointParams_g_frame_0->point_lights_0[i_0];

        float3 to_l_0 = kernelContext_2->entryPointParams_g_frame_0->point_lights_0[i_0].pos_radius_0.xyz - _S83->world_pos_0;
        float dist_sq_0 = dot(to_l_0, to_l_0);
        float _S90 = max(kernelContext_2->entryPointParams_g_frame_0->point_lights_0[i_0].pos_radius_0.w, 0.10000000149011612f);

#line 491
        bool _S91;
        if(dist_sq_0 >= (_S90 * _S90))
        {

#line 492
            _S91 = true;

#line 492
        }
        else
        {

#line 492
            _S91 = dist_sq_0 < 9.9999997473787516e-05f;

#line 492
        }

#line 492
        if(_S91)
        {

#line 493
            i_0 = i_0 + 1U;

#line 487
            continue;
        }

#line 495
        float dist_0 = sqrt(dist_sq_0);
        float3 ldir_0 = to_l_0 / float3(dist_0) ;
        if((dot(_S83->normal_0, ldir_0)) <= 0.0f)
        {

#line 498
            i_0 = i_0 + 1U;

#line 487
            continue;
        }

#line 500
        bool _S92 = trace_shadow_occluded_0(_S82, _S85, ldir_0, max(dist_0 - 0.10000000149011612f, 0.019999999552965164f), _S86);

#line 500
        if(_S92)
        {

#line 501
            i_0 = i_0 + 1U;

#line 487
            continue;
        }

#line 503
        float ratio_0 = dist_0 / _S90;

        float win_0 = saturate(1.0f - ratio_0 * ratio_0 * ratio_0 * ratio_0);

#line 505
        float3 _S93 = eval_ggx_light_0(_S83, _S84, ldir_0, _S89.color_intensity_0.xyz * float3((_S89.color_intensity_0.w * (win_0 * win_0 / (dist_sq_0 + 0.34999999403953552f)))) );

#line 505
        sum_0 = sum_0 + _S93;

#line 487
        i_0 = i_0 + 1U;

#line 487
    }

#line 509
    return sum_0;
}


#line 509
float3 eval_unshadowed_point_lights_diffuse_0(const HitSurface_0 thread* _S94, KernelContext_0 thread* kernelContext_3)
{


    uint _S95 = min(kernelContext_3->entryPointParams_g_frame_0->light_counts_flags_0.x, 16U);
    float3 _S96 = float3(0.0f, 0.0f, 0.0f);

#line 514
    uint i_1 = 0U;

#line 514
    float3 sum_1 = _S96;
    for(;;)
    {

#line 515
        if(i_1 < _S95)
        {
        }
        else
        {

#line 515
            break;
        }

#line 515
        PointLightGpu_0 _S97 = kernelContext_3->entryPointParams_g_frame_0->point_lights_0[i_1];

        float3 to_l_1 = kernelContext_3->entryPointParams_g_frame_0->point_lights_0[i_1].pos_radius_0.xyz - _S94->world_pos_0;
        float dist_sq_1 = dot(to_l_1, to_l_1);
        float _S98 = max(kernelContext_3->entryPointParams_g_frame_0->point_lights_0[i_1].pos_radius_0.w, 0.10000000149011612f);

#line 519
        bool _S99;
        if(dist_sq_1 >= (_S98 * _S98))
        {

#line 520
            _S99 = true;

#line 520
        }
        else
        {

#line 520
            _S99 = dist_sq_1 < 9.9999997473787516e-05f;

#line 520
        }

#line 520
        if(_S99)
        {

#line 521
            i_1 = i_1 + 1U;

#line 515
            continue;
        }

#line 523
        float dist_1 = sqrt(dist_sq_1);

        float _S100 = max(dot(_S94->normal_0, to_l_1 / float3(dist_1) ), 0.0f);
        if(_S100 <= 0.0f)
        {

#line 527
            i_1 = i_1 + 1U;

#line 515
            continue;
        }

#line 529
        float ratio_1 = dist_1 / _S98;

        float win_1 = saturate(1.0f - ratio_1 * ratio_1 * ratio_1 * ratio_1);

#line 531
        sum_1 = sum_1 + _S94->albedo_0 * float3(0.31830987334251404f)  * _S97.color_intensity_0.xyz * float3((_S97.color_intensity_0.w * (win_1 * win_1 / (dist_sq_1 + 0.34999999403953552f)) * _S100)) ;

#line 515
        i_1 = i_1 + 1U;

#line 515
    }

#line 535
    return sum_1;
}



[[kernel]] void cs_hw_raytrace(uint3 tid_0 [[thread_position_in_grid]], RtFrameUniforms_natural_0 constant* entryPointParams_g_frame_1 [[buffer(0)]], metal::raytracing::acceleration_structure<metal::raytracing::instancing> entryPointParams_g_tlas_1 [[buffer(1)]], const VertexData_natural_0 device* entryPointParams_g_vertices_1 [[buffer(2)]], const RtInstanceData_natural_0 device* entryPointParams_g_instances_1 [[buffer(3)]], texture2d_array<float, access::sample> entryPointParams_g_albedo_array_1 [[texture(0)]], sampler entryPointParams_g_linear_sampler_1 [[sampler(0)]], texture2d<float, access::write> entryPointParams_g_out_noisy_radiance_1 [[texture(1)]], texture2d<float, access::write> entryPointParams_g_out_depth_1 [[texture(2)]], texture2d<float, access::write> entryPointParams_g_out_motion_1 [[texture(3)]], texture2d<float, access::write> entryPointParams_g_out_diffuse_albedo_1 [[texture(4)]], texture2d<float, access::write> entryPointParams_g_out_specular_albedo_1 [[texture(5)]], texture2d<float, access::write> entryPointParams_g_out_normal_1 [[texture(6)]], texture2d<float, access::write> entryPointParams_g_out_roughness_1 [[texture(7)]], texture2d<float, access::write> entryPointParams_g_out_spec_hit_dist_1 [[texture(8)]], texture2d<float, access::write> entryPointParams_g_out_reactive_1 [[texture(9)]], texture2d_array<float, access::sample> entryPointParams_g_normal_array_1 [[texture(10)]], texture2d_array<float, access::sample> entryPointParams_g_orm_array_1 [[texture(11)]], texture2d_array<float, access::sample> entryPointParams_g_asset_albedo_array_1 [[texture(12)]], texture2d_array<float, access::sample> entryPointParams_g_asset_normal_array_1 [[texture(13)]], texture2d_array<float, access::sample> entryPointParams_g_asset_orm_array_1 [[texture(14)]], texture2d<float, access::sample> entryPointParams_g_env_hdri_1 [[texture(15)]])
{

#line 541
    float3 sample_inc_0;

#line 541
    thread KernelContext_0 kernelContext_4;

#line 541
    (&kernelContext_4)->entryPointParams_g_frame_0 = entryPointParams_g_frame_1;

#line 541
    (&kernelContext_4)->entryPointParams_g_tlas_0 = entryPointParams_g_tlas_1;

#line 541
    (&kernelContext_4)->entryPointParams_g_vertices_0 = entryPointParams_g_vertices_1;

#line 541
    (&kernelContext_4)->entryPointParams_g_instances_0 = entryPointParams_g_instances_1;

#line 541
    (&kernelContext_4)->entryPointParams_g_albedo_array_0 = entryPointParams_g_albedo_array_1;

#line 541
    (&kernelContext_4)->entryPointParams_g_linear_sampler_0 = entryPointParams_g_linear_sampler_1;

#line 541
    (&kernelContext_4)->entryPointParams_g_out_noisy_radiance_0 = entryPointParams_g_out_noisy_radiance_1;

#line 541
    (&kernelContext_4)->entryPointParams_g_out_depth_0 = entryPointParams_g_out_depth_1;

#line 541
    (&kernelContext_4)->entryPointParams_g_out_motion_0 = entryPointParams_g_out_motion_1;

#line 541
    (&kernelContext_4)->entryPointParams_g_out_diffuse_albedo_0 = entryPointParams_g_out_diffuse_albedo_1;

#line 541
    (&kernelContext_4)->entryPointParams_g_out_specular_albedo_0 = entryPointParams_g_out_specular_albedo_1;

#line 541
    (&kernelContext_4)->entryPointParams_g_out_normal_0 = entryPointParams_g_out_normal_1;

#line 541
    (&kernelContext_4)->entryPointParams_g_out_roughness_0 = entryPointParams_g_out_roughness_1;

#line 541
    (&kernelContext_4)->entryPointParams_g_out_spec_hit_dist_0 = entryPointParams_g_out_spec_hit_dist_1;

#line 541
    (&kernelContext_4)->entryPointParams_g_out_reactive_0 = entryPointParams_g_out_reactive_1;

#line 541
    (&kernelContext_4)->entryPointParams_g_normal_array_0 = entryPointParams_g_normal_array_1;

#line 541
    (&kernelContext_4)->entryPointParams_g_orm_array_0 = entryPointParams_g_orm_array_1;

#line 541
    (&kernelContext_4)->entryPointParams_g_asset_albedo_array_0 = entryPointParams_g_asset_albedo_array_1;

#line 541
    (&kernelContext_4)->entryPointParams_g_asset_normal_array_0 = entryPointParams_g_asset_normal_array_1;

#line 541
    (&kernelContext_4)->entryPointParams_g_asset_orm_array_0 = entryPointParams_g_asset_orm_array_1;

#line 541
    (&kernelContext_4)->entryPointParams_g_env_hdri_0 = entryPointParams_g_env_hdri_1;

#line 541
    uint4 _S101 = entryPointParams_g_frame_1->frame_dims_masks_0;

#line 565
    uint width_0 = entryPointParams_g_frame_1->frame_dims_masks_0.x;
    uint height_0 = entryPointParams_g_frame_1->frame_dims_masks_0.y;

#line 566
    bool _S102;
    if((tid_0.x) >= width_0)
    {

#line 567
        _S102 = true;

#line 567
    }
    else
    {

#line 567
        _S102 = (tid_0.y) >= height_0;

#line 567
    }

#line 567
    if(_S102)
    {

#line 568
        return;
    }

    uint frame_idx_1 = _S101.z;
    uint _S103 = _S101.w;

#line 572
    uint primary_mask_0 = _S103 & 255U;
    uint shadow_gi_mask_0 = (_S103 >> 8U) & 255U;
    float _S104 = max((&kernelContext_4)->entryPointParams_g_frame_0->camera_pos_rel_0.w, 200.0f);
    float _S105 = max((&kernelContext_4)->entryPointParams_g_frame_0->sky_zenith_exposure_0.w, 0.0099999997764825821f);

#line 575
    float4 _S106 = (&kernelContext_4)->entryPointParams_g_frame_0->rt_params_0;


    uint2 _S107 = tid_0.xy;

#line 578
    float2 _S108 = float2(_S107) + float2(0.5f) ;
    float2 _S109 = float2(float(width_0), float(height_0));

#line 579
    float2 uv_3 = (_S108 + (&kernelContext_4)->entryPointParams_g_frame_0->rt_params_0.zw) / _S109;
    float2 ndc_0 = float2(uv_3.x * 2.0f - 1.0f, 1.0f - uv_3.y * 2.0f);

#line 580
    matrix<float,int(4),int(4)>  _S110 = matrix<float,int(4),int(4)> ((&kernelContext_4)->entryPointParams_g_frame_0->inv_view_proj_0.data_0[int(0)][int(0)], (&kernelContext_4)->entryPointParams_g_frame_0->inv_view_proj_0.data_0[int(1)][int(0)], (&kernelContext_4)->entryPointParams_g_frame_0->inv_view_proj_0.data_0[int(2)][int(0)], (&kernelContext_4)->entryPointParams_g_frame_0->inv_view_proj_0.data_0[int(3)][int(0)], (&kernelContext_4)->entryPointParams_g_frame_0->inv_view_proj_0.data_0[int(0)][int(1)], (&kernelContext_4)->entryPointParams_g_frame_0->inv_view_proj_0.data_0[int(1)][int(1)], (&kernelContext_4)->entryPointParams_g_frame_0->inv_view_proj_0.data_0[int(2)][int(1)], (&kernelContext_4)->entryPointParams_g_frame_0->inv_view_proj_0.data_0[int(3)][int(1)], (&kernelContext_4)->entryPointParams_g_frame_0->inv_view_proj_0.data_0[int(0)][int(2)], (&kernelContext_4)->entryPointParams_g_frame_0->inv_view_proj_0.data_0[int(1)][int(2)], (&kernelContext_4)->entryPointParams_g_frame_0->inv_view_proj_0.data_0[int(2)][int(2)], (&kernelContext_4)->entryPointParams_g_frame_0->inv_view_proj_0.data_0[int(3)][int(2)], (&kernelContext_4)->entryPointParams_g_frame_0->inv_view_proj_0.data_0[int(0)][int(3)], (&kernelContext_4)->entryPointParams_g_frame_0->inv_view_proj_0.data_0[int(1)][int(3)], (&kernelContext_4)->entryPointParams_g_frame_0->inv_view_proj_0.data_0[int(2)][int(3)], (&kernelContext_4)->entryPointParams_g_frame_0->inv_view_proj_0.data_0[int(3)][int(3)]);

    float4 near_h_0 = (((float4(ndc_0, 0.0f, 1.0f)) * (_S110)));
    float4 far_h_0 = (((float4(ndc_0, 1.0f, 1.0f)) * (_S110)));



    float3 ray_origin_0 = (&kernelContext_4)->entryPointParams_g_frame_0->camera_pos_rel_0.xyz;
    float3 ray_dir_0 = normalize(far_h_0.xyz / float3(max(abs(far_h_0.w), 9.99999997475242708e-07f))  - near_h_0.xyz / float3(max(abs(near_h_0.w), 9.99999997475242708e-07f)) );

    thread RayDesc_0 primary_ray_0;
    (&primary_ray_0)->Origin_0 = ray_origin_0;
    (&primary_ray_0)->Direction_0 = ray_dir_0;
    (&primary_ray_0)->TMin_0 = 0.0099999997764825821f;
    (&primary_ray_0)->TMax_0 = _S104;

    thread raytracing::intersection_query<raytracing::triangle_data, raytracing::instancing> q_primary_0;
    (&q_primary_0)->reset({ (primary_ray_0.Origin_0), (primary_ray_0.Direction_0), (primary_ray_0.TMin_0), (primary_ray_0.TMax_0) }, ((&kernelContext_4)->entryPointParams_g_tlas_0), (primary_mask_0), _slang_ray_flags_to_intersection_params((0U)));
    for(;;)
    {

#line 598
        bool _S111 = ((&q_primary_0)->next());

#line 598
        if(_S111)
        {
        }
        else
        {

#line 598
            break;
        }

#line 599
        uint _S112 = (
                        _slang_candidate_intersection_type_to_uint((&q_primary_0)->get_candidate_intersection_type())
                    );

#line 599
        if(_S112 == 0U)
        {

#line 600
            uint ci_0 = ((&q_primary_0)->get_candidate_instance_id());
            uint cp_0 = ((&q_primary_0)->get_candidate_primitive_id());
            float2 cb_0 = ((&q_primary_0)->get_candidate_triangle_barycentric_coord());

#line 602
            uint4 _S113 = uint4((&kernelContext_4)->entryPointParams_g_instances_0[ci_0].mesh_meta_0) ;

            uint _S114 = _S113.w;

#line 604
            uint cflags_0 = _S114 & 65535U;
            if(cflags_0 >= 100U)
            {

#line 605
                _S102 = (_S114 & 65536U) != 0U;

#line 605
            }
            else
            {

#line 605
                _S102 = false;

#line 605
            }

#line 605
            if(_S102)
            {

#line 606
                uint vbase_1 = _S113.x + cp_0 * 3U;

                uint _S115 = vbase_1 + 1U;
                uint _S116 = vbase_1 + 2U;
                float _S117 = cb_0.x;

#line 610
                float _S118 = cb_0.y;
                float3 _S119 = float3(float2((float4((&kernelContext_4)->entryPointParams_g_vertices_0[vbase_1].pos_u_0) ).w, (float4((&kernelContext_4)->entryPointParams_g_vertices_0[vbase_1].norm_v_0) ).w) * float2((1.0f - _S117 - _S118))  + float2((float4((&kernelContext_4)->entryPointParams_g_vertices_0[_S115].pos_u_0) ).w, (float4((&kernelContext_4)->entryPointParams_g_vertices_0[_S115].norm_v_0) ).w) * float2(_S117)  + float2((float4((&kernelContext_4)->entryPointParams_g_vertices_0[_S116].pos_u_0) ).w, (float4((&kernelContext_4)->entryPointParams_g_vertices_0[_S116].norm_v_0) ).w) * float2(_S118) , float(cflags_0 - 100U));
                if(((((&kernelContext_4)->entryPointParams_g_asset_albedo_array_0).sample(((&kernelContext_4)->entryPointParams_g_linear_sampler_0), ((_S119)).xy, uint(((_S119)).z), level((0.0f)))).w) >= 0.44999998807907104f)
                {

#line 613
                    (&q_primary_0)->commit_triangle_intersection();

#line 612
                }

#line 605
            }
            else
            {

#line 616
                (&q_primary_0)->commit_triangle_intersection();

#line 605
            }

#line 599
        }

#line 598
    }

#line 621
    uint _S120 = (_slang_committed_intersection_type_to_uint((&q_primary_0)->get_committed_intersection_type()));

#line 621
    if(_S120 != 1U)
    {

#line 621
        float3 _S121 = eval_sky_radiance_0(ray_dir_0, (&kernelContext_4)->entryPointParams_g_env_hdri_0, (&kernelContext_4)->entryPointParams_g_linear_sampler_0, false, &kernelContext_4);

        (&kernelContext_4)->entryPointParams_g_out_noisy_radiance_0.write(float4(_S121 * float3(_S105) , 1.0f),_S107);

#line 623
        float4 _S122 = float4(1.0f, int(0), int(0), int(0));
        (&kernelContext_4)->entryPointParams_g_out_depth_0.write(_S122,_S107);
        (&kernelContext_4)->entryPointParams_g_out_motion_0.write(float4(0.0f, 0.0f, int(0), int(0)),_S107);
        float4 _S123 = float4(0.0f, 0.0f, 0.0f, 1.0f);

#line 626
        (&kernelContext_4)->entryPointParams_g_out_diffuse_albedo_0.write(_S123,_S107);
        (&kernelContext_4)->entryPointParams_g_out_specular_albedo_0.write(_S123,_S107);
        (&kernelContext_4)->entryPointParams_g_out_normal_0.write(float4(0.0f, 1.0f, 0.0f, 1.0f),_S107);
        (&kernelContext_4)->entryPointParams_g_out_roughness_0.write(_S122,_S107);

#line 629
        float4 _S124 = float4(0.0f, int(0), int(0), int(0));
        (&kernelContext_4)->entryPointParams_g_out_spec_hit_dist_0.write(_S124,_S107);
        (&kernelContext_4)->entryPointParams_g_out_reactive_0.write(_S124,_S107);
        return;
    }

#line 646
    uint _S125 = ((&q_primary_0)->get_committed_instance_id());
    uint _S126 = ((&q_primary_0)->get_committed_primitive_id());
    float2 _S127 = ((&q_primary_0)->get_committed_triangle_barycentric_coord());


    float _S128 = ((&q_primary_0)->get_committed_distance());

#line 651
    HitSurface_0 _S129 = unpack_triangle_hit_0((&kernelContext_4)->entryPointParams_g_vertices_0, (&kernelContext_4)->entryPointParams_g_instances_0, (&kernelContext_4)->entryPointParams_g_albedo_array_0, (&kernelContext_4)->entryPointParams_g_normal_array_0, (&kernelContext_4)->entryPointParams_g_orm_array_0, (&kernelContext_4)->entryPointParams_g_asset_albedo_array_0, (&kernelContext_4)->entryPointParams_g_asset_normal_array_0, (&kernelContext_4)->entryPointParams_g_asset_orm_array_0, (&kernelContext_4)->entryPointParams_g_linear_sampler_0, _S125, _S126, _S127, ray_origin_0, ray_dir_0, _S128, &kernelContext_4);


    float3 view_dir_1 = - ray_dir_0;

#line 654
    float3 _S130 = float3(0.012000000104308128f) ;
    float3 bias_origin_0 = _S129.world_pos_0 + _S129.geo_normal_0 * _S130;
    float3 sun_dir_0 = normalize((&kernelContext_4)->entryPointParams_g_frame_0->sun_dir_intensity_0.xyz);
    float3 sun_rad_0 = (&kernelContext_4)->entryPointParams_g_frame_0->sun_color_ambient_0.xyz * float3((&kernelContext_4)->entryPointParams_g_frame_0->sun_dir_intensity_0.w) ;



    float3 jittered_sun_0 = sample_cone_direction_0(sun_dir_0, _S106.x, spatio_temporal_rand2_0(_S107, frame_idx_1, 1U));
    float3 _S131 = float3(0.0f, 0.0f, 0.0f);

#line 662
    float3 direct_radiance_0;
    if((dot(_S129.normal_0, jittered_sun_0)) > 0.0f)
    {

#line 664
        bool _S132 = trace_shadow_occluded_0((&kernelContext_4)->entryPointParams_g_tlas_0, bias_origin_0, jittered_sun_0, _S104, shadow_gi_mask_0);

#line 664
        if(!_S132)
        {

#line 664
            thread HitSurface_0 _S133 = _S129;

#line 664
            float3 _S134 = eval_ggx_light_0(&_S133, view_dir_1, jittered_sun_0, sun_rad_0);

#line 664
            direct_radiance_0 = _S134;

#line 664
        }
        else
        {

#line 664
            direct_radiance_0 = _S131;

#line 664
        }

#line 663
    }
    else
    {

#line 663
        direct_radiance_0 = _S131;

#line 663
    }

#line 663
    thread HitSurface_0 _S135 = _S129;

#line 663
    float3 _S136 = eval_direct_point_lights_rt_0((&kernelContext_4)->entryPointParams_g_tlas_0, &_S135, view_dir_1, bias_origin_0, shadow_gi_mask_0, &kernelContext_4);

#line 668
    float3 direct_radiance_1 = direct_radiance_0 + _S136;

#line 668
    float4 _S137 = (&kernelContext_4)->entryPointParams_g_frame_0->fog_color_density_0;


    float _S138 = max((&kernelContext_4)->entryPointParams_g_frame_0->fog_color_density_0.w, 0.0f);
    bool _S139 = _S138 > 0.0f;

#line 672
    float spec_hit_dist_0;

#line 672
    if(_S139)
    {

#line 672
        spec_hit_dist_0 = 0.5f;

#line 672
    }
    else
    {

#line 672
        spec_hit_dist_0 = 3.2000000476837158f;

#line 672
    }

#line 672
    float direct_cap_0;
    if(_S139)
    {

#line 673
        direct_cap_0 = 0.0f;

#line 673
    }
    else
    {

#line 673
        direct_cap_0 = 1.0f;

#line 673
    }

#line 673
    uint s_idx_0 = 0U;

#line 673
    float3 indirect_incoming_0 = _S131;

    for(;;)
    {

#line 675
        if(s_idx_0 < 4U)
        {
        }
        else
        {

#line 675
            break;
        }

#line 676
        float2 _S140 = spatio_temporal_rand2_0(_S107, frame_idx_1, 2U + s_idx_0 * 7U);

#line 676
        thread float2 u_gi_0 = _S140;
        u_gi_0.x = clamp((_S140.x + float(s_idx_0)) * 0.25f, 0.0f, 1.0f);
        float3 gi_dir_0 = sample_cosine_hemisphere_0(_S129.normal_0, u_gi_0);
        thread RayDesc_0 gi_ray_0;
        (&gi_ray_0)->Origin_0 = bias_origin_0;
        (&gi_ray_0)->Direction_0 = gi_dir_0;
        (&gi_ray_0)->TMin_0 = 0.0040000001899898052f;
        (&gi_ray_0)->TMax_0 = _S104;

        thread raytracing::intersection_query<raytracing::triangle_data, raytracing::instancing> q_gi_0;
        (&q_gi_0)->reset({ (gi_ray_0.Origin_0), (gi_ray_0.Direction_0), (gi_ray_0.TMin_0), (gi_ray_0.TMax_0) }, ((&kernelContext_4)->entryPointParams_g_tlas_0), (shadow_gi_mask_0), _slang_ray_flags_to_intersection_params((1U)));
        for(;;)
        {

#line 687
            bool _S141 = ((&q_gi_0)->next());

#line 687
            if(_S141)
            {
            }
            else
            {

#line 687
                break;
            }

#line 687
        }


        uint _S142 = (_slang_committed_intersection_type_to_uint((&q_gi_0)->get_committed_intersection_type()));

#line 690
        if(_S142 == 1U)
        {

#line 702
            uint _S143 = ((&q_gi_0)->get_committed_instance_id());
            uint _S144 = ((&q_gi_0)->get_committed_primitive_id());
            float2 _S145 = ((&q_gi_0)->get_committed_triangle_barycentric_coord());


            float _S146 = ((&q_gi_0)->get_committed_distance());

#line 707
            HitSurface_0 _S147 = unpack_triangle_hit_0((&kernelContext_4)->entryPointParams_g_vertices_0, (&kernelContext_4)->entryPointParams_g_instances_0, (&kernelContext_4)->entryPointParams_g_albedo_array_0, (&kernelContext_4)->entryPointParams_g_normal_array_0, (&kernelContext_4)->entryPointParams_g_orm_array_0, (&kernelContext_4)->entryPointParams_g_asset_albedo_array_0, (&kernelContext_4)->entryPointParams_g_asset_normal_array_0, (&kernelContext_4)->entryPointParams_g_asset_orm_array_0, (&kernelContext_4)->entryPointParams_g_linear_sampler_0, _S143, _S144, _S145, bias_origin_0, gi_dir_0, _S146, &kernelContext_4);


            float _S148 = max(dot(_S147.normal_0, sun_dir_0), 0.0f);
            if(_S148 > 0.0f)
            {

#line 711
                bool _S149 = trace_shadow_occluded_0((&kernelContext_4)->entryPointParams_g_tlas_0, _S147.world_pos_0 + _S147.geo_normal_0 * _S130, sun_dir_0, _S104, shadow_gi_mask_0);

#line 711
                _S102 = !_S149;

#line 711
            }
            else
            {

#line 711
                _S102 = false;

#line 711
            }

#line 711
            if(_S102)
            {

#line 711
                sample_inc_0 = _S147.albedo_0 * float3(0.31830987334251404f)  * sun_rad_0 * float3(_S148) ;

#line 711
            }
            else
            {

#line 711
                sample_inc_0 = _S131;

#line 711
            }

#line 711
            thread HitSurface_0 _S150 = _S147;

#line 711
            float3 _S151 = eval_unshadowed_point_lights_diffuse_0(&_S150, &kernelContext_4);

#line 711
            float _S152;


            if(_S139)
            {

#line 714
                _S152 = 0.44999998807907104f;

#line 714
            }
            else
            {

#line 714
                _S152 = 3.2000000476837158f;

#line 714
            }

#line 714
            sample_inc_0 = _S147.emissive_0 * float3(direct_cap_0)  + (sample_inc_0 + clamp_radiance_0(_S151, _S152));

#line 690
        }
        else
        {

#line 690
            float3 _S153 = eval_sky_radiance_0(gi_dir_0, (&kernelContext_4)->entryPointParams_g_env_hdri_0, (&kernelContext_4)->entryPointParams_g_linear_sampler_0, true, &kernelContext_4);

#line 690
            sample_inc_0 = _S153;

#line 690
        }

#line 719
        float3 indirect_incoming_1 = indirect_incoming_0 + clamp_radiance_0(sample_inc_0, spec_hit_dist_0);

#line 675
        s_idx_0 = s_idx_0 + 1U;

#line 675
        indirect_incoming_0 = indirect_incoming_1;

#line 675
    }

#line 723
    float3 diff_albedo_0 = _S129.albedo_0 * float3((1.0f - _S129.metallic_0)) ;
    float3 spec_f0_0 = mix(float3(0.039999999105930328f, 0.039999999105930328f, 0.039999999105930328f), _S129.albedo_0, float3(_S129.metallic_0) );

#line 724
    float3 _S154 = float3(_S106.y) ;
    float3 gi_radiance_0 = diff_albedo_0 * (indirect_incoming_0 * float3(0.25f) ) * _S154 * float3(_S129.ao_0) ;


    float rough_fade_0 = smoothstep(0.55000001192092896f, 0.23999999463558197f, _S129.roughness_2);
    float3 refl_ideal_0 = reflect(ray_dir_0, _S129.normal_0);

#line 729
    float3 _S155 = eval_sky_radiance_0(refl_ideal_0, (&kernelContext_4)->entryPointParams_g_env_hdri_0, (&kernelContext_4)->entryPointParams_g_linear_sampler_0, true, &kernelContext_4);

#line 729
    float3 total_radiance_0;


    if(rough_fade_0 > 0.019999999552965164f)
    {
        float3 spec_dir_0 = sample_cone_direction_0(refl_ideal_0, _S129.roughness_2 * _S129.roughness_2 * 0.2800000011920929f, spatio_temporal_rand2_0(_S107, frame_idx_1, 3U));
        if((dot(spec_dir_0, _S129.normal_0)) <= 0.0f)
        {

#line 735
            sample_inc_0 = _S129.normal_0;

#line 735
        }
        else
        {

#line 735
            sample_inc_0 = spec_dir_0;

#line 735
        }


        thread RayDesc_0 spec_ray_0;
        (&spec_ray_0)->Origin_0 = bias_origin_0;
        (&spec_ray_0)->Direction_0 = sample_inc_0;
        (&spec_ray_0)->TMin_0 = 0.0040000001899898052f;
        (&spec_ray_0)->TMax_0 = _S104;

        thread raytracing::intersection_query<raytracing::triangle_data, raytracing::instancing> q_spec_0;
        (&q_spec_0)->reset({ (spec_ray_0.Origin_0), (spec_ray_0.Direction_0), (spec_ray_0.TMin_0), (spec_ray_0.TMax_0) }, ((&kernelContext_4)->entryPointParams_g_tlas_0), (shadow_gi_mask_0), _slang_ray_flags_to_intersection_params((1U)));
        for(;;)
        {

#line 746
            bool _S156 = ((&q_spec_0)->next());

#line 746
            if(_S156)
            {
            }
            else
            {

#line 746
                break;
            }

#line 746
        }


        uint _S157 = (_slang_committed_intersection_type_to_uint((&q_spec_0)->get_committed_intersection_type()));

#line 749
        if(_S157 == 1U)
        {

#line 750
            float spec_hit_dist_1 = ((&q_spec_0)->get_committed_distance());

#line 762
            uint _S158 = ((&q_spec_0)->get_committed_instance_id());
            uint _S159 = ((&q_spec_0)->get_committed_primitive_id());
            float2 _S160 = ((&q_spec_0)->get_committed_triangle_barycentric_coord());

#line 764
            HitSurface_0 _S161 = unpack_triangle_hit_0((&kernelContext_4)->entryPointParams_g_vertices_0, (&kernelContext_4)->entryPointParams_g_instances_0, (&kernelContext_4)->entryPointParams_g_albedo_array_0, (&kernelContext_4)->entryPointParams_g_normal_array_0, (&kernelContext_4)->entryPointParams_g_orm_array_0, (&kernelContext_4)->entryPointParams_g_asset_albedo_array_0, (&kernelContext_4)->entryPointParams_g_asset_normal_array_0, (&kernelContext_4)->entryPointParams_g_asset_orm_array_0, (&kernelContext_4)->entryPointParams_g_linear_sampler_0, _S158, _S159, _S160, bias_origin_0, sample_inc_0, spec_hit_dist_1, &kernelContext_4);

#line 769
            float _S162 = max(dot(_S161.normal_0, sun_dir_0), 0.0f);

            if(_S162 > 0.0f)
            {

#line 771
                bool _S163 = trace_shadow_occluded_0((&kernelContext_4)->entryPointParams_g_tlas_0, _S161.world_pos_0 + _S161.geo_normal_0 * _S130, sun_dir_0, _S104, shadow_gi_mask_0);

#line 771
                _S102 = !_S163;

#line 771
            }
            else
            {

#line 771
                _S102 = false;

#line 771
            }

#line 771
            if(_S102)
            {

#line 771
                total_radiance_0 = _S161.albedo_0 * float3(0.31830987334251404f)  * sun_rad_0 * float3(_S162) ;

#line 771
            }
            else
            {

#line 771
                total_radiance_0 = _S131;

#line 771
            }

#line 771
            thread HitSurface_0 _S164 = _S161;

#line 771
            float3 _S165 = eval_unshadowed_point_lights_diffuse_0(&_S164, &kernelContext_4);


            if(_S139)
            {

#line 774
                spec_hit_dist_0 = 0.55000001192092896f;

#line 774
            }
            else
            {

#line 774
                spec_hit_dist_0 = 3.2000000476837158f;

#line 774
            }

#line 774
            float3 r_direct_0 = total_radiance_0 + clamp_radiance_0(_S165, spec_hit_dist_0);
            if(_S139)
            {

#line 775
                spec_hit_dist_0 = 0.55000001192092896f;

#line 775
            }
            else
            {

#line 775
                spec_hit_dist_0 = 4.1999998092651367f;

#line 775
            }

#line 775
            total_radiance_0 = clamp_radiance_0(_S161.emissive_0, spec_hit_dist_0) + r_direct_0;

#line 775
            spec_hit_dist_0 = spec_hit_dist_1;

#line 749
        }
        else
        {

#line 749
            float3 _S166 = eval_sky_radiance_0(sample_inc_0, (&kernelContext_4)->entryPointParams_g_env_hdri_0, (&kernelContext_4)->entryPointParams_g_linear_sampler_0, true, &kernelContext_4);

#line 749
            total_radiance_0 = _S166;

#line 749
            spec_hit_dist_0 = 0.0f;

#line 749
        }

#line 780
        if(_S139)
        {

#line 780
            direct_cap_0 = 1.1499999761581421f;

#line 780
        }
        else
        {

#line 780
            direct_cap_0 = 4.1999998092651367f;

#line 780
        }

#line 780
        sample_inc_0 = mix(_S155, clamp_radiance_0(total_radiance_0, direct_cap_0), float3(rough_fade_0) );

#line 732
    }
    else
    {

#line 732
        sample_inc_0 = _S155;

#line 732
        spec_hit_dist_0 = 0.0f;

#line 732
    }

#line 784
    float _S167 = max(dot(_S129.normal_0, view_dir_1), 9.9999997473787516e-05f);

    float3 spec_radiance_0 = fresnel_schlick_0(_S167, spec_f0_0) * sample_inc_0 * float3((1.0f - _S129.roughness_2 * 0.72000002861022949f))  * _S154;

    if(_S139)
    {

#line 788
        direct_cap_0 = 2.5999999046325684f;

#line 788
    }
    else
    {

#line 788
        direct_cap_0 = 6.0f;

#line 788
    }
    float3 total_radiance_1 = _S129.emissive_0 + clamp_radiance_0(direct_radiance_1, direct_cap_0) + gi_radiance_0 + spec_radiance_0;
    uint mat_layer_0 = uint(max(_S129.mat_id_1, 0.0f) + 0.5f);

    if(_S139)
    {

#line 792
        if(mat_layer_0 == 4U)
        {

#line 792
            _S102 = true;

#line 792
        }
        else
        {

#line 792
            _S102 = mat_layer_0 == 6U;

#line 792
        }

#line 792
        if(_S102)
        {

#line 792
            _S102 = true;

#line 792
        }
        else
        {

#line 792
            _S102 = mat_layer_0 == 7U;

#line 792
        }

#line 792
        if(_S102)
        {

#line 792
            _S102 = true;

#line 792
        }
        else
        {

#line 792
            _S102 = mat_layer_0 == 12U;

#line 792
        }

#line 792
        if(_S102)
        {

#line 792
            _S102 = true;

#line 792
        }
        else
        {

#line 792
            _S102 = mat_layer_0 == 13U;

#line 792
        }

#line 792
    }
    else
    {

#line 792
        _S102 = false;

#line 792
    }

#line 792
    if(_S102)
    {

#line 793
        float rim_0 = pow(clamp(1.0f - _S167, 0.0f, 1.0f), 4.5999999046325684f);
        if(mat_layer_0 == 12U)
        {

#line 794
            total_radiance_0 = float3(0.029999999329447746f, 0.059999998658895493f, 0.10999999940395355f);

#line 794
        }
        else
        {

#line 794
            total_radiance_0 = float3(0.079999998211860657f, 0.14000000059604645f, 0.2800000011920929f);

#line 794
        }

#line 794
        total_radiance_0 = total_radiance_1 + float3(rim_0)  * total_radiance_0 * float3((0.34999999403953552f + 0.64999997615814209f * max(_S129.normal_0.y, 0.0f))) ;

#line 792
    }
    else
    {

#line 792
        total_radiance_0 = total_radiance_1;

#line 792
    }

#line 799
    if(_S139)
    {

#line 799
        total_radiance_0 = mix(total_radiance_0, _S137.xyz, float3(saturate((1.0f - exp(- length(_S129.world_pos_0 - ray_origin_0) * _S138 * (0.55000001192092896f + 0.44999998807907104f * exp(- max(_S129.world_pos_0.y, 0.0f) * 0.14000000059604645f)))) * 0.85000002384185791f)) );

#line 799
    }

#line 807
    float4 _S168 = float4(_S129.world_pos_0, 1.0f);

#line 807
    float4 curr_clip_0 = (((_S168) * (matrix<float,int(4),int(4)> ((&kernelContext_4)->entryPointParams_g_frame_0->view_proj_0.data_0[int(0)][int(0)], (&kernelContext_4)->entryPointParams_g_frame_0->view_proj_0.data_0[int(1)][int(0)], (&kernelContext_4)->entryPointParams_g_frame_0->view_proj_0.data_0[int(2)][int(0)], (&kernelContext_4)->entryPointParams_g_frame_0->view_proj_0.data_0[int(3)][int(0)], (&kernelContext_4)->entryPointParams_g_frame_0->view_proj_0.data_0[int(0)][int(1)], (&kernelContext_4)->entryPointParams_g_frame_0->view_proj_0.data_0[int(1)][int(1)], (&kernelContext_4)->entryPointParams_g_frame_0->view_proj_0.data_0[int(2)][int(1)], (&kernelContext_4)->entryPointParams_g_frame_0->view_proj_0.data_0[int(3)][int(1)], (&kernelContext_4)->entryPointParams_g_frame_0->view_proj_0.data_0[int(0)][int(2)], (&kernelContext_4)->entryPointParams_g_frame_0->view_proj_0.data_0[int(1)][int(2)], (&kernelContext_4)->entryPointParams_g_frame_0->view_proj_0.data_0[int(2)][int(2)], (&kernelContext_4)->entryPointParams_g_frame_0->view_proj_0.data_0[int(3)][int(2)], (&kernelContext_4)->entryPointParams_g_frame_0->view_proj_0.data_0[int(0)][int(3)], (&kernelContext_4)->entryPointParams_g_frame_0->view_proj_0.data_0[int(1)][int(3)], (&kernelContext_4)->entryPointParams_g_frame_0->view_proj_0.data_0[int(2)][int(3)], (&kernelContext_4)->entryPointParams_g_frame_0->view_proj_0.data_0[int(3)][int(3)]))));
    float ndc_depth_0 = clamp(curr_clip_0.z / max(curr_clip_0.w, 9.99999997475242708e-07f), 0.0f, 1.0f);

    float4 prev_clip_0 = (((_S168) * (matrix<float,int(4),int(4)> ((&kernelContext_4)->entryPointParams_g_frame_0->prev_view_proj_0.data_0[int(0)][int(0)], (&kernelContext_4)->entryPointParams_g_frame_0->prev_view_proj_0.data_0[int(1)][int(0)], (&kernelContext_4)->entryPointParams_g_frame_0->prev_view_proj_0.data_0[int(2)][int(0)], (&kernelContext_4)->entryPointParams_g_frame_0->prev_view_proj_0.data_0[int(3)][int(0)], (&kernelContext_4)->entryPointParams_g_frame_0->prev_view_proj_0.data_0[int(0)][int(1)], (&kernelContext_4)->entryPointParams_g_frame_0->prev_view_proj_0.data_0[int(1)][int(1)], (&kernelContext_4)->entryPointParams_g_frame_0->prev_view_proj_0.data_0[int(2)][int(1)], (&kernelContext_4)->entryPointParams_g_frame_0->prev_view_proj_0.data_0[int(3)][int(1)], (&kernelContext_4)->entryPointParams_g_frame_0->prev_view_proj_0.data_0[int(0)][int(2)], (&kernelContext_4)->entryPointParams_g_frame_0->prev_view_proj_0.data_0[int(1)][int(2)], (&kernelContext_4)->entryPointParams_g_frame_0->prev_view_proj_0.data_0[int(2)][int(2)], (&kernelContext_4)->entryPointParams_g_frame_0->prev_view_proj_0.data_0[int(3)][int(2)], (&kernelContext_4)->entryPointParams_g_frame_0->prev_view_proj_0.data_0[int(0)][int(3)], (&kernelContext_4)->entryPointParams_g_frame_0->prev_view_proj_0.data_0[int(1)][int(3)], (&kernelContext_4)->entryPointParams_g_frame_0->prev_view_proj_0.data_0[int(2)][int(3)], (&kernelContext_4)->entryPointParams_g_frame_0->prev_view_proj_0.data_0[int(3)][int(3)]))));
    float2 prev_ndc_0 = prev_clip_0.xy / float2(max(abs(prev_clip_0.w), 9.99999997475242708e-07f)) ;



    float2 motion_px_0 = float2(prev_ndc_0.x * 0.5f + 0.5f, 0.5f - prev_ndc_0.y * 0.5f) * _S109 - _S108;


    float reactive_0 = clamp(dot(_S129.emissive_0, float3(0.2125999927520752f, 0.71520000696182251f, 0.072200000286102295f)) * 0.34999999403953552f, 0.0f, 1.0f);

    (&kernelContext_4)->entryPointParams_g_out_noisy_radiance_0.write(float4(total_radiance_0 * float3(_S105) , 1.0f),_S107);
    (&kernelContext_4)->entryPointParams_g_out_depth_0.write(float4(ndc_depth_0, int(0), int(0), int(0)),_S107);
    (&kernelContext_4)->entryPointParams_g_out_motion_0.write(float4(motion_px_0[int(0)], motion_px_0[int(1)], int(0), int(0)),_S107);
    (&kernelContext_4)->entryPointParams_g_out_diffuse_albedo_0.write(float4(diff_albedo_0, 1.0f),_S107);
    (&kernelContext_4)->entryPointParams_g_out_specular_albedo_0.write(float4(spec_f0_0, 1.0f),_S107);
    (&kernelContext_4)->entryPointParams_g_out_normal_0.write(float4(_S129.normal_0, 1.0f),_S107);
    (&kernelContext_4)->entryPointParams_g_out_roughness_0.write(float4(_S129.roughness_2, int(0), int(0), int(0)),_S107);
    (&kernelContext_4)->entryPointParams_g_out_spec_hit_dist_0.write(float4(spec_hit_dist_0, int(0), int(0), int(0)),_S107);
    (&kernelContext_4)->entryPointParams_g_out_reactive_0.write(float4(reactive_0, int(0), int(0), int(0)),_S107);
    return;
}


#line 831
float3 aces_filmic_tonemap_0(float3 x_1)
{

#line 837
    return clamp(x_1 * (float3(2.5099999904632568f)  * x_1 + float3(0.029999999329447746f) ) / (x_1 * (float3(2.4300000667572021f)  * x_1 + float3(0.5899999737739563f) ) + float3(0.14000000059604645f) ), float3(0.0f) , float3(1.0f) );
}



[[kernel]] void cs_tonemap_to_rgba8(uint3 tid_1 [[thread_position_in_grid]], texture2d<float, access::sample> entryPointParams_g_hdr_in_1 [[texture(16)]], texture2d<float, access::write> entryPointParams_g_ldr_out_1 [[texture(17)]])
{

#line 843
    thread KernelContext_0 kernelContext_5;

#line 843
    (&kernelContext_5)->entryPointParams_g_hdr_in_0 = entryPointParams_g_hdr_in_1;

#line 843
    (&kernelContext_5)->entryPointParams_g_ldr_out_0 = entryPointParams_g_ldr_out_1;



    thread uint w_0;

#line 847
    thread uint h_2;
    (*((&w_0)) = (entryPointParams_g_ldr_out_1).get_width(0)),(*((&h_2)) = (entryPointParams_g_ldr_out_1).get_height(0));

#line 848
    bool _S169;
    if((tid_1.x) >= w_0)
    {

#line 849
        _S169 = true;

#line 849
    }
    else
    {

#line 849
        _S169 = (tid_1.y) >= h_2;

#line 849
    }

#line 849
    if(_S169)
    {

#line 850
        return;
    }
    uint2 _S170 = tid_1.xy;

#line 852
    int2 _S171 = int2(_S170);
    int2 _S172 = int2(int(w_0) - int(1), int(h_2) - int(1));
    int3 _S173 = int3(_S171, int(0));

#line 854
    float3 _S174 = float3(0.0f, 0.0f, 0.0f);

#line 854
    float3 _S175 = max((((&kernelContext_5)->entryPointParams_g_hdr_in_0).read(vec<uint,2>(((_S173)).xy), uint(((_S173)).z))).xyz, _S174);



    array<int2, int(4)> _S176 = { { int2(int(-2), int(0)), int2(int(2), int(0)), int2(int(0), int(-2)), int2(int(0), int(2)) } };

#line 858
    int i_2 = int(0);

#line 858
    float3 bloom_0 = _S174;
    for(;;)
    {

#line 859
        if(i_2 < int(4))
        {
        }
        else
        {

#line 859
            break;
        }
        int3 _S177 = int3(clamp(_S171 + _S176[i_2], int2(int(0), int(0)), _S172), int(0));

#line 861
        float3 _S178 = max((((&kernelContext_5)->entryPointParams_g_hdr_in_0).read(vec<uint,2>(((_S177)).xy), uint(((_S177)).z))).xyz, _S174);
        float l_0 = dot(_S178, float3(0.2125999927520752f, 0.71520000696182251f, 0.072200000286102295f));

        float3 bloom_1 = bloom_0 + _S178 * float3((max(l_0 - 0.94999998807907104f, 0.0f) / max(l_0, 9.9999997473787516e-05f)))  * float3(0.25f) ;

#line 859
        i_2 = i_2 + int(1);

#line 859
        bloom_0 = bloom_1;

#line 859
    }

#line 866
    float3 hdr_0 = _S175 + bloom_0 * float3(0.34000000357627869f) ;

#line 874
    float2 _S179 = float2(_S170);

#line 874
    float2 _S180 = float2(0.5f) ;
    float2 d_2 = (_S179 + _S180) / float2(float(w_0), float(h_2)) - _S180;

#line 881
    (&kernelContext_5)->entryPointParams_g_ldr_out_0.write(float4(saturate(pow(max(aces_filmic_tonemap_0(hdr_0 * mix(float3(0.92000001668930054f, 0.97000002861022949f, 1.0700000524520874f), float3(1.059999942779541f, 1.0099999904632568f, 0.93000000715255737f), float3(smoothstep(0.18000000715255737f, 1.3500000238418579f, dot(hdr_0, float3(0.2125999927520752f, 0.71520000696182251f, 0.072200000286102295f)))) ) * float3((1.0f - saturate(dot(d_2, d_2) * 0.47999998927116394f) * 0.14000000059604645f)) ), float3(0.0f) ), float3(0.45454543828964233f, 0.45454543828964233f, 0.45454543828964233f)) + float3(((fract(sin(dot(_S179, float2(12.989800453186035f, 78.233001708984375f))) * 43758.546875f) - 0.5f) / 255.0f)) ), 1.0f),_S170);
    return;
}

