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
            

#line 88 "shaders/metal_hw_raytrace.slang"
float3 transform_normal_cofactor_0(matrix<float,int(4),int(4)>  m_0, float3 n_0)
{

#line 89
    matrix<float,int(3),int(3)>  _S1 = matrix<float,int(3),int(3)> (m_0[int(0)].xyz, m_0[int(1)].xyz, m_0[int(2)].xyz);



    float3 c0_0 = cross(_S1[int(1)], _S1[int(2)]);
    float3 c1_0 = cross(_S1[int(2)], _S1[int(0)]);
    float3 c2_0 = cross(_S1[int(0)], _S1[int(1)]);
    float det_0 = dot(_S1[int(0)], c0_0);

#line 96
    float3 out_n_0;

    if((abs(det_0)) > 1.00000001335143196e-10f)
    {

#line 98
        float3 _S2 = float3(dot(c0_0, n_0), dot(c1_0, n_0), dot(c2_0, n_0));

#line 98
        float _S3;

#line 98
        if(det_0 >= 0.0f)
        {

#line 98
            _S3 = 1.0f;

#line 98
        }
        else
        {

#line 98
            _S3 = -1.0f;

#line 98
        }

#line 98
        out_n_0 = _S2 * float3(_S3) ;

#line 98
    }
    else
    {

#line 98
        out_n_0 = (((n_0) * (_S1)));

#line 98
    }

    float len_sq_0 = dot(out_n_0, out_n_0);
    if(len_sq_0 > 9.999999960041972e-13f)
    {

#line 101
        out_n_0 = out_n_0 * float3(rsqrt(len_sq_0)) ;

#line 101
    }
    else
    {

#line 101
        out_n_0 = float3(0.0f, 1.0f, 0.0f);

#line 101
    }

#line 101
    return out_n_0;
}


#line 165
float tile_meters_for_material_0(uint layer_0)
{

#line 166
    if(layer_0 == 0U)
    {

#line 166
        return 3.2000000476837158f;
    }

#line 167
    if(layer_0 == 1U)
    {

#line 167
        return 2.4000000953674316f;
    }

#line 168
    if(layer_0 == 2U)
    {

#line 168
        return 2.2000000476837158f;
    }

#line 169
    if(layer_0 == 3U)
    {

#line 169
        return 2.5999999046325684f;
    }

#line 170
    if(layer_0 == 6U)
    {

#line 170
        return 1.1000000238418579f;
    }

#line 171
    if(layer_0 == 8U)
    {

#line 171
        return 2.2000000476837158f;
    }

#line 172
    if(layer_0 == 9U)
    {

#line 172
        return 2.4000000953674316f;
    }

#line 173
    return 2.0f;
}

float2 compute_box_uv_scale_0(matrix<float,int(4),int(4)>  model_0, float3 local_n_0, float mr_z_0, float mat_id_0)
{

#line 177
    if(mr_z_0 >= 0.0f)
    {

#line 178
        return float2(1.0f, 1.0f);
    }
    matrix<float,int(3),int(3)>  _S4 = matrix<float,int(3),int(3)> (model_0[int(0)].xyz, model_0[int(1)].xyz, model_0[int(2)].xyz);
    float sx_0 = length((((float3(1.0f, 0.0f, 0.0f)) * (_S4))));
    float sy_0 = length((((float3(0.0f, 1.0f, 0.0f)) * (_S4))));
    float sz_0 = length((((float3(0.0f, 0.0f, 1.0f)) * (_S4))));
    float3 an_0 = abs(local_n_0);
    float _S5 = an_0.y;

#line 185
    float _S6 = an_0.x;

#line 185
    bool _S7;

#line 185
    if(_S5 > _S6)
    {

#line 185
        _S7 = _S5 > (an_0.z);

#line 185
    }
    else
    {

#line 185
        _S7 = false;

#line 185
    }

#line 185
    float2 dims_0;

#line 185
    if(_S7)
    {

#line 185
        dims_0 = float2(sx_0, sz_0);

#line 185
    }
    else
    {

#line 186
        if((an_0.z) > _S6)
        {

#line 186
            dims_0 = float2(sx_0, sy_0);

#line 186
        }
        else
        {

#line 186
            dims_0 = float2(sz_0, sy_0);

#line 186
        }

#line 185
    }



    return max(dims_0 / float2(tile_meters_for_material_0(uint(max(mat_id_0, 0.0f) + 0.5f))) , float2(0.25f, 0.25f));
}


#line 104
float3 perturb_normal_from_map_0(float3 base_n_0, float3 wp0_0, float3 wp1_0, float3 wp2_0, float2 uv0_0, float2 uv1_0, float2 uv2_0, float3 tn_0)
{

#line 114
    float2 _S8 = tn_0.xy;

#line 114
    if((dot(_S8, _S8)) < 9.9999997473787516e-06f)
    {

#line 115
        return base_n_0;
    }
    float3 e1_0 = wp1_0 - wp0_0;
    float3 e2_0 = wp2_0 - wp0_0;
    float2 d1_0 = uv1_0 - uv0_0;
    float2 d2_0 = uv2_0 - uv0_0;
    float _S9 = d2_0.y;

#line 121
    float _S10 = d1_0.y;

#line 121
    float det_1 = d1_0.x * _S9 - _S10 * d2_0.x;
    if((abs(det_1)) < 9.99999993922529029e-09f)
    {

#line 123
        return base_n_0;
    }

    float3 t_0 = (e1_0 * float3(_S9)  - e2_0 * float3(_S10) ) * float3((1.0f / det_1)) ;
    float3 t_1 = t_0 - base_n_0 * float3(dot(base_n_0, t_0)) ;
    float t_len_0 = length(t_1);
    if(t_len_0 < 9.99999997475242708e-07f)
    {

#line 130
        return base_n_0;
    }
    float3 t_2 = t_1 / float3(t_len_0) ;
    float3 _S11 = cross(base_n_0, t_2);

#line 133
    float _S12;

#line 133
    if(det_1 >= 0.0f)
    {

#line 133
        _S12 = 1.0f;

#line 133
    }
    else
    {

#line 133
        _S12 = -1.0f;

#line 133
    }
    return normalize(t_2 * float3(tn_0.x)  + _S11 * float3(_S12)  * float3(tn_0.y)  + base_n_0 * float3(max(tn_0.z, 0.10000000149011612f)) );
}


#line 47
uint pcg_hash_0(uint v_0)
{

#line 48
    uint state_0 = v_0 * 747796405U + 2891336453U;
    uint word_0 = ((state_0 >> ((state_0 >> 28U) + 4U)) ^ state_0) * 277803737U;
    return (word_0 >> 22U) ^ word_0;
}

float2 spatio_temporal_rand2_0(uint2 px_0, uint frame_idx_0, uint salt_0)
{

#line 54
    uint h_0 = pcg_hash_0(((px_0.x * 1973U) ^ (px_0.y * 9277U)) ^ (salt_0 * 26699U + 1013904223U));

    float f_0 = float(frame_idx_0);
    return fract(float2(float(h_0 & 65535U), float((h_0 >> 16U) & 65535U)) / float2(6.5536e+04f)  + float2(f_0 * 0.75487768650054932f, f_0 * 0.56984031200408936f));
}

void build_onb_0(float3 n_1, float3 thread* t_3, float3 thread* b_0)
{

#line 60
    float3 up_0;
    if((abs(n_1.y)) < 0.99900001287460327f)
    {

#line 61
        up_0 = float3(0.0f, 1.0f, 0.0f);

#line 61
    }
    else
    {

#line 61
        up_0 = float3(1.0f, 0.0f, 0.0f);

#line 61
    }
    float3 _S13 = normalize(cross(up_0, n_1));

#line 62
    *t_3 = _S13;
    *b_0 = cross(n_1, _S13);
    return;
}


#line 77
float3 sample_cone_direction_0(float3 axis_0, float half_angle_rad_0, float2 u_0)
{

#line 78
    if(half_angle_rad_0 <= 9.9999997473787516e-06f)
    {

#line 79
        return axis_0;
    }
    float r_0 = sqrt(clamp(u_0.x, 0.0f, 1.0f)) * half_angle_rad_0;
    float phi_0 = 6.2831854820251465f * u_0.y;
    thread float3 t_4;

#line 83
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


#line 298 "shaders/metal_hw_raytrace.slang"
bool trace_shadow_occluded_0(metal::raytracing::acceleration_structure<metal::raytracing::instancing> tlas_0, float3 origin_0, float3 dir_0, float max_dist_0, uint mask_0)
{

#line 305
    thread RayDesc_0 ray_0;
    (&ray_0)->Origin_0 = origin_0;
    (&ray_0)->Direction_0 = dir_0;
    (&ray_0)->TMin_0 = 0.0040000001899898052f;
    (&ray_0)->TMax_0 = max_dist_0;

    thread raytracing::intersection_query<raytracing::triangle_data, raytracing::instancing> q_0;
    (&q_0)->reset({ (ray_0.Origin_0), (ray_0.Direction_0), (ray_0.TMin_0), (ray_0.TMax_0) }, (tlas_0), (mask_0), _slang_ray_flags_to_intersection_params((5U)));
    for(;;)
    {

#line 313
        bool _S14 = ((&q_0)->next());

#line 313
        if(_S14)
        {
        }
        else
        {

#line 313
            break;
        }

#line 313
    }
    uint _S15 = (_slang_committed_intersection_type_to_uint((&q_0)->get_committed_intersection_type()));

#line 314
    return _S15 == 1U;
}


#line 148
float distribution_ggx_0(float n_dot_h_0, float roughness_0)
{

#line 149
    float a_0 = roughness_0 * roughness_0;
    float a2_0 = a_0 * a_0;
    float denom_0 = n_dot_h_0 * n_dot_h_0 * (a2_0 - 1.0f) + 1.0f;
    return a2_0 / max(3.1415927410125732f * denom_0 * denom_0, 9.9999997473787516e-06f);
}

float geometry_schlick_ggx_0(float n_dot_v_0, float roughness_1)
{

#line 156
    float r_1 = roughness_1 + 1.0f;
    float k_0 = r_1 * r_1 / 8.0f;
    return n_dot_v_0 / max(n_dot_v_0 * (1.0f - k_0) + k_0, 9.9999997473787516e-06f);
}

float3 fresnel_schlick_0(float cos_theta_0, float3 f0_0)
{

#line 162
    return f0_0 + (float3(1.0f)  - f0_0) * float3(pow(clamp(1.0f - cos_theta_0, 0.0f, 1.0f), 5.0f)) ;
}


#line 192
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


#line 317
float3 eval_ggx_light_0(const HitSurface_0 thread* surf_0, float3 view_dir_0, float3 light_dir_0, float3 radiance_0)
{

#line 317
    float3 _S16 = surf_0->normal_0;
    float _S17 = max(dot(surf_0->normal_0, light_dir_0), 0.0f);
    if(_S17 <= 0.0f)
    {

#line 320
        return float3(0.0f, 0.0f, 0.0f);
    }
    float3 h_1 = normalize(view_dir_0 + light_dir_0);
    float _S18 = max(dot(_S16, view_dir_0), 9.9999997473787516e-05f);

#line 331
    float3 f_1 = fresnel_schlick_0(max(dot(h_1, view_dir_0), 0.0f), mix(float3(0.039999999105930328f, 0.039999999105930328f, 0.039999999105930328f), surf_0->albedo_0, float3(surf_0->metallic_0) ));

#line 336
    return ((float3(1.0f)  - f_1) * float3((1.0f - surf_0->metallic_0))  * surf_0->albedo_0 * float3(0.31830987334251404f)  + float3((distribution_ggx_0(max(dot(_S16, h_1), 0.0f), surf_0->roughness_2) * (geometry_schlick_ggx_0(_S18, surf_0->roughness_2) * geometry_schlick_ggx_0(_S17, surf_0->roughness_2))))  * f_1 / float3(max(4.0f * _S18 * _S17, 9.9999997473787516e-05f)) ) * radiance_0 * float3(_S17) ;
}


#line 66
float3 sample_cosine_hemisphere_0(float3 n_2, float2 u_1)
{

#line 67
    float _S19 = u_1.x;

#line 67
    float r_2 = sqrt(clamp(_S19, 0.0f, 1.0f));
    float phi_1 = 6.2831854820251465f * u_1.y;
    float x_0 = r_2 * cos(phi_1);
    float y_0 = r_2 * sin(phi_1);
    float z_0 = sqrt(max(0.0f, 1.0f - _S19));
    thread float3 t_5;

#line 72
    thread float3 b_2;
    build_onb_0(n_2, &t_5, &b_2);
    return normalize(t_5 * float3(x_0)  + b_2 * float3(y_0)  + n_2 * float3(z_0) );
}


#line 3023 "core.meta.slang"
struct _MatrixStorage_float4x4_ColMajornatural_0
{
    array<float4, int(4)> data_0;
};


#line 19 "shaders/metal_hw_raytrace.slang"
struct PointLightGpu_0
{
    float4 pos_radius_0;
    float4 color_intensity_0;
};


#line 24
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


#line 24
struct VertexData_natural_0
{
    packed_float4 pos_u_0;
    packed_float4 norm_v_0;
};


#line 24
struct _MatrixStorage_float4x4_ColMajornatural_1
{
    array<packed_float4, int(4)> data_1;
};


#line 24
struct RtInstanceData_natural_0
{
    _MatrixStorage_float4x4_ColMajornatural_1 model_1;
    packed_float4 base_color_0;
    packed_float4 metallic_roughness_mat_id_0;
    packed_uint4 mesh_meta_0;
};


#line 648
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
    texture2d<float, access::sample> entryPointParams_g_hdr_in_0;
    texture2d<float, access::write> entryPointParams_g_ldr_out_0;
};


#line 648
float3 eval_sky_radiance_0(float3 _S20, KernelContext_0 thread* kernelContext_0)
{

#line 138
    float t_6 = clamp(0.5f * _S20.y + 0.5f, 0.0f, 1.0f);
    bool _S21 = (kernelContext_0->entryPointParams_g_frame_0->fog_color_density_0.w) > 0.0f;

#line 139
    float3 horizon_0;

#line 139
    if(_S21)
    {

#line 139
        horizon_0 = kernelContext_0->entryPointParams_g_frame_0->sky_horizon_wetness_0.xyz;

#line 139
    }
    else
    {

#line 139
        horizon_0 = float3(0.064999997615814209f, 0.085000000894069672f, 0.13500000536441803f);

#line 139
    }

#line 139
    float3 zenith_0;
    if(_S21)
    {

#line 140
        zenith_0 = kernelContext_0->entryPointParams_g_frame_0->sky_zenith_exposure_0.xyz;

#line 140
    }
    else
    {

#line 140
        zenith_0 = float3(0.23999999463558197f, 0.34000000357627869f, 0.54000002145767212f);

#line 140
    }

#line 145
    return (mix(horizon_0, zenith_0, float3(pow(t_6, 0.75f)) ) + kernelContext_0->entryPointParams_g_frame_0->sun_color_ambient_0.xyz * float3(pow(max(dot(_S20, normalize(kernelContext_0->entryPointParams_g_frame_0->sun_dir_intensity_0.xyz)), 0.0f), 48.0f))  * float3(0.64999997615814209f) ) * float3(max(kernelContext_0->entryPointParams_g_frame_0->sun_color_ambient_0.w, 0.0f)) ;
}


#line 145
HitSurface_0 unpack_triangle_hit_0(const VertexData_natural_0 device* _S22, const RtInstanceData_natural_0 device* _S23, texture2d_array<float, access::sample> _S24, texture2d_array<float, access::sample> _S25, texture2d_array<float, access::sample> _S26, sampler _S27, uint _S28, uint _S29, float2 _S30, float3 _S31, float3 _S32, float _S33, KernelContext_0 thread* kernelContext_1)
{

#line 219
    RtInstanceData_natural_0 inst_0 = _S23[_S28];
    uint vbase_0 = (uint4(inst_0.mesh_meta_0) ).x + _S29 * 3U;
    VertexData_natural_0 v0_0 = _S22[vbase_0];
    VertexData_natural_0 v1_0 = _S22[vbase_0 + 1U];
    VertexData_natural_0 v2_0 = _S22[vbase_0 + 2U];

    float _S34 = _S30.x;

#line 225
    float _S35 = _S30.y;

#line 225
    float w0_0 = 1.0f - _S34 - _S35;

#line 225
    matrix<float,int(4),int(4)>  _S36 = matrix<float,int(4),int(4)> (inst_0.model_1.data_1[int(0)][int(0)], inst_0.model_1.data_1[int(1)][int(0)], inst_0.model_1.data_1[int(2)][int(0)], inst_0.model_1.data_1[int(3)][int(0)], inst_0.model_1.data_1[int(0)][int(1)], inst_0.model_1.data_1[int(1)][int(1)], inst_0.model_1.data_1[int(2)][int(1)], inst_0.model_1.data_1[int(3)][int(1)], inst_0.model_1.data_1[int(0)][int(2)], inst_0.model_1.data_1[int(1)][int(2)], inst_0.model_1.data_1[int(2)][int(2)], inst_0.model_1.data_1[int(3)][int(2)], inst_0.model_1.data_1[int(0)][int(3)], inst_0.model_1.data_1[int(1)][int(3)], inst_0.model_1.data_1[int(2)][int(3)], inst_0.model_1.data_1[int(3)][int(3)]);

#line 225
    float4 _S37 = float4(v0_0.pos_u_0) ;



    float3 wp0_1 = (((float4(_S37.xyz, 1.0f)) * (_S36))).xyz;

#line 229
    float4 _S38 = float4(v1_0.pos_u_0) ;
    float3 wp1_1 = (((float4(_S38.xyz, 1.0f)) * (_S36))).xyz;

#line 230
    float4 _S39 = float4(v2_0.pos_u_0) ;
    float3 wp2_1 = (((float4(_S39.xyz, 1.0f)) * (_S36))).xyz;

    float3 raw_geo_0 = cross(wp1_1 - wp0_1, wp2_1 - wp0_1);
    float n_len_0 = length(raw_geo_0);

#line 234
    float3 geo_n_0;
    if(n_len_0 > 1.00000001168609742e-07f)
    {

#line 235
        geo_n_0 = raw_geo_0 / float3(n_len_0) ;

#line 235
    }
    else
    {

#line 235
        geo_n_0 = float3(0.0f, 1.0f, 0.0f);

#line 235
    }
    float3 _S40 = - _S32;

#line 236
    if((dot(geo_n_0, _S40)) < 0.0f)
    {

#line 236
        geo_n_0 = - geo_n_0;

#line 236
    }

#line 236
    float4 _S41 = float4(v0_0.norm_v_0) ;



    float3 _S42 = _S41.xyz;

#line 240
    float4 _S43 = float4(v1_0.norm_v_0) ;

#line 240
    float4 _S44 = float4(v2_0.norm_v_0) ;

#line 240
    float3 interp_n_0 = _S42 * float3(w0_0)  + _S43.xyz * float3(_S34)  + _S44.xyz * float3(_S35) ;

#line 240
    float3 smooth_n_0;
    if((dot(interp_n_0, interp_n_0)) > 9.99999997475242708e-07f)
    {

#line 241
        smooth_n_0 = transform_normal_cofactor_0(_S36, interp_n_0);

#line 241
    }
    else
    {

#line 241
        smooth_n_0 = geo_n_0;

#line 241
    }
    if((dot(smooth_n_0, _S40)) < 0.0f)
    {

#line 242
        smooth_n_0 = - smooth_n_0;

#line 242
    }

#line 242
    float4 _S45 = float4(inst_0.metallic_roughness_mat_id_0) ;

#line 249
    float _S46 = _S45.z;
    float _S47 = _S45.w;

#line 246
    float2 uv_scale_0 = compute_box_uv_scale_0(_S36, _S42, _S46, _S47);

#line 252
    float2 uv0_1 = float2(_S37.w, _S41.w) * uv_scale_0;
    float2 uv1_1 = float2(_S38.w, _S43.w) * uv_scale_0;
    float2 uv2_1 = float2(_S39.w, _S44.w) * uv_scale_0;
    float2 uv_0 = uv0_1 * float2(w0_0)  + uv1_1 * float2(_S34)  + uv2_1 * float2(_S35) ;



    float3 uvw_0 = float3(uv_0, float(min(uint(max(_S47, 0.0f) + 0.5f), max(kernelContext_1->entryPointParams_g_frame_0->light_counts_flags_0.y, 1U) - 1U)));

    float tex_weight_0 = saturate(abs(_S46));


    float4 orm_0 = ((_S26).sample((_S27), ((uvw_0)).xy, uint(((uvw_0)).z), level((0.0f))));

    float3 raw_color_0 = (float4(inst_0.base_color_0) ).xyz;
    float3 _S48 = float3(1.0f, 1.0f, 1.0f);

#line 267
    float3 _S49 = float3(tex_weight_0) ;

#line 267
    float3 base_albedo_0 = min(raw_color_0, _S48) * mix(_S48, ((_S24).sample((_S27), ((uvw_0)).xy, uint(((uvw_0)).z), level((0.0f)))).xyz, _S49);
    float3 emissive_1 = max(raw_color_0 - _S48, float3(0.0f, 0.0f, 0.0f)) * float3(2.5f) ;

    float3 n_3 = perturb_normal_from_map_0(smooth_n_0, wp0_1, wp1_1, wp2_1, uv0_1, uv1_1, uv2_1, mix(float3(0.0f, 0.0f, 1.0f), ((_S25).sample((_S27), ((uvw_0)).xy, uint(((uvw_0)).z), level((0.0f)))).xyz * float3(2.0f)  - float3(1.0f) , _S49));

    float ao_1 = mix(1.0f, orm_0.x, tex_weight_0);
    float roughness_3 = clamp(mix(_S45.y, orm_0.y, tex_weight_0 * 0.72000002861022949f), 0.045000001788139343f, 1.0f);
    float metallic_1 = saturate(mix(_S45.x, orm_0.z, tex_weight_0 * 0.55000001192092896f));
    float _S50 = uv_0.x;

#line 275
    float _S51 = uv_0.y;


    float puddle_0 = saturate(orm_0.w * tex_weight_0 * saturate(kernelContext_1->entryPointParams_g_frame_0->sky_horizon_wetness_0.w) * (0.44999998807907104f + 0.94999998807907104f * smoothstep(0.2800000011920929f, 0.72000002861022949f, 0.5f + 0.5f * sin(_S50 * 1.1499999761581421f + sin(_S51 * 0.93000000715255737f) * 1.2999999523162842f) * cos(_S51 * 1.2699999809265137f - cos(_S50 * 0.88999998569488525f) * 1.1000000238418579f)))) * smoothstep(0.55000001192092896f, 0.85000002384185791f, n_3.y);

#line 278
    float3 n_4;

#line 278
    float3 base_albedo_1;

#line 278
    float roughness_4;
    if(puddle_0 > 0.0099999997764825821f)
    {

#line 280
        float3 base_albedo_2 = base_albedo_0 * float3(mix(1.0f, 0.51999998092651367f, puddle_0)) ;
        float _S52 = mix(roughness_3, 0.064999997615814209f, puddle_0);

#line 281
        n_4 = normalize(mix(n_3, float3(0.0f, 1.0f, 0.0f), float3((puddle_0 * 0.81999999284744263f)) ));

#line 281
        roughness_4 = _S52;

#line 281
        base_albedo_1 = base_albedo_2;

#line 279
    }
    else
    {

#line 279
        n_4 = n_3;

#line 279
        roughness_4 = roughness_3;

#line 279
        base_albedo_1 = base_albedo_0;

#line 279
    }

#line 285
    thread HitSurface_0 s_0;
    (&s_0)->world_pos_0 = _S31 + _S32 * float3(_S33) ;
    (&s_0)->normal_0 = n_4;
    (&s_0)->geo_normal_0 = geo_n_0;
    (&s_0)->albedo_0 = base_albedo_1;
    (&s_0)->emissive_0 = emissive_1;
    (&s_0)->ao_0 = ao_1;
    (&s_0)->metallic_0 = metallic_1;
    (&s_0)->roughness_2 = roughness_4;
    (&s_0)->mat_id_1 = _S47;
    return s_0;
}


#line 295
float3 eval_direct_point_lights_rt_0(metal::raytracing::acceleration_structure<metal::raytracing::instancing> _S53, const HitSurface_0 thread* _S54, float3 _S55, float3 _S56, uint _S57, KernelContext_0 thread* kernelContext_2)
{

#line 347
    uint _S58 = min(kernelContext_2->entryPointParams_g_frame_0->light_counts_flags_0.x, 16U);
    float3 _S59 = float3(0.0f, 0.0f, 0.0f);

#line 348
    uint i_0 = 0U;

#line 348
    float3 sum_0 = _S59;
    for(;;)
    {

#line 349
        if(i_0 < _S58)
        {
        }
        else
        {

#line 349
            break;
        }

#line 349
        PointLightGpu_0 _S60 = kernelContext_2->entryPointParams_g_frame_0->point_lights_0[i_0];

        float3 to_l_0 = kernelContext_2->entryPointParams_g_frame_0->point_lights_0[i_0].pos_radius_0.xyz - _S54->world_pos_0;
        float dist_sq_0 = dot(to_l_0, to_l_0);
        float _S61 = max(kernelContext_2->entryPointParams_g_frame_0->point_lights_0[i_0].pos_radius_0.w, 0.10000000149011612f);

#line 353
        bool _S62;
        if(dist_sq_0 >= (_S61 * _S61))
        {

#line 354
            _S62 = true;

#line 354
        }
        else
        {

#line 354
            _S62 = dist_sq_0 < 9.9999997473787516e-05f;

#line 354
        }

#line 354
        if(_S62)
        {

#line 355
            i_0 = i_0 + 1U;

#line 349
            continue;
        }

#line 357
        float dist_0 = sqrt(dist_sq_0);
        float3 ldir_0 = to_l_0 / float3(dist_0) ;
        if((dot(_S54->normal_0, ldir_0)) <= 0.0f)
        {

#line 360
            i_0 = i_0 + 1U;

#line 349
            continue;
        }

#line 362
        bool _S63 = trace_shadow_occluded_0(_S53, _S56, ldir_0, max(dist_0 - 0.10000000149011612f, 0.019999999552965164f), _S57);

#line 362
        if(_S63)
        {

#line 363
            i_0 = i_0 + 1U;

#line 349
            continue;
        }

#line 365
        float ratio_0 = dist_0 / _S61;

        float win_0 = saturate(1.0f - ratio_0 * ratio_0 * ratio_0 * ratio_0);

#line 367
        float3 _S64 = eval_ggx_light_0(_S54, _S55, ldir_0, _S60.color_intensity_0.xyz * float3((_S60.color_intensity_0.w * (win_0 * win_0 / (dist_sq_0 + 0.34999999403953552f)))) );

#line 367
        sum_0 = sum_0 + _S64;

#line 349
        i_0 = i_0 + 1U;

#line 349
    }

#line 371
    return sum_0;
}


#line 371
float3 eval_unshadowed_point_lights_diffuse_0(const HitSurface_0 thread* _S65, KernelContext_0 thread* kernelContext_3)
{


    uint _S66 = min(kernelContext_3->entryPointParams_g_frame_0->light_counts_flags_0.x, 16U);
    float3 _S67 = float3(0.0f, 0.0f, 0.0f);

#line 376
    uint i_1 = 0U;

#line 376
    float3 sum_1 = _S67;
    for(;;)
    {

#line 377
        if(i_1 < _S66)
        {
        }
        else
        {

#line 377
            break;
        }

#line 377
        PointLightGpu_0 _S68 = kernelContext_3->entryPointParams_g_frame_0->point_lights_0[i_1];

        float3 to_l_1 = kernelContext_3->entryPointParams_g_frame_0->point_lights_0[i_1].pos_radius_0.xyz - _S65->world_pos_0;
        float dist_sq_1 = dot(to_l_1, to_l_1);
        float _S69 = max(kernelContext_3->entryPointParams_g_frame_0->point_lights_0[i_1].pos_radius_0.w, 0.10000000149011612f);

#line 381
        bool _S70;
        if(dist_sq_1 >= (_S69 * _S69))
        {

#line 382
            _S70 = true;

#line 382
        }
        else
        {

#line 382
            _S70 = dist_sq_1 < 9.9999997473787516e-05f;

#line 382
        }

#line 382
        if(_S70)
        {

#line 383
            i_1 = i_1 + 1U;

#line 377
            continue;
        }

#line 385
        float dist_1 = sqrt(dist_sq_1);

        float _S71 = max(dot(_S65->normal_0, to_l_1 / float3(dist_1) ), 0.0f);
        if(_S71 <= 0.0f)
        {

#line 389
            i_1 = i_1 + 1U;

#line 377
            continue;
        }

#line 391
        float ratio_1 = dist_1 / _S69;

        float win_1 = saturate(1.0f - ratio_1 * ratio_1 * ratio_1 * ratio_1);

#line 393
        sum_1 = sum_1 + _S65->albedo_0 * float3(0.31830987334251404f)  * _S68.color_intensity_0.xyz * float3((_S68.color_intensity_0.w * (win_1 * win_1 / (dist_sq_1 + 0.34999999403953552f)) * _S71)) ;

#line 377
        i_1 = i_1 + 1U;

#line 377
    }

#line 397
    return sum_1;
}



[[kernel]] void cs_hw_raytrace(uint3 tid_0 [[thread_position_in_grid]], RtFrameUniforms_natural_0 constant* entryPointParams_g_frame_1 [[buffer(0)]], metal::raytracing::acceleration_structure<metal::raytracing::instancing> entryPointParams_g_tlas_1 [[buffer(1)]], const VertexData_natural_0 device* entryPointParams_g_vertices_1 [[buffer(2)]], const RtInstanceData_natural_0 device* entryPointParams_g_instances_1 [[buffer(3)]], texture2d_array<float, access::sample> entryPointParams_g_albedo_array_1 [[texture(0)]], sampler entryPointParams_g_linear_sampler_1 [[sampler(0)]], texture2d<float, access::write> entryPointParams_g_out_noisy_radiance_1 [[texture(1)]], texture2d<float, access::write> entryPointParams_g_out_depth_1 [[texture(2)]], texture2d<float, access::write> entryPointParams_g_out_motion_1 [[texture(3)]], texture2d<float, access::write> entryPointParams_g_out_diffuse_albedo_1 [[texture(4)]], texture2d<float, access::write> entryPointParams_g_out_specular_albedo_1 [[texture(5)]], texture2d<float, access::write> entryPointParams_g_out_normal_1 [[texture(6)]], texture2d<float, access::write> entryPointParams_g_out_roughness_1 [[texture(7)]], texture2d<float, access::write> entryPointParams_g_out_spec_hit_dist_1 [[texture(8)]], texture2d<float, access::write> entryPointParams_g_out_reactive_1 [[texture(9)]], texture2d_array<float, access::sample> entryPointParams_g_normal_array_1 [[texture(10)]], texture2d_array<float, access::sample> entryPointParams_g_orm_array_1 [[texture(11)]])
{

#line 403
    thread KernelContext_0 kernelContext_4;

#line 403
    (&kernelContext_4)->entryPointParams_g_frame_0 = entryPointParams_g_frame_1;

#line 403
    (&kernelContext_4)->entryPointParams_g_tlas_0 = entryPointParams_g_tlas_1;

#line 403
    (&kernelContext_4)->entryPointParams_g_vertices_0 = entryPointParams_g_vertices_1;

#line 403
    (&kernelContext_4)->entryPointParams_g_instances_0 = entryPointParams_g_instances_1;

#line 403
    (&kernelContext_4)->entryPointParams_g_albedo_array_0 = entryPointParams_g_albedo_array_1;

#line 403
    (&kernelContext_4)->entryPointParams_g_linear_sampler_0 = entryPointParams_g_linear_sampler_1;

#line 403
    (&kernelContext_4)->entryPointParams_g_out_noisy_radiance_0 = entryPointParams_g_out_noisy_radiance_1;

#line 403
    (&kernelContext_4)->entryPointParams_g_out_depth_0 = entryPointParams_g_out_depth_1;

#line 403
    (&kernelContext_4)->entryPointParams_g_out_motion_0 = entryPointParams_g_out_motion_1;

#line 403
    (&kernelContext_4)->entryPointParams_g_out_diffuse_albedo_0 = entryPointParams_g_out_diffuse_albedo_1;

#line 403
    (&kernelContext_4)->entryPointParams_g_out_specular_albedo_0 = entryPointParams_g_out_specular_albedo_1;

#line 403
    (&kernelContext_4)->entryPointParams_g_out_normal_0 = entryPointParams_g_out_normal_1;

#line 403
    (&kernelContext_4)->entryPointParams_g_out_roughness_0 = entryPointParams_g_out_roughness_1;

#line 403
    (&kernelContext_4)->entryPointParams_g_out_spec_hit_dist_0 = entryPointParams_g_out_spec_hit_dist_1;

#line 403
    (&kernelContext_4)->entryPointParams_g_out_reactive_0 = entryPointParams_g_out_reactive_1;

#line 403
    (&kernelContext_4)->entryPointParams_g_normal_array_0 = entryPointParams_g_normal_array_1;

#line 403
    (&kernelContext_4)->entryPointParams_g_orm_array_0 = entryPointParams_g_orm_array_1;

#line 403
    uint4 _S72 = entryPointParams_g_frame_1->frame_dims_masks_0;

#line 423
    uint width_0 = entryPointParams_g_frame_1->frame_dims_masks_0.x;
    uint height_0 = entryPointParams_g_frame_1->frame_dims_masks_0.y;

#line 424
    bool _S73;
    if((tid_0.x) >= width_0)
    {

#line 425
        _S73 = true;

#line 425
    }
    else
    {

#line 425
        _S73 = (tid_0.y) >= height_0;

#line 425
    }

#line 425
    if(_S73)
    {

#line 426
        return;
    }

    uint frame_idx_1 = _S72.z;
    uint _S74 = _S72.w;

#line 430
    uint primary_mask_0 = _S74 & 255U;
    uint shadow_gi_mask_0 = (_S74 >> 8U) & 255U;
    float _S75 = max((&kernelContext_4)->entryPointParams_g_frame_0->camera_pos_rel_0.w, 200.0f);
    float _S76 = max((&kernelContext_4)->entryPointParams_g_frame_0->sky_zenith_exposure_0.w, 0.0099999997764825821f);

#line 433
    float4 _S77 = (&kernelContext_4)->entryPointParams_g_frame_0->rt_params_0;


    uint2 _S78 = tid_0.xy;

#line 436
    float2 _S79 = float2(_S78) + float2(0.5f) ;
    float2 _S80 = float2(float(width_0), float(height_0));

#line 437
    float2 uv_1 = (_S79 + (&kernelContext_4)->entryPointParams_g_frame_0->rt_params_0.zw) / _S80;
    float2 ndc_0 = float2(uv_1.x * 2.0f - 1.0f, 1.0f - uv_1.y * 2.0f);

#line 438
    matrix<float,int(4),int(4)>  _S81 = matrix<float,int(4),int(4)> ((&kernelContext_4)->entryPointParams_g_frame_0->inv_view_proj_0.data_0[int(0)][int(0)], (&kernelContext_4)->entryPointParams_g_frame_0->inv_view_proj_0.data_0[int(1)][int(0)], (&kernelContext_4)->entryPointParams_g_frame_0->inv_view_proj_0.data_0[int(2)][int(0)], (&kernelContext_4)->entryPointParams_g_frame_0->inv_view_proj_0.data_0[int(3)][int(0)], (&kernelContext_4)->entryPointParams_g_frame_0->inv_view_proj_0.data_0[int(0)][int(1)], (&kernelContext_4)->entryPointParams_g_frame_0->inv_view_proj_0.data_0[int(1)][int(1)], (&kernelContext_4)->entryPointParams_g_frame_0->inv_view_proj_0.data_0[int(2)][int(1)], (&kernelContext_4)->entryPointParams_g_frame_0->inv_view_proj_0.data_0[int(3)][int(1)], (&kernelContext_4)->entryPointParams_g_frame_0->inv_view_proj_0.data_0[int(0)][int(2)], (&kernelContext_4)->entryPointParams_g_frame_0->inv_view_proj_0.data_0[int(1)][int(2)], (&kernelContext_4)->entryPointParams_g_frame_0->inv_view_proj_0.data_0[int(2)][int(2)], (&kernelContext_4)->entryPointParams_g_frame_0->inv_view_proj_0.data_0[int(3)][int(2)], (&kernelContext_4)->entryPointParams_g_frame_0->inv_view_proj_0.data_0[int(0)][int(3)], (&kernelContext_4)->entryPointParams_g_frame_0->inv_view_proj_0.data_0[int(1)][int(3)], (&kernelContext_4)->entryPointParams_g_frame_0->inv_view_proj_0.data_0[int(2)][int(3)], (&kernelContext_4)->entryPointParams_g_frame_0->inv_view_proj_0.data_0[int(3)][int(3)]);

    float4 near_h_0 = (((float4(ndc_0, 0.0f, 1.0f)) * (_S81)));
    float4 far_h_0 = (((float4(ndc_0, 1.0f, 1.0f)) * (_S81)));



    float3 ray_origin_0 = (&kernelContext_4)->entryPointParams_g_frame_0->camera_pos_rel_0.xyz;
    float3 ray_dir_0 = normalize(far_h_0.xyz / float3(max(abs(far_h_0.w), 9.99999997475242708e-07f))  - near_h_0.xyz / float3(max(abs(near_h_0.w), 9.99999997475242708e-07f)) );

    thread RayDesc_0 primary_ray_0;
    (&primary_ray_0)->Origin_0 = ray_origin_0;
    (&primary_ray_0)->Direction_0 = ray_dir_0;
    (&primary_ray_0)->TMin_0 = 0.0099999997764825821f;
    (&primary_ray_0)->TMax_0 = _S75;

    thread raytracing::intersection_query<raytracing::triangle_data, raytracing::instancing> q_primary_0;
    (&q_primary_0)->reset({ (primary_ray_0.Origin_0), (primary_ray_0.Direction_0), (primary_ray_0.TMin_0), (primary_ray_0.TMax_0) }, ((&kernelContext_4)->entryPointParams_g_tlas_0), (primary_mask_0), _slang_ray_flags_to_intersection_params((1U)));
    for(;;)
    {

#line 456
        bool _S82 = ((&q_primary_0)->next());

#line 456
        if(_S82)
        {
        }
        else
        {

#line 456
            break;
        }

#line 456
    }

    uint _S83 = (_slang_committed_intersection_type_to_uint((&q_primary_0)->get_committed_intersection_type()));

#line 458
    if(_S83 != 1U)
    {

#line 458
        float3 _S84 = eval_sky_radiance_0(ray_dir_0, &kernelContext_4);

        (&kernelContext_4)->entryPointParams_g_out_noisy_radiance_0.write(float4(_S84 * float3(_S76) , 1.0f),_S78);

#line 460
        float4 _S85 = float4(1.0f, int(0), int(0), int(0));
        (&kernelContext_4)->entryPointParams_g_out_depth_0.write(_S85,_S78);
        (&kernelContext_4)->entryPointParams_g_out_motion_0.write(float4(0.0f, 0.0f, int(0), int(0)),_S78);
        float4 _S86 = float4(0.0f, 0.0f, 0.0f, 1.0f);

#line 463
        (&kernelContext_4)->entryPointParams_g_out_diffuse_albedo_0.write(_S86,_S78);
        (&kernelContext_4)->entryPointParams_g_out_specular_albedo_0.write(_S86,_S78);
        (&kernelContext_4)->entryPointParams_g_out_normal_0.write(float4(0.0f, 1.0f, 0.0f, 1.0f),_S78);
        (&kernelContext_4)->entryPointParams_g_out_roughness_0.write(_S85,_S78);

#line 466
        float4 _S87 = float4(0.0f, int(0), int(0), int(0));
        (&kernelContext_4)->entryPointParams_g_out_spec_hit_dist_0.write(_S87,_S78);
        (&kernelContext_4)->entryPointParams_g_out_reactive_0.write(_S87,_S78);
        return;
    }

#line 480
    uint _S88 = ((&q_primary_0)->get_committed_instance_id());
    uint _S89 = ((&q_primary_0)->get_committed_primitive_id());
    float2 _S90 = ((&q_primary_0)->get_committed_triangle_barycentric_coord());


    float _S91 = ((&q_primary_0)->get_committed_distance());

#line 485
    HitSurface_0 _S92 = unpack_triangle_hit_0((&kernelContext_4)->entryPointParams_g_vertices_0, (&kernelContext_4)->entryPointParams_g_instances_0, (&kernelContext_4)->entryPointParams_g_albedo_array_0, (&kernelContext_4)->entryPointParams_g_normal_array_0, (&kernelContext_4)->entryPointParams_g_orm_array_0, (&kernelContext_4)->entryPointParams_g_linear_sampler_0, _S88, _S89, _S90, ray_origin_0, ray_dir_0, _S91, &kernelContext_4);


    float3 view_dir_1 = - ray_dir_0;

#line 488
    float3 _S93 = float3(0.012000000104308128f) ;
    float3 bias_origin_0 = _S92.world_pos_0 + _S92.geo_normal_0 * _S93;
    float3 sun_dir_0 = normalize((&kernelContext_4)->entryPointParams_g_frame_0->sun_dir_intensity_0.xyz);
    float3 sun_rad_0 = (&kernelContext_4)->entryPointParams_g_frame_0->sun_color_ambient_0.xyz * float3((&kernelContext_4)->entryPointParams_g_frame_0->sun_dir_intensity_0.w) ;



    float3 jittered_sun_0 = sample_cone_direction_0(sun_dir_0, _S77.x, spatio_temporal_rand2_0(_S78, frame_idx_1, 1U));
    float3 _S94 = float3(0.0f, 0.0f, 0.0f);

#line 496
    float3 direct_radiance_0;
    if((dot(_S92.normal_0, jittered_sun_0)) > 0.0f)
    {

#line 498
        bool _S95 = trace_shadow_occluded_0((&kernelContext_4)->entryPointParams_g_tlas_0, bias_origin_0, jittered_sun_0, _S75, shadow_gi_mask_0);

#line 498
        if(!_S95)
        {

#line 498
            thread HitSurface_0 _S96 = _S92;

#line 498
            float3 _S97 = eval_ggx_light_0(&_S96, view_dir_1, jittered_sun_0, sun_rad_0);

#line 498
            direct_radiance_0 = _S97;

#line 498
        }
        else
        {

#line 498
            direct_radiance_0 = _S94;

#line 498
        }

#line 497
    }
    else
    {

#line 497
        direct_radiance_0 = _S94;

#line 497
    }

#line 497
    thread HitSurface_0 _S98 = _S92;

#line 497
    float3 _S99 = eval_direct_point_lights_rt_0((&kernelContext_4)->entryPointParams_g_tlas_0, &_S98, view_dir_1, bias_origin_0, shadow_gi_mask_0, &kernelContext_4);

#line 502
    float3 direct_radiance_1 = direct_radiance_0 + _S99;



    float3 gi_dir_0 = sample_cosine_hemisphere_0(_S92.normal_0, spatio_temporal_rand2_0(_S78, frame_idx_1, 2U));
    thread RayDesc_0 gi_ray_0;
    (&gi_ray_0)->Origin_0 = bias_origin_0;
    (&gi_ray_0)->Direction_0 = gi_dir_0;
    (&gi_ray_0)->TMin_0 = 0.0040000001899898052f;
    (&gi_ray_0)->TMax_0 = _S75;

    thread raytracing::intersection_query<raytracing::triangle_data, raytracing::instancing> q_gi_0;
    (&q_gi_0)->reset({ (gi_ray_0.Origin_0), (gi_ray_0.Direction_0), (gi_ray_0.TMin_0), (gi_ray_0.TMax_0) }, ((&kernelContext_4)->entryPointParams_g_tlas_0), (shadow_gi_mask_0), _slang_ray_flags_to_intersection_params((1U)));
    for(;;)
    {

#line 515
        bool _S100 = ((&q_gi_0)->next());

#line 515
        if(_S100)
        {
        }
        else
        {

#line 515
            break;
        }

#line 515
    }


    uint _S101 = (_slang_committed_intersection_type_to_uint((&q_gi_0)->get_committed_intersection_type()));

#line 518
    float3 indirect_incoming_0;

#line 518
    if(_S101 == 1U)
    {

#line 527
        uint _S102 = ((&q_gi_0)->get_committed_instance_id());
        uint _S103 = ((&q_gi_0)->get_committed_primitive_id());
        float2 _S104 = ((&q_gi_0)->get_committed_triangle_barycentric_coord());


        float _S105 = ((&q_gi_0)->get_committed_distance());

#line 532
        HitSurface_0 _S106 = unpack_triangle_hit_0((&kernelContext_4)->entryPointParams_g_vertices_0, (&kernelContext_4)->entryPointParams_g_instances_0, (&kernelContext_4)->entryPointParams_g_albedo_array_0, (&kernelContext_4)->entryPointParams_g_normal_array_0, (&kernelContext_4)->entryPointParams_g_orm_array_0, (&kernelContext_4)->entryPointParams_g_linear_sampler_0, _S102, _S103, _S104, bias_origin_0, gi_dir_0, _S105, &kernelContext_4);


        float _S107 = max(dot(_S106.normal_0, sun_dir_0), 0.0f);
        if(_S107 > 0.0f)
        {

#line 536
            bool _S108 = trace_shadow_occluded_0((&kernelContext_4)->entryPointParams_g_tlas_0, _S106.world_pos_0 + _S106.geo_normal_0 * _S93, sun_dir_0, _S75, shadow_gi_mask_0);

#line 536
            _S73 = !_S108;

#line 536
        }
        else
        {

#line 536
            _S73 = false;

#line 536
        }

#line 536
        if(_S73)
        {

#line 536
            indirect_incoming_0 = _S106.albedo_0 * float3(0.31830987334251404f)  * sun_rad_0 * float3(_S107) ;

#line 536
        }
        else
        {

#line 536
            indirect_incoming_0 = _S94;

#line 536
        }

#line 536
        thread HitSurface_0 _S109 = _S106;

#line 536
        float3 _S110 = eval_unshadowed_point_lights_diffuse_0(&_S109, &kernelContext_4);

#line 536
        indirect_incoming_0 = _S106.emissive_0 + (indirect_incoming_0 + _S110);

#line 518
    }
    else
    {

#line 518
        float3 _S111 = eval_sky_radiance_0(gi_dir_0, &kernelContext_4);

#line 518
        indirect_incoming_0 = _S111;

#line 518
    }

#line 545
    float3 diff_albedo_0 = _S92.albedo_0 * float3((1.0f - _S92.metallic_0)) ;
    float3 spec_f0_0 = mix(float3(0.039999999105930328f, 0.039999999105930328f, 0.039999999105930328f), _S92.albedo_0, float3(_S92.metallic_0) );

#line 546
    float3 _S112 = float3(_S77.y) ;
    float3 gi_radiance_0 = diff_albedo_0 * indirect_incoming_0 * _S112 * float3(_S92.ao_0) ;

#line 547
    float _S113 = _S92.roughness_2;

#line 552
    float3 spec_dir_0 = sample_cone_direction_0(reflect(ray_dir_0, _S92.normal_0), _S113 * _S113 * 0.44999998807907104f, spatio_temporal_rand2_0(_S78, frame_idx_1, 3U));

#line 552
    float3 spec_dir_1;
    if((dot(spec_dir_0, _S92.normal_0)) <= 0.0f)
    {

#line 553
        spec_dir_1 = _S92.normal_0;

#line 553
    }
    else
    {

#line 553
        spec_dir_1 = spec_dir_0;

#line 553
    }



    thread RayDesc_0 spec_ray_0;
    (&spec_ray_0)->Origin_0 = bias_origin_0;
    (&spec_ray_0)->Direction_0 = spec_dir_1;
    (&spec_ray_0)->TMin_0 = 0.0040000001899898052f;
    (&spec_ray_0)->TMax_0 = _S75;

    thread raytracing::intersection_query<raytracing::triangle_data, raytracing::instancing> q_spec_0;
    (&q_spec_0)->reset({ (spec_ray_0.Origin_0), (spec_ray_0.Direction_0), (spec_ray_0.TMin_0), (spec_ray_0.TMax_0) }, ((&kernelContext_4)->entryPointParams_g_tlas_0), (shadow_gi_mask_0), _slang_ray_flags_to_intersection_params((1U)));
    for(;;)
    {

#line 565
        bool _S114 = ((&q_spec_0)->next());

#line 565
        if(_S114)
        {
        }
        else
        {

#line 565
            break;
        }

#line 565
    }



    uint _S115 = (_slang_committed_intersection_type_to_uint((&q_spec_0)->get_committed_intersection_type()));

#line 569
    float3 spec_incoming_0;

#line 569
    float spec_hit_dist_0;

#line 569
    if(_S115 == 1U)
    {

#line 570
        float spec_hit_dist_1 = ((&q_spec_0)->get_committed_distance());

#line 579
        uint _S116 = ((&q_spec_0)->get_committed_instance_id());
        uint _S117 = ((&q_spec_0)->get_committed_primitive_id());
        float2 _S118 = ((&q_spec_0)->get_committed_triangle_barycentric_coord());

#line 581
        HitSurface_0 _S119 = unpack_triangle_hit_0((&kernelContext_4)->entryPointParams_g_vertices_0, (&kernelContext_4)->entryPointParams_g_instances_0, (&kernelContext_4)->entryPointParams_g_albedo_array_0, (&kernelContext_4)->entryPointParams_g_normal_array_0, (&kernelContext_4)->entryPointParams_g_orm_array_0, (&kernelContext_4)->entryPointParams_g_linear_sampler_0, _S116, _S117, _S118, bias_origin_0, spec_dir_1, spec_hit_dist_1, &kernelContext_4);

#line 586
        float _S120 = max(dot(_S119.normal_0, sun_dir_0), 0.0f);

        if(_S120 > 0.0f)
        {

#line 588
            bool _S121 = trace_shadow_occluded_0((&kernelContext_4)->entryPointParams_g_tlas_0, _S119.world_pos_0 + _S119.geo_normal_0 * _S93, sun_dir_0, _S75, shadow_gi_mask_0);

#line 588
            _S73 = !_S121;

#line 588
        }
        else
        {

#line 588
            _S73 = false;

#line 588
        }

#line 588
        if(_S73)
        {

#line 588
            spec_incoming_0 = _S119.albedo_0 * float3(0.31830987334251404f)  * sun_rad_0 * float3(_S120) ;

#line 588
        }
        else
        {

#line 588
            spec_incoming_0 = _S94;

#line 588
        }

#line 588
        thread HitSurface_0 _S122 = _S119;

#line 588
        float3 _S123 = eval_unshadowed_point_lights_diffuse_0(&_S122, &kernelContext_4);

#line 588
        spec_incoming_0 = _S119.emissive_0 + (spec_incoming_0 + _S123);

#line 588
        spec_hit_dist_0 = spec_hit_dist_1;

#line 569
    }
    else
    {

#line 569
        float3 _S124 = eval_sky_radiance_0(spec_dir_1, &kernelContext_4);

#line 569
        spec_incoming_0 = _S124;

#line 569
        spec_hit_dist_0 = 0.0f;

#line 569
    }

#line 601
    float3 total_radiance_0 = _S92.emissive_0 + direct_radiance_1 + gi_radiance_0 + fresnel_schlick_0(max(dot(_S92.normal_0, view_dir_1), 9.9999997473787516e-05f), spec_f0_0) * spec_incoming_0 * float3((1.0f - _S92.roughness_2 * 0.72000002861022949f))  * _S112;

#line 601
    float4 _S125 = (&kernelContext_4)->entryPointParams_g_frame_0->fog_color_density_0;


    float _S126 = max((&kernelContext_4)->entryPointParams_g_frame_0->fog_color_density_0.w, 0.0f);

#line 604
    float3 total_radiance_1;
    if(_S126 > 0.0f)
    {

#line 605
        total_radiance_1 = mix(total_radiance_0, _S125.xyz, float3(saturate((1.0f - exp(- length(_S92.world_pos_0 - ray_origin_0) * _S126 * (0.55000001192092896f + 0.44999998807907104f * exp(- max(_S92.world_pos_0.y, 0.0f) * 0.14000000059604645f)))) * 0.85000002384185791f)) );

#line 605
    }
    else
    {

#line 605
        total_radiance_1 = total_radiance_0;

#line 605
    }

#line 613
    float4 _S127 = float4(_S92.world_pos_0, 1.0f);

#line 613
    float4 curr_clip_0 = (((_S127) * (matrix<float,int(4),int(4)> ((&kernelContext_4)->entryPointParams_g_frame_0->view_proj_0.data_0[int(0)][int(0)], (&kernelContext_4)->entryPointParams_g_frame_0->view_proj_0.data_0[int(1)][int(0)], (&kernelContext_4)->entryPointParams_g_frame_0->view_proj_0.data_0[int(2)][int(0)], (&kernelContext_4)->entryPointParams_g_frame_0->view_proj_0.data_0[int(3)][int(0)], (&kernelContext_4)->entryPointParams_g_frame_0->view_proj_0.data_0[int(0)][int(1)], (&kernelContext_4)->entryPointParams_g_frame_0->view_proj_0.data_0[int(1)][int(1)], (&kernelContext_4)->entryPointParams_g_frame_0->view_proj_0.data_0[int(2)][int(1)], (&kernelContext_4)->entryPointParams_g_frame_0->view_proj_0.data_0[int(3)][int(1)], (&kernelContext_4)->entryPointParams_g_frame_0->view_proj_0.data_0[int(0)][int(2)], (&kernelContext_4)->entryPointParams_g_frame_0->view_proj_0.data_0[int(1)][int(2)], (&kernelContext_4)->entryPointParams_g_frame_0->view_proj_0.data_0[int(2)][int(2)], (&kernelContext_4)->entryPointParams_g_frame_0->view_proj_0.data_0[int(3)][int(2)], (&kernelContext_4)->entryPointParams_g_frame_0->view_proj_0.data_0[int(0)][int(3)], (&kernelContext_4)->entryPointParams_g_frame_0->view_proj_0.data_0[int(1)][int(3)], (&kernelContext_4)->entryPointParams_g_frame_0->view_proj_0.data_0[int(2)][int(3)], (&kernelContext_4)->entryPointParams_g_frame_0->view_proj_0.data_0[int(3)][int(3)]))));
    float ndc_depth_0 = clamp(curr_clip_0.z / max(curr_clip_0.w, 9.99999997475242708e-07f), 0.0f, 1.0f);

    float4 prev_clip_0 = (((_S127) * (matrix<float,int(4),int(4)> ((&kernelContext_4)->entryPointParams_g_frame_0->prev_view_proj_0.data_0[int(0)][int(0)], (&kernelContext_4)->entryPointParams_g_frame_0->prev_view_proj_0.data_0[int(1)][int(0)], (&kernelContext_4)->entryPointParams_g_frame_0->prev_view_proj_0.data_0[int(2)][int(0)], (&kernelContext_4)->entryPointParams_g_frame_0->prev_view_proj_0.data_0[int(3)][int(0)], (&kernelContext_4)->entryPointParams_g_frame_0->prev_view_proj_0.data_0[int(0)][int(1)], (&kernelContext_4)->entryPointParams_g_frame_0->prev_view_proj_0.data_0[int(1)][int(1)], (&kernelContext_4)->entryPointParams_g_frame_0->prev_view_proj_0.data_0[int(2)][int(1)], (&kernelContext_4)->entryPointParams_g_frame_0->prev_view_proj_0.data_0[int(3)][int(1)], (&kernelContext_4)->entryPointParams_g_frame_0->prev_view_proj_0.data_0[int(0)][int(2)], (&kernelContext_4)->entryPointParams_g_frame_0->prev_view_proj_0.data_0[int(1)][int(2)], (&kernelContext_4)->entryPointParams_g_frame_0->prev_view_proj_0.data_0[int(2)][int(2)], (&kernelContext_4)->entryPointParams_g_frame_0->prev_view_proj_0.data_0[int(3)][int(2)], (&kernelContext_4)->entryPointParams_g_frame_0->prev_view_proj_0.data_0[int(0)][int(3)], (&kernelContext_4)->entryPointParams_g_frame_0->prev_view_proj_0.data_0[int(1)][int(3)], (&kernelContext_4)->entryPointParams_g_frame_0->prev_view_proj_0.data_0[int(2)][int(3)], (&kernelContext_4)->entryPointParams_g_frame_0->prev_view_proj_0.data_0[int(3)][int(3)]))));
    float2 prev_ndc_0 = prev_clip_0.xy / float2(max(abs(prev_clip_0.w), 9.99999997475242708e-07f)) ;



    float2 motion_px_0 = float2(prev_ndc_0.x * 0.5f + 0.5f, 0.5f - prev_ndc_0.y * 0.5f) * _S80 - _S79;


    float reactive_0 = clamp(dot(_S92.emissive_0, float3(0.2125999927520752f, 0.71520000696182251f, 0.072200000286102295f)) * 0.34999999403953552f, 0.0f, 1.0f);

    (&kernelContext_4)->entryPointParams_g_out_noisy_radiance_0.write(float4(total_radiance_1 * float3(_S76) , 1.0f),_S78);
    (&kernelContext_4)->entryPointParams_g_out_depth_0.write(float4(ndc_depth_0, int(0), int(0), int(0)),_S78);
    (&kernelContext_4)->entryPointParams_g_out_motion_0.write(float4(motion_px_0[int(0)], motion_px_0[int(1)], int(0), int(0)),_S78);
    (&kernelContext_4)->entryPointParams_g_out_diffuse_albedo_0.write(float4(diff_albedo_0, 1.0f),_S78);
    (&kernelContext_4)->entryPointParams_g_out_specular_albedo_0.write(float4(spec_f0_0, 1.0f),_S78);
    (&kernelContext_4)->entryPointParams_g_out_normal_0.write(float4(_S92.normal_0, 1.0f),_S78);
    (&kernelContext_4)->entryPointParams_g_out_roughness_0.write(float4(_S92.roughness_2, int(0), int(0), int(0)),_S78);
    (&kernelContext_4)->entryPointParams_g_out_spec_hit_dist_0.write(float4(spec_hit_dist_0, int(0), int(0), int(0)),_S78);
    (&kernelContext_4)->entryPointParams_g_out_reactive_0.write(float4(reactive_0, int(0), int(0), int(0)),_S78);
    return;
}


#line 637
float3 aces_filmic_tonemap_0(float3 x_1)
{

#line 643
    return clamp(x_1 * (float3(2.5099999904632568f)  * x_1 + float3(0.029999999329447746f) ) / (x_1 * (float3(2.4300000667572021f)  * x_1 + float3(0.5899999737739563f) ) + float3(0.14000000059604645f) ), float3(0.0f) , float3(1.0f) );
}



[[kernel]] void cs_tonemap_to_rgba8(uint3 tid_1 [[thread_position_in_grid]], texture2d<float, access::sample> entryPointParams_g_hdr_in_1 [[texture(12)]], texture2d<float, access::write> entryPointParams_g_ldr_out_1 [[texture(13)]])
{

#line 649
    thread KernelContext_0 kernelContext_5;

#line 649
    (&kernelContext_5)->entryPointParams_g_hdr_in_0 = entryPointParams_g_hdr_in_1;

#line 649
    (&kernelContext_5)->entryPointParams_g_ldr_out_0 = entryPointParams_g_ldr_out_1;



    thread uint w_0;

#line 653
    thread uint h_2;
    (*((&w_0)) = (entryPointParams_g_ldr_out_1).get_width(0)),(*((&h_2)) = (entryPointParams_g_ldr_out_1).get_height(0));

#line 654
    bool _S128;
    if((tid_1.x) >= w_0)
    {

#line 655
        _S128 = true;

#line 655
    }
    else
    {

#line 655
        _S128 = (tid_1.y) >= h_2;

#line 655
    }

#line 655
    if(_S128)
    {

#line 656
        return;
    }
    uint2 _S129 = tid_1.xy;

#line 658
    int3 _S130 = int3(int2(_S129), int(0));


    (&kernelContext_5)->entryPointParams_g_ldr_out_0.write(float4(pow(max(aces_filmic_tonemap_0(max((((&kernelContext_5)->entryPointParams_g_hdr_in_0).read(vec<uint,2>(((_S130)).xy), uint(((_S130)).z))).xyz, float3(0.0f, 0.0f, 0.0f))), float3(0.0f) ), float3(0.45454543828964233f, 0.45454543828964233f, 0.45454543828964233f)), 1.0f),_S129);
    return;
}

