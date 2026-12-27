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
            

#line 89 "shaders/metal_hw_raytrace.slang"
float3 transform_normal_cofactor_0(matrix<float,int(4),int(4)>  m_0, float3 n_0)
{

#line 90
    matrix<float,int(3),int(3)>  _S1 = matrix<float,int(3),int(3)> (m_0[int(0)].xyz, m_0[int(1)].xyz, m_0[int(2)].xyz);



    float3 c0_0 = cross(_S1[int(1)], _S1[int(2)]);
    float3 c1_0 = cross(_S1[int(2)], _S1[int(0)]);
    float3 c2_0 = cross(_S1[int(0)], _S1[int(1)]);
    float det_0 = dot(_S1[int(0)], c0_0);

#line 97
    float3 out_n_0;

    if((abs(det_0)) > 1.00000001335143196e-10f)
    {

#line 99
        float3 _S2 = float3(dot(c0_0, n_0), dot(c1_0, n_0), dot(c2_0, n_0));

#line 99
        float _S3;

#line 99
        if(det_0 >= 0.0f)
        {

#line 99
            _S3 = 1.0f;

#line 99
        }
        else
        {

#line 99
            _S3 = -1.0f;

#line 99
        }

#line 99
        out_n_0 = _S2 * float3(_S3) ;

#line 99
    }
    else
    {

#line 99
        out_n_0 = (((n_0) * (_S1)));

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


#line 179
float tile_meters_for_material_0(uint layer_0)
{

#line 180
    if(layer_0 == 0U)
    {

#line 180
        return 3.2000000476837158f;
    }

#line 181
    if(layer_0 == 1U)
    {

#line 181
        return 2.4000000953674316f;
    }

#line 182
    if(layer_0 == 2U)
    {

#line 182
        return 2.2000000476837158f;
    }

#line 183
    if(layer_0 == 3U)
    {

#line 183
        return 2.5999999046325684f;
    }

#line 184
    if(layer_0 == 6U)
    {

#line 184
        return 1.1000000238418579f;
    }

#line 185
    if(layer_0 == 8U)
    {

#line 185
        return 2.2000000476837158f;
    }

#line 186
    if(layer_0 == 9U)
    {

#line 186
        return 2.4000000953674316f;
    }

#line 187
    return 2.0f;
}

float2 compute_box_uv_scale_0(matrix<float,int(4),int(4)>  model_0, float3 local_n_0, float mr_z_0, float mat_id_0)
{

#line 191
    if(mr_z_0 >= 0.0f)
    {

#line 192
        return float2(1.0f, 1.0f);
    }
    matrix<float,int(3),int(3)>  _S4 = matrix<float,int(3),int(3)> (model_0[int(0)].xyz, model_0[int(1)].xyz, model_0[int(2)].xyz);
    float sx_0 = length((((float3(1.0f, 0.0f, 0.0f)) * (_S4))));
    float sy_0 = length((((float3(0.0f, 1.0f, 0.0f)) * (_S4))));
    float sz_0 = length((((float3(0.0f, 0.0f, 1.0f)) * (_S4))));
    float3 an_0 = abs(local_n_0);
    float _S5 = an_0.y;

#line 199
    float _S6 = an_0.x;

#line 199
    bool _S7;

#line 199
    if(_S5 > _S6)
    {

#line 199
        _S7 = _S5 > (an_0.z);

#line 199
    }
    else
    {

#line 199
        _S7 = false;

#line 199
    }

#line 199
    float2 dims_0;

#line 199
    if(_S7)
    {

#line 199
        dims_0 = float2(sx_0, sz_0);

#line 199
    }
    else
    {

#line 200
        if((an_0.z) > _S6)
        {

#line 200
            dims_0 = float2(sx_0, sy_0);

#line 200
        }
        else
        {

#line 200
            dims_0 = float2(sz_0, sy_0);

#line 200
        }

#line 199
    }



    return max(dims_0 / float2(tile_meters_for_material_0(uint(max(mat_id_0, 0.0f) + 0.5f))) , float2(0.25f, 0.25f));
}


#line 105
float3 perturb_normal_from_map_0(float3 base_n_0, float3 wp0_0, float3 wp1_0, float3 wp2_0, float2 uv0_0, float2 uv1_0, float2 uv2_0, float3 tn_0)
{

#line 115
    float2 _S8 = tn_0.xy;

#line 115
    if((dot(_S8, _S8)) < 9.9999997473787516e-06f)
    {

#line 116
        return base_n_0;
    }
    float3 e1_0 = wp1_0 - wp0_0;
    float3 e2_0 = wp2_0 - wp0_0;
    float2 d1_0 = uv1_0 - uv0_0;
    float2 d2_0 = uv2_0 - uv0_0;
    float _S9 = d2_0.y;

#line 122
    float _S10 = d1_0.y;

#line 122
    float det_1 = d1_0.x * _S9 - _S10 * d2_0.x;
    if((abs(det_1)) < 9.99999993922529029e-09f)
    {

#line 124
        return base_n_0;
    }

    float3 t_0 = (e1_0 * float3(_S9)  - e2_0 * float3(_S10) ) * float3((1.0f / det_1)) ;
    float3 t_1 = t_0 - base_n_0 * float3(dot(base_n_0, t_0)) ;
    float t_len_0 = length(t_1);
    if(t_len_0 < 9.99999997475242708e-07f)
    {

#line 131
        return base_n_0;
    }
    float3 t_2 = t_1 / float3(t_len_0) ;
    float3 _S11 = cross(base_n_0, t_2);

#line 134
    float _S12;

#line 134
    if(det_1 >= 0.0f)
    {

#line 134
        _S12 = 1.0f;

#line 134
    }
    else
    {

#line 134
        _S12 = -1.0f;

#line 134
    }
    return normalize(t_2 * float3(tn_0.x)  + _S11 * float3(_S12)  * float3(tn_0.y)  + base_n_0 * float3(max(tn_0.z, 0.10000000149011612f)) );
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
    float3 _S13 = normalize(cross(up_0, n_1));

#line 63
    *t_3 = _S13;
    *b_0 = cross(n_1, _S13);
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


#line 368 "shaders/metal_hw_raytrace.slang"
bool trace_shadow_occluded_0(metal::raytracing::acceleration_structure<metal::raytracing::instancing> tlas_0, float3 origin_0, float3 dir_0, float max_dist_0, uint mask_0)
{

#line 375
    thread RayDesc_0 ray_0;
    (&ray_0)->Origin_0 = origin_0;
    (&ray_0)->Direction_0 = dir_0;
    (&ray_0)->TMin_0 = 0.0040000001899898052f;
    (&ray_0)->TMax_0 = max_dist_0;

    thread raytracing::intersection_query<raytracing::triangle_data, raytracing::instancing> q_0;
    (&q_0)->reset({ (ray_0.Origin_0), (ray_0.Direction_0), (ray_0.TMin_0), (ray_0.TMax_0) }, (tlas_0), (mask_0), _slang_ray_flags_to_intersection_params((5U)));
    for(;;)
    {

#line 383
        bool _S14 = ((&q_0)->next());

#line 383
        if(_S14)
        {
        }
        else
        {

#line 383
            break;
        }

#line 383
    }
    uint _S15 = (_slang_committed_intersection_type_to_uint((&q_0)->get_committed_intersection_type()));

#line 384
    return _S15 == 1U;
}


#line 162
float distribution_ggx_0(float n_dot_h_0, float roughness_0)
{

#line 163
    float a_0 = roughness_0 * roughness_0;
    float a2_0 = a_0 * a_0;
    float denom_0 = n_dot_h_0 * n_dot_h_0 * (a2_0 - 1.0f) + 1.0f;
    return a2_0 / max(3.1415927410125732f * denom_0 * denom_0, 9.9999997473787516e-06f);
}

float geometry_schlick_ggx_0(float n_dot_v_0, float roughness_1)
{

#line 170
    float r_1 = roughness_1 + 1.0f;
    float k_0 = r_1 * r_1 / 8.0f;
    return n_dot_v_0 / max(n_dot_v_0 * (1.0f - k_0) + k_0, 9.9999997473787516e-06f);
}

float3 fresnel_schlick_0(float cos_theta_0, float3 f0_0)
{

#line 176
    return f0_0 + (float3(1.0f)  - f0_0) * float3(pow(clamp(1.0f - cos_theta_0, 0.0f, 1.0f), 5.0f)) ;
}


#line 138
float3 clamp_radiance_0(float3 c_0, float max_luma_0)
{

#line 139
    float luma_0 = dot(c_0, float3(0.2125999927520752f, 0.71520000696182251f, 0.072200000286102295f));

#line 139
    bool _S16;
    if(luma_0 > max_luma_0)
    {

#line 140
        _S16 = luma_0 > 9.9999997473787516e-06f;

#line 140
    }
    else
    {

#line 140
        _S16 = false;

#line 140
    }

#line 140
    if(_S16)
    {

#line 141
        return c_0 * float3((max_luma_0 / luma_0)) ;
    }
    return max(c_0, float3(0.0f, 0.0f, 0.0f));
}


#line 206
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


#line 387
float3 eval_ggx_light_0(const HitSurface_0 thread* surf_0, float3 view_dir_0, float3 light_dir_0, float3 radiance_0)
{

#line 387
    float3 _S17 = surf_0->normal_0;
    float _S18 = max(dot(surf_0->normal_0, light_dir_0), 0.0f);
    if(_S18 <= 0.0f)
    {

#line 390
        return float3(0.0f, 0.0f, 0.0f);
    }
    float3 h_1 = normalize(view_dir_0 + light_dir_0);
    float _S19 = max(dot(_S17, view_dir_0), 9.9999997473787516e-05f);

#line 401
    float3 f_1 = fresnel_schlick_0(max(dot(h_1, view_dir_0), 0.0f), mix(float3(0.039999999105930328f, 0.039999999105930328f, 0.039999999105930328f), surf_0->albedo_0, float3(surf_0->metallic_0) ));

#line 406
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


#line 740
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


#line 740
float3 eval_sky_radiance_0(float3 _S21, KernelContext_0 thread* kernelContext_0)
{

#line 147
    float t_6 = clamp(_S21.y, 0.0f, 1.0f);
    bool _S22 = (kernelContext_0->entryPointParams_g_frame_0->fog_color_density_0.w) > 0.0f;

#line 148
    float3 horizon_0;

#line 148
    if(_S22)
    {

#line 148
        horizon_0 = kernelContext_0->entryPointParams_g_frame_0->sky_horizon_wetness_0.xyz;

#line 148
    }
    else
    {

#line 148
        horizon_0 = float3(0.064999997615814209f, 0.085000000894069672f, 0.13500000536441803f);

#line 148
    }

#line 148
    float3 zenith_0;
    if(_S22)
    {

#line 149
        zenith_0 = kernelContext_0->entryPointParams_g_frame_0->sky_zenith_exposure_0.xyz;

#line 149
    }
    else
    {

#line 149
        zenith_0 = float3(0.23999999463558197f, 0.34000000357627869f, 0.54000002145767212f);

#line 149
    }
    float _S23 = _S21.x;

#line 150
    float _S24 = _S21.z;

#line 150
    float cloud_0 = 0.5f + 0.5f * sin(_S23 * 7.1999998092651367f + sin(_S24 * 5.3000001907348633f) * 1.3999999761581421f) * cos(_S24 * 6.0999999046325684f - _S23 * 3.7999999523162842f);
    float3 base_sky_0 = mix(horizon_0, zenith_0, float3(pow(t_6, 0.64999997615814209f)) );

#line 151
    float3 base_sky_1;
    if(_S22)
    {

#line 152
        base_sky_1 = base_sky_0 + float3(0.012000000104308128f, 0.019999999552965164f, 0.035999998450279236f) * float3(smoothstep(0.34999999403953552f, 0.85000002384185791f, cloud_0))  * float3(smoothstep(0.0f, 0.34999999403953552f, t_6)) ;

#line 152
    }
    else
    {

#line 152
        base_sky_1 = base_sky_0;

#line 152
    }



    float _S25 = max(dot(_S21, normalize(kernelContext_0->entryPointParams_g_frame_0->sun_dir_intensity_0.xyz)), 0.0f);


    return base_sky_1 * float3((0.64999997615814209f + 0.75f * max(kernelContext_0->entryPointParams_g_frame_0->sun_color_ambient_0.w, 0.0f)))  + kernelContext_0->entryPointParams_g_frame_0->sun_color_ambient_0.xyz * float3((pow(_S25, 42.0f) * 0.75f + smoothstep(0.99650001525878906f, 0.99849998950958252f, _S25) * 2.2000000476837158f))  * float3(0.55000001192092896f) ;
}


#line 159
HitSurface_0 unpack_triangle_hit_0(const VertexData_natural_0 device* _S26, const RtInstanceData_natural_0 device* _S27, texture2d_array<float, access::sample> _S28, texture2d_array<float, access::sample> _S29, texture2d_array<float, access::sample> _S30, sampler _S31, uint _S32, uint _S33, float2 _S34, float3 _S35, float3 _S36, float _S37, KernelContext_0 thread* kernelContext_1)
{

#line 233
    RtInstanceData_natural_0 inst_0 = _S27[_S32];
    uint vbase_0 = (uint4(inst_0.mesh_meta_0) ).x + _S33 * 3U;
    VertexData_natural_0 v0_0 = _S26[vbase_0];
    VertexData_natural_0 v1_0 = _S26[vbase_0 + 1U];
    VertexData_natural_0 v2_0 = _S26[vbase_0 + 2U];

    float _S38 = _S34.x;

#line 239
    float _S39 = _S34.y;

#line 239
    float w0_0 = 1.0f - _S38 - _S39;

#line 239
    matrix<float,int(4),int(4)>  _S40 = matrix<float,int(4),int(4)> (inst_0.model_1.data_1[int(0)][int(0)], inst_0.model_1.data_1[int(1)][int(0)], inst_0.model_1.data_1[int(2)][int(0)], inst_0.model_1.data_1[int(3)][int(0)], inst_0.model_1.data_1[int(0)][int(1)], inst_0.model_1.data_1[int(1)][int(1)], inst_0.model_1.data_1[int(2)][int(1)], inst_0.model_1.data_1[int(3)][int(1)], inst_0.model_1.data_1[int(0)][int(2)], inst_0.model_1.data_1[int(1)][int(2)], inst_0.model_1.data_1[int(2)][int(2)], inst_0.model_1.data_1[int(3)][int(2)], inst_0.model_1.data_1[int(0)][int(3)], inst_0.model_1.data_1[int(1)][int(3)], inst_0.model_1.data_1[int(2)][int(3)], inst_0.model_1.data_1[int(3)][int(3)]);

#line 239
    float4 _S41 = float4(v0_0.pos_u_0) ;



    float3 wp0_1 = (((float4(_S41.xyz, 1.0f)) * (_S40))).xyz;

#line 243
    float4 _S42 = float4(v1_0.pos_u_0) ;
    float3 wp1_1 = (((float4(_S42.xyz, 1.0f)) * (_S40))).xyz;

#line 244
    float4 _S43 = float4(v2_0.pos_u_0) ;
    float3 wp2_1 = (((float4(_S43.xyz, 1.0f)) * (_S40))).xyz;

    float3 raw_geo_0 = cross(wp1_1 - wp0_1, wp2_1 - wp0_1);
    float n_len_0 = length(raw_geo_0);

#line 248
    float3 geo_n_0;
    if(n_len_0 > 1.00000001168609742e-07f)
    {

#line 249
        geo_n_0 = raw_geo_0 / float3(n_len_0) ;

#line 249
    }
    else
    {

#line 249
        geo_n_0 = float3(0.0f, 1.0f, 0.0f);

#line 249
    }
    float3 _S44 = - _S36;

#line 250
    if((dot(geo_n_0, _S44)) < 0.0f)
    {

#line 250
        geo_n_0 = - geo_n_0;

#line 250
    }

#line 250
    float4 _S45 = float4(v0_0.norm_v_0) ;



    float3 _S46 = _S45.xyz;

#line 254
    float4 _S47 = float4(v1_0.norm_v_0) ;

#line 254
    float4 _S48 = float4(v2_0.norm_v_0) ;

#line 254
    float3 interp_n_0 = _S46 * float3(w0_0)  + _S47.xyz * float3(_S38)  + _S48.xyz * float3(_S39) ;

#line 254
    float3 smooth_n_0;
    if((dot(interp_n_0, interp_n_0)) > 9.99999997475242708e-07f)
    {

#line 255
        smooth_n_0 = transform_normal_cofactor_0(_S40, interp_n_0);

#line 255
    }
    else
    {

#line 255
        smooth_n_0 = geo_n_0;

#line 255
    }
    if((dot(smooth_n_0, _S44)) < 0.0f)
    {

#line 256
        smooth_n_0 = - smooth_n_0;

#line 256
    }

#line 256
    float4 _S49 = float4(inst_0.metallic_roughness_mat_id_0) ;

#line 263
    float _S50 = _S49.z;
    float _S51 = _S49.w;

#line 260
    float2 uv_scale_0 = compute_box_uv_scale_0(_S40, _S46, _S50, _S51);

#line 260
    uint4 _S52 = kernelContext_1->entryPointParams_g_frame_0->light_counts_flags_0;

#line 267
    uint _S53 = min(uint(max(_S51, 0.0f) + 0.5f), max(kernelContext_1->entryPointParams_g_frame_0->light_counts_flags_0.y, 1U) - 1U);

#line 267
    float2 uv_scale_1;
    if(_S50 >= 0.0f)
    {

#line 269
        if(_S53 == 8U)
        {

#line 269
            uv_scale_1 = uv_scale_0 * float2(0.36000001430511475f) ;

#line 269
        }
        else
        {

#line 270
            if(_S53 == 6U)
            {

#line 270
                uv_scale_1 = uv_scale_0 * float2(0.5f) ;

#line 270
            }
            else
            {

#line 270
                uv_scale_1 = uv_scale_0;

#line 270
            }

#line 269
        }

#line 268
    }
    else
    {

#line 268
        uv_scale_1 = uv_scale_0;

#line 268
    }



    float2 uv0_1 = float2(_S41.w, _S45.w) * uv_scale_1;
    float2 uv1_1 = float2(_S42.w, _S47.w) * uv_scale_1;
    float2 uv2_1 = float2(_S43.w, _S48.w) * uv_scale_1;
    float2 uv_0 = uv0_1 * float2(w0_0)  + uv1_1 * float2(_S38)  + uv2_1 * float2(_S39) ;
    float3 uvw_0 = float3(uv_0, float(_S53));

    float tex_weight_0 = saturate(abs(_S50));


    float4 orm_0 = ((_S30).sample((_S31), ((uvw_0)).xy, uint(((uvw_0)).z), level((0.0f))));

    float3 raw_color_0 = (float4(inst_0.base_color_0) ).xyz;
    float3 _S54 = float3(1.0f, 1.0f, 1.0f);

#line 284
    float3 _S55 = float3(tex_weight_0) ;

#line 284
    float3 base_albedo_0 = min(raw_color_0, _S54) * mix(_S54, ((_S28).sample((_S31), ((uvw_0)).xy, uint(((uvw_0)).z), level((0.0f)))).xyz, _S55);
    float3 emissive_1 = max(raw_color_0 - _S54, float3(0.0f, 0.0f, 0.0f)) * float3(2.5f) ;
    thread float3 tn_1 = mix(float3(0.0f, 0.0f, 1.0f), ((_S29).sample((_S31), ((uvw_0)).xy, uint(((uvw_0)).z), level((0.0f)))).xyz * float3(2.0f)  - float3(1.0f) , _S55);
    bool _S56 = _S53 == 8U;

#line 287
    if(_S56)
    {

#line 288
        tn_1.x = tn_1.x * 1.4500000476837158f;
        tn_1.y = tn_1.y * 1.4500000476837158f;

#line 287
    }
    else
    {
        if(_S53 == 6U)
        {

#line 291
            tn_1.x = tn_1.x * 0.25999999046325684f;
            tn_1.y = tn_1.y * 0.25999999046325684f;

#line 290
        }
        else
        {
            if(_S53 == 12U)
            {

#line 294
                tn_1.x = tn_1.x * 0.34999999403953552f;
                tn_1.y = tn_1.y * 0.34999999403953552f;

#line 293
            }
            else
            {
                if(_S53 == 0U)
                {

#line 297
                    tn_1.x = tn_1.x * 0.69999998807907104f;
                    tn_1.y = tn_1.y * 0.69999998807907104f;

#line 296
                }

#line 293
            }

#line 290
        }

#line 287
    }

#line 300
    float3 n_3 = perturb_normal_from_map_0(smooth_n_0, wp0_1, wp1_1, wp2_1, uv0_1, uv1_1, uv2_1, tn_1);

    float4 vcolor_0 = float4(v0_0.color_ao_0)  * float4(w0_0)  + float4(v1_0.color_ao_0)  * float4(_S38)  + float4(v2_0.color_ao_0)  * float4(_S39) ;

    float edge_wear_0 = saturate(vcolor_0.y);
    float moisture_0 = saturate(vcolor_0.z);
    float wetness_0 = saturate(kernelContext_1->entryPointParams_g_frame_0->sky_horizon_wetness_0.w);

    float ao_1 = mix(1.0f, orm_0.x, tex_weight_0) * saturate(mix(0.31999999284744263f, 1.0f, vcolor_0.x));
    float roughness_3 = clamp(mix(_S49.y, orm_0.y, tex_weight_0 * 0.72000002861022949f), 0.045000001788139343f, 1.0f);
    float metallic_1 = saturate(mix(_S49.x, orm_0.z, tex_weight_0 * 0.55000001192092896f));

#line 310
    float3 base_albedo_1;

#line 310
    float roughness_4;

#line 310
    float metallic_2;

#line 310
    bool _S57;
    if(_S53 != 11U)
    {

#line 312
        if(edge_wear_0 > 0.0099999997764825821f)
        {

#line 313
            float3 base_albedo_2 = base_albedo_0 * float3((1.0f + edge_wear_0 * 0.15999999642372131f)) ;

#line 313
            roughness_4 = max(0.11999999731779099f, roughness_3 - edge_wear_0 * 0.14000000059604645f);

#line 313
            base_albedo_1 = base_albedo_2;

#line 312
        }
        else
        {

#line 312
            roughness_4 = roughness_3;

#line 312
            base_albedo_1 = base_albedo_0;

#line 312
        }



        if(wetness_0 > 0.05000000074505806f)
        {

#line 316
            _S57 = moisture_0 > 0.0099999997764825821f;

#line 316
        }
        else
        {

#line 316
            _S57 = false;

#line 316
        }

#line 316
        if(_S57)
        {

#line 317
            float _S58 = moisture_0 * wetness_0;

#line 317
            float3 _S59 = mix(base_albedo_1, base_albedo_1 * float3(0.46000000834465027f, 0.54000002145767212f, 0.43999999761581421f), float3((_S58 * 0.64999997615814209f)) );

#line 317
            roughness_4 = mix(roughness_4, 0.34000000357627869f, _S58 * 0.44999998807907104f);

#line 317
            base_albedo_1 = _S59;

#line 316
        }



        if(_S53 == 12U)
        {

#line 321
            float3 base_albedo_3 = base_albedo_1 * float3(0.36000001430511475f, 0.51999998092651367f, 0.37999999523162842f);

#line 321
            roughness_4 = clamp(roughness_4, 0.68000000715255737f, 0.95999997854232788f);

#line 321
            metallic_2 = metallic_1;

#line 321
            base_albedo_1 = base_albedo_3;

#line 320
        }
        else
        {
            if(_S56)
            {

#line 324
                float3 base_albedo_4 = base_albedo_1 * float3(1.2200000286102295f, 1.2799999713897705f, 1.4199999570846558f);

#line 324
                roughness_4 = clamp(roughness_4 * 0.72000002861022949f, 0.23999999463558197f, 0.56000000238418579f);

#line 324
                metallic_2 = metallic_1;

#line 324
                base_albedo_1 = base_albedo_4;

#line 323
            }
            else
            {
                if(_S53 == 6U)
                {
                    float _S60 = min(metallic_1, 0.68000000715255737f);

#line 328
                    roughness_4 = clamp(roughness_4, 0.46000000834465027f, 0.72000002861022949f);

#line 328
                    metallic_2 = _S60;

#line 326
                }
                else
                {

#line 326
                    metallic_2 = metallic_1;

#line 326
                }

#line 323
            }

#line 320
        }

#line 311
    }
    else
    {

#line 311
        roughness_4 = roughness_3;

#line 311
        metallic_2 = metallic_1;

#line 311
        base_albedo_1 = base_albedo_0;

#line 311
    }

#line 332
    float _S61 = uv_0.x;

#line 332
    float _S62 = uv_0.y;


    float puddle_0 = saturate(orm_0.w * tex_weight_0 * wetness_0 * (0.44999998807907104f + 0.94999998807907104f * smoothstep(0.2800000011920929f, 0.72000002861022949f, 0.5f + 0.5f * sin(_S61 * 1.1499999761581421f + sin(_S62 * 0.93000000715255737f) * 1.2999999523162842f) * cos(_S62 * 1.2699999809265137f - cos(_S61 * 0.88999998569488525f) * 1.1000000238418579f)))) * smoothstep(0.55000001192092896f, 0.85000002384185791f, n_3.y);

#line 335
    float3 n_4;
    if(puddle_0 > 0.0099999997764825821f)
    {

#line 337
        float3 base_albedo_5 = base_albedo_1 * float3(mix(1.0f, 0.51999998092651367f, puddle_0)) ;
        float _S63 = mix(roughness_4, 0.064999997615814209f, puddle_0);
        float3 _S64 = float3(0.0f, 1.0f, 0.0f);
        if(puddle_0 > 0.11999999731779099f)
        {

#line 340
            _S57 = wetness_0 > 0.20000000298023224f;

#line 340
        }
        else
        {

#line 340
            _S57 = false;

#line 340
        }

#line 340
        if(_S57)
        {

            float2 p_cell_0 = (_S35 + _S36 * float3(_S37) ).xz * float2(1.3500000238418579f) ;
            float r0_0 = fract(sin(dot(floor(p_cell_0), float2(127.09999847412109f, 311.70001220703125f))) * 43758.546875f);
            float2 local_0 = fract(p_cell_0) - (float2(0.30000001192092896f)  + float2(0.40000000596046448f)  * float2(r0_0, fract(r0_0 * 17.299999237060547f)));
            float d_0 = length(local_0);
            float phase_0 = fract(float(_S52.w) * 0.15999999642372131f * 0.18000000715255737f + r0_0 * 6.2829999923706055f);
            float _S65 = d_0 - phase_0 * 0.55000001192092896f;

#line 348
            float ring_0 = sin(_S65 * 38.0f) * exp(- abs(_S65) * 14.0f) * (1.0f - phase_0);

#line 348
            float2 dir2_0;
            if(d_0 > 9.9999997473787516e-05f)
            {

#line 349
                dir2_0 = local_0 / float2(d_0) ;

#line 349
            }
            else
            {

#line 349
                dir2_0 = float2(0.0f, 0.0f);

#line 349
            }

#line 349
            n_4 = normalize(float3(dir2_0.x * ring_0 * 0.054999999701976776f, 1.0f, dir2_0.y * ring_0 * 0.054999999701976776f));

#line 340
        }
        else
        {

#line 340
            n_4 = _S64;

#line 340
        }

#line 340
        n_4 = normalize(mix(n_3, n_4, float3((puddle_0 * 0.81999999284744263f)) ));

#line 340
        roughness_4 = _S63;

#line 340
        base_albedo_1 = base_albedo_5;

#line 336
    }
    else
    {

#line 336
        n_4 = n_3;

#line 336
    }

#line 355
    thread HitSurface_0 s_0;
    (&s_0)->world_pos_0 = _S35 + _S36 * float3(_S37) ;
    (&s_0)->normal_0 = n_4;
    (&s_0)->geo_normal_0 = geo_n_0;
    (&s_0)->albedo_0 = base_albedo_1;
    (&s_0)->emissive_0 = emissive_1;
    (&s_0)->ao_0 = ao_1;
    (&s_0)->metallic_0 = metallic_2;
    (&s_0)->roughness_2 = roughness_4;
    (&s_0)->mat_id_1 = _S51;
    return s_0;
}


#line 365
float3 eval_direct_point_lights_rt_0(metal::raytracing::acceleration_structure<metal::raytracing::instancing> _S66, const HitSurface_0 thread* _S67, float3 _S68, float3 _S69, uint _S70, KernelContext_0 thread* kernelContext_2)
{

#line 417
    uint _S71 = min(kernelContext_2->entryPointParams_g_frame_0->light_counts_flags_0.x, 16U);
    float3 _S72 = float3(0.0f, 0.0f, 0.0f);

#line 418
    uint i_0 = 0U;

#line 418
    float3 sum_0 = _S72;
    for(;;)
    {

#line 419
        if(i_0 < _S71)
        {
        }
        else
        {

#line 419
            break;
        }

#line 419
        PointLightGpu_0 _S73 = kernelContext_2->entryPointParams_g_frame_0->point_lights_0[i_0];

        float3 to_l_0 = kernelContext_2->entryPointParams_g_frame_0->point_lights_0[i_0].pos_radius_0.xyz - _S67->world_pos_0;
        float dist_sq_0 = dot(to_l_0, to_l_0);
        float _S74 = max(kernelContext_2->entryPointParams_g_frame_0->point_lights_0[i_0].pos_radius_0.w, 0.10000000149011612f);

#line 423
        bool _S75;
        if(dist_sq_0 >= (_S74 * _S74))
        {

#line 424
            _S75 = true;

#line 424
        }
        else
        {

#line 424
            _S75 = dist_sq_0 < 9.9999997473787516e-05f;

#line 424
        }

#line 424
        if(_S75)
        {

#line 425
            i_0 = i_0 + 1U;

#line 419
            continue;
        }

#line 427
        float dist_0 = sqrt(dist_sq_0);
        float3 ldir_0 = to_l_0 / float3(dist_0) ;
        if((dot(_S67->normal_0, ldir_0)) <= 0.0f)
        {

#line 430
            i_0 = i_0 + 1U;

#line 419
            continue;
        }

#line 432
        bool _S76 = trace_shadow_occluded_0(_S66, _S69, ldir_0, max(dist_0 - 0.10000000149011612f, 0.019999999552965164f), _S70);

#line 432
        if(_S76)
        {

#line 433
            i_0 = i_0 + 1U;

#line 419
            continue;
        }

#line 435
        float ratio_0 = dist_0 / _S74;

        float win_0 = saturate(1.0f - ratio_0 * ratio_0 * ratio_0 * ratio_0);

#line 437
        float3 _S77 = eval_ggx_light_0(_S67, _S68, ldir_0, _S73.color_intensity_0.xyz * float3((_S73.color_intensity_0.w * (win_0 * win_0 / (dist_sq_0 + 0.34999999403953552f)))) );

#line 437
        sum_0 = sum_0 + _S77;

#line 419
        i_0 = i_0 + 1U;

#line 419
    }

#line 441
    return sum_0;
}


#line 441
float3 eval_unshadowed_point_lights_diffuse_0(const HitSurface_0 thread* _S78, KernelContext_0 thread* kernelContext_3)
{


    uint _S79 = min(kernelContext_3->entryPointParams_g_frame_0->light_counts_flags_0.x, 16U);
    float3 _S80 = float3(0.0f, 0.0f, 0.0f);

#line 446
    uint i_1 = 0U;

#line 446
    float3 sum_1 = _S80;
    for(;;)
    {

#line 447
        if(i_1 < _S79)
        {
        }
        else
        {

#line 447
            break;
        }

#line 447
        PointLightGpu_0 _S81 = kernelContext_3->entryPointParams_g_frame_0->point_lights_0[i_1];

        float3 to_l_1 = kernelContext_3->entryPointParams_g_frame_0->point_lights_0[i_1].pos_radius_0.xyz - _S78->world_pos_0;
        float dist_sq_1 = dot(to_l_1, to_l_1);
        float _S82 = max(kernelContext_3->entryPointParams_g_frame_0->point_lights_0[i_1].pos_radius_0.w, 0.10000000149011612f);

#line 451
        bool _S83;
        if(dist_sq_1 >= (_S82 * _S82))
        {

#line 452
            _S83 = true;

#line 452
        }
        else
        {

#line 452
            _S83 = dist_sq_1 < 9.9999997473787516e-05f;

#line 452
        }

#line 452
        if(_S83)
        {

#line 453
            i_1 = i_1 + 1U;

#line 447
            continue;
        }

#line 455
        float dist_1 = sqrt(dist_sq_1);

        float _S84 = max(dot(_S78->normal_0, to_l_1 / float3(dist_1) ), 0.0f);
        if(_S84 <= 0.0f)
        {

#line 459
            i_1 = i_1 + 1U;

#line 447
            continue;
        }

#line 461
        float ratio_1 = dist_1 / _S82;

        float win_1 = saturate(1.0f - ratio_1 * ratio_1 * ratio_1 * ratio_1);

#line 463
        sum_1 = sum_1 + _S78->albedo_0 * float3(0.31830987334251404f)  * _S81.color_intensity_0.xyz * float3((_S81.color_intensity_0.w * (win_1 * win_1 / (dist_sq_1 + 0.34999999403953552f)) * _S84)) ;

#line 447
        i_1 = i_1 + 1U;

#line 447
    }

#line 467
    return sum_1;
}



[[kernel]] void cs_hw_raytrace(uint3 tid_0 [[thread_position_in_grid]], RtFrameUniforms_natural_0 constant* entryPointParams_g_frame_1 [[buffer(0)]], metal::raytracing::acceleration_structure<metal::raytracing::instancing> entryPointParams_g_tlas_1 [[buffer(1)]], const VertexData_natural_0 device* entryPointParams_g_vertices_1 [[buffer(2)]], const RtInstanceData_natural_0 device* entryPointParams_g_instances_1 [[buffer(3)]], texture2d_array<float, access::sample> entryPointParams_g_albedo_array_1 [[texture(0)]], sampler entryPointParams_g_linear_sampler_1 [[sampler(0)]], texture2d<float, access::write> entryPointParams_g_out_noisy_radiance_1 [[texture(1)]], texture2d<float, access::write> entryPointParams_g_out_depth_1 [[texture(2)]], texture2d<float, access::write> entryPointParams_g_out_motion_1 [[texture(3)]], texture2d<float, access::write> entryPointParams_g_out_diffuse_albedo_1 [[texture(4)]], texture2d<float, access::write> entryPointParams_g_out_specular_albedo_1 [[texture(5)]], texture2d<float, access::write> entryPointParams_g_out_normal_1 [[texture(6)]], texture2d<float, access::write> entryPointParams_g_out_roughness_1 [[texture(7)]], texture2d<float, access::write> entryPointParams_g_out_spec_hit_dist_1 [[texture(8)]], texture2d<float, access::write> entryPointParams_g_out_reactive_1 [[texture(9)]], texture2d_array<float, access::sample> entryPointParams_g_normal_array_1 [[texture(10)]], texture2d_array<float, access::sample> entryPointParams_g_orm_array_1 [[texture(11)]])
{

#line 473
    float3 sample_inc_0;

#line 473
    thread KernelContext_0 kernelContext_4;

#line 473
    (&kernelContext_4)->entryPointParams_g_frame_0 = entryPointParams_g_frame_1;

#line 473
    (&kernelContext_4)->entryPointParams_g_tlas_0 = entryPointParams_g_tlas_1;

#line 473
    (&kernelContext_4)->entryPointParams_g_vertices_0 = entryPointParams_g_vertices_1;

#line 473
    (&kernelContext_4)->entryPointParams_g_instances_0 = entryPointParams_g_instances_1;

#line 473
    (&kernelContext_4)->entryPointParams_g_albedo_array_0 = entryPointParams_g_albedo_array_1;

#line 473
    (&kernelContext_4)->entryPointParams_g_linear_sampler_0 = entryPointParams_g_linear_sampler_1;

#line 473
    (&kernelContext_4)->entryPointParams_g_out_noisy_radiance_0 = entryPointParams_g_out_noisy_radiance_1;

#line 473
    (&kernelContext_4)->entryPointParams_g_out_depth_0 = entryPointParams_g_out_depth_1;

#line 473
    (&kernelContext_4)->entryPointParams_g_out_motion_0 = entryPointParams_g_out_motion_1;

#line 473
    (&kernelContext_4)->entryPointParams_g_out_diffuse_albedo_0 = entryPointParams_g_out_diffuse_albedo_1;

#line 473
    (&kernelContext_4)->entryPointParams_g_out_specular_albedo_0 = entryPointParams_g_out_specular_albedo_1;

#line 473
    (&kernelContext_4)->entryPointParams_g_out_normal_0 = entryPointParams_g_out_normal_1;

#line 473
    (&kernelContext_4)->entryPointParams_g_out_roughness_0 = entryPointParams_g_out_roughness_1;

#line 473
    (&kernelContext_4)->entryPointParams_g_out_spec_hit_dist_0 = entryPointParams_g_out_spec_hit_dist_1;

#line 473
    (&kernelContext_4)->entryPointParams_g_out_reactive_0 = entryPointParams_g_out_reactive_1;

#line 473
    (&kernelContext_4)->entryPointParams_g_normal_array_0 = entryPointParams_g_normal_array_1;

#line 473
    (&kernelContext_4)->entryPointParams_g_orm_array_0 = entryPointParams_g_orm_array_1;

#line 473
    uint4 _S85 = entryPointParams_g_frame_1->frame_dims_masks_0;

#line 493
    uint width_0 = entryPointParams_g_frame_1->frame_dims_masks_0.x;
    uint height_0 = entryPointParams_g_frame_1->frame_dims_masks_0.y;

#line 494
    bool _S86;
    if((tid_0.x) >= width_0)
    {

#line 495
        _S86 = true;

#line 495
    }
    else
    {

#line 495
        _S86 = (tid_0.y) >= height_0;

#line 495
    }

#line 495
    if(_S86)
    {

#line 496
        return;
    }

    uint frame_idx_1 = _S85.z;
    uint _S87 = _S85.w;

#line 500
    uint primary_mask_0 = _S87 & 255U;
    uint shadow_gi_mask_0 = (_S87 >> 8U) & 255U;
    float _S88 = max((&kernelContext_4)->entryPointParams_g_frame_0->camera_pos_rel_0.w, 200.0f);
    float _S89 = max((&kernelContext_4)->entryPointParams_g_frame_0->sky_zenith_exposure_0.w, 0.0099999997764825821f);

#line 503
    float4 _S90 = (&kernelContext_4)->entryPointParams_g_frame_0->rt_params_0;


    uint2 _S91 = tid_0.xy;

#line 506
    float2 _S92 = float2(_S91) + float2(0.5f) ;
    float2 _S93 = float2(float(width_0), float(height_0));

#line 507
    float2 uv_1 = (_S92 + (&kernelContext_4)->entryPointParams_g_frame_0->rt_params_0.zw) / _S93;
    float2 ndc_0 = float2(uv_1.x * 2.0f - 1.0f, 1.0f - uv_1.y * 2.0f);

#line 508
    matrix<float,int(4),int(4)>  _S94 = matrix<float,int(4),int(4)> ((&kernelContext_4)->entryPointParams_g_frame_0->inv_view_proj_0.data_0[int(0)][int(0)], (&kernelContext_4)->entryPointParams_g_frame_0->inv_view_proj_0.data_0[int(1)][int(0)], (&kernelContext_4)->entryPointParams_g_frame_0->inv_view_proj_0.data_0[int(2)][int(0)], (&kernelContext_4)->entryPointParams_g_frame_0->inv_view_proj_0.data_0[int(3)][int(0)], (&kernelContext_4)->entryPointParams_g_frame_0->inv_view_proj_0.data_0[int(0)][int(1)], (&kernelContext_4)->entryPointParams_g_frame_0->inv_view_proj_0.data_0[int(1)][int(1)], (&kernelContext_4)->entryPointParams_g_frame_0->inv_view_proj_0.data_0[int(2)][int(1)], (&kernelContext_4)->entryPointParams_g_frame_0->inv_view_proj_0.data_0[int(3)][int(1)], (&kernelContext_4)->entryPointParams_g_frame_0->inv_view_proj_0.data_0[int(0)][int(2)], (&kernelContext_4)->entryPointParams_g_frame_0->inv_view_proj_0.data_0[int(1)][int(2)], (&kernelContext_4)->entryPointParams_g_frame_0->inv_view_proj_0.data_0[int(2)][int(2)], (&kernelContext_4)->entryPointParams_g_frame_0->inv_view_proj_0.data_0[int(3)][int(2)], (&kernelContext_4)->entryPointParams_g_frame_0->inv_view_proj_0.data_0[int(0)][int(3)], (&kernelContext_4)->entryPointParams_g_frame_0->inv_view_proj_0.data_0[int(1)][int(3)], (&kernelContext_4)->entryPointParams_g_frame_0->inv_view_proj_0.data_0[int(2)][int(3)], (&kernelContext_4)->entryPointParams_g_frame_0->inv_view_proj_0.data_0[int(3)][int(3)]);

    float4 near_h_0 = (((float4(ndc_0, 0.0f, 1.0f)) * (_S94)));
    float4 far_h_0 = (((float4(ndc_0, 1.0f, 1.0f)) * (_S94)));



    float3 ray_origin_0 = (&kernelContext_4)->entryPointParams_g_frame_0->camera_pos_rel_0.xyz;
    float3 ray_dir_0 = normalize(far_h_0.xyz / float3(max(abs(far_h_0.w), 9.99999997475242708e-07f))  - near_h_0.xyz / float3(max(abs(near_h_0.w), 9.99999997475242708e-07f)) );

    thread RayDesc_0 primary_ray_0;
    (&primary_ray_0)->Origin_0 = ray_origin_0;
    (&primary_ray_0)->Direction_0 = ray_dir_0;
    (&primary_ray_0)->TMin_0 = 0.0099999997764825821f;
    (&primary_ray_0)->TMax_0 = _S88;

    thread raytracing::intersection_query<raytracing::triangle_data, raytracing::instancing> q_primary_0;
    (&q_primary_0)->reset({ (primary_ray_0.Origin_0), (primary_ray_0.Direction_0), (primary_ray_0.TMin_0), (primary_ray_0.TMax_0) }, ((&kernelContext_4)->entryPointParams_g_tlas_0), (primary_mask_0), _slang_ray_flags_to_intersection_params((1U)));
    for(;;)
    {

#line 526
        bool _S95 = ((&q_primary_0)->next());

#line 526
        if(_S95)
        {
        }
        else
        {

#line 526
            break;
        }

#line 526
    }

    uint _S96 = (_slang_committed_intersection_type_to_uint((&q_primary_0)->get_committed_intersection_type()));

#line 528
    if(_S96 != 1U)
    {

#line 528
        float3 _S97 = eval_sky_radiance_0(ray_dir_0, &kernelContext_4);

        (&kernelContext_4)->entryPointParams_g_out_noisy_radiance_0.write(float4(_S97 * float3(_S89) , 1.0f),_S91);

#line 530
        float4 _S98 = float4(1.0f, int(0), int(0), int(0));
        (&kernelContext_4)->entryPointParams_g_out_depth_0.write(_S98,_S91);
        (&kernelContext_4)->entryPointParams_g_out_motion_0.write(float4(0.0f, 0.0f, int(0), int(0)),_S91);
        float4 _S99 = float4(0.0f, 0.0f, 0.0f, 1.0f);

#line 533
        (&kernelContext_4)->entryPointParams_g_out_diffuse_albedo_0.write(_S99,_S91);
        (&kernelContext_4)->entryPointParams_g_out_specular_albedo_0.write(_S99,_S91);
        (&kernelContext_4)->entryPointParams_g_out_normal_0.write(float4(0.0f, 1.0f, 0.0f, 1.0f),_S91);
        (&kernelContext_4)->entryPointParams_g_out_roughness_0.write(_S98,_S91);

#line 536
        float4 _S100 = float4(0.0f, int(0), int(0), int(0));
        (&kernelContext_4)->entryPointParams_g_out_spec_hit_dist_0.write(_S100,_S91);
        (&kernelContext_4)->entryPointParams_g_out_reactive_0.write(_S100,_S91);
        return;
    }

#line 550
    uint _S101 = ((&q_primary_0)->get_committed_instance_id());
    uint _S102 = ((&q_primary_0)->get_committed_primitive_id());
    float2 _S103 = ((&q_primary_0)->get_committed_triangle_barycentric_coord());


    float _S104 = ((&q_primary_0)->get_committed_distance());

#line 555
    HitSurface_0 _S105 = unpack_triangle_hit_0((&kernelContext_4)->entryPointParams_g_vertices_0, (&kernelContext_4)->entryPointParams_g_instances_0, (&kernelContext_4)->entryPointParams_g_albedo_array_0, (&kernelContext_4)->entryPointParams_g_normal_array_0, (&kernelContext_4)->entryPointParams_g_orm_array_0, (&kernelContext_4)->entryPointParams_g_linear_sampler_0, _S101, _S102, _S103, ray_origin_0, ray_dir_0, _S104, &kernelContext_4);


    float3 view_dir_1 = - ray_dir_0;

#line 558
    float3 _S106 = float3(0.012000000104308128f) ;
    float3 bias_origin_0 = _S105.world_pos_0 + _S105.geo_normal_0 * _S106;
    float3 sun_dir_0 = normalize((&kernelContext_4)->entryPointParams_g_frame_0->sun_dir_intensity_0.xyz);
    float3 sun_rad_0 = (&kernelContext_4)->entryPointParams_g_frame_0->sun_color_ambient_0.xyz * float3((&kernelContext_4)->entryPointParams_g_frame_0->sun_dir_intensity_0.w) ;



    float3 jittered_sun_0 = sample_cone_direction_0(sun_dir_0, _S90.x, spatio_temporal_rand2_0(_S91, frame_idx_1, 1U));
    float3 _S107 = float3(0.0f, 0.0f, 0.0f);

#line 566
    float3 direct_radiance_0;
    if((dot(_S105.normal_0, jittered_sun_0)) > 0.0f)
    {

#line 568
        bool _S108 = trace_shadow_occluded_0((&kernelContext_4)->entryPointParams_g_tlas_0, bias_origin_0, jittered_sun_0, _S88, shadow_gi_mask_0);

#line 568
        if(!_S108)
        {

#line 568
            thread HitSurface_0 _S109 = _S105;

#line 568
            float3 _S110 = eval_ggx_light_0(&_S109, view_dir_1, jittered_sun_0, sun_rad_0);

#line 568
            direct_radiance_0 = _S110;

#line 568
        }
        else
        {

#line 568
            direct_radiance_0 = _S107;

#line 568
        }

#line 567
    }
    else
    {

#line 567
        direct_radiance_0 = _S107;

#line 567
    }

#line 567
    thread HitSurface_0 _S111 = _S105;

#line 567
    float3 _S112 = eval_direct_point_lights_rt_0((&kernelContext_4)->entryPointParams_g_tlas_0, &_S111, view_dir_1, bias_origin_0, shadow_gi_mask_0, &kernelContext_4);

#line 572
    float3 direct_radiance_1 = direct_radiance_0 + _S112;

#line 572
    float4 _S113 = (&kernelContext_4)->entryPointParams_g_frame_0->fog_color_density_0;


    float _S114 = max((&kernelContext_4)->entryPointParams_g_frame_0->fog_color_density_0.w, 0.0f);
    bool _S115 = _S114 > 0.0f;

#line 576
    float spec_hit_dist_0;

#line 576
    if(_S115)
    {

#line 576
        spec_hit_dist_0 = 0.5f;

#line 576
    }
    else
    {

#line 576
        spec_hit_dist_0 = 3.2000000476837158f;

#line 576
    }

#line 576
    float direct_cap_0;
    if(_S115)
    {

#line 577
        direct_cap_0 = 0.0f;

#line 577
    }
    else
    {

#line 577
        direct_cap_0 = 1.0f;

#line 577
    }

#line 577
    uint s_idx_0 = 0U;

#line 577
    float3 indirect_incoming_0 = _S107;

    for(;;)
    {

#line 579
        if(s_idx_0 < 4U)
        {
        }
        else
        {

#line 579
            break;
        }

#line 580
        float2 _S116 = spatio_temporal_rand2_0(_S91, frame_idx_1, 2U + s_idx_0 * 7U);

#line 580
        thread float2 u_gi_0 = _S116;
        u_gi_0.x = clamp((_S116.x + float(s_idx_0)) * 0.25f, 0.0f, 1.0f);
        float3 gi_dir_0 = sample_cosine_hemisphere_0(_S105.normal_0, u_gi_0);
        thread RayDesc_0 gi_ray_0;
        (&gi_ray_0)->Origin_0 = bias_origin_0;
        (&gi_ray_0)->Direction_0 = gi_dir_0;
        (&gi_ray_0)->TMin_0 = 0.0040000001899898052f;
        (&gi_ray_0)->TMax_0 = _S88;

        thread raytracing::intersection_query<raytracing::triangle_data, raytracing::instancing> q_gi_0;
        (&q_gi_0)->reset({ (gi_ray_0.Origin_0), (gi_ray_0.Direction_0), (gi_ray_0.TMin_0), (gi_ray_0.TMax_0) }, ((&kernelContext_4)->entryPointParams_g_tlas_0), (shadow_gi_mask_0), _slang_ray_flags_to_intersection_params((1U)));
        for(;;)
        {

#line 591
            bool _S117 = ((&q_gi_0)->next());

#line 591
            if(_S117)
            {
            }
            else
            {

#line 591
                break;
            }

#line 591
        }


        uint _S118 = (_slang_committed_intersection_type_to_uint((&q_gi_0)->get_committed_intersection_type()));

#line 594
        if(_S118 == 1U)
        {

#line 603
            uint _S119 = ((&q_gi_0)->get_committed_instance_id());
            uint _S120 = ((&q_gi_0)->get_committed_primitive_id());
            float2 _S121 = ((&q_gi_0)->get_committed_triangle_barycentric_coord());


            float _S122 = ((&q_gi_0)->get_committed_distance());

#line 608
            HitSurface_0 _S123 = unpack_triangle_hit_0((&kernelContext_4)->entryPointParams_g_vertices_0, (&kernelContext_4)->entryPointParams_g_instances_0, (&kernelContext_4)->entryPointParams_g_albedo_array_0, (&kernelContext_4)->entryPointParams_g_normal_array_0, (&kernelContext_4)->entryPointParams_g_orm_array_0, (&kernelContext_4)->entryPointParams_g_linear_sampler_0, _S119, _S120, _S121, bias_origin_0, gi_dir_0, _S122, &kernelContext_4);


            float _S124 = max(dot(_S123.normal_0, sun_dir_0), 0.0f);
            if(_S124 > 0.0f)
            {

#line 612
                bool _S125 = trace_shadow_occluded_0((&kernelContext_4)->entryPointParams_g_tlas_0, _S123.world_pos_0 + _S123.geo_normal_0 * _S106, sun_dir_0, _S88, shadow_gi_mask_0);

#line 612
                _S86 = !_S125;

#line 612
            }
            else
            {

#line 612
                _S86 = false;

#line 612
            }

#line 612
            if(_S86)
            {

#line 612
                sample_inc_0 = _S123.albedo_0 * float3(0.31830987334251404f)  * sun_rad_0 * float3(_S124) ;

#line 612
            }
            else
            {

#line 612
                sample_inc_0 = _S107;

#line 612
            }

#line 612
            thread HitSurface_0 _S126 = _S123;

#line 612
            float3 _S127 = eval_unshadowed_point_lights_diffuse_0(&_S126, &kernelContext_4);

#line 612
            float _S128;


            if(_S115)
            {

#line 615
                _S128 = 0.44999998807907104f;

#line 615
            }
            else
            {

#line 615
                _S128 = 3.2000000476837158f;

#line 615
            }

#line 615
            sample_inc_0 = _S123.emissive_0 * float3(direct_cap_0)  + (sample_inc_0 + clamp_radiance_0(_S127, _S128));

#line 594
        }
        else
        {

#line 594
            float3 _S129 = eval_sky_radiance_0(gi_dir_0, &kernelContext_4);

#line 594
            sample_inc_0 = _S129;

#line 594
        }

#line 620
        float3 indirect_incoming_1 = indirect_incoming_0 + clamp_radiance_0(sample_inc_0, spec_hit_dist_0);

#line 579
        s_idx_0 = s_idx_0 + 1U;

#line 579
        indirect_incoming_0 = indirect_incoming_1;

#line 579
    }

#line 624
    float3 diff_albedo_0 = _S105.albedo_0 * float3((1.0f - _S105.metallic_0)) ;
    float3 spec_f0_0 = mix(float3(0.039999999105930328f, 0.039999999105930328f, 0.039999999105930328f), _S105.albedo_0, float3(_S105.metallic_0) );

#line 625
    float3 _S130 = float3(_S90.y) ;
    float3 gi_radiance_0 = diff_albedo_0 * (indirect_incoming_0 * float3(0.25f) ) * _S130 * float3(_S105.ao_0) ;


    float rough_fade_0 = smoothstep(0.55000001192092896f, 0.23999999463558197f, _S105.roughness_2);
    float3 refl_ideal_0 = reflect(ray_dir_0, _S105.normal_0);

#line 630
    float3 _S131 = eval_sky_radiance_0(refl_ideal_0, &kernelContext_4);

#line 630
    float3 total_radiance_0;


    if(rough_fade_0 > 0.019999999552965164f)
    {
        float3 spec_dir_0 = sample_cone_direction_0(refl_ideal_0, _S105.roughness_2 * _S105.roughness_2 * 0.2800000011920929f, spatio_temporal_rand2_0(_S91, frame_idx_1, 3U));
        if((dot(spec_dir_0, _S105.normal_0)) <= 0.0f)
        {

#line 636
            sample_inc_0 = _S105.normal_0;

#line 636
        }
        else
        {

#line 636
            sample_inc_0 = spec_dir_0;

#line 636
        }


        thread RayDesc_0 spec_ray_0;
        (&spec_ray_0)->Origin_0 = bias_origin_0;
        (&spec_ray_0)->Direction_0 = sample_inc_0;
        (&spec_ray_0)->TMin_0 = 0.0040000001899898052f;
        (&spec_ray_0)->TMax_0 = _S88;

        thread raytracing::intersection_query<raytracing::triangle_data, raytracing::instancing> q_spec_0;
        (&q_spec_0)->reset({ (spec_ray_0.Origin_0), (spec_ray_0.Direction_0), (spec_ray_0.TMin_0), (spec_ray_0.TMax_0) }, ((&kernelContext_4)->entryPointParams_g_tlas_0), (shadow_gi_mask_0), _slang_ray_flags_to_intersection_params((1U)));
        for(;;)
        {

#line 647
            bool _S132 = ((&q_spec_0)->next());

#line 647
            if(_S132)
            {
            }
            else
            {

#line 647
                break;
            }

#line 647
        }


        uint _S133 = (_slang_committed_intersection_type_to_uint((&q_spec_0)->get_committed_intersection_type()));

#line 650
        if(_S133 == 1U)
        {

#line 651
            float spec_hit_dist_1 = ((&q_spec_0)->get_committed_distance());

#line 660
            uint _S134 = ((&q_spec_0)->get_committed_instance_id());
            uint _S135 = ((&q_spec_0)->get_committed_primitive_id());
            float2 _S136 = ((&q_spec_0)->get_committed_triangle_barycentric_coord());

#line 662
            HitSurface_0 _S137 = unpack_triangle_hit_0((&kernelContext_4)->entryPointParams_g_vertices_0, (&kernelContext_4)->entryPointParams_g_instances_0, (&kernelContext_4)->entryPointParams_g_albedo_array_0, (&kernelContext_4)->entryPointParams_g_normal_array_0, (&kernelContext_4)->entryPointParams_g_orm_array_0, (&kernelContext_4)->entryPointParams_g_linear_sampler_0, _S134, _S135, _S136, bias_origin_0, sample_inc_0, spec_hit_dist_1, &kernelContext_4);

#line 667
            float _S138 = max(dot(_S137.normal_0, sun_dir_0), 0.0f);

            if(_S138 > 0.0f)
            {

#line 669
                bool _S139 = trace_shadow_occluded_0((&kernelContext_4)->entryPointParams_g_tlas_0, _S137.world_pos_0 + _S137.geo_normal_0 * _S106, sun_dir_0, _S88, shadow_gi_mask_0);

#line 669
                _S86 = !_S139;

#line 669
            }
            else
            {

#line 669
                _S86 = false;

#line 669
            }

#line 669
            if(_S86)
            {

#line 669
                total_radiance_0 = _S137.albedo_0 * float3(0.31830987334251404f)  * sun_rad_0 * float3(_S138) ;

#line 669
            }
            else
            {

#line 669
                total_radiance_0 = _S107;

#line 669
            }

#line 669
            thread HitSurface_0 _S140 = _S137;

#line 669
            float3 _S141 = eval_unshadowed_point_lights_diffuse_0(&_S140, &kernelContext_4);


            if(_S115)
            {

#line 672
                spec_hit_dist_0 = 0.55000001192092896f;

#line 672
            }
            else
            {

#line 672
                spec_hit_dist_0 = 3.2000000476837158f;

#line 672
            }

#line 672
            float3 r_direct_0 = total_radiance_0 + clamp_radiance_0(_S141, spec_hit_dist_0);
            if(_S115)
            {

#line 673
                spec_hit_dist_0 = 0.55000001192092896f;

#line 673
            }
            else
            {

#line 673
                spec_hit_dist_0 = 4.1999998092651367f;

#line 673
            }

#line 673
            total_radiance_0 = clamp_radiance_0(_S137.emissive_0, spec_hit_dist_0) + r_direct_0;

#line 673
            spec_hit_dist_0 = spec_hit_dist_1;

#line 650
        }
        else
        {

#line 650
            float3 _S142 = eval_sky_radiance_0(sample_inc_0, &kernelContext_4);

#line 650
            total_radiance_0 = _S142;

#line 650
            spec_hit_dist_0 = 0.0f;

#line 650
        }

#line 678
        if(_S115)
        {

#line 678
            direct_cap_0 = 1.1499999761581421f;

#line 678
        }
        else
        {

#line 678
            direct_cap_0 = 4.1999998092651367f;

#line 678
        }

#line 678
        sample_inc_0 = mix(_S131, clamp_radiance_0(total_radiance_0, direct_cap_0), float3(rough_fade_0) );

#line 633
    }
    else
    {

#line 633
        sample_inc_0 = _S131;

#line 633
        spec_hit_dist_0 = 0.0f;

#line 633
    }

#line 682
    float _S143 = max(dot(_S105.normal_0, view_dir_1), 9.9999997473787516e-05f);

    float3 spec_radiance_0 = fresnel_schlick_0(_S143, spec_f0_0) * sample_inc_0 * float3((1.0f - _S105.roughness_2 * 0.72000002861022949f))  * _S130;

    if(_S115)
    {

#line 686
        direct_cap_0 = 2.5999999046325684f;

#line 686
    }
    else
    {

#line 686
        direct_cap_0 = 6.0f;

#line 686
    }
    float3 total_radiance_1 = _S105.emissive_0 + clamp_radiance_0(direct_radiance_1, direct_cap_0) + gi_radiance_0 + spec_radiance_0;
    uint mat_layer_0 = uint(max(_S105.mat_id_1, 0.0f) + 0.5f);

    if(_S115)
    {

#line 690
        if(mat_layer_0 == 4U)
        {

#line 690
            _S86 = true;

#line 690
        }
        else
        {

#line 690
            _S86 = mat_layer_0 == 6U;

#line 690
        }

#line 690
        if(_S86)
        {

#line 690
            _S86 = true;

#line 690
        }
        else
        {

#line 690
            _S86 = mat_layer_0 == 7U;

#line 690
        }

#line 690
        if(_S86)
        {

#line 690
            _S86 = true;

#line 690
        }
        else
        {

#line 690
            _S86 = mat_layer_0 == 12U;

#line 690
        }

#line 690
        if(_S86)
        {

#line 690
            _S86 = true;

#line 690
        }
        else
        {

#line 690
            _S86 = mat_layer_0 == 13U;

#line 690
        }

#line 690
    }
    else
    {

#line 690
        _S86 = false;

#line 690
    }

#line 690
    if(_S86)
    {

#line 691
        float rim_0 = pow(clamp(1.0f - _S143, 0.0f, 1.0f), 4.5999999046325684f);
        if(mat_layer_0 == 12U)
        {

#line 692
            total_radiance_0 = float3(0.029999999329447746f, 0.059999998658895493f, 0.10999999940395355f);

#line 692
        }
        else
        {

#line 692
            total_radiance_0 = float3(0.079999998211860657f, 0.14000000059604645f, 0.2800000011920929f);

#line 692
        }

#line 692
        total_radiance_0 = total_radiance_1 + float3(rim_0)  * total_radiance_0 * float3((0.34999999403953552f + 0.64999997615814209f * max(_S105.normal_0.y, 0.0f))) ;

#line 690
    }
    else
    {

#line 690
        total_radiance_0 = total_radiance_1;

#line 690
    }

#line 697
    if(_S115)
    {

#line 697
        total_radiance_0 = mix(total_radiance_0, _S113.xyz, float3(saturate((1.0f - exp(- length(_S105.world_pos_0 - ray_origin_0) * _S114 * (0.55000001192092896f + 0.44999998807907104f * exp(- max(_S105.world_pos_0.y, 0.0f) * 0.14000000059604645f)))) * 0.85000002384185791f)) );

#line 697
    }

#line 705
    float4 _S144 = float4(_S105.world_pos_0, 1.0f);

#line 705
    float4 curr_clip_0 = (((_S144) * (matrix<float,int(4),int(4)> ((&kernelContext_4)->entryPointParams_g_frame_0->view_proj_0.data_0[int(0)][int(0)], (&kernelContext_4)->entryPointParams_g_frame_0->view_proj_0.data_0[int(1)][int(0)], (&kernelContext_4)->entryPointParams_g_frame_0->view_proj_0.data_0[int(2)][int(0)], (&kernelContext_4)->entryPointParams_g_frame_0->view_proj_0.data_0[int(3)][int(0)], (&kernelContext_4)->entryPointParams_g_frame_0->view_proj_0.data_0[int(0)][int(1)], (&kernelContext_4)->entryPointParams_g_frame_0->view_proj_0.data_0[int(1)][int(1)], (&kernelContext_4)->entryPointParams_g_frame_0->view_proj_0.data_0[int(2)][int(1)], (&kernelContext_4)->entryPointParams_g_frame_0->view_proj_0.data_0[int(3)][int(1)], (&kernelContext_4)->entryPointParams_g_frame_0->view_proj_0.data_0[int(0)][int(2)], (&kernelContext_4)->entryPointParams_g_frame_0->view_proj_0.data_0[int(1)][int(2)], (&kernelContext_4)->entryPointParams_g_frame_0->view_proj_0.data_0[int(2)][int(2)], (&kernelContext_4)->entryPointParams_g_frame_0->view_proj_0.data_0[int(3)][int(2)], (&kernelContext_4)->entryPointParams_g_frame_0->view_proj_0.data_0[int(0)][int(3)], (&kernelContext_4)->entryPointParams_g_frame_0->view_proj_0.data_0[int(1)][int(3)], (&kernelContext_4)->entryPointParams_g_frame_0->view_proj_0.data_0[int(2)][int(3)], (&kernelContext_4)->entryPointParams_g_frame_0->view_proj_0.data_0[int(3)][int(3)]))));
    float ndc_depth_0 = clamp(curr_clip_0.z / max(curr_clip_0.w, 9.99999997475242708e-07f), 0.0f, 1.0f);

    float4 prev_clip_0 = (((_S144) * (matrix<float,int(4),int(4)> ((&kernelContext_4)->entryPointParams_g_frame_0->prev_view_proj_0.data_0[int(0)][int(0)], (&kernelContext_4)->entryPointParams_g_frame_0->prev_view_proj_0.data_0[int(1)][int(0)], (&kernelContext_4)->entryPointParams_g_frame_0->prev_view_proj_0.data_0[int(2)][int(0)], (&kernelContext_4)->entryPointParams_g_frame_0->prev_view_proj_0.data_0[int(3)][int(0)], (&kernelContext_4)->entryPointParams_g_frame_0->prev_view_proj_0.data_0[int(0)][int(1)], (&kernelContext_4)->entryPointParams_g_frame_0->prev_view_proj_0.data_0[int(1)][int(1)], (&kernelContext_4)->entryPointParams_g_frame_0->prev_view_proj_0.data_0[int(2)][int(1)], (&kernelContext_4)->entryPointParams_g_frame_0->prev_view_proj_0.data_0[int(3)][int(1)], (&kernelContext_4)->entryPointParams_g_frame_0->prev_view_proj_0.data_0[int(0)][int(2)], (&kernelContext_4)->entryPointParams_g_frame_0->prev_view_proj_0.data_0[int(1)][int(2)], (&kernelContext_4)->entryPointParams_g_frame_0->prev_view_proj_0.data_0[int(2)][int(2)], (&kernelContext_4)->entryPointParams_g_frame_0->prev_view_proj_0.data_0[int(3)][int(2)], (&kernelContext_4)->entryPointParams_g_frame_0->prev_view_proj_0.data_0[int(0)][int(3)], (&kernelContext_4)->entryPointParams_g_frame_0->prev_view_proj_0.data_0[int(1)][int(3)], (&kernelContext_4)->entryPointParams_g_frame_0->prev_view_proj_0.data_0[int(2)][int(3)], (&kernelContext_4)->entryPointParams_g_frame_0->prev_view_proj_0.data_0[int(3)][int(3)]))));
    float2 prev_ndc_0 = prev_clip_0.xy / float2(max(abs(prev_clip_0.w), 9.99999997475242708e-07f)) ;



    float2 motion_px_0 = float2(prev_ndc_0.x * 0.5f + 0.5f, 0.5f - prev_ndc_0.y * 0.5f) * _S93 - _S92;


    float reactive_0 = clamp(dot(_S105.emissive_0, float3(0.2125999927520752f, 0.71520000696182251f, 0.072200000286102295f)) * 0.34999999403953552f, 0.0f, 1.0f);

    (&kernelContext_4)->entryPointParams_g_out_noisy_radiance_0.write(float4(total_radiance_0 * float3(_S89) , 1.0f),_S91);
    (&kernelContext_4)->entryPointParams_g_out_depth_0.write(float4(ndc_depth_0, int(0), int(0), int(0)),_S91);
    (&kernelContext_4)->entryPointParams_g_out_motion_0.write(float4(motion_px_0[int(0)], motion_px_0[int(1)], int(0), int(0)),_S91);
    (&kernelContext_4)->entryPointParams_g_out_diffuse_albedo_0.write(float4(diff_albedo_0, 1.0f),_S91);
    (&kernelContext_4)->entryPointParams_g_out_specular_albedo_0.write(float4(spec_f0_0, 1.0f),_S91);
    (&kernelContext_4)->entryPointParams_g_out_normal_0.write(float4(_S105.normal_0, 1.0f),_S91);
    (&kernelContext_4)->entryPointParams_g_out_roughness_0.write(float4(_S105.roughness_2, int(0), int(0), int(0)),_S91);
    (&kernelContext_4)->entryPointParams_g_out_spec_hit_dist_0.write(float4(spec_hit_dist_0, int(0), int(0), int(0)),_S91);
    (&kernelContext_4)->entryPointParams_g_out_reactive_0.write(float4(reactive_0, int(0), int(0), int(0)),_S91);
    return;
}


#line 729
float3 aces_filmic_tonemap_0(float3 x_1)
{

#line 735
    return clamp(x_1 * (float3(2.5099999904632568f)  * x_1 + float3(0.029999999329447746f) ) / (x_1 * (float3(2.4300000667572021f)  * x_1 + float3(0.5899999737739563f) ) + float3(0.14000000059604645f) ), float3(0.0f) , float3(1.0f) );
}



[[kernel]] void cs_tonemap_to_rgba8(uint3 tid_1 [[thread_position_in_grid]], texture2d<float, access::sample> entryPointParams_g_hdr_in_1 [[texture(12)]], texture2d<float, access::write> entryPointParams_g_ldr_out_1 [[texture(13)]])
{

#line 741
    thread KernelContext_0 kernelContext_5;

#line 741
    (&kernelContext_5)->entryPointParams_g_hdr_in_0 = entryPointParams_g_hdr_in_1;

#line 741
    (&kernelContext_5)->entryPointParams_g_ldr_out_0 = entryPointParams_g_ldr_out_1;



    thread uint w_0;

#line 745
    thread uint h_2;
    (*((&w_0)) = (entryPointParams_g_ldr_out_1).get_width(0)),(*((&h_2)) = (entryPointParams_g_ldr_out_1).get_height(0));

#line 746
    bool _S145;
    if((tid_1.x) >= w_0)
    {

#line 747
        _S145 = true;

#line 747
    }
    else
    {

#line 747
        _S145 = (tid_1.y) >= h_2;

#line 747
    }

#line 747
    if(_S145)
    {

#line 748
        return;
    }
    uint2 _S146 = tid_1.xy;

#line 750
    int2 _S147 = int2(_S146);
    int2 _S148 = int2(int(w_0) - int(1), int(h_2) - int(1));
    int3 _S149 = int3(_S147, int(0));

#line 752
    float3 _S150 = float3(0.0f, 0.0f, 0.0f);

#line 752
    float3 _S151 = max((((&kernelContext_5)->entryPointParams_g_hdr_in_0).read(vec<uint,2>(((_S149)).xy), uint(((_S149)).z))).xyz, _S150);



    array<int2, int(4)> _S152 = { { int2(int(-2), int(0)), int2(int(2), int(0)), int2(int(0), int(-2)), int2(int(0), int(2)) } };

#line 756
    int i_2 = int(0);

#line 756
    float3 bloom_0 = _S150;
    for(;;)
    {

#line 757
        if(i_2 < int(4))
        {
        }
        else
        {

#line 757
            break;
        }
        int3 _S153 = int3(clamp(_S147 + _S152[i_2], int2(int(0), int(0)), _S148), int(0));

#line 759
        float3 _S154 = max((((&kernelContext_5)->entryPointParams_g_hdr_in_0).read(vec<uint,2>(((_S153)).xy), uint(((_S153)).z))).xyz, _S150);
        float l_0 = dot(_S154, float3(0.2125999927520752f, 0.71520000696182251f, 0.072200000286102295f));

        float3 bloom_1 = bloom_0 + _S154 * float3((max(l_0 - 0.94999998807907104f, 0.0f) / max(l_0, 9.9999997473787516e-05f)))  * float3(0.25f) ;

#line 757
        i_2 = i_2 + int(1);

#line 757
        bloom_0 = bloom_1;

#line 757
    }

#line 764
    float3 hdr_0 = _S151 + bloom_0 * float3(0.34000000357627869f) ;

#line 772
    float2 _S155 = float2(_S146);

#line 772
    float2 _S156 = float2(0.5f) ;
    float2 d_1 = (_S155 + _S156) / float2(float(w_0), float(h_2)) - _S156;

#line 779
    (&kernelContext_5)->entryPointParams_g_ldr_out_0.write(float4(saturate(pow(max(aces_filmic_tonemap_0(hdr_0 * mix(float3(0.92000001668930054f, 0.97000002861022949f, 1.0700000524520874f), float3(1.059999942779541f, 1.0099999904632568f, 0.93000000715255737f), float3(smoothstep(0.18000000715255737f, 1.3500000238418579f, dot(hdr_0, float3(0.2125999927520752f, 0.71520000696182251f, 0.072200000286102295f)))) ) * float3((1.0f - saturate(dot(d_1, d_1) * 0.47999998927116394f) * 0.14000000059604645f)) ), float3(0.0f) ), float3(0.45454543828964233f, 0.45454543828964233f, 0.45454543828964233f)) + float3(((fract(sin(dot(_S155, float2(12.989800453186035f, 78.233001708984375f))) * 43758.546875f) - 0.5f) / 255.0f)) ), 1.0f),_S146);
    return;
}

