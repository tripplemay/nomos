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
            

#line 108 "shaders/metal_hw_raytrace.slang"
struct HitSurface_0
{
    float3 world_pos_0;
    float3 normal_0;
    float3 albedo_0;
    float3 emissive_0;
    float metallic_0;
    float roughness_0;
    float mat_id_0;
};


#line 108
struct VertexData_natural_0
{
    packed_float4 pos_u_0;
    packed_float4 norm_v_0;
};


#line 108
struct _MatrixStorage_float4x4_ColMajornatural_0
{
    array<packed_float4, int(4)> data_0;
};


#line 108
struct RtInstanceData_natural_0
{
    _MatrixStorage_float4x4_ColMajornatural_0 model_0;
    packed_float4 base_color_0;
    packed_float4 metallic_roughness_mat_id_0;
    packed_uint4 mesh_meta_0;
};



HitSurface_0 unpack_triangle_hit_0(const VertexData_natural_0 device* vertices_0, const RtInstanceData_natural_0 device* instances_0, texture2d<float, access::sample> albedo_tex_0, sampler linear_sampler_0, uint inst_idx_0, uint prim_idx_0, float2 bary_0, float3 ray_origin_0, float3 ray_dir_0, float hit_t_0)
{

#line 130
    RtInstanceData_natural_0 inst_0 = instances_0[inst_idx_0];
    uint vbase_0 = (uint4(inst_0.mesh_meta_0) ).x + prim_idx_0 * 3U;
    VertexData_natural_0 v0_0 = vertices_0[vbase_0];
    VertexData_natural_0 v1_0 = vertices_0[vbase_0 + 1U];
    VertexData_natural_0 v2_0 = vertices_0[vbase_0 + 2U];

    float _S1 = bary_0.x;

#line 136
    float _S2 = bary_0.y;

#line 136
    float w0_0 = 1.0f - _S1 - _S2;

#line 136
    matrix<float,int(4),int(4)>  _S3 = matrix<float,int(4),int(4)> (inst_0.model_0.data_0[int(0)][int(0)], inst_0.model_0.data_0[int(1)][int(0)], inst_0.model_0.data_0[int(2)][int(0)], inst_0.model_0.data_0[int(3)][int(0)], inst_0.model_0.data_0[int(0)][int(1)], inst_0.model_0.data_0[int(1)][int(1)], inst_0.model_0.data_0[int(2)][int(1)], inst_0.model_0.data_0[int(3)][int(1)], inst_0.model_0.data_0[int(0)][int(2)], inst_0.model_0.data_0[int(1)][int(2)], inst_0.model_0.data_0[int(2)][int(2)], inst_0.model_0.data_0[int(3)][int(2)], inst_0.model_0.data_0[int(0)][int(3)], inst_0.model_0.data_0[int(1)][int(3)], inst_0.model_0.data_0[int(2)][int(3)], inst_0.model_0.data_0[int(3)][int(3)]);

#line 136
    float4 _S4 = float4(v0_0.pos_u_0) ;



    float3 wp0_0 = (((float4(_S4.xyz, 1.0f)) * (_S3))).xyz;

#line 140
    float4 _S5 = float4(v1_0.pos_u_0) ;

#line 140
    float4 _S6 = float4(v2_0.pos_u_0) ;



    float3 geo_n_0 = cross((((float4(_S5.xyz, 1.0f)) * (_S3))).xyz - wp0_0, (((float4(_S6.xyz, 1.0f)) * (_S3))).xyz - wp0_0);
    float n_len_0 = length(geo_n_0);

#line 145
    float3 n_0;
    if(n_len_0 > 1.00000001168609742e-07f)
    {

#line 146
        n_0 = geo_n_0 / float3(n_len_0) ;

#line 146
    }
    else
    {

#line 146
        n_0 = float3(0.0f, 1.0f, 0.0f);

#line 146
    }
    if((dot(n_0, - ray_dir_0)) < 0.0f)
    {

#line 147
        n_0 = - n_0;

#line 147
    }

#line 147
    float4 _S7 = float4(inst_0.metallic_roughness_mat_id_0) ;

#line 158
    float3 raw_color_0 = (float4(inst_0.base_color_0) ).xyz;
    float3 _S8 = float3(1.0f, 1.0f, 1.0f);

#line 159
    float3 base_albedo_0 = min(raw_color_0, _S8) * mix(_S8, ((albedo_tex_0).sample((linear_sampler_0), (float2(_S4.w, (float4(v0_0.norm_v_0) ).w) * float2(w0_0)  + float2(_S5.w, (float4(v1_0.norm_v_0) ).w) * float2(_S1)  + float2(_S6.w, (float4(v2_0.norm_v_0) ).w) * float2(_S2) ), level((0.0f)))).xyz, float3(saturate(_S7.z)) );
    float3 emissive_1 = max(raw_color_0 - _S8, float3(0.0f, 0.0f, 0.0f)) * float3(2.5f) ;

    thread HitSurface_0 s_0;
    (&s_0)->world_pos_0 = ray_origin_0 + ray_dir_0 * float3(hit_t_0) ;
    (&s_0)->normal_0 = n_0;
    (&s_0)->albedo_0 = base_albedo_0;
    (&s_0)->emissive_0 = emissive_1;
    (&s_0)->metallic_0 = saturate(_S7.x);
    (&s_0)->roughness_0 = clamp(_S7.y, 0.045000001788139343f, 1.0f);
    (&s_0)->mat_id_0 = _S7.w;
    return s_0;
}


#line 38
uint pcg_hash_0(uint v_0)
{

#line 39
    uint state_0 = v_0 * 747796405U + 2891336453U;
    uint word_0 = ((state_0 >> ((state_0 >> 28U) + 4U)) ^ state_0) * 277803737U;
    return (word_0 >> 22U) ^ word_0;
}


float2 spatio_temporal_rand2_0(uint2 px_0, uint frame_idx_0, uint salt_0)
{

#line 46
    uint h_0 = pcg_hash_0(((px_0.x * 1973U) ^ (px_0.y * 9277U)) ^ (salt_0 * 26699U + 1013904223U));

    float f_0 = float(frame_idx_0);
    return fract(float2(float(h_0 & 65535U), float((h_0 >> 16U) & 65535U)) / float2(6.5536e+04f)  + float2(f_0 * 0.75487768650054932f, f_0 * 0.56984031200408936f));
}

void build_onb_0(float3 n_1, float3 thread* t_0, float3 thread* b_0)
{

#line 52
    float3 up_0;
    if((abs(n_1.y)) < 0.99900001287460327f)
    {

#line 53
        up_0 = float3(0.0f, 1.0f, 0.0f);

#line 53
    }
    else
    {

#line 53
        up_0 = float3(1.0f, 0.0f, 0.0f);

#line 53
    }
    float3 _S9 = normalize(cross(up_0, n_1));

#line 54
    *t_0 = _S9;
    *b_0 = cross(n_1, _S9);
    return;
}


#line 69
float3 sample_cone_direction_0(float3 axis_0, float half_angle_rad_0, float2 u_0)
{

#line 70
    if(half_angle_rad_0 <= 9.9999997473787516e-06f)
    {

#line 71
        return axis_0;
    }
    float r_0 = sqrt(clamp(u_0.x, 0.0f, 1.0f)) * half_angle_rad_0;
    float phi_0 = 6.2831854820251465f * u_0.y;
    thread float3 t_1;

#line 75
    thread float3 b_1;
    build_onb_0(axis_0, &t_1, &b_1);
    return normalize(axis_0 + (t_1 * float3(cos(phi_0))  + b_1 * float3(sin(phi_0)) ) * float3(r_0) );
}


#line 21251 "hlsl.meta.slang"
struct RayDesc_0
{
    float3 Origin_0;
    float TMin_0;
    float3 Direction_0;
    float TMax_0;
};


#line 173 "shaders/metal_hw_raytrace.slang"
bool trace_shadow_occluded_0(metal::raytracing::acceleration_structure<metal::raytracing::instancing> tlas_0, float3 origin_0, float3 dir_0, float max_dist_0, uint mask_0)
{

#line 180
    thread RayDesc_0 ray_0;
    (&ray_0)->Origin_0 = origin_0;
    (&ray_0)->Direction_0 = dir_0;
    (&ray_0)->TMin_0 = 0.0040000001899898052f;
    (&ray_0)->TMax_0 = max_dist_0;

    thread raytracing::intersection_query<raytracing::triangle_data, raytracing::instancing> q_0;
    (&q_0)->reset({ (ray_0.Origin_0), (ray_0.Direction_0), (ray_0.TMin_0), (ray_0.TMax_0) }, (tlas_0), (mask_0), _slang_ray_flags_to_intersection_params((5U)));
    for(;;)
    {

#line 188
        bool _S10 = ((&q_0)->next());

#line 188
        if(_S10)
        {
        }
        else
        {

#line 188
            break;
        }

#line 188
    }
    uint _S11 = (_slang_committed_intersection_type_to_uint((&q_0)->get_committed_intersection_type()));

#line 189
    return _S11 == 1U;
}


#line 91
float distribution_ggx_0(float n_dot_h_0, float roughness_1)
{

#line 92
    float a_0 = roughness_1 * roughness_1;
    float a2_0 = a_0 * a_0;
    float denom_0 = n_dot_h_0 * n_dot_h_0 * (a2_0 - 1.0f) + 1.0f;
    return a2_0 / max(3.1415927410125732f * denom_0 * denom_0, 9.9999997473787516e-06f);
}

float geometry_schlick_ggx_0(float n_dot_v_0, float roughness_2)
{

#line 99
    float r_1 = roughness_2 + 1.0f;
    float k_0 = r_1 * r_1 / 8.0f;
    return n_dot_v_0 / max(n_dot_v_0 * (1.0f - k_0) + k_0, 9.9999997473787516e-06f);
}

float3 fresnel_schlick_0(float cos_theta_0, float3 f0_0)
{

#line 105
    return f0_0 + (float3(1.0f)  - f0_0) * float3(pow(clamp(1.0f - cos_theta_0, 0.0f, 1.0f), 5.0f)) ;
}


#line 58
float3 sample_cosine_hemisphere_0(float3 n_2, float2 u_1)
{

#line 59
    float _S12 = u_1.x;

#line 59
    float r_2 = sqrt(clamp(_S12, 0.0f, 1.0f));
    float phi_1 = 6.2831854820251465f * u_1.y;
    float x_0 = r_2 * cos(phi_1);
    float y_0 = r_2 * sin(phi_1);
    float z_0 = sqrt(max(0.0f, 1.0f - _S12));
    thread float3 t_2;

#line 64
    thread float3 b_2;
    build_onb_0(n_2, &t_2, &b_2);
    return normalize(t_2 * float3(x_0)  + b_2 * float3(y_0)  + n_2 * float3(z_0) );
}


#line 3023 "core.meta.slang"
struct _MatrixStorage_float4x4_ColMajornatural_1
{
    array<float4, int(4)> data_1;
};


#line 3023
struct RtFrameUniforms_natural_0
{
    _MatrixStorage_float4x4_ColMajornatural_1 view_proj_0;
    _MatrixStorage_float4x4_ColMajornatural_1 inv_view_proj_0;
    _MatrixStorage_float4x4_ColMajornatural_1 prev_view_proj_0;
    float4 camera_pos_rel_0;
    float4 sun_dir_intensity_0;
    float4 sun_color_ambient_0;
    float4 rt_params_0;
    uint4 frame_dims_masks_0;
};


#line 444 "shaders/metal_hw_raytrace.slang"
struct KernelContext_0
{
    RtFrameUniforms_natural_0 constant* entryPointParams_g_frame_0;
    metal::raytracing::acceleration_structure<metal::raytracing::instancing> entryPointParams_g_tlas_0;
    const VertexData_natural_0 device* entryPointParams_g_vertices_0;
    const RtInstanceData_natural_0 device* entryPointParams_g_instances_0;
    texture2d<float, access::sample> entryPointParams_g_albedo_tex_0;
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
    texture2d<float, access::sample> entryPointParams_g_hdr_in_0;
    texture2d<float, access::write> entryPointParams_g_ldr_out_0;
};


#line 444
float3 eval_sky_radiance_0(float3 _S13, KernelContext_0 thread* kernelContext_0)
{

#line 88
    return (mix(float3(0.064999997615814209f, 0.085000000894069672f, 0.13500000536441803f), float3(0.23999999463558197f, 0.34000000357627869f, 0.54000002145767212f), float3(pow(clamp(0.5f * _S13.y + 0.5f, 0.0f, 1.0f), 0.75f)) ) + kernelContext_0->entryPointParams_g_frame_0->sun_color_ambient_0.xyz * float3(pow(max(dot(_S13, normalize(kernelContext_0->entryPointParams_g_frame_0->sun_dir_intensity_0.xyz)), 0.0f), 48.0f))  * float3(0.64999997615814209f) ) * float3(max(kernelContext_0->entryPointParams_g_frame_0->sun_color_ambient_0.w, 0.0f)) ;
}


#line 88
float3 eval_direct_sun_pbr_0(const HitSurface_0 thread* _S14, float3 _S15, float3 _S16, KernelContext_0 thread* kernelContext_1)
{

#line 88
    float3 _S17 = _S14->normal_0;

#line 193
    float _S18 = max(dot(_S14->normal_0, _S16), 0.0f);
    if(_S18 <= 0.0f)
    {

#line 195
        return float3(0.0f, 0.0f, 0.0f);
    }
    float3 h_1 = normalize(_S15 + _S16);
    float _S19 = max(dot(_S17, _S15), 9.9999997473787516e-05f);

#line 206
    float3 f_1 = fresnel_schlick_0(max(dot(h_1, _S15), 0.0f), mix(float3(0.039999999105930328f, 0.039999999105930328f, 0.039999999105930328f), _S14->albedo_0, float3(_S14->metallic_0) ));

#line 212
    return ((float3(1.0f)  - f_1) * float3((1.0f - _S14->metallic_0))  * _S14->albedo_0 * float3(0.31830987334251404f)  + float3((distribution_ggx_0(max(dot(_S17, h_1), 0.0f), _S14->roughness_0) * (geometry_schlick_ggx_0(_S19, _S14->roughness_0) * geometry_schlick_ggx_0(_S18, _S14->roughness_0))))  * f_1 / float3(max(4.0f * _S19 * _S18, 9.9999997473787516e-05f)) ) * (kernelContext_1->entryPointParams_g_frame_0->sun_color_ambient_0.xyz * float3(kernelContext_1->entryPointParams_g_frame_0->sun_dir_intensity_0.w) ) * float3(_S18) ;
}



[[kernel]] void cs_hw_raytrace(uint3 tid_0 [[thread_position_in_grid]], RtFrameUniforms_natural_0 constant* entryPointParams_g_frame_1 [[buffer(0)]], metal::raytracing::acceleration_structure<metal::raytracing::instancing> entryPointParams_g_tlas_1 [[buffer(1)]], const VertexData_natural_0 device* entryPointParams_g_vertices_1 [[buffer(2)]], const RtInstanceData_natural_0 device* entryPointParams_g_instances_1 [[buffer(3)]], texture2d<float, access::sample> entryPointParams_g_albedo_tex_1 [[texture(0)]], sampler entryPointParams_g_linear_sampler_1 [[sampler(0)]], texture2d<float, access::write> entryPointParams_g_out_noisy_radiance_1 [[texture(1)]], texture2d<float, access::write> entryPointParams_g_out_depth_1 [[texture(2)]], texture2d<float, access::write> entryPointParams_g_out_motion_1 [[texture(3)]], texture2d<float, access::write> entryPointParams_g_out_diffuse_albedo_1 [[texture(4)]], texture2d<float, access::write> entryPointParams_g_out_specular_albedo_1 [[texture(5)]], texture2d<float, access::write> entryPointParams_g_out_normal_1 [[texture(6)]], texture2d<float, access::write> entryPointParams_g_out_roughness_1 [[texture(7)]], texture2d<float, access::write> entryPointParams_g_out_spec_hit_dist_1 [[texture(8)]], texture2d<float, access::write> entryPointParams_g_out_reactive_1 [[texture(9)]])
{

#line 218
    thread KernelContext_0 kernelContext_2;

#line 218
    (&kernelContext_2)->entryPointParams_g_frame_0 = entryPointParams_g_frame_1;

#line 218
    (&kernelContext_2)->entryPointParams_g_tlas_0 = entryPointParams_g_tlas_1;

#line 218
    (&kernelContext_2)->entryPointParams_g_vertices_0 = entryPointParams_g_vertices_1;

#line 218
    (&kernelContext_2)->entryPointParams_g_instances_0 = entryPointParams_g_instances_1;

#line 218
    (&kernelContext_2)->entryPointParams_g_albedo_tex_0 = entryPointParams_g_albedo_tex_1;

#line 218
    (&kernelContext_2)->entryPointParams_g_linear_sampler_0 = entryPointParams_g_linear_sampler_1;

#line 218
    (&kernelContext_2)->entryPointParams_g_out_noisy_radiance_0 = entryPointParams_g_out_noisy_radiance_1;

#line 218
    (&kernelContext_2)->entryPointParams_g_out_depth_0 = entryPointParams_g_out_depth_1;

#line 218
    (&kernelContext_2)->entryPointParams_g_out_motion_0 = entryPointParams_g_out_motion_1;

#line 218
    (&kernelContext_2)->entryPointParams_g_out_diffuse_albedo_0 = entryPointParams_g_out_diffuse_albedo_1;

#line 218
    (&kernelContext_2)->entryPointParams_g_out_specular_albedo_0 = entryPointParams_g_out_specular_albedo_1;

#line 218
    (&kernelContext_2)->entryPointParams_g_out_normal_0 = entryPointParams_g_out_normal_1;

#line 218
    (&kernelContext_2)->entryPointParams_g_out_roughness_0 = entryPointParams_g_out_roughness_1;

#line 218
    (&kernelContext_2)->entryPointParams_g_out_spec_hit_dist_0 = entryPointParams_g_out_spec_hit_dist_1;

#line 218
    (&kernelContext_2)->entryPointParams_g_out_reactive_0 = entryPointParams_g_out_reactive_1;

#line 218
    uint4 _S20 = entryPointParams_g_frame_1->frame_dims_masks_0;

#line 236
    uint width_0 = entryPointParams_g_frame_1->frame_dims_masks_0.x;
    uint height_0 = entryPointParams_g_frame_1->frame_dims_masks_0.y;

#line 237
    bool _S21;
    if((tid_0.x) >= width_0)
    {

#line 238
        _S21 = true;

#line 238
    }
    else
    {

#line 238
        _S21 = (tid_0.y) >= height_0;

#line 238
    }

#line 238
    if(_S21)
    {

#line 239
        return;
    }

    uint frame_idx_1 = _S20.z;
    uint _S22 = _S20.w;

#line 243
    uint primary_mask_0 = _S22 & 255U;
    uint shadow_gi_mask_0 = (_S22 >> 8U) & 255U;
    float _S23 = max((&kernelContext_2)->entryPointParams_g_frame_0->camera_pos_rel_0.w, 200.0f);

#line 245
    float4 _S24 = (&kernelContext_2)->entryPointParams_g_frame_0->rt_params_0;


    uint2 _S25 = tid_0.xy;

#line 248
    float2 _S26 = float2(_S25) + float2(0.5f) ;
    float2 _S27 = float2(float(width_0), float(height_0));

#line 249
    float2 uv_0 = (_S26 + (&kernelContext_2)->entryPointParams_g_frame_0->rt_params_0.zw) / _S27;
    float2 ndc_0 = float2(uv_0.x * 2.0f - 1.0f, 1.0f - uv_0.y * 2.0f);

#line 250
    matrix<float,int(4),int(4)>  _S28 = matrix<float,int(4),int(4)> ((&kernelContext_2)->entryPointParams_g_frame_0->inv_view_proj_0.data_1[int(0)][int(0)], (&kernelContext_2)->entryPointParams_g_frame_0->inv_view_proj_0.data_1[int(1)][int(0)], (&kernelContext_2)->entryPointParams_g_frame_0->inv_view_proj_0.data_1[int(2)][int(0)], (&kernelContext_2)->entryPointParams_g_frame_0->inv_view_proj_0.data_1[int(3)][int(0)], (&kernelContext_2)->entryPointParams_g_frame_0->inv_view_proj_0.data_1[int(0)][int(1)], (&kernelContext_2)->entryPointParams_g_frame_0->inv_view_proj_0.data_1[int(1)][int(1)], (&kernelContext_2)->entryPointParams_g_frame_0->inv_view_proj_0.data_1[int(2)][int(1)], (&kernelContext_2)->entryPointParams_g_frame_0->inv_view_proj_0.data_1[int(3)][int(1)], (&kernelContext_2)->entryPointParams_g_frame_0->inv_view_proj_0.data_1[int(0)][int(2)], (&kernelContext_2)->entryPointParams_g_frame_0->inv_view_proj_0.data_1[int(1)][int(2)], (&kernelContext_2)->entryPointParams_g_frame_0->inv_view_proj_0.data_1[int(2)][int(2)], (&kernelContext_2)->entryPointParams_g_frame_0->inv_view_proj_0.data_1[int(3)][int(2)], (&kernelContext_2)->entryPointParams_g_frame_0->inv_view_proj_0.data_1[int(0)][int(3)], (&kernelContext_2)->entryPointParams_g_frame_0->inv_view_proj_0.data_1[int(1)][int(3)], (&kernelContext_2)->entryPointParams_g_frame_0->inv_view_proj_0.data_1[int(2)][int(3)], (&kernelContext_2)->entryPointParams_g_frame_0->inv_view_proj_0.data_1[int(3)][int(3)]);

    float4 near_h_0 = (((float4(ndc_0, 0.0f, 1.0f)) * (_S28)));
    float4 far_h_0 = (((float4(ndc_0, 1.0f, 1.0f)) * (_S28)));



    float3 ray_origin_1 = (&kernelContext_2)->entryPointParams_g_frame_0->camera_pos_rel_0.xyz;
    float3 ray_dir_1 = normalize(far_h_0.xyz / float3(max(abs(far_h_0.w), 9.99999997475242708e-07f))  - near_h_0.xyz / float3(max(abs(near_h_0.w), 9.99999997475242708e-07f)) );

    thread RayDesc_0 primary_ray_0;
    (&primary_ray_0)->Origin_0 = ray_origin_1;
    (&primary_ray_0)->Direction_0 = ray_dir_1;
    (&primary_ray_0)->TMin_0 = 0.0099999997764825821f;
    (&primary_ray_0)->TMax_0 = _S23;

    thread raytracing::intersection_query<raytracing::triangle_data, raytracing::instancing> q_primary_0;
    (&q_primary_0)->reset({ (primary_ray_0.Origin_0), (primary_ray_0.Direction_0), (primary_ray_0.TMin_0), (primary_ray_0.TMax_0) }, ((&kernelContext_2)->entryPointParams_g_tlas_0), (primary_mask_0), _slang_ray_flags_to_intersection_params((1U)));
    for(;;)
    {

#line 268
        bool _S29 = ((&q_primary_0)->next());

#line 268
        if(_S29)
        {
        }
        else
        {

#line 268
            break;
        }

#line 268
    }

    uint _S30 = (_slang_committed_intersection_type_to_uint((&q_primary_0)->get_committed_intersection_type()));

#line 270
    if(_S30 != 1U)
    {

#line 270
        float3 _S31 = eval_sky_radiance_0(ray_dir_1, &kernelContext_2);

        (&kernelContext_2)->entryPointParams_g_out_noisy_radiance_0.write(float4(_S31, 1.0f),_S25);

#line 272
        float4 _S32 = float4(1.0f, int(0), int(0), int(0));
        (&kernelContext_2)->entryPointParams_g_out_depth_0.write(_S32,_S25);
        (&kernelContext_2)->entryPointParams_g_out_motion_0.write(float4(0.0f, 0.0f, int(0), int(0)),_S25);
        float4 _S33 = float4(0.0f, 0.0f, 0.0f, 1.0f);

#line 275
        (&kernelContext_2)->entryPointParams_g_out_diffuse_albedo_0.write(_S33,_S25);
        (&kernelContext_2)->entryPointParams_g_out_specular_albedo_0.write(_S33,_S25);
        (&kernelContext_2)->entryPointParams_g_out_normal_0.write(float4(0.0f, 1.0f, 0.0f, 1.0f),_S25);
        (&kernelContext_2)->entryPointParams_g_out_roughness_0.write(_S32,_S25);

#line 278
        float4 _S34 = float4(0.0f, int(0), int(0), int(0));
        (&kernelContext_2)->entryPointParams_g_out_spec_hit_dist_0.write(_S34,_S25);
        (&kernelContext_2)->entryPointParams_g_out_reactive_0.write(_S34,_S25);
        return;
    }

#line 289
    uint _S35 = ((&q_primary_0)->get_committed_instance_id());
    uint _S36 = ((&q_primary_0)->get_committed_primitive_id());
    float2 _S37 = ((&q_primary_0)->get_committed_triangle_barycentric_coord());


    float _S38 = ((&q_primary_0)->get_committed_distance());

#line 294
    HitSurface_0 _S39 = unpack_triangle_hit_0((&kernelContext_2)->entryPointParams_g_vertices_0, (&kernelContext_2)->entryPointParams_g_instances_0, (&kernelContext_2)->entryPointParams_g_albedo_tex_0, (&kernelContext_2)->entryPointParams_g_linear_sampler_0, _S35, _S36, _S37, ray_origin_1, ray_dir_1, _S38);


    float3 view_dir_0 = - ray_dir_1;

#line 297
    float3 _S40 = float3(0.0040000001899898052f) ;
    float3 bias_origin_0 = _S39.world_pos_0 + _S39.normal_0 * _S40;

#line 298
    float4 _S41 = (&kernelContext_2)->entryPointParams_g_frame_0->sun_dir_intensity_0;
    float3 sun_dir_0 = normalize((&kernelContext_2)->entryPointParams_g_frame_0->sun_dir_intensity_0.xyz);



    float3 jittered_sun_0 = sample_cone_direction_0(sun_dir_0, _S24.x, spatio_temporal_rand2_0(_S25, frame_idx_1, 1U));
    float3 _S42 = float3(0.0f, 0.0f, 0.0f);

#line 304
    float3 direct_radiance_0;
    if((dot(_S39.normal_0, jittered_sun_0)) > 0.0f)
    {

#line 306
        bool _S43 = trace_shadow_occluded_0((&kernelContext_2)->entryPointParams_g_tlas_0, bias_origin_0, jittered_sun_0, _S23, shadow_gi_mask_0);

#line 306
        if(!_S43)
        {

#line 306
            thread HitSurface_0 _S44 = _S39;

#line 306
            float3 _S45 = eval_direct_sun_pbr_0(&_S44, view_dir_0, jittered_sun_0, &kernelContext_2);

#line 306
            direct_radiance_0 = _S45;

#line 306
        }
        else
        {

#line 306
            direct_radiance_0 = _S42;

#line 306
        }

#line 305
    }
    else
    {

#line 305
        direct_radiance_0 = _S42;

#line 305
    }

#line 313
    float3 gi_dir_0 = sample_cosine_hemisphere_0(_S39.normal_0, spatio_temporal_rand2_0(_S25, frame_idx_1, 2U));
    thread RayDesc_0 gi_ray_0;
    (&gi_ray_0)->Origin_0 = bias_origin_0;
    (&gi_ray_0)->Direction_0 = gi_dir_0;
    (&gi_ray_0)->TMin_0 = 0.0040000001899898052f;
    (&gi_ray_0)->TMax_0 = _S23;

    thread raytracing::intersection_query<raytracing::triangle_data, raytracing::instancing> q_gi_0;
    (&q_gi_0)->reset({ (gi_ray_0.Origin_0), (gi_ray_0.Direction_0), (gi_ray_0.TMin_0), (gi_ray_0.TMax_0) }, ((&kernelContext_2)->entryPointParams_g_tlas_0), (shadow_gi_mask_0), _slang_ray_flags_to_intersection_params((1U)));
    for(;;)
    {

#line 322
        bool _S46 = ((&q_gi_0)->next());

#line 322
        if(_S46)
        {
        }
        else
        {

#line 322
            break;
        }

#line 322
    }


    uint _S47 = (_slang_committed_intersection_type_to_uint((&q_gi_0)->get_committed_intersection_type()));

#line 325
    float3 indirect_incoming_0;

#line 325
    if(_S47 == 1U)
    {

#line 331
        uint _S48 = ((&q_gi_0)->get_committed_instance_id());
        uint _S49 = ((&q_gi_0)->get_committed_primitive_id());
        float2 _S50 = ((&q_gi_0)->get_committed_triangle_barycentric_coord());


        float _S51 = ((&q_gi_0)->get_committed_distance());

#line 336
        HitSurface_0 _S52 = unpack_triangle_hit_0((&kernelContext_2)->entryPointParams_g_vertices_0, (&kernelContext_2)->entryPointParams_g_instances_0, (&kernelContext_2)->entryPointParams_g_albedo_tex_0, (&kernelContext_2)->entryPointParams_g_linear_sampler_0, _S48, _S49, _S50, bias_origin_0, gi_dir_0, _S51);


        float _S53 = max(dot(_S52.normal_0, sun_dir_0), 0.0f);
        if(_S53 > 0.0f)
        {

#line 341
            bool _S54 = trace_shadow_occluded_0((&kernelContext_2)->entryPointParams_g_tlas_0, _S52.world_pos_0 + _S52.normal_0 * _S40, sun_dir_0, _S23, shadow_gi_mask_0);

#line 341
            if(!_S54)
            {

#line 341
                indirect_incoming_0 = _S52.albedo_0 * float3(0.31830987334251404f)  * ((&kernelContext_2)->entryPointParams_g_frame_0->sun_color_ambient_0.xyz * float3(_S41.w) ) * float3(_S53) ;

#line 341
            }
            else
            {

#line 341
                indirect_incoming_0 = _S42;

#line 341
            }

#line 340
        }
        else
        {

#line 340
            indirect_incoming_0 = _S42;

#line 340
        }

#line 340
        indirect_incoming_0 = _S52.emissive_0 + indirect_incoming_0;

#line 325
    }
    else
    {

#line 325
        float3 _S55 = eval_sky_radiance_0(gi_dir_0, &kernelContext_2);

#line 325
        indirect_incoming_0 = _S55;

#line 325
    }

#line 352
    float3 diff_albedo_0 = _S39.albedo_0 * float3((1.0f - _S39.metallic_0)) ;
    float3 spec_f0_0 = mix(float3(0.039999999105930328f, 0.039999999105930328f, 0.039999999105930328f), _S39.albedo_0, float3(_S39.metallic_0) );

#line 353
    float3 _S56 = float3(_S24.y) ;
    float3 gi_radiance_0 = diff_albedo_0 * indirect_incoming_0 * _S56;

#line 354
    float _S57 = _S39.roughness_0;

#line 359
    float3 spec_dir_0 = sample_cone_direction_0(reflect(ray_dir_1, _S39.normal_0), _S57 * _S57 * 0.44999998807907104f, spatio_temporal_rand2_0(_S25, frame_idx_1, 3U));

#line 359
    float3 spec_dir_1;
    if((dot(spec_dir_0, _S39.normal_0)) <= 0.0f)
    {

#line 360
        spec_dir_1 = _S39.normal_0;

#line 360
    }
    else
    {

#line 360
        spec_dir_1 = spec_dir_0;

#line 360
    }



    thread RayDesc_0 spec_ray_0;
    (&spec_ray_0)->Origin_0 = bias_origin_0;
    (&spec_ray_0)->Direction_0 = spec_dir_1;
    (&spec_ray_0)->TMin_0 = 0.0040000001899898052f;
    (&spec_ray_0)->TMax_0 = _S23;

    thread raytracing::intersection_query<raytracing::triangle_data, raytracing::instancing> q_spec_0;
    (&q_spec_0)->reset({ (spec_ray_0.Origin_0), (spec_ray_0.Direction_0), (spec_ray_0.TMin_0), (spec_ray_0.TMax_0) }, ((&kernelContext_2)->entryPointParams_g_tlas_0), (shadow_gi_mask_0), _slang_ray_flags_to_intersection_params((1U)));
    for(;;)
    {

#line 372
        bool _S58 = ((&q_spec_0)->next());

#line 372
        if(_S58)
        {
        }
        else
        {

#line 372
            break;
        }

#line 372
    }



    uint _S59 = (_slang_committed_intersection_type_to_uint((&q_spec_0)->get_committed_intersection_type()));

#line 376
    float3 spec_incoming_0;

#line 376
    float spec_hit_dist_0;

#line 376
    if(_S59 == 1U)
    {

#line 377
        float spec_hit_dist_1 = ((&q_spec_0)->get_committed_distance());

#line 383
        uint _S60 = ((&q_spec_0)->get_committed_instance_id());
        uint _S61 = ((&q_spec_0)->get_committed_primitive_id());
        float2 _S62 = ((&q_spec_0)->get_committed_triangle_barycentric_coord());

#line 385
        HitSurface_0 _S63 = unpack_triangle_hit_0((&kernelContext_2)->entryPointParams_g_vertices_0, (&kernelContext_2)->entryPointParams_g_instances_0, (&kernelContext_2)->entryPointParams_g_albedo_tex_0, (&kernelContext_2)->entryPointParams_g_linear_sampler_0, _S60, _S61, _S62, bias_origin_0, spec_dir_1, spec_hit_dist_1);

#line 390
        float _S64 = max(dot(_S63.normal_0, sun_dir_0), 0.0f);

        if(_S64 > 0.0f)
        {

#line 392
            bool _S65 = trace_shadow_occluded_0((&kernelContext_2)->entryPointParams_g_tlas_0, _S63.world_pos_0 + _S63.normal_0 * _S40, sun_dir_0, _S23, shadow_gi_mask_0);

#line 392
            _S21 = !_S65;

#line 392
        }
        else
        {

#line 392
            _S21 = false;

#line 392
        }

#line 392
        if(_S21)
        {

#line 392
            spec_incoming_0 = _S63.albedo_0 * float3(0.31830987334251404f)  * ((&kernelContext_2)->entryPointParams_g_frame_0->sun_color_ambient_0.xyz * float3(_S41.w) ) * float3(_S64) ;

#line 392
        }
        else
        {

#line 392
            spec_incoming_0 = _S42;

#line 392
        }

#line 392
        spec_incoming_0 = _S63.emissive_0 + spec_incoming_0;

#line 392
        spec_hit_dist_0 = spec_hit_dist_1;

#line 376
    }
    else
    {

#line 376
        float3 _S66 = eval_sky_radiance_0(spec_dir_1, &kernelContext_2);

#line 376
        spec_incoming_0 = _S66;

#line 376
        spec_hit_dist_0 = 0.0f;

#line 376
    }

#line 409
    float4 _S67 = float4(_S39.world_pos_0, 1.0f);

#line 409
    float4 curr_clip_0 = (((_S67) * (matrix<float,int(4),int(4)> ((&kernelContext_2)->entryPointParams_g_frame_0->view_proj_0.data_1[int(0)][int(0)], (&kernelContext_2)->entryPointParams_g_frame_0->view_proj_0.data_1[int(1)][int(0)], (&kernelContext_2)->entryPointParams_g_frame_0->view_proj_0.data_1[int(2)][int(0)], (&kernelContext_2)->entryPointParams_g_frame_0->view_proj_0.data_1[int(3)][int(0)], (&kernelContext_2)->entryPointParams_g_frame_0->view_proj_0.data_1[int(0)][int(1)], (&kernelContext_2)->entryPointParams_g_frame_0->view_proj_0.data_1[int(1)][int(1)], (&kernelContext_2)->entryPointParams_g_frame_0->view_proj_0.data_1[int(2)][int(1)], (&kernelContext_2)->entryPointParams_g_frame_0->view_proj_0.data_1[int(3)][int(1)], (&kernelContext_2)->entryPointParams_g_frame_0->view_proj_0.data_1[int(0)][int(2)], (&kernelContext_2)->entryPointParams_g_frame_0->view_proj_0.data_1[int(1)][int(2)], (&kernelContext_2)->entryPointParams_g_frame_0->view_proj_0.data_1[int(2)][int(2)], (&kernelContext_2)->entryPointParams_g_frame_0->view_proj_0.data_1[int(3)][int(2)], (&kernelContext_2)->entryPointParams_g_frame_0->view_proj_0.data_1[int(0)][int(3)], (&kernelContext_2)->entryPointParams_g_frame_0->view_proj_0.data_1[int(1)][int(3)], (&kernelContext_2)->entryPointParams_g_frame_0->view_proj_0.data_1[int(2)][int(3)], (&kernelContext_2)->entryPointParams_g_frame_0->view_proj_0.data_1[int(3)][int(3)]))));
    float ndc_depth_0 = clamp(curr_clip_0.z / max(curr_clip_0.w, 9.99999997475242708e-07f), 0.0f, 1.0f);

    float4 prev_clip_0 = (((_S67) * (matrix<float,int(4),int(4)> ((&kernelContext_2)->entryPointParams_g_frame_0->prev_view_proj_0.data_1[int(0)][int(0)], (&kernelContext_2)->entryPointParams_g_frame_0->prev_view_proj_0.data_1[int(1)][int(0)], (&kernelContext_2)->entryPointParams_g_frame_0->prev_view_proj_0.data_1[int(2)][int(0)], (&kernelContext_2)->entryPointParams_g_frame_0->prev_view_proj_0.data_1[int(3)][int(0)], (&kernelContext_2)->entryPointParams_g_frame_0->prev_view_proj_0.data_1[int(0)][int(1)], (&kernelContext_2)->entryPointParams_g_frame_0->prev_view_proj_0.data_1[int(1)][int(1)], (&kernelContext_2)->entryPointParams_g_frame_0->prev_view_proj_0.data_1[int(2)][int(1)], (&kernelContext_2)->entryPointParams_g_frame_0->prev_view_proj_0.data_1[int(3)][int(1)], (&kernelContext_2)->entryPointParams_g_frame_0->prev_view_proj_0.data_1[int(0)][int(2)], (&kernelContext_2)->entryPointParams_g_frame_0->prev_view_proj_0.data_1[int(1)][int(2)], (&kernelContext_2)->entryPointParams_g_frame_0->prev_view_proj_0.data_1[int(2)][int(2)], (&kernelContext_2)->entryPointParams_g_frame_0->prev_view_proj_0.data_1[int(3)][int(2)], (&kernelContext_2)->entryPointParams_g_frame_0->prev_view_proj_0.data_1[int(0)][int(3)], (&kernelContext_2)->entryPointParams_g_frame_0->prev_view_proj_0.data_1[int(1)][int(3)], (&kernelContext_2)->entryPointParams_g_frame_0->prev_view_proj_0.data_1[int(2)][int(3)], (&kernelContext_2)->entryPointParams_g_frame_0->prev_view_proj_0.data_1[int(3)][int(3)]))));
    float2 prev_ndc_0 = prev_clip_0.xy / float2(max(abs(prev_clip_0.w), 9.99999997475242708e-07f)) ;



    float2 motion_px_0 = float2(prev_ndc_0.x * 0.5f + 0.5f, 0.5f - prev_ndc_0.y * 0.5f) * _S27 - _S26;


    float reactive_0 = clamp(dot(_S39.emissive_0, float3(0.2125999927520752f, 0.71520000696182251f, 0.072200000286102295f)) * 0.34999999403953552f, 0.0f, 1.0f);

    (&kernelContext_2)->entryPointParams_g_out_noisy_radiance_0.write(float4(_S39.emissive_0 + direct_radiance_0 + gi_radiance_0 + fresnel_schlick_0(max(dot(_S39.normal_0, view_dir_0), 9.9999997473787516e-05f), spec_f0_0) * spec_incoming_0 * float3((1.0f - _S39.roughness_0 * 0.72000002861022949f))  * _S56, 1.0f),_S25);
    (&kernelContext_2)->entryPointParams_g_out_depth_0.write(float4(ndc_depth_0, int(0), int(0), int(0)),_S25);
    (&kernelContext_2)->entryPointParams_g_out_motion_0.write(float4(motion_px_0[int(0)], motion_px_0[int(1)], int(0), int(0)),_S25);
    (&kernelContext_2)->entryPointParams_g_out_diffuse_albedo_0.write(float4(diff_albedo_0, 1.0f),_S25);
    (&kernelContext_2)->entryPointParams_g_out_specular_albedo_0.write(float4(spec_f0_0, 1.0f),_S25);
    (&kernelContext_2)->entryPointParams_g_out_normal_0.write(float4(_S39.normal_0, 1.0f),_S25);
    (&kernelContext_2)->entryPointParams_g_out_roughness_0.write(float4(_S39.roughness_0, int(0), int(0), int(0)),_S25);
    (&kernelContext_2)->entryPointParams_g_out_spec_hit_dist_0.write(float4(spec_hit_dist_0, int(0), int(0), int(0)),_S25);
    (&kernelContext_2)->entryPointParams_g_out_reactive_0.write(float4(reactive_0, int(0), int(0), int(0)),_S25);
    return;
}


#line 433
float3 aces_filmic_tonemap_0(float3 x_1)
{

#line 439
    return clamp(x_1 * (float3(2.5099999904632568f)  * x_1 + float3(0.029999999329447746f) ) / (x_1 * (float3(2.4300000667572021f)  * x_1 + float3(0.5899999737739563f) ) + float3(0.14000000059604645f) ), float3(0.0f) , float3(1.0f) );
}



[[kernel]] void cs_tonemap_to_rgba8(uint3 tid_1 [[thread_position_in_grid]], texture2d<float, access::sample> entryPointParams_g_hdr_in_1 [[texture(10)]], texture2d<float, access::write> entryPointParams_g_ldr_out_1 [[texture(11)]])
{

#line 445
    thread KernelContext_0 kernelContext_3;

#line 445
    (&kernelContext_3)->entryPointParams_g_hdr_in_0 = entryPointParams_g_hdr_in_1;

#line 445
    (&kernelContext_3)->entryPointParams_g_ldr_out_0 = entryPointParams_g_ldr_out_1;



    thread uint w_0;

#line 449
    thread uint h_2;
    (*((&w_0)) = (entryPointParams_g_ldr_out_1).get_width(0)),(*((&h_2)) = (entryPointParams_g_ldr_out_1).get_height(0));

#line 450
    bool _S68;
    if((tid_1.x) >= w_0)
    {

#line 451
        _S68 = true;

#line 451
    }
    else
    {

#line 451
        _S68 = (tid_1.y) >= h_2;

#line 451
    }

#line 451
    if(_S68)
    {

#line 452
        return;
    }
    uint2 _S69 = tid_1.xy;

#line 454
    int3 _S70 = int3(int2(_S69), int(0));


    (&kernelContext_3)->entryPointParams_g_ldr_out_0.write(float4(pow(max(aces_filmic_tonemap_0(max((((&kernelContext_3)->entryPointParams_g_hdr_in_0).read(vec<uint,2>(((_S70)).xy), uint(((_S70)).z))).xyz, float3(0.0f, 0.0f, 0.0f))), float3(0.0f) ), float3(0.45454543828964233f, 0.45454543828964233f, 0.45454543828964233f)), 1.0f),_S69);
    return;
}

