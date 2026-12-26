#include <metal_stdlib>
#include <metal_math>
#include <metal_texture>
using namespace metal;

#line 47 "shaders/pbr_basic.slang"
struct MaterialSample_0
{
    float3 albedo_0;
    float3 emissive_0;
    float3 tangent_normal_0;
    float ao_0;
    float metallic_0;
    float roughness_0;
    float puddle_0;
};


#line 68
struct VertexData_natural_0
{
    packed_float4 pos_u_0;
    packed_float4 norm_v_0;
};


#line 65
struct _MatrixStorage_float4x4_ColMajornatural_0
{
    array<float4, int(4)> data_0;
};


#line 65
struct DrawUniforms_natural_0
{
    _MatrixStorage_float4x4_ColMajornatural_0 model_0;
    float4 base_color_0;
    float4 metallic_roughness_mat_id_0;
};


#line 24
struct PointLightGpu_0
{
    float4 pos_radius_0;
    float4 color_intensity_0;
};


#line 29
struct FrameUniforms_natural_0
{
    _MatrixStorage_float4x4_ColMajornatural_0 view_proj_0;
    float4 sun_dir_intensity_0;
    float4 sun_color_0;
    float4 camera_pos_rel_0;
    float4 fog_color_density_0;
    float4 sky_zenith_exposure_0;
    float4 sky_horizon_wetness_0;
    uint4 light_counts_flags_0;
    array<PointLightGpu_0, int(16)> point_lights_0;
};


#line 80
struct KernelContext_0
{
    const VertexData_natural_0 device* g_vertices_0;
    DrawUniforms_natural_0 constant* g_draw_0;
    FrameUniforms_natural_0 constant* g_frame_0;
    texture2d_array<float, access::sample> g_albedo_array_0;
    sampler g_linear_sampler_0;
    texture2d_array<float, access::sample> g_normal_array_0;
    texture2d_array<float, access::sample> g_orm_array_0;
};


#line 82
MaterialSample_0 sample_openpbr_layer_0(float2 uv_0, float4 baseColor_0, float4 mrMatId_0, KernelContext_0 thread* kernelContext_0)
{

    float3 uvw_0 = float3(uv_0, float(min(uint(max(mrMatId_0.w, 0.0f) + 0.5f), max(kernelContext_0->g_frame_0->light_counts_flags_0.y, 1U) - 1U)));

    float tex_weight_0 = saturate(abs(mrMatId_0.z));

    float3 nrm_rgb_0 = ((kernelContext_0->g_normal_array_0).sample((kernelContext_0->g_linear_sampler_0), ((uvw_0)).xy, uint(((uvw_0)).z))).xyz;
    float4 orm_0 = ((kernelContext_0->g_orm_array_0).sample((kernelContext_0->g_linear_sampler_0), ((uvw_0)).xy, uint(((uvw_0)).z)));

    float3 raw_color_0 = baseColor_0.xyz;
    float3 _S1 = float3(1.0f, 1.0f, 1.0f);
    float3 _S2 = float3(tex_weight_0) ;
    float3 emissive_1 = max(raw_color_0 - _S1, float3(0.0f, 0.0f, 0.0f)) * float3(2.5f) ;

    thread MaterialSample_0 s_0;
    (&s_0)->albedo_0 = min(raw_color_0, _S1) * mix(_S1, ((kernelContext_0->g_albedo_array_0).sample((kernelContext_0->g_linear_sampler_0), ((uvw_0)).xy, uint(((uvw_0)).z))).xyz, _S2);
    (&s_0)->emissive_0 = emissive_1;
    (&s_0)->tangent_normal_0 = mix(float3(0.0f, 0.0f, 1.0f), nrm_rgb_0 * float3(2.0f)  - float3(1.0f) , _S2);
    (&s_0)->ao_0 = mix(1.0f, orm_0.x, tex_weight_0);
    (&s_0)->roughness_0 = clamp(mix(mrMatId_0.y, orm_0.y, tex_weight_0 * 0.72000002861022949f), 0.045000001788139343f, 1.0f);
    (&s_0)->metallic_0 = saturate(mix(mrMatId_0.x, orm_0.z, tex_weight_0 * 0.55000001192092896f));
    (&s_0)->puddle_0 = orm_0.w * tex_weight_0;
    return s_0;
}


MaterialSample_0 DesktopBindlessMaterialFetch_fetch_0(float2 uv_1, float4 baseColor_1, float4 mrMatId_1, KernelContext_0 thread* kernelContext_1)
{

#line 109
    MaterialSample_0 _S3 = sample_openpbr_layer_0(uv_1, baseColor_1, mrMatId_1, kernelContext_1);
    return _S3;
}


#line 120
MaterialSample_0 evaluate_material_0(float2 uv_2, float4 baseColor_2, float4 mrMatId_2, KernelContext_0 thread* kernelContext_2)
{


    MaterialSample_0 _S4 = DesktopBindlessMaterialFetch_fetch_0(uv_2, baseColor_2, mrMatId_2, kernelContext_2);

    return _S4;
}


#line 145
float tile_meters_for_material_0(uint layer_0)
{

#line 146
    if(layer_0 == 0U)
    {

#line 146
        return 3.2000000476837158f;
    }

#line 147
    if(layer_0 == 1U)
    {

#line 147
        return 2.4000000953674316f;
    }

#line 148
    if(layer_0 == 2U)
    {

#line 148
        return 2.2000000476837158f;
    }

#line 149
    if(layer_0 == 3U)
    {

#line 149
        return 2.5999999046325684f;
    }

#line 150
    if(layer_0 == 6U)
    {

#line 150
        return 1.1000000238418579f;
    }

#line 151
    if(layer_0 == 8U)
    {

#line 151
        return 2.2000000476837158f;
    }

#line 152
    if(layer_0 == 9U)
    {

#line 152
        return 2.4000000953674316f;
    }

#line 153
    return 2.0f;
}

float2 compute_box_uv_scale_0(matrix<float,int(4),int(4)>  model_1, float3 local_n_0, float mr_z_0, float mat_id_0)
{

#line 157
    if(mr_z_0 >= 0.0f)
    {

#line 158
        return float2(1.0f, 1.0f);
    }
    matrix<float,int(3),int(3)>  _S5 = matrix<float,int(3),int(3)> (model_1[int(0)].xyz, model_1[int(1)].xyz, model_1[int(2)].xyz);
    float sx_0 = length((((float3(1.0f, 0.0f, 0.0f)) * (_S5))));
    float sy_0 = length((((float3(0.0f, 1.0f, 0.0f)) * (_S5))));
    float sz_0 = length((((float3(0.0f, 0.0f, 1.0f)) * (_S5))));
    float3 an_0 = abs(local_n_0);
    float _S6 = an_0.y;

#line 165
    float _S7 = an_0.x;

#line 165
    bool _S8;

#line 165
    if(_S6 > _S7)
    {

#line 165
        _S8 = _S6 > (an_0.z);

#line 165
    }
    else
    {

#line 165
        _S8 = false;

#line 165
    }

#line 165
    float2 dims_0;

#line 165
    if(_S8)
    {

#line 165
        dims_0 = float2(sx_0, sz_0);

#line 165
    }
    else
    {

#line 166
        if((an_0.z) > _S7)
        {

#line 166
            dims_0 = float2(sx_0, sy_0);

#line 166
        }
        else
        {

#line 166
            dims_0 = float2(sz_0, sy_0);

#line 166
        }

#line 165
    }



    return max(dims_0 / float2(tile_meters_for_material_0(uint(max(mat_id_0, 0.0f) + 0.5f))) , float2(0.25f, 0.25f));
}


#line 129
float3 transform_normal_cofactor_0(matrix<float,int(4),int(4)>  m_0, float3 n_0)
{

#line 130
    matrix<float,int(3),int(3)>  _S9 = matrix<float,int(3),int(3)> (m_0[int(0)].xyz, m_0[int(1)].xyz, m_0[int(2)].xyz);



    float3 c0_0 = cross(_S9[int(1)], _S9[int(2)]);
    float3 c1_0 = cross(_S9[int(2)], _S9[int(0)]);
    float3 c2_0 = cross(_S9[int(0)], _S9[int(1)]);
    float det_0 = dot(_S9[int(0)], c0_0);

#line 137
    float3 out_n_0;

    if((abs(det_0)) > 1.00000001335143196e-10f)
    {

#line 139
        float3 _S10 = float3(dot(c0_0, n_0), dot(c1_0, n_0), dot(c2_0, n_0));

#line 139
        float _S11;

#line 139
        if(det_0 >= 0.0f)
        {

#line 139
            _S11 = 1.0f;

#line 139
        }
        else
        {

#line 139
            _S11 = -1.0f;

#line 139
        }

#line 139
        out_n_0 = _S10 * float3(_S11) ;

#line 139
    }
    else
    {

#line 139
        out_n_0 = (((n_0) * (_S9)));

#line 139
    }

    float len_sq_0 = dot(out_n_0, out_n_0);
    if(len_sq_0 > 9.999999960041972e-13f)
    {

#line 142
        out_n_0 = out_n_0 * float3(rsqrt(len_sq_0)) ;

#line 142
    }
    else
    {

#line 142
        out_n_0 = float3(0.0f, 1.0f, 0.0f);

#line 142
    }

#line 142
    return out_n_0;
}


#line 220
float3 apply_cotangent_normal_0(float3 world_pos_0, float2 uv_3, float3 base_n_0, float3 tn_0)
{

#line 221
    float2 _S12 = tn_0.xy;

#line 221
    if((dot(_S12, _S12)) < 9.9999997473787516e-06f)
    {

#line 222
        return base_n_0;
    }
    float3 dp1_0 = dfdx(world_pos_0);
    float3 dp2_0 = dfdy(world_pos_0);
    float2 duv1_0 = dfdx(uv_3);
    float2 duv2_0 = dfdy(uv_3);
    float _S13 = duv2_0.y;

#line 228
    float _S14 = duv1_0.y;

#line 228
    float det_1 = duv1_0.x * _S13 - _S14 * duv2_0.x;
    if((abs(det_1)) < 9.99999993922529029e-09f)
    {

#line 230
        return base_n_0;
    }

    float3 t_0 = (dp1_0 * float3(_S13)  - dp2_0 * float3(_S14) ) * float3((1.0f / det_1)) ;
    float3 t_1 = t_0 - base_n_0 * float3(dot(base_n_0, t_0)) ;
    float t_len_0 = length(t_1);
    if(t_len_0 < 9.99999997475242708e-07f)
    {

#line 237
        return base_n_0;
    }
    float3 t_2 = t_1 / float3(t_len_0) ;
    float3 _S15 = cross(base_n_0, t_2);

#line 240
    float _S16;

#line 240
    if(det_1 >= 0.0f)
    {

#line 240
        _S16 = 1.0f;

#line 240
    }
    else
    {

#line 240
        _S16 = -1.0f;

#line 240
    }
    return normalize(t_2 * float3(tn_0.x)  + _S15 * float3(_S16)  * float3(tn_0.y)  + base_n_0 * float3(max(tn_0.z, 0.10000000149011612f)) );
}


#line 198
float distribution_ggx_0(float n_dot_h_0, float roughness_1)
{

#line 199
    float a_0 = roughness_1 * roughness_1;
    float a2_0 = a_0 * a_0;
    float denom_0 = n_dot_h_0 * n_dot_h_0 * (a2_0 - 1.0f) + 1.0f;
    return a2_0 / max(3.1415927410125732f * denom_0 * denom_0, 9.9999997473787516e-06f);
}

float geometry_schlick_ggx_0(float n_dot_v_0, float roughness_2)
{

#line 206
    float r_0 = roughness_2 + 1.0f;
    float k_0 = r_0 * r_0 / 8.0f;
    return n_dot_v_0 / max(n_dot_v_0 * (1.0f - k_0) + k_0, 9.9999997473787516e-06f);
}

float3 fresnel_schlick_0(float cos_theta_0, float3 f0_0)
{

#line 212
    return f0_0 + (float3(1.0f)  - f0_0) * float3(pow(clamp(1.0f - cos_theta_0, 0.0f, 1.0f), 5.0f)) ;
}


#line 244
float3 eval_ggx_light_0(float3 n_1, float3 v_0, float3 l_0, float3 albedo_1, float metallic_1, float roughness_3, float3 radiance_0)
{

#line 253
    float _S17 = max(dot(n_1, l_0), 0.0f);
    if(_S17 <= 0.0f)
    {

#line 255
        return float3(0.0f, 0.0f, 0.0f);
    }
    float3 h_0 = normalize(v_0 + l_0);
    float _S18 = max(dot(n_1, v_0), 9.9999997473787516e-05f);

#line 266
    float3 f_0 = fresnel_schlick_0(max(dot(h_0, v_0), 0.0f), mix(float3(0.039999999105930328f, 0.039999999105930328f, 0.039999999105930328f), albedo_1, float3(metallic_1) ));

#line 271
    return ((float3(1.0f)  - f_0) * float3((1.0f - metallic_1))  * albedo_1 * float3(0.31830987334251404f)  + float3((distribution_ggx_0(max(dot(n_1, h_0), 0.0f), roughness_3) * (geometry_schlick_ggx_0(_S18, roughness_3) * geometry_schlick_ggx_0(_S17, roughness_3))))  * f_0 / float3(max(4.0f * _S18 * _S17, 9.9999997473787516e-05f)) ) * radiance_0 * float3(_S17) ;
}


#line 215
float3 fresnel_schlick_roughness_0(float cos_theta_1, float3 f0_1, float roughness_4)
{

#line 216
    float _S19 = 1.0f - roughness_4;
    return f0_1 + (max(float3(_S19, _S19, _S19), f0_1) - f0_1) * float3(pow(clamp(1.0f - cos_theta_1, 0.0f, 1.0f), 5.0f)) ;
}


#line 274
float3 aces_filmic_tonemap_0(float3 x_0)
{

#line 280
    return clamp(x_0 * (float3(2.5099999904632568f)  * x_0 + float3(0.029999999329447746f) ) / (x_0 * (float3(2.4300000667572021f)  * x_0 + float3(0.5899999737739563f) ) + float3(0.14000000059604645f) ), float3(0.0f) , float3(1.0f) );
}


#line 280
struct pixelOutput_0
{
    float4 output_0 [[color(0)]];
};


#line 280
struct pixelInput_0
{
    float3 world_pos_1 [[user(TEXCOORD)]];
    float3 world_normal_0 [[user(TEXCOORD_1)]];
    float2 uv_4 [[user(TEXCOORD_2)]];
};


#line 284
[[fragment]] pixelOutput_0 fs_main(pixelInput_0 _S20 [[stage_in]], float4 clip_pos_0 [[position]], const VertexData_natural_0 device* g_vertices_1 [[buffer(2)]], DrawUniforms_natural_0 constant* g_draw_1 [[buffer(1)]], FrameUniforms_natural_0 constant* g_frame_1 [[buffer(0)]], texture2d_array<float, access::sample> g_albedo_array_1 [[texture(0)]], sampler g_linear_sampler_1 [[sampler(0)]], texture2d_array<float, access::sample> g_normal_array_1 [[texture(1)]], texture2d_array<float, access::sample> g_orm_array_1 [[texture(2)]])
{

#line 284
    thread KernelContext_0 kernelContext_3;

#line 284
    (&kernelContext_3)->g_vertices_0 = g_vertices_1;

#line 284
    (&kernelContext_3)->g_draw_0 = g_draw_1;

#line 284
    (&kernelContext_3)->g_frame_0 = g_frame_1;

#line 284
    (&kernelContext_3)->g_albedo_array_0 = g_albedo_array_1;

#line 284
    (&kernelContext_3)->g_linear_sampler_0 = g_linear_sampler_1;

#line 284
    (&kernelContext_3)->g_normal_array_0 = g_normal_array_1;

#line 284
    (&kernelContext_3)->g_orm_array_0 = g_orm_array_1;

#line 284
    MaterialSample_0 _S21 = evaluate_material_0(_S20.uv_4, g_draw_1->base_color_0, g_draw_1->metallic_roughness_mat_id_0, &kernelContext_3);

#line 290
    thread MaterialSample_0 mat_0 = _S21;

#line 298
    float3 n_2 = apply_cotangent_normal_0(_S20.world_pos_1, _S20.uv_4, normalize(_S20.world_normal_0), (&mat_0)->tangent_normal_0);

    float _S22 = _S20.uv_4.x;

#line 300
    float _S23 = _S20.uv_4.y;


    float puddle_1 = saturate((&mat_0)->puddle_0 * saturate((&kernelContext_3)->g_frame_0->sky_horizon_wetness_0.w) * (0.44999998807907104f + 0.94999998807907104f * smoothstep(0.2800000011920929f, 0.72000002861022949f, 0.5f + 0.5f * sin(_S22 * 1.1499999761581421f + sin(_S23 * 0.93000000715255737f) * 1.2999999523162842f) * cos(_S23 * 1.2699999809265137f - cos(_S22 * 0.88999998569488525f) * 1.1000000238418579f)))) * smoothstep(0.55000001192092896f, 0.85000002384185791f, n_2.y);

#line 303
    float3 n_3;
    if(puddle_1 > 0.0099999997764825821f)
    {

#line 305
        (&mat_0)->albedo_0 = (&mat_0)->albedo_0 * float3(mix(1.0f, 0.51999998092651367f, puddle_1)) ;
        (&mat_0)->roughness_0 = mix((&mat_0)->roughness_0, 0.064999997615814209f, puddle_1);

#line 306
        n_3 = normalize(mix(n_2, float3(0.0f, 1.0f, 0.0f), float3((puddle_1 * 0.81999999284744263f)) ));

#line 304
    }
    else
    {

#line 304
        n_3 = n_2;

#line 304
    }

#line 311
    float3 dndu_0 = dfdx(n_3);
    float3 dndv_0 = dfdy(n_3);

    float _S24 = sqrt(clamp((&mat_0)->roughness_0 * (&mat_0)->roughness_0 + clamp(0.25f * (dot(dndu_0, dndu_0) + dot(dndv_0, dndv_0)), 0.0f, 0.18000000715255737f), 0.0020250000525265932f, 1.0f));

#line 314
    (&mat_0)->roughness_0 = _S24;

    float3 v_1 = normalize((&kernelContext_3)->g_frame_0->camera_pos_rel_0.xyz - _S20.world_pos_1);


    float3 _S25 = eval_ggx_light_0(n_3, v_1, normalize((&kernelContext_3)->g_frame_0->sun_dir_intensity_0.xyz), (&mat_0)->albedo_0, (&mat_0)->metallic_0, _S24, (&kernelContext_3)->g_frame_0->sun_color_0.xyz * float3((&kernelContext_3)->g_frame_0->sun_dir_intensity_0.w) );


    uint _S26 = min((&kernelContext_3)->g_frame_0->light_counts_flags_0.x, 16U);

#line 322
    uint i_0 = 0U;

#line 322
    float3 direct_0 = _S25;
    for(;;)
    {

#line 323
        if(i_0 < _S26)
        {
        }
        else
        {

#line 323
            break;
        }

#line 323
        PointLightGpu_0 _S27 = (&kernelContext_3)->g_frame_0->point_lights_0[i_0];

        float3 to_l_0 = (&kernelContext_3)->g_frame_0->point_lights_0[i_0].pos_radius_0.xyz - _S20.world_pos_1;
        float dist_sq_0 = dot(to_l_0, to_l_0);
        float _S28 = max((&kernelContext_3)->g_frame_0->point_lights_0[i_0].pos_radius_0.w, 0.10000000149011612f);
        if(dist_sq_0 < (_S28 * _S28))
        {

#line 329
            float dist_0 = sqrt(max(dist_sq_0, 9.99999997475242708e-07f));
            float ratio_0 = dist_0 / _S28;

            float win_0 = saturate(1.0f - ratio_0 * ratio_0 * ratio_0 * ratio_0);

#line 332
            direct_0 = direct_0 + eval_ggx_light_0(n_3, v_1, to_l_0 / float3(dist_0) , (&mat_0)->albedo_0, (&mat_0)->metallic_0, (&mat_0)->roughness_0, _S27.color_intensity_0.xyz * float3((_S27.color_intensity_0.w * (win_0 * win_0 / (dist_sq_0 + 0.34999999403953552f)))) );

#line 328
        }

#line 323
        i_0 = i_0 + 1U;

#line 323
    }

#line 349
    float3 f_env_0 = fresnel_schlick_roughness_0(max(dot(n_3, v_1), 9.9999997473787516e-05f), mix(float3(0.039999999105930328f, 0.039999999105930328f, 0.039999999105930328f), (&mat_0)->albedo_0, float3((&mat_0)->metallic_0) ), (&mat_0)->roughness_0);
    float3 kd_env_0 = (float3(1.0f)  - f_env_0) * float3((1.0f - (&mat_0)->metallic_0)) ;

    float sky_mix_0 = 0.5f * n_3.y + 0.5f;

#line 352
    float3 sky_col_0;

    if(((&kernelContext_3)->g_frame_0->fog_color_density_0.w) > 0.0f)
    {

#line 354
        sky_col_0 = mix((&kernelContext_3)->g_frame_0->sky_horizon_wetness_0.xyz, (&kernelContext_3)->g_frame_0->sky_zenith_exposure_0.xyz, float3(0.64999997615814209f) );

#line 354
    }
    else
    {

#line 354
        sky_col_0 = float3(0.23999999463558197f, 0.31000000238418579f, 0.44999998807907104f);

#line 354
    }

    float3 ground_col_0 = float3(0.059999998658895493f, 0.054999999701976776f, 0.05000000074505806f);

#line 365
    float3 linear_rgb_0 = (&mat_0)->emissive_0 + direct_0 + (mix(ground_col_0, sky_col_0, float3(sky_mix_0) ) * (&mat_0)->albedo_0 * float3((&kernelContext_3)->g_frame_0->sun_color_0.w)  * kd_env_0 + mix(ground_col_0 * float3(1.3999999761581421f) , sky_col_0 * float3(1.7999999523162842f) , float3(pow(clamp(0.5f * reflect(- v_1, n_3).y + 0.5f, 0.0f, 1.0f), 0.69999998807907104f)) ) * f_env_0 * float3((1.0f - (&mat_0)->roughness_0 * 0.72000002861022949f))  * float3((0.44999998807907104f + 0.55000001192092896f * (&kernelContext_3)->g_frame_0->sun_color_0.w)) ) * float3((&mat_0)->ao_0) ;


    float _S29 = max((&kernelContext_3)->g_frame_0->fog_color_density_0.w, 0.0f);

#line 368
    float3 linear_rgb_1;
    if(_S29 > 0.0f)
    {

#line 369
        linear_rgb_1 = mix(linear_rgb_0, (&kernelContext_3)->g_frame_0->fog_color_density_0.xyz, float3(saturate((1.0f - exp(- length(_S20.world_pos_1 - (&kernelContext_3)->g_frame_0->camera_pos_rel_0.xyz) * _S29 * (0.55000001192092896f + 0.44999998807907104f * exp(- max(_S20.world_pos_1.y, 0.0f) * 0.14000000059604645f)))) * 0.85000002384185791f)) );

#line 369
    }
    else
    {

#line 369
        linear_rgb_1 = linear_rgb_0;

#line 369
    }

#line 369
    pixelOutput_0 _S30 = { float4(pow(max(aces_filmic_tonemap_0(linear_rgb_1 * float3(max((&kernelContext_3)->g_frame_0->sky_zenith_exposure_0.w, 0.0099999997764825821f)) ), float3(0.0f) ), float3(0.45454543828964233f, 0.45454543828964233f, 0.45454543828964233f)), g_draw_1->base_color_0.w) };

#line 379
    return _S30;
}


#line 379
struct vs_main_Result_0
{
    float4 clip_pos_1 [[position]];
    float3 world_pos_2 [[user(TEXCOORD)]];
    float3 world_normal_1 [[user(TEXCOORD_1)]];
    float2 uv_5 [[user(TEXCOORD_2)]];
};


#line 172
struct VertexOut_0
{
    float4 clip_pos_2;
    float3 world_pos_3;
    float3 world_normal_2;
    float2 uv_6;
};


#line 172
[[vertex]] vs_main_Result_0 vs_main(uint vid_0 [[vertex_id]], const VertexData_natural_0 device* g_vertices_2 [[buffer(2)]], DrawUniforms_natural_0 constant* g_draw_2 [[buffer(1)]], FrameUniforms_natural_0 constant* g_frame_2 [[buffer(0)]], texture2d_array<float, access::sample> g_albedo_array_2 [[texture(0)]], sampler g_linear_sampler_2 [[sampler(0)]], texture2d_array<float, access::sample> g_normal_array_2 [[texture(1)]], texture2d_array<float, access::sample> g_orm_array_2 [[texture(2)]])
{

#line 172
    thread KernelContext_0 kernelContext_4;

#line 172
    (&kernelContext_4)->g_vertices_0 = g_vertices_2;

#line 172
    (&kernelContext_4)->g_draw_0 = g_draw_2;

#line 172
    (&kernelContext_4)->g_frame_0 = g_frame_2;

#line 172
    (&kernelContext_4)->g_albedo_array_0 = g_albedo_array_2;

#line 172
    (&kernelContext_4)->g_linear_sampler_0 = g_linear_sampler_2;

#line 172
    (&kernelContext_4)->g_normal_array_0 = g_normal_array_2;

#line 172
    (&kernelContext_4)->g_orm_array_0 = g_orm_array_2;

#line 181
    VertexData_natural_0 v_2 = g_vertices_2[vid_0];

#line 181
    float4 _S31 = float4(v_2.pos_u_0) ;
    float4 world_p_0 = (((float4(_S31.xyz, 1.0f)) * (matrix<float,int(4),int(4)> (g_draw_2->model_0.data_0[int(0)][int(0)], g_draw_2->model_0.data_0[int(1)][int(0)], g_draw_2->model_0.data_0[int(2)][int(0)], g_draw_2->model_0.data_0[int(3)][int(0)], g_draw_2->model_0.data_0[int(0)][int(1)], g_draw_2->model_0.data_0[int(1)][int(1)], g_draw_2->model_0.data_0[int(2)][int(1)], g_draw_2->model_0.data_0[int(3)][int(1)], g_draw_2->model_0.data_0[int(0)][int(2)], g_draw_2->model_0.data_0[int(1)][int(2)], g_draw_2->model_0.data_0[int(2)][int(2)], g_draw_2->model_0.data_0[int(3)][int(2)], g_draw_2->model_0.data_0[int(0)][int(3)], g_draw_2->model_0.data_0[int(1)][int(3)], g_draw_2->model_0.data_0[int(2)][int(3)], g_draw_2->model_0.data_0[int(3)][int(3)]))));

#line 182
    float4 _S32 = float4(v_2.norm_v_0) ;


    float3 _S33 = _S32.xyz;

#line 183
    float2 uv_scale_0 = compute_box_uv_scale_0(matrix<float,int(4),int(4)> (g_draw_2->model_0.data_0[int(0)][int(0)], g_draw_2->model_0.data_0[int(1)][int(0)], g_draw_2->model_0.data_0[int(2)][int(0)], g_draw_2->model_0.data_0[int(3)][int(0)], g_draw_2->model_0.data_0[int(0)][int(1)], g_draw_2->model_0.data_0[int(1)][int(1)], g_draw_2->model_0.data_0[int(2)][int(1)], g_draw_2->model_0.data_0[int(3)][int(1)], g_draw_2->model_0.data_0[int(0)][int(2)], g_draw_2->model_0.data_0[int(1)][int(2)], g_draw_2->model_0.data_0[int(2)][int(2)], g_draw_2->model_0.data_0[int(3)][int(2)], g_draw_2->model_0.data_0[int(0)][int(3)], g_draw_2->model_0.data_0[int(1)][int(3)], g_draw_2->model_0.data_0[int(2)][int(3)], g_draw_2->model_0.data_0[int(3)][int(3)]), _S33, g_draw_2->metallic_roughness_mat_id_0.z, g_draw_2->metallic_roughness_mat_id_0.w);

#line 190
    thread VertexOut_0 out_v_0;
    (&out_v_0)->clip_pos_2 = (((world_p_0) * (matrix<float,int(4),int(4)> (g_frame_2->view_proj_0.data_0[int(0)][int(0)], g_frame_2->view_proj_0.data_0[int(1)][int(0)], g_frame_2->view_proj_0.data_0[int(2)][int(0)], g_frame_2->view_proj_0.data_0[int(3)][int(0)], g_frame_2->view_proj_0.data_0[int(0)][int(1)], g_frame_2->view_proj_0.data_0[int(1)][int(1)], g_frame_2->view_proj_0.data_0[int(2)][int(1)], g_frame_2->view_proj_0.data_0[int(3)][int(1)], g_frame_2->view_proj_0.data_0[int(0)][int(2)], g_frame_2->view_proj_0.data_0[int(1)][int(2)], g_frame_2->view_proj_0.data_0[int(2)][int(2)], g_frame_2->view_proj_0.data_0[int(3)][int(2)], g_frame_2->view_proj_0.data_0[int(0)][int(3)], g_frame_2->view_proj_0.data_0[int(1)][int(3)], g_frame_2->view_proj_0.data_0[int(2)][int(3)], g_frame_2->view_proj_0.data_0[int(3)][int(3)]))));
    (&out_v_0)->world_pos_3 = world_p_0.xyz;
    (&out_v_0)->world_normal_2 = transform_normal_cofactor_0(matrix<float,int(4),int(4)> (g_draw_2->model_0.data_0[int(0)][int(0)], g_draw_2->model_0.data_0[int(1)][int(0)], g_draw_2->model_0.data_0[int(2)][int(0)], g_draw_2->model_0.data_0[int(3)][int(0)], g_draw_2->model_0.data_0[int(0)][int(1)], g_draw_2->model_0.data_0[int(1)][int(1)], g_draw_2->model_0.data_0[int(2)][int(1)], g_draw_2->model_0.data_0[int(3)][int(1)], g_draw_2->model_0.data_0[int(0)][int(2)], g_draw_2->model_0.data_0[int(1)][int(2)], g_draw_2->model_0.data_0[int(2)][int(2)], g_draw_2->model_0.data_0[int(3)][int(2)], g_draw_2->model_0.data_0[int(0)][int(3)], g_draw_2->model_0.data_0[int(1)][int(3)], g_draw_2->model_0.data_0[int(2)][int(3)], g_draw_2->model_0.data_0[int(3)][int(3)]), _S33);
    (&out_v_0)->uv_6 = float2(_S31.w, _S32.w) * uv_scale_0;

#line 194
    thread vs_main_Result_0 _S34;

#line 194
    (&_S34)->clip_pos_1 = out_v_0.clip_pos_2;

#line 194
    (&_S34)->world_pos_2 = out_v_0.world_pos_3;

#line 194
    (&_S34)->world_normal_1 = out_v_0.world_normal_2;

#line 194
    (&_S34)->uv_5 = out_v_0.uv_6;

#line 194
    return _S34;
}

