#include <metal_stdlib>
#include <metal_math>
#include <metal_texture>
using namespace metal;

#line 48 "shaders/pbr_basic.slang"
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


#line 69
struct VertexData_natural_0
{
    packed_float4 pos_u_0;
    packed_float4 norm_v_0;
    packed_float4 color_ao_0;
};


#line 66
struct _MatrixStorage_float4x4_ColMajornatural_0
{
    array<float4, int(4)> data_0;
};


#line 66
struct DrawUniforms_natural_0
{
    _MatrixStorage_float4x4_ColMajornatural_0 model_0;
    float4 base_color_0;
    float4 metallic_roughness_mat_id_0;
};


#line 25
struct PointLightGpu_0
{
    float4 pos_radius_0;
    float4 color_intensity_0;
};


#line 30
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


#line 81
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


#line 83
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

#line 110
    MaterialSample_0 _S3 = sample_openpbr_layer_0(uv_1, baseColor_1, mrMatId_1, kernelContext_1);
    return _S3;
}


#line 121
MaterialSample_0 evaluate_material_0(float2 uv_2, float4 baseColor_2, float4 mrMatId_2, KernelContext_0 thread* kernelContext_2)
{


    MaterialSample_0 _S4 = DesktopBindlessMaterialFetch_fetch_0(uv_2, baseColor_2, mrMatId_2, kernelContext_2);

    return _S4;
}


#line 146
float tile_meters_for_material_0(uint layer_0)
{

#line 147
    if(layer_0 == 0U)
    {

#line 147
        return 3.2000000476837158f;
    }

#line 148
    if(layer_0 == 1U)
    {

#line 148
        return 2.4000000953674316f;
    }

#line 149
    if(layer_0 == 2U)
    {

#line 149
        return 2.2000000476837158f;
    }

#line 150
    if(layer_0 == 3U)
    {

#line 150
        return 2.5999999046325684f;
    }

#line 151
    if(layer_0 == 6U)
    {

#line 151
        return 1.1000000238418579f;
    }

#line 152
    if(layer_0 == 8U)
    {

#line 152
        return 2.2000000476837158f;
    }

#line 153
    if(layer_0 == 9U)
    {

#line 153
        return 2.4000000953674316f;
    }

#line 154
    return 2.0f;
}

float2 compute_box_uv_scale_0(matrix<float,int(4),int(4)>  model_1, float3 local_n_0, float mr_z_0, float mat_id_0)
{

#line 158
    if(mr_z_0 >= 0.0f)
    {

#line 159
        return float2(1.0f, 1.0f);
    }
    matrix<float,int(3),int(3)>  _S5 = matrix<float,int(3),int(3)> (model_1[int(0)].xyz, model_1[int(1)].xyz, model_1[int(2)].xyz);
    float sx_0 = length((((float3(1.0f, 0.0f, 0.0f)) * (_S5))));
    float sy_0 = length((((float3(0.0f, 1.0f, 0.0f)) * (_S5))));
    float sz_0 = length((((float3(0.0f, 0.0f, 1.0f)) * (_S5))));
    float3 an_0 = abs(local_n_0);
    float _S6 = an_0.y;

#line 166
    float _S7 = an_0.x;

#line 166
    bool _S8;

#line 166
    if(_S6 > _S7)
    {

#line 166
        _S8 = _S6 > (an_0.z);

#line 166
    }
    else
    {

#line 166
        _S8 = false;

#line 166
    }

#line 166
    float2 dims_0;

#line 166
    if(_S8)
    {

#line 166
        dims_0 = float2(sx_0, sz_0);

#line 166
    }
    else
    {

#line 167
        if((an_0.z) > _S7)
        {

#line 167
            dims_0 = float2(sx_0, sy_0);

#line 167
        }
        else
        {

#line 167
            dims_0 = float2(sz_0, sy_0);

#line 167
        }

#line 166
    }



    return max(dims_0 / float2(tile_meters_for_material_0(uint(max(mat_id_0, 0.0f) + 0.5f))) , float2(0.25f, 0.25f));
}


#line 130
float3 transform_normal_cofactor_0(matrix<float,int(4),int(4)>  m_0, float3 n_0)
{

#line 131
    matrix<float,int(3),int(3)>  _S9 = matrix<float,int(3),int(3)> (m_0[int(0)].xyz, m_0[int(1)].xyz, m_0[int(2)].xyz);



    float3 c0_0 = cross(_S9[int(1)], _S9[int(2)]);
    float3 c1_0 = cross(_S9[int(2)], _S9[int(0)]);
    float3 c2_0 = cross(_S9[int(0)], _S9[int(1)]);
    float det_0 = dot(_S9[int(0)], c0_0);

#line 138
    float3 out_n_0;

    if((abs(det_0)) > 1.00000001335143196e-10f)
    {

#line 140
        float3 _S10 = float3(dot(c0_0, n_0), dot(c1_0, n_0), dot(c2_0, n_0));

#line 140
        float _S11;

#line 140
        if(det_0 >= 0.0f)
        {

#line 140
            _S11 = 1.0f;

#line 140
        }
        else
        {

#line 140
            _S11 = -1.0f;

#line 140
        }

#line 140
        out_n_0 = _S10 * float3(_S11) ;

#line 140
    }
    else
    {

#line 140
        out_n_0 = (((n_0) * (_S9)));

#line 140
    }

    float len_sq_0 = dot(out_n_0, out_n_0);
    if(len_sq_0 > 9.999999960041972e-13f)
    {

#line 143
        out_n_0 = out_n_0 * float3(rsqrt(len_sq_0)) ;

#line 143
    }
    else
    {

#line 143
        out_n_0 = float3(0.0f, 1.0f, 0.0f);

#line 143
    }

#line 143
    return out_n_0;
}


#line 228
float3 apply_cotangent_normal_0(float3 world_pos_0, float2 uv_3, float3 base_n_0, float3 tn_0)
{
    float3 dp1_0 = dfdx(world_pos_0);
    float3 dp2_0 = dfdy(world_pos_0);
    float2 duv1_0 = dfdx(uv_3);
    float2 duv2_0 = dfdy(uv_3);
    float2 _S12 = tn_0.xy;

#line 234
    if((dot(_S12, _S12)) < 9.9999997473787516e-06f)
    {

#line 235
        return base_n_0;
    }
    float _S13 = duv2_0.y;

#line 237
    float _S14 = duv1_0.y;

#line 237
    float det_1 = duv1_0.x * _S13 - _S14 * duv2_0.x;
    if((abs(det_1)) < 9.99999993922529029e-09f)
    {

#line 239
        return base_n_0;
    }

    float3 t_0 = (dp1_0 * float3(_S13)  - dp2_0 * float3(_S14) ) * float3((1.0f / det_1)) ;
    float3 t_1 = t_0 - base_n_0 * float3(dot(base_n_0, t_0)) ;
    float t_len_0 = length(t_1);
    if(t_len_0 < 9.99999997475242708e-07f)
    {

#line 246
        return base_n_0;
    }
    float3 t_2 = t_1 / float3(t_len_0) ;
    float3 _S15 = cross(base_n_0, t_2);

#line 249
    float _S16;

#line 249
    if(det_1 >= 0.0f)
    {

#line 249
        _S16 = 1.0f;

#line 249
    }
    else
    {

#line 249
        _S16 = -1.0f;

#line 249
    }
    return normalize(t_2 * float3(tn_0.x)  + _S15 * float3(_S16)  * float3(tn_0.y)  + base_n_0 * float3(max(tn_0.z, 0.10000000149011612f)) );
}


#line 206
float distribution_ggx_0(float n_dot_h_0, float roughness_1)
{

#line 207
    float a_0 = roughness_1 * roughness_1;
    float a2_0 = a_0 * a_0;
    float denom_0 = n_dot_h_0 * n_dot_h_0 * (a2_0 - 1.0f) + 1.0f;
    return a2_0 / max(3.1415927410125732f * denom_0 * denom_0, 9.9999997473787516e-06f);
}

float geometry_schlick_ggx_0(float n_dot_v_0, float roughness_2)
{

#line 214
    float r_0 = roughness_2 + 1.0f;
    float k_0 = r_0 * r_0 / 8.0f;
    return n_dot_v_0 / max(n_dot_v_0 * (1.0f - k_0) + k_0, 9.9999997473787516e-06f);
}

float3 fresnel_schlick_0(float cos_theta_0, float3 f0_0)
{

#line 220
    return f0_0 + (float3(1.0f)  - f0_0) * float3(pow(clamp(1.0f - cos_theta_0, 0.0f, 1.0f), 5.0f)) ;
}


#line 253
float3 eval_ggx_light_0(float3 n_1, float3 v_0, float3 l_0, float3 albedo_1, float metallic_1, float roughness_3, float3 radiance_0)
{

#line 262
    float _S17 = max(dot(n_1, l_0), 0.0f);
    if(_S17 <= 0.0f)
    {

#line 264
        return float3(0.0f, 0.0f, 0.0f);
    }
    float3 h_0 = normalize(v_0 + l_0);
    float _S18 = max(dot(n_1, v_0), 9.9999997473787516e-05f);

#line 275
    float3 f_0 = fresnel_schlick_0(max(dot(h_0, v_0), 0.0f), mix(float3(0.039999999105930328f, 0.039999999105930328f, 0.039999999105930328f), albedo_1, float3(metallic_1) ));

#line 280
    return ((float3(1.0f)  - f_0) * float3((1.0f - metallic_1))  * albedo_1 * float3(0.31830987334251404f)  + float3((distribution_ggx_0(max(dot(n_1, h_0), 0.0f), roughness_3) * (geometry_schlick_ggx_0(_S18, roughness_3) * geometry_schlick_ggx_0(_S17, roughness_3))))  * f_0 / float3(max(4.0f * _S18 * _S17, 9.9999997473787516e-05f)) ) * radiance_0 * float3(_S17) ;
}


#line 223
float3 fresnel_schlick_roughness_0(float cos_theta_1, float3 f0_1, float roughness_4)
{

#line 224
    float _S19 = 1.0f - roughness_4;
    return f0_1 + (max(float3(_S19, _S19, _S19), f0_1) - f0_1) * float3(pow(clamp(1.0f - cos_theta_1, 0.0f, 1.0f), 5.0f)) ;
}


#line 283
float3 aces_filmic_tonemap_0(float3 x_0)
{

#line 289
    return clamp(x_0 * (float3(2.5099999904632568f)  * x_0 + float3(0.029999999329447746f) ) / (x_0 * (float3(2.4300000667572021f)  * x_0 + float3(0.5899999737739563f) ) + float3(0.14000000059604645f) ), float3(0.0f) , float3(1.0f) );
}


#line 289
struct pixelOutput_0
{
    float4 output_0 [[color(0)]];
};


#line 289
struct pixelInput_0
{
    float3 world_pos_1 [[user(TEXCOORD)]];
    float3 world_normal_0 [[user(TEXCOORD_1)]];
    float2 uv_4 [[user(TEXCOORD_2)]];
    float4 color_ao_1 [[user(TEXCOORD_3)]];
};


#line 293
[[fragment]] pixelOutput_0 fs_main(pixelInput_0 _S20 [[stage_in]], float4 clip_pos_0 [[position]], const VertexData_natural_0 device* g_vertices_1 [[buffer(2)]], DrawUniforms_natural_0 constant* g_draw_1 [[buffer(1)]], FrameUniforms_natural_0 constant* g_frame_1 [[buffer(0)]], texture2d_array<float, access::sample> g_albedo_array_1 [[texture(0)]], sampler g_linear_sampler_1 [[sampler(0)]], texture2d_array<float, access::sample> g_normal_array_1 [[texture(1)]], texture2d_array<float, access::sample> g_orm_array_1 [[texture(2)]])
{

#line 293
    thread KernelContext_0 kernelContext_3;

#line 293
    (&kernelContext_3)->g_vertices_0 = g_vertices_1;

#line 293
    (&kernelContext_3)->g_draw_0 = g_draw_1;

#line 293
    (&kernelContext_3)->g_frame_0 = g_frame_1;

#line 293
    (&kernelContext_3)->g_albedo_array_0 = g_albedo_array_1;

#line 293
    (&kernelContext_3)->g_linear_sampler_0 = g_linear_sampler_1;

#line 293
    (&kernelContext_3)->g_normal_array_0 = g_normal_array_1;

#line 293
    (&kernelContext_3)->g_orm_array_0 = g_orm_array_1;

#line 293
    MaterialSample_0 _S21 = evaluate_material_0(_S20.uv_4, g_draw_1->base_color_0, g_draw_1->metallic_roughness_mat_id_0, &kernelContext_3);

#line 299
    thread MaterialSample_0 mat_0 = _S21;

#line 306
    float3 base_n_1 = normalize(_S20.world_normal_0);
    uint mat_layer_0 = uint(max(g_draw_1->metallic_roughness_mat_id_0.w, 0.0f) + 0.5f);
    bool _S22 = mat_layer_0 == 8U;

#line 308
    if(_S22)
    {

#line 309
        (&mat_0)->tangent_normal_0.x = (&mat_0)->tangent_normal_0.x * 1.4500000476837158f;
        (&mat_0)->tangent_normal_0.y = (&mat_0)->tangent_normal_0.y * 1.4500000476837158f;

#line 308
    }
    else
    {
        if(mat_layer_0 == 6U)
        {

#line 312
            (&mat_0)->tangent_normal_0.x = (&mat_0)->tangent_normal_0.x * 0.25999999046325684f;
            (&mat_0)->tangent_normal_0.y = (&mat_0)->tangent_normal_0.y * 0.25999999046325684f;

#line 311
        }

#line 308
    }

#line 315
    float3 n_2 = apply_cotangent_normal_0(_S20.world_pos_1, _S20.uv_4, base_n_1, (&mat_0)->tangent_normal_0);
    float wetness_0 = saturate((&kernelContext_3)->g_frame_0->sky_horizon_wetness_0.w);
    float _S23 = max((&kernelContext_3)->g_frame_0->fog_color_density_0.w, 0.0f);



    float edge_wear_0 = saturate(_S20.color_ao_1.y);
    float moisture_0 = saturate(_S20.color_ao_1.z);
    (&mat_0)->ao_0 = (&mat_0)->ao_0 * saturate(mix(0.31999999284744263f, 1.0f, _S20.color_ao_1.x));

#line 323
    bool _S24;
    if(mat_layer_0 != 11U)
    {

#line 325
        if(edge_wear_0 > 0.0099999997764825821f)
        {

#line 326
            (&mat_0)->albedo_0 = (&mat_0)->albedo_0 * float3((1.0f + edge_wear_0 * 0.15999999642372131f)) ;
            (&mat_0)->roughness_0 = max(0.11999999731779099f, (&mat_0)->roughness_0 - edge_wear_0 * 0.14000000059604645f);

#line 325
        }



        if(wetness_0 > 0.05000000074505806f)
        {

#line 329
            _S24 = moisture_0 > 0.0099999997764825821f;

#line 329
        }
        else
        {

#line 329
            _S24 = false;

#line 329
        }

#line 329
        if(_S24)
        {

#line 330
            float _S25 = moisture_0 * wetness_0;

#line 330
            (&mat_0)->albedo_0 = mix((&mat_0)->albedo_0, (&mat_0)->albedo_0 * float3(0.46000000834465027f, 0.54000002145767212f, 0.43999999761581421f), float3((_S25 * 0.64999997615814209f)) );
            (&mat_0)->roughness_0 = mix((&mat_0)->roughness_0, 0.34000000357627869f, _S25 * 0.44999998807907104f);

#line 329
        }



        if(mat_layer_0 == 12U)
        {

#line 334
            (&mat_0)->albedo_0 = (&mat_0)->albedo_0 * float3(0.36000001430511475f, 0.51999998092651367f, 0.37999999523162842f);
            (&mat_0)->roughness_0 = clamp((&mat_0)->roughness_0, 0.68000000715255737f, 0.95999997854232788f);

#line 333
        }
        else
        {
            if(_S22)
            {

#line 337
                (&mat_0)->albedo_0 = (&mat_0)->albedo_0 * float3(1.2200000286102295f, 1.2799999713897705f, 1.4199999570846558f);
                (&mat_0)->roughness_0 = clamp((&mat_0)->roughness_0 * 0.72000002861022949f, 0.23999999463558197f, 0.56000000238418579f);

#line 336
            }
            else
            {
                if(mat_layer_0 == 6U)
                {

#line 340
                    (&mat_0)->roughness_0 = clamp((&mat_0)->roughness_0, 0.46000000834465027f, 0.72000002861022949f);
                    (&mat_0)->metallic_0 = min((&mat_0)->metallic_0, 0.68000000715255737f);

#line 339
                }

#line 336
            }

#line 333
        }

#line 324
    }

#line 345
    float _S26 = _S20.uv_4.x;

#line 345
    float _S27 = _S20.uv_4.y;


    float puddle_1 = saturate((&mat_0)->puddle_0 * wetness_0 * (0.44999998807907104f + 0.94999998807907104f * smoothstep(0.2800000011920929f, 0.72000002861022949f, 0.5f + 0.5f * sin(_S26 * 1.1499999761581421f + sin(_S27 * 0.93000000715255737f) * 1.2999999523162842f) * cos(_S27 * 1.2699999809265137f - cos(_S26 * 0.88999998569488525f) * 1.1000000238418579f)))) * smoothstep(0.55000001192092896f, 0.85000002384185791f, n_2.y);

#line 348
    float3 n_3;
    if(puddle_1 > 0.0099999997764825821f)
    {

#line 350
        (&mat_0)->albedo_0 = (&mat_0)->albedo_0 * float3(mix(1.0f, 0.51999998092651367f, puddle_1)) ;
        (&mat_0)->roughness_0 = mix((&mat_0)->roughness_0, 0.064999997615814209f, puddle_1);
        float3 _S28 = float3(0.0f, 1.0f, 0.0f);

        if(puddle_1 > 0.11999999731779099f)
        {

#line 354
            _S24 = wetness_0 > 0.20000000298023224f;

#line 354
        }
        else
        {

#line 354
            _S24 = false;

#line 354
        }

#line 354
        if(_S24)
        {
            float2 p_cell_0 = _S20.world_pos_1.xz * float2(1.3500000238418579f) ;
            float r0_0 = fract(sin(dot(floor(p_cell_0), float2(127.09999847412109f, 311.70001220703125f))) * 43758.546875f);
            float2 local_0 = fract(p_cell_0) - (float2(0.30000001192092896f)  + float2(0.40000000596046448f)  * float2(r0_0, fract(r0_0 * 17.299999237060547f)));
            float d_0 = length(local_0);
            float phase_0 = fract(float((&kernelContext_3)->g_frame_0->light_counts_flags_0.w) * 0.15999999642372131f * 0.18000000715255737f + r0_0 * 6.2829999923706055f);
            float _S29 = d_0 - phase_0 * 0.55000001192092896f;

#line 361
            float ring_0 = sin(_S29 * 38.0f) * exp(- abs(_S29) * 14.0f) * (1.0f - phase_0);

#line 361
            float2 dir2_0;
            if(d_0 > 9.9999997473787516e-05f)
            {

#line 362
                dir2_0 = local_0 / float2(d_0) ;

#line 362
            }
            else
            {

#line 362
                dir2_0 = float2(0.0f, 0.0f);

#line 362
            }

#line 362
            n_3 = normalize(float3(dir2_0.x * ring_0 * 0.054999999701976776f, 1.0f, dir2_0.y * ring_0 * 0.054999999701976776f));

#line 354
        }
        else
        {

#line 354
            n_3 = _S28;

#line 354
        }

#line 354
        n_3 = normalize(mix(n_2, n_3, float3((puddle_1 * 0.81999999284744263f)) ));

#line 349
    }
    else
    {

#line 349
        n_3 = n_2;

#line 349
    }

#line 369
    bool _S30 = _S23 > 0.0f;

#line 369
    if(_S30)
    {

#line 369
        _S24 = mat_layer_0 == 0U;

#line 369
    }
    else
    {

#line 369
        _S24 = false;

#line 369
    }

#line 369
    if(_S24)
    {


        (&mat_0)->albedo_0 = mix((&mat_0)->albedo_0, (&mat_0)->albedo_0 * float3(0.55000001192092896f, 0.57999998331069946f, 0.62000000476837158f), float3((smoothstep(28.0f, 62.0f, length(_S20.world_pos_1.xz - (&kernelContext_3)->g_frame_0->camera_pos_rel_0.xz)) * 0.44999998807907104f)) );

#line 369
    }

#line 377
    float3 dndu_0 = dfdx(n_3);
    float3 dndv_0 = dfdy(n_3);

    float _S31 = sqrt(clamp((&mat_0)->roughness_0 * (&mat_0)->roughness_0 + clamp(0.55000001192092896f * (dot(dndu_0, dndu_0) + dot(dndv_0, dndv_0)), 0.0f, 0.2800000011920929f), 0.0020250000525265932f, 1.0f));

#line 380
    (&mat_0)->roughness_0 = _S31;

    float3 v_1 = normalize((&kernelContext_3)->g_frame_0->camera_pos_rel_0.xyz - _S20.world_pos_1);


    float3 _S32 = eval_ggx_light_0(n_3, v_1, normalize((&kernelContext_3)->g_frame_0->sun_dir_intensity_0.xyz), (&mat_0)->albedo_0, (&mat_0)->metallic_0, _S31, (&kernelContext_3)->g_frame_0->sun_color_0.xyz * float3((&kernelContext_3)->g_frame_0->sun_dir_intensity_0.w) );


    uint _S33 = min((&kernelContext_3)->g_frame_0->light_counts_flags_0.x, 16U);

#line 388
    uint i_0 = 0U;

#line 388
    float3 direct_0 = _S32;
    for(;;)
    {

#line 389
        if(i_0 < _S33)
        {
        }
        else
        {

#line 389
            break;
        }

#line 389
        PointLightGpu_0 _S34 = (&kernelContext_3)->g_frame_0->point_lights_0[i_0];

        float3 to_l_0 = (&kernelContext_3)->g_frame_0->point_lights_0[i_0].pos_radius_0.xyz - _S20.world_pos_1;
        float dist_sq_0 = dot(to_l_0, to_l_0);
        float _S35 = max((&kernelContext_3)->g_frame_0->point_lights_0[i_0].pos_radius_0.w, 0.10000000149011612f);
        if(dist_sq_0 < (_S35 * _S35))
        {

#line 395
            float dist_0 = sqrt(max(dist_sq_0, 9.99999997475242708e-07f));
            float ratio_0 = dist_0 / _S35;

            float win_0 = saturate(1.0f - ratio_0 * ratio_0 * ratio_0 * ratio_0);

#line 398
            direct_0 = direct_0 + eval_ggx_light_0(n_3, v_1, to_l_0 / float3(dist_0) , (&mat_0)->albedo_0, (&mat_0)->metallic_0, (&mat_0)->roughness_0, _S34.color_intensity_0.xyz * float3((_S34.color_intensity_0.w * (win_0 * win_0 / (dist_sq_0 + 0.34999999403953552f)))) );

#line 394
        }

#line 389
        i_0 = i_0 + 1U;

#line 389
    }

#line 414
    float _S36 = max(dot(n_3, v_1), 9.9999997473787516e-05f);
    float3 f_env_0 = fresnel_schlick_roughness_0(_S36, mix(float3(0.039999999105930328f, 0.039999999105930328f, 0.039999999105930328f), (&mat_0)->albedo_0, float3((&mat_0)->metallic_0) ), (&mat_0)->roughness_0);
    float3 kd_env_0 = (float3(1.0f)  - f_env_0) * float3((1.0f - (&mat_0)->metallic_0)) ;

    float _S37 = n_3.y;

#line 418
    float sky_mix_0 = 0.5f * _S37 + 0.5f;

#line 418
    float3 sky_col_0;

    if(((&kernelContext_3)->g_frame_0->fog_color_density_0.w) > 0.0f)
    {

#line 420
        sky_col_0 = mix((&kernelContext_3)->g_frame_0->sky_horizon_wetness_0.xyz, (&kernelContext_3)->g_frame_0->sky_zenith_exposure_0.xyz, float3(0.64999997615814209f) );

#line 420
    }
    else
    {

#line 420
        sky_col_0 = float3(0.23999999463558197f, 0.31000000238418579f, 0.44999998807907104f);

#line 420
    }

    float3 ground_col_0 = float3(0.059999998658895493f, 0.054999999701976776f, 0.05000000074505806f);

#line 431
    float3 linear_rgb_0 = (&mat_0)->emissive_0 + direct_0 + (mix(ground_col_0, sky_col_0, float3(sky_mix_0) ) * (&mat_0)->albedo_0 * float3((&kernelContext_3)->g_frame_0->sun_color_0.w)  * kd_env_0 + mix(ground_col_0 * float3(1.3999999761581421f) , sky_col_0 * float3(1.7999999523162842f) , float3(pow(clamp(0.5f * reflect(- v_1, n_3).y + 0.5f, 0.0f, 1.0f), 0.69999998807907104f)) ) * f_env_0 * float3((1.0f - (&mat_0)->roughness_0 * 0.72000002861022949f))  * float3((0.44999998807907104f + 0.55000001192092896f * (&kernelContext_3)->g_frame_0->sun_color_0.w)) ) * float3((&mat_0)->ao_0) ;


    if(_S30)
    {

#line 434
        if(mat_layer_0 == 4U)
        {

#line 434
            _S24 = true;

#line 434
        }
        else
        {

#line 434
            _S24 = mat_layer_0 == 6U;

#line 434
        }

#line 434
        if(_S24)
        {

#line 434
            _S24 = true;

#line 434
        }
        else
        {

#line 434
            _S24 = mat_layer_0 == 7U;

#line 434
        }

#line 434
        if(_S24)
        {

#line 434
            _S24 = true;

#line 434
        }
        else
        {

#line 434
            _S24 = mat_layer_0 == 12U;

#line 434
        }

#line 434
        if(_S24)
        {

#line 434
            _S24 = true;

#line 434
        }
        else
        {

#line 434
            _S24 = mat_layer_0 == 13U;

#line 434
        }

#line 434
    }
    else
    {

#line 434
        _S24 = false;

#line 434
    }

#line 434
    float3 linear_rgb_1;

#line 434
    if(_S24)
    {

#line 435
        float rim_0 = pow(clamp(1.0f - _S36, 0.0f, 1.0f), 4.5999999046325684f);
        if(mat_layer_0 == 12U)
        {

#line 436
            linear_rgb_1 = float3(0.029999999329447746f, 0.059999998658895493f, 0.10999999940395355f);

#line 436
        }
        else
        {

#line 436
            linear_rgb_1 = float3(0.079999998211860657f, 0.14000000059604645f, 0.2800000011920929f);

#line 436
        }

#line 436
        linear_rgb_1 = linear_rgb_0 + float3(rim_0)  * linear_rgb_1 * float3((0.34999999403953552f + 0.64999997615814209f * max(_S37, 0.0f))) ;

#line 434
    }
    else
    {

#line 434
        linear_rgb_1 = linear_rgb_0;

#line 434
    }

#line 441
    if(_S30)
    {

#line 441
        linear_rgb_1 = mix(linear_rgb_1, (&kernelContext_3)->g_frame_0->fog_color_density_0.xyz, float3(saturate((1.0f - exp(- length(_S20.world_pos_1 - (&kernelContext_3)->g_frame_0->camera_pos_rel_0.xyz) * _S23 * (0.55000001192092896f + 0.44999998807907104f * exp(- max(_S20.world_pos_1.y, 0.0f) * 0.14000000059604645f)))) * 0.85000002384185791f)) );

#line 441
    }

#line 441
    pixelOutput_0 _S38 = { float4(pow(max(aces_filmic_tonemap_0(linear_rgb_1 * float3(max((&kernelContext_3)->g_frame_0->sky_zenith_exposure_0.w, 0.0099999997764825821f)) ), float3(0.0f) ), float3(0.45454543828964233f, 0.45454543828964233f, 0.45454543828964233f)), g_draw_1->base_color_0.w) };

#line 451
    return _S38;
}


#line 451
struct vs_main_Result_0
{
    float4 clip_pos_1 [[position]];
    float3 world_pos_2 [[user(TEXCOORD)]];
    float3 world_normal_1 [[user(TEXCOORD_1)]];
    float2 uv_5 [[user(TEXCOORD_2)]];
    float4 color_ao_2 [[user(TEXCOORD_3)]];
};


#line 173
struct VertexOut_0
{
    float4 clip_pos_2;
    float3 world_pos_3;
    float3 world_normal_2;
    float2 uv_6;
    float4 color_ao_3;
};


#line 173
[[vertex]] vs_main_Result_0 vs_main(uint vid_0 [[vertex_id]], const VertexData_natural_0 device* g_vertices_2 [[buffer(2)]], DrawUniforms_natural_0 constant* g_draw_2 [[buffer(1)]], FrameUniforms_natural_0 constant* g_frame_2 [[buffer(0)]], texture2d_array<float, access::sample> g_albedo_array_2 [[texture(0)]], sampler g_linear_sampler_2 [[sampler(0)]], texture2d_array<float, access::sample> g_normal_array_2 [[texture(1)]], texture2d_array<float, access::sample> g_orm_array_2 [[texture(2)]])
{

#line 173
    thread KernelContext_0 kernelContext_4;

#line 173
    (&kernelContext_4)->g_vertices_0 = g_vertices_2;

#line 173
    (&kernelContext_4)->g_draw_0 = g_draw_2;

#line 173
    (&kernelContext_4)->g_frame_0 = g_frame_2;

#line 173
    (&kernelContext_4)->g_albedo_array_0 = g_albedo_array_2;

#line 173
    (&kernelContext_4)->g_linear_sampler_0 = g_linear_sampler_2;

#line 173
    (&kernelContext_4)->g_normal_array_0 = g_normal_array_2;

#line 173
    (&kernelContext_4)->g_orm_array_0 = g_orm_array_2;

#line 183
    VertexData_natural_0 v_2 = g_vertices_2[vid_0];

#line 183
    float4 _S39 = float4(v_2.pos_u_0) ;
    float4 world_p_0 = (((float4(_S39.xyz, 1.0f)) * (matrix<float,int(4),int(4)> (g_draw_2->model_0.data_0[int(0)][int(0)], g_draw_2->model_0.data_0[int(1)][int(0)], g_draw_2->model_0.data_0[int(2)][int(0)], g_draw_2->model_0.data_0[int(3)][int(0)], g_draw_2->model_0.data_0[int(0)][int(1)], g_draw_2->model_0.data_0[int(1)][int(1)], g_draw_2->model_0.data_0[int(2)][int(1)], g_draw_2->model_0.data_0[int(3)][int(1)], g_draw_2->model_0.data_0[int(0)][int(2)], g_draw_2->model_0.data_0[int(1)][int(2)], g_draw_2->model_0.data_0[int(2)][int(2)], g_draw_2->model_0.data_0[int(3)][int(2)], g_draw_2->model_0.data_0[int(0)][int(3)], g_draw_2->model_0.data_0[int(1)][int(3)], g_draw_2->model_0.data_0[int(2)][int(3)], g_draw_2->model_0.data_0[int(3)][int(3)]))));

#line 184
    float4 _S40 = float4(v_2.norm_v_0) ;


    float3 _S41 = _S40.xyz;

#line 185
    float2 uv_scale_0 = compute_box_uv_scale_0(matrix<float,int(4),int(4)> (g_draw_2->model_0.data_0[int(0)][int(0)], g_draw_2->model_0.data_0[int(1)][int(0)], g_draw_2->model_0.data_0[int(2)][int(0)], g_draw_2->model_0.data_0[int(3)][int(0)], g_draw_2->model_0.data_0[int(0)][int(1)], g_draw_2->model_0.data_0[int(1)][int(1)], g_draw_2->model_0.data_0[int(2)][int(1)], g_draw_2->model_0.data_0[int(3)][int(1)], g_draw_2->model_0.data_0[int(0)][int(2)], g_draw_2->model_0.data_0[int(1)][int(2)], g_draw_2->model_0.data_0[int(2)][int(2)], g_draw_2->model_0.data_0[int(3)][int(2)], g_draw_2->model_0.data_0[int(0)][int(3)], g_draw_2->model_0.data_0[int(1)][int(3)], g_draw_2->model_0.data_0[int(2)][int(3)], g_draw_2->model_0.data_0[int(3)][int(3)]), _S41, g_draw_2->metallic_roughness_mat_id_0.z, g_draw_2->metallic_roughness_mat_id_0.w);

#line 191
    uint v_layer_0 = uint(max(g_draw_2->metallic_roughness_mat_id_0.w, 0.0f) + 0.5f);

#line 191
    float2 uv_scale_1;
    if((g_draw_2->metallic_roughness_mat_id_0.z) >= 0.0f)
    {

#line 193
        if(v_layer_0 == 8U)
        {

#line 193
            uv_scale_1 = uv_scale_0 * float2(0.36000001430511475f) ;

#line 193
        }
        else
        {

#line 194
            if(v_layer_0 == 6U)
            {

#line 194
                uv_scale_1 = uv_scale_0 * float2(0.5f) ;

#line 194
            }
            else
            {

#line 194
                uv_scale_1 = uv_scale_0;

#line 194
            }

#line 193
        }

#line 192
    }
    else
    {

#line 192
        uv_scale_1 = uv_scale_0;

#line 192
    }

#line 197
    thread VertexOut_0 out_v_0;
    (&out_v_0)->clip_pos_2 = (((world_p_0) * (matrix<float,int(4),int(4)> ((&kernelContext_4)->g_frame_0->view_proj_0.data_0[int(0)][int(0)], (&kernelContext_4)->g_frame_0->view_proj_0.data_0[int(1)][int(0)], (&kernelContext_4)->g_frame_0->view_proj_0.data_0[int(2)][int(0)], (&kernelContext_4)->g_frame_0->view_proj_0.data_0[int(3)][int(0)], (&kernelContext_4)->g_frame_0->view_proj_0.data_0[int(0)][int(1)], (&kernelContext_4)->g_frame_0->view_proj_0.data_0[int(1)][int(1)], (&kernelContext_4)->g_frame_0->view_proj_0.data_0[int(2)][int(1)], (&kernelContext_4)->g_frame_0->view_proj_0.data_0[int(3)][int(1)], (&kernelContext_4)->g_frame_0->view_proj_0.data_0[int(0)][int(2)], (&kernelContext_4)->g_frame_0->view_proj_0.data_0[int(1)][int(2)], (&kernelContext_4)->g_frame_0->view_proj_0.data_0[int(2)][int(2)], (&kernelContext_4)->g_frame_0->view_proj_0.data_0[int(3)][int(2)], (&kernelContext_4)->g_frame_0->view_proj_0.data_0[int(0)][int(3)], (&kernelContext_4)->g_frame_0->view_proj_0.data_0[int(1)][int(3)], (&kernelContext_4)->g_frame_0->view_proj_0.data_0[int(2)][int(3)], (&kernelContext_4)->g_frame_0->view_proj_0.data_0[int(3)][int(3)]))));
    (&out_v_0)->world_pos_3 = world_p_0.xyz;
    (&out_v_0)->world_normal_2 = transform_normal_cofactor_0(matrix<float,int(4),int(4)> (g_draw_2->model_0.data_0[int(0)][int(0)], g_draw_2->model_0.data_0[int(1)][int(0)], g_draw_2->model_0.data_0[int(2)][int(0)], g_draw_2->model_0.data_0[int(3)][int(0)], g_draw_2->model_0.data_0[int(0)][int(1)], g_draw_2->model_0.data_0[int(1)][int(1)], g_draw_2->model_0.data_0[int(2)][int(1)], g_draw_2->model_0.data_0[int(3)][int(1)], g_draw_2->model_0.data_0[int(0)][int(2)], g_draw_2->model_0.data_0[int(1)][int(2)], g_draw_2->model_0.data_0[int(2)][int(2)], g_draw_2->model_0.data_0[int(3)][int(2)], g_draw_2->model_0.data_0[int(0)][int(3)], g_draw_2->model_0.data_0[int(1)][int(3)], g_draw_2->model_0.data_0[int(2)][int(3)], g_draw_2->model_0.data_0[int(3)][int(3)]), _S41);
    (&out_v_0)->uv_6 = float2(_S39.w, _S40.w) * uv_scale_1;
    (&out_v_0)->color_ao_3 = float4(v_2.color_ao_0) ;
    VertexOut_0 _S42 = out_v_0;

#line 203
    thread vs_main_Result_0 _S43;

#line 203
    (&_S43)->clip_pos_1 = _S42.clip_pos_2;

#line 203
    (&_S43)->world_pos_2 = _S42.world_pos_3;

#line 203
    (&_S43)->world_normal_1 = _S42.world_normal_2;

#line 203
    (&_S43)->uv_5 = _S42.uv_6;

#line 203
    (&_S43)->color_ao_2 = _S42.color_ao_3;

#line 203
    return _S43;
}

