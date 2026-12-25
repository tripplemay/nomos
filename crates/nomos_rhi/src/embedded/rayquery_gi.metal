#include <metal_stdlib>
#include <metal_math>
#include <metal_texture>
using namespace metal;

#line 117 "shaders/rayquery_gi.slang"
bool intersect_aabb_0(float3 ray_origin_0, float3 inv_dir_0, float3 bmin_0, float3 bmax_0, float t_min_0, float t_max_0, float thread* out_t_0, float3 thread* out_normal_0)
{

#line 127
    float3 t0_0 = (bmin_0 - ray_origin_0) * inv_dir_0;
    float3 t1_0 = (bmax_0 - ray_origin_0) * inv_dir_0;
    float3 _S1 = min(t0_0, t1_0);
    float3 _S2 = max(t0_0, t1_0);

    float _S3 = max(max(_S1.x, _S1.y), max(_S1.z, t_min_0));

#line 132
    bool _S4;


    if(_S3 <= (min(min(_S2.x, _S2.y), min(_S2.z, t_max_0))))
    {

#line 135
        _S4 = _S3 >= t_min_0;

#line 135
    }
    else
    {

#line 135
        _S4 = false;

#line 135
    }

#line 135
    if(_S4)
    {

#line 136
        *out_t_0 = _S3;

#line 136
        float3 _S5 = float3(0.5f) ;



        float3 rel_0 = (ray_origin_0 + float3(1.0f)  / inv_dir_0 * float3(_S3)  - _S5 * (bmin_0 + bmax_0)) / max(_S5 * (bmax_0 - bmin_0), float3(9.9999997473787516e-06f, 9.9999997473787516e-06f, 9.9999997473787516e-06f));
        float3 abs_rel_0 = abs(rel_0);
        float _S6 = abs_rel_0.x;

#line 142
        float _S7 = abs_rel_0.y;

#line 142
        if(_S6 >= _S7)
        {

#line 142
            _S4 = _S6 >= (abs_rel_0.z);

#line 142
        }
        else
        {

#line 142
            _S4 = false;

#line 142
        }

#line 142
        float _S8;

#line 142
        if(_S4)
        {

#line 143
            if((rel_0.x) >= 0.0f)
            {

#line 143
                _S8 = 1.0f;

#line 143
            }
            else
            {

#line 143
                _S8 = -1.0f;

#line 143
            }

#line 143
            *out_normal_0 = float3(_S8, 0.0f, 0.0f);

#line 142
        }
        else
        {

#line 144
            if(_S7 >= _S6)
            {

#line 144
                _S4 = _S7 >= (abs_rel_0.z);

#line 144
            }
            else
            {

#line 144
                _S4 = false;

#line 144
            }

#line 144
            if(_S4)
            {

#line 145
                if((rel_0.y) >= 0.0f)
                {

#line 145
                    _S8 = 1.0f;

#line 145
                }
                else
                {

#line 145
                    _S8 = -1.0f;

#line 145
                }

#line 145
                *out_normal_0 = float3(0.0f, _S8, 0.0f);

#line 144
            }
            else
            {
                if((rel_0.z) >= 0.0f)
                {

#line 147
                    _S8 = 1.0f;

#line 147
                }
                else
                {

#line 147
                    _S8 = -1.0f;

#line 147
                }

#line 147
                *out_normal_0 = float3(0.0f, 0.0f, _S8);

#line 144
            }

#line 142
        }

#line 149
        return true;
    }

    *out_t_0 = t_max_0;
    *out_normal_0 = float3(0.0f, 1.0f, 0.0f);
    return false;
}


#line 86
struct InlineRayHit_0
{
    bool hit_0;
    float t_0;
    float3 normal_0;
    uint box_index_0;
};


#line 72
struct _MatrixStorage_float4x4_ColMajornatural_0
{
    array<float4, int(4)> data_0;
};


#line 22
struct GiFrameUniforms_natural_0
{
    _MatrixStorage_float4x4_ColMajornatural_0 inv_view_proj_0;
    _MatrixStorage_float4x4_ColMajornatural_0 prev_view_proj_0;
    float4 camera_pos_width_0;
    float4 sun_dir_intensity_0;
    float4 sun_color_height_0;
    uint4 counts_tick_0;
    float4 sh_grid_params_0;
};


#line 75
struct GiSceneBox_natural_0
{
    packed_float4 bmin_roughness_0;
    packed_float4 bmax_metallic_0;
    packed_float4 albedo_spec_0;
    packed_float4 emissive_pad_0;
    packed_uint4 meta_0;
};

struct TemporalBridgeRadianceMotion_natural_0
{
    packed_float4 noisy_radiance_0;
    packed_float2 motion_vectors_0;
    float linear_view_depth_0;
    float specular_hit_distance_0;
};


#line 84
struct TemporalBridgeSurfaceReactive_natural_0
{
    packed_float4 world_normal_roughness_0;
    float reactive_mask_0;
    float direct_sun_visibility_0;
    float gi_reservoir_weight_0;
    float pad_0;
};


#line 84
struct TemporalReconstructionBridgePixel_natural_0
{
    TemporalBridgeRadianceMotion_natural_0 radiance_motion_0;
    TemporalBridgeSurfaceReactive_natural_0 surface_reactive_0;
};


#line 78
struct GiPointLight_natural_0
{
    packed_float4 pos_radius_0;
    packed_float4 color_intensity_0;
};


#line 81
struct _Array_natural_vectorx3Cfloatx2C4x3E9_0
{
    array<packed_float4, int(9)> data_1;
};


#line 81
struct SpatialHashShCell_natural_0
{
    packed_int4 cell_key_valid_0;
    _Array_natural_vectorx3Cfloatx2C4x3E9_0 sh_coeffs_0;
};


#line 81
struct KernelContext_0
{
    GiFrameUniforms_natural_0 constant* g_gi_frame_0;
    const GiSceneBox_natural_0 device* g_scene_boxes_0;
    TemporalReconstructionBridgePixel_natural_0 device* g_bridge_out_0;
    const GiPointLight_natural_0 device* g_point_lights_0;
    const SpatialHashShCell_natural_0 device* g_sh_cache_0;
};


#line 157
InlineRayHit_0 trace_inline_rayquery_0(float3 origin_0, float3 dir_0, float t_min_1, float t_max_1, uint query_visibility_mask_0, KernelContext_0 thread* kernelContext_0)
{

#line 164
    thread InlineRayHit_0 best_0;
    (&best_0)->hit_0 = false;
    (&best_0)->t_0 = t_max_1;
    (&best_0)->normal_0 = float3(0.0f, 1.0f, 0.0f);
    (&best_0)->box_index_0 = 0U;


    float _S9 = dir_0.x;

#line 171
    float _S10;

#line 171
    if((abs(_S9)) < 9.99999997475242708e-07f)
    {

#line 171
        if(_S9 < 0.0f)
        {

#line 171
            _S10 = -9.99999997475242708e-07f;

#line 171
        }
        else
        {

#line 171
            _S10 = 9.99999997475242708e-07f;

#line 171
        }

#line 171
    }
    else
    {

#line 171
        _S10 = _S9;

#line 171
    }
    float _S11 = dir_0.y;

#line 172
    float _S12;

#line 172
    if((abs(_S11)) < 9.99999997475242708e-07f)
    {

#line 172
        if(_S11 < 0.0f)
        {

#line 172
            _S12 = -9.99999997475242708e-07f;

#line 172
        }
        else
        {

#line 172
            _S12 = 9.99999997475242708e-07f;

#line 172
        }

#line 172
    }
    else
    {

#line 172
        _S12 = _S11;

#line 172
    }
    float _S13 = dir_0.z;

#line 173
    float _S14;

#line 173
    if((abs(_S13)) < 9.99999997475242708e-07f)
    {

#line 173
        if(_S13 < 0.0f)
        {

#line 173
            _S14 = -9.99999997475242708e-07f;

#line 173
        }
        else
        {

#line 173
            _S14 = 9.99999997475242708e-07f;

#line 173
        }

#line 173
    }
    else
    {

#line 173
        _S14 = _S13;

#line 173
    }

    float3 _S15 = float3(1.0f)  / float3(_S10, _S12, _S14);

    uint _S16 = kernelContext_0->g_gi_frame_0->counts_tick_0.x;

#line 177
    uint i_0 = 0U;
    for(;;)
    {

#line 178
        if(i_0 < _S16)
        {
        }
        else
        {

#line 178
            break;
        }

#line 179
        GiSceneBox_natural_0 box_0 = kernelContext_0->g_scene_boxes_0[i_0];


        if((((uint4(box_0.meta_0) ).x) & query_visibility_mask_0) == 0U)
        {

#line 183
            i_0 = i_0 + 1U;

#line 178
            continue;
        }

#line 185
        thread float hit_t_0;
        thread float3 hit_n_0;
        bool _S17 = intersect_aabb_0(origin_0, _S15, (float4(box_0.bmin_roughness_0) ).xyz, (float4(box_0.bmax_metallic_0) ).xyz, t_min_1, (&best_0)->t_0, &hit_t_0, &hit_n_0);

#line 187
        if(_S17)
        {

#line 196
            (&best_0)->hit_0 = true;
            (&best_0)->t_0 = hit_t_0;
            (&best_0)->normal_0 = hit_n_0;
            (&best_0)->box_index_0 = i_0;

#line 187
        }

#line 178
        i_0 = i_0 + 1U;

#line 178
    }

#line 202
    return best_0;
}


#line 101
float luma_rgb_0(float3 c_0)
{

#line 102
    return dot(c_0, float3(0.2125999927520752f, 0.71520000696182251f, 0.072200000286102295f));
}

uint pcg_hash_0(uint v_0)
{

#line 106
    uint state_0 = v_0 * 747796405U + 2891336453U;
    uint word_0 = ((state_0 >> ((state_0 >> 28U) + 4U)) ^ state_0) * 277803737U;
    return (word_0 >> 22U) ^ word_0;
}

float rand01_0(uint thread* seed_0)
{

#line 112
    uint _S18 = pcg_hash_0(*seed_0);

#line 112
    *seed_0 = _S18;
    return float(_S18 & 16777215U) / 1.6777216e+07f;
}


#line 93
struct ReStirReservoir_0
{
    float3 sample_radiance_0;
    float w_sum_0;
    float m_samples_0;
    float target_pdf_0;
    float weight_0;
};


#line 205
void reservoir_update_0(ReStirReservoir_0 thread* r_0, float3 candidate_radiance_0, float candidate_weight_0, float candidate_pdf_0, float u_rand_0)
{

#line 212
    float _S19 = r_0->w_sum_0 + candidate_weight_0;

#line 212
    r_0->w_sum_0 = _S19;
    r_0->m_samples_0 = r_0->m_samples_0 + 1.0f;

#line 213
    bool _S20;
    if(_S19 > 0.0f)
    {

#line 214
        _S20 = (u_rand_0 * r_0->w_sum_0) < candidate_weight_0;

#line 214
    }
    else
    {

#line 214
        _S20 = false;

#line 214
    }

#line 214
    if(_S20)
    {

#line 215
        r_0->sample_radiance_0 = candidate_radiance_0;
        r_0->target_pdf_0 = candidate_pdf_0;

#line 214
    }



    return;
}


#line 220
void reservoir_finalize_0(ReStirReservoir_0 thread* r_1)
{

#line 221
    float _S21 = max(r_1->target_pdf_0 * max(r_1->m_samples_0, 1.0f), 9.9999997473787516e-06f);

#line 221
    float _S22;
    if((r_1->target_pdf_0) > 0.0f)
    {

#line 222
        _S22 = r_1->w_sum_0 / _S21;

#line 222
    }
    else
    {

#line 222
        _S22 = 0.0f;

#line 222
    }

#line 222
    r_1->weight_0 = _S22;
    return;
}


#line 268
float3 sample_cosine_hemisphere_0(float3 normal_1, float u1_0, float u2_0)
{

#line 269
    float r_2 = sqrt(clamp(u1_0, 0.0f, 1.0f));
    float phi_0 = 6.2831854820251465f * u2_0;
    float x_0 = r_2 * cos(phi_0);
    float y_0 = r_2 * sin(phi_0);
    float z_0 = sqrt(max(0.0f, 1.0f - u1_0));

#line 273
    float3 up_0;

    if((abs(normal_1.y)) < 0.99900001287460327f)
    {

#line 275
        up_0 = float3(0.0f, 1.0f, 0.0f);

#line 275
    }
    else
    {

#line 275
        up_0 = float3(1.0f, 0.0f, 0.0f);

#line 275
    }
    float3 tangent_0 = normalize(cross(up_0, normal_1));

    return normalize(tangent_0 * float3(x_0)  + cross(normal_1, tangent_0) * float3(y_0)  + normal_1 * float3(z_0) );
}


#line 226
uint spatial_hash_cell_0(int3 cell_0, uint table_size_0)
{


    uint _S23 = ((((as_type<uint>((cell_0.x))) * 73856093U) ^ ((as_type<uint>((cell_0.y))) * 19349663U)) ^ ((as_type<uint>((cell_0.z))) * 83492791U)) % max(table_size_0, 1U);

#line 230
    return _S23;
}

float3 evaluate_spatial_hash_sh_l2_0(float3 world_pos_0, float3 normal_2, KernelContext_0 thread* kernelContext_1)
{

#line 234
    uint table_size_1 = kernelContext_1->g_gi_frame_0->counts_tick_0.z;
    if(table_size_1 == 0U)
    {

#line 236
        return float3(0.0f, 0.0f, 0.0f);
    }

    int3 _S24 = int3(floor(world_pos_0 / float3(max(kernelContext_1->g_gi_frame_0->sh_grid_params_0.x, 0.25f)) ));
    uint slot_0 = spatial_hash_cell_0(_S24, table_size_1);

#line 240
    const SpatialHashShCell_natural_0 device* _S25 = kernelContext_1->g_sh_cache_0+slot_0;

#line 240
    int4 _S26 = int4(_S25->cell_key_valid_0) ;

#line 240
    bool _S27;

    if((_S26.w) <= int(0))
    {

#line 242
        _S27 = true;

#line 242
    }
    else
    {

#line 242
        _S27 = (_S26.x) != (_S24.x);

#line 242
    }
    if(_S27)
    {

#line 243
        _S27 = true;

#line 243
    }
    else
    {

#line 243
        _S27 = (_S26.y) != (_S24.y);

#line 243
    }
    if(_S27)
    {

#line 244
        _S27 = true;

#line 244
    }
    else
    {

#line 244
        _S27 = (_S26.z) != (_S24.z);

#line 244
    }

#line 242
    if(_S27)
    {


        return float3(0.0f, 0.0f, 0.0f);
    }

    float3 n_0 = normalize(normal_2);
    thread array<float, int(9)> b_0;
    b_0[int(0)] = 0.88622689247131348f;
    float _S28 = n_0.y;

#line 252
    b_0[int(1)] = 0.48860251903533936f * _S28 * 2.0943951606750488f;
    float _S29 = n_0.z;

#line 253
    b_0[int(2)] = 0.48860251903533936f * _S29 * 2.0943951606750488f;
    float _S30 = n_0.x;

#line 254
    b_0[int(3)] = 0.48860251903533936f * _S30 * 2.0943951606750488f;
    float _S31 = 1.0925484895706177f * _S30;

#line 255
    b_0[int(4)] = _S31 * _S28 * 0.78539818525314331f;
    b_0[int(5)] = 1.0925484895706177f * _S28 * _S29 * 0.78539818525314331f;
    b_0[int(6)] = 0.31539157032966614f * (3.0f * _S29 * _S29 - 1.0f) * 0.78539818525314331f;
    b_0[int(7)] = _S31 * _S29 * 0.78539818525314331f;
    b_0[int(8)] = 0.54627424478530884f * (_S30 * _S30 - _S28 * _S28) * 0.78539818525314331f;

    float3 _S32 = float3(0.0f, 0.0f, 0.0f);

#line 261
    int k_0 = int(0);

#line 261
    float3 irr_0 = _S32;
    for(;;)
    {

#line 262
        if(k_0 < int(9))
        {
        }
        else
        {

#line 262
            break;
        }

#line 263
        float3 irr_1 = irr_0 + (float4((&_S25->sh_coeffs_0)->data_1[k_0]) ).xyz * float3(b_0[k_0]) ;

#line 262
        k_0 = k_0 + int(1);

#line 262
        irr_0 = irr_1;

#line 262
    }


    return max(irr_0, _S32);
}


#line 51
struct TemporalBridgeRadianceMotion_0
{
    float4 noisy_radiance_0;
    float2 motion_vectors_0;
    float linear_view_depth_0;
    float specular_hit_distance_0;
};


#line 58
struct TemporalBridgeSurfaceReactive_0
{
    float4 world_normal_roughness_0;
    float reactive_mask_0;
    float direct_sun_visibility_0;
    float gi_reservoir_weight_0;
    float pad_0;
};


#line 66
struct TemporalReconstructionBridgePixel_0
{
    TemporalBridgeRadianceMotion_0 radiance_motion_0;
    TemporalBridgeSurfaceReactive_0 surface_reactive_0;
};


#line 283
[[kernel]] void cs_restir_gi(uint3 dispatch_id_0 [[thread_position_in_grid]], GiFrameUniforms_natural_0 constant* g_gi_frame_1 [[buffer(0)]], const GiSceneBox_natural_0 device* g_scene_boxes_1 [[buffer(1)]], TemporalReconstructionBridgePixel_natural_0 device* g_bridge_out_1 [[buffer(4)]], const GiPointLight_natural_0 device* g_point_lights_1 [[buffer(2)]], const SpatialHashShCell_natural_0 device* g_sh_cache_1 [[buffer(3)]])
{

#line 283
    thread KernelContext_0 kernelContext_2;

#line 283
    (&kernelContext_2)->g_gi_frame_0 = g_gi_frame_1;

#line 283
    (&kernelContext_2)->g_scene_boxes_0 = g_scene_boxes_1;

#line 283
    (&kernelContext_2)->g_bridge_out_0 = g_bridge_out_1;

#line 283
    (&kernelContext_2)->g_point_lights_0 = g_point_lights_1;

#line 283
    (&kernelContext_2)->g_sh_cache_0 = g_sh_cache_1;
    uint width_0 = uint(g_gi_frame_1->camera_pos_width_0.w);
    uint height_0 = uint(g_gi_frame_1->sun_color_height_0.w);
    uint _S33 = dispatch_id_0.x;

#line 286
    bool _S34;

#line 286
    if(_S33 >= width_0)
    {

#line 286
        _S34 = true;

#line 286
    }
    else
    {

#line 286
        _S34 = (dispatch_id_0.y) >= height_0;

#line 286
    }

#line 286
    if(_S34)
    {

#line 287
        return;
    }

    uint pixel_idx_0 = dispatch_id_0.y * width_0 + _S33;
    float2 uv_0 = (float2(dispatch_id_0.xy) + float2(0.5f) ) / float2(float(width_0), float(height_0));
    float2 ndc_0 = float2(uv_0.x * 2.0f - 1.0f, 1.0f - uv_0.y * 2.0f);

    float4 far_h_0 = (((float4(ndc_0, 1.0f, 1.0f)) * (matrix<float,int(4),int(4)> ((&kernelContext_2)->g_gi_frame_0->inv_view_proj_0.data_0[int(0)][int(0)], (&kernelContext_2)->g_gi_frame_0->inv_view_proj_0.data_0[int(1)][int(0)], (&kernelContext_2)->g_gi_frame_0->inv_view_proj_0.data_0[int(2)][int(0)], (&kernelContext_2)->g_gi_frame_0->inv_view_proj_0.data_0[int(3)][int(0)], (&kernelContext_2)->g_gi_frame_0->inv_view_proj_0.data_0[int(0)][int(1)], (&kernelContext_2)->g_gi_frame_0->inv_view_proj_0.data_0[int(1)][int(1)], (&kernelContext_2)->g_gi_frame_0->inv_view_proj_0.data_0[int(2)][int(1)], (&kernelContext_2)->g_gi_frame_0->inv_view_proj_0.data_0[int(3)][int(1)], (&kernelContext_2)->g_gi_frame_0->inv_view_proj_0.data_0[int(0)][int(2)], (&kernelContext_2)->g_gi_frame_0->inv_view_proj_0.data_0[int(1)][int(2)], (&kernelContext_2)->g_gi_frame_0->inv_view_proj_0.data_0[int(2)][int(2)], (&kernelContext_2)->g_gi_frame_0->inv_view_proj_0.data_0[int(3)][int(2)], (&kernelContext_2)->g_gi_frame_0->inv_view_proj_0.data_0[int(0)][int(3)], (&kernelContext_2)->g_gi_frame_0->inv_view_proj_0.data_0[int(1)][int(3)], (&kernelContext_2)->g_gi_frame_0->inv_view_proj_0.data_0[int(2)][int(3)], (&kernelContext_2)->g_gi_frame_0->inv_view_proj_0.data_0[int(3)][int(3)]))));

    float3 ray_origin_1 = g_gi_frame_1->camera_pos_width_0.xyz;
    float3 ray_dir_0 = normalize(far_h_0.xyz / float3(max(abs(far_h_0.w), 9.9999997473787516e-06f))  - ray_origin_1);
    float _S35 = max((&kernelContext_2)->g_gi_frame_0->sh_grid_params_0.w, 100.0f);

#line 298
    InlineRayHit_0 _S36 = trace_inline_rayquery_0(ray_origin_1, ray_dir_0, 0.0010000000474974513f, _S35, 1U, &kernelContext_2);

#line 309
    thread TemporalReconstructionBridgePixel_0 out_px_0;
    if(!_S36.hit_0)
    {
        float3 sky_0 = mix(float3(0.059999998658895493f, 0.079999998211860657f, 0.11999999731779099f), float3(0.23999999463558197f, 0.34000000357627869f, 0.51999998092651367f), float3(clamp(0.5f * ray_dir_0.y + 0.5f, 0.0f, 1.0f)) );
        (&(&out_px_0)->radiance_motion_0)->noisy_radiance_0 = float4(sky_0, luma_rgb_0(sky_0));
        (&(&out_px_0)->radiance_motion_0)->motion_vectors_0 = float2(0.0f, 0.0f);
        (&(&out_px_0)->radiance_motion_0)->linear_view_depth_0 = _S35;
        (&(&out_px_0)->radiance_motion_0)->specular_hit_distance_0 = _S35;
        (&(&out_px_0)->surface_reactive_0)->world_normal_roughness_0 = float4(0.0f, 1.0f, 0.0f, 1.0f);
        (&(&out_px_0)->surface_reactive_0)->reactive_mask_0 = 0.0f;
        (&(&out_px_0)->surface_reactive_0)->direct_sun_visibility_0 = 1.0f;
        (&(&out_px_0)->surface_reactive_0)->gi_reservoir_weight_0 = 0.0f;
        (&(&out_px_0)->surface_reactive_0)->pad_0 = 0.0f;

#line 321
        TemporalReconstructionBridgePixel_natural_0 device* _S37 = (&kernelContext_2)->g_bridge_out_0+pixel_idx_0;

#line 321
        (&_S37->radiance_motion_0)->noisy_radiance_0 = packed_float4(out_px_0.radiance_motion_0.noisy_radiance_0) ;

#line 321
        (&_S37->radiance_motion_0)->motion_vectors_0 = packed_float2(out_px_0.radiance_motion_0.motion_vectors_0) ;

#line 321
        (&_S37->radiance_motion_0)->linear_view_depth_0 = out_px_0.radiance_motion_0.linear_view_depth_0;

#line 321
        (&_S37->radiance_motion_0)->specular_hit_distance_0 = out_px_0.radiance_motion_0.specular_hit_distance_0;

#line 321
        (&_S37->surface_reactive_0)->world_normal_roughness_0 = packed_float4(out_px_0.surface_reactive_0.world_normal_roughness_0) ;

#line 321
        (&_S37->surface_reactive_0)->reactive_mask_0 = out_px_0.surface_reactive_0.reactive_mask_0;

#line 321
        (&_S37->surface_reactive_0)->direct_sun_visibility_0 = out_px_0.surface_reactive_0.direct_sun_visibility_0;

#line 321
        (&_S37->surface_reactive_0)->gi_reservoir_weight_0 = out_px_0.surface_reactive_0.gi_reservoir_weight_0;

#line 321
        (&_S37->surface_reactive_0)->pad_0 = out_px_0.surface_reactive_0.pad_0;

        return;
    }

    GiSceneBox_natural_0 surf_0 = (&kernelContext_2)->g_scene_boxes_0[_S36.box_index_0];
    float3 hit_pos_0 = ray_origin_1 + ray_dir_0 * float3(_S36.t_0) ;

#line 327
    float3 _S38 = float3(0.0020000000949949026f) ;

    float3 bias_origin_0 = hit_pos_0 + _S36.normal_0 * _S38;
    float3 albedo_0 = (float4(surf_0.albedo_spec_0) ).xyz;
    float roughness_0 = clamp((float4(surf_0.bmin_roughness_0) ).w, 0.045000001788139343f, 1.0f);

    thread uint seed_1 = pcg_hash_0(pixel_idx_0 ^ ((&kernelContext_2)->g_gi_frame_0->counts_tick_0.w * 1664525U + 1013904223U));


    thread ReStirReservoir_0 di_res_0;
    float3 _S39 = float3(0.0f, 0.0f, 0.0f);

#line 337
    (&di_res_0)->sample_radiance_0 = _S39;
    (&di_res_0)->w_sum_0 = 0.0f;
    (&di_res_0)->m_samples_0 = 0.0f;
    (&di_res_0)->target_pdf_0 = 0.0f;
    (&di_res_0)->weight_0 = 0.0f;

    float3 sun_dir_0 = normalize((&kernelContext_2)->g_gi_frame_0->sun_dir_intensity_0.xyz);
    float _S40 = max(dot(_S36.normal_0, sun_dir_0), 0.0f);

#line 344
    float direct_sun_vis_0;

    if(_S40 > 0.0f)
    {

#line 346
        InlineRayHit_0 _S41 = trace_inline_rayquery_0(bias_origin_0, sun_dir_0, 0.0020000000949949026f, _S35, 2U, &kernelContext_2);

#line 354
        if(!_S41.hit_0)
        {

            float3 contrib_0 = albedo_0 * float3(0.31830987334251404f)  * (g_gi_frame_1->sun_color_height_0.xyz * float3((&kernelContext_2)->g_gi_frame_0->sun_dir_intensity_0.w) ) * float3(_S40) ;
            float _S42 = max(luma_rgb_0(contrib_0), 9.9999997473787516e-05f);
            float _S43 = rand01_0(&seed_1);

#line 359
            reservoir_update_0(&di_res_0, contrib_0, _S42, _S42, _S43);

#line 359
            direct_sun_vis_0 = 1.0f;

#line 354
        }
        else
        {

#line 354
            direct_sun_vis_0 = 0.0f;

#line 354
        }

#line 346
    }
    else
    {

#line 346
        direct_sun_vis_0 = 0.0f;

#line 346
    }

#line 363
    uint _S44 = min((&kernelContext_2)->g_gi_frame_0->counts_tick_0.y, 16U);

#line 363
    uint li_0 = 0U;
    for(;;)
    {

#line 364
        if(li_0 < _S44)
        {
        }
        else
        {

#line 364
            break;
        }

#line 365
        GiPointLight_natural_0 pl_0 = (&kernelContext_2)->g_point_lights_0[li_0];
        float3 to_l_0 = (float4(pl_0.pos_radius_0) ).xyz - bias_origin_0;
        float _S45 = max(dot(to_l_0, to_l_0), 0.039999999105930328f);
        float dist_0 = sqrt(_S45);
        float3 l_dir_0 = to_l_0 / float3(dist_0) ;
        float _S46 = max(dot(_S36.normal_0, l_dir_0), 0.0f);
        if(_S46 > 0.0f)
        {

#line 371
            InlineRayHit_0 _S47 = trace_inline_rayquery_0(bias_origin_0, l_dir_0, 0.0020000000949949026f, max(dist_0 - 0.019999999552965164f, 0.0030000000260770321f), 2U, &kernelContext_2);

#line 379
            if(!_S47.hit_0)
            {

#line 379
                float4 _S48 = float4(pl_0.color_intensity_0) ;

                float3 contrib_1 = albedo_0 * float3(0.31830987334251404f)  * _S48.xyz * float3((_S48.w / (_S45 + 0.25f)))  * float3(_S46) ;
                float _S49 = max(luma_rgb_0(contrib_1), 9.9999997473787516e-05f);
                float _S50 = rand01_0(&seed_1);

#line 383
                reservoir_update_0(&di_res_0, contrib_1, _S49, _S49, _S50);

#line 379
            }

#line 371
        }

#line 364
        li_0 = li_0 + 1U;

#line 364
    }

#line 387
    reservoir_finalize_0(&di_res_0);
    float3 direct_radiance_0 = (&di_res_0)->sample_radiance_0 * float3((&di_res_0)->weight_0) ;


    thread ReStirReservoir_0 pt_res_0;
    (&pt_res_0)->sample_radiance_0 = _S39;
    (&pt_res_0)->w_sum_0 = 0.0f;
    (&pt_res_0)->m_samples_0 = 0.0f;
    (&pt_res_0)->target_pdf_0 = 0.0f;
    (&pt_res_0)->weight_0 = 0.0f;

    float _S51 = rand01_0(&seed_1);

#line 398
    float _S52 = rand01_0(&seed_1);

#line 398
    float3 bounce_dir_0 = sample_cosine_hemisphere_0(_S36.normal_0, _S51, _S52);

#line 398
    InlineRayHit_0 _S53 = trace_inline_rayquery_0(bias_origin_0, bounce_dir_0, 0.0020000000949949026f, _S35, 2U, &kernelContext_2);

#line 398
    float spec_hit_dist_0;

#line 408
    if(_S53.hit_0)
    {
        GiSceneBox_natural_0 bsurf_0 = (&kernelContext_2)->g_scene_boxes_0[_S53.box_index_0];
        float3 bpos_0 = bias_origin_0 + bounce_dir_0 * float3(_S53.t_0) ;

        float3 bounce_emit_0 = (float4(bsurf_0.emissive_pad_0) ).xyz;



        float _S54 = max(dot(_S53.normal_0, sun_dir_0), 0.0f);

#line 417
        float3 b_direct_0;
        if(_S54 > 0.0f)
        {

#line 418
            InlineRayHit_0 _S55 = trace_inline_rayquery_0(bpos_0 + _S53.normal_0 * _S38, sun_dir_0, 0.0020000000949949026f, _S35, 2U, &kernelContext_2);

#line 426
            if(!_S55.hit_0)
            {

#line 426
                b_direct_0 = (float4(bsurf_0.albedo_spec_0) ).xyz * float3(0.31830987334251404f)  * (g_gi_frame_1->sun_color_height_0.xyz * float3((&kernelContext_2)->g_gi_frame_0->sun_dir_intensity_0.w) ) * float3(_S54) ;

#line 426
            }
            else
            {

#line 426
                b_direct_0 = _S39;

#line 426
            }

#line 418
        }
        else
        {

#line 418
            b_direct_0 = _S39;

#line 418
        }

#line 418
        float3 _S56 = evaluate_spatial_hash_sh_l2_0(bpos_0, _S53.normal_0, &kernelContext_2);

#line 433
        float3 bounce_rad_0 = albedo_0 * (bounce_emit_0 + b_direct_0 + (float4(bsurf_0.albedo_spec_0) ).xyz * _S56 * float3(0.31830987334251404f) );
        float _S57 = max(luma_rgb_0(bounce_rad_0), 9.9999997473787516e-05f);
        float _S58 = rand01_0(&seed_1);

#line 435
        reservoir_update_0(&pt_res_0, bounce_rad_0, _S57, _S57, _S58);

#line 435
        spec_hit_dist_0 = _S53.t_0;

#line 408
    }
    else
    {

#line 437
        float3 sky_fill_0 = albedo_0 * float3((&kernelContext_2)->g_gi_frame_0->sh_grid_params_0.y)  * float3(0.20000000298023224f, 0.2800000011920929f, 0.41999998688697815f);
        float _S59 = max(luma_rgb_0(sky_fill_0), 9.9999997473787516e-05f);
        float _S60 = rand01_0(&seed_1);

#line 439
        reservoir_update_0(&pt_res_0, sky_fill_0, _S59, _S59, _S60);

#line 439
        spec_hit_dist_0 = _S35;

#line 408
    }

#line 441
    reservoir_finalize_0(&pt_res_0);

#line 441
    float3 _S61 = evaluate_spatial_hash_sh_l2_0(hit_pos_0, _S36.normal_0, &kernelContext_2);

#line 446
    float3 _S62 = (float4(surf_0.emissive_pad_0) ).xyz;

#line 446
    float3 total_radiance_0 = _S62 + direct_radiance_0 + ((&pt_res_0)->sample_radiance_0 * float3((&pt_res_0)->weight_0)  * float3((&kernelContext_2)->g_gi_frame_0->sh_grid_params_0.z)  + _S61 * albedo_0 * float3(0.31830987334251404f)  * float3(0.25f) );


    float4 prev_clip_0 = (((float4(hit_pos_0, 1.0f)) * (matrix<float,int(4),int(4)> ((&kernelContext_2)->g_gi_frame_0->prev_view_proj_0.data_0[int(0)][int(0)], (&kernelContext_2)->g_gi_frame_0->prev_view_proj_0.data_0[int(1)][int(0)], (&kernelContext_2)->g_gi_frame_0->prev_view_proj_0.data_0[int(2)][int(0)], (&kernelContext_2)->g_gi_frame_0->prev_view_proj_0.data_0[int(3)][int(0)], (&kernelContext_2)->g_gi_frame_0->prev_view_proj_0.data_0[int(0)][int(1)], (&kernelContext_2)->g_gi_frame_0->prev_view_proj_0.data_0[int(1)][int(1)], (&kernelContext_2)->g_gi_frame_0->prev_view_proj_0.data_0[int(2)][int(1)], (&kernelContext_2)->g_gi_frame_0->prev_view_proj_0.data_0[int(3)][int(1)], (&kernelContext_2)->g_gi_frame_0->prev_view_proj_0.data_0[int(0)][int(2)], (&kernelContext_2)->g_gi_frame_0->prev_view_proj_0.data_0[int(1)][int(2)], (&kernelContext_2)->g_gi_frame_0->prev_view_proj_0.data_0[int(2)][int(2)], (&kernelContext_2)->g_gi_frame_0->prev_view_proj_0.data_0[int(3)][int(2)], (&kernelContext_2)->g_gi_frame_0->prev_view_proj_0.data_0[int(0)][int(3)], (&kernelContext_2)->g_gi_frame_0->prev_view_proj_0.data_0[int(1)][int(3)], (&kernelContext_2)->g_gi_frame_0->prev_view_proj_0.data_0[int(2)][int(3)], (&kernelContext_2)->g_gi_frame_0->prev_view_proj_0.data_0[int(3)][int(3)]))));

    float2 motion_0 = ndc_0 - prev_clip_0.xy / float2(max(abs(prev_clip_0.w), 9.9999997473787516e-06f)) ;
    float reactive_0 = clamp(luma_rgb_0(_S62) * 0.5f + (1.0f - roughness_0) * 0.25f, 0.0f, 1.0f);

    (&(&out_px_0)->radiance_motion_0)->noisy_radiance_0 = float4(total_radiance_0, luma_rgb_0(total_radiance_0));
    (&(&out_px_0)->radiance_motion_0)->motion_vectors_0 = motion_0;
    (&(&out_px_0)->radiance_motion_0)->linear_view_depth_0 = _S36.t_0;
    (&(&out_px_0)->radiance_motion_0)->specular_hit_distance_0 = spec_hit_dist_0;
    (&(&out_px_0)->surface_reactive_0)->world_normal_roughness_0 = float4(_S36.normal_0, roughness_0);
    (&(&out_px_0)->surface_reactive_0)->reactive_mask_0 = reactive_0;
    (&(&out_px_0)->surface_reactive_0)->direct_sun_visibility_0 = direct_sun_vis_0;
    (&(&out_px_0)->surface_reactive_0)->gi_reservoir_weight_0 = (&pt_res_0)->weight_0;
    (&(&out_px_0)->surface_reactive_0)->pad_0 = 0.0f;

#line 462
    TemporalReconstructionBridgePixel_natural_0 device* _S63 = (&kernelContext_2)->g_bridge_out_0+pixel_idx_0;

#line 462
    (&_S63->radiance_motion_0)->noisy_radiance_0 = packed_float4(out_px_0.radiance_motion_0.noisy_radiance_0) ;

#line 462
    (&_S63->radiance_motion_0)->motion_vectors_0 = packed_float2(out_px_0.radiance_motion_0.motion_vectors_0) ;

#line 462
    (&_S63->radiance_motion_0)->linear_view_depth_0 = out_px_0.radiance_motion_0.linear_view_depth_0;

#line 462
    (&_S63->radiance_motion_0)->specular_hit_distance_0 = out_px_0.radiance_motion_0.specular_hit_distance_0;

#line 462
    (&_S63->surface_reactive_0)->world_normal_roughness_0 = packed_float4(out_px_0.surface_reactive_0.world_normal_roughness_0) ;

#line 462
    (&_S63->surface_reactive_0)->reactive_mask_0 = out_px_0.surface_reactive_0.reactive_mask_0;

#line 462
    (&_S63->surface_reactive_0)->direct_sun_visibility_0 = out_px_0.surface_reactive_0.direct_sun_visibility_0;

#line 462
    (&_S63->surface_reactive_0)->gi_reservoir_weight_0 = out_px_0.surface_reactive_0.gi_reservoir_weight_0;

#line 462
    (&_S63->surface_reactive_0)->pad_0 = out_px_0.surface_reactive_0.pad_0;

    return;
}

