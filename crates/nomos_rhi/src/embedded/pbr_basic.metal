#include <metal_stdlib>
#include <metal_math>
#include <metal_texture>
using namespace metal;

#line 35 "shaders/pbr_basic.slang"
struct MaterialSample_0
{
    float3 albedo_0;
    float metallic_0;
    float roughness_0;
};


#line 52
struct VertexData_natural_0
{
    packed_float4 pos_u_0;
    packed_float4 norm_v_0;
};


#line 49
struct _MatrixStorage_float4x4_ColMajornatural_0
{
    array<float4, int(4)> data_0;
};


#line 49
struct DrawUniforms_natural_0
{
    _MatrixStorage_float4x4_ColMajornatural_0 model_0;
    float4 base_color_0;
    float4 metallic_roughness_mat_id_0;
};


#line 46
struct FrameUniforms_natural_0
{
    _MatrixStorage_float4x4_ColMajornatural_0 view_proj_0;
    float4 sun_dir_intensity_0;
    float4 sun_color_0;
    float4 camera_pos_rel_0;
};


#line 58
struct KernelContext_0
{
    const VertexData_natural_0 device* g_vertices_0;
    DrawUniforms_natural_0 constant* g_draw_0;
    FrameUniforms_natural_0 constant* g_frame_0;
    texture2d<float, access::sample> g_albedo_tex_0;
    sampler g_linear_sampler_0;
};


#line 61
MaterialSample_0 DesktopBindlessMaterialFetch_fetch_0(float2 uv_0, float4 baseColor_0, float4 mrMatId_0, KernelContext_0 thread* kernelContext_0)
{

    thread MaterialSample_0 s_0;
    (&s_0)->albedo_0 = baseColor_0.xyz * mix(float3(1.0f, 1.0f, 1.0f), ((kernelContext_0->g_albedo_tex_0).sample((kernelContext_0->g_linear_sampler_0), (uv_0))).xyz, float3(saturate(mrMatId_0.z)) );
    (&s_0)->metallic_0 = saturate(mrMatId_0.x);
    (&s_0)->roughness_0 = clamp(mrMatId_0.y, 0.045000001788139343f, 1.0f);
    return s_0;
}


#line 86
MaterialSample_0 evaluate_material_0(float2 uv_1, float4 baseColor_1, float4 mrMatId_1, KernelContext_0 thread* kernelContext_1)
{


    MaterialSample_0 _S1 = DesktopBindlessMaterialFetch_fetch_0(uv_1, baseColor_1, mrMatId_1, kernelContext_1);

    return _S1;
}


#line 116
float distribution_ggx_0(float n_dot_h_0, float roughness_1)
{

#line 117
    float a_0 = roughness_1 * roughness_1;
    float a2_0 = a_0 * a_0;
    float denom_0 = n_dot_h_0 * n_dot_h_0 * (a2_0 - 1.0f) + 1.0f;
    return a2_0 / max(3.1415927410125732f * denom_0 * denom_0, 9.9999997473787516e-06f);
}

float geometry_schlick_ggx_0(float n_dot_v_0, float roughness_2)
{

#line 124
    float r_0 = roughness_2 + 1.0f;
    float k_0 = r_0 * r_0 / 8.0f;
    return n_dot_v_0 / max(n_dot_v_0 * (1.0f - k_0) + k_0, 9.9999997473787516e-06f);
}

float3 fresnel_schlick_0(float cos_theta_0, float3 f0_0)
{

#line 130
    return f0_0 + (float3(1.0f)  - f0_0) * float3(pow(clamp(1.0f - cos_theta_0, 0.0f, 1.0f), 5.0f)) ;
}

float3 aces_filmic_tonemap_0(float3 x_0)
{

#line 139
    return clamp(x_0 * (float3(2.5099999904632568f)  * x_0 + float3(0.029999999329447746f) ) / (x_0 * (float3(2.4300000667572021f)  * x_0 + float3(0.5899999737739563f) ) + float3(0.14000000059604645f) ), float3(0.0f) , float3(1.0f) );
}


#line 139
struct pixelOutput_0
{
    float4 output_0 [[color(0)]];
};


#line 139
struct pixelInput_0
{
    float3 world_pos_0 [[user(TEXCOORD)]];
    float3 world_normal_0 [[user(TEXCOORD_1)]];
    float2 uv_2 [[user(TEXCOORD_2)]];
};


#line 143
[[fragment]] pixelOutput_0 fs_main(pixelInput_0 _S2 [[stage_in]], float4 clip_pos_0 [[position]], const VertexData_natural_0 device* g_vertices_1 [[buffer(2)]], DrawUniforms_natural_0 constant* g_draw_1 [[buffer(1)]], FrameUniforms_natural_0 constant* g_frame_1 [[buffer(0)]], texture2d<float, access::sample> g_albedo_tex_1 [[texture(0)]], sampler g_linear_sampler_1 [[sampler(0)]])
{

#line 143
    thread KernelContext_0 kernelContext_2;

#line 143
    (&kernelContext_2)->g_vertices_0 = g_vertices_1;

#line 143
    (&kernelContext_2)->g_draw_0 = g_draw_1;

#line 143
    (&kernelContext_2)->g_frame_0 = g_frame_1;

#line 143
    (&kernelContext_2)->g_albedo_tex_0 = g_albedo_tex_1;

#line 143
    (&kernelContext_2)->g_linear_sampler_0 = g_linear_sampler_1;

#line 143
    MaterialSample_0 _S3 = evaluate_material_0(_S2.uv_2, g_draw_1->base_color_0, g_draw_1->metallic_roughness_mat_id_0, &kernelContext_2);

#line 156
    float3 n_0 = normalize(_S2.world_normal_0);
    float3 v_0 = normalize((&kernelContext_2)->g_frame_0->camera_pos_rel_0.xyz - _S2.world_pos_0);
    float3 l_0 = normalize((&kernelContext_2)->g_frame_0->sun_dir_intensity_0.xyz);
    float3 h_0 = normalize(v_0 + l_0);

    float _S4 = max(dot(n_0, l_0), 0.0f);
    float _S5 = max(dot(n_0, v_0), 9.9999997473787516e-05f);

#line 170
    float3 f_0 = fresnel_schlick_0(max(dot(h_0, v_0), 0.0f), mix(float3(0.039999999105930328f, 0.039999999105930328f, 0.039999999105930328f), _S3.albedo_0, float3(_S3.metallic_0) ));

#line 170
    pixelOutput_0 _S6 = { float4(pow(max(aces_filmic_tonemap_0(((float3(1.0f)  - f_0) * float3((1.0f - _S3.metallic_0))  * _S3.albedo_0 / float3(3.1415927410125732f)  + float3((distribution_ggx_0(max(dot(n_0, h_0), 0.0f), _S3.roughness_0) * (geometry_schlick_ggx_0(_S5, _S3.roughness_0) * geometry_schlick_ggx_0(_S4, _S3.roughness_0))))  * f_0 / float3(max(4.0f * _S5 * _S4, 9.9999997473787516e-05f)) ) * ((&kernelContext_2)->g_frame_0->sun_color_0.xyz * float3((&kernelContext_2)->g_frame_0->sun_dir_intensity_0.w) ) * float3(_S4)  + mix(float3(0.090000003576278687f, 0.079999998211860657f, 0.070000000298023224f), float3(0.23999999463558197f, 0.31000000238418579f, 0.44999998807907104f), float3((0.5f * n_0.y + 0.5f)) ) * _S3.albedo_0 * float3((&kernelContext_2)->g_frame_0->sun_color_0.w) ), float3(0.0f) ), float3(0.45454543828964233f, 0.45454543828964233f, 0.45454543828964233f)), g_draw_1->base_color_0.w) };

#line 188
    return _S6;
}


#line 188
struct vs_main_Result_0
{
    float4 clip_pos_1 [[position]];
    float3 world_pos_1 [[user(TEXCOORD)]];
    float3 world_normal_1 [[user(TEXCOORD_1)]];
    float2 uv_3 [[user(TEXCOORD_2)]];
};


#line 95
struct VertexOut_0
{
    float4 clip_pos_2;
    float3 world_pos_2;
    float3 world_normal_2;
    float2 uv_4;
};


#line 95
[[vertex]] vs_main_Result_0 vs_main(uint vid_0 [[vertex_id]], const VertexData_natural_0 device* g_vertices_2 [[buffer(2)]], DrawUniforms_natural_0 constant* g_draw_2 [[buffer(1)]], FrameUniforms_natural_0 constant* g_frame_2 [[buffer(0)]], texture2d<float, access::sample> g_albedo_tex_2 [[texture(0)]], sampler g_linear_sampler_2 [[sampler(0)]])
{

#line 95
    thread KernelContext_0 kernelContext_3;

#line 95
    (&kernelContext_3)->g_vertices_0 = g_vertices_2;

#line 95
    (&kernelContext_3)->g_draw_0 = g_draw_2;

#line 95
    (&kernelContext_3)->g_frame_0 = g_frame_2;

#line 95
    (&kernelContext_3)->g_albedo_tex_0 = g_albedo_tex_2;

#line 95
    (&kernelContext_3)->g_linear_sampler_0 = g_linear_sampler_2;

#line 104
    VertexData_natural_0 v_1 = g_vertices_2[vid_0];

#line 104
    float4 _S7 = float4(v_1.pos_u_0) ;
    float4 world_p_0 = (((float4(_S7.xyz, 1.0f)) * (matrix<float,int(4),int(4)> (g_draw_2->model_0.data_0[int(0)][int(0)], g_draw_2->model_0.data_0[int(1)][int(0)], g_draw_2->model_0.data_0[int(2)][int(0)], g_draw_2->model_0.data_0[int(3)][int(0)], g_draw_2->model_0.data_0[int(0)][int(1)], g_draw_2->model_0.data_0[int(1)][int(1)], g_draw_2->model_0.data_0[int(2)][int(1)], g_draw_2->model_0.data_0[int(3)][int(1)], g_draw_2->model_0.data_0[int(0)][int(2)], g_draw_2->model_0.data_0[int(1)][int(2)], g_draw_2->model_0.data_0[int(2)][int(2)], g_draw_2->model_0.data_0[int(3)][int(2)], g_draw_2->model_0.data_0[int(0)][int(3)], g_draw_2->model_0.data_0[int(1)][int(3)], g_draw_2->model_0.data_0[int(2)][int(3)], g_draw_2->model_0.data_0[int(3)][int(3)]))));

#line 105
    matrix<float,int(4),int(4)>  _S8 = matrix<float,int(4),int(4)> (g_draw_2->model_0.data_0[int(0)][int(0)], g_draw_2->model_0.data_0[int(1)][int(0)], g_draw_2->model_0.data_0[int(2)][int(0)], g_draw_2->model_0.data_0[int(3)][int(0)], g_draw_2->model_0.data_0[int(0)][int(1)], g_draw_2->model_0.data_0[int(1)][int(1)], g_draw_2->model_0.data_0[int(2)][int(1)], g_draw_2->model_0.data_0[int(3)][int(1)], g_draw_2->model_0.data_0[int(0)][int(2)], g_draw_2->model_0.data_0[int(1)][int(2)], g_draw_2->model_0.data_0[int(2)][int(2)], g_draw_2->model_0.data_0[int(3)][int(2)], g_draw_2->model_0.data_0[int(0)][int(3)], g_draw_2->model_0.data_0[int(1)][int(3)], g_draw_2->model_0.data_0[int(2)][int(3)], g_draw_2->model_0.data_0[int(3)][int(3)]);

#line 105
    float4 _S9 = float4(v_1.norm_v_0) ;
    float3 world_n_0 = (((_S9.xyz) * (matrix<float,int(3),int(3)> (_S8[int(0)].xyz, _S8[int(1)].xyz, _S8[int(2)].xyz))));

    thread VertexOut_0 out_v_0;
    (&out_v_0)->clip_pos_2 = (((world_p_0) * (matrix<float,int(4),int(4)> (g_frame_2->view_proj_0.data_0[int(0)][int(0)], g_frame_2->view_proj_0.data_0[int(1)][int(0)], g_frame_2->view_proj_0.data_0[int(2)][int(0)], g_frame_2->view_proj_0.data_0[int(3)][int(0)], g_frame_2->view_proj_0.data_0[int(0)][int(1)], g_frame_2->view_proj_0.data_0[int(1)][int(1)], g_frame_2->view_proj_0.data_0[int(2)][int(1)], g_frame_2->view_proj_0.data_0[int(3)][int(1)], g_frame_2->view_proj_0.data_0[int(0)][int(2)], g_frame_2->view_proj_0.data_0[int(1)][int(2)], g_frame_2->view_proj_0.data_0[int(2)][int(2)], g_frame_2->view_proj_0.data_0[int(3)][int(2)], g_frame_2->view_proj_0.data_0[int(0)][int(3)], g_frame_2->view_proj_0.data_0[int(1)][int(3)], g_frame_2->view_proj_0.data_0[int(2)][int(3)], g_frame_2->view_proj_0.data_0[int(3)][int(3)]))));
    (&out_v_0)->world_pos_2 = world_p_0.xyz;
    (&out_v_0)->world_normal_2 = normalize(world_n_0);
    (&out_v_0)->uv_4 = float2(_S7.w, _S9.w);

#line 112
    thread vs_main_Result_0 _S10;

#line 112
    (&_S10)->clip_pos_1 = out_v_0.clip_pos_2;

#line 112
    (&_S10)->world_pos_1 = out_v_0.world_pos_2;

#line 112
    (&_S10)->world_normal_1 = out_v_0.world_normal_2;

#line 112
    (&_S10)->uv_3 = out_v_0.uv_4;

#line 112
    return _S10;
}

