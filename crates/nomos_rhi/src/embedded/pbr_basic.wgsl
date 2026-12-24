struct VertexData_std430_0
{
    @align(16) pos_u_0 : vec4<f32>,
    @align(16) norm_v_0 : vec4<f32>,
};

@binding(2) @group(0) var<storage, read> g_vertices_0 : array<VertexData_std430_0>;

struct _MatrixStorage_float4x4_ColMajorstd140_0
{
    @align(16) data_0 : array<vec4<f32>, i32(4)>,
};

struct DrawUniforms_std140_0
{
    @align(16) model_0 : _MatrixStorage_float4x4_ColMajorstd140_0,
    @align(16) base_color_0 : vec4<f32>,
    @align(16) metallic_roughness_mat_id_0 : vec4<f32>,
};

@binding(1) @group(0) var<uniform> g_draw_0 : DrawUniforms_std140_0;
struct FrameUniforms_std140_0
{
    @align(16) view_proj_0 : _MatrixStorage_float4x4_ColMajorstd140_0,
    @align(16) sun_dir_intensity_0 : vec4<f32>,
    @align(16) sun_color_0 : vec4<f32>,
    @align(16) camera_pos_rel_0 : vec4<f32>,
};

@binding(0) @group(0) var<uniform> g_frame_0 : FrameUniforms_std140_0;
@binding(3) @group(0) var g_albedo_tex_0 : texture_2d<f32>;

@binding(4) @group(0) var g_linear_sampler_0 : sampler;

struct MaterialSample_0
{
     albedo_0 : vec3<f32>,
     metallic_0 : f32,
     roughness_0 : f32,
};

fn WebGpuAtlasMaterialFetch_fetch_0( uv_0 : vec2<f32>,  baseColor_0 : vec4<f32>,  mrMatId_0 : vec4<f32>) -> MaterialSample_0
{
    var s_0 : MaterialSample_0;
    s_0.albedo_0 = baseColor_0.xyz * mix(vec3<f32>(1.0f, 1.0f, 1.0f), (textureSample((g_albedo_tex_0), (g_linear_sampler_0), (fract(uv_0)))).xyz, vec3<f32>(saturate(mrMatId_0.z)));
    s_0.metallic_0 = saturate(mrMatId_0.x);
    s_0.roughness_0 = clamp(mrMatId_0.y, 0.045000001788139343f, 1.0f);
    return s_0;
}

fn evaluate_material_0( uv_1 : vec2<f32>,  baseColor_1 : vec4<f32>,  mrMatId_1 : vec4<f32>) -> MaterialSample_0
{
    return WebGpuAtlasMaterialFetch_fetch_0(uv_1, baseColor_1, mrMatId_1);
}

struct VertexOut_0
{
    @builtin(position) clip_pos_0 : vec4<f32>,
    @location(0) world_pos_0 : vec3<f32>,
    @location(1) world_normal_0 : vec3<f32>,
    @location(2) uv_2 : vec2<f32>,
};

@vertex
fn vs_main(@builtin(vertex_index) vid_0 : u32) -> VertexOut_0
{
    var v_0 : VertexData_std430_0 = g_vertices_0[vid_0];
    var world_p_0 : vec4<f32> = (((vec4<f32>(v_0.pos_u_0.xyz, 1.0f)) * (mat4x4<f32>(g_draw_0.model_0.data_0[i32(0)][i32(0)], g_draw_0.model_0.data_0[i32(1)][i32(0)], g_draw_0.model_0.data_0[i32(2)][i32(0)], g_draw_0.model_0.data_0[i32(3)][i32(0)], g_draw_0.model_0.data_0[i32(0)][i32(1)], g_draw_0.model_0.data_0[i32(1)][i32(1)], g_draw_0.model_0.data_0[i32(2)][i32(1)], g_draw_0.model_0.data_0[i32(3)][i32(1)], g_draw_0.model_0.data_0[i32(0)][i32(2)], g_draw_0.model_0.data_0[i32(1)][i32(2)], g_draw_0.model_0.data_0[i32(2)][i32(2)], g_draw_0.model_0.data_0[i32(3)][i32(2)], g_draw_0.model_0.data_0[i32(0)][i32(3)], g_draw_0.model_0.data_0[i32(1)][i32(3)], g_draw_0.model_0.data_0[i32(2)][i32(3)], g_draw_0.model_0.data_0[i32(3)][i32(3)]))));
    var _S1 : mat4x4<f32> = mat4x4<f32>(g_draw_0.model_0.data_0[i32(0)][i32(0)], g_draw_0.model_0.data_0[i32(1)][i32(0)], g_draw_0.model_0.data_0[i32(2)][i32(0)], g_draw_0.model_0.data_0[i32(3)][i32(0)], g_draw_0.model_0.data_0[i32(0)][i32(1)], g_draw_0.model_0.data_0[i32(1)][i32(1)], g_draw_0.model_0.data_0[i32(2)][i32(1)], g_draw_0.model_0.data_0[i32(3)][i32(1)], g_draw_0.model_0.data_0[i32(0)][i32(2)], g_draw_0.model_0.data_0[i32(1)][i32(2)], g_draw_0.model_0.data_0[i32(2)][i32(2)], g_draw_0.model_0.data_0[i32(3)][i32(2)], g_draw_0.model_0.data_0[i32(0)][i32(3)], g_draw_0.model_0.data_0[i32(1)][i32(3)], g_draw_0.model_0.data_0[i32(2)][i32(3)], g_draw_0.model_0.data_0[i32(3)][i32(3)]);
    var world_n_0 : vec3<f32> = (((v_0.norm_v_0.xyz) * (mat3x3<f32>(_S1[i32(0)].xyz, _S1[i32(1)].xyz, _S1[i32(2)].xyz))));
    var out_v_0 : VertexOut_0;
    out_v_0.clip_pos_0 = (((world_p_0) * (mat4x4<f32>(g_frame_0.view_proj_0.data_0[i32(0)][i32(0)], g_frame_0.view_proj_0.data_0[i32(1)][i32(0)], g_frame_0.view_proj_0.data_0[i32(2)][i32(0)], g_frame_0.view_proj_0.data_0[i32(3)][i32(0)], g_frame_0.view_proj_0.data_0[i32(0)][i32(1)], g_frame_0.view_proj_0.data_0[i32(1)][i32(1)], g_frame_0.view_proj_0.data_0[i32(2)][i32(1)], g_frame_0.view_proj_0.data_0[i32(3)][i32(1)], g_frame_0.view_proj_0.data_0[i32(0)][i32(2)], g_frame_0.view_proj_0.data_0[i32(1)][i32(2)], g_frame_0.view_proj_0.data_0[i32(2)][i32(2)], g_frame_0.view_proj_0.data_0[i32(3)][i32(2)], g_frame_0.view_proj_0.data_0[i32(0)][i32(3)], g_frame_0.view_proj_0.data_0[i32(1)][i32(3)], g_frame_0.view_proj_0.data_0[i32(2)][i32(3)], g_frame_0.view_proj_0.data_0[i32(3)][i32(3)]))));
    out_v_0.world_pos_0 = world_p_0.xyz;
    out_v_0.world_normal_0 = normalize(world_n_0);
    out_v_0.uv_2 = vec2<f32>(v_0.pos_u_0.w, v_0.norm_v_0.w);
    return out_v_0;
}

fn distribution_ggx_0( n_dot_h_0 : f32,  roughness_1 : f32) -> f32
{
    var a_0 : f32 = roughness_1 * roughness_1;
    var a2_0 : f32 = a_0 * a_0;
    var denom_0 : f32 = n_dot_h_0 * n_dot_h_0 * (a2_0 - 1.0f) + 1.0f;
    return a2_0 / max(3.1415927410125732f * denom_0 * denom_0, 9.9999997473787516e-06f);
}

fn geometry_schlick_ggx_0( n_dot_v_0 : f32,  roughness_2 : f32) -> f32
{
    var r_0 : f32 = roughness_2 + 1.0f;
    var k_0 : f32 = r_0 * r_0 / 8.0f;
    return n_dot_v_0 / max(n_dot_v_0 * (1.0f - k_0) + k_0, 9.9999997473787516e-06f);
}

fn fresnel_schlick_0( cos_theta_0 : f32,  f0_0 : vec3<f32>) -> vec3<f32>
{
    return f0_0 + (vec3<f32>(1.0f) - f0_0) * vec3<f32>(pow(clamp(1.0f - cos_theta_0, 0.0f, 1.0f), 5.0f));
}

fn aces_filmic_tonemap_0( x_0 : vec3<f32>) -> vec3<f32>
{
    return clamp(x_0 * (vec3<f32>(2.5099999904632568f) * x_0 + vec3<f32>(0.029999999329447746f)) / (x_0 * (vec3<f32>(2.4300000667572021f) * x_0 + vec3<f32>(0.5899999737739563f)) + vec3<f32>(0.14000000059604645f)), vec3<f32>(0.0f), vec3<f32>(1.0f));
}

struct pixelOutput_0
{
    @location(0) output_0 : vec4<f32>,
};

struct pixelInput_0
{
    @location(0) world_pos_1 : vec3<f32>,
    @location(1) world_normal_1 : vec3<f32>,
    @location(2) uv_3 : vec2<f32>,
};

@fragment
fn fs_main( _S2 : pixelInput_0, @builtin(position) clip_pos_1 : vec4<f32>) -> pixelOutput_0
{
    var _S3 : MaterialSample_0 = evaluate_material_0(_S2.uv_3, g_draw_0.base_color_0, g_draw_0.metallic_roughness_mat_id_0);
    var n_0 : vec3<f32> = normalize(_S2.world_normal_1);
    var v_1 : vec3<f32> = normalize(g_frame_0.camera_pos_rel_0.xyz - _S2.world_pos_1);
    var l_0 : vec3<f32> = normalize(g_frame_0.sun_dir_intensity_0.xyz);
    var h_0 : vec3<f32> = normalize(v_1 + l_0);
    var _S4 : f32 = max(dot(n_0, l_0), 0.0f);
    var _S5 : f32 = max(dot(n_0, v_1), 9.9999997473787516e-05f);
    var f_0 : vec3<f32> = fresnel_schlick_0(max(dot(h_0, v_1), 0.0f), mix(vec3<f32>(0.039999999105930328f, 0.039999999105930328f, 0.039999999105930328f), _S3.albedo_0, vec3<f32>(_S3.metallic_0)));
    var _S6 : pixelOutput_0 = pixelOutput_0( vec4<f32>(pow(max(aces_filmic_tonemap_0(((vec3<f32>(1.0f) - f_0) * vec3<f32>((1.0f - _S3.metallic_0)) * _S3.albedo_0 / vec3<f32>(3.1415927410125732f) + vec3<f32>((distribution_ggx_0(max(dot(n_0, h_0), 0.0f), _S3.roughness_0) * (geometry_schlick_ggx_0(_S5, _S3.roughness_0) * geometry_schlick_ggx_0(_S4, _S3.roughness_0)))) * f_0 / vec3<f32>(max(4.0f * _S5 * _S4, 9.9999997473787516e-05f))) * (g_frame_0.sun_color_0.xyz * vec3<f32>(g_frame_0.sun_dir_intensity_0.w)) * vec3<f32>(_S4) + mix(vec3<f32>(0.090000003576278687f, 0.079999998211860657f, 0.070000000298023224f), vec3<f32>(0.23999999463558197f, 0.31000000238418579f, 0.44999998807907104f), vec3<f32>((0.5f * n_0.y + 0.5f))) * _S3.albedo_0 * vec3<f32>(g_frame_0.sun_color_0.w)), vec3<f32>(0.0f)), vec3<f32>(0.45454543828964233f, 0.45454543828964233f, 0.45454543828964233f)), g_draw_0.base_color_0.w) );
    return _S6;
}

