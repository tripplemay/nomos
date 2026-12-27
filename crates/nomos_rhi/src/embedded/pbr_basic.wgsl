struct VertexData_std430_0
{
    @align(16) pos_u_0 : vec4<f32>,
    @align(16) norm_v_0 : vec4<f32>,
    @align(16) color_ao_0 : vec4<f32>,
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
struct PointLightGpu_std140_0
{
    @align(16) pos_radius_0 : vec4<f32>,
    @align(16) color_intensity_0 : vec4<f32>,
};

struct _Array_std140_PointLightGpu16_0
{
    @align(16) data_1 : array<PointLightGpu_std140_0, i32(16)>,
};

struct FrameUniforms_std140_0
{
    @align(16) view_proj_0 : _MatrixStorage_float4x4_ColMajorstd140_0,
    @align(16) sun_dir_intensity_0 : vec4<f32>,
    @align(16) sun_color_0 : vec4<f32>,
    @align(16) camera_pos_rel_0 : vec4<f32>,
    @align(16) fog_color_density_0 : vec4<f32>,
    @align(16) sky_zenith_exposure_0 : vec4<f32>,
    @align(16) sky_horizon_wetness_0 : vec4<f32>,
    @align(16) light_counts_flags_0 : vec4<u32>,
    @align(16) point_lights_0 : _Array_std140_PointLightGpu16_0,
};

@binding(0) @group(0) var<uniform> g_frame_0 : FrameUniforms_std140_0;
@binding(3) @group(0) var g_albedo_array_0 : texture_2d_array<f32>;

@binding(4) @group(0) var g_linear_sampler_0 : sampler;

@binding(5) @group(0) var g_normal_array_0 : texture_2d_array<f32>;

@binding(6) @group(0) var g_orm_array_0 : texture_2d_array<f32>;

struct MaterialSample_0
{
     albedo_0 : vec3<f32>,
     emissive_0 : vec3<f32>,
     tangent_normal_0 : vec3<f32>,
     ao_0 : f32,
     metallic_0 : f32,
     roughness_0 : f32,
     puddle_0 : f32,
};

fn sample_openpbr_layer_0( uv_0 : vec2<f32>,  baseColor_0 : vec4<f32>,  mrMatId_0 : vec4<f32>) -> MaterialSample_0
{
    var uvw_0 : vec3<f32> = vec3<f32>(uv_0, f32(min(u32(max(mrMatId_0.w, 0.0f) + 0.5f), max(g_frame_0.light_counts_flags_0.y, u32(1)) - u32(1))));
    var tex_weight_0 : f32 = saturate(abs(mrMatId_0.z));
    var nrm_rgb_0 : vec3<f32> = (textureSample((g_normal_array_0), (g_linear_sampler_0), ((uvw_0)).xy, i32(((uvw_0)).z))).xyz;
    var orm_0 : vec4<f32> = (textureSample((g_orm_array_0), (g_linear_sampler_0), ((uvw_0)).xy, i32(((uvw_0)).z)));
    var raw_color_0 : vec3<f32> = baseColor_0.xyz;
    const _S1 : vec3<f32> = vec3<f32>(1.0f, 1.0f, 1.0f);
    var _S2 : vec3<f32> = vec3<f32>(tex_weight_0);
    var emissive_1 : vec3<f32> = max(raw_color_0 - _S1, vec3<f32>(0.0f, 0.0f, 0.0f)) * vec3<f32>(2.5f);
    var s_0 : MaterialSample_0;
    s_0.albedo_0 = min(raw_color_0, _S1) * mix(_S1, (textureSample((g_albedo_array_0), (g_linear_sampler_0), ((uvw_0)).xy, i32(((uvw_0)).z))).xyz, _S2);
    s_0.emissive_0 = emissive_1;
    s_0.tangent_normal_0 = mix(vec3<f32>(0.0f, 0.0f, 1.0f), nrm_rgb_0 * vec3<f32>(2.0f) - vec3<f32>(1.0f), _S2);
    s_0.ao_0 = mix(1.0f, orm_0.x, tex_weight_0);
    s_0.roughness_0 = clamp(mix(mrMatId_0.y, orm_0.y, tex_weight_0 * 0.72000002861022949f), 0.045000001788139343f, 1.0f);
    s_0.metallic_0 = saturate(mix(mrMatId_0.x, orm_0.z, tex_weight_0 * 0.55000001192092896f));
    s_0.puddle_0 = orm_0.w * tex_weight_0;
    return s_0;
}

fn WebGpuAtlasMaterialFetch_fetch_0( uv_1 : vec2<f32>,  baseColor_1 : vec4<f32>,  mrMatId_1 : vec4<f32>) -> MaterialSample_0
{
    return sample_openpbr_layer_0(uv_1, baseColor_1, mrMatId_1);
}

fn evaluate_material_0( uv_2 : vec2<f32>,  baseColor_2 : vec4<f32>,  mrMatId_2 : vec4<f32>) -> MaterialSample_0
{
    return WebGpuAtlasMaterialFetch_fetch_0(uv_2, baseColor_2, mrMatId_2);
}

fn tile_meters_for_material_0( layer_0 : u32) -> f32
{
    if(layer_0 == u32(0))
    {
        return 3.2000000476837158f;
    }
    if(layer_0 == u32(1))
    {
        return 2.4000000953674316f;
    }
    if(layer_0 == u32(2))
    {
        return 2.2000000476837158f;
    }
    if(layer_0 == u32(3))
    {
        return 2.5999999046325684f;
    }
    if(layer_0 == u32(6))
    {
        return 1.1000000238418579f;
    }
    if(layer_0 == u32(8))
    {
        return 2.2000000476837158f;
    }
    if(layer_0 == u32(9))
    {
        return 2.4000000953674316f;
    }
    return 2.0f;
}

fn compute_box_uv_scale_0( model_1 : mat4x4<f32>,  local_n_0 : vec3<f32>,  mr_z_0 : f32,  mat_id_0 : f32) -> vec2<f32>
{
    if((mr_z_0 >= 0.0f))
    {
        return vec2<f32>(1.0f, 1.0f);
    }
    var _S3 : mat3x3<f32> = mat3x3<f32>(model_1[i32(0)].xyz, model_1[i32(1)].xyz, model_1[i32(2)].xyz);
    var sx_0 : f32 = length((((vec3<f32>(1.0f, 0.0f, 0.0f)) * (_S3))));
    var sy_0 : f32 = length((((vec3<f32>(0.0f, 1.0f, 0.0f)) * (_S3))));
    var sz_0 : f32 = length((((vec3<f32>(0.0f, 0.0f, 1.0f)) * (_S3))));
    var an_0 : vec3<f32> = abs(local_n_0);
    var _S4 : f32 = an_0.y;
    var _S5 : f32 = an_0.x;
    var _S6 : bool;
    if((_S4 > _S5))
    {
        _S6 = (_S4 > (an_0.z));
    }
    else
    {
        _S6 = false;
    }
    var dims_0 : vec2<f32>;
    if(_S6)
    {
        dims_0 = vec2<f32>(sx_0, sz_0);
    }
    else
    {
        if(((an_0.z) > _S5))
        {
            dims_0 = vec2<f32>(sx_0, sy_0);
        }
        else
        {
            dims_0 = vec2<f32>(sz_0, sy_0);
        }
    }
    return max(dims_0 / vec2<f32>(tile_meters_for_material_0(u32(max(mat_id_0, 0.0f) + 0.5f))), vec2<f32>(0.25f, 0.25f));
}

fn transform_normal_cofactor_0( m_0 : mat4x4<f32>,  n_0 : vec3<f32>) -> vec3<f32>
{
    var _S7 : mat3x3<f32> = mat3x3<f32>(m_0[i32(0)].xyz, m_0[i32(1)].xyz, m_0[i32(2)].xyz);
    var c0_0 : vec3<f32> = cross(_S7[i32(1)], _S7[i32(2)]);
    var c1_0 : vec3<f32> = cross(_S7[i32(2)], _S7[i32(0)]);
    var c2_0 : vec3<f32> = cross(_S7[i32(0)], _S7[i32(1)]);
    var det_0 : f32 = dot(_S7[i32(0)], c0_0);
    var out_n_0 : vec3<f32>;
    if(((abs(det_0)) > 1.00000001335143196e-10f))
    {
        var _S8 : vec3<f32> = vec3<f32>(dot(c0_0, n_0), dot(c1_0, n_0), dot(c2_0, n_0));
        var _S9 : f32;
        if((det_0 >= 0.0f))
        {
            _S9 = 1.0f;
        }
        else
        {
            _S9 = -1.0f;
        }
        out_n_0 = _S8 * vec3<f32>(_S9);
    }
    else
    {
        out_n_0 = (((n_0) * (_S7)));
    }
    var len_sq_0 : f32 = dot(out_n_0, out_n_0);
    if((len_sq_0 > 9.999999960041972e-13f))
    {
        out_n_0 = out_n_0 * vec3<f32>(inverseSqrt(len_sq_0));
    }
    else
    {
        out_n_0 = vec3<f32>(0.0f, 1.0f, 0.0f);
    }
    return out_n_0;
}

struct VertexOut_0
{
    @builtin(position) clip_pos_0 : vec4<f32>,
    @location(0) world_pos_0 : vec3<f32>,
    @location(1) world_normal_0 : vec3<f32>,
    @location(2) uv_3 : vec2<f32>,
    @location(3) color_ao_1 : vec4<f32>,
};

@vertex
fn vs_main(@builtin(vertex_index) vid_0 : u32) -> VertexOut_0
{
    var v_0 : VertexData_std430_0 = g_vertices_0[vid_0];
    var world_p_0 : vec4<f32> = (((vec4<f32>(v_0.pos_u_0.xyz, 1.0f)) * (mat4x4<f32>(g_draw_0.model_0.data_0[i32(0)][i32(0)], g_draw_0.model_0.data_0[i32(1)][i32(0)], g_draw_0.model_0.data_0[i32(2)][i32(0)], g_draw_0.model_0.data_0[i32(3)][i32(0)], g_draw_0.model_0.data_0[i32(0)][i32(1)], g_draw_0.model_0.data_0[i32(1)][i32(1)], g_draw_0.model_0.data_0[i32(2)][i32(1)], g_draw_0.model_0.data_0[i32(3)][i32(1)], g_draw_0.model_0.data_0[i32(0)][i32(2)], g_draw_0.model_0.data_0[i32(1)][i32(2)], g_draw_0.model_0.data_0[i32(2)][i32(2)], g_draw_0.model_0.data_0[i32(3)][i32(2)], g_draw_0.model_0.data_0[i32(0)][i32(3)], g_draw_0.model_0.data_0[i32(1)][i32(3)], g_draw_0.model_0.data_0[i32(2)][i32(3)], g_draw_0.model_0.data_0[i32(3)][i32(3)]))));
    var _S10 : vec3<f32> = v_0.norm_v_0.xyz;
    var uv_scale_0 : vec2<f32> = compute_box_uv_scale_0(mat4x4<f32>(g_draw_0.model_0.data_0[i32(0)][i32(0)], g_draw_0.model_0.data_0[i32(1)][i32(0)], g_draw_0.model_0.data_0[i32(2)][i32(0)], g_draw_0.model_0.data_0[i32(3)][i32(0)], g_draw_0.model_0.data_0[i32(0)][i32(1)], g_draw_0.model_0.data_0[i32(1)][i32(1)], g_draw_0.model_0.data_0[i32(2)][i32(1)], g_draw_0.model_0.data_0[i32(3)][i32(1)], g_draw_0.model_0.data_0[i32(0)][i32(2)], g_draw_0.model_0.data_0[i32(1)][i32(2)], g_draw_0.model_0.data_0[i32(2)][i32(2)], g_draw_0.model_0.data_0[i32(3)][i32(2)], g_draw_0.model_0.data_0[i32(0)][i32(3)], g_draw_0.model_0.data_0[i32(1)][i32(3)], g_draw_0.model_0.data_0[i32(2)][i32(3)], g_draw_0.model_0.data_0[i32(3)][i32(3)]), _S10, g_draw_0.metallic_roughness_mat_id_0.z, g_draw_0.metallic_roughness_mat_id_0.w);
    var v_layer_0 : u32 = u32(max(g_draw_0.metallic_roughness_mat_id_0.w, 0.0f) + 0.5f);
    var uv_scale_1 : vec2<f32>;
    if(((g_draw_0.metallic_roughness_mat_id_0.z) >= 0.0f))
    {
        if(v_layer_0 == u32(8))
        {
            uv_scale_1 = uv_scale_0 * vec2<f32>(0.36000001430511475f);
        }
        else
        {
            if(v_layer_0 == u32(6))
            {
                uv_scale_1 = uv_scale_0 * vec2<f32>(0.5f);
            }
            else
            {
                uv_scale_1 = uv_scale_0;
            }
        }
    }
    else
    {
        uv_scale_1 = uv_scale_0;
    }
    var out_v_0 : VertexOut_0;
    out_v_0.clip_pos_0 = (((world_p_0) * (mat4x4<f32>(g_frame_0.view_proj_0.data_0[i32(0)][i32(0)], g_frame_0.view_proj_0.data_0[i32(1)][i32(0)], g_frame_0.view_proj_0.data_0[i32(2)][i32(0)], g_frame_0.view_proj_0.data_0[i32(3)][i32(0)], g_frame_0.view_proj_0.data_0[i32(0)][i32(1)], g_frame_0.view_proj_0.data_0[i32(1)][i32(1)], g_frame_0.view_proj_0.data_0[i32(2)][i32(1)], g_frame_0.view_proj_0.data_0[i32(3)][i32(1)], g_frame_0.view_proj_0.data_0[i32(0)][i32(2)], g_frame_0.view_proj_0.data_0[i32(1)][i32(2)], g_frame_0.view_proj_0.data_0[i32(2)][i32(2)], g_frame_0.view_proj_0.data_0[i32(3)][i32(2)], g_frame_0.view_proj_0.data_0[i32(0)][i32(3)], g_frame_0.view_proj_0.data_0[i32(1)][i32(3)], g_frame_0.view_proj_0.data_0[i32(2)][i32(3)], g_frame_0.view_proj_0.data_0[i32(3)][i32(3)]))));
    out_v_0.world_pos_0 = world_p_0.xyz;
    out_v_0.world_normal_0 = transform_normal_cofactor_0(mat4x4<f32>(g_draw_0.model_0.data_0[i32(0)][i32(0)], g_draw_0.model_0.data_0[i32(1)][i32(0)], g_draw_0.model_0.data_0[i32(2)][i32(0)], g_draw_0.model_0.data_0[i32(3)][i32(0)], g_draw_0.model_0.data_0[i32(0)][i32(1)], g_draw_0.model_0.data_0[i32(1)][i32(1)], g_draw_0.model_0.data_0[i32(2)][i32(1)], g_draw_0.model_0.data_0[i32(3)][i32(1)], g_draw_0.model_0.data_0[i32(0)][i32(2)], g_draw_0.model_0.data_0[i32(1)][i32(2)], g_draw_0.model_0.data_0[i32(2)][i32(2)], g_draw_0.model_0.data_0[i32(3)][i32(2)], g_draw_0.model_0.data_0[i32(0)][i32(3)], g_draw_0.model_0.data_0[i32(1)][i32(3)], g_draw_0.model_0.data_0[i32(2)][i32(3)], g_draw_0.model_0.data_0[i32(3)][i32(3)]), _S10);
    out_v_0.uv_3 = vec2<f32>(v_0.pos_u_0.w, v_0.norm_v_0.w) * uv_scale_1;
    out_v_0.color_ao_1 = v_0.color_ao_0;
    return out_v_0;
}

fn apply_cotangent_normal_0( world_pos_1 : vec3<f32>,  uv_4 : vec2<f32>,  base_n_0 : vec3<f32>,  tn_0 : vec3<f32>) -> vec3<f32>
{
    var dp1_0 : vec3<f32> = dpdx(world_pos_1);
    var dp2_0 : vec3<f32> = dpdy(world_pos_1);
    var duv1_0 : vec2<f32> = dpdx(uv_4);
    var duv2_0 : vec2<f32> = dpdy(uv_4);
    var _S11 : vec2<f32> = tn_0.xy;
    if(((dot(_S11, _S11)) < 9.9999997473787516e-06f))
    {
        return base_n_0;
    }
    var _S12 : f32 = duv2_0.y;
    var _S13 : f32 = duv1_0.y;
    var det_1 : f32 = duv1_0.x * _S12 - _S13 * duv2_0.x;
    if(((abs(det_1)) < 9.99999993922529029e-09f))
    {
        return base_n_0;
    }
    var t_0 : vec3<f32> = (dp1_0 * vec3<f32>(_S12) - dp2_0 * vec3<f32>(_S13)) * vec3<f32>((1.0f / det_1));
    var t_1 : vec3<f32> = t_0 - base_n_0 * vec3<f32>(dot(base_n_0, t_0));
    var t_len_0 : f32 = length(t_1);
    if((t_len_0 < 9.99999997475242708e-07f))
    {
        return base_n_0;
    }
    var t_2 : vec3<f32> = t_1 / vec3<f32>(t_len_0);
    var _S14 : vec3<f32> = cross(base_n_0, t_2);
    var _S15 : f32;
    if((det_1 >= 0.0f))
    {
        _S15 = 1.0f;
    }
    else
    {
        _S15 = -1.0f;
    }
    return normalize(t_2 * vec3<f32>(tn_0.x) + _S14 * vec3<f32>(_S15) * vec3<f32>(tn_0.y) + base_n_0 * vec3<f32>(max(tn_0.z, 0.10000000149011612f)));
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

fn eval_ggx_light_0( n_1 : vec3<f32>,  v_1 : vec3<f32>,  l_0 : vec3<f32>,  albedo_1 : vec3<f32>,  metallic_1 : f32,  roughness_3 : f32,  radiance_0 : vec3<f32>) -> vec3<f32>
{
    var _S16 : f32 = max(dot(n_1, l_0), 0.0f);
    if((_S16 <= 0.0f))
    {
        return vec3<f32>(0.0f, 0.0f, 0.0f);
    }
    var h_0 : vec3<f32> = normalize(v_1 + l_0);
    var _S17 : f32 = max(dot(n_1, v_1), 9.9999997473787516e-05f);
    var f_0 : vec3<f32> = fresnel_schlick_0(max(dot(h_0, v_1), 0.0f), mix(vec3<f32>(0.039999999105930328f, 0.039999999105930328f, 0.039999999105930328f), albedo_1, vec3<f32>(metallic_1)));
    return ((vec3<f32>(1.0f) - f_0) * vec3<f32>((1.0f - metallic_1)) * albedo_1 * vec3<f32>(0.31830987334251404f) + vec3<f32>((distribution_ggx_0(max(dot(n_1, h_0), 0.0f), roughness_3) * (geometry_schlick_ggx_0(_S17, roughness_3) * geometry_schlick_ggx_0(_S16, roughness_3)))) * f_0 / vec3<f32>(max(4.0f * _S17 * _S16, 9.9999997473787516e-05f))) * radiance_0 * vec3<f32>(_S16);
}

fn fresnel_schlick_roughness_0( cos_theta_1 : f32,  f0_1 : vec3<f32>,  roughness_4 : f32) -> vec3<f32>
{
    var _S18 : f32 = 1.0f - roughness_4;
    return f0_1 + (max(vec3<f32>(_S18, _S18, _S18), f0_1) - f0_1) * vec3<f32>(pow(clamp(1.0f - cos_theta_1, 0.0f, 1.0f), 5.0f));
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
    @location(0) world_pos_2 : vec3<f32>,
    @location(1) world_normal_1 : vec3<f32>,
    @location(2) uv_5 : vec2<f32>,
    @location(3) color_ao_2 : vec4<f32>,
};

@fragment
fn fs_main( _S19 : pixelInput_0, @builtin(position) clip_pos_1 : vec4<f32>) -> pixelOutput_0
{
    var mat_0 : MaterialSample_0 = evaluate_material_0(_S19.uv_5, g_draw_0.base_color_0, g_draw_0.metallic_roughness_mat_id_0);
    var base_n_1 : vec3<f32> = normalize(_S19.world_normal_1);
    var mat_layer_0 : u32 = u32(max(g_draw_0.metallic_roughness_mat_id_0.w, 0.0f) + 0.5f);
    var _S20 : bool = mat_layer_0 == u32(8);
    if(_S20)
    {
        mat_0.tangent_normal_0[i32(0)] = mat_0.tangent_normal_0[i32(0)] * 1.4500000476837158f;
        mat_0.tangent_normal_0[i32(1)] = mat_0.tangent_normal_0[i32(1)] * 1.4500000476837158f;
    }
    else
    {
        if(mat_layer_0 == u32(6))
        {
            mat_0.tangent_normal_0[i32(0)] = mat_0.tangent_normal_0[i32(0)] * 0.25999999046325684f;
            mat_0.tangent_normal_0[i32(1)] = mat_0.tangent_normal_0[i32(1)] * 0.25999999046325684f;
        }
    }
    var n_2 : vec3<f32> = apply_cotangent_normal_0(_S19.world_pos_2, _S19.uv_5, base_n_1, mat_0.tangent_normal_0);
    var wetness_0 : f32 = saturate(g_frame_0.sky_horizon_wetness_0.w);
    var _S21 : f32 = max(g_frame_0.fog_color_density_0.w, 0.0f);
    var edge_wear_0 : f32 = saturate(_S19.color_ao_2.y);
    var moisture_0 : f32 = saturate(_S19.color_ao_2.z);
    mat_0.ao_0 = mat_0.ao_0 * saturate(mix(0.31999999284744263f, 1.0f, _S19.color_ao_2.x));
    var _S22 : bool;
    if(mat_layer_0 != u32(11))
    {
        if((edge_wear_0 > 0.0099999997764825821f))
        {
            mat_0.albedo_0 = mat_0.albedo_0 * vec3<f32>((1.0f + edge_wear_0 * 0.15999999642372131f));
            mat_0.roughness_0 = max(0.11999999731779099f, mat_0.roughness_0 - edge_wear_0 * 0.14000000059604645f);
        }
        if((wetness_0 > 0.05000000074505806f))
        {
            _S22 = (moisture_0 > 0.0099999997764825821f);
        }
        else
        {
            _S22 = false;
        }
        if(_S22)
        {
            var _S23 : f32 = moisture_0 * wetness_0;
            mat_0.albedo_0 = mix(mat_0.albedo_0, mat_0.albedo_0 * vec3<f32>(0.46000000834465027f, 0.54000002145767212f, 0.43999999761581421f), vec3<f32>((_S23 * 0.64999997615814209f)));
            mat_0.roughness_0 = mix(mat_0.roughness_0, 0.34000000357627869f, _S23 * 0.44999998807907104f);
        }
        if(mat_layer_0 == u32(12))
        {
            mat_0.albedo_0 = mat_0.albedo_0 * vec3<f32>(0.36000001430511475f, 0.51999998092651367f, 0.37999999523162842f);
            mat_0.roughness_0 = clamp(mat_0.roughness_0, 0.68000000715255737f, 0.95999997854232788f);
        }
        else
        {
            if(_S20)
            {
                mat_0.albedo_0 = mat_0.albedo_0 * vec3<f32>(1.2200000286102295f, 1.2799999713897705f, 1.4199999570846558f);
                mat_0.roughness_0 = clamp(mat_0.roughness_0 * 0.72000002861022949f, 0.23999999463558197f, 0.56000000238418579f);
            }
            else
            {
                if(mat_layer_0 == u32(6))
                {
                    mat_0.roughness_0 = clamp(mat_0.roughness_0, 0.46000000834465027f, 0.72000002861022949f);
                    mat_0.metallic_0 = min(mat_0.metallic_0, 0.68000000715255737f);
                }
            }
        }
    }
    var _S24 : f32 = _S19.uv_5.x;
    var _S25 : f32 = _S19.uv_5.y;
    var puddle_1 : f32 = saturate(mat_0.puddle_0 * wetness_0 * (0.44999998807907104f + 0.94999998807907104f * smoothstep(0.2800000011920929f, 0.72000002861022949f, 0.5f + 0.5f * sin(_S24 * 1.1499999761581421f + sin(_S25 * 0.93000000715255737f) * 1.2999999523162842f) * cos(_S25 * 1.2699999809265137f - cos(_S24 * 0.88999998569488525f) * 1.1000000238418579f)))) * smoothstep(0.55000001192092896f, 0.85000002384185791f, n_2.y);
    var n_3 : vec3<f32>;
    if((puddle_1 > 0.0099999997764825821f))
    {
        mat_0.albedo_0 = mat_0.albedo_0 * vec3<f32>(mix(1.0f, 0.51999998092651367f, puddle_1));
        mat_0.roughness_0 = mix(mat_0.roughness_0, 0.064999997615814209f, puddle_1);
        const _S26 : vec3<f32> = vec3<f32>(0.0f, 1.0f, 0.0f);
        if((puddle_1 > 0.11999999731779099f))
        {
            _S22 = (wetness_0 > 0.20000000298023224f);
        }
        else
        {
            _S22 = false;
        }
        if(_S22)
        {
            var p_cell_0 : vec2<f32> = _S19.world_pos_2.xz * vec2<f32>(1.3500000238418579f);
            var r0_0 : f32 = fract(sin(dot(floor(p_cell_0), vec2<f32>(127.09999847412109f, 311.70001220703125f))) * 43758.546875f);
            var local_0 : vec2<f32> = fract(p_cell_0) - (vec2<f32>(0.30000001192092896f) + vec2<f32>(0.40000000596046448f) * vec2<f32>(r0_0, fract(r0_0 * 17.299999237060547f)));
            var d_0 : f32 = length(local_0);
            var phase_0 : f32 = fract(f32(g_frame_0.light_counts_flags_0.w) * 0.15999999642372131f * 0.18000000715255737f + r0_0 * 6.2829999923706055f);
            var _S27 : f32 = d_0 - phase_0 * 0.55000001192092896f;
            var ring_0 : f32 = sin(_S27 * 38.0f) * exp(- abs(_S27) * 14.0f) * (1.0f - phase_0);
            var dir2_0 : vec2<f32>;
            if((d_0 > 9.9999997473787516e-05f))
            {
                dir2_0 = local_0 / vec2<f32>(d_0);
            }
            else
            {
                dir2_0 = vec2<f32>(0.0f, 0.0f);
            }
            n_3 = normalize(vec3<f32>(dir2_0.x * ring_0 * 0.054999999701976776f, 1.0f, dir2_0.y * ring_0 * 0.054999999701976776f));
        }
        else
        {
            n_3 = _S26;
        }
        n_3 = normalize(mix(n_2, n_3, vec3<f32>((puddle_1 * 0.81999999284744263f))));
    }
    else
    {
        n_3 = n_2;
    }
    var _S28 : bool = (_S21 > 0.0f);
    if(_S28)
    {
        _S22 = mat_layer_0 == u32(0);
    }
    else
    {
        _S22 = false;
    }
    if(_S22)
    {
        mat_0.albedo_0 = mix(mat_0.albedo_0, mat_0.albedo_0 * vec3<f32>(0.55000001192092896f, 0.57999998331069946f, 0.62000000476837158f), vec3<f32>((smoothstep(28.0f, 62.0f, length(_S19.world_pos_2.xz - g_frame_0.camera_pos_rel_0.xz)) * 0.44999998807907104f)));
    }
    var dndu_0 : vec3<f32> = dpdx(n_3);
    var dndv_0 : vec3<f32> = dpdy(n_3);
    var _S29 : f32 = sqrt(clamp(mat_0.roughness_0 * mat_0.roughness_0 + clamp(0.55000001192092896f * (dot(dndu_0, dndu_0) + dot(dndv_0, dndv_0)), 0.0f, 0.2800000011920929f), 0.0020250000525265932f, 1.0f));
    mat_0.roughness_0 = _S29;
    var v_2 : vec3<f32> = normalize(g_frame_0.camera_pos_rel_0.xyz - _S19.world_pos_2);
    var _S30 : vec3<f32> = eval_ggx_light_0(n_3, v_2, normalize(g_frame_0.sun_dir_intensity_0.xyz), mat_0.albedo_0, mat_0.metallic_0, _S29, g_frame_0.sun_color_0.xyz * vec3<f32>(g_frame_0.sun_dir_intensity_0.w));
    var _S31 : u32 = min(g_frame_0.light_counts_flags_0.x, u32(16));
    var i_0 : u32 = u32(0);
    var direct_0 : vec3<f32> = _S30;
    loop
    {
        if((i_0 < _S31))
        {
        }
        else
        {
            break;
        }
        var _S32 : u32 = i_0;
        var to_l_0 : vec3<f32> = g_frame_0.point_lights_0.data_1[_S32].pos_radius_0.xyz - _S19.world_pos_2;
        var dist_sq_0 : f32 = dot(to_l_0, to_l_0);
        var _S33 : f32 = max(g_frame_0.point_lights_0.data_1[_S32].pos_radius_0.w, 0.10000000149011612f);
        if((dist_sq_0 < (_S33 * _S33)))
        {
            var dist_0 : f32 = sqrt(max(dist_sq_0, 9.99999997475242708e-07f));
            var ratio_0 : f32 = dist_0 / _S33;
            var win_0 : f32 = saturate(1.0f - ratio_0 * ratio_0 * ratio_0 * ratio_0);
            direct_0 = direct_0 + eval_ggx_light_0(n_3, v_2, to_l_0 / vec3<f32>(dist_0), mat_0.albedo_0, mat_0.metallic_0, mat_0.roughness_0, g_frame_0.point_lights_0.data_1[_S32].color_intensity_0.xyz * vec3<f32>((g_frame_0.point_lights_0.data_1[_S32].color_intensity_0.w * (win_0 * win_0 / (dist_sq_0 + 0.34999999403953552f)))));
        }
        i_0 = i_0 + u32(1);
    }
    var _S34 : f32 = max(dot(n_3, v_2), 9.9999997473787516e-05f);
    var f_env_0 : vec3<f32> = fresnel_schlick_roughness_0(_S34, mix(vec3<f32>(0.039999999105930328f, 0.039999999105930328f, 0.039999999105930328f), mat_0.albedo_0, vec3<f32>(mat_0.metallic_0)), mat_0.roughness_0);
    var kd_env_0 : vec3<f32> = (vec3<f32>(1.0f) - f_env_0) * vec3<f32>((1.0f - mat_0.metallic_0));
    var _S35 : f32 = n_3.y;
    var sky_mix_0 : f32 = 0.5f * _S35 + 0.5f;
    var sky_col_0 : vec3<f32>;
    if(((g_frame_0.fog_color_density_0.w) > 0.0f))
    {
        sky_col_0 = mix(g_frame_0.sky_horizon_wetness_0.xyz, g_frame_0.sky_zenith_exposure_0.xyz, vec3<f32>(0.64999997615814209f));
    }
    else
    {
        sky_col_0 = vec3<f32>(0.23999999463558197f, 0.31000000238418579f, 0.44999998807907104f);
    }
    const ground_col_0 : vec3<f32> = vec3<f32>(0.059999998658895493f, 0.054999999701976776f, 0.05000000074505806f);
    var linear_rgb_0 : vec3<f32> = mat_0.emissive_0 + direct_0 + (mix(ground_col_0, sky_col_0, vec3<f32>(sky_mix_0)) * mat_0.albedo_0 * vec3<f32>(g_frame_0.sun_color_0.w) * kd_env_0 + mix(ground_col_0 * vec3<f32>(1.3999999761581421f), sky_col_0 * vec3<f32>(1.7999999523162842f), vec3<f32>(pow(clamp(0.5f * reflect(- v_2, n_3).y + 0.5f, 0.0f, 1.0f), 0.69999998807907104f))) * f_env_0 * vec3<f32>((1.0f - mat_0.roughness_0 * 0.72000002861022949f)) * vec3<f32>((0.44999998807907104f + 0.55000001192092896f * g_frame_0.sun_color_0.w))) * vec3<f32>(mat_0.ao_0);
    if(_S28)
    {
        if(mat_layer_0 == u32(4))
        {
            _S22 = true;
        }
        else
        {
            _S22 = mat_layer_0 == u32(6);
        }
        if(_S22)
        {
            _S22 = true;
        }
        else
        {
            _S22 = mat_layer_0 == u32(7);
        }
        if(_S22)
        {
            _S22 = true;
        }
        else
        {
            _S22 = mat_layer_0 == u32(12);
        }
        if(_S22)
        {
            _S22 = true;
        }
        else
        {
            _S22 = mat_layer_0 == u32(13);
        }
    }
    else
    {
        _S22 = false;
    }
    var linear_rgb_1 : vec3<f32>;
    if(_S22)
    {
        var rim_0 : f32 = pow(clamp(1.0f - _S34, 0.0f, 1.0f), 4.5999999046325684f);
        if(mat_layer_0 == u32(12))
        {
            linear_rgb_1 = vec3<f32>(0.029999999329447746f, 0.059999998658895493f, 0.10999999940395355f);
        }
        else
        {
            linear_rgb_1 = vec3<f32>(0.079999998211860657f, 0.14000000059604645f, 0.2800000011920929f);
        }
        linear_rgb_1 = linear_rgb_0 + vec3<f32>(rim_0) * linear_rgb_1 * vec3<f32>((0.34999999403953552f + 0.64999997615814209f * max(_S35, 0.0f)));
    }
    else
    {
        linear_rgb_1 = linear_rgb_0;
    }
    if(_S28)
    {
        linear_rgb_1 = mix(linear_rgb_1, g_frame_0.fog_color_density_0.xyz, vec3<f32>(saturate((1.0f - exp(- length(_S19.world_pos_2 - g_frame_0.camera_pos_rel_0.xyz) * _S21 * (0.55000001192092896f + 0.44999998807907104f * exp(- max(_S19.world_pos_2.y, 0.0f) * 0.14000000059604645f)))) * 0.85000002384185791f)));
    }
    var _S36 : pixelOutput_0 = pixelOutput_0( vec4<f32>(pow(max(aces_filmic_tonemap_0(linear_rgb_1 * vec3<f32>(max(g_frame_0.sky_zenith_exposure_0.w, 0.0099999997764825821f))), vec3<f32>(0.0f)), vec3<f32>(0.45454543828964233f, 0.45454543828964233f, 0.45454543828964233f)), g_draw_0.base_color_0.w) );
    return _S36;
}

