//! NVIDIA Ada Lovelace / Blackwell Frontier Vulkan 1.4 Pipelines:
//! 1. **`VK_EXT_mesh_shader` Hybrid Hardware RT**: Vulkan 1.3 Dynamic Rendering 4-MRT G-Buffer
//!    (`ms_meshlet_gbuffer` + `fs_meshlet_gbuffer`, zero primary ray tracing, GPU-side
//!    `ROOF_CUTAWAY_NO_LEAK` culling) + deferred inline `VK_KHR_ray_query` (`cs_hw_deferred_rt`).
//! 2. **`VK_NV_ray_tracing_invocation_reorder` (Hardware SER)**: Minimal static HitObject-only
//!    `VK_KHR_ray_tracing_pipeline` (`rg_ser_hw_raytrace` + no-op miss/closest-hit SBT stubs,
//!    zero dynamic per-material SBT!).
//!
//! All raw Vulkan `unsafe` blocks are strictly isolated inside
//! `#[cfg(any(target_os = "windows", target_os = "linux"))]`.

#![cfg_attr(any(target_os = "windows", target_os = "linux"), allow(unsafe_code))]

use core::ffi::c_void;

use bytemuck::{Pod, Zeroable};

/// Maximum unindexed triangles emitted per meshlet workgroup (`21 * 3 = 63 <= 64` verts).
pub const MESHLET_MAX_TRIS_PER_GROUP: u32 = 21;

/// `VkStructureType` constants for `VK_NV_ray_tracing_invocation_reorder`.
pub const VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_RAY_TRACING_INVOCATION_REORDER_FEATURES_NV: i32 =
    1_000_490_000;
pub const VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_RAY_TRACING_INVOCATION_REORDER_PROPERTIES_NV: i32 =
    1_000_490_001;

/// `VkPhysicalDeviceRayTracingInvocationReorderFeaturesNV`.
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct VkPhysicalDeviceRayTracingInvocationReorderFeaturesNV {
    pub s_type: i32,
    pub p_next: *mut c_void,
    pub ray_tracing_invocation_reorder: u32,
}

impl Default for VkPhysicalDeviceRayTracingInvocationReorderFeaturesNV {
    fn default() -> Self {
        Self {
            s_type: VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_RAY_TRACING_INVOCATION_REORDER_FEATURES_NV,
            p_next: core::ptr::null_mut(),
            ray_tracing_invocation_reorder: 0,
        }
    }
}

/// `VkPhysicalDeviceRayTracingInvocationReorderPropertiesNV`.
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct VkPhysicalDeviceRayTracingInvocationReorderPropertiesNV {
    pub s_type: i32,
    pub p_next: *mut c_void,
    pub reordering_hint: u32,
}

impl Default for VkPhysicalDeviceRayTracingInvocationReorderPropertiesNV {
    fn default() -> Self {
        Self {
            s_type: VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_RAY_TRACING_INVOCATION_REORDER_PROPERTIES_NV,
            p_next: core::ptr::null_mut(),
            reordering_hint: 0,
        }
    }
}

/// `VkStructureType` constant for `VK_NV_ray_tracing_linear_swept_spheres` (Blackwell LSS).
pub const VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_RAY_TRACING_LINEAR_SWEPT_SPHERES_FEATURES_NV: i32 =
    1_000_429_008;

/// `VkPhysicalDeviceRayTracingLinearSweptSpheresFeaturesNV`.
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct VkPhysicalDeviceRayTracingLinearSweptSpheresFeaturesNV {
    pub s_type: i32,
    pub p_next: *mut c_void,
    pub spheres: u32,
    pub linear_swept_spheres: u32,
}

impl Default for VkPhysicalDeviceRayTracingLinearSweptSpheresFeaturesNV {
    fn default() -> Self {
        Self {
            s_type: VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_RAY_TRACING_LINEAR_SWEPT_SPHERES_FEATURES_NV,
            p_next: core::ptr::null_mut(),
            spheres: 0,
            linear_swept_spheres: 0,
        }
    }
}

/// GPU meshlet draw descriptor consumed directly by `ms_meshlet_gbuffer` (Set 0 binding 3).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Pod, Zeroable)]
pub struct GpuMeshletDrawDesc {
    pub instance_idx: u32,
    pub vertex_start: u32,
    pub tri_count: u32,
    pub visibility_mask: u32,
}

/// Splits instance triangle ranges `(vertex_start, vertex_count, visibility_mask)` into
/// deterministic `<= 21`-triangle (`<= 63`-vertex) meshlet descriptors for `cmd_draw_mesh_tasks`.
pub fn build_meshlet_draw_descs(instances: &[(u32, u32, u32)]) -> Vec<GpuMeshletDrawDesc> {
    let mut out = Vec::new();
    for (inst_idx, &(vstart, vcount, vis_mask)) in instances.iter().enumerate() {
        let total_tris = vcount / 3;
        let mut tri_off = 0_u32;
        while tri_off < total_tris {
            let tri_count = (total_tris - tri_off).min(MESHLET_MAX_TRIS_PER_GROUP);
            out.push(GpuMeshletDrawDesc {
                instance_idx: inst_idx as u32,
                vertex_start: vstart + tri_off * 3,
                tri_count,
                visibility_mask: vis_mask,
            });
            tri_off += tri_count;
        }
    }
    out
}

#[cfg(any(target_os = "windows", target_os = "linux"))]
mod native_frontier {
    use ash::ext::mesh_shader;
    use ash::khr::ray_tracing_pipeline;
    use ash::vk;

    use crate::shader::CompiledVulkanFrontierShaders;
    use crate::vulkan_clas::VkRayTracingPipelineClusterAccelerationStructureCreateInfoNV;
    use crate::vulkan_rt::{
        align_up, cmd_img_barriers2, create_compute_pipeline, create_depth_image_2d,
        create_host_buffer_with_bytes, create_image_2d, make_binding_stages, make_img_barrier,
        make_img_barrier_aspect, spv_bytes_to_words, vk_err, GpuBuffer, GpuImage,
    };
    use crate::RhiError;

    /// Cached 4-MRT + `D32_SFLOAT` G-Buffer targets for `VK_EXT_mesh_shader` Dynamic Rendering.
    pub struct MeshShaderGBufferTargets {
        pub width: u32,
        pub height: u32,
        pub(crate) pos_hit: GpuImage,
        pub(crate) norm_rough: GpuImage,
        pub(crate) albedo_metal: GpuImage,
        pub(crate) emissive_depth: GpuImage,
        pub(crate) depth: GpuImage,
    }

    impl MeshShaderGBufferTargets {
        pub fn new(
            device: &ash::Device,
            mem_props: &vk::PhysicalDeviceMemoryProperties,
            width: u32,
            height: u32,
        ) -> Result<Self, RhiError> {
            let mrt_usage = vk::ImageUsageFlags::COLOR_ATTACHMENT | vk::ImageUsageFlags::SAMPLED;
            Ok(Self {
                width,
                height,
                pos_hit: create_image_2d(
                    device,
                    mem_props,
                    width,
                    height,
                    vk::Format::R32G32B32A32_SFLOAT,
                    mrt_usage,
                )?,
                norm_rough: create_image_2d(
                    device,
                    mem_props,
                    width,
                    height,
                    vk::Format::R16G16B16A16_SFLOAT,
                    mrt_usage,
                )?,
                albedo_metal: create_image_2d(
                    device,
                    mem_props,
                    width,
                    height,
                    vk::Format::R16G16B16A16_SFLOAT,
                    mrt_usage,
                )?,
                emissive_depth: create_image_2d(
                    device,
                    mem_props,
                    width,
                    height,
                    vk::Format::R16G16B16A16_SFLOAT,
                    mrt_usage,
                )?,
                depth: create_depth_image_2d(device, mem_props, width, height)?,
            })
        }

        pub fn destroy(&self, device: &ash::Device) {
            self.depth.destroy(device);
            self.emissive_depth.destroy(device);
            self.albedo_metal.destroy(device);
            self.norm_rough.destroy(device);
            self.pos_hit.destroy(device);
        }
    }

    /// Cached `VK_EXT_mesh_shader` G-Buffer graphics pipeline + Deferred `RayQuery` compute pipeline.
    pub struct MeshShaderHybridPipelines {
        pub shader_blake3: String,
        pool: vk::DescriptorPool,
        ms_dsl: vk::DescriptorSetLayout,
        ms_layout: vk::PipelineLayout,
        ms_pipe: vk::Pipeline,
        ms_set: vk::DescriptorSet,
        def_dsl: vk::DescriptorSetLayout,
        def_layout: vk::PipelineLayout,
        def_pipe: vk::Pipeline,
        def_set: vk::DescriptorSet,
    }

    impl MeshShaderHybridPipelines {
        pub fn new(
            device: &ash::Device,
            shaders: &CompiledVulkanFrontierShaders,
        ) -> Result<Self, RhiError> {
            let ms_stages = vk::ShaderStageFlags::MESH_EXT | vk::ShaderStageFlags::FRAGMENT;
            let ms_bindings = [
                make_binding_stages(0, vk::DescriptorType::UNIFORM_BUFFER, ms_stages),
                make_binding_stages(1, vk::DescriptorType::STORAGE_BUFFER, vk::ShaderStageFlags::MESH_EXT),
                make_binding_stages(2, vk::DescriptorType::STORAGE_BUFFER, ms_stages),
                make_binding_stages(3, vk::DescriptorType::STORAGE_BUFFER, vk::ShaderStageFlags::MESH_EXT),
                make_binding_stages(4, vk::DescriptorType::SAMPLED_IMAGE, vk::ShaderStageFlags::FRAGMENT),
                make_binding_stages(5, vk::DescriptorType::SAMPLER, vk::ShaderStageFlags::FRAGMENT),
                make_binding_stages(19, vk::DescriptorType::SAMPLED_IMAGE, vk::ShaderStageFlags::FRAGMENT),
                make_binding_stages(20, vk::DescriptorType::SAMPLED_IMAGE, vk::ShaderStageFlags::FRAGMENT),
            ];
            let cs = vk::ShaderStageFlags::COMPUTE;
            let def_bindings = [
                make_binding_stages(0, vk::DescriptorType::UNIFORM_BUFFER, cs),
                make_binding_stages(1, vk::DescriptorType::ACCELERATION_STRUCTURE_KHR, cs),
                make_binding_stages(2, vk::DescriptorType::STORAGE_BUFFER, cs),
                make_binding_stages(3, vk::DescriptorType::STORAGE_BUFFER, cs),
                make_binding_stages(4, vk::DescriptorType::SAMPLED_IMAGE, cs),
                make_binding_stages(5, vk::DescriptorType::SAMPLER, cs),
                make_binding_stages(6, vk::DescriptorType::STORAGE_IMAGE, cs),
                make_binding_stages(7, vk::DescriptorType::STORAGE_IMAGE, cs),
                make_binding_stages(8, vk::DescriptorType::STORAGE_IMAGE, cs),
                make_binding_stages(9, vk::DescriptorType::STORAGE_IMAGE, cs),
                make_binding_stages(10, vk::DescriptorType::STORAGE_IMAGE, cs),
                make_binding_stages(11, vk::DescriptorType::STORAGE_IMAGE, cs),
                make_binding_stages(12, vk::DescriptorType::STORAGE_IMAGE, cs),
                make_binding_stages(13, vk::DescriptorType::STORAGE_IMAGE, cs),
                make_binding_stages(14, vk::DescriptorType::STORAGE_IMAGE, cs),
                make_binding_stages(15, vk::DescriptorType::SAMPLED_IMAGE, cs),
                make_binding_stages(16, vk::DescriptorType::SAMPLED_IMAGE, cs),
                make_binding_stages(17, vk::DescriptorType::SAMPLED_IMAGE, cs),
                make_binding_stages(18, vk::DescriptorType::SAMPLED_IMAGE, cs),
                make_binding_stages(19, vk::DescriptorType::SAMPLED_IMAGE, cs),
                make_binding_stages(20, vk::DescriptorType::SAMPLED_IMAGE, cs),
            ];

            // SAFETY: Creating descriptor set layouts & pipeline layouts on valid `device`.
            let (ms_dsl, ms_layout, def_dsl, def_layout) = unsafe {
                let ms_dsl = device
                    .create_descriptor_set_layout(
                        &vk::DescriptorSetLayoutCreateInfo::default().bindings(&ms_bindings),
                        None,
                    )
                    .map_err(|e| vk_err("create_dsl(mesh_gbuffer)", e))?;
                let ms_layout = device
                    .create_pipeline_layout(
                        &vk::PipelineLayoutCreateInfo::default().set_layouts(&[ms_dsl]),
                        None,
                    )
                    .map_err(|e| vk_err("create_pipeline_layout(mesh_gbuffer)", e))?;
                let def_dsl = device
                    .create_descriptor_set_layout(
                        &vk::DescriptorSetLayoutCreateInfo::default().bindings(&def_bindings),
                        None,
                    )
                    .map_err(|e| vk_err("create_dsl(deferred_rt)", e))?;
                let def_layout = device
                    .create_pipeline_layout(
                        &vk::PipelineLayoutCreateInfo::default().set_layouts(&[def_dsl]),
                        None,
                    )
                    .map_err(|e| vk_err("create_pipeline_layout(deferred_rt)", e))?;
                (ms_dsl, ms_layout, def_dsl, def_layout)
            };

            let ms_words = spv_bytes_to_words(&shaders.mesh_spv)?;
            let fs_words = spv_bytes_to_words(&shaders.frag_spv)?;
            // SAFETY: Both SPIR-V 1.6 modules passed header/alignment validation.
            let (ms_mod, fs_mod) = unsafe {
                let ms_mod = device
                    .create_shader_module(&vk::ShaderModuleCreateInfo::default().code(&ms_words), None)
                    .map_err(|e| vk_err("create_shader_module(mesh)", e))?;
                let fs_mod = match device
                    .create_shader_module(&vk::ShaderModuleCreateInfo::default().code(&fs_words), None)
                {
                    Ok(m) => m,
                    Err(e) => {
                        device.destroy_shader_module(ms_mod, None);
                        return Err(vk_err("create_shader_module(frag)", e));
                    }
                };
                (ms_mod, fs_mod)
            };

            let stages = [
                vk::PipelineShaderStageCreateInfo::default()
                    .stage(vk::ShaderStageFlags::MESH_EXT)
                    .module(ms_mod)
                    .name(c"main"),
                vk::PipelineShaderStageCreateInfo::default()
                    .stage(vk::ShaderStageFlags::FRAGMENT)
                    .module(fs_mod)
                    .name(c"main"),
            ];
            let dyn_states = [vk::DynamicState::VIEWPORT, vk::DynamicState::SCISSOR];
            let dyn_state_info =
                vk::PipelineDynamicStateCreateInfo::default().dynamic_states(&dyn_states);
            let vp_state = vk::PipelineViewportStateCreateInfo::default()
                .viewport_count(1)
                .scissor_count(1);
            let raster = vk::PipelineRasterizationStateCreateInfo::default()
                .polygon_mode(vk::PolygonMode::FILL)
                .cull_mode(vk::CullModeFlags::NONE)
                .front_face(vk::FrontFace::COUNTER_CLOCKWISE)
                .line_width(1.0);
            let msaa = vk::PipelineMultisampleStateCreateInfo::default()
                .rasterization_samples(vk::SampleCountFlags::TYPE_1);
            let depth_state = vk::PipelineDepthStencilStateCreateInfo::default()
                .depth_test_enable(true)
                .depth_write_enable(true)
                .depth_compare_op(vk::CompareOp::LESS);
            let no_blend = vk::PipelineColorBlendAttachmentState::default()
                .blend_enable(false)
                .color_write_mask(vk::ColorComponentFlags::RGBA);
            let blend_atts = [no_blend; 4];
            let color_blend =
                vk::PipelineColorBlendStateCreateInfo::default().attachments(&blend_atts);
            let color_formats = [
                vk::Format::R32G32B32A32_SFLOAT,
                vk::Format::R16G16B16A16_SFLOAT,
                vk::Format::R16G16B16A16_SFLOAT,
                vk::Format::R16G16B16A16_SFLOAT,
            ];
            let mut render_info = vk::PipelineRenderingCreateInfo::default()
                .color_attachment_formats(&color_formats)
                .depth_attachment_format(vk::Format::D32_SFLOAT);

            // Per Vulkan spec: mesh-shader graphics pipelines omit vertex input & input assembly.
            let gfx_info = vk::GraphicsPipelineCreateInfo::default()
                .stages(&stages)
                .viewport_state(&vp_state)
                .rasterization_state(&raster)
                .multisample_state(&msaa)
                .depth_stencil_state(&depth_state)
                .color_blend_state(&color_blend)
                .dynamic_state(&dyn_state_info)
                .layout(ms_layout)
                .push_next(&mut render_info);

            // SAFETY: Dynamic Rendering & `VK_EXT_mesh_shader` are enabled on `device`.
            let ms_pipe_res = unsafe {
                device.create_graphics_pipelines(vk::PipelineCache::null(), &[gfx_info], None)
            };
            // SAFETY: Shader modules are destroyed immediately after pipeline creation.
            unsafe {
                device.destroy_shader_module(fs_mod, None);
                device.destroy_shader_module(ms_mod, None);
            }
            let ms_pipe = match ms_pipe_res {
                Ok(mut v) => v.pop().ok_or_else(|| {
                    RhiError::Backend("create_graphics_pipelines(mesh) returned empty".to_owned())
                })?,
                Err((_, e)) => return Err(vk_err("create_graphics_pipelines(mesh)", e)),
            };

            let def_pipe = create_compute_pipeline(device, &shaders.deferred_rt_spv, def_layout)?;

            let pool_sizes = [
                vk::DescriptorPoolSize { ty: vk::DescriptorType::UNIFORM_BUFFER, descriptor_count: 4 },
                vk::DescriptorPoolSize { ty: vk::DescriptorType::ACCELERATION_STRUCTURE_KHR, descriptor_count: 2 },
                vk::DescriptorPoolSize { ty: vk::DescriptorType::STORAGE_BUFFER, descriptor_count: 8 },
                vk::DescriptorPoolSize { ty: vk::DescriptorType::SAMPLED_IMAGE, descriptor_count: 18 },
                vk::DescriptorPoolSize { ty: vk::DescriptorType::SAMPLER, descriptor_count: 4 },
                vk::DescriptorPoolSize { ty: vk::DescriptorType::STORAGE_IMAGE, descriptor_count: 12 },
            ];
            let pool_info = vk::DescriptorPoolCreateInfo::default()
                .max_sets(2)
                .pool_sizes(&pool_sizes);
            // SAFETY: Creating descriptor pool and allocating `ms_set` + `def_set`.
            let (pool, sets) = unsafe {
                let pool = device
                    .create_descriptor_pool(&pool_info, None)
                    .map_err(|e| vk_err("create_descriptor_pool(mesh_hybrid)", e))?;
                let layouts = [ms_dsl, def_dsl];
                let sets = device
                    .allocate_descriptor_sets(
                        &vk::DescriptorSetAllocateInfo::default()
                            .descriptor_pool(pool)
                            .set_layouts(&layouts),
                    )
                    .map_err(|e| vk_err("allocate_descriptor_sets(mesh_hybrid)", e))?;
                (pool, sets)
            };

            Ok(Self {
                shader_blake3: shaders.source_blake3.clone(),
                pool,
                ms_dsl,
                ms_layout,
                ms_pipe,
                ms_set: sets[0],
                def_dsl,
                def_layout,
                def_pipe,
                def_set: sets[1],
            })
        }

        pub fn destroy(&self, device: &ash::Device) {
            // SAFETY: Caller waited for GPU idle; reverse destruction order.
            unsafe {
                device.destroy_pipeline(self.def_pipe, None);
                device.destroy_pipeline_layout(self.def_layout, None);
                device.destroy_descriptor_set_layout(self.def_dsl, None);
                device.destroy_pipeline(self.ms_pipe, None);
                device.destroy_pipeline_layout(self.ms_layout, None);
                device.destroy_descriptor_set_layout(self.ms_dsl, None);
                device.destroy_descriptor_pool(self.pool, None);
            }
        }

        /// Records the `VK_EXT_mesh_shader` 4-MRT G-Buffer pass via Vulkan 1.3 Dynamic Rendering
        /// followed by the deferred inline `VK_KHR_ray_query` compute dispatch (zero primary rays!).
        #[allow(clippy::too_many_arguments)]
        pub(crate) fn record_pass(
            &self,
            device: &ash::Device,
            mesh_loader: &mesh_shader::Device,
            cmd: vk::CommandBuffer,
            width: u32,
            height: u32,
            meshlet_count: u32,
            frame_ubo_buf: &GpuBuffer,
            tlas: vk::AccelerationStructureKHR,
            vertex_buf: &GpuBuffer,
            gpu_inst_buf: &GpuBuffer,
            meshlet_buf: &GpuBuffer,
            albedo_view: vk::ImageView,
            normal_view: vk::ImageView,
            orm_view: vk::ImageView,
            sampler: vk::Sampler,
            gbuf: &mut MeshShaderGBufferTargets,
            rt_out_views: &[vk::ImageView; 9],
        ) {
            let buf_frame = [vk::DescriptorBufferInfo::default()
                .buffer(frame_ubo_buf.buffer)
                .range(frame_ubo_buf.size)];
            let buf_verts = [vk::DescriptorBufferInfo::default()
                .buffer(vertex_buf.buffer)
                .range(vertex_buf.size)];
            let buf_insts = [vk::DescriptorBufferInfo::default()
                .buffer(gpu_inst_buf.buffer)
                .range(gpu_inst_buf.size)];
            let buf_meshlets = [vk::DescriptorBufferInfo::default()
                .buffer(meshlet_buf.buffer)
                .range(meshlet_buf.size)];
            let img_alb = [vk::DescriptorImageInfo::default()
                .image_view(albedo_view)
                .image_layout(vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL)];
            let img_nrm = [vk::DescriptorImageInfo::default()
                .image_view(normal_view)
                .image_layout(vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL)];
            let img_orm = [vk::DescriptorImageInfo::default()
                .image_view(orm_view)
                .image_layout(vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL)];
            let img_samp = [vk::DescriptorImageInfo::default().sampler(sampler)];

            let ms_writes = [
                vk::WriteDescriptorSet::default().dst_set(self.ms_set).dst_binding(0).descriptor_type(vk::DescriptorType::UNIFORM_BUFFER).buffer_info(&buf_frame),
                vk::WriteDescriptorSet::default().dst_set(self.ms_set).dst_binding(1).descriptor_type(vk::DescriptorType::STORAGE_BUFFER).buffer_info(&buf_verts),
                vk::WriteDescriptorSet::default().dst_set(self.ms_set).dst_binding(2).descriptor_type(vk::DescriptorType::STORAGE_BUFFER).buffer_info(&buf_insts),
                vk::WriteDescriptorSet::default().dst_set(self.ms_set).dst_binding(3).descriptor_type(vk::DescriptorType::STORAGE_BUFFER).buffer_info(&buf_meshlets),
                vk::WriteDescriptorSet::default().dst_set(self.ms_set).dst_binding(4).descriptor_type(vk::DescriptorType::SAMPLED_IMAGE).image_info(&img_alb),
                vk::WriteDescriptorSet::default().dst_set(self.ms_set).dst_binding(5).descriptor_type(vk::DescriptorType::SAMPLER).image_info(&img_samp),
                vk::WriteDescriptorSet::default().dst_set(self.ms_set).dst_binding(19).descriptor_type(vk::DescriptorType::SAMPLED_IMAGE).image_info(&img_nrm),
                vk::WriteDescriptorSet::default().dst_set(self.ms_set).dst_binding(20).descriptor_type(vk::DescriptorType::SAMPLED_IMAGE).image_info(&img_orm),
            ];
            // SAFETY: Descriptor targets outlive fence completion.
            unsafe { device.update_descriptor_sets(&ms_writes, &[]) };

            // Transition 4 MRTs + D32 depth for Dynamic Rendering attachment writes.
            let pre_gb = [
                make_img_barrier(&mut gbuf.pos_hit, vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL, vk::PipelineStageFlags2::COMPUTE_SHADER, vk::AccessFlags2::SHADER_SAMPLED_READ, vk::PipelineStageFlags2::COLOR_ATTACHMENT_OUTPUT, vk::AccessFlags2::COLOR_ATTACHMENT_WRITE),
                make_img_barrier(&mut gbuf.norm_rough, vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL, vk::PipelineStageFlags2::COMPUTE_SHADER, vk::AccessFlags2::SHADER_SAMPLED_READ, vk::PipelineStageFlags2::COLOR_ATTACHMENT_OUTPUT, vk::AccessFlags2::COLOR_ATTACHMENT_WRITE),
                make_img_barrier(&mut gbuf.albedo_metal, vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL, vk::PipelineStageFlags2::COMPUTE_SHADER, vk::AccessFlags2::SHADER_SAMPLED_READ, vk::PipelineStageFlags2::COLOR_ATTACHMENT_OUTPUT, vk::AccessFlags2::COLOR_ATTACHMENT_WRITE),
                make_img_barrier(&mut gbuf.emissive_depth, vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL, vk::PipelineStageFlags2::COMPUTE_SHADER, vk::AccessFlags2::SHADER_SAMPLED_READ, vk::PipelineStageFlags2::COLOR_ATTACHMENT_OUTPUT, vk::AccessFlags2::COLOR_ATTACHMENT_WRITE),
                make_img_barrier_aspect(&mut gbuf.depth, vk::ImageAspectFlags::DEPTH, vk::ImageLayout::DEPTH_ATTACHMENT_OPTIMAL, vk::PipelineStageFlags2::LATE_FRAGMENT_TESTS, vk::AccessFlags2::DEPTH_STENCIL_ATTACHMENT_WRITE, vk::PipelineStageFlags2::EARLY_FRAGMENT_TESTS, vk::AccessFlags2::DEPTH_STENCIL_ATTACHMENT_READ | vk::AccessFlags2::DEPTH_STENCIL_ATTACHMENT_WRITE),
            ];
            cmd_img_barriers2(device, cmd, &pre_gb);

            let clear_zero = vk::ClearValue { color: vk::ClearColorValue { float32: [0.0, 0.0, 0.0, 0.0] } };
            let clear_norm = vk::ClearValue { color: vk::ClearColorValue { float32: [0.0, 1.0, 0.0, 1.0] } };
            let clear_depth = vk::ClearValue { depth_stencil: vk::ClearDepthStencilValue { depth: 1.0, stencil: 0 } };

            let color_atts = [
                vk::RenderingAttachmentInfo::default().image_view(gbuf.pos_hit.view).image_layout(vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL).load_op(vk::AttachmentLoadOp::CLEAR).store_op(vk::AttachmentStoreOp::STORE).clear_value(clear_zero),
                vk::RenderingAttachmentInfo::default().image_view(gbuf.norm_rough.view).image_layout(vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL).load_op(vk::AttachmentLoadOp::CLEAR).store_op(vk::AttachmentStoreOp::STORE).clear_value(clear_norm),
                vk::RenderingAttachmentInfo::default().image_view(gbuf.albedo_metal.view).image_layout(vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL).load_op(vk::AttachmentLoadOp::CLEAR).store_op(vk::AttachmentStoreOp::STORE).clear_value(clear_zero),
                vk::RenderingAttachmentInfo::default().image_view(gbuf.emissive_depth.view).image_layout(vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL).load_op(vk::AttachmentLoadOp::CLEAR).store_op(vk::AttachmentStoreOp::STORE).clear_value(clear_zero),
            ];
            let depth_att = vk::RenderingAttachmentInfo::default()
                .image_view(gbuf.depth.view)
                .image_layout(vk::ImageLayout::DEPTH_ATTACHMENT_OPTIMAL)
                .load_op(vk::AttachmentLoadOp::CLEAR)
                .store_op(vk::AttachmentStoreOp::STORE)
                .clear_value(clear_depth);
            let render_area = vk::Rect2D {
                offset: vk::Offset2D { x: 0, y: 0 },
                extent: vk::Extent2D { width, height },
            };
            let rendering_info = vk::RenderingInfo::default()
                .render_area(render_area)
                .layer_count(1)
                .color_attachments(&color_atts)
                .depth_attachment(&depth_att);
            let viewport = [vk::Viewport {
                x: 0.0,
                y: 0.0,
                width: width as f32,
                height: height as f32,
                min_depth: 0.0,
                max_depth: 1.0,
            }];
            let scissor = [render_area];

            // SAFETY: Dynamic Rendering pass matches pipeline MRT/depth formats; zero vertex buffer needed.
            unsafe {
                device.cmd_begin_rendering(cmd, &rendering_info);
                device.cmd_set_viewport(cmd, 0, &viewport);
                device.cmd_set_scissor(cmd, 0, &scissor);
                device.cmd_bind_pipeline(cmd, vk::PipelineBindPoint::GRAPHICS, self.ms_pipe);
                device.cmd_bind_descriptor_sets(
                    cmd,
                    vk::PipelineBindPoint::GRAPHICS,
                    self.ms_layout,
                    0,
                    &[self.ms_set],
                    &[],
                );
                if meshlet_count > 0 {
                    mesh_loader.cmd_draw_mesh_tasks(cmd, meshlet_count, 1, 1);
                }
                device.cmd_end_rendering(cmd);
            }

            // Transition 4 G-Buffer MRTs to SHADER_READ_ONLY_OPTIMAL for deferred RayQuery compute.
            let post_gb = [
                make_img_barrier(&mut gbuf.pos_hit, vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL, vk::PipelineStageFlags2::COLOR_ATTACHMENT_OUTPUT, vk::AccessFlags2::COLOR_ATTACHMENT_WRITE, vk::PipelineStageFlags2::COMPUTE_SHADER, vk::AccessFlags2::SHADER_SAMPLED_READ),
                make_img_barrier(&mut gbuf.norm_rough, vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL, vk::PipelineStageFlags2::COLOR_ATTACHMENT_OUTPUT, vk::AccessFlags2::COLOR_ATTACHMENT_WRITE, vk::PipelineStageFlags2::COMPUTE_SHADER, vk::AccessFlags2::SHADER_SAMPLED_READ),
                make_img_barrier(&mut gbuf.albedo_metal, vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL, vk::PipelineStageFlags2::COLOR_ATTACHMENT_OUTPUT, vk::AccessFlags2::COLOR_ATTACHMENT_WRITE, vk::PipelineStageFlags2::COMPUTE_SHADER, vk::AccessFlags2::SHADER_SAMPLED_READ),
                make_img_barrier(&mut gbuf.emissive_depth, vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL, vk::PipelineStageFlags2::COLOR_ATTACHMENT_OUTPUT, vk::AccessFlags2::COLOR_ATTACHMENT_WRITE, vk::PipelineStageFlags2::COMPUTE_SHADER, vk::AccessFlags2::SHADER_SAMPLED_READ),
            ];
            cmd_img_barriers2(device, cmd, &post_gb);

            let tlas_arr = [tlas];
            let mut as_write = vk::WriteDescriptorSetAccelerationStructureKHR::default()
                .acceleration_structures(&tlas_arr);
            let out_infos: [[vk::DescriptorImageInfo; 1]; 9] = core::array::from_fn(|i| {
                [vk::DescriptorImageInfo::default()
                    .image_view(rt_out_views[i])
                    .image_layout(vk::ImageLayout::GENERAL)]
            });
            let gb_infos = [
                [vk::DescriptorImageInfo::default().image_view(gbuf.pos_hit.view).image_layout(vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL)],
                [vk::DescriptorImageInfo::default().image_view(gbuf.norm_rough.view).image_layout(vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL)],
                [vk::DescriptorImageInfo::default().image_view(gbuf.albedo_metal.view).image_layout(vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL)],
                [vk::DescriptorImageInfo::default().image_view(gbuf.emissive_depth.view).image_layout(vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL)],
            ];
            let def_writes = [
                vk::WriteDescriptorSet::default().dst_set(self.def_set).dst_binding(0).descriptor_type(vk::DescriptorType::UNIFORM_BUFFER).buffer_info(&buf_frame),
                vk::WriteDescriptorSet::default().dst_set(self.def_set).dst_binding(1).descriptor_type(vk::DescriptorType::ACCELERATION_STRUCTURE_KHR).descriptor_count(1).push_next(&mut as_write),
                vk::WriteDescriptorSet::default().dst_set(self.def_set).dst_binding(2).descriptor_type(vk::DescriptorType::STORAGE_BUFFER).buffer_info(&buf_verts),
                vk::WriteDescriptorSet::default().dst_set(self.def_set).dst_binding(3).descriptor_type(vk::DescriptorType::STORAGE_BUFFER).buffer_info(&buf_insts),
                vk::WriteDescriptorSet::default().dst_set(self.def_set).dst_binding(4).descriptor_type(vk::DescriptorType::SAMPLED_IMAGE).image_info(&img_alb),
                vk::WriteDescriptorSet::default().dst_set(self.def_set).dst_binding(5).descriptor_type(vk::DescriptorType::SAMPLER).image_info(&img_samp),
                vk::WriteDescriptorSet::default().dst_set(self.def_set).dst_binding(6).descriptor_type(vk::DescriptorType::STORAGE_IMAGE).image_info(&out_infos[0]),
                vk::WriteDescriptorSet::default().dst_set(self.def_set).dst_binding(7).descriptor_type(vk::DescriptorType::STORAGE_IMAGE).image_info(&out_infos[1]),
                vk::WriteDescriptorSet::default().dst_set(self.def_set).dst_binding(8).descriptor_type(vk::DescriptorType::STORAGE_IMAGE).image_info(&out_infos[2]),
                vk::WriteDescriptorSet::default().dst_set(self.def_set).dst_binding(9).descriptor_type(vk::DescriptorType::STORAGE_IMAGE).image_info(&out_infos[3]),
                vk::WriteDescriptorSet::default().dst_set(self.def_set).dst_binding(10).descriptor_type(vk::DescriptorType::STORAGE_IMAGE).image_info(&out_infos[4]),
                vk::WriteDescriptorSet::default().dst_set(self.def_set).dst_binding(11).descriptor_type(vk::DescriptorType::STORAGE_IMAGE).image_info(&out_infos[5]),
                vk::WriteDescriptorSet::default().dst_set(self.def_set).dst_binding(12).descriptor_type(vk::DescriptorType::STORAGE_IMAGE).image_info(&out_infos[6]),
                vk::WriteDescriptorSet::default().dst_set(self.def_set).dst_binding(13).descriptor_type(vk::DescriptorType::STORAGE_IMAGE).image_info(&out_infos[7]),
                vk::WriteDescriptorSet::default().dst_set(self.def_set).dst_binding(14).descriptor_type(vk::DescriptorType::STORAGE_IMAGE).image_info(&out_infos[8]),
                vk::WriteDescriptorSet::default().dst_set(self.def_set).dst_binding(15).descriptor_type(vk::DescriptorType::SAMPLED_IMAGE).image_info(&gb_infos[0]),
                vk::WriteDescriptorSet::default().dst_set(self.def_set).dst_binding(16).descriptor_type(vk::DescriptorType::SAMPLED_IMAGE).image_info(&gb_infos[1]),
                vk::WriteDescriptorSet::default().dst_set(self.def_set).dst_binding(17).descriptor_type(vk::DescriptorType::SAMPLED_IMAGE).image_info(&gb_infos[2]),
                vk::WriteDescriptorSet::default().dst_set(self.def_set).dst_binding(18).descriptor_type(vk::DescriptorType::SAMPLED_IMAGE).image_info(&gb_infos[3]),
                vk::WriteDescriptorSet::default().dst_set(self.def_set).dst_binding(19).descriptor_type(vk::DescriptorType::SAMPLED_IMAGE).image_info(&img_nrm),
                vk::WriteDescriptorSet::default().dst_set(self.def_set).dst_binding(20).descriptor_type(vk::DescriptorType::SAMPLED_IMAGE).image_info(&img_orm),
            ];
            let gx = width.div_ceil(8);
            let gy = height.div_ceil(8);
            // SAFETY: Descriptor bindings match `vulkan_frontier_deferred_rt.spv`.
            unsafe {
                device.update_descriptor_sets(&def_writes, &[]);
                device.cmd_bind_pipeline(cmd, vk::PipelineBindPoint::COMPUTE, self.def_pipe);
                device.cmd_bind_descriptor_sets(
                    cmd,
                    vk::PipelineBindPoint::COMPUTE,
                    self.def_layout,
                    0,
                    &[self.def_set],
                    &[],
                );
                device.cmd_dispatch(cmd, gx, gy, 1);
            }
        }
    }

    /// Minimal static HitObject-only `VK_KHR_ray_tracing_pipeline` exercising hardware
    /// `VK_NV_ray_tracing_invocation_reorder` (SER) with 3 trivial static SBT records.
    pub struct SerHitObjectPipeline {
        pub shader_blake3: String,
        pool: vk::DescriptorPool,
        dsl: vk::DescriptorSetLayout,
        layout: vk::PipelineLayout,
        pipe: vk::Pipeline,
        set: vk::DescriptorSet,
        sbt_buf: GpuBuffer,
        rgen_region: vk::StridedDeviceAddressRegionKHR,
        miss_region: vk::StridedDeviceAddressRegionKHR,
        hit_region: vk::StridedDeviceAddressRegionKHR,
        callable_region: vk::StridedDeviceAddressRegionKHR,
    }

    impl SerHitObjectPipeline {
        pub fn new(
            device: &ash::Device,
            mem_props: &vk::PhysicalDeviceMemoryProperties,
            rt_pipe_loader: &ray_tracing_pipeline::Device,
            rt_props: &vk::PhysicalDeviceRayTracingPipelinePropertiesKHR<'_>,
            shaders: &CompiledVulkanFrontierShaders,
            enable_clas: bool,
        ) -> Result<Self, RhiError> {
            let rg = vk::ShaderStageFlags::RAYGEN_KHR;
            let bindings = [
                make_binding_stages(0, vk::DescriptorType::UNIFORM_BUFFER, rg),
                make_binding_stages(1, vk::DescriptorType::ACCELERATION_STRUCTURE_KHR, rg),
                make_binding_stages(2, vk::DescriptorType::STORAGE_BUFFER, rg),
                make_binding_stages(3, vk::DescriptorType::STORAGE_BUFFER, rg),
                make_binding_stages(4, vk::DescriptorType::SAMPLED_IMAGE, rg),
                make_binding_stages(5, vk::DescriptorType::SAMPLER, rg),
                make_binding_stages(6, vk::DescriptorType::STORAGE_IMAGE, rg),
                make_binding_stages(7, vk::DescriptorType::STORAGE_IMAGE, rg),
                make_binding_stages(8, vk::DescriptorType::STORAGE_IMAGE, rg),
                make_binding_stages(9, vk::DescriptorType::STORAGE_IMAGE, rg),
                make_binding_stages(10, vk::DescriptorType::STORAGE_IMAGE, rg),
                make_binding_stages(11, vk::DescriptorType::STORAGE_IMAGE, rg),
                make_binding_stages(12, vk::DescriptorType::STORAGE_IMAGE, rg),
                make_binding_stages(13, vk::DescriptorType::STORAGE_IMAGE, rg),
                make_binding_stages(14, vk::DescriptorType::STORAGE_IMAGE, rg),
                make_binding_stages(19, vk::DescriptorType::SAMPLED_IMAGE, rg),
                make_binding_stages(20, vk::DescriptorType::SAMPLED_IMAGE, rg),
            ];

            // SAFETY: Creating descriptor set layout & pipeline layout on valid `device`.
            let (dsl, layout) = unsafe {
                let dsl = device
                    .create_descriptor_set_layout(
                        &vk::DescriptorSetLayoutCreateInfo::default().bindings(&bindings),
                        None,
                    )
                    .map_err(|e| vk_err("create_dsl(ser)", e))?;
                let layout = device
                    .create_pipeline_layout(
                        &vk::PipelineLayoutCreateInfo::default().set_layouts(&[dsl]),
                        None,
                    )
                    .map_err(|e| vk_err("create_pipeline_layout(ser)", e))?;
                (dsl, layout)
            };

            let rg_words = spv_bytes_to_words(&shaders.ser_rgen_spv)?;
            let rm_words = spv_bytes_to_words(&shaders.ser_rmiss_spv)?;
            let rc_words = spv_bytes_to_words(&shaders.ser_rchit_spv)?;
            // SAFETY: All 3 SPIR-V 1.6 binaries passed header validation.
            let (rg_mod, rm_mod, rc_mod) = unsafe {
                let rg_mod = device
                    .create_shader_module(&vk::ShaderModuleCreateInfo::default().code(&rg_words), None)
                    .map_err(|e| vk_err("create_shader_module(ser_rgen)", e))?;
                let rm_mod = device
                    .create_shader_module(&vk::ShaderModuleCreateInfo::default().code(&rm_words), None)
                    .map_err(|e| {
                        device.destroy_shader_module(rg_mod, None);
                        vk_err("create_shader_module(ser_rmiss)", e)
                    })?;
                let rc_mod = device
                    .create_shader_module(&vk::ShaderModuleCreateInfo::default().code(&rc_words), None)
                    .map_err(|e| {
                        device.destroy_shader_module(rm_mod, None);
                        device.destroy_shader_module(rg_mod, None);
                        vk_err("create_shader_module(ser_rchit)", e)
                    })?;
                (rg_mod, rm_mod, rc_mod)
            };

            let stages = [
                vk::PipelineShaderStageCreateInfo::default()
                    .stage(vk::ShaderStageFlags::RAYGEN_KHR)
                    .module(rg_mod)
                    .name(c"main"),
                vk::PipelineShaderStageCreateInfo::default()
                    .stage(vk::ShaderStageFlags::MISS_KHR)
                    .module(rm_mod)
                    .name(c"main"),
                vk::PipelineShaderStageCreateInfo::default()
                    .stage(vk::ShaderStageFlags::CLOSEST_HIT_KHR)
                    .module(rc_mod)
                    .name(c"main"),
            ];
            let groups = [
                vk::RayTracingShaderGroupCreateInfoKHR::default()
                    .ty(vk::RayTracingShaderGroupTypeKHR::GENERAL)
                    .general_shader(0)
                    .closest_hit_shader(vk::SHADER_UNUSED_KHR)
                    .any_hit_shader(vk::SHADER_UNUSED_KHR)
                    .intersection_shader(vk::SHADER_UNUSED_KHR),
                vk::RayTracingShaderGroupCreateInfoKHR::default()
                    .ty(vk::RayTracingShaderGroupTypeKHR::GENERAL)
                    .general_shader(1)
                    .closest_hit_shader(vk::SHADER_UNUSED_KHR)
                    .any_hit_shader(vk::SHADER_UNUSED_KHR)
                    .intersection_shader(vk::SHADER_UNUSED_KHR),
                vk::RayTracingShaderGroupCreateInfoKHR::default()
                    .ty(vk::RayTracingShaderGroupTypeKHR::TRIANGLES_HIT_GROUP)
                    .general_shader(vk::SHADER_UNUSED_KHR)
                    .closest_hit_shader(2)
                    .any_hit_shader(vk::SHADER_UNUSED_KHR)
                    .intersection_shader(vk::SHADER_UNUSED_KHR),
            ];

            let mut clas_pipe_info =
                VkRayTracingPipelineClusterAccelerationStructureCreateInfoNV {
                    allow_cluster_acceleration_structure: u32::from(enable_clas),
                    ..Default::default()
                };
            let mut pipe_info = vk::RayTracingPipelineCreateInfoKHR::default()
                .stages(&stages)
                .groups(&groups)
                .max_pipeline_ray_recursion_depth(1)
                .layout(layout);
            if enable_clas {
                // SAFETY: Chaining Khronos-specified CLAS RT pipeline create-info struct in pNext.
                pipe_info.p_next = (&mut clas_pipe_info
                    as *mut VkRayTracingPipelineClusterAccelerationStructureCreateInfoNV)
                    .cast();
            }

            // SAFETY: `VK_KHR_ray_tracing_pipeline` and `VK_NV_ray_tracing_invocation_reorder` enabled.
            let pipe_res = unsafe {
                rt_pipe_loader.create_ray_tracing_pipelines(
                    vk::DeferredOperationKHR::null(),
                    vk::PipelineCache::null(),
                    &[pipe_info],
                    None,
                )
            };
            // SAFETY: Shader modules are destroyed immediately after pipeline compilation.
            unsafe {
                device.destroy_shader_module(rc_mod, None);
                device.destroy_shader_module(rm_mod, None);
                device.destroy_shader_module(rg_mod, None);
            }
            let pipe = match pipe_res {
                Ok(mut v) => v.pop().ok_or_else(|| {
                    RhiError::Backend("create_ray_tracing_pipelines(ser) returned empty".to_owned())
                })?,
                Err((_, e)) => return Err(vk_err("create_ray_tracing_pipelines(ser)", e)),
            };

            let handle_size = rt_props.shader_group_handle_size as usize;
            let handle_align = vk::DeviceSize::from(rt_props.shader_group_handle_alignment.max(1));
            let base_align = vk::DeviceSize::from(rt_props.shader_group_base_alignment.max(64));
            let record_stride = align_up(handle_size as vk::DeviceSize, handle_align);
            let region_size = align_up(record_stride, base_align);

            // SAFETY: Fetching all 3 static shader group handles into `handles`.
            let handles = unsafe {
                rt_pipe_loader.get_ray_tracing_shader_group_handles(pipe, 0, 3, handle_size * 3)
            }
            .map_err(|e| vk_err("get_ray_tracing_shader_group_handles(ser)", e))?;

            let mut sbt_bytes = vec![0_u8; (region_size * 3) as usize];
            for idx in 0..3_usize {
                let src = &handles[idx * handle_size..(idx + 1) * handle_size];
                let dst_off = idx * (region_size as usize);
                sbt_bytes[dst_off..dst_off + handle_size].copy_from_slice(src);
            }
            let sbt_buf = create_host_buffer_with_bytes(
                device,
                mem_props,
                &sbt_bytes,
                vk::BufferUsageFlags::SHADER_BINDING_TABLE_KHR
                    | vk::BufferUsageFlags::SHADER_DEVICE_ADDRESS,
            )?;
            let sbt_base = sbt_buf.device_address;
            // Vulkan spec: raygen `size` MUST equal `stride`.
            let rgen_region = vk::StridedDeviceAddressRegionKHR {
                device_address: sbt_base,
                stride: region_size,
                size: region_size,
            };
            let miss_region = vk::StridedDeviceAddressRegionKHR {
                device_address: sbt_base + region_size,
                stride: record_stride,
                size: region_size,
            };
            let hit_region = vk::StridedDeviceAddressRegionKHR {
                device_address: sbt_base + region_size * 2,
                stride: record_stride,
                size: region_size,
            };

            let pool_sizes = [
                vk::DescriptorPoolSize { ty: vk::DescriptorType::UNIFORM_BUFFER, descriptor_count: 2 },
                vk::DescriptorPoolSize { ty: vk::DescriptorType::ACCELERATION_STRUCTURE_KHR, descriptor_count: 2 },
                vk::DescriptorPoolSize { ty: vk::DescriptorType::STORAGE_BUFFER, descriptor_count: 4 },
                vk::DescriptorPoolSize { ty: vk::DescriptorType::SAMPLED_IMAGE, descriptor_count: 8 },
                vk::DescriptorPoolSize { ty: vk::DescriptorType::SAMPLER, descriptor_count: 2 },
                vk::DescriptorPoolSize { ty: vk::DescriptorType::STORAGE_IMAGE, descriptor_count: 12 },
            ];
            let pool_info = vk::DescriptorPoolCreateInfo::default()
                .max_sets(1)
                .pool_sizes(&pool_sizes);
            // SAFETY: Creating descriptor pool and allocating `set`.
            let (pool, set) = unsafe {
                let pool = device
                    .create_descriptor_pool(&pool_info, None)
                    .map_err(|e| vk_err("create_descriptor_pool(ser)", e))?;
                let mut sets = device
                    .allocate_descriptor_sets(
                        &vk::DescriptorSetAllocateInfo::default()
                            .descriptor_pool(pool)
                            .set_layouts(&[dsl]),
                    )
                    .map_err(|e| vk_err("allocate_descriptor_sets(ser)", e))?;
                (pool, sets.remove(0))
            };

            Ok(Self {
                shader_blake3: shaders.source_blake3.clone(),
                pool,
                dsl,
                layout,
                pipe,
                set,
                sbt_buf,
                rgen_region,
                miss_region,
                hit_region,
                callable_region: vk::StridedDeviceAddressRegionKHR::default(),
            })
        }

        pub fn destroy(&self, device: &ash::Device) {
            self.sbt_buf.destroy(device);
            // SAFETY: Caller waited for GPU idle; reverse destruction order.
            unsafe {
                device.destroy_pipeline(self.pipe, None);
                device.destroy_pipeline_layout(self.layout, None);
                device.destroy_descriptor_set_layout(self.dsl, None);
                device.destroy_descriptor_pool(self.pool, None);
            }
        }

        #[allow(clippy::too_many_arguments)]
        pub(crate) fn record_dispatch(
            &self,
            device: &ash::Device,
            rt_pipe_loader: &ray_tracing_pipeline::Device,
            cmd: vk::CommandBuffer,
            width: u32,
            height: u32,
            frame_ubo_buf: &GpuBuffer,
            tlas: vk::AccelerationStructureKHR,
            vertex_buf: &GpuBuffer,
            gpu_inst_buf: &GpuBuffer,
            albedo_view: vk::ImageView,
            normal_view: vk::ImageView,
            orm_view: vk::ImageView,
            sampler: vk::Sampler,
            rt_out_views: &[vk::ImageView; 9],
        ) {
            let buf_frame = [vk::DescriptorBufferInfo::default()
                .buffer(frame_ubo_buf.buffer)
                .range(frame_ubo_buf.size)];
            let tlas_arr = [tlas];
            let mut as_write = vk::WriteDescriptorSetAccelerationStructureKHR::default()
                .acceleration_structures(&tlas_arr);
            let buf_verts = [vk::DescriptorBufferInfo::default()
                .buffer(vertex_buf.buffer)
                .range(vertex_buf.size)];
            let buf_insts = [vk::DescriptorBufferInfo::default()
                .buffer(gpu_inst_buf.buffer)
                .range(gpu_inst_buf.size)];
            let img_alb = [vk::DescriptorImageInfo::default()
                .image_view(albedo_view)
                .image_layout(vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL)];
            let img_nrm = [vk::DescriptorImageInfo::default()
                .image_view(normal_view)
                .image_layout(vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL)];
            let img_orm = [vk::DescriptorImageInfo::default()
                .image_view(orm_view)
                .image_layout(vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL)];
            let img_samp = [vk::DescriptorImageInfo::default().sampler(sampler)];
            let out_infos: [[vk::DescriptorImageInfo; 1]; 9] = core::array::from_fn(|i| {
                [vk::DescriptorImageInfo::default()
                    .image_view(rt_out_views[i])
                    .image_layout(vk::ImageLayout::GENERAL)]
            });
            let writes = [
                vk::WriteDescriptorSet::default().dst_set(self.set).dst_binding(0).descriptor_type(vk::DescriptorType::UNIFORM_BUFFER).buffer_info(&buf_frame),
                vk::WriteDescriptorSet::default().dst_set(self.set).dst_binding(1).descriptor_type(vk::DescriptorType::ACCELERATION_STRUCTURE_KHR).descriptor_count(1).push_next(&mut as_write),
                vk::WriteDescriptorSet::default().dst_set(self.set).dst_binding(2).descriptor_type(vk::DescriptorType::STORAGE_BUFFER).buffer_info(&buf_verts),
                vk::WriteDescriptorSet::default().dst_set(self.set).dst_binding(3).descriptor_type(vk::DescriptorType::STORAGE_BUFFER).buffer_info(&buf_insts),
                vk::WriteDescriptorSet::default().dst_set(self.set).dst_binding(4).descriptor_type(vk::DescriptorType::SAMPLED_IMAGE).image_info(&img_alb),
                vk::WriteDescriptorSet::default().dst_set(self.set).dst_binding(5).descriptor_type(vk::DescriptorType::SAMPLER).image_info(&img_samp),
                vk::WriteDescriptorSet::default().dst_set(self.set).dst_binding(6).descriptor_type(vk::DescriptorType::STORAGE_IMAGE).image_info(&out_infos[0]),
                vk::WriteDescriptorSet::default().dst_set(self.set).dst_binding(7).descriptor_type(vk::DescriptorType::STORAGE_IMAGE).image_info(&out_infos[1]),
                vk::WriteDescriptorSet::default().dst_set(self.set).dst_binding(8).descriptor_type(vk::DescriptorType::STORAGE_IMAGE).image_info(&out_infos[2]),
                vk::WriteDescriptorSet::default().dst_set(self.set).dst_binding(9).descriptor_type(vk::DescriptorType::STORAGE_IMAGE).image_info(&out_infos[3]),
                vk::WriteDescriptorSet::default().dst_set(self.set).dst_binding(10).descriptor_type(vk::DescriptorType::STORAGE_IMAGE).image_info(&out_infos[4]),
                vk::WriteDescriptorSet::default().dst_set(self.set).dst_binding(11).descriptor_type(vk::DescriptorType::STORAGE_IMAGE).image_info(&out_infos[5]),
                vk::WriteDescriptorSet::default().dst_set(self.set).dst_binding(12).descriptor_type(vk::DescriptorType::STORAGE_IMAGE).image_info(&out_infos[6]),
                vk::WriteDescriptorSet::default().dst_set(self.set).dst_binding(13).descriptor_type(vk::DescriptorType::STORAGE_IMAGE).image_info(&out_infos[7]),
                vk::WriteDescriptorSet::default().dst_set(self.set).dst_binding(14).descriptor_type(vk::DescriptorType::STORAGE_IMAGE).image_info(&out_infos[8]),
                vk::WriteDescriptorSet::default().dst_set(self.set).dst_binding(19).descriptor_type(vk::DescriptorType::SAMPLED_IMAGE).image_info(&img_nrm),
                vk::WriteDescriptorSet::default().dst_set(self.set).dst_binding(20).descriptor_type(vk::DescriptorType::SAMPLED_IMAGE).image_info(&img_orm),
            ];
            // SAFETY: Descriptor targets, static 3-record SBT, and pipeline match `vulkan_frontier_ser_rgen.spv`.
            unsafe {
                device.update_descriptor_sets(&writes, &[]);
                device.cmd_bind_pipeline(cmd, vk::PipelineBindPoint::RAY_TRACING_KHR, self.pipe);
                device.cmd_bind_descriptor_sets(
                    cmd,
                    vk::PipelineBindPoint::RAY_TRACING_KHR,
                    self.layout,
                    0,
                    &[self.set],
                    &[],
                );
                rt_pipe_loader.cmd_trace_rays(
                    cmd,
                    &self.rgen_region,
                    &self.miss_region,
                    &self.hit_region,
                    &self.callable_region,
                    width,
                    height,
                    1,
                );
            }
        }
    }
}

#[cfg(any(target_os = "windows", target_os = "linux"))]
pub use native_frontier::{MeshShaderGBufferTargets, MeshShaderHybridPipelines, SerHitObjectPipeline};
