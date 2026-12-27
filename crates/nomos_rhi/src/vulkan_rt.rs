//! Native Vulkan 1.4 Hardware Ray Tracing Backend (`ash`: `VK_KHR_acceleration_structure`
//! BLAS/TLAS + `VK_KHR_ray_query` + `VK_KHR_synchronization2` + Frontier Extension Probing)
//! paired with Slang SPIR-V 1.6 Hardware RT / Temporal Compute Denoiser / ACES Tonemap shaders.
//!
//! All raw Vulkan FFI `unsafe` blocks are strictly isolated inside the
//! `#[cfg(any(target_os = "windows", target_os = "linux"))]` native module with documented
//! `// SAFETY:` invariants. Cross-platform pure-Rust helpers (`mat4_cols_to_vk_transform_3x4`
//! and `local_3x3_luma_variance`) compile everywhere (including macOS and `wasm32`) with zero
//! `unsafe` so row-major 3×4 TLAS matrix conversion is unit-tested on every host OS.

#![cfg_attr(any(target_os = "windows", target_os = "linux"), allow(unsafe_code))]

/// Converts a column-major 4×4 `glam::Mat4` (`cols[col][row]`) into a Vulkan row-major 3×4
/// `VkTransformMatrixKHR` (`[row0(4), row1(4), row2(4)]`) for `VkAccelerationStructureInstanceKHR`.
#[inline]
pub fn mat4_cols_to_vk_transform_3x4(cols: [[f32; 4]; 4]) -> [f32; 12] {
    [
        cols[0][0], cols[1][0], cols[2][0], cols[3][0],
        cols[0][1], cols[1][1], cols[2][1], cols[3][1],
        cols[0][2], cols[1][2], cols[2][2], cols[3][2],
    ]
}

/// Converts raw Vulkan `QUERY_TYPE_TIMESTAMP` counter ticks into elapsed milliseconds,
/// handling `valid_bits < 64` wrap-around cleanly without overflow.
#[inline]
pub fn compute_gpu_timestamp_delta_ms(
    start_ticks: u64,
    end_ticks: u64,
    valid_bits: u32,
    timestamp_period_ns: f32,
) -> f32 {
    if valid_bits == 0 || !timestamp_period_ns.is_finite() || timestamp_period_ns <= 0.0 {
        return 0.0;
    }
    let mask = if valid_bits >= 64 {
        u64::MAX
    } else {
        (1_u64 << valid_bits) - 1
    };
    let delta_ticks = end_ticks.wrapping_sub(start_ticks) & mask;
    ((delta_ticks as f64) * f64::from(timestamp_period_ns) / 1_000_000.0) as f32
}

/// Computes mean local 3×3 spatial luminance variance over interior pixels (`[0, 1]` luma).
pub fn local_3x3_luma_variance(rgba8: &[u8], width: u32, height: u32) -> f32 {
    let (w, h) = (width as usize, height as usize);
    if w < 3 || h < 3 || rgba8.len() < w * h * 4 {
        return 0.0;
    }
    let luma = |x: usize, y: usize| -> f64 {
        let i = (y * w + x) * 4;
        (0.2126 * f64::from(rgba8[i])
            + 0.7152 * f64::from(rgba8[i + 1])
            + 0.0722 * f64::from(rgba8[i + 2]))
            / 255.0
    };
    let (mut sum_sq, mut count) = (0.0_f64, 0_u64);
    for y in 1..(h - 1) {
        for x in 1..(w - 1) {
            let c = luma(x, y);
            let mean = (luma(x - 1, y - 1)
                + luma(x, y - 1)
                + luma(x + 1, y - 1)
                + luma(x - 1, y)
                + c
                + luma(x + 1, y)
                + luma(x - 1, y + 1)
                + luma(x, y + 1)
                + luma(x + 1, y + 1))
                / 9.0;
            let d = c - mean;
            sum_sq += d * d;
            count += 1;
        }
    }
    if count == 0 {
        0.0
    } else {
        (sum_sq / count as f64) as f32
    }
}

#[cfg(any(target_os = "windows", target_os = "linux"))]
mod native_vulkan {
    use core::ffi::{c_char, CStr};
    use core::mem::size_of;
    use std::collections::btree_map::Entry;
    use std::collections::{BTreeMap, BTreeSet};

    use ash::ext::mesh_shader;
    use ash::khr::{acceleration_structure, ray_tracing_pipeline};
    use ash::vk;
    use bytemuck::{Pod, Zeroable};
    use glam::Mat4;

    use super::{compute_gpu_timestamp_delta_ms, local_3x3_luma_variance, mat4_cols_to_vk_transform_3x4};
    use crate::material_bank::PbrMaterialBank;
    use crate::scene_renderer::{
        unit_cube_vertices, PointLightGpu, RenderedFrame, SceneRenderSnapshot, VertexData,
        MAX_POINT_LIGHTS, UNIT_CUBE_VERTEX_COUNT,
    };
    use crate::shader::{
        validate_spirv_binary, CompiledVulkanFrontierShaders, CompiledVulkanHwRtShaders,
    };
    use crate::vendor_upscaler::{
        probe_and_load_vendor_accelerators, GpuVendorKind, StreamlineFeatureQuery,
        VendorAcceleratorProbe, VulkanRtDenoiserMode,
    };
    use crate::vulkan_clas::{
        build_clas_mesh_chunks, BuiltClasMeshCacheEntry, ClasDeviceLoader,
        VkPhysicalDeviceClusterAccelerationStructureFeaturesNV,
        VkPhysicalDeviceClusterAccelerationStructurePropertiesNV,
        VK_NV_CLUSTER_ACCELERATION_STRUCTURE_EXTENSION_NAME,
    };
    use crate::vulkan_frontier::{
        build_meshlet_draw_descs, MeshShaderGBufferTargets, MeshShaderHybridPipelines,
        SerHitObjectPipeline, VkPhysicalDeviceRayTracingInvocationReorderFeaturesNV,
        VkPhysicalDeviceRayTracingInvocationReorderPropertiesNV,
        VkPhysicalDeviceRayTracingLinearSweptSpheresFeaturesNV,
    };
    use crate::{
        GeometryVisibilityMask, RhiBackendTrack, RhiError, VulkanRtCapabilities,
        VulkanRtFrameConfig, VulkanRtPipelineMode, VulkanRtRenderedFrame,
    };

    #[repr(C)]
    #[derive(Clone, Copy, Pod, Zeroable)]
    struct RtFrameUniforms {
        view_proj: [[f32; 4]; 4],
        inv_view_proj: [[f32; 4]; 4],
        prev_view_proj: [[f32; 4]; 4],
        camera_pos_rel: [f32; 4],
        sun_dir_intensity: [f32; 4],
        sun_color_ambient: [f32; 4],
        rt_params: [f32; 4],
        frame_dims_masks: [u32; 4],
        fog_color_density: [f32; 4],
        sky_zenith_exposure: [f32; 4],
        sky_horizon_wetness: [f32; 4],
        light_counts_flags: [u32; 4],
        point_lights: [PointLightGpu; MAX_POINT_LIGHTS],
    }

    const _: () = assert!(core::mem::size_of::<RtFrameUniforms>() == 848);

    struct CachedVkMaterialBank {
        blake3: [u8; 32],
        albedo: GpuImage,
        normal: GpuImage,
        orm: GpuImage,
    }

    impl CachedVkMaterialBank {
        fn destroy(self, device: &ash::Device) {
            self.orm.destroy(device);
            self.normal.destroy(device);
            self.albedo.destroy(device);
        }
    }

    #[repr(C)]
    #[derive(Clone, Copy, Pod, Zeroable)]
    struct RtInstanceData {
        model: [[f32; 4]; 4],
        base_color: [f32; 4],
        metallic_roughness_mat_id: [f32; 4],
        mesh_meta: [u32; 4],
    }

    #[repr(C)]
    #[derive(Clone, Copy, Pod, Zeroable)]
    struct DenoiseParams {
        width: u32,
        height: u32,
        frame_index: u32,
        reset_history: u32,
    }

    #[repr(C)]
    #[derive(Clone, Copy, Pod, Zeroable)]
    struct TonemapParams {
        width: u32,
        height: u32,
        pad0: u32,
        pad1: u32,
    }

    pub(crate) struct GpuBuffer {
        pub(crate) buffer: vk::Buffer,
        pub(crate) memory: vk::DeviceMemory,
        pub(crate) size: vk::DeviceSize,
        pub(crate) device_address: vk::DeviceAddress,
    }

    impl GpuBuffer {
        pub(crate) fn destroy(&self, device: &ash::Device) {
            // SAFETY: Caller guarantees GPU work referencing `buffer`/`memory` has finished.
            unsafe {
                device.destroy_buffer(self.buffer, None);
                device.free_memory(self.memory, None);
            }
        }
    }

    pub(crate) struct GpuImage {
        pub(crate) image: vk::Image,
        pub(crate) memory: vk::DeviceMemory,
        pub(crate) view: vk::ImageView,
        pub(crate) layout: vk::ImageLayout,
    }

    impl GpuImage {
        pub(crate) fn destroy(&self, device: &ash::Device) {
            // SAFETY: Caller guarantees GPU work referencing this image/view/memory has finished.
            unsafe {
                device.destroy_image_view(self.view, None);
                device.destroy_image(self.image, None);
                device.free_memory(self.memory, None);
            }
        }
    }

    struct BuiltAccelStruct {
        handle: vk::AccelerationStructureKHR,
        storage: GpuBuffer,
        device_address: vk::DeviceAddress,
    }

    impl BuiltAccelStruct {
        fn destroy(&self, device: &ash::Device, as_loader: &acceleration_structure::Device) {
            // SAFETY: Caller guarantees GPU work referencing this AS has finished.
            unsafe {
                as_loader.destroy_acceleration_structure(self.handle, None);
            }
            self.storage.destroy(device);
        }
    }

    struct CachedVkPipelines {
        shader_blake3: String,
        pool: vk::DescriptorPool,
        rt_dsl: vk::DescriptorSetLayout,
        rt_layout: vk::PipelineLayout,
        rt_pipe: vk::Pipeline,
        rt_set: vk::DescriptorSet,
        dn_dsl: vk::DescriptorSetLayout,
        dn_layout: vk::PipelineLayout,
        dn_pipe: vk::Pipeline,
        dn_set: vk::DescriptorSet,
        tm_dsl: vk::DescriptorSetLayout,
        tm_layout: vk::PipelineLayout,
        tm_pipe: vk::Pipeline,
        tm_set_denoised: vk::DescriptorSet,
        tm_set_noisy: vk::DescriptorSet,
    }

    impl CachedVkPipelines {
        fn destroy(&self, device: &ash::Device) {
            // SAFETY: Caller has waited for GPU idle; handles are destroyed in strict reverse order.
            unsafe {
                device.destroy_pipeline(self.tm_pipe, None);
                device.destroy_pipeline_layout(self.tm_layout, None);
                device.destroy_descriptor_set_layout(self.tm_dsl, None);
                device.destroy_pipeline(self.dn_pipe, None);
                device.destroy_pipeline_layout(self.dn_layout, None);
                device.destroy_descriptor_set_layout(self.dn_dsl, None);
                device.destroy_pipeline(self.rt_pipe, None);
                device.destroy_pipeline_layout(self.rt_layout, None);
                device.destroy_descriptor_set_layout(self.rt_dsl, None);
                device.destroy_descriptor_pool(self.pool, None);
            }
        }
    }

    struct CachedVkTargets {
        width: u32,
        height: u32,
        noisy_radiance: GpuImage,
        depth: GpuImage,
        motion: GpuImage,
        diffuse_albedo: GpuImage,
        specular_albedo: GpuImage,
        normal: GpuImage,
        roughness: GpuImage,
        spec_hit_dist: GpuImage,
        reactive: GpuImage,
        history: [GpuImage; 2],
        ldr_denoised: GpuImage,
        ldr_noisy: GpuImage,
        readback_denoised: GpuBuffer,
        readback_noisy: GpuBuffer,
        history_write_idx: usize,
    }

    impl CachedVkTargets {
        fn destroy(&self, device: &ash::Device) {
            self.noisy_radiance.destroy(device);
            self.depth.destroy(device);
            self.motion.destroy(device);
            self.diffuse_albedo.destroy(device);
            self.specular_albedo.destroy(device);
            self.normal.destroy(device);
            self.roughness.destroy(device);
            self.spec_hit_dist.destroy(device);
            self.reactive.destroy(device);
            self.history[0].destroy(device);
            self.history[1].destroy(device);
            self.ldr_denoised.destroy(device);
            self.ldr_noisy.destroy(device);
            self.readback_denoised.destroy(device);
            self.readback_noisy.destroy(device);
        }
    }

    /// Persistent native Vulkan 1.4 (`ash`) Hardware Ray Tracing (`VK_KHR_acceleration_structure`
    /// BLAS/TLAS + `VK_KHR_ray_query` + `VK_KHR_synchronization2` + optional Ada/Blackwell CLAS,
    /// `VK_EXT_mesh_shader` hybrid G-Buffer, and `VK_NV_ray_tracing_invocation_reorder` SER) backend.
    pub struct VulkanRayTracingBackend {
        _entry: ash::Entry,
        instance: ash::Instance,
        device: ash::Device,
        as_loader: acceleration_structure::Device,
        clas_loader: Option<ClasDeviceLoader>,
        mesh_loader: Option<mesh_shader::Device>,
        rt_pipe_loader: Option<ray_tracing_pipeline::Device>,
        rt_pipe_props: vk::PhysicalDeviceRayTracingPipelinePropertiesKHR<'static>,
        compute_queue: vk::Queue,
        cmd_pool: vk::CommandPool,
        cmd_buf: vk::CommandBuffer,
        fence: vk::Fence,
        timestamp_pool: Option<vk::QueryPool>,
        timestamp_period_ns: f32,
        timestamp_valid_bits: u32,
        sampler: vk::Sampler,
        mem_props: vk::PhysicalDeviceMemoryProperties,
        scratch_align: vk::DeviceSize,
        capabilities: VulkanRtCapabilities,
        vendor_probe: VendorAcceleratorProbe,
        pipelines: Option<CachedVkPipelines>,
        frontier_shaders: Option<CompiledVulkanFrontierShaders>,
        mesh_pipelines: Option<MeshShaderHybridPipelines>,
        mesh_targets: Option<MeshShaderGBufferTargets>,
        ser_pipeline: Option<SerHitObjectPipeline>,
        cube_blas: Option<(BuiltAccelStruct, GpuBuffer)>,
        clas_mesh_cache: BTreeMap<[u8; 32], BuiltClasMeshCacheEntry>,
        targets: Option<CachedVkTargets>,
        bank_cache: Option<CachedVkMaterialBank>,
        prev_view_proj: Option<[[f32; 4]; 4]>,
        has_history: bool,
    }

    impl std::fmt::Debug for VulkanRayTracingBackend {
        fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
            f.debug_struct("VulkanRayTracingBackend")
                .field("capabilities", &self.capabilities)
                .field("has_history", &self.has_history)
                .field("clas_cache_entries", &self.clas_mesh_cache.len())
                .finish()
        }
    }

    impl Drop for VulkanRayTracingBackend {
        fn drop(&mut self) {
            // SAFETY: Wait for all submitted GPU work to finish, then destroy Vulkan objects in
            // strict reverse dependency order before destroying logical device and instance.
            unsafe {
                let _ = self.device.device_wait_idle();
            }
            if let Some(targets) = self.targets.take() {
                targets.destroy(&self.device);
            }
            if let Some(bank) = self.bank_cache.take() {
                bank.destroy(&self.device);
            }
            if let Some(mt) = self.mesh_targets.take() {
                mt.destroy(&self.device);
            }
            if let Some(mp) = self.mesh_pipelines.take() {
                mp.destroy(&self.device);
            }
            if let Some(sp) = self.ser_pipeline.take() {
                sp.destroy(&self.device);
            }
            let clas_cache = core::mem::take(&mut self.clas_mesh_cache);
            for (_, entry) in clas_cache {
                entry.destroy(&self.device);
            }
            if let Some((blas, vbuf)) = self.cube_blas.take() {
                blas.destroy(&self.device, &self.as_loader);
                vbuf.destroy(&self.device);
            }
            if let Some(pipes) = self.pipelines.take() {
                pipes.destroy(&self.device);
            }
            // SAFETY: All dependent resources above have been destroyed and device is idle.
            unsafe {
                if let Some(qp) = self.timestamp_pool.take() {
                    self.device.destroy_query_pool(qp, None);
                }
                self.device.destroy_sampler(self.sampler, None);
                self.device.destroy_fence(self.fence, None);
                self.device.destroy_command_pool(self.cmd_pool, None);
                self.device.destroy_device(None);
                self.instance.destroy_instance(None);
            }
        }
    }

    pub(crate) fn vk_err(ctx: &str, err: vk::Result) -> RhiError {
        RhiError::Backend(format!("Vulkan {ctx} failed: {err:?}"))
    }

    pub(crate) fn align_up(value: vk::DeviceSize, align: vk::DeviceSize) -> vk::DeviceSize {
        let a = align.max(1);
        value.div_ceil(a) * a
    }

    fn find_memory_type(
        mem_props: &vk::PhysicalDeviceMemoryProperties,
        type_bits: u32,
        required: vk::MemoryPropertyFlags,
    ) -> Result<u32, RhiError> {
        for idx in 0..mem_props.memory_type_count {
            let matches_type = (type_bits & (1_u32 << idx)) != 0;
            let flags = mem_props.memory_types[idx as usize].property_flags;
            if matches_type && flags.contains(required) {
                return Ok(idx);
            }
        }
        Err(RhiError::Backend(format!(
            "no Vulkan memory type matching bits=0x{type_bits:x} flags={required:?}"
        )))
    }

    pub(crate) fn create_buffer(
        device: &ash::Device,
        mem_props: &vk::PhysicalDeviceMemoryProperties,
        size: vk::DeviceSize,
        usage: vk::BufferUsageFlags,
        mem_flags: vk::MemoryPropertyFlags,
    ) -> Result<GpuBuffer, RhiError> {
        let alloc_size = size.max(16);
        let buf_info = vk::BufferCreateInfo::default()
            .size(alloc_size)
            .usage(usage)
            .sharing_mode(vk::SharingMode::EXCLUSIVE);
        // SAFETY: `buf_info` is valid for logical `device`.
        let buffer = unsafe { device.create_buffer(&buf_info, None) }
            .map_err(|e| vk_err("create_buffer", e))?;
        // SAFETY: `buffer` was just created on `device`.
        let reqs = unsafe { device.get_buffer_memory_requirements(buffer) };
        let mem_type = match find_memory_type(mem_props, reqs.memory_type_bits, mem_flags) {
            Ok(idx) => idx,
            Err(err) => {
                // SAFETY: Cleaning up `buffer` before returning error.
                unsafe { device.destroy_buffer(buffer, None) };
                return Err(err);
            }
        };

        let needs_bda = usage.contains(vk::BufferUsageFlags::SHADER_DEVICE_ADDRESS);
        let mut flags_info =
            vk::MemoryAllocateFlagsInfo::default().flags(vk::MemoryAllocateFlags::DEVICE_ADDRESS);
        let mut alloc_info = vk::MemoryAllocateInfo::default()
            .allocation_size(reqs.size)
            .memory_type_index(mem_type);
        if needs_bda {
            alloc_info = alloc_info.push_next(&mut flags_info);
        }
        // SAFETY: `alloc_info` has valid size/type index and optional BDA flag.
        let memory = match unsafe { device.allocate_memory(&alloc_info, None) } {
            Ok(m) => m,
            Err(e) => {
                // SAFETY: Cleaning up `buffer` on allocation failure.
                unsafe { device.destroy_buffer(buffer, None) };
                return Err(vk_err("allocate_memory(buffer)", e));
            }
        };
        // SAFETY: Binding newly allocated memory at offset 0 to `buffer`.
        if let Err(e) = unsafe { device.bind_buffer_memory(buffer, memory, 0) } {
            unsafe {
                device.destroy_buffer(buffer, None);
                device.free_memory(memory, None);
            }
            return Err(vk_err("bind_buffer_memory", e));
        }

        let device_address = if needs_bda {
            let addr_info = vk::BufferDeviceAddressInfo::default().buffer(buffer);
            // SAFETY: `buffer` was created with `SHADER_DEVICE_ADDRESS` and bound to memory with
            // `VK_MEMORY_ALLOCATE_DEVICE_ADDRESS_BIT`.
            unsafe { device.get_buffer_device_address(&addr_info) }
        } else {
            0
        };

        Ok(GpuBuffer {
            buffer,
            memory,
            size: alloc_size,
            device_address,
        })
    }

    pub(crate) fn create_host_buffer_with_bytes(
        device: &ash::Device,
        mem_props: &vk::PhysicalDeviceMemoryProperties,
        bytes: &[u8],
        usage: vk::BufferUsageFlags,
    ) -> Result<GpuBuffer, RhiError> {
        let gpu = create_buffer(
            device,
            mem_props,
            bytes.len().max(16) as vk::DeviceSize,
            usage,
            vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT,
        )?;
        if !bytes.is_empty() {
            // SAFETY: `gpu.memory` is `HOST_VISIBLE | HOST_COHERENT` with size `>= bytes.len()`.
            unsafe {
                let ptr = device
                    .map_memory(gpu.memory, 0, bytes.len() as vk::DeviceSize, vk::MemoryMapFlags::empty())
                    .map_err(|e| vk_err("map_memory(upload)", e))?;
                core::ptr::copy_nonoverlapping(bytes.as_ptr(), ptr.cast::<u8>(), bytes.len());
                device.unmap_memory(gpu.memory);
            }
        }
        Ok(gpu)
    }

    pub(crate) fn create_image_2d(
        device: &ash::Device,
        mem_props: &vk::PhysicalDeviceMemoryProperties,
        width: u32,
        height: u32,
        format: vk::Format,
        usage: vk::ImageUsageFlags,
    ) -> Result<GpuImage, RhiError> {
        let img_info = vk::ImageCreateInfo::default()
            .image_type(vk::ImageType::TYPE_2D)
            .format(format)
            .extent(vk::Extent3D {
                width: width.max(1),
                height: height.max(1),
                depth: 1,
            })
            .mip_levels(1)
            .array_layers(1)
            .samples(vk::SampleCountFlags::TYPE_1)
            .tiling(vk::ImageTiling::OPTIMAL)
            .usage(usage)
            .sharing_mode(vk::SharingMode::EXCLUSIVE)
            .initial_layout(vk::ImageLayout::UNDEFINED);
        // SAFETY: `img_info` specifies a valid 2D single-mip color image.
        let image = unsafe { device.create_image(&img_info, None) }
            .map_err(|e| vk_err("create_image", e))?;
        // SAFETY: `image` was just created on `device`.
        let reqs = unsafe { device.get_image_memory_requirements(image) };
        let mem_type = match find_memory_type(
            mem_props,
            reqs.memory_type_bits,
            vk::MemoryPropertyFlags::DEVICE_LOCAL,
        ) {
            Ok(idx) => idx,
            Err(err) => {
                // SAFETY: Clean up `image` on error.
                unsafe { device.destroy_image(image, None) };
                return Err(err);
            }
        };
        let alloc_info = vk::MemoryAllocateInfo::default()
            .allocation_size(reqs.size)
            .memory_type_index(mem_type);
        // SAFETY: `alloc_info` matches `reqs`.
        let memory = match unsafe { device.allocate_memory(&alloc_info, None) } {
            Ok(m) => m,
            Err(e) => {
                // SAFETY: Clean up `image` on allocation failure.
                unsafe { device.destroy_image(image, None) };
                return Err(vk_err("allocate_memory(image)", e));
            }
        };
        // SAFETY: Binding dedicated `memory` at offset 0 to `image`.
        if let Err(e) = unsafe { device.bind_image_memory(image, memory, 0) } {
            unsafe {
                device.destroy_image(image, None);
                device.free_memory(memory, None);
            }
            return Err(vk_err("bind_image_memory", e));
        }

        let view_info = vk::ImageViewCreateInfo::default()
            .image(image)
            .view_type(vk::ImageViewType::TYPE_2D)
            .format(format)
            .subresource_range(vk::ImageSubresourceRange {
                aspect_mask: vk::ImageAspectFlags::COLOR,
                base_mip_level: 0,
                level_count: 1,
                base_array_layer: 0,
                layer_count: 1,
            });
        // SAFETY: `image` is bound to memory and `view_info` matches its color format.
        let view = match unsafe { device.create_image_view(&view_info, None) } {
            Ok(v) => v,
            Err(e) => {
                unsafe {
                    device.destroy_image(image, None);
                    device.free_memory(memory, None);
                }
                return Err(vk_err("create_image_view", e));
            }
        };

        Ok(GpuImage {
            image,
            memory,
            view,
            layout: vk::ImageLayout::UNDEFINED,
        })
    }

    pub(crate) fn create_image_2d_array(
        device: &ash::Device,
        mem_props: &vk::PhysicalDeviceMemoryProperties,
        width: u32,
        height: u32,
        layer_count: u32,
        format: vk::Format,
        usage: vk::ImageUsageFlags,
    ) -> Result<GpuImage, RhiError> {
        let layers = layer_count.max(1);
        let img_info = vk::ImageCreateInfo::default()
            .image_type(vk::ImageType::TYPE_2D)
            .format(format)
            .extent(vk::Extent3D {
                width: width.max(1),
                height: height.max(1),
                depth: 1,
            })
            .mip_levels(1)
            .array_layers(layers)
            .samples(vk::SampleCountFlags::TYPE_1)
            .tiling(vk::ImageTiling::OPTIMAL)
            .usage(usage)
            .sharing_mode(vk::SharingMode::EXCLUSIVE)
            .initial_layout(vk::ImageLayout::UNDEFINED);
        // SAFETY: Valid 2D array single-mip color image descriptor.
        let image = unsafe { device.create_image(&img_info, None) }
            .map_err(|e| vk_err("create_image(2d_array)", e))?;
        // SAFETY: `image` was just created on `device`.
        let reqs = unsafe { device.get_image_memory_requirements(image) };
        let mem_type = match find_memory_type(
            mem_props,
            reqs.memory_type_bits,
            vk::MemoryPropertyFlags::DEVICE_LOCAL,
        ) {
            Ok(idx) => idx,
            Err(err) => {
                // SAFETY: Clean up `image` on error.
                unsafe { device.destroy_image(image, None) };
                return Err(err);
            }
        };
        let alloc_info = vk::MemoryAllocateInfo::default()
            .allocation_size(reqs.size)
            .memory_type_index(mem_type);
        // SAFETY: `alloc_info` matches `reqs`.
        let memory = match unsafe { device.allocate_memory(&alloc_info, None) } {
            Ok(m) => m,
            Err(e) => {
                // SAFETY: Clean up `image` on allocation failure.
                unsafe { device.destroy_image(image, None) };
                return Err(vk_err("allocate_memory(image_2d_array)", e));
            }
        };
        // SAFETY: Binding dedicated `memory` at offset 0 to `image`.
        if let Err(e) = unsafe { device.bind_image_memory(image, memory, 0) } {
            unsafe {
                device.destroy_image(image, None);
                device.free_memory(memory, None);
            }
            return Err(vk_err("bind_image_memory(2d_array)", e));
        }
        let view_info = vk::ImageViewCreateInfo::default()
            .image(image)
            .view_type(vk::ImageViewType::TYPE_2D_ARRAY)
            .format(format)
            .subresource_range(vk::ImageSubresourceRange {
                aspect_mask: vk::ImageAspectFlags::COLOR,
                base_mip_level: 0,
                level_count: 1,
                base_array_layer: 0,
                layer_count: layers,
            });
        // SAFETY: `image` is bound and `view_info` matches its color format and array layers.
        let view = match unsafe { device.create_image_view(&view_info, None) } {
            Ok(v) => v,
            Err(e) => {
                unsafe {
                    device.destroy_image(image, None);
                    device.free_memory(memory, None);
                }
                return Err(vk_err("create_image_view(2d_array)", e));
            }
        };
        Ok(GpuImage {
            image,
            memory,
            view,
            layout: vk::ImageLayout::UNDEFINED,
        })
    }

    pub(crate) fn make_img_array_barrier(
        img: &mut GpuImage,
        layer_count: u32,
        new_layout: vk::ImageLayout,
        src_stage: vk::PipelineStageFlags2,
        src_access: vk::AccessFlags2,
        dst_stage: vk::PipelineStageFlags2,
        dst_access: vk::AccessFlags2,
    ) -> vk::ImageMemoryBarrier2<'static> {
        let old_layout = img.layout;
        img.layout = new_layout;
        vk::ImageMemoryBarrier2::default()
            .src_stage_mask(src_stage)
            .src_access_mask(src_access)
            .dst_stage_mask(dst_stage)
            .dst_access_mask(dst_access)
            .old_layout(old_layout)
            .new_layout(new_layout)
            .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
            .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
            .image(img.image)
            .subresource_range(vk::ImageSubresourceRange {
                aspect_mask: vk::ImageAspectFlags::COLOR,
                base_mip_level: 0,
                level_count: 1,
                base_array_layer: 0,
                layer_count: layer_count.max(1),
            })
    }

    pub(crate) fn create_depth_image_2d(
        device: &ash::Device,
        mem_props: &vk::PhysicalDeviceMemoryProperties,
        width: u32,
        height: u32,
    ) -> Result<GpuImage, RhiError> {
        let img_info = vk::ImageCreateInfo::default()
            .image_type(vk::ImageType::TYPE_2D)
            .format(vk::Format::D32_SFLOAT)
            .extent(vk::Extent3D {
                width: width.max(1),
                height: height.max(1),
                depth: 1,
            })
            .mip_levels(1)
            .array_layers(1)
            .samples(vk::SampleCountFlags::TYPE_1)
            .tiling(vk::ImageTiling::OPTIMAL)
            .usage(vk::ImageUsageFlags::DEPTH_STENCIL_ATTACHMENT)
            .sharing_mode(vk::SharingMode::EXCLUSIVE)
            .initial_layout(vk::ImageLayout::UNDEFINED);
        // SAFETY: Valid 2D single-mip D32_SFLOAT depth image descriptor.
        let image = unsafe { device.create_image(&img_info, None) }
            .map_err(|e| vk_err("create_image(depth)", e))?;
        // SAFETY: `image` was just created on `device`.
        let reqs = unsafe { device.get_image_memory_requirements(image) };
        let mem_type = match find_memory_type(
            mem_props,
            reqs.memory_type_bits,
            vk::MemoryPropertyFlags::DEVICE_LOCAL,
        ) {
            Ok(idx) => idx,
            Err(err) => {
                // SAFETY: Clean up `image` on error.
                unsafe { device.destroy_image(image, None) };
                return Err(err);
            }
        };
        let alloc_info = vk::MemoryAllocateInfo::default()
            .allocation_size(reqs.size)
            .memory_type_index(mem_type);
        // SAFETY: `alloc_info` matches `reqs`.
        let memory = match unsafe { device.allocate_memory(&alloc_info, None) } {
            Ok(m) => m,
            Err(e) => {
                // SAFETY: Clean up `image` on allocation failure.
                unsafe { device.destroy_image(image, None) };
                return Err(vk_err("allocate_memory(depth)", e));
            }
        };
        // SAFETY: Binding dedicated `memory` at offset 0 to `image`.
        if let Err(e) = unsafe { device.bind_image_memory(image, memory, 0) } {
            unsafe {
                device.destroy_image(image, None);
                device.free_memory(memory, None);
            }
            return Err(vk_err("bind_image_memory(depth)", e));
        }
        let view_info = vk::ImageViewCreateInfo::default()
            .image(image)
            .view_type(vk::ImageViewType::TYPE_2D)
            .format(vk::Format::D32_SFLOAT)
            .subresource_range(vk::ImageSubresourceRange {
                aspect_mask: vk::ImageAspectFlags::DEPTH,
                base_mip_level: 0,
                level_count: 1,
                base_array_layer: 0,
                layer_count: 1,
            });
        // SAFETY: `image` is bound to memory with matching `DEPTH` aspect.
        let view = match unsafe { device.create_image_view(&view_info, None) } {
            Ok(v) => v,
            Err(e) => {
                unsafe {
                    device.destroy_image(image, None);
                    device.free_memory(memory, None);
                }
                return Err(vk_err("create_image_view(depth)", e));
            }
        };
        Ok(GpuImage {
            image,
            memory,
            view,
            layout: vk::ImageLayout::UNDEFINED,
        })
    }

    pub(crate) fn spv_bytes_to_words(bytes: &[u8]) -> Result<Vec<u32>, RhiError> {
        validate_spirv_binary(bytes).map_err(|e| RhiError::Validation(e.to_string()))?;
        Ok(bytes
            .as_chunks::<4>()
            .0
            .iter()
            .map(|c| u32::from_le_bytes(*c))
            .collect())
    }

    pub(crate) fn create_compute_pipeline(
        device: &ash::Device,
        spv_bytes: &[u8],
        layout: vk::PipelineLayout,
    ) -> Result<vk::Pipeline, RhiError> {
        let words = spv_bytes_to_words(spv_bytes)?;
        let mod_info = vk::ShaderModuleCreateInfo::default().code(&words);
        // SAFETY: `words` is a validated SPIR-V 1.6 word stream.
        let module = unsafe { device.create_shader_module(&mod_info, None) }
            .map_err(|e| vk_err("create_shader_module", e))?;
        let stage = vk::PipelineShaderStageCreateInfo::default()
            .stage(vk::ShaderStageFlags::COMPUTE)
            .module(module)
            .name(c"main");
        let pipe_info = vk::ComputePipelineCreateInfo::default()
            .stage(stage)
            .layout(layout);
        // SAFETY: `module` and `layout` are live handles matching SPIR-V descriptor bindings.
        let result = unsafe {
            device.create_compute_pipelines(vk::PipelineCache::null(), &[pipe_info], None)
        };
        // SAFETY: Shader module can be destroyed immediately after pipeline creation.
        unsafe { device.destroy_shader_module(module, None) };
        match result {
            Ok(mut pipes) => pipes
                .pop()
                .ok_or_else(|| RhiError::Backend("create_compute_pipelines returned empty".to_owned())),
            Err((_, e)) => Err(vk_err("create_compute_pipelines", e)),
        }
    }

    pub(crate) fn make_binding_stages(
        binding: u32,
        ty: vk::DescriptorType,
        stages: vk::ShaderStageFlags,
    ) -> vk::DescriptorSetLayoutBinding<'static> {
        vk::DescriptorSetLayoutBinding::default()
            .binding(binding)
            .descriptor_type(ty)
            .descriptor_count(1)
            .stage_flags(stages)
    }

    fn make_binding(binding: u32, ty: vk::DescriptorType) -> vk::DescriptorSetLayoutBinding<'static> {
        make_binding_stages(binding, ty, vk::ShaderStageFlags::COMPUTE)
    }

    pub(crate) fn make_img_barrier_aspect(
        img: &mut GpuImage,
        aspect: vk::ImageAspectFlags,
        new_layout: vk::ImageLayout,
        src_stage: vk::PipelineStageFlags2,
        src_access: vk::AccessFlags2,
        dst_stage: vk::PipelineStageFlags2,
        dst_access: vk::AccessFlags2,
    ) -> vk::ImageMemoryBarrier2<'static> {
        let old_layout = img.layout;
        img.layout = new_layout;
        let (eff_src_stage, eff_src_access) = if old_layout == vk::ImageLayout::UNDEFINED {
            (vk::PipelineStageFlags2::TOP_OF_PIPE, vk::AccessFlags2::NONE)
        } else {
            (src_stage, src_access)
        };
        vk::ImageMemoryBarrier2::default()
            .src_stage_mask(eff_src_stage)
            .src_access_mask(eff_src_access)
            .dst_stage_mask(dst_stage)
            .dst_access_mask(dst_access)
            .old_layout(old_layout)
            .new_layout(new_layout)
            .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
            .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
            .image(img.image)
            .subresource_range(vk::ImageSubresourceRange {
                aspect_mask: aspect,
                base_mip_level: 0,
                level_count: 1,
                base_array_layer: 0,
                layer_count: 1,
            })
    }

    pub(crate) fn make_img_barrier(
        img: &mut GpuImage,
        new_layout: vk::ImageLayout,
        src_stage: vk::PipelineStageFlags2,
        src_access: vk::AccessFlags2,
        dst_stage: vk::PipelineStageFlags2,
        dst_access: vk::AccessFlags2,
    ) -> vk::ImageMemoryBarrier2<'static> {
        make_img_barrier_aspect(
            img,
            vk::ImageAspectFlags::COLOR,
            new_layout,
            src_stage,
            src_access,
            dst_stage,
            dst_access,
        )
    }

    pub(crate) fn cmd_mem_barrier2(
        device: &ash::Device,
        cmd: vk::CommandBuffer,
        src_stage: vk::PipelineStageFlags2,
        src_access: vk::AccessFlags2,
        dst_stage: vk::PipelineStageFlags2,
        dst_access: vk::AccessFlags2,
    ) {
        let mb = [vk::MemoryBarrier2::default()
            .src_stage_mask(src_stage)
            .src_access_mask(src_access)
            .dst_stage_mask(dst_stage)
            .dst_access_mask(dst_access)];
        let dep = vk::DependencyInfo::default().memory_barriers(&mb);
        // SAFETY: `cmd` is in recording state and `synchronization2` is enabled on `device`.
        unsafe { device.cmd_pipeline_barrier2(cmd, &dep) };
    }

    pub(crate) fn cmd_img_barriers2(
        device: &ash::Device,
        cmd: vk::CommandBuffer,
        barriers: &[vk::ImageMemoryBarrier2<'_>],
    ) {
        if barriers.is_empty() {
            return;
        }
        let dep = vk::DependencyInfo::default().image_memory_barriers(barriers);
        // SAFETY: `cmd` is in recording state and `synchronization2` is enabled on `device`.
        unsafe { device.cmd_pipeline_barrier2(cmd, &dep) };
    }

    fn cstr_to_string(res: Result<&CStr, core::ffi::FromBytesUntilNulError>) -> String {
        res.map(|s| s.to_string_lossy().into_owned())
            .unwrap_or_else(|_| "unknown".to_owned())
    }

    struct CandidateGpu {
        pdev: vk::PhysicalDevice,
        score: u32,
        compute_queue_family: u32,
        scratch_align: vk::DeviceSize,
        timestamp_period_ns: f32,
        timestamp_valid_bits: u32,
        clas_props: VkPhysicalDeviceClusterAccelerationStructurePropertiesNV,
        rt_pipe_props: vk::PhysicalDeviceRayTracingPipelinePropertiesKHR<'static>,
        capabilities: VulkanRtCapabilities,
        vendor_probe: VendorAcceleratorProbe,
        has_descriptor_indexing: bool,
        enable_clas: bool,
        enable_mesh_shader: bool,
        enable_ser: bool,
    }

    fn probe_physical_device(
        instance: &ash::Instance,
        pdev: vk::PhysicalDevice,
    ) -> Option<CandidateGpu> {
        // SAFETY: Querying immutable physical device properties, extensions, features, and queues.
        let (props, driver_name, scratch_align) = unsafe {
            let mut driver_props = vk::PhysicalDeviceDriverProperties::default();
            let mut as_props = vk::PhysicalDeviceAccelerationStructurePropertiesKHR::default();
            let mut props2 = vk::PhysicalDeviceProperties2::default()
                .push_next(&mut driver_props)
                .push_next(&mut as_props);
            instance.get_physical_device_properties2(pdev, &mut props2);
            (
                props2.properties,
                cstr_to_string(driver_props.driver_name_as_c_str()),
                vk::DeviceSize::from(as_props.min_acceleration_structure_scratch_offset_alignment.max(128)),
            )
        };

        let api_major = vk::api_version_major(props.api_version);
        let api_minor = vk::api_version_minor(props.api_version);
        let api_patch = vk::api_version_patch(props.api_version);
        // SPIR-V 1.6 and core Synchronization2 require Vulkan 1.3+.
        if api_major < 1 || (api_major == 1 && api_minor < 3) {
            return None;
        }

        // SAFETY: Querying supported device extensions on `pdev`.
        let ext_props = unsafe { instance.enumerate_device_extension_properties(pdev) }.ok()?;
        let mut exts = BTreeSet::new();
        for ext in &ext_props {
            if let Ok(name) = ext.extension_name_as_c_str() {
                exts.insert(name.to_string_lossy().into_owned());
            }
        }

        let has_as_ext = exts.contains("VK_KHR_acceleration_structure");
        let has_rq_ext = exts.contains("VK_KHR_ray_query");
        let has_dho_ext = exts.contains("VK_KHR_deferred_host_operations");
        if !(has_as_ext && has_rq_ext && has_dho_ext) {
            return None;
        }

        // SAFETY: Querying Vulkan 1.2 / 1.3 / RT feature structs on `pdev`.
        let (f10, f12, f13, fas, frq) = unsafe {
            let mut f12 = vk::PhysicalDeviceVulkan12Features::default();
            let mut f13 = vk::PhysicalDeviceVulkan13Features::default();
            let mut fas = vk::PhysicalDeviceAccelerationStructureFeaturesKHR::default();
            let mut frq = vk::PhysicalDeviceRayQueryFeaturesKHR::default();
            let mut f2 = vk::PhysicalDeviceFeatures2::default()
                .push_next(&mut f12)
                .push_next(&mut f13)
                .push_next(&mut fas)
                .push_next(&mut frq);
            instance.get_physical_device_features2(pdev, &mut f2);
            (f2.features, f12, f13, fas, frq)
        };

        let supports_as = fas.acceleration_structure == vk::TRUE;
        let supports_rq = frq.ray_query == vk::TRUE;
        let supports_bda = f12.buffer_device_address == vk::TRUE;
        let supports_sync2 = f13.synchronization2 == vk::TRUE;
        let supports_ext_img = f10.shader_storage_image_extended_formats == vk::TRUE;
        if !(supports_as && supports_rq && supports_bda && supports_sync2 && supports_ext_img) {
            return None;
        }

        // SAFETY: Querying queue family properties on `pdev`.
        let qfams = unsafe { instance.get_physical_device_queue_family_properties(pdev) };
        let compute_queue_family = qfams
            .iter()
            .enumerate()
            .filter(|(_, q)| q.queue_count > 0 && q.queue_flags.contains(vk::QueueFlags::COMPUTE))
            .max_by_key(|(_, q)| {
                let mut s = 1_u32;
                if q.queue_flags.contains(vk::QueueFlags::TRANSFER) {
                    s += 2;
                }
                if q.queue_flags.contains(vk::QueueFlags::GRAPHICS) {
                    s += 1;
                }
                s
            })?
            .0 as u32;
        let supports_graphics_queue =
            qfams[compute_queue_family as usize].queue_flags.contains(vk::QueueFlags::GRAPHICS);
        let timestamp_valid_bits = qfams[compute_queue_family as usize].timestamp_valid_bits;
        let timestamp_period_ns = props.limits.timestamp_period;

        let vendor = GpuVendorKind::from_pci_vendor_id(props.vendor_id);
        let device_name = cstr_to_string(props.device_name_as_c_str());
        let vendor_probe = probe_and_load_vendor_accelerators(vendor, &[]);
        let supports_vulkan_1_4 = api_major > 1 || (api_major == 1 && api_minor >= 4);
        let has_clas_ext = exts.contains("VK_NV_cluster_acceleration_structure");
        let has_mesh_ext = exts.contains("VK_EXT_mesh_shader");
        let has_rt_pipe_ext = exts.contains("VK_KHR_ray_tracing_pipeline");
        let has_ser_ext = exts.contains("VK_NV_ray_tracing_invocation_reorder");
        let supports_cooperative_matrix = exts.contains("VK_KHR_cooperative_matrix");
        let supports_cooperative_matrix2 = exts.contains("VK_NV_cooperative_matrix2");
        let supports_cooperative_vector = exts.contains("VK_NV_cooperative_vector");
        let supports_opacity_micromap = exts.contains("VK_EXT_opacity_micromap");
        let supports_rt_motion_blur = exts.contains("VK_NV_ray_tracing_motion_blur");
        let supports_linear_swept_spheres = exts.contains("VK_NV_ray_tracing_linear_swept_spheres");
        let supports_descriptor_indexing =
            f12.descriptor_indexing == vk::TRUE || exts.contains("VK_EXT_descriptor_indexing");
        let supports_dynamic_rendering =
            f13.dynamic_rendering == vk::TRUE && supports_graphics_queue;

        // Query optional frontier features/properties ONLY when the driver advertises each extension.
        let mut enable_clas = false;
        let mut clas_props = VkPhysicalDeviceClusterAccelerationStructurePropertiesNV::default();
        if has_clas_ext {
            let mut clas_feat = VkPhysicalDeviceClusterAccelerationStructureFeaturesNV::default();
            let mut f2 = vk::PhysicalDeviceFeatures2 {
                p_next: (&mut clas_feat
                    as *mut VkPhysicalDeviceClusterAccelerationStructureFeaturesNV)
                    .cast(),
                ..Default::default()
            };
            // SAFETY: Extension `VK_NV_cluster_acceleration_structure` is advertised by `pdev`.
            unsafe { instance.get_physical_device_features2(pdev, &mut f2) };
            if clas_feat.cluster_acceleration_structure != 0 {
                let mut p2 = vk::PhysicalDeviceProperties2 {
                    p_next: (&mut clas_props
                        as *mut VkPhysicalDeviceClusterAccelerationStructurePropertiesNV)
                        .cast(),
                    ..Default::default()
                };
                // SAFETY: Extension `VK_NV_cluster_acceleration_structure` is advertised by `pdev`.
                unsafe { instance.get_physical_device_properties2(pdev, &mut p2) };
                enable_clas = true;
            }
        }

        let mut enable_mesh_shader = false;
        let mut mesh_max_output_vertices = 0_u32;
        let mut mesh_max_output_primitives = 0_u32;
        if has_mesh_ext && supports_dynamic_rendering {
            let mut mesh_feat = vk::PhysicalDeviceMeshShaderFeaturesEXT::default();
            let mut f2 = vk::PhysicalDeviceFeatures2::default().push_next(&mut mesh_feat);
            // SAFETY: Extension `VK_EXT_mesh_shader` is advertised by `pdev`.
            unsafe { instance.get_physical_device_features2(pdev, &mut f2) };
            if mesh_feat.mesh_shader == vk::TRUE {
                let mut mesh_props = vk::PhysicalDeviceMeshShaderPropertiesEXT::default();
                let mut p2 = vk::PhysicalDeviceProperties2::default().push_next(&mut mesh_props);
                // SAFETY: Extension `VK_EXT_mesh_shader` is advertised by `pdev`.
                unsafe { instance.get_physical_device_properties2(pdev, &mut p2) };
                mesh_max_output_vertices = mesh_props.max_mesh_output_vertices;
                mesh_max_output_primitives = mesh_props.max_mesh_output_primitives;
                enable_mesh_shader = true;
            }
        }

        let mut enable_ser = false;
        let mut nv_ser_reordering_hint = 0_u32;
        let mut rt_pipe_props = vk::PhysicalDeviceRayTracingPipelinePropertiesKHR::default();
        if has_rt_pipe_ext && has_ser_ext {
            let mut rt_feat = vk::PhysicalDeviceRayTracingPipelineFeaturesKHR::default();
            let mut ser_feat = VkPhysicalDeviceRayTracingInvocationReorderFeaturesNV::default();
            let mut f2 = vk::PhysicalDeviceFeatures2::default().push_next(&mut rt_feat);
            ser_feat.p_next = f2.p_next;
            f2.p_next = (&mut ser_feat as *mut VkPhysicalDeviceRayTracingInvocationReorderFeaturesNV)
                .cast();
            // SAFETY: Both `VK_KHR_ray_tracing_pipeline` and `VK_NV_ray_tracing_invocation_reorder`
            // are advertised by `pdev`.
            unsafe { instance.get_physical_device_features2(pdev, &mut f2) };
            if rt_feat.ray_tracing_pipeline == vk::TRUE
                && ser_feat.ray_tracing_invocation_reorder != 0
            {
                let mut ser_props =
                    VkPhysicalDeviceRayTracingInvocationReorderPropertiesNV::default();
                let mut p2 = vk::PhysicalDeviceProperties2::default().push_next(&mut rt_pipe_props);
                ser_props.p_next = p2.p_next;
                p2.p_next = (&mut ser_props
                    as *mut VkPhysicalDeviceRayTracingInvocationReorderPropertiesNV)
                    .cast();
                // SAFETY: Both extensions are advertised by `pdev`.
                unsafe { instance.get_physical_device_properties2(pdev, &mut p2) };
                nv_ser_reordering_hint = ser_props.reordering_hint;
                enable_ser = true;
            }
        }
        // Clear dangling stack `p_next` pointer before storing `rt_pipe_props` in `CandidateGpu`.
        rt_pipe_props.p_next = core::ptr::null_mut();

        let mut supports_lss_spheres = false;
        let mut supports_lss_linear_swept_spheres = false;
        if supports_linear_swept_spheres {
            let mut lss_feat = VkPhysicalDeviceRayTracingLinearSweptSpheresFeaturesNV::default();
            let mut f2 = vk::PhysicalDeviceFeatures2 {
                p_next: (&mut lss_feat as *mut VkPhysicalDeviceRayTracingLinearSweptSpheresFeaturesNV)
                    .cast(),
                ..Default::default()
            };
            // SAFETY: Extension `VK_NV_ray_tracing_linear_swept_spheres` is advertised by `pdev`.
            unsafe { instance.get_physical_device_features2(pdev, &mut f2) };
            supports_lss_spheres = lss_feat.spheres != 0;
            supports_lss_linear_swept_spheres = lss_feat.linear_swept_spheres != 0;
        }

        let mut score = match props.device_type {
            vk::PhysicalDeviceType::DISCRETE_GPU => 1000,
            vk::PhysicalDeviceType::INTEGRATED_GPU => 500,
            vk::PhysicalDeviceType::VIRTUAL_GPU => 250,
            vk::PhysicalDeviceType::CPU => 10,
            _ => 100,
        };
        if matches!(vendor, GpuVendorKind::Nvidia | GpuVendorKind::Amd | GpuVendorKind::Intel) {
            score += 50;
        }
        if supports_vulkan_1_4 {
            score += 25;
        }

        let capabilities = VulkanRtCapabilities {
            device_name,
            pci_vendor_id: props.vendor_id,
            pci_device_id: props.device_id,
            vendor,
            api_version_major: api_major,
            api_version_minor: api_minor,
            api_version_patch: api_patch,
            driver_name,
            supports_vulkan_1_4,
            supports_ray_query: supports_rq,
            supports_acceleration_structure: supports_as,
            supports_nv_clas: enable_clas,
            supports_mesh_shader: enable_mesh_shader,
            supports_cooperative_matrix,
            supports_cooperative_matrix2,
            supports_cooperative_vector,
            supports_descriptor_indexing,
            supports_synchronization2: supports_sync2,
            supports_nv_ser: enable_ser,
            nv_ser_reordering_hint,
            supports_opacity_micromap,
            supports_rt_motion_blur,
            supports_linear_swept_spheres,
            supports_lss_spheres,
            supports_lss_linear_swept_spheres,
            supports_dynamic_rendering,
            clas_max_vertices_per_cluster: clas_props.max_vertices_per_cluster,
            clas_max_triangles_per_cluster: clas_props.max_triangles_per_cluster,
            mesh_max_output_vertices,
            mesh_max_output_primitives,
            vendor_accelerators: vendor_probe.report.clone(),
        };

        Some(CandidateGpu {
            pdev,
            score,
            compute_queue_family,
            scratch_align,
            timestamp_period_ns,
            timestamp_valid_bits,
            clas_props,
            rt_pipe_props,
            capabilities,
            vendor_probe,
            has_descriptor_indexing: f12.descriptor_indexing == vk::TRUE,
            enable_clas,
            enable_mesh_shader,
            enable_ser,
        })
    }

    impl VulkanRayTracingBackend {
        /// Loads the system Vulkan loader via `ash::Entry::load()`, selects the highest-scoring
        /// hardware ray-tracing GPU (`VK_KHR_acceleration_structure` + `VK_KHR_ray_query` +
        /// `VK_KHR_synchronization2`), probes frontier extensions & vendor accelerator plugins,
        /// and initializes a logical `VkDevice`, compute queue, command pool, and linear sampler.
        pub fn new_headless() -> Result<Self, RhiError> {
            // SAFETY: Dynamically loads the platform Vulkan ICD loader (`vulkan-1.dll` / `libvulkan.so.1`).
            let entry = unsafe { ash::Entry::load() }
                .map_err(|e| RhiError::Backend(format!("ash::Entry::load failed: {e}")))?;

            // SAFETY: Querying supported Vulkan loader instance API version.
            let loader_ver = unsafe { entry.try_enumerate_instance_version() }
                .ok()
                .flatten()
                .unwrap_or(vk::API_VERSION_1_0);
            let requested_api = if loader_ver >= vk::make_api_version(0, 1, 4, 0) {
                vk::make_api_version(0, 1, 4, 0)
            } else if loader_ver >= vk::API_VERSION_1_3 {
                vk::API_VERSION_1_3
            } else {
                return Err(RhiError::Backend(format!(
                    "Vulkan loader version {}.{}.{} < 1.3.0 (SPIR-V 1.6 & Synchronization2 required)",
                    vk::api_version_major(loader_ver),
                    vk::api_version_minor(loader_ver),
                    vk::api_version_patch(loader_ver),
                )));
            };

            let app_info = vk::ApplicationInfo::default()
                .application_name(c"nomos_rhi")
                .application_version(vk::make_api_version(0, 2, 0, 0))
                .engine_name(c"NomosEngine")
                .engine_version(vk::make_api_version(0, 2, 0, 0))
                .api_version(requested_api);
            let inst_info = vk::InstanceCreateInfo::default().application_info(&app_info);
            // SAFETY: Creating a headless Vulkan instance with no WSI extensions.
            let instance = unsafe { entry.create_instance(&inst_info, None) }
                .map_err(|e| vk_err("create_instance", e))?;

            // SAFETY: Enumerating physical devices on valid `instance`.
            let pdevs = match unsafe { instance.enumerate_physical_devices() } {
                Ok(list) => list,
                Err(e) => {
                    // SAFETY: Clean up `instance` before returning error.
                    unsafe { instance.destroy_instance(None) };
                    return Err(vk_err("enumerate_physical_devices", e));
                }
            };

            let best = pdevs
                .into_iter()
                .filter_map(|p| probe_physical_device(&instance, p))
                .max_by_key(|c| c.score);
            let Some(chosen) = best else {
                // SAFETY: Clean up `instance` when no hardware RT Vulkan GPU is present.
                unsafe { instance.destroy_instance(None) };
                return Err(RhiError::Backend(
                    "no Vulkan 1.3/1.4 hardware ray-tracing GPU found (requires VK_KHR_acceleration_structure + VK_KHR_ray_query + synchronization2)".to_owned(),
                ));
            };

            let queue_priorities = [1.0_f32];
            let queue_infos = [vk::DeviceQueueCreateInfo::default()
                .queue_family_index(chosen.compute_queue_family)
                .queue_priorities(&queue_priorities)];
            let mut enabled_exts: Vec<*const c_char> = vec![
                c"VK_KHR_acceleration_structure".as_ptr(),
                c"VK_KHR_ray_query".as_ptr(),
                c"VK_KHR_deferred_host_operations".as_ptr(),
            ];
            if chosen.enable_clas {
                enabled_exts.push(VK_NV_CLUSTER_ACCELERATION_STRUCTURE_EXTENSION_NAME.as_ptr());
            }
            if chosen.enable_mesh_shader {
                enabled_exts.push(c"VK_EXT_mesh_shader".as_ptr());
            }
            if chosen.enable_ser {
                enabled_exts.push(c"VK_KHR_ray_tracing_pipeline".as_ptr());
                enabled_exts.push(c"VK_NV_ray_tracing_invocation_reorder".as_ptr());
            }

            let enabled_f10 = vk::PhysicalDeviceFeatures::default()
                .shader_storage_image_extended_formats(true);
            let mut enabled_f12 = vk::PhysicalDeviceVulkan12Features::default()
                .buffer_device_address(true)
                .descriptor_indexing(chosen.has_descriptor_indexing);
            let mut enabled_f13 = vk::PhysicalDeviceVulkan13Features::default()
                .synchronization2(true)
                .dynamic_rendering(chosen.enable_mesh_shader);
            let mut enabled_as = vk::PhysicalDeviceAccelerationStructureFeaturesKHR::default()
                .acceleration_structure(true);
            let mut enabled_rq = vk::PhysicalDeviceRayQueryFeaturesKHR::default()
                .ray_query(true);
            let mut enabled_clas = VkPhysicalDeviceClusterAccelerationStructureFeaturesNV {
                cluster_acceleration_structure: u32::from(chosen.enable_clas),
                ..Default::default()
            };
            let mut enabled_mesh = vk::PhysicalDeviceMeshShaderFeaturesEXT::default()
                .mesh_shader(chosen.enable_mesh_shader);
            let mut enabled_rt_pipe = vk::PhysicalDeviceRayTracingPipelineFeaturesKHR::default()
                .ray_tracing_pipeline(chosen.enable_ser);
            let mut enabled_ser = VkPhysicalDeviceRayTracingInvocationReorderFeaturesNV {
                ray_tracing_invocation_reorder: u32::from(chosen.enable_ser),
                ..Default::default()
            };

            let mut dev_info = vk::DeviceCreateInfo::default()
                .queue_create_infos(&queue_infos)
                .enabled_extension_names(&enabled_exts)
                .enabled_features(&enabled_f10)
                .push_next(&mut enabled_f12)
                .push_next(&mut enabled_f13)
                .push_next(&mut enabled_as)
                .push_next(&mut enabled_rq);
            if chosen.enable_mesh_shader {
                dev_info = dev_info.push_next(&mut enabled_mesh);
            }
            if chosen.enable_ser {
                dev_info = dev_info.push_next(&mut enabled_rt_pipe);
                enabled_ser.p_next = dev_info.p_next.cast_mut();
                dev_info.p_next = (&mut enabled_ser
                    as *mut VkPhysicalDeviceRayTracingInvocationReorderFeaturesNV)
                    .cast();
            }
            if chosen.enable_clas {
                enabled_clas.p_next = dev_info.p_next.cast_mut();
                dev_info.p_next = (&mut enabled_clas
                    as *mut VkPhysicalDeviceClusterAccelerationStructureFeaturesNV)
                    .cast();
            }

            // SAFETY: All enabled extensions and features were verified on `chosen.pdev`.
            let device = match unsafe { instance.create_device(chosen.pdev, &dev_info, None) } {
                Ok(d) => d,
                Err(e) => {
                    // SAFETY: Clean up `instance` on device creation failure.
                    unsafe { instance.destroy_instance(None) };
                    return Err(vk_err("create_device", e));
                }
            };

            // SAFETY: Queue family index & queue 0 were requested in `queue_infos`.
            let compute_queue = unsafe { device.get_device_queue(chosen.compute_queue_family, 0) };
            let as_loader = acceleration_structure::Device::new(&instance, &device);
            let mut capabilities = chosen.capabilities;
            let clas_loader = if chosen.enable_clas {
                let loaded = ClasDeviceLoader::load(&instance, &device, &chosen.clas_props);
                if loaded.is_none() {
                    capabilities.supports_nv_clas = false;
                }
                loaded
            } else {
                None
            };
            let mesh_loader = chosen
                .enable_mesh_shader
                .then(|| mesh_shader::Device::new(&instance, &device));
            let rt_pipe_loader = chosen
                .enable_ser
                .then(|| ray_tracing_pipeline::Device::new(&instance, &device));
            // SAFETY: Querying physical device memory properties on valid `chosen.pdev`.
            let mem_props = unsafe { instance.get_physical_device_memory_properties(chosen.pdev) };

            let pool_info = vk::CommandPoolCreateInfo::default()
                .queue_family_index(chosen.compute_queue_family)
                .flags(vk::CommandPoolCreateFlags::RESET_COMMAND_BUFFER);
            // SAFETY: Creating command pool for `compute_queue_family`.
            let cmd_pool = match unsafe { device.create_command_pool(&pool_info, None) } {
                Ok(p) => p,
                Err(e) => {
                    unsafe {
                        device.destroy_device(None);
                        instance.destroy_instance(None);
                    }
                    return Err(vk_err("create_command_pool", e));
                }
            };
            let alloc_cb = vk::CommandBufferAllocateInfo::default()
                .command_pool(cmd_pool)
                .level(vk::CommandBufferLevel::PRIMARY)
                .command_buffer_count(1);
            // SAFETY: Allocating 1 primary command buffer from `cmd_pool`.
            let cmd_buf = match unsafe { device.allocate_command_buffers(&alloc_cb) } {
                Ok(mut v) => v.remove(0),
                Err(e) => {
                    unsafe {
                        device.destroy_command_pool(cmd_pool, None);
                        device.destroy_device(None);
                        instance.destroy_instance(None);
                    }
                    return Err(vk_err("allocate_command_buffers", e));
                }
            };
            // SAFETY: Creating unsignaled fence for frame synchronization.
            let fence = match unsafe { device.create_fence(&vk::FenceCreateInfo::default(), None) } {
                Ok(f) => f,
                Err(e) => {
                    unsafe {
                        device.destroy_command_pool(cmd_pool, None);
                        device.destroy_device(None);
                        instance.destroy_instance(None);
                    }
                    return Err(vk_err("create_fence", e));
                }
            };
            let sampler_info = vk::SamplerCreateInfo::default()
                .mag_filter(vk::Filter::LINEAR)
                .min_filter(vk::Filter::LINEAR)
                .mipmap_mode(vk::SamplerMipmapMode::NEAREST)
                .address_mode_u(vk::SamplerAddressMode::REPEAT)
                .address_mode_v(vk::SamplerAddressMode::REPEAT)
                .address_mode_w(vk::SamplerAddressMode::REPEAT);
            // SAFETY: Creating linear repeat sampler for albedo texture sampling.
            let sampler = match unsafe { device.create_sampler(&sampler_info, None) } {
                Ok(s) => s,
                Err(e) => {
                    unsafe {
                        device.destroy_fence(fence, None);
                        device.destroy_command_pool(cmd_pool, None);
                        device.destroy_device(None);
                        instance.destroy_instance(None);
                    }
                    return Err(vk_err("create_sampler", e));
                }
            };
            let timestamp_pool = if chosen.timestamp_valid_bits > 0
                && chosen.timestamp_period_ns.is_finite()
                && chosen.timestamp_period_ns > 0.0
            {
                let qp_info = vk::QueryPoolCreateInfo::default()
                    .query_type(vk::QueryType::TIMESTAMP)
                    .query_count(4);
                // SAFETY: Creating a 4-slot GPU timestamp query pool on valid `device`.
                unsafe { device.create_query_pool(&qp_info, None) }.ok()
            } else {
                None
            };

            Ok(Self {
                _entry: entry,
                instance,
                device,
                as_loader,
                clas_loader,
                mesh_loader,
                rt_pipe_loader,
                rt_pipe_props: chosen.rt_pipe_props,
                compute_queue,
                cmd_pool,
                cmd_buf,
                fence,
                timestamp_pool,
                timestamp_period_ns: chosen.timestamp_period_ns,
                timestamp_valid_bits: chosen.timestamp_valid_bits,
                sampler,
                mem_props,
                scratch_align: chosen.scratch_align,
                capabilities,
                vendor_probe: chosen.vendor_probe,
                pipelines: None,
                frontier_shaders: None,
                mesh_pipelines: None,
                mesh_targets: None,
                ser_pipeline: None,
                cube_blas: None,
                clas_mesh_cache: BTreeMap::new(),
                targets: None,
                bank_cache: None,
                prev_view_proj: None,
                has_history: false,
            })
        }

        pub fn capabilities(&self) -> &VulkanRtCapabilities {
            &self.capabilities
        }

        pub fn device_name(&self) -> &str {
            &self.capabilities.device_name
        }

        /// Queries NVIDIA Streamline DLL/plugin readiness while preserving the built-in Vulkan
        /// temporal compute denoiser as an always-available fallback.
        pub fn streamline_feature_query(&self) -> StreamlineFeatureQuery {
            self.vendor_probe.try_query_streamline_dlss_features()
        }

        /// Explicitly resets temporal accumulation history on the next rendered frame.
        pub fn reset_temporal_history(&mut self) {
            self.has_history = false;
            self.prev_view_proj = None;
        }

        fn ensure_frontier_shaders(&mut self) -> Result<CompiledVulkanFrontierShaders, RhiError> {
            if let Some(s) = &self.frontier_shaders {
                return Ok(s.clone());
            }
            let s = CompiledVulkanFrontierShaders::embedded_default()
                .map_err(|e| RhiError::Validation(e.to_string()))?;
            self.frontier_shaders = Some(s.clone());
            Ok(s)
        }

        fn ensure_mesh_hybrid(&mut self, width: u32, height: u32) -> Result<(), RhiError> {
            let shaders = self.ensure_frontier_shaders()?;
            if self
                .mesh_pipelines
                .as_ref()
                .is_none_or(|p| p.shader_blake3 != shaders.source_blake3)
            {
                if let Some(old) = self.mesh_pipelines.take() {
                    // SAFETY: GPU idle before destroying old mesh hybrid pipelines.
                    unsafe { let _ = self.device.device_wait_idle(); }
                    old.destroy(&self.device);
                }
                self.mesh_pipelines = Some(MeshShaderHybridPipelines::new(&self.device, &shaders)?);
            }
            if self
                .mesh_targets
                .as_ref()
                .is_none_or(|t| t.width != width || t.height != height)
            {
                if let Some(old) = self.mesh_targets.take() {
                    // SAFETY: GPU idle before reallocating G-Buffer attachments.
                    unsafe { let _ = self.device.device_wait_idle(); }
                    old.destroy(&self.device);
                }
                self.mesh_targets = Some(MeshShaderGBufferTargets::new(
                    &self.device,
                    &self.mem_props,
                    width,
                    height,
                )?);
            }
            Ok(())
        }

        fn ensure_ser_pipeline(&mut self) -> Result<(), RhiError> {
            let shaders = self.ensure_frontier_shaders()?;
            if self
                .ser_pipeline
                .as_ref()
                .is_some_and(|p| p.shader_blake3 == shaders.source_blake3)
            {
                return Ok(());
            }
            if let Some(old) = self.ser_pipeline.take() {
                // SAFETY: GPU idle before destroying old SER RT pipeline.
                unsafe { let _ = self.device.device_wait_idle(); }
                old.destroy(&self.device);
            }
            let rt_pipe_loader = self.rt_pipe_loader.as_ref().ok_or_else(|| {
                RhiError::Backend("VK_KHR_ray_tracing_pipeline loader unavailable".to_owned())
            })?;
            let pipe = SerHitObjectPipeline::new(
                &self.device,
                &self.mem_props,
                rt_pipe_loader,
                &self.rt_pipe_props,
                &shaders,
                self.capabilities.supports_nv_clas,
            )?;
            self.ser_pipeline = Some(pipe);
            Ok(())
        }

        fn ensure_clas_mesh_cached(&mut self, vertices: &[VertexData]) -> Result<[u8; 32], RhiError> {
            let key: [u8; 32] = blake3::hash(bytemuck::cast_slice(vertices)).into();
            if self.clas_mesh_cache.contains_key(&key) {
                return Ok(key);
            }
            if self.clas_mesh_cache.len() >= 64 {
                // SAFETY: GPU idle before evicting cached CLAS buffers.
                unsafe { let _ = self.device.device_wait_idle(); }
                let old = core::mem::take(&mut self.clas_mesh_cache);
                for (_, entry) in old {
                    entry.destroy(&self.device);
                }
            }
            let clas = self.clas_loader.as_ref().ok_or_else(|| {
                RhiError::Backend("VK_NV_cluster_acceleration_structure loader unavailable".to_owned())
            })?;
            let built = build_clas_mesh_chunks(
                &self.device,
                &self.mem_props,
                clas,
                self.cmd_buf,
                self.compute_queue,
                self.fence,
                vertices,
            )?;
            self.clas_mesh_cache.insert(key, built);
            Ok(key)
        }

        fn ensure_pipelines(&mut self, shaders: &CompiledVulkanHwRtShaders) -> Result<(), RhiError> {
            if self
                .pipelines
                .as_ref()
                .is_some_and(|p| p.shader_blake3 == shaders.source_blake3)
            {
                return Ok(());
            }
            if let Some(old) = self.pipelines.take() {
                // SAFETY: Wait for GPU idle before destroying old pipelines.
                unsafe { let _ = self.device.device_wait_idle(); }
                old.destroy(&self.device);
            }

            let rt_bindings = [
                make_binding(0, vk::DescriptorType::UNIFORM_BUFFER),
                make_binding(1, vk::DescriptorType::ACCELERATION_STRUCTURE_KHR),
                make_binding(2, vk::DescriptorType::STORAGE_BUFFER),
                make_binding(3, vk::DescriptorType::STORAGE_BUFFER),
                make_binding(4, vk::DescriptorType::SAMPLED_IMAGE),
                make_binding(5, vk::DescriptorType::SAMPLER),
                make_binding(6, vk::DescriptorType::STORAGE_IMAGE),
                make_binding(7, vk::DescriptorType::STORAGE_IMAGE),
                make_binding(8, vk::DescriptorType::STORAGE_IMAGE),
                make_binding(9, vk::DescriptorType::STORAGE_IMAGE),
                make_binding(10, vk::DescriptorType::STORAGE_IMAGE),
                make_binding(11, vk::DescriptorType::STORAGE_IMAGE),
                make_binding(12, vk::DescriptorType::STORAGE_IMAGE),
                make_binding(13, vk::DescriptorType::STORAGE_IMAGE),
                make_binding(14, vk::DescriptorType::STORAGE_IMAGE),
                make_binding(19, vk::DescriptorType::SAMPLED_IMAGE),
                make_binding(20, vk::DescriptorType::SAMPLED_IMAGE),
            ];
            let dn_bindings = [
                make_binding(0, vk::DescriptorType::UNIFORM_BUFFER),
                make_binding(1, vk::DescriptorType::SAMPLED_IMAGE),
                make_binding(2, vk::DescriptorType::SAMPLED_IMAGE),
                make_binding(3, vk::DescriptorType::SAMPLED_IMAGE),
                make_binding(4, vk::DescriptorType::SAMPLED_IMAGE),
                make_binding(5, vk::DescriptorType::SAMPLED_IMAGE),
                make_binding(6, vk::DescriptorType::STORAGE_IMAGE),
            ];
            let tm_bindings = [
                make_binding(0, vk::DescriptorType::UNIFORM_BUFFER),
                make_binding(1, vk::DescriptorType::SAMPLED_IMAGE),
                make_binding(2, vk::DescriptorType::STORAGE_IMAGE),
            ];

            // SAFETY: Creating descriptor set layouts, pipeline layouts, descriptor pool, and sets.
            let (rt_dsl, rt_layout, dn_dsl, dn_layout, tm_dsl, tm_layout) = unsafe {
                let rt_dsl = self
                    .device
                    .create_descriptor_set_layout(
                        &vk::DescriptorSetLayoutCreateInfo::default().bindings(&rt_bindings),
                        None,
                    )
                    .map_err(|e| vk_err("create_dsl(rt)", e))?;
                let rt_layout = self
                    .device
                    .create_pipeline_layout(
                        &vk::PipelineLayoutCreateInfo::default().set_layouts(&[rt_dsl]),
                        None,
                    )
                    .map_err(|e| vk_err("create_pipeline_layout(rt)", e))?;
                let dn_dsl = self
                    .device
                    .create_descriptor_set_layout(
                        &vk::DescriptorSetLayoutCreateInfo::default().bindings(&dn_bindings),
                        None,
                    )
                    .map_err(|e| vk_err("create_dsl(denoise)", e))?;
                let dn_layout = self
                    .device
                    .create_pipeline_layout(
                        &vk::PipelineLayoutCreateInfo::default().set_layouts(&[dn_dsl]),
                        None,
                    )
                    .map_err(|e| vk_err("create_pipeline_layout(denoise)", e))?;
                let tm_dsl = self
                    .device
                    .create_descriptor_set_layout(
                        &vk::DescriptorSetLayoutCreateInfo::default().bindings(&tm_bindings),
                        None,
                    )
                    .map_err(|e| vk_err("create_dsl(tonemap)", e))?;
                let tm_layout = self
                    .device
                    .create_pipeline_layout(
                        &vk::PipelineLayoutCreateInfo::default().set_layouts(&[tm_dsl]),
                        None,
                    )
                    .map_err(|e| vk_err("create_pipeline_layout(tonemap)", e))?;
                (rt_dsl, rt_layout, dn_dsl, dn_layout, tm_dsl, tm_layout)
            };

            let rt_pipe = create_compute_pipeline(&self.device, &shaders.raytrace_spv, rt_layout)?;
            let dn_pipe = create_compute_pipeline(&self.device, &shaders.denoise_spv, dn_layout)?;
            let tm_pipe = create_compute_pipeline(&self.device, &shaders.tonemap_spv, tm_layout)?;

            let pool_sizes = [
                vk::DescriptorPoolSize { ty: vk::DescriptorType::UNIFORM_BUFFER, descriptor_count: 8 },
                vk::DescriptorPoolSize { ty: vk::DescriptorType::ACCELERATION_STRUCTURE_KHR, descriptor_count: 2 },
                vk::DescriptorPoolSize { ty: vk::DescriptorType::STORAGE_BUFFER, descriptor_count: 4 },
                vk::DescriptorPoolSize { ty: vk::DescriptorType::SAMPLED_IMAGE, descriptor_count: 24 },
                vk::DescriptorPoolSize { ty: vk::DescriptorType::SAMPLER, descriptor_count: 2 },
                vk::DescriptorPoolSize { ty: vk::DescriptorType::STORAGE_IMAGE, descriptor_count: 16 },
            ];
            let pool_info = vk::DescriptorPoolCreateInfo::default()
                .max_sets(4)
                .pool_sizes(&pool_sizes);
            // SAFETY: Creating descriptor pool and allocating the 4 persistent descriptor sets.
            let (pool, sets) = unsafe {
                let pool = self
                    .device
                    .create_descriptor_pool(&pool_info, None)
                    .map_err(|e| vk_err("create_descriptor_pool", e))?;
                let set_layouts = [rt_dsl, dn_dsl, tm_dsl, tm_dsl];
                let sets = self
                    .device
                    .allocate_descriptor_sets(
                        &vk::DescriptorSetAllocateInfo::default()
                            .descriptor_pool(pool)
                            .set_layouts(&set_layouts),
                    )
                    .map_err(|e| vk_err("allocate_descriptor_sets", e))?;
                (pool, sets)
            };

            self.pipelines = Some(CachedVkPipelines {
                shader_blake3: shaders.source_blake3.clone(),
                pool,
                rt_dsl,
                rt_layout,
                rt_pipe,
                rt_set: sets[0],
                dn_dsl,
                dn_layout,
                dn_pipe,
                dn_set: sets[1],
                tm_dsl,
                tm_layout,
                tm_pipe,
                tm_set_denoised: sets[2],
                tm_set_noisy: sets[3],
            });
            Ok(())
        }

        fn ensure_targets(&mut self, width: u32, height: u32) -> Result<(), RhiError> {
            if self
                .targets
                .as_ref()
                .is_some_and(|t| t.width == width && t.height == height)
            {
                return Ok(());
            }
            if let Some(old) = self.targets.take() {
                // SAFETY: Ensure GPU is idle before reallocating resolution-dependent targets.
                unsafe { let _ = self.device.device_wait_idle(); }
                old.destroy(&self.device);
            }

            let rw_img = vk::ImageUsageFlags::STORAGE | vk::ImageUsageFlags::SAMPLED;
            let ldr_img = vk::ImageUsageFlags::STORAGE | vk::ImageUsageFlags::TRANSFER_SRC;
            let (d, mp) = (&self.device, &self.mem_props);
            let readback_bytes = (u64::from(width) * u64::from(height) * 4).max(16);
            let rb_mem =
                vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT;

            self.targets = Some(CachedVkTargets {
                width,
                height,
                noisy_radiance: create_image_2d(d, mp, width, height, vk::Format::R16G16B16A16_SFLOAT, rw_img)?,
                depth: create_image_2d(d, mp, width, height, vk::Format::R32_SFLOAT, rw_img)?,
                motion: create_image_2d(d, mp, width, height, vk::Format::R16G16_SFLOAT, rw_img)?,
                diffuse_albedo: create_image_2d(d, mp, width, height, vk::Format::R16G16B16A16_SFLOAT, rw_img)?,
                specular_albedo: create_image_2d(d, mp, width, height, vk::Format::R16G16B16A16_SFLOAT, rw_img)?,
                normal: create_image_2d(d, mp, width, height, vk::Format::R16G16B16A16_SFLOAT, rw_img)?,
                roughness: create_image_2d(d, mp, width, height, vk::Format::R16_SFLOAT, rw_img)?,
                spec_hit_dist: create_image_2d(d, mp, width, height, vk::Format::R16_SFLOAT, rw_img)?,
                reactive: create_image_2d(d, mp, width, height, vk::Format::R8_UNORM, rw_img)?,
                history: [
                    create_image_2d(d, mp, width, height, vk::Format::R16G16B16A16_SFLOAT, rw_img)?,
                    create_image_2d(d, mp, width, height, vk::Format::R16G16B16A16_SFLOAT, rw_img)?,
                ],
                ldr_denoised: create_image_2d(d, mp, width, height, vk::Format::R8G8B8A8_UNORM, ldr_img)?,
                ldr_noisy: create_image_2d(d, mp, width, height, vk::Format::R8G8B8A8_UNORM, ldr_img)?,
                readback_denoised: create_buffer(d, mp, readback_bytes, vk::BufferUsageFlags::TRANSFER_DST, rb_mem)?,
                readback_noisy: create_buffer(d, mp, readback_bytes, vk::BufferUsageFlags::TRANSFER_DST, rb_mem)?,
                history_write_idx: 0,
            });
            self.has_history = false;
            self.prev_view_proj = None;
            Ok(())
        }

        fn record_triangle_blas_build(
            &self,
            cmd: vk::CommandBuffer,
            vertex_buf: &GpuBuffer,
            vertex_count: u32,
        ) -> Result<(BuiltAccelStruct, GpuBuffer), RhiError> {
            let tri_count = (vertex_count / 3).max(1);
            let triangles = vk::AccelerationStructureGeometryTrianglesDataKHR::default()
                .vertex_format(vk::Format::R32G32B32_SFLOAT)
                .vertex_data(vk::DeviceOrHostAddressConstKHR {
                    device_address: vertex_buf.device_address,
                })
                .vertex_stride(size_of::<VertexData>() as vk::DeviceSize)
                .max_vertex(vertex_count.saturating_sub(1))
                .index_type(vk::IndexType::NONE_KHR);
            let geom = [vk::AccelerationStructureGeometryKHR::default()
                .geometry_type(vk::GeometryTypeKHR::TRIANGLES)
                .flags(vk::GeometryFlagsKHR::OPAQUE)
                .geometry(vk::AccelerationStructureGeometryDataKHR { triangles })];
            let mut build_info = vk::AccelerationStructureBuildGeometryInfoKHR::default()
                .ty(vk::AccelerationStructureTypeKHR::BOTTOM_LEVEL)
                .flags(vk::BuildAccelerationStructureFlagsKHR::PREFER_FAST_TRACE)
                .mode(vk::BuildAccelerationStructureModeKHR::BUILD)
                .geometries(&geom);
            let mut sizes = vk::AccelerationStructureBuildSizesInfoKHR::default();
            // SAFETY: Querying BLAS & scratch buffer sizes for valid triangle geometry.
            unsafe {
                self.as_loader.get_acceleration_structure_build_sizes(
                    vk::AccelerationStructureBuildTypeKHR::DEVICE,
                    &build_info,
                    &[tri_count],
                    &mut sizes,
                );
            }

            let storage = create_buffer(
                &self.device,
                &self.mem_props,
                sizes.acceleration_structure_size.max(256),
                vk::BufferUsageFlags::ACCELERATION_STRUCTURE_STORAGE_KHR
                    | vk::BufferUsageFlags::SHADER_DEVICE_ADDRESS,
                vk::MemoryPropertyFlags::DEVICE_LOCAL,
            )?;
            let create_info = vk::AccelerationStructureCreateInfoKHR::default()
                .buffer(storage.buffer)
                .offset(0)
                .size(sizes.acceleration_structure_size.max(256))
                .ty(vk::AccelerationStructureTypeKHR::BOTTOM_LEVEL);
            // SAFETY: Creating BLAS backed by `storage.buffer`.
            let handle = match unsafe {
                self.as_loader.create_acceleration_structure(&create_info, None)
            } {
                Ok(h) => h,
                Err(e) => {
                    storage.destroy(&self.device);
                    return Err(vk_err("create_acceleration_structure(BLAS)", e));
                }
            };
            let scratch = match create_buffer(
                &self.device,
                &self.mem_props,
                sizes.build_scratch_size.max(256) + self.scratch_align,
                vk::BufferUsageFlags::STORAGE_BUFFER | vk::BufferUsageFlags::SHADER_DEVICE_ADDRESS,
                vk::MemoryPropertyFlags::DEVICE_LOCAL,
            ) {
                Ok(b) => b,
                Err(err) => {
                    // SAFETY: Cleaning up BLAS on scratch allocation error.
                    unsafe { self.as_loader.destroy_acceleration_structure(handle, None) };
                    storage.destroy(&self.device);
                    return Err(err);
                }
            };
            let scratch_addr = align_up(scratch.device_address, self.scratch_align);
            build_info = build_info
                .dst_acceleration_structure(handle)
                .scratch_data(vk::DeviceOrHostAddressKHR {
                    device_address: scratch_addr,
                });
            let range = [vk::AccelerationStructureBuildRangeInfoKHR::default()
                .primitive_count(tri_count)];
            let ranges: [&[vk::AccelerationStructureBuildRangeInfoKHR]; 1] = [&range];
            // SAFETY: Recording BLAS build on active command buffer with aligned scratch address.
            unsafe {
                self.as_loader
                    .cmd_build_acceleration_structures(cmd, &[build_info], &ranges);
            }
            let addr_info = vk::AccelerationStructureDeviceAddressInfoKHR::default()
                .acceleration_structure(handle);
            // SAFETY: Querying GPU address of valid BLAS handle.
            let device_address =
                unsafe { self.as_loader.get_acceleration_structure_device_address(&addr_info) };

            Ok((
                BuiltAccelStruct {
                    handle,
                    storage,
                    device_address,
                },
                scratch,
            ))
        }

        fn ensure_material_bank_cached(&mut self, bank: &PbrMaterialBank) -> Result<(), RhiError> {
            if self
                .bank_cache
                .as_ref()
                .is_some_and(|c| c.blake3 == bank.content_blake3)
            {
                return Ok(());
            }
            if let Some(old) = self.bank_cache.take() {
                // SAFETY: Ensure no in-flight GPU work reads previous texture arrays.
                unsafe { let _ = self.device.device_wait_idle(); }
                old.destroy(&self.device);
            }
            let sz = bank.tex_size.max(1);
            let layers = bank.layer_count.max(1);
            let usage = vk::ImageUsageFlags::TRANSFER_DST | vk::ImageUsageFlags::SAMPLED;
            let mut albedo = create_image_2d_array(&self.device, &self.mem_props, sz, sz, layers, vk::Format::R8G8B8A8_UNORM, usage)?;
            let mut normal = create_image_2d_array(&self.device, &self.mem_props, sz, sz, layers, vk::Format::R8G8B8A8_UNORM, usage)?;
            let mut orm = create_image_2d_array(&self.device, &self.mem_props, sz, sz, layers, vk::Format::R8G8B8A8_UNORM, usage)?;

            let staging_alb = create_host_buffer_with_bytes(&self.device, &self.mem_props, &bank.albedo_layers_rgba8, vk::BufferUsageFlags::TRANSFER_SRC)?;
            let staging_nrm = create_host_buffer_with_bytes(&self.device, &self.mem_props, &bank.normal_layers_rgba8, vk::BufferUsageFlags::TRANSFER_SRC)?;
            let staging_orm = create_host_buffer_with_bytes(&self.device, &self.mem_props, &bank.orm_layers_rgba8, vk::BufferUsageFlags::TRANSFER_SRC)?;

            // SAFETY: One-shot upload command buffer transitioning all 3 texture arrays into SHADER_READ_ONLY_OPTIMAL.
            unsafe {
                self.device.reset_command_buffer(self.cmd_buf, vk::CommandBufferResetFlags::empty()).map_err(|e| vk_err("reset_cmd(bank)", e))?;
                self.device.begin_command_buffer(
                    self.cmd_buf,
                    &vk::CommandBufferBeginInfo::default().flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT),
                ).map_err(|e| vk_err("begin_cmd(bank)", e))?;
            }
            let to_dst = [
                make_img_array_barrier(&mut albedo, layers, vk::ImageLayout::TRANSFER_DST_OPTIMAL, vk::PipelineStageFlags2::TOP_OF_PIPE, vk::AccessFlags2::NONE, vk::PipelineStageFlags2::TRANSFER, vk::AccessFlags2::TRANSFER_WRITE),
                make_img_array_barrier(&mut normal, layers, vk::ImageLayout::TRANSFER_DST_OPTIMAL, vk::PipelineStageFlags2::TOP_OF_PIPE, vk::AccessFlags2::NONE, vk::PipelineStageFlags2::TRANSFER, vk::AccessFlags2::TRANSFER_WRITE),
                make_img_array_barrier(&mut orm, layers, vk::ImageLayout::TRANSFER_DST_OPTIMAL, vk::PipelineStageFlags2::TOP_OF_PIPE, vk::AccessFlags2::NONE, vk::PipelineStageFlags2::TRANSFER, vk::AccessFlags2::TRANSFER_WRITE),
            ];
            cmd_img_barriers2(&self.device, self.cmd_buf, &to_dst);
            let copy_region = [vk::BufferImageCopy::default()
                .image_subresource(vk::ImageSubresourceLayers {
                    aspect_mask: vk::ImageAspectFlags::COLOR,
                    mip_level: 0,
                    base_array_layer: 0,
                    layer_count: layers,
                })
                .image_extent(vk::Extent3D { width: sz, height: sz, depth: 1 })];
            // SAFETY: All 3 staging buffers contain `sz * sz * layers * 4` tightly packed RGBA8 bytes.
            unsafe {
                self.device.cmd_copy_buffer_to_image(self.cmd_buf, staging_alb.buffer, albedo.image, vk::ImageLayout::TRANSFER_DST_OPTIMAL, &copy_region);
                self.device.cmd_copy_buffer_to_image(self.cmd_buf, staging_nrm.buffer, normal.image, vk::ImageLayout::TRANSFER_DST_OPTIMAL, &copy_region);
                self.device.cmd_copy_buffer_to_image(self.cmd_buf, staging_orm.buffer, orm.image, vk::ImageLayout::TRANSFER_DST_OPTIMAL, &copy_region);
            }
            let dst_stage = vk::PipelineStageFlags2::COMPUTE_SHADER
                | vk::PipelineStageFlags2::FRAGMENT_SHADER
                | if self.rt_pipe_loader.is_some() {
                    vk::PipelineStageFlags2::RAY_TRACING_SHADER_KHR
                } else {
                    vk::PipelineStageFlags2::NONE
                };
            let to_ro = [
                make_img_array_barrier(&mut albedo, layers, vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL, vk::PipelineStageFlags2::TRANSFER, vk::AccessFlags2::TRANSFER_WRITE, dst_stage, vk::AccessFlags2::SHADER_SAMPLED_READ),
                make_img_array_barrier(&mut normal, layers, vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL, vk::PipelineStageFlags2::TRANSFER, vk::AccessFlags2::TRANSFER_WRITE, dst_stage, vk::AccessFlags2::SHADER_SAMPLED_READ),
                make_img_array_barrier(&mut orm, layers, vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL, vk::PipelineStageFlags2::TRANSFER, vk::AccessFlags2::TRANSFER_WRITE, dst_stage, vk::AccessFlags2::SHADER_SAMPLED_READ),
            ];
            cmd_img_barriers2(&self.device, self.cmd_buf, &to_ro);
            // SAFETY: Ending command buffer, submitting, and waiting until staging buffers can be freed.
            let res: Result<(), RhiError> = unsafe {
                self.device.end_command_buffer(self.cmd_buf).map_err(|e| vk_err("end_cmd(bank)", e))?;
                self.device.reset_fences(&[self.fence]).map_err(|e| vk_err("reset_fences(bank)", e))?;
                let cbs = [self.cmd_buf];
                let submit = [vk::SubmitInfo::default().command_buffers(&cbs)];
                self.device.queue_submit(self.compute_queue, &submit, self.fence).map_err(|e| vk_err("queue_submit(bank)", e))?;
                self.device.wait_for_fences(&[self.fence], true, u64::MAX).map_err(|e| vk_err("wait_for_fences(bank)", e))
            };
            staging_orm.destroy(&self.device);
            staging_nrm.destroy(&self.device);
            staging_alb.destroy(&self.device);
            if let Err(err) = res {
                orm.destroy(&self.device);
                normal.destroy(&self.device);
                albedo.destroy(&self.device);
                return Err(err);
            }
            self.bank_cache = Some(CachedVkMaterialBank {
                blake3: bank.content_blake3,
                albedo,
                normal,
                orm,
            });
            Ok(())
        }

        fn ensure_cube_blas(&mut self) -> Result<vk::DeviceAddress, RhiError> {
            if let Some((blas, _)) = &self.cube_blas {
                return Ok(blas.device_address);
            }
            let verts = unit_cube_vertices();
            let vbuf = create_host_buffer_with_bytes(
                &self.device,
                &self.mem_props,
                bytemuck::cast_slice(&verts),
                vk::BufferUsageFlags::ACCELERATION_STRUCTURE_BUILD_INPUT_READ_ONLY_KHR
                    | vk::BufferUsageFlags::SHADER_DEVICE_ADDRESS,
            )?;

            // SAFETY: Recording one-shot unit-cube BLAS build and waiting on fence.
            unsafe {
                self.device
                    .reset_command_buffer(self.cmd_buf, vk::CommandBufferResetFlags::empty())
                    .map_err(|e| vk_err("reset_command_buffer(cube_blas)", e))?;
                self.device
                    .begin_command_buffer(
                        self.cmd_buf,
                        &vk::CommandBufferBeginInfo::default()
                            .flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT),
                    )
                    .map_err(|e| vk_err("begin_command_buffer(cube_blas)", e))?;
            }
            let (blas, scratch) =
                self.record_triangle_blas_build(self.cmd_buf, &vbuf, UNIT_CUBE_VERTEX_COUNT)?;
            cmd_mem_barrier2(
                &self.device,
                self.cmd_buf,
                vk::PipelineStageFlags2::ACCELERATION_STRUCTURE_BUILD_KHR,
                vk::AccessFlags2::ACCELERATION_STRUCTURE_WRITE_KHR,
                vk::PipelineStageFlags2::ACCELERATION_STRUCTURE_BUILD_KHR,
                vk::AccessFlags2::ACCELERATION_STRUCTURE_READ_KHR,
            );
            // SAFETY: Ending command buffer, submitting, and waiting until BLAS build completes.
            unsafe {
                self.device
                    .end_command_buffer(self.cmd_buf)
                    .map_err(|e| vk_err("end_command_buffer(cube_blas)", e))?;
                self.device
                    .reset_fences(&[self.fence])
                    .map_err(|e| vk_err("reset_fences(cube_blas)", e))?;
                let cbs = [self.cmd_buf];
                let submit = [vk::SubmitInfo::default().command_buffers(&cbs)];
                self.device
                    .queue_submit(self.compute_queue, &submit, self.fence)
                    .map_err(|e| vk_err("queue_submit(cube_blas)", e))?;
                self.device
                    .wait_for_fences(&[self.fence], true, u64::MAX)
                    .map_err(|e| vk_err("wait_for_fences(cube_blas)", e))?;
            }
            scratch.destroy(&self.device);
            let addr = blas.device_address;
            self.cube_blas = Some((blas, vbuf));
            Ok(addr)
        }

        /// Renders `snapshot` on real Vulkan 1.4 hardware RT cores using the requested
        /// [`VulkanRtPipelineMode`] (`StandardRayQuery`, `NvClasRayQuery`, `MeshShaderHybrid`,
        /// `MeshShaderClasHybrid`, or `NvSerHitObject`), denoises via the native ping-pong
        /// temporal + 5×5 edge-stopping compute denoiser (`cs_vk_temporal_denoise`),
        /// tonemaps to `RGBA8` (`cs_tonemap_to_rgba8`), and reads back RGBA8 pixels & telemetry.
        pub fn render_scene(
            &mut self,
            shaders: &CompiledVulkanHwRtShaders,
            snapshot: &SceneRenderSnapshot,
            config: &VulkanRtFrameConfig,
        ) -> Result<VulkanRtRenderedFrame, RhiError> {
            let (width, height) = (snapshot.width.max(1), snapshot.height.max(1));
            let active_mode = config.pipeline_mode.resolve_for_capabilities(&self.capabilities);
            let use_clas = matches!(
                active_mode,
                VulkanRtPipelineMode::NvClasRayQuery
                    | VulkanRtPipelineMode::MeshShaderClasHybrid
                    | VulkanRtPipelineMode::NvSerClasHitObject
            );
            let use_mesh = matches!(
                active_mode,
                VulkanRtPipelineMode::MeshShaderHybrid | VulkanRtPipelineMode::MeshShaderClasHybrid
            );
            let use_ser = matches!(
                active_mode,
                VulkanRtPipelineMode::NvSerHitObject | VulkanRtPipelineMode::NvSerClasHitObject
            );

            self.ensure_pipelines(shaders)?;
            let cube_verts = unit_cube_vertices();
            let cube_blas_addr = if !use_clas {
                self.ensure_cube_blas()?
            } else {
                0
            };
            if use_mesh {
                self.ensure_mesh_hybrid(width, height)?;
            }
            if use_ser {
                self.ensure_ser_pipeline()?;
            }
            self.ensure_targets(width, height)?;
            self.ensure_material_bank_cached(&snapshot.material_bank)?;

            // Combine snapshot vertices + deduplicated resident_draws so Vulkan RT renders static GLBs too.
            let mut combined_verts: Vec<VertexData> = if snapshot.vertices.is_empty() {
                cube_verts.clone()
            } else {
                snapshot.vertices.clone()
            };
            let mut res_vert_ranges: BTreeMap<[u8; 32], (u32, u32)> = BTreeMap::new();
            let mut combined_custom_draws: Vec<crate::scene_renderer::CustomDrawItem> =
                snapshot.custom_draws.clone();
            for rd in &snapshot.resident_draws {
                let vcount = ((rd.vertices.len() / 3) * 3) as u32;
                if vcount == 0 {
                    continue;
                }
                let (vertex_start, vertex_count) =
                    *res_vert_ranges.entry(rd.mesh_key).or_insert_with(|| {
                        let start = combined_verts.len() as u32;
                        combined_verts.extend_from_slice(&rd.vertices[..vcount as usize]);
                        (start, vcount)
                    });
                combined_custom_draws.push(crate::scene_renderer::CustomDrawItem {
                    uniforms: rd.uniforms,
                    vertex_start,
                    vertex_count,
                });
            }
            let vert_slice: &[VertexData] = &combined_verts;
            let vertex_buf = create_host_buffer_with_bytes(
                &self.device,
                &self.mem_props,
                bytemuck::cast_slice(vert_slice),
                vk::BufferUsageFlags::STORAGE_BUFFER,
            )?;

            let (bank_albedo_view, bank_normal_view, bank_orm_view) = {
                let bank = self.bank_cache.as_ref().expect("material bank cached");
                (bank.albedo.view, bank.normal.view, bank.orm.view)
            };

            // Collect unique custom/resident mesh BLAS vertex ranges deterministically (BTreeMap, no HashMap).
            let mut custom_blas_map: BTreeMap<(u32, u32), usize> = BTreeMap::new();
            let mut custom_ranges: Vec<(u32, u32)> = Vec::new();
            for cd in &combined_custom_draws {
                let vcount = (cd.vertex_count / 3) * 3;
                let end = cd.vertex_start.saturating_add(vcount) as usize;
                if vcount > 0 && end <= vert_slice.len() {
                    let key = (cd.vertex_start, vcount);
                    if let Entry::Vacant(e) = custom_blas_map.entry(key) {
                        e.insert(1 + custom_ranges.len());
                        custom_ranges.push(key);
                    }
                }
            }

            // Pre-build & cache CLAS Triangle Clusters + Multi-Cluster BLASes BEFORE opening frame cmd_buf.
            let mut clas_mesh_chunks: Vec<Vec<(u32, u32, u32, vk::DeviceAddress)>> = Vec::new();
            let mut clas_cluster_count = 0_u32;
            if use_clas {
                let cube_key = self.ensure_clas_mesh_cached(&cube_verts)?;
                let cube_entry = &self.clas_mesh_cache[&cube_key];
                clas_cluster_count = clas_cluster_count.saturating_add(cube_entry.cluster_count);
                clas_mesh_chunks.push(
                    cube_entry
                        .chunks
                        .iter()
                        .map(|c| {
                            (
                                c.vertex_start_offset,
                                c.vertex_count,
                                c.cluster_tri_stride,
                                c.blas_device_address,
                            )
                        })
                        .collect(),
                );
                for &(vstart, vcount) in &custom_ranges {
                    let slice = &vert_slice[vstart as usize..(vstart + vcount) as usize];
                    let key = self.ensure_clas_mesh_cached(slice)?;
                    let entry = &self.clas_mesh_cache[&key];
                    clas_cluster_count = clas_cluster_count.saturating_add(entry.cluster_count);
                    clas_mesh_chunks.push(
                        entry
                            .chunks
                            .iter()
                            .map(|c| {
                                (
                                    c.vertex_start_offset,
                                    c.vertex_count,
                                    c.cluster_tri_stride,
                                    c.blas_device_address,
                                )
                            })
                            .collect(),
                    );
                }
            }

            // Begin frame command buffer recording.
            // SAFETY: Previous frame completed via `wait_for_fences`; safe to reset & record.
            unsafe {
                self.device
                    .reset_command_buffer(self.cmd_buf, vk::CommandBufferResetFlags::empty())
                    .map_err(|e| vk_err("reset_command_buffer", e))?;
                self.device
                    .begin_command_buffer(
                        self.cmd_buf,
                        &vk::CommandBufferBeginInfo::default()
                            .flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT),
                    )
                    .map_err(|e| vk_err("begin_command_buffer", e))?;
                if let Some(qp) = self.timestamp_pool {
                    self.device.cmd_reset_query_pool(self.cmd_buf, qp, 0, 4);
                }
            }

            // Build per-frame custom standard BLASes when not using CLAS.
            let mut blas_addrs = vec![cube_blas_addr];
            let mut temp_blases: Vec<BuiltAccelStruct> = Vec::with_capacity(custom_ranges.len());
            let mut temp_bufs: Vec<GpuBuffer> = Vec::new();
            if !use_clas {
                for &(vstart, vcount) in &custom_ranges {
                    let slice = &vert_slice[vstart as usize..(vstart + vcount) as usize];
                    let sub_vbuf = create_host_buffer_with_bytes(
                        &self.device,
                        &self.mem_props,
                        bytemuck::cast_slice(slice),
                        vk::BufferUsageFlags::ACCELERATION_STRUCTURE_BUILD_INPUT_READ_ONLY_KHR
                            | vk::BufferUsageFlags::SHADER_DEVICE_ADDRESS,
                    )?;
                    let (blas, scratch) =
                        self.record_triangle_blas_build(self.cmd_buf, &sub_vbuf, vcount)?;
                    blas_addrs.push(blas.device_address);
                    temp_blases.push(blas);
                    temp_bufs.push(sub_vbuf);
                    temp_bufs.push(scratch);
                }
                if !temp_blases.is_empty() {
                    cmd_mem_barrier2(
                        &self.device,
                        self.cmd_buf,
                        vk::PipelineStageFlags2::ACCELERATION_STRUCTURE_BUILD_KHR,
                        vk::AccessFlags2::ACCELERATION_STRUCTURE_WRITE_KHR,
                        vk::PipelineStageFlags2::ACCELERATION_STRUCTURE_BUILD_KHR,
                        vk::AccessFlags2::ACCELERATION_STRUCTURE_READ_KHR,
                    );
                }
            }

            // Build per-frame hardware TLAS with exact row-major 3x4 transforms & 8-bit visibility masks.
            let std_mask = GeometryVisibilityMask::STANDARD_OPAQUE.0;
            let inst_flags = (vk::GeometryInstanceFlagsKHR::TRIANGLE_FACING_CULL_DISABLE
                | vk::GeometryInstanceFlagsKHR::FORCE_OPAQUE)
                .as_raw() as u8;
            let cap = (snapshot.draws.len()
                + combined_custom_draws.len()
                + config.cutaway_roof_boxes.len()
                + 1)
                * if use_clas { 2 } else { 1 };
            let mut vk_instances: Vec<vk::AccelerationStructureInstanceKHR> =
                Vec::with_capacity(cap);
            let mut gpu_instances: Vec<RtInstanceData> = Vec::with_capacity(cap);
            let mut real_instance_count = 0_u32;

            let mut push_inst = |model: [[f32; 4]; 4],
                                 base_color: [f32; 4],
                                 mr_mat: [f32; 4],
                                 mask: u8,
                                 blas_addr: vk::DeviceAddress,
                                 meta: [u32; 4]| {
                let idx_24 = vk_instances.len() as u32;
                vk_instances.push(vk::AccelerationStructureInstanceKHR {
                    transform: vk::TransformMatrixKHR {
                        matrix: mat4_cols_to_vk_transform_3x4(model),
                    },
                    instance_custom_index_and_mask: vk::Packed24_8::new(idx_24, mask),
                    instance_shader_binding_table_record_offset_and_flags: vk::Packed24_8::new(
                        0, inst_flags,
                    ),
                    acceleration_structure_reference: vk::AccelerationStructureReferenceKHR {
                        device_handle: blas_addr,
                    },
                });
                gpu_instances.push(RtInstanceData {
                    model,
                    base_color,
                    metallic_roughness_mat_id: mr_mat,
                    mesh_meta: meta,
                });
            };

            if use_clas {
                let cube_chunks = &clas_mesh_chunks[0];
                for d in &snapshot.draws {
                    for &(voff, vcount, tri_stride, addr) in cube_chunks {
                        push_inst(
                            d.uniforms.model,
                            d.uniforms.base_color,
                            d.uniforms.metallic_roughness_mat_id,
                            std_mask,
                            addr,
                            [voff, vcount, u32::from(std_mask), tri_stride],
                        );
                    }
                    real_instance_count += 1;
                }
                for cd in &combined_custom_draws {
                    let vcount = (cd.vertex_count / 3) * 3;
                    if let Some(&bidx) = custom_blas_map.get(&(cd.vertex_start, vcount)) {
                        let mr = cd.uniforms.metallic_roughness_mat_id;
                        let mask = if (mr[3] - 11.0).abs() < 0.5 && mr[2] == 0.0 {
                            GeometryVisibilityMask::PRIMARY_VISIBLE.0
                        } else {
                            std_mask
                        };
                        for &(voff, chunk_vc, tri_stride, addr) in &clas_mesh_chunks[bidx] {
                            push_inst(
                                cd.uniforms.model,
                                cd.uniforms.base_color,
                                mr,
                                mask,
                                addr,
                                [cd.vertex_start + voff, chunk_vc, u32::from(mask), tri_stride],
                            );
                        }
                        real_instance_count += 1;
                    }
                }
                for roof in &config.cutaway_roof_boxes {
                    let mask = roof.visibility_mask.0;
                    for &(voff, vcount, tri_stride, addr) in cube_chunks {
                        push_inst(
                            roof.model,
                            roof.base_color,
                            [0.0, 0.85, 0.5, 11.0],
                            mask,
                            addr,
                            [voff, vcount, u32::from(mask), tri_stride],
                        );
                    }
                    real_instance_count += 1;
                }
                if real_instance_count == 0 {
                    let (voff, vcount, tri_stride, addr) = cube_chunks[0];
                    push_inst(
                        Mat4::IDENTITY.to_cols_array_2d(),
                        [0.0; 4],
                        [0.0, 1.0, 0.0, 0.0],
                        0,
                        addr,
                        [voff, vcount, 0, tri_stride],
                    );
                }
            } else {
                for d in &snapshot.draws {
                    push_inst(
                        d.uniforms.model,
                        d.uniforms.base_color,
                        d.uniforms.metallic_roughness_mat_id,
                        std_mask,
                        blas_addrs[0],
                        [0, UNIT_CUBE_VERTEX_COUNT, u32::from(std_mask), 0],
                    );
                    real_instance_count += 1;
                }
                for cd in &combined_custom_draws {
                    let vcount = (cd.vertex_count / 3) * 3;
                    if let Some(&bidx) = custom_blas_map.get(&(cd.vertex_start, vcount)) {
                        let mr = cd.uniforms.metallic_roughness_mat_id;
                        let mask = if (mr[3] - 11.0).abs() < 0.5 && mr[2] == 0.0 {
                            GeometryVisibilityMask::PRIMARY_VISIBLE.0
                        } else {
                            std_mask
                        };
                        push_inst(
                            cd.uniforms.model,
                            cd.uniforms.base_color,
                            mr,
                            mask,
                            blas_addrs[bidx],
                            [cd.vertex_start, vcount, u32::from(mask), 0],
                        );
                        real_instance_count += 1;
                    }
                }
                for roof in &config.cutaway_roof_boxes {
                    let mask = roof.visibility_mask.0;
                    push_inst(
                        roof.model,
                        roof.base_color,
                        [0.0, 0.85, 0.5, 11.0],
                        mask,
                        blas_addrs[0],
                        [0, UNIT_CUBE_VERTEX_COUNT, u32::from(mask), 0],
                    );
                    real_instance_count += 1;
                }
                if real_instance_count == 0 {
                    push_inst(
                        Mat4::IDENTITY.to_cols_array_2d(),
                        [0.0; 4],
                        [0.0, 1.0, 0.0, 0.0],
                        0,
                        blas_addrs[0],
                        [0, UNIT_CUBE_VERTEX_COUNT, 0, 0],
                    );
                }
            }
            let reported_blas_count = if use_clas {
                clas_mesh_chunks.len() as u32
            } else {
                blas_addrs.len() as u32
            };
            let reported_tlas_instances = vk_instances.len() as u32;

            // SAFETY: `vk::AccelerationStructureInstanceKHR` is a `#[repr(C)]` plain 64-byte struct.
            let vk_inst_bytes: &[u8] = unsafe {
                core::slice::from_raw_parts(
                    vk_instances.as_ptr().cast::<u8>(),
                    core::mem::size_of_val(vk_instances.as_slice()),
                )
            };
            let tlas_inst_buf = create_host_buffer_with_bytes(
                &self.device,
                &self.mem_props,
                vk_inst_bytes,
                vk::BufferUsageFlags::ACCELERATION_STRUCTURE_BUILD_INPUT_READ_ONLY_KHR
                    | vk::BufferUsageFlags::SHADER_DEVICE_ADDRESS,
            )?;
            let gpu_inst_buf = create_host_buffer_with_bytes(
                &self.device,
                &self.mem_props,
                bytemuck::cast_slice(&gpu_instances),
                vk::BufferUsageFlags::STORAGE_BUFFER,
            )?;

            let tlas_instances = vk::AccelerationStructureGeometryInstancesDataKHR::default()
                .array_of_pointers(false)
                .data(vk::DeviceOrHostAddressConstKHR {
                    device_address: tlas_inst_buf.device_address,
                });
            let tlas_geom = [vk::AccelerationStructureGeometryKHR::default()
                .geometry_type(vk::GeometryTypeKHR::INSTANCES)
                .flags(vk::GeometryFlagsKHR::OPAQUE)
                .geometry(vk::AccelerationStructureGeometryDataKHR {
                    instances: tlas_instances,
                })];
            let mut tlas_build_info = vk::AccelerationStructureBuildGeometryInfoKHR::default()
                .ty(vk::AccelerationStructureTypeKHR::TOP_LEVEL)
                .flags(vk::BuildAccelerationStructureFlagsKHR::PREFER_FAST_TRACE)
                .mode(vk::BuildAccelerationStructureModeKHR::BUILD)
                .geometries(&tlas_geom);
            let mut tlas_sizes = vk::AccelerationStructureBuildSizesInfoKHR::default();
            // SAFETY: Querying TLAS build sizes for `vk_instances.len()` instances.
            unsafe {
                self.as_loader.get_acceleration_structure_build_sizes(
                    vk::AccelerationStructureBuildTypeKHR::DEVICE,
                    &tlas_build_info,
                    &[vk_instances.len() as u32],
                    &mut tlas_sizes,
                );
            }
            let tlas_storage = create_buffer(
                &self.device,
                &self.mem_props,
                tlas_sizes.acceleration_structure_size.max(256),
                vk::BufferUsageFlags::ACCELERATION_STRUCTURE_STORAGE_KHR
                    | vk::BufferUsageFlags::SHADER_DEVICE_ADDRESS,
                vk::MemoryPropertyFlags::DEVICE_LOCAL,
            )?;
            let tlas_create = vk::AccelerationStructureCreateInfoKHR::default()
                .buffer(tlas_storage.buffer)
                .offset(0)
                .size(tlas_sizes.acceleration_structure_size.max(256))
                .ty(vk::AccelerationStructureTypeKHR::TOP_LEVEL);
            // SAFETY: Creating per-frame TLAS backed by `tlas_storage`.
            let tlas_handle = match unsafe {
                self.as_loader.create_acceleration_structure(&tlas_create, None)
            } {
                Ok(h) => h,
                Err(e) => {
                    tlas_storage.destroy(&self.device);
                    return Err(vk_err("create_acceleration_structure(TLAS)", e));
                }
            };
            let tlas = BuiltAccelStruct {
                handle: tlas_handle,
                storage: tlas_storage,
                device_address: 0,
            };
            let tlas_scratch = create_buffer(
                &self.device,
                &self.mem_props,
                tlas_sizes.build_scratch_size.max(256) + self.scratch_align,
                vk::BufferUsageFlags::STORAGE_BUFFER | vk::BufferUsageFlags::SHADER_DEVICE_ADDRESS,
                vk::MemoryPropertyFlags::DEVICE_LOCAL,
            )?;
            tlas_build_info = tlas_build_info
                .dst_acceleration_structure(tlas.handle)
                .scratch_data(vk::DeviceOrHostAddressKHR {
                    device_address: align_up(tlas_scratch.device_address, self.scratch_align),
                });
            let tlas_range = [vk::AccelerationStructureBuildRangeInfoKHR::default()
                .primitive_count(vk_instances.len() as u32)];
            let tlas_ranges: [&[vk::AccelerationStructureBuildRangeInfoKHR]; 1] = [&tlas_range];
            if let Some(qp) = self.timestamp_pool {
                // SAFETY: `qp` was reset at frame start; slot 0 marks pre-TLAS build.
                unsafe {
                    self.device.cmd_write_timestamp2(
                        self.cmd_buf,
                        vk::PipelineStageFlags2::ALL_COMMANDS,
                        qp,
                        0,
                    );
                }
            }
            // SAFETY: Recording TLAS build on active command buffer.
            unsafe {
                self.as_loader.cmd_build_acceleration_structures(
                    self.cmd_buf,
                    &[tlas_build_info],
                    &tlas_ranges,
                );
            }
            let tlas_dst_stage = if use_ser {
                vk::PipelineStageFlags2::RAY_TRACING_SHADER_KHR
            } else {
                vk::PipelineStageFlags2::COMPUTE_SHADER
            };
            cmd_mem_barrier2(
                &self.device,
                self.cmd_buf,
                vk::PipelineStageFlags2::ACCELERATION_STRUCTURE_BUILD_KHR,
                vk::AccessFlags2::ACCELERATION_STRUCTURE_WRITE_KHR,
                tlas_dst_stage,
                vk::AccessFlags2::ACCELERATION_STRUCTURE_READ_KHR,
            );

            // Upload optional meshlet descriptor buffer for `VK_EXT_mesh_shader` G-Buffer pass.
            let mut meshlet_draw_count = 0_u32;
            let meshlet_buf = if use_mesh {
                let ranges: Vec<(u32, u32, u32)> = gpu_instances
                    .iter()
                    .map(|g| (g.mesh_meta[0], g.mesh_meta[1], g.mesh_meta[2]))
                    .collect();
                let descs = build_meshlet_draw_descs(&ranges);
                meshlet_draw_count = descs.len() as u32;
                Some(create_host_buffer_with_bytes(
                    &self.device,
                    &self.mem_props,
                    bytemuck::cast_slice(&descs),
                    vk::BufferUsageFlags::STORAGE_BUFFER,
                )?)
            } else {
                None
            };

            // Upload per-frame uniforms for RT, Temporal Denoiser, and ACES Tonemap passes.
            let vp_mat = Mat4::from_cols_array_2d(&snapshot.frame_uniforms.view_proj);
            let should_reset = config.reset_history || !self.has_history;
            let prev_vp = if should_reset {
                snapshot.frame_uniforms.view_proj
            } else {
                self.prev_view_proj.unwrap_or(snapshot.frame_uniforms.view_proj)
            };
            let masks_packed = u32::from(GeometryVisibilityMask::PRIMARY_VISIBLE.0)
                | (u32::from(GeometryVisibilityMask::GI_AND_SHADOW_VISIBLE.0) << 8);
            let frame_ubo = RtFrameUniforms {
                view_proj: snapshot.frame_uniforms.view_proj,
                inv_view_proj: vp_mat.inverse().to_cols_array_2d(),
                prev_view_proj: prev_vp,
                camera_pos_rel: [
                    snapshot.frame_uniforms.camera_pos_rel[0],
                    snapshot.frame_uniforms.camera_pos_rel[1],
                    snapshot.frame_uniforms.camera_pos_rel[2],
                    250.0,
                ],
                sun_dir_intensity: snapshot.frame_uniforms.sun_dir_intensity,
                sun_color_ambient: snapshot.frame_uniforms.sun_color,
                rt_params: [
                    config.sun_softness_rad.max(0.0),
                    config.gi_bounce_intensity.max(0.0),
                    0.0,
                    0.0,
                ],
                frame_dims_masks: [width, height, config.frame_index, masks_packed],
                fog_color_density: snapshot.frame_uniforms.fog_color_density,
                sky_zenith_exposure: snapshot.frame_uniforms.sky_zenith_exposure,
                sky_horizon_wetness: snapshot.frame_uniforms.sky_horizon_wetness,
                light_counts_flags: snapshot.frame_uniforms.light_counts_flags,
                point_lights: snapshot.frame_uniforms.point_lights,
            };
            let frame_ubo_buf = create_host_buffer_with_bytes(
                &self.device,
                &self.mem_props,
                bytemuck::bytes_of(&frame_ubo),
                vk::BufferUsageFlags::UNIFORM_BUFFER,
            )?;
            let denoise_ubo = DenoiseParams {
                width,
                height,
                frame_index: config.frame_index,
                reset_history: u32::from(should_reset),
            };
            let denoise_ubo_buf = create_host_buffer_with_bytes(
                &self.device,
                &self.mem_props,
                bytemuck::bytes_of(&denoise_ubo),
                vk::BufferUsageFlags::UNIFORM_BUFFER,
            )?;
            let tonemap_ubo = TonemapParams {
                width,
                height,
                pad0: 0,
                pad1: 0,
            };
            let tonemap_ubo_buf = create_host_buffer_with_bytes(
                &self.device,
                &self.mem_props,
                bytemuck::bytes_of(&tonemap_ubo),
                vk::BufferUsageFlags::UNIFORM_BUFFER,
            )?;

            let pipes = self.pipelines.as_ref().expect("Vulkan RT pipelines cached");
            let targets = self.targets.as_mut().expect("Vulkan RT targets cached");
            let write_idx = targets.history_write_idx;
            let read_idx = 1 - write_idx;

            // Update descriptor set 0 for Pass 1 (`cs_hw_raytrace`, bindings 0..14).
            let buf_frame = [vk::DescriptorBufferInfo::default()
                .buffer(frame_ubo_buf.buffer)
                .range(frame_ubo_buf.size)];
            let tlas_arr = [tlas.handle];
            let mut as_write = vk::WriteDescriptorSetAccelerationStructureKHR::default()
                .acceleration_structures(&tlas_arr);
            let buf_verts = [vk::DescriptorBufferInfo::default()
                .buffer(vertex_buf.buffer)
                .range(vertex_buf.size)];
            let buf_insts = [vk::DescriptorBufferInfo::default()
                .buffer(gpu_inst_buf.buffer)
                .range(gpu_inst_buf.size)];
            let img_alb = [vk::DescriptorImageInfo::default()
                .image_view(bank_albedo_view)
                .image_layout(vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL)];
            let img_nrm = [vk::DescriptorImageInfo::default()
                .image_view(bank_normal_view)
                .image_layout(vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL)];
            let img_orm = [vk::DescriptorImageInfo::default()
                .image_view(bank_orm_view)
                .image_layout(vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL)];
            let img_samp = [vk::DescriptorImageInfo::default().sampler(self.sampler)];
            let rt_out_infos = [
                [vk::DescriptorImageInfo::default().image_view(targets.noisy_radiance.view).image_layout(vk::ImageLayout::GENERAL)],
                [vk::DescriptorImageInfo::default().image_view(targets.depth.view).image_layout(vk::ImageLayout::GENERAL)],
                [vk::DescriptorImageInfo::default().image_view(targets.motion.view).image_layout(vk::ImageLayout::GENERAL)],
                [vk::DescriptorImageInfo::default().image_view(targets.diffuse_albedo.view).image_layout(vk::ImageLayout::GENERAL)],
                [vk::DescriptorImageInfo::default().image_view(targets.specular_albedo.view).image_layout(vk::ImageLayout::GENERAL)],
                [vk::DescriptorImageInfo::default().image_view(targets.normal.view).image_layout(vk::ImageLayout::GENERAL)],
                [vk::DescriptorImageInfo::default().image_view(targets.roughness.view).image_layout(vk::ImageLayout::GENERAL)],
                [vk::DescriptorImageInfo::default().image_view(targets.spec_hit_dist.view).image_layout(vk::ImageLayout::GENERAL)],
                [vk::DescriptorImageInfo::default().image_view(targets.reactive.view).image_layout(vk::ImageLayout::GENERAL)],
            ];
            let rt_writes = [
                vk::WriteDescriptorSet::default().dst_set(pipes.rt_set).dst_binding(0).descriptor_type(vk::DescriptorType::UNIFORM_BUFFER).buffer_info(&buf_frame),
                vk::WriteDescriptorSet::default().dst_set(pipes.rt_set).dst_binding(1).descriptor_type(vk::DescriptorType::ACCELERATION_STRUCTURE_KHR).descriptor_count(1).push_next(&mut as_write),
                vk::WriteDescriptorSet::default().dst_set(pipes.rt_set).dst_binding(2).descriptor_type(vk::DescriptorType::STORAGE_BUFFER).buffer_info(&buf_verts),
                vk::WriteDescriptorSet::default().dst_set(pipes.rt_set).dst_binding(3).descriptor_type(vk::DescriptorType::STORAGE_BUFFER).buffer_info(&buf_insts),
                vk::WriteDescriptorSet::default().dst_set(pipes.rt_set).dst_binding(4).descriptor_type(vk::DescriptorType::SAMPLED_IMAGE).image_info(&img_alb),
                vk::WriteDescriptorSet::default().dst_set(pipes.rt_set).dst_binding(5).descriptor_type(vk::DescriptorType::SAMPLER).image_info(&img_samp),
                vk::WriteDescriptorSet::default().dst_set(pipes.rt_set).dst_binding(6).descriptor_type(vk::DescriptorType::STORAGE_IMAGE).image_info(&rt_out_infos[0]),
                vk::WriteDescriptorSet::default().dst_set(pipes.rt_set).dst_binding(7).descriptor_type(vk::DescriptorType::STORAGE_IMAGE).image_info(&rt_out_infos[1]),
                vk::WriteDescriptorSet::default().dst_set(pipes.rt_set).dst_binding(8).descriptor_type(vk::DescriptorType::STORAGE_IMAGE).image_info(&rt_out_infos[2]),
                vk::WriteDescriptorSet::default().dst_set(pipes.rt_set).dst_binding(9).descriptor_type(vk::DescriptorType::STORAGE_IMAGE).image_info(&rt_out_infos[3]),
                vk::WriteDescriptorSet::default().dst_set(pipes.rt_set).dst_binding(10).descriptor_type(vk::DescriptorType::STORAGE_IMAGE).image_info(&rt_out_infos[4]),
                vk::WriteDescriptorSet::default().dst_set(pipes.rt_set).dst_binding(11).descriptor_type(vk::DescriptorType::STORAGE_IMAGE).image_info(&rt_out_infos[5]),
                vk::WriteDescriptorSet::default().dst_set(pipes.rt_set).dst_binding(12).descriptor_type(vk::DescriptorType::STORAGE_IMAGE).image_info(&rt_out_infos[6]),
                vk::WriteDescriptorSet::default().dst_set(pipes.rt_set).dst_binding(13).descriptor_type(vk::DescriptorType::STORAGE_IMAGE).image_info(&rt_out_infos[7]),
                vk::WriteDescriptorSet::default().dst_set(pipes.rt_set).dst_binding(14).descriptor_type(vk::DescriptorType::STORAGE_IMAGE).image_info(&rt_out_infos[8]),
                vk::WriteDescriptorSet::default().dst_set(pipes.rt_set).dst_binding(19).descriptor_type(vk::DescriptorType::SAMPLED_IMAGE).image_info(&img_nrm),
                vk::WriteDescriptorSet::default().dst_set(pipes.rt_set).dst_binding(20).descriptor_type(vk::DescriptorType::SAMPLED_IMAGE).image_info(&img_orm),
            ];
            // SAFETY: All buffers, TLAS, and image views outlive fence completion.
            unsafe { self.device.update_descriptor_sets(&rt_writes, &[]) };

            // Transition all 9 RT output images to `GENERAL` for Pass 1 writes.
            let prev_rt_stage = vk::PipelineStageFlags2::COMPUTE_SHADER
                | vk::PipelineStageFlags2::RAY_TRACING_SHADER_KHR;
            let pass1_write_stage = if use_ser {
                vk::PipelineStageFlags2::RAY_TRACING_SHADER_KHR
            } else {
                vk::PipelineStageFlags2::COMPUTE_SHADER
            };
            let pre_rt_barriers = [
                make_img_barrier(&mut targets.noisy_radiance, vk::ImageLayout::GENERAL, prev_rt_stage, vk::AccessFlags2::SHADER_READ, pass1_write_stage, vk::AccessFlags2::SHADER_STORAGE_WRITE),
                make_img_barrier(&mut targets.depth, vk::ImageLayout::GENERAL, prev_rt_stage, vk::AccessFlags2::SHADER_READ, pass1_write_stage, vk::AccessFlags2::SHADER_STORAGE_WRITE),
                make_img_barrier(&mut targets.motion, vk::ImageLayout::GENERAL, prev_rt_stage, vk::AccessFlags2::SHADER_READ, pass1_write_stage, vk::AccessFlags2::SHADER_STORAGE_WRITE),
                make_img_barrier(&mut targets.diffuse_albedo, vk::ImageLayout::GENERAL, prev_rt_stage, vk::AccessFlags2::SHADER_READ, pass1_write_stage, vk::AccessFlags2::SHADER_STORAGE_WRITE),
                make_img_barrier(&mut targets.specular_albedo, vk::ImageLayout::GENERAL, prev_rt_stage, vk::AccessFlags2::SHADER_READ, pass1_write_stage, vk::AccessFlags2::SHADER_STORAGE_WRITE),
                make_img_barrier(&mut targets.normal, vk::ImageLayout::GENERAL, prev_rt_stage, vk::AccessFlags2::SHADER_READ, pass1_write_stage, vk::AccessFlags2::SHADER_STORAGE_WRITE),
                make_img_barrier(&mut targets.roughness, vk::ImageLayout::GENERAL, prev_rt_stage, vk::AccessFlags2::SHADER_READ, pass1_write_stage, vk::AccessFlags2::SHADER_STORAGE_WRITE),
                make_img_barrier(&mut targets.spec_hit_dist, vk::ImageLayout::GENERAL, prev_rt_stage, vk::AccessFlags2::SHADER_READ, pass1_write_stage, vk::AccessFlags2::SHADER_STORAGE_WRITE),
                make_img_barrier(&mut targets.reactive, vk::ImageLayout::GENERAL, prev_rt_stage, vk::AccessFlags2::SHADER_READ, pass1_write_stage, vk::AccessFlags2::SHADER_STORAGE_WRITE),
            ];
            cmd_img_barriers2(&self.device, self.cmd_buf, &pre_rt_barriers);
            if let Some(qp) = self.timestamp_pool {
                // SAFETY: `qp` was reset at frame start; slot 1 marks immediately before Pass 1.
                unsafe {
                    self.device.cmd_write_timestamp2(
                        self.cmd_buf,
                        vk::PipelineStageFlags2::ALL_COMMANDS,
                        qp,
                        1,
                    );
                }
            }

            let gx = width.div_ceil(8);
            let gy = height.div_ceil(8);
            let rt_out_views = [
                targets.noisy_radiance.view,
                targets.depth.view,
                targets.motion.view,
                targets.diffuse_albedo.view,
                targets.specular_albedo.view,
                targets.normal.view,
                targets.roughness.view,
                targets.spec_hit_dist.view,
                targets.reactive.view,
            ];

            // Pass 1: Dispatch selected frontier pipeline mode!
            let mut ser_reordered_passes = 0_u32;
            if use_mesh {
                let mp = self.mesh_pipelines.as_ref().expect("mesh hybrid pipelines cached");
                let ml = self.mesh_loader.as_ref().expect("mesh_shader loader active");
                let mt = self.mesh_targets.as_mut().expect("mesh G-Buffer targets cached");
                let mbuf = meshlet_buf.as_ref().expect("meshlet buffer created");
                mp.record_pass(
                    &self.device,
                    ml,
                    self.cmd_buf,
                    width,
                    height,
                    meshlet_draw_count,
                    &frame_ubo_buf,
                    tlas.handle,
                    &vertex_buf,
                    &gpu_inst_buf,
                    mbuf,
                    bank_albedo_view,
                    bank_normal_view,
                    bank_orm_view,
                    self.sampler,
                    mt,
                    &rt_out_views,
                );
            } else if use_ser {
                let sp = self.ser_pipeline.as_ref().expect("SER HitObject pipeline cached");
                let rpl = self.rt_pipe_loader.as_ref().expect("rt_pipeline loader active");
                sp.record_dispatch(
                    &self.device,
                    rpl,
                    self.cmd_buf,
                    width,
                    height,
                    &frame_ubo_buf,
                    tlas.handle,
                    &vertex_buf,
                    &gpu_inst_buf,
                    bank_albedo_view,
                    bank_normal_view,
                    bank_orm_view,
                    self.sampler,
                    &rt_out_views,
                );
                ser_reordered_passes = 2;
            } else {
                // StandardRayQuery / NvClasRayQuery (`cs_hw_raytrace`)
                // SAFETY: Pipeline, descriptor set 0, and image layouts match `vulkan_hw_raytrace_rt.spv`.
                unsafe {
                    self.device.cmd_bind_pipeline(
                        self.cmd_buf,
                        vk::PipelineBindPoint::COMPUTE,
                        pipes.rt_pipe,
                    );
                    self.device.cmd_bind_descriptor_sets(
                        self.cmd_buf,
                        vk::PipelineBindPoint::COMPUTE,
                        pipes.rt_layout,
                        0,
                        &[pipes.rt_set],
                        &[],
                    );
                    self.device.cmd_dispatch(self.cmd_buf, gx, gy, 1);
                }
            }
            if let Some(qp) = self.timestamp_pool {
                // SAFETY: Slot 2 marks completion of Pass 1 (`pass1_write_stage`).
                unsafe {
                    self.device.cmd_write_timestamp2(self.cmd_buf, pass1_write_stage, qp, 2);
                }
            }

            // Pass 2: Temporal + 5x5 Edge-Stopping Compute Denoiser (`cs_vk_temporal_denoise`)
            let (final_hdr_view, denoiser_mode) = if config.enable_denoiser {
                let mut pre_dn = vec![
                    make_img_barrier(&mut targets.noisy_radiance, vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL, pass1_write_stage, vk::AccessFlags2::SHADER_STORAGE_WRITE, vk::PipelineStageFlags2::COMPUTE_SHADER, vk::AccessFlags2::SHADER_SAMPLED_READ),
                    make_img_barrier(&mut targets.depth, vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL, pass1_write_stage, vk::AccessFlags2::SHADER_STORAGE_WRITE, vk::PipelineStageFlags2::COMPUTE_SHADER, vk::AccessFlags2::SHADER_SAMPLED_READ),
                    make_img_barrier(&mut targets.motion, vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL, pass1_write_stage, vk::AccessFlags2::SHADER_STORAGE_WRITE, vk::PipelineStageFlags2::COMPUTE_SHADER, vk::AccessFlags2::SHADER_SAMPLED_READ),
                    make_img_barrier(&mut targets.normal, vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL, pass1_write_stage, vk::AccessFlags2::SHADER_STORAGE_WRITE, vk::PipelineStageFlags2::COMPUTE_SHADER, vk::AccessFlags2::SHADER_SAMPLED_READ),
                ];
                if targets.history[read_idx].layout != vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL {
                    pre_dn.push(make_img_barrier(
                        &mut targets.history[read_idx],
                        vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
                        vk::PipelineStageFlags2::COMPUTE_SHADER,
                        vk::AccessFlags2::SHADER_STORAGE_WRITE,
                        vk::PipelineStageFlags2::COMPUTE_SHADER,
                        vk::AccessFlags2::SHADER_SAMPLED_READ,
                    ));
                }
                pre_dn.push(make_img_barrier(
                    &mut targets.history[write_idx],
                    vk::ImageLayout::GENERAL,
                    vk::PipelineStageFlags2::COMPUTE_SHADER,
                    vk::AccessFlags2::SHADER_SAMPLED_READ,
                    vk::PipelineStageFlags2::COMPUTE_SHADER,
                    vk::AccessFlags2::SHADER_STORAGE_WRITE,
                ));
                cmd_img_barriers2(&self.device, self.cmd_buf, &pre_dn);

                let buf_dn = [vk::DescriptorBufferInfo::default()
                    .buffer(denoise_ubo_buf.buffer)
                    .range(denoise_ubo_buf.size)];
                let dn_imgs = [
                    [vk::DescriptorImageInfo::default().image_view(targets.noisy_radiance.view).image_layout(vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL)],
                    [vk::DescriptorImageInfo::default().image_view(targets.history[read_idx].view).image_layout(vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL)],
                    [vk::DescriptorImageInfo::default().image_view(targets.depth.view).image_layout(vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL)],
                    [vk::DescriptorImageInfo::default().image_view(targets.motion.view).image_layout(vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL)],
                    [vk::DescriptorImageInfo::default().image_view(targets.normal.view).image_layout(vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL)],
                    [vk::DescriptorImageInfo::default().image_view(targets.history[write_idx].view).image_layout(vk::ImageLayout::GENERAL)],
                ];
                let dn_writes = [
                    vk::WriteDescriptorSet::default().dst_set(pipes.dn_set).dst_binding(0).descriptor_type(vk::DescriptorType::UNIFORM_BUFFER).buffer_info(&buf_dn),
                    vk::WriteDescriptorSet::default().dst_set(pipes.dn_set).dst_binding(1).descriptor_type(vk::DescriptorType::SAMPLED_IMAGE).image_info(&dn_imgs[0]),
                    vk::WriteDescriptorSet::default().dst_set(pipes.dn_set).dst_binding(2).descriptor_type(vk::DescriptorType::SAMPLED_IMAGE).image_info(&dn_imgs[1]),
                    vk::WriteDescriptorSet::default().dst_set(pipes.dn_set).dst_binding(3).descriptor_type(vk::DescriptorType::SAMPLED_IMAGE).image_info(&dn_imgs[2]),
                    vk::WriteDescriptorSet::default().dst_set(pipes.dn_set).dst_binding(4).descriptor_type(vk::DescriptorType::SAMPLED_IMAGE).image_info(&dn_imgs[3]),
                    vk::WriteDescriptorSet::default().dst_set(pipes.dn_set).dst_binding(5).descriptor_type(vk::DescriptorType::SAMPLED_IMAGE).image_info(&dn_imgs[4]),
                    vk::WriteDescriptorSet::default().dst_set(pipes.dn_set).dst_binding(6).descriptor_type(vk::DescriptorType::STORAGE_IMAGE).image_info(&dn_imgs[5]),
                ];
                // SAFETY: All denoise descriptor images are in valid transitioned layouts.
                unsafe {
                    self.device.update_descriptor_sets(&dn_writes, &[]);
                    self.device.cmd_bind_pipeline(self.cmd_buf, vk::PipelineBindPoint::COMPUTE, pipes.dn_pipe);
                    self.device.cmd_bind_descriptor_sets(self.cmd_buf, vk::PipelineBindPoint::COMPUTE, pipes.dn_layout, 0, &[pipes.dn_set], &[]);
                    self.device.cmd_dispatch(self.cmd_buf, gx, gy, 1);
                }

                let post_dn = [make_img_barrier(
                    &mut targets.history[write_idx],
                    vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
                    vk::PipelineStageFlags2::COMPUTE_SHADER,
                    vk::AccessFlags2::SHADER_STORAGE_WRITE,
                    vk::PipelineStageFlags2::COMPUTE_SHADER,
                    vk::AccessFlags2::SHADER_SAMPLED_READ,
                )];
                cmd_img_barriers2(&self.device, self.cmd_buf, &post_dn);
                (
                    targets.history[write_idx].view,
                    VulkanRtDenoiserMode::BuiltinVulkanTemporalCompute,
                )
            } else {
                let post_rt = [make_img_barrier(
                    &mut targets.noisy_radiance,
                    vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
                    pass1_write_stage,
                    vk::AccessFlags2::SHADER_STORAGE_WRITE,
                    vk::PipelineStageFlags2::COMPUTE_SHADER,
                    vk::AccessFlags2::SHADER_SAMPLED_READ,
                )];
                cmd_img_barriers2(&self.device, self.cmd_buf, &post_rt);
                (targets.noisy_radiance.view, VulkanRtDenoiserMode::Passthrough)
            };

            // Pass 3: ACES Filmic Tonemap -> RGBA8Unorm Output (+ optional noisy A/B comparison)
            let mut pre_tm = vec![make_img_barrier(
                &mut targets.ldr_denoised,
                vk::ImageLayout::GENERAL,
                vk::PipelineStageFlags2::TRANSFER,
                vk::AccessFlags2::TRANSFER_READ,
                vk::PipelineStageFlags2::COMPUTE_SHADER,
                vk::AccessFlags2::SHADER_STORAGE_WRITE,
            )];
            if config.capture_noisy_comparison {
                pre_tm.push(make_img_barrier(
                    &mut targets.ldr_noisy,
                    vk::ImageLayout::GENERAL,
                    vk::PipelineStageFlags2::TRANSFER,
                    vk::AccessFlags2::TRANSFER_READ,
                    vk::PipelineStageFlags2::COMPUTE_SHADER,
                    vk::AccessFlags2::SHADER_STORAGE_WRITE,
                ));
            }
            cmd_img_barriers2(&self.device, self.cmd_buf, &pre_tm);

            let buf_tm = [vk::DescriptorBufferInfo::default()
                .buffer(tonemap_ubo_buf.buffer)
                .range(tonemap_ubo_buf.size)];
            let tm_hdr = [vk::DescriptorImageInfo::default()
                .image_view(final_hdr_view)
                .image_layout(vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL)];
            let tm_ldr = [vk::DescriptorImageInfo::default()
                .image_view(targets.ldr_denoised.view)
                .image_layout(vk::ImageLayout::GENERAL)];
            let tm_writes_denoised = [
                vk::WriteDescriptorSet::default().dst_set(pipes.tm_set_denoised).dst_binding(0).descriptor_type(vk::DescriptorType::UNIFORM_BUFFER).buffer_info(&buf_tm),
                vk::WriteDescriptorSet::default().dst_set(pipes.tm_set_denoised).dst_binding(1).descriptor_type(vk::DescriptorType::SAMPLED_IMAGE).image_info(&tm_hdr),
                vk::WriteDescriptorSet::default().dst_set(pipes.tm_set_denoised).dst_binding(2).descriptor_type(vk::DescriptorType::STORAGE_IMAGE).image_info(&tm_ldr),
            ];
            // SAFETY: Tonemap descriptors and layouts match `vulkan_hw_raytrace_tonemap.spv`.
            unsafe {
                self.device.update_descriptor_sets(&tm_writes_denoised, &[]);
                self.device.cmd_bind_pipeline(self.cmd_buf, vk::PipelineBindPoint::COMPUTE, pipes.tm_pipe);
                self.device.cmd_bind_descriptor_sets(self.cmd_buf, vk::PipelineBindPoint::COMPUTE, pipes.tm_layout, 0, &[pipes.tm_set_denoised], &[]);
                self.device.cmd_dispatch(self.cmd_buf, gx, gy, 1);
            }
            if config.capture_noisy_comparison {
                let tm_hdr_noisy = [vk::DescriptorImageInfo::default()
                    .image_view(targets.noisy_radiance.view)
                    .image_layout(vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL)];
                let tm_ldr_noisy = [vk::DescriptorImageInfo::default()
                    .image_view(targets.ldr_noisy.view)
                    .image_layout(vk::ImageLayout::GENERAL)];
                let tm_writes_noisy = [
                    vk::WriteDescriptorSet::default().dst_set(pipes.tm_set_noisy).dst_binding(0).descriptor_type(vk::DescriptorType::UNIFORM_BUFFER).buffer_info(&buf_tm),
                    vk::WriteDescriptorSet::default().dst_set(pipes.tm_set_noisy).dst_binding(1).descriptor_type(vk::DescriptorType::SAMPLED_IMAGE).image_info(&tm_hdr_noisy),
                    vk::WriteDescriptorSet::default().dst_set(pipes.tm_set_noisy).dst_binding(2).descriptor_type(vk::DescriptorType::STORAGE_IMAGE).image_info(&tm_ldr_noisy),
                ];
                // SAFETY: Second tonemap dispatch writes pre-denoiser radiance to `ldr_noisy`.
                unsafe {
                    self.device.update_descriptor_sets(&tm_writes_noisy, &[]);
                    self.device.cmd_bind_descriptor_sets(self.cmd_buf, vk::PipelineBindPoint::COMPUTE, pipes.tm_layout, 0, &[pipes.tm_set_noisy], &[]);
                    self.device.cmd_dispatch(self.cmd_buf, gx, gy, 1);
                }
            }
            if let Some(qp) = self.timestamp_pool {
                // SAFETY: Slot 3 marks completion of Pass 3 ACES tonemap before readback copy.
                unsafe {
                    self.device.cmd_write_timestamp2(
                        self.cmd_buf,
                        vk::PipelineStageFlags2::COMPUTE_SHADER,
                        qp,
                        3,
                    );
                }
            }

            // Copy RGBA8 output(s) to host-visible readback buffer(s).
            let mut pre_copy = vec![make_img_barrier(
                &mut targets.ldr_denoised,
                vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
                vk::PipelineStageFlags2::COMPUTE_SHADER,
                vk::AccessFlags2::SHADER_STORAGE_WRITE,
                vk::PipelineStageFlags2::TRANSFER,
                vk::AccessFlags2::TRANSFER_READ,
            )];
            if config.capture_noisy_comparison {
                pre_copy.push(make_img_barrier(
                    &mut targets.ldr_noisy,
                    vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
                    vk::PipelineStageFlags2::COMPUTE_SHADER,
                    vk::AccessFlags2::SHADER_STORAGE_WRITE,
                    vk::PipelineStageFlags2::TRANSFER,
                    vk::AccessFlags2::TRANSFER_READ,
                ));
            }
            cmd_img_barriers2(&self.device, self.cmd_buf, &pre_copy);

            let copy_region = [vk::BufferImageCopy::default()
                .image_subresource(vk::ImageSubresourceLayers {
                    aspect_mask: vk::ImageAspectFlags::COLOR,
                    mip_level: 0,
                    base_array_layer: 0,
                    layer_count: 1,
                })
                .image_extent(vk::Extent3D {
                    width,
                    height,
                    depth: 1,
                })];
            // SAFETY: Readback buffers are sized for `width * height * 4` RGBA8 bytes.
            unsafe {
                self.device.cmd_copy_image_to_buffer(
                    self.cmd_buf,
                    targets.ldr_denoised.image,
                    vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
                    targets.readback_denoised.buffer,
                    &copy_region,
                );
                if config.capture_noisy_comparison {
                    self.device.cmd_copy_image_to_buffer(
                        self.cmd_buf,
                        targets.ldr_noisy.image,
                        vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
                        targets.readback_noisy.buffer,
                        &copy_region,
                    );
                }
            }
            cmd_mem_barrier2(
                &self.device,
                self.cmd_buf,
                vk::PipelineStageFlags2::TRANSFER,
                vk::AccessFlags2::TRANSFER_WRITE,
                vk::PipelineStageFlags2::HOST,
                vk::AccessFlags2::HOST_READ,
            );

            // Submit frame command buffer and wait on fence.
            // SAFETY: Command buffer recording is complete; waiting on fence guarantees all GPU
            // writes are visible to host before readback and per-frame temp cleanup.
            let submit_res: Result<(), RhiError> = unsafe {
                self.device
                    .end_command_buffer(self.cmd_buf)
                    .map_err(|e| vk_err("end_command_buffer", e))?;
                self.device
                    .reset_fences(&[self.fence])
                    .map_err(|e| vk_err("reset_fences", e))?;
                let cbs = [self.cmd_buf];
                let submit = [vk::SubmitInfo::default().command_buffers(&cbs)];
                self.device
                    .queue_submit(self.compute_queue, &submit, self.fence)
                    .map_err(|e| vk_err("queue_submit", e))?;
                self.device
                    .wait_for_fences(&[self.fence], true, u64::MAX)
                    .map_err(|e| vk_err("wait_for_fences", e))
            };

            // Always release per-frame GPU resources cleanly (even if submit returned an error).
            if let Some(mbuf) = meshlet_buf {
                mbuf.destroy(&self.device);
            }
            tlas_scratch.destroy(&self.device);
            tlas.destroy(&self.device, &self.as_loader);
            tlas_inst_buf.destroy(&self.device);
            gpu_inst_buf.destroy(&self.device);
            frame_ubo_buf.destroy(&self.device);
            denoise_ubo_buf.destroy(&self.device);
            tonemap_ubo_buf.destroy(&self.device);
            for blas in temp_blases {
                blas.destroy(&self.device, &self.as_loader);
            }
            for buf in temp_bufs {
                buf.destroy(&self.device);
            }
            vertex_buf.destroy(&self.device);
            submit_res?;

            let (gpu_pass1_ms, gpu_total_ms) = if let Some(qp) = self.timestamp_pool {
                let mut ts = [0_u64; 4];
                // SAFETY: Fence completed, so all 4 written timestamp queries resolve immediately.
                let ok = unsafe {
                    self.device
                        .get_query_pool_results(
                            qp,
                            0,
                            &mut ts,
                            vk::QueryResultFlags::TYPE_64 | vk::QueryResultFlags::WAIT,
                        )
                        .is_ok()
                };
                if ok {
                    (
                        compute_gpu_timestamp_delta_ms(
                            ts[1],
                            ts[2],
                            self.timestamp_valid_bits,
                            self.timestamp_period_ns,
                        ),
                        compute_gpu_timestamp_delta_ms(
                            ts[0],
                            ts[3],
                            self.timestamp_valid_bits,
                            self.timestamp_period_ns,
                        ),
                    )
                } else {
                    (0.0, 0.0)
                }
            } else {
                (0.0, 0.0)
            };

            let read_back = |buf: &GpuBuffer| -> Result<Vec<u8>, RhiError> {
                let len = (width as usize) * (height as usize) * 4;
                let mut out = vec![0_u8; len];
                // SAFETY: `buf.memory` is `HOST_VISIBLE | HOST_COHERENT` and GPU transfer finished.
                unsafe {
                    let ptr = self
                        .device
                        .map_memory(buf.memory, 0, len as vk::DeviceSize, vk::MemoryMapFlags::empty())
                        .map_err(|e| vk_err("map_memory(readback)", e))?;
                    core::ptr::copy_nonoverlapping(ptr.cast::<u8>(), out.as_mut_ptr(), len);
                    self.device.unmap_memory(buf.memory);
                }
                Ok(out)
            };

            let denoised_rgba8 = read_back(&targets.readback_denoised)?;
            let denoised_luma_variance = local_3x3_luma_variance(&denoised_rgba8, width, height);
            let frame = RenderedFrame::from_rgba8(
                RhiBackendTrack::WindowsVulkan14,
                width,
                height,
                denoised_rgba8,
                snapshot.render_graph.graph_blake3,
            );
            let (noisy_frame, noisy_luma_variance) = if config.capture_noisy_comparison {
                let noisy_rgba8 = read_back(&targets.readback_noisy)?;
                let var = local_3x3_luma_variance(&noisy_rgba8, width, height);
                (
                    Some(RenderedFrame::from_rgba8(
                        RhiBackendTrack::WindowsVulkan14,
                        width,
                        height,
                        noisy_rgba8,
                        snapshot.render_graph.graph_blake3,
                    )),
                    var,
                )
            } else {
                (None, denoised_luma_variance)
            };

            if config.enable_denoiser {
                targets.history_write_idx ^= 1;
            }
            self.prev_view_proj = Some(snapshot.frame_uniforms.view_proj);
            self.has_history = true;

            Ok(VulkanRtRenderedFrame {
                frame,
                noisy_frame,
                denoiser_mode,
                active_pipeline_mode: active_mode,
                tlas_instance_count: reported_tlas_instances,
                blas_count: reported_blas_count,
                clas_cluster_count,
                meshlet_draw_count,
                ser_reordered_passes,
                gpu_pass1_ms,
                gpu_total_ms,
                noisy_luma_variance,
                denoised_luma_variance,
            })
        }
    }
}

#[cfg(any(target_os = "windows", target_os = "linux"))]
pub use native_vulkan::VulkanRayTracingBackend;
#[cfg(any(target_os = "windows", target_os = "linux"))]
#[allow(unused_imports)]
pub(crate) use native_vulkan::{
    align_up, cmd_img_barriers2, cmd_mem_barrier2, create_buffer, create_compute_pipeline,
    create_depth_image_2d, create_host_buffer_with_bytes, create_image_2d, make_binding_stages,
    make_img_barrier, make_img_barrier_aspect, spv_bytes_to_words, vk_err, GpuBuffer, GpuImage,
};
