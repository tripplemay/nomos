//! Exact Khronos `VK_NV_cluster_acceleration_structure` (CLAS Mega Geometry) C-ABI definitions,
//! bitfield packers, cluster chunking helpers, and native batched GPU builder.
//!
//! All struct layouts match Khronos `Vulkan-Headers/include/vulkan/vulkan_core.h` verbatim.
//! `unsafe` Vulkan FFI is strictly isolated inside `#[cfg(any(target_os = "windows", target_os = "linux"))]`.

#![cfg_attr(any(target_os = "windows", target_os = "linux"), allow(unsafe_code))]

use core::ffi::{c_void, CStr};

/// Khronos extension name for NVIDIA Cluster Acceleration Structures (Mega Geometry).
pub const VK_NV_CLUSTER_ACCELERATION_STRUCTURE_EXTENSION_NAME: &CStr =
    c"VK_NV_cluster_acceleration_structure";

/// Maximum unindexed triangles packed into one baseline Nomos CLAS cluster (`21 * 3 = 63 <= 64` verts).
pub const CLAS_MAX_TRIS_PER_CLUSTER: u32 = 21;

/// Maximum unindexed triangles packed into an adaptive Ada/Blackwell CLAS cluster (`85 * 3 = 255 <= 256` verts).
pub const CLAS_MAX_ADAPTIVE_TRIS_PER_CLUSTER: u32 = 85;

/// `VkStructureType` constants from Khronos `vulkan_core.h`.
pub const VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_CLUSTER_ACCELERATION_STRUCTURE_FEATURES_NV: i32 =
    1_000_569_000;
pub const VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_CLUSTER_ACCELERATION_STRUCTURE_PROPERTIES_NV: i32 =
    1_000_569_001;
pub const VK_STRUCTURE_TYPE_CLUSTER_ACCELERATION_STRUCTURE_CLUSTERS_BOTTOM_LEVEL_INPUT_NV: i32 =
    1_000_569_002;
pub const VK_STRUCTURE_TYPE_CLUSTER_ACCELERATION_STRUCTURE_TRIANGLE_CLUSTER_INPUT_NV: i32 =
    1_000_569_003;
pub const VK_STRUCTURE_TYPE_CLUSTER_ACCELERATION_STRUCTURE_MOVE_OBJECTS_INPUT_NV: i32 =
    1_000_569_004;
pub const VK_STRUCTURE_TYPE_CLUSTER_ACCELERATION_STRUCTURE_INPUT_INFO_NV: i32 = 1_000_569_005;
pub const VK_STRUCTURE_TYPE_CLUSTER_ACCELERATION_STRUCTURE_COMMANDS_INFO_NV: i32 = 1_000_569_006;
pub const VK_STRUCTURE_TYPE_RAY_TRACING_PIPELINE_CLUSTER_ACCELERATION_STRUCTURE_CREATE_INFO_NV:
    i32 = 1_000_569_007;

/// `VkClusterAccelerationStructureOpTypeNV`.
pub const VK_CLUSTER_AS_OP_TYPE_MOVE_OBJECTS_NV: u32 = 0;
pub const VK_CLUSTER_AS_OP_TYPE_BUILD_CLUSTERS_BOTTOM_LEVEL_NV: u32 = 1;
pub const VK_CLUSTER_AS_OP_TYPE_BUILD_TRIANGLE_CLUSTER_NV: u32 = 2;
pub const VK_CLUSTER_AS_OP_TYPE_BUILD_TRIANGLE_CLUSTER_TEMPLATE_NV: u32 = 3;
pub const VK_CLUSTER_AS_OP_TYPE_INSTANTIATE_TRIANGLE_CLUSTER_NV: u32 = 4;
pub const VK_CLUSTER_AS_OP_TYPE_GET_CLUSTER_TEMPLATE_INDICES_NV: u32 = 5;

/// `VkClusterAccelerationStructureOpModeNV`.
pub const VK_CLUSTER_AS_OP_MODE_IMPLICIT_DESTINATIONS_NV: u32 = 0;
pub const VK_CLUSTER_AS_OP_MODE_EXPLICIT_DESTINATIONS_NV: u32 = 1;
pub const VK_CLUSTER_AS_OP_MODE_COMPUTE_SIZES_NV: u32 = 2;

/// `VkClusterAccelerationStructureIndexFormatFlagBitsNV`.
pub const VK_CLUSTER_AS_INDEX_FORMAT_8BIT_NV: u32 = 1;
pub const VK_CLUSTER_AS_INDEX_FORMAT_16BIT_NV: u32 = 2;
pub const VK_CLUSTER_AS_INDEX_FORMAT_32BIT_NV: u32 = 4;

/// `VkClusterAccelerationStructureGeometryFlagBitsNV`.
pub const VK_CLUSTER_AS_GEOMETRY_CULL_DISABLE_BIT_NV: u32 = 1;
pub const VK_CLUSTER_AS_GEOMETRY_NO_DUPLICATE_ANYHIT_BIT_NV: u32 = 2;
pub const VK_CLUSTER_AS_GEOMETRY_OPAQUE_BIT_NV: u32 = 4;

/// Packs the 32-bit bitfield word inside `VkClusterAccelerationStructureBuildTriangleClusterInfoNV`.
#[inline]
pub const fn pack_clas_triangle_counts(
    tri_count: u32,
    vert_count: u32,
    pos_trunc_bits: u32,
    index_type: u32,
    omm_index_type: u32,
) -> u32 {
    (tri_count & 0x1FF)
        | ((vert_count & 0x1FF) << 9)
        | ((pos_trunc_bits & 0x3F) << 18)
        | ((index_type & 0x0F) << 24)
        | ((omm_index_type & 0x0F) << 28)
}

/// Packs `VkClusterAccelerationStructureGeometryIndexAndGeometryFlagsNV`.
#[inline]
pub const fn pack_clas_geometry_index_and_flags(geometry_index: u32, geometry_flags: u32) -> u32 {
    (geometry_index & 0x00FF_FFFF) | ((geometry_flags & 0x07) << 29)
}

/// Partitions an unindexed triangle vertex range `(vertex_start, vertex_count)` into CLAS
/// cluster chunks of at most `max_tris_per_cluster` triangles (`>= 1`).
pub fn partition_triangles_into_clas_chunks_with_limit(
    vertex_start: u32,
    vertex_count: u32,
    max_tris_per_cluster: u32,
) -> Vec<(u32, u32)> {
    let total_tris = vertex_count / 3;
    if total_tris == 0 {
        return Vec::new();
    }
    let limit = max_tris_per_cluster.max(1);
    let mut chunks = Vec::with_capacity(total_tris.div_ceil(limit) as usize);
    let mut tri_off = 0_u32;
    while tri_off < total_tris {
        let tris = (total_tris - tri_off).min(limit);
        chunks.push((vertex_start + tri_off * 3, tris * 3));
        tri_off += tris;
    }
    chunks
}

/// Partitions an unindexed triangle vertex range `(vertex_start, vertex_count)` into CLAS
/// cluster chunks of at most [`CLAS_MAX_TRIS_PER_CLUSTER`] triangles (`<= 63` vertices).
pub fn partition_triangles_into_clas_chunks(vertex_start: u32, vertex_count: u32) -> Vec<(u32, u32)> {
    partition_triangles_into_clas_chunks_with_limit(
        vertex_start,
        vertex_count,
        CLAS_MAX_TRIS_PER_CLUSTER,
    )
}

/// Groups consecutive `(vstart, vcount)` CLAS cluster chunks into Multi-Cluster BLAS spans
/// `(cluster_start_idx, cluster_count_in_group, group_vertex_start, group_vertex_count)`.
/// Each cluster inside a group gets local `baseGeometryIndex = 0..cluster_count_in_group`,
/// bounded by the device's `max_geometry_index` (packing all 386 terrain clusters into 1 BLAS
/// when `max_geometry_index >= 385`).
pub fn group_clas_chunks_into_multi_cluster_blases(
    chunks: &[(u32, u32)],
    max_geometry_index: u32,
) -> Vec<(usize, usize, u32, u32)> {
    if chunks.is_empty() {
        return Vec::new();
    }
    let max_per_group = max_geometry_index.saturating_add(1).max(1) as usize;
    let mut groups = Vec::with_capacity(chunks.len().div_ceil(max_per_group));
    let mut c_start = 0_usize;
    while c_start < chunks.len() {
        let c_end = (c_start + max_per_group).min(chunks.len());
        let g_vstart = chunks[c_start].0;
        let last = chunks[c_end - 1];
        let g_vcount = last.0.saturating_add(last.1).saturating_sub(g_vstart);
        groups.push((c_start, c_end - c_start, g_vstart, g_vcount));
        c_start = c_end;
    }
    groups
}

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct VkPhysicalDeviceClusterAccelerationStructureFeaturesNV {
    pub s_type: i32,
    pub p_next: *mut c_void,
    pub cluster_acceleration_structure: u32,
}

impl Default for VkPhysicalDeviceClusterAccelerationStructureFeaturesNV {
    fn default() -> Self {
        Self {
            s_type: VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_CLUSTER_ACCELERATION_STRUCTURE_FEATURES_NV,
            p_next: core::ptr::null_mut(),
            cluster_acceleration_structure: 0,
        }
    }
}

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct VkPhysicalDeviceClusterAccelerationStructurePropertiesNV {
    pub s_type: i32,
    pub p_next: *mut c_void,
    pub max_vertices_per_cluster: u32,
    pub max_triangles_per_cluster: u32,
    pub cluster_scratch_byte_alignment: u32,
    pub cluster_byte_alignment: u32,
    pub cluster_template_byte_alignment: u32,
    pub cluster_bottom_level_byte_alignment: u32,
    pub cluster_template_bounds_byte_alignment: u32,
    pub max_cluster_geometry_index: u32,
}

impl Default for VkPhysicalDeviceClusterAccelerationStructurePropertiesNV {
    fn default() -> Self {
        Self {
            s_type: VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_CLUSTER_ACCELERATION_STRUCTURE_PROPERTIES_NV,
            p_next: core::ptr::null_mut(),
            max_vertices_per_cluster: 0,
            max_triangles_per_cluster: 0,
            cluster_scratch_byte_alignment: 128,
            cluster_byte_alignment: 128,
            cluster_template_byte_alignment: 128,
            cluster_bottom_level_byte_alignment: 128,
            cluster_template_bounds_byte_alignment: 128,
            max_cluster_geometry_index: 0,
        }
    }
}

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct VkClusterAccelerationStructureClustersBottomLevelInputNV {
    pub s_type: i32,
    pub p_next: *mut c_void,
    pub max_total_cluster_count: u32,
    pub max_cluster_count_per_acceleration_structure: u32,
}

impl Default for VkClusterAccelerationStructureClustersBottomLevelInputNV {
    fn default() -> Self {
        Self {
            s_type: VK_STRUCTURE_TYPE_CLUSTER_ACCELERATION_STRUCTURE_CLUSTERS_BOTTOM_LEVEL_INPUT_NV,
            p_next: core::ptr::null_mut(),
            max_total_cluster_count: 0,
            max_cluster_count_per_acceleration_structure: 0,
        }
    }
}

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct VkClusterAccelerationStructureTriangleClusterInputNV {
    pub s_type: i32,
    pub p_next: *mut c_void,
    pub vertex_format: i32,
    pub max_geometry_index_value: u32,
    pub max_cluster_unique_geometry_count: u32,
    pub max_cluster_triangle_count: u32,
    pub max_cluster_vertex_count: u32,
    pub max_total_triangle_count: u32,
    pub max_total_vertex_count: u32,
    pub min_position_truncate_bit_count: u32,
}

impl Default for VkClusterAccelerationStructureTriangleClusterInputNV {
    fn default() -> Self {
        Self {
            s_type: VK_STRUCTURE_TYPE_CLUSTER_ACCELERATION_STRUCTURE_TRIANGLE_CLUSTER_INPUT_NV,
            p_next: core::ptr::null_mut(),
            vertex_format: 0,
            max_geometry_index_value: 0,
            max_cluster_unique_geometry_count: 1,
            max_cluster_triangle_count: 0,
            max_cluster_vertex_count: 0,
            max_total_triangle_count: 0,
            max_total_vertex_count: 0,
            min_position_truncate_bit_count: 0,
        }
    }
}

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct VkClusterAccelerationStructureInputInfoNV {
    pub s_type: i32,
    pub p_next: *mut c_void,
    pub max_acceleration_structure_count: u32,
    pub flags: u32,
    pub op_type: u32,
    pub op_mode: u32,
    pub op_input: *mut c_void,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct VkClasStridedAddressRegion {
    pub device_address: u64,
    pub stride: u64,
    pub size: u64,
}

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct VkClusterAccelerationStructureCommandsInfoNV {
    pub s_type: i32,
    pub p_next: *mut c_void,
    pub input: VkClusterAccelerationStructureInputInfoNV,
    pub dst_implicit_data: u64,
    pub scratch_data: u64,
    pub dst_addresses_array: VkClasStridedAddressRegion,
    pub dst_sizes_array: VkClasStridedAddressRegion,
    pub src_infos_array: VkClasStridedAddressRegion,
    pub src_infos_count: u64,
    pub address_resolution_flags: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct VkClusterAccelerationStructureBuildClustersBottomLevelInfoNV {
    pub cluster_references_count: u32,
    pub cluster_references_stride: u32,
    pub cluster_references: u64,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct VkClusterAccelerationStructureBuildTriangleClusterInfoNV {
    pub cluster_id: u32,
    pub cluster_flags: u32,
    pub packed_counts: u32,
    pub base_geometry_index_and_geometry_flags: u32,
    pub index_buffer_stride: u16,
    pub vertex_buffer_stride: u16,
    pub geometry_index_and_flags_buffer_stride: u16,
    pub opacity_micromap_index_buffer_stride: u16,
    pub index_buffer: u64,
    pub vertex_buffer: u64,
    pub geometry_index_and_flags_buffer: u64,
    pub opacity_micromap_array: u64,
    pub opacity_micromap_index_buffer: u64,
}

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct VkRayTracingPipelineClusterAccelerationStructureCreateInfoNV {
    pub s_type: i32,
    pub p_next: *mut c_void,
    pub allow_cluster_acceleration_structure: u32,
}

impl Default for VkRayTracingPipelineClusterAccelerationStructureCreateInfoNV {
    fn default() -> Self {
        Self {
            s_type: VK_STRUCTURE_TYPE_RAY_TRACING_PIPELINE_CLUSTER_ACCELERATION_STRUCTURE_CREATE_INFO_NV,
            p_next: core::ptr::null_mut(),
            allow_cluster_acceleration_structure: 0,
        }
    }
}

#[cfg(any(target_os = "windows", target_os = "linux"))]
mod native_clas {
    use core::mem::size_of;

    use ash::vk;

    use super::{
        group_clas_chunks_into_multi_cluster_blases, pack_clas_geometry_index_and_flags,
        pack_clas_triangle_counts, partition_triangles_into_clas_chunks_with_limit,
        VkClasStridedAddressRegion,
        VkClusterAccelerationStructureBuildClustersBottomLevelInfoNV,
        VkClusterAccelerationStructureBuildTriangleClusterInfoNV,
        VkClusterAccelerationStructureClustersBottomLevelInputNV,
        VkClusterAccelerationStructureCommandsInfoNV, VkClusterAccelerationStructureInputInfoNV,
        VkClusterAccelerationStructureTriangleClusterInputNV,
        VkPhysicalDeviceClusterAccelerationStructurePropertiesNV,
        CLAS_MAX_ADAPTIVE_TRIS_PER_CLUSTER, CLAS_MAX_TRIS_PER_CLUSTER,
        VK_CLUSTER_AS_GEOMETRY_CULL_DISABLE_BIT_NV, VK_CLUSTER_AS_GEOMETRY_OPAQUE_BIT_NV,
        VK_CLUSTER_AS_INDEX_FORMAT_16BIT_NV, VK_CLUSTER_AS_OP_MODE_IMPLICIT_DESTINATIONS_NV,
        VK_CLUSTER_AS_OP_TYPE_BUILD_CLUSTERS_BOTTOM_LEVEL_NV,
        VK_CLUSTER_AS_OP_TYPE_BUILD_TRIANGLE_CLUSTER_NV,
        VK_STRUCTURE_TYPE_CLUSTER_ACCELERATION_STRUCTURE_COMMANDS_INFO_NV,
        VK_STRUCTURE_TYPE_CLUSTER_ACCELERATION_STRUCTURE_INPUT_INFO_NV,
    };
    use crate::scene_renderer::VertexData;
    use crate::vulkan_rt::{
        align_up, cmd_mem_barrier2, create_buffer, create_host_buffer_with_bytes, vk_err, GpuBuffer,
    };
    use crate::RhiError;

    type PfnGetClasBuildSizesNv = unsafe extern "system" fn(
        device: vk::Device,
        p_info: *const VkClusterAccelerationStructureInputInfoNV,
        p_size_info: *mut vk::AccelerationStructureBuildSizesInfoKHR<'_>,
    );

    type PfnCmdBuildClasIndirectNv = unsafe extern "system" fn(
        command_buffer: vk::CommandBuffer,
        p_command_infos: *const VkClusterAccelerationStructureCommandsInfoNV,
    );

    /// Dynamically loaded `VK_NV_cluster_acceleration_structure` device function pointers.
    #[derive(Clone, Copy)]
    pub struct ClasDeviceLoader {
        get_build_sizes: PfnGetClasBuildSizesNv,
        cmd_build_indirect: PfnCmdBuildClasIndirectNv,
        pub scratch_align: vk::DeviceSize,
        pub cluster_align: vk::DeviceSize,
        pub blas_align: vk::DeviceSize,
        pub max_vertices_per_cluster: u32,
        pub max_triangles_per_cluster: u32,
        pub max_cluster_geometry_index: u32,
    }

    impl ClasDeviceLoader {
        /// Loads both `VK_NV_cluster_acceleration_structure` entry points from `device`.
        pub fn load(
            instance: &ash::Instance,
            device: &ash::Device,
            props: &VkPhysicalDeviceClusterAccelerationStructurePropertiesNV,
        ) -> Option<Self> {
            // SAFETY: Querying documented Khronos device proc addresses for an enabled extension.
            let p_sizes = unsafe {
                instance.get_device_proc_addr(
                    device.handle(),
                    c"vkGetClusterAccelerationStructureBuildSizesNV".as_ptr(),
                )
            }?;
            // SAFETY: Querying documented Khronos device proc addresses for an enabled extension.
            let p_build = unsafe {
                instance.get_device_proc_addr(
                    device.handle(),
                    c"vkCmdBuildClusterAccelerationStructureIndirectNV".as_ptr(),
                )
            }?;
            // SAFETY: Both function pointers match the Khronos `PFN_vk*NV` signatures verbatim.
            let (get_build_sizes, cmd_build_indirect) = unsafe {
                (
                    core::mem::transmute::<
                        unsafe extern "system" fn(),
                        PfnGetClasBuildSizesNv,
                    >(p_sizes),
                    core::mem::transmute::<
                        unsafe extern "system" fn(),
                        PfnCmdBuildClasIndirectNv,
                    >(p_build),
                )
            };
            Some(Self {
                get_build_sizes,
                cmd_build_indirect,
                scratch_align: vk::DeviceSize::from(props.cluster_scratch_byte_alignment.max(128)),
                cluster_align: vk::DeviceSize::from(props.cluster_byte_alignment.max(128)),
                blas_align: vk::DeviceSize::from(props.cluster_bottom_level_byte_alignment.max(128)),
                max_vertices_per_cluster: props.max_vertices_per_cluster,
                max_triangles_per_cluster: props.max_triangles_per_cluster,
                max_cluster_geometry_index: props.max_cluster_geometry_index,
            })
        }
    }

    /// One hardware Multi-Cluster BLAS entry spanning 1 or more consecutive CLAS clusters.
    #[derive(Clone, Copy, Debug)]
    pub struct ClasChunkBlas {
        pub vertex_start_offset: u32,
        pub vertex_count: u32,
        pub cluster_tri_stride: u32,
        pub blas_device_address: vk::DeviceAddress,
    }

    /// Cached GPU Triangle Cluster + Cluster-BLAS backing storage for a mesh slice.
    pub struct BuiltClasMeshCacheEntry {
        pub(crate) tri_cluster_storage: GpuBuffer,
        pub(crate) cluster_blas_storage: GpuBuffer,
        pub chunks: Vec<ClasChunkBlas>,
        pub cluster_count: u32,
    }

    impl BuiltClasMeshCacheEntry {
        pub fn destroy(&self, device: &ash::Device) {
            self.cluster_blas_storage.destroy(device);
            self.tri_cluster_storage.destroy(device);
        }
    }

    /// Builds real hardware Triangle Clusters and per-chunk Cluster-BLASes in a single batched
    /// one-shot GPU submission using `vkCmdBuildClusterAccelerationStructureIndirectNV`.
    #[allow(clippy::too_many_arguments)]
    pub fn build_clas_mesh_chunks(
        device: &ash::Device,
        mem_props: &vk::PhysicalDeviceMemoryProperties,
        clas: &ClasDeviceLoader,
        cmd_buf: vk::CommandBuffer,
        queue: vk::Queue,
        fence: vk::Fence,
        vertices: &[VertexData],
    ) -> Result<BuiltClasMeshCacheEntry, RhiError> {
        let valid_verts = (vertices.len() / 3) * 3;
        if valid_verts == 0 {
            return Err(RhiError::Validation(
                "cannot build CLAS from empty triangle list".to_owned(),
            ));
        }
        let max_tris_per_cluster = (clas.max_vertices_per_cluster / 3)
            .min(clas.max_triangles_per_cluster)
            .clamp(CLAS_MAX_TRIS_PER_CLUSTER, CLAS_MAX_ADAPTIVE_TRIS_PER_CLUSTER);
        let chunk_ranges = partition_triangles_into_clas_chunks_with_limit(
            0,
            valid_verts as u32,
            max_tris_per_cluster,
        );
        let cluster_count = chunk_ranges.len() as u32;
        let max_chunk_verts = chunk_ranges.iter().map(|(_, vc)| *vc).max().unwrap_or(3);
        let max_chunk_tris = (max_chunk_verts / 3).min(max_tris_per_cluster);
        let total_tris = (valid_verts / 3) as u32;
        let blas_groups = group_clas_chunks_into_multi_cluster_blases(
            &chunk_ranges,
            clas.max_cluster_geometry_index,
        );
        let blas_group_count = blas_groups.len() as u32;
        let max_clusters_per_blas = blas_groups.iter().map(|g| g.1 as u32).max().unwrap_or(1);
        let max_local_geom_idx = max_clusters_per_blas.saturating_sub(1);

        // Shared identity 16-bit index buffer `[0, 1, 2, ..., max_chunk_verts - 1]`.
        let indices: Vec<u16> = (0..max_chunk_verts).map(|i| i as u16).collect();
        let idx_buf = create_host_buffer_with_bytes(
            device,
            mem_props,
            bytemuck::cast_slice(&indices),
            vk::BufferUsageFlags::ACCELERATION_STRUCTURE_BUILD_INPUT_READ_ONLY_KHR
                | vk::BufferUsageFlags::SHADER_DEVICE_ADDRESS,
        )?;
        let vert_buf = create_host_buffer_with_bytes(
            device,
            mem_props,
            bytemuck::cast_slice(&vertices[..valid_verts]),
            vk::BufferUsageFlags::ACCELERATION_STRUCTURE_BUILD_INPUT_READ_ONLY_KHR
                | vk::BufferUsageFlags::SHADER_DEVICE_ADDRESS,
        )?;

        let geo_flags =
            VK_CLUSTER_AS_GEOMETRY_OPAQUE_BIT_NV | VK_CLUSTER_AS_GEOMETRY_CULL_DISABLE_BIT_NV;
        let v_stride = size_of::<VertexData>() as u64;
        let mut tri_infos = Vec::with_capacity(chunk_ranges.len());
        for &(c_start, c_len, _, _) in &blas_groups {
            for local_cid in 0..c_len {
                let global_cid = c_start + local_cid;
                let (vstart, vcount) = chunk_ranges[global_cid];
                let tri_count = vcount / 3;
                tri_infos.push(VkClusterAccelerationStructureBuildTriangleClusterInfoNV {
                    cluster_id: global_cid as u32,
                    cluster_flags: 0,
                    packed_counts: pack_clas_triangle_counts(
                        tri_count,
                        vcount,
                        0,
                        VK_CLUSTER_AS_INDEX_FORMAT_16BIT_NV,
                        0,
                    ),
                    base_geometry_index_and_geometry_flags: pack_clas_geometry_index_and_flags(
                        local_cid as u32,
                        geo_flags,
                    ),
                    index_buffer_stride: size_of::<u16>() as u16,
                    vertex_buffer_stride: v_stride as u16,
                    geometry_index_and_flags_buffer_stride: 0,
                    opacity_micromap_index_buffer_stride: 0,
                    index_buffer: idx_buf.device_address,
                    vertex_buffer: vert_buf.device_address + u64::from(vstart) * v_stride,
                    geometry_index_and_flags_buffer: 0,
                    opacity_micromap_array: 0,
                    opacity_micromap_index_buffer: 0,
                });
            }
        }
        // SAFETY: `VkClusterAccelerationStructureBuildTriangleClusterInfoNV` is plain `#[repr(C)]`.
        let tri_info_bytes: &[u8] = unsafe {
            core::slice::from_raw_parts(
                tri_infos.as_ptr().cast::<u8>(),
                core::mem::size_of_val(tri_infos.as_slice()),
            )
        };
        let tri_infos_buf = create_host_buffer_with_bytes(
            device,
            mem_props,
            tri_info_bytes,
            vk::BufferUsageFlags::ACCELERATION_STRUCTURE_BUILD_INPUT_READ_ONLY_KHR
                | vk::BufferUsageFlags::STORAGE_BUFFER
                | vk::BufferUsageFlags::SHADER_DEVICE_ADDRESS,
        )?;

        let mut tri_input = VkClusterAccelerationStructureTriangleClusterInputNV {
            vertex_format: vk::Format::R32G32B32_SFLOAT.as_raw(),
            max_geometry_index_value: max_local_geom_idx,
            max_cluster_unique_geometry_count: 1,
            max_cluster_triangle_count: max_chunk_tris,
            max_cluster_vertex_count: max_chunk_verts,
            max_total_triangle_count: total_tris,
            max_total_vertex_count: valid_verts as u32,
            min_position_truncate_bit_count: 0,
            ..Default::default()
        };
        let tri_input_info = VkClusterAccelerationStructureInputInfoNV {
            s_type: VK_STRUCTURE_TYPE_CLUSTER_ACCELERATION_STRUCTURE_INPUT_INFO_NV,
            p_next: core::ptr::null_mut(),
            max_acceleration_structure_count: cluster_count,
            flags: vk::BuildAccelerationStructureFlagsKHR::PREFER_FAST_TRACE.as_raw(),
            op_type: VK_CLUSTER_AS_OP_TYPE_BUILD_TRIANGLE_CLUSTER_NV,
            op_mode: VK_CLUSTER_AS_OP_MODE_IMPLICIT_DESTINATIONS_NV,
            op_input: (&mut tri_input as *mut VkClusterAccelerationStructureTriangleClusterInputNV)
                .cast(),
        };
        let mut tri_sizes = vk::AccelerationStructureBuildSizesInfoKHR::default();
        // SAFETY: Valid input struct queried on device supporting `VK_NV_cluster_acceleration_structure`.
        unsafe { (clas.get_build_sizes)(device.handle(), &tri_input_info, &mut tri_sizes) };

        let tri_cluster_storage = create_buffer(
            device,
            mem_props,
            tri_sizes.acceleration_structure_size.max(256) + clas.cluster_align,
            vk::BufferUsageFlags::ACCELERATION_STRUCTURE_STORAGE_KHR
                | vk::BufferUsageFlags::SHADER_DEVICE_ADDRESS,
            vk::MemoryPropertyFlags::DEVICE_LOCAL,
        )?;
        let tri_scratch = create_buffer(
            device,
            mem_props,
            tri_sizes.build_scratch_size.max(256) + clas.scratch_align,
            vk::BufferUsageFlags::STORAGE_BUFFER | vk::BufferUsageFlags::SHADER_DEVICE_ADDRESS,
            vk::MemoryPropertyFlags::DEVICE_LOCAL,
        )?;
        let cluster_addrs_size = (u64::from(cluster_count) * 8).max(16);
        let cluster_addrs_buf = create_buffer(
            device,
            mem_props,
            cluster_addrs_size,
            vk::BufferUsageFlags::ACCELERATION_STRUCTURE_BUILD_INPUT_READ_ONLY_KHR
                | vk::BufferUsageFlags::STORAGE_BUFFER
                | vk::BufferUsageFlags::SHADER_DEVICE_ADDRESS,
            vk::MemoryPropertyFlags::DEVICE_LOCAL,
        )?;
        let cluster_sizes_buf = create_buffer(
            device,
            mem_props,
            (u64::from(cluster_count) * 4).max(16),
            vk::BufferUsageFlags::STORAGE_BUFFER | vk::BufferUsageFlags::SHADER_DEVICE_ADDRESS,
            vk::MemoryPropertyFlags::DEVICE_LOCAL,
        )?;

        let mut blas_infos = Vec::with_capacity(blas_groups.len());
        for &(c_start, c_len, _, _) in &blas_groups {
            blas_infos.push(VkClusterAccelerationStructureBuildClustersBottomLevelInfoNV {
                cluster_references_count: c_len as u32,
                cluster_references_stride: 8,
                cluster_references: cluster_addrs_buf.device_address + (c_start as u64) * 8,
            });
        }
        // SAFETY: `VkClusterAccelerationStructureBuildClustersBottomLevelInfoNV` is plain `#[repr(C)]`.
        let blas_info_bytes: &[u8] = unsafe {
            core::slice::from_raw_parts(
                blas_infos.as_ptr().cast::<u8>(),
                core::mem::size_of_val(blas_infos.as_slice()),
            )
        };
        let blas_infos_buf = create_host_buffer_with_bytes(
            device,
            mem_props,
            blas_info_bytes,
            vk::BufferUsageFlags::ACCELERATION_STRUCTURE_BUILD_INPUT_READ_ONLY_KHR
                | vk::BufferUsageFlags::STORAGE_BUFFER
                | vk::BufferUsageFlags::SHADER_DEVICE_ADDRESS,
        )?;

        let mut blas_input = VkClusterAccelerationStructureClustersBottomLevelInputNV {
            max_total_cluster_count: cluster_count,
            max_cluster_count_per_acceleration_structure: max_clusters_per_blas,
            ..Default::default()
        };
        let blas_input_info = VkClusterAccelerationStructureInputInfoNV {
            s_type: VK_STRUCTURE_TYPE_CLUSTER_ACCELERATION_STRUCTURE_INPUT_INFO_NV,
            p_next: core::ptr::null_mut(),
            max_acceleration_structure_count: blas_group_count,
            flags: vk::BuildAccelerationStructureFlagsKHR::PREFER_FAST_TRACE.as_raw(),
            op_type: VK_CLUSTER_AS_OP_TYPE_BUILD_CLUSTERS_BOTTOM_LEVEL_NV,
            op_mode: VK_CLUSTER_AS_OP_MODE_IMPLICIT_DESTINATIONS_NV,
            op_input: (&mut blas_input
                as *mut VkClusterAccelerationStructureClustersBottomLevelInputNV)
                .cast(),
        };
        let mut blas_sizes = vk::AccelerationStructureBuildSizesInfoKHR::default();
        // SAFETY: Querying Multi-Cluster BLAS build sizes for `blas_group_count` BLASes.
        unsafe { (clas.get_build_sizes)(device.handle(), &blas_input_info, &mut blas_sizes) };

        let blas_addrs_size = (u64::from(blas_group_count) * 8).max(16);
        let cluster_blas_storage = create_buffer(
            device,
            mem_props,
            blas_sizes.acceleration_structure_size.max(256) + clas.blas_align,
            vk::BufferUsageFlags::ACCELERATION_STRUCTURE_STORAGE_KHR
                | vk::BufferUsageFlags::SHADER_DEVICE_ADDRESS,
            vk::MemoryPropertyFlags::DEVICE_LOCAL,
        )?;
        let blas_scratch = create_buffer(
            device,
            mem_props,
            blas_sizes.build_scratch_size.max(256) + clas.scratch_align,
            vk::BufferUsageFlags::STORAGE_BUFFER | vk::BufferUsageFlags::SHADER_DEVICE_ADDRESS,
            vk::MemoryPropertyFlags::DEVICE_LOCAL,
        )?;
        let blas_addrs_buf = create_buffer(
            device,
            mem_props,
            blas_addrs_size,
            vk::BufferUsageFlags::STORAGE_BUFFER | vk::BufferUsageFlags::SHADER_DEVICE_ADDRESS,
            vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT,
        )?;
        let blas_sizes_buf = create_buffer(
            device,
            mem_props,
            (u64::from(blas_group_count) * 4).max(16),
            vk::BufferUsageFlags::STORAGE_BUFFER | vk::BufferUsageFlags::SHADER_DEVICE_ADDRESS,
            vk::MemoryPropertyFlags::DEVICE_LOCAL,
        )?;

        let tri_cmds = VkClusterAccelerationStructureCommandsInfoNV {
            s_type: VK_STRUCTURE_TYPE_CLUSTER_ACCELERATION_STRUCTURE_COMMANDS_INFO_NV,
            p_next: core::ptr::null_mut(),
            input: tri_input_info,
            dst_implicit_data: align_up(tri_cluster_storage.device_address, clas.cluster_align),
            scratch_data: align_up(tri_scratch.device_address, clas.scratch_align),
            dst_addresses_array: VkClasStridedAddressRegion {
                device_address: cluster_addrs_buf.device_address,
                stride: 8,
                size: u64::from(cluster_count) * 8,
            },
            dst_sizes_array: VkClasStridedAddressRegion {
                device_address: cluster_sizes_buf.device_address,
                stride: 4,
                size: u64::from(cluster_count) * 4,
            },
            src_infos_array: VkClasStridedAddressRegion {
                device_address: tri_infos_buf.device_address,
                stride: size_of::<VkClusterAccelerationStructureBuildTriangleClusterInfoNV>() as u64,
                size: tri_info_bytes.len() as u64,
            },
            src_infos_count: 0,
            address_resolution_flags: 0,
        };
        let blas_cmds = VkClusterAccelerationStructureCommandsInfoNV {
            s_type: VK_STRUCTURE_TYPE_CLUSTER_ACCELERATION_STRUCTURE_COMMANDS_INFO_NV,
            p_next: core::ptr::null_mut(),
            input: blas_input_info,
            dst_implicit_data: align_up(cluster_blas_storage.device_address, clas.blas_align),
            scratch_data: align_up(blas_scratch.device_address, clas.scratch_align),
            dst_addresses_array: VkClasStridedAddressRegion {
                device_address: blas_addrs_buf.device_address,
                stride: 8,
                size: u64::from(blas_group_count) * 8,
            },
            dst_sizes_array: VkClasStridedAddressRegion {
                device_address: blas_sizes_buf.device_address,
                stride: 4,
                size: u64::from(blas_group_count) * 4,
            },
            src_infos_array: VkClasStridedAddressRegion {
                device_address: blas_infos_buf.device_address,
                stride: size_of::<VkClusterAccelerationStructureBuildClustersBottomLevelInfoNV>()
                    as u64,
                size: blas_info_bytes.len() as u64,
            },
            src_infos_count: 0,
            address_resolution_flags: 0,
        };

        // Record batched Triangle Cluster build -> barrier -> Cluster-BLAS build -> HOST_READ barrier.
        // SAFETY: All buffers and aligned addresses remain valid until fence wait completes.
        let submit_res = (|| -> Result<(), RhiError> {
            unsafe {
                device
                    .reset_command_buffer(cmd_buf, vk::CommandBufferResetFlags::empty())
                    .map_err(|e| vk_err("reset_command_buffer(clas)", e))?;
                device
                    .begin_command_buffer(
                        cmd_buf,
                        &vk::CommandBufferBeginInfo::default()
                            .flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT),
                    )
                    .map_err(|e| vk_err("begin_command_buffer(clas)", e))?;
                (clas.cmd_build_indirect)(cmd_buf, &tri_cmds);
            }
            cmd_mem_barrier2(
                device,
                cmd_buf,
                vk::PipelineStageFlags2::ACCELERATION_STRUCTURE_BUILD_KHR,
                vk::AccessFlags2::ACCELERATION_STRUCTURE_WRITE_KHR
                    | vk::AccessFlags2::SHADER_WRITE,
                vk::PipelineStageFlags2::ACCELERATION_STRUCTURE_BUILD_KHR,
                vk::AccessFlags2::ACCELERATION_STRUCTURE_READ_KHR
                    | vk::AccessFlags2::SHADER_READ,
            );
            // SAFETY: Triangle cluster addresses are now visible for Cluster-BLAS build.
            unsafe {
                (clas.cmd_build_indirect)(cmd_buf, &blas_cmds);
            }
            cmd_mem_barrier2(
                device,
                cmd_buf,
                vk::PipelineStageFlags2::ACCELERATION_STRUCTURE_BUILD_KHR,
                vk::AccessFlags2::ACCELERATION_STRUCTURE_WRITE_KHR
                    | vk::AccessFlags2::SHADER_WRITE,
                vk::PipelineStageFlags2::HOST | vk::PipelineStageFlags2::ACCELERATION_STRUCTURE_BUILD_KHR,
                vk::AccessFlags2::HOST_READ | vk::AccessFlags2::ACCELERATION_STRUCTURE_READ_KHR,
            );
            // SAFETY: End recording, submit, and wait until CLAS GPU addresses are visible.
            unsafe {
                device
                    .end_command_buffer(cmd_buf)
                    .map_err(|e| vk_err("end_command_buffer(clas)", e))?;
                device
                    .reset_fences(&[fence])
                    .map_err(|e| vk_err("reset_fences(clas)", e))?;
                let cbs = [cmd_buf];
                let submit = [vk::SubmitInfo::default().command_buffers(&cbs)];
                device
                    .queue_submit(queue, &submit, fence)
                    .map_err(|e| vk_err("queue_submit(clas)", e))?;
                device
                    .wait_for_fences(&[fence], true, u64::MAX)
                    .map_err(|e| vk_err("wait_for_fences(clas)", e))?;
            }
            Ok(())
        })();

        let mut addrs = vec![0_u64; blas_group_count as usize];
        let read_res = if submit_res.is_ok() {
            // SAFETY: `blas_addrs_buf` is `HOST_VISIBLE | HOST_COHERENT` and fence completed.
            unsafe {
                let len_bytes = (blas_group_count as usize) * 8;
                match device.map_memory(
                    blas_addrs_buf.memory,
                    0,
                    len_bytes as vk::DeviceSize,
                    vk::MemoryMapFlags::empty(),
                ) {
                    Ok(ptr) => {
                        core::ptr::copy_nonoverlapping(
                            ptr.cast::<u8>(),
                            addrs.as_mut_ptr().cast::<u8>(),
                            len_bytes,
                        );
                        device.unmap_memory(blas_addrs_buf.memory);
                        Ok(())
                    }
                    Err(e) => Err(vk_err("map_memory(clas_blas_addrs)", e)),
                }
            }
        } else {
            Ok(())
        };

        // Always release temporary build buffers cleanly.
        blas_sizes_buf.destroy(device);
        blas_addrs_buf.destroy(device);
        blas_scratch.destroy(device);
        blas_infos_buf.destroy(device);
        cluster_sizes_buf.destroy(device);
        cluster_addrs_buf.destroy(device);
        tri_scratch.destroy(device);
        tri_infos_buf.destroy(device);
        vert_buf.destroy(device);
        idx_buf.destroy(device);

        if let Err(err) = submit_res.and(read_res) {
            cluster_blas_storage.destroy(device);
            tri_cluster_storage.destroy(device);
            return Err(err);
        }

        let mut chunks = Vec::with_capacity(blas_groups.len());
        for (&(_, _, g_vstart, g_vcount), &addr) in blas_groups.iter().zip(addrs.iter()) {
            if addr == 0 {
                cluster_blas_storage.destroy(device);
                tri_cluster_storage.destroy(device);
                return Err(RhiError::Backend(
                    "VK_NV_cluster_acceleration_structure returned null Cluster-BLAS device address"
                        .to_owned(),
                ));
            }
            chunks.push(ClasChunkBlas {
                vertex_start_offset: g_vstart,
                vertex_count: g_vcount,
                cluster_tri_stride: max_tris_per_cluster,
                blas_device_address: addr,
            });
        }

        Ok(BuiltClasMeshCacheEntry {
            tri_cluster_storage,
            cluster_blas_storage,
            chunks,
            cluster_count,
        })
    }
}

#[cfg(any(target_os = "windows", target_os = "linux"))]
pub use native_clas::{build_clas_mesh_chunks, BuiltClasMeshCacheEntry, ClasChunkBlas, ClasDeviceLoader};
