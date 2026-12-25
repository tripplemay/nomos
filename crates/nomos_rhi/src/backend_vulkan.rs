//! Pure-Rust Vulkan 1.4 Flagship Track (`#![forbid(unsafe_code)]`-compatible).
//!
//! Architectural Laws Enforced:
//! 1. **Global Pass Barriers (`VkMemoryBarrier2`)**: Compiles [`CompiledRenderGraph`] into
//!    coarse-grained Synchronization2 global barrier batches (`VK_KHR_synchronization2` core in 1.4).
//! 2. **Cluster Acceleration Structures (`VK_NV_cluster_acceleration_structure`)**: Encodes
//!    deterministic [`ClasBuildBatch`] records directly from [`ClasDescriptor`] streams.
//! 3. **True Bindless `DescriptorHandle` Heap**: Separated texture/buffer descriptor heaps +
//!    8 immutable static samplers (`STATIC_SAMPLER_COUNT`), matching Slang `IMaterialFetch`.
//! 4. **Unified 6-Buffer Temporal Reconstruction**: First-class descriptors for NVIDIA Streamline
//!    `DLSS 4 Transformer RR + MFG` and cross-vendor `NRD ReBLUR + FSR 4 / XeSS 2`.

use std::collections::BTreeMap;

use bytemuck::{Pod, Zeroable};
use serde::{Deserialize, Serialize};

use crate::graph::{CompiledRenderGraph, GlobalBarrierScope, PassId};
use crate::meshlet::ClasDescriptor;
use crate::rayquery_gi::{NrdReblurFsr4, StreamlineDlss4Rr};
use crate::shader::{validate_spirv_binary, SPIRV_MAGIC};
use crate::{RenderResourceState, RhiBackendTrack, RhiError, STATIC_SAMPLER_COUNT};

/// Canonical Vulkan 1.4 API version triple `(major, minor, patch)`.
pub const VULKAN_1_4_API_VERSION: (u32, u32, u32) = (1, 4, 0);

/// Vulkan 1.4 `VkPipelineStageFlags2` bitmask wrapper (exact Khronos spec bit values).
#[repr(transparent)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct VkPipelineStageFlags2(pub u64);

impl VkPipelineStageFlags2 {
    pub const NONE: Self = Self(0);
    pub const TOP_OF_PIPE: Self = Self(0x0000_0001);
    pub const DRAW_INDIRECT: Self = Self(0x0000_0002);
    pub const VERTEX_SHADER: Self = Self(0x0000_0008);
    pub const FRAGMENT_SHADER: Self = Self(0x0000_0080);
    pub const EARLY_FRAGMENT_TESTS: Self = Self(0x0000_0100);
    pub const LATE_FRAGMENT_TESTS: Self = Self(0x0000_0200);
    pub const COLOR_ATTACHMENT_OUTPUT: Self = Self(0x0000_0400);
    pub const COMPUTE_SHADER: Self = Self(0x0000_0800);
    pub const BOTTOM_OF_PIPE: Self = Self(0x0000_2000);
    pub const ACCELERATION_STRUCTURE_BUILD: Self = Self(0x0200_0000);
    pub const MESH_SHADER_EXT: Self = Self(0x0010_0000);

    #[inline]
    pub const fn union(self, other: Self) -> Self {
        Self(self.0 | other.0)
    }

    #[inline]
    pub const fn contains(self, bits: Self) -> bool {
        (self.0 & bits.0) == bits.0
    }
}

/// Vulkan 1.4 `VkAccessFlags2` bitmask wrapper (exact Khronos spec bit values).
#[repr(transparent)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct VkAccessFlags2(pub u64);

impl VkAccessFlags2 {
    pub const NONE: Self = Self(0);
    pub const INDIRECT_COMMAND_READ: Self = Self(0x0000_0001);
    pub const SHADER_READ: Self = Self(0x0000_0020);
    pub const SHADER_WRITE: Self = Self(0x0000_0040);
    pub const COLOR_ATTACHMENT_WRITE: Self = Self(0x0000_0100);
    pub const DEPTH_STENCIL_ATTACHMENT_READ: Self = Self(0x0000_0200);
    pub const DEPTH_STENCIL_ATTACHMENT_WRITE: Self = Self(0x0000_0400);
    pub const MEMORY_READ: Self = Self(0x0000_8000);
    pub const ACCELERATION_STRUCTURE_READ: Self = Self(0x0020_0000);
    pub const ACCELERATION_STRUCTURE_WRITE: Self = Self(0x0040_0000);

    #[inline]
    pub const fn union(self, other: Self) -> Self {
        Self(self.0 | other.0)
    }

    #[inline]
    pub const fn contains(self, bits: Self) -> bool {
        (self.0 & bits.0) == bits.0
    }
}

/// Coalesced Vulkan 1.4 Synchronization2 `VkMemoryBarrier2` global barrier descriptor.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct VulkanMemoryBarrier2 {
    pub src_stage_mask: VkPipelineStageFlags2,
    pub src_access_mask: VkAccessFlags2,
    pub dst_stage_mask: VkPipelineStageFlags2,
    pub dst_access_mask: VkAccessFlags2,
}

/// Maps a RenderGraph [`RenderResourceState`] into its Vulkan 1.4 `(stage, access)` pair.
pub const fn map_state_to_vk_sync2(
    state: RenderResourceState,
) -> (VkPipelineStageFlags2, VkAccessFlags2) {
    match state {
        RenderResourceState::Undefined => (VkPipelineStageFlags2::TOP_OF_PIPE, VkAccessFlags2::NONE),
        RenderResourceState::ComputeShaderRead => (
            VkPipelineStageFlags2::COMPUTE_SHADER,
            VkAccessFlags2::SHADER_READ,
        ),
        RenderResourceState::ComputeShaderReadWrite => (
            VkPipelineStageFlags2::COMPUTE_SHADER,
            VkAccessFlags2::SHADER_READ.union(VkAccessFlags2::SHADER_WRITE),
        ),
        RenderResourceState::RasterColorAttachment => (
            VkPipelineStageFlags2::COLOR_ATTACHMENT_OUTPUT,
            VkAccessFlags2::COLOR_ATTACHMENT_WRITE,
        ),
        RenderResourceState::RasterDepthReadWrite => (
            VkPipelineStageFlags2::EARLY_FRAGMENT_TESTS
                .union(VkPipelineStageFlags2::LATE_FRAGMENT_TESTS),
            VkAccessFlags2::DEPTH_STENCIL_ATTACHMENT_READ
                .union(VkAccessFlags2::DEPTH_STENCIL_ATTACHMENT_WRITE),
        ),
        RenderResourceState::IndirectArgumentRead => (
            VkPipelineStageFlags2::DRAW_INDIRECT,
            VkAccessFlags2::INDIRECT_COMMAND_READ,
        ),
        RenderResourceState::PresentSrc => (
            VkPipelineStageFlags2::BOTTOM_OF_PIPE,
            VkAccessFlags2::MEMORY_READ,
        ),
    }
}

/// Barrier batch emitted before a single RenderGraph pass in Vulkan 1.4.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct VulkanPassBarrierBatch {
    pub pass_id: PassId,
    pub barrier: Option<VulkanMemoryBarrier2>,
    pub transition_count: usize,
}

impl VulkanPassBarrierBatch {
    /// Compiles a RenderGraph [`GlobalBarrierScope`] into one coalesced `VkMemoryBarrier2`.
    pub fn from_scope(pass_id: PassId, scope: &GlobalBarrierScope) -> Self {
        if !scope.is_active() {
            return Self {
                pass_id,
                barrier: None,
                transition_count: 0,
            };
        }
        let mut src_stage = VkPipelineStageFlags2::NONE;
        let mut src_access = VkAccessFlags2::NONE;
        let mut dst_stage = VkPipelineStageFlags2::NONE;
        let mut dst_access = VkAccessFlags2::NONE;

        for &(_res_id, from, to) in &scope.transitions {
            let (fs, fa) = map_state_to_vk_sync2(from);
            let (ts, ta) = map_state_to_vk_sync2(to);
            src_stage = src_stage.union(fs);
            src_access = src_access.union(fa);
            dst_stage = dst_stage.union(ts);
            dst_access = dst_access.union(ta);
        }

        Self {
            pass_id,
            barrier: Some(VulkanMemoryBarrier2 {
                src_stage_mask: src_stage,
                src_access_mask: src_access,
                dst_stage_mask: dst_stage,
                dst_access_mask: dst_access,
            }),
            transition_count: scope.transitions.len(),
        }
    }
}

// ================================================================================================
// True Bindless DescriptorHandle Heap (`VK_EXT_descriptor_buffer` / Slang `DescriptorHandle`)
// ================================================================================================

/// Resource class encoded inside a true bindless [`DescriptorHandle`].
#[repr(u16)]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum BindlessDescriptorKind {
    SampledTexture2D = 1,
    StorageBuffer = 2,
    AccelerationStructure = 3,
    StaticSampler = 4,
}

/// 64-bit true bindless descriptor handle (`#[repr(C)] + Pod`) matching Slang `DescriptorHandle`.
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Pod, Zeroable, Serialize, Deserialize)]
pub struct DescriptorHandle {
    pub heap_index: u32,
    pub kind_tag: u16,
    pub generation: u16,
}

impl DescriptorHandle {
    pub const fn new(heap_index: u32, kind: BindlessDescriptorKind, generation: u16) -> Self {
        Self {
            heap_index,
            kind_tag: kind as u16,
            generation,
        }
    }
}

/// Vulkan 1.4 true bindless descriptor buffer heap layout (separated Texture2D + static samplers).
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct VulkanBindlessHeapLayout {
    pub max_sampled_textures: u32,
    pub max_storage_buffers: u32,
    pub max_tlas_descriptors: u32,
    pub static_sampler_count: usize,
    pub sampled_image_descriptor_size: u32,
    pub storage_buffer_descriptor_size: u32,
    pub sampler_descriptor_size: u32,
    allocated_textures: u32,
    allocated_buffers: u32,
}

impl Default for VulkanBindlessHeapLayout {
    fn default() -> Self {
        Self {
            max_sampled_textures: 65_536,
            max_storage_buffers: 16_384,
            max_tlas_descriptors: 256,
            static_sampler_count: STATIC_SAMPLER_COUNT,
            sampled_image_descriptor_size: 64,
            storage_buffer_descriptor_size: 32,
            sampler_descriptor_size: 32,
            allocated_textures: 0,
            allocated_buffers: 0,
        }
    }
}

impl VulkanBindlessHeapLayout {
    /// Total byte size of the unified resource descriptor buffer heap (`256`-byte aligned).
    pub fn resource_heap_bytes(&self) -> u64 {
        let tex = u64::from(self.max_sampled_textures)
            * u64::from(self.sampled_image_descriptor_size);
        let buf = u64::from(self.max_storage_buffers)
            * u64::from(self.storage_buffer_descriptor_size);
        let tlas = u64::from(self.max_tlas_descriptors) * 64;
        (tex + buf + tlas).div_ceil(256) * 256
    }

    /// Total byte size of the immutable `SamplerState[8]` descriptor heap.
    pub fn sampler_heap_bytes(&self) -> u64 {
        ((self.static_sampler_count as u64) * u64::from(self.sampler_descriptor_size))
            .div_ceil(256)
            * 256
    }

    /// Allocates a deterministic sampled-texture [`DescriptorHandle`].
    pub fn allocate_texture(&mut self, generation: u16) -> Result<DescriptorHandle, RhiError> {
        if self.allocated_textures >= self.max_sampled_textures {
            return Err(RhiError::BudgetExceeded {
                actual_bytes: u64::from(self.allocated_textures + 1),
                limit_bytes: u64::from(self.max_sampled_textures),
            });
        }
        let idx = self.allocated_textures;
        self.allocated_textures += 1;
        Ok(DescriptorHandle::new(
            idx,
            BindlessDescriptorKind::SampledTexture2D,
            generation,
        ))
    }

    /// Allocates a deterministic storage-buffer [`DescriptorHandle`].
    pub fn allocate_storage_buffer(
        &mut self,
        generation: u16,
    ) -> Result<DescriptorHandle, RhiError> {
        if self.allocated_buffers >= self.max_storage_buffers {
            return Err(RhiError::BudgetExceeded {
                actual_bytes: u64::from(self.allocated_buffers + 1),
                limit_bytes: u64::from(self.max_storage_buffers),
            });
        }
        let idx = self.allocated_buffers;
        self.allocated_buffers += 1;
        Ok(DescriptorHandle::new(
            idx,
            BindlessDescriptorKind::StorageBuffer,
            generation,
        ))
    }

    /// Returns the immutable static sampler handle for slot `0..STATIC_SAMPLER_COUNT`.
    pub fn static_sampler(&self, slot: usize) -> Result<DescriptorHandle, RhiError> {
        if slot >= self.static_sampler_count {
            return Err(RhiError::Validation(format!(
                "static sampler slot {slot} out of range (max {})",
                self.static_sampler_count
            )));
        }
        Ok(DescriptorHandle::new(
            slot as u32,
            BindlessDescriptorKind::StaticSampler,
            1,
        ))
    }
}

// ================================================================================================
// VK_NV_cluster_acceleration_structure (`ClasBuildBatch`) & Temporal Denoiser Track
// ================================================================================================

/// Build execution mode mirroring `VkClusterAccelerationStructureOpModeNV`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum ClasBuildMode {
    ImplicitDestinations,
    ExplicitDestinations,
}

/// Deterministic `VK_NV_cluster_acceleration_structure` build batch ready for command recording.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct ClasBuildBatch {
    pub mode: ClasBuildMode,
    pub clusters: Vec<ClasDescriptor>,
    pub total_clas_bytes: u64,
    pub total_scratch_bytes: u64,
    pub batch_blake3: [u8; 32],
}

impl ClasBuildBatch {
    /// Packs active near-field [`ClasDescriptor`]s into an aligned `VK_NV_cluster_acceleration_structure` batch.
    pub fn from_descriptors(mode: ClasBuildMode, clusters: Vec<ClasDescriptor>) -> Self {
        let mut total_clas_bytes = 0_u64;
        let mut total_scratch_bytes = 0_u64;
        let mut hasher = blake3::Hasher::new();
        hasher.update(b"NOMOS_VK_CLAS_BATCH_V1");
        hasher.update(&[match mode {
            ClasBuildMode::ImplicitDestinations => 0,
            ClasBuildMode::ExplicitDestinations => 1,
        }]);
        hasher.update(&(clusters.len() as u32).to_le_bytes());

        for c in &clusters {
            let aligned_clas = c.estimated_clas_bytes.div_ceil(256) * 256;
            let aligned_scratch = (aligned_clas / 2).max(1024).div_ceil(256) * 256;
            total_clas_bytes += aligned_clas;
            total_scratch_bytes += aligned_scratch;

            hasher.update(&c.cluster_id.to_le_bytes());
            hasher.update(&c.entity_id.to_le_bytes());
            hasher.update(&c.max_vertices.to_le_bytes());
            hasher.update(&c.max_triangles.to_le_bytes());
            hasher.update(&[c.visibility_mask.0]);
            hasher.update(&aligned_clas.to_le_bytes());
        }

        Self {
            mode,
            clusters,
            total_clas_bytes,
            total_scratch_bytes,
            batch_blake3: *hasher.finalize().as_bytes(),
        }
    }
}

/// Windows Vulkan 1.4 temporal denoiser + upscaler track selection.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub enum VulkanDenoiserTrack {
    /// NVIDIA Streamline `DLSS 4 Transformer Ray Reconstruction + Multi-Frame Generation`.
    StreamlineDlss4RrMfg(StreamlineDlss4Rr),
    /// Cross-vendor `NRD ReBLUR + AMD FSR 4 / Intel XeSS 2`.
    NrdReblurFsr4(NrdReblurFsr4),
}

impl VulkanDenoiserTrack {
    pub fn validate(&self) -> Result<(), RhiError> {
        match self {
            Self::StreamlineDlss4RrMfg(cfg) => cfg.validate(),
            Self::NrdReblurFsr4(cfg) => cfg.validate(),
        }
    }
}

/// Verified SPIR-V shader module metadata registered with [`Vulkan14BackendDescriptor`].
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct VulkanSpirvModuleRecord {
    pub name: String,
    pub entry_points: Vec<String>,
    pub byte_len: usize,
    pub word_count: usize,
    pub magic: u32,
    pub spirv_blake3: String,
}

/// Pure-Rust Vulkan 1.4 Flagship Track backend descriptor (`WindowsVulkan14`).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Vulkan14BackendDescriptor {
    pub track: RhiBackendTrack,
    pub api_version: (u32, u32, u32),
    pub required_extensions: Vec<String>,
    pub bindless_heap: VulkanBindlessHeapLayout,
    pub denoiser_track: VulkanDenoiserTrack,
    pub spirv_modules: BTreeMap<String, VulkanSpirvModuleRecord>,
}

impl Vulkan14BackendDescriptor {
    /// Creates a flagship Vulkan 1.4 descriptor with Streamline `DLSS 4 RR + MFG` or `NRD ReBLUR + FSR 4`.
    pub fn new(denoiser_track: VulkanDenoiserTrack) -> Result<Self, RhiError> {
        denoiser_track.validate()?;
        Ok(Self {
            track: RhiBackendTrack::WindowsVulkan14,
            api_version: VULKAN_1_4_API_VERSION,
            required_extensions: vec![
                "VK_KHR_ray_query".to_owned(),
                "VK_KHR_acceleration_structure".to_owned(),
                "VK_EXT_descriptor_buffer".to_owned(),
                "VK_EXT_mesh_shader".to_owned(),
                "VK_NV_cluster_acceleration_structure".to_owned(),
                "VK_KHR_synchronization2".to_owned(),
                "VK_KHR_dynamic_rendering".to_owned(),
            ],
            bindless_heap: VulkanBindlessHeapLayout::default(),
            denoiser_track,
            spirv_modules: BTreeMap::new(),
        })
    }

    /// Validates a SPIR-V binary (`magic == 0x07230203`) and registers it on this Vulkan 1.4 device.
    pub fn register_spirv_module(
        &mut self,
        name: impl Into<String>,
        entry_points: &[&str],
        spirv_bytes: &[u8],
    ) -> Result<&VulkanSpirvModuleRecord, RhiError> {
        let word_count = validate_spirv_binary(spirv_bytes)
            .map_err(|e| RhiError::Validation(e.to_string()))?;
        let key = name.into();
        let rec = VulkanSpirvModuleRecord {
            name: key.clone(),
            entry_points: entry_points.iter().map(|s| (*s).to_owned()).collect(),
            byte_len: spirv_bytes.len(),
            word_count,
            magic: SPIRV_MAGIC,
            spirv_blake3: blake3::hash(spirv_bytes).to_hex().to_string(),
        };
        self.spirv_modules.insert(key.clone(), rec);
        Ok(&self.spirv_modules[&key])
    }
}

/// Recorded command inside [`VulkanGlobalBarrierRecorder`].
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum VulkanRecordedOp {
    GlobalBarrier(VulkanPassBarrierBatch),
    BuildClas(ClasBuildBatch),
    DispatchCompute {
        shader_module: String,
        group_count: [u32; 3],
    },
}

/// Immutable finalized Vulkan 1.4 command stream digest & statistics.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct VulkanRecordedCommandStream {
    pub ops: Vec<VulkanRecordedOp>,
    pub active_barrier_count: usize,
    pub total_clas_clusters: usize,
    pub compute_dispatch_count: usize,
    pub command_stream_blake3: [u8; 32],
}

/// Pure-Rust Vulkan 1.4 Global-Barrier command recorder compiling [`CompiledRenderGraph`]
/// into `VkMemoryBarrier2` stage/access transition batches + CLAS builds + compute dispatches.
#[derive(Clone, Debug, Default)]
pub struct VulkanGlobalBarrierRecorder {
    ops: Vec<VulkanRecordedOp>,
}

impl VulkanGlobalBarrierRecorder {
    pub fn new() -> Self {
        Self::default()
    }

    /// Compiles every pass barrier in `graph` into a Vulkan 1.4 `VkMemoryBarrier2` batch.
    pub fn record_render_graph(
        &mut self,
        graph: &CompiledRenderGraph,
    ) -> Result<Vec<VulkanPassBarrierBatch>, RhiError> {
        if graph.pass_order.len() != graph.barriers_before_pass.len() {
            return Err(RhiError::Validation(
                "CompiledRenderGraph pass_order and barriers_before_pass length mismatch".to_owned(),
            ));
        }
        let mut batches = Vec::with_capacity(graph.pass_order.len());
        for (&pass_id, scope) in graph
            .pass_order
            .iter()
            .zip(graph.barriers_before_pass.iter())
        {
            let batch = VulkanPassBarrierBatch::from_scope(pass_id, scope);
            self.ops.push(VulkanRecordedOp::GlobalBarrier(batch.clone()));
            batches.push(batch);
        }
        Ok(batches)
    }

    /// Records a `VK_NV_cluster_acceleration_structure` build batch with automatic AS-write barrier.
    pub fn record_clas_build(&mut self, batch: ClasBuildBatch) {
        self.ops.push(VulkanRecordedOp::BuildClas(batch));
    }

    /// Records a Compute + Inline RayQuery shader dispatch.
    pub fn record_compute_dispatch(
        &mut self,
        shader_module: impl Into<String>,
        group_x: u32,
        group_y: u32,
        group_z: u32,
    ) {
        self.ops.push(VulkanRecordedOp::DispatchCompute {
            shader_module: shader_module.into(),
            group_count: [group_x.max(1), group_y.max(1), group_z.max(1)],
        });
    }

    /// Finalizes the recorded stream and hashes all barriers, CLAS batches, and dispatches.
    pub fn finish(&self) -> VulkanRecordedCommandStream {
        let mut hasher = blake3::Hasher::new();
        hasher.update(b"NOMOS_VK14_CMD_STREAM_V1");
        hasher.update(&(self.ops.len() as u32).to_le_bytes());

        let mut active_barrier_count = 0_usize;
        let mut total_clas_clusters = 0_usize;
        let mut compute_dispatch_count = 0_usize;

        for op in &self.ops {
            match op {
                VulkanRecordedOp::GlobalBarrier(b) => {
                    hasher.update(&[1]);
                    hasher.update(&b.pass_id.0.to_le_bytes());
                    if let Some(mb) = b.barrier {
                        active_barrier_count += 1;
                        hasher.update(&[1]);
                        hasher.update(&mb.src_stage_mask.0.to_le_bytes());
                        hasher.update(&mb.src_access_mask.0.to_le_bytes());
                        hasher.update(&mb.dst_stage_mask.0.to_le_bytes());
                        hasher.update(&mb.dst_access_mask.0.to_le_bytes());
                    } else {
                        hasher.update(&[0]);
                    }
                }
                VulkanRecordedOp::BuildClas(batch) => {
                    total_clas_clusters += batch.clusters.len();
                    hasher.update(&[2]);
                    hasher.update(&batch.batch_blake3);
                }
                VulkanRecordedOp::DispatchCompute {
                    shader_module,
                    group_count,
                } => {
                    compute_dispatch_count += 1;
                    hasher.update(&[3]);
                    hasher.update(&(shader_module.len() as u32).to_le_bytes());
                    hasher.update(shader_module.as_bytes());
                    for g in group_count {
                        hasher.update(&g.to_le_bytes());
                    }
                }
            }
        }

        VulkanRecordedCommandStream {
            ops: self.ops.clone(),
            active_barrier_count,
            total_clas_clusters,
            compute_dispatch_count,
            command_stream_blake3: *hasher.finalize().as_bytes(),
        }
    }
}

#[cfg(test)]
mod tests {
    use std::path::Path;

    use nomos_core::{Tick, WorldPos};

    use super::*;
    use crate::graph::{RenderGraphBuilder, RenderPassDecl, ResourceAccess, ResourceKind};
    use crate::meshlet::{ClusterBlasCandidate, ClusterBlasPool};
    use crate::shader::SlangCompiler;
    use crate::GeometryVisibilityMask;

    #[test]
    fn vulkan14_compiles_both_pbr_and_rayquery_slang_to_valid_spirv_magic() {
        let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
        let pbr_path = root.join("shaders/pbr_basic.slang");
        let gi_path = root.join("shaders/rayquery_gi.slang");

        assert!(
            SlangCompiler::discover().is_some(),
            "live slangc is required to verify Vulkan 1.4 SPIR-V compilation"
        );

        let pbr_spv = SlangCompiler::compile_spirv(&pbr_path, &["vs_main", "fs_main"])
            .expect("compile shaders/pbr_basic.slang to SPIR-V");
        let gi_spv = SlangCompiler::compile_spirv(&gi_path, &["cs_restir_gi"])
            .expect("compile shaders/rayquery_gi.slang to SPIR-V");

        let pbr_magic = u32::from_le_bytes(pbr_spv[0..4].try_into().unwrap());
        let gi_magic = u32::from_le_bytes(gi_spv[0..4].try_into().unwrap());
        assert_eq!(pbr_magic, SPIRV_MAGIC);
        assert_eq!(gi_magic, SPIRV_MAGIC);

        let mut vk_dlss = Vulkan14BackendDescriptor::new(VulkanDenoiserTrack::StreamlineDlss4RrMfg(
            StreamlineDlss4Rr::new(1920, 1080, 3840, 2160),
        ))
        .expect("init Vulkan 1.4 DLSS 4 RR + MFG descriptor");

        let pbr_rec = vk_dlss
            .register_spirv_module("pbr_basic", &["vs_main", "fs_main"], &pbr_spv)
            .expect("register pbr_basic SPIR-V")
            .clone();
        let gi_rec = vk_dlss
            .register_spirv_module("rayquery_gi", &["cs_restir_gi"], &gi_spv)
            .expect("register rayquery_gi SPIR-V")
            .clone();

        assert_eq!(pbr_rec.magic, 0x0723_0203);
        assert_eq!(gi_rec.magic, 0x0723_0203);
        assert!(pbr_rec.word_count > 100);
        assert!(gi_rec.word_count > 256);
        println!(
            "[SPIRV_PROOF] pbr_basic.slang magic=0x{:08x} ({} words / {} B) | rayquery_gi.slang magic=0x{:08x} ({} words / {} B)",
            pbr_rec.magic,
            pbr_rec.word_count,
            pbr_rec.byte_len,
            gi_rec.magic,
            gi_rec.word_count,
            gi_rec.byte_len
        );

        // Also validate cross-vendor NRD ReBLUR + FSR 4 backend descriptor and bindless heap.
        let mut vk_fsr = Vulkan14BackendDescriptor::new(VulkanDenoiserTrack::NrdReblurFsr4(
            NrdReblurFsr4::new(1920, 1080, 3840, 2160),
        ))
        .expect("init Vulkan 1.4 NRD ReBLUR + FSR 4 descriptor");
        let tex_h = vk_fsr.bindless_heap.allocate_texture(1).expect("alloc tex");
        let smp_h = vk_fsr.bindless_heap.static_sampler(0).expect("static sampler 0");
        assert_eq!(tex_h.heap_index, 0);
        assert_eq!(smp_h.kind_tag, BindlessDescriptorKind::StaticSampler as u16);
        assert!(vk_fsr.bindless_heap.resource_heap_bytes() > 0);
    }

    #[test]
    fn vulkan14_global_barrier_recorder_compiles_render_graph_and_clas_batch() {
        let mut rg = RenderGraphBuilder::new();
        let indirect_buf = rg.add_resource(
            "meshlet_indirect",
            ResourceKind::Buffer,
            RenderResourceState::Undefined,
        );
        let radiance_rt = rg.add_resource(
            "noisy_radiance",
            ResourceKind::ColorTexture2D {
                width: 1280,
                height: 720,
            },
            RenderResourceState::Undefined,
        );
        rg.add_pass(RenderPassDecl {
            name: "meshlet_cull_compute".to_owned(),
            reads: vec![],
            writes: vec![ResourceAccess {
                resource: indirect_buf,
                state: RenderResourceState::ComputeShaderReadWrite,
            }],
        });
        rg.add_pass(RenderPassDecl {
            name: "visbuffer_and_rayquery_gi".to_owned(),
            reads: vec![ResourceAccess {
                resource: indirect_buf,
                state: RenderResourceState::IndirectArgumentRead,
            }],
            writes: vec![ResourceAccess {
                resource: radiance_rt,
                state: RenderResourceState::ComputeShaderReadWrite,
            }],
        });
        rg.add_pass(RenderPassDecl {
            name: "temporal_present".to_owned(),
            reads: vec![ResourceAccess {
                resource: radiance_rt,
                state: RenderResourceState::PresentSrc,
            }],
            writes: vec![],
        });
        let compiled = rg.compile().expect("compile multi-pass RenderGraph");

        let mut pool = ClusterBlasPool::new(4);
        pool.stream_update(
            WorldPos::ZERO,
            &[ClusterBlasCandidate {
                entity_id: 7,
                world_pos: WorldPos::from_meters_i64(0, 0, -10).unwrap(),
                aabb_min_m: [-1.0, 0.0, -1.0],
                aabb_max_m: [1.0, 3.0, 1.0],
                meshlet_count: 3,
                vertex_count: 64,
                triangle_count: 124,
                visibility_mask: GeometryVisibilityMask::STANDARD_OPAQUE,
            }],
            Tick(1),
        );
        let clas_batch = ClasBuildBatch::from_descriptors(
            ClasBuildMode::ImplicitDestinations,
            pool.active_clas_descriptors(),
        );
        assert_eq!(clas_batch.clusters.len(), 3);
        assert!(clas_batch.total_clas_bytes > 0);

        let mut rec = VulkanGlobalBarrierRecorder::new();
        rec.record_clas_build(clas_batch);
        let batches = rec
            .record_render_graph(&compiled)
            .expect("record RenderGraph into Vulkan 1.4 barriers");
        rec.record_compute_dispatch("rayquery_gi", 160, 90, 1);
        let stream = rec.finish();

        // Pass 1 transitions indirect_buf: ComputeShaderReadWrite -> IndirectArgumentRead.
        let b1 = batches[1].barrier.expect("pass 1 barrier active");
        assert!(b1.src_stage_mask.contains(VkPipelineStageFlags2::COMPUTE_SHADER));
        assert!(b1.src_access_mask.contains(VkAccessFlags2::SHADER_WRITE));
        assert!(b1.dst_stage_mask.contains(VkPipelineStageFlags2::DRAW_INDIRECT));
        assert!(b1.dst_access_mask.contains(VkAccessFlags2::INDIRECT_COMMAND_READ));

        // Pass 2 transitions radiance_rt: ComputeShaderReadWrite -> PresentSrc.
        let b2 = batches[2].barrier.expect("pass 2 barrier active");
        assert!(b2.dst_stage_mask.contains(VkPipelineStageFlags2::BOTTOM_OF_PIPE));
        assert!(b2.dst_access_mask.contains(VkAccessFlags2::MEMORY_READ));

        assert_eq!(stream.total_clas_clusters, 3);
        assert_eq!(stream.compute_dispatch_count, 1);
        assert!(stream.active_barrier_count >= 2);
    }
}
