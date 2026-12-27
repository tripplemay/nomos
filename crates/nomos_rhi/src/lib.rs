//! `nomos_rhi` — Ultra-Thin Global-Barrier Render Hardware Interface.
//!
//! Architectural Laws Enforced:
//! 1. **Compute + Inline RayQuery Only**: Dynamic Shader Binding Tables (SBT) are prohibited.
//! 2. **Separated Texture2D & Static SamplerState[8]**: Compile-time `IMaterialFetch` routing
//!    between Desktop True Bindless (Metal 4/3) and WebGPU Virtual Atlas.
//! 3. **Roof Cutaway Zero Light-Leak**: Dual visibility mask (`PRIMARY_HIDDEN | GI_SHADOW_VISIBLE`).
//! 4. **Global Pass Barriers**: Deterministic [`graph::RenderGraphBuilder`] state machine with
//!    L0 pure-FSM `#[cfg(kani)]` proofs.
//! 5. **Isolated FFI Unsafe**: All `unsafe` native GPU/FFI calls live strictly inside
//!    `backend_metal.rs`, `metal_rt.rs`, `vulkan_rt.rs`, and `vendor_upscaler.rs`.

#[cfg(target_os = "macos")]
pub mod backend_metal;
pub mod backend_vulkan;
#[cfg(not(target_arch = "wasm32"))]
pub mod backend_wgpu;
pub mod distill;
pub mod env_hdri;
pub mod gltf_loader;
pub mod graph;
pub mod material_bank;
pub mod meshlet;
#[cfg(target_os = "macos")]
pub mod metal_rt;
pub mod plugins;
pub mod rayquery_gi;
pub mod scene_renderer;
pub mod shader;
#[cfg(not(target_arch = "wasm32"))]
pub mod surface;
pub mod vendor_upscaler;
pub mod vulkan_clas;
pub mod vulkan_frontier;
pub mod vulkan_rt;

use serde::{Deserialize, Serialize};
use thiserror::Error;

#[cfg(target_os = "macos")]
pub use backend_metal::MetalBackend;
#[cfg(target_os = "macos")]
pub use metal_rt::MetalRayTracingBackend;
pub use backend_vulkan::{
    map_state_to_vk_sync2, BindlessDescriptorKind, ClasBuildBatch, ClasBuildMode,
    DescriptorHandle, VkAccessFlags2, VkPipelineStageFlags2, Vulkan14BackendDescriptor,
    VulkanBindlessHeapLayout, VulkanDenoiserTrack, VulkanGlobalBarrierRecorder,
    VulkanMemoryBarrier2, VulkanPassBarrierBatch, VulkanRecordedCommandStream, VulkanRecordedOp,
    VulkanSpirvModuleRecord, VULKAN_1_4_API_VERSION,
};
#[cfg(not(target_arch = "wasm32"))]
pub use backend_wgpu::WgpuBackend;
pub use distill::{
    distill_scene_to_webgpu_bundle, DistilledAssetEntry, DistilledBundleReport,
    WebGpuDistillConfig, KTX2_IDENTIFIER, MESHLETS_BIN_MAGIC, WEBGPU_MAX_BUNDLE_BYTES,
};
pub use env_hdri::{EnvHdriMap, EnvHdriMipLevel, ENV_HDRI_MIP_COUNT};
pub use gltf_loader::{
    load_glb_from_bytes, skin_submesh_vertices, CasAssetRegistry, EmbeddedTextureRgba8,
    GltfAlphaMode, LoadedGltfAsset, LoadedGltfSkin, LoadedGltfSubmesh, SkinVertexWeights,
    MAX_EMBEDDED_TEXTURE_DIM,
};
#[cfg(not(target_arch = "wasm32"))]
pub use gltf_loader::{inspect_glb_qc, load_glb_from_path, GlbQcSummary};
pub use graph::{
    CompiledRenderGraph, GlobalBarrierScope, PassId, RenderGraphBuilder, RenderGraphError,
    RenderPassDecl, ResourceAccess, ResourceId, ResourceKind,
};
pub use material_bank::{
    PbrMaterialBank, SongMaterialId, DEFAULT_MATERIAL_TEX_SIZE, PBR_MATERIAL_LAYER_COUNT,
};
pub use meshlet::{
    build_meshlets, build_meshlets_from_positions, cull_meshlets_compute_indirect,
    generate_morton_subdivided_grid_mesh, generate_subdivided_grid_mesh, AstcBlockFormat,
    AstcSvtRingPool, ClasDescriptor,
    ClusterBlasCandidate, ClusterBlasPool, ClusterBlasSlot, ClusterBlasStreamReport,
    ComputeIndirectCullResult, DrawIndexedIndirectCommand, FrustumPlanes, MeshletBoundingSphere,
    MeshletBuildResult, MeshletDescriptor, MeshletNormalCone, ProxyBlas, ResidencySetTracker,
    SvtPageHandle, SvtPageKey, CLUSTER_BLAS_STREAM_RADIUS_M, MAX_MESHLET_TRIANGLES,
    MAX_MESHLET_VERTICES,
};
pub use plugins::*;
pub use rayquery_gi::{
    sh_basis_l2, GiBoxPrimitive, GiPointLightDesc, GiRayHit, MetalFxUnifiedDenoiser,
    NeuralRadianceCacheConfig, NrcWeightPrecision, NrdReblurFsr4, RayQueryGiSolver, ShProbeCell,
    StreamlineDlss4Rr, SurfaceGiEstimate, TemporalReconstructionBridgeFrame,
    WorldSpaceSpatialHashSh, L2_SH_COEFF_COUNT, NRC_MAX_VRAM_BYTES, SH_PROBES_MAGIC,
    TEMPORAL_BRIDGE_ATTACHMENTS,
};
pub use scene_renderer::{
    look_at_rh_deterministic, perspective_rh_zero_to_one, procedural_song_timber_albedo_64x64,
    unit_cube_vertices, AssetMaterialOverride, CustomDrawItem, DrawUniforms, FrameUniforms,
    HaloSpriteGpu, ParticleGpu, PointLightGpu, RenderedFrame, ResidentMeshDraw, SceneCameraView,
    SceneDrawItem, SceneRenderSnapshot, VertexData, CLEAR_COLOR_RGBA, MAX_POINT_LIGHTS,
    UNIT_CUBE_VERTEX_COUNT,
};
pub use shader::{
    validate_spirv_binary, CompiledComputeTriTrack, CompiledMetalHwRtShader, CompiledShaderPair,
    CompiledVulkanFrontierShaders, CompiledVulkanHwRtShaders, ShaderCompileError,
    ShaderCompilerOrigin, SlangCompiler, SPIRV_MAGIC,
};
#[cfg(not(target_arch = "wasm32"))]
pub use surface::{SurfacePresentInfo, WindowSurfaceBackend};
#[cfg(any(target_os = "windows", target_os = "linux"))]
pub use vendor_upscaler::{
    probe_and_load_vendor_accelerators, StreamlineExports, VendorAcceleratorProbe,
};
pub use vendor_upscaler::{
    probe_vendor_accelerators_report, GpuVendorKind, StreamlineFeatureQuery,
    VendorAcceleratorReport, VulkanRtDenoiserMode,
};
pub use vulkan_frontier::GpuMeshletDrawDesc;
#[cfg(any(target_os = "windows", target_os = "linux"))]
pub use vulkan_rt::VulkanRayTracingBackend;
pub use vulkan_rt::{compute_gpu_timestamp_delta_ms, mat4_cols_to_vk_transform_3x4};

/// Number of engine-wide immutable static samplers (`SamplerState[8]`).
pub const STATIC_SAMPLER_COUNT: usize = 8;

/// Hardware backend track selection.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum RhiBackendTrack {
    /// macOS flagship native Metal 4 / Metal 3 (`objc2-metal` + MetalFX Unified Denoiser).
    MacOsMetal,
    /// Windows flagship native Vulkan 1.4 (CLAS + Streamline DLSS 4 RR / NRD ReBLUR).
    WindowsVulkan14,
    /// Distilled `<25MB` instant-play WebGPU track (`wgpu` Compute Indirect Meshlets).
    WebGpuDistilled,
}

/// Ray tracing dispatch paradigm (locked exclusively to Compute + Inline RayQuery).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum RayQueryParadigm {
    ComputeInlineRayQuery,
}

/// Slang `IMaterialFetch` compile-time binding specialization tier.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum MaterialFetchMode {
    DesktopTrueBindless,
    WebGpuVirtualAtlas,
}

/// Dual visibility mask preventing indoor GI light leaks during tactical roof cutaways.
#[repr(transparent)]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct GeometryVisibilityMask(pub u8);

impl GeometryVisibilityMask {
    pub const PRIMARY_VISIBLE: Self = Self(0b0001);
    pub const GI_AND_SHADOW_VISIBLE: Self = Self(0b0010);
    pub const STANDARD_OPAQUE: Self = Self(0b0011);
    /// Cutaway roof mode: invisible to primary camera rays, solid to ReSTIR GI & sun shadows!
    pub const ROOF_CUTAWAY_NO_LEAK: Self = Self(Self::GI_AND_SHADOW_VISIBLE.0);
}

/// Unified 6-buffer contract feeding MetalFX Unified Denoiser, DLSS 4 RR, and NRD ReBLUR.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum TemporalBridgeAttachment {
    NoisyRadiance,
    MotionVectors,
    LinearViewDepth,
    WorldNormalRoughness,
    SpecularHitDistance,
    ReactiveMask,
}

/// Global-barrier RenderGraph resource access state (verified by L0 Kani state-machine checks).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum RenderResourceState {
    Undefined,
    ComputeShaderRead,
    ComputeShaderReadWrite,
    RasterColorAttachment,
    RasterDepthReadWrite,
    IndirectArgumentRead,
    PresentSrc,
}

#[derive(Debug, Error, PartialEq, Eq)]
pub enum RenderGraphBarrierError {
    #[error("illegal transition from Undefined directly to read-only state {0:?}")]
    ReadBeforeWrite(RenderResourceState),
}

/// High-level runtime error returned by Metal/Vulkan/WebGPU RHI backends and pipelines.
#[derive(Debug, Error)]
pub enum RhiError {
    #[error("RHI backend error: {0}")]
    Backend(String),
    #[error("I/O error: {0}")]
    Io(String),
    #[error("RHI validation error: {0}")]
    Validation(String),
    #[error("RHI memory/bundle budget exceeded: {actual_bytes} bytes > limit {limit_bytes} bytes")]
    BudgetExceeded { actual_bytes: u64, limit_bytes: u64 },
}

/// Validates a Global-Pass-Barrier state transition before emitting Metal/Vulkan barriers.
pub const fn validate_barrier_transition(
    from: RenderResourceState,
    to: RenderResourceState,
) -> Result<RenderResourceState, RenderGraphBarrierError> {
    let is_read_only_target = matches!(
        to,
        RenderResourceState::ComputeShaderRead
            | RenderResourceState::IndirectArgumentRead
            | RenderResourceState::PresentSrc
    );
    if matches!(from, RenderResourceState::Undefined) && is_read_only_target {
        return Err(RenderGraphBarrierError::ReadBeforeWrite(to));
    }
    Ok(to)
}

/// Active Apple MetalFX hardware denoiser mode used for a hardware ray-traced frame.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum MetalFxDenoiserMode {
    TemporalDenoisedScaler,
    SpatialScaler,
    PassthroughFallback,
}

/// Queried Apple Silicon Metal 4 hardware ray-tracing and MetalFX denoiser capabilities.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct MetalRtCapabilities {
    pub device_name: String,
    pub supports_raytracing: bool,
    pub supports_metalfx_temporal_denoiser: bool,
    pub supports_metal4_fx: bool,
}

/// Hardware BVH cutaway roof box injected directly into the Metal TLAS with an explicit visibility mask.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct MetalRtCutawayRoof {
    pub model: [[f32; 4]; 4],
    pub base_color: [f32; 4],
    pub visibility_mask: GeometryVisibilityMask,
}

/// Per-frame configuration for real Apple Metal 4 hardware ray tracing + MetalFX denoising.
#[derive(Clone, Debug, PartialEq)]
pub struct MetalRtFrameConfig {
    pub frame_index: u32,
    pub reset_history: bool,
    pub enable_metalfx_denoiser: bool,
    pub capture_noisy_comparison: bool,
    pub sun_softness_rad: f32,
    pub gi_bounce_intensity: f32,
    pub cutaway_roof_boxes: Vec<MetalRtCutawayRoof>,
}

impl Default for MetalRtFrameConfig {
    fn default() -> Self {
        Self {
            frame_index: 0,
            reset_history: false,
            enable_metalfx_denoiser: true,
            capture_noisy_comparison: false,
            sun_softness_rad: 0.061,
            gi_bounce_intensity: 1.0,
            cutaway_roof_boxes: Vec::new(),
        }
    }
}

/// Output frame and hardware ray-tracing + MetalFX denoiser telemetry.
#[derive(Clone, Debug, PartialEq)]
pub struct MetalRtRenderedFrame {
    pub frame: RenderedFrame,
    pub noisy_frame: Option<RenderedFrame>,
    pub denoiser_mode: MetalFxDenoiserMode,
    pub tlas_instance_count: u32,
    pub blas_count: u32,
    pub noisy_luma_variance: f32,
    pub denoised_luma_variance: f32,
}

/// Live-switchable Vulkan 1.4 hardware ray-tracing pipeline mode covering baseline `RayQuery`
/// plus NVIDIA Ada Lovelace / Blackwell frontier extensions (`VK_NV_cluster_acceleration_structure`,
/// `VK_EXT_mesh_shader` hybrid G-Buffer, and `VK_NV_ray_tracing_invocation_reorder` hardware SER).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
pub enum VulkanRtPipelineMode {
    /// Automatically selects the richest supported frontier pipeline on the active GPU.
    #[default]
    AutoFrontier,
    /// Baseline `VK_KHR_acceleration_structure` + inline `VK_KHR_ray_query` compute pipeline.
    StandardRayQuery,
    /// Hardware Triangle Cluster (`VK_NV_cluster_acceleration_structure`) + inline `VK_KHR_ray_query`.
    NvClasRayQuery,
    /// `VK_EXT_mesh_shader` + Dynamic Rendering G-Buffer + deferred inline `VK_KHR_ray_query`.
    MeshShaderHybrid,
    /// `VK_EXT_mesh_shader` G-Buffer + `VK_NV_cluster_acceleration_structure` deferred `RayQuery`.
    MeshShaderClasHybrid,
    /// Minimal static HitObject `VK_KHR_ray_tracing_pipeline` with `VK_NV_ray_tracing_invocation_reorder` (SER).
    NvSerHitObject,
    /// Combined `VK_NV_ray_tracing_invocation_reorder` (SER) HitObject pipeline + `VK_NV_cluster_acceleration_structure` (CLAS).
    NvSerClasHitObject,
}

impl VulkanRtPipelineMode {
    /// Ordered list of the 6 concrete GPU execution modes (excluding `AutoFrontier`).
    pub const ALL_CONCRETE: [Self; 6] = [
        Self::StandardRayQuery,
        Self::NvClasRayQuery,
        Self::MeshShaderHybrid,
        Self::MeshShaderClasHybrid,
        Self::NvSerHitObject,
        Self::NvSerClasHitObject,
    ];

    /// Canonical CLI identifier.
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::AutoFrontier => "auto",
            Self::StandardRayQuery => "rayquery",
            Self::NvClasRayQuery => "clas",
            Self::MeshShaderHybrid => "mesh-hybrid",
            Self::MeshShaderClasHybrid => "mesh-clas",
            Self::NvSerHitObject => "ser",
            Self::NvSerClasHitObject => "ser-clas",
        }
    }

    /// Human-readable pipeline name for CLI telemetry and logs.
    pub const fn display_name(self) -> &'static str {
        match self {
            Self::AutoFrontier => "Auto Frontier",
            Self::StandardRayQuery => "Standard RayQuery (BLAS/TLAS)",
            Self::NvClasRayQuery => "NV CLAS RayQuery (Mega Geometry)",
            Self::MeshShaderHybrid => "Mesh Shader Hybrid (Dynamic Rendering + Deferred RQ)",
            Self::MeshShaderClasHybrid => "Mesh Shader + NV CLAS Hybrid",
            Self::NvSerHitObject => "NV SER HitObject (Hardware Reorder)",
            Self::NvSerClasHitObject => "NV SER + CLAS HitObject (Blackwell Mega+Reorder)",
        }
    }

    /// Compact HUD badge suffix for `nomos_player`.
    pub const fn hud_badge_suffix(self) -> &'static str {
        match self {
            Self::AutoFrontier => "AUTO",
            Self::StandardRayQuery => "RQ",
            Self::NvClasRayQuery => "CLAS",
            Self::MeshShaderHybrid => "MESH",
            Self::MeshShaderClasHybrid => "M+C",
            Self::NvSerHitObject => "SER",
            Self::NvSerClasHitObject => "S+C",
        }
    }

    /// Parses a CLI `--pipeline` / `--rt-pipeline` flag value.
    pub fn parse_str(s: &str) -> Result<Self, String> {
        match s.trim().to_ascii_lowercase().as_str() {
            "auto" | "auto-frontier" => Ok(Self::AutoFrontier),
            "rayquery" | "rq" | "standard" => Ok(Self::StandardRayQuery),
            "clas" | "nv-clas" => Ok(Self::NvClasRayQuery),
            "mesh" | "mesh-hybrid" => Ok(Self::MeshShaderHybrid),
            "mesh-clas" | "mesh+clas" => Ok(Self::MeshShaderClasHybrid),
            "ser" | "nv-ser" | "hitobject" => Ok(Self::NvSerHitObject),
            "ser-clas" | "ser+clas" | "nv-ser-clas" => Ok(Self::NvSerClasHitObject),
            other => Err(format!(
                "unknown Vulkan RT pipeline mode '{other}' (expected: auto, rayquery, clas, mesh-hybrid, mesh-clas, ser, ser-clas)"
            )),
        }
    }

    /// Advances to the next concrete mode in deterministic cycle order.
    pub const fn next_concrete(self) -> Self {
        match self {
            Self::AutoFrontier | Self::StandardRayQuery => Self::NvClasRayQuery,
            Self::NvClasRayQuery => Self::MeshShaderHybrid,
            Self::MeshShaderHybrid => Self::MeshShaderClasHybrid,
            Self::MeshShaderClasHybrid => Self::NvSerHitObject,
            Self::NvSerHitObject => Self::NvSerClasHitObject,
            Self::NvSerClasHitObject => Self::StandardRayQuery,
        }
    }

    /// Returns true if the physical device supports every extension/feature needed for this mode.
    pub const fn is_supported_by(self, caps: &VulkanRtCapabilities) -> bool {
        let base_rt = caps.supports_ray_query && caps.supports_acceleration_structure;
        let mesh_ok = caps.supports_mesh_shader && caps.supports_dynamic_rendering;
        match self {
            Self::AutoFrontier | Self::StandardRayQuery => base_rt,
            Self::NvClasRayQuery => base_rt && caps.supports_nv_clas,
            Self::MeshShaderHybrid => base_rt && mesh_ok,
            Self::MeshShaderClasHybrid => base_rt && mesh_ok && caps.supports_nv_clas,
            Self::NvSerHitObject => base_rt && caps.supports_nv_ser,
            Self::NvSerClasHitObject => base_rt && caps.supports_nv_ser && caps.supports_nv_clas,
        }
    }

    /// Resolves `AutoFrontier` (or an unsupported explicit request) to the best supported
    /// concrete pipeline mode available on `caps`.
    pub const fn resolve_for_capabilities(self, caps: &VulkanRtCapabilities) -> Self {
        match self {
            Self::AutoFrontier => {
                if caps.supports_mesh_shader
                    && caps.supports_dynamic_rendering
                    && caps.supports_nv_clas
                {
                    Self::MeshShaderClasHybrid
                } else if caps.supports_mesh_shader && caps.supports_dynamic_rendering {
                    Self::MeshShaderHybrid
                } else if caps.supports_nv_clas {
                    Self::NvClasRayQuery
                } else {
                    Self::StandardRayQuery
                }
            }
            Self::MeshShaderClasHybrid => {
                if self.is_supported_by(caps) {
                    Self::MeshShaderClasHybrid
                } else if Self::MeshShaderHybrid.is_supported_by(caps) {
                    Self::MeshShaderHybrid
                } else if Self::NvClasRayQuery.is_supported_by(caps) {
                    Self::NvClasRayQuery
                } else {
                    Self::StandardRayQuery
                }
            }
            Self::NvSerClasHitObject => {
                if self.is_supported_by(caps) {
                    Self::NvSerClasHitObject
                } else if Self::NvSerHitObject.is_supported_by(caps) {
                    Self::NvSerHitObject
                } else if Self::NvClasRayQuery.is_supported_by(caps) {
                    Self::NvClasRayQuery
                } else {
                    Self::StandardRayQuery
                }
            }
            explicit => {
                if explicit.is_supported_by(caps) {
                    explicit
                } else {
                    Self::StandardRayQuery
                }
            }
        }
    }
}

/// Queried Vulkan 1.4 hardware ray-tracing, frontier extension, and vendor accelerator capabilities.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct VulkanRtCapabilities {
    pub device_name: String,
    pub pci_vendor_id: u32,
    pub pci_device_id: u32,
    pub vendor: GpuVendorKind,
    pub api_version_major: u32,
    pub api_version_minor: u32,
    pub api_version_patch: u32,
    pub driver_name: String,
    pub supports_vulkan_1_4: bool,
    pub supports_ray_query: bool,
    pub supports_acceleration_structure: bool,
    pub supports_nv_clas: bool,
    pub supports_mesh_shader: bool,
    pub supports_cooperative_matrix: bool,
    pub supports_cooperative_matrix2: bool,
    pub supports_cooperative_vector: bool,
    pub supports_descriptor_indexing: bool,
    pub supports_synchronization2: bool,
    pub supports_nv_ser: bool,
    pub nv_ser_reordering_hint: u32,
    pub supports_opacity_micromap: bool,
    pub supports_rt_motion_blur: bool,
    pub supports_linear_swept_spheres: bool,
    pub supports_lss_spheres: bool,
    pub supports_lss_linear_swept_spheres: bool,
    pub supports_dynamic_rendering: bool,
    pub clas_max_vertices_per_cluster: u32,
    pub clas_max_triangles_per_cluster: u32,
    pub mesh_max_output_vertices: u32,
    pub mesh_max_output_primitives: u32,
    pub vendor_accelerators: VendorAcceleratorReport,
}

impl VulkanRtCapabilities {
    /// Returns all concrete pipeline modes supported by this Vulkan device in deterministic order.
    pub fn supported_pipeline_modes(&self) -> Vec<VulkanRtPipelineMode> {
        VulkanRtPipelineMode::ALL_CONCRETE
            .into_iter()
            .filter(|mode| mode.is_supported_by(self))
            .collect()
    }
}

/// Per-frame configuration for real Vulkan 1.4 hardware ray tracing + temporal compute denoising.
#[derive(Clone, Debug, PartialEq)]
pub struct VulkanRtFrameConfig {
    pub frame_index: u32,
    pub reset_history: bool,
    pub enable_denoiser: bool,
    pub capture_noisy_comparison: bool,
    pub sun_softness_rad: f32,
    pub gi_bounce_intensity: f32,
    pub pipeline_mode: VulkanRtPipelineMode,
    pub cutaway_roof_boxes: Vec<MetalRtCutawayRoof>,
}

impl Default for VulkanRtFrameConfig {
    fn default() -> Self {
        Self {
            frame_index: 0,
            reset_history: false,
            enable_denoiser: true,
            capture_noisy_comparison: false,
            sun_softness_rad: 0.061,
            gi_bounce_intensity: 1.0,
            pipeline_mode: VulkanRtPipelineMode::AutoFrontier,
            cutaway_roof_boxes: Vec::new(),
        }
    }
}

/// Output frame and Vulkan 1.4 hardware ray-tracing + denoiser telemetry.
#[derive(Clone, Debug, PartialEq)]
pub struct VulkanRtRenderedFrame {
    pub frame: RenderedFrame,
    pub noisy_frame: Option<RenderedFrame>,
    pub denoiser_mode: VulkanRtDenoiserMode,
    pub active_pipeline_mode: VulkanRtPipelineMode,
    pub tlas_instance_count: u32,
    pub blas_count: u32,
    pub clas_cluster_count: u32,
    pub meshlet_draw_count: u32,
    pub ser_reordered_passes: u32,
    pub gpu_pass1_ms: f32,
    pub gpu_total_ms: f32,
    pub noisy_luma_variance: f32,
    pub denoised_luma_variance: f32,
}
