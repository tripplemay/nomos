//! `nomos_rhi` — Ultra-Thin Global-Barrier Render Hardware Interface.
//!
//! Architectural Laws Enforced:
//! 1. **Compute + Inline RayQuery Only**: Dynamic Shader Binding Tables (SBT) are prohibited.
//! 2. **Separated Texture2D & Static SamplerState[8]**: Compile-time `IMaterialFetch` routing
//!    between Desktop True Bindless (Metal 4/3) and WebGPU Virtual Atlas.
//! 3. **Roof Cutaway Zero Light-Leak**: Dual visibility mask (`PRIMARY_HIDDEN | GI_SHADOW_VISIBLE`).
//! 4. **Global Pass Barriers**: Deterministic [`graph::RenderGraphBuilder`] state machine with
//!    L0 pure-FSM `#[cfg(kani)]` proofs.
//! 5. **Isolated FFI Unsafe**: All `unsafe` Metal calls live strictly inside `backend_metal.rs`.

#[cfg(target_os = "macos")]
pub mod backend_metal;
pub mod backend_vulkan;
#[cfg(not(target_arch = "wasm32"))]
pub mod backend_wgpu;
pub mod distill;
pub mod graph;
pub mod meshlet;
pub mod plugins;
pub mod rayquery_gi;
pub mod scene_renderer;
pub mod shader;
#[cfg(not(target_arch = "wasm32"))]
pub mod surface;

use serde::{Deserialize, Serialize};
use thiserror::Error;

#[cfg(target_os = "macos")]
pub use backend_metal::MetalBackend;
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
pub use graph::{
    CompiledRenderGraph, GlobalBarrierScope, PassId, RenderGraphBuilder, RenderGraphError,
    RenderPassDecl, ResourceAccess, ResourceId, ResourceKind,
};
pub use meshlet::{
    build_meshlets, build_meshlets_from_positions, cull_meshlets_compute_indirect,
    generate_subdivided_grid_mesh, AstcBlockFormat, AstcSvtRingPool, ClasDescriptor,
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
    unit_cube_vertices, CustomDrawItem, DrawUniforms, FrameUniforms, RenderedFrame,
    SceneCameraView, SceneDrawItem, SceneRenderSnapshot, VertexData, CLEAR_COLOR_RGBA,
    UNIT_CUBE_VERTEX_COUNT,
};
pub use shader::{
    validate_spirv_binary, CompiledComputeTriTrack, CompiledShaderPair, ShaderCompileError,
    ShaderCompilerOrigin, SlangCompiler, SPIRV_MAGIC,
};
#[cfg(not(target_arch = "wasm32"))]
pub use surface::{SurfacePresentInfo, WindowSurfaceBackend};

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

#[cfg(test)]
mod tests {
    use std::path::Path;

    use super::*;

    #[test]
    fn barrier_state_machine_rejects_uninitialized_reads() {
        assert_eq!(
            validate_barrier_transition(
                RenderResourceState::Undefined,
                RenderResourceState::ComputeShaderRead
            ),
            Err(RenderGraphBarrierError::ReadBeforeWrite(
                RenderResourceState::ComputeShaderRead
            ))
        );
        assert_eq!(
            validate_barrier_transition(
                RenderResourceState::Undefined,
                RenderResourceState::ComputeShaderReadWrite
            ),
            Ok(RenderResourceState::ComputeShaderReadWrite)
        );
    }

    #[cfg(target_os = "macos")]
    #[test]
    fn dual_track_metal_and_wgpu_render_qinghe_first_frame_with_visual_parity() {
        let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
        let slang_path = root.join("shaders/pbr_basic.slang");
        let scene_dir = root.join("cartridges/tactical_stealth/scenes/m01_qinghe_relay");

        let shaders = SlangCompiler::compile_pbr_dual_track_with_fallback(&slang_path)
            .expect("compile Slang shaders");
        let lockfile =
            nomos_world_ir::resolve_scene_directory(&scene_dir).expect("resolve Qinghe scene");
        let snapshot = SceneRenderSnapshot::from_resolved_scene(&lockfile, 320, 180);

        let metal = MetalBackend::new_headless().expect("init Metal backend");
        let wgpu = WgpuBackend::new_headless().expect("init wgpu backend");

        let metal_frame = metal.render_scene(&shaders, &snapshot).expect("Metal render");
        let wgpu_frame = wgpu.render_scene(&shaders, &snapshot).expect("wgpu render");

        assert!(
            metal_frame.non_background_pixels > 5_000,
            "expected shaded geometry on Metal, got {} pixels",
            metal_frame.non_background_pixels
        );
        assert!(
            wgpu_frame.non_background_pixels > 5_000,
            "expected shaded geometry on wgpu, got {} pixels",
            wgpu_frame.non_background_pixels
        );
        assert_eq!(
            metal_frame.render_graph_blake3,
            wgpu_frame.render_graph_blake3
        );

        let mad = metal_frame.mean_abs_rgb_diff(&wgpu_frame);
        assert!(
            mad < (5.0 / 255.0),
            "Metal vs wgpu MAD too high: {:.6} ({:.2}/255)",
            mad,
            mad * 255.0
        );
    }

    #[cfg(target_os = "macos")]
    #[test]
    fn tri_track_rayquery_gi_shader_compiles_on_live_metal_wgpu_and_spirv() {
        let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
        let gi_path = root.join("shaders/rayquery_gi.slang");
        let tri = SlangCompiler::compile_compute_tri_track(&gi_path)
            .expect("compile rayquery_gi.slang tri-track");
        assert_eq!(tri.spirv_magic(), Some(SPIRV_MAGIC));

        let metal = MetalBackend::new_headless().expect("init Metal backend");
        let max_threads = metal
            .verify_compute_shader_msl(&tri.msl_source, &tri.entry_point)
            .expect("Metal hardware compute PSO compile for cs_restir_gi");
        assert!(max_threads >= 64, "expected >=64 threads/group, got {max_threads}");

        let wgpu = WgpuBackend::new_headless().expect("init wgpu backend");
        wgpu.verify_compute_shader_wgsl(&tri.wgsl_source, &tri.entry_point)
            .expect("wgpu/Naga compute pipeline compile for cs_restir_gi");
    }
}
