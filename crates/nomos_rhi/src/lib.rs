#![forbid(unsafe_code)]
//! `nomos_rhi` — Ultra-Thin Global-Barrier Render Hardware Interface Contract.
//!
//! Architectural Laws Enforced:
//! 1. **Compute + Inline RayQuery Only**: Dynamic Shader Binding Tables (SBT) are prohibited.
//! 2. **Separated Texture2D & Static SamplerState[8]**: Compile-time `IMaterialFetch` routing
//!    between Desktop True Bindless (Metal 4 `MTLResidencySet` / Vulkan 1.4) and WebGPU Atlas.
//! 3. **Roof Cutaway Zero Light-Leak**: Dual visibility mask (`PRIMARY_HIDDEN | GI_SHADOW_VISIBLE`).
//! 4. **Global Pass Barriers**: Deterministic `RenderResourceState` state machine ready for L0 Kani.

use serde::{Deserialize, Serialize};
use thiserror::Error;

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
}
