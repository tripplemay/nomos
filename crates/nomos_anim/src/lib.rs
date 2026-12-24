#![forbid(unsafe_code)]
//! `nomos_anim` — Deterministic CPU Skeletal Animation & Motion Matching Contract.
//!
//! Runtime skeletal pose evaluation runs deterministically on CPU (`ozz-animation-rs` +
//! `.animgraph.ron` Motion Matching); secondary Spring-Bone chains execute strictly in
//! `PresentationWorld`. Facial animation targets the standard 52-blendshape rig (`Audio2Face-3D v3`).

use nomos_core::{Tick, WorldPos};
use serde::{Deserialize, Serialize};

/// Standard ARKit / Audio2Face-3D v3.0 facial blendshape channel count.
pub const FACIAL_BLENDSHAPE_COUNT: usize = 52;

/// Authoritative root-motion displacement extracted on a deterministic [`Tick`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct DeterministicRootMotionStep {
    pub tick: Tick,
    pub delta_pos_um: [i64; 3],
    pub delta_yaw_micro_rad: i32,
}

/// Declarative `.animgraph.ron` Motion Matching trajectory query sample.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct TrajectoryQueryPoint {
    pub future_offset_ticks: u32,
    pub target_pos: WorldPos,
    pub facing_yaw_micro_rad: i32,
}

/// Quantized 52-channel facial blendshape frame (`0..=1000` permille weights).
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct FacialBlendshapeFrame {
    pub tick: Tick,
    pub weights_permille: Vec<u16>,
}

impl FacialBlendshapeFrame {
    /// Creates a neutral 52-channel blendshape frame.
    pub fn neutral(tick: Tick) -> Self {
        Self {
            tick,
            weights_permille: vec![0; FACIAL_BLENDSHAPE_COUNT],
        }
    }
}
