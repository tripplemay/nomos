#![forbid(unsafe_code)]
//! `nomos_input` — Quantized Deterministic Input Stream & `120ms` Pre-Buffer (`.input.ron`).
//!
//! Analog stick / mouse deltas quantize to signed integer permille (`-1000..=1000`) or
//! microradians before entering [`nomos_ecs::SimWorld`], guaranteeing zero float drift between
//! live play, `nomos_net` rollback prediction, and deterministic replay logs.

use bytemuck::{Pod, Zeroable};
use nomos_core::Tick;
use serde::{Deserialize, Serialize};

/// Standard input pre-buffer lookahead window in milliseconds (`120 ms`).
pub const INPUT_PREBUFFER_WINDOW_MS: u32 = 120;

/// POD quantized player command frame stamped to an authoritative [`Tick`].
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Pod, Zeroable, Serialize, Deserialize)]
pub struct QuantizedInputFrame {
    pub tick: Tick,
    /// Move X axis quantized to `[-1000, 1000]` permille (`+1000` = Right `+X`).
    pub move_x_permille: i16,
    /// Move Z axis quantized to `[-1000, 1000]` permille (`-1000` = Forward `-Z`).
    pub move_z_permille: i16,
    /// Aim yaw delta in microradians.
    pub aim_yaw_delta_micro_rad: i32,
    /// Aim pitch delta in microradians.
    pub aim_pitch_delta_micro_rad: i32,
    /// Bitmask of discrete action buttons defined in `.input.ron`.
    pub action_buttons_mask: u32,
}

impl QuantizedInputFrame {
    /// Clamps analog movement axes strictly within `[-1000, 1000]`.
    #[inline]
    pub fn sanitized(mut self) -> Self {
        self.move_x_permille = self.move_x_permille.clamp(-1000, 1000);
        self.move_z_permille = self.move_z_permille.clamp(-1000, 1000);
        self
    }
}
