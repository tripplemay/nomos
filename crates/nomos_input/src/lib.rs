#![forbid(unsafe_code)]
//! `nomos_input` — Quantized Deterministic Input Stream, `.input.ron` Action Map,
//! `120ms` Pre-Buffer Ring & Replay Log.
//!
//! Analog stick / mouse deltas quantize to signed integer permille (`-1000..=1000`) or
//! microradians before entering [`nomos_ecs::SimWorld`], guaranteeing zero float drift between
//! live play, `nomos_net` rollback prediction, and deterministic replay logs.

pub mod action_map;
pub mod prebuffer;
pub mod replay;

use bytemuck::{Pod, Zeroable};
use nomos_core::Tick;
use nomos_ecs::PodComponent;
use serde::{Deserialize, Serialize};
use thiserror::Error;

pub use action_map::{
    ActionBindingSpec, ActionMapDocument, AnalogAxisConfig, GamepadBinding, KeyBinding,
    MAX_ACTION_BIT, MAX_DEADZONE_PERMILLE, MAX_SENSITIVITY_PERMILLE,
};
pub use prebuffer::{
    prebuffer_window_ticks, quantize_analog_axis, InputDeliveryStatus, InputPreBuffer,
    DEFAULT_PREBUFFER_WINDOW_TICKS, DEFAULT_TICK_RATE_HZ,
};
pub use replay::{
    DeterministicInputReplayLog, ReplayHeader, REPLAY_BINARY_MAGIC, REPLAY_FORMAT_VERSION,
};

/// Standard input pre-buffer lookahead window in milliseconds (`120 ms`).
pub const INPUT_PREBUFFER_WINDOW_MS: u32 = 120;

/// Errors returned by `.input.ron` action maps, pre-buffers, and replay log codecs.
#[derive(Debug, Error, PartialEq, Eq)]
pub enum InputError {
    #[error("RON decode error: {0}")]
    RonDecode(String),
    #[error("RON encode error: {0}")]
    RonEncode(String),
    #[error("invalid action map: {0}")]
    InvalidActionMap(String),
    #[error("duplicate action_bit {bit} in .input.ron ActionMapDocument")]
    DuplicateActionBit { bit: u8 },
    #[error("duplicate action name `{name}` in .input.ron ActionMapDocument")]
    DuplicateActionName { name: String },
    #[error("action `{action}` specifies out-of-range action_bit {bit} (valid range: 0..=31)")]
    ActionBitOutOfRange { action: String, bit: u8 },
    #[error("axis `{axis}` deadzone_permille {deadzone_permille} out of range (valid: 0..=999)")]
    DeadzoneOutOfRange {
        axis: &'static str,
        deadzone_permille: u16,
    },
    #[error(
        "axis `{axis}` sensitivity_permille {sensitivity_permille} out of range (valid: 1..=10000)"
    )]
    SensitivityOutOfRange {
        axis: &'static str,
        sensitivity_permille: u16,
    },
    #[error("invalid tick_rate_hz: must be > 0")]
    InvalidTickRate,
    #[error("unsupported replay format_version: {version}")]
    UnsupportedReplayVersion { version: u32 },
    #[error("replay frame tick {tick:?} precedes header start_tick {start_tick:?}")]
    FrameBeforeStartTick { tick: Tick, start_tick: Tick },
    #[error("replay frame ticks must be strictly increasing (prev={previous:?}, got={got:?})")]
    NonMonotonicReplayTick { previous: Tick, got: Tick },
    #[error("unsanitized analog axis outside [-1000, 1000] at tick {tick:?}")]
    UnsanitizedAnalogAxis { tick: Tick },
    #[error("invalid binary replay payload: {0}")]
    BinaryFormat(&'static str),
    #[error("replay binary BLAKE3 integrity mismatch")]
    ReplayIntegrityMismatch {
        expected: [u8; 32],
        computed: [u8; 32],
    },
}

/// POD quantized player command frame stamped to an authoritative [`Tick`].
#[repr(C, align(8))]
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

const _: () = {
    assert!(core::mem::size_of::<QuantizedInputFrame>() == 24);
    assert!(core::mem::align_of::<QuantizedInputFrame>() == 8);
};

impl PodComponent for QuantizedInputFrame {
    const NAME: &'static str = "nomos_input::QuantizedInputFrame";
    const SCHEMA_VERSION: u32 = 1;
    const FIELD_DESCRIPTORS: &'static [(&'static str, u32, u32)] = &[
        (
            "tick",
            core::mem::offset_of!(QuantizedInputFrame, tick) as u32,
            core::mem::size_of::<Tick>() as u32,
        ),
        (
            "move_x_permille",
            core::mem::offset_of!(QuantizedInputFrame, move_x_permille) as u32,
            core::mem::size_of::<i16>() as u32,
        ),
        (
            "move_z_permille",
            core::mem::offset_of!(QuantizedInputFrame, move_z_permille) as u32,
            core::mem::size_of::<i16>() as u32,
        ),
        (
            "aim_yaw_delta_micro_rad",
            core::mem::offset_of!(QuantizedInputFrame, aim_yaw_delta_micro_rad) as u32,
            core::mem::size_of::<i32>() as u32,
        ),
        (
            "aim_pitch_delta_micro_rad",
            core::mem::offset_of!(QuantizedInputFrame, aim_pitch_delta_micro_rad) as u32,
            core::mem::size_of::<i32>() as u32,
        ),
        (
            "action_buttons_mask",
            core::mem::offset_of!(QuantizedInputFrame, action_buttons_mask) as u32,
            core::mem::size_of::<u32>() as u32,
        ),
    ];
}

impl QuantizedInputFrame {
    /// Clamps analog movement axes strictly within `[-1000, 1000]`.
    #[inline]
    pub fn sanitized(mut self) -> Self {
        self.move_x_permille = self.move_x_permille.clamp(-1000, 1000);
        self.move_z_permille = self.move_z_permille.clamp(-1000, 1000);
        self
    }

    /// Sets a single discrete action bit (`0..=31`) in `action_buttons_mask`.
    #[inline]
    pub fn with_action_bit(mut self, bit: u8) -> Self {
        if bit <= MAX_ACTION_BIT {
            self.action_buttons_mask |= 1u32 << bit;
        }
        self
    }

    /// Checks whether discrete action bit (`0..=31`) is pressed in `action_buttons_mask`.
    #[inline]
    pub const fn has_action_bit(&self, bit: u8) -> bool {
        bit <= MAX_ACTION_BIT && (self.action_buttons_mask & (1u32 << bit)) != 0
    }
}

#[cfg(test)]
mod tests {
    use nomos_ecs::SimWorld;

    use super::*;

    #[test]
    fn action_map_ron_roundtrip_and_validation() {
        let doc = ActionMapDocument::default_profile();
        let ron_text = doc.to_ron_pretty().unwrap();
        let decoded = ActionMapDocument::from_ron_str(&ron_text).unwrap();
        assert_eq!(doc, decoded);
        assert_eq!(doc.blake3_digest(), decoded.blake3_digest());
        assert_eq!(decoded.bit_for_action("jump"), Some(2));
        assert_eq!(decoded.mask_for_action("jump"), Some(1 << 2));

        // Duplicate action_bit must be rejected
        let mut dup_bit = doc.clone();
        dup_bit.actions.push(ActionBindingSpec {
            name: "sprint".to_owned(),
            action_bit: 2, // duplicates `jump`
            keys: vec![KeyBinding::Key("ShiftLeft".to_owned())],
            gamepad: vec![],
        });
        assert_eq!(
            dup_bit.validate(),
            Err(InputError::DuplicateActionBit { bit: 2 })
        );

        // Out-of-range action_bit (> 31) must be rejected
        let mut bad_bit = doc.clone();
        bad_bit.actions[0].action_bit = 32;
        assert!(matches!(
            bad_bit.validate(),
            Err(InputError::ActionBitOutOfRange { bit: 32, .. })
        ));

        // Out-of-range deadzone (>= 1000) must be rejected
        let mut bad_dz = doc.clone();
        bad_dz.move_axis.deadzone_permille = 1000;
        assert_eq!(
            bad_dz.validate(),
            Err(InputError::DeadzoneOutOfRange {
                axis: "move_axis",
                deadzone_permille: 1000,
            })
        );

        // Zero sensitivity must be rejected
        let mut bad_sens = doc;
        bad_sens.aim_axis.sensitivity_permille = 0;
        assert_eq!(
            bad_sens.validate(),
            Err(InputError::SensitivityOutOfRange {
                axis: "aim_axis",
                sensitivity_permille: 0,
            })
        );
    }

    #[test]
    fn prebuffer_120ms_lookahead_delay_hold_and_prune() {
        let mut prebuf = InputPreBuffer::new_default();
        assert_eq!(prebuf.window_ms(), INPUT_PREBUFFER_WINDOW_MS);
        assert_eq!(prebuf.tick_rate_hz(), 60);
        assert_eq!(prebuf.window_ticks(), 8);

        // Push 120ms lookahead (ticks 10..18 = 8 ticks), skipping tick 13 to simulate packet delay
        for t in [10u64, 11, 12, 14, 15, 16, 17, 18] {
            prebuf.push_quantized(
                QuantizedInputFrame {
                    tick: Tick(t),
                    move_x_permille: 1200, // intentionally out-of-range to test sanitize
                    move_z_permille: -750,
                    aim_yaw_delta_micro_rad: 4_000,
                    aim_pitch_delta_micro_rad: -1_500,
                    action_buttons_mask: 1 << 2,
                },
            );
        }
        assert!(prebuf.is_prebuffer_filled(Tick(10)));

        // Pop ticks 10, 11, 12 -> exact frames with sanitized move_x == 1000
        let (f10, s10) = prebuf.pop_for_tick_with_status(Tick(10));
        assert_eq!(s10, InputDeliveryStatus::Exact);
        assert_eq!(f10.move_x_permille, 1000);
        assert_eq!(f10.aim_yaw_delta_micro_rad, 4_000);
        assert_eq!(prebuf.pop_for_tick(Tick(11)).tick, Tick(11));
        assert_eq!(prebuf.pop_for_tick(Tick(12)).tick, Tick(12));

        // Tick 13 packet was delayed -> deterministic last-input hold fallback with aim deltas zeroed
        let (f13, s13) = prebuf.pop_for_tick_with_status(Tick(13));
        assert_eq!(s13, InputDeliveryStatus::HeldLastInput);
        assert_eq!(f13.tick, Tick(13));
        assert_eq!(f13.move_x_permille, 1000);
        assert_eq!(f13.move_z_permille, -750);
        assert_eq!(f13.action_buttons_mask, 1 << 2);
        assert_eq!(f13.aim_yaw_delta_micro_rad, 0);
        assert_eq!(f13.aim_pitch_delta_micro_rad, 0);

        // Prune ticks strictly before 16 (removes 14 and 15, keeps 16, 17, 18)
        let pruned = prebuf.prune_before(Tick(16));
        assert_eq!(pruned, 2);
        assert_eq!(prebuf.len(), 3);
        assert!(prebuf.peek(Tick(15)).is_none());
        assert!(prebuf.peek(Tick(16)).is_some());
    }

    #[test]
    fn analog_quantization_deadzone_rescaling_and_clamping() {
        // Inside or on deadzone boundary -> 0
        assert_eq!(quantize_analog_axis(0.0, 100), 0);
        assert_eq!(quantize_analog_axis(-0.0, 100), 0);
        assert_eq!(quantize_analog_axis(0.09, 100), 0);
        assert_eq!(quantize_analog_axis(-0.10, 100), 0);

        // Midpoint between 0.10 and 1.00 is 0.55 -> +500 / -500
        assert_eq!(quantize_analog_axis(0.55, 100), 500);
        assert_eq!(quantize_analog_axis(-0.55, 100), -500);

        // Full deflection and out-of-range clamping
        assert_eq!(quantize_analog_axis(1.0, 100), 1000);
        assert_eq!(quantize_analog_axis(2.5, 100), 1000);
        assert_eq!(quantize_analog_axis(-3.0, 100), -1000);

        // Non-finite and invalid deadzone safety
        assert_eq!(quantize_analog_axis(f32::NAN, 100), 0);
        assert_eq!(quantize_analog_axis(f32::INFINITY, 100), 0);
        assert_eq!(quantize_analog_axis(0.8, 1000), 0);
    }

    #[test]
    fn replay_log_ron_binary_roundtrip_and_blake3_integrity() {
        let map = ActionMapDocument::default_profile();
        let header = ReplayHeader::new(60, 0x1122_3344_5566_7788, map.blake3_digest(), Tick(0));
        let mut log = DeterministicInputReplayLog::new(header).unwrap();

        for i in 0..16u64 {
            let frame = QuantizedInputFrame {
                tick: Tick(i),
                move_x_permille: ((i as i16) * 50) - 400,
                move_z_permille: -1000,
                aim_yaw_delta_micro_rad: (i as i32) * 1_250,
                aim_pitch_delta_micro_rad: -(i as i32) * 300,
                action_buttons_mask: if i % 4 == 0 { 1 << 0 } else { 0 },
            };
            log.push_frame(frame).unwrap();
        }

        let digest = log.blake3_digest();

        // RON roundtrip preserves exact frames and BLAKE3 digest
        let ron_str = log.to_ron_pretty().unwrap();
        let from_ron = DeterministicInputReplayLog::from_ron_str(&ron_str).unwrap();
        assert_eq!(from_ron, log);
        assert_eq!(from_ron.blake3_digest(), digest);

        // Binary roundtrip preserves exact frames and BLAKE3 digest
        let bin = log.to_binary_bytes().unwrap();
        let from_bin = DeterministicInputReplayLog::from_binary_bytes(&bin).unwrap();
        assert_eq!(from_bin, log);
        assert_eq!(from_bin.blake3_digest(), digest);

        // Loading into InputPreBuffer reproduces every frame cleanly
        let mut prebuf = from_bin.to_prebuffer().unwrap();
        assert!(prebuf.is_prebuffer_filled(Tick(0)));
        for expected in &log.frames {
            let (got, status) = prebuf.pop_for_tick_with_status(expected.tick);
            assert_eq!(status, InputDeliveryStatus::Exact);
            assert_eq!(got, *expected);
        }

        // Tampering a single bit inside header, payload, or trailer MUST fail BLAKE3 integrity check
        for idx in [16usize, bin.len() / 2, bin.len() - 1] {
            let mut tampered = bin.clone();
            tampered[idx] ^= 0x01;
            assert!(
                matches!(
                    DeterministicInputReplayLog::from_binary_bytes(&tampered),
                    Err(InputError::ReplayIntegrityMismatch { .. })
                ),
                "expected ReplayIntegrityMismatch when flipping byte {idx}"
            );
        }

        // Unsorted frames sort deterministically via `from_frames`, while duplicate ticks fail
        let unordered = vec![log.frames[3], log.frames[0], log.frames[2], log.frames[1]];
        let sorted = DeterministicInputReplayLog::from_frames(header, unordered).unwrap();
        assert_eq!(sorted.frames, log.frames[..4]);

        let dup = vec![log.frames[1], log.frames[1]];
        assert!(matches!(
            DeterministicInputReplayLog::from_frames(header, dup),
            Err(InputError::NonMonotonicReplayTick { .. })
        ));
    }

    #[test]
    fn action_map_axis_helpers_and_empty_prebuffer_default_zero() {
        let mut map = ActionMapDocument::default_profile();
        map.move_axis = AnalogAxisConfig {
            deadzone_permille: 100,
            sensitivity_permille: 2000, // 2.0x
            invert: true,
        };
        map.aim_axis = AnalogAxisConfig {
            deadzone_permille: 0,
            sensitivity_permille: 1500, // 1.5x
            invert: false,
        };
        // 0.325 -> (0.325 - 0.1) / 0.9 = 0.25 -> 250 * 2.0 = 500 -> inverted = -500
        assert_eq!(map.quantize_move_axis(0.325), -500);
        // 0.1 rad * 1_000_000 * 1.5 = 150_000 micro-rad
        assert_eq!(map.quantize_aim_delta_micro_rad(0.1), 150_000);

        let mut empty_buf = InputPreBuffer::new_default();
        let (frame, status) = empty_buf.pop_for_tick_with_status(Tick(5));
        assert_eq!(status, InputDeliveryStatus::DefaultZero);
        assert_eq!(frame.tick, Tick(5));
        assert_eq!(frame.move_x_permille, 0);
        assert_eq!(frame.action_buttons_mask, 0);
        assert_eq!(prebuffer_window_ticks(120, 60), 8);
        assert_eq!(prebuffer_window_ticks(120, 120), 15);
    }

    #[test]
    fn quantized_input_frame_works_as_sim_world_pod_component() {
        let mut sim = SimWorld::new();
        let player = sim.spawn();
        let frame = QuantizedInputFrame {
            tick: Tick(42),
            move_x_permille: 500,
            move_z_permille: -1000,
            aim_yaw_delta_micro_rad: 12_500,
            aim_pitch_delta_micro_rad: -3_000,
            action_buttons_mask: 0,
        }
        .with_action_bit(3);

        assert!(frame.has_action_bit(3));
        assert!(!frame.has_action_bit(4));

        sim.insert_component(player, frame).unwrap();
        let fetched = sim.get_component::<QuantizedInputFrame>(player).unwrap();
        assert_eq!(fetched, frame);
    }
}
