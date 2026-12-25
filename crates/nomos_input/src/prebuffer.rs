//! Deterministic `120 ms` quantized input pre-buffer ring and analog axis quantization.

use std::collections::BTreeMap;

use nomos_core::{math::DetMath, Tick};

use crate::{InputError, QuantizedInputFrame, INPUT_PREBUFFER_WINDOW_MS};

/// Standard authoritative simulation tick rate (`60 Hz`).
pub const DEFAULT_TICK_RATE_HZ: u32 = 60;

/// Default lookahead pre-buffer depth for `120 ms` at `60 Hz` (`ceil(120 * 60 / 1000) = 8` ticks).
pub const DEFAULT_PREBUFFER_WINDOW_TICKS: u64 = 8;

/// Computes the deterministic pre-buffer tick depth `ceil(window_ms * tick_rate_hz / 1000)`.
#[inline]
pub const fn prebuffer_window_ticks(window_ms: u32, tick_rate_hz: u32) -> u64 {
    if tick_rate_hz == 0 {
        return 0;
    }
    ((window_ms as u64) * (tick_rate_hz as u64)).div_ceil(1000)
}

/// Deterministically quantizes a raw analog stick/trigger axis in `[-1.0, 1.0]` into integer
/// permille `[-1000, 1000]` with radial/linear inner deadzone rescaling via [`DetMath::round_f32`].
///
/// - Non-finite values (`NaN`, `±Inf`) return `0`.
/// - Values outside `[-1.0, 1.0]` clamp smoothly to `±1.0` (`±1000`).
/// - Values within `[-deadzone, +deadzone]` return `0`; outside values rescale smoothly to
///   `[0..=1000]`.
pub fn quantize_analog_axis(raw: f32, deadzone_permille: u16) -> i16 {
    if !raw.is_finite() || deadzone_permille >= 1000 {
        return 0;
    }
    let clamped = raw.clamp(-1.0_f32, 1.0_f32);
    let dz = f32::from(deadzone_permille) / 1000.0_f32;
    let abs_raw = if clamped < 0.0 { -clamped } else { clamped };
    if abs_raw <= dz {
        return 0;
    }
    let denom = 1.0_f32 - dz;
    let rescaled = (abs_raw - dz) / denom;
    let signed = if clamped < 0.0 { -rescaled } else { rescaled };
    let permille = DetMath::round_f32(signed * 1000.0_f32) as i32;
    permille.clamp(-1000, 1000) as i16
}

/// Classification of how a frame was produced by [`InputPreBuffer::pop_for_tick_with_status`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum InputDeliveryStatus {
    /// Exact frame stamped for the requested [`Tick`] was present in the pre-buffer.
    Exact,
    /// Packet for the requested [`Tick`] was delayed; held the last sustained movement/buttons
    /// with one-shot aim deltas zeroed.
    HeldLastInput,
    /// No frame existed for the requested [`Tick`] or any prior tick; emitted zeroed frame.
    DefaultZero,
}

/// Deterministic `BTreeMap`-backed quantized input pre-buffer (`120 ms` = `8` ticks @ `60 Hz`
/// default lookahead window).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct InputPreBuffer {
    window_ms: u32,
    tick_rate_hz: u32,
    window_ticks: u64,
    frames: BTreeMap<Tick, QuantizedInputFrame>,
    last_delivered: Option<QuantizedInputFrame>,
}

impl Default for InputPreBuffer {
    fn default() -> Self {
        Self::new_default()
    }
}

impl InputPreBuffer {
    /// Creates an [`InputPreBuffer`] with the standard Nomos `120 ms` (`8` ticks @ `60 Hz`) window.
    #[inline]
    pub const fn new_default() -> Self {
        Self {
            window_ms: INPUT_PREBUFFER_WINDOW_MS,
            tick_rate_hz: DEFAULT_TICK_RATE_HZ,
            window_ticks: DEFAULT_PREBUFFER_WINDOW_TICKS,
            frames: BTreeMap::new(),
            last_delivered: None,
        }
    }

    /// Creates an [`InputPreBuffer`] for a custom millisecond window and fixed tick rate.
    pub fn with_window(window_ms: u32, tick_rate_hz: u32) -> Result<Self, InputError> {
        if tick_rate_hz == 0 {
            return Err(InputError::InvalidTickRate);
        }
        Ok(Self {
            window_ms,
            tick_rate_hz,
            window_ticks: prebuffer_window_ticks(window_ms, tick_rate_hz),
            frames: BTreeMap::new(),
            last_delivered: None,
        })
    }

    /// Configured pre-buffer lookahead window in milliseconds (default `120`).
    #[inline]
    pub const fn window_ms(&self) -> u32 {
        self.window_ms
    }

    /// Configured fixed simulation tick rate in Hz (default `60`).
    #[inline]
    pub const fn tick_rate_hz(&self) -> u32 {
        self.tick_rate_hz
    }

    /// Pre-buffer window depth in ticks (default `8` @ `60 Hz`).
    #[inline]
    pub const fn window_ticks(&self) -> u64 {
        self.window_ticks
    }

    /// Number of quantized frames currently buffered.
    #[inline]
    pub fn len(&self) -> usize {
        self.frames.len()
    }

    /// Returns `true` if no quantized frames are buffered.
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.frames.is_empty()
    }

    /// Peeks at a buffered frame for `tick` without consuming it.
    #[inline]
    pub fn peek(&self, tick: Tick) -> Option<&QuantizedInputFrame> {
        self.frames.get(&tick)
    }

    /// Returns how many frames with `frame.tick >= from_tick` are currently buffered ahead.
    #[inline]
    pub fn buffered_ticks_ahead(&self, from_tick: Tick) -> usize {
        self.frames.range(from_tick..).count()
    }

    /// Returns `true` when at least `window_ticks` frames at or after `start_tick` are buffered
    /// (indicating the `120 ms` pre-buffer lookahead is primed for smooth jitter-free playback).
    #[inline]
    pub fn is_prebuffer_filled(&self, start_tick: Tick) -> bool {
        self.buffered_ticks_ahead(start_tick) as u64 >= self.window_ticks
    }

    /// Inserts (or replaces) a quantized input frame keyed by its authoritative [`Tick`].
    ///
    /// Analog axes are sanitized to `[-1000, 1000]` before storage.
    #[inline]
    pub fn push_quantized(&mut self, frame: QuantizedInputFrame) {
        let sanitized = frame.sanitized();
        self.frames.insert(sanitized.tick, sanitized);
    }

    /// Pops the quantized frame for `tick`, falling back deterministically to holding the last
    /// delivered movement/action state (with one-shot aim deltas zeroed) if the packet is delayed.
    #[inline]
    pub fn pop_for_tick(&mut self, tick: Tick) -> QuantizedInputFrame {
        self.pop_for_tick_with_status(tick).0
    }

    /// Pops the quantized frame for `tick` along with its [`InputDeliveryStatus`].
    pub fn pop_for_tick_with_status(
        &mut self,
        tick: Tick,
    ) -> (QuantizedInputFrame, InputDeliveryStatus) {
        if let Some(frame) = self.frames.remove(&tick) {
            self.last_delivered = Some(frame);
            return (frame, InputDeliveryStatus::Exact);
        }

        if let Some(last) = self.last_delivered {
            let held = QuantizedInputFrame {
                tick,
                move_x_permille: last.move_x_permille,
                move_z_permille: last.move_z_permille,
                // One-shot incremental aim deltas are never replayed during packet delay.
                aim_yaw_delta_micro_rad: 0,
                aim_pitch_delta_micro_rad: 0,
                action_buttons_mask: last.action_buttons_mask,
            };
            (held, InputDeliveryStatus::HeldLastInput)
        } else {
            let zero = QuantizedInputFrame {
                tick,
                ..QuantizedInputFrame::default()
            };
            (zero, InputDeliveryStatus::DefaultZero)
        }
    }

    /// Removes all buffered frames strictly older than `tick` and returns the number pruned.
    pub fn prune_before(&mut self, tick: Tick) -> usize {
        let kept = self.frames.split_off(&tick);
        let pruned = self.frames.len();
        self.frames = kept;
        pruned
    }
}
