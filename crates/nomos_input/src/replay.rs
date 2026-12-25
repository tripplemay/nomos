//! Deterministic input replay log for `NetMode::DeterministicReplay`.
//!
//! Provides a canonical header + strictly tick-ordered [`QuantizedInputFrame`] stream with
//! deterministic BLAKE3 digesting and lossless RON + integrity-checked binary serialization.

use nomos_core::Tick;
use ron::ser::PrettyConfig;
use serde::{Deserialize, Serialize};

use crate::{InputError, InputPreBuffer, QuantizedInputFrame, INPUT_PREBUFFER_WINDOW_MS};

/// 8-byte binary header magic identifying a Nomos deterministic input replay blob.
pub const REPLAY_BINARY_MAGIC: [u8; 8] = *b"NOMOSINP";

/// Current binary/RON replay log schema version.
pub const REPLAY_FORMAT_VERSION: u32 = 1;

/// Fixed binary header size: 8 magic + 4 version + 4 tick_rate + 8 seed + 32 map_hash + 8 start_tick + 8 count = 72 bytes.
const REPLAY_BINARY_HEADER_BYTES: usize = 72;

/// Fixed encoded size of one [`QuantizedInputFrame`] in binary replay payloads (`24` bytes).
const REPLAY_BINARY_FRAME_BYTES: usize = 24;

/// Trailing BLAKE3 digest length (`32` bytes).
const REPLAY_BINARY_TRAILER_BYTES: usize = 32;

/// Authoritative header binding a replay stream to its simulation tick rate, world seed, and
/// `.input.ron` action-map digest.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct ReplayHeader {
    pub format_version: u32,
    pub tick_rate_hz: u32,
    pub initial_world_seed: u64,
    pub action_map_blake3: [u8; 32],
    pub start_tick: Tick,
}

impl ReplayHeader {
    /// Creates a new replay header pinned to [`REPLAY_FORMAT_VERSION`].
    #[inline]
    pub const fn new(
        tick_rate_hz: u32,
        initial_world_seed: u64,
        action_map_blake3: [u8; 32],
        start_tick: Tick,
    ) -> Self {
        Self {
            format_version: REPLAY_FORMAT_VERSION,
            tick_rate_hz,
            initial_world_seed,
            action_map_blake3,
            start_tick,
        }
    }
}

/// Canonical, strictly tick-sorted deterministic input replay log.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct DeterministicInputReplayLog {
    pub header: ReplayHeader,
    pub frames: Vec<QuantizedInputFrame>,
}

impl DeterministicInputReplayLog {
    /// Creates an empty replay log after validating the header.
    pub fn new(header: ReplayHeader) -> Result<Self, InputError> {
        validate_header(header)?;
        Ok(Self {
            header,
            frames: Vec::new(),
        })
    }

    /// Builds a validated replay log from an arbitrary frame list by sorting by [`Tick`],
    /// sanitizing axes, and rejecting duplicate or pre-start-tick entries.
    pub fn from_frames(
        header: ReplayHeader,
        mut frames: Vec<QuantizedInputFrame>,
    ) -> Result<Self, InputError> {
        validate_header(header)?;
        for f in &mut frames {
            *f = f.sanitized();
        }
        frames.sort_by_key(|f| f.tick);
        let log = Self { header, frames };
        log.validate()?;
        Ok(log)
    }

    /// Appends a frame in strictly increasing [`Tick`] order (`frame.tick >= header.start_tick`).
    pub fn push_frame(&mut self, frame: QuantizedInputFrame) -> Result<(), InputError> {
        let sanitized = frame.sanitized();
        if sanitized.tick < self.header.start_tick {
            return Err(InputError::FrameBeforeStartTick {
                tick: sanitized.tick,
                start_tick: self.header.start_tick,
            });
        }
        if let Some(last) = self.frames.last() {
            if sanitized.tick <= last.tick {
                return Err(InputError::NonMonotonicReplayTick {
                    previous: last.tick,
                    got: sanitized.tick,
                });
            }
        }
        self.frames.push(sanitized);
        Ok(())
    }

    /// Validates header integrity, strictly ascending ticks, and sanitized axis ranges.
    pub fn validate(&self) -> Result<(), InputError> {
        validate_header(self.header)?;
        let mut prev: Option<Tick> = None;
        for frame in &self.frames {
            if frame.tick < self.header.start_tick {
                return Err(InputError::FrameBeforeStartTick {
                    tick: frame.tick,
                    start_tick: self.header.start_tick,
                });
            }
            if let Some(p) = prev {
                if frame.tick <= p {
                    return Err(InputError::NonMonotonicReplayTick {
                        previous: p,
                        got: frame.tick,
                    });
                }
            }
            if !(-1000..=1000).contains(&frame.move_x_permille)
                || !(-1000..=1000).contains(&frame.move_z_permille)
            {
                return Err(InputError::UnsanitizedAnalogAxis { tick: frame.tick });
            }
            prev = Some(frame.tick);
        }
        Ok(())
    }

    /// Computes a cross-platform canonical 32-byte BLAKE3 digest over header + sorted frames.
    pub fn blake3_digest(&self) -> [u8; 32] {
        let mut hasher = blake3::Hasher::new();
        hasher.update(b"NOMOS_INPUT_REPLAY_V1");
        hasher.update(&self.header.format_version.to_le_bytes());
        hasher.update(&self.header.tick_rate_hz.to_le_bytes());
        hasher.update(&self.header.initial_world_seed.to_le_bytes());
        hasher.update(&self.header.action_map_blake3);
        hasher.update(&self.header.start_tick.0.to_le_bytes());
        hasher.update(&(self.frames.len() as u64).to_le_bytes());
        for frame in &self.frames {
            hasher.update(&frame.tick.0.to_le_bytes());
            hasher.update(&frame.move_x_permille.to_le_bytes());
            hasher.update(&frame.move_z_permille.to_le_bytes());
            hasher.update(&frame.aim_yaw_delta_micro_rad.to_le_bytes());
            hasher.update(&frame.aim_pitch_delta_micro_rad.to_le_bytes());
            hasher.update(&frame.action_buttons_mask.to_le_bytes());
        }
        *hasher.finalize().as_bytes()
    }

    /// Serializes this validated replay log to pretty-printed RON.
    pub fn to_ron_pretty(&self) -> Result<String, InputError> {
        self.validate()?;
        let pretty = PrettyConfig::new()
            .struct_names(true)
            .separate_tuple_members(true);
        ron::ser::to_string_pretty(self, pretty).map_err(|e| InputError::RonEncode(e.to_string()))
    }

    /// Parses and validates a replay log from RON text.
    pub fn from_ron_str(src: &str) -> Result<Self, InputError> {
        let log: Self = ron::from_str(src).map_err(|e| InputError::RonDecode(e.to_string()))?;
        log.validate()?;
        Ok(log)
    }

    /// Encodes this replay log into a compact little-endian binary stream sealed with a
    /// trailing 32-byte BLAKE3 integrity digest.
    pub fn to_binary_bytes(&self) -> Result<Vec<u8>, InputError> {
        self.validate()?;
        let payload_len = self
            .frames
            .len()
            .checked_mul(REPLAY_BINARY_FRAME_BYTES)
            .and_then(|n| n.checked_add(REPLAY_BINARY_HEADER_BYTES + REPLAY_BINARY_TRAILER_BYTES))
            .ok_or(InputError::BinaryFormat("replay byte length overflow"))?;
        let mut out = Vec::with_capacity(payload_len);
        out.extend_from_slice(&REPLAY_BINARY_MAGIC);
        out.extend_from_slice(&self.header.format_version.to_le_bytes());
        out.extend_from_slice(&self.header.tick_rate_hz.to_le_bytes());
        out.extend_from_slice(&self.header.initial_world_seed.to_le_bytes());
        out.extend_from_slice(&self.header.action_map_blake3);
        out.extend_from_slice(&self.header.start_tick.0.to_le_bytes());
        out.extend_from_slice(&(self.frames.len() as u64).to_le_bytes());

        for frame in &self.frames {
            out.extend_from_slice(&frame.tick.0.to_le_bytes());
            out.extend_from_slice(&frame.move_x_permille.to_le_bytes());
            out.extend_from_slice(&frame.move_z_permille.to_le_bytes());
            out.extend_from_slice(&frame.aim_yaw_delta_micro_rad.to_le_bytes());
            out.extend_from_slice(&frame.aim_pitch_delta_micro_rad.to_le_bytes());
            out.extend_from_slice(&frame.action_buttons_mask.to_le_bytes());
        }

        out.extend_from_slice(&self.blake3_digest());
        Ok(out)
    }

    /// Decodes a binary replay stream, validates header/frame invariants, and verifies its
    /// trailing BLAKE3 integrity digest.
    pub fn from_binary_bytes(bytes: &[u8]) -> Result<Self, InputError> {
        let min_len = REPLAY_BINARY_HEADER_BYTES + REPLAY_BINARY_TRAILER_BYTES;
        if bytes.len() < min_len {
            return Err(InputError::BinaryFormat(
                "buffer shorter than replay header + BLAKE3 trailer",
            ));
        }
        if bytes[0..8] != REPLAY_BINARY_MAGIC {
            return Err(InputError::BinaryFormat("invalid replay binary magic"));
        }

        let format_version = read_u32_le(bytes, 8)?;
        let tick_rate_hz = read_u32_le(bytes, 12)?;
        let initial_world_seed = read_u64_le(bytes, 16)?;
        let mut action_map_blake3 = [0u8; 32];
        action_map_blake3.copy_from_slice(&bytes[24..56]);
        let start_tick = Tick(read_u64_le(bytes, 56)?);
        let frame_count_u64 = read_u64_le(bytes, 64)?;
        let frame_count = usize::try_from(frame_count_u64)
            .map_err(|_| InputError::BinaryFormat("frame_count exceeds usize"))?;

        let expected_len = frame_count
            .checked_mul(REPLAY_BINARY_FRAME_BYTES)
            .and_then(|n| n.checked_add(min_len))
            .ok_or(InputError::BinaryFormat("frame_count byte size overflow"))?;
        if bytes.len() != expected_len {
            return Err(InputError::BinaryFormat(
                "binary length does not match header frame_count",
            ));
        }

        let header = ReplayHeader {
            format_version,
            tick_rate_hz,
            initial_world_seed,
            action_map_blake3,
            start_tick,
        };

        let mut frames = Vec::with_capacity(frame_count);
        let mut cursor = REPLAY_BINARY_HEADER_BYTES;
        for _ in 0..frame_count {
            let tick = Tick(read_u64_le(bytes, cursor)?);
            let move_x_permille = read_i16_le(bytes, cursor + 8)?;
            let move_z_permille = read_i16_le(bytes, cursor + 10)?;
            let aim_yaw_delta_micro_rad = read_i32_le(bytes, cursor + 12)?;
            let aim_pitch_delta_micro_rad = read_i32_le(bytes, cursor + 16)?;
            let action_buttons_mask = read_u32_le(bytes, cursor + 20)?;
            frames.push(QuantizedInputFrame {
                tick,
                move_x_permille,
                move_z_permille,
                aim_yaw_delta_micro_rad,
                aim_pitch_delta_micro_rad,
                action_buttons_mask,
            });
            cursor += REPLAY_BINARY_FRAME_BYTES;
        }

        let mut expected_digest = [0u8; 32];
        expected_digest.copy_from_slice(&bytes[cursor..cursor + REPLAY_BINARY_TRAILER_BYTES]);

        let log = Self { header, frames };
        let computed = log.blake3_digest();
        if computed != expected_digest {
            return Err(InputError::ReplayIntegrityMismatch {
                expected: expected_digest,
                computed,
            });
        }
        log.validate()?;
        Ok(log)
    }

    /// Loads all replay frames into a freshly initialized [`InputPreBuffer`] matching the replay's
    /// tick rate for deterministic playback.
    pub fn to_prebuffer(&self) -> Result<InputPreBuffer, InputError> {
        self.validate()?;
        let mut buf =
            InputPreBuffer::with_window(INPUT_PREBUFFER_WINDOW_MS, self.header.tick_rate_hz)?;
        for &frame in &self.frames {
            buf.push_quantized(frame);
        }
        Ok(buf)
    }
}

fn validate_header(header: ReplayHeader) -> Result<(), InputError> {
    if header.format_version != REPLAY_FORMAT_VERSION {
        return Err(InputError::UnsupportedReplayVersion {
            version: header.format_version,
        });
    }
    if header.tick_rate_hz == 0 {
        return Err(InputError::InvalidTickRate);
    }
    Ok(())
}

#[inline]
fn read_i16_le(bytes: &[u8], offset: usize) -> Result<i16, InputError> {
    let slice: [u8; 2] = bytes
        .get(offset..offset + 2)
        .and_then(|s| s.try_into().ok())
        .ok_or(InputError::BinaryFormat("unexpected EOF reading i16"))?;
    Ok(i16::from_le_bytes(slice))
}

#[inline]
fn read_i32_le(bytes: &[u8], offset: usize) -> Result<i32, InputError> {
    let slice: [u8; 4] = bytes
        .get(offset..offset + 4)
        .and_then(|s| s.try_into().ok())
        .ok_or(InputError::BinaryFormat("unexpected EOF reading i32"))?;
    Ok(i32::from_le_bytes(slice))
}

#[inline]
fn read_u32_le(bytes: &[u8], offset: usize) -> Result<u32, InputError> {
    let slice: [u8; 4] = bytes
        .get(offset..offset + 4)
        .and_then(|s| s.try_into().ok())
        .ok_or(InputError::BinaryFormat("unexpected EOF reading u32"))?;
    Ok(u32::from_le_bytes(slice))
}

#[inline]
fn read_u64_le(bytes: &[u8], offset: usize) -> Result<u64, InputError> {
    let slice: [u8; 8] = bytes
        .get(offset..offset + 8)
        .and_then(|s| s.try_into().ok())
        .ok_or(InputError::BinaryFormat("unexpected EOF reading u64"))?;
    Ok(u64::from_le_bytes(slice))
}
