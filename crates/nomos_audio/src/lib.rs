#![forbid(unsafe_code)]
//! `nomos_audio` — Spatial Audio Bus (`.audio_bus.ron`) & Physical Acoustic Propagation.
//!
//! Integrates declarative `.audio_bus.ron` bus mixing with deterministic sidechain ducking
//! and Jolt BVH physical acoustic occlusion & doorway diffraction propagation.

pub mod acoustics;
pub mod bus;

use nomos_core::WorldPos;
use serde::{Deserialize, Serialize};
use thiserror::Error;

pub use crate::acoustics::{AcousticConfig, AcousticPortal, AcousticPropagationEngine};
pub use crate::bus::{
    AudioBusGraphDocument, AudioBusNodeSpec, AudioMixerState, ResolvedBusGain,
    AUDIO_BUS_SCHEMA_VERSION, MAX_BUS_GAIN_PERMILLE,
};

/// Logical audio bus channel in `.audio_bus.ron`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub enum AudioBusChannel {
    Master,
    TacticalFootstepsAndFoley,
    WeaponBallistics,
    DialogueVoice,
    AmbientEnvironment,
    MusicScore,
}

/// Physical acoustic propagation result between emitter and listener (Presentation-domain).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct AcousticOcclusionSample {
    pub emitter_pos: WorldPos,
    /// Direct-path occlusion in permille (`0` = clear line-of-sight, `1000` = fully blocked).
    pub direct_occlusion_permille: u16,
    /// Portal/doorway diffraction transmission in permille (`0..=1000`).
    pub diffraction_gain_permille: u16,
}

impl AcousticOcclusionSample {
    /// Combined effective acoustic transmission in permille (`0..=1000`), taking the stronger of
    /// the direct attenuated path (`1000 - direct_occlusion_permille`) and portal diffraction.
    #[inline]
    pub fn effective_transmission_permille(&self) -> u16 {
        let direct_gain = 1000_u16.saturating_sub(self.direct_occlusion_permille.min(1000));
        direct_gain.max(self.diffraction_gain_permille.min(1000))
    }
}

/// Errors produced by `nomos_audio` mixing graph loading or acoustic propagation queries.
#[derive(Debug, Error, PartialEq, Eq)]
pub enum AudioError {
    #[error("failed to parse .audio_bus.ron document: {0}")]
    RonParse(String),
    #[error("failed to serialize .audio_bus.ron document: {0}")]
    RonSerialize(String),
    #[error("audio bus graph must define AudioBusChannel::Master")]
    MissingMasterBus,
    #[error("duplicate audio bus definition for {0:?}")]
    DuplicateBus(AudioBusChannel),
    #[error("unknown audio bus channel: {0:?}")]
    UnknownBus(AudioBusChannel),
    #[error("invalid parent routing for {channel:?}: {reason}")]
    InvalidRouting {
        channel: AudioBusChannel,
        reason: String,
    },
    #[error("invalid bus gain_permille ({gain}) for {channel:?}: must be <= {MAX_BUS_GAIN_PERMILLE}")]
    InvalidGain { channel: AudioBusChannel, gain: u16 },
    #[error("invalid duck_amount_permille ({amount}) for {channel:?}: must be <= 1000")]
    InvalidDuckAmount {
        channel: AudioBusChannel,
        amount: u16,
    },
    #[error("bus {0:?} cannot sidechain-duck itself")]
    SelfDucking(AudioBusChannel),
    #[error("invalid max_voices (0) for {0:?}: must be >= 1")]
    InvalidMaxVoices(AudioBusChannel),
    #[error("invalid acoustic solver configuration: {0}")]
    InvalidAcousticConfig(String),
    #[error("physics raycast failed during acoustic propagation: {0}")]
    Physics(String),
}
