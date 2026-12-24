#![forbid(unsafe_code)]
//! `nomos_audio` — Spatial Audio Bus (`.audio_bus.ron`) & Physical Acoustic Propagation.
//!
//! Integrates `firewheel` real-time mixing with Apache-2.0 `Steam Audio` (`audionimbus`)
//! backed by Jolt BVH geometry for physical occlusion, transmission, and doorway diffraction.

use nomos_core::WorldPos;
use serde::{Deserialize, Serialize};

/// Logical audio bus channel in `.audio_bus.ron`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
pub enum AudioBusChannel {
    Master,
    TacticalFootstepsAndFoley,
    WeaponBallistics,
    DialogueVoice,
    AmbientEnvironment,
    MusicScore,
}

/// Physical acoustic propagation result between emitter and listener ( Presentation-domain ).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct AcousticOcclusionSample {
    pub emitter_pos: WorldPos,
    /// Direct-path occlusion in permille (`0` = clear line-of-sight, `1000` = fully blocked).
    pub direct_occlusion_permille: u16,
    /// Portal/doorway diffraction transmission in permille (`0..=1000`).
    pub diffraction_gain_permille: u16,
}
