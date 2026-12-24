#![forbid(unsafe_code)]
//! `nomos_sequencer` — Tick-Exact Multi-Track Cutscene & Event Sequencer (`.timeline.ron`).

use nomos_core::Tick;
use serde::{Deserialize, Serialize};

/// Half-open deterministic tick span `[start_tick, end_tick)`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct TimelineTickSpan {
    pub start_tick: Tick,
    pub end_tick: Tick,
}

impl TimelineTickSpan {
    /// Returns `true` iff `tick` falls inside `[start_tick, end_tick)`.
    #[inline]
    pub fn contains(self, tick: Tick) -> bool {
        tick >= self.start_tick && tick < self.end_tick
    }
}

/// Sequencer track payload category in `.timeline.ron`.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum SequencerClipPayload {
    CameraRigSwitch {
        camera_id: String,
    },
    AnimationState {
        target_entity: String,
        clip_uri: String,
    },
    AudioEvent {
        cue_id: String,
    },
    DialogueLine {
        speaker_id: String,
        localization_key: String,
    },
}

/// Authoritative timeline clip bound to a [`TimelineTickSpan`].
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct SequencerClip {
    pub span: TimelineTickSpan,
    pub payload: SequencerClipPayload,
}
