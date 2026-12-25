//! Deterministic tick-exact [`TimelinePlayer`] with enter/stay/exit edge triggers,
//! exact scrub/rewind (`seek`), and BLAKE3 state digest verification.

use std::collections::BTreeSet;

use nomos_core::Tick;
use serde::{Deserialize, Serialize};

use crate::{SequencerClip, SequencerClipPayload, SequencerError, TimelineDocument};

/// Identified clip event emitted in a [`TimelineEvalFrame`].
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct TimelineClipEvent {
    pub track_id: String,
    pub track_index: usize,
    pub clip_index: usize,
    pub clip: SequencerClip,
}

/// Deterministic evaluation snapshot emitted by [`TimelinePlayer::evaluate_at`] or [`TimelinePlayer::seek`].
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct TimelineEvalFrame {
    /// Tick at which this frame was evaluated.
    pub tick: Tick,
    /// All clips whose half-open span `[start_tick, end_tick)` contains `tick`.
    pub active_clips: Vec<TimelineClipEvent>,
    /// Clips newly entering their active span on this transition.
    pub entered_clips: Vec<TimelineClipEvent>,
    /// Clips exiting their active span on this transition.
    pub exited_clips: Vec<TimelineClipEvent>,
    /// `true` once `tick.0 >= document.effective_duration_ticks()`.
    pub completed: bool,
    /// Bit-exact BLAKE3 digest of the player state after evaluating `tick`.
    pub state_blake3: [u8; 32],
}

/// Tick-exact multi-track cutscene & narrative timeline player.
#[derive(Clone, Debug)]
pub struct TimelinePlayer {
    document: TimelineDocument,
    current_tick: Option<Tick>,
    active_set: BTreeSet<(usize, usize)>,
}

impl TimelinePlayer {
    /// Validates `document` and constructs a fresh [`TimelinePlayer`] positioned prior to `Tick(0)`.
    pub fn new(document: TimelineDocument) -> Result<Self, SequencerError> {
        document.validate()?;
        Ok(Self {
            document,
            current_tick: None,
            active_set: BTreeSet::new(),
        })
    }

    /// Returns the immutable [`TimelineDocument`] driven by this player.
    #[inline]
    pub fn document(&self) -> &TimelineDocument {
        &self.document
    }

    /// Returns the last evaluated [`Tick`], or `None` prior to first evaluation / after [`Self::reset`].
    #[inline]
    pub fn current_tick(&self) -> Option<Tick> {
        self.current_tick
    }

    /// Resets playback state back to before `Tick(0)` with an empty active clip set.
    pub fn reset(&mut self) {
        self.current_tick = None;
        self.active_set.clear();
    }

    /// Evaluates the timeline at `tick`, computing active clips plus exact enter/exit edge triggers
    /// relative to the previous evaluated state.
    pub fn evaluate_at(&mut self, tick: Tick) -> TimelineEvalFrame {
        let new_active = self.compute_active_set(tick);

        let entered_clips: Vec<TimelineClipEvent> = new_active
            .difference(&self.active_set)
            .map(|&(t_idx, c_idx)| self.make_event(t_idx, c_idx))
            .collect();

        let exited_clips: Vec<TimelineClipEvent> = self
            .active_set
            .difference(&new_active)
            .map(|&(t_idx, c_idx)| self.make_event(t_idx, c_idx))
            .collect();

        let active_clips: Vec<TimelineClipEvent> = new_active
            .iter()
            .map(|&(t_idx, c_idx)| self.make_event(t_idx, c_idx))
            .collect();

        self.current_tick = Some(tick);
        self.active_set = new_active;

        let state_blake3 = self.state_digest_blake3();
        let completed = tick.0 >= self.document.effective_duration_ticks();

        TimelineEvalFrame {
            tick,
            active_clips,
            entered_clips,
            exited_clips,
            completed,
            state_blake3,
        }
    }

    /// Deterministically scrubs or rewinds playback to `target_tick` without any history drift.
    ///
    /// Reconstructs the exact predecessor active set at `target_tick - 1` (or empty if `target_tick == 0`)
    /// before evaluating `target_tick`, guaranteeing bit-exact parity between linear forward playback
    /// and arbitrary rewind/scrub jumps.
    pub fn seek(&mut self, target_tick: Tick) -> TimelineEvalFrame {
        if target_tick.0 == 0 {
            self.reset();
        } else {
            let prev_tick = Tick(target_tick.0 - 1);
            self.current_tick = Some(prev_tick);
            self.active_set = self.compute_active_set(prev_tick);
        }
        self.evaluate_at(target_tick)
    }

    /// Computes a deterministic BLAKE3 digest covering timeline metadata, current tick, and active clips.
    pub fn state_digest_blake3(&self) -> [u8; 32] {
        let mut hasher = blake3::Hasher::new();
        hasher.update(b"NOMOS_SEQUENCER_STATE_V1");
        hash_str(&mut hasher, &self.document.timeline_id);
        hasher.update(&self.document.tick_rate_hz.to_le_bytes());
        hasher.update(&self.document.effective_duration_ticks().to_le_bytes());
        match self.current_tick {
            None => {
                hasher.update(&[0]);
            }
            Some(t) => {
                hasher.update(&[1]);
                hasher.update(&t.0.to_le_bytes());
            }
        }
        hasher.update(&(self.active_set.len() as u64).to_le_bytes());
        for &(t_idx, c_idx) in &self.active_set {
            let track = &self.document.tracks[t_idx];
            let clip = &track.clips[c_idx];
            hasher.update(&(t_idx as u64).to_le_bytes());
            hasher.update(&(c_idx as u64).to_le_bytes());
            hash_str(&mut hasher, &track.track_id);
            hasher.update(&clip.span.start_tick.0.to_le_bytes());
            hasher.update(&clip.span.end_tick.0.to_le_bytes());
            hash_payload(&mut hasher, &clip.payload);
        }
        *hasher.finalize().as_bytes()
    }

    fn compute_active_set(&self, tick: Tick) -> BTreeSet<(usize, usize)> {
        let mut set = BTreeSet::new();
        for (t_idx, track) in self.document.tracks.iter().enumerate() {
            for (c_idx, clip) in track.clips.iter().enumerate() {
                if clip.span.contains(tick) {
                    set.insert((t_idx, c_idx));
                }
            }
        }
        set
    }

    fn make_event(&self, track_index: usize, clip_index: usize) -> TimelineClipEvent {
        let track = &self.document.tracks[track_index];
        TimelineClipEvent {
            track_id: track.track_id.clone(),
            track_index,
            clip_index,
            clip: track.clips[clip_index].clone(),
        }
    }
}

fn hash_str(hasher: &mut blake3::Hasher, s: &str) {
    hasher.update(&(s.len() as u64).to_le_bytes());
    hasher.update(s.as_bytes());
}

fn hash_payload(hasher: &mut blake3::Hasher, payload: &SequencerClipPayload) {
    match payload {
        SequencerClipPayload::CameraRigSwitch { camera_id } => {
            hasher.update(&[1]);
            hash_str(hasher, camera_id);
        }
        SequencerClipPayload::AnimationState {
            target_entity,
            clip_uri,
        } => {
            hasher.update(&[2]);
            hash_str(hasher, target_entity);
            hash_str(hasher, clip_uri);
        }
        SequencerClipPayload::AudioEvent { cue_id } => {
            hasher.update(&[3]);
            hash_str(hasher, cue_id);
        }
        SequencerClipPayload::DialogueLine {
            speaker_id,
            localization_key,
        } => {
            hasher.update(&[4]);
            hash_str(hasher, speaker_id);
            hash_str(hasher, localization_key);
        }
    }
}
