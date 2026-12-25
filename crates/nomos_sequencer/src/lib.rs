#![forbid(unsafe_code)]
//! `nomos_sequencer` — Tick-Exact Multi-Track Cutscene & Event Sequencer (`.timeline.ron`).

pub mod player;

use std::collections::BTreeSet;

use nomos_core::Tick;
use serde::{Deserialize, Serialize};
use thiserror::Error;

pub use player::{TimelineClipEvent, TimelineEvalFrame, TimelinePlayer};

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

    /// Returns `true` iff this half-open span overlaps `other`.
    #[inline]
    pub fn overlaps(self, other: Self) -> bool {
        self.start_tick < other.end_tick && other.start_tick < self.end_tick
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

/// Named timeline track containing ordered or concurrent [`SequencerClip`] entries.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct TimelineTrack {
    pub track_id: String,
    /// When `true`, clips on this track MUST NOT overlap (`prev.end_tick <= next.start_tick`).
    pub exclusive: bool,
    pub clips: Vec<SequencerClip>,
}

/// Declarative `.timeline.ron` multi-track cutscene & narrative timeline document.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct TimelineDocument {
    pub timeline_id: String,
    pub tick_rate_hz: u32,
    pub duration_ticks: u64,
    pub tracks: Vec<TimelineTrack>,
}

/// Errors produced when parsing or validating `.timeline.ron` documents.
#[derive(Debug, Error, PartialEq, Eq)]
pub enum SequencerError {
    #[error("timeline_id cannot be empty")]
    EmptyTimelineId,
    #[error("tick_rate_hz must be positive, got 0")]
    InvalidTickRate,
    #[error("track_id cannot be empty")]
    EmptyTrackId,
    #[error("duplicate track_id '{0}' in TimelineDocument")]
    DuplicateTrackId(String),
    #[error("invalid tick span on track '{track_id}' clip #{clip_index}: end_tick ({end_tick}) <= start_tick ({start_tick})")]
    InvalidTickSpan {
        track_id: String,
        clip_index: usize,
        start_tick: u64,
        end_tick: u64,
    },
    #[error("overlapping clips #{first_index} and #{second_index} on exclusive track '{track_id}'")]
    OverlappingExclusiveClips {
        track_id: String,
        first_index: usize,
        second_index: usize,
    },
    #[error("RON parse/serialize error: {0}")]
    Ron(String),
}

impl TimelineDocument {
    /// Parses and validates a [`TimelineDocument`] from `.timeline.ron` text.
    pub fn from_ron_str(ron_text: &str) -> Result<Self, SequencerError> {
        let doc: Self = ron::from_str(ron_text).map_err(|e| SequencerError::Ron(e.to_string()))?;
        doc.validate()?;
        Ok(doc)
    }

    /// Validates and serializes this [`TimelineDocument`] to canonical pretty RON text.
    pub fn to_ron_pretty(&self) -> Result<String, SequencerError> {
        self.validate()?;
        ron::ser::to_string_pretty(self, ron::ser::PrettyConfig::default())
            .map_err(|e| SequencerError::Ron(e.to_string()))
    }

    /// Validates track uniqueness, `end_tick > start_tick` for every clip, and zero overlaps on
    /// exclusive tracks.
    pub fn validate(&self) -> Result<(), SequencerError> {
        if self.timeline_id.is_empty() {
            return Err(SequencerError::EmptyTimelineId);
        }
        if self.tick_rate_hz == 0 {
            return Err(SequencerError::InvalidTickRate);
        }

        let mut seen_tracks = BTreeSet::new();
        for track in &self.tracks {
            if track.track_id.is_empty() {
                return Err(SequencerError::EmptyTrackId);
            }
            if !seen_tracks.insert(track.track_id.as_str()) {
                return Err(SequencerError::DuplicateTrackId(track.track_id.clone()));
            }

            for (clip_index, clip) in track.clips.iter().enumerate() {
                if clip.span.end_tick <= clip.span.start_tick {
                    return Err(SequencerError::InvalidTickSpan {
                        track_id: track.track_id.clone(),
                        clip_index,
                        start_tick: clip.span.start_tick.0,
                        end_tick: clip.span.end_tick.0,
                    });
                }
            }

            if track.exclusive && track.clips.len() > 1 {
                let mut ordered: Vec<(usize, TimelineTickSpan)> = track
                    .clips
                    .iter()
                    .enumerate()
                    .map(|(i, c)| (i, c.span))
                    .collect();
                ordered.sort_by_key(|&(i, span)| (span.start_tick, span.end_tick, i));
                for pair in ordered.windows(2) {
                    let (idx_a, span_a) = pair[0];
                    let (idx_b, span_b) = pair[1];
                    if span_a.overlaps(span_b) {
                        return Err(SequencerError::OverlappingExclusiveClips {
                            track_id: track.track_id.clone(),
                            first_index: idx_a,
                            second_index: idx_b,
                        });
                    }
                }
            }
        }
        Ok(())
    }

    /// Returns `max(duration_ticks, max clip end_tick)`.
    pub fn effective_duration_ticks(&self) -> u64 {
        let max_end = self
            .tracks
            .iter()
            .flat_map(|t| t.clips.iter())
            .map(|c| c.span.end_tick.0)
            .max()
            .unwrap_or(0);
        self.duration_ticks.max(max_end)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sample_cutscene_timeline() -> TimelineDocument {
        TimelineDocument {
            timeline_id: "m01_qinghe_night_raid_intro".to_owned(),
            tick_rate_hz: 60,
            duration_ticks: 180,
            tracks: vec![
                TimelineTrack {
                    track_id: "camera_main".to_owned(),
                    exclusive: true,
                    clips: vec![
                        SequencerClip {
                            span: TimelineTickSpan {
                                start_tick: Tick(0),
                                end_tick: Tick(60),
                            },
                            payload: SequencerClipPayload::CameraRigSwitch {
                                camera_id: "cam_ridge_overlook".to_owned(),
                            },
                        },
                        // Adjacent [60, 180) on exclusive track is strictly valid (zero overlap!)
                        SequencerClip {
                            span: TimelineTickSpan {
                                start_tick: Tick(60),
                                end_tick: Tick(180),
                            },
                            payload: SequencerClipPayload::CameraRigSwitch {
                                camera_id: "cam_gatehouse_pan".to_owned(),
                            },
                        },
                    ],
                },
                TimelineTrack {
                    track_id: "scout_anim".to_owned(),
                    exclusive: true,
                    clips: vec![SequencerClip {
                        span: TimelineTickSpan {
                            start_tick: Tick(20),
                            end_tick: Tick(120),
                        },
                        payload: SequencerClipPayload::AnimationState {
                            target_entity: "vanguard_scout".to_owned(),
                            clip_uri: "cas://anim/crouch_signal_v1".to_owned(),
                        },
                    }],
                },
                TimelineTrack {
                    track_id: "audio_ambience".to_owned(),
                    exclusive: false,
                    clips: vec![
                        SequencerClip {
                            span: TimelineTickSpan {
                                start_tick: Tick(0),
                                end_tick: Tick(150),
                            },
                            payload: SequencerClipPayload::AudioEvent {
                                cue_id: "sfx_night_wind_qinghe".to_owned(),
                            },
                        },
                        // Concurrent overlapping audio cue allowed on non-exclusive track
                        SequencerClip {
                            span: TimelineTickSpan {
                                start_tick: Tick(45),
                                end_tick: Tick(90),
                            },
                            payload: SequencerClipPayload::AudioEvent {
                                cue_id: "sfx_distant_watch_gong".to_owned(),
                            },
                        },
                    ],
                },
                TimelineTrack {
                    track_id: "dialogue_subtitles".to_owned(),
                    exclusive: true,
                    clips: vec![SequencerClip {
                        span: TimelineTickSpan {
                            start_tick: Tick(30),
                            end_tick: Tick(100),
                        },
                        payload: SequencerClipPayload::DialogueLine {
                            speaker_id: "scout_lead".to_owned(),
                            localization_key: "m01.intro.hold_ridge".to_owned(),
                        },
                    }],
                },
            ],
        }
    }

    #[test]
    fn timeline_ron_roundtrip_and_validation_rejects_bad_spans_and_overlaps() {
        let doc = sample_cutscene_timeline();
        let ron_text = doc.to_ron_pretty().expect("serialize .timeline.ron");
        let parsed = TimelineDocument::from_ron_str(&ron_text).expect("parse .timeline.ron");
        assert_eq!(parsed, doc);

        // Zero-length or inverted span (end_tick <= start_tick) must be rejected.
        let mut bad_span = doc.clone();
        bad_span.tracks[1].clips[0].span = TimelineTickSpan {
            start_tick: Tick(50),
            end_tick: Tick(50),
        };
        assert_eq!(
            bad_span.validate(),
            Err(SequencerError::InvalidTickSpan {
                track_id: "scout_anim".to_owned(),
                clip_index: 0,
                start_tick: 50,
                end_tick: 50,
            })
        );

        // Overlapping clips on an exclusive track must be rejected.
        let mut bad_overlap = doc;
        bad_overlap.tracks[0].clips[1].span = TimelineTickSpan {
            start_tick: Tick(59),
            end_tick: Tick(180),
        };
        assert_eq!(
            bad_overlap.validate(),
            Err(SequencerError::OverlappingExclusiveClips {
                track_id: "camera_main".to_owned(),
                first_index: 0,
                second_index: 1,
            })
        );
    }

    #[test]
    fn multi_track_tick_exact_enter_stay_exit_triggers() {
        let doc = sample_cutscene_timeline();
        let mut player = TimelinePlayer::new(doc).expect("init player");

        // Tick 0: cam_ridge_overlook and sfx_night_wind enter.
        let f0 = player.evaluate_at(Tick(0));
        assert_eq!(f0.active_clips.len(), 2);
        assert_eq!(f0.entered_clips.len(), 2);
        assert!(f0.exited_clips.is_empty());
        assert!(!f0.completed);

        // Tick 1: stay — same 2 active clips, zero enter/exit edge triggers.
        let f1 = player.evaluate_at(Tick(1));
        assert_eq!(f1.active_clips.len(), 2);
        assert!(f1.entered_clips.is_empty());
        assert!(f1.exited_clips.is_empty());

        // Advance to Tick 59 (last tick of cam_ridge_overlook).
        for t in 2..=59 {
            let _ = player.evaluate_at(Tick(t));
        }
        // At Tick 59, active are: camera_main[0], scout_anim[0], audio[0], audio[1], dialogue[0] = 5 clips.
        let f60 = player.evaluate_at(Tick(60));
        assert_eq!(f60.active_clips.len(), 5);
        assert_eq!(f60.exited_clips.len(), 1);
        assert_eq!(f60.entered_clips.len(), 1);
        assert_eq!(
            f60.exited_clips[0].clip.payload,
            SequencerClipPayload::CameraRigSwitch {
                camera_id: "cam_ridge_overlook".to_owned()
            }
        );
        assert_eq!(
            f60.entered_clips[0].clip.payload,
            SequencerClipPayload::CameraRigSwitch {
                camera_id: "cam_gatehouse_pan".to_owned()
            }
        );

        // At Tick 180: timeline completes, cam_gatehouse_pan exits, zero active clips.
        for t in 61..=179 {
            let _ = player.evaluate_at(Tick(t));
        }
        let f180 = player.evaluate_at(Tick(180));
        assert!(f180.completed);
        assert!(f180.active_clips.is_empty());
        assert_eq!(f180.exited_clips.len(), 1);
        assert!(f180.entered_clips.is_empty());
    }

    #[test]
    fn scrub_and_rewind_match_linear_playback_bit_for_bit() {
        let doc = sample_cutscene_timeline();
        let mut linear = TimelinePlayer::new(doc.clone()).expect("linear player");
        let mut linear_frames = Vec::new();
        for t in 0..=180 {
            linear_frames.push(linear.evaluate_at(Tick(t)));
        }

        // Scrub wildly forward and backward on a second player; every seek(t) and subsequent step
        // MUST match linear_frames[t] AND state_digest_blake3 bit-for-bit!
        let mut scrubbed = TimelinePlayer::new(doc).expect("scrub player");
        for &target in &[180_usize, 60, 0, 120, 45, 59, 60, 150, 30] {
            let f_seek = scrubbed.seek(Tick(target as u64));
            assert_eq!(
                f_seek, linear_frames[target],
                "seek({target}) frame diverged from linear playback"
            );
            assert_eq!(
                scrubbed.state_digest_blake3(),
                linear_frames[target].state_blake3
            );

            // Stepping +1 tick after rewind also matches linear playback identically.
            if target < 180 {
                let f_next = scrubbed.evaluate_at(Tick((target + 1) as u64));
                assert_eq!(
                    f_next,
                    linear_frames[target + 1],
                    "step after seek({target}) diverged at tick {}",
                    target + 1
                );
            }
        }
    }

    #[test]
    fn validation_rejects_duplicate_tracks_and_zero_tick_rate_and_reset_is_exact() {
        let mut doc = sample_cutscene_timeline();
        let dup = doc.tracks[0].clone();
        doc.tracks.push(dup);
        assert_eq!(
            doc.validate(),
            Err(SequencerError::DuplicateTrackId("camera_main".to_owned()))
        );

        let mut zero_hz = sample_cutscene_timeline();
        zero_hz.tick_rate_hz = 0;
        assert_eq!(zero_hz.validate(), Err(SequencerError::InvalidTickRate));

        let mut player = TimelinePlayer::new(sample_cutscene_timeline()).unwrap();
        let first_pass_t0 = player.evaluate_at(Tick(0));
        let _ = player.evaluate_at(Tick(75));
        player.reset();
        assert_eq!(player.current_tick(), None);
        let second_pass_t0 = player.evaluate_at(Tick(0));
        assert_eq!(first_pass_t0, second_pass_t0);
    }
}
