//! 52-Blendshape Dialogue & `.timeline.ron` Cutscene Driver.
//!
//! Embeds and parses `assets/briefing_dialogue.timeline.ron` via
//! [`nomos_sequencer::TimelineDocument`] + [`nomos_sequencer::TimelinePlayer`], driving all
//! 52 ARKit / Audio2Face-3D facial blendshape channels in [`nomos_anim::FacialBlendshapeFrame`]
//! with deterministic lip-sync viseme keyframes, emotional overlays, tick-exact cue transitions,
//! exact rewind/scrub parity, and reproducible BLAKE3 digests.

use nomos_anim::{FacialBlendshapeFrame, FACIAL_BLENDSHAPE_COUNT};
use nomos_core::Tick;
use nomos_sequencer::{
    SequencerClipPayload, SequencerError, TimelineDocument, TimelineEvalFrame, TimelinePlayer,
};

/// Embedded multi-track briefing cutscene timeline (`assets/briefing_dialogue.timeline.ron`).
pub const BRIEFING_DIALOGUE_TIMELINE_RON: &str =
    include_str!("../assets/briefing_dialogue.timeline.ron");

/// Canonical 52 ARKit / Audio2Face-3D v3.0 facial blendshape channel names.
pub const ARKIT_52_CHANNEL_NAMES: [&str; FACIAL_BLENDSHAPE_COUNT] = [
    "eyeBlinkLeft",
    "eyeLookDownLeft",
    "eyeLookInLeft",
    "eyeLookOutLeft",
    "eyeLookUpLeft",
    "eyeSquintLeft",
    "eyeWideLeft",
    "eyeBlinkRight",
    "eyeLookDownRight",
    "eyeLookInRight",
    "eyeLookOutRight",
    "eyeLookUpRight",
    "eyeSquintRight",
    "eyeWideRight",
    "jawForward",
    "jawLeft",
    "jawRight",
    "jawOpen",
    "mouthClose",
    "mouthFunnel",
    "mouthPucker",
    "mouthLeft",
    "mouthRight",
    "mouthSmileLeft",
    "mouthSmileRight",
    "mouthFrownLeft",
    "mouthFrownRight",
    "mouthDimpleLeft",
    "mouthDimpleRight",
    "mouthStretchLeft",
    "mouthStretchRight",
    "mouthRollLower",
    "mouthRollUpper",
    "mouthShrugLower",
    "mouthShrugUpper",
    "mouthPressLeft",
    "mouthPressRight",
    "mouthLowerDownLeft",
    "mouthLowerDownRight",
    "mouthUpperUpLeft",
    "mouthUpperUpRight",
    "browDownLeft",
    "browDownRight",
    "browInnerUp",
    "browOuterUpLeft",
    "browOuterUpRight",
    "cheekPuff",
    "cheekSquintLeft",
    "cheekSquintRight",
    "noseSneerLeft",
    "noseSneerRight",
    "tongueOut",
];

// Canonical ARKit / Audio2Face-3D channel indices.
pub const CH_EYE_BLINK_LEFT: usize = 0;
pub const CH_EYE_SQUINT_LEFT: usize = 5;
pub const CH_EYE_WIDE_LEFT: usize = 6;
pub const CH_EYE_BLINK_RIGHT: usize = 7;
pub const CH_EYE_SQUINT_RIGHT: usize = 12;
pub const CH_EYE_WIDE_RIGHT: usize = 13;
pub const CH_JAW_FORWARD: usize = 14;
pub const CH_JAW_OPEN: usize = 17;
pub const CH_MOUTH_CLOSE: usize = 18;
pub const CH_MOUTH_FUNNEL: usize = 19;
pub const CH_MOUTH_PUCKER: usize = 20;
pub const CH_MOUTH_SMILE_LEFT: usize = 23;
pub const CH_MOUTH_SMILE_RIGHT: usize = 24;
pub const CH_MOUTH_STRETCH_LEFT: usize = 29;
pub const CH_MOUTH_STRETCH_RIGHT: usize = 30;
pub const CH_MOUTH_PRESS_LEFT: usize = 35;
pub const CH_MOUTH_PRESS_RIGHT: usize = 36;
pub const CH_MOUTH_LOWER_DOWN_LEFT: usize = 37;
pub const CH_MOUTH_LOWER_DOWN_RIGHT: usize = 38;
pub const CH_MOUTH_UPPER_UP_LEFT: usize = 39;
pub const CH_MOUTH_UPPER_UP_RIGHT: usize = 40;
pub const CH_BROW_DOWN_LEFT: usize = 41;
pub const CH_BROW_DOWN_RIGHT: usize = 42;
pub const CH_BROW_INNER_UP: usize = 43;
pub const CH_BROW_OUTER_UP_LEFT: usize = 44;
pub const CH_BROW_OUTER_UP_RIGHT: usize = 45;
pub const CH_CHEEK_SQUINT_LEFT: usize = 47;
pub const CH_CHEEK_SQUINT_RIGHT: usize = 48;
pub const CH_NOSE_SNEER_LEFT: usize = 49;
pub const CH_NOSE_SNEER_RIGHT: usize = 50;
pub const CH_TONGUE_OUT: usize = 51;

/// Parses and validates `assets/briefing_dialogue.timeline.ron`.
pub fn load_briefing_timeline() -> Result<TimelineDocument, SequencerError> {
    TimelineDocument::from_ron_str(BRIEFING_DIALOGUE_TIMELINE_RON)
}

/// Deterministic evaluation snapshot uniting [`TimelineEvalFrame`] and 52-channel [`FacialBlendshapeFrame`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DialogueEvalSnapshot {
    pub timeline_frame: TimelineEvalFrame,
    pub facial_frame: FacialBlendshapeFrame,
    pub active_camera_id: Option<String>,
    pub active_dialogue_key: Option<String>,
    pub active_audio_cues: Vec<String>,
    pub facial_blake3: [u8; 32],
    pub combined_blake3: [u8; 32],
}

/// Summary report emitted by [`run_briefing_dialogue_showcase`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DialogueShowcaseReport {
    pub timeline_id: String,
    pub duration_ticks: u64,
    pub blendshape_channel_count: usize,
    pub peak_jaw_open_permille: u16,
    pub peak_brow_down_permille: u16,
    pub peak_mouth_smile_permille: u16,
    pub total_entered_events: usize,
    pub total_exited_events: usize,
    pub scrub_rewind_exact_match: bool,
    pub sequence_blake3: [u8; 32],
}

/// Deterministic cutscene & 52-blendshape lip-sync driver backed by [`TimelinePlayer`].
#[derive(Clone, Debug)]
pub struct DialogueCutsceneDriver {
    player: TimelinePlayer,
}

impl DialogueCutsceneDriver {
    /// Parses `assets/briefing_dialogue.timeline.ron` and constructs a ready [`DialogueCutsceneDriver`].
    pub fn from_embedded_briefing() -> Result<Self, SequencerError> {
        let doc = load_briefing_timeline()?;
        let player = TimelinePlayer::new(doc)?;
        Ok(Self { player })
    }

    /// Borrows the underlying validated [`TimelineDocument`].
    #[inline]
    pub fn document(&self) -> &TimelineDocument {
        self.player.document()
    }

    /// Evaluates the cutscene and all 52 ARKit/Audio2Face-3D facial blendshapes at `tick`.
    pub fn evaluate_at(&mut self, tick: Tick) -> DialogueEvalSnapshot {
        let timeline_frame = self.player.evaluate_at(tick);
        build_snapshot(timeline_frame)
    }

    /// Deterministically rewinds or scrubs to `target_tick` with zero history drift.
    pub fn seek(&mut self, target_tick: Tick) -> DialogueEvalSnapshot {
        let timeline_frame = self.player.seek(target_tick);
        build_snapshot(timeline_frame)
    }

    /// Resets playback state back before `Tick(0)`.
    pub fn reset(&mut self) {
        self.player.reset();
    }
}

/// Runs the complete `0..=240` briefing dialogue cutscene and verifies scrub/rewind bit-exactness.
pub fn run_briefing_dialogue_showcase() -> Result<DialogueShowcaseReport, SequencerError> {
    let mut linear = DialogueCutsceneDriver::from_embedded_briefing()?;
    let duration = linear.document().effective_duration_ticks();
    let timeline_id = linear.document().timeline_id.clone();

    let mut linear_frames = Vec::with_capacity((duration + 1) as usize);
    let mut seq_hasher = blake3::Hasher::new();
    seq_hasher.update(b"NOMOS_DIALOGUE_52_SEQUENCE_V1");

    let mut peak_jaw_open = 0_u16;
    let mut peak_brow_down = 0_u16;
    let mut peak_mouth_smile = 0_u16;
    let mut total_entered = 0_usize;
    let mut total_exited = 0_usize;

    for t in 0..=duration {
        let snap = linear.evaluate_at(Tick(t));
        peak_jaw_open = peak_jaw_open.max(snap.facial_frame.weights_permille[CH_JAW_OPEN]);
        peak_brow_down = peak_brow_down.max(snap.facial_frame.weights_permille[CH_BROW_DOWN_LEFT]);
        peak_mouth_smile =
            peak_mouth_smile.max(snap.facial_frame.weights_permille[CH_MOUTH_SMILE_LEFT]);
        total_entered += snap.timeline_frame.entered_clips.len();
        total_exited += snap.timeline_frame.exited_clips.len();
        seq_hasher.update(&snap.combined_blake3);
        linear_frames.push(snap);
    }

    // Verify arbitrary forward/backward scrub & rewind matches linear playback bit-for-bit.
    let mut scrubbed = DialogueCutsceneDriver::from_embedded_briefing()?;
    let mut scrub_exact = true;
    for &target in &[240_usize, 160, 15, 200, 0, 115, 80, 125, 45, 225] {
        let rewound = scrubbed.seek(Tick(target as u64));
        if rewound != linear_frames[target] {
            scrub_exact = false;
        }
        if target < duration as usize {
            let next_step = scrubbed.evaluate_at(Tick((target + 1) as u64));
            if next_step != linear_frames[target + 1] {
                scrub_exact = false;
            }
        }
    }

    Ok(DialogueShowcaseReport {
        timeline_id,
        duration_ticks: duration,
        blendshape_channel_count: FACIAL_BLENDSHAPE_COUNT,
        peak_jaw_open_permille: peak_jaw_open,
        peak_brow_down_permille: peak_brow_down,
        peak_mouth_smile_permille: peak_mouth_smile,
        total_entered_events: total_entered,
        total_exited_events: total_exited,
        scrub_rewind_exact_match: scrub_exact,
        sequence_blake3: *seq_hasher.finalize().as_bytes(),
    })
}

#[derive(Clone, Copy)]
enum Viseme {
    Rest,
    Ah,
    Oh,
    Ee,
    Mm,
    Th,
}

#[derive(Clone, Copy)]
enum EmotionProfile {
    UrgentBriefing,
    DeterminedReady,
}

fn build_snapshot(timeline_frame: TimelineEvalFrame) -> DialogueEvalSnapshot {
    let mut active_camera_id = None;
    let mut active_dialogue_key = None;
    let mut active_dialogue_local: Option<(&str, u64, u64)> = None;
    let mut active_audio_cues = Vec::new();

    for ev in &timeline_frame.active_clips {
        match &ev.clip.payload {
            SequencerClipPayload::CameraRigSwitch { camera_id } => {
                active_camera_id = Some(camera_id.clone());
            }
            SequencerClipPayload::DialogueLine {
                localization_key, ..
            } => {
                active_dialogue_key = Some(localization_key.clone());
                let local_t = timeline_frame
                    .tick
                    .0
                    .saturating_sub(ev.clip.span.start_tick.0);
                let span_len = ev
                    .clip
                    .span
                    .end_tick
                    .0
                    .saturating_sub(ev.clip.span.start_tick.0)
                    .max(1);
                active_dialogue_local = Some((localization_key.as_str(), local_t, span_len));
            }
            SequencerClipPayload::AudioEvent { cue_id } => {
                active_audio_cues.push(cue_id.clone());
            }
            SequencerClipPayload::AnimationState { .. } => {}
        }
    }

    let facial_frame = synthesize_52_blendshapes(timeline_frame.tick, active_dialogue_local);
    let facial_blake3 = facial_frame.blake3_digest();

    let mut combined = blake3::Hasher::new();
    combined.update(b"NOMOS_DIALOGUE_FRAME_V1");
    combined.update(&timeline_frame.state_blake3);
    combined.update(&facial_blake3);
    let combined_blake3 = *combined.finalize().as_bytes();

    DialogueEvalSnapshot {
        timeline_frame,
        facial_frame,
        active_camera_id,
        active_dialogue_key,
        active_audio_cues,
        facial_blake3,
        combined_blake3,
    }
}

/// Pure deterministic synthesis of all 52 ARKit/Audio2Face-3D facial channels from `(tick, active_dialogue)`.
fn synthesize_52_blendshapes(
    tick: Tick,
    active_dialogue: Option<(&str, u64, u64)>,
) -> FacialBlendshapeFrame {
    let mut frame = FacialBlendshapeFrame::neutral(tick);

    if let Some((loc_key, local_tick, span_len)) = active_dialogue {
        let (keyframes, emotion): (&[(u64, Viseme)], EmotionProfile) = match loc_key {
            "fps.briefing.01_lwc_insertion" => (
                &[
                    (0, Viseme::Rest),
                    (8, Viseme::Ah),
                    (20, Viseme::Ee),
                    (32, Viseme::Oh),
                    (44, Viseme::Mm),
                    (56, Viseme::Th),
                    (68, Viseme::Ah),
                    (80, Viseme::Oh),
                    (92, Viseme::Ee),
                    (100, Viseme::Rest),
                ],
                EmotionProfile::UrgentBriefing,
            ),
            _ => (
                &[
                    (0, Viseme::Rest),
                    (10, Viseme::Oh),
                    (22, Viseme::Ah),
                    (35, Viseme::Mm),
                    (48, Viseme::Ee),
                    (62, Viseme::Th),
                    (74, Viseme::Ah),
                    (88, Viseme::Mm),
                    (100, Viseme::Rest),
                ],
                EmotionProfile::DeterminedReady,
            ),
        };

        let lip_sync = evaluate_viseme_curve(tick, local_tick, keyframes);
        frame = frame.blend(&lip_sync, 1_000);

        // Smooth ramp-in (first 12 ticks) and ramp-out (last 12 ticks) emotion envelope.
        let fade_in = ((local_tick * 1_000) / 12).min(1_000) as u16;
        let ticks_left = span_len.saturating_sub(local_tick);
        let fade_out = ((ticks_left * 1_000) / 12).min(1_000) as u16;
        let emotion_weight = fade_in.min(fade_out);
        let emotion_layer = build_emotion_frame(tick, emotion);
        frame = frame.additive_layer(&emotion_layer, emotion_weight);
    }

    // Deterministic periodic natural eye-blink every 90 ticks (triangular 6-tick envelope).
    let blink_cycle = tick.0 % 90;
    let blink_weight = match blink_cycle {
        60 | 64 => 450_u16,
        61 | 63 => 850_u16,
        62 => 950_u16,
        _ => 0_u16,
    };
    if blink_weight > 0 {
        let mut blink_frame = FacialBlendshapeFrame::neutral(tick);
        blink_frame.weights_permille[CH_EYE_BLINK_LEFT] = 1_000;
        blink_frame.weights_permille[CH_EYE_BLINK_RIGHT] = 1_000;
        frame = frame.additive_layer(&blink_frame, blink_weight);
    }

    frame
}

fn evaluate_viseme_curve(
    tick: Tick,
    local_tick: u64,
    keyframes: &[(u64, Viseme)],
) -> FacialBlendshapeFrame {
    for pair in keyframes.windows(2) {
        let (t0, v0) = pair[0];
        let (t1, v1) = pair[1];
        if local_tick >= t0 && local_tick <= t1 {
            let f0 = build_viseme_frame(tick, v0);
            if t1 == t0 {
                return f0;
            }
            let f1 = build_viseme_frame(tick, v1);
            let alpha = (((local_tick - t0) * 1_000) / (t1 - t0)) as u16;
            return f0.blend(&f1, alpha);
        }
    }
    FacialBlendshapeFrame::neutral(tick)
}

fn build_viseme_frame(tick: Tick, viseme: Viseme) -> FacialBlendshapeFrame {
    let mut f = FacialBlendshapeFrame::neutral(tick);
    match viseme {
        Viseme::Rest => {}
        Viseme::Ah => {
            f.weights_permille[CH_JAW_OPEN] = 740;
            f.weights_permille[CH_MOUTH_LOWER_DOWN_LEFT] = 420;
            f.weights_permille[CH_MOUTH_LOWER_DOWN_RIGHT] = 420;
            f.weights_permille[CH_MOUTH_UPPER_UP_LEFT] = 260;
            f.weights_permille[CH_MOUTH_UPPER_UP_RIGHT] = 260;
        }
        Viseme::Oh => {
            f.weights_permille[CH_JAW_OPEN] = 480;
            f.weights_permille[CH_MOUTH_FUNNEL] = 680;
            f.weights_permille[CH_MOUTH_PUCKER] = 520;
        }
        Viseme::Ee => {
            f.weights_permille[CH_JAW_OPEN] = 240;
            f.weights_permille[CH_MOUTH_STRETCH_LEFT] = 620;
            f.weights_permille[CH_MOUTH_STRETCH_RIGHT] = 620;
            f.weights_permille[CH_MOUTH_UPPER_UP_LEFT] = 310;
            f.weights_permille[CH_MOUTH_UPPER_UP_RIGHT] = 310;
        }
        Viseme::Mm => {
            f.weights_permille[CH_MOUTH_CLOSE] = 780;
            f.weights_permille[CH_MOUTH_PRESS_LEFT] = 540;
            f.weights_permille[CH_MOUTH_PRESS_RIGHT] = 540;
        }
        Viseme::Th => {
            f.weights_permille[CH_JAW_OPEN] = 320;
            f.weights_permille[CH_JAW_FORWARD] = 180;
            f.weights_permille[CH_TONGUE_OUT] = 360;
        }
    }
    f
}

fn build_emotion_frame(tick: Tick, profile: EmotionProfile) -> FacialBlendshapeFrame {
    let mut f = FacialBlendshapeFrame::neutral(tick);
    match profile {
        EmotionProfile::UrgentBriefing => {
            f.weights_permille[CH_BROW_DOWN_LEFT] = 620;
            f.weights_permille[CH_BROW_DOWN_RIGHT] = 620;
            f.weights_permille[CH_BROW_INNER_UP] = 340;
            f.weights_permille[CH_EYE_SQUINT_LEFT] = 280;
            f.weights_permille[CH_EYE_SQUINT_RIGHT] = 280;
            f.weights_permille[CH_NOSE_SNEER_LEFT] = 180;
            f.weights_permille[CH_NOSE_SNEER_RIGHT] = 180;
        }
        EmotionProfile::DeterminedReady => {
            f.weights_permille[CH_MOUTH_SMILE_LEFT] = 520;
            f.weights_permille[CH_MOUTH_SMILE_RIGHT] = 520;
            f.weights_permille[CH_CHEEK_SQUINT_LEFT] = 360;
            f.weights_permille[CH_CHEEK_SQUINT_RIGHT] = 360;
            f.weights_permille[CH_BROW_OUTER_UP_LEFT] = 240;
            f.weights_permille[CH_BROW_OUTER_UP_RIGHT] = 240;
            f.weights_permille[CH_EYE_WIDE_LEFT] = 160;
            f.weights_permille[CH_EYE_WIDE_RIGHT] = 160;
        }
    }
    f
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn briefing_timeline_ron_parses_validates_and_triggers_tick_exact_cues() {
        assert!(
            !BRIEFING_DIALOGUE_TIMELINE_RON.contains("Quat"),
            ".timeline.ron must contain zero raw quaternions"
        );
        let doc = load_briefing_timeline().expect("parse briefing_dialogue.timeline.ron");
        assert_eq!(doc.timeline_id, "fps_showcase_briefing_dialogue_v1");
        assert_eq!(doc.tick_rate_hz, 60);
        assert_eq!(doc.duration_ticks, 240);
        assert_eq!(doc.tracks.len(), 4);

        // Canonical RON roundtrip
        let roundtrip =
            TimelineDocument::from_ron_str(&doc.to_ron_pretty().unwrap()).expect("roundtrip");
        assert_eq!(roundtrip, doc);

        let mut driver = DialogueCutsceneDriver::from_embedded_briefing().expect("init driver");

        // Tick 0: initial camera + body anim + ambient audio enter (3 clips); no dialogue yet.
        let s0 = driver.evaluate_at(Tick(0));
        assert_eq!(s0.timeline_frame.entered_clips.len(), 3);
        assert_eq!(
            s0.active_camera_id.as_deref(),
            Some("cam_briefing_closeup_face")
        );
        assert_eq!(s0.active_dialogue_key, None);
        assert_eq!(s0.facial_frame.weights_permille.len(), 52);
        assert_eq!(s0.facial_frame.weights_permille[CH_JAW_OPEN], 0);

        // Advance to Tick 15: dialogue line 01 + voice cue enter simultaneously!
        for t in 1..15 {
            let _ = driver.evaluate_at(Tick(t));
        }
        let s15 = driver.evaluate_at(Tick(15));
        assert_eq!(s15.timeline_frame.entered_clips.len(), 2);
        assert_eq!(
            s15.active_dialogue_key.as_deref(),
            Some("fps.briefing.01_lwc_insertion")
        );

        // Tick 23 (local_tick = 8): peak Ah viseme + urgent brow furrow!
        for t in 16..23 {
            let _ = driver.evaluate_at(Tick(t));
        }
        let s23 = driver.evaluate_at(Tick(23));
        assert_eq!(s23.facial_frame.weights_permille[CH_JAW_OPEN], 740);
        assert!(s23.facial_frame.weights_permille[CH_BROW_DOWN_LEFT] > 350);

        // Advance to Tick 80: exclusive camera cut switches closeup -> over_shoulder_map.
        for t in 24..80 {
            let _ = driver.evaluate_at(Tick(t));
        }
        let s80 = driver.evaluate_at(Tick(80));
        assert_eq!(s80.timeline_frame.exited_clips.len(), 1);
        assert_eq!(s80.timeline_frame.entered_clips.len(), 1);
        assert_eq!(
            s80.active_camera_id.as_deref(),
            Some("cam_briefing_over_shoulder_map")
        );

        // Advance to Tick 120: rest gap between line 01 and line 02 returns jaw to neutral 0.
        for t in 81..120 {
            let _ = driver.evaluate_at(Tick(t));
        }
        let s120 = driver.evaluate_at(Tick(120));
        assert_eq!(s120.active_dialogue_key, None);
        assert_eq!(s120.facial_frame.weights_permille[CH_JAW_OPEN], 0);
        assert_eq!(s120.facial_frame.weights_permille[CH_BROW_DOWN_LEFT], 0);

        // Advance to Tick 147 (line 02 local_tick = 22): determined smile + jawOpen peak!
        for t in 121..147 {
            let _ = driver.evaluate_at(Tick(t));
        }
        let s147 = driver.evaluate_at(Tick(147));
        assert_eq!(
            s147.active_dialogue_key.as_deref(),
            Some("fps.briefing.02_weapon_check_ready")
        );
        assert_eq!(s147.facial_frame.weights_permille[CH_JAW_OPEN], 740);
        assert_eq!(s147.facial_frame.weights_permille[CH_MOUTH_SMILE_LEFT], 520);
        assert_eq!(s147.facial_frame.weights_permille[CH_BROW_DOWN_LEFT], 0);
    }

    #[test]
    fn dialogue_52_blendshapes_scrub_rewind_and_blake3_reproducibility() {
        assert_eq!(ARKIT_52_CHANNEL_NAMES.len(), FACIAL_BLENDSHAPE_COUNT);

        let report_a = run_briefing_dialogue_showcase().expect("dialogue showcase A");
        let report_b = run_briefing_dialogue_showcase().expect("dialogue showcase B");

        assert_eq!(report_a, report_b);
        assert_eq!(report_a.blendshape_channel_count, 52);
        assert!(report_a.scrub_rewind_exact_match);
        assert_eq!(report_a.peak_jaw_open_permille, 740);
        assert_eq!(report_a.peak_brow_down_permille, 620);
        assert_eq!(report_a.peak_mouth_smile_permille, 520);
        assert_eq!(report_a.total_entered_events, 10);
        assert_eq!(report_a.total_exited_events, 10);

        // Verify all 52 channels stay strictly clamped in 0..=1000 across the entire timeline,
        // and confirm periodic blink + bit-exact rewind on specific dialogue & blink ticks.
        let mut driver = DialogueCutsceneDriver::from_embedded_briefing().unwrap();
        let mut snap_23_linear = None;
        let mut snap_62_linear = None;
        let mut snap_147_linear = None;
        for t in 0..=240 {
            let snap = driver.evaluate_at(Tick(t));
            assert_eq!(snap.facial_frame.weights_permille.len(), 52);
            for &w in &snap.facial_frame.weights_permille {
                assert!(w <= 1_000, "blendshape weight {w} exceeded 1000 at tick {t}");
            }
            if t == 23 {
                snap_23_linear = Some(snap);
            } else if t == 62 {
                assert_eq!(snap.facial_frame.weights_permille[CH_EYE_BLINK_LEFT], 950);
                assert_eq!(snap.facial_frame.weights_permille[CH_EYE_BLINK_RIGHT], 950);
                snap_62_linear = Some(snap);
            } else if t == 147 {
                snap_147_linear = Some(snap);
            }
        }
        assert_eq!(
            driver.seek(Tick(23)).facial_blake3,
            snap_23_linear.unwrap().facial_blake3
        );
        assert_eq!(
            driver.seek(Tick(62)).facial_blake3,
            snap_62_linear.unwrap().facial_blake3
        );
        assert_eq!(
            driver.seek(Tick(147)).facial_blake3,
            snap_147_linear.unwrap().facial_blake3
        );
    }
}
