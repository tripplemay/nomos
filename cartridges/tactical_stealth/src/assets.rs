//! Declarative Mission 01 Asset Specs (`.ui.ron`, `.input.ron`, `.audio_bus.ron`, `.timeline.ron`).
//!
//! Embedded via `include_str!` so every mission asset can be parsed and validated identically
//! on macOS ARM64, x86_64, and `wasm32-unknown-unknown` with zero filesystem dependencies.

use serde::{Deserialize, Serialize};

/// Embedded Song-era tactical HUD layout specification (`assets/m01_hud.ui.ron`).
pub const M01_HUD_UI_RON: &str = include_str!("../assets/m01_hud.ui.ron");

/// Embedded tactical stealth action map (`assets/m01_controls.input.ron`).
pub const M01_CONTROLS_INPUT_RON: &str = include_str!("../assets/m01_controls.input.ron");

/// Embedded spatial audio bus mix (`assets/m01_audio.audio_bus.ron`).
pub const M01_AUDIO_BUS_RON: &str = include_str!("../assets/m01_audio.audio_bus.ron");

/// Embedded opening night-raid cutscene tracks (`assets/m01_intro.timeline.ron`).
pub const M01_INTRO_TIMELINE_RON: &str = include_str!("../assets/m01_intro.timeline.ron");

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum HudFlexDirection {
    Row,
    Column,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct HudWidgetNodeSpec {
    pub som_badge_id: u32,
    pub widget_key: String,
    pub flex_direction: HudFlexDirection,
    pub padding_px: (u16, u16, u16, u16),
    pub gap_px: u16,
    #[serde(default)]
    pub label_text: Option<String>,
    #[serde(default)]
    pub sublabel_text: Option<String>,
    #[serde(default)]
    pub theme_color_hex: Option<String>,
    #[serde(default)]
    pub accent_color_hex: Option<String>,
    #[serde(default)]
    pub focusable: bool,
    pub children: Vec<HudWidgetNodeSpec>,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct MissionHudUiAsset {
    pub schema_version: u32,
    pub hud_id: String,
    pub locale: String,
    pub root: HudWidgetNodeSpec,
    pub focus_ring: Vec<String>,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct InputAxisBindingSpec {
    pub axis_name: String,
    pub negative_key: String,
    pub positive_key: String,
    pub gamepad_axis: String,
    pub deadzone_permille: u16,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct InputActionBindingSpec {
    pub action_id: String,
    pub label_zh: String,
    pub button_bit: u32,
    pub primary_key: String,
    pub secondary_key: Option<String>,
    pub gamepad_button: String,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct MissionControlsInputAsset {
    pub schema_version: u32,
    pub map_id: String,
    pub prebuffer_window_ms: u32,
    pub quantized_axis_range: (i16, i16),
    pub axes: Vec<InputAxisBindingSpec>,
    pub actions: Vec<InputActionBindingSpec>,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct AudioBusNodeSpec {
    pub channel: String,
    pub parent: Option<String>,
    pub gain_permille: u16,
    pub lowpass_hz: u32,
    pub spatial_occlusion_weight_permille: u16,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct AudioDuckingRuleSpec {
    pub trigger_channel: String,
    pub target_channel: String,
    pub attenuation_permille: u16,
    pub release_ms: u32,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct MissionAudioBusAsset {
    pub schema_version: u32,
    pub mix_id: String,
    pub sample_rate_hz: u32,
    pub acoustic_occlusion_enabled: bool,
    pub doorway_diffraction_max_permille: u16,
    pub buses: Vec<AudioBusNodeSpec>,
    pub ducking_rules: Vec<AudioDuckingRuleSpec>,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum IntroClipPayloadSpec {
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
        subtitle_zh: String,
    },
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct IntroClipSpec {
    pub start_tick: u64,
    pub end_tick: u64,
    pub payload: IntroClipPayloadSpec,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct IntroTrackSpec {
    pub track_name: String,
    pub clips: Vec<IntroClipSpec>,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct MissionIntroTimelineAsset {
    pub schema_version: u32,
    pub timeline_id: String,
    pub tick_rate_hz: u32,
    pub total_ticks: u64,
    pub tracks: Vec<IntroTrackSpec>,
}

/// Parses all four declarative Mission 01 `.ron` assets deterministically.
pub fn load_and_validate_m01_assets() -> Result<
    (
        MissionHudUiAsset,
        MissionControlsInputAsset,
        MissionAudioBusAsset,
        MissionIntroTimelineAsset,
    ),
    ron::error::SpannedError,
> {
    let hud: MissionHudUiAsset = ron::from_str(M01_HUD_UI_RON)?;
    let controls: MissionControlsInputAsset = ron::from_str(M01_CONTROLS_INPUT_RON)?;
    let audio: MissionAudioBusAsset = ron::from_str(M01_AUDIO_BUS_RON)?;
    let timeline: MissionIntroTimelineAsset = ron::from_str(M01_INTRO_TIMELINE_RON)?;
    Ok((hud, controls, audio, timeline))
}

#[cfg(test)]
mod tests {
    use nomos_input::INPUT_PREBUFFER_WINDOW_MS;

    use super::*;
    use crate::vision::MISSION_TICK_RATE_HZ;

    fn collect_hud_labels<'a>(node: &'a HudWidgetNodeSpec, out: &mut Vec<&'a str>) {
        if let Some(label) = node.label_text.as_deref() {
            out.push(label);
        }
        for child in &node.children {
            collect_hud_labels(child, out);
        }
    }

    #[test]
    fn mission01_declarative_ron_assets_parse_and_match_engine_contracts() {
        let (hud, controls, audio, timeline) =
            load_and_validate_m01_assets().expect("all 4 M01 RON assets must parse cleanly");

        // 1. HUD CJK labels check
        let mut labels = Vec::new();
        collect_hud_labels(&hud.root, &mut labels);
        assert!(labels.contains(&"清河驿夜袭"));
        assert!(labels.contains(&"现代步枪弹药"));
        assert!(labels.contains(&"警戒度"));
        assert_eq!(hud.focus_ring.len(), 3);

        // 2. Controls action map aligns with nomos_input 120ms prebuffer and bit indices 0..=4
        assert_eq!(controls.prebuffer_window_ms, INPUT_PREBUFFER_WINDOW_MS);
        assert_eq!(controls.quantized_axis_range, (-1000, 1000));
        assert_eq!(controls.actions.len(), 5);
        for (idx, action) in controls.actions.iter().enumerate() {
            assert_eq!(action.button_bit, idx as u32);
        }

        // 3. Audio bus mix covers footsteps, ballistics, dialogue, ambient, and master
        let bus_names: Vec<&str> = audio.buses.iter().map(|b| b.channel.as_str()).collect();
        assert!(bus_names.contains(&"Master"));
        assert!(bus_names.contains(&"TacticalFootstepsAndFoley"));
        assert!(bus_names.contains(&"WeaponBallistics"));
        assert!(bus_names.contains(&"DialogueVoice"));
        assert!(bus_names.contains(&"AmbientEnvironment"));
        assert!(audio.acoustic_occlusion_enabled);

        // 4. Intro cutscene timeline ticks are strictly half-open [start, end) within total_ticks
        assert_eq!(timeline.tick_rate_hz, MISSION_TICK_RATE_HZ);
        assert_eq!(timeline.tracks.len(), 4);
        for track in &timeline.tracks {
            assert!(!track.clips.is_empty());
            for clip in &track.clips {
                assert!(clip.start_tick < clip.end_tick);
                assert!(clip.end_tick <= timeline.total_ticks);
            }
        }
    }
}
