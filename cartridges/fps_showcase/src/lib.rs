#![forbid(unsafe_code)]
//! `cartridge_fps_showcase` — Nomos Engine v2.0 Second Pluggable Cross-Perspective Cartridge.
//!
//! Proves that the universal `crates/nomos_*` microkernel supports radically different genres
//! and camera perspectives with **zero** reverse dependencies or genre coupling:
//! 1. [`weapon_inspect`]: 10 cm close-up 8K FPS firearm inspection at `5,000 km` Large World
//!    Coordinates (`WorldPos::camera_relative_transform_f32`, sub-millimeter `< 0.1 mm` jitter-free
//!    precision, `m16_carbine.asset_spec.ron` charging-handle & magazine articulation).
//! 2. [`dialogue`]: Tick-exact `.timeline.ron` cutscene sequencer driving all 52 ARKit /
//!    Audio2Face-3D facial blendshape channels (`FacialBlendshapeFrame`) with bit-exact scrub/rewind.
//! 3. [`warhorse`]: Quadruped warhorse gallop (`song_warhorse.asset_spec.ron`, `MotionMatchingDatabase`
//!    `Idle`/`Trot`/`Canter`/`Gallop`, real `oxijolt` `JoltKccWorld` obstacle/slope traversal,
//!    `OverTheShoulder` spring-arm anti-clipping, Presentation-domain mane/tail `SpringBoneChain`
//!    consuming ONLY `&SimWorldView<'_>`).
//! 4. Declarative `assets/fps_hud.ui.ron` validated via `nomos_ui` (`taffy` Flexbox/Grid +
//!    incremental CJK SDF glyph atlas + `FocusNavGraph` + `evaluate_ui_som` asserting zero text
//!    overflow and 100% focus reachability).

pub mod dialogue;
pub mod warhorse;
pub mod weapon_inspect;

use nomos_ui::{
    evaluate_ui_som, CjkSdfAtlas, FocusNavGraph, SdfAtlasConfig, UiDocument, UiError,
    UiLayoutEngine, UiSomDiagnostic,
};
use thiserror::Error;

pub use dialogue::{
    load_briefing_timeline, run_briefing_dialogue_showcase, DialogueCutsceneDriver,
    DialogueEvalSnapshot, DialogueShowcaseReport, ARKIT_52_CHANNEL_NAMES,
    BRIEFING_DIALOGUE_TIMELINE_RON,
};
pub use warhorse::{
    build_warhorse_anim_graph_and_db, load_and_validate_song_warhorse,
    run_warhorse_gallop_showcase, WarhorseError, WarhorseGait, WarhorseGallopHarness,
    WarhorseGallopReport, WarhorsePresentationRig, WarhorsePresentationSnapshot,
    WarhorsePresentationTuning, WarhorseSimState, SONG_WARHORSE_ASSET_SPEC_RON,
    WARHORSE_BENCHMARK_TICKS, WARHORSE_LWC_CELL,
};
pub use weapon_inspect::{
    load_and_validate_m16_carbine, run_5000km_weapon_inspection_showcase, CarbineArticulationState,
    FpsWeaponInspectionRig, WeaponInspectError, WeaponInspectFrame, WeaponInspectionReport,
    CHARGING_HANDLE_MAX_TRAVEL_UM, INSPECT_DISTANCE_10CM_UM, LWC_5000KM_ORIGIN_UM,
    M16_CARBINE_ASSET_SPEC_RON,
};

/// Embedded declarative HUD layout (`assets/fps_hud.ui.ron`) solved by `nomos_ui` (`taffy`).
pub const FPS_HUD_UI_RON: &str = include_str!("../assets/fps_hud.ui.ron");

/// Default verification viewport width for [`validate_fps_hud_ui`].
pub const FPS_HUD_VIEWPORT_W: f32 = 1280.0;

/// Default verification viewport height for [`validate_fps_hud_ui`].
pub const FPS_HUD_VIEWPORT_H: f32 = 720.0;

/// Validation summary emitted by [`validate_fps_hud_ui`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct FpsHudValidationReport {
    pub title: String,
    pub widget_count: usize,
    pub focusable_count: usize,
    pub unreachable_focus_nodes: Vec<String>,
    pub som_diagnostics: Vec<UiSomDiagnostic>,
    pub rasterized_glyph_count: usize,
    pub layout_blake3: [u8; 32],
}

/// Errors produced when executing the complete cross-perspective showcase suite.
#[derive(Debug, Error)]
pub enum ShowcaseError {
    #[error("weapon inspection error: {0}")]
    WeaponInspect(#[from] WeaponInspectError),
    #[error("dialogue sequencer error: {0}")]
    Dialogue(#[from] nomos_sequencer::SequencerError),
    #[error("warhorse gallop error: {0}")]
    Warhorse(#[from] WarhorseError),
    #[error("HUD UI validation error: {0}")]
    Ui(#[from] UiError),
}

/// Unified verification report proving all 4 cross-perspective deliverables pass end-to-end.
#[derive(Clone, Debug)]
pub struct FullCrossPerspectiveReport {
    pub weapon_inspect: WeaponInspectionReport,
    pub dialogue: DialogueShowcaseReport,
    pub warhorse: WarhorseGallopReport,
    pub hud_ui: FpsHudValidationReport,
}

/// Parses `assets/fps_hud.ui.ron`, solves Flexbox/Grid layout via `taffy`, populates the
/// incremental CJK/ASCII SDF atlas, checks 4-way focus reachability, and runs `evaluate_ui_som`.
pub fn validate_fps_hud_ui() -> Result<FpsHudValidationReport, UiError> {
    let doc = UiDocument::from_ron_str(FPS_HUD_UI_RON)?;
    let layout = UiLayoutEngine::compute_layout(&doc, FPS_HUD_VIEWPORT_W, FPS_HUD_VIEWPORT_H)?;

    let mut atlas = CjkSdfAtlas::new(SdfAtlasConfig::default())?;
    let all_text = doc.collect_all_text();
    let entries = atlas.ensure_string(&all_text)?;

    let nav = FocusNavGraph::from_layout(&layout);
    let focusable_count = nav.focusable_nodes().len();
    let unreachable_focus_nodes = nav.unreachable_focus_nodes();
    let som_diagnostics = evaluate_ui_som(&doc, &layout);

    Ok(FpsHudValidationReport {
        title: doc.title,
        widget_count: layout.rects.len(),
        focusable_count,
        unreachable_focus_nodes,
        som_diagnostics,
        rasterized_glyph_count: entries.len(),
        layout_blake3: layout.layout_blake3,
    })
}

/// Executes all 4 cross-perspective cartridge verification scenarios end-to-end.
pub fn run_full_cross_perspective_showcase() -> Result<FullCrossPerspectiveReport, ShowcaseError> {
    let weapon_inspect = run_5000km_weapon_inspection_showcase()?;
    let dialogue = run_briefing_dialogue_showcase()?;
    let warhorse = run_warhorse_gallop_showcase()?;
    let hud_ui = validate_fps_hud_ui()?;
    Ok(FullCrossPerspectiveReport {
        weapon_inspect,
        dialogue,
        warhorse,
        hud_ui,
    })
}

#[cfg(test)]
mod tests {
    use nomos_ui::FocusNavDirection;

    use super::*;

    #[test]
    fn fps_hud_ui_ron_passes_taffy_layout_cjk_sdf_focus_and_ui_som_zero_overflow() {
        assert!(
            !FPS_HUD_UI_RON.contains("Quat"),
            ".ui.ron must never contain raw quaternions"
        );
        let report = validate_fps_hud_ui().expect("validate assets/fps_hud.ui.ron");
        assert_eq!(report.focusable_count, 4);
        assert!(
            report.unreachable_focus_nodes.is_empty(),
            "expected 100% focus reachability, unreachable: {:?}",
            report.unreachable_focus_nodes
        );
        assert!(
            report.som_diagnostics.is_empty(),
            "expected zero UI-SoM text overflow or focus defects, got {:?}",
            report.som_diagnostics
        );
        assert!(report.rasterized_glyph_count > 30);

        // Verify exact 4-way gamepad navigation across the 2x2 perspective Grid.
        let doc = UiDocument::from_ron_str(FPS_HUD_UI_RON).unwrap();
        let layout = UiLayoutEngine::compute_layout(&doc, FPS_HUD_VIEWPORT_W, FPS_HUD_VIEWPORT_H)
            .unwrap();
        let nav = FocusNavGraph::from_layout(&layout);
        assert_eq!(nav.entry_node(), Some("btn_fps_inspect"));
        assert_eq!(
            nav.navigate("btn_fps_inspect", FocusNavDirection::Right),
            Some("btn_rack_bolt")
        );
        assert_eq!(
            nav.navigate("btn_fps_inspect", FocusNavDirection::Down),
            Some("btn_dialogue_scrub")
        );
        assert_eq!(
            nav.navigate("btn_rack_bolt", FocusNavDirection::Down),
            Some("btn_warhorse_gallop")
        );
        assert_eq!(
            nav.navigate("btn_warhorse_gallop", FocusNavDirection::Left),
            Some("btn_dialogue_scrub")
        );
        assert_eq!(
            nav.navigate("btn_warhorse_gallop", FocusNavDirection::Up),
            Some("btn_rack_bolt")
        );

        // Layout digest determinism check.
        let report_2 = validate_fps_hud_ui().unwrap();
        assert_eq!(report.layout_blake3, report_2.layout_blake3);
    }

    #[test]
    fn full_cross_perspective_showcase_end_to_end() {
        let full = run_full_cross_perspective_showcase().expect("full showcase passes");
        assert!(full.weapon_inspect.max_camera_relative_error_mm < 0.1);
        assert!(full.weapon_inspect.max_naive_f32_error_mm > 100.0);
        assert!(full.dialogue.scrub_rewind_exact_match);
        assert_eq!(full.dialogue.blendshape_channel_count, 52);
        assert_eq!(full.warhorse.selected_gaits.len(), 4);
        assert!(full.warhorse.camera_occluded_by_wall);
        assert!(full.warhorse.camera_open_after_wall);
        assert!(full.hud_ui.som_diagnostics.is_empty());
        assert!(full.hud_ui.unreachable_focus_nodes.is_empty());

        println!(
            "[fps_showcase] 5000km LWC cell={:?} max_rel_err_mm={:.9} max_naive_f32_err_mm={:.3} depth_mm=[{:.2}, {:.2}] peak_charging_um={}",
            full.weapon_inspect.lwc_cell,
            full.weapon_inspect.max_camera_relative_error_mm,
            full.weapon_inspect.max_naive_f32_error_mm,
            full.weapon_inspect.min_charging_handle_depth_mm,
            full.weapon_inspect.max_charging_handle_depth_mm,
            full.weapon_inspect.peak_charging_travel_um,
        );
        println!(
            "[fps_showcase] dialogue channels={} scrub_exact={} blake3={}",
            full.dialogue.blendshape_channel_count,
            full.dialogue.scrub_rewind_exact_match,
            blake3::Hash::from(full.dialogue.sequence_blake3).to_hex(),
        );
        println!(
            "[fps_showcase] warhorse cell={:?} fwd_m={:.3} elev_gain_m={:.3} boom_occluded={:.3} traj_blake3={}",
            full.warhorse.lwc_cell,
            full.warhorse.forward_distance_m,
            full.warhorse.total_elevation_gain_m,
            full.warhorse.camera_occluded_boom_fraction,
            blake3::Hash::from(full.warhorse.trajectory_blake3).to_hex(),
        );
        println!(
            "[fps_showcase] hud widgets={} focusable={} unreachable={} som_diags={} glyphs={} layout_blake3={}",
            full.hud_ui.widget_count,
            full.hud_ui.focusable_count,
            full.hud_ui.unreachable_focus_nodes.len(),
            full.hud_ui.som_diagnostics.len(),
            full.hud_ui.rasterized_glyph_count,
            blake3::Hash::from(full.hud_ui.layout_blake3).to_hex(),
        );
    }
}
