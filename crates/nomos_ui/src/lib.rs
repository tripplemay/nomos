#![forbid(unsafe_code)]
//! `nomos_ui` — Declarative Game UI (`.ui.ron`), CJK SDF Atlas & Gamepad Focus Tree.
//!
//! Uses `taffy` Flexbox/Grid semantics for >95% first-pass LLM layout accuracy, dynamic
//! incremental CJK SDF glyph atlasing, deterministic 4-way gamepad/keyboard focus navigation,
//! and `UI-SoM` badge/overflow probes.

pub mod atlas;
pub mod focus;
pub mod layout;

use serde::{Deserialize, Serialize};
use thiserror::Error;

pub use crate::atlas::{
    is_cjk_wide, measure_text_width_px, CjkSdfAtlas, GlyphAtlasEntry, SdfAtlasConfig,
};
pub use crate::focus::{evaluate_ui_som, FocusNavGraph};
pub use crate::layout::{
    ComputedUiLayout, ComputedUiRect, UiAlignItems, UiDimension, UiDisplay, UiDocument, UiEdges,
    UiJustifyContent, UiLayoutEngine, UiNodeSpec, UiStyleSpec, UI_DOCUMENT_SCHEMA_VERSION,
};

/// 4-way gamepad / keyboard directional focus navigation input.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub enum FocusNavDirection {
    Up,
    Down,
    Left,
    Right,
}

/// Declarative Flexbox/Grid container axis matching `taffy` semantics in `.ui.ron`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub enum UiFlexDirection {
    #[default]
    Row,
    Column,
}

/// `UI-SoM` automated layout inspection finding (e.g., CJK text overflow red-box alert).
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct UiSomDiagnostic {
    pub som_badge_id: u32,
    pub widget_key: String,
    pub text_overflow_px: i32,
    pub focus_reachable: bool,
}

/// Errors produced by `nomos_ui` document parsing, layout solving, or glyph atlasing.
#[derive(Debug, Error, PartialEq, Eq)]
pub enum UiError {
    #[error("failed to parse .ui.ron document: {0}")]
    RonParse(String),
    #[error("failed to serialize .ui.ron document: {0}")]
    RonSerialize(String),
    #[error("UI node id must not be empty")]
    EmptyNodeId,
    #[error("duplicate UI node id in document: {0}")]
    DuplicateNodeId(String),
    #[error("invalid viewport dimensions ({width}, {height}): must be finite and > 0")]
    InvalidViewport { width: String, height: String },
    #[error("invalid style on node '{node_id}': {reason}")]
    InvalidStyle { node_id: String, reason: String },
    #[error("taffy layout engine error: {0}")]
    Taffy(String),
    #[error("invalid SDF atlas configuration: {0}")]
    InvalidAtlasConfig(String),
    #[error("glyph '{codepoint}' ({slot_w}x{slot_h}) exceeds atlas bounds ({atlas_w}x{atlas_h})")]
    GlyphTooLargeForAtlas {
        codepoint: char,
        slot_w: u32,
        slot_h: u32,
        atlas_w: u32,
        atlas_h: u32,
    },
}

#[cfg(test)]
mod integration_tests {
    use super::*;

    #[test]
    fn full_ui_pipeline_ron_layout_cjk_atlas_focus_and_som() {
        let ron_doc = r#"
UiDocument(
    schema_version: 1,
    title: "清河驿夜袭 HUD",
    root: UiNodeSpec(
        id: "root",
        style: UiStyleSpec(
            display: Flex,
            width: Px(1280.0),
            height: Px(720.0),
            padding: UiEdges(left: 16.0, right: 16.0, top: 16.0, bottom: 16.0),
            gap_y: 12.0,
            flex_direction: Column,
        ),
        children: [
            UiNodeSpec(
                id: "header",
                som_badge_id: 1,
                text: Some("清河寨：1122"),
                font_size_px: 20,
                style: UiStyleSpec(width: Px(300.0), height: Px(36.0)),
            ),
            UiNodeSpec(
                id: "action_bar",
                style: UiStyleSpec(
                    display: Flex,
                    width: Px(500.0),
                    height: Px(48.0),
                    gap_x: 16.0,
                    flex_direction: Row,
                ),
                children: [
                    UiNodeSpec(
                        id: "btn_ammo",
                        som_badge_id: 2,
                        text: Some("弹药 12/12"),
                        font_size_px: 16,
                        focusable: true,
                        style: UiStyleSpec(width: Px(160.0), height: Px(48.0)),
                    ),
                    UiNodeSpec(
                        id: "btn_alert",
                        som_badge_id: 3,
                        text: Some("警戒：潜行"),
                        font_size_px: 16,
                        focusable: true,
                        style: UiStyleSpec(width: Px(160.0), height: Px(48.0)),
                    ),
                ],
            ),
        ],
    ),
)
"#;

        let doc = UiDocument::from_ron_str(ron_doc).unwrap();
        let layout = UiLayoutEngine::compute_layout(&doc, 1280.0, 720.0).unwrap();

        let mut atlas = CjkSdfAtlas::new(SdfAtlasConfig::default()).unwrap();
        let all_text = doc.collect_all_text();
        let entries = atlas.ensure_string(&all_text).unwrap();
        assert_eq!(entries.len(), all_text.chars().count());
        assert!(atlas.get('清').is_some());
        assert!(atlas.get('弹').is_some());
        assert!(atlas.get('警').is_some());

        let nav = FocusNavGraph::from_layout(&layout);
        assert_eq!(nav.entry_node(), Some("btn_ammo"));
        assert_eq!(
            nav.navigate("btn_ammo", FocusNavDirection::Right),
            Some("btn_alert")
        );
        assert_eq!(
            nav.navigate("btn_alert", FocusNavDirection::Left),
            Some("btn_ammo")
        );
        assert!(nav.unreachable_focus_nodes().is_empty());

        let diagnostics = evaluate_ui_som(&doc, &layout);
        assert!(diagnostics.is_empty(), "expected clean HUD, got {diagnostics:?}");
    }
}
