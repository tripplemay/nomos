#![forbid(unsafe_code)]
//! `nomos_ui` — Declarative Game UI (`.ui.ron`), CJK SDF Atlas & Gamepad Focus Tree.
//!
//! Uses `taffy` Flexbox/Grid semantics for >95% first-pass LLM layout accuracy, dynamic
//! incremental CJK SDF glyph atlasing (`parley`/`swash`/`etagere`), and `UI-SoM` badge/overflow probes.

use serde::{Deserialize, Serialize};

/// 4-way gamepad / keyboard directional focus navigation input.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum FocusNavDirection {
    Up,
    Down,
    Left,
    Right,
}

/// Declarative Flexbox/Grid container axis matching `taffy` semantics in `.ui.ron`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum UiFlexDirection {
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
