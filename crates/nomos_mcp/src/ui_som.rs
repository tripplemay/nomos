//! `UI-SoM` automated layout & gamepad focus-tree inspector (`inspect_ui`).

use nomos_ui::UiSomDiagnostic;
use serde::{Deserialize, Serialize};

/// Layout and focus probe for a single declarative `.ui.ron` widget evaluated by [`inspect_ui`].
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct UiWidgetProbe {
    pub som_badge_id: u32,
    pub widget_key: String,
    pub rect_x_px: i32,
    pub rect_y_px: i32,
    pub rect_width_px: i32,
    pub rect_height_px: i32,
    pub text_width_px: i32,
    pub text_height_px: i32,
    pub focusable: bool,
    pub focus_reachable: bool,
}

impl UiWidgetProbe {
    /// Deterministic horizontal text width estimator for mixed CJK / ASCII UI labels.
    ///
    /// Wide CJK glyphs count as `font_size_px`, ASCII glyphs count as `(font_size_px * 6) / 10`.
    pub fn estimate_text_width_px(text: &str, font_size_px: i32) -> i32 {
        let f = font_size_px.max(1);
        let ascii_w = (f * 6 + 5) / 10;
        let mut total = 0_i32;
        for ch in text.chars() {
            let advance = if is_cjk_wide(ch) { f } else { ascii_w };
            total = total.saturating_add(advance);
        }
        total
    }
}

#[inline]
fn is_cjk_wide(ch: char) -> bool {
    let cp = ch as u32;
    (0x2E80..=0x9FFF).contains(&cp)
        || (0xF900..=0xFAFF).contains(&cp)
        || (0xFF00..=0xFFEF).contains(&cp)
        || (0x20000..=0x2FA1F).contains(&cp)
}

/// Evaluates declarative UI widget probes to detect text overflow (`text_width_px > rect_width_px`)
/// and unreachable gamepad/keyboard focus targets.
///
/// Returns findings deterministically sorted by `(som_badge_id, widget_key)`.
pub fn inspect_ui(probes: &[UiWidgetProbe]) -> Vec<UiSomDiagnostic> {
    let mut findings = Vec::new();
    for probe in probes {
        let text_overflow_px = (probe.text_width_px - probe.rect_width_px).max(0);
        let focus_unreachable = probe.focusable && !probe.focus_reachable;

        if text_overflow_px > 0 || focus_unreachable {
            findings.push(UiSomDiagnostic {
                som_badge_id: probe.som_badge_id,
                widget_key: probe.widget_key.clone(),
                text_overflow_px,
                focus_reachable: !focus_unreachable,
            });
        }
    }
    findings.sort_by(|a, b| {
        a.som_badge_id
            .cmp(&b.som_badge_id)
            .then_with(|| a.widget_key.cmp(&b.widget_key))
    });
    findings
}
