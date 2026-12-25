//! Deterministic 4-way gamepad / keyboard focus navigation tree & `UI-SoM` validator.

use std::collections::{BTreeMap, BTreeSet, VecDeque};

use nomos_core::math::DetMath;

use crate::atlas::measure_text_width_px;
use crate::layout::{ComputedUiLayout, ComputedUiRect, UiDocument, UiNodeSpec};
use crate::{FocusNavDirection, UiSomDiagnostic};

/// Deterministic 4-way directional focus navigation graph built from a [`ComputedUiLayout`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct FocusNavGraph {
    entry_node: Option<String>,
    focus_nodes: BTreeSet<String>,
    edges: BTreeMap<String, BTreeMap<FocusNavDirection, String>>,
    reachable: BTreeSet<String>,
}

impl FocusNavGraph {
    /// Builds a 4-way spatial focus graph from resolved screen-space widget rectangles.
    ///
    /// Only focusable widgets with non-zero area that intersect the viewport participate as
    /// navigable targets; hidden (`display: None`), zero-sized, off-screen, or topologically
    /// isolated focusable widgets remain recorded in `focus_nodes` and are reported by
    /// [`Self::unreachable_focus_nodes`].
    pub fn from_layout(layout: &ComputedUiLayout) -> Self {
        let mut focus_nodes = BTreeSet::new();
        let mut navigable: Vec<(&str, ComputedUiRect)> = Vec::new();

        for (id, &rect) in &layout.rects {
            if !rect.focusable {
                continue;
            }
            focus_nodes.insert(id.clone());
            if is_rect_navigable(&rect, layout.viewport_width, layout.viewport_height) {
                navigable.push((id.as_str(), rect));
            }
        }

        // Deterministic canonical order: top-to-bottom, left-to-right, then node id.
        navigable.sort_by(|(id_a, a), (id_b, b)| {
            DetMath::canonicalize_f32(a.y)
                .total_cmp(&DetMath::canonicalize_f32(b.y))
                .then_with(|| {
                    DetMath::canonicalize_f32(a.x).total_cmp(&DetMath::canonicalize_f32(b.x))
                })
                .then_with(|| id_a.cmp(id_b))
        });

        let entry_node = navigable.first().map(|(id, _)| (*id).to_owned());

        let mut edges: BTreeMap<String, BTreeMap<FocusNavDirection, String>> = BTreeMap::new();
        for &(src_id, src_rect) in &navigable {
            let mut dir_map = BTreeMap::new();
            for dir in [
                FocusNavDirection::Up,
                FocusNavDirection::Down,
                FocusNavDirection::Left,
                FocusNavDirection::Right,
            ] {
                if let Some(dst_id) = pick_best_neighbor(src_id, src_rect, dir, &navigable) {
                    dir_map.insert(dir, dst_id.to_owned());
                }
            }
            edges.insert(src_id.to_owned(), dir_map);
        }

        // BFS from the canonical entry focus widget to determine exact reachability.
        let mut reachable = BTreeSet::new();
        if let Some(ref start) = entry_node {
            let mut queue = VecDeque::new();
            reachable.insert(start.clone());
            queue.push_back(start.clone());
            while let Some(curr) = queue.pop_front() {
                if let Some(neighbors) = edges.get(&curr) {
                    for next in neighbors.values() {
                        if reachable.insert(next.clone()) {
                            queue.push_back(next.clone());
                        }
                    }
                }
            }
        }

        Self {
            entry_node,
            focus_nodes,
            edges,
            reachable,
        }
    }

    /// Canonical initial focus target (top-most, left-most navigable focusable widget).
    #[inline]
    pub fn entry_node(&self) -> Option<&str> {
        self.entry_node.as_deref()
    }

    /// Resolves the next focusable widget when pressing `dir` from `current_id`.
    #[inline]
    pub fn navigate(&self, current_id: &str, dir: FocusNavDirection) -> Option<&str> {
        self.edges
            .get(current_id)
            .and_then(|dirs| dirs.get(&dir))
            .map(String::as_str)
    }

    /// Returns `true` if `node_id` is reachable from [`Self::entry_node`] via 4-way navigation.
    #[inline]
    pub fn is_reachable(&self, node_id: &str) -> bool {
        self.reachable.contains(node_id)
    }

    /// Returns all focusable widget IDs that cannot be reached via 4-way navigation, sorted
    /// deterministically in lexicographic order.
    pub fn unreachable_focus_nodes(&self) -> Vec<String> {
        self.focus_nodes
            .iter()
            .filter(|id| !self.reachable.contains(*id))
            .cloned()
            .collect()
    }

    /// Returns all registered focusable widget IDs in lexicographic order.
    pub fn focusable_nodes(&self) -> Vec<&str> {
        self.focus_nodes.iter().map(String::as_str).collect()
    }
}

#[inline]
fn is_rect_navigable(rect: &ComputedUiRect, viewport_w: f32, viewport_h: f32) -> bool {
    rect.width > 0.0
        && rect.height > 0.0
        && (rect.x + rect.width) > 0.0
        && (rect.y + rect.height) > 0.0
        && rect.x < viewport_w
        && rect.y < viewport_h
}

fn pick_best_neighbor<'a>(
    src_id: &str,
    src: ComputedUiRect,
    dir: FocusNavDirection,
    candidates: &[(&'a str, ComputedUiRect)],
) -> Option<&'a str> {
    const MIN_AXIS_DELTA_PX: f32 = 0.5;
    let sx = src.center_x();
    let sy = src.center_y();

    let mut best: Option<(&'a str, f32)> = None;

    for &(dst_id, dst) in candidates {
        if dst_id == src_id {
            continue;
        }
        let dx = dst.center_x() - sx;
        let dy = dst.center_y() - sy;

        let (primary, secondary, ortho_overlaps) = match dir {
            FocusNavDirection::Right => (
                dx,
                dy.abs(),
                ranges_overlap(src.y, src.y + src.height, dst.y, dst.y + dst.height),
            ),
            FocusNavDirection::Left => (
                -dx,
                dy.abs(),
                ranges_overlap(src.y, src.y + src.height, dst.y, dst.y + dst.height),
            ),
            FocusNavDirection::Down => (
                dy,
                dx.abs(),
                ranges_overlap(src.x, src.x + src.width, dst.x, dst.x + dst.width),
            ),
            FocusNavDirection::Up => (
                -dy,
                dx.abs(),
                ranges_overlap(src.x, src.x + src.width, dst.x, dst.x + dst.width),
            ),
        };

        if primary <= MIN_AXIS_DELTA_PX {
            continue;
        }
        // Reject extreme off-axis targets unless their orthogonal spans overlap.
        if !ortho_overlaps && secondary > primary * 3.0 {
            continue;
        }

        let sec_weight = if ortho_overlaps { 1.5_f32 } else { 3.0_f32 };
        let weighted_sec = sec_weight * secondary;
        let score = DetMath::sqrt_f32(primary * primary + weighted_sec * weighted_sec);

        match best {
            None => best = Some((dst_id, score)),
            Some((best_id, best_score)) => {
                let ord = score.total_cmp(&best_score).then_with(|| dst_id.cmp(best_id));
                if ord.is_lt() {
                    best = Some((dst_id, score));
                }
            }
        }
    }

    best.map(|(id, _)| id)
}

#[inline]
fn ranges_overlap(a0: f32, a1: f32, b0: f32, b1: f32) -> bool {
    a0 < b1 && b0 < a1
}

/// Evaluates `UI-SoM` layout diagnostics over a declarative [`UiDocument`] and its resolved
/// [`ComputedUiLayout`], detecting CJK/ASCII text overflow and unreachable focusable widgets.
///
/// Diagnostics are returned deterministically sorted by `(som_badge_id, widget_key)`.
pub fn evaluate_ui_som(doc: &UiDocument, layout: &ComputedUiLayout) -> Vec<UiSomDiagnostic> {
    let nav = FocusNavGraph::from_layout(layout);
    let mut findings = Vec::new();
    visit_som(&doc.root, layout, &nav, &mut findings);
    findings.sort_by(|a, b| {
        a.som_badge_id
            .cmp(&b.som_badge_id)
            .then_with(|| a.widget_key.cmp(&b.widget_key))
    });
    findings
}

fn visit_som(
    node: &UiNodeSpec,
    layout: &ComputedUiLayout,
    nav: &FocusNavGraph,
    out: &mut Vec<UiSomDiagnostic>,
) {
    if let Some(rect) = layout.rects.get(&node.id) {
        let is_visible = node.style.display != crate::layout::UiDisplay::None;
        let text_overflow_px = if is_visible {
            match node.text.as_deref() {
                Some(text) if !text.is_empty() => {
                    let text_w = measure_text_width_px(text, node.font_size_px);
                    let avail_w = DetMath::floor_f64(f64::from(rect.content_width)) as i32;
                    (text_w - avail_w).max(0)
                }
                _ => 0,
            }
        } else {
            0
        };
        let focus_reachable = if node.focusable {
            nav.is_reachable(&node.id)
        } else {
            true
        };

        if text_overflow_px > 0 || !focus_reachable {
            out.push(UiSomDiagnostic {
                som_badge_id: rect.som_badge_id,
                widget_key: node.id.clone(),
                text_overflow_px,
                focus_reachable,
            });
        }
    }

    for child in &node.children {
        visit_som(child, layout, nav, out);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::layout::{
        UiDimension, UiDisplay, UiEdges, UiLayoutEngine, UiStyleSpec, UI_DOCUMENT_SCHEMA_VERSION,
    };
    use crate::UiFlexDirection;

    #[test]
    fn four_way_gamepad_focus_navigation_on_2x2_grid() {
        let doc = UiDocument {
            schema_version: UI_DOCUMENT_SCHEMA_VERSION,
            title: "2x2 Tactical Grid".to_owned(),
            root: UiNodeSpec {
                id: "grid_root".to_owned(),
                som_badge_id: 1,
                text: None,
                font_size_px: 16,
                focusable: false,
                style: UiStyleSpec {
                    display: UiDisplay::Grid,
                    width: UiDimension::Px(420.0),
                    height: UiDimension::Px(220.0),
                    gap_x: 20.0,
                    gap_y: 20.0,
                    grid_cols: Some(2),
                    grid_rows: Some(2),
                    ..UiStyleSpec::default()
                },
                children: vec![
                    UiNodeSpec {
                        id: "btn_tl".to_owned(),
                        som_badge_id: 10,
                        text: Some("潜行".to_owned()),
                        font_size_px: 16,
                        focusable: true,
                        ..UiNodeSpec::new("btn_tl")
                    },
                    UiNodeSpec {
                        id: "btn_tr".to_owned(),
                        som_badge_id: 11,
                        text: Some("侦察".to_owned()),
                        font_size_px: 16,
                        focusable: true,
                        ..UiNodeSpec::new("btn_tr")
                    },
                    UiNodeSpec {
                        id: "btn_bl".to_owned(),
                        som_badge_id: 12,
                        text: Some("弹药".to_owned()),
                        font_size_px: 16,
                        focusable: true,
                        ..UiNodeSpec::new("btn_bl")
                    },
                    UiNodeSpec {
                        id: "btn_br".to_owned(),
                        som_badge_id: 13,
                        text: Some("警戒".to_owned()),
                        font_size_px: 16,
                        focusable: true,
                        ..UiNodeSpec::new("btn_br")
                    },
                ],
            },
        };

        let layout = UiLayoutEngine::compute_layout(&doc, 1280.0, 720.0).unwrap();
        let nav = FocusNavGraph::from_layout(&layout);

        assert_eq!(nav.entry_node(), Some("btn_tl"));
        assert!(nav.unreachable_focus_nodes().is_empty());

        assert_eq!(nav.navigate("btn_tl", FocusNavDirection::Right), Some("btn_tr"));
        assert_eq!(nav.navigate("btn_tl", FocusNavDirection::Down), Some("btn_bl"));
        assert_eq!(nav.navigate("btn_tl", FocusNavDirection::Left), None);
        assert_eq!(nav.navigate("btn_tl", FocusNavDirection::Up), None);

        assert_eq!(nav.navigate("btn_tr", FocusNavDirection::Left), Some("btn_tl"));
        assert_eq!(nav.navigate("btn_tr", FocusNavDirection::Down), Some("btn_br"));
        assert_eq!(nav.navigate("btn_bl", FocusNavDirection::Up), Some("btn_tl"));
        assert_eq!(nav.navigate("btn_bl", FocusNavDirection::Right), Some("btn_br"));
        assert_eq!(nav.navigate("btn_br", FocusNavDirection::Left), Some("btn_bl"));
        assert_eq!(nav.navigate("btn_br", FocusNavDirection::Up), Some("btn_tr"));

        // Clean layout has zero UI-SoM diagnostics!
        let diagnostics = evaluate_ui_som(&doc, &layout);
        assert!(diagnostics.is_empty(), "expected zero diagnostics, got {diagnostics:?}");
    }

    #[test]
    fn ui_som_detects_cjk_text_overflow_and_unreachable_focus_widget() {
        let doc = UiDocument {
            schema_version: UI_DOCUMENT_SCHEMA_VERSION,
            title: "Overflow & Unreachable Probe".to_owned(),
            root: UiNodeSpec {
                id: "hud".to_owned(),
                som_badge_id: 1,
                text: None,
                font_size_px: 16,
                focusable: false,
                style: UiStyleSpec {
                    display: UiDisplay::Flex,
                    width: UiDimension::Px(400.0),
                    height: UiDimension::Px(200.0),
                    flex_direction: UiFlexDirection::Column,
                    gap_y: 8.0,
                    ..UiStyleSpec::default()
                },
                children: vec![
                    // 7 wide CJK chars + 4 digits at 16px => 7*16 + 4*10 = 152px text inside 64px box
                    // with 4px left+right padding => content_width = 56px => overflow = 96px!
                    UiNodeSpec {
                        id: "cramped_cjk_banner".to_owned(),
                        som_badge_id: 101,
                        text: Some("清河寨：1122弹药".to_owned()),
                        font_size_px: 16,
                        focusable: true,
                        style: UiStyleSpec {
                            width: UiDimension::Px(64.0),
                            height: UiDimension::Px(32.0),
                            padding: UiEdges::symmetric(4.0, 2.0),
                            ..UiStyleSpec::default()
                        },
                        children: Vec::new(),
                    },
                    // Hidden focusable button (`display: None` -> 0x0 rect -> unreachable!)
                    UiNodeSpec {
                        id: "hidden_focus_trap".to_owned(),
                        som_badge_id: 102,
                        text: Some("确认".to_owned()),
                        font_size_px: 16,
                        focusable: true,
                        style: UiStyleSpec {
                            display: UiDisplay::None,
                            width: UiDimension::Px(80.0),
                            height: UiDimension::Px(32.0),
                            ..UiStyleSpec::default()
                        },
                        children: Vec::new(),
                    },
                ],
            },
        };

        let layout = UiLayoutEngine::compute_layout(&doc, 1280.0, 720.0).unwrap();
        let nav = FocusNavGraph::from_layout(&layout);
        assert_eq!(
            nav.unreachable_focus_nodes(),
            vec!["hidden_focus_trap".to_owned()]
        );

        let diags = evaluate_ui_som(&doc, &layout);
        assert_eq!(diags.len(), 2);

        assert_eq!(diags[0].som_badge_id, 101);
        assert_eq!(diags[0].widget_key, "cramped_cjk_banner");
        assert!(diags[0].text_overflow_px > 50);
        assert!(diags[0].focus_reachable);

        assert_eq!(diags[1].som_badge_id, 102);
        assert_eq!(diags[1].widget_key, "hidden_focus_trap");
        assert_eq!(diags[1].text_overflow_px, 0);
        assert!(!diags[1].focus_reachable);
    }

    #[test]
    fn ui_som_detects_offscreen_focusable_widget_and_ascii_overflow() {
        let doc = UiDocument {
            schema_version: UI_DOCUMENT_SCHEMA_VERSION,
            title: "ASCII Overflow & Offscreen Focus".to_owned(),
            root: UiNodeSpec {
                id: "viewport_root".to_owned(),
                som_badge_id: 1,
                text: None,
                font_size_px: 16,
                focusable: false,
                style: UiStyleSpec {
                    display: UiDisplay::Flex,
                    width: UiDimension::Px(320.0),
                    height: UiDimension::Px(100.0),
                    flex_direction: UiFlexDirection::Row,
                    ..UiStyleSpec::default()
                },
                children: vec![
                    UiNodeSpec {
                        id: "narrow_ascii_btn".to_owned(),
                        som_badge_id: 201,
                        text: Some("AMMO_RESERVE_00/12".to_owned()),
                        font_size_px: 16,
                        focusable: true,
                        style: UiStyleSpec {
                            width: UiDimension::Px(100.0),
                            height: UiDimension::Px(40.0),
                            flex_shrink: 0.0,
                            ..UiStyleSpec::default()
                        },
                        children: Vec::new(),
                    },
                    UiNodeSpec {
                        id: "offscreen_btn".to_owned(),
                        som_badge_id: 202,
                        text: Some("OK".to_owned()),
                        font_size_px: 16,
                        focusable: true,
                        style: UiStyleSpec {
                            width: UiDimension::Px(80.0),
                            height: UiDimension::Px(40.0),
                            margin: UiEdges {
                                left: 400.0,
                                ..UiEdges::default()
                            },
                            flex_shrink: 0.0,
                            ..UiStyleSpec::default()
                        },
                        children: Vec::new(),
                    },
                ],
            },
        };

        let layout = UiLayoutEngine::compute_layout(&doc, 320.0, 100.0).unwrap();
        let diags = evaluate_ui_som(&doc, &layout);
        assert_eq!(diags.len(), 2);
        assert_eq!(diags[0].widget_key, "narrow_ascii_btn");
        assert!(diags[0].text_overflow_px > 0);
        assert!(diags[0].focus_reachable);

        assert_eq!(diags[1].widget_key, "offscreen_btn");
        assert_eq!(diags[1].text_overflow_px, 0);
        assert!(!diags[1].focus_reachable);
    }
}
