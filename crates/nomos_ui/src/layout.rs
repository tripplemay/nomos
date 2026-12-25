//! Declarative `.ui.ron` schema and deterministic `taffy` Flexbox/Grid layout engine.

use std::collections::{BTreeMap, BTreeSet};

use nomos_core::math::DetMath;
use serde::{Deserialize, Serialize};
use taffy::prelude::{
    AlignItems, AvailableSpace, Dimension, Display, FlexDirection, JustifyContent,
    LengthPercentage, LengthPercentageAuto, NodeId, Rect, Size, Style, TaffyTree,
};
use taffy::style_helpers::evenly_sized_tracks;

use crate::atlas::measure_text_width_px;
use crate::{UiError, UiFlexDirection};

/// Current declarative `.ui.ron` schema version.
pub const UI_DOCUMENT_SCHEMA_VERSION: u32 = 1;

fn default_font_size_px() -> u16 {
    16
}

fn default_flex_shrink() -> f32 {
    1.0
}

/// Declarative container layout mode mapped onto `taffy::Display`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub enum UiDisplay {
    #[default]
    Flex,
    Grid,
    Block,
    None,
}

/// Declarative CSS length/percentage/auto dimension in `.ui.ron`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Serialize, Deserialize)]
pub enum UiDimension {
    #[default]
    Auto,
    /// Fixed logical pixels (`>= 0.0`).
    Px(f32),
    /// Percentage of parent size in `0.0..=100.0` (converted to `taffy` `0.0..=1.0` ratio).
    Percent(f32),
}

/// Four-sided spacing box in logical pixels (padding / margin).
#[derive(Clone, Copy, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct UiEdges {
    pub left: f32,
    pub right: f32,
    pub top: f32,
    pub bottom: f32,
}

impl UiEdges {
    /// Uniform spacing on all four sides.
    #[inline]
    pub const fn all(px: f32) -> Self {
        Self {
            left: px,
            right: px,
            top: px,
            bottom: px,
        }
    }

    /// Symmetric horizontal (`left`/`right`) and vertical (`top`/`bottom`) spacing.
    #[inline]
    pub const fn symmetric(horizontal: f32, vertical: f32) -> Self {
        Self {
            left: horizontal,
            right: horizontal,
            top: vertical,
            bottom: vertical,
        }
    }
}

/// Main-axis alignment mapped onto `taffy::JustifyContent`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub enum UiJustifyContent {
    #[default]
    Start,
    End,
    Center,
    SpaceBetween,
    SpaceAround,
    SpaceEvenly,
    Stretch,
}

/// Cross-axis alignment mapped onto `taffy::AlignItems`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub enum UiAlignItems {
    Start,
    End,
    Center,
    #[default]
    Stretch,
    Baseline,
}

/// Declarative Flexbox/Grid style specification for a `.ui.ron` widget node.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct UiStyleSpec {
    pub display: UiDisplay,
    pub width: UiDimension,
    pub height: UiDimension,
    pub min_width: UiDimension,
    pub min_height: UiDimension,
    pub max_width: UiDimension,
    pub max_height: UiDimension,
    pub padding: UiEdges,
    pub margin: UiEdges,
    /// Horizontal gap between flex/grid siblings in pixels.
    pub gap_x: f32,
    /// Vertical gap between flex/grid siblings in pixels.
    pub gap_y: f32,
    pub flex_direction: UiFlexDirection,
    pub flex_grow: f32,
    #[serde(default = "default_flex_shrink")]
    pub flex_shrink: f32,
    pub justify: UiJustifyContent,
    pub align: UiAlignItems,
    /// Number of evenly sized (`1fr`) CSS Grid columns. When `Some(n)` (`n > 0`) and
    /// `display != UiDisplay::None`, the container is solved as a `taffy::Display::Grid`.
    pub grid_cols: Option<u16>,
    /// Optional number of evenly sized (`1fr`) CSS Grid rows.
    pub grid_rows: Option<u16>,
}

impl Default for UiStyleSpec {
    fn default() -> Self {
        Self {
            display: UiDisplay::Flex,
            width: UiDimension::Auto,
            height: UiDimension::Auto,
            min_width: UiDimension::Auto,
            min_height: UiDimension::Auto,
            max_width: UiDimension::Auto,
            max_height: UiDimension::Auto,
            padding: UiEdges::default(),
            margin: UiEdges::default(),
            gap_x: 0.0,
            gap_y: 0.0,
            flex_direction: UiFlexDirection::Row,
            flex_grow: 0.0,
            flex_shrink: 1.0,
            justify: UiJustifyContent::Start,
            align: UiAlignItems::Stretch,
            grid_cols: None,
            grid_rows: None,
        }
    }
}

/// Single widget or layout container in a declarative `.ui.ron` tree.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct UiNodeSpec {
    pub id: String,
    /// Optional explicit `UI-SoM` badge identifier (`0` requests deterministic pre-order assignment).
    #[serde(default)]
    pub som_badge_id: u32,
    /// Optional displayed CJK / ASCII label text.
    #[serde(default)]
    pub text: Option<String>,
    /// Nominal font height in logical pixels used for intrinsic sizing & overflow detection.
    #[serde(default = "default_font_size_px")]
    pub font_size_px: u16,
    /// Whether this widget participates in 4-way gamepad/keyboard focus navigation.
    #[serde(default)]
    pub focusable: bool,
    #[serde(default)]
    pub style: UiStyleSpec,
    #[serde(default)]
    pub children: Vec<UiNodeSpec>,
}

impl UiNodeSpec {
    /// Creates a minimal leaf or container node with default styling.
    pub fn new(id: impl Into<String>) -> Self {
        Self {
            id: id.into(),
            som_badge_id: 0,
            text: None,
            font_size_px: default_font_size_px(),
            focusable: false,
            style: UiStyleSpec::default(),
            children: Vec::new(),
        }
    }
}

/// Top-level declarative `.ui.ron` document.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct UiDocument {
    pub schema_version: u32,
    pub title: String,
    pub root: UiNodeSpec,
}

impl UiDocument {
    /// Parses a `.ui.ron` document from RON source text.
    pub fn from_ron_str(input: &str) -> Result<Self, UiError> {
        ron::from_str(input).map_err(|e| UiError::RonParse(e.to_string()))
    }

    /// Serializes this document into deterministic pretty-printed RON.
    pub fn to_ron_pretty(&self) -> Result<String, UiError> {
        let cfg = ron::ser::PrettyConfig::new()
            .depth_limit(16)
            .separate_tuple_members(true)
            .enumerate_arrays(false);
        ron::ser::to_string_pretty(self, cfg).map_err(|e| UiError::RonSerialize(e.to_string()))
    }

    /// Finds a widget node by unique `id` in deterministic pre-order traversal.
    pub fn find_node(&self, id: &str) -> Option<&UiNodeSpec> {
        fn visit<'a>(node: &'a UiNodeSpec, target: &str) -> Option<&'a UiNodeSpec> {
            if node.id == target {
                return Some(node);
            }
            for child in &node.children {
                if let Some(found) = visit(child, target) {
                    return Some(found);
                }
            }
            None
        }
        visit(&self.root, id)
    }

    /// Collects all widget label strings in pre-order (useful for pre-warming [`crate::CjkSdfAtlas`]).
    pub fn collect_all_text(&self) -> String {
        fn visit(node: &UiNodeSpec, out: &mut String) {
            if let Some(ref text) = node.text {
                out.push_str(text);
            }
            for child in &node.children {
                visit(child, out);
            }
        }
        let mut out = String::new();
        visit(&self.root, &mut out);
        out
    }

    /// Validates unique non-empty node IDs and well-formed numeric styles across the entire tree.
    pub fn validate(&self) -> Result<(), UiError> {
        let mut seen = BTreeSet::new();
        validate_node(&self.root, &mut seen)
    }
}

/// Resolved layout rectangle for a single widget after `taffy` Flexbox/Grid solving.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct ComputedUiRect {
    /// Absolute screen-space X coordinate in pixels (accumulated from root).
    pub x: f32,
    /// Absolute screen-space Y coordinate in pixels (accumulated from root).
    pub y: f32,
    /// Parent-relative X offset reported by `taffy`.
    pub local_x: f32,
    /// Parent-relative Y offset reported by `taffy`.
    pub local_y: f32,
    /// Resolved outer border-box width in pixels.
    pub width: f32,
    /// Resolved outer border-box height in pixels.
    pub height: f32,
    /// Resolved inner content-box width (outer width minus resolved horizontal padding).
    pub content_width: f32,
    /// Resolved inner content-box height (outer height minus resolved vertical padding).
    pub content_height: f32,
    /// Whether this widget can receive gamepad/keyboard focus.
    pub focusable: bool,
    /// Resolved `UI-SoM` badge ID (`>= 1`).
    pub som_badge_id: u32,
}

impl ComputedUiRect {
    /// Horizontal center in absolute screen-space pixels.
    #[inline]
    pub fn center_x(&self) -> f32 {
        DetMath::canonicalize_f32(self.x + self.width * 0.5)
    }

    /// Vertical center in absolute screen-space pixels.
    #[inline]
    pub fn center_y(&self) -> f32 {
        DetMath::canonicalize_f32(self.y + self.height * 0.5)
    }
}

/// Complete deterministic output of [`UiLayoutEngine::compute_layout`].
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct ComputedUiLayout {
    pub viewport_width: f32,
    pub viewport_height: f32,
    /// Deterministic `BTreeMap` keyed by widget `id`.
    pub rects: BTreeMap<String, ComputedUiRect>,
    /// Cross-platform deterministic BLAKE3 digest over viewport & all canonicalized rects.
    pub layout_blake3: [u8; 32],
}

/// Stateless deterministic Flexbox/Grid layout engine powered by `taffy`.
#[derive(Clone, Copy, Debug, Default)]
pub struct UiLayoutEngine;

impl UiLayoutEngine {
    /// Solves the `.ui.ron` [`UiDocument`] against `(viewport_w, viewport_h)` using `taffy`
    /// Flexbox/Grid layout algorithms and returns canonicalized rects + BLAKE3 digest.
    pub fn compute_layout(
        doc: &UiDocument,
        viewport_w: f32,
        viewport_h: f32,
    ) -> Result<ComputedUiLayout, UiError> {
        if !viewport_w.is_finite()
            || !viewport_h.is_finite()
            || viewport_w <= 0.0
            || viewport_h <= 0.0
        {
            return Err(UiError::InvalidViewport {
                width: viewport_w.to_string(),
                height: viewport_h.to_string(),
            });
        }
        doc.validate()?;

        let mut tree: TaffyTree<Size<f32>> = TaffyTree::new();
        let mut node_bindings: Vec<BuiltNodeBinding> = Vec::new();
        let mut next_auto_badge: u32 = 1;

        let root_taffy_id = build_taffy_subtree(
            &mut tree,
            &doc.root,
            &mut node_bindings,
            &mut next_auto_badge,
        )?;

        let available = Size {
            width: AvailableSpace::Definite(viewport_w),
            height: AvailableSpace::Definite(viewport_h),
        };

        tree.compute_layout_with_measure(root_taffy_id, available, |inputs, _id, ctx, style| {
            let intrinsic = ctx.copied().unwrap_or(Size::ZERO);
            taffy::compute_leaf_layout(
                inputs,
                style,
                |_, _| 0.0,
                |known, _avail| Size {
                    width: known.width.unwrap_or(intrinsic.width),
                    height: known.height.unwrap_or(intrinsic.height),
                },
            )
        })
        .map_err(|e| UiError::Taffy(e.to_string()))?;

        let mut rects = BTreeMap::new();
        extract_resolved_rects(
            &tree,
            &node_bindings,
            0,
            0.0,
            0.0,
            &mut rects,
        )?;

        let vp_w = DetMath::canonicalize_f32(viewport_w);
        let vp_h = DetMath::canonicalize_f32(viewport_h);
        let layout_blake3 = compute_layout_digest(vp_w, vp_h, &rects);

        Ok(ComputedUiLayout {
            viewport_width: vp_w,
            viewport_height: vp_h,
            rects,
            layout_blake3,
        })
    }
}

struct BuiltNodeBinding {
    id: String,
    taffy_id: NodeId,
    focusable: bool,
    som_badge_id: u32,
    children_indices: Vec<usize>,
}

fn validate_node(node: &UiNodeSpec, seen: &mut BTreeSet<String>) -> Result<(), UiError> {
    if node.id.trim().is_empty() {
        return Err(UiError::EmptyNodeId);
    }
    if !seen.insert(node.id.clone()) {
        return Err(UiError::DuplicateNodeId(node.id.clone()));
    }
    validate_style(&node.id, &node.style)?;
    for child in &node.children {
        validate_node(child, seen)?;
    }
    Ok(())
}

fn validate_dimension(node_id: &str, field: &str, dim: UiDimension) -> Result<(), UiError> {
    match dim {
        UiDimension::Auto => Ok(()),
        UiDimension::Px(v) | UiDimension::Percent(v) => {
            if !v.is_finite() || v < 0.0 {
                return Err(UiError::InvalidStyle {
                    node_id: node_id.to_owned(),
                    reason: format!("{field} must be finite and >= 0"),
                });
            }
            Ok(())
        }
    }
}

fn validate_non_neg_finite(node_id: &str, field: &str, val: f32) -> Result<(), UiError> {
    if !val.is_finite() || val < 0.0 {
        return Err(UiError::InvalidStyle {
            node_id: node_id.to_owned(),
            reason: format!("{field} must be finite and >= 0"),
        });
    }
    Ok(())
}

fn validate_edges(node_id: &str, field: &str, edges: UiEdges, allow_negative: bool) -> Result<(), UiError> {
    for (side, val) in [
        ("left", edges.left),
        ("right", edges.right),
        ("top", edges.top),
        ("bottom", edges.bottom),
    ] {
        if !val.is_finite() || (!allow_negative && val < 0.0) {
            return Err(UiError::InvalidStyle {
                node_id: node_id.to_owned(),
                reason: format!("{field}.{side} is invalid ({val})"),
            });
        }
    }
    Ok(())
}

fn validate_style(node_id: &str, style: &UiStyleSpec) -> Result<(), UiError> {
    validate_dimension(node_id, "width", style.width)?;
    validate_dimension(node_id, "height", style.height)?;
    validate_dimension(node_id, "min_width", style.min_width)?;
    validate_dimension(node_id, "min_height", style.min_height)?;
    validate_dimension(node_id, "max_width", style.max_width)?;
    validate_dimension(node_id, "max_height", style.max_height)?;
    validate_edges(node_id, "padding", style.padding, false)?;
    validate_edges(node_id, "margin", style.margin, true)?;
    validate_non_neg_finite(node_id, "gap_x", style.gap_x)?;
    validate_non_neg_finite(node_id, "gap_y", style.gap_y)?;
    validate_non_neg_finite(node_id, "flex_grow", style.flex_grow)?;
    validate_non_neg_finite(node_id, "flex_shrink", style.flex_shrink)?;
    if matches!(style.grid_cols, Some(0)) {
        return Err(UiError::InvalidStyle {
            node_id: node_id.to_owned(),
            reason: "grid_cols must be >= 1 when specified".to_owned(),
        });
    }
    if matches!(style.grid_rows, Some(0)) {
        return Err(UiError::InvalidStyle {
            node_id: node_id.to_owned(),
            reason: "grid_rows must be >= 1 when specified".to_owned(),
        });
    }
    Ok(())
}

fn to_taffy_dimension(dim: UiDimension) -> Dimension {
    match dim {
        UiDimension::Auto => Dimension::auto(),
        UiDimension::Px(v) => Dimension::length(v),
        UiDimension::Percent(p) => Dimension::percent(p / 100.0),
    }
}

fn to_taffy_lpa(dim: UiDimension) -> LengthPercentageAuto {
    match dim {
        UiDimension::Auto => LengthPercentageAuto::auto(),
        UiDimension::Px(v) => LengthPercentageAuto::length(v),
        UiDimension::Percent(p) => LengthPercentageAuto::percent(p / 100.0),
    }
}

fn to_taffy_style(spec: &UiStyleSpec) -> Style {
    let display = match spec.display {
        UiDisplay::None => Display::None,
        UiDisplay::Block => Display::Block,
        UiDisplay::Grid => Display::Grid,
        UiDisplay::Flex => {
            if spec.grid_cols.is_some() || spec.grid_rows.is_some() {
                Display::Grid
            } else {
                Display::Flex
            }
        }
    };

    let flex_direction = match spec.flex_direction {
        UiFlexDirection::Row => FlexDirection::Row,
        UiFlexDirection::Column => FlexDirection::Column,
    };

    let justify_content = match spec.justify {
        UiJustifyContent::Start => JustifyContent::FLEX_START,
        UiJustifyContent::End => JustifyContent::FLEX_END,
        UiJustifyContent::Center => JustifyContent::CENTER,
        UiJustifyContent::SpaceBetween => JustifyContent::SPACE_BETWEEN,
        UiJustifyContent::SpaceAround => JustifyContent::SPACE_AROUND,
        UiJustifyContent::SpaceEvenly => JustifyContent::SPACE_EVENLY,
        UiJustifyContent::Stretch => JustifyContent::STRETCH,
    };

    let align_items = match spec.align {
        UiAlignItems::Start => AlignItems::FLEX_START,
        UiAlignItems::End => AlignItems::FLEX_END,
        UiAlignItems::Center => AlignItems::CENTER,
        UiAlignItems::Stretch => AlignItems::STRETCH,
        UiAlignItems::Baseline => AlignItems::BASELINE,
    };

    let grid_template_columns = match spec.grid_cols {
        Some(cols) if display == Display::Grid => evenly_sized_tracks(cols),
        _ => Vec::new(),
    };
    let grid_template_rows = match spec.grid_rows {
        Some(rows) if display == Display::Grid => evenly_sized_tracks(rows),
        _ => Vec::new(),
    };

    Style {
        display,
        size: Size {
            width: to_taffy_dimension(spec.width),
            height: to_taffy_dimension(spec.height),
        },
        min_size: Size {
            width: to_taffy_lpa(spec.min_width),
            height: to_taffy_lpa(spec.min_height),
        },
        max_size: Size {
            width: to_taffy_lpa(spec.max_width),
            height: to_taffy_lpa(spec.max_height),
        },
        padding: Rect {
            left: LengthPercentage::length(spec.padding.left),
            right: LengthPercentage::length(spec.padding.right),
            top: LengthPercentage::length(spec.padding.top),
            bottom: LengthPercentage::length(spec.padding.bottom),
        },
        margin: Rect {
            left: LengthPercentageAuto::length(spec.margin.left),
            right: LengthPercentageAuto::length(spec.margin.right),
            top: LengthPercentageAuto::length(spec.margin.top),
            bottom: LengthPercentageAuto::length(spec.margin.bottom),
        },
        gap: Size {
            width: LengthPercentage::length(spec.gap_x),
            height: LengthPercentage::length(spec.gap_y),
        },
        flex_direction,
        flex_grow: spec.flex_grow,
        flex_shrink: spec.flex_shrink,
        justify_content,
        align_items,
        grid_template_columns,
        grid_template_rows,
        ..Style::default()
    }
}

fn build_taffy_subtree(
    tree: &mut TaffyTree<Size<f32>>,
    node: &UiNodeSpec,
    bindings: &mut Vec<BuiltNodeBinding>,
    next_auto_badge: &mut u32,
) -> Result<NodeId, UiError> {
    let my_index = bindings.len();
    let badge_id = if node.som_badge_id != 0 {
        node.som_badge_id
    } else {
        let assigned = *next_auto_badge;
        *next_auto_badge = next_auto_badge.saturating_add(1);
        assigned
    };

    // Reserve slot before recursing so index 0 is always the root and pre-order is preserved.
    bindings.push(BuiltNodeBinding {
        id: node.id.clone(),
        taffy_id: NodeId::from(0_u64),
        focusable: node.focusable,
        som_badge_id: badge_id,
        children_indices: Vec::with_capacity(node.children.len()),
    });

    let mut child_taffy_ids = Vec::with_capacity(node.children.len());
    let mut child_binding_indices = Vec::with_capacity(node.children.len());
    for child in &node.children {
        let child_idx = bindings.len();
        let child_taffy_id = build_taffy_subtree(tree, child, bindings, next_auto_badge)?;
        child_taffy_ids.push(child_taffy_id);
        child_binding_indices.push(child_idx);
    }

    let style = to_taffy_style(&node.style);
    let taffy_id = if child_taffy_ids.is_empty() {
        let intrinsic = match node.text.as_deref() {
            Some(text) if !text.is_empty() => Size {
                width: measure_text_width_px(text, node.font_size_px) as f32,
                height: f32::from(node.font_size_px.max(1)),
            },
            _ => Size::ZERO,
        };
        tree.new_leaf_with_context(style, intrinsic)
            .map_err(|e| UiError::Taffy(e.to_string()))?
    } else {
        tree.new_with_children(style, &child_taffy_ids)
            .map_err(|e| UiError::Taffy(e.to_string()))?
    };

    bindings[my_index].taffy_id = taffy_id;
    bindings[my_index].children_indices = child_binding_indices;
    Ok(taffy_id)
}

fn extract_resolved_rects(
    tree: &TaffyTree<Size<f32>>,
    bindings: &[BuiltNodeBinding],
    binding_idx: usize,
    parent_abs_x: f32,
    parent_abs_y: f32,
    out: &mut BTreeMap<String, ComputedUiRect>,
) -> Result<(), UiError> {
    let binding = &bindings[binding_idx];
    let layout = tree
        .layout(binding.taffy_id)
        .map_err(|e| UiError::Taffy(e.to_string()))?;

    let local_x = DetMath::canonicalize_f32(layout.location.x);
    let local_y = DetMath::canonicalize_f32(layout.location.y);
    let abs_x = DetMath::canonicalize_f32(parent_abs_x + local_x);
    let abs_y = DetMath::canonicalize_f32(parent_abs_y + local_y);
    let width = DetMath::canonicalize_f32(layout.size.width);
    let height = DetMath::canonicalize_f32(layout.size.height);
    let pad_h = layout.padding.left + layout.padding.right;
    let pad_v = layout.padding.top + layout.padding.bottom;
    let content_width = DetMath::canonicalize_f32((width - pad_h).max(0.0));
    let content_height = DetMath::canonicalize_f32((height - pad_v).max(0.0));

    out.insert(
        binding.id.clone(),
        ComputedUiRect {
            x: abs_x,
            y: abs_y,
            local_x,
            local_y,
            width,
            height,
            content_width,
            content_height,
            focusable: binding.focusable,
            som_badge_id: binding.som_badge_id,
        },
    );

    for &child_idx in &binding.children_indices {
        extract_resolved_rects(tree, bindings, child_idx, abs_x, abs_y, out)?;
    }
    Ok(())
}

fn compute_layout_digest(
    viewport_w: f32,
    viewport_h: f32,
    rects: &BTreeMap<String, ComputedUiRect>,
) -> [u8; 32] {
    let mut hasher = blake3::Hasher::new();
    hasher.update(b"NOMOS_UI_LAYOUT_V1");
    hasher.update(&viewport_w.to_le_bytes());
    hasher.update(&viewport_h.to_le_bytes());
    hasher.update(&(rects.len() as u64).to_le_bytes());
    for (id, r) in rects {
        hasher.update(&(id.len() as u64).to_le_bytes());
        hasher.update(id.as_bytes());
        hasher.update(&r.x.to_le_bytes());
        hasher.update(&r.y.to_le_bytes());
        hasher.update(&r.local_x.to_le_bytes());
        hasher.update(&r.local_y.to_le_bytes());
        hasher.update(&r.width.to_le_bytes());
        hasher.update(&r.height.to_le_bytes());
        hasher.update(&r.content_width.to_le_bytes());
        hasher.update(&r.content_height.to_le_bytes());
        hasher.update(&[u8::from(r.focusable)]);
        hasher.update(&r.som_badge_id.to_le_bytes());
    }
    *hasher.finalize().as_bytes()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ui_ron_parse_and_taffy_flexbox_and_grid_layout_solve() {
        let ron_src = r#"
UiDocument(
    schema_version: 1,
    title: "清河寨：1122 战术 HUD",
    root: UiNodeSpec(
        id: "hud_root",
        style: UiStyleSpec(
            display: Flex,
            width: Px(1280.0),
            height: Px(720.0),
            padding: UiEdges(left: 20.0, right: 20.0, top: 20.0, bottom: 20.0),
            gap_y: 16.0,
            flex_direction: Column,
            justify: SpaceBetween,
        ),
        children: [
            UiNodeSpec(
                id: "top_bar",
                style: UiStyleSpec(
                    display: Flex,
                    width: Percent(100.0),
                    height: Px(64.0),
                    gap_x: 12.0,
                    flex_direction: Row,
                    justify: SpaceBetween,
                    align: Center,
                ),
                children: [
                    UiNodeSpec(
                        id: "mission_title",
                        som_badge_id: 10,
                        text: Some("清河寨：1122"),
                        font_size_px: 20,
                        style: UiStyleSpec(width: Px(240.0), height: Px(40.0)),
                    ),
                    UiNodeSpec(
                        id: "alert_status",
                        som_badge_id: 11,
                        text: Some("警戒"),
                        font_size_px: 18,
                        style: UiStyleSpec(width: Px(120.0), height: Px(40.0)),
                    ),
                ],
            ),
            UiNodeSpec(
                id: "inventory_grid",
                style: UiStyleSpec(
                    display: Grid,
                    width: Px(620.0),
                    height: Px(100.0),
                    gap_x: 10.0,
                    grid_cols: Some(3),
                ),
                children: [
                    UiNodeSpec(
                        id: "slot_ammo",
                        som_badge_id: 21,
                        text: Some("弹药"),
                        font_size_px: 16,
                        focusable: true,
                        style: UiStyleSpec(height: Px(100.0)),
                    ),
                    UiNodeSpec(
                        id: "slot_smoke",
                        som_badge_id: 22,
                        text: Some("烟幕"),
                        font_size_px: 16,
                        focusable: true,
                        style: UiStyleSpec(height: Px(100.0)),
                    ),
                    UiNodeSpec(
                        id: "slot_dagger",
                        som_badge_id: 23,
                        text: Some("匕首"),
                        font_size_px: 16,
                        focusable: true,
                        style: UiStyleSpec(height: Px(100.0)),
                    ),
                ],
            ),
        ],
    ),
)
"#;

        let doc = UiDocument::from_ron_str(ron_src).expect("valid .ui.ron");
        let roundtrip = UiDocument::from_ron_str(&doc.to_ron_pretty().unwrap()).unwrap();
        assert_eq!(doc, roundtrip);

        let layout_a = UiLayoutEngine::compute_layout(&doc, 1280.0, 720.0).unwrap();
        let layout_b = UiLayoutEngine::compute_layout(&doc, 1280.0, 720.0).unwrap();
        assert_eq!(layout_a, layout_b);
        assert_eq!(layout_a.layout_blake3, layout_b.layout_blake3);

        // Root & top bar Flexbox checks (padding = 20px, inner width = 1240px)
        let top_bar = layout_a.rects.get("top_bar").unwrap();
        assert_eq!(top_bar.x, 20.0);
        assert_eq!(top_bar.y, 20.0);
        assert_eq!(top_bar.width, 1240.0);
        assert_eq!(top_bar.height, 64.0);

        // SpaceBetween + Center vertically inside 64px top bar -> y = 20 + (64-40)/2 = 32
        let title = layout_a.rects.get("mission_title").unwrap();
        let alert = layout_a.rects.get("alert_status").unwrap();
        assert_eq!(title.x, 20.0);
        assert_eq!(title.y, 32.0);
        assert_eq!(alert.x, 20.0 + 1240.0 - 120.0);
        assert_eq!(alert.y, 32.0);

        // CSS Grid: width=620px, 3 equal 1fr columns with gap_x=10px -> (620 - 20) / 3 = 200px each!
        let s0 = layout_a.rects.get("slot_ammo").unwrap();
        let s1 = layout_a.rects.get("slot_smoke").unwrap();
        let s2 = layout_a.rects.get("slot_dagger").unwrap();
        assert_eq!(s0.width, 200.0);
        assert_eq!(s1.width, 200.0);
        assert_eq!(s2.width, 200.0);
        assert_eq!(s0.x, 20.0);
        assert_eq!(s1.x, 230.0);
        assert_eq!(s2.x, 440.0);
        // Bottom aligned via root SpaceBetween: 720 - 20 (bottom pad) - 100 (grid height) = 600
        assert_eq!(s0.y, 600.0);
        assert_eq!(s1.y, 600.0);
        assert_eq!(s2.y, 600.0);
    }

    #[test]
    fn duplicate_node_ids_and_invalid_viewport_are_rejected() {
        let mut root = UiNodeSpec::new("root");
        root.children.push(UiNodeSpec::new("dup"));
        root.children.push(UiNodeSpec::new("dup"));
        let doc = UiDocument {
            schema_version: UI_DOCUMENT_SCHEMA_VERSION,
            title: "bad".to_owned(),
            root,
        };
        assert_eq!(
            UiLayoutEngine::compute_layout(&doc, 800.0, 600.0),
            Err(UiError::DuplicateNodeId("dup".to_owned()))
        );

        let ok_doc = UiDocument {
            schema_version: UI_DOCUMENT_SCHEMA_VERSION,
            title: "ok".to_owned(),
            root: UiNodeSpec::new("root"),
        };
        assert!(matches!(
            UiLayoutEngine::compute_layout(&ok_doc, 0.0, 600.0),
            Err(UiError::InvalidViewport { .. })
        ));
    }
}
