//! 4-in-1 `3D-SoM` `inspect_scene` diagnostic panel generator & Spatial Hypergraph JSON writer.
//!
//! Renders four aligned diagnostic views plus a `2×2` composite contact sheet and deterministic
//! Spatial Hypergraph JSON:
//! 1. `ortho_topdown_grid.png`: roof-off orthographic metric grid (`2 m`), compass rose (`N -Z`),
//!    oriented entity footprints, `-Z` forward arrows, and `[#ID]` badges.
//! 2. `perspective_som_badge.png`: live `nomos_rhi` perspective render (or dark wireframe fallback)
//!    with exact camera-relative projected `[#ID]` Set-of-Mark badges.
//! 3. `anomaly_heatmap.png`: orthographic top-down diagnostic map color-coding clean entities in
//!    cool slate, `CollisionPenetrationRed` in red, `FloatingGapOrange` in orange, and
//!    `BlockedWalkwayPurple` in purple with legend and `[#ID]` badges.
//! 4. `side_elevation_ruler.png`: orthographic side elevation (`X` vs `Y`) with `1 m` height ruler
//!    (`0m..8m+`), ground baseline, entity silhouettes, and `[#ID]` tags.
//! 5. `som_4in1_panel.png`: `(panel_width * 2) × (panel_height * 2)` stitched 2×2 composite.
//! 6. `spatial_hypergraph.json`: deterministic Spatial Hypergraph JSON payload.

use std::fmt::Write as _;
use std::fs;
use std::path::Path;

use nomos_core::{math::DetMath, Tick, WorldPos, MICROMETERS_PER_METER};
use nomos_rhi::RenderedFrame;
use nomos_ui::UiSomDiagnostic;
use nomos_world_ir::{rotate_xz_um_by_yaw, ResolvedSceneLockfile};

use crate::anomaly::{analyze_scene_report, AnalyzedEntity, SceneSpatialReport, SpatialAnalysisConfig};
use crate::canvas::{PixelRect, Rgba8, RgbaCanvas};
use crate::raycast::project_world_pos_to_pixel;
use crate::ui_som::{inspect_ui, UiWidgetProbe};
use crate::{InspectSceneBundle, McpError, SpatialAnomalyKind};

/// Perspective camera configuration matching `nomos_rhi::SceneRenderSnapshot::from_resolved_scene`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SomCameraParams {
    pub camera_origin: WorldPos,
    pub camera_target: WorldPos,
    pub fov_y_rad: f32,
}

impl Default for SomCameraParams {
    fn default() -> Self {
        Self {
            camera_origin: WorldPos::from_micrometers(
                18 * MICROMETERS_PER_METER,
                14 * MICROMETERS_PER_METER,
                14 * MICROMETERS_PER_METER,
            ),
            camera_target: WorldPos::from_micrometers(
                0,
                2 * MICROMETERS_PER_METER,
                -12 * MICROMETERS_PER_METER,
            ),
            fov_y_rad: 0.85,
        }
    }
}

const TITLE_BAR_H: i32 = 24;
const BG_BLUEPRINT: Rgba8 = Rgba8::rgb(17, 23, 34);
const TITLE_BG: Rgba8 = Rgba8::rgba(25, 35, 52, 235);
const TITLE_BORDER: Rgba8 = Rgba8::rgb(58, 78, 108);
const TITLE_TEXT: Rgba8 = Rgba8::rgb(232, 240, 250);
const GRID_MINOR: Rgba8 = Rgba8::rgb(31, 43, 60);
const GRID_MAJOR: Rgba8 = Rgba8::rgb(48, 66, 92);

const COL_ANOMALY_RED: Rgba8 = Rgba8::rgb(230, 57, 70);
const COL_ANOMALY_ORANGE: Rgba8 = Rgba8::rgb(247, 127, 0);
const COL_ANOMALY_PURPLE: Rgba8 = Rgba8::rgb(155, 93, 229);
const COL_SLATE_OK_FILL: Rgba8 = Rgba8::rgba(66, 88, 118, 185);
const COL_SLATE_OK_BORDER: Rgba8 = Rgba8::rgb(122, 152, 188);

/// Generates the full 4-in-1 `3D-SoM` diagnostic image bundle + `spatial_hypergraph.json`.
pub fn inspect_scene(
    lockfile: &ResolvedSceneLockfile,
    captured_at_tick: Tick,
    out_dir: &Path,
    panel_width: u32,
    panel_height: u32,
    perspective_frame: Option<&RenderedFrame>,
) -> Result<InspectSceneBundle, McpError> {
    inspect_scene_with_options(
        lockfile,
        captured_at_tick,
        out_dir,
        panel_width,
        panel_height,
        perspective_frame,
        &SpatialAnalysisConfig::default(),
        &SomCameraParams::default(),
        &[],
    )
}

/// Generates the 4-in-1 `3D-SoM` diagnostic bundle with custom spatial thresholds, camera, and
/// optional [`UiWidgetProbe`] inputs.
#[allow(clippy::too_many_arguments)]
pub fn inspect_scene_with_options(
    lockfile: &ResolvedSceneLockfile,
    captured_at_tick: Tick,
    out_dir: &Path,
    panel_width: u32,
    panel_height: u32,
    perspective_frame: Option<&RenderedFrame>,
    analysis_config: &SpatialAnalysisConfig,
    camera: &SomCameraParams,
    ui_probes: &[UiWidgetProbe],
) -> Result<InspectSceneBundle, McpError> {
    if panel_width < 128 || panel_height < 96 {
        return Err(McpError::InvalidCanvasDimensions {
            width: panel_width,
            height: panel_height,
        });
    }
    fs::create_dir_all(out_dir).map_err(|e| McpError::Io(e.to_string()))?;

    let report = analyze_scene_report(lockfile, analysis_config);
    let ui_diagnostics = inspect_ui(ui_probes);

    // Render all 4 individual panels at (panel_width x panel_height).
    let panel_ortho = render_ortho_topdown_panel(&report, panel_width, panel_height);
    let panel_persp =
        render_perspective_som_panel(&report, panel_width, panel_height, camera, perspective_frame)?;
    let panel_heat = render_anomaly_heatmap_panel(&report, analysis_config, panel_width, panel_height);
    let panel_elev = render_side_elevation_panel(&report, panel_width, panel_height);

    // Stitch crisp 2x2 composite contact sheet: (panel_width * 2) x (panel_height * 2).
    let comp_w = panel_width
        .checked_mul(2)
        .ok_or(McpError::InvalidCanvasDimensions {
            width: panel_width,
            height: panel_height,
        })?;
    let comp_h = panel_height
        .checked_mul(2)
        .ok_or(McpError::InvalidCanvasDimensions {
            width: panel_width,
            height: panel_height,
        })?;
    let mut composite = RgbaCanvas::new(comp_w, comp_h, BG_BLUEPRINT);
    composite.blit(&panel_ortho, 0, 0);
    composite.blit(&panel_persp, panel_width as i32, 0);
    composite.blit(&panel_heat, 0, panel_height as i32);
    composite.blit(&panel_elev, panel_width as i32, panel_height as i32);
    // Crisp 2px quadrant dividers.
    let divider = Rgba8::rgb(78, 102, 136);
    composite.fill_rect((panel_width as i32) - 1, 0, 2, comp_h as i32, divider);
    composite.fill_rect(0, (panel_height as i32) - 1, comp_w as i32, 2, divider);

    let ortho_path = out_dir.join("ortho_topdown_grid.png");
    let persp_path = out_dir.join("perspective_som_badge.png");
    let heat_path = out_dir.join("anomaly_heatmap.png");
    let elev_path = out_dir.join("side_elevation_ruler.png");
    let comp_path = out_dir.join("som_4in1_panel.png");
    let json_path = out_dir.join("spatial_hypergraph.json");

    panel_ortho.write_png(&ortho_path)?;
    panel_persp.write_png(&persp_path)?;
    panel_heat.write_png(&heat_path)?;
    panel_elev.write_png(&elev_path)?;
    composite.write_png(&comp_path)?;

    let ortho_str = ortho_path.to_string_lossy().into_owned();
    let persp_str = persp_path.to_string_lossy().into_owned();
    let heat_str = heat_path.to_string_lossy().into_owned();
    let elev_str = elev_path.to_string_lossy().into_owned();
    let comp_str = comp_path.to_string_lossy().into_owned();
    let json_str = json_path.to_string_lossy().into_owned();

    let hypergraph_json = serialize_spatial_hypergraph_json(
        lockfile,
        captured_at_tick,
        &report,
        &ui_diagnostics,
        &[&ortho_str, &persp_str, &heat_str, &elev_str, &comp_str],
    );
    fs::write(&json_path, hypergraph_json).map_err(|e| McpError::Io(e.to_string()))?;

    let spatial_hypergraph = report
        .entities
        .iter()
        .map(AnalyzedEntity::to_som_node)
        .collect();

    Ok(InspectSceneBundle {
        captured_at_tick,
        ortho_topdown_grid_image_path: ortho_str,
        perspective_som_badge_image_path: persp_str,
        anomaly_heatmap_image_path: heat_str,
        side_elevation_ruler_image_path: elev_str,
        som_4in1_composite_image_path: comp_str,
        spatial_hypergraph_json_path: json_str,
        spatial_hypergraph,
        ui_diagnostics,
    })
}

/// Shared metric XZ viewport mapping for Panels 1 & 3 (1:1 aspect ratio, `-Z` up, `+X` right).
#[derive(Clone, Copy)]
struct OrthoXzViewport {
    min_x_m: f64,
    max_x_m: f64,
    min_z_m: f64,
    max_z_m: f64,
    plot_left: i32,
    plot_top: i32,
    plot_w: i32,
    plot_h: i32,
    px_per_m: f64,
    origin_px_x: f64,
    origin_px_y: f64,
}

impl OrthoXzViewport {
    fn fit_entities(entities: &[AnalyzedEntity], width: u32, height: u32) -> Self {
        let mut min_x = -12.0_f64;
        let mut max_x = 12.0_f64;
        let mut min_z = -24.0_f64;
        let mut max_z = 4.0_f64;

        if !entities.is_empty() {
            min_x = f64::INFINITY;
            max_x = f64::NEG_INFINITY;
            min_z = f64::INFINITY;
            max_z = f64::NEG_INFINITY;
            for ent in entities {
                min_x = min_x.min((ent.world_aabb.min_um[0] as f64) / 1_000_000.0);
                max_x = max_x.max((ent.world_aabb.max_um[0] as f64) / 1_000_000.0);
                min_z = min_z.min((ent.world_aabb.min_um[2] as f64) / 1_000_000.0);
                max_z = max_z.max((ent.world_aabb.max_um[2] as f64) / 1_000_000.0);
            }
            // Add comfortable metric padding & snap outward to 2m boundaries.
            min_x = DetMath::floor_f64((min_x - 3.0) / 2.0) * 2.0;
            max_x = DetMath::ceil_f64((max_x + 3.0) / 2.0) * 2.0;
            min_z = DetMath::floor_f64((min_z - 3.0) / 2.0) * 2.0;
            max_z = DetMath::ceil_f64((max_z + 3.0) / 2.0) * 2.0;
        }

        let plot_left = 36;
        let plot_top = TITLE_BAR_H + 8;
        let plot_right = (width as i32) - 12;
        let plot_bottom = (height as i32) - 22;
        let plot_w = (plot_right - plot_left).max(32);
        let plot_h = (plot_bottom - plot_top).max(32);

        let span_x = (max_x - min_x).max(4.0);
        let span_z = (max_z - min_z).max(4.0);
        let px_per_m = (f64::from(plot_w) / span_x).min(f64::from(plot_h) / span_z);

        let used_w = span_x * px_per_m;
        let used_h = span_z * px_per_m;
        let pad_x = (f64::from(plot_w) - used_w) * 0.5;
        let pad_y = (f64::from(plot_h) - used_h) * 0.5;

        // World +X maps right (+px), World +Z maps down (+py), World -Z (North) maps up (-py).
        let origin_px_x = f64::from(plot_left) + pad_x - min_x * px_per_m;
        let origin_px_y = f64::from(plot_top) + pad_y - min_z * px_per_m;

        Self {
            min_x_m: min_x,
            max_x_m: max_x,
            min_z_m: min_z,
            max_z_m: max_z,
            plot_left,
            plot_top,
            plot_w,
            plot_h,
            px_per_m,
            origin_px_x,
            origin_px_y,
        }
    }

    #[inline]
    fn world_m_to_px(&self, x_m: f64, z_m: f64) -> (i32, i32) {
        let px = DetMath::round_f64(self.origin_px_x + x_m * self.px_per_m) as i32;
        let py = DetMath::round_f64(self.origin_px_y + z_m * self.px_per_m) as i32;
        (px, py)
    }

    #[inline]
    fn world_um_to_px(&self, x_um: i128, z_um: i128) -> (i32, i32) {
        self.world_m_to_px((x_um as f64) / 1_000_000.0, (z_um as f64) / 1_000_000.0)
    }
}

fn draw_title_bar(canvas: &mut RgbaCanvas, title: &str) {
    canvas.fill_rect(0, 0, canvas.width as i32, TITLE_BAR_H, TITLE_BG);
    canvas.fill_rect(0, TITLE_BAR_H - 1, canvas.width as i32, 1, TITLE_BORDER);
    canvas.draw_text(8, 8, title, 1, TITLE_TEXT);
}

fn draw_ortho_metric_grid(canvas: &mut RgbaCanvas, vp: &OrthoXzViewport) {
    let right = vp.plot_left + vp.plot_w;
    let bottom = vp.plot_top + vp.plot_h;
    canvas.stroke_rect(vp.plot_left, vp.plot_top, vp.plot_w, vp.plot_h, 1, GRID_MAJOR);

    // 2m metric vertical lines (X)
    let x_start = ((DetMath::floor_f64(vp.min_x_m / 2.0) as i32) - 4) * 2;
    let x_end = ((DetMath::ceil_f64(vp.max_x_m / 2.0) as i32) + 4) * 2;
    for xm in (x_start..=x_end).step_by(2) {
        let (px, _) = vp.world_m_to_px(f64::from(xm), 0.0);
        if px <= vp.plot_left || px >= right {
            continue;
        }
        let col = if xm == 0 {
            Rgba8::rgb(96, 56, 62)
        } else if xm % 10 == 0 {
            GRID_MAJOR
        } else {
            GRID_MINOR
        };
        canvas.draw_line(px, vp.plot_top + 1, px, bottom - 1, col);
        if xm % 4 == 0 {
            let label = format!("{xm}");
            let (tw, _) = RgbaCanvas::measure_text(&label, 1);
            if px + tw / 2 < right - 28 {
                canvas.draw_text(px - tw / 2, bottom + 5, &label, 1, Rgba8::rgb(148, 170, 198));
            }
        }
    }

    // 2m metric horizontal lines (Z)
    let z_start = ((DetMath::floor_f64(vp.min_z_m / 2.0) as i32) - 4) * 2;
    let z_end = ((DetMath::ceil_f64(vp.max_z_m / 2.0) as i32) + 4) * 2;
    for zm in (z_start..=z_end).step_by(2) {
        let (_, py) = vp.world_m_to_px(0.0, f64::from(zm));
        if py <= vp.plot_top || py >= bottom {
            continue;
        }
        let col = if zm == 0 {
            Rgba8::rgb(54, 78, 114)
        } else if zm % 10 == 0 {
            GRID_MAJOR
        } else {
            GRID_MINOR
        };
        canvas.draw_line(vp.plot_left + 1, py, right - 1, py, col);
        if zm % 4 == 0 && py >= vp.plot_top + 14 {
            let label = format!("{zm}");
            let (tw, _) = RgbaCanvas::measure_text(&label, 1);
            canvas.draw_text(
                vp.plot_left - tw - 4,
                py - 3,
                &label,
                1,
                Rgba8::rgb(148, 170, 198),
            );
        }
    }

    canvas.draw_text(right - 24, bottom + 5, "X(m)", 1, Rgba8::rgb(168, 192, 222));
    canvas.draw_text(4, vp.plot_top + 1, "Z(m)", 1, Rgba8::rgb(168, 192, 222));
}

fn entity_semantic_palette(ent: &AnalyzedEntity) -> (Rgba8, Rgba8) {
    let uri = ent.prefab_uri.as_str();
    if !ent.has_collider {
        // Non-solid fixture / lantern / emitter
        (Rgba8::rgba(242, 201, 76, 210), Rgba8::rgb(255, 232, 138))
    } else if ent.is_actor {
        if uri.contains("scout") || uri.contains("player") || uri.contains("vanguard") {
            (Rgba8::rgba(42, 184, 158, 225), Rgba8::rgb(122, 245, 222))
        } else {
            (Rgba8::rgba(216, 74, 74, 225), Rgba8::rgb(255, 146, 146))
        }
    } else {
        let height_um = ent.world_aabb.max_um[1] - ent.world_aabb.min_um[1];
        if height_um >= 2_500_000 {
            // Architecture (gatehouse, watchtower, walls)
            (Rgba8::rgba(126, 98, 68, 185), Rgba8::rgb(206, 172, 128))
        } else {
            // Solid crates / props
            (Rgba8::rgba(194, 138, 64, 205), Rgba8::rgb(242, 198, 124))
        }
    }
}

fn entity_anomaly_palette(anomalies: &[SpatialAnomalyKind]) -> (Rgba8, Rgba8) {
    if anomalies.contains(&SpatialAnomalyKind::CollisionPenetrationRed) {
        (COL_ANOMALY_RED.with_alpha(205), Rgba8::rgb(255, 168, 176))
    } else if anomalies.contains(&SpatialAnomalyKind::FloatingGapOrange) {
        (COL_ANOMALY_ORANGE.with_alpha(205), Rgba8::rgb(255, 214, 132))
    } else if anomalies.contains(&SpatialAnomalyKind::BlockedWalkwayPurple) {
        (COL_ANOMALY_PURPLE.with_alpha(205), Rgba8::rgb(226, 184, 255))
    } else {
        (COL_SLATE_OK_FILL, COL_SLATE_OK_BORDER)
    }
}

/// Deterministic greedy badge placer preventing `[#ID]` label overlaps on stacked/nearby entities.
fn place_badge_avoiding_overlaps(
    anchor_x: i32,
    anchor_y: i32,
    w: i32,
    h: i32,
    bounds: PixelRect,
    placed: &mut Vec<PixelRect>,
) -> PixelRect {
    const OFFSETS: [(i32, i32); 15] = [
        (0, 0),
        (0, -18),
        (0, 18),
        (30, 0),
        (-30, 0),
        (26, -18),
        (-26, -18),
        (26, 18),
        (-26, 18),
        (0, -34),
        (0, 34),
        (46, -14),
        (-46, -14),
        (46, 14),
        (-46, 14),
    ];

    let clamp_rect = |dx: i32, dy: i32| -> PixelRect {
        let rx = (anchor_x + dx - w / 2)
            .clamp(bounds.x + 2, (bounds.x + bounds.w - w - 2).max(bounds.x + 2));
        let ry = (anchor_y + dy - h / 2)
            .clamp(bounds.y + 2, (bounds.y + bounds.h - h - 2).max(bounds.y + 2));
        PixelRect::new(rx, ry, w, h)
    };

    for (dx, dy) in OFFSETS {
        let cand = clamp_rect(dx, dy);
        if !placed.iter().any(|p| p.intersects_padded(cand, 2)) {
            placed.push(cand);
            return cand;
        }
    }
    let fallback = clamp_rect(0, -24);
    placed.push(fallback);
    fallback
}

#[derive(Clone, Copy)]
struct BadgeStyle {
    bg: Rgba8,
    border: Rgba8,
    fg: Rgba8,
}

fn draw_badge_with_leader(
    canvas: &mut RgbaCanvas,
    anchor: (i32, i32),
    label: &str,
    style: BadgeStyle,
    bounds: PixelRect,
    placed: &mut Vec<PixelRect>,
) {
    let (anchor_x, anchor_y) = anchor;
    let (bw, bh) = RgbaCanvas::measure_badge_pill(label, 1);
    let rect = place_badge_avoiding_overlaps(anchor_x, anchor_y, bw, bh, bounds, placed);
    let cx = rect.x + rect.w / 2;
    let cy = rect.y + rect.h / 2;
    if (cx - anchor_x).abs() > bw / 2 || (cy - anchor_y).abs() > bh / 2 {
        canvas.draw_line(anchor_x, anchor_y, cx, cy, style.border.with_alpha(200));
        canvas.fill_circle(anchor_x, anchor_y, 2, style.border);
    }
    canvas.draw_badge_pill(rect, label, 1, style.bg, style.border, style.fg);
}

/// Panel 1: Roof-off orthographic top-down metric grid (`2m`) + compass + `-Z` facing arrows + `[#ID]`.
fn render_ortho_topdown_panel(report: &SceneSpatialReport, width: u32, height: u32) -> RgbaCanvas {
    let mut canvas = RgbaCanvas::new(width, height, BG_BLUEPRINT);
    let vp = OrthoXzViewport::fit_entities(&report.entities, width, height);
    draw_ortho_metric_grid(&mut canvas, &vp);

    // Draw entities sorted by top elevation ascending so stacked items appear on top.
    let mut order: Vec<usize> = (0..report.entities.len()).collect();
    order.sort_by(|&a, &b| {
        report.entities[a]
            .world_aabb
            .max_um[1]
            .cmp(&report.entities[b].world_aabb.max_um[1])
            .then_with(|| report.entities[a].som_badge_id.cmp(&report.entities[b].som_badge_id))
    });

    for &idx in &order {
        let ent = &report.entities[idx];
        let (fill, border) = entity_semantic_palette(ent);
        let quad = [
            vp.world_um_to_px(ent.oriented_xz_corners_um[0][0], ent.oriented_xz_corners_um[0][1]),
            vp.world_um_to_px(ent.oriented_xz_corners_um[1][0], ent.oriented_xz_corners_um[1][1]),
            vp.world_um_to_px(ent.oriented_xz_corners_um[2][0], ent.oriented_xz_corners_um[2][1]),
            vp.world_um_to_px(ent.oriented_xz_corners_um[3][0], ent.oriented_xz_corners_um[3][1]),
        ];
        canvas.fill_quad(quad, fill);
        canvas.stroke_quad(quad, 2, border);

        // Draw entity `-Z` forward facing arrow rotated by `yaw_micro_rad`.
        let center = ent.world_aabb.center_world_pos();
        let (cx, cy) = vp.world_um_to_px(i128::from(center.0.x), i128::from(center.0.z));
        let fwd_um = rotate_xz_um_by_yaw([0, 0, -MICROMETERS_PER_METER], ent.yaw_micro_rad);
        let arrow_len_px = (vp.px_per_m * 1.65).clamp(14.0, 28.0);
        let fx = (fwd_um[0] as f64) / 1_000_000.0;
        let fz = (fwd_um[2] as f64) / 1_000_000.0;
        let tip_x = cx + DetMath::round_f64(fx * arrow_len_px) as i32;
        let tip_y = cy + DetMath::round_f64(fz * arrow_len_px) as i32;
        canvas.draw_arrow((cx, cy), (tip_x, tip_y), 2, 6.0, Rgba8::rgb(112, 238, 255));
    }

    // Reserve compass rose area before stamping badges.
    let compass_r = 22;
    let compass_cx = (width as i32) - 46;
    let compass_cy = TITLE_BAR_H + 46;
    let mut placed = vec![PixelRect::new(
        compass_cx - compass_r - 24,
        compass_cy - compass_r - 16,
        (compass_r + 24) * 2,
        (compass_r + 16) * 2,
    )];

    let plot_bounds = PixelRect::new(vp.plot_left, vp.plot_top, vp.plot_w, vp.plot_h);
    for ent in &report.entities {
        let center = ent.world_aabb.center_world_pos();
        let (cx, cy) = vp.world_um_to_px(i128::from(center.0.x), i128::from(center.0.z));
        let (_, border) = entity_semantic_palette(ent);
        let label = format!("[#{}]", ent.som_badge_id);
        draw_badge_with_leader(
            &mut canvas,
            (cx, cy),
            &label,
            BadgeStyle {
                bg: Rgba8::rgba(11, 16, 26, 232),
                border,
                fg: Rgba8::rgb(250, 252, 255),
            },
            plot_bounds,
            &mut placed,
        );
    }

    canvas.draw_compass_rose(compass_cx, compass_cy, compass_r);

    // 2m metric scale bar at bottom-right.
    let bar_px = DetMath::round_f64(2.0 * vp.px_per_m).max(16.0) as i32;
    let bar_x = (width as i32) - bar_px - 20;
    let bar_y = (height as i32) - 34;
    canvas.fill_rect(bar_x - 4, bar_y - 12, bar_px + 8, 18, Rgba8::rgba(14, 20, 30, 210));
    canvas.fill_rect(bar_x, bar_y, bar_px, 3, Rgba8::rgb(220, 234, 250));
    canvas.draw_text(bar_x + (bar_px - 11) / 2, bar_y - 10, "2m", 1, Rgba8::rgb(220, 234, 250));

    draw_title_bar(&mut canvas, "1. ORTHO TOP-DOWN METRIC GRID (2m) | N=-Z");
    canvas
}

/// Panel 2: Clones live `RenderedFrame` (or renders a clean dark 3D wireframe fallback) and stamps
/// exact camera-relative projected `[#ID]` Set-of-Mark badges.
fn render_perspective_som_panel(
    report: &SceneSpatialReport,
    width: u32,
    height: u32,
    camera: &SomCameraParams,
    perspective_frame: Option<&RenderedFrame>,
) -> Result<RgbaCanvas, McpError> {
    let mut canvas = if let Some(frame) = perspective_frame {
        let base = RgbaCanvas::from_rgba8(frame.width, frame.height, frame.rgba8.clone())?;
        base.resize_nearest(width, height)
    } else {
        render_perspective_wireframe_fallback(report, width, height, camera)
    };

    // Project all entity centers and sort front-to-back (smallest ndc_z first) so nearer entities
    // claim ideal badge positions first.
    let mut projected: Vec<(usize, i32, i32, f32)> = Vec::new();
    for (idx, ent) in report.entities.iter().enumerate() {
        let center = ent.world_aabb.center_world_pos();
        if let Some((px, py, ndc_z)) = project_world_pos_to_pixel(
            center,
            camera.camera_origin,
            camera.camera_target,
            camera.fov_y_rad,
            width,
            height,
        ) {
            let ix = DetMath::round_f32(px) as i32;
            let iy = DetMath::round_f32(py) as i32;
            if ix >= 0 && ix < width as i32 && iy >= TITLE_BAR_H && iy < height as i32 {
                projected.push((idx, ix, iy, ndc_z));
            }
        }
    }
    projected.sort_by(|a, b| a.3.total_cmp(&b.3).then_with(|| a.0.cmp(&b.0)));

    let badge_bounds = PixelRect::new(
        2,
        TITLE_BAR_H + 2,
        (width as i32) - 4,
        (height as i32) - TITLE_BAR_H - 4,
    );
    let mut placed = Vec::new();

    for (idx, px, py, _) in projected {
        let ent = &report.entities[idx];
        let border = if ent.anomalies.is_empty() {
            Rgba8::rgb(96, 224, 255)
        } else {
            entity_anomaly_palette(&ent.anomalies).0
        };
        canvas.fill_circle(px, py, 3, Rgba8::rgba(8, 12, 18, 220));
        canvas.fill_circle(px, py, 2, border);
        let label = format!("[#{}]", ent.som_badge_id);
        draw_badge_with_leader(
            &mut canvas,
            (px, py - 12),
            &label,
            BadgeStyle {
                bg: Rgba8::rgba(10, 14, 22, 232),
                border,
                fg: Rgba8::rgb(255, 255, 255),
            },
            badge_bounds,
            &mut placed,
        );
    }

    draw_title_bar(&mut canvas, "2. PERSPECTIVE 3D-SoM [#ID] OVERLAY");
    Ok(canvas)
}

/// Clean dark-slate wireframe fallback when no GPU `RenderedFrame` is supplied.
fn render_perspective_wireframe_fallback(
    report: &SceneSpatialReport,
    width: u32,
    height: u32,
    camera: &SomCameraParams,
) -> RgbaCanvas {
    let mut canvas = RgbaCanvas::new(width, height, Rgba8::rgb(15, 20, 32));

    // Ground grid lines (4m spacing across [-20, 20] x [-28, 8])
    let grid_col = Rgba8::rgba(46, 62, 86, 180);
    for g in (-20..=20).step_by(4) {
        draw_projected_segment(
            &mut canvas,
            WorldPos::from_micrometers(i64::from(g) * MICROMETERS_PER_METER, 0, -28 * MICROMETERS_PER_METER),
            WorldPos::from_micrometers(i64::from(g) * MICROMETERS_PER_METER, 0, 8 * MICROMETERS_PER_METER),
            camera,
            grid_col,
        );
    }
    for gz in (-28..=8).step_by(4) {
        draw_projected_segment(
            &mut canvas,
            WorldPos::from_micrometers(-20 * MICROMETERS_PER_METER, 0, i64::from(gz) * MICROMETERS_PER_METER),
            WorldPos::from_micrometers(20 * MICROMETERS_PER_METER, 0, i64::from(gz) * MICROMETERS_PER_METER),
            camera,
            grid_col,
        );
    }

    // 12 edges of each entity's world AABB
    const EDGES: [(usize, usize); 12] = [
        (0, 1),
        (1, 2),
        (2, 3),
        (3, 0),
        (4, 5),
        (5, 6),
        (6, 7),
        (7, 4),
        (0, 4),
        (1, 5),
        (2, 6),
        (3, 7),
    ];

    for ent in &report.entities {
        let (_, border) = entity_semantic_palette(ent);
        let y0 = ent.world_aabb.min_um[1].clamp(i128::from(i64::MIN), i128::from(i64::MAX)) as i64;
        let y1 = ent.world_aabb.max_um[1].clamp(i128::from(i64::MIN), i128::from(i64::MAX)) as i64;
        let mut corners = [WorldPos::ZERO; 8];
        for i in 0..4 {
            let cx = ent.oriented_xz_corners_um[i][0]
                .clamp(i128::from(i64::MIN), i128::from(i64::MAX)) as i64;
            let cz = ent.oriented_xz_corners_um[i][1]
                .clamp(i128::from(i64::MIN), i128::from(i64::MAX)) as i64;
            corners[i] = WorldPos::from_micrometers(cx, y0, cz);
            corners[i + 4] = WorldPos::from_micrometers(cx, y1, cz);
        }
        for (a, b) in EDGES {
            draw_projected_segment(&mut canvas, corners[a], corners[b], camera, border);
        }
    }

    canvas
}

fn draw_projected_segment(
    canvas: &mut RgbaCanvas,
    a: WorldPos,
    b: WorldPos,
    camera: &SomCameraParams,
    color: Rgba8,
) {
    let Some((ax, ay, _)) = project_world_pos_to_pixel(
        a,
        camera.camera_origin,
        camera.camera_target,
        camera.fov_y_rad,
        canvas.width,
        canvas.height,
    ) else {
        return;
    };
    let Some((bx, by, _)) = project_world_pos_to_pixel(
        b,
        camera.camera_origin,
        camera.camera_target,
        camera.fov_y_rad,
        canvas.width,
        canvas.height,
    ) else {
        return;
    };
    canvas.draw_line(
        DetMath::round_f32(ax) as i32,
        DetMath::round_f32(ay) as i32,
        DetMath::round_f32(bx) as i32,
        DetMath::round_f32(by) as i32,
        color,
    );
}

/// Panel 3: Orthographic top-down anomaly heatmap (Slate=OK, Red=Penetration, Orange=Floating,
/// Purple=BlockedWalkway) + legend + `[#ID]` badges.
fn render_anomaly_heatmap_panel(
    report: &SceneSpatialReport,
    config: &SpatialAnalysisConfig,
    width: u32,
    height: u32,
) -> RgbaCanvas {
    let mut canvas = RgbaCanvas::new(width, height, BG_BLUEPRINT);
    let vp = OrthoXzViewport::fit_entities(&report.entities, width, height);
    draw_ortho_metric_grid(&mut canvas, &vp);

    let mut pen_count = 0_usize;
    let mut flt_count = 0_usize;
    let mut blk_count = 0_usize;
    for ent in &report.entities {
        if ent.anomalies.contains(&SpatialAnomalyKind::CollisionPenetrationRed) {
            pen_count += 1;
        }
        if ent.anomalies.contains(&SpatialAnomalyKind::FloatingGapOrange) {
            flt_count += 1;
        }
        if ent.anomalies.contains(&SpatialAnomalyKind::BlockedWalkwayPurple) {
            blk_count += 1;
        }
    }

    // Draw clean entities first, then anomalous entities on top so diagnostics stand out clearly.
    let mut order: Vec<usize> = (0..report.entities.len()).collect();
    order.sort_by(|&a, &b| {
        report.entities[a]
            .anomalies
            .is_empty()
            .cmp(&report.entities[b].anomalies.is_empty())
            .reverse()
            .then_with(|| {
                report.entities[a]
                    .world_aabb
                    .max_um[1]
                    .cmp(&report.entities[b].world_aabb.max_um[1])
            })
            .then_with(|| report.entities[a].som_badge_id.cmp(&report.entities[b].som_badge_id))
    });

    for &idx in &order {
        let ent = &report.entities[idx];
        let (fill, border) = entity_anomaly_palette(&ent.anomalies);

        // If BlockedWalkwayPurple, also draw a dashed clearance halo around actors.
        if ent.is_actor && ent.anomalies.contains(&SpatialAnomalyKind::BlockedWalkwayPurple) {
            let c = config.walkway_min_clearance_um;
            let (x0, y0) =
                vp.world_um_to_px(ent.world_aabb.min_um[0] - c, ent.world_aabb.min_um[2] - c);
            let (x1, y1) =
                vp.world_um_to_px(ent.world_aabb.max_um[0] + c, ent.world_aabb.max_um[2] + c);
            let halo = COL_ANOMALY_PURPLE;
            canvas.draw_dashed_line((x0, y0), (x1, y0), 4, 3, halo);
            canvas.draw_dashed_line((x1, y0), (x1, y1), 4, 3, halo);
            canvas.draw_dashed_line((x1, y1), (x0, y1), 4, 3, halo);
            canvas.draw_dashed_line((x0, y1), (x0, y0), 4, 3, halo);
        }

        let quad = [
            vp.world_um_to_px(ent.oriented_xz_corners_um[0][0], ent.oriented_xz_corners_um[0][1]),
            vp.world_um_to_px(ent.oriented_xz_corners_um[1][0], ent.oriented_xz_corners_um[1][1]),
            vp.world_um_to_px(ent.oriented_xz_corners_um[2][0], ent.oriented_xz_corners_um[2][1]),
            vp.world_um_to_px(ent.oriented_xz_corners_um[3][0], ent.oriented_xz_corners_um[3][1]),
        ];
        canvas.fill_quad(quad, fill);
        canvas.stroke_quad(quad, if ent.anomalies.is_empty() { 1 } else { 2 }, border);
    }

    // Reserve legend box in bottom-left and status pill in top-right.
    let legend_rect = PixelRect::new(vp.plot_left + 6, vp.plot_top + vp.plot_h - 66, 152, 60);
    let status_rect = PixelRect::new((width as i32) - 134, TITLE_BAR_H + 12, 118, 18);
    let mut placed = vec![legend_rect, status_rect];

    let plot_bounds = PixelRect::new(vp.plot_left, vp.plot_top, vp.plot_w, vp.plot_h);
    for ent in &report.entities {
        let center = ent.world_aabb.center_world_pos();
        let (cx, cy) = vp.world_um_to_px(i128::from(center.0.x), i128::from(center.0.z));
        let (bg_base, border) = entity_anomaly_palette(&ent.anomalies);
        let badge_bg = if ent.anomalies.is_empty() {
            Rgba8::rgba(14, 22, 34, 228)
        } else {
            bg_base.with_alpha(240)
        };
        let label = format!("[#{}]", ent.som_badge_id);
        draw_badge_with_leader(
            &mut canvas,
            (cx, cy),
            &label,
            BadgeStyle {
                bg: badge_bg,
                border,
                fg: Rgba8::rgb(255, 255, 255),
            },
            plot_bounds,
            &mut placed,
        );
    }

    // Draw legend box
    canvas.fill_rect(
        legend_rect.x,
        legend_rect.y,
        legend_rect.w,
        legend_rect.h,
        Rgba8::rgba(12, 17, 26, 230),
    );
    canvas.stroke_rect(
        legend_rect.x,
        legend_rect.y,
        legend_rect.w,
        legend_rect.h,
        1,
        TITLE_BORDER,
    );
    let legend_rows = [
        (COL_SLATE_OK_BORDER, "OK: Clean"),
        (COL_ANOMALY_RED, "RED: Penetration"),
        (COL_ANOMALY_ORANGE, "ORG: Floating Gap"),
        (COL_ANOMALY_PURPLE, "PRP: Blocked Path"),
    ];
    for (row_i, (swatch, text)) in legend_rows.iter().enumerate() {
        let ry = legend_rect.y + 6 + (row_i as i32) * 13;
        canvas.fill_rect(legend_rect.x + 6, ry, 9, 9, *swatch);
        canvas.draw_text(legend_rect.x + 20, ry + 1, text, 1, TITLE_TEXT);
    }

    // Status pill in top-right
    let total_anomalies = pen_count + flt_count + blk_count;
    let (status_label, status_bg, status_border) = if total_anomalies == 0 {
        (
            "0 ANOMALIES: PASS".to_owned(),
            Rgba8::rgba(22, 92, 62, 232),
            Rgba8::rgb(98, 228, 166),
        )
    } else {
        (
            format!("ALERTS: P{pen_count} F{flt_count} B{blk_count}"),
            Rgba8::rgba(130, 28, 36, 236),
            Rgba8::rgb(255, 148, 156),
        )
    };
    canvas.draw_badge_pill(
        status_rect,
        &status_label,
        1,
        status_bg,
        status_border,
        Rgba8::rgb(255, 255, 255),
    );

    let title = format!("3. ANOMALY HEATMAP | PEN:{pen_count} FLT:{flt_count} BLK:{blk_count}");
    draw_title_bar(&mut canvas, &title);
    canvas
}

/// Panel 4: Orthographic side elevation (`X` horizontal vs `Y` vertical) with `1m` height ruler
/// (`0m..8m+`), ground baseline, entity height silhouettes, and `[#ID]` tags.
fn render_side_elevation_panel(
    report: &SceneSpatialReport,
    width: u32,
    height: u32,
) -> RgbaCanvas {
    let mut canvas = RgbaCanvas::new(width, height, BG_BLUEPRINT);

    let mut min_x = -12.0_f64;
    let mut max_x = 12.0_f64;
    let mut max_y = 8.0_f64;

    if !report.entities.is_empty() {
        min_x = f64::INFINITY;
        max_x = f64::NEG_INFINITY;
        max_y = 8.0_f64;
        for ent in &report.entities {
            min_x = min_x.min((ent.world_aabb.min_um[0] as f64) / 1_000_000.0);
            max_x = max_x.max((ent.world_aabb.max_um[0] as f64) / 1_000_000.0);
            max_y = max_y.max((ent.world_aabb.max_um[1] as f64) / 1_000_000.0);
        }
        min_x = DetMath::floor_f64((min_x - 2.5) / 2.0) * 2.0;
        max_x = DetMath::ceil_f64((max_x + 2.5) / 2.0) * 2.0;
    }

    let max_meter = (DetMath::ceil_f64(max_y + 0.8) as i32).max(8);
    let ruler_x = 44;
    let plot_right = (width as i32) - 14;
    let plot_top = TITLE_BAR_H + 14;
    let plot_bottom = (height as i32) - 28;
    let plot_w = (plot_right - ruler_x).max(32);
    let plot_h = (plot_bottom - plot_top).max(32);

    let span_x = (max_x - min_x).max(4.0);
    let px_per_m_x = f64::from(plot_w) / span_x;
    let px_per_m_y = f64::from(plot_h) / (f64::from(max_meter) + 0.6);
    let y_zero_px = f64::from(plot_bottom) - 0.3 * px_per_m_y;

    let x_to_px = |xm: f64| -> i32 {
        DetMath::round_f64(f64::from(ruler_x) + (xm - min_x) * px_per_m_x) as i32
    };
    let y_to_px = |ym: f64| -> i32 { DetMath::round_f64(y_zero_px - ym * px_per_m_y) as i32 };

    // Subtle earth band below Y = 0m
    let ground_y = y_to_px(0.0);
    canvas.fill_rect(
        ruler_x,
        ground_y,
        plot_w,
        (plot_bottom - ground_y).max(2),
        Rgba8::rgba(44, 62, 46, 160),
    );

    // Vertical X metric grid lines
    let x_start = ((DetMath::floor_f64(min_x / 2.0) as i32) - 2) * 2;
    let x_end = ((DetMath::ceil_f64(max_x / 2.0) as i32) + 2) * 2;
    for xm in (x_start..=x_end).step_by(2) {
        let px = x_to_px(f64::from(xm));
        if px <= ruler_x || px >= plot_right {
            continue;
        }
        let col = if xm == 0 {
            Rgba8::rgb(96, 56, 62)
        } else {
            GRID_MINOR
        };
        canvas.draw_line(px, plot_top, px, plot_bottom, col);
        if xm % 4 == 0 {
            let label = format!("{xm}");
            let (tw, _) = RgbaCanvas::measure_text(&label, 1);
            if px + tw / 2 < plot_right - 28 {
                canvas.draw_text(
                    px - tw / 2,
                    plot_bottom + 6,
                    &label,
                    1,
                    Rgba8::rgb(148, 170, 198),
                );
            }
        }
    }
    canvas.draw_text(
        plot_right - 24,
        plot_bottom + 6,
        "X(m)",
        1,
        Rgba8::rgb(168, 192, 222),
    );

    // 1m horizontal elevation ruler (0m..max_meter)
    canvas.draw_elevation_ruler(
        ruler_x,
        plot_right,
        y_zero_px as f32,
        px_per_m_y as f32,
        max_meter,
    );

    // Sort back-to-front by world Z (farther -Z first, closer +Z on top)
    let mut order: Vec<usize> = (0..report.entities.len()).collect();
    order.sort_by(|&a, &b| {
        report.entities[a]
            .world_pos
            .0
            .z
            .cmp(&report.entities[b].world_pos.0.z)
            .then_with(|| report.entities[a].som_badge_id.cmp(&report.entities[b].som_badge_id))
    });

    for &idx in &order {
        let ent = &report.entities[idx];
        let x0 = x_to_px((ent.world_aabb.min_um[0] as f64) / 1_000_000.0);
        let x1 = x_to_px((ent.world_aabb.max_um[0] as f64) / 1_000_000.0);
        let y_top = y_to_px((ent.world_aabb.max_um[1] as f64) / 1_000_000.0);
        let y_bot = y_to_px((ent.world_aabb.min_um[1] as f64) / 1_000_000.0);

        let (fill, border) = if ent.anomalies.is_empty() {
            let (f, b) = entity_semantic_palette(ent);
            (f.with_alpha(150), b)
        } else {
            entity_anomaly_palette(&ent.anomalies)
        };

        let rw = (x1 - x0).max(4);
        let rh = (y_bot - y_top).max(4);
        canvas.fill_rect(x0, y_top, rw, rh, fill);
        canvas.stroke_rect(x0, y_top, rw, rh, 2, border);

        // Visual drop-line down to ground for FloatingGapOrange entities.
        if ent.anomalies.contains(&SpatialAnomalyKind::FloatingGapOrange) && y_bot < ground_y {
            let mid_x = x0 + rw / 2;
            canvas.draw_dashed_line((mid_x, y_bot), (mid_x, ground_y), 3, 3, COL_ANOMALY_ORANGE);
        }
    }

    let plot_bounds = PixelRect::new(ruler_x + 2, plot_top, plot_w - 4, plot_h);
    let mut placed = Vec::new();
    for ent in &report.entities {
        let mid_x = x_to_px(((ent.world_aabb.min_um[0] + ent.world_aabb.max_um[0]) as f64) / 2_000_000.0);
        let mid_y = y_to_px(((ent.world_aabb.min_um[1] + ent.world_aabb.max_um[1]) as f64) / 2_000_000.0);
        let border = if ent.anomalies.is_empty() {
            entity_semantic_palette(ent).1
        } else {
            entity_anomaly_palette(&ent.anomalies).0
        };
        let label = format!("[#{}]", ent.som_badge_id);
        draw_badge_with_leader(
            &mut canvas,
            (mid_x, mid_y),
            &label,
            BadgeStyle {
                bg: Rgba8::rgba(11, 16, 26, 232),
                border,
                fg: Rgba8::rgb(252, 254, 255),
            },
            plot_bounds,
            &mut placed,
        );
    }

    draw_title_bar(&mut canvas, "4. SIDE ELEVATION (X vs Y) | 1m RULER");
    canvas
}

fn json_escape(s: &str) -> String {
    let mut out = String::with_capacity(s.len() + 2);
    out.push('"');
    for ch in s.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if (c as u32) < 0x20 => {
                let _ = write!(out, "\\u{:04x}", c as u32);
            }
            c => out.push(c),
        }
    }
    out.push('"');
    out
}

fn anomaly_kind_name(kind: SpatialAnomalyKind) -> &'static str {
    match kind {
        SpatialAnomalyKind::CollisionPenetrationRed => "CollisionPenetrationRed",
        SpatialAnomalyKind::FloatingGapOrange => "FloatingGapOrange",
        SpatialAnomalyKind::BlockedWalkwayPurple => "BlockedWalkwayPurple",
    }
}

/// Serializes a 100% deterministic, RFC-8259 compliant Spatial Hypergraph JSON payload.
fn serialize_spatial_hypergraph_json(
    lockfile: &ResolvedSceneLockfile,
    captured_at_tick: Tick,
    report: &SceneSpatialReport,
    ui_diagnostics: &[UiSomDiagnostic],
    image_paths: &[&str; 5],
) -> String {
    let mut pen = 0_usize;
    let mut flt = 0_usize;
    let mut blk = 0_usize;
    for ent in &report.entities {
        if ent.anomalies.contains(&SpatialAnomalyKind::CollisionPenetrationRed) {
            pen += 1;
        }
        if ent.anomalies.contains(&SpatialAnomalyKind::FloatingGapOrange) {
            flt += 1;
        }
        if ent.anomalies.contains(&SpatialAnomalyKind::BlockedWalkwayPurple) {
            blk += 1;
        }
    }

    let mut out = String::with_capacity(4096);
    out.push_str("{\n");
    let _ = writeln!(out, "  \"scene_id\": {},", json_escape(&lockfile.scene_id));
    let _ = writeln!(out, "  \"captured_at_tick\": {},", captured_at_tick.0);
    let _ = writeln!(
        out,
        "  \"resolved_blake3\": {},",
        json_escape(&lockfile.resolved_blake3)
    );
    out.push_str("  \"images\": {\n");
    let _ = writeln!(out, "    \"ortho_topdown_grid\": {},", json_escape(image_paths[0]));
    let _ = writeln!(
        out,
        "    \"perspective_som_badge\": {},",
        json_escape(image_paths[1])
    );
    let _ = writeln!(out, "    \"anomaly_heatmap\": {},", json_escape(image_paths[2]));
    let _ = writeln!(
        out,
        "    \"side_elevation_ruler\": {},",
        json_escape(image_paths[3])
    );
    let _ = writeln!(
        out,
        "    \"som_4in1_composite\": {}",
        json_escape(image_paths[4])
    );
    out.push_str("  },\n");
    out.push_str("  \"anomaly_summary\": {\n");
    let _ = writeln!(out, "    \"total_entities\": {},", report.entities.len());
    let _ = writeln!(out, "    \"collision_penetration_red\": {pen},");
    let _ = writeln!(out, "    \"floating_gap_orange\": {flt},");
    let _ = writeln!(out, "    \"blocked_walkway_purple\": {blk}");
    out.push_str("  },\n");

    out.push_str("  \"nodes\": [\n");
    for (idx, ent) in report.entities.iter().enumerate() {
        out.push_str("    {\n");
        let _ = writeln!(out, "      \"som_badge_id\": {},", ent.som_badge_id);
        let _ = writeln!(
            out,
            "      \"entity_id\": {{ \"index\": {}, \"generation\": {} }},",
            ent.entity_id.index, ent.entity_id.generation
        );
        let _ = writeln!(out, "      \"ir_node_id\": {},", json_escape(&ent.ir_node_id));
        let _ = writeln!(out, "      \"prefab\": {},", json_escape(&ent.prefab_uri));
        let _ = writeln!(
            out,
            "      \"world_pos_um\": [{}, {}, {}],",
            ent.world_pos.0.x, ent.world_pos.0.y, ent.world_pos.0.z
        );
        let _ = writeln!(out, "      \"yaw_micro_rad\": {},", ent.yaw_micro_rad);
        let _ = writeln!(
            out,
            "      \"world_aabb_um\": {{ \"min\": [{}, {}, {}], \"max\": [{}, {}, {}] }},",
            ent.world_aabb.min_um[0],
            ent.world_aabb.min_um[1],
            ent.world_aabb.min_um[2],
            ent.world_aabb.max_um[0],
            ent.world_aabb.max_um[1],
            ent.world_aabb.max_um[2],
        );
        out.push_str("      \"anomalies\": [");
        for (ai, kind) in ent.anomalies.iter().enumerate() {
            if ai > 0 {
                out.push_str(", ");
            }
            out.push_str(&json_escape(anomaly_kind_name(*kind)));
        }
        out.push_str("]\n");
        if idx + 1 < report.entities.len() {
            out.push_str("    },\n");
        } else {
            out.push_str("    }\n");
        }
    }
    out.push_str("  ],\n");

    out.push_str("  \"edges\": [\n");
    for (idx, edge) in report.edges.iter().enumerate() {
        let comma = if idx + 1 < report.edges.len() { "," } else { "" };
        let _ = writeln!(
            out,
            "    {{ \"from_badge_id\": {}, \"to_badge_id\": {}, \"relation\": {} }}{comma}",
            edge.from_badge_id,
            edge.to_badge_id,
            json_escape(&edge.relation)
        );
    }
    out.push_str("  ],\n");

    out.push_str("  \"ui_diagnostics\": [\n");
    for (idx, diag) in ui_diagnostics.iter().enumerate() {
        let comma = if idx + 1 < ui_diagnostics.len() { "," } else { "" };
        let _ = writeln!(
            out,
            "    {{ \"som_badge_id\": {}, \"widget_key\": {}, \"text_overflow_px\": {}, \"focus_reachable\": {} }}{comma}",
            diag.som_badge_id,
            json_escape(&diag.widget_key),
            diag.text_overflow_px,
            diag.focus_reachable
        );
    }
    out.push_str("  ]\n");
    out.push_str("}\n");
    out
}
