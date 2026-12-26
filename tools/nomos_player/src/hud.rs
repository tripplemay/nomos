//! Crisp semi-transparent 2D GPU-composited HUD rendered via `nomos_mcp::RgbaCanvas`.
//!
//! Draws on a `640x360` logical canvas with an entirely transparent center so the 3D Metal /
//! Vulkan viewport remains unobstructed.

use cartridge_tactical_stealth::mission::AlertState;
use nomos_core::CellId;
use nomos_mcp::{PixelRect, Rgba8, RgbaCanvas};
use nomos_rhi::{GpuVendorKind, VulkanRtPipelineMode};

pub const HUD_WIDTH: u32 = 640;
pub const HUD_HEIGHT: u32 = 360;

/// Top-right HUD badge displayed when Apple Metal 4 Hardware Ray Tracing + MetalFX is active.
pub const METAL_RT_HUD_BADGE: &str = "RT:METAL-HW+FX";

/// Returns the top-right HUD badge for Vulkan 1.4 Hardware Ray Tracing matching `caps.vendor`.
#[cfg_attr(
    not(any(target_os = "windows", target_os = "linux")),
    allow(dead_code)
)]
pub const fn vulkan_rt_hud_badge(vendor: GpuVendorKind) -> &'static str {
    match vendor {
        GpuVendorKind::Nvidia => "RT:VK1.4-NV",
        GpuVendorKind::Amd => "RT:VK1.4-AMD",
        GpuVendorKind::Intel | GpuVendorKind::Apple | GpuVendorKind::Other(_) => "RT:VULKAN-RT",
    }
}

/// Returns the frontier-pipeline-specific top-right HUD badge for Vulkan 1.4 Hardware RT.
#[cfg_attr(
    not(any(target_os = "windows", target_os = "linux")),
    allow(dead_code)
)]
pub const fn vulkan_rt_pipeline_hud_badge(
    vendor: GpuVendorKind,
    mode: VulkanRtPipelineMode,
) -> &'static str {
    match mode {
        VulkanRtPipelineMode::NvClasRayQuery => "RT:VK1.4-CLAS",
        VulkanRtPipelineMode::MeshShaderHybrid => "RT:VK1.4-MESH",
        VulkanRtPipelineMode::MeshShaderClasHybrid => "RT:VK1.4-M+C",
        VulkanRtPipelineMode::NvSerHitObject => "RT:VK1.4-SER",
        VulkanRtPipelineMode::NvSerClasHitObject => "RT:VK1.4-S+C",
        VulkanRtPipelineMode::AutoFrontier | VulkanRtPipelineMode::StandardRayQuery => {
            vulkan_rt_hud_badge(vendor)
        }
    }
}

#[derive(Clone, Debug)]
pub struct QingheHudInfo {
    pub ammo_current: u32,
    pub ammo_cap: u32,
    pub crouched: bool,
    pub alert_state: AlertState,
    pub roof_cutaway: bool,
    pub objective_complete: bool,
    pub sentries_alive: usize,
    pub sentries_total: usize,
    pub living_world_status: Option<String>,
}

#[derive(Clone, Debug)]
pub struct FpsRifleHudInfo {
    pub charging_mm: f32,
    pub rel_err_mm: f64,
    pub naive_err_mm: f64,
    pub inspect_dist_cm: f32,
    pub mag_tilted: bool,
}

#[derive(Clone, Debug)]
pub struct FpsWarhorseHudInfo {
    pub gait_label: &'static str,
    pub speed_mps: f32,
    pub elevation_m: f64,
    pub tail_energy: f32,
}

#[derive(Clone, Debug)]
pub struct HudSelectedAnchor {
    pub badge_id: u32,
    pub entity_name: String,
    pub hit_pos_m: [f64; 3],
}

#[derive(Clone, Debug)]
pub struct HudState {
    pub cartridge_badge: String,
    pub tick: u64,
    pub fps: u32,
    pub camera_rig_label: &'static str,
    pub rt_mode_active: bool,
    pub rt_badge_label: Option<&'static str>,
    pub qinghe: Option<QingheHudInfo>,
    pub fps_rifle: Option<FpsRifleHudInfo>,
    pub fps_warhorse: Option<FpsWarhorseHudInfo>,
    pub paused: bool,
    pub selected_anchor: Option<HudSelectedAnchor>,
    pub world_pos_m: [f64; 3],
    pub cell_id: CellId,
    pub toast: Option<String>,
    pub crosshair_norm: Option<(f32, f32)>,
}

/// Renders the live semi-transparent RGBA8 HUD overlay (`640x360`).
pub fn render_hud_canvas(state: &HudState) -> RgbaCanvas {
    let mut canvas = RgbaCanvas::new(HUD_WIDTH, HUD_HEIGHT, Rgba8::rgba(0, 0, 0, 0));

    let bar_bg = Rgba8::rgba(10, 15, 24, 206);
    let border_col = Rgba8::rgba(72, 118, 168, 220);
    let text_hi = Rgba8::rgb(236, 244, 255);
    let text_dim = Rgba8::rgb(174, 196, 222);
    let cyan_col = Rgba8::rgb(78, 214, 232);
    let emerald_col = Rgba8::rgb(64, 226, 134);
    let amber_col = Rgba8::rgb(248, 188, 52);
    let crimson_col = Rgba8::rgb(246, 78, 78);

    // 1. Top Telemetry Bar (y: 0..24)
    canvas.fill_rect(0, 0, HUD_WIDTH as i32, 24, bar_bg);
    canvas.fill_rect(0, 23, HUD_WIDTH as i32, 1, border_col);

    // Mode pill on top-left
    let (badge_w, badge_h) = RgbaCanvas::measure_badge_pill(&state.cartridge_badge, 1);
    canvas.draw_badge_pill(
        PixelRect::new(4, 5, badge_w, badge_h),
        &state.cartridge_badge,
        1,
        Rgba8::rgba(22, 48, 72, 235),
        cyan_col,
        text_hi,
    );

    let mut x = 8 + badge_w;
    let rig_display = if state.camera_rig_label == "FPS" {
        "1ST-P"
    } else {
        state.camera_rig_label
    };
    let core_stats = format!("T:{} FPS:{} {}", state.tick, state.fps, rig_display);
    canvas.draw_text(x, 8, &core_stats, 1, text_hi);
    x += RgbaCanvas::measure_text(&core_stats, 1).0 + 6;

    if let Some(q) = &state.qinghe {
        let ammo_txt = format!("AMMO:{}/{}", q.ammo_current, q.ammo_cap);
        let ammo_col = if q.ammo_current <= 5 { amber_col } else { cyan_col };
        canvas.draw_text(x, 8, &ammo_txt, 1, ammo_col);
        x += RgbaCanvas::measure_text(&ammo_txt, 1).0 + 6;

        let stance_txt = if q.crouched { "CROUCH" } else { "STAND" };
        let stance_col = if q.crouched { emerald_col } else { text_dim };
        canvas.draw_text(x, 8, stance_txt, 1, stance_col);
        x += RgbaCanvas::measure_text(stance_txt, 1).0 + 6;

        let (alert_txt, alert_bg, alert_border, alert_fg) = match q.alert_state {
            AlertState::Unaware => (
                "UNAWARE",
                Rgba8::rgba(14, 62, 36, 230),
                emerald_col,
                emerald_col,
            ),
            AlertState::Suspicious => (
                "SUSPICIOUS",
                Rgba8::rgba(76, 54, 12, 230),
                amber_col,
                amber_col,
            ),
            AlertState::Alarmed => (
                "ALARMED",
                Rgba8::rgba(86, 18, 18, 235),
                crimson_col,
                crimson_col,
            ),
        };
        let (aw, ah) = RgbaCanvas::measure_badge_pill(alert_txt, 1);
        canvas.draw_badge_pill(
            PixelRect::new(x, 5, aw, ah),
            alert_txt,
            1,
            alert_bg,
            alert_border,
            alert_fg,
        );
        x += aw + 6;

        let cut_txt = if q.roof_cutaway { "CUT:ON" } else { "CUT:OFF" };
        let cut_col = if q.roof_cutaway { amber_col } else { text_dim };
        canvas.draw_text(x, 8, cut_txt, 1, cut_col);
        x += RgbaCanvas::measure_text(cut_txt, 1).0 + 6;

        let obj_txt = if q.objective_complete {
            "OBJ:DONE".to_owned()
        } else {
            format!("G:{}/{}", q.sentries_alive, q.sentries_total)
        };
        let obj_col = if q.objective_complete { emerald_col } else { text_hi };
        canvas.draw_text(x, 8, &obj_txt, 1, obj_col);
    } else if let Some(r) = &state.fps_rifle {
        let rifle_txt = format!(
            "BOLT:{:.1}mm {:.0}cm ERR:{:.4}mm NV:{:.0}mm",
            r.charging_mm, r.inspect_dist_cm, r.rel_err_mm, r.naive_err_mm
        );
        canvas.draw_text(x, 8, &rifle_txt, 1, emerald_col);
        if r.mag_tilted {
            let rx = x + RgbaCanvas::measure_text(&rifle_txt, 1).0 + 6;
            canvas.draw_text(rx, 8, "MAG:TILT", 1, amber_col);
        }
    } else if let Some(w) = &state.fps_warhorse {
        let horse_txt = format!(
            "GAIT:{} SPD:{:.1}m/s ELEV:{:.2}m TAIL:{:.2}",
            w.gait_label, w.speed_mps, w.elevation_m, w.tail_energy
        );
        canvas.draw_text(x, 8, &horse_txt, 1, amber_col);
    }

    // Live renderer mode badge pinned cleanly to the top-right edge
    let (rt_label, rt_bg, rt_border, rt_fg) = if state.rt_mode_active {
        (
            state.rt_badge_label.unwrap_or(METAL_RT_HUD_BADGE),
            Rgba8::rgba(10, 62, 68, 240),
            cyan_col,
            emerald_col,
        )
    } else {
        (
            "RASTER",
            Rgba8::rgba(24, 32, 46, 230),
            border_col,
            text_dim,
        )
    };
    let (rt_w, rt_h) = RgbaCanvas::measure_badge_pill(rt_label, 1);
    canvas.draw_badge_pill(
        PixelRect::new((HUD_WIDTH as i32) - rt_w - 4, 5, rt_w, rt_h),
        rt_label,
        1,
        rt_bg,
        rt_border,
        rt_fg,
    );

    // 2. Center-Top Golden Pause Banner (when Space-paused for 3D-SoM Director Bridge)
    if state.paused {
        let banner_w = 436_i32;
        let banner_h = if state.selected_anchor.is_some() { 38 } else { 26 };
        let bx = ((HUD_WIDTH as i32) - banner_w) / 2;
        let by = 30;
        canvas.fill_rect(bx, by, banner_w, banner_h, Rgba8::rgba(36, 26, 8, 224));
        canvas.stroke_rect(bx, by, banner_w, banner_h, 2, amber_col);

        let title = "[PAUSED - 3D-SOM DIRECTOR BRIDGE]";
        let (tw, _) = RgbaCanvas::measure_text(title, 1);
        canvas.draw_text(bx + (banner_w - tw) / 2, by + 5, title, 1, amber_col);

        if let Some(sel) = &state.selected_anchor {
            let detail = format!(
                "[#{}] {} POS:({:.1}, {:.1}, {:.1})m -> director_anchor.json",
                sel.badge_id, sel.entity_name, sel.hit_pos_m[0], sel.hit_pos_m[1], sel.hit_pos_m[2]
            );
            let (dw, _) = RgbaCanvas::measure_text(&detail, 1);
            canvas.draw_text(bx + (banner_w - dw) / 2, by + 17, &detail, 1, text_hi);
            let hint = "LEFT-CLICK TO RE-ANCHOR | SPACE TO RESUME";
            let (hw, _) = RgbaCanvas::measure_text(hint, 1);
            canvas.draw_text(bx + (banner_w - hw) / 2, by + 27, hint, 1, text_dim);
        } else {
            let hint = "LEFT-CLICK ANY 3D ENTITY TO ANCHOR | SPACE TO RESUME";
            let (hw, _) = RgbaCanvas::measure_text(hint, 1);
            canvas.draw_text(bx + (banner_w - hw) / 2, by + 15, hint, 1, text_hi);
        }
    }

    // 3. Optional subtle reticle for FPS/OTS or paused mouse-pick feedback
    if let Some((nx, ny)) = state.crosshair_norm {
        let cx = ((nx.clamp(0.05, 0.95)) * (HUD_WIDTH as f32)) as i32;
        let cy = ((ny.clamp(0.08, 0.90)) * (HUD_HEIGHT as f32)) as i32;
        let ret_col = if state.paused {
            Rgba8::rgba(255, 206, 68, 230)
        } else {
            Rgba8::rgba(148, 248, 255, 235)
        };
        canvas.draw_line(cx - 6, cy, cx - 2, cy, ret_col);
        canvas.draw_line(cx + 2, cy, cx + 6, cy, ret_col);
        canvas.draw_line(cx, cy - 6, cx, cy - 2, ret_col);
        canvas.draw_line(cx, cy + 2, cx, cy + 6, ret_col);
    }

    // 4. Bottom Bar: WorldPos, CellId, Toast, and Keybind Legend (y: 332..360)
    let bot_y = (HUD_HEIGHT as i32) - 28;
    if let Some(lw_status) = state
        .qinghe
        .as_ref()
        .and_then(|q| q.living_world_status.as_deref())
    {
        let (lw_w, lw_h) = RgbaCanvas::measure_badge_pill(lw_status, 1);
        let is_countdown = lw_status.starts_with("AI:T-");
        let (lw_bg, lw_border, lw_fg) = if is_countdown {
            (Rgba8::rgba(14, 52, 68, 238), cyan_col, cyan_col)
        } else {
            (Rgba8::rgba(52, 36, 12, 238), amber_col, amber_col)
        };
        canvas.draw_badge_pill(
            PixelRect::new(6, bot_y - lw_h - 4, lw_w, lw_h),
            lw_status,
            1,
            lw_bg,
            lw_border,
            lw_fg,
        );
    }
    canvas.fill_rect(0, bot_y, HUD_WIDTH as i32, 28, bar_bg);
    canvas.fill_rect(0, bot_y, HUD_WIDTH as i32, 1, border_col);

    let pos_line = format!(
        "WORLD:({:.2}, {:.2}, {:.2})m  CELL:({}, {}, {})",
        state.world_pos_m[0],
        state.world_pos_m[1],
        state.world_pos_m[2],
        state.cell_id.0.x,
        state.cell_id.0.y,
        state.cell_id.0.z
    );
    canvas.draw_text(8, bot_y + 4, &pos_line, 1, cyan_col);

    if let Some(toast) = &state.toast {
        let (tw, th) = RgbaCanvas::measure_badge_pill(toast, 1);
        let tx = ((HUD_WIDTH as i32) - tw - 6).max(8);
        canvas.draw_badge_pill(
            PixelRect::new(tx, bot_y + 2, tw, th),
            toast,
            1,
            Rgba8::rgba(18, 62, 44, 235),
            emerald_col,
            text_hi,
        );
    }

    let legend = if state.qinghe.is_some() {
        "WASD:Move C:Crch E:TK F:Fire R:Cut T:RT 1-4:Cam SPC:SoM F6/7:Sav/Ld F8:Rwd F9:AI F12:PNG ESC:Quit"
    } else if state.fps_rifle.is_some() {
        "TAB:Warhorse T:RT-GI F/G:Bolt M:Mag R:Sway Drag/Arrows/QZ:Orbit +/-:Zoom F12:PNG ESC:Quit"
    } else {
        "TAB:5000kmRifle T:RT-GI W/S:Speed A/D:Steer Drag/Arrows/QZ:Orbit +/-:Zoom F12:PNG ESC:Quit"
    };
    canvas.draw_text(8, bot_y + 17, legend, 1, text_dim);

    canvas
}
