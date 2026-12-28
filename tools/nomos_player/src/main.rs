#![forbid(unsafe_code)]
//! `nomos-player` — Cross-Platform Native Playable Interactive Game Window (`winit 0.30` + `wgpu 31`
//! + Apple Metal 4 HW Ray Tracing / MetalFX on macOS + Vulkan 1.4 HW Ray Tracing on Windows/Linux).
//!
//! Runs both:
//! - *《清河寨：1122》* Mission 01 (`--cartridge qinghe`) with fixed `20 Hz` `Mission01Session`,
//!   wall-clipped 3D sentry vision cones, Roof Cutaway (`ROOF_CUTAWAY_NO_LEAK`), 4 universal camera
//!   rigs, and Spacebar-Pause 3D-SoM Mouse Raycast Director Anchor Bridge.
//! - Cross-Perspective 5,000 km FPS Rifle Inspection & 1,000 km Quadruped Warhorse Gallop
//!   (`--cartridge fps`).

mod camera;
mod fps_mode;
mod hud;
mod living_world;
mod qinghe_mode;

use std::collections::BTreeSet;
use std::fmt::Write as _;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::ExitCode;
use std::sync::{mpsc, Arc};

use nomos_mcp::{
    inspect_scene, project_world_pos_to_pixel, DirectorSpatialAnchor, WorldAabbUm,
};
#[cfg(target_os = "macos")]
use nomos_rhi::{
    CompiledMetalHwRtShader, MetalFxDenoiserMode, MetalRayTracingBackend, MetalRtFrameConfig,
    MetalRtRenderedFrame,
};
#[cfg(any(target_os = "windows", target_os = "linux"))]
use nomos_rhi::{
    CompiledVulkanHwRtShaders, GpuVendorKind, VulkanRayTracingBackend, VulkanRtFrameConfig,
    VulkanRtRenderedFrame,
};
use nomos_rhi::{
    CompiledShaderPair, MetalRtCutawayRoof, RenderedFrame, RhiBackendTrack, SceneRenderSnapshot,
    SlangCompiler, VulkanRtPipelineMode, WindowSurfaceBackend,
};
use notify::{Event, RecommendedWatcher, RecursiveMode, Watcher};
use winit::application::ApplicationHandler;
use winit::dpi::LogicalSize;
use winit::event::{ElementState, MouseButton, MouseScrollDelta, WindowEvent};
use winit::event_loop::{ActiveEventLoop, ControlFlow, EventLoop};
use winit::keyboard::{KeyCode, PhysicalKey};
use winit::window::{Window, WindowAttributes, WindowId};

use crate::camera::CameraRigMode;
use crate::fps_mode::{FpsShowcaseMode, FpsSubMode};
use crate::hud::{render_hud_canvas, HUD_HEIGHT, HUD_WIDTH};
use crate::living_world::{
    build_qinghe_save_migration_registry, write_legacy_v1_save_fixture,
    LIVING_WORLD_CAPTURE_DIR_REL, SAVE_SCHEMA_V3, TIME_TRAVEL_REWIND_TICKS,
};
use crate::qinghe_mode::QingheMode;
use cartridge_tactical_stealth::campaign::{
    build_mission_scripted_infiltration_inputs, MissionId,
};
use cartridge_tactical_stealth::mission::M01_INITIAL_MODERN_ROUNDS;
use nomos_core::{Tick, WorldPos};
use nomos_nav::{NavCorridorQuery, CURTAIN_BUFFER_BUDGET_US, DEFAULT_AGENT_RADIUS_UM};

const CAMPAIGN_CAPTURE_DIR_REL: &str = "target/nomos_preview/campaign";

#[cfg(target_os = "macos")]
const WINDOW_TITLE: &str =
    "Nomos Engine v2.0 — macOS Metal Playable Window (《清河寨：1122》 / FPS)";
#[cfg(any(target_os = "windows", target_os = "linux"))]
const WINDOW_TITLE: &str =
    "Nomos Engine v2.0 — Vulkan 1.4 HW RT Playable Window (《清河寨：1122》 / FPS)";
#[cfg(not(any(target_os = "macos", target_os = "windows", target_os = "linux")))]
const WINDOW_TITLE: &str =
    "Nomos Engine v2.0 — Native Playable Window (《清河寨：1122》 / FPS)";

#[cfg(test)]
const DEFAULT_SCENE_REL: &str = "cartridges/tactical_stealth/scenes/m01_qinghe_relay";
const DEFAULT_SHADER_REL: &str = "shaders/pbr_basic.slang";
#[cfg(target_os = "macos")]
const DEFAULT_RT_SHADER_REL: &str = "shaders/metal_hw_raytrace.slang";
#[cfg(not(target_os = "macos"))]
const DEFAULT_RT_SHADER_REL: &str = "shaders/vulkan_hw_raytrace.slang";
const DEFAULT_CAPTURE_DIR_REL: &str = "target/nomos_preview/window_smoke";
const DIRECTOR_ANCHOR_REL: &str = "target/nomos_preview/director_anchor.json";
const SOM_CAPTURE_DIR_REL: &str = "target/nomos_preview/som";
const SCREENSHOT_DIR_REL: &str = "target/nomos_preview/screenshots";

/// Internal Hardware Ray Tracing render resolution (crisp 1:1 with `640x360` HUD
/// and fast real-time frame pacing).
#[cfg(any(target_os = "macos", target_os = "windows", target_os = "linux"))]
const RT_RENDER_WIDTH: u32 = 640;
#[cfg(any(target_os = "macos", target_os = "windows", target_os = "linux"))]
const RT_RENDER_HEIGHT: u32 = 360;
/// Number of temporally accumulated hardware RT + denoiser frames per `--smoke-rt` phase.
#[cfg(any(target_os = "macos", target_os = "windows", target_os = "linux"))]
const SMOKE_RT_ACCUM_FRAMES: u32 = 8;

/// Fixed `20 Hz` authoritative simulation tick period (`50 ms`).
const SIM_TICK_STEP_SECS: f64 = 0.05;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CartridgeKind {
    Qinghe,
    Fps,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PlayerConfig {
    pub cartridge: CartridgeKind,
    pub mission: MissionId,
    pub scene_dir_override: Option<PathBuf>,
    pub width: u32,
    pub height: u32,
    pub smoke_window: bool,
    pub smoke_rt: bool,
    pub smoke_living_world: bool,
    pub smoke_campaign: bool,
    pub headless_rt: bool,
    pub golden_shots_dir: Option<PathBuf>,
    pub rt_enabled: bool,
    pub rt_pipeline: VulkanRtPipelineMode,
    pub capture_dir: PathBuf,
}

impl Default for PlayerConfig {
    fn default() -> Self {
        Self {
            cartridge: CartridgeKind::Qinghe,
            mission: MissionId::M01QingheRelay,
            scene_dir_override: None,
            width: 1280,
            height: 720,
            smoke_window: false,
            smoke_rt: false,
            smoke_living_world: false,
            smoke_campaign: false,
            headless_rt: false,
            golden_shots_dir: None,
            rt_enabled: false,
            rt_pipeline: VulkanRtPipelineMode::AutoFrontier,
            capture_dir: PathBuf::from(DEFAULT_CAPTURE_DIR_REL),
        }
    }
}

fn resolve_workspace_path(rel: &str) -> PathBuf {
    let direct = PathBuf::from(rel);
    if Path::new(DEFAULT_SHADER_REL).exists() {
        direct
    } else {
        Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../..")
            .join(rel)
    }
}

fn parse_size_arg(spec: &str) -> Result<(u32, u32), String> {
    let (w_str, h_str) = spec
        .split_once('x')
        .or_else(|| spec.split_once('X'))
        .ok_or_else(|| format!("invalid --size '{spec}', expected <W>x<H> (e.g. 1280x720)"))?;
    let w: u32 = w_str
        .parse()
        .map_err(|_| format!("invalid width in --size '{spec}'"))?;
    let h: u32 = h_str
        .parse()
        .map_err(|_| format!("invalid height in --size '{spec}'"))?;
    if w < 320 || h < 200 {
        return Err(format!("--size '{spec}' too small (minimum 320x200)"));
    }
    Ok((w, h))
}

pub fn parse_cli_args(args: &[String]) -> Result<Option<PlayerConfig>, String> {
    let mut cfg = PlayerConfig::default();
    let mut explicit_capture_dir = false;
    let mut i = 0_usize;
    while i < args.len() {
        match args[i].as_str() {
            "-h" | "--help" => {
                print_help();
                return Ok(None);
            }
            "--cartridge" => {
                let val = args
                    .get(i + 1)
                    .ok_or_else(|| "missing value after --cartridge (qinghe|fps)".to_owned())?;
                cfg.cartridge = match val.as_str() {
                    "qinghe" => CartridgeKind::Qinghe,
                    "fps" => CartridgeKind::Fps,
                    other => {
                        return Err(format!(
                            "unknown --cartridge '{other}', expected 'qinghe' or 'fps'"
                        ))
                    }
                };
                i += 2;
            }
            "--size" => {
                let val = args
                    .get(i + 1)
                    .ok_or_else(|| "missing value after --size (e.g. 1280x720)".to_owned())?;
                let (w, h) = parse_size_arg(val)?;
                cfg.width = w;
                cfg.height = h;
                i += 2;
            }
            "--rt" => {
                cfg.rt_enabled = true;
                i += 1;
            }
            "--rt-pipeline" => {
                let val = args.get(i + 1).ok_or_else(|| {
                    "missing value after --rt-pipeline (auto|rayquery|clas|mesh-hybrid|mesh-clas|ser)".to_owned()
                })?;
                cfg.rt_pipeline = VulkanRtPipelineMode::parse_str(val)?;
                i += 2;
            }
            "--smoke-window" => {
                cfg.smoke_window = true;
                i += 1;
            }
            "--smoke-rt" => {
                cfg.smoke_rt = true;
                i += 1;
            }
            "--smoke-living-world" => {
                cfg.smoke_living_world = true;
                i += 1;
            }
            "--smoke-campaign" => {
                cfg.smoke_campaign = true;
                i += 1;
            }
            "--mission" => {
                let val = args
                    .get(i + 1)
                    .ok_or_else(|| "missing value after --mission (1|2|3|m01|m02|m03)".to_owned())?;
                cfg.mission = MissionId::parse_str(val)?;
                i += 2;
            }
            "--scene" => {
                let val = args
                    .get(i + 1)
                    .ok_or_else(|| "missing path after --scene".to_owned())?;
                cfg.scene_dir_override = Some(PathBuf::from(val));
                i += 2;
            }
            "--headless-rt" => {
                cfg.headless_rt = true;
                cfg.smoke_rt = true;
                cfg.rt_enabled = true;
                i += 1;
            }
            "--capture-dir" => {
                let val = args
                    .get(i + 1)
                    .ok_or_else(|| "missing path after --capture-dir".to_owned())?;
                cfg.capture_dir = PathBuf::from(val);
                explicit_capture_dir = true;
                i += 2;
            }
            "--capture-golden-shots" => {
                let val = args
                    .get(i + 1)
                    .ok_or_else(|| "missing path after --capture-golden-shots".to_owned())?;
                cfg.golden_shots_dir = Some(PathBuf::from(val));
                i += 2;
            }
            other => {
                return Err(format!(
                    "unrecognized argument '{other}' (run with --help for options)"
                ));
            }
        }
    }
    if cfg.smoke_campaign && !explicit_capture_dir {
        cfg.capture_dir = PathBuf::from(CAMPAIGN_CAPTURE_DIR_REL);
    } else if cfg.smoke_living_world && !explicit_capture_dir {
        cfg.capture_dir = PathBuf::from(LIVING_WORLD_CAPTURE_DIR_REL);
    }
    Ok(Some(cfg))
}

fn print_help() {
    println!("Nomos Engine v2.0 — Native Playable Interactive Window (nomos-player)");
    println!();
    println!("USAGE:");
    println!("  cargo run -p nomos_player -- [OPTIONS]");
    println!();
    println!("OPTIONS:");
    println!("  --cartridge <qinghe|fps>  Select initial cartridge (default: qinghe)");
    println!("  --mission <1|2|3|m01..3>  Select 《清河寨：1122》 campaign mission (default: 1)");
    println!("  --scene <dir>             Override scene directory for active mission");
    println!("  --size <WxH>              Window & smoke capture resolution (default: 1280x720)");
    println!("  --rt                      Launch directly in Hardware Ray Tracing mode (Metal 4 / Vulkan 1.4)");
    println!("  --rt-pipeline <mode>      Select Vulkan RT pipeline (auto|rayquery|clas|mesh-hybrid|mesh-clas|ser)");
    println!("  --smoke-window            Open native GPU window, run 4-phase verification,");
    println!("                            capture 4 PNGs + director_anchor.json, and exit 0");
    println!("  --smoke-rt                Run 8-frame Hardware RT + denoiser verification (Normal &");
    println!("                            BVH Roof-Cutaway), capture 2 HUD-composited PNGs, exit 0");
    println!("                            (auto-falls back to offscreen GPU capture in headless SSH/Session-0)");
    println!("  --smoke-living-world      Headless Living-World verification: F6/F7 Save/Load v1->v3,");
    println!("                            F8 Time-Travel Rewind, F9 CaMeL AI Director T+30, 4 PNGs");
    println!("  --smoke-campaign          Headless M01->M02->M03 campaign progression + ammo conservation, 4 PNGs");
    println!("  --headless-rt             Force offscreen Session-0 headless GPU capture for --smoke-rt");
    println!("  --capture-dir <dir>       Output directory for --smoke-window / --smoke-rt PNGs");
    println!("                            (default: target/nomos_preview/window_smoke)");
    println!("  -h, --help                Show this help message");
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

/// Serializes a [`DirectorSpatialAnchor`] to RFC-8259 JSON for build-time AI coding agents.
pub fn serialize_director_anchor_json(anchor: &DirectorSpatialAnchor, entity_name: &str) -> String {
    let pos = anchor.hit_world_pos;
    let cell = pos.cell_id();
    let mut out = String::with_capacity(512);
    out.push_str("{\n");
    let _ = writeln!(out, "  \"paused_at_tick\": {},", anchor.paused_at_tick.0);
    let _ = writeln!(
        out,
        "  \"selected_som_badge_id\": {},",
        anchor.selected_som_badge_id
    );
    let _ = writeln!(
        out,
        "  \"selected_entity\": {{ \"index\": {}, \"generation\": {} }},",
        anchor.selected_entity.index, anchor.selected_entity.generation
    );
    let _ = writeln!(out, "  \"entity_name\": {},", json_escape(entity_name));
    let _ = writeln!(
        out,
        "  \"hit_world_pos\": [{}, {}, {}],",
        pos.0.x, pos.0.y, pos.0.z
    );
    let _ = writeln!(
        out,
        "  \"hit_world_pos_m\": [{:.4}, {:.4}, {:.4}],",
        (pos.0.x as f64) * 1e-6,
        (pos.0.y as f64) * 1e-6,
        (pos.0.z as f64) * 1e-6
    );
    let _ = writeln!(
        out,
        "  \"cell_id\": [{}, {}, {}],",
        cell.0.x, cell.0.y, cell.0.z
    );
    let _ = writeln!(
        out,
        "  \"director_note\": {}",
        json_escape(&anchor.director_note)
    );
    out.push_str("}\n");
    out
}

/// Writes `director_anchor.json` atomically to `path`.
pub fn write_director_anchor_json(
    path: &Path,
    anchor: &DirectorSpatialAnchor,
    entity_name: &str,
) -> Result<(), String> {
    if let Some(parent) = path.parent() {
        fs::create_dir_all(parent).map_err(|e| format!("create_dir_all failed: {e}"))?;
    }
    let json = serialize_director_anchor_json(anchor, entity_name);
    fs::write(path, json).map_err(|e| format!("write director_anchor.json failed: {e}"))
}

/// Lightweight strict validator parsing `selected_som_badge_id` from `director_anchor.json`.
pub fn validate_director_anchor_json(json_text: &str) -> Result<u32, String> {
    let trimmed = json_text.trim();
    if !(trimmed.starts_with('{') && trimmed.ends_with('}')) {
        return Err("director_anchor.json is not a valid JSON object".to_owned());
    }
    for required_key in [
        "\"paused_at_tick\":",
        "\"selected_som_badge_id\":",
        "\"selected_entity\":",
        "\"hit_world_pos\":",
        "\"director_note\":",
    ] {
        if !trimmed.contains(required_key) {
            return Err(format!("director_anchor.json missing key {required_key}"));
        }
    }
    let key = "\"selected_som_badge_id\":";
    let start = trimmed
        .find(key)
        .ok_or_else(|| "missing selected_som_badge_id".to_owned())?
        + key.len();
    let rest = trimmed[start..].trim_start();
    let end = rest
        .find(|c: char| !c.is_ascii_digit())
        .unwrap_or(rest.len());
    let badge_id: u32 = rest[..end]
        .parse()
        .map_err(|_| "invalid selected_som_badge_id integer".to_owned())?;
    if badge_id == 0 {
        return Err("selected_som_badge_id must be > 0".to_owned());
    }
    Ok(badge_id)
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct WatchSignal {
    reload_scene: bool,
    reload_pbr_shader: bool,
    reload_rt_shader: bool,
}

fn classify_watch_path(path: &Path) -> Option<WatchSignal> {
    let name = path.file_name().and_then(|n| n.to_str())?;
    if name == "scene.resolved.ron"
        || name.ends_with(".resolved.ron")
        || name.ends_with(".tmp")
        || name.starts_with("._")
    {
        return None;
    }
    match path.extension().and_then(|e| e.to_str()) {
        Some("ron") => Some(WatchSignal {
            reload_scene: true,
            reload_pbr_shader: false,
            reload_rt_shader: false,
        }),
        Some("slang") => {
            let is_rt_only =
                name == "metal_hw_raytrace.slang" || name == "vulkan_hw_raytrace.slang";
            let is_pbr_only = name == "pbr_basic.slang";
            Some(WatchSignal {
                reload_scene: false,
                reload_pbr_shader: !is_rt_only,
                reload_rt_shader: !is_pbr_only,
            })
        }
        _ => None,
    }
}

struct LiveAssetWatcher {
    _watcher: RecommendedWatcher,
    rx: mpsc::Receiver<WatchSignal>,
}

impl LiveAssetWatcher {
    fn start(scene_dir: &Path, shader_path: &Path, rt_shader_path: &Path) -> Option<Self> {
        let (tx, rx) = mpsc::channel::<WatchSignal>();
        let mut watcher = notify::recommended_watcher(move |res: notify::Result<Event>| {
            if let Ok(event) = res {
                for path in &event.paths {
                    if let Some(sig) = classify_watch_path(path) {
                        let _ = tx.send(sig);
                    }
                }
            }
        })
        .ok()?;

        if scene_dir.exists() {
            let _ = watcher.watch(scene_dir, RecursiveMode::Recursive);
        }
        let shader_parent = shader_path.parent();
        if let Some(parent) = shader_parent {
            if parent.exists() {
                let _ = watcher.watch(parent, RecursiveMode::NonRecursive);
            }
        }
        if let Some(rt_parent) = rt_shader_path.parent() {
            if Some(rt_parent) != shader_parent && rt_parent.exists() {
                let _ = watcher.watch(rt_parent, RecursiveMode::NonRecursive);
            }
        }
        Some(Self {
            _watcher: watcher,
            rx,
        })
    }

    fn drain(&self) -> (bool, bool, bool) {
        let mut scene = false;
        let mut pbr_shader = false;
        let mut rt_shader = false;
        while let Ok(sig) = self.rx.try_recv() {
            scene |= sig.reload_scene;
            pbr_shader |= sig.reload_pbr_shader;
            rt_shader |= sig.reload_rt_shader;
        }
        (scene, pbr_shader, rt_shader)
    }
}

/// Host wall-clock frame timing & FPS telemetry (strictly host-only, NEVER read by `SimWorld`).
#[allow(clippy::disallowed_types, clippy::disallowed_methods)]
struct HostFrameClock {
    last_frame: std::time::Instant,
    sim_accum_secs: f64,
    fps_window_start: std::time::Instant,
    fps_frames: u32,
    current_fps: u32,
    toast_text: Option<String>,
    toast_until: Option<std::time::Instant>,
}

#[allow(clippy::disallowed_types, clippy::disallowed_methods)]
impl HostFrameClock {
    fn new() -> Self {
        let now = std::time::Instant::now();
        Self {
            last_frame: now,
            sim_accum_secs: 0.0,
            fps_window_start: now,
            fps_frames: 0,
            current_fps: 60,
            toast_text: None,
            toast_until: None,
        }
    }

    fn tick_frame(&mut self) -> (f64, u32) {
        let now = std::time::Instant::now();
        let dt = now.duration_since(self.last_frame).as_secs_f64().clamp(0.0, 0.1);
        self.last_frame = now;
        self.sim_accum_secs = (self.sim_accum_secs + dt).min(0.25);

        self.fps_frames += 1;
        let win_secs = now.duration_since(self.fps_window_start).as_secs_f64();
        if win_secs >= 0.4 {
            self.current_fps = ((self.fps_frames as f64) / win_secs).round() as u32;
            self.fps_frames = 0;
            self.fps_window_start = now;
        }

        if self.toast_until.is_some_and(|until| now >= until) {
            self.toast_text = None;
            self.toast_until = None;
        }

        let mut sim_steps = 0_u32;
        while self.sim_accum_secs >= SIM_TICK_STEP_SECS && sim_steps < 4 {
            self.sim_accum_secs -= SIM_TICK_STEP_SECS;
            sim_steps += 1;
        }
        (dt, sim_steps)
    }

    fn set_toast(&mut self, msg: impl Into<String>, duration_secs: f64) {
        self.toast_text = Some(msg.into());
        self.toast_until =
            Some(std::time::Instant::now() + std::time::Duration::from_secs_f64(duration_secs));
    }

    fn active_toast(&self) -> Option<String> {
        self.toast_text.clone()
    }
}

struct SmokeWindowDriver {
    phase: u8,
    frames: Vec<RenderedFrame>,
    error: Option<String>,
    completed: bool,
}

impl SmokeWindowDriver {
    fn new() -> Self {
        Self {
            phase: 0,
            frames: Vec::with_capacity(4),
            error: None,
            completed: false,
        }
    }
}

/// Deterministic Porter-Duff `SRC_OVER` RGBA8 HUD alpha-compositor used strictly as a
/// last-resort fallback when headless `wgpu` (`WindowSurfaceBackend::new_offscreen`) cannot
/// acquire an adapter while native Vulkan/Metal hardware ray tracing succeeded.
fn composite_hud_over_rgba8_fallback(
    base: &RenderedFrame,
    hud: &nomos_mcp::RgbaCanvas,
    track: RhiBackendTrack,
) -> RenderedFrame {
    let (w, h) = (base.width, base.height);
    let mut out = base.rgba8.clone();
    if w == 0 || h == 0 || hud.width == 0 || hud.height == 0 {
        return RenderedFrame::from_rgba8(track, w, h, out, base.render_graph_blake3);
    }
    for y in 0..h {
        let hy = ((u64::from(y) * u64::from(hud.height)) / u64::from(h)) as u32;
        for x in 0..w {
            let hx = ((u64::from(x) * u64::from(hud.width)) / u64::from(w)) as u32;
            let hi = ((hy * hud.width + hx) * 4) as usize;
            let sa = u32::from(hud.pixels[hi + 3]);
            if sa == 0 {
                continue;
            }
            let bi = ((y * w + x) * 4) as usize;
            if sa == 255 {
                out[bi] = hud.pixels[hi];
                out[bi + 1] = hud.pixels[hi + 1];
                out[bi + 2] = hud.pixels[hi + 2];
                out[bi + 3] = 255;
            } else {
                let inv_a = 255 - sa;
                for c in 0..3 {
                    let sr = u32::from(hud.pixels[hi + c]);
                    let dr = u32::from(out[bi + c]);
                    out[bi + c] = ((sr * sa + dr * inv_a + 127) / 255) as u8;
                }
                let da = u32::from(out[bi + 3]);
                out[bi + 3] = (sa + (da * inv_a + 127) / 255).min(255) as u8;
            }
        }
    }
    RenderedFrame::from_rgba8(track, w, h, out, base.render_graph_blake3)
}

/// Detects headless SSH sessions lacking an interactive desktop compositor (such as GCP Windows
/// Server 2022 OpenSSH Session 0 or headless Linux SSH without `DISPLAY`/`WAYLAND_DISPLAY`).
#[cfg(any(target_os = "windows", target_os = "linux"))]
fn detect_headless_ssh_session() -> Option<&'static str> {
    #[cfg(target_os = "windows")]
    {
        let ssh = std::env::var_os("SSH_CONNECTION").is_some()
            || std::env::var_os("SSH_CLIENT").is_some()
            || std::env::var_os("SSH_TTY").is_some();
        let session_name = std::env::var("SESSIONNAME").unwrap_or_default();
        let has_interactive_session = session_name.eq_ignore_ascii_case("Console")
            || session_name.to_ascii_uppercase().starts_with("RDP-");
        if ssh && !has_interactive_session {
            return Some("Windows OpenSSH Session 0 (no interactive Console/RDP desktop)");
        }
        None
    }
    #[cfg(target_os = "linux")]
    {
        let has_display = std::env::var_os("DISPLAY").is_some_and(|v| !v.is_empty())
            || std::env::var_os("WAYLAND_DISPLAY").is_some_and(|v| !v.is_empty());
        if !has_display {
            return Some("Linux headless environment (no DISPLAY or WAYLAND_DISPLAY)");
        }
        None
    }
}

struct SmokeRtDriver {
    #[cfg(any(target_os = "macos", target_os = "windows", target_os = "linux"))]
    phase: u8,
    #[cfg(any(target_os = "macos", target_os = "windows", target_os = "linux"))]
    frames: Vec<RenderedFrame>,
    error: Option<String>,
    completed: bool,
    #[cfg(any(target_os = "windows", target_os = "linux"))]
    needs_headless_fallback: bool,
}

impl SmokeRtDriver {
    fn new() -> Self {
        Self {
            #[cfg(any(target_os = "macos", target_os = "windows", target_os = "linux"))]
            phase: 0,
            #[cfg(any(target_os = "macos", target_os = "windows", target_os = "linux"))]
            frames: Vec::with_capacity(2),
            error: None,
            completed: false,
            #[cfg(any(target_os = "windows", target_os = "linux"))]
            needs_headless_fallback: false,
        }
    }
}

struct PlayerApp {
    config: PlayerConfig,
    shader_path: PathBuf,
    rt_shader_path: PathBuf,
    anchor_path: PathBuf,
    som_dir: PathBuf,
    screenshot_dir: PathBuf,
    window: Option<Arc<Window>>,
    backend: Option<WindowSurfaceBackend>,
    shaders: CompiledShaderPair,
    #[cfg(target_os = "macos")]
    rt_shader: CompiledMetalHwRtShader,
    #[cfg(any(target_os = "windows", target_os = "linux"))]
    rt_shader: CompiledVulkanHwRtShaders,
    #[cfg(target_os = "macos")]
    rt_backend: Option<MetalRayTracingBackend>,
    #[cfg(any(target_os = "windows", target_os = "linux"))]
    rt_backend: Option<VulkanRayTracingBackend>,
    #[cfg(any(target_os = "windows", target_os = "linux"))]
    rt_init_error: Option<String>,
    rt_mode_active: bool,
    #[cfg_attr(
        not(any(target_os = "windows", target_os = "linux")),
        allow(dead_code)
    )]
    rt_pipeline_mode: VulkanRtPipelineMode,
    #[cfg(any(target_os = "macos", target_os = "windows", target_os = "linux"))]
    rt_frame_index: u32,
    #[cfg(any(target_os = "macos", target_os = "windows", target_os = "linux"))]
    rt_history_reset_pending: bool,
    watcher: Option<LiveAssetWatcher>,
    active_cartridge: CartridgeKind,
    qinghe: QingheMode,
    fps_mode: FpsShowcaseMode,
    pressed_keys: BTreeSet<KeyCode>,
    right_mouse_down: bool,
    last_cursor_px: Option<(f64, f64)>,
    clock: HostFrameClock,
    screenshot_seq: u32,
    smoke: Option<SmokeWindowDriver>,
    smoke_rt: Option<SmokeRtDriver>,
    fatal_error: Option<String>,
}

impl PlayerApp {
    fn new(config: PlayerConfig) -> Result<Self, String> {
        let shader_path = resolve_workspace_path(DEFAULT_SHADER_REL);
        let rt_shader_path = resolve_workspace_path(DEFAULT_RT_SHADER_REL);
        let scene_dir = config
            .scene_dir_override
            .clone()
            .unwrap_or_else(|| resolve_workspace_path(config.mission.scene_rel_dir()));
        let anchor_path = resolve_workspace_path(DIRECTOR_ANCHOR_REL);
        let som_dir = resolve_workspace_path(SOM_CAPTURE_DIR_REL);
        let screenshot_dir = resolve_workspace_path(SCREENSHOT_DIR_REL);

        let shaders = SlangCompiler::compile_pbr_dual_track_with_fallback(&shader_path)
            .map_err(|e| format!("failed to compile PBR shader: {e}"))?;
        #[cfg(target_os = "macos")]
        let rt_shader = SlangCompiler::compile_metal_hw_rt_with_fallback(&rt_shader_path)
            .map_err(|e| format!("failed to compile Metal HW RT shader: {e}"))?;
        #[cfg(any(target_os = "windows", target_os = "linux"))]
        let rt_shader = SlangCompiler::compile_vulkan_hw_rt_with_fallback(&rt_shader_path)
            .map_err(|e| format!("failed to compile Vulkan HW RT shader: {e}"))?;

        let watcher = if config.smoke_window
            || config.smoke_rt
            || config.smoke_living_world
            || config.smoke_campaign
        {
            None
        } else {
            LiveAssetWatcher::start(&scene_dir, &shader_path, &rt_shader_path)
        };

        #[cfg(target_os = "macos")]
        let rt_backend = match MetalRayTracingBackend::new_headless() {
            Ok(b) if b.capabilities().supports_raytracing => {
                let caps = b.capabilities();
                println!(
                    "[nomos-player] Metal HW RT ready :: {} | RT={} | MetalFXTemporal={} | Metal4FX={}",
                    caps.device_name,
                    caps.supports_raytracing,
                    caps.supports_metalfx_temporal_denoiser,
                    caps.supports_metal4_fx
                );
                Some(b)
            }
            Ok(b) => {
                eprintln!(
                    "[nomos-player] Metal device '{}' lacks hardware ray tracing; staying in Raster PBR",
                    b.device_name()
                );
                None
            }
            Err(err) => {
                eprintln!("[nomos-player] Metal HW RT init unavailable: {err}");
                None
            }
        };

        #[cfg(any(target_os = "windows", target_os = "linux"))]
        let (rt_backend, rt_init_error) = match VulkanRayTracingBackend::new_headless() {
            Ok(b)
                if b.capabilities().supports_ray_query
                    && b.capabilities().supports_acceleration_structure =>
            {
                let caps = b.capabilities();
                let va = &caps.vendor_accelerators;
                let sl_query = b.streamline_feature_query();
                println!(
                    "[nomos-player] Vulkan HW RT ready :: {} ({}, pci=0x{:04X}) | Vulkan {}.{}.{} (1.4={}) | RayQuery={} AS={} | CLAS={} MeshShader={} CoopMat={}/CoopMat2={}/CoopVec={} | StreamlineDLL={} (slInit={} DLSS_RR={} DLSS_SR={} DLSS_FG={} NRD={} FSR4={}) | denoiser={:?}",
                    caps.device_name,
                    caps.vendor.display_name(),
                    caps.pci_vendor_id,
                    caps.api_version_major,
                    caps.api_version_minor,
                    caps.api_version_patch,
                    caps.supports_vulkan_1_4,
                    caps.supports_ray_query,
                    caps.supports_acceleration_structure,
                    caps.supports_nv_clas,
                    caps.supports_mesh_shader,
                    caps.supports_cooperative_matrix,
                    caps.supports_cooperative_matrix2,
                    caps.supports_cooperative_vector,
                    va.streamline_dll_loaded,
                    va.sl_init_symbol_found,
                    va.dlss_rr_plugin_present,
                    va.dlss_sr_plugin_present,
                    va.dlss_fg_plugin_present,
                    va.nrd_library_present,
                    va.fsr4_library_present,
                    va.active_denoiser,
                );
                println!("[nomos-player] Streamline probe :: {}", sl_query.diagnostic);
                (Some(b), None)
            }
            Ok(b) => {
                let msg = format!(
                    "Vulkan device '{}' lacks VK_KHR_ray_query / VK_KHR_acceleration_structure",
                    b.device_name()
                );
                eprintln!("[nomos-player] {msg}; staying in Raster PBR");
                (None, Some(msg))
            }
            Err(err) => {
                let msg = format!("Vulkan HW RT init unavailable: {err}");
                eprintln!("[nomos-player] {msg}");
                (None, Some(msg))
            }
        };

        #[cfg(any(target_os = "macos", target_os = "windows", target_os = "linux"))]
        let rt_mode_active = (config.rt_enabled || config.smoke_rt) && rt_backend.is_some();
        #[cfg(not(any(target_os = "macos", target_os = "windows", target_os = "linux")))]
        let rt_mode_active = {
            if config.rt_enabled {
                eprintln!("[nomos-player] --rt requires macOS Metal or Windows/Linux Vulkan 1.4; staying in Raster PBR");
            }
            false
        };

        let qinghe = QingheMode::new_for_mission(
            config.mission,
            scene_dir.clone(),
            M01_INITIAL_MODERN_ROUNDS,
        );
        let fps_mode = FpsShowcaseMode::new();
        let active_cartridge = config.cartridge;
        let smoke = (config.smoke_window
            && !config.smoke_rt
            && !config.smoke_living_world
            && !config.smoke_campaign)
            .then(SmokeWindowDriver::new);
        let smoke_rt =
            (config.smoke_rt && !config.smoke_living_world && !config.smoke_campaign)
                .then(SmokeRtDriver::new);
        let rt_pipeline_mode = config.rt_pipeline;

        Ok(Self {
            config,
            shader_path,
            rt_shader_path,
            anchor_path,
            som_dir,
            screenshot_dir,
            window: None,
            backend: None,
            shaders,
            #[cfg(any(target_os = "macos", target_os = "windows", target_os = "linux"))]
            rt_shader,
            #[cfg(any(target_os = "macos", target_os = "windows", target_os = "linux"))]
            rt_backend,
            #[cfg(any(target_os = "windows", target_os = "linux"))]
            rt_init_error,
            rt_mode_active,
            rt_pipeline_mode,
            #[cfg(any(target_os = "macos", target_os = "windows", target_os = "linux"))]
            rt_frame_index: 0,
            #[cfg(any(target_os = "macos", target_os = "windows", target_os = "linux"))]
            rt_history_reset_pending: true,
            watcher,
            active_cartridge,
            qinghe,
            fps_mode,
            pressed_keys: BTreeSet::new(),
            right_mouse_down: false,
            last_cursor_px: None,
            clock: HostFrameClock::new(),
            screenshot_seq: 0,
            smoke,
            smoke_rt,
            fatal_error: None,
        })
    }

    fn active_rt_badge_label(&self) -> Option<&'static str> {
        if !self.rt_mode_active {
            return None;
        }
        #[cfg(target_os = "macos")]
        {
            Some(hud::METAL_RT_HUD_BADGE)
        }
        #[cfg(any(target_os = "windows", target_os = "linux"))]
        {
            let (vendor, resolved) = match self.rt_backend.as_ref() {
                Some(b) => {
                    let caps = b.capabilities();
                    (caps.vendor, self.rt_pipeline_mode.resolve_for_capabilities(caps))
                }
                None => (GpuVendorKind::Other(0), self.rt_pipeline_mode),
            };
            Some(hud::vulkan_rt_pipeline_hud_badge(vendor, resolved))
        }
        #[cfg(not(any(target_os = "macos", target_os = "windows", target_os = "linux")))]
        {
            None
        }
    }

    fn reset_rt_history(&mut self) {
        #[cfg(any(target_os = "macos", target_os = "windows", target_os = "linux"))]
        {
            self.rt_frame_index = 0;
            self.rt_history_reset_pending = true;
            if let Some(rt) = self.rt_backend.as_mut() {
                rt.reset_temporal_history();
            }
        }
    }

    fn toggle_rt_mode(&mut self) {
        #[cfg(target_os = "macos")]
        {
            if self.rt_backend.is_some() {
                self.rt_mode_active = !self.rt_mode_active;
                self.reset_rt_history();
                let msg = if self.rt_mode_active {
                    "RT: METAL-HW + METALFX ON"
                } else {
                    "RENDERER: RASTER PBR"
                };
                println!("[nomos-player] {msg}");
                self.clock.set_toast(msg, 2.5);
            } else {
                self.rt_mode_active = false;
                self.clock.set_toast("METAL HW RT UNAVAILABLE", 2.5);
            }
        }
        #[cfg(any(target_os = "windows", target_os = "linux"))]
        {
            if let Some(rt) = self.rt_backend.as_ref() {
                let caps = rt.capabilities();
                let resolved = self.rt_pipeline_mode.resolve_for_capabilities(caps);
                let badge = hud::vulkan_rt_pipeline_hud_badge(caps.vendor, resolved);
                self.rt_mode_active = !self.rt_mode_active;
                self.reset_rt_history();
                let msg = if self.rt_mode_active {
                    format!("{badge} ON")
                } else {
                    "RENDERER: RASTER PBR".to_owned()
                };
                println!("[nomos-player] {msg}");
                self.clock.set_toast(msg, 2.5);
            } else {
                self.rt_mode_active = false;
                self.clock.set_toast("VULKAN HW RT UNAVAILABLE", 2.5);
            }
        }
        #[cfg(not(any(target_os = "macos", target_os = "windows", target_os = "linux")))]
        {
            self.rt_mode_active = false;
            self.clock.set_toast("HW RT UNSUPPORTED PLATFORM", 2.5);
        }
    }

    fn cycle_vulkan_rt_pipeline(&mut self) {
        #[cfg(any(target_os = "windows", target_os = "linux"))]
        {
            let Some(rt) = self.rt_backend.as_ref() else {
                self.clock.set_toast("VULKAN HW RT UNAVAILABLE", 2.5);
                return;
            };
            let caps = rt.capabilities();
            let supported = caps.supported_pipeline_modes();
            if supported.is_empty() {
                return;
            }
            let current = self.rt_pipeline_mode.resolve_for_capabilities(caps);
            let next_idx = supported
                .iter()
                .position(|&m| m == current)
                .map_or(0, |i| (i + 1) % supported.len());
            let vendor = caps.vendor;
            let next_mode = supported[next_idx];
            self.rt_pipeline_mode = next_mode;
            self.rt_mode_active = true;
            self.reset_rt_history();
            let badge = hud::vulkan_rt_pipeline_hud_badge(vendor, next_mode);
            let msg = format!("{badge} ({})", next_mode.as_str());
            println!("[nomos-player] Switched Vulkan RT pipeline -> {msg}");
            self.clock.set_toast(msg, 2.5);
        }
        #[cfg(not(any(target_os = "windows", target_os = "linux")))]
        {
            let _ = self.rt_pipeline_mode;
            self.clock.set_toast("VK1.4 PIPELINES: WINDOWS/LINUX", 2.5);
        }
    }

    fn key_down(&self, code: KeyCode) -> bool {
        self.pressed_keys.contains(&code)
    }

    fn poll_hot_reload(&mut self) {
        let Some(watcher) = self.watcher.as_ref() else {
            return;
        };
        let (reload_scene, reload_pbr_shader, reload_rt_shader) = watcher.drain();
        if reload_scene {
            match self.qinghe.reload_scene_from_disk() {
                Ok(msg) => {
                    self.reset_rt_history();
                    println!("[hot-reload] {msg}");
                    self.clock.set_toast(msg, 3.0);
                }
                Err(err) => {
                    eprintln!("[hot-reload] scene reload error: {err}");
                    self.clock.set_toast("SCENE RELOAD ERR", 3.0);
                }
            }
        }
        if reload_pbr_shader {
            match SlangCompiler::compile_pbr_dual_track_with_fallback(&self.shader_path) {
                Ok(compiled) => {
                    let msg = format!("SHADER RELOADED ({}ms)", compiled.compile_duration_ms);
                    self.shaders = compiled;
                    println!("[hot-reload] {msg}");
                    self.clock.set_toast(msg, 3.0);
                }
                Err(err) => {
                    eprintln!("[hot-reload] shader compile error: {err}");
                    self.clock.set_toast("SHADER RELOAD ERR", 3.0);
                }
            }
        }
        if reload_rt_shader {
            #[cfg(target_os = "macos")]
            match SlangCompiler::compile_metal_hw_rt_with_fallback(&self.rt_shader_path) {
                Ok(compiled) => {
                    let msg = format!("RT SHADER RELOADED ({}ms)", compiled.compile_duration_ms);
                    self.rt_shader = compiled;
                    self.reset_rt_history();
                    println!("[hot-reload] {msg}");
                    self.clock.set_toast(msg, 3.0);
                }
                Err(err) => {
                    eprintln!("[hot-reload] RT shader compile error: {err}");
                    self.clock.set_toast("RT SHADER RELOAD ERR", 3.0);
                }
            }
            #[cfg(any(target_os = "windows", target_os = "linux"))]
            match SlangCompiler::compile_vulkan_hw_rt_with_fallback(&self.rt_shader_path) {
                Ok(compiled) => {
                    let msg = format!(
                        "VK RT SHADER RELOADED ({}ms)",
                        compiled.compile_duration_ms
                    );
                    self.rt_shader = compiled;
                    self.reset_rt_history();
                    println!("[hot-reload] {msg}");
                    self.clock.set_toast(msg, 3.0);
                }
                Err(err) => {
                    eprintln!("[hot-reload] Vulkan RT shader compile error: {err}");
                    self.clock.set_toast("VK RT SHADER RELOAD ERR", 3.0);
                }
            }
        }
    }

    fn apply_continuous_controls(&mut self, dt_s: f64, sim_steps: u32) {
        let dt_f = dt_s as f32;
        let yaw_step = ((1.85_f64 * dt_s) * 1_000_000.0) as i32;
        let pitch_step = ((1.35_f64 * dt_s) * 1_000_000.0) as i32;

        let mut dyaw = 0_i32;
        let mut dpitch = 0_i32;
        if self.key_down(KeyCode::ArrowLeft) || self.key_down(KeyCode::KeyQ) {
            dyaw += yaw_step;
        }
        if self.key_down(KeyCode::ArrowRight) || self.key_down(KeyCode::KeyZ) {
            dyaw -= yaw_step;
        }
        if self.key_down(KeyCode::ArrowUp) {
            dpitch += pitch_step;
        }
        if self.key_down(KeyCode::ArrowDown) {
            dpitch -= pitch_step;
        }

        let mut zoom_steps = 0.0_f32;
        if self.key_down(KeyCode::Equal) {
            zoom_steps += 2.5 * dt_f;
        }
        if self.key_down(KeyCode::Minus) {
            zoom_steps -= 2.5 * dt_f;
        }

        match self.active_cartridge {
            CartridgeKind::Qinghe => {
                if dyaw != 0 || dpitch != 0 {
                    self.qinghe.camera.orbit(dyaw, dpitch);
                }
                if zoom_steps != 0.0 {
                    self.qinghe.camera.zoom(zoom_steps);
                }

                let fwd = f64::from(i8::from(self.key_down(KeyCode::KeyW)) - i8::from(self.key_down(KeyCode::KeyS)));
                let right = f64::from(i8::from(self.key_down(KeyCode::KeyD)) - i8::from(self.key_down(KeyCode::KeyA)));

                if self.qinghe.camera.mode == CameraRigMode::FreeFlight {
                    let up = f32::from(i8::from(self.key_down(KeyCode::KeyE)) - i8::from(self.key_down(KeyCode::KeyC)));
                    self.qinghe
                        .camera
                        .step_free_flight((right as f32) * 10.0, up * 8.0, (fwd as f32) * 10.0, dt_f);
                    for _ in 0..sim_steps {
                        if let Some(msg) = self.qinghe.step_sim_tick(0, 0) {
                            self.reset_rt_history();
                            println!("[ai-director] {msg}");
                            self.clock.set_toast(msg, 3.0);
                        }
                    }
                } else {
                    let (mx, mz) = self.qinghe.camera.camera_relative_move_permille(right, fwd);
                    for _ in 0..sim_steps {
                        if let Some(msg) = self.qinghe.step_sim_tick(mx, mz) {
                            self.reset_rt_history();
                            println!("[ai-director] {msg}");
                            self.clock.set_toast(msg, 3.0);
                        }
                    }
                }
                self.qinghe.tick_visual_frame();
            }
            CartridgeKind::Fps => {
                if dyaw != 0 || dpitch != 0 {
                    self.fps_mode.orbit(dyaw, dpitch);
                }
                if zoom_steps != 0.0 {
                    self.fps_mode.zoom(zoom_steps);
                }
                if self.fps_mode.sub_mode == FpsSubMode::WarhorseGallop1000Km {
                    if self.key_down(KeyCode::KeyW) {
                        self.fps_mode.warhorse.adjust_speed(6.0 * dt_f);
                    }
                    if self.key_down(KeyCode::KeyS) {
                        self.fps_mode.warhorse.adjust_speed(-6.0 * dt_f);
                    }
                    if self.key_down(KeyCode::KeyA) {
                        self.fps_mode.warhorse.steer(yaw_step);
                    }
                    if self.key_down(KeyCode::KeyD) {
                        self.fps_mode.warhorse.steer(-yaw_step);
                    }
                }
                for _ in 0..sim_steps {
                    self.fps_mode.step_tick();
                }
            }
        }
    }

    fn build_current_snapshot_hud_and_cutaways(
        &self,
        width: u32,
        height: u32,
    ) -> (
        SceneRenderSnapshot,
        nomos_mcp::RgbaCanvas,
        Vec<MetalRtCutawayRoof>,
    ) {
        let fps = self.clock.current_fps;
        let toast = self.clock.active_toast();
        let rt_active = self.rt_mode_active;
        let rt_badge = self.active_rt_badge_label();
        match self.active_cartridge {
            CartridgeKind::Qinghe => {
                let (snap, cam) = self.qinghe.build_snapshot(width, height);
                let cutaways = self.qinghe.build_cutaway_roof_boxes(cam.origin);
                let cursor_norm = self.last_cursor_px.and_then(|(cx, cy)| {
                    self.backend.as_ref().map(|b| {
                        let (bw, bh) = b.size();
                        (
                            (cx as f32) / (bw.max(1) as f32),
                            (cy as f32) / (bh.max(1) as f32),
                        )
                    })
                });
                let hud_state = self
                    .qinghe
                    .build_hud_state(fps, toast, cursor_norm, rt_active, rt_badge);
                (snap, render_hud_canvas(&hud_state), cutaways)
            }
            CartridgeKind::Fps => {
                let snap = self.fps_mode.build_snapshot(width, height);
                let hud_state = self
                    .fps_mode
                    .build_hud_state(fps, toast, rt_active, rt_badge);
                (snap, render_hud_canvas(&hud_state), Vec::new())
            }
        }
    }

    fn build_current_snapshot_and_hud(
        &self,
        width: u32,
        height: u32,
    ) -> (SceneRenderSnapshot, nomos_mcp::RgbaCanvas) {
        let (snap, hud, _) = self.build_current_snapshot_hud_and_cutaways(width, height);
        (snap, hud)
    }

    fn resolve_capture_dir(&self) -> PathBuf {
        if self.config.capture_dir.is_absolute() || Path::new(DEFAULT_SHADER_REL).exists() {
            self.config.capture_dir.clone()
        } else {
            Path::new(env!("CARGO_MANIFEST_DIR"))
                .join("../..")
                .join(&self.config.capture_dir)
        }
    }

    fn capture_som_4in1(&mut self) {
        if self.active_cartridge != CartridgeKind::Qinghe {
            self.clock.set_toast("SOM AVAILABLE IN QINGHE", 2.5);
            return;
        }
        let Some(backend) = self.backend.as_mut() else {
            return;
        };
        let (snap, _) = self.qinghe.build_snapshot(560, 360);
        let rendered = backend.render_offscreen_with_hud(&self.shaders, &snap, None).ok();
        match inspect_scene(
            &self.qinghe.live_lockfile,
            self.qinghe.session.sim.tick(),
            &self.som_dir,
            560,
            360,
            rendered.as_ref(),
        ) {
            Ok(bundle) => {
                println!("[3D-SoM] captured 4-in-1 panel -> {}", bundle.som_4in1_composite_image_path);
                self.clock.set_toast("3D-SOM CAPTURED", 3.0);
            }
            Err(err) => {
                eprintln!("[3D-SoM] capture failed: {err}");
                self.clock.set_toast("3D-SOM ERR", 3.0);
            }
        }
    }

    #[cfg(target_os = "macos")]
    fn render_current_rt_frame(
        &mut self,
    ) -> Option<Result<(MetalRtRenderedFrame, nomos_mcp::RgbaCanvas), nomos_rhi::RhiError>> {
        if !self.rt_mode_active {
            return None;
        }
        let (snap, hud_canvas, cutaways) =
            self.build_current_snapshot_hud_and_cutaways(RT_RENDER_WIDTH, RT_RENDER_HEIGHT);
        let rt_backend = self.rt_backend.as_mut()?;
        let rt_cfg = MetalRtFrameConfig {
            frame_index: self.rt_frame_index,
            reset_history: self.rt_history_reset_pending,
            enable_metalfx_denoiser: true,
            capture_noisy_comparison: false,
            cutaway_roof_boxes: cutaways,
            ..MetalRtFrameConfig::default()
        };
        let rt_res = rt_backend.render_scene(&self.rt_shader, &snap, &rt_cfg);
        self.rt_history_reset_pending = false;
        self.rt_frame_index = self.rt_frame_index.wrapping_add(1);
        Some(rt_res.map(|rt| (rt, hud_canvas)))
    }

    #[cfg(any(target_os = "windows", target_os = "linux"))]
    fn render_current_rt_frame(
        &mut self,
    ) -> Option<Result<(VulkanRtRenderedFrame, nomos_mcp::RgbaCanvas), nomos_rhi::RhiError>> {
        if !self.rt_mode_active {
            return None;
        }
        let (snap, hud_canvas, cutaways) =
            self.build_current_snapshot_hud_and_cutaways(RT_RENDER_WIDTH, RT_RENDER_HEIGHT);
        let rt_backend = self.rt_backend.as_mut()?;
        let rt_cfg = VulkanRtFrameConfig {
            frame_index: self.rt_frame_index,
            reset_history: self.rt_history_reset_pending,
            enable_denoiser: true,
            capture_noisy_comparison: false,
            pipeline_mode: self.rt_pipeline_mode,
            cutaway_roof_boxes: cutaways,
            ..VulkanRtFrameConfig::default()
        };
        let rt_res = rt_backend.render_scene(&self.rt_shader, &snap, &rt_cfg);
        self.rt_history_reset_pending = false;
        self.rt_frame_index = self.rt_frame_index.wrapping_add(1);
        Some(rt_res.map(|rt| (rt, hud_canvas)))
    }

    fn save_screenshot_png(&mut self) {
        #[cfg(any(target_os = "macos", target_os = "windows", target_os = "linux"))]
        if let Some(rt_res) = self.render_current_rt_frame() {
            let Some(backend) = self.backend.as_mut() else {
                return;
            };
            match rt_res.and_then(|(rt, hud_canvas)| {
                backend.composite_rgba8_with_hud_offscreen(
                    &rt.frame.rgba8,
                    rt.frame.width,
                    rt.frame.height,
                    Some((&hud_canvas.pixels, HUD_WIDTH, HUD_HEIGHT)),
                )
            }) {
                Ok(frame) => {
                    self.screenshot_seq += 1;
                    let path = self
                        .screenshot_dir
                        .join(format!("nomos_player_rt_{:03}.png", self.screenshot_seq));
                    if let Err(err) = frame.write_png(&path) {
                        eprintln!("[screenshot] write failed: {err}");
                        self.clock.set_toast("PNG SAVE ERR", 3.0);
                    } else {
                        println!("[screenshot] saved RT -> {}", path.display());
                        self.clock
                            .set_toast(format!("SAVED RT PNG #{:03}", self.screenshot_seq), 3.0);
                    }
                }
                Err(err) => {
                    eprintln!("[screenshot] RT render failed: {err}");
                    self.clock.set_toast("RT PNG RENDER ERR", 3.0);
                }
            }
            return;
        }

        let (snap, hud_canvas) =
            self.build_current_snapshot_and_hud(self.config.width, self.config.height);
        let Some(backend) = self.backend.as_mut() else {
            return;
        };
        match backend.render_offscreen_with_hud(
            &self.shaders,
            &snap,
            Some((&hud_canvas.pixels, HUD_WIDTH, HUD_HEIGHT)),
        ) {
            Ok(frame) => {
                self.screenshot_seq += 1;
                let path = self
                    .screenshot_dir
                    .join(format!("nomos_player_{:03}.png", self.screenshot_seq));
                if let Err(err) = frame.write_png(&path) {
                    eprintln!("[screenshot] write failed: {err}");
                    self.clock.set_toast("PNG SAVE ERR", 3.0);
                } else {
                    println!("[screenshot] saved -> {}", path.display());
                    self.clock.set_toast(format!("SAVED PNG #{:03}", self.screenshot_seq), 3.0);
                }
            }
            Err(err) => {
                eprintln!("[screenshot] render failed: {err}");
                self.clock.set_toast("PNG RENDER ERR", 3.0);
            }
        }
    }

    fn handle_left_click_som_select(&mut self) {
        if self.active_cartridge != CartridgeKind::Qinghe || !self.qinghe.paused {
            return;
        }
        let Some((px, py)) = self.last_cursor_px else {
            return;
        };
        let Some(backend) = self.backend.as_ref() else {
            return;
        };
        let (bw, bh) = backend.size();
        if let Some(info) = self.qinghe.raycast_select_at_pixel(
            px as f32,
            py as f32,
            bw,
            bh,
            "Interactive Spacebar-Pause 3D-SoM Director Anchor",
        ) {
            match write_director_anchor_json(&self.anchor_path, &info.anchor, &info.entity_name) {
                Ok(()) => {
                    println!(
                        "[3D-SoM Anchor] selected [#{}] {} at {:?} -> {}",
                        info.anchor.selected_som_badge_id,
                        info.entity_name,
                        info.anchor.hit_world_pos.0,
                        self.anchor_path.display()
                    );
                    self.clock.set_toast(
                        format!(
                            "ANCHOR [#{}] {}",
                            info.anchor.selected_som_badge_id, info.entity_name
                        ),
                        3.5,
                    );
                }
                Err(err) => {
                    eprintln!("[3D-SoM Anchor] write failed: {err}");
                    self.clock.set_toast("ANCHOR WRITE ERR", 3.0);
                }
            }
        } else {
            self.clock.set_toast("NO ENTITY HIT", 2.0);
        }
    }

    /// Drives the 4 automated real-window smoke verification phases inside `RedrawRequested`.
    fn run_smoke_window_step(&mut self, event_loop: &ActiveEventLoop) {
        let phase = match self.smoke.as_ref() {
            Some(s) if !s.completed && s.error.is_none() => s.phase,
            _ => {
                event_loop.exit();
                return;
            }
        };

        let capture_dir = self.resolve_capture_dir();
        let (cap_w, cap_h) = (self.config.width, self.config.height);

        let step_result: Result<(String, RenderedFrame), String> = (|| {
            match phase {
                0 => {
                    // Phase 1: Tactical Top-Down live Mission 01 with scout moving & sentries patrolling + 3D vision cones
                    self.active_cartridge = CartridgeKind::Qinghe;
                    self.qinghe.reset();
                    self.qinghe.switch_camera_rig(CameraRigMode::Tactical);
                    for _ in 0..18 {
                        self.qinghe.step_sim_tick(-350, -920);
                        self.qinghe.tick_visual_frame();
                    }
                    self.clock.set_toast("SMOKE 1/4: QINGHE TACTICAL LIVE", 5.0);
                }
                1 => {
                    // Phase 2: Over-The-Shoulder + Roof Cutaway ON + Crouch ON + 1 suppressed rifle round (AMMO: 29/30)
                    self.active_cartridge = CartridgeKind::Qinghe;
                    self.qinghe.switch_camera_rig(CameraRigMode::OverTheShoulder);
                    if !self.qinghe.roof_cutaway_active {
                        self.qinghe.toggle_roof_cutaway();
                    }
                    self.qinghe.queue_crouch_toggle();
                    self.qinghe.step_sim_tick(0, -1000);
                    self.qinghe.queue_fire_suppressed();
                    self.qinghe.step_sim_tick(0, 0);
                    self.qinghe.tick_visual_frame();
                    if self.qinghe.session.scout_ammo().current_rounds != 29 {
                        return Err(format!(
                            "expected AMMO 29/30 after 1 suppressed shot, got {}",
                            self.qinghe.session.scout_ammo().current_rounds
                        ));
                    }
                    self.clock.set_toast("SMOKE 2/4: OTS CUTAWAY + FIRED 29/30", 5.0);
                }
                2 => {
                    // Phase 3: Spacebar Pause + real projected-pixel raycast selecting `watchtower_east` + director_anchor.json
                    self.active_cartridge = CartridgeKind::Qinghe;
                    self.qinghe.switch_camera_rig(CameraRigMode::Tactical);
                    if self.qinghe.roof_cutaway_active {
                        self.qinghe.toggle_roof_cutaway();
                    }
                    self.qinghe.paused = true;

                    let tower_rec = self
                        .qinghe
                        .live_lockfile
                        .entities
                        .iter()
                        .find(|e| e.id == "watchtower_east")
                        .ok_or_else(|| "watchtower_east missing from live lockfile".to_owned())?;
                    let center = WorldAabbUm::from_record(tower_rec).center_world_pos();
                    let cam = self.qinghe.current_camera_view();
                    let (px, py, _) = project_world_pos_to_pixel(
                        center,
                        cam.origin,
                        cam.target,
                        cam.fov_y_rad,
                        cap_w,
                        cap_h,
                    )
                    .ok_or_else(|| "watchtower_east did not project inside tactical viewport".to_owned())?;

                    let info = self
                        .qinghe
                        .raycast_select_at_pixel(
                            px,
                            py,
                            cap_w,
                            cap_h,
                            "Smoke-window Spacebar-Pause 3D-SoM selection on watchtower_east",
                        )
                        .ok_or_else(|| {
                            format!("raycast_select_entity missed watchtower_east at ({px:.1}, {py:.1})")
                        })?;
                    if info.entity_name != "watchtower_east" {
                        return Err(format!(
                            "expected raycast hit 'watchtower_east', got '{}'",
                            info.entity_name
                        ));
                    }
                    if info.anchor.selected_som_badge_id == 0 {
                        return Err("selected_som_badge_id must be > 0".to_owned());
                    }
                    write_director_anchor_json(&self.anchor_path, &info.anchor, &info.entity_name)?;
                    let written = fs::read_to_string(&self.anchor_path)
                        .map_err(|e| format!("read back director_anchor.json failed: {e}"))?;
                    let parsed_badge = validate_director_anchor_json(&written)?;
                    if parsed_badge != info.anchor.selected_som_badge_id {
                        return Err("director_anchor.json badge mismatch".to_owned());
                    }
                    self.clock.set_toast("SMOKE 3/4: 3D-SOM ANCHOR WATCHTOWER", 5.0);
                }
                3 => {
                    // Phase 4: 5,000 km LWC 10-25 cm Close-Up Articulated Carbine Inspection with pulled charging handle
                    self.active_cartridge = CartridgeKind::Fps;
                    self.fps_mode.sub_mode = FpsSubMode::CarbineInspect5000Km;
                    self.fps_mode.carbine.set_charging_handle_immediate(68_000);
                    self.fps_mode.carbine.inspect_distance_um = 250_000;
                    self.clock.set_toast("SMOKE 4/4: 5000KM BOLT PULLED", 5.0);
                }
                _ => unreachable!(),
            }

            let file_name = match phase {
                0 => "01_qinghe_tactical_live.png",
                1 => "02_qinghe_cutaway_ots.png",
                2 => "03_qinghe_paused_som_select.png",
                3 => "04_fps_5000km_closeup.png",
                _ => unreachable!(),
            };

            // 1. Present REAL frame to the live macOS Metal swapchain!
            let (surf_w, surf_h) = self
                .backend
                .as_ref()
                .ok_or_else(|| "Metal window surface not initialized".to_owned())?
                .size();
            let (surf_snap, surf_hud) = self.build_current_snapshot_and_hud(surf_w, surf_h);
            let present_info = self
                .backend
                .as_mut()
                .expect("backend")
                .render_and_present(
                    &self.shaders,
                    &surf_snap,
                    Some((&surf_hud.pixels, HUD_WIDTH, HUD_HEIGHT)),
                )
                .map_err(|e| format!("Metal swapchain present failed on phase {}: {e}", phase + 1))?;

            // 2. Render exact capture PNG through the exact same 3D+HUD Metal compositor!
            let (cap_snap, cap_hud) = self.build_current_snapshot_and_hud(cap_w, cap_h);
            let frame = self
                .backend
                .as_mut()
                .expect("backend")
                .render_offscreen_with_hud(
                    &self.shaders,
                    &cap_snap,
                    Some((&cap_hud.pixels, HUD_WIDTH, HUD_HEIGHT)),
                )
                .map_err(|e| format!("offscreen capture failed on phase {}: {e}", phase + 1))?;

            let out_path = capture_dir.join(file_name);
            frame
                .write_png(&out_path)
                .map_err(|e| format!("write PNG {} failed: {e}", out_path.display()))?;

            if frame.non_background_pixels <= 10_000 {
                return Err(format!(
                    "phase {} ({file_name}) rendered only {} non-bg pixels (must be > 10,000)",
                    phase + 1,
                    frame.non_background_pixels
                ));
            }

            println!(
                "[smoke-window] phase {}/4 PASS :: {} | swapchain={}x{} ({}/{}) | non_bg_px={} | draws={} | hud={}",
                phase + 1,
                out_path.display(),
                present_info.width,
                present_info.height,
                present_info.backend_name,
                present_info.adapter_name,
                frame.non_background_pixels,
                present_info.draw_count,
                present_info.hud_composited,
            );

            Ok((file_name.to_owned(), frame))
        })();

        match step_result {
            Ok((_name, frame)) => {
                let smoke = self.smoke.as_mut().expect("smoke driver");
                smoke.frames.push(frame);
                smoke.phase += 1;
                if smoke.phase >= 4 {
                    // Assert consecutive Qinghe frames have unmistakable visual deltas (MAD > 3/255)
                    let mad_12 = smoke.frames[0].mean_abs_rgb_diff(&smoke.frames[1]);
                    let mad_23 = smoke.frames[1].mean_abs_rgb_diff(&smoke.frames[2]);
                    let mad_13 = smoke.frames[0].mean_abs_rgb_diff(&smoke.frames[2]);
                    let threshold = 3.0_f32 / 255.0_f32;
                    println!(
                        "[smoke-window] visual diffs :: MAD(1,2)={:.4} ({:.2}/255), MAD(2,3)={:.4} ({:.2}/255), MAD(1,3)={:.4} ({:.2}/255)",
                        mad_12,
                        mad_12 * 255.0,
                        mad_23,
                        mad_23 * 255.0,
                        mad_13,
                        mad_13 * 255.0
                    );
                    if mad_12 <= threshold || mad_23 <= threshold || mad_13 <= threshold {
                        smoke.error = Some(format!(
                            "Qinghe frames did not differ enough (need > 3/255): MAD12={:.2}/255 MAD23={:.2}/255 MAD13={:.2}/255",
                            mad_12 * 255.0,
                            mad_23 * 255.0,
                            mad_13 * 255.0
                        ));
                    } else {
                        println!(
                            "[smoke-window] ALL 4 PHASES + {} VERIFIED PASS!",
                            self.anchor_path.display()
                        );
                        smoke.completed = true;
                    }
                    event_loop.exit();
                } else if let Some(w) = self.window.as_ref() {
                    w.request_redraw();
                }
            }
            Err(err) => {
                if let Some(smoke) = self.smoke.as_mut() {
                    smoke.error = Some(err);
                }
                event_loop.exit();
            }
        }
    }

    #[cfg(target_os = "macos")]
    fn execute_metal_smoke_rt_phase(
        &mut self,
        phase: u8,
        present_to_swapchain: bool,
    ) -> Result<RenderedFrame, String> {
        let capture_dir = self.resolve_capture_dir();

        match phase {
            0 => {
                self.active_cartridge = CartridgeKind::Qinghe;
                self.rt_mode_active = true;
                self.qinghe.reset();
                if self.qinghe.roof_cutaway_active {
                    self.qinghe.toggle_roof_cutaway();
                }
                self.qinghe.switch_camera_rig(CameraRigMode::Tactical);
                for _ in 0..18 {
                    self.qinghe.step_sim_tick(-350, -920);
                    self.qinghe.tick_visual_frame();
                }
                self.clock
                    .set_toast("SMOKE-RT 1/2: METAL-HW + METALFX", 5.0);
            }
            1 => {
                // Keep exact same Mission 01 camera & pose so 05 vs 06 is a crisp A/B proof
                // of Hardware BVH `ROOF_CUTAWAY_NO_LEAK` shadows with zero light leak!
                self.active_cartridge = CartridgeKind::Qinghe;
                self.rt_mode_active = true;
                if !self.qinghe.roof_cutaway_active {
                    self.qinghe.toggle_roof_cutaway();
                }
                self.clock
                    .set_toast("SMOKE-RT 2/2: BVH ROOF CUTAWAY", 5.0);
            }
            _ => unreachable!(),
        }

        let file_name = match phase {
            0 => "05_qinghe_metal_hw_rt_metalfx.png",
            1 => "06_qinghe_metal_hw_rt_cutaway.png",
            _ => unreachable!(),
        };

        self.reset_rt_history();
        let (snap, hud_canvas, cutaway_roofs) =
            self.build_current_snapshot_hud_and_cutaways(RT_RENDER_WIDTH, RT_RENDER_HEIGHT);
        if phase == 1 && cutaway_roofs.len() < 2 {
            return Err(format!(
                "expected >= 2 hardware BVH ROOF_CUTAWAY_NO_LEAK boxes in cutaway phase, got {}",
                cutaway_roofs.len()
            ));
        }

        let rt_backend = self.rt_backend.as_mut().ok_or_else(|| {
            "Apple Metal hardware ray tracing backend unavailable on this device".to_owned()
        })?;
        let caps = rt_backend.capabilities().clone();
        if !caps.supports_raytracing {
            return Err(format!(
                "Metal device '{}' reports supports_raytracing == false",
                caps.device_name
            ));
        }

        let mut converged: Option<MetalRtRenderedFrame> = None;
        for frame_idx in 0..SMOKE_RT_ACCUM_FRAMES {
            let cfg = MetalRtFrameConfig {
                frame_index: frame_idx,
                reset_history: frame_idx == 0,
                enable_metalfx_denoiser: true,
                capture_noisy_comparison: frame_idx + 1 == SMOKE_RT_ACCUM_FRAMES,
                cutaway_roof_boxes: cutaway_roofs.clone(),
                ..MetalRtFrameConfig::default()
            };
            let out = rt_backend
                .render_scene(&self.rt_shader, &snap, &cfg)
                .map_err(|e| {
                    format!(
                        "Metal HW RT render_scene failed (phase {}, frame {}): {e}",
                        phase + 1,
                        frame_idx
                    )
                })?;
            converged = Some(out);
        }
        let rt_out = converged.expect("at least 1 converged RT frame");

        if caps.supports_metalfx_temporal_denoiser
            && rt_out.denoiser_mode != MetalFxDenoiserMode::TemporalDenoisedScaler
        {
            return Err(format!(
                "expected MetalFxDenoiserMode::TemporalDenoisedScaler, got {:?}",
                rt_out.denoiser_mode
            ));
        }
        if rt_out.tlas_instance_count < 10 {
            return Err(format!(
                "expected tlas_instance_count >= 10, got {}",
                rt_out.tlas_instance_count
            ));
        }

        let (composited, present_summary) = if present_to_swapchain {
            let backend = self
                .backend
                .as_mut()
                .ok_or_else(|| "Metal window surface not initialized".to_owned())?;

            // 1. Present live Hardware RT + HUD frame to the native macOS Metal swapchain!
            let present_info = backend
                .present_rgba8_with_hud(
                    &rt_out.frame.rgba8,
                    rt_out.frame.width,
                    rt_out.frame.height,
                    Some((&hud_canvas.pixels, HUD_WIDTH, HUD_HEIGHT)),
                )
                .map_err(|e| {
                    format!(
                        "Metal swapchain present_rgba8_with_hud failed on phase {}: {e}",
                        phase + 1
                    )
                })?;

            // 2. Composite crisp RT + 2D HUD PNG offscreen via the exact same GPU blit+HUD pipeline!
            let composited = backend
                .composite_rgba8_with_hud_offscreen(
                    &rt_out.frame.rgba8,
                    rt_out.frame.width,
                    rt_out.frame.height,
                    Some((&hud_canvas.pixels, HUD_WIDTH, HUD_HEIGHT)),
                )
                .map_err(|e| {
                    format!(
                        "composite_rgba8_with_hud_offscreen failed on phase {}: {e}",
                        phase + 1
                    )
                })?;

            let summary = format!(
                "swapchain={}x{} hud={}",
                present_info.width, present_info.height, present_info.hud_composited
            );
            (composited, summary)
        } else {
            let composited = match self.backend.as_mut() {
                Some(backend) => backend
                    .composite_rgba8_with_hud_offscreen(
                        &rt_out.frame.rgba8,
                        rt_out.frame.width,
                        rt_out.frame.height,
                        Some((&hud_canvas.pixels, HUD_WIDTH, HUD_HEIGHT)),
                    )
                    .unwrap_or_else(|_| {
                        composite_hud_over_rgba8_fallback(
                            &rt_out.frame,
                            &hud_canvas,
                            RhiBackendTrack::MacOsMetal,
                        )
                    }),
                None => composite_hud_over_rgba8_fallback(
                    &rt_out.frame,
                    &hud_canvas,
                    RhiBackendTrack::MacOsMetal,
                ),
            };
            (composited, "present=offscreen_headless hud=true".to_owned())
        };

        if composited.non_background_pixels <= 50_000 {
            return Err(format!(
                "phase {} ({file_name}) rendered only {} non-bg pixels (must be > 50,000)",
                phase + 1,
                composited.non_background_pixels
            ));
        }

        let out_path = capture_dir.join(file_name);
        composited
            .write_png(&out_path)
            .map_err(|e| format!("write PNG {} failed: {e}", out_path.display()))?;

        let var_reduction_pct = if rt_out.noisy_luma_variance > 1e-9 {
            ((rt_out.noisy_luma_variance - rt_out.denoised_luma_variance)
                / rt_out.noisy_luma_variance)
                * 100.0
        } else {
            0.0
        };

        println!(
            "[smoke-rt] phase {}/2 PASS :: {} | {}x{} | device={} | denoiser={:?} | TLAS={} BLAS={} cutaways={} | luma_var={:.6}->{:.6} (reduction={:.1}%) | non_bg_px={} (rt={}) | {}",
            phase + 1,
            out_path.display(),
            composited.width,
            composited.height,
            caps.device_name,
            rt_out.denoiser_mode,
            rt_out.tlas_instance_count,
            rt_out.blas_count,
            cutaway_roofs.len(),
            rt_out.noisy_luma_variance,
            rt_out.denoised_luma_variance,
            var_reduction_pct,
            composited.non_background_pixels,
            rt_out.frame.non_background_pixels,
            present_summary,
        );

        Ok(composited)
    }

    #[cfg(target_os = "macos")]
    fn verify_metal_smoke_rt_pair(frames: &[RenderedFrame]) -> Result<(), String> {
        let mad_05_06 = frames[0].mean_abs_rgb_diff(&frames[1]);
        let threshold = 2.0_f32 / 255.0_f32;
        println!(
            "[smoke-rt] visual diff :: MAD(05,06)={:.4} ({:.2}/255, threshold > 2.00/255)",
            mad_05_06,
            mad_05_06 * 255.0
        );
        if mad_05_06 <= threshold {
            return Err(format!(
                "RT normal vs cutaway frames did not differ enough (need > 2/255): MAD={:.2}/255",
                mad_05_06 * 255.0
            ));
        }
        println!("[smoke-rt] ALL 2 HARDWARE RT + METALFX PHASES VERIFIED PASS!");
        Ok(())
    }

    #[cfg(target_os = "macos")]
    fn run_headless_metal_smoke_rt(&mut self) -> Result<(), String> {
        if self.backend.is_none() {
            if let Ok(offscreen) =
                WindowSurfaceBackend::new_offscreen(RT_RENDER_WIDTH, RT_RENDER_HEIGHT)
            {
                self.backend = Some(offscreen);
            }
        }
        let mut frames = Vec::with_capacity(2);
        for phase in 0..2_u8 {
            frames.push(self.execute_metal_smoke_rt_phase(phase, false)?);
        }
        Self::verify_metal_smoke_rt_pair(&frames)?;
        if let Some(smoke_rt) = self.smoke_rt.as_mut() {
            smoke_rt.frames = frames;
            smoke_rt.phase = 2;
            smoke_rt.completed = true;
        }
        Ok(())
    }

    /// Drives the 2-phase real-window Apple M4 Metal Hardware Ray Tracing + `MTLFXTemporalDenoisedScaler`
    /// verification (`--smoke-rt`) in both Normal and Hardware-BVH `ROOF_CUTAWAY_NO_LEAK` modes.
    #[cfg(target_os = "macos")]
    fn run_smoke_rt_step(&mut self, event_loop: &ActiveEventLoop) {
        let phase = match self.smoke_rt.as_ref() {
            Some(s) if !s.completed && s.error.is_none() => s.phase,
            _ => {
                event_loop.exit();
                return;
            }
        };

        match self.execute_metal_smoke_rt_phase(phase, true) {
            Ok(frame) => {
                let smoke_rt = self.smoke_rt.as_mut().expect("smoke_rt driver");
                smoke_rt.frames.push(frame);
                smoke_rt.phase += 1;
                if smoke_rt.phase >= 2 {
                    match Self::verify_metal_smoke_rt_pair(&smoke_rt.frames) {
                        Ok(()) => smoke_rt.completed = true,
                        Err(err) => smoke_rt.error = Some(err),
                    }
                    event_loop.exit();
                } else if let Some(w) = self.window.as_ref() {
                    w.request_redraw();
                }
            }
            Err(err) => {
                if let Some(smoke_rt) = self.smoke_rt.as_mut() {
                    smoke_rt.error = Some(err);
                }
                event_loop.exit();
            }
        }
    }

    /// Executes one phase (`0` = Normal, `1` = Hardware BVH `ROOF_CUTAWAY_NO_LEAK`) of the
    /// 8-frame Vulkan 1.4 Hardware Ray Tracing + Temporal Compute Denoiser verification suite,
    /// supporting both live windowed presentation and Session-0 offscreen GPU compositing.
    #[cfg(any(target_os = "windows", target_os = "linux"))]
    fn execute_vulkan_smoke_rt_phase(
        &mut self,
        phase: u8,
        present_to_swapchain: bool,
    ) -> Result<RenderedFrame, String> {
        let capture_dir = self.resolve_capture_dir();

        // Ensure real Vulkan 1.4 HW RT backend is initialized before building HUD badge & rendering.
        if self.rt_backend.is_none() {
            match VulkanRayTracingBackend::new_headless() {
                Ok(b) => {
                    self.rt_backend = Some(b);
                    self.rt_init_error = None;
                }
                Err(err) => {
                    let detail = self
                        .rt_init_error
                        .clone()
                        .unwrap_or_else(|| err.to_string());
                    return Err(format!(
                        "Vulkan 1.4 hardware ray tracing backend unavailable: {detail}"
                    ));
                }
            }
        }

        let badge = self
            .rt_backend
            .as_ref()
            .map_or("RT:VULKAN-RT", |b| {
                let caps = b.capabilities();
                hud::vulkan_rt_pipeline_hud_badge(
                    caps.vendor,
                    self.rt_pipeline_mode.resolve_for_capabilities(caps),
                )
            });

        match phase {
            0 => {
                self.active_cartridge = CartridgeKind::Qinghe;
                self.rt_mode_active = true;
                self.qinghe.reset();
                if self.qinghe.roof_cutaway_active {
                    self.qinghe.toggle_roof_cutaway();
                }
                self.qinghe.switch_camera_rig(CameraRigMode::Tactical);
                for _ in 0..18 {
                    self.qinghe.step_sim_tick(-350, -920);
                    self.qinghe.tick_visual_frame();
                }
                self.clock
                    .set_toast(format!("SMOKE-RT 1/2: {badge}"), 5.0);
            }
            1 => {
                // Keep exact same Mission 01 camera & pose so 05 vs 06 is a crisp A/B proof
                // of Hardware BVH `ROOF_CUTAWAY_NO_LEAK (0b10)` shadows with zero light leak!
                self.active_cartridge = CartridgeKind::Qinghe;
                self.rt_mode_active = true;
                if !self.qinghe.roof_cutaway_active {
                    self.qinghe.toggle_roof_cutaway();
                }
                self.clock
                    .set_toast("SMOKE-RT 2/2: BVH ROOF CUTAWAY", 5.0);
            }
            _ => unreachable!(),
        }

        let file_name = match phase {
            0 => "05_qinghe_vulkan_hw_rt.png",
            1 => "06_qinghe_vulkan_hw_rt_cutaway.png",
            _ => unreachable!(),
        };

        self.reset_rt_history();
        let (snap, hud_canvas, cutaway_roofs) =
            self.build_current_snapshot_hud_and_cutaways(RT_RENDER_WIDTH, RT_RENDER_HEIGHT);
        if phase == 1 && cutaway_roofs.len() < 2 {
            return Err(format!(
                "expected >= 2 hardware BVH ROOF_CUTAWAY_NO_LEAK boxes in cutaway phase, got {}",
                cutaway_roofs.len()
            ));
        }

        let rt_backend = self
            .rt_backend
            .as_mut()
            .expect("Vulkan HW RT backend initialized above");
        let caps = rt_backend.capabilities().clone();
        if !caps.supports_ray_query || !caps.supports_acceleration_structure {
            return Err(format!(
                "Vulkan device '{}' lacks required VK_KHR_ray_query ({}) / VK_KHR_acceleration_structure ({})",
                caps.device_name, caps.supports_ray_query, caps.supports_acceleration_structure
            ));
        }

        let mut converged: Option<VulkanRtRenderedFrame> = None;
        for frame_idx in 0..SMOKE_RT_ACCUM_FRAMES {
            let cfg = VulkanRtFrameConfig {
                frame_index: frame_idx,
                reset_history: frame_idx == 0,
                enable_denoiser: true,
                capture_noisy_comparison: frame_idx + 1 == SMOKE_RT_ACCUM_FRAMES,
                pipeline_mode: self.rt_pipeline_mode,
                cutaway_roof_boxes: cutaway_roofs.clone(),
                ..VulkanRtFrameConfig::default()
            };
            let out = rt_backend
                .render_scene(&self.rt_shader, &snap, &cfg)
                .map_err(|e| {
                    format!(
                        "Vulkan HW RT render_scene failed (phase {}, frame {}): {e}",
                        phase + 1,
                        frame_idx
                    )
                })?;
            converged = Some(out);
        }
        let rt_out = converged.expect("at least 1 converged Vulkan RT frame");

        if rt_out.tlas_instance_count < 10 {
            return Err(format!(
                "expected tlas_instance_count >= 10, got {}",
                rt_out.tlas_instance_count
            ));
        }
        if rt_out.blas_count == 0 {
            return Err("expected blas_count >= 1".to_owned());
        }

        let mut present_summary = "present=offscreen_headless hud=true".to_owned();
        if present_to_swapchain {
            if let Some(backend) = self.backend.as_mut() {
                match backend.present_rgba8_with_hud(
                    &rt_out.frame.rgba8,
                    rt_out.frame.width,
                    rt_out.frame.height,
                    Some((&hud_canvas.pixels, HUD_WIDTH, HUD_HEIGHT)),
                ) {
                    Ok(info) => {
                        present_summary = format!(
                            "swapchain={}x{} ({}/{}) hud={}",
                            info.width,
                            info.height,
                            info.backend_name,
                            info.adapter_name,
                            info.hud_composited
                        );
                    }
                    Err(err) => {
                        println!(
                            "[smoke-rt] swapchain present unavailable on phase {} ({err}); falling back to WindowSurfaceBackend::new_offscreen({RT_RENDER_WIDTH}, {RT_RENDER_HEIGHT}).",
                            phase + 1
                        );
                        self.backend =
                            WindowSurfaceBackend::new_offscreen(RT_RENDER_WIDTH, RT_RENDER_HEIGHT)
                                .ok();
                    }
                }
            }
        }

        if self.backend.is_none() {
            self.backend =
                WindowSurfaceBackend::new_offscreen(RT_RENDER_WIDTH, RT_RENDER_HEIGHT).ok();
        }

        let composited = match self.backend.as_mut() {
            Some(backend) => match backend.composite_rgba8_with_hud_offscreen(
                &rt_out.frame.rgba8,
                rt_out.frame.width,
                rt_out.frame.height,
                Some((&hud_canvas.pixels, HUD_WIDTH, HUD_HEIGHT)),
            ) {
                Ok(frame) => frame,
                Err(err) => {
                    println!(
                        "[smoke-rt] GPU offscreen HUD composite unavailable ({err}); using deterministic RGBA8 HUD compositor fallback."
                    );
                    composite_hud_over_rgba8_fallback(
                        &rt_out.frame,
                        &hud_canvas,
                        RhiBackendTrack::WindowsVulkan14,
                    )
                }
            },
            None => composite_hud_over_rgba8_fallback(
                &rt_out.frame,
                &hud_canvas,
                RhiBackendTrack::WindowsVulkan14,
            ),
        };

        if composited.non_background_pixels <= 50_000 {
            return Err(format!(
                "phase {} ({file_name}) rendered only {} non-bg pixels (must be > 50,000)",
                phase + 1,
                composited.non_background_pixels
            ));
        }

        let out_path = capture_dir.join(file_name);
        composited
            .write_png(&out_path)
            .map_err(|e| format!("write PNG {} failed: {e}", out_path.display()))?;

        let va = &caps.vendor_accelerators;
        let var_reduction_pct = if rt_out.noisy_luma_variance > 1e-9 {
            ((rt_out.noisy_luma_variance - rt_out.denoised_luma_variance)
                / rt_out.noisy_luma_variance)
                * 100.0
        } else {
            0.0
        };

        println!(
            "[smoke-rt] phase {}/2 PASS :: {} | {}x{} | device={} | vendor={} (pci=0x{:04X}) | Vulkan={}.{}.{} (1.4={}) | mode={} | CLAS={} (c={}) MeshShader={} (m={}) SER={} (p={}) CoopMat={}/CoopMat2={}/CoopVec={} | StreamlineDLL={} (slInit={} DLSS_RR={} DLSS_SR={} DLSS_FG={} NRD={} FSR4={} path={}) | denoiser={:?} | TLAS={} BLAS={} cutaways={} | luma_var={:.6}->{:.6} (reduction={:.1}%) | non_bg_px={} (rt={}) | {}",
            phase + 1,
            out_path.display(),
            composited.width,
            composited.height,
            caps.device_name,
            caps.vendor.display_name(),
            caps.pci_vendor_id,
            caps.api_version_major,
            caps.api_version_minor,
            caps.api_version_patch,
            caps.supports_vulkan_1_4,
            rt_out.active_pipeline_mode.as_str(),
            caps.supports_nv_clas,
            rt_out.clas_cluster_count,
            caps.supports_mesh_shader,
            rt_out.meshlet_draw_count,
            caps.supports_nv_ser,
            rt_out.ser_reordered_passes,
            caps.supports_cooperative_matrix,
            caps.supports_cooperative_matrix2,
            caps.supports_cooperative_vector,
            va.streamline_dll_loaded,
            va.sl_init_symbol_found,
            va.dlss_rr_plugin_present,
            va.dlss_sr_plugin_present,
            va.dlss_fg_plugin_present,
            va.nrd_library_present,
            va.fsr4_library_present,
            va.streamline_sdk_path.as_deref().unwrap_or("none"),
            rt_out.denoiser_mode,
            rt_out.tlas_instance_count,
            rt_out.blas_count,
            cutaway_roofs.len(),
            rt_out.noisy_luma_variance,
            rt_out.denoised_luma_variance,
            var_reduction_pct,
            composited.non_background_pixels,
            rt_out.frame.non_background_pixels,
            present_summary,
        );

        Ok(composited)
    }

    #[cfg(any(target_os = "windows", target_os = "linux"))]
    fn verify_vulkan_smoke_rt_pair(frames: &[RenderedFrame]) -> Result<(), String> {
        let mad_05_06 = frames[0].mean_abs_rgb_diff(&frames[1]);
        let threshold = 2.0_f32 / 255.0_f32;
        println!(
            "[smoke-rt] visual diff :: MAD(05,06)={:.4} ({:.2}/255, threshold > 2.00/255)",
            mad_05_06,
            mad_05_06 * 255.0
        );
        if mad_05_06 <= threshold {
            return Err(format!(
                "Vulkan RT normal vs cutaway frames did not differ enough (need > 2/255): MAD={:.2}/255",
                mad_05_06 * 255.0
            ));
        }
        println!("[smoke-rt] ALL 2 VULKAN 1.4 HARDWARE RT PHASES VERIFIED PASS!");
        Ok(())
    }

    /// Session-0 headless-safe `--smoke-rt` executor using `WindowSurfaceBackend::new_offscreen`
    /// + `VulkanRayTracingBackend::new_headless` + `composite_rgba8_with_hud_offscreen`.
    #[cfg(any(target_os = "windows", target_os = "linux"))]
    fn run_headless_vulkan_smoke_rt(&mut self) -> Result<(), String> {
        if self.backend.is_none() {
            match WindowSurfaceBackend::new_offscreen(RT_RENDER_WIDTH, RT_RENDER_HEIGHT) {
                Ok(offscreen) => {
                    println!(
                        "[smoke-rt] Offscreen GPU compositor ready :: {} ({}) | {}x{}",
                        offscreen.adapter_name(),
                        offscreen.backend_name(),
                        RT_RENDER_WIDTH,
                        RT_RENDER_HEIGHT
                    );
                    self.backend = Some(offscreen);
                }
                Err(err) => {
                    println!(
                        "[smoke-rt] WindowSurfaceBackend::new_offscreen unavailable ({err}); using deterministic RGBA8 HUD compositor fallback."
                    );
                }
            }
        }

        let mut frames = Vec::with_capacity(2);
        for phase in 0..2_u8 {
            frames.push(self.execute_vulkan_smoke_rt_phase(phase, false)?);
        }
        Self::verify_vulkan_smoke_rt_pair(&frames)?;
        if let Some(smoke_rt) = self.smoke_rt.as_mut() {
            smoke_rt.frames = frames;
            smoke_rt.phase = 2;
            smoke_rt.completed = true;
            smoke_rt.needs_headless_fallback = false;
        }
        Ok(())
    }

    /// Drives the 2-phase real-window Vulkan 1.4 Hardware Ray Tracing verification (`--smoke-rt`).
    #[cfg(any(target_os = "windows", target_os = "linux"))]
    fn run_smoke_rt_step(&mut self, event_loop: &ActiveEventLoop) {
        let phase = match self.smoke_rt.as_ref() {
            Some(s) if !s.completed && s.error.is_none() => s.phase,
            _ => {
                event_loop.exit();
                return;
            }
        };

        match self.execute_vulkan_smoke_rt_phase(phase, true) {
            Ok(frame) => {
                let smoke_rt = self.smoke_rt.as_mut().expect("smoke_rt driver");
                smoke_rt.frames.push(frame);
                smoke_rt.phase += 1;
                if smoke_rt.phase >= 2 {
                    match Self::verify_vulkan_smoke_rt_pair(&smoke_rt.frames) {
                        Ok(()) => smoke_rt.completed = true,
                        Err(err) => smoke_rt.error = Some(err),
                    }
                    event_loop.exit();
                } else if let Some(w) = self.window.as_ref() {
                    w.request_redraw();
                }
            }
            Err(err) => {
                if let Some(smoke_rt) = self.smoke_rt.as_mut() {
                    smoke_rt.error = Some(err);
                }
                event_loop.exit();
            }
        }
    }

    #[cfg(not(any(target_os = "macos", target_os = "windows", target_os = "linux")))]
    fn run_smoke_rt_step(&mut self, event_loop: &ActiveEventLoop) {
        println!("[smoke-rt] Hardware ray tracing requires macOS Metal or Windows/Linux Vulkan 1.4; skipping.");
        if let Some(smoke_rt) = self.smoke_rt.as_mut() {
            smoke_rt.completed = true;
        }
        event_loop.exit();
    }

    fn capture_living_world_frame(
        &mut self,
        out_dir: &Path,
        file_name: &str,
        w: u32,
        h: u32,
    ) -> Result<RenderedFrame, String> {
        let (snap, hud_canvas) = self.build_current_snapshot_and_hud(w, h);
        let frame = match self.backend.as_mut() {
            Some(backend) => backend
                .render_offscreen_with_hud(
                    &self.shaders,
                    &snap,
                    Some((&hud_canvas.pixels, HUD_WIDTH, HUD_HEIGHT)),
                )
                .map_err(|e| format!("offscreen render failed for {file_name}: {e}"))?,
            None => {
                let base_rgba = [20_u8, 28, 38, 255].repeat((w * h) as usize);
                let base = RenderedFrame::from_rgba8(
                    RhiBackendTrack::WebGpuDistilled,
                    w,
                    h,
                    base_rgba,
                    [0_u8; 32],
                );
                composite_hud_over_rgba8_fallback(&base, &hud_canvas, RhiBackendTrack::WebGpuDistilled)
            }
        };
        let out_path = out_dir.join(file_name);
        frame
            .write_png(&out_path)
            .map_err(|e| format!("write PNG {} failed: {e}", out_path.display()))?;
        Ok(frame)
    }

    /// Headless cross-platform verification suite for Milestone B (`--smoke-living-world`):
    /// exercises `F6/F7` BLAKE3 Save/Load + `v1->v3` migration + tamper rejection, `F8` Time-Travel
    /// Rewind + post-rewind continuation, and `F9` CaMeL 4-Gate AI Director defense + `T+30`
    /// atomic dynamic barricade activation, writing 4 HUD-composited PNGs.
    fn run_headless_smoke_living_world(&mut self) -> Result<(), String> {
        let capture_dir = self.resolve_capture_dir();
        fs::create_dir_all(&capture_dir)
            .map_err(|e| format!("create capture dir '{}': {e}", capture_dir.display()))?;
        let save_v3_path = capture_dir.join("smoke_quicksave_v3.ron");
        let save_v1_path = capture_dir.join("smoke_legacy_v1.ron");
        let (cap_w, cap_h) = (self.config.width, self.config.height);

        let gpu_available = match WindowSurfaceBackend::new_offscreen(cap_w, cap_h) {
            Ok(offscreen) => {
                println!(
                    "[smoke-living-world] Offscreen GPU ready :: {} ({}) | {}x{}",
                    offscreen.adapter_name(),
                    offscreen.backend_name(),
                    cap_w,
                    cap_h
                );
                self.backend = Some(offscreen);
                true
            }
            Err(err) => {
                println!(
                    "[smoke-living-world] GPU adapter unavailable ({err}); using HUD compositor fallback."
                );
                false
            }
        };

        self.active_cartridge = CartridgeKind::Qinghe;
        self.rt_mode_active = false;
        self.qinghe.reset();
        self.qinghe.switch_camera_rig(CameraRigMode::Tactical);
        self.qinghe.set_save_path(save_v3_path);

        // Phase 1: F6 Save v3 + v1->v3 migration + tamper rejection + F7 bit-exact Load.
        self.qinghe.queue_crouch_toggle();
        for t in 0..40_u32 {
            if t == 20 {
                self.qinghe.queue_fire_suppressed();
            }
            let _ = self.qinghe.step_sim_tick(0, -400);
            self.qinghe.tick_visual_frame();
        }
        let scout_pos_t40 = self.qinghe.session.scout_transform().position;
        let (_, saved_tick, saved_blake3) = self.qinghe.quicksave_v3()?;
        if saved_tick != Tick(40) || self.qinghe.session.scout_ammo().current_rounds != 29 {
            return Err(format!(
                "phase 1 save state mismatch: tick={} ammo={}",
                saved_tick.0,
                self.qinghe.session.scout_ammo().current_rounds
            ));
        }

        // Verify v1->v3 chained migration and tampered-save BLAKE3 rejection.
        let v1_env = write_legacy_v1_save_fixture(&save_v1_path, Tick(12), -2, 0, -4, 27)?;
        let mig_reg = build_qinghe_save_migration_registry();
        let mig_out = mig_reg
            .migrate(&v1_env, SAVE_SCHEMA_V3)
            .map_err(|e| format!("v1->v3 migration failed: {e}"))?;
        if mig_out.applied_steps.len() != 2 {
            return Err(format!(
                "expected 2 migration hops (v1->v2->v3), got {}",
                mig_out.applied_steps.len()
            ));
        }
        let mut tampered = v1_env;
        tampered.payload_ron = tampered.payload_ron.replace("27", "99");
        if mig_reg.migrate(&tampered, SAVE_SCHEMA_V3).is_ok() {
            return Err("tampered save envelope bypassed BLAKE3 integrity gate!".to_owned());
        }

        // Diverge forward to T=75, then F7 QuickLoad back to T=40 bit-exact!
        for t in 0..35_u32 {
            if t == 10 || t == 25 {
                self.qinghe.queue_fire_suppressed();
            }
            let _ = self.qinghe.step_sim_tick(0, -300);
        }
        if self.qinghe.session.sim.tick() != Tick(75)
            || self.qinghe.session.scout_ammo().current_rounds != 27
        {
            return Err("expected diverged state T=75 AMMO=27 before F7 load".to_owned());
        }
        let (src_ver, hops, restored_tick, bit_exact) = self.qinghe.quickload_with_migration()?;
        if src_ver != SAVE_SCHEMA_V3
            || hops != 0
            || restored_tick != Tick(40)
            || !bit_exact
            || self.qinghe.session.scout_ammo().current_rounds != 29
            || self.qinghe.session.scout_transform().position != scout_pos_t40
            || self.qinghe.session.sim.state_hash_blake3() != saved_blake3
        {
            return Err("phase 1 F7 quickload failed bit-exact restoration invariant".to_owned());
        }
        self.clock
            .set_toast("LW 1/4: F6/F7 V3 EXACT + V1->V3 OK", 5.0);
        let f1 = self.capture_living_world_frame(
            &capture_dir,
            "01_living_world_save_load.png",
            cap_w,
            cap_h,
        )?;
        println!(
            "[smoke-living-world] phase 1/4 PASS :: F6/F7 v3 bit-exact T=40 AMMO=29/30 | v1->v3 hops=2 tamper_rejected=true | non_bg_px={}",
            f1.non_background_pixels
        );

        // Phase 2: Step T=40->110 (fire at T=85), F8 Rewind 60 ticks -> T=50 bit-exact, then branch +5 ticks -> T=55.
        let mut recorded_hash_t50 = [0_u8; 32];
        for t in 41..=110_u32 {
            if t == 85 {
                self.qinghe.queue_fire_suppressed();
            }
            let _ = self.qinghe.step_sim_tick(0, -200);
            if t == 50 {
                recorded_hash_t50 = self.qinghe.session.sim.state_hash_blake3();
            }
        }
        let (from_t, to_t, replayed, rewound_hash) =
            self.qinghe.rewind_time_travel(TIME_TRAVEL_REWIND_TICKS)?;
        if from_t != Tick(110)
            || to_t != Tick(50)
            || rewound_hash != recorded_hash_t50
            || self.qinghe.session.sim.state_hash_blake3() != recorded_hash_t50
            || self.qinghe.session.scout_ammo().current_rounds != 29
        {
            return Err(format!(
                "phase 2 F8 rewind mismatch: from={} to={} ammo={}",
                from_t.0,
                to_t.0,
                self.qinghe.session.scout_ammo().current_rounds
            ));
        }
        for _ in 0..5 {
            let _ = self.qinghe.step_sim_tick(250, -250);
            self.qinghe.tick_visual_frame();
        }
        if self.qinghe.session.sim.tick() != Tick(55) {
            return Err("expected tick 55 after branching forward from F8 rewind".to_owned());
        }
        self.clock
            .set_toast(format!("LW 2/4: F8 REWIND 110->50 ({replayed}R)"), 5.0);
        let f2 = self.capture_living_world_frame(
            &capture_dir,
            "02_living_world_rewind.png",
            cap_w,
            cap_h,
        )?;
        println!(
            "[smoke-living-world] phase 2/4 PASS :: F8 rewind T:110->50 replayed={replayed} bit_exact=true resumed->T:55 | non_bg_px={}",
            f2.non_background_pixels
        );

        // Phase 3: CaMeL 4-Gate adversarial check + valid F9 T+30 AI Director proposal staged at T=55 -> T=85.
        let audit = self
            .qinghe
            .living_world
            .probe_camel_injection_defense(&self.qinghe.session)?;
        if self.qinghe.session.scout_ammo().current_rounds != 29 {
            return Err("adversarial CaMeL probe mutated player ammo!".to_owned());
        }
        let (staged, staged_toast) = self.qinghe.trigger_ai_director_event()?;
        if staged.is_fallback
            || staged.transaction.activate_at_tick != Tick(85)
            || staged.curtain_elapsed_us >= CURTAIN_BUFFER_BUDGET_US
        {
            return Err(format!(
                "phase 3 AI director staging invalid: fallback={} activate_at={} curtain_us={}",
                staged.is_fallback, staged.transaction.activate_at_tick.0, staged.curtain_elapsed_us
            ));
        }
        for _ in 0..12 {
            if self.qinghe.step_sim_tick(0, 0).is_some() {
                return Err("AI patch activated prematurely before T+30!".to_owned());
            }
            self.qinghe.tick_visual_frame();
        }
        self.clock.set_toast(staged_toast, 5.0);
        let f3 = self.capture_living_world_frame(
            &capture_dir,
            "03_living_world_ai_staged.png",
            cap_w,
            cap_h,
        )?;
        println!(
            "[smoke-living-world] phase 3/4 PASS :: CaMeL(g2_ammo={} g2_inv={} g3_raw={} g4_l2={}) | F9 staged TX#{} -> T:85 (curtain={}us) | at T:67 non_bg_px={}",
            audit.gate2_grant_ammo_blocked,
            audit.gate2_invincible_blocked,
            audit.gate3_raw_text_rejected,
            audit.gate4_l2_fallback_triggered,
            staged.transaction.transaction_id,
            staged.curtain_elapsed_us,
            f3.non_background_pixels
        );

        // Phase 4: Step remaining 18 ticks to T=85 -> atomic barricade activation + valid navmesh detour.
        let mut activated_msg = None;
        for step in 0..18_u32 {
            let msg = self.qinghe.step_sim_tick(0, 0);
            self.qinghe.tick_visual_frame();
            if step < 17 && msg.is_some() {
                return Err(format!("AI patch activated early on tick {}", 68 + step));
            }
            if step == 17 {
                activated_msg = msg;
            }
        }
        let Some(act_msg) = activated_msg else {
            return Err("AI patch failed to activate atomically at Tick(85)".to_owned());
        };
        if self.qinghe.living_world.active_barricades.len() != 1
            || !self
                .qinghe
                .live_lockfile
                .entities
                .iter()
                .any(|e| e.id.starts_with("ai_barricade_"))
            || !self
                .qinghe
                .session
                .occluders
                .iter()
                .any(|o| o.entity_id.starts_with("ai_barricade_"))
        {
            return Err("activated barricade missing from lockfile or occluders".to_owned());
        }
        let detour = self
            .qinghe
            .living_world
            .live_nav_cache
            .find_path(&NavCorridorQuery {
                start: WorldPos::ZERO,
                goal: WorldPos::from_meters_i64(0, 0, -17).expect("valid goal"),
                agent_radius_um: DEFAULT_AGENT_RADIUS_UM,
            })
            .ok_or_else(|| "post-activation navmesh A* found no path around barricade".to_owned())?;
        if detour.len() < 2 {
            return Err("post-activation navmesh path degenerate".to_owned());
        }
        self.clock.set_toast(act_msg, 5.0);
        let f4 = self.capture_living_world_frame(
            &capture_dir,
            "04_living_world_ai_activated.png",
            cap_w,
            cap_h,
        )?;
        println!(
            "[smoke-living-world] phase 4/4 PASS :: T:85 atomic barricade ACTIVE | occluders={} nav_waypoints={} | non_bg_px={}",
            self.qinghe.session.occluders.len(),
            detour.len(),
            f4.non_background_pixels
        );

        let mad_34 = f3.mean_abs_rgb_diff(&f4);
        println!(
            "[smoke-living-world] visual diff :: MAD(staged,activated)={:.4} ({:.2}/255)",
            mad_34,
            mad_34 * 255.0
        );
        if gpu_available
            && [f1.non_background_pixels, f2.non_background_pixels, f3.non_background_pixels, f4.non_background_pixels]
                .into_iter()
                .any(|px| px <= 10_000)
        {
            return Err("living-world offscreen capture rendered <= 10,000 non-bg pixels".to_owned());
        }
        if f3.pixel_blake3 == f4.pixel_blake3 || f1.pixel_blake3 == f2.pixel_blake3 {
            return Err("living-world phases produced identical framebuffer hashes".to_owned());
        }
        println!("[smoke-living-world] ALL 4 PHASES VERIFIED PASS!");
        Ok(())
    }

    /// Headless cross-platform verification suite for Milestone C (`--smoke-campaign`):
    /// runs real scripted `M01 -> M02 -> M03` campaign infiltration replays enforcing cross-mission
    /// L2 ammo conservation (`30 -> 29 -> 28 -> 27`) and captures 4 PNGs (including M03 roof cutaway).
    fn run_headless_smoke_campaign(&mut self) -> Result<(), String> {
        let capture_dir = self.resolve_capture_dir();
        fs::create_dir_all(&capture_dir)
            .map_err(|e| format!("create capture dir '{}': {e}", capture_dir.display()))?;
        let (cap_w, cap_h) = (self.config.width, self.config.height);

        let gpu_available = match WindowSurfaceBackend::new_offscreen(cap_w, cap_h) {
            Ok(offscreen) => {
                println!(
                    "[smoke-campaign] Offscreen GPU ready :: {} ({}) | {}x{}",
                    offscreen.adapter_name(),
                    offscreen.backend_name(),
                    cap_w,
                    cap_h
                );
                self.backend = Some(offscreen);
                true
            }
            Err(err) => {
                println!(
                    "[smoke-campaign] GPU adapter unavailable ({err}); using HUD compositor fallback."
                );
                false
            }
        };

        self.active_cartridge = CartridgeKind::Qinghe;
        self.rt_mode_active = false;
        self.qinghe.switch_mission(
            MissionId::M01QingheRelay,
            resolve_workspace_path(MissionId::M01QingheRelay.scene_rel_dir()),
            M01_INITIAL_MODERN_ROUNDS,
        );
        self.qinghe.living_world.campaign =
            cartridge_tactical_stealth::campaign::CampaignState::new(M01_INITIAL_MODERN_ROUNDS);

        let mut frames = Vec::with_capacity(4);
        let specs = [
            (MissionId::M01QingheRelay, "01_m01_qinghe_relay.png", 29),
            (MissionId::M02WatchtowerAmbush, "02_m02_watchtower_ambush.png", 28),
            (MissionId::M03GranaryExtraction, "03_m03_granary_extraction.png", 27),
        ];

        for (idx, (mission, file_name, expected_ammo)) in specs.into_iter().enumerate() {
            self.qinghe.switch_camera_rig(CameraRigMode::Tactical);
            let inputs = build_mission_scripted_infiltration_inputs(mission, true);
            for frame in &inputs {
                self.qinghe
                    .session
                    .step_frame(*frame)
                    .map_err(|e| format!("{} step_frame failed: {e}", mission.code()))?;
            }
            self.qinghe.sync_live_lockfile();

            let outcome = self.qinghe.session.outcome();
            if !outcome.objective_complete || outcome.remaining_ammo != expected_ammo {
                return Err(format!(
                    "{} mismatch: obj={} ammo={} (expected {})",
                    mission.code(),
                    outcome.objective_complete,
                    outcome.remaining_ammo,
                    expected_ammo
                ));
            }
            self.clock.set_toast(
                format!(
                    "CAMPAIGN {}/3: {} AMMO:{}/30",
                    idx + 1,
                    mission.code().to_uppercase(),
                    outcome.remaining_ammo
                ),
                5.0,
            );
            let frame = self.capture_living_world_frame(&capture_dir, file_name, cap_w, cap_h)?;
            println!(
                "[smoke-campaign] {}/3 PASS :: {} | tick={} ammo={}/30 alert={:?} | non_bg_px={}",
                idx + 1,
                mission.code(),
                outcome.final_tick.0,
                outcome.remaining_ammo,
                outcome.alert_state,
                frame.non_background_pixels
            );
            frames.push(frame);

            // Capture M03 roof-cutaway proof right before completing campaign!
            if mission == MissionId::M03GranaryExtraction {
                self.qinghe.toggle_roof_cutaway();
                self.clock
                    .set_toast("CAMPAIGN M03: ROOF CUTAWAY ON (NO LEAK)", 5.0);
                let cut_frame = self.capture_living_world_frame(
                    &capture_dir,
                    "04_m03_granary_cutaway.png",
                    cap_w,
                    cap_h,
                )?;
                println!(
                    "[smoke-campaign] M03 cutaway PASS :: 04_m03_granary_cutaway.png | non_bg_px={}",
                    cut_frame.non_background_pixels
                );
                frames.push(cut_frame);
            }

            let next = self
                .qinghe
                .advance_campaign_if_complete(|m| resolve_workspace_path(m.scene_rel_dir()))?;
            if idx < 2 && next.is_none() {
                return Err(format!("expected next mission after {}", mission.code()));
            }
        }

        let camp = &self.qinghe.living_world.campaign;
        if !camp.is_campaign_complete()
            || camp.carried_ammo_rounds != 27
            || camp.total_ammo_expended != 3
        {
            return Err(format!(
                "campaign state invalid: complete={} carried={} spent={}",
                camp.is_campaign_complete(),
                camp.carried_ammo_rounds,
                camp.total_ammo_expended
            ));
        }

        let mad_12 = frames[0].mean_abs_rgb_diff(&frames[1]);
        let mad_23 = frames[1].mean_abs_rgb_diff(&frames[2]);
        let mad_34 = frames[2].mean_abs_rgb_diff(&frames[3]);
        println!(
            "[smoke-campaign] visual diffs :: MAD(M1,M2)={:.2}/255 MAD(M2,M3)={:.2}/255 MAD(M3,cutaway)={:.2}/255",
            mad_12 * 255.0,
            mad_23 * 255.0,
            mad_34 * 255.0
        );
        if gpu_available && frames.iter().any(|f| f.non_background_pixels <= 10_000) {
            return Err("campaign capture rendered <= 10,000 non-bg pixels".to_owned());
        }
        if mad_12 * 255.0 <= 2.0 || mad_23 * 255.0 <= 2.0 || mad_34 * 255.0 <= 1.0 {
            return Err("campaign screenshots lacked expected visual delta".to_owned());
        }
        println!("[smoke-campaign] ALL 3 MISSIONS + CUTAWAY VERIFIED PASS (AMMO 30->29->28->27)!");
        Ok(())
    }
}

impl ApplicationHandler for PlayerApp {
    fn resumed(&mut self, event_loop: &ActiveEventLoop) {
        if self.window.is_some() {
            return;
        }
        let attrs = WindowAttributes::default()
            .with_title(WINDOW_TITLE)
            .with_inner_size(LogicalSize::new(
                f64::from(self.config.width),
                f64::from(self.config.height),
            ));
        let window = match event_loop.create_window(attrs) {
            Ok(w) => Arc::new(w),
            Err(err) => {
                #[cfg(any(target_os = "windows", target_os = "linux"))]
                if let Some(smoke_rt) = self.smoke_rt.as_mut() {
                    println!(
                        "[smoke-rt] create_window failed ({err}); switching to Session-0 offscreen Vulkan RT fallback."
                    );
                    smoke_rt.needs_headless_fallback = true;
                    event_loop.exit();
                    return;
                }
                self.fatal_error = Some(format!("failed to create winit window: {err}"));
                event_loop.exit();
                return;
            }
        };

        let phys = window.inner_size();
        let backend = match WindowSurfaceBackend::new_for_surface(
            Arc::clone(&window),
            phys.width.max(1),
            phys.height.max(1),
        ) {
            Ok(b) => b,
            Err(err) => {
                #[cfg(any(target_os = "windows", target_os = "linux"))]
                if let Some(smoke_rt) = self.smoke_rt.as_mut() {
                    println!(
                        "[smoke-rt] swapchain surface init failed ({err}); switching to Session-0 offscreen Vulkan RT fallback."
                    );
                    smoke_rt.needs_headless_fallback = true;
                    event_loop.exit();
                    return;
                }
                self.fatal_error = Some(format!("failed to initialize GPU window surface: {err}"));
                event_loop.exit();
                return;
            }
        };

        println!(
            "[nomos-player] Window ready :: {} ({}) | physical={}x{} | scale={:.2}",
            backend.adapter_name(),
            backend.backend_name(),
            phys.width,
            phys.height,
            window.scale_factor()
        );

        window.request_redraw();
        self.window = Some(window);
        self.backend = Some(backend);
    }

    fn window_event(
        &mut self,
        event_loop: &ActiveEventLoop,
        _window_id: WindowId,
        event: WindowEvent,
    ) {
        match event {
            WindowEvent::CloseRequested => {
                event_loop.exit();
            }
            WindowEvent::Resized(new_size) => {
                if let Some(backend) = self.backend.as_mut() {
                    backend.resize(new_size.width.max(1), new_size.height.max(1));
                }
            }
            WindowEvent::ScaleFactorChanged { .. } => {
                if let (Some(w), Some(backend)) = (self.window.as_ref(), self.backend.as_mut()) {
                    let phys = w.inner_size();
                    backend.resize(phys.width.max(1), phys.height.max(1));
                }
            }
            WindowEvent::CursorMoved { position, .. } => {
                if let Some((lx, ly)) = self.last_cursor_px {
                    if self.right_mouse_down {
                        let dx = position.x - lx;
                        let dy = position.y - ly;
                        let dyaw = (-dx * 4_500.0) as i32;
                        let dpitch = (-dy * 3_500.0) as i32;
                        match self.active_cartridge {
                            CartridgeKind::Qinghe => self.qinghe.camera.orbit(dyaw, dpitch),
                            CartridgeKind::Fps => self.fps_mode.orbit(dyaw, dpitch),
                        }
                    }
                }
                self.last_cursor_px = Some((position.x, position.y));
            }
            WindowEvent::MouseInput { state, button, .. } => match button {
                MouseButton::Right => {
                    self.right_mouse_down = state == ElementState::Pressed;
                }
                MouseButton::Left if state == ElementState::Pressed => {
                    self.handle_left_click_som_select();
                }
                _ => {}
            },
            WindowEvent::MouseWheel { delta, .. } => {
                let steps = match delta {
                    MouseScrollDelta::LineDelta(_, y) => y,
                    MouseScrollDelta::PixelDelta(pos) => (pos.y as f32) * 0.04,
                };
                match self.active_cartridge {
                    CartridgeKind::Qinghe => self.qinghe.camera.zoom(steps),
                    CartridgeKind::Fps => self.fps_mode.zoom(steps),
                }
            }
            WindowEvent::KeyboardInput { event, .. } => {
                let PhysicalKey::Code(code) = event.physical_key else {
                    return;
                };
                if event.state == ElementState::Released {
                    self.pressed_keys.remove(&code);
                    return;
                }
                let is_fresh_press = self.pressed_keys.insert(code) && !event.repeat;
                if !is_fresh_press {
                    return;
                }

                match code {
                    KeyCode::Escape => {
                        event_loop.exit();
                    }
                    KeyCode::F12 => {
                        self.save_screenshot_png();
                    }
                    KeyCode::KeyT => {
                        self.toggle_rt_mode();
                    }
                    KeyCode::KeyY => {
                        self.cycle_vulkan_rt_pipeline();
                    }
                    KeyCode::Tab => {
                        if self.active_cartridge == CartridgeKind::Fps {
                            self.fps_mode.toggle_sub_mode();
                            let label = match self.fps_mode.sub_mode {
                                FpsSubMode::CarbineInspect5000Km => "5000KM RIFLE INSPECT",
                                FpsSubMode::WarhorseGallop1000Km => "1000KM WARHORSE GALLOP",
                            };
                            self.clock.set_toast(label, 2.5);
                        } else {
                            self.active_cartridge = CartridgeKind::Fps;
                            self.clock.set_toast("SWITCHED TO FPS CARTRIDGE", 2.5);
                        }
                        self.reset_rt_history();
                    }
                    KeyCode::F5 => {
                        self.active_cartridge = match self.active_cartridge {
                            CartridgeKind::Qinghe => CartridgeKind::Fps,
                            CartridgeKind::Fps => CartridgeKind::Qinghe,
                        };
                        self.reset_rt_history();
                        let label = match self.active_cartridge {
                            CartridgeKind::Qinghe => "CARTRIDGE: QINGHE 1122",
                            CartridgeKind::Fps => "CARTRIDGE: FPS SHOWCASE",
                        };
                        self.clock.set_toast(label, 2.5);
                    }
                    KeyCode::F6 if self.active_cartridge == CartridgeKind::Qinghe => {
                        match self.qinghe.quicksave_v3() {
                            Ok((path, tick, _hash)) => {
                                let msg = format!("SAVED V3 T:{}", tick.0);
                                println!("[living-world] F6 {msg} -> {}", path.display());
                                self.clock.set_toast(msg, 3.0);
                            }
                            Err(err) => {
                                eprintln!("[living-world] F6 save failed: {err}");
                                self.clock.set_toast("SAVE ERR", 3.0);
                            }
                        }
                    }
                    KeyCode::F7 if self.active_cartridge == CartridgeKind::Qinghe => {
                        match self.qinghe.quickload_with_migration() {
                            Ok((src_ver, hops, tick, exact)) => {
                                self.reset_rt_history();
                                let msg = if hops > 0 {
                                    format!("MIGRATED V{src_ver}->V{SAVE_SCHEMA_V3} T:{}", tick.0)
                                } else {
                                    format!("LOADED V3 T:{} EXACT={exact}", tick.0)
                                };
                                println!("[living-world] F7 {msg}");
                                self.clock.set_toast(msg, 3.0);
                            }
                            Err(err) => {
                                eprintln!("[living-world] F7 load failed: {err}");
                                self.clock.set_toast("LOAD ERR", 3.0);
                            }
                        }
                    }
                    KeyCode::F8 if self.active_cartridge == CartridgeKind::Qinghe => {
                        match self.qinghe.rewind_time_travel(TIME_TRAVEL_REWIND_TICKS) {
                            Ok((from_t, to_t, replayed, _)) => {
                                self.reset_rt_history();
                                let msg = format!("REWIND T:{}->{} ({}R)", from_t.0, to_t.0, replayed);
                                println!("[living-world] F8 {msg}");
                                self.clock.set_toast(msg, 3.0);
                            }
                            Err(err) => {
                                eprintln!("[living-world] F8 rewind failed: {err}");
                                self.clock.set_toast("REWIND ERR", 2.5);
                            }
                        }
                    }
                    KeyCode::F9 if self.active_cartridge == CartridgeKind::Qinghe => {
                        match self.qinghe.trigger_ai_director_event() {
                            Ok((_staged, toast)) => {
                                println!("[living-world] F9 {toast}");
                                self.clock.set_toast(toast, 3.0);
                            }
                            Err(err) => {
                                eprintln!("[living-world] F9 AI director failed: {err}");
                                self.clock.set_toast("AI DIRECTOR ERR", 3.0);
                            }
                        }
                    }
                    KeyCode::KeyC if self.active_cartridge == CartridgeKind::Qinghe => {
                        self.qinghe.queue_crouch_toggle();
                    }
                    KeyCode::KeyE if self.active_cartridge == CartridgeKind::Qinghe => {
                        self.qinghe.queue_silent_takedown();
                        self.qinghe.queue_interact();
                    }
                    KeyCode::KeyF => match self.active_cartridge {
                        CartridgeKind::Qinghe => self.qinghe.queue_fire_suppressed(),
                        CartridgeKind::Fps => {
                            if self.fps_mode.sub_mode == FpsSubMode::CarbineInspect5000Km {
                                self.fps_mode.carbine.pull_charging_handle();
                                self.clock.set_toast("CHARGING HANDLE PULLED 78MM", 2.0);
                            }
                        }
                    },
                    KeyCode::KeyG if self.active_cartridge == CartridgeKind::Fps => {
                        if self.fps_mode.sub_mode == FpsSubMode::CarbineInspect5000Km {
                            self.fps_mode.carbine.release_charging_handle();
                            self.clock.set_toast("BOLT RELEASED", 2.0);
                        }
                    }
                    KeyCode::KeyM if self.active_cartridge == CartridgeKind::Fps => {
                        if self.fps_mode.sub_mode == FpsSubMode::CarbineInspect5000Km {
                            self.fps_mode.carbine.toggle_magazine_tilt();
                        }
                    }
                    KeyCode::KeyR => match self.active_cartridge {
                        CartridgeKind::Qinghe => {
                            self.qinghe.toggle_roof_cutaway();
                            self.reset_rt_history();
                            let msg = if self.qinghe.roof_cutaway_active {
                                "ROOF CUTAWAY ON (NO LEAK)"
                            } else {
                                "ROOF CUTAWAY OFF"
                            };
                            self.clock.set_toast(msg, 2.5);
                        }
                        CartridgeKind::Fps => {
                            if self.fps_mode.sub_mode == FpsSubMode::CarbineInspect5000Km {
                                self.fps_mode.carbine.toggle_auto_sway();
                            }
                        }
                    },
                    KeyCode::Digit1 if self.active_cartridge == CartridgeKind::Qinghe => {
                        self.qinghe.switch_camera_rig(CameraRigMode::Tactical);
                        self.reset_rt_history();
                        self.clock.set_toast("RIG: 1 TACTICAL TOP-DOWN", 2.0);
                    }
                    KeyCode::Digit2 if self.active_cartridge == CartridgeKind::Qinghe => {
                        self.qinghe.switch_camera_rig(CameraRigMode::OverTheShoulder);
                        self.reset_rt_history();
                        self.clock.set_toast("RIG: 2 OVER-THE-SHOULDER", 2.0);
                    }
                    KeyCode::Digit3 if self.active_cartridge == CartridgeKind::Qinghe => {
                        self.qinghe.switch_camera_rig(CameraRigMode::FirstPerson);
                        self.reset_rt_history();
                        self.clock.set_toast("RIG: 3 FIRST-PERSON", 2.0);
                    }
                    KeyCode::Digit4 if self.active_cartridge == CartridgeKind::Qinghe => {
                        self.qinghe.switch_camera_rig(CameraRigMode::FreeFlight);
                        self.reset_rt_history();
                        self.clock.set_toast("RIG: 4 FREE-FLIGHT 6-DOF", 2.0);
                    }
                    KeyCode::Space if self.active_cartridge == CartridgeKind::Qinghe => {
                        self.qinghe.toggle_pause();
                        let msg = if self.qinghe.paused {
                            "PAUSED: CLICK ENTITY TO ANCHOR"
                        } else {
                            "SIMULATION RESUMED"
                        };
                        self.clock.set_toast(msg, 2.5);
                    }
                    KeyCode::KeyI if self.active_cartridge == CartridgeKind::Qinghe => {
                        self.capture_som_4in1();
                    }
                    KeyCode::BracketLeft if self.active_cartridge == CartridgeKind::Qinghe => {
                        let prev = self.qinghe.active_mission.prev();
                        let ammo = self.qinghe.session.scout_ammo().current_rounds;
                        self.qinghe
                            .switch_mission(prev, resolve_workspace_path(prev.scene_rel_dir()), ammo);
                        self.reset_rt_history();
                        let msg = format!("MISSION: {} ({} AMMO)", prev.hud_badge(), ammo);
                        println!("[campaign] {msg}");
                        self.clock.set_toast(msg, 3.0);
                    }
                    KeyCode::BracketRight if self.active_cartridge == CartridgeKind::Qinghe => {
                        let next = self.qinghe.active_mission.next();
                        let ammo = self.qinghe.session.scout_ammo().current_rounds;
                        self.qinghe
                            .switch_mission(next, resolve_workspace_path(next.scene_rel_dir()), ammo);
                        self.reset_rt_history();
                        let msg = format!("MISSION: {} ({} AMMO)", next.hud_badge(), ammo);
                        println!("[campaign] {msg}");
                        self.clock.set_toast(msg, 3.0);
                    }
                    KeyCode::KeyN if self.active_cartridge == CartridgeKind::Qinghe => {
                        match self
                            .qinghe
                            .advance_campaign_if_complete(|m| resolve_workspace_path(m.scene_rel_dir()))
                        {
                            Ok(Some(next)) => {
                                self.reset_rt_history();
                                let ammo = self.qinghe.living_world.campaign.carried_ammo_rounds;
                                let msg = format!("ADVANCE -> {} (AMMO:{ammo}/30)", next.hud_badge());
                                println!("[campaign] {msg}");
                                self.clock.set_toast(msg, 3.5);
                            }
                            Ok(None) => {
                                self.clock.set_toast("CAMPAIGN COMPLETE!", 4.0);
                            }
                            Err(_) => {
                                self.clock.set_toast("REACH OBJECTIVE FIRST", 2.5);
                            }
                        }
                    }
                    KeyCode::KeyH if self.active_cartridge == CartridgeKind::Qinghe => {
                        self.qinghe.reset();
                        self.reset_rt_history();
                        let msg = format!("{} RESET (30/30 AMMO)", self.qinghe.active_mission.hud_badge());
                        self.clock.set_toast(msg, 2.5);
                    }
                    _ => {}
                }
            }
            WindowEvent::RedrawRequested => {
                if self.smoke_rt.is_some() {
                    self.run_smoke_rt_step(event_loop);
                    return;
                }
                if self.smoke.is_some() {
                    self.run_smoke_window_step(event_loop);
                    return;
                }
                self.poll_hot_reload();
                let (dt_s, sim_steps) = self.clock.tick_frame();
                self.apply_continuous_controls(dt_s, sim_steps);

                #[cfg(any(target_os = "macos", target_os = "windows", target_os = "linux"))]
                if let Some(rt_res) = self.render_current_rt_frame() {
                    match rt_res {
                        Ok((rt_out, hud_canvas)) => {
                            if let Some(backend) = self.backend.as_mut() {
                                if let Err(err) = backend.present_rgba8_with_hud(
                                    &rt_out.frame.rgba8,
                                    rt_out.frame.width,
                                    rt_out.frame.height,
                                    Some((&hud_canvas.pixels, HUD_WIDTH, HUD_HEIGHT)),
                                ) {
                                    eprintln!("[nomos-player] RT present error: {err}");
                                }
                            }
                        }
                        Err(err) => {
                            eprintln!("[nomos-player] Hardware RT render error: {err}");
                            self.rt_mode_active = false;
                            self.clock.set_toast("RT ERR -> RASTER FALLBACK", 3.0);
                        }
                    }
                    return;
                }

                let Some((surf_w, surf_h)) = self.backend.as_ref().map(WindowSurfaceBackend::size)
                else {
                    return;
                };
                let (snap, hud_canvas) = self.build_current_snapshot_and_hud(surf_w, surf_h);
                if let Some(backend) = self.backend.as_mut() {
                    if let Err(err) = backend.render_and_present(
                        &self.shaders,
                        &snap,
                        Some((&hud_canvas.pixels, HUD_WIDTH, HUD_HEIGHT)),
                    ) {
                        eprintln!("[nomos-player] present error: {err}");
                    }
                }
            }
            _ => {}
        }
    }

    fn about_to_wait(&mut self, _event_loop: &ActiveEventLoop) {
        if let Some(window) = self.window.as_ref() {
            window.request_redraw();
        }
    }
}

fn main() -> ExitCode {
    let raw_args: Vec<String> = std::env::args().skip(1).collect();
    let config = match parse_cli_args(&raw_args) {
        Ok(Some(c)) => c,
        Ok(None) => return ExitCode::SUCCESS,
        Err(err) => {
            eprintln!("error: {err}");
            return ExitCode::FAILURE;
        }
    };

    let mut app = match PlayerApp::new(config) {
        Ok(a) => a,
        Err(err) => {
            eprintln!("error: {err}");
            return ExitCode::FAILURE;
        }
    };

    if app.config.smoke_campaign {
        return match app.run_headless_smoke_campaign() {
            Ok(()) => ExitCode::SUCCESS,
            Err(err) => {
                eprintln!("[smoke-campaign] FAIL: {err}");
                ExitCode::FAILURE
            }
        };
    }
    if let Some(golden_dir) = app.config.golden_shots_dir.clone() {
        return match run_capture_golden_shots(&mut app, &golden_dir) {
            Ok(()) => ExitCode::SUCCESS,
            Err(err) => {
                eprintln!("[golden-shots] FAIL: {err}");
                ExitCode::FAILURE
            }
        };
    }

    if app.config.smoke_living_world {
        return match app.run_headless_smoke_living_world() {
            Ok(()) => ExitCode::SUCCESS,
            Err(err) => {
                eprintln!("[smoke-living-world] FAIL: {err}");
                ExitCode::FAILURE
            }
        };
    }

    if app.config.smoke_rt {
        #[cfg(target_os = "macos")]
        if app.config.headless_rt {
            println!("[smoke-rt] --headless-rt enabled; running offscreen Apple Metal HW RT capture.");
            return match app.run_headless_metal_smoke_rt() {
                Ok(()) => ExitCode::SUCCESS,
                Err(err) => {
                    eprintln!("[smoke-rt] FAIL: {err}");
                    ExitCode::FAILURE
                }
            };
        }

        #[cfg(any(target_os = "windows", target_os = "linux"))]
        if app.config.headless_rt {
            println!("[smoke-rt] --headless-rt enabled; running offscreen Vulkan 1.4 HW RT capture.");
            return match app.run_headless_vulkan_smoke_rt() {
                Ok(()) => ExitCode::SUCCESS,
                Err(err) => {
                    eprintln!("[smoke-rt] FAIL: {err}");
                    ExitCode::FAILURE
                }
            };
        } else if let Some(reason) = detect_headless_ssh_session() {
            println!(
                "[smoke-rt] Detected {reason}; using WindowSurfaceBackend::new_offscreen({RT_RENDER_WIDTH}, {RT_RENDER_HEIGHT}) + VulkanRayTracingBackend::new_headless()."
            );
            return match app.run_headless_vulkan_smoke_rt() {
                Ok(()) => ExitCode::SUCCESS,
                Err(err) => {
                    eprintln!("[smoke-rt] FAIL: {err}");
                    ExitCode::FAILURE
                }
            };
        }
    }

    let event_loop = match EventLoop::new() {
        Ok(el) => el,
        Err(err) => {
            #[cfg(any(target_os = "windows", target_os = "linux"))]
            if app.config.smoke_rt {
                println!(
                    "[smoke-rt] winit EventLoop::new() failed ({err}); falling back to WindowSurfaceBackend::new_offscreen({RT_RENDER_WIDTH}, {RT_RENDER_HEIGHT}) + VulkanRayTracingBackend::new_headless()."
                );
                return match app.run_headless_vulkan_smoke_rt() {
                    Ok(()) => ExitCode::SUCCESS,
                    Err(rt_err) => {
                        eprintln!("[smoke-rt] FAIL: {rt_err}");
                        ExitCode::FAILURE
                    }
                };
            }
            eprintln!("error: failed to create winit event loop: {err}");
            return ExitCode::FAILURE;
        }
    };
    event_loop.set_control_flow(ControlFlow::Poll);

    if let Err(err) = event_loop.run_app(&mut app) {
        #[cfg(any(target_os = "windows", target_os = "linux"))]
        if app.config.smoke_rt {
            println!(
                "[smoke-rt] winit event loop failed ({err}); falling back to offscreen Vulkan 1.4 HW RT capture."
            );
            return match app.run_headless_vulkan_smoke_rt() {
                Ok(()) => ExitCode::SUCCESS,
                Err(rt_err) => {
                    eprintln!("[smoke-rt] FAIL: {rt_err}");
                    ExitCode::FAILURE
                }
            };
        }
        eprintln!("error: event loop failed: {err}");
        return ExitCode::FAILURE;
    }

    #[cfg(any(target_os = "windows", target_os = "linux"))]
    if app
        .smoke_rt
        .as_ref()
        .is_some_and(|s| s.needs_headless_fallback && !s.completed)
    {
        println!(
            "[smoke-rt] Native window/swapchain unavailable; completing via WindowSurfaceBackend::new_offscreen({RT_RENDER_WIDTH}, {RT_RENDER_HEIGHT}) + VulkanRayTracingBackend::new_headless()."
        );
        return match app.run_headless_vulkan_smoke_rt() {
            Ok(()) => ExitCode::SUCCESS,
            Err(rt_err) => {
                eprintln!("[smoke-rt] FAIL: {rt_err}");
                ExitCode::FAILURE
            }
        };
    }

    if let Some(err) = app.fatal_error {
        eprintln!("error: {err}");
        return ExitCode::FAILURE;
    }
    if let Some(smoke_rt) = app.smoke_rt {
        if let Some(err) = smoke_rt.error {
            eprintln!("[smoke-rt] FAIL: {err}");
            return ExitCode::FAILURE;
        }
        if !smoke_rt.completed {
            eprintln!("[smoke-rt] FAIL: exited before completing all 2 phases");
            return ExitCode::FAILURE;
        }
    }
    if let Some(smoke) = app.smoke {
        if let Some(err) = smoke.error {
            eprintln!("[smoke-window] FAIL: {err}");
            return ExitCode::FAILURE;
        }
        if !smoke.completed {
            eprintln!("[smoke-window] FAIL: exited before completing all 4 phases");
            return ExitCode::FAILURE;
        }
    }

    ExitCode::SUCCESS
}

/// Renders 5 locked `1280x720` vertical-slice Golden Shots (`G1`–`G5`) of `m01_qinghe_relay`.
fn run_capture_golden_shots(app: &mut PlayerApp, out_dir: &Path) -> Result<(), String> {
    std::fs::create_dir_all(out_dir).map_err(|e| e.to_string())?;
    let (w, h) = (1280_u32, 720_u32);
    let mut surf = WindowSurfaceBackend::new_offscreen(w, h).map_err(|e| e.to_string())?;
    let q = &mut app.qinghe;
    q.reset();
    q.roof_cutaway_active = false;
    q.visual_frame_counter = 24;

    let save_raster = |surf: &mut WindowSurfaceBackend,
                       q: &QingheMode,
                       shaders: &CompiledShaderPair,
                       label: &str,
                       fname: &str|
     -> Result<(), String> {
        let (snap, _) = q.build_snapshot(w, h);
        let hud_canvas = render_hud_canvas(&q.build_hud_state(
            60,
            Some(label.to_owned()),
            None,
            false,
            None,
        ));
        let frame = surf
            .render_offscreen_with_hud(
                shaders,
                &snap,
                Some((&hud_canvas.pixels, HUD_WIDTH, HUD_HEIGHT)),
            )
            .map_err(|e| e.to_string())?;
        let path = out_dir.join(fname);
        frame.write_png(&path).map_err(|e| e.to_string())?;
        println!(
            "[golden-shots] saved {} | non_bg_px={} | draws={} res={} custom={} decals={} wdecals={} parts={}",
            path.display(),
            frame.non_background_pixels,
            snap.draws.len(),
            snap.resident_draws.len(),
            snap.custom_draws.len(),
            snap.decals.len(),
            snap.weather_decals.len(),
            snap.particles.len()
        );
        Ok(())
    };

    // G1: Tactical overview (sky dome, moon horizon, pines, courtyard props, soft shadows, bloom, decals)
    q.switch_camera_rig(CameraRigMode::Tactical);
    save_raster(
        &mut surf,
        q,
        &app.shaders,
        "GOLDEN G1: TACTICAL OVERVIEW",
        "G1_tactical_overview.png",
    )?;

    // G2: Low cinematic gatehouse entrance closeup (showing upturned eaves, lanterns, steps, props & sentry)
    q.switch_camera_rig(CameraRigMode::FreeFlight);
    q.camera.free_input.pivot =
        nomos_core::WorldPos::from_micrometers(3_400_000, 2_550_000, -7_800_000);
    q.camera.free_input.yaw_micro_rad = 220_000;
    q.camera.free_input.pitch_micro_rad = 105_000;
    save_raster(
        &mut surf,
        q,
        &app.shaders,
        "GOLDEN G2: GATEHOUSE ENTRANCE",
        "G2_gatehouse_closeup.png",
    )?;

    // G3: OTS hero scout + warm stone lantern + armored sentry closeup
    q.switch_camera_rig(CameraRigMode::OverTheShoulder);
    q.queue_crouch_toggle();
    q.step_sim_tick(0, 0);
    q.visual_frame_counter = 26;
    save_raster(
        &mut surf,
        q,
        &app.shaders,
        "GOLDEN G3: OTS HERO CLOSEUP",
        "G3_ots_scout_sentry.png",
    )?;

    // G4: Roof Cutaway (Raster) — zero floating actors/lanterns/halos
    q.reset();
    q.switch_camera_rig(CameraRigMode::Tactical);
    q.roof_cutaway_active = true;
    q.visual_frame_counter = 24;
    save_raster(
        &mut surf,
        q,
        &app.shaders,
        "GOLDEN G4: ROOF CUTAWAY (NO LEAK)",
        "G4_roof_cutaway_raster.png",
    )?;

    // G6: Angled 3/4 closeup looking down into BOTH sculpted cutaway gatehouse rooms
    q.switch_camera_rig(CameraRigMode::FreeFlight);
    q.camera.free_input.pivot =
        nomos_core::WorldPos::from_micrometers(4_600_000, 7_600_000, -13_800_000);
    q.camera.free_input.yaw_micro_rad = 620_000;
    q.camera.free_input.pitch_micro_rad = -760_000;
    save_raster(
        &mut surf,
        q,
        &app.shaders,
        "GOLDEN G6: CUTAWAY INTERIOR",
        "G6_cutaway_interior_closeup.png",
    )?;

    // G7: Commercial Asset Showcase Closeup (1920x1080 FXAA + Near-CSM, tactical overlays hidden)
    let (hi_w, hi_h) = (1920_u32, 1080_u32);
    let mut surf_hi = WindowSurfaceBackend::new_offscreen(hi_w, hi_h).map_err(|e| e.to_string())?;
    let save_raster_hi = |surf_h: &mut WindowSurfaceBackend,
                          q: &QingheMode,
                          shaders: &CompiledShaderPair,
                          label: &str,
                          fname: &str|
     -> Result<(), String> {
        let (snap, _) = q.build_snapshot(hi_w, hi_h);
        let hud_canvas = render_hud_canvas(&q.build_hud_state(
            60,
            Some(label.to_owned()),
            None,
            false,
            Some("RASTER"),
        ));
        let rendered = surf_h
            .render_offscreen_with_hud(
                shaders,
                &snap,
                Some((&hud_canvas.pixels, HUD_WIDTH, HUD_HEIGHT)),
            )
            .map_err(|e| e.to_string())?;
        let path = out_dir.join(fname);
        rendered.write_png(&path).map_err(|e| e.to_string())?;
        println!(
            "[golden-shots] saved {} | {}x{} | draws={} res={}",
            path.display(),
            hi_w,
            hi_h,
            snap.draws.len(),
            snap.resident_draws.len()
        );
        Ok(())
    };

    q.reset();
    q.roof_cutaway_active = false;
    q.hide_tactical_overlays = true;
    q.visual_frame_counter = 28;
    q.switch_camera_rig(CameraRigMode::FreeFlight);
    q.camera.free_input.pivot =
        nomos_core::WorldPos::from_micrometers(-1_650_000, 1_750_000, -10_650_000);
    q.camera.free_input.yaw_micro_rad = 260_000;
    q.camera.free_input.pitch_micro_rad = -115_000;
    save_raster_hi(
        &mut surf_hi,
        q,
        &app.shaders,
        "GOLDEN G7: COMMERCIAL SCAN A1 + AI A2 (1080P)",
        "G7_commercial_assets_closeup.png",
    )?;

    // G9: Tight side-by-side portrait framing A1 (left, CC0 photogrammetry statue) vs A2 (right, 2K baked AI lion)
    q.camera.free_input.pivot =
        nomos_core::WorldPos::from_micrometers(-3_120_000, 1_180_000, -12_950_000);
    q.camera.free_input.yaw_micro_rad = 20_000;
    q.camera.free_input.pitch_micro_rad = -80_000;
    save_raster_hi(
        &mut surf_hi,
        q,
        &app.shaders,
        "GOLDEN G9: A1 PHOTOGRAMMETRY VS A2 2K BAKED LION",
        "G9_a1_vs_a2_statue_closeup.png",
    )?;

    // G5: Apple Metal 4 Hardware RT + MetalFX Temporal Denoiser (firefly-free)
    #[cfg(target_os = "macos")]
    {
        q.roof_cutaway_active = false;
        q.hide_tactical_overlays = false;
        q.switch_camera_rig(CameraRigMode::Tactical);
        let mut rt = MetalRayTracingBackend::new_headless().map_err(|e| e.to_string())?;
        let (rt_w, rt_h) = (640_u32, 360_u32);
        let mut last = None;
        q.visual_frame_counter = 24;
        for f in 0..16_u32 {
            let (snap, cam) = q.build_snapshot(rt_w, rt_h);
            let cfg = MetalRtFrameConfig {
                frame_index: f,
                reset_history: f == 0,
                enable_metalfx_denoiser: true,
                capture_noisy_comparison: f == 15,
                cutaway_roof_boxes: q.build_cutaway_roof_boxes(cam.origin),
                ..MetalRtFrameConfig::default()
            };
            let res = rt
                .render_scene(&app.rt_shader, &snap, &cfg)
                .map_err(|e| e.to_string())?;
            last = Some(res);
        }
        let rt_frame = last.expect("16 RT frames");
        let hud_canvas = render_hud_canvas(&q.build_hud_state(
            60,
            Some("GOLDEN G5: METAL 4 HW RT + METALFX".to_owned()),
            None,
            true,
            Some("RT:METAL-HW+FX"),
        ));
        let comp = surf
            .composite_rgba8_with_hud_offscreen(
                &rt_frame.frame.rgba8,
                rt_w,
                rt_h,
                Some((&hud_canvas.pixels, HUD_WIDTH, HUD_HEIGHT)),
            )
            .map_err(|e| e.to_string())?;
        let path = out_dir.join("G5_metal_hw_rt_tactical.png");
        comp.write_png(&path).map_err(|e| e.to_string())?;
        println!(
            "[golden-shots] saved {} | luma_var={:.6}->{:.6} | blas={} inst={}",
            path.display(),
            rt_frame.noisy_luma_variance,
            rt_frame.denoised_luma_variance,
            rt_frame.blas_count,
            rt_frame.tlas_instance_count
        );

        let (rt_hi_w, rt_hi_h) = (1280_u32, 720_u32);
        let save_rt_hi = |rt_b: &mut MetalRayTracingBackend,
                          surf_out: &mut WindowSurfaceBackend,
                          q: &QingheMode,
                          label: &str,
                          fname: &str|
         -> Result<(), String> {
            let mut last_f = None;
            for f in 0..16_u32 {
                let (snap, cam) = q.build_snapshot(rt_hi_w, rt_hi_h);
                let cfg = MetalRtFrameConfig {
                    frame_index: f,
                    reset_history: f == 0,
                    enable_metalfx_denoiser: true,
                    capture_noisy_comparison: false,
                    cutaway_roof_boxes: q.build_cutaway_roof_boxes(cam.origin),
                    ..MetalRtFrameConfig::default()
                };
                last_f = Some(rt_b.render_scene(&app.rt_shader, &snap, &cfg).map_err(|e| e.to_string())?);
            }
            let frame = last_f.expect("16 hi-res RT frames");
            let hud = render_hud_canvas(&q.build_hud_state(
                60,
                Some(label.to_owned()),
                None,
                true,
                Some("RT:METAL-HW+FX"),
            ));
            let comp = surf_out
                .composite_rgba8_with_hud_offscreen(
                    &frame.frame.rgba8,
                    rt_hi_w,
                    rt_hi_h,
                    Some((&hud.pixels, HUD_WIDTH, HUD_HEIGHT)),
                )
                .map_err(|e| e.to_string())?;
            let path = out_dir.join(fname);
            comp.write_png(&path).map_err(|e| e.to_string())?;
            println!(
                "[golden-shots] saved {} | {}x{} | blas={} inst={}",
                path.display(),
                rt_hi_w,
                rt_hi_h,
                frame.blas_count,
                frame.tlas_instance_count
            );
            Ok(())
        };

        // G8: Commercial Assets Showcase Closeup in Metal 4 HW RT (1280x720)
        q.hide_tactical_overlays = true;
        q.visual_frame_counter = 28;
        q.switch_camera_rig(CameraRigMode::FreeFlight);
        q.camera.free_input.pivot =
            nomos_core::WorldPos::from_micrometers(-1_650_000, 1_750_000, -10_650_000);
        q.camera.free_input.yaw_micro_rad = 260_000;
        q.camera.free_input.pitch_micro_rad = -115_000;
        save_rt_hi(
            &mut rt,
            &mut surf,
            q,
            "GOLDEN G8: COMMERCIAL ASSETS METAL 4 RT (720P)",
            "G8_commercial_assets_rt.png",
        )?;

        // G10: Tight A1 vs A2 hero portrait in Metal 4 HW RT (1280x720)
        q.camera.free_input.pivot =
            nomos_core::WorldPos::from_micrometers(-3_120_000, 1_180_000, -12_950_000);
        q.camera.free_input.yaw_micro_rad = 20_000;
        q.camera.free_input.pitch_micro_rad = -80_000;
        save_rt_hi(
            &mut rt,
            &mut surf,
            q,
            "GOLDEN G10: A1 VS A2 METAL 4 RT (720P)",
            "G10_a1_vs_a2_statue_rt.png",
        )?;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use cartridge_tactical_stealth::vision::{
        extract_scene_occluders, load_m01_resolved_scene, OccluderAabb,
    };
    use cartridge_tactical_stealth::SentryVisionInterlock;
    use glam::{Mat4, Vec3};
    use nomos_core::{CellId, Tick, WorldPos, MICROMETERS_PER_METER};
    use nomos_ecs::EntityId;
    use nomos_rhi::GeometryVisibilityMask;

    use super::*;
    use crate::camera::{CameraRigMode, QingheCameraController};
    use crate::fps_mode::{FpsShowcaseMode, FpsSubMode};
    use crate::hud::{render_hud_canvas, HudSelectedAnchor, HudState, QingheHudInfo, HUD_HEIGHT, HUD_WIDTH};
    use crate::qinghe_mode::{build_sentry_vision_cone_mesh, clip_ray_distance_um, VISION_CONE_SECTORS};

    #[test]
    fn vision_cone_rays_clip_against_wall_and_wind_upward_ccw() {
        let wall = OccluderAabb {
            entity_id: "test_wall".to_owned(),
            min_um: [-4 * MICROMETERS_PER_METER, 0, -6 * MICROMETERS_PER_METER],
            max_um: [4 * MICROMETERS_PER_METER, 3 * MICROMETERS_PER_METER, -5 * MICROMETERS_PER_METER],
            floor_layer: 0,
        };
        let sentry_pos = WorldPos::ZERO;
        let vision = SentryVisionInterlock {
            sight_range_um: 14 * MICROMETERS_PER_METER,
            half_fov_micro_rad: 523_599,
            alertness_permille: 0,
            floor_cutaway_layer: 0,
        };

        // Looking straight North (-Z) toward wall at z = -5m must clip tightly around 5.0m!
        let clipped = clip_ray_distance_um(sentry_pos, 0, vision.sight_range_um, std::slice::from_ref(&wall));
        assert!(
            (4_950_000..=5_020_000).contains(&clipped),
            "expected ray clipped at ~5m wall face, got {clipped} um"
        );

        // Looking South (+Z) away from wall stays full 14m range
        let open = clip_ray_distance_um(
            sentry_pos,
            3_141_593,
            vision.sight_range_um,
            std::slice::from_ref(&wall),
        );
        assert_eq!(open, 14 * MICROMETERS_PER_METER);

        let (fan, rim) = build_sentry_vision_cone_mesh(
            sentry_pos,
            0,
            vision,
            std::slice::from_ref(&wall),
            WorldPos::from_meters_i64(0, 10, 10).unwrap(),
            VISION_CONE_SECTORS,
        );
        assert_eq!(fan.len(), VISION_CONE_SECTORS * 3);
        assert!(!rim.is_empty());

        // Every fan triangle must wind CCW with upward (+Y) normal so Face::Back never culls it!
        for tri in fan.as_chunks::<3>().0 {
            let a = Vec3::new(tri[0].pos_u[0], tri[0].pos_u[1], tri[0].pos_u[2]);
            let b = Vec3::new(tri[1].pos_u[0], tri[1].pos_u[1], tri[1].pos_u[2]);
            let c = Vec3::new(tri[2].pos_u[0], tri[2].pos_u[1], tri[2].pos_u[2]);
            let normal = (b - a).cross(c - a);
            assert!(
                normal.y >= 0.0,
                "vision cone triangle wound upside-down: normal={normal:?}"
            );
        }
    }

    #[test]
    fn hud_canvas_has_opaque_bars_and_clear_transparent_center() {
        let state = HudState {
            cartridge_badge: "QINGHE 1122 M01".to_owned(),
            tick: 42,
            fps: 60,
            camera_rig_label: "TACTICAL",
            rt_mode_active: false,
            rt_badge_label: None,
            qinghe: Some(QingheHudInfo {
                ammo_current: 29,
                ammo_cap: 30,
                crouched: true,
                alert_state: cartridge_tactical_stealth::mission::AlertState::Suspicious,
                roof_cutaway: true,
                objective_complete: false,
                sentries_alive: 3,
                sentries_total: 3,
                living_world_status: Some("AI:T-18 TX#2".to_owned()),
            }),
            fps_rifle: None,
            fps_warhorse: None,
            paused: true,
            selected_anchor: Some(HudSelectedAnchor {
                badge_id: 2,
                entity_name: "watchtower_east".to_owned(),
                hit_pos_m: [10.0, 3.25, -12.0],
            }),
            world_pos_m: [-1.5, 0.0, -4.2],
            cell_id: CellId::new(0, 0, -1),
            toast: Some("ROOF CUTAWAY ON".to_owned()),
            crosshair_norm: None,
        };
        let canvas = render_hud_canvas(&state);
        assert_eq!(canvas.width, HUD_WIDTH);
        assert_eq!(canvas.height, HUD_HEIGHT);

        let alpha_at = |x: u32, y: u32| canvas.pixels[((y * HUD_WIDTH + x) * 4 + 3) as usize];
        // Top bar, pause banner, and bottom bar are visible (alpha > 150)
        assert!(alpha_at(16, 10) > 150);
        assert!(alpha_at(HUD_WIDTH / 2, 42) > 150);
        assert!(alpha_at(16, HUD_HEIGHT - 10) > 150);
        // Center 3D viewport must remain 100% transparent (alpha == 0)
        assert_eq!(alpha_at(HUD_WIDTH / 2, HUD_HEIGHT / 2), 0);
        assert_eq!(alpha_at(120, 180), 0);
    }

    #[test]
    fn all_four_camera_rigs_produce_valid_lwc_views_and_wasd_mapping() {
        let mut cam = QingheCameraController::new();
        let scout = WorldPos::from_meters_i64(-2, 0, -6).unwrap();

        for mode in [
            CameraRigMode::Tactical,
            CameraRigMode::OverTheShoulder,
            CameraRigMode::FirstPerson,
            CameraRigMode::FreeFlight,
        ] {
            cam.switch_mode(mode, scout, 0, false);
            let view = cam.scene_camera_view(scout, false);
            let delta = view.target.camera_relative_meters_f32(view.origin);
            assert!(
                delta.length() > 1.0,
                "camera rig {mode:?} produced degenerate look vector: {delta:?}"
            );
        }

        // At yaw = 0, W moves strictly North (-Z = -1000), D moves East (+X = +1000)
        cam.switch_mode(CameraRigMode::OverTheShoulder, scout, 0, false);
        assert_eq!(cam.camera_relative_move_permille(0.0, 1.0), (0, -1000));
        assert_eq!(cam.camera_relative_move_permille(1.0, 0.0), (1000, 0));
    }

    #[test]
    fn fps_5000km_rifle_and_1000km_warhorse_snapshots_build_cleanly() {
        let mut fps = FpsShowcaseMode::new();
        fps.carbine.set_charging_handle_immediate(78_000);
        assert_eq!(fps.carbine.last_frame.cell_id, CellId::new(78_125, 0, -78_125));
        assert!(fps.carbine.last_frame.camera_relative_error_mm < 0.05);
        assert!(fps.carbine.last_frame.naive_absolute_f32_error_mm > 100.0);

        let rifle_snap = fps.build_snapshot(640, 360);
        assert!(rifle_snap.draws.len() >= 18);

        fps.toggle_sub_mode();
        assert_eq!(fps.sub_mode, FpsSubMode::WarhorseGallop1000Km);
        for _ in 0..6 {
            fps.step_tick();
        }
        assert_eq!(fps.warhorse.position.cell_id(), CellId::new(15_625, 0, -15_625));
        let horse_snap = fps.build_snapshot(640, 360);
        assert!(horse_snap.draws.len() >= 20);
    }

    #[test]
    fn cli_parser_and_director_anchor_json_roundtrip() {
        let args: Vec<String> = [
            "--cartridge",
            "fps",
            "--size",
            "1024x600",
            "--smoke-window",
            "--capture-dir",
            "target/custom_smoke",
        ]
        .into_iter()
        .map(str::to_owned)
        .collect();
        let cfg = parse_cli_args(&args).unwrap().unwrap();
        assert_eq!(cfg.cartridge, CartridgeKind::Fps);
        assert_eq!((cfg.width, cfg.height), (1024, 600));
        assert!(cfg.smoke_window);
        assert_eq!(cfg.capture_dir, PathBuf::from("target/custom_smoke"));

        let anchor = DirectorSpatialAnchor {
            paused_at_tick: Tick(24),
            selected_som_badge_id: 2,
            selected_entity: EntityId::new(1, 1),
            hit_world_pos: WorldPos::from_meters_i64(10, 3, -12).unwrap(),
            director_note: "Move watchtower \"east\" 2m west".to_owned(),
        };
        let json = serialize_director_anchor_json(&anchor, "watchtower_east");
        assert_eq!(validate_director_anchor_json(&json).unwrap(), 2);

        // Verify QingheMode builds complete snapshot with vision cones + occluders cleanly
        let lock = load_m01_resolved_scene();
        assert!(!extract_scene_occluders(&lock).is_empty());
        let q = QingheMode::new(resolve_workspace_path(DEFAULT_SCENE_REL));
        let (snap, _) = q.build_snapshot(640, 360);
        // Whitebox cubes are replaced by real .glb custom_draws when assets/meshes/qinghe_1122 is populated.
        assert!(snap.draws.len() + snap.custom_draws.len() > 10);
        assert!(snap.custom_draws.len() >= 6); // 3 sentries x (grid + rim) + optional GLB submeshes
    }

    #[test]
    fn cli_parser_supports_rt_and_smoke_rt_flags_and_watch_classifies_rt_shader() {
        let rt_args: Vec<String> = ["--rt", "--cartridge", "qinghe"]
            .into_iter()
            .map(str::to_owned)
            .collect();
        let rt_cfg = parse_cli_args(&rt_args).unwrap().unwrap();
        assert!(rt_cfg.rt_enabled);
        assert!(!rt_cfg.smoke_rt);
        assert!(!rt_cfg.smoke_window);

        let smoke_rt_args: Vec<String> = [
            "--smoke-rt",
            "--capture-dir",
            "target/custom_rt_smoke",
        ]
        .into_iter()
        .map(str::to_owned)
        .collect();
        let smoke_rt_cfg = parse_cli_args(&smoke_rt_args).unwrap().unwrap();
        assert!(smoke_rt_cfg.smoke_rt);
        assert!(!smoke_rt_cfg.headless_rt);
        assert!(!smoke_rt_cfg.smoke_window);
        assert_eq!(
            smoke_rt_cfg.capture_dir,
            PathBuf::from("target/custom_rt_smoke")
        );

        let headless_rt_args: Vec<String> = [
            "--smoke-rt",
            "--headless-rt",
            "--capture-dir",
            "target/custom_headless_rt",
        ]
        .into_iter()
        .map(str::to_owned)
        .collect();
        let headless_rt_cfg = parse_cli_args(&headless_rt_args).unwrap().unwrap();
        assert!(headless_rt_cfg.smoke_rt);
        assert!(headless_rt_cfg.headless_rt);
        assert!(headless_rt_cfg.rt_enabled);
        assert_eq!(
            headless_rt_cfg.rt_pipeline,
            VulkanRtPipelineMode::AutoFrontier
        );
        let pipe_cfg = parse_cli_args(&[
            "--rt".to_owned(),
            "--rt-pipeline".to_owned(),
            "mesh-clas".to_owned(),
        ])
        .unwrap()
        .unwrap();
        assert_eq!(pipe_cfg.rt_pipeline, VulkanRtPipelineMode::MeshShaderClasHybrid);

        let lw_cfg = parse_cli_args(&["--smoke-living-world".to_owned()])
            .unwrap()
            .unwrap();
        assert!(lw_cfg.smoke_living_world);
        assert_eq!(
            lw_cfg.capture_dir,
            PathBuf::from(LIVING_WORLD_CAPTURE_DIR_REL)
        );

        let camp_cfg = parse_cli_args(&[
            "--mission".to_owned(),
            "2".to_owned(),
            "--smoke-campaign".to_owned(),
        ])
        .unwrap()
        .unwrap();
        assert_eq!(camp_cfg.mission, MissionId::M02WatchtowerAmbush);
        assert!(camp_cfg.smoke_campaign);
        assert_eq!(camp_cfg.capture_dir, PathBuf::from(CAMPAIGN_CAPTURE_DIR_REL));
        assert_eq!(
            hud::vulkan_rt_pipeline_hud_badge(
                nomos_rhi::GpuVendorKind::Nvidia,
                VulkanRtPipelineMode::NvClasRayQuery
            ),
            "RT:VK1.4-CLAS"
        );
        assert_eq!(
            hud::vulkan_rt_pipeline_hud_badge(
                nomos_rhi::GpuVendorKind::Nvidia,
                VulkanRtPipelineMode::MeshShaderHybrid
            ),
            "RT:VK1.4-MESH"
        );
        assert_eq!(
            hud::vulkan_rt_pipeline_hud_badge(
                nomos_rhi::GpuVendorKind::Nvidia,
                VulkanRtPipelineMode::MeshShaderClasHybrid
            ),
            "RT:VK1.4-M+C"
        );
        assert_eq!(
            hud::vulkan_rt_pipeline_hud_badge(
                nomos_rhi::GpuVendorKind::Nvidia,
                VulkanRtPipelineMode::NvSerHitObject
            ),
            "RT:VK1.4-SER"
        );
        assert_eq!(
            hud::vulkan_rt_pipeline_hud_badge(
                nomos_rhi::GpuVendorKind::Nvidia,
                VulkanRtPipelineMode::NvSerClasHitObject
            ),
            "RT:VK1.4-S+C"
        );
        assert_eq!(
            headless_rt_cfg.capture_dir,
            PathBuf::from("target/custom_headless_rt")
        );

        let rt_sig = classify_watch_path(Path::new("shaders/metal_hw_raytrace.slang")).unwrap();
        assert!(rt_sig.reload_rt_shader);
        assert!(!rt_sig.reload_pbr_shader);
        assert!(!rt_sig.reload_scene);

        let vk_rt_sig = classify_watch_path(Path::new("shaders/vulkan_hw_raytrace.slang")).unwrap();
        assert!(vk_rt_sig.reload_rt_shader);
        assert!(!vk_rt_sig.reload_pbr_shader);
        assert!(!vk_rt_sig.reload_scene);

        let pbr_sig = classify_watch_path(Path::new("shaders/pbr_basic.slang")).unwrap();
        assert!(pbr_sig.reload_pbr_shader);
        assert!(!pbr_sig.reload_rt_shader);
        assert!(!pbr_sig.reload_scene);
    }

    #[test]
    fn qinghe_cutaway_roofs_emit_hardware_bvh_no_leak_slabs_and_hud_rt_badge() {
        let mut q = QingheMode::new(resolve_workspace_path(DEFAULT_SCENE_REL));
        let cam = q.current_camera_view();

        // Normal mode emits zero cutaway roof boxes
        assert!(q.build_cutaway_roof_boxes(cam.origin).is_empty());

        // Roof cutaway ON emits hardware BVH ROOF_CUTAWAY_NO_LEAK roof slabs at full original height
        q.toggle_roof_cutaway();
        let roofs = q.build_cutaway_roof_boxes(cam.origin);
        assert!(
            roofs.len() >= 2,
            "expected >= 2 cutaway roof boxes (relay_gatehouse & watchtower_east), got {}",
            roofs.len()
        );
        let cam_y_m = (cam.origin.0.y as f64 / 1e6) as f32;
        let mut max_world_y = 0.0_f32;
        for roof in &roofs {
            assert_eq!(
                roof.visibility_mask,
                GeometryVisibilityMask::ROOF_CUTAWAY_NO_LEAK
            );
            let mat = Mat4::from_cols_array_2d(&roof.model);
            let top_rel = mat.transform_point3(Vec3::new(0.0, 0.5, 0.0));
            let top_world_y = top_rel.y + cam_y_m;
            assert!(
                top_world_y.is_finite() && top_world_y >= 2.9,
                "cutaway roof top should preserve full architectural elevation, got {top_world_y}"
            );
            max_world_y = max_world_y.max(top_world_y);
        }
        // watchtower_east full original height is 6.5 m
        assert!(
            (max_world_y - 6.5).abs() < 0.05,
            "expected watchtower_east cutaway roof top at ~6.5m, got {max_world_y}"
        );

        // HUD renders distinct top-right badges for RASTER, Metal HW RT, and Vulkan 1.4 vendor tracks
        let hud_raster = render_hud_canvas(&q.build_hud_state(60, None, None, false, None));
        let hud_metal = render_hud_canvas(&q.build_hud_state(
            60,
            None,
            None,
            true,
            Some(hud::METAL_RT_HUD_BADGE),
        ));
        let hud_vk_nv = render_hud_canvas(&q.build_hud_state(
            60,
            None,
            None,
            true,
            Some(hud::vulkan_rt_hud_badge(nomos_rhi::GpuVendorKind::Nvidia)),
        ));
        let hud_vk_amd = render_hud_canvas(&q.build_hud_state(
            60,
            None,
            None,
            true,
            Some(hud::vulkan_rt_hud_badge(nomos_rhi::GpuVendorKind::Amd)),
        ));
        let hud_vk_generic = render_hud_canvas(&q.build_hud_state(
            60,
            None,
            None,
            true,
            Some(hud::vulkan_rt_hud_badge(nomos_rhi::GpuVendorKind::Intel)),
        ));
        assert_eq!(
            hud::vulkan_rt_hud_badge(nomos_rhi::GpuVendorKind::Nvidia),
            "RT:VK1.4-NV"
        );
        assert_eq!(
            hud::vulkan_rt_hud_badge(nomos_rhi::GpuVendorKind::Amd),
            "RT:VK1.4-AMD"
        );
        assert_eq!(
            hud::vulkan_rt_hud_badge(nomos_rhi::GpuVendorKind::Intel),
            "RT:VULKAN-RT"
        );
        assert_eq!(
            hud::vulkan_rt_hud_badge(nomos_rhi::GpuVendorKind::Other(0x9999)),
            "RT:VULKAN-RT"
        );
        assert_ne!(hud_raster.pixels, hud_metal.pixels);
        assert_ne!(hud_metal.pixels, hud_vk_nv.pixels);
        assert_ne!(hud_vk_nv.pixels, hud_vk_amd.pixels);
        assert_ne!(hud_vk_amd.pixels, hud_vk_generic.pixels);
        for canvas in [&hud_metal, &hud_vk_nv, &hud_vk_amd, &hud_vk_generic] {
            assert_eq!(
                canvas.pixels[((HUD_HEIGHT / 2 * HUD_WIDTH + HUD_WIDTH / 2) * 4 + 3) as usize],
                0
            );
        }
    }

    #[test]
    fn vulkan_hw_rt_shader_compiles_and_fallback_hud_compositor_preserves_3d_center() {
        let vk_slang = resolve_workspace_path("shaders/vulkan_hw_raytrace.slang");
        let compiled = SlangCompiler::compile_vulkan_hw_rt_with_fallback(&vk_slang)
            .expect("compile/validate Vulkan HW RT SPIR-V 1.6 shaders");
        let (rt_w, dn_w, tm_w) = compiled.validate_all().expect("valid SPIR-V headers");
        assert!(rt_w >= 500 && dn_w >= 200 && tm_w >= 100);

        let base_rgba = [96_u8, 128, 160, 255]
            .repeat((HUD_WIDTH * HUD_HEIGHT) as usize);
        let base_frame = RenderedFrame::from_rgba8(
            RhiBackendTrack::WindowsVulkan14,
            HUD_WIDTH,
            HUD_HEIGHT,
            base_rgba,
            [0_u8; 32],
        );
        let q = QingheMode::new(resolve_workspace_path(DEFAULT_SCENE_REL));
        let hud_canvas = render_hud_canvas(&q.build_hud_state(
            60,
            Some("SMOKE-RT 1/2: RT:VK1.4-NV".to_owned()),
            None,
            true,
            Some(hud::vulkan_rt_hud_badge(nomos_rhi::GpuVendorKind::Nvidia)),
        ));
        let composited = composite_hud_over_rgba8_fallback(
            &base_frame,
            &hud_canvas,
            RhiBackendTrack::WindowsVulkan14,
        );
        assert_eq!(composited.track, RhiBackendTrack::WindowsVulkan14);
        assert_ne!(composited.pixel_blake3, base_frame.pixel_blake3);
        // Center pixel must remain untouched under the transparent HUD viewport
        let center_idx = (((HUD_HEIGHT / 2) * HUD_WIDTH + (HUD_WIDTH / 2)) * 4) as usize;
        assert_eq!(
            &composited.rgba8[center_idx..center_idx + 4],
            &[96_u8, 128, 160, 255]
        );
        // Top HUD bar pixel must be blended darker than the base color
        let top_idx = (10 * HUD_WIDTH as usize + 16) * 4;
        assert_ne!(
            &composited.rgba8[top_idx..top_idx + 3],
            &[96_u8, 128, 160]
        );
    }
}
