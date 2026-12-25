//! `nomos rt-probe` — Cross-Platform Hardware Ray Tracing Diagnostic CLI:
//! - **macOS (Apple Silicon)**: Apple Metal 4 (`MTLAccelerationStructure` BLAS/TLAS + Slang
//!   `RayQuery`) & real Apple `MetalFX` (`MTLFXTemporalDenoisedScaler`).
//! - **Windows & Linux**: Real `ash` Vulkan 1.4 Hardware Ray Tracing (`VK_KHR_acceleration_structure`
//!   BLAS/TLAS + `VK_KHR_ray_query` + `VK_KHR_synchronization2`) + frontier extension & NVIDIA
//!   Streamline (`DLSS 4 RR/SR/MFG`) / `NRD` / AMD `FSR 4` dynamic loader telemetry.
//!
//! Zero reverse dependency on `cartridges/*` or `tools/*`: default `--scene` is a runtime
//! filesystem path string only.

use std::path::{Path, PathBuf};
use std::process::ExitCode;

use nomos_rhi::VulkanRtPipelineMode;

use crate::parse_size_arg;

pub(crate) const DEFAULT_RT_PROBE_SCENE_DIR: &str =
    "cartridges/tactical_stealth/scenes/m01_qinghe_relay";
#[cfg(target_os = "macos")]
pub(crate) const DEFAULT_RT_PROBE_OUT_DIR: &str = "target/nomos_preview/metal_rt";
#[cfg(not(target_os = "macos"))]
pub(crate) const DEFAULT_RT_PROBE_OUT_DIR: &str = "target/nomos_preview/vulkan_rt";
pub(crate) const DEFAULT_RT_PROBE_WIDTH: u32 = 640;
pub(crate) const DEFAULT_RT_PROBE_HEIGHT: u32 = 360;
pub(crate) const DEFAULT_RT_PROBE_FRAMES: u32 = 8;
pub(crate) const DEFAULT_RT_PROBE_HEAVY_WIDTH: u32 = 2560;
pub(crate) const DEFAULT_RT_PROBE_HEAVY_HEIGHT: u32 = 1440;

/// Resolves `shaders/metal_hw_raytrace.slang` from workspace root or crate-relative fallback.
#[cfg(target_os = "macos")]
pub(crate) fn resolve_metal_hw_rt_shader_path() -> PathBuf {
    let cwd_path = Path::new("shaders/metal_hw_raytrace.slang");
    if cwd_path.exists() {
        cwd_path.to_path_buf()
    } else {
        Path::new(env!("CARGO_MANIFEST_DIR")).join("../../shaders/metal_hw_raytrace.slang")
    }
}

/// Resolves `shaders/vulkan_hw_raytrace.slang` from workspace root or crate-relative fallback.
#[cfg(not(target_os = "macos"))]
pub(crate) fn resolve_vulkan_hw_rt_shader_path() -> PathBuf {
    let cwd_path = Path::new("shaders/vulkan_hw_raytrace.slang");
    if cwd_path.exists() {
        cwd_path.to_path_buf()
    } else {
        Path::new(env!("CARGO_MANIFEST_DIR")).join("../../shaders/vulkan_hw_raytrace.slang")
    }
}

/// Pipeline selector accepted by `nomos rt-probe --pipeline`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum RtProbePipelineArg {
    Single(VulkanRtPipelineMode),
    CompareAll,
}

impl RtProbePipelineArg {
    fn parse(s: &str) -> Result<Self, String> {
        match s.trim().to_ascii_lowercase().as_str() {
            "compare-all" | "all" | "compare" => Ok(Self::CompareAll),
            other => VulkanRtPipelineMode::parse_str(other).map(Self::Single),
        }
    }
}

/// Parsed CLI options for `nomos rt-probe`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct RtProbeOptions {
    pub scene_dir: PathBuf,
    pub out_dir: PathBuf,
    pub width: u32,
    pub height: u32,
    pub frames: u32,
    pub pipeline: RtProbePipelineArg,
    #[cfg_attr(target_os = "macos", allow(dead_code))]
    pub heavy: bool,
    #[cfg_attr(target_os = "macos", allow(dead_code))]
    pub heavy_width: u32,
    #[cfg_attr(target_os = "macos", allow(dead_code))]
    pub heavy_height: u32,
    pub allow_no_gpu: bool,
}

impl Default for RtProbeOptions {
    fn default() -> Self {
        Self {
            scene_dir: PathBuf::from(DEFAULT_RT_PROBE_SCENE_DIR),
            out_dir: PathBuf::from(DEFAULT_RT_PROBE_OUT_DIR),
            width: DEFAULT_RT_PROBE_WIDTH,
            height: DEFAULT_RT_PROBE_HEIGHT,
            frames: DEFAULT_RT_PROBE_FRAMES,
            pipeline: RtProbePipelineArg::Single(VulkanRtPipelineMode::AutoFrontier),
            heavy: false,
            heavy_width: DEFAULT_RT_PROBE_HEAVY_WIDTH,
            heavy_height: DEFAULT_RT_PROBE_HEAVY_HEIGHT,
            allow_no_gpu: false,
        }
    }
}

pub(crate) fn parse_rt_probe_args(args: &[String]) -> Result<RtProbeOptions, String> {
    let mut opts = RtProbeOptions::default();
    let mut idx = 0;
    while idx < args.len() {
        match args[idx].as_str() {
            "--scene" => {
                let val = args
                    .get(idx + 1)
                    .ok_or_else(|| "Missing value for --scene".to_owned())?;
                opts.scene_dir = PathBuf::from(val);
                idx += 2;
            }
            "--out" => {
                let val = args
                    .get(idx + 1)
                    .ok_or_else(|| "Missing value for --out".to_owned())?;
                opts.out_dir = PathBuf::from(val);
                idx += 2;
            }
            "--size" => {
                let val = args
                    .get(idx + 1)
                    .ok_or_else(|| "Missing value for --size".to_owned())?;
                let (w, h) = parse_size_arg(val)?;
                opts.width = w;
                opts.height = h;
                idx += 2;
            }
            "--frames" => {
                let val = args
                    .get(idx + 1)
                    .ok_or_else(|| "Missing value for --frames".to_owned())?;
                let n: u32 = val
                    .parse()
                    .map_err(|e| format!("invalid --frames '{val}': {e}"))?;
                if n == 0 || n > 256 {
                    return Err(format!("--frames must be in 1..=256, got {n}"));
                }
                opts.frames = n;
                idx += 2;
            }
            "--pipeline" => {
                let val = args
                    .get(idx + 1)
                    .ok_or_else(|| "Missing value for --pipeline".to_owned())?;
                if val.trim().eq_ignore_ascii_case("compare-heavy") {
                    opts.pipeline = RtProbePipelineArg::CompareAll;
                    opts.heavy = true;
                } else {
                    opts.pipeline = RtProbePipelineArg::parse(val)?;
                }
                idx += 2;
            }
            "--heavy" => {
                opts.heavy = true;
                idx += 1;
            }
            "--heavy-size" => {
                let val = args
                    .get(idx + 1)
                    .ok_or_else(|| "Missing value for --heavy-size".to_owned())?;
                let (w, h) = parse_size_arg(val)?;
                opts.heavy_width = w;
                opts.heavy_height = h;
                idx += 2;
            }
            "--allow-no-gpu" => {
                opts.allow_no_gpu = true;
                idx += 1;
            }
            other => {
                return Err(format!(
                    "Unknown option '{other}' for `nomos rt-probe`.\nUsage: nomos rt-probe [--scene <dir>] [--out <dir>] [--size <WxH>] [--frames <N>] [--pipeline <auto|rayquery|clas|mesh-hybrid|mesh-clas|ser|ser-clas|compare-all|compare-heavy>] [--heavy] [--heavy-size <WxH>] [--allow-no-gpu]"
                ));
            }
        }
    }
    Ok(opts)
}

/// Entry point for the `nomos rt-probe` subcommand.
pub fn run_rt_probe(args: &[String]) -> ExitCode {
    let opts = match parse_rt_probe_args(args) {
        Ok(o) => o,
        Err(err) => {
            eprintln!("[nomos rt-probe] {err}");
            return ExitCode::from(2);
        }
    };

    #[cfg(target_os = "macos")]
    {
        run_rt_probe_macos(&opts)
    }

    #[cfg(any(target_os = "windows", target_os = "linux"))]
    {
        run_rt_probe_vulkan(&opts)
    }

    #[cfg(not(any(target_os = "macos", target_os = "windows", target_os = "linux")))]
    {
        println!("================================================================");
        println!(" Nomos RT-Probe — Hardware Ray Tracing Diagnostic CLI");
        println!("================================================================");
        println!(
            "  Host Platform : {}-{}",
            std::env::consts::ARCH,
            std::env::consts::OS
        );
        println!("  Scene Path    : {}", opts.scene_dir.display());
        println!("  Output Dir    : {}", opts.out_dir.display());
        println!("  Note          : Native hardware RT probing requires macOS (Metal 4) or Windows/Linux (Vulkan 1.4).");
        ExitCode::SUCCESS
    }
}

#[cfg(any(target_os = "macos", target_os = "windows", target_os = "linux"))]
mod shared_probe {
    use glam::{Mat4, Vec3};
    use nomos_core::WorldPos;
    use nomos_mcp::{Rgba8, RgbaCanvas};
    use nomos_rhi::{
        GeometryVisibilityMask, MetalRtCutawayRoof, RenderedFrame, RhiBackendTrack,
        SceneCameraView, SceneRenderSnapshot,
    };

    pub(super) fn mean_patch_luma_and_rgb(
        frame: &RenderedFrame,
        x0: u32,
        y0: u32,
        x1: u32,
        y1: u32,
    ) -> (f32, [f32; 3]) {
        let mut sum_l = 0.0_f64;
        let mut sum_rgb = [0.0_f64; 3];
        let mut count = 0_u64;
        for y in y0..y1.min(frame.height) {
            for x in x0..x1.min(frame.width) {
                let i = ((y * frame.width + x) * 4) as usize;
                let r = f64::from(frame.rgba8[i]) / 255.0;
                let g = f64::from(frame.rgba8[i + 1]) / 255.0;
                let b = f64::from(frame.rgba8[i + 2]) / 255.0;
                sum_rgb[0] += r;
                sum_rgb[1] += g;
                sum_rgb[2] += b;
                sum_l += 0.2126 * r + 0.7152 * g + 0.0722 * b;
                count += 1;
            }
        }
        let denom = count.max(1) as f64;
        (
            (sum_l / denom) as f32,
            [
                (sum_rgb[0] / denom) as f32,
                (sum_rgb[1] / denom) as f32,
                (sum_rgb[2] / denom) as f32,
            ],
        )
    }

    /// Builds an enclosed 8x4x8m room with sunlit exterior courtyard, overhead sun, and a roof
    /// slab descriptor for hardware TLAS `ROOF_CUTAWAY_NO_LEAK` (`0b10`) zero light-leak proof.
    pub(super) fn build_enclosed_room_cutaway_probe(
        width: u32,
        height: u32,
    ) -> (SceneRenderSnapshot, MetalRtCutawayRoof) {
        let cam = SceneCameraView {
            origin: WorldPos::from_micrometers(0, 22_000_000, 5_500_000),
            target: WorldPos::ZERO,
            fov_y_rad: 0.78,
            z_near: 0.1,
            z_far: 120.0,
        };
        let mut snap = SceneRenderSnapshot::build_empty_with_camera(cam, width, height);
        // Overhead sun shining steeply into the interior when unroofed; low ambient isolates direct leak.
        snap.frame_uniforms.sun_dir_intensity = [0.24, 0.95, 0.20, 4.8];
        snap.frame_uniforms.sun_color = [1.0, 0.95, 0.85, 0.32];

        let ext_ground_col = [0.46, 0.48, 0.44, 1.0];
        let wall_col = [0.54, 0.50, 0.45, 1.0];
        let floor_col = [0.86, 0.52, 0.28, 1.0]; // Warm terracotta interior floor (R > B)
        let matte = [0.0, 0.90, 0.0, 1.0];

        // Sunlit exterior courtyard surrounding the enclosed room (shows crisp invisible-roof exterior shadow)
        snap.append_world_box(
            cam.origin,
            WorldPos::ZERO,
            0,
            Vec3::new(36.0, 0.2, 36.0),
            Vec3::new(0.0, -0.35, 0.0),
            ext_ground_col,
            [0.0, 0.92, 0.45, 0.0],
        );
        // Interior room floor at y = -0.2..0.0
        snap.append_world_box(
            cam.origin,
            WorldPos::ZERO,
            0,
            Vec3::new(8.4, 0.2, 8.4),
            Vec3::new(0.0, -0.1, 0.0),
            floor_col,
            matte,
        );
        // 4 enclosing walls spanning y = 0.0..4.0
        snap.append_world_box(
            cam.origin,
            WorldPos::ZERO,
            0,
            Vec3::new(8.4, 4.0, 0.4),
            Vec3::new(0.0, 2.0, -4.0),
            wall_col,
            matte,
        );
        snap.append_world_box(
            cam.origin,
            WorldPos::ZERO,
            0,
            Vec3::new(8.4, 4.0, 0.4),
            Vec3::new(0.0, 2.0, 4.0),
            wall_col,
            matte,
        );
        snap.append_world_box(
            cam.origin,
            WorldPos::ZERO,
            0,
            Vec3::new(0.4, 4.0, 8.4),
            Vec3::new(-4.0, 2.0, 0.0),
            wall_col,
            matte,
        );
        snap.append_world_box(
            cam.origin,
            WorldPos::ZERO,
            0,
            Vec3::new(0.4, 4.0, 8.4),
            Vec3::new(4.0, 2.0, 0.0),
            wall_col,
            matte,
        );
        // Small warm oil lantern in the far NW corner proving primary camera rays pass cleanly
        // through the invisible 0b10 roof while the interior floor remains free of sun leak.
        snap.append_world_box(
            cam.origin,
            WorldPos::from_micrometers(-2_600_000, 0, -2_600_000),
            0,
            Vec3::new(0.65, 0.65, 0.65),
            Vec3::new(0.0, 0.35, 0.0),
            [1.65, 1.15, 0.38, 1.0],
            [0.05, 0.28, 0.0, 5.0],
        );

        // Cobalt-blue roof slab covering [-4.25..4.25, 4.0..4.3, -4.25..4.25] with ROOF_CUTAWAY_NO_LEAK.
        let roof_model = (WorldPos::ZERO.camera_relative_transform_f32(cam.origin, 0, 0)
            * Mat4::from_translation(Vec3::new(0.0, 4.15, 0.0))
            * Mat4::from_scale(Vec3::new(8.5, 0.3, 8.5)))
        .to_cols_array_2d();
        let roof = MetalRtCutawayRoof {
            model: roof_model,
            base_color: [0.12, 0.28, 0.92, 1.0],
            visibility_mask: GeometryVisibilityMask::ROOF_CUTAWAY_NO_LEAK,
        };
        (snap, roof)
    }

    /// Composes a side-by-side diagnostic PNG comparing the real hardware BVH
    /// `ROOF_CUTAWAY_NO_LEAK` (`0b10`) render on the left with the open-roof render on the right.
    pub(super) fn compose_cutaway_comparison_frame(
        cutaway: &RenderedFrame,
        open: &RenderedFrame,
        cutaway_luma: f32,
        open_luma: f32,
        track: RhiBackendTrack,
        proof_title: &str,
    ) -> RenderedFrame {
        let panel_w = cutaway.width;
        let panel_h = cutaway.height;
        let comp_w = panel_w * 2;
        let comp_h = panel_h;
        let mut canvas = RgbaCanvas::new(comp_w, comp_h, Rgba8::rgb(10, 14, 22));

        let row_bytes = (panel_w * 4) as usize;
        for y in 0..panel_h as usize {
            let src_start = y * row_bytes;
            let dst_left = y * (comp_w as usize) * 4;
            let dst_right = dst_left + row_bytes;
            canvas.pixels[dst_left..dst_left + row_bytes]
                .copy_from_slice(&cutaway.rgba8[src_start..src_start + row_bytes]);
            canvas.pixels[dst_right..dst_right + row_bytes]
                .copy_from_slice(&open.rgba8[src_start..src_start + row_bytes]);
        }

        let bar_bg = Rgba8::rgba(10, 16, 26, 220);
        let cyan = Rgba8::rgb(72, 188, 238);
        let emerald = Rgba8::rgb(72, 224, 152);
        let amber = Rgba8::rgb(248, 178, 56);
        let text_hi = Rgba8::rgb(242, 248, 255);

        // Center divider
        canvas.fill_rect((panel_w as i32) - 1, 0, 2, comp_h as i32, cyan);

        // Top headers
        canvas.fill_rect(0, 0, comp_w as i32, 22, bar_bg);
        canvas.fill_rect(0, 21, comp_w as i32, 1, cyan);
        let left_label = format!("ROOF_CUTAWAY_NO_LEAK (0b10) | LUMA={cutaway_luma:.4}");
        let right_label = format!("OPEN ROOF (NO ROOF) | LUMA={open_luma:.4}");
        canvas.draw_text(8, 7, &left_label, 1, emerald);
        canvas.draw_text((panel_w as i32) + 8, 7, &right_label, 1, amber);

        // Bottom verdict strip
        let bot_y = (comp_h as i32) - 20;
        canvas.fill_rect(0, bot_y, comp_w as i32, 20, bar_bg);
        canvas.fill_rect(0, bot_y, comp_w as i32, 1, cyan);
        let ratio_pct = (cutaway_luma / open_luma.max(1e-6)) * 100.0;
        let blocked_pct = (100.0 - ratio_pct).clamp(0.0, 100.0);
        let footer = format!(
            "{proof_title} | INTERIOR RATIO={ratio_pct:.2}% ({blocked_pct:.1}% SUN BLOCKED)"
        );
        canvas.draw_text(8, bot_y + 6, &footer, 1, text_hi);

        RenderedFrame::from_rgba8(
            track,
            comp_w,
            comp_h,
            canvas.pixels,
            cutaway.render_graph_blake3,
        )
    }
}

#[cfg(target_os = "macos")]
mod macos_probe {
    use std::fs;
    use std::path::Path;
    use std::process::ExitCode;

    use nomos_rhi::{
        GeometryVisibilityMask, MetalRayTracingBackend, MetalRtCutawayRoof, MetalRtFrameConfig,
        RenderedFrame, RhiBackendTrack, SceneRenderSnapshot, ShaderCompilerOrigin, SlangCompiler,
    };
    use nomos_world_ir::resolve_scene_directory;

    use super::shared_probe::{
        build_enclosed_room_cutaway_probe, compose_cutaway_comparison_frame,
        mean_patch_luma_and_rgb,
    };
    use super::{resolve_metal_hw_rt_shader_path, RtProbeOptions};

    pub(super) fn run_rt_probe_macos(opts: &RtProbeOptions) -> ExitCode {
        let lockfile = match resolve_scene_directory(&opts.scene_dir) {
            Ok(lock) => lock,
            Err(err) => {
                eprintln!(
                    "[nomos rt-probe] Failed to resolve scene '{}': {err}",
                    opts.scene_dir.display()
                );
                return ExitCode::FAILURE;
            }
        };

        let shader_path = resolve_metal_hw_rt_shader_path();
        let shader = match SlangCompiler::compile_metal_hw_rt_with_fallback(&shader_path) {
            Ok(s) => s,
            Err(err) => {
                eprintln!(
                    "[nomos rt-probe] Failed compiling '{}': {err}",
                    shader_path.display()
                );
                return ExitCode::FAILURE;
            }
        };

        let mut rt = match MetalRayTracingBackend::new_headless() {
            Ok(b) => b,
            Err(err) => {
                if opts.allow_no_gpu {
                    println!("================================================================");
                    println!(" Nomos RT-Probe — Apple Metal 4 HW RT (--allow-no-gpu fallback)");
                    println!("================================================================");
                    println!("  Metal RT GPU : unavailable ({err})");
                    println!("  VERDICT      : --allow-no-gpu set; skipping GPU dispatch.");
                    return ExitCode::SUCCESS;
                }
                eprintln!("[nomos rt-probe] Failed initializing MetalRayTracingBackend: {err}");
                return ExitCode::FAILURE;
            }
        };

        let caps = rt.capabilities().clone();
        if !caps.supports_raytracing {
            eprintln!(
                "[nomos rt-probe] Metal device '{}' reports supportsRaytracing = false.",
                caps.device_name
            );
            return ExitCode::FAILURE;
        }

        let snapshot = SceneRenderSnapshot::from_resolved_scene(&lockfile, opts.width, opts.height);

        // 1) Multi-frame temporally accumulated hardware RT + MetalFX on the resolved scene.
        rt.reset_temporal_history();
        let mut final_scene_out = None;
        for frame_idx in 0..opts.frames {
            let cfg = MetalRtFrameConfig {
                frame_index: frame_idx,
                reset_history: frame_idx == 0,
                enable_metalfx_denoiser: true,
                capture_noisy_comparison: frame_idx + 1 == opts.frames,
                sun_softness_rad: 0.061,
                gi_bounce_intensity: 1.0,
                cutaway_roof_boxes: Vec::new(),
            };
            match rt.render_scene(&shader, &snapshot, &cfg) {
                Ok(out) => {
                    if frame_idx + 1 == opts.frames {
                        final_scene_out = Some(out);
                    }
                }
                Err(err) => {
                    eprintln!(
                        "[nomos rt-probe] Hardware RT frame {frame_idx} render failed: {err}"
                    );
                    return ExitCode::FAILURE;
                }
            }
        }
        let Some(scene_out) = final_scene_out else {
            eprintln!("[nomos rt-probe] No scene frame produced.");
            return ExitCode::FAILURE;
        };
        let Some(noisy_frame) = scene_out.noisy_frame.as_ref() else {
            eprintln!("[nomos rt-probe] Missing noisy 1-spp comparison frame.");
            return ExitCode::FAILURE;
        };

        // 2) Hardware BVH enclosed-room ROOF_CUTAWAY_NO_LEAK (0b10) vs Open-Roof verification.
        let panel_w = (opts.width / 2).max(160);
        let panel_h = opts.height.max(180);
        let (room_snap, cutaway_roof) = build_enclosed_room_cutaway_probe(panel_w, panel_h);
        let room_frames = opts.frames.clamp(4, 8);

        let mut render_room_variant =
            |roofs: Vec<MetalRtCutawayRoof>| -> Result<RenderedFrame, String> {
                rt.reset_temporal_history();
                let mut last = None;
                for i in 0..room_frames {
                    let cfg = MetalRtFrameConfig {
                        frame_index: i,
                        reset_history: i == 0,
                        enable_metalfx_denoiser: true,
                        capture_noisy_comparison: false,
                        sun_softness_rad: 0.03,
                        gi_bounce_intensity: 0.8,
                        cutaway_roof_boxes: roofs.clone(),
                    };
                    let out = rt
                        .render_scene(&shader, &room_snap, &cfg)
                        .map_err(|e| format!("room RT frame {i}: {e}"))?;
                    last = Some(out.frame);
                }
                last.ok_or_else(|| "room RT produced no frame".to_owned())
            };

        let cutaway_frame = match render_room_variant(vec![cutaway_roof]) {
            Ok(f) => f,
            Err(err) => {
                eprintln!("[nomos rt-probe] Cutaway room render failed: {err}");
                return ExitCode::FAILURE;
            }
        };
        let open_frame = match render_room_variant(Vec::new()) {
            Ok(f) => f,
            Err(err) => {
                eprintln!("[nomos rt-probe] Open room render failed: {err}");
                return ExitCode::FAILURE;
            }
        };

        let x0 = (panel_w * 42) / 100;
        let x1 = (panel_w * 58) / 100;
        let y0 = (panel_h * 44) / 100;
        let y1 = (panel_h * 60) / 100;
        let (cutaway_luma, cutaway_rgb) = mean_patch_luma_and_rgb(&cutaway_frame, x0, y0, x1, y1);
        let (open_luma, open_rgb) = mean_patch_luma_and_rgb(&open_frame, x0, y0, x1, y1);
        let cutaway_ratio_pct = (cutaway_luma / open_luma.max(1e-6)) * 100.0;
        let cutaway_blocked_pct = (100.0 - cutaway_ratio_pct).clamp(0.0, 100.0);

        let cutaway_comp = compose_cutaway_comparison_frame(
            &cutaway_frame,
            &open_frame,
            cutaway_luma,
            open_luma,
            RhiBackendTrack::MacOsMetal,
            "APPLE METAL TLAS BVH ROOF CUTAWAY PROOF",
        );

        // 3) Save all 3 diagnostic PNG artifacts.
        let noisy_path = opts.out_dir.join("rt_noisy_1spp.png");
        let denoised_path = opts.out_dir.join("rt_metalfx_denoised.png");
        let cutaway_path = opts.out_dir.join("rt_cutaway_zero_leak.png");

        for (label, frame, path) in [
            ("rt_noisy_1spp.png", noisy_frame, &noisy_path),
            ("rt_metalfx_denoised.png", &scene_out.frame, &denoised_path),
            ("rt_cutaway_zero_leak.png", &cutaway_comp, &cutaway_path),
        ] {
            if let Err(err) = frame.write_png(path) {
                eprintln!(
                    "[nomos rt-probe] Failed writing {label} to '{}': {err}",
                    path.display()
                );
                return ExitCode::FAILURE;
            }
        }

        let file_bytes = |p: &Path| fs::metadata(p).map_or(0, |m| m.len());
        let variance_reduction_pct = if scene_out.noisy_luma_variance > 1e-9 {
            (1.0 - (scene_out.denoised_luma_variance / scene_out.noisy_luma_variance)) * 100.0
        } else {
            0.0
        };
        let compiler_label = match &shader.compiler_origin {
            ShaderCompilerOrigin::SlangCli { version, .. } => format!("slangc ({version})"),
            ShaderCompilerOrigin::EmbeddedFallback => "embedded-msl".to_owned(),
        };

        let zero_leak_ok = cutaway_rgb[2] <= cutaway_rgb[0] + 0.05
            && open_luma > 0.30
            && cutaway_luma < open_luma * 0.20;
        let denoiser_ok = scene_out.denoised_luma_variance <= scene_out.noisy_luma_variance
            && scene_out.frame.non_background_pixels > 1_000;

        println!("================================================================");
        println!(" Nomos RT-Probe — Apple Metal 4 Hardware RT & MetalFX Telemetry");
        println!("================================================================");
        println!("  Metal Device                    : {}", caps.device_name);
        println!(
            "  supportsRaytracing              : {}",
            caps.supports_raytracing
        );
        println!(
            "  supportsMetalFXTemporalDenoiser : {}",
            caps.supports_metalfx_temporal_denoiser
        );
        println!(
            "  supportsMetal4FX                : {}",
            caps.supports_metal4_fx
        );
        println!(
            "  Active MetalFxDenoiserMode      : {:?}",
            scene_out.denoiser_mode
        );
        println!("  Shader Compiler                 : {compiler_label}");
        println!("  Scene ID                        : {}", lockfile.scene_id);
        println!(
            "  Resolution / Temporal Frames    : {}x{} ({} frames)",
            opts.width, opts.height, opts.frames
        );
        println!(
            "  Hardware Accel Structures       : TLAS instances={}, BLAS count={}",
            scene_out.tlas_instance_count, scene_out.blas_count
        );
        println!(
            "  3x3 Luma Variance (MetalFX)     : {:.6} -> {:.6} ({:+.1}% noise reduction)",
            scene_out.noisy_luma_variance,
            scene_out.denoised_luma_variance,
            variance_reduction_pct
        );
        println!(
            "  Cutaway BVH Zero Light-Leak     : cutaway_luma={:.4} (rgb=[{:.2},{:.2},{:.2}]) vs open_luma={:.4} (rgb=[{:.2},{:.2},{:.2}])",
            cutaway_luma,
            cutaway_rgb[0],
            cutaway_rgb[1],
            cutaway_rgb[2],
            open_luma,
            open_rgb[0],
            open_rgb[1],
            open_rgb[2]
        );
        println!(
            "  Cutaway Interior Ratio          : {:.2}% ({:.1}% overhead sun blocked, mask={:#04b})",
            cutaway_ratio_pct,
            cutaway_blocked_pct,
            GeometryVisibilityMask::ROOF_CUTAWAY_NO_LEAK.0
        );
        println!("----------------------------------------------------------------");
        println!(
            "  1. Noisy 1-spp RT    : {} ({} B)",
            noisy_path.display(),
            file_bytes(&noisy_path)
        );
        println!(
            "  2. MetalFX Denoised  : {} ({} B)",
            denoised_path.display(),
            file_bytes(&denoised_path)
        );
        println!(
            "  3. Cutaway Zero-Leak : {} ({} B)",
            cutaway_path.display(),
            file_bytes(&cutaway_path)
        );
        println!("----------------------------------------------------------------");
        if zero_leak_ok && denoiser_ok {
            println!("  VERDICT: APPLE METAL 4 HW RT + METALFX + ZERO-LEAK CUTAWAY VERIFIED.");
            ExitCode::SUCCESS
        } else {
            eprintln!(
                "  VERDICT: RT-PROBE ASSERTION FAILED (denoiser_ok={denoiser_ok}, zero_leak_ok={zero_leak_ok})."
            );
            ExitCode::FAILURE
        }
    }
}

#[cfg(any(target_os = "windows", target_os = "linux"))]
mod vulkan_probe {
    use std::fs;
    use std::path::Path;
    use std::process::ExitCode;

    use glam::{Mat4, Vec3};
    use nomos_core::math::DetMath;
    use nomos_core::WorldPos;
    use nomos_mcp::{Rgba8, RgbaCanvas};
    use nomos_rhi::{
        generate_morton_subdivided_grid_mesh, CompiledVulkanFrontierShaders, DrawUniforms,
        GeometryVisibilityMask, MetalRtCutawayRoof, RenderedFrame, RhiBackendTrack,
        SceneCameraView, SceneRenderSnapshot, ShaderCompilerOrigin, SlangCompiler,
        VulkanRayTracingBackend, VulkanRtFrameConfig, VulkanRtPipelineMode,
        VulkanRtRenderedFrame,
    };
    use nomos_world_ir::resolve_scene_directory;

    use super::shared_probe::{
        build_enclosed_room_cutaway_probe, compose_cutaway_comparison_frame,
        mean_patch_luma_and_rgb,
    };
    use super::{resolve_vulkan_hw_rt_shader_path, RtProbeOptions, RtProbePipelineArg};

    struct ModeBenchmarkRow {
        mode: VulkanRtPipelineMode,
        frame: RenderedFrame,
        avg_frame_ms: f64,
        avg_gpu_pass1_ms: f64,
        avg_gpu_total_ms: f64,
        variance_reduction_pct: f32,
        mad_vs_ref_u8: f32,
        cutaway_ratio_pct: f32,
        clas_clusters: u32,
        meshlet_draws: u32,
        ser_passes: u32,
        zero_leak_ok: bool,
        parity_ok: bool,
    }

    fn build_dense_multimaterial_stress_snapshot(width: u32, height: u32) -> SceneRenderSnapshot {
        let cam = SceneCameraView {
            origin: WorldPos::from_micrometers(0, 14_000_000, 18_000_000),
            target: WorldPos::from_micrometers(0, 1_500_000, 0),
            fov_y_rad: 0.80,
            z_near: 0.1,
            z_far: 180.0,
        };
        let mut snap = SceneRenderSnapshot::build_empty_with_camera(cam, width, height);
        snap.frame_uniforms.sun_dir_intensity = [0.42, 0.78, 0.46, 4.2];
        snap.frame_uniforms.sun_color = [1.0, 0.94, 0.84, 0.36];

        // 1) Custom 16x16 Morton Z-order subdivided terrain mesh (512 unindexed triangles)
        //    -> compact ~square 2D CLAS clusters & meshlets!
        let (grid_verts, grid_indices) = generate_morton_subdivided_grid_mesh(16, 16, 1.4);
        let mut unindexed = Vec::with_capacity(grid_indices.len());
        for &idx in &grid_indices {
            unindexed.push(grid_verts[idx as usize]);
        }
        let grid_model = (WorldPos::ZERO.camera_relative_transform_f32(cam.origin, 0, 0)
            * Mat4::from_translation(Vec3::new(-11.2, 0.0, 11.2)))
        .to_cols_array_2d();
        snap.append_custom_mesh(
            &unindexed,
            DrawUniforms {
                model: grid_model,
                base_color: [0.58, 0.56, 0.50, 1.0],
                metallic_roughness_mat_id: [0.05, 0.82, 0.55, 1.0],
            },
        );

        // 2) 64 varied-roughness / 12-material pillars & emissive lanterns in an 8x8 courtyard
        //    maximizing ray & shader material divergence for hardware SER benchmarking.
        let palette: [[f32; 4]; 12] = [
            [0.82, 0.28, 0.22, 1.0],
            [0.24, 0.56, 0.86, 1.0],
            [0.88, 0.68, 0.22, 1.0],
            [0.22, 0.72, 0.48, 1.0],
            [0.72, 0.34, 0.78, 1.0],
            [0.85, 0.85, 0.88, 1.0],
            [0.32, 0.30, 0.28, 1.0],
            [0.92, 0.46, 0.16, 1.0],
            [0.18, 0.68, 0.72, 1.0],
            [0.64, 0.44, 0.28, 1.0],
            [1.65, 1.15, 0.42, 1.0],
            [0.42, 1.35, 1.55, 1.0],
        ];
        for r in 0..8_u32 {
            for c in 0..8_u32 {
                let idx = (r * 8 + c) as usize;
                let mat_id = (idx % 12) as f32 + 2.0;
                let x = (c as f32 - 3.5) * 2.4;
                let z = (r as f32 - 3.5) * 2.4;
                let h = 1.1 + ((idx * 7) % 5) as f32 * 0.65;
                let metallic = if idx % 3 == 0 { 0.88 } else if idx % 3 == 1 { 0.42 } else { 0.04 };
                let roughness = 0.08 + ((idx * 13) % 10) as f32 * 0.085;
                let col = palette[idx % 12];
                let sx = if idx % 12 >= 10 { 0.72 } else { 1.05 };
                snap.append_world_box(
                    cam.origin,
                    WorldPos::ZERO,
                    0,
                    Vec3::new(sx, h, sx),
                    Vec3::new(x, h * 0.5, z),
                    col,
                    [metallic, roughness, 0.35, mat_id],
                );
            }
        }
        snap
    }

    fn downsample_frame_box(src: &RenderedFrame, max_w: u32) -> RenderedFrame {
        if src.width <= max_w || max_w == 0 {
            return src.clone();
        }
        let dst_w = max_w;
        let dst_h = ((u64::from(src.height) * u64::from(max_w)) / u64::from(src.width)).max(1) as u32;
        let mut dst = vec![0_u8; (dst_w as usize) * (dst_h as usize) * 4];
        let sw = u64::from(src.width);
        let sh = u64::from(src.height);
        let dw = u64::from(dst_w);
        let dh = u64::from(dst_h);
        for dy in 0..dst_h {
            let sy0 = ((u64::from(dy) * sh) / dh) as u32;
            let sy1 = (((u64::from(dy) + 1) * sh) / dh).max(u64::from(sy0) + 1).min(sh) as u32;
            for dx in 0..dst_w {
                let sx0 = ((u64::from(dx) * sw) / dw) as u32;
                let sx1 = (((u64::from(dx) + 1) * sw) / dw).max(u64::from(sx0) + 1).min(sw) as u32;
                let mut sum = [0_u64; 4];
                let mut cnt = 0_u64;
                for sy in sy0..sy1 {
                    for sx in sx0..sx1 {
                        let i = ((sy * src.width + sx) * 4) as usize;
                        sum[0] += u64::from(src.rgba8[i]);
                        sum[1] += u64::from(src.rgba8[i + 1]);
                        sum[2] += u64::from(src.rgba8[i + 2]);
                        sum[3] += u64::from(src.rgba8[i + 3]);
                        cnt += 1;
                    }
                }
                let o = ((dy * dst_w + dx) * 4) as usize;
                let div = cnt.max(1);
                dst[o] = (sum[0] / div) as u8;
                dst[o + 1] = (sum[1] / div) as u8;
                dst[o + 2] = (sum[2] / div) as u8;
                dst[o + 3] = (sum[3] / div) as u8;
            }
        }
        RenderedFrame::from_rgba8(
            RhiBackendTrack::WindowsVulkan14,
            dst_w,
            dst_h,
            dst,
            src.render_graph_blake3,
        )
    }

    fn build_heavy_crossover_stress_snapshot(width: u32, height: u32) -> SceneRenderSnapshot {
        let cam = SceneCameraView {
            origin: WorldPos::from_micrometers(0, 22_000_000, 30_000_000),
            target: WorldPos::from_micrometers(0, 2_000_000, 0),
            fov_y_rad: 0.78,
            z_near: 0.1,
            z_far: 260.0,
        };
        let mut snap = SceneRenderSnapshot::build_empty_with_camera(cam, width, height);
        snap.frame_uniforms.sun_dir_intensity = [0.38, 0.80, 0.46, 4.4];
        snap.frame_uniforms.sun_color = [1.0, 0.94, 0.84, 0.34];

        // 1) Heavy 128x128 Morton Z-order undulating terrain grid (32,768 unindexed triangles,
        //    compact ~square 2.9m CLAS clusters instead of 46m row-wrap ribbons!).
        let (mut grid_verts, grid_indices) = generate_morton_subdivided_grid_mesh(128, 128, 0.36);
        for v in &mut grid_verts {
            let x = v.pos_u[0] - 23.04;
            let z = v.pos_u[2] + 23.04;
            v.pos_u[1] = 0.65 * DetMath::sin_f32(x * 0.22) * DetMath::cos_f32(z * 0.22)
                + 0.25 * DetMath::sin_f32((x + z) * 0.45);
        }
        let mut unindexed = Vec::with_capacity(grid_indices.len());
        for &idx in &grid_indices {
            unindexed.push(grid_verts[idx as usize]);
        }
        let grid_model = (WorldPos::ZERO.camera_relative_transform_f32(cam.origin, 0, 0)
            * Mat4::from_translation(Vec3::new(-23.04, 0.0, 23.04)))
        .to_cols_array_2d();
        snap.append_custom_mesh(
            &unindexed,
            DrawUniforms {
                model: grid_model,
                base_color: [0.54, 0.52, 0.47, 1.0],
                metallic_roughness_mat_id: [0.06, 0.84, 0.55, 1.0],
            },
        );

        // 2) 256 pillars/monoliths/emissive beacons in a 16x16 courtyard across 16 material IDs
        //    (mirror metallic, satin lacquer, matte stone, and emissive > 1.0).
        let palette: [[f32; 4]; 16] = [
            [0.84, 0.26, 0.20, 1.0],
            [0.20, 0.54, 0.88, 1.0],
            [0.90, 0.70, 0.20, 1.0],
            [0.20, 0.74, 0.48, 1.0],
            [0.74, 0.30, 0.80, 1.0],
            [0.90, 0.90, 0.92, 1.0],
            [0.28, 0.26, 0.25, 1.0],
            [0.94, 0.44, 0.14, 1.0],
            [0.16, 0.70, 0.74, 1.0],
            [0.64, 0.42, 0.26, 1.0],
            [0.42, 0.48, 0.62, 1.0],
            [0.58, 0.66, 0.34, 1.0],
            [0.86, 0.52, 0.58, 1.0],
            [0.34, 0.38, 0.32, 1.0],
            [1.75, 1.18, 0.40, 1.0],
            [0.38, 1.45, 1.65, 1.0],
        ];
        for r in 0..16_u32 {
            for c in 0..16_u32 {
                let idx = (r * 16 + c) as usize;
                let mat_bucket = idx % 16;
                let mat_id = mat_bucket as f32 + 2.0;
                let x = (c as f32 - 7.5) * 2.55;
                let z = (r as f32 - 7.5) * 2.55;
                let h = 1.2 + ((idx * 11) % 7) as f32 * 0.72;
                let (metallic, roughness) = match mat_bucket % 4 {
                    0 => (0.95, 0.06),
                    1 => (0.55, 0.28),
                    2 => (0.04, 0.86),
                    _ => (0.20, 0.18),
                };
                let col = palette[mat_bucket];
                let sx = if mat_bucket >= 14 { 0.68 } else { 0.96 };
                let ground_y = 0.65 * DetMath::sin_f32(x * 0.22) * DetMath::cos_f32(z * 0.22)
                    + 0.25 * DetMath::sin_f32((x + z) * 0.45);
                snap.append_world_box(
                    cam.origin,
                    WorldPos::ZERO,
                    0,
                    Vec3::new(sx, h, sx),
                    Vec3::new(x, ground_y + h * 0.5, z),
                    col,
                    [metallic, roughness, 0.35, mat_id],
                );
            }
        }
        snap
    }

    fn compose_frontier_compare_grid(rows: &[ModeBenchmarkRow]) -> RenderedFrame {
        let count = rows.len().max(1);
        let cols = count.min(3);
        let grid_rows = count.div_ceil(cols);
        let thumbs: Vec<RenderedFrame> = rows
            .iter()
            .map(|r| downsample_frame_box(&r.frame, 640))
            .collect();
        let pw = thumbs[0].width;
        let ph = thumbs[0].height;
        let cw = pw * (cols as u32);
        let ch = ph * (grid_rows as u32);
        let mut canvas = RgbaCanvas::new(cw, ch, Rgba8::rgb(10, 14, 22));
        let bar_bg = Rgba8::rgba(10, 16, 26, 224);
        let cyan = Rgba8::rgb(72, 188, 238);
        let emerald = Rgba8::rgb(72, 224, 152);
        let amber = Rgba8::rgb(248, 178, 56);
        let row_bytes = (pw * 4) as usize;

        for (idx, (row, thumb)) in rows.iter().zip(thumbs.iter()).enumerate() {
            let gx = (idx % cols) as u32;
            let gy = (idx / cols) as u32;
            let ox = gx * pw;
            let oy = gy * ph;
            for y in 0..ph {
                let src = (y as usize) * row_bytes;
                let dst = (((oy + y) * cw + ox) * 4) as usize;
                canvas.pixels[dst..dst + row_bytes]
                    .copy_from_slice(&thumb.rgba8[src..src + row_bytes]);
            }
            canvas.stroke_rect(ox as i32, oy as i32, pw as i32, ph as i32, 1, cyan);
            canvas.fill_rect(ox as i32, oy as i32, pw as i32, 22, bar_bg);
            let title = format!(
                "{} | P1={:.2} T={:.2} W={:.1}ms | MAD={:.2}",
                row.mode.as_str().to_ascii_uppercase(),
                row.avg_gpu_pass1_ms,
                row.avg_gpu_total_ms,
                row.avg_frame_ms,
                row.mad_vs_ref_u8
            );
            canvas.draw_text(
                ox as i32 + 6,
                oy as i32 + 7,
                &title,
                1,
                if row.parity_ok { emerald } else { amber },
            );
            canvas.fill_rect(ox as i32, (oy + ph) as i32 - 20, pw as i32, 20, bar_bg);
            let footer = format!(
                "VAR {:+.1}% | CUT {:.2}% | CLAS={} MESH={} SER={}",
                row.variance_reduction_pct,
                row.cutaway_ratio_pct,
                row.clas_clusters,
                row.meshlet_draws,
                row.ser_passes
            );
            canvas.draw_text(
                ox as i32 + 6,
                (oy + ph) as i32 - 14,
                &footer,
                1,
                if row.zero_leak_ok { emerald } else { amber },
            );
        }

        RenderedFrame::from_rgba8(
            RhiBackendTrack::WindowsVulkan14,
            cw,
            ch,
            canvas.pixels,
            rows[0].frame.render_graph_blake3,
        )
    }

    #[allow(clippy::disallowed_types, clippy::disallowed_methods)]
    fn run_compare_all(
        rt: &mut VulkanRayTracingBackend,
        shader: &nomos_rhi::CompiledVulkanHwRtShaders,
        snapshot: &SceneRenderSnapshot,
        opts: &RtProbeOptions,
    ) -> ExitCode {
        let caps = rt.capabilities().clone();
        let modes = caps.supported_pipeline_modes();
        let panel_w = (opts.width / 2).max(160);
        let panel_h = opts.height.max(180);
        let (room_snap, cutaway_roof) = build_enclosed_room_cutaway_probe(panel_w, panel_h);
        let room_frames = opts.frames.clamp(4, 8);
        let x0 = (panel_w * 42) / 100;
        let x1 = (panel_w * 58) / 100;
        let y0 = (panel_h * 44) / 100;
        let y1 = (panel_h * 60) / 100;

        println!("================================================================");
        println!(" Nomos RT-Probe — Frontier Pipeline Compare-All Benchmark");
        println!("================================================================");
        println!(
            "  Vulkan Device     : {} ({}, dev_id=0x{:04X})",
            caps.device_name,
            caps.vendor.display_name(),
            caps.pci_device_id
        );
        println!(
            "  Supported Modes   : {}",
            modes.iter().map(|m| m.as_str()).collect::<Vec<_>>().join(", ")
        );
        println!(
            "  Frontier Flags    : CLAS={} (max {}v/{}t) | Mesh={} (max {}v/{}p) | SER={} (hint={}) | OMM={} | MotionBlur={} | LSS={} (spheres={}, lss={}) | CoopMat={} CoopMat2={} CoopVec={}",
            caps.supports_nv_clas,
            caps.clas_max_vertices_per_cluster,
            caps.clas_max_triangles_per_cluster,
            caps.supports_mesh_shader,
            caps.mesh_max_output_vertices,
            caps.mesh_max_output_primitives,
            caps.supports_nv_ser,
            caps.nv_ser_reordering_hint,
            caps.supports_opacity_micromap,
            caps.supports_rt_motion_blur,
            caps.supports_linear_swept_spheres,
            caps.supports_lss_spheres,
            caps.supports_lss_linear_swept_spheres,
            caps.supports_cooperative_matrix,
            caps.supports_cooperative_matrix2,
            caps.supports_cooperative_vector
        );
        println!("----------------------------------------------------------------");

        let mut rows: Vec<ModeBenchmarkRow> = Vec::with_capacity(modes.len());
        let mut ref_frame: Option<RenderedFrame> = None;

        for &mode in &modes {
            rt.reset_temporal_history();
            let t0 = std::time::Instant::now();
            let mut sum_gpu_p1 = 0.0_f64;
            let mut sum_gpu_tot = 0.0_f64;
            let mut last_out: Option<VulkanRtRenderedFrame> = None;
            for frame_idx in 0..opts.frames {
                let cfg = VulkanRtFrameConfig {
                    frame_index: frame_idx,
                    reset_history: frame_idx == 0,
                    enable_denoiser: true,
                    capture_noisy_comparison: frame_idx + 1 == opts.frames,
                    sun_softness_rad: 0.061,
                    gi_bounce_intensity: 1.0,
                    pipeline_mode: mode,
                    cutaway_roof_boxes: Vec::new(),
                };
                match rt.render_scene(shader, snapshot, &cfg) {
                    Ok(out) => {
                        sum_gpu_p1 += f64::from(out.gpu_pass1_ms);
                        sum_gpu_tot += f64::from(out.gpu_total_ms);
                        if frame_idx + 1 == opts.frames {
                            last_out = Some(out);
                        }
                    }
                    Err(err) => {
                        eprintln!("[nomos rt-probe] Mode '{}' failed on frame {frame_idx}: {err}", mode.as_str());
                        return ExitCode::FAILURE;
                    }
                }
            }
            let elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0;
            let denom = f64::from(opts.frames.max(1));
            let avg_frame_ms = elapsed_ms / denom;
            let avg_gpu_pass1_ms = sum_gpu_p1 / denom;
            let avg_gpu_total_ms = sum_gpu_tot / denom;
            let Some(out) = last_out else {
                eprintln!("[nomos rt-probe] Mode '{}' produced no frame.", mode.as_str());
                return ExitCode::FAILURE;
            };
            let var_red = if out.noisy_luma_variance > 1e-9 {
                (1.0 - (out.denoised_luma_variance / out.noisy_luma_variance)) * 100.0
            } else {
                0.0
            };

            let mad_vs_ref_u8 = if let Some(ref_f) = &ref_frame {
                ref_f.mean_abs_rgb_diff(&out.frame) * 255.0
            } else {
                ref_frame = Some(out.frame.clone());
                0.0
            };

            // Verify ROOF_CUTAWAY_NO_LEAK (0b10) zero light-leak on every pipeline mode.
            let mut render_room = |roofs: Vec<MetalRtCutawayRoof>| -> Result<RenderedFrame, String> {
                rt.reset_temporal_history();
                let mut last = None;
                for i in 0..room_frames {
                    let cfg = VulkanRtFrameConfig {
                        frame_index: i,
                        reset_history: i == 0,
                        enable_denoiser: true,
                        capture_noisy_comparison: false,
                        sun_softness_rad: 0.03,
                        gi_bounce_intensity: 0.8,
                        pipeline_mode: mode,
                        cutaway_roof_boxes: roofs.clone(),
                    };
                    let r = rt
                        .render_scene(shader, &room_snap, &cfg)
                        .map_err(|e| format!("mode '{}' room frame {i}: {e}", mode.as_str()))?;
                    last = Some(r.frame);
                }
                last.ok_or_else(|| "room render produced no frame".to_owned())
            };
            let cutaway_frame = match render_room(vec![cutaway_roof]) {
                Ok(f) => f,
                Err(err) => {
                    eprintln!("[nomos rt-probe] {err}");
                    return ExitCode::FAILURE;
                }
            };
            let open_frame = match render_room(Vec::new()) {
                Ok(f) => f,
                Err(err) => {
                    eprintln!("[nomos rt-probe] {err}");
                    return ExitCode::FAILURE;
                }
            };
            let (cutaway_luma, cutaway_rgb) = mean_patch_luma_and_rgb(&cutaway_frame, x0, y0, x1, y1);
            let (open_luma, _) = mean_patch_luma_and_rgb(&open_frame, x0, y0, x1, y1);
            let cutaway_ratio_pct = (cutaway_luma / open_luma.max(1e-6)) * 100.0;
            let zero_leak_ok = cutaway_rgb[2] <= cutaway_rgb[0] + 0.05
                && open_luma > 0.30
                && cutaway_luma < open_luma * 0.20;
            let parity_ok = mad_vs_ref_u8 < 8.0;

            let mode_path = opts
                .out_dir
                .join(format!("rt_mode_{}.png", mode.as_str().replace('-', "_")));
            if let Err(err) = out.frame.write_png(&mode_path) {
                eprintln!("[nomos rt-probe] Failed writing '{}': {err}", mode_path.display());
                return ExitCode::FAILURE;
            }
            println!(
                "  [{:<11}] gpu_p1={:>6.3}ms gpu_tot={:>6.3}ms wall={:>6.2}ms | var {:>+6.1}% | MAD={:>4.2}/255 | cut={:>5.2}% | clas={} mesh={} ser={} | {}",
                mode.as_str(),
                avg_gpu_pass1_ms,
                avg_gpu_total_ms,
                avg_frame_ms,
                var_red,
                mad_vs_ref_u8,
                cutaway_ratio_pct,
                out.clas_cluster_count,
                out.meshlet_draw_count,
                out.ser_reordered_passes,
                if zero_leak_ok && parity_ok { "PASS" } else { "FAIL" }
            );
            rows.push(ModeBenchmarkRow {
                mode,
                frame: out.frame,
                avg_frame_ms,
                avg_gpu_pass1_ms,
                avg_gpu_total_ms,
                variance_reduction_pct: var_red,
                mad_vs_ref_u8,
                cutaway_ratio_pct,
                clas_clusters: out.clas_cluster_count,
                meshlet_draws: out.meshlet_draw_count,
                ser_passes: out.ser_reordered_passes,
                zero_leak_ok,
                parity_ok,
            });
        }

        let compare_path = opts.out_dir.join("rt_frontier_compare.png");
        let grid = compose_frontier_compare_grid(&rows);
        if let Err(err) = grid.write_png(&compare_path) {
            eprintln!("[nomos rt-probe] Failed writing '{}': {err}", compare_path.display());
            return ExitCode::FAILURE;
        }
        let qinghe_ok = rows.iter().all(|r| r.zero_leak_ok && r.parity_ok);

        // Suite B: Dense Multi-Material Incoherent-GI Stress Benchmark
        // (512-tri terrain grid = 25 CLAS clusters + 64 varied-material pillars = 89+ meshlets)
        println!("----------------------------------------------------------------");
        println!("  Suite B — Dense Multi-Material Stress (512t terrain + 64 pillars / 12 materials)");
        println!("----------------------------------------------------------------");
        let stress_snap = build_dense_multimaterial_stress_snapshot(opts.width, opts.height);
        let mut stress_rows: Vec<ModeBenchmarkRow> = Vec::with_capacity(modes.len());
        let mut stress_ref: Option<RenderedFrame> = None;
        let mut rq_p1_ms = 0.0_f64;

        for &mode in &modes {
            rt.reset_temporal_history();
            let mut sum_p1 = 0.0_f64;
            let mut sum_tot = 0.0_f64;
            let mut wall_ms = 0.0_f64;
            let mut last_out: Option<VulkanRtRenderedFrame> = None;
            for frame_idx in 0..12_u32 {
                let t0 = std::time::Instant::now();
                let cfg = VulkanRtFrameConfig {
                    frame_index: frame_idx,
                    reset_history: frame_idx == 0,
                    enable_denoiser: true,
                    capture_noisy_comparison: frame_idx == 11,
                    sun_softness_rad: 0.061,
                    gi_bounce_intensity: 1.0,
                    pipeline_mode: mode,
                    cutaway_roof_boxes: Vec::new(),
                };
                match rt.render_scene(shader, &stress_snap, &cfg) {
                    Ok(out) => {
                        if frame_idx >= 2 {
                            sum_p1 += f64::from(out.gpu_pass1_ms);
                            sum_tot += f64::from(out.gpu_total_ms);
                            wall_ms += t0.elapsed().as_secs_f64() * 1000.0;
                        }
                        if frame_idx == 11 {
                            last_out = Some(out);
                        }
                    }
                    Err(err) => {
                        eprintln!(
                            "[nomos rt-probe] Stress mode '{}' failed on frame {frame_idx}: {err}",
                            mode.as_str()
                        );
                        return ExitCode::FAILURE;
                    }
                }
            }
            let Some(out) = last_out else {
                eprintln!("[nomos rt-probe] Stress mode '{}' produced no frame.", mode.as_str());
                return ExitCode::FAILURE;
            };
            let avg_p1 = sum_p1 / 10.0;
            let avg_tot = sum_tot / 10.0;
            let avg_wall = wall_ms / 10.0;
            if stress_ref.is_none() {
                rq_p1_ms = avg_p1;
                stress_ref = Some(out.frame.clone());
            }
            let mad_u8 = stress_ref
                .as_ref()
                .map_or(0.0, |rf| rf.mean_abs_rgb_diff(&out.frame) * 255.0);
            let speedup = if avg_p1 > 1e-6 && rq_p1_ms > 1e-6 {
                rq_p1_ms / avg_p1
            } else {
                1.0
            };
            let var_red = if out.noisy_luma_variance > 1e-9 {
                (1.0 - (out.denoised_luma_variance / out.noisy_luma_variance)) * 100.0
            } else {
                0.0
            };
            let parity_ok = mad_u8 < 8.0;
            let gpu_fps = 1000.0 / avg_tot.max(1e-6);
            println!(
                "  [stress:{:<11}] gpu_p1={:>6.3}ms ({:>4.2}x) gpu_tot={:>6.3}ms ({:>5.0}fps) wall={:>6.2}ms | var {:>+6.1}% | MAD={:>4.2}/255 | tlas={} clas={} mesh={} ser={} | {}",
                mode.as_str(),
                avg_p1,
                speedup,
                avg_tot,
                gpu_fps,
                avg_wall,
                var_red,
                mad_u8,
                out.tlas_instance_count,
                out.clas_cluster_count,
                out.meshlet_draw_count,
                out.ser_reordered_passes,
                if parity_ok { "PASS" } else { "FAIL" }
            );
            stress_rows.push(ModeBenchmarkRow {
                mode,
                frame: out.frame,
                avg_frame_ms: avg_wall,
                avg_gpu_pass1_ms: avg_p1,
                avg_gpu_total_ms: avg_tot,
                variance_reduction_pct: var_red,
                mad_vs_ref_u8: mad_u8,
                cutaway_ratio_pct: 0.0,
                clas_clusters: out.clas_cluster_count,
                meshlet_draws: out.meshlet_draw_count,
                ser_passes: out.ser_reordered_passes,
                zero_leak_ok: true,
                parity_ok,
            });
        }

        let stress_path = opts.out_dir.join("rt_stress_compare.png");
        let stress_grid = compose_frontier_compare_grid(&stress_rows);
        if let Err(err) = stress_grid.write_png(&stress_path) {
            eprintln!("[nomos rt-probe] Failed writing '{}': {err}", stress_path.display());
            return ExitCode::FAILURE;
        }

        let mut heavy_ok = true;
        let heavy_path = opts.out_dir.join("rt_heavy_1440p_compare.png");
        if opts.heavy {
            println!("----------------------------------------------------------------");
            println!(
                "  Suite C — Heavy {}x{} Crossover (32,768t wavy terrain + 256 pillars / 16 materials)",
                opts.heavy_width, opts.heavy_height
            );
            println!("----------------------------------------------------------------");
            let heavy_snap =
                build_heavy_crossover_stress_snapshot(opts.heavy_width, opts.heavy_height);
            let mut heavy_rows: Vec<ModeBenchmarkRow> = Vec::with_capacity(modes.len());
            let mut heavy_ref: Option<RenderedFrame> = None;
            let mut heavy_rq_p1_ms = 0.0_f64;

            for &mode in &modes {
                rt.reset_temporal_history();
                let mut sum_p1 = 0.0_f64;
                let mut sum_tot = 0.0_f64;
                let mut wall_ms = 0.0_f64;
                let mut last_out: Option<VulkanRtRenderedFrame> = None;
                for frame_idx in 0..10_u32 {
                    let t0 = std::time::Instant::now();
                    let cfg = VulkanRtFrameConfig {
                        frame_index: frame_idx,
                        reset_history: frame_idx == 0,
                        enable_denoiser: true,
                        capture_noisy_comparison: frame_idx == 9,
                        sun_softness_rad: 0.061,
                        gi_bounce_intensity: 1.0,
                        pipeline_mode: mode,
                        cutaway_roof_boxes: Vec::new(),
                    };
                    match rt.render_scene(shader, &heavy_snap, &cfg) {
                        Ok(out) => {
                            if frame_idx >= 2 {
                                sum_p1 += f64::from(out.gpu_pass1_ms);
                                sum_tot += f64::from(out.gpu_total_ms);
                                wall_ms += t0.elapsed().as_secs_f64() * 1000.0;
                            }
                            if frame_idx == 9 {
                                last_out = Some(out);
                            }
                        }
                        Err(err) => {
                            eprintln!(
                                "[nomos rt-probe] Heavy mode '{}' failed on frame {frame_idx}: {err}",
                                mode.as_str()
                            );
                            return ExitCode::FAILURE;
                        }
                    }
                }
                let Some(out) = last_out else {
                    eprintln!("[nomos rt-probe] Heavy mode '{}' produced no frame.", mode.as_str());
                    return ExitCode::FAILURE;
                };
                let avg_p1 = sum_p1 / 8.0;
                let avg_tot = sum_tot / 8.0;
                let avg_wall = wall_ms / 8.0;
                if heavy_ref.is_none() {
                    heavy_rq_p1_ms = avg_p1;
                    heavy_ref = Some(out.frame.clone());
                }
                let mad_u8 = heavy_ref
                    .as_ref()
                    .map_or(0.0, |rf| rf.mean_abs_rgb_diff(&out.frame) * 255.0);
                let speedup = if avg_p1 > 1e-6 && heavy_rq_p1_ms > 1e-6 {
                    heavy_rq_p1_ms / avg_p1
                } else {
                    1.0
                };
                let gpu_fps = 1000.0 / avg_tot.max(1e-6);
                let var_red = if out.noisy_luma_variance > 1e-9 {
                    (1.0 - (out.denoised_luma_variance / out.noisy_luma_variance)) * 100.0
                } else {
                    0.0
                };
                let parity_ok = mad_u8 < 8.0;
                println!(
                    "  [heavy:{:<11}] gpu_p1={:>6.3}ms ({:>4.2}x) gpu_tot={:>6.3}ms ({:>5.0}fps) wall={:>6.2}ms | var {:>+6.1}% | MAD={:>4.2}/255 | tlas={} clas={} mesh={} ser={} | {}",
                    mode.as_str(),
                    avg_p1,
                    speedup,
                    avg_tot,
                    gpu_fps,
                    avg_wall,
                    var_red,
                    mad_u8,
                    out.tlas_instance_count,
                    out.clas_cluster_count,
                    out.meshlet_draw_count,
                    out.ser_reordered_passes,
                    if parity_ok { "PASS" } else { "FAIL" }
                );
                heavy_rows.push(ModeBenchmarkRow {
                    mode,
                    frame: out.frame,
                    avg_frame_ms: avg_wall,
                    avg_gpu_pass1_ms: avg_p1,
                    avg_gpu_total_ms: avg_tot,
                    variance_reduction_pct: var_red,
                    mad_vs_ref_u8: mad_u8,
                    cutaway_ratio_pct: 0.0,
                    clas_clusters: out.clas_cluster_count,
                    meshlet_draws: out.meshlet_draw_count,
                    ser_passes: out.ser_reordered_passes,
                    zero_leak_ok: true,
                    parity_ok,
                });
            }

            let heavy_grid = compose_frontier_compare_grid(&heavy_rows);
            if let Err(err) = heavy_grid.write_png(&heavy_path) {
                eprintln!("[nomos rt-probe] Failed writing '{}': {err}", heavy_path.display());
                return ExitCode::FAILURE;
            }
            heavy_ok = heavy_rows.iter().all(|r| r.parity_ok);
        }

        let all_ok = qinghe_ok && stress_rows.iter().all(|r| r.parity_ok) && heavy_ok;
        println!("----------------------------------------------------------------");
        println!(
            "  Compare Grid      : {} ({} B)",
            compare_path.display(),
            fs::metadata(&compare_path).map_or(0, |m| m.len())
        );
        println!(
            "  Stress Grid       : {} ({} B)",
            stress_path.display(),
            fs::metadata(&stress_path).map_or(0, |m| m.len())
        );
        if opts.heavy {
            println!(
                "  Heavy Grid        : {} ({} B)",
                heavy_path.display(),
                fs::metadata(&heavy_path).map_or(0, |m| m.len())
            );
        }
        if all_ok {
            let scope = if opts.heavy {
                "QINGHE + STRESS + HEAVY"
            } else {
                "QINGHE + STRESS"
            };
            println!(
                "  VERDICT: ALL {} VULKAN FRONTIER PIPELINE MODES VERIFIED PASS ({scope}).",
                rows.len()
            );
            ExitCode::SUCCESS
        } else {
            eprintln!("  VERDICT: ONE OR MORE FRONTIER PIPELINE MODES FAILED PARITY/CUTAWAY CHECK.");
            ExitCode::FAILURE
        }
    }

    pub(super) fn run_rt_probe_vulkan(opts: &RtProbeOptions) -> ExitCode {
        let lockfile = match resolve_scene_directory(&opts.scene_dir) {
            Ok(lock) => lock,
            Err(err) => {
                eprintln!(
                    "[nomos rt-probe] Failed to resolve scene '{}': {err}",
                    opts.scene_dir.display()
                );
                return ExitCode::FAILURE;
            }
        };

        let shader_path = resolve_vulkan_hw_rt_shader_path();
        let shader = match SlangCompiler::compile_vulkan_hw_rt_with_fallback(&shader_path) {
            Ok(s) => s,
            Err(err) => {
                eprintln!(
                    "[nomos rt-probe] Failed compiling '{}': {err}",
                    shader_path.display()
                );
                return ExitCode::FAILURE;
            }
        };
        let (rt_words, dn_words, tm_words) = match shader.validate_all() {
            Ok(counts) => counts,
            Err(err) => {
                eprintln!("[nomos rt-probe] SPIR-V 1.6 validation failed: {err}");
                return ExitCode::FAILURE;
            }
        };
        if let Err(err) = CompiledVulkanFrontierShaders::embedded_default() {
            eprintln!("[nomos rt-probe] Frontier SPIR-V 1.6 validation failed: {err}");
            return ExitCode::FAILURE;
        }

        let compiler_label = match &shader.compiler_origin {
            ShaderCompilerOrigin::SlangCli { version, .. } => format!("slangc ({version})"),
            ShaderCompilerOrigin::EmbeddedFallback => "embedded-spirv-1.6".to_owned(),
        };

        let mut rt = match VulkanRayTracingBackend::new_headless() {
            Ok(b) => b,
            Err(err) => {
                if opts.allow_no_gpu {
                    println!("================================================================");
                    println!(" Nomos RT-Probe — Vulkan 1.4 Hardware RT (--allow-no-gpu)");
                    println!("================================================================");
                    println!(
                        "  Host Platform     : {}-{}",
                        std::env::consts::ARCH,
                        std::env::consts::OS
                    );
                    println!("  Scene ID          : {}", lockfile.scene_id);
                    println!("  Shader Compiler   : {compiler_label}");
                    println!(
                        "  SPIR-V 1.6 Binaries : rt={}B ({rt_words}w), denoise={}B ({dn_words}w), tonemap={}B ({tm_words}w), frontier6=ok",
                        shader.raytrace_spv.len(),
                        shader.denoise_spv.len(),
                        shader.tonemap_spv.len()
                    );
                    println!("  Vulkan HW RT GPU  : none ({err})");
                    println!("----------------------------------------------------------------");
                    println!(
                        "  VERDICT: --allow-no-gpu SET; ALL 9 SPIR-V 1.6 MODULES VERIFIED, GPU DISPATCH SKIPPED."
                    );
                    return ExitCode::SUCCESS;
                }
                eprintln!("[nomos rt-probe] Failed initializing VulkanRayTracingBackend: {err}");
                eprintln!(
                    "[nomos rt-probe] Pass --allow-no-gpu on headless CPU runners without a Vulkan 1.3/1.4 RT GPU."
                );
                return ExitCode::FAILURE;
            }
        };

        let caps = rt.capabilities().clone();
        let sl_query = rt.streamline_feature_query();
        if !(caps.supports_ray_query && caps.supports_acceleration_structure) {
            eprintln!(
                "[nomos rt-probe] Vulkan device '{}' lacks VK_KHR_ray_query / VK_KHR_acceleration_structure.",
                caps.device_name
            );
            return ExitCode::FAILURE;
        }

        let snapshot = SceneRenderSnapshot::from_resolved_scene(&lockfile, opts.width, opts.height);

        let requested_mode = match opts.pipeline {
            RtProbePipelineArg::CompareAll => {
                return run_compare_all(&mut rt, &shader, &snapshot, opts);
            }
            RtProbePipelineArg::Single(mode) => mode,
        };

        // 1) Multi-frame temporally accumulated Vulkan 1.4 hardware RT + denoiser on resolved scene.
        rt.reset_temporal_history();
        let mut final_scene_out = None;
        for frame_idx in 0..opts.frames {
            let cfg = VulkanRtFrameConfig {
                frame_index: frame_idx,
                reset_history: frame_idx == 0,
                enable_denoiser: true,
                capture_noisy_comparison: frame_idx + 1 == opts.frames,
                sun_softness_rad: 0.061,
                gi_bounce_intensity: 1.0,
                pipeline_mode: requested_mode,
                cutaway_roof_boxes: Vec::new(),
            };
            match rt.render_scene(&shader, &snapshot, &cfg) {
                Ok(out) => {
                    if frame_idx + 1 == opts.frames {
                        final_scene_out = Some(out);
                    }
                }
                Err(err) => {
                    eprintln!(
                        "[nomos rt-probe] Vulkan hardware RT frame {frame_idx} render failed: {err}"
                    );
                    return ExitCode::FAILURE;
                }
            }
        }
        let Some(scene_out) = final_scene_out else {
            eprintln!("[nomos rt-probe] No scene frame produced.");
            return ExitCode::FAILURE;
        };
        let Some(noisy_frame) = scene_out.noisy_frame.as_ref() else {
            eprintln!("[nomos rt-probe] Missing noisy 1-spp comparison frame.");
            return ExitCode::FAILURE;
        };

        // 2) Hardware TLAS enclosed-room ROOF_CUTAWAY_NO_LEAK (0b10) vs Open-Roof verification.
        let panel_w = (opts.width / 2).max(160);
        let panel_h = opts.height.max(180);
        let (room_snap, cutaway_roof) = build_enclosed_room_cutaway_probe(panel_w, panel_h);
        let room_frames = opts.frames.clamp(4, 8);

        let mut render_room_variant =
            |roofs: Vec<MetalRtCutawayRoof>| -> Result<RenderedFrame, String> {
                rt.reset_temporal_history();
                let mut last = None;
                for i in 0..room_frames {
                    let cfg = VulkanRtFrameConfig {
                        frame_index: i,
                        reset_history: i == 0,
                        enable_denoiser: true,
                        capture_noisy_comparison: false,
                        sun_softness_rad: 0.03,
                        gi_bounce_intensity: 0.8,
                        pipeline_mode: requested_mode,
                        cutaway_roof_boxes: roofs.clone(),
                    };
                    let out = rt
                        .render_scene(&shader, &room_snap, &cfg)
                        .map_err(|e| format!("room Vulkan RT frame {i}: {e}"))?;
                    last = Some(out.frame);
                }
                last.ok_or_else(|| "room Vulkan RT produced no frame".to_owned())
            };

        let cutaway_frame = match render_room_variant(vec![cutaway_roof]) {
            Ok(f) => f,
            Err(err) => {
                eprintln!("[nomos rt-probe] Cutaway room render failed: {err}");
                return ExitCode::FAILURE;
            }
        };
        let open_frame = match render_room_variant(Vec::new()) {
            Ok(f) => f,
            Err(err) => {
                eprintln!("[nomos rt-probe] Open room render failed: {err}");
                return ExitCode::FAILURE;
            }
        };

        let x0 = (panel_w * 42) / 100;
        let x1 = (panel_w * 58) / 100;
        let y0 = (panel_h * 44) / 100;
        let y1 = (panel_h * 60) / 100;
        let (cutaway_luma, cutaway_rgb) = mean_patch_luma_and_rgb(&cutaway_frame, x0, y0, x1, y1);
        let (open_luma, open_rgb) = mean_patch_luma_and_rgb(&open_frame, x0, y0, x1, y1);
        let cutaway_ratio_pct = (cutaway_luma / open_luma.max(1e-6)) * 100.0;
        let cutaway_blocked_pct = (100.0 - cutaway_ratio_pct).clamp(0.0, 100.0);

        let cutaway_comp = compose_cutaway_comparison_frame(
            &cutaway_frame,
            &open_frame,
            cutaway_luma,
            open_luma,
            RhiBackendTrack::WindowsVulkan14,
            "VULKAN 1.4 TLAS BVH ROOF CUTAWAY PROOF",
        );

        // 3) Save all 3 diagnostic PNG artifacts.
        let noisy_path = opts.out_dir.join("rt_noisy_1spp.png");
        let denoised_path = opts.out_dir.join("rt_denoised.png");
        let cutaway_path = opts.out_dir.join("rt_cutaway_zero_leak.png");

        for (label, frame, path) in [
            ("rt_noisy_1spp.png", noisy_frame, &noisy_path),
            ("rt_denoised.png", &scene_out.frame, &denoised_path),
            ("rt_cutaway_zero_leak.png", &cutaway_comp, &cutaway_path),
        ] {
            if let Err(err) = frame.write_png(path) {
                eprintln!(
                    "[nomos rt-probe] Failed writing {label} to '{}': {err}",
                    path.display()
                );
                return ExitCode::FAILURE;
            }
        }

        let file_bytes = |p: &Path| fs::metadata(p).map_or(0, |m| m.len());
        let variance_reduction_pct = if scene_out.noisy_luma_variance > 1e-9 {
            (1.0 - (scene_out.denoised_luma_variance / scene_out.noisy_luma_variance)) * 100.0
        } else {
            0.0
        };
        let va = &caps.vendor_accelerators;

        let zero_leak_ok = cutaway_rgb[2] <= cutaway_rgb[0] + 0.05
            && open_luma > 0.30
            && cutaway_luma < open_luma * 0.20;
        let denoiser_ok = scene_out.denoised_luma_variance <= scene_out.noisy_luma_variance
            && scene_out.frame.non_background_pixels > 1_000;

        println!("================================================================");
        println!(" Nomos RT-Probe — Vulkan 1.4 Hardware RT & Accelerator Telemetry");
        println!("================================================================");
        println!("  Vulkan Device                     : {}", caps.device_name);
        println!(
            "  PCI Vendor / Device               : {} (0x{:04X} / 0x{:04X})",
            caps.vendor.display_name(),
            caps.pci_vendor_id,
            caps.pci_device_id
        );
        println!("  Driver Name                       : {}", caps.driver_name);
        println!(
            "  Vulkan API Version                : {}.{}.{} (Vulkan 1.4={})",
            caps.api_version_major,
            caps.api_version_minor,
            caps.api_version_patch,
            caps.supports_vulkan_1_4
        );
        println!(
            "  VK_KHR_ray_query                  : {}",
            caps.supports_ray_query
        );
        println!(
            "  VK_KHR_acceleration_structure     : {}",
            caps.supports_acceleration_structure
        );
        println!(
            "  VK_NV_cluster_acceleration_structure (CLAS) : {} (max {}v/{}t)",
            caps.supports_nv_clas,
            caps.clas_max_vertices_per_cluster,
            caps.clas_max_triangles_per_cluster
        );
        println!(
            "  VK_EXT_mesh_shader                : {} (max {}v/{}p, dyn_render={})",
            caps.supports_mesh_shader,
            caps.mesh_max_output_vertices,
            caps.mesh_max_output_primitives,
            caps.supports_dynamic_rendering
        );
        println!(
            "  VK_NV_ray_tracing_invocation_reorder (SER)  : {} (hint={})",
            caps.supports_nv_ser, caps.nv_ser_reordering_hint
        );
        println!(
            "  VK_EXT_opacity_micromap / MotionBlur / LSS  : {} / {} / {} (spheres={}, lss={})",
            caps.supports_opacity_micromap,
            caps.supports_rt_motion_blur,
            caps.supports_linear_swept_spheres,
            caps.supports_lss_spheres,
            caps.supports_lss_linear_swept_spheres
        );
        println!(
            "  VK_KHR_cooperative_matrix         : {} (NV CoopMat2={}, CoopVec={})",
            caps.supports_cooperative_matrix,
            caps.supports_cooperative_matrix2,
            caps.supports_cooperative_vector
        );
        println!(
            "  VK_EXT_descriptor_indexing        : {}",
            caps.supports_descriptor_indexing
        );
        println!(
            "  VK_KHR_synchronization2           : {}",
            caps.supports_synchronization2
        );
        println!("----------------------------------------------------------------");
        println!(
            "  Streamline SDK Path               : {}",
            va.streamline_sdk_path.as_deref().unwrap_or("<not found>")
        );
        println!(
            "  Streamline DLL Loaded / slInit    : {} / {}",
            va.streamline_dll_loaded, va.sl_init_symbol_found
        );
        println!(
            "  NVIDIA DLSS Plugins (RR / SR / FG): {} / {} / {}",
            va.dlss_rr_plugin_present, va.dlss_sr_plugin_present, va.dlss_fg_plugin_present
        );
        println!(
            "  NVIDIA NRD / AMD FSR 4 Present    : {} / {}",
            va.nrd_library_present, va.fsr4_library_present
        );
        println!(
            "  Active VulkanRtDenoiserMode       : {:?} (probe={:?})",
            scene_out.denoiser_mode, va.active_denoiser
        );
        println!(
            "  Streamline Feature Query          : loaded={}, core7={}, rr={}, sr={}, fg={}, fallback={}",
            sl_query.interposer_loaded,
            sl_query.all_core_exports_resolved,
            sl_query.dlss_rr_ready,
            sl_query.dlss_sr_ready,
            sl_query.dlss_fg_ready,
            sl_query.fallback_recommended
        );
        println!(
            "  Streamline Diagnostic             : {}",
            sl_query.diagnostic
        );
        println!("----------------------------------------------------------------");
        println!(
            "  Shader Compiler / SPIR-V 1.6      : {compiler_label} (rt={}B, denoise={}B, tonemap={}B)",
            shader.raytrace_spv.len(),
            shader.denoise_spv.len(),
            shader.tonemap_spv.len()
        );
        println!("  Scene ID                          : {}", lockfile.scene_id);
        println!(
            "  Resolution / Temporal Frames      : {}x{} ({} frames)",
            opts.width, opts.height, opts.frames
        );
        println!(
            "  Active VulkanRtPipelineMode       : {} ({})",
            scene_out.active_pipeline_mode.as_str(),
            scene_out.active_pipeline_mode.display_name()
        );
        println!(
            "  Hardware Accel Structures         : TLAS instances={}, BLAS count={}, CLAS clusters={}, Meshlet draws={}, SER passes={}",
            scene_out.tlas_instance_count,
            scene_out.blas_count,
            scene_out.clas_cluster_count,
            scene_out.meshlet_draw_count,
            scene_out.ser_reordered_passes
        );
        println!(
            "  GPU Timestamp Profiling           : pass1={:.3} ms, total={:.3} ms",
            scene_out.gpu_pass1_ms, scene_out.gpu_total_ms
        );
        println!(
            "  3x3 Luma Variance (Denoised)      : {:.6} -> {:.6} ({:+.1}% noise reduction)",
            scene_out.noisy_luma_variance,
            scene_out.denoised_luma_variance,
            variance_reduction_pct
        );
        println!(
            "  Cutaway BVH Zero Light-Leak       : cutaway_luma={:.4} (rgb=[{:.2},{:.2},{:.2}]) vs open_luma={:.4} (rgb=[{:.2},{:.2},{:.2}])",
            cutaway_luma,
            cutaway_rgb[0],
            cutaway_rgb[1],
            cutaway_rgb[2],
            open_luma,
            open_rgb[0],
            open_rgb[1],
            open_rgb[2]
        );
        println!(
            "  Cutaway Interior Ratio            : {:.2}% ({:.1}% overhead sun blocked, mask={:#04b})",
            cutaway_ratio_pct,
            cutaway_blocked_pct,
            GeometryVisibilityMask::ROOF_CUTAWAY_NO_LEAK.0
        );
        println!("----------------------------------------------------------------");
        println!(
            "  1. Noisy 1-spp RT    : {} ({} B)",
            noisy_path.display(),
            file_bytes(&noisy_path)
        );
        println!(
            "  2. Denoised RT       : {} ({} B)",
            denoised_path.display(),
            file_bytes(&denoised_path)
        );
        println!(
            "  3. Cutaway Zero-Leak : {} ({} B)",
            cutaway_path.display(),
            file_bytes(&cutaway_path)
        );
        println!("----------------------------------------------------------------");
        if zero_leak_ok && denoiser_ok {
            println!(
                "  VERDICT: VULKAN 1.4 HW RT + TEMPORAL DENOISER + ZERO-LEAK CUTAWAY VERIFIED."
            );
            ExitCode::SUCCESS
        } else {
            eprintln!(
                "  VERDICT: RT-PROBE ASSERTION FAILED (denoiser_ok={denoiser_ok}, zero_leak_ok={zero_leak_ok})."
            );
            ExitCode::FAILURE
        }
    }
}

#[cfg(target_os = "macos")]
use macos_probe::run_rt_probe_macos;
#[cfg(any(target_os = "windows", target_os = "linux"))]
use vulkan_probe::run_rt_probe_vulkan;

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parse_rt_probe_args_validates_defaults_and_options() {
        let def = parse_rt_probe_args(&[]).expect("default rt-probe args");
        assert_eq!(def.scene_dir, Path::new(DEFAULT_RT_PROBE_SCENE_DIR));
        assert_eq!(def.out_dir, Path::new(DEFAULT_RT_PROBE_OUT_DIR));
        assert_eq!((def.width, def.height), (640, 360));
        assert_eq!(def.frames, 8);
        assert!(!def.allow_no_gpu);

        let custom = parse_rt_probe_args(&[
            "--scene".to_owned(),
            "scenes/demo".to_owned(),
            "--out".to_owned(),
            "target/rt_custom".to_owned(),
            "--size".to_owned(),
            "800x450".to_owned(),
            "--frames".to_owned(),
            "12".to_owned(),
            "--allow-no-gpu".to_owned(),
        ])
        .expect("custom rt-probe args");
        assert_eq!(custom.scene_dir, Path::new("scenes/demo"));
        assert_eq!(custom.out_dir, Path::new("target/rt_custom"));
        assert_eq!((custom.width, custom.height), (800, 450));
        assert_eq!(custom.frames, 12);
        assert!(custom.allow_no_gpu);
        assert_eq!(
            def.pipeline,
            RtProbePipelineArg::Single(VulkanRtPipelineMode::AutoFrontier)
        );

        let cmp = parse_rt_probe_args(&["--pipeline".to_owned(), "compare-all".to_owned()])
            .expect("compare-all pipeline arg");
        assert_eq!(cmp.pipeline, RtProbePipelineArg::CompareAll);
        let ser = parse_rt_probe_args(&["--pipeline".to_owned(), "ser".to_owned()])
            .expect("ser pipeline arg");
        assert_eq!(
            ser.pipeline,
            RtProbePipelineArg::Single(VulkanRtPipelineMode::NvSerHitObject)
        );
        let ser_clas = parse_rt_probe_args(&["--pipeline".to_owned(), "ser-clas".to_owned()])
            .expect("ser-clas pipeline arg");
        assert_eq!(
            ser_clas.pipeline,
            RtProbePipelineArg::Single(VulkanRtPipelineMode::NvSerClasHitObject)
        );
        let heavy = parse_rt_probe_args(&[
            "--pipeline".to_owned(),
            "compare-heavy".to_owned(),
            "--heavy-size".to_owned(),
            "1920x1080".to_owned(),
        ])
        .expect("compare-heavy pipeline arg");
        assert_eq!(heavy.pipeline, RtProbePipelineArg::CompareAll);
        assert!(heavy.heavy);
        assert_eq!((heavy.heavy_width, heavy.heavy_height), (1920, 1080));
        let heavy_flag = parse_rt_probe_args(&["--heavy".to_owned()]).expect("--heavy flag");
        assert!(heavy_flag.heavy);
        assert_eq!((heavy_flag.heavy_width, heavy_flag.heavy_height), (2560, 1440));
        assert!(parse_rt_probe_args(&["--pipeline".to_owned(), "invalid-pipe".to_owned()]).is_err());

        assert!(parse_rt_probe_args(&["--frames".to_owned(), "0".to_owned()]).is_err());
        assert!(parse_rt_probe_args(&["--size".to_owned(), "64x64".to_owned()]).is_err());
        assert!(parse_rt_probe_args(&["--bogus".to_owned()]).is_err());
    }
}
