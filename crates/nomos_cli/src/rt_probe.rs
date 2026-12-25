//! `nomos rt-probe` — Apple Metal 4 Hardware Ray Tracing (`MTLAccelerationStructure` BLAS/TLAS +
//! Slang `RayQuery`) & Real Apple `MetalFX` (`MTLFXTemporalDenoisedScaler`) Diagnostic CLI.
//!
//! Zero reverse dependency on `cartridges/*` or `tools/*`: default `--scene` is a runtime
//! filesystem path string only.

use std::path::{Path, PathBuf};
use std::process::ExitCode;

use crate::parse_size_arg;

pub(crate) const DEFAULT_RT_PROBE_SCENE_DIR: &str =
    "cartridges/tactical_stealth/scenes/m01_qinghe_relay";
pub(crate) const DEFAULT_RT_PROBE_OUT_DIR: &str = "target/nomos_preview/metal_rt";
pub(crate) const DEFAULT_RT_PROBE_WIDTH: u32 = 640;
pub(crate) const DEFAULT_RT_PROBE_HEIGHT: u32 = 360;
pub(crate) const DEFAULT_RT_PROBE_FRAMES: u32 = 8;

/// Resolves `shaders/metal_hw_raytrace.slang` from workspace root or crate-relative fallback.
pub(crate) fn resolve_metal_hw_rt_shader_path() -> PathBuf {
    let cwd_path = Path::new("shaders/metal_hw_raytrace.slang");
    if cwd_path.exists() {
        cwd_path.to_path_buf()
    } else {
        Path::new(env!("CARGO_MANIFEST_DIR")).join("../../shaders/metal_hw_raytrace.slang")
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
}

impl Default for RtProbeOptions {
    fn default() -> Self {
        Self {
            scene_dir: PathBuf::from(DEFAULT_RT_PROBE_SCENE_DIR),
            out_dir: PathBuf::from(DEFAULT_RT_PROBE_OUT_DIR),
            width: DEFAULT_RT_PROBE_WIDTH,
            height: DEFAULT_RT_PROBE_HEIGHT,
            frames: DEFAULT_RT_PROBE_FRAMES,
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
            other => {
                return Err(format!(
                    "Unknown option '{other}' for `nomos rt-probe`.\nUsage: nomos rt-probe [--scene <dir>] [--out <dir>] [--size <WxH>] [--frames <N>]"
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

    #[cfg(not(target_os = "macos"))]
    {
        println!("================================================================");
        println!(" Nomos RT-Probe — Apple Metal 4 HW RT & MetalFX Diagnostic CLI");
        println!("================================================================");
        println!(
            "  Host Platform : {}-{}",
            std::env::consts::ARCH,
            std::env::consts::OS
        );
        println!("  Scene Path    : {}", opts.scene_dir.display());
        println!("  Output Dir    : {}", opts.out_dir.display());
        println!(
            "  Note          : Native Apple Metal 4 hardware RT (MTLAccelerationStructure) & MetalFX"
        );
        println!(
            "                  denoiser probing requires macOS Apple Silicon. Skipping GPU dispatch."
        );
        ExitCode::SUCCESS
    }
}

#[cfg(target_os = "macos")]
mod macos_probe {
    use std::fs;
    use std::path::Path;
    use std::process::ExitCode;

    use glam::{Mat4, Vec3};
    use nomos_core::WorldPos;
    use nomos_mcp::{Rgba8, RgbaCanvas};
    use nomos_rhi::{
        GeometryVisibilityMask, MetalRayTracingBackend, MetalRtCutawayRoof, MetalRtFrameConfig,
        RenderedFrame, RhiBackendTrack, SceneCameraView, SceneRenderSnapshot,
        ShaderCompilerOrigin, SlangCompiler,
    };
    use nomos_world_ir::resolve_scene_directory;

    use super::{resolve_metal_hw_rt_shader_path, RtProbeOptions};

    fn mean_patch_luma_and_rgb(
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
    fn build_enclosed_room_cutaway_probe(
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
            WorldPos::from_micrometers(
                -2_600_000,
                0,
                -2_600_000,
            ),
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

    /// Composes a side-by-side diagnostic PNG comparing the real Apple M4 hardware BVH
    /// `ROOF_CUTAWAY_NO_LEAK` (`0b10`) render on the left with the open-roof render on the right.
    fn compose_cutaway_comparison_frame(
        cutaway: &RenderedFrame,
        open: &RenderedFrame,
        cutaway_luma: f32,
        open_luma: f32,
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
            "APPLE METAL TLAS BVH ROOF CUTAWAY PROOF | INTERIOR RATIO={ratio_pct:.2}% ({blocked_pct:.1}% SUN BLOCKED)"
        );
        canvas.draw_text(8, bot_y + 6, &footer, 1, text_hi);

        RenderedFrame::from_rgba8(
            RhiBackendTrack::MacOsMetal,
            comp_w,
            comp_h,
            canvas.pixels,
            cutaway.render_graph_blake3,
        )
    }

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

        let cutaway_comp =
            compose_cutaway_comparison_frame(&cutaway_frame, &open_frame, cutaway_luma, open_luma);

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

#[cfg(target_os = "macos")]
use macos_probe::run_rt_probe_macos;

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

        let custom = parse_rt_probe_args(&[
            "--scene".to_owned(),
            "scenes/demo".to_owned(),
            "--out".to_owned(),
            "target/rt_custom".to_owned(),
            "--size".to_owned(),
            "800x450".to_owned(),
            "--frames".to_owned(),
            "12".to_owned(),
        ])
        .expect("custom rt-probe args");
        assert_eq!(custom.scene_dir, Path::new("scenes/demo"));
        assert_eq!(custom.out_dir, Path::new("target/rt_custom"));
        assert_eq!((custom.width, custom.height), (800, 450));
        assert_eq!(custom.frames, 12);

        assert!(parse_rt_probe_args(&["--frames".to_owned(), "0".to_owned()]).is_err());
        assert!(parse_rt_probe_args(&["--size".to_owned(), "64x64".to_owned()]).is_err());
        assert!(parse_rt_probe_args(&["--bogus".to_owned()]).is_err());
    }
}
