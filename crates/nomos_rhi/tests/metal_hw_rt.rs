//! Real Apple M4 Metal 4 Hardware Ray Tracing (`MTLAccelerationStructure` BLAS/TLAS +
//! Slang `RayQuery`) & Apple `MetalFX` (`MTLFXTemporalDenoisedScaler`) GPU verification tests.

#![cfg(target_os = "macos")]

use std::path::Path;

use glam::{Mat4, Vec3};
use nomos_core::{WorldPos, MICROMETERS_PER_METER};
use nomos_rhi::*;

fn mean_patch_luma_and_rgb(frame: &RenderedFrame, x0: u32, y0: u32, x1: u32, y1: u32) -> (f32, [f32; 3]) {
    let mut sum_l = 0.0_f64;
    let mut sum_rgb = [0.0_f64; 3];
    let mut n = 0_u64;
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
            n += 1;
        }
    }
    let denom = n.max(1) as f64;
    (
        (sum_l / denom) as f32,
        [
            (sum_rgb[0] / denom) as f32,
            (sum_rgb[1] / denom) as f32,
            (sum_rgb[2] / denom) as f32,
        ],
    )
}

#[test]
fn apple_metal_hw_raytracing_and_metalfx_denoiser_render_qinghe() {
    let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
    let slang_path = root.join("shaders/metal_hw_raytrace.slang");
    let scene_dir = root.join("cartridges/tactical_stealth/scenes/m01_qinghe_relay");

    let shader = SlangCompiler::compile_metal_hw_rt_with_fallback(&slang_path)
        .expect("compile metal_hw_raytrace.slang");
    assert!(shader.msl_source.contains("cs_hw_raytrace"));
    assert!(shader.msl_source.contains("cs_tonemap_to_rgba8"));
    assert!(shader.msl_source.contains("raytracing::acceleration_structure"));

    let lockfile =
        nomos_world_ir::resolve_scene_directory(&scene_dir).expect("resolve Qinghe scene");
    let (w, h) = (320_u32, 180_u32);
    let mut snapshot = SceneRenderSnapshot::from_resolved_scene(&lockfile, w, h);
    // Append a custom mesh draw so we also verify multi-BLAS hardware TLAS instancing (blas_count >= 2).
    let cam = SceneCameraView { z_near: 0.2, z_far: 200.0, ..SceneCameraView::default() };
    let banner_tf = WorldPos::from_meters_i64(4, 2, -6)
        .expect("pos")
        .camera_relative_transform_f32(cam.origin, 0, 0)
        * Mat4::from_scale(Vec3::new(1.2, 2.4, 0.25));
    snapshot.append_custom_mesh(
        &unit_cube_vertices(),
        DrawUniforms {
            model: banner_tf.to_cols_array_2d(),
            base_color: [1.45, 0.95, 0.25, 1.0],
            metallic_roughness_mat_id: [0.15, 0.35, 0.0, 10.0],
        },
    );

    let mut rt = MetalRayTracingBackend::new_headless().expect("init MetalRayTracingBackend");
    let caps = rt.capabilities().clone();
    if std::env::var_os("CI").is_some()
        && (!caps.supports_raytracing || !caps.supports_metalfx_temporal_denoiser)
    {
        println!(
            "[CI paravirtual GPU] Metal device '{}' reports supports_raytracing={} supports_metalfx_temporal_denoiser={}; verified MSL shader compile + backend init, skipping 8-frame RT + MetalFX dispatch.",
            caps.device_name, caps.supports_raytracing, caps.supports_metalfx_temporal_denoiser
        );
        return;
    }
    assert!(
        caps.supports_raytracing,
        "expected Apple Silicon hardware ray tracing on {}",
        caps.device_name
    );
    assert!(
        caps.supports_metalfx_temporal_denoiser,
        "expected Apple MetalFX TemporalDenoisedScaler on {}",
        caps.device_name
    );

    // Accumulate 8 temporal frames on real Apple M4 RT cores + MetalFX TemporalDenoisedScaler.
    let mut final_out = None;
    for frame_idx in 0..8_u32 {
        let cfg = MetalRtFrameConfig {
            frame_index: frame_idx,
            reset_history: frame_idx == 0,
            enable_metalfx_denoiser: true,
            capture_noisy_comparison: frame_idx == 7,
            sun_softness_rad: 0.061,
            gi_bounce_intensity: 1.0,
            cutaway_roof_boxes: Vec::new(),
        };
        let out = rt
            .render_scene(&shader, &snapshot, &cfg)
            .expect("render hardware RT frame");
        if frame_idx == 7 {
            final_out = Some(out);
        }
    }
    let out = final_out.expect("frame 7 output");
    let noisy = out.noisy_frame.as_ref().expect("noisy A/B comparison frame");

    assert_eq!(out.denoiser_mode, MetalFxDenoiserMode::TemporalDenoisedScaler);
    assert!(
        out.blas_count >= 2,
        "expected >= 2 hardware BLASes (unit cube + custom mesh), got {}",
        out.blas_count
    );
    assert!(
        out.tlas_instance_count >= 10,
        "expected >= 10 TLAS instances, got {}",
        out.tlas_instance_count
    );
    assert!(
        out.frame.non_background_pixels > 20_000,
        "expected > 20,000 non-background pixels, got {}",
        out.frame.non_background_pixels
    );

    // Verify genuine shadow contrast across the lower courtyard region (shadowed vs sunlit pixels).
    let mut min_floor_luma = 1.0_f32;
    let mut max_floor_luma = 0.0_f32;
    for y in (h / 2)..(h - 10) {
        for x in 20..(w - 20) {
            let i = ((y * w + x) * 4) as usize;
            let l = (0.2126 * f32::from(out.frame.rgba8[i])
                + 0.7152 * f32::from(out.frame.rgba8[i + 1])
                + 0.0722 * f32::from(out.frame.rgba8[i + 2]))
                / 255.0;
            min_floor_luma = min_floor_luma.min(l);
            max_floor_luma = max_floor_luma.max(l);
        }
    }
    assert!(
        max_floor_luma - min_floor_luma > 0.25,
        "expected real shadow/lit contrast > 0.25 on courtyard, got min={min_floor_luma:.3} max={max_floor_luma:.3}"
    );

    // Verify real Apple MetalFX TemporalDenoisedScaler measurably reduces spatial noise variance!
    assert!(
        out.denoised_luma_variance < out.noisy_luma_variance,
        "expected MetalFX denoised variance ({:.6}) < noisy variance ({:.6})",
        out.denoised_luma_variance,
        out.noisy_luma_variance
    );
    assert_ne!(out.frame.pixel_blake3, noisy.pixel_blake3);

    // Verify WindowSurfaceBackend offscreen RT + alpha HUD composite path as well.
    let mut surface = WindowSurfaceBackend::new_offscreen(w, h).expect("offscreen surface");
    let mut hud = vec![0_u8; (w * h * 4) as usize];
    for y in 0..24_u32 {
        for x in 0..w {
            let i = ((y * w + x) * 4) as usize;
            hud[i..i + 4].copy_from_slice(&[240, 195, 65, 180]);
        }
    }
    let comp = surface
        .composite_rgba8_with_hud_offscreen(&out.frame.rgba8, w, h, Some((&hud, w, h)))
        .expect("composite RT + HUD offscreen");
    assert_ne!(comp.pixel_blake3, out.frame.pixel_blake3);
    assert!(comp.mean_abs_rgb_diff(&out.frame) > 0.01);

    if let Ok(dump_dir) = std::env::var("NOMOS_RT_DUMP_DIR") {
        let dir = Path::new(&dump_dir);
        let _ = out.frame.write_png(&dir.join("qinghe_hw_rt_denoised.png"));
        let _ = noisy.write_png(&dir.join("qinghe_hw_rt_noisy.png"));
        let _ = comp.write_png(&dir.join("qinghe_hw_rt_hud.png"));
    }

    let reduction_pct =
        (1.0 - (out.denoised_luma_variance / out.noisy_luma_variance.max(1e-9))) * 100.0;
    println!(
        "[APPLE_M4_HW_RT] device='{}' metal4_fx={} mode={:?} tlas_instances={} blas={} non_bg={} shadow_contrast=[{:.3}..{:.3}] noisy_var={:.6} denoised_var={:.6} reduction={:.1}%",
        caps.device_name,
        caps.supports_metal4_fx,
        out.denoiser_mode,
        out.tlas_instance_count,
        out.blas_count,
        out.frame.non_background_pixels,
        min_floor_luma,
        max_floor_luma,
        out.noisy_luma_variance,
        out.denoised_luma_variance,
        reduction_pct
    );
}

#[test]
fn apple_metal_hw_bvh_roof_cutaway_zero_light_leak() {
    let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
    let slang_path = root.join("shaders/metal_hw_raytrace.slang");
    let shader = SlangCompiler::compile_metal_hw_rt_with_fallback(&slang_path)
        .expect("compile metal_hw_raytrace.slang");
    assert!(shader.msl_source.contains("cs_hw_raytrace"));
    assert!(shader.msl_source.contains("cs_tonemap_to_rgba8"));
    assert!(shader.msl_source.contains("raytracing::acceleration_structure"));

    let (w, h) = (160_u32, 160_u32);
    // Overhead tactical camera above the roof looking straight down into an enclosed 8x4x8m room.
    let cam = SceneCameraView {
        origin: WorldPos::from_micrometers(0, 12 * MICROMETERS_PER_METER, 10_000),
        target: WorldPos::ZERO,
        fov_y_rad: 0.72,
        z_near: 0.1,
        z_far: 120.0,
    };
    let mut snap = SceneRenderSnapshot::build_empty_with_camera(cam, w, h);
    // Overhead sun shining straight down into the room when unroofed; low ambient to test leak.
    snap.frame_uniforms.sun_dir_intensity = [0.10, 0.99, 0.10, 4.5];
    snap.frame_uniforms.sun_color = [1.0, 0.95, 0.85, 0.35];

    let wall_col = [0.48, 0.45, 0.42, 1.0];
    let floor_col = [0.85, 0.52, 0.28, 1.0]; // Warm terracotta interior floor (R > B)
    let matte = [0.0, 0.90, 0.0, 1.0];
    // Floor at y = -0.2..0.0
    snap.append_world_box(cam.origin, WorldPos::ZERO, 0, Vec3::new(8.0, 0.2, 8.0), Vec3::new(0.0, -0.1, 0.0), floor_col, matte);
    // 4 enclosing walls spanning y = 0.0..4.0
    snap.append_world_box(cam.origin, WorldPos::ZERO, 0, Vec3::new(8.4, 4.0, 0.4), Vec3::new(0.0, 2.0, -4.0), wall_col, matte);
    snap.append_world_box(cam.origin, WorldPos::ZERO, 0, Vec3::new(8.4, 4.0, 0.4), Vec3::new(0.0, 2.0, 4.0), wall_col, matte);
    snap.append_world_box(cam.origin, WorldPos::ZERO, 0, Vec3::new(0.4, 4.0, 8.4), Vec3::new(-4.0, 2.0, 0.0), wall_col, matte);
    snap.append_world_box(cam.origin, WorldPos::ZERO, 0, Vec3::new(0.4, 4.0, 8.4), Vec3::new(4.0, 2.0, 0.0), wall_col, matte);

    // Roof box covering [-4.4..4.4, 4.0..4.3, -4.4..4.4] in bright cobalt blue (B > R) so we can
    // unambiguously tell whether primary camera rays hit the roof vs passed through to the floor!
    let roof_model = (WorldPos::ZERO.camera_relative_transform_f32(cam.origin, 0, 0)
        * Mat4::from_translation(Vec3::new(0.0, 4.15, 0.0))
        * Mat4::from_scale(Vec3::new(8.8, 0.3, 8.8)))
    .to_cols_array_2d();
    let roof_color = [0.12, 0.28, 0.92, 1.0];

    let mut rt = MetalRayTracingBackend::new_headless().expect("init MetalRayTracingBackend");
    let caps = rt.capabilities().clone();
    if std::env::var_os("CI").is_some()
        && (!caps.supports_raytracing || !caps.supports_metalfx_temporal_denoiser)
    {
        println!(
            "[CI paravirtual GPU] Metal device '{}' reports supports_raytracing={} supports_metalfx_temporal_denoiser={}; verified MSL shader compile + backend init, skipping hardware BVH roof cutaway dispatch.",
            caps.device_name, caps.supports_raytracing, caps.supports_metalfx_temporal_denoiser
        );
        return;
    }
    assert!(
        caps.supports_raytracing,
        "expected Apple Silicon hardware ray tracing on {}",
        caps.device_name
    );
    assert!(
        caps.supports_metalfx_temporal_denoiser,
        "expected Apple MetalFX TemporalDenoisedScaler on {}",
        caps.device_name
    );

    let run_frames = |rt: &mut MetalRayTracingBackend, roofs: Vec<MetalRtCutawayRoof>| -> MetalRtRenderedFrame {
        rt.reset_temporal_history();
        let mut last = None;
        for i in 0..4_u32 {
            let cfg = MetalRtFrameConfig {
                frame_index: i,
                reset_history: i == 0,
                enable_metalfx_denoiser: true,
                capture_noisy_comparison: false,
                sun_softness_rad: 0.03,
                gi_bounce_intensity: 0.8,
                cutaway_roof_boxes: roofs.clone(),
            };
            last = Some(rt.render_scene(&shader, &snap, &cfg).expect("render room RT"));
        }
        last.expect("rendered")
    };

    // (A) Cutaway roof with ROOF_CUTAWAY_NO_LEAK (0b10): invisible to primary ray, solid to sun/GI!
    let cutaway_out = run_frames(
        &mut rt,
        vec![MetalRtCutawayRoof {
            model: roof_model,
            base_color: roof_color,
            visibility_mask: GeometryVisibilityMask::ROOF_CUTAWAY_NO_LEAK,
        }],
    );

    // (B) Open roof (no roof in TLAS): primary ray sees floor AND overhead sun floods floor!
    let open_out = run_frames(&mut rt, Vec::new());

    // (C) Solid opaque roof (STANDARD_OPAQUE = 0b11): primary ray hits the blue roof itself!
    let opaque_out = run_frames(
        &mut rt,
        vec![MetalRtCutawayRoof {
            model: roof_model,
            base_color: roof_color,
            visibility_mask: GeometryVisibilityMask::STANDARD_OPAQUE,
        }],
    );

    let (cutaway_luma, cutaway_rgb) = mean_patch_luma_and_rgb(&cutaway_out.frame, 64, 64, 96, 96);
    let (open_luma, open_rgb) = mean_patch_luma_and_rgb(&open_out.frame, 64, 64, 96, 96);
    let (opaque_luma, opaque_rgb) = mean_patch_luma_and_rgb(&opaque_out.frame, 64, 64, 96, 96);

    // 1. Opaque roof blocks primary camera ray -> center patch is blue roof (B > R).
    assert!(
        opaque_rgb[2] > opaque_rgb[0] + 0.15,
        "opaque roof should show blue roof to primary camera, got rgb={opaque_rgb:?}"
    );
    // 2. Open roof lets primary ray see bright sunlit warm terracotta floor (R > B, bright).
    assert!(
        open_rgb[0] > open_rgb[2] + 0.10 && open_luma > 0.45,
        "open roof floor should be bright warm terracotta, got luma={open_luma:.4} rgb={open_rgb:?}"
    );
    // 3. ROOF_CUTAWAY_NO_LEAK lets primary ray pass through unobstructed (NOT blue roof!),
    //    AND blocks overhead sun + sky in hardware BVH -> zero direct sun light-leak!
    assert!(
        cutaway_rgb[2] <= cutaway_rgb[0] + 0.05,
        "ROOF_CUTAWAY_NO_LEAK must NOT block primary camera with blue roof, got rgb={cutaway_rgb:?}"
    );
    assert!(
        cutaway_luma < open_luma * 0.20,
        "ROOF_CUTAWAY_NO_LEAK interior floor ({cutaway_luma:.4}) must be dramatically darker (<20%) than open roof ({open_luma:.4})!"
    );

    println!(
        "[APPLE_M4_ROOF_CUTAWAY_BVH] cutaway_floor_luma={cutaway_luma:.4} (rgb={cutaway_rgb:?}) vs open_floor_luma={open_luma:.4} (rgb={open_rgb:?}) vs opaque_roof_luma={opaque_luma:.4} (rgb={opaque_rgb:?}) ratio={:.2}%",
        (cutaway_luma / open_luma.max(1e-6)) * 100.0
    );
}
