//! Live `<500ms` `.slang` / `.ron` hot-reload loop for `nomos dev`.

use std::fs;
use std::path::{Path, PathBuf};
use std::process::ExitCode;
use std::sync::mpsc;
use std::time::Duration;

use nomos_rhi::{
    CompiledShaderPair, RenderedFrame, SceneRenderSnapshot, SlangCompiler, WgpuBackend,
};
#[cfg(target_os = "macos")]
use nomos_rhi::MetalBackend;
use nomos_world_ir::{resolve_scene_directory, write_resolved_lockfile, ResolvedSceneLockfile};
use notify::{Event, RecursiveMode, Watcher};

const DEFAULT_SCENE_DIR: &str = "cartridges/tactical_stealth/scenes/m01_qinghe_relay";
const DEFAULT_SHADER_PATH: &str = "shaders/pbr_basic.slang";
const DEFAULT_OUT_DIR: &str = "target/nomos_preview";
const DEFAULT_WIDTH: u32 = 640;
const DEFAULT_HEIGHT: u32 = 360;
const HOT_RELOAD_BUDGET_MS: u64 = 500;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum TrackSelection {
    Both,
    Metal,
    Wgpu,
}

struct DevOptions {
    scene_dir: PathBuf,
    shader_path: PathBuf,
    out_dir: PathBuf,
    track: TrackSelection,
    once: bool,
    smoke_hot_reload: bool,
}

struct PersistentBackends {
    #[cfg(target_os = "macos")]
    metal: Option<MetalBackend>,
    wgpu: Option<WgpuBackend>,
}

impl PersistentBackends {
    fn init(track: TrackSelection) -> Result<Self, String> {
        #[cfg(target_os = "macos")]
        let metal = if matches!(track, TrackSelection::Both | TrackSelection::Metal) {
            Some(MetalBackend::new_headless().map_err(|e| e.to_string())?)
        } else {
            None
        };
        let wgpu = if matches!(track, TrackSelection::Both | TrackSelection::Wgpu) {
            Some(WgpuBackend::new_headless().map_err(|e| e.to_string())?)
        } else {
            None
        };
        Ok(Self {
            #[cfg(target_os = "macos")]
            metal,
            wgpu,
        })
    }

    fn describe(&self) {
        #[cfg(target_os = "macos")]
        if let Some(m) = &self.metal {
            println!("  Metal Track   : {}", m.device_name());
        }
        if let Some(w) = &self.wgpu {
            println!(
                "  WebGPU Track  : {} ({})",
                w.adapter_name(),
                w.backend_name()
            );
        }
    }
}

struct ReloadTelemetry {
    resolve_ms: u64,
    slang_ms: u64,
    render_ms: u64,
    total_ms: u64,
    metal_frame: Option<RenderedFrame>,
    wgpu_frame: Option<RenderedFrame>,
    mad_rgb: Option<f32>,
}

struct ReloadSession<'a> {
    scene_dir: &'a Path,
    shader_path: &'a Path,
    out_dir: &'a Path,
    backends: &'a PersistentBackends,
    cached_lock: Option<ResolvedSceneLockfile>,
    cached_shaders: Option<CompiledShaderPair>,
    write_lockfile: bool,
}

#[allow(clippy::disallowed_types, clippy::disallowed_methods)]
fn execute_reload_cycle(
    label: &str,
    session: &mut ReloadSession<'_>,
    reload_scene: bool,
    reload_shader: bool,
) -> Result<ReloadTelemetry, String> {
    let total_start = std::time::Instant::now();

    let resolve_start = std::time::Instant::now();
    if reload_scene || session.cached_lock.is_none() {
        let lock = resolve_scene_directory(session.scene_dir).map_err(|e| e.to_string())?;
        if session.write_lockfile {
            let _ =
                write_resolved_lockfile(session.scene_dir, &lock).map_err(|e| e.to_string())?;
        }
        session.cached_lock = Some(lock);
    }
    let resolve_ms = resolve_start.elapsed().as_millis() as u64;

    let slang_start = std::time::Instant::now();
    if reload_shader || session.cached_shaders.is_none() {
        let compiled = SlangCompiler::compile_pbr_dual_track_with_fallback(session.shader_path)
            .map_err(|e| e.to_string())?;
        session.cached_shaders = Some(compiled);
    }
    let slang_ms = slang_start.elapsed().as_millis() as u64;

    let lock = session.cached_lock.as_ref().expect("lock cached");
    let shaders = session.cached_shaders.as_ref().expect("shaders cached");
    let snapshot = SceneRenderSnapshot::from_resolved_scene(lock, DEFAULT_WIDTH, DEFAULT_HEIGHT);

    let render_start = std::time::Instant::now();
    #[cfg(target_os = "macos")]
    let metal_frame = if let Some(metal) = &session.backends.metal {
        let frame = metal
            .render_scene(shaders, &snapshot)
            .map_err(|e| e.to_string())?;
        frame
            .write_png(&session.out_dir.join("frame_metal.png"))
            .map_err(|e| e.to_string())?;
        Some(frame)
    } else {
        None
    };
    #[cfg(not(target_os = "macos"))]
    let metal_frame: Option<RenderedFrame> = None;

    let wgpu_frame = if let Some(wgpu) = &session.backends.wgpu {
        let frame = wgpu
            .render_scene(shaders, &snapshot)
            .map_err(|e| e.to_string())?;
        frame
            .write_png(&session.out_dir.join("frame_wgpu.png"))
            .map_err(|e| e.to_string())?;
        Some(frame)
    } else {
        None
    };
    let render_ms = render_start.elapsed().as_millis() as u64;
    let total_ms = total_start.elapsed().as_millis() as u64;

    let mad_rgb = match (&metal_frame, &wgpu_frame) {
        (Some(m), Some(w)) => Some(m.mean_abs_rgb_diff(w)),
        _ => None,
    };

    let budget_badge = if total_ms < HOT_RELOAD_BUDGET_MS {
        "OK <500ms"
    } else {
        "SLOW >=500ms"
    };
    println!(
        "  [{budget_badge}] {label:<18} :: resolve={resolve_ms}ms slang={slang_ms}ms render={render_ms}ms total={total_ms}ms | origin={:?}",
        shaders.compiler_origin
    );
    if let Some(m) = &metal_frame {
        println!(
            "              metal : {} non-bg px | blake3={}..",
            m.non_background_pixels,
            &m.pixel_blake3[..16]
        );
    }
    if let Some(w) = &wgpu_frame {
        println!(
            "              wgpu  : {} non-bg px | blake3={}..",
            w.non_background_pixels,
            &w.pixel_blake3[..16]
        );
    }
    if let Some(mad) = mad_rgb {
        println!(
            "              parity: MAD={:.6} ({:.3}/255)",
            mad,
            mad * 255.0
        );
    }

    Ok(ReloadTelemetry {
        resolve_ms,
        slang_ms,
        render_ms,
        total_ms,
        metal_frame,
        wgpu_frame,
        mad_rgb,
    })
}

fn is_relevant_watch_path(path: &Path) -> Option<(bool, bool)> {
    let file_name = path.file_name().and_then(|n| n.to_str())?;
    if file_name == "scene.resolved.ron"
        || file_name.ends_with(".resolved.ron")
        || file_name.ends_with(".tmp")
        || file_name.starts_with("._")
    {
        return None;
    }
    match path.extension().and_then(|e| e.to_str()) {
        Some("ron") => Some((true, false)),
        Some("slang") => Some((false, true)),
        _ => None,
    }
}

fn parse_dev_args(args: &[String]) -> Result<DevOptions, String> {
    let mut opts = DevOptions {
        scene_dir: PathBuf::from(DEFAULT_SCENE_DIR),
        shader_path: PathBuf::from(DEFAULT_SHADER_PATH),
        out_dir: PathBuf::from(DEFAULT_OUT_DIR),
        track: TrackSelection::Both,
        once: false,
        smoke_hot_reload: false,
    };

    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--scene" => {
                opts.scene_dir = PathBuf::from(args.get(i + 1).ok_or("missing --scene path")?);
                i += 2;
            }
            "--shader" => {
                opts.shader_path = PathBuf::from(args.get(i + 1).ok_or("missing --shader path")?);
                i += 2;
            }
            "--out" => {
                opts.out_dir = PathBuf::from(args.get(i + 1).ok_or("missing --out path")?);
                i += 2;
            }
            "--track" => {
                let raw = args.get(i + 1).ok_or("missing --track value")?;
                opts.track = match raw.as_str() {
                    "both" => TrackSelection::Both,
                    "metal" => TrackSelection::Metal,
                    "wgpu" => TrackSelection::Wgpu,
                    other => return Err(format!("invalid --track '{other}' (use both|metal|wgpu)")),
                };
                i += 2;
            }
            "--once" => {
                opts.once = true;
                i += 1;
            }
            "--smoke-hot-reload" => {
                opts.smoke_hot_reload = true;
                i += 1;
            }
            other => return Err(format!("unknown `nomos dev` option '{other}'")),
        }
    }
    Ok(opts)
}

fn copy_dir_recursive(src: &Path, dst: &Path) -> Result<(), String> {
    fs::create_dir_all(dst).map_err(|e| format!("{}: {e}", dst.display()))?;
    for entry in fs::read_dir(src).map_err(|e| format!("{}: {e}", src.display()))? {
        let entry = entry.map_err(|e| e.to_string())?;
        let from = entry.path();
        let to = dst.join(entry.file_name());
        if from.is_dir() {
            copy_dir_recursive(&from, &to)?;
        } else {
            fs::copy(&from, &to).map_err(|e| format!("{}: {e}", from.display()))?;
        }
    }
    Ok(())
}

fn wait_for_relevant_change(
    rx: &mpsc::Receiver<notify::Result<Event>>,
    timeout: Duration,
) -> Result<(bool, bool), String> {
    let deadline_start = {
        #[allow(clippy::disallowed_types, clippy::disallowed_methods)]
        std::time::Instant::now()
    };
    let mut need_scene = false;
    let mut need_shader = false;
    loop {
        #[allow(clippy::disallowed_types, clippy::disallowed_methods)]
        let elapsed = deadline_start.elapsed();
        if elapsed >= timeout {
            return Err("timed out waiting for file-watcher reload event".to_owned());
        }
        let remain = timeout - elapsed;
        match rx.recv_timeout(remain) {
            Ok(Ok(event)) => {
                for path in &event.paths {
                    if let Some((s, sh)) = is_relevant_watch_path(path) {
                        need_scene |= s;
                        need_shader |= sh;
                    }
                }
                if need_scene || need_shader {
                    // Coalesce burst edits (e.g., atomic save + truncate) within 25ms.
                    while let Ok(Ok(extra)) = rx.recv_timeout(Duration::from_millis(25)) {
                        for path in &extra.paths {
                            if let Some((s, sh)) = is_relevant_watch_path(path) {
                                need_scene |= s;
                                need_shader |= sh;
                            }
                        }
                    }
                    return Ok((need_scene, need_shader));
                }
            }
            Ok(Err(err)) => return Err(format!("watcher error: {err}")),
            Err(mpsc::RecvTimeoutError::Timeout) => {
                return Err("timed out waiting for file-watcher reload event".to_owned());
            }
            Err(mpsc::RecvTimeoutError::Disconnected) => {
                return Err("file watcher disconnected unexpectedly".to_owned());
            }
        }
    }
}

fn primary_hash(t: &ReloadTelemetry) -> String {
    t.metal_frame
        .as_ref()
        .or(t.wgpu_frame.as_ref())
        .map(|f| f.pixel_blake3.clone())
        .unwrap_or_default()
}

fn run_smoke_hot_reload(opts: &DevOptions, backends: &PersistentBackends) -> ExitCode {
    let temp_root = std::env::temp_dir().join(format!("nomos_hot_reload_{}", std::process::id()));
    let _ = fs::remove_dir_all(&temp_root);
    let temp_scene = temp_root.join("scene");
    let temp_shader_dir = temp_root.join("shaders");
    let temp_shader = temp_shader_dir.join("pbr_basic.slang");
    let temp_out = temp_root.join("out");

    let setup = (|| -> Result<(), String> {
        copy_dir_recursive(&opts.scene_dir, &temp_scene)?;
        fs::create_dir_all(&temp_shader_dir).map_err(|e| e.to_string())?;
        fs::copy(&opts.shader_path, &temp_shader).map_err(|e| e.to_string())?;
        Ok(())
    })();
    if let Err(err) = setup {
        eprintln!("[nomos dev --smoke-hot-reload] setup failed: {err}");
        let _ = fs::remove_dir_all(&temp_root);
        return ExitCode::FAILURE;
    }

    let (tx, rx) = mpsc::channel();
    let mut watcher = match notify::recommended_watcher(move |res| {
        let _ = tx.send(res);
    }) {
        Ok(w) => w,
        Err(err) => {
            eprintln!("[nomos dev --smoke-hot-reload] watcher init failed: {err}");
            let _ = fs::remove_dir_all(&temp_root);
            return ExitCode::FAILURE;
        }
    };
    if let Err(err) = watcher
        .watch(&temp_scene, RecursiveMode::Recursive)
        .and_then(|()| watcher.watch(&temp_shader_dir, RecursiveMode::NonRecursive))
    {
        eprintln!("[nomos dev --smoke-hot-reload] watch registration failed: {err}");
        let _ = fs::remove_dir_all(&temp_root);
        return ExitCode::FAILURE;
    }

    let mut session = ReloadSession {
        scene_dir: &temp_scene,
        shader_path: &temp_shader,
        out_dir: &temp_out,
        backends,
        cached_lock: None,
        cached_shaders: None,
        write_lockfile: false,
    };
    let outcome = (|| -> Result<(), String> {
        let baseline = execute_reload_cycle("baseline", &mut session, true, true)?;
        let base_hash = primary_hash(&baseline);

        // Drain any initial FS notifications from setup copies.
        while rx.recv_timeout(Duration::from_millis(120)).is_ok() {}

        // Trigger #1: Live .ron differential override edit.
        let arch_path = temp_scene.join("layers/01_architecture.ron");
        let arch_orig = fs::read_to_string(&arch_path).map_err(|e| e.to_string())?;
        let arch_edited =
            arch_orig.replace("\"torch_lit\": Bool(true)", "\"torch_lit\": Bool(false)");
        if arch_edited == arch_orig {
            return Err("expected torch_lit override in layers/01_architecture.ron".to_owned());
        }
        fs::write(&arch_path, arch_edited).map_err(|e| e.to_string())?;

        let (need_scene, need_shader) = wait_for_relevant_change(&rx, Duration::from_secs(5))?;
        let ron_reload =
            execute_reload_cycle("hot_reload_ron", &mut session, need_scene, need_shader)?;
        let ron_hash = primary_hash(&ron_reload);
        if ron_hash == base_hash {
            return Err(".ron hot-reload did not alter rendered frame BLAKE3!".to_owned());
        }
        if ron_reload.total_ms >= HOT_RELOAD_BUDGET_MS {
            return Err(format!(
                ".ron hot-reload exceeded {HOT_RELOAD_BUDGET_MS}ms budget: {}ms",
                ron_reload.total_ms
            ));
        }

        // Trigger #2: Live .slang shader sky-ambient edit.
        let slang_orig = fs::read_to_string(&temp_shader).map_err(|e| e.to_string())?;
        let slang_edited = slang_orig.replace(
            "float3(0.24, 0.31, 0.45)",
            "float3(0.55, 0.24, 0.18)",
        );
        if slang_edited == slang_orig {
            return Err("expected sky_col literal in shaders/pbr_basic.slang".to_owned());
        }
        fs::write(&temp_shader, slang_edited).map_err(|e| e.to_string())?;

        let (need_scene, need_shader) = wait_for_relevant_change(&rx, Duration::from_secs(5))?;
        let slang_reload =
            execute_reload_cycle("hot_reload_slang", &mut session, need_scene, need_shader)?;
        let slang_hash = primary_hash(&slang_reload);
        if slang_hash == ron_hash {
            return Err(".slang hot-reload did not alter rendered frame BLAKE3!".to_owned());
        }
        if slang_reload.total_ms >= HOT_RELOAD_BUDGET_MS {
            return Err(format!(
                ".slang hot-reload exceeded {HOT_RELOAD_BUDGET_MS}ms budget: {}ms",
                slang_reload.total_ms
            ));
        }

        println!("----------------------------------------------------------------");
        println!(
            "  VERDICT: HOT-RELOAD SMOKE PASSED (.ron={}ms, .slang={}ms, both <500ms & pixels changed).",
            ron_reload.total_ms, slang_reload.total_ms
        );
        let _ = (ron_reload.resolve_ms, ron_reload.slang_ms, ron_reload.render_ms);
        Ok(())
    })();

    let _ = fs::remove_dir_all(&temp_root);
    match outcome {
        Ok(()) => ExitCode::SUCCESS,
        Err(err) => {
            eprintln!("[nomos dev --smoke-hot-reload] FAILED: {err}");
            ExitCode::FAILURE
        }
    }
}

/// Entry point for the `nomos dev` subcommand.
pub fn run_dev(args: &[String]) -> ExitCode {
    let opts = match parse_dev_args(args) {
        Ok(o) => o,
        Err(err) => {
            eprintln!("[nomos dev] {err}");
            return ExitCode::from(2);
        }
    };

    println!("================================================================");
    println!(" Nomos Dev — Slang IMaterialFetch + Dual-Track Metal/WebGPU Loop");
    println!("================================================================");
    println!("  Scene Dir     : {}", opts.scene_dir.display());
    println!("  Shader Entry  : {}", opts.shader_path.display());
    println!("  Preview Out   : {}", opts.out_dir.display());

    let backends = match PersistentBackends::init(opts.track) {
        Ok(b) => b,
        Err(err) => {
            eprintln!("[nomos dev] Backend initialization failed: {err}");
            return ExitCode::FAILURE;
        }
    };
    backends.describe();
    println!("----------------------------------------------------------------");

    if opts.smoke_hot_reload {
        return run_smoke_hot_reload(&opts, &backends);
    }

    let mut session = ReloadSession {
        scene_dir: &opts.scene_dir,
        shader_path: &opts.shader_path,
        out_dir: &opts.out_dir,
        backends: &backends,
        cached_lock: None,
        cached_shaders: None,
        write_lockfile: true,
    };
    let first = match execute_reload_cycle("initial_frame", &mut session, true, true) {
        Ok(t) => t,
        Err(err) => {
            eprintln!("[nomos dev] Initial render failed: {err}");
            return ExitCode::FAILURE;
        }
    };

    if opts.once {
        if let Some(mad) = first.mad_rgb {
            if mad >= (5.0 / 255.0) {
                eprintln!(
                    "[nomos dev --once] Metal vs WebGPU MAD exceeded 5/255: {:.6}",
                    mad
                );
                return ExitCode::FAILURE;
            }
        }
        println!("----------------------------------------------------------------");
        println!("  VERDICT: DUAL-TRACK FIRST FRAME RENDERED -> {}", opts.out_dir.display());
        return ExitCode::SUCCESS;
    }

    let (tx, rx) = mpsc::channel();
    let mut watcher = match notify::recommended_watcher(move |res| {
        let _ = tx.send(res);
    }) {
        Ok(w) => w,
        Err(err) => {
            eprintln!("[nomos dev] Watcher error: {err}");
            return ExitCode::FAILURE;
        }
    };
    let shader_parent = opts
        .shader_path
        .parent()
        .filter(|p| !p.as_os_str().is_empty())
        .unwrap_or_else(|| Path::new("."));
    if let Err(err) = watcher
        .watch(&opts.scene_dir, RecursiveMode::Recursive)
        .and_then(|()| watcher.watch(shader_parent, RecursiveMode::NonRecursive))
    {
        eprintln!("[nomos dev] Failed watching paths: {err}");
        return ExitCode::FAILURE;
    }

    println!("  Watching .slang and .ron changes (ignoring scene.resolved.ron). Press Ctrl+C to stop.");
    loop {
        match wait_for_relevant_change(&rx, Duration::from_secs(3600)) {
            Ok((need_scene, need_shader)) => {
                session.write_lockfile = need_scene;
                if let Err(err) =
                    execute_reload_cycle("hot_reload", &mut session, need_scene, need_shader)
                {
                    eprintln!("  [RELOAD ERROR] {err}");
                }
            }
            Err(err) => {
                eprintln!("[nomos dev] Watch loop ended: {err}");
                return ExitCode::FAILURE;
            }
        }
    }
}
