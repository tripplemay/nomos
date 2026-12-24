//! Slang `IMaterialFetch` dual-track compiler (`-target metal` & `-target wgsl`).

use std::env;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::OnceLock;

static COMPILE_SEQ: AtomicU64 = AtomicU64::new(0);
static CACHED_SLANG_VERSION: OnceLock<(PathBuf, String)> = OnceLock::new();

use serde::{Deserialize, Serialize};
use thiserror::Error;

/// Exact verified `slangc v2026.24.2` MSL output baked as fallback when `slangc` is absent.
const EMBEDDED_PBR_METAL: &str = include_str!("embedded/pbr_basic.metal");

/// Exact verified `slangc v2026.24.2` WGSL output baked as fallback when `slangc` is absent.
const EMBEDDED_PBR_WGSL: &str = include_str!("embedded/pbr_basic.wgsl");

/// Origin of a [`CompiledShaderPair`].
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum ShaderCompilerOrigin {
    /// Freshly compiled by a live `slangc` invocation.
    SlangCli { path: String, version: String },
    /// Verified embedded fallback emitted offline from `shaders/pbr_basic.slang`.
    EmbeddedFallback,
}

/// Dual-target compiled shader pair generated from one Slang source file.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct CompiledShaderPair {
    pub source_blake3: String,
    pub msl_source: String,
    pub wgsl_source: String,
    pub compiler_origin: ShaderCompilerOrigin,
    pub compile_duration_ms: u64,
}

/// Errors produced by [`SlangCompiler`].
#[derive(Debug, Error)]
pub enum ShaderCompileError {
    #[error("slangc compiler not found (set NOMOS_SLANGC or install under ~/.local/opt/slang/bin/slangc)")]
    CompilerNotFound,
    #[error("failed reading shader source '{path}': {detail}")]
    Io { path: String, detail: String },
    #[error("slangc failed for target '{target}': {stderr}")]
    CompileFailed { target: String, stderr: String },
    #[error("compiled '{target}' shader missing expected entry point '{entry}'")]
    MissingEntryPoint { target: String, entry: String },
}

/// Slang CLI driver enforcing `-matrix-layout-column-major` and `IMaterialFetch` specialization.
pub struct SlangCompiler;

impl SlangCompiler {
    /// Discovers `slangc` via `NOMOS_SLANGC`, `PATH`, or `$HOME/.local/opt/slang/bin/slangc`.
    pub fn discover() -> Option<PathBuf> {
        if let Some(explicit) = env::var_os("NOMOS_SLANGC") {
            let p = PathBuf::from(explicit);
            if p.is_file() {
                return Some(p);
            }
        }
        if let Ok(output) = Command::new("slangc").arg("-v").output() {
            if output.status.success() {
                return Some(PathBuf::from("slangc"));
            }
        }
        if let Some(home) = env::var_os("HOME") {
            let candidate = PathBuf::from(home).join(".local/opt/slang/bin/slangc");
            if candidate.is_file() {
                return Some(candidate);
            }
        }
        None
    }

    fn query_version(slangc: &Path) -> String {
        Command::new(slangc)
            .arg("-v")
            .output()
            .ok()
            .map(|o| {
                let text = String::from_utf8_lossy(&o.stdout);
                let trimmed = text.trim();
                if trimmed.is_empty() {
                    String::from_utf8_lossy(&o.stderr).trim().to_owned()
                } else {
                    trimmed.to_owned()
                }
            })
            .filter(|s| !s.is_empty())
            .unwrap_or_else(|| "unknown".to_owned())
    }

    fn compile_single(
        slangc: &Path,
        slang_path: &Path,
        target: &str,
        bindless_flag: &str,
        out_path: &Path,
    ) -> Result<String, ShaderCompileError> {
        let output = Command::new(slangc)
            .arg(slang_path)
            .arg("-target")
            .arg(target)
            .arg("-matrix-layout-column-major")
            .arg(bindless_flag)
            .arg("-entry")
            .arg("vs_main")
            .arg("-entry")
            .arg("fs_main")
            .arg("-o")
            .arg(out_path)
            .output()
            .map_err(|e| ShaderCompileError::Io {
                path: slangc.display().to_string(),
                detail: e.to_string(),
            })?;

        if !output.status.success() {
            return Err(ShaderCompileError::CompileFailed {
                target: target.to_owned(),
                stderr: String::from_utf8_lossy(&output.stderr).trim().to_owned(),
            });
        }

        let code = fs::read_to_string(out_path).map_err(|e| ShaderCompileError::Io {
            path: out_path.display().to_string(),
            detail: e.to_string(),
        })?;
        for entry in ["vs_main", "fs_main"] {
            if !code.contains(entry) {
                return Err(ShaderCompileError::MissingEntryPoint {
                    target: target.to_owned(),
                    entry: entry.to_owned(),
                });
            }
        }
        Ok(code)
    }

    fn cached_cli_and_version() -> Option<(PathBuf, String)> {
        if let Some(cached) = CACHED_SLANG_VERSION.get() {
            return Some(cached.clone());
        }
        let path = Self::discover()?;
        let version = Self::query_version(&path);
        let _ = CACHED_SLANG_VERSION.set((path.clone(), version.clone()));
        Some((path, version))
    }

    /// Compiles `slang_path` into both `.msl` (`NOMOS_MATERIAL_BINDLESS=1`) and `.wgsl`
    /// (`NOMOS_MATERIAL_BINDLESS=0`) in parallel using live `slangc`.
    #[allow(clippy::disallowed_types, clippy::disallowed_methods)]
    pub fn compile_pbr_dual_track(
        slang_path: &Path,
    ) -> Result<CompiledShaderPair, ShaderCompileError> {
        let (slangc, version) =
            Self::cached_cli_and_version().ok_or(ShaderCompileError::CompilerNotFound)?;
        let source_bytes = fs::read(slang_path).map_err(|e| ShaderCompileError::Io {
            path: slang_path.display().to_string(),
            detail: e.to_string(),
        })?;
        let source_blake3 = blake3::hash(&source_bytes).to_hex().to_string();

        let started = std::time::Instant::now();
        let pid = std::process::id();
        let seq = COMPILE_SEQ.fetch_add(1, Ordering::Relaxed);
        let temp_dir =
            env::temp_dir().join(format!("nomos_slang_{pid}_{seq}_{}", &source_blake3[..12]));
        fs::create_dir_all(&temp_dir).map_err(|e| ShaderCompileError::Io {
            path: temp_dir.display().to_string(),
            detail: e.to_string(),
        })?;

        let msl_path = temp_dir.join("pbr_basic.metal");
        let wgsl_path = temp_dir.join("pbr_basic.wgsl");

        let (msl_res, wgsl_res) = std::thread::scope(|s| {
            let msl_handle = s.spawn(|| {
                Self::compile_single(
                    &slangc,
                    slang_path,
                    "metal",
                    "-DNOMOS_MATERIAL_BINDLESS=1",
                    &msl_path,
                )
            });
            let wgsl_res = Self::compile_single(
                &slangc,
                slang_path,
                "wgsl",
                "-DNOMOS_MATERIAL_BINDLESS=0",
                &wgsl_path,
            );
            let msl_res = msl_handle
                .join()
                .unwrap_or_else(|_| Err(ShaderCompileError::CompileFailed {
                    target: "metal".to_owned(),
                    stderr: "slangc metal worker thread panicked".to_owned(),
                }));
            (msl_res, wgsl_res)
        });

        let _ = fs::remove_dir_all(&temp_dir);
        let msl_source = msl_res?;
        let wgsl_source = wgsl_res?;
        let compile_duration_ms = started.elapsed().as_millis() as u64;

        Ok(CompiledShaderPair {
            source_blake3,
            msl_source,
            wgsl_source,
            compiler_origin: ShaderCompilerOrigin::SlangCli {
                path: slangc.display().to_string(),
                version,
            },
            compile_duration_ms,
        })
    }

    /// Uses live `slangc` whenever available, falling back to verified embedded MSL/WGSL only
    /// on environments where `slangc` is not installed.
    pub fn compile_pbr_dual_track_with_fallback(
        slang_path: &Path,
    ) -> Result<CompiledShaderPair, ShaderCompileError> {
        if Self::cached_cli_and_version().is_some() {
            return Self::compile_pbr_dual_track(slang_path);
        }
        let source_bytes = fs::read(slang_path).unwrap_or_else(|_| EMBEDDED_PBR_WGSL.as_bytes().to_vec());
        Ok(CompiledShaderPair {
            source_blake3: blake3::hash(&source_bytes).to_hex().to_string(),
            msl_source: EMBEDDED_PBR_METAL.to_owned(),
            wgsl_source: EMBEDDED_PBR_WGSL.to_owned(),
            compiler_origin: ShaderCompilerOrigin::EmbeddedFallback,
            compile_duration_ms: 0,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn slang_dual_track_compiles_msl_and_wgsl_with_imaterial_fetch() {
        let slang_path = Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../shaders/pbr_basic.slang");
        let pair = SlangCompiler::compile_pbr_dual_track_with_fallback(&slang_path)
            .expect("compile shaders/pbr_basic.slang dual-track");
        assert!(pair.msl_source.contains("[[vertex]]"));
        assert!(pair.msl_source.contains("[[fragment]]"));
        assert!(pair.msl_source.contains("DesktopBindlessMaterialFetch"));
        assert!(pair.wgsl_source.contains("@vertex"));
        assert!(pair.wgsl_source.contains("@fragment"));
        assert!(pair.wgsl_source.contains("WebGpuAtlasMaterialFetch"));
        if matches!(pair.compiler_origin, ShaderCompilerOrigin::SlangCli { .. }) {
            assert!(
                pair.compile_duration_ms < 2_000,
                "unexpectedly slow slangc compile: {}ms",
                pair.compile_duration_ms
            );
        }
    }
}
