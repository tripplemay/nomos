//! Slang `IMaterialFetch` dual-track & Compute Inline-RayQuery tri-track compiler
//! (`-target metal`, `-target wgsl`, `-target spirv`).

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

/// Canonical SPIR-V binary magic word (`0x07230203` in little-endian u32 word 0).
pub const SPIRV_MAGIC: u32 = 0x0723_0203;

/// Exact verified `slangc v2026.24.2` MSL output baked as fallback when `slangc` is absent.
const EMBEDDED_PBR_METAL: &str = include_str!("embedded/pbr_basic.metal");

/// Exact verified `slangc v2026.24.2` WGSL output baked as fallback when `slangc` is absent.
const EMBEDDED_PBR_WGSL: &str = include_str!("embedded/pbr_basic.wgsl");

/// Exact verified `slangc v2026.24.2` Compute RayQuery GI MSL fallback.
const EMBEDDED_RAYQUERY_GI_METAL: &str = include_str!("embedded/rayquery_gi.metal");

/// Exact verified `slangc v2026.24.2` Compute RayQuery GI WGSL fallback.
const EMBEDDED_RAYQUERY_GI_WGSL: &str = include_str!("embedded/rayquery_gi.wgsl");

/// Exact verified `slangc v2026.24.2` Compute RayQuery GI SPIR-V fallback.
const EMBEDDED_RAYQUERY_GI_SPV: &[u8] = include_bytes!("embedded/rayquery_gi.spv");

/// Exact verified `slangc v2026.24.2` Apple Metal 4 Hardware RayQuery + ACES Tonemap MSL fallback.
const EMBEDDED_METAL_HW_RT_METAL: &str = include_str!("embedded/metal_hw_raytrace.metal");

/// Exact verified `slangc v2026.24.2` Vulkan 1.4 SPIR-V 1.6 Hardware RayQuery (`cs_hw_raytrace`) fallback.
const EMBEDDED_VULKAN_HW_RT_SPV: &[u8] = include_bytes!("embedded/vulkan_hw_raytrace_rt.spv");

/// Exact verified `slangc v2026.24.2` Vulkan 1.4 SPIR-V 1.6 Temporal Denoiser (`cs_vk_temporal_denoise`) fallback.
const EMBEDDED_VULKAN_HW_RT_DENOISE_SPV: &[u8] =
    include_bytes!("embedded/vulkan_hw_raytrace_denoise.spv");

/// Exact verified `slangc v2026.24.2` Vulkan 1.4 SPIR-V 1.6 ACES Tonemapper (`cs_tonemap_to_rgba8`) fallback.
const EMBEDDED_VULKAN_HW_RT_TONEMAP_SPV: &[u8] =
    include_bytes!("embedded/vulkan_hw_raytrace_tonemap.spv");

/// Exact verified `slangc v2026.24.2` Vulkan 1.4 SPIR-V 1.6 Frontier `VK_EXT_mesh_shader` G-Buffer.
const EMBEDDED_VULKAN_FRONTIER_MESH_SPV: &[u8] =
    include_bytes!("embedded/vulkan_frontier_mesh.spv");

/// Exact verified `slangc v2026.24.2` Vulkan 1.4 SPIR-V 1.6 Frontier 4-MRT G-Buffer Fragment.
const EMBEDDED_VULKAN_FRONTIER_FRAG_SPV: &[u8] =
    include_bytes!("embedded/vulkan_frontier_frag.spv");

/// Exact verified `slangc v2026.24.2` Vulkan 1.4 SPIR-V 1.6 Frontier Deferred `RayQuery` Compute.
const EMBEDDED_VULKAN_FRONTIER_DEFERRED_RT_SPV: &[u8] =
    include_bytes!("embedded/vulkan_frontier_deferred_rt.spv");

/// Exact verified `slangc v2026.24.2` Vulkan 1.4 SPIR-V 1.6 Frontier Ada/Blackwell Hardware SER RayGen.
const EMBEDDED_VULKAN_FRONTIER_SER_RGEN_SPV: &[u8] =
    include_bytes!("embedded/vulkan_frontier_ser_rgen.spv");

/// Exact verified `slangc v2026.24.2` Vulkan 1.4 SPIR-V 1.6 Frontier SER no-op Miss stub.
const EMBEDDED_VULKAN_FRONTIER_SER_RMISS_SPV: &[u8] =
    include_bytes!("embedded/vulkan_frontier_ser_rmiss.spv");

/// Exact verified `slangc v2026.24.2` Vulkan 1.4 SPIR-V 1.6 Frontier SER no-op ClosestHit stub.
const EMBEDDED_VULKAN_FRONTIER_SER_RCHIT_SPV: &[u8] =
    include_bytes!("embedded/vulkan_frontier_ser_rchit.spv");

/// Origin of a compiled shader bundle.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum ShaderCompilerOrigin {
    /// Freshly compiled by a live `slangc` invocation.
    SlangCli { path: String, version: String },
    /// Verified embedded fallback emitted offline from Slang sources.
    EmbeddedFallback,
}

/// Dual-target compiled PBR shader pair generated from one Slang source file.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct CompiledShaderPair {
    pub source_blake3: String,
    pub msl_source: String,
    pub wgsl_source: String,
    pub compiler_origin: ShaderCompilerOrigin,
    pub compile_duration_ms: u64,
}

/// Tri-target compiled Compute + Inline RayQuery GI shader bundle (`metal` + `wgsl` + `spirv`).
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct CompiledComputeTriTrack {
    pub source_blake3: String,
    pub entry_point: String,
    pub msl_source: String,
    pub wgsl_source: String,
    pub spirv_bytes: Vec<u8>,
    pub compiler_origin: ShaderCompilerOrigin,
    pub compile_duration_ms: u64,
}

impl CompiledComputeTriTrack {
    /// Returns the leading little-endian SPIR-V magic word if `spirv_bytes` has at least 4 bytes.
    pub fn spirv_magic(&self) -> Option<u32> {
        let head: [u8; 4] = self.spirv_bytes.get(0..4)?.try_into().ok()?;
        Some(u32::from_le_bytes(head))
    }

    /// Returns the number of 32-bit SPIR-V words in `spirv_bytes`.
    pub fn spirv_word_count(&self) -> usize {
        self.spirv_bytes.len() / 4
    }
}

/// Compiled Apple Metal 4 Hardware RayQuery + ACES tonemap compute shader pair.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct CompiledMetalHwRtShader {
    pub source_blake3: String,
    pub msl_source: String,
    pub compiler_origin: ShaderCompilerOrigin,
    pub compile_duration_ms: u64,
}

/// Compiled Vulkan 1.4 Hardware RayQuery + Temporal Compute Denoiser + ACES Tonemap SPIR-V 1.6 bundle.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct CompiledVulkanHwRtShaders {
    pub source_blake3: String,
    pub raytrace_spv: Vec<u8>,
    pub denoise_spv: Vec<u8>,
    pub tonemap_spv: Vec<u8>,
    pub compiler_origin: ShaderCompilerOrigin,
    pub compile_duration_ms: u64,
}

impl CompiledVulkanHwRtShaders {
    /// Validates all three SPIR-V 1.6 binaries (`magic == 0x07230203`) and returns their word counts.
    pub fn validate_all(&self) -> Result<(usize, usize, usize), ShaderCompileError> {
        let rt_words = validate_spirv_binary(&self.raytrace_spv)?;
        let denoise_words = validate_spirv_binary(&self.denoise_spv)?;
        let tonemap_words = validate_spirv_binary(&self.tonemap_spv)?;
        Ok((rt_words, denoise_words, tonemap_words))
    }
}

/// Compiled Vulkan 1.4 Ada Lovelace / Blackwell Frontier SPIR-V 1.6 shader bundle covering:
/// - `VK_EXT_mesh_shader` G-Buffer (`mesh_spv`, `frag_spv`)
/// - Deferred Compute Inline `VK_KHR_ray_query` (`deferred_rt_spv`)
/// - `VK_NV_ray_tracing_invocation_reorder` HitObject RayGen (`ser_rgen_spv`, `ser_rmiss_spv`, `ser_rchit_spv`)
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct CompiledVulkanFrontierShaders {
    pub source_blake3: String,
    pub mesh_spv: Vec<u8>,
    pub frag_spv: Vec<u8>,
    pub deferred_rt_spv: Vec<u8>,
    pub ser_rgen_spv: Vec<u8>,
    pub ser_rmiss_spv: Vec<u8>,
    pub ser_rchit_spv: Vec<u8>,
    pub compiler_origin: ShaderCompilerOrigin,
    pub compile_duration_ms: u64,
}

impl CompiledVulkanFrontierShaders {
    /// Returns the verified embedded SPIR-V 1.6 frontier shader bundle with zero filesystem I/O.
    pub fn embedded_default() -> Result<Self, ShaderCompileError> {
        let bundle = Self {
            source_blake3: blake3::hash(EMBEDDED_VULKAN_FRONTIER_SER_RGEN_SPV)
                .to_hex()
                .to_string(),
            mesh_spv: EMBEDDED_VULKAN_FRONTIER_MESH_SPV.to_vec(),
            frag_spv: EMBEDDED_VULKAN_FRONTIER_FRAG_SPV.to_vec(),
            deferred_rt_spv: EMBEDDED_VULKAN_FRONTIER_DEFERRED_RT_SPV.to_vec(),
            ser_rgen_spv: EMBEDDED_VULKAN_FRONTIER_SER_RGEN_SPV.to_vec(),
            ser_rmiss_spv: EMBEDDED_VULKAN_FRONTIER_SER_RMISS_SPV.to_vec(),
            ser_rchit_spv: EMBEDDED_VULKAN_FRONTIER_SER_RCHIT_SPV.to_vec(),
            compiler_origin: ShaderCompilerOrigin::EmbeddedFallback,
            compile_duration_ms: 0,
        };
        bundle.validate_all()?;
        Ok(bundle)
    }

    /// Validates all six SPIR-V 1.6 binaries (`magic == 0x07230203`) and returns their word counts:
    /// `(mesh, frag, deferred_rt, ser_rgen, ser_rmiss, ser_rchit)`.
    pub fn validate_all(&self) -> Result<[usize; 6], ShaderCompileError> {
        Ok([
            validate_spirv_binary(&self.mesh_spv)?,
            validate_spirv_binary(&self.frag_spv)?,
            validate_spirv_binary(&self.deferred_rt_spv)?,
            validate_spirv_binary(&self.ser_rgen_spv)?,
            validate_spirv_binary(&self.ser_rmiss_spv)?,
            validate_spirv_binary(&self.ser_rchit_spv)?,
        ])
    }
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
    #[error("invalid SPIR-V binary: {reason}")]
    InvalidSpirvBinary { reason: String },
    #[error("invalid SPIR-V magic word: expected 0x07230203, found 0x{found:08x}")]
    InvalidSpirvMagic { found: u32 },
}

/// Validates a SPIR-V binary header (length >= 20 bytes, 4-byte aligned, magic `0x07230203`).
pub fn validate_spirv_binary(bytes: &[u8]) -> Result<usize, ShaderCompileError> {
    if bytes.len() < 20 {
        return Err(ShaderCompileError::InvalidSpirvBinary {
            reason: format!("SPIR-V binary too short ({} bytes < 20)", bytes.len()),
        });
    }
    if !bytes.len().is_multiple_of(4) {
        return Err(ShaderCompileError::InvalidSpirvBinary {
            reason: format!("SPIR-V byte length {} is not 4-byte aligned", bytes.len()),
        });
    }
    let magic = u32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]);
    if magic != SPIRV_MAGIC {
        return Err(ShaderCompileError::InvalidSpirvMagic { found: magic });
    }
    Ok(bytes.len() / 4)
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

    fn compile_text_entries(
        slangc: &Path,
        slang_path: &Path,
        target: &str,
        entry_points: &[&str],
        extra_flags: &[&str],
        out_path: &Path,
    ) -> Result<String, ShaderCompileError> {
        let mut cmd = Command::new(slangc);
        cmd.arg(slang_path)
            .arg("-target")
            .arg(target)
            .arg("-matrix-layout-column-major");
        for flag in extra_flags {
            cmd.arg(flag);
        }
        for entry in entry_points {
            cmd.arg("-entry").arg(entry);
        }
        let output = cmd.arg("-o").arg(out_path).output().map_err(|e| {
            ShaderCompileError::Io {
                path: slangc.display().to_string(),
                detail: e.to_string(),
            }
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
        for entry in entry_points {
            if !code.contains(entry) {
                return Err(ShaderCompileError::MissingEntryPoint {
                    target: target.to_owned(),
                    entry: (*entry).to_owned(),
                });
            }
        }
        Ok(code)
    }

    fn compile_spirv_to_path(
        slangc: &Path,
        slang_path: &Path,
        entry_points: &[&str],
        out_path: &Path,
    ) -> Result<Vec<u8>, ShaderCompileError> {
        if entry_points.is_empty() {
            return Err(ShaderCompileError::InvalidSpirvBinary {
                reason: "at least one entry point is required for SPIR-V compilation".to_owned(),
            });
        }
        let mut cmd = Command::new(slangc);
        cmd.arg(slang_path)
            .arg("-target")
            .arg("spirv")
            .arg("-matrix-layout-column-major")
            .arg("-DNOMOS_MATERIAL_BINDLESS=1");
        for entry in entry_points {
            cmd.arg("-entry").arg(entry);
        }
        let output = cmd.arg("-o").arg(out_path).output().map_err(|e| {
            ShaderCompileError::Io {
                path: slangc.display().to_string(),
                detail: e.to_string(),
            }
        })?;
        if !output.status.success() {
            return Err(ShaderCompileError::CompileFailed {
                target: "spirv".to_owned(),
                stderr: String::from_utf8_lossy(&output.stderr).trim().to_owned(),
            });
        }
        let bytes = fs::read(out_path).map_err(|e| ShaderCompileError::Io {
            path: out_path.display().to_string(),
            detail: e.to_string(),
        })?;
        validate_spirv_binary(&bytes)?;
        Ok(bytes)
    }

    /// Compiles `slang_path` for the given `entry_points` into Vulkan 1.4 SPIR-V binary bytes,
    /// validating the canonical SPIR-V magic word `0x07230203`.
    pub fn compile_spirv(
        slang_path: &Path,
        entry_points: &[&str],
    ) -> Result<Vec<u8>, ShaderCompileError> {
        let (slangc, _) =
            Self::cached_cli_and_version().ok_or(ShaderCompileError::CompilerNotFound)?;
        let source_bytes = fs::read(slang_path).map_err(|e| ShaderCompileError::Io {
            path: slang_path.display().to_string(),
            detail: e.to_string(),
        })?;
        let source_blake3 = blake3::hash(&source_bytes).to_hex().to_string();

        let pid = std::process::id();
        let seq = COMPILE_SEQ.fetch_add(1, Ordering::Relaxed);
        let temp_dir = env::temp_dir().join(format!(
            "nomos_slang_spv_{pid}_{seq}_{}",
            &source_blake3[..12]
        ));
        fs::create_dir_all(&temp_dir).map_err(|e| ShaderCompileError::Io {
            path: temp_dir.display().to_string(),
            detail: e.to_string(),
        })?;
        let spv_path = temp_dir.join("shader.spv");
        let res = Self::compile_spirv_to_path(&slangc, slang_path, entry_points, &spv_path);
        let _ = fs::remove_dir_all(&temp_dir);
        res
    }

    /// Compiles a Compute + Inline RayQuery GI Slang shader (`cs_restir_gi`) across all three
    /// tracks (`-target metal`, `-target wgsl`, `-target spirv`) via live `slangc` when available,
    /// falling back cleanly to verified embedded MSL/WGSL/SPIR-V artifacts otherwise.
    #[allow(clippy::disallowed_types, clippy::disallowed_methods)]
    pub fn compile_compute_tri_track(
        slang_path: &Path,
    ) -> Result<CompiledComputeTriTrack, ShaderCompileError> {
        const ENTRY: &str = "cs_restir_gi";

        let Some((slangc, version)) = Self::cached_cli_and_version() else {
            let source_bytes =
                fs::read(slang_path).unwrap_or_else(|_| EMBEDDED_RAYQUERY_GI_WGSL.as_bytes().to_vec());
            validate_spirv_binary(EMBEDDED_RAYQUERY_GI_SPV)?;
            return Ok(CompiledComputeTriTrack {
                source_blake3: blake3::hash(&source_bytes).to_hex().to_string(),
                entry_point: ENTRY.to_owned(),
                msl_source: EMBEDDED_RAYQUERY_GI_METAL.to_owned(),
                wgsl_source: EMBEDDED_RAYQUERY_GI_WGSL.to_owned(),
                spirv_bytes: EMBEDDED_RAYQUERY_GI_SPV.to_vec(),
                compiler_origin: ShaderCompilerOrigin::EmbeddedFallback,
                compile_duration_ms: 0,
            });
        };

        let source_bytes = fs::read(slang_path).map_err(|e| ShaderCompileError::Io {
            path: slang_path.display().to_string(),
            detail: e.to_string(),
        })?;
        let source_blake3 = blake3::hash(&source_bytes).to_hex().to_string();

        let started = std::time::Instant::now();
        let pid = std::process::id();
        let seq = COMPILE_SEQ.fetch_add(1, Ordering::Relaxed);
        let temp_dir = env::temp_dir().join(format!(
            "nomos_slang_tri_{pid}_{seq}_{}",
            &source_blake3[..12]
        ));
        fs::create_dir_all(&temp_dir).map_err(|e| ShaderCompileError::Io {
            path: temp_dir.display().to_string(),
            detail: e.to_string(),
        })?;

        let msl_path = temp_dir.join("rayquery_gi.metal");
        let wgsl_path = temp_dir.join("rayquery_gi.wgsl");
        let spv_path = temp_dir.join("rayquery_gi.spv");

        let (msl_res, wgsl_res, spv_res) = std::thread::scope(|s| {
            let msl_handle = s.spawn(|| {
                Self::compile_text_entries(
                    &slangc,
                    slang_path,
                    "metal",
                    &[ENTRY],
                    &[],
                    &msl_path,
                )
            });
            let wgsl_handle = s.spawn(|| {
                Self::compile_text_entries(
                    &slangc,
                    slang_path,
                    "wgsl",
                    &[ENTRY],
                    &[],
                    &wgsl_path,
                )
            });
            let spv_res = Self::compile_spirv_to_path(&slangc, slang_path, &[ENTRY], &spv_path);
            let msl_res = msl_handle
                .join()
                .unwrap_or_else(|_| Err(ShaderCompileError::CompileFailed {
                    target: "metal".to_owned(),
                    stderr: "slangc metal compute thread panicked".to_owned(),
                }));
            let wgsl_res = wgsl_handle
                .join()
                .unwrap_or_else(|_| Err(ShaderCompileError::CompileFailed {
                    target: "wgsl".to_owned(),
                    stderr: "slangc wgsl compute thread panicked".to_owned(),
                }));
            (msl_res, wgsl_res, spv_res)
        });

        let _ = fs::remove_dir_all(&temp_dir);
        let msl_source = msl_res?;
        let wgsl_source = wgsl_res?;
        let spirv_bytes = spv_res?;
        let compile_duration_ms = started.elapsed().as_millis() as u64;

        Ok(CompiledComputeTriTrack {
            source_blake3,
            entry_point: ENTRY.to_owned(),
            msl_source,
            wgsl_source,
            spirv_bytes,
            compiler_origin: ShaderCompilerOrigin::SlangCli {
                path: slangc.display().to_string(),
                version,
            },
            compile_duration_ms,
        })
    }

    /// Compiles `shaders/metal_hw_raytrace.slang` (`cs_hw_raytrace` + `cs_tonemap_to_rgba8`)
    /// to Metal Shading Language using live `slangc`, falling back cleanly to the verified
    /// embedded `.metal` artifact when `slangc` or the `.slang` file is absent.
    #[allow(clippy::disallowed_types, clippy::disallowed_methods)]
    pub fn compile_metal_hw_rt_with_fallback(
        slang_path: &Path,
    ) -> Result<CompiledMetalHwRtShader, ShaderCompileError> {
        let Some((slangc, version)) = Self::cached_cli_and_version().filter(|_| slang_path.is_file())
        else {
            let source_bytes = fs::read(slang_path)
                .unwrap_or_else(|_| EMBEDDED_METAL_HW_RT_METAL.as_bytes().to_vec());
            return Ok(CompiledMetalHwRtShader {
                source_blake3: blake3::hash(&source_bytes).to_hex().to_string(),
                msl_source: EMBEDDED_METAL_HW_RT_METAL.to_owned(),
                compiler_origin: ShaderCompilerOrigin::EmbeddedFallback,
                compile_duration_ms: 0,
            });
        };

        let source_bytes = fs::read(slang_path).map_err(|e| ShaderCompileError::Io {
            path: slang_path.display().to_string(),
            detail: e.to_string(),
        })?;
        let source_blake3 = blake3::hash(&source_bytes).to_hex().to_string();

        let started = std::time::Instant::now();
        let pid = std::process::id();
        let seq = COMPILE_SEQ.fetch_add(1, Ordering::Relaxed);
        let temp_dir = env::temp_dir().join(format!(
            "nomos_slang_hwrt_{pid}_{seq}_{}",
            &source_blake3[..12]
        ));
        fs::create_dir_all(&temp_dir).map_err(|e| ShaderCompileError::Io {
            path: temp_dir.display().to_string(),
            detail: e.to_string(),
        })?;
        let msl_path = temp_dir.join("metal_hw_raytrace.metal");
        let res = Self::compile_text_entries(
            &slangc,
            slang_path,
            "metal",
            &["cs_hw_raytrace", "cs_tonemap_to_rgba8"],
            &[],
            &msl_path,
        );
        let _ = fs::remove_dir_all(&temp_dir);
        let msl_source = res?;
        Ok(CompiledMetalHwRtShader {
            source_blake3,
            msl_source,
            compiler_origin: ShaderCompilerOrigin::SlangCli {
                path: slangc.display().to_string(),
                version,
            },
            compile_duration_ms: started.elapsed().as_millis() as u64,
        })
    }

    fn compile_spirv_1_6_rayquery_entry(
        slangc: &Path,
        slang_path: &Path,
        entry_point: &str,
        out_path: &Path,
    ) -> Result<Vec<u8>, ShaderCompileError> {
        let output = Command::new(slangc)
            .arg(slang_path)
            .arg("-target")
            .arg("spirv")
            .arg("-profile")
            .arg("spirv_1_6")
            .arg("-capability")
            .arg("spvRayQueryKHR")
            .arg("-matrix-layout-column-major")
            .arg("-entry")
            .arg(entry_point)
            .arg("-o")
            .arg(out_path)
            .output()
            .map_err(|e| ShaderCompileError::Io {
                path: slangc.display().to_string(),
                detail: e.to_string(),
            })?;
        if !output.status.success() {
            return Err(ShaderCompileError::CompileFailed {
                target: format!("spirv_1_6:{entry_point}"),
                stderr: String::from_utf8_lossy(&output.stderr).trim().to_owned(),
            });
        }
        let bytes = fs::read(out_path).map_err(|e| ShaderCompileError::Io {
            path: out_path.display().to_string(),
            detail: e.to_string(),
        })?;
        validate_spirv_binary(&bytes)?;
        Ok(bytes)
    }

    /// Compiles `shaders/vulkan_hw_raytrace.slang` (`cs_hw_raytrace`, `cs_vk_temporal_denoise`,
    /// `cs_tonemap_to_rgba8`) into verified Vulkan 1.4 SPIR-V 1.6 binaries using live `slangc`,
    /// falling back cleanly to the verified embedded `.spv` binaries when `slangc` or source is absent.
    #[allow(clippy::disallowed_types, clippy::disallowed_methods)]
    pub fn compile_vulkan_hw_rt_with_fallback(
        slang_path: &Path,
    ) -> Result<CompiledVulkanHwRtShaders, ShaderCompileError> {
        let Some((slangc, version)) = Self::cached_cli_and_version().filter(|_| slang_path.is_file())
        else {
            validate_spirv_binary(EMBEDDED_VULKAN_HW_RT_SPV)?;
            validate_spirv_binary(EMBEDDED_VULKAN_HW_RT_DENOISE_SPV)?;
            validate_spirv_binary(EMBEDDED_VULKAN_HW_RT_TONEMAP_SPV)?;
            let source_bytes =
                fs::read(slang_path).unwrap_or_else(|_| EMBEDDED_VULKAN_HW_RT_SPV.to_vec());
            return Ok(CompiledVulkanHwRtShaders {
                source_blake3: blake3::hash(&source_bytes).to_hex().to_string(),
                raytrace_spv: EMBEDDED_VULKAN_HW_RT_SPV.to_vec(),
                denoise_spv: EMBEDDED_VULKAN_HW_RT_DENOISE_SPV.to_vec(),
                tonemap_spv: EMBEDDED_VULKAN_HW_RT_TONEMAP_SPV.to_vec(),
                compiler_origin: ShaderCompilerOrigin::EmbeddedFallback,
                compile_duration_ms: 0,
            });
        };

        let source_bytes = fs::read(slang_path).map_err(|e| ShaderCompileError::Io {
            path: slang_path.display().to_string(),
            detail: e.to_string(),
        })?;
        let source_blake3 = blake3::hash(&source_bytes).to_hex().to_string();

        let started = std::time::Instant::now();
        let pid = std::process::id();
        let seq = COMPILE_SEQ.fetch_add(1, Ordering::Relaxed);
        let temp_dir = env::temp_dir().join(format!(
            "nomos_slang_vk_hwrt_{pid}_{seq}_{}",
            &source_blake3[..12]
        ));
        fs::create_dir_all(&temp_dir).map_err(|e| ShaderCompileError::Io {
            path: temp_dir.display().to_string(),
            detail: e.to_string(),
        })?;

        let rt_path = temp_dir.join("vulkan_hw_raytrace_rt.spv");
        let dn_path = temp_dir.join("vulkan_hw_raytrace_denoise.spv");
        let tm_path = temp_dir.join("vulkan_hw_raytrace_tonemap.spv");

        let (rt_res, dn_res, tm_res) = std::thread::scope(|s| {
            let rt_h = s.spawn(|| {
                Self::compile_spirv_1_6_rayquery_entry(
                    &slangc,
                    slang_path,
                    "cs_hw_raytrace",
                    &rt_path,
                )
            });
            let dn_h = s.spawn(|| {
                Self::compile_spirv_1_6_rayquery_entry(
                    &slangc,
                    slang_path,
                    "cs_vk_temporal_denoise",
                    &dn_path,
                )
            });
            let tm_res = Self::compile_spirv_1_6_rayquery_entry(
                &slangc,
                slang_path,
                "cs_tonemap_to_rgba8",
                &tm_path,
            );
            let rt_res = rt_h.join().unwrap_or_else(|_| {
                Err(ShaderCompileError::CompileFailed {
                    target: "spirv_1_6:cs_hw_raytrace".to_owned(),
                    stderr: "slangc cs_hw_raytrace thread panicked".to_owned(),
                })
            });
            let dn_res = dn_h.join().unwrap_or_else(|_| {
                Err(ShaderCompileError::CompileFailed {
                    target: "spirv_1_6:cs_vk_temporal_denoise".to_owned(),
                    stderr: "slangc cs_vk_temporal_denoise thread panicked".to_owned(),
                })
            });
            (rt_res, dn_res, tm_res)
        });

        let _ = fs::remove_dir_all(&temp_dir);
        let raytrace_spv = rt_res?;
        let denoise_spv = dn_res?;
        let tonemap_spv = tm_res?;
        let compiled = CompiledVulkanHwRtShaders {
            source_blake3,
            raytrace_spv,
            denoise_spv,
            tonemap_spv,
            compiler_origin: ShaderCompilerOrigin::SlangCli {
                path: slangc.display().to_string(),
                version,
            },
            compile_duration_ms: started.elapsed().as_millis() as u64,
        };
        compiled.validate_all()?;
        Ok(compiled)
    }

    fn compile_spirv_1_6_stage(
        slangc: &Path,
        slang_path: &Path,
        stage: &str,
        entry_point: &str,
        capability: Option<&str>,
        out_path: &Path,
    ) -> Result<Vec<u8>, ShaderCompileError> {
        let mut cmd = Command::new(slangc);
        cmd.arg(slang_path)
            .arg("-target")
            .arg("spirv")
            .arg("-profile")
            .arg("spirv_1_6");
        if let Some(cap) = capability {
            cmd.arg("-capability").arg(cap);
        }
        let output = cmd
            .arg("-stage")
            .arg(stage)
            .arg("-entry")
            .arg(entry_point)
            .arg("-matrix-layout-column-major")
            .arg("-o")
            .arg(out_path)
            .output()
            .map_err(|e| ShaderCompileError::Io {
                path: slangc.display().to_string(),
                detail: e.to_string(),
            })?;
        if !output.status.success() {
            return Err(ShaderCompileError::CompileFailed {
                target: format!("spirv_1_6:{stage}:{entry_point}"),
                stderr: String::from_utf8_lossy(&output.stderr).trim().to_owned(),
            });
        }
        let bytes = fs::read(out_path).map_err(|e| ShaderCompileError::Io {
            path: out_path.display().to_string(),
            detail: e.to_string(),
        })?;
        validate_spirv_binary(&bytes)?;
        Ok(bytes)
    }

    /// Compiles `shaders/vulkan_hw_frontier.slang` into all 6 SPIR-V 1.6 binaries using live
    /// `slangc` when available, falling back cleanly to the verified embedded `.spv` bundle.
    #[allow(clippy::disallowed_types, clippy::disallowed_methods)]
    pub fn compile_vulkan_frontier_with_fallback(
        slang_path: &Path,
    ) -> Result<CompiledVulkanFrontierShaders, ShaderCompileError> {
        let Some((slangc, version)) = Self::cached_cli_and_version().filter(|_| slang_path.is_file())
        else {
            return CompiledVulkanFrontierShaders::embedded_default();
        };

        let source_bytes = fs::read(slang_path).map_err(|e| ShaderCompileError::Io {
            path: slang_path.display().to_string(),
            detail: e.to_string(),
        })?;
        let source_blake3 = blake3::hash(&source_bytes).to_hex().to_string();

        let started = std::time::Instant::now();
        let pid = std::process::id();
        let seq = COMPILE_SEQ.fetch_add(1, Ordering::Relaxed);
        let temp_dir = env::temp_dir().join(format!(
            "nomos_slang_vk_frontier_{pid}_{seq}_{}",
            &source_blake3[..12]
        ));
        fs::create_dir_all(&temp_dir).map_err(|e| ShaderCompileError::Io {
            path: temp_dir.display().to_string(),
            detail: e.to_string(),
        })?;

        let specs: [(&str, &str, Option<&str>, &str); 6] = [
            ("mesh", "ms_meshlet_gbuffer", None, "mesh.spv"),
            ("fragment", "fs_meshlet_gbuffer", None, "frag.spv"),
            (
                "compute",
                "cs_hw_deferred_rt",
                Some("spvRayQueryKHR"),
                "deferred_rt.spv",
            ),
            (
                "raygeneration",
                "rg_ser_hw_raytrace",
                Some("spvShaderInvocationReorderNV+spvRayQueryKHR"),
                "ser_rgen.spv",
            ),
            ("miss", "rmiss_ser_noop", None, "ser_rmiss.spv"),
            ("closesthit", "rchit_ser_noop", None, "ser_rchit.spv"),
        ];

        let mut results: [Option<Result<Vec<u8>, ShaderCompileError>>; 6] = Default::default();
        std::thread::scope(|s| {
            let handles: Vec<_> = specs
                .iter()
                .map(|(stage, entry, cap, file)| {
                    let out_path = temp_dir.join(file);
                    let slangc_ref = &slangc;
                    s.spawn(move || {
                        Self::compile_spirv_1_6_stage(
                            slangc_ref,
                            slang_path,
                            stage,
                            entry,
                            *cap,
                            &out_path,
                        )
                    })
                })
                .collect();
            for (idx, h) in handles.into_iter().enumerate() {
                results[idx] = Some(h.join().unwrap_or_else(|_| {
                    Err(ShaderCompileError::CompileFailed {
                        target: format!("spirv_1_6:{}", specs[idx].1),
                        stderr: "slangc frontier shader thread panicked".to_owned(),
                    })
                }));
            }
        });
        let _ = fs::remove_dir_all(&temp_dir);

        let mesh_spv = results[0].take().expect("mesh")?;
        let frag_spv = results[1].take().expect("frag")?;
        let deferred_rt_spv = results[2].take().expect("deferred_rt")?;
        let ser_rgen_spv = results[3].take().expect("ser_rgen")?;
        let ser_rmiss_spv = results[4].take().expect("ser_rmiss")?;
        let ser_rchit_spv = results[5].take().expect("ser_rchit")?;

        let compiled = CompiledVulkanFrontierShaders {
            source_blake3,
            mesh_spv,
            frag_spv,
            deferred_rt_spv,
            ser_rgen_spv,
            ser_rmiss_spv,
            ser_rchit_spv,
            compiler_origin: ShaderCompilerOrigin::SlangCli {
                path: slangc.display().to_string(),
                version,
            },
            compile_duration_ms: started.elapsed().as_millis() as u64,
        };
        compiled.validate_all()?;
        Ok(compiled)
    }
}
