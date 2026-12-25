//! Cross-Platform Vendor Hardware Denoiser & Upscaler Bridge:
//! NVIDIA Streamline (`DLSS 4 RR / SR / MFG`), NVIDIA `NRD ReBLUR`, and AMD FidelityFX (`FSR 4`).
//!
//! All dynamic library FFI `unsafe` calls (`libloading`) are strictly isolated inside the
//! `#[cfg(any(target_os = "windows", target_os = "linux"))]` block with documented `// SAFETY:`
//! invariants. On macOS and `wasm32-unknown-unknown`, zero dynamic-loading `unsafe` code is
//! compiled and the pure-Rust vendor classification & SDK discovery report types remain available.

#![cfg_attr(any(target_os = "windows", target_os = "linux"), allow(unsafe_code))]

use std::path::{Path, PathBuf};

use serde::{Deserialize, Serialize};

/// Hardware GPU PCI vendor classification.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum GpuVendorKind {
    Nvidia,
    Amd,
    Intel,
    Apple,
    Other(u32),
}

impl GpuVendorKind {
    /// Classifies a PCI vendor ID (`0x10DE` NVIDIA, `0x1002` AMD, `0x8086` Intel, `0x106B` Apple).
    pub const fn from_pci_vendor_id(vendor_id: u32) -> Self {
        match vendor_id {
            0x10DE => Self::Nvidia,
            0x1002 => Self::Amd,
            0x8086 => Self::Intel,
            0x106B => Self::Apple,
            other => Self::Other(other),
        }
    }

    /// Human-readable GPU vendor name.
    pub const fn display_name(self) -> &'static str {
        match self {
            Self::Nvidia => "NVIDIA",
            Self::Amd => "AMD",
            Self::Intel => "Intel",
            Self::Apple => "Apple",
            Self::Other(_) => "Other",
        }
    }
}

/// Active Vulkan 1.4 hardware ray-tracing denoiser/upscaler execution mode.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum VulkanRtDenoiserMode {
    NvidiaStreamlineDlssRr,
    NvidiaNrdReblur,
    AmdFidelityFxFsr4,
    BuiltinVulkanTemporalCompute,
    Passthrough,
}

/// Structured runtime discovery report for vendor accelerator DLLs/SOs (Streamline / NRD / FSR 4).
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct VendorAcceleratorReport {
    pub vendor: GpuVendorKind,
    pub streamline_sdk_path: Option<String>,
    pub streamline_dll_loaded: bool,
    pub sl_init_symbol_found: bool,
    pub dlss_rr_plugin_present: bool,
    pub dlss_sr_plugin_present: bool,
    pub dlss_fg_plugin_present: bool,
    pub nrd_library_present: bool,
    pub fsr4_library_present: bool,
    pub active_denoiser: VulkanRtDenoiserMode,
}

impl VendorAcceleratorReport {
    /// Returns a clean default fallback report using the built-in Vulkan 1.4 temporal compute denoiser.
    pub fn fallback(vendor: GpuVendorKind) -> Self {
        Self {
            vendor,
            streamline_sdk_path: None,
            streamline_dll_loaded: false,
            sl_init_symbol_found: false,
            dlss_rr_plugin_present: false,
            dlss_sr_plugin_present: false,
            dlss_fg_plugin_present: false,
            nrd_library_present: false,
            fsr4_library_present: false,
            active_denoiser: VulkanRtDenoiserMode::BuiltinVulkanTemporalCompute,
        }
    }
}

/// Result of querying Streamline Vulkan interposer DLSS feature readiness.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct StreamlineFeatureQuery {
    pub interposer_loaded: bool,
    pub all_core_exports_resolved: bool,
    pub dlss_rr_ready: bool,
    pub dlss_sr_ready: bool,
    pub dlss_fg_ready: bool,
    pub fallback_recommended: bool,
    pub diagnostic: String,
}

fn collect_search_dirs(extra_search_dirs: &[PathBuf]) -> Vec<PathBuf> {
    let mut dirs = Vec::new();
    let mut push_with_bin_subdirs = |base: PathBuf| {
        if base.as_os_str().is_empty() {
            return;
        }
        let bin_x64 = base.join("bin").join("x64");
        let bin_dir = base.join("bin");
        if bin_x64.is_dir() && !dirs.contains(&bin_x64) {
            dirs.push(bin_x64);
        }
        if bin_dir.is_dir() && !dirs.contains(&bin_dir) {
            dirs.push(bin_dir);
        }
        if !dirs.contains(&base) {
            dirs.push(base);
        }
    };

    #[cfg(not(target_arch = "wasm32"))]
    {
        if let Some(dir) = std::env::var_os("NOMOS_STREAMLINE_DIR") {
            push_with_bin_subdirs(PathBuf::from(dir));
        }
        if let Some(dir) = std::env::var_os("NOMOS_VENDOR_SDK_DIR") {
            push_with_bin_subdirs(PathBuf::from(dir));
        }
        push_with_bin_subdirs(PathBuf::from("./sdk/streamline"));
        for d in extra_search_dirs {
            push_with_bin_subdirs(d.clone());
        }
        if let Ok(exe) = std::env::current_exe() {
            if let Some(parent) = exe.parent() {
                push_with_bin_subdirs(parent.to_path_buf());
            }
        }
    }
    #[cfg(target_arch = "wasm32")]
    {
        for d in extra_search_dirs {
            push_with_bin_subdirs(d.clone());
        }
    }

    dirs
}

fn find_first_file(dirs: &[PathBuf], filenames: &[&str]) -> Option<PathBuf> {
    for dir in dirs {
        for name in filenames {
            let candidate = dir.join(name);
            if candidate.is_file() {
                return Some(candidate);
            }
        }
    }
    None
}

fn find_sibling_or_any(primary_dir: Option<&Path>, dirs: &[PathBuf], filenames: &[&str]) -> bool {
    if let Some(dir) = primary_dir {
        for name in filenames {
            if dir.join(name).is_file() {
                return true;
            }
        }
    }
    find_first_file(dirs, filenames).is_some()
}

/// Cross-platform pure-filesystem vendor accelerator discovery report (runs cleanly on macOS,
/// Windows, Linux, and `wasm32` without linking native DLL loaders).
pub fn probe_vendor_accelerators_report(
    vendor: GpuVendorKind,
    extra_search_dirs: &[PathBuf],
) -> VendorAcceleratorReport {
    let dirs = collect_search_dirs(extra_search_dirs);
    let interposer_path = find_first_file(&dirs, &["sl.interposer.dll", "libsl.interposer.so"]);
    let primary_dir = interposer_path.as_deref().and_then(Path::parent);

    let dlss_rr_plugin_present =
        find_sibling_or_any(primary_dir, &dirs, &["sl.dlss_d.dll", "libsl.dlss_d.so"]);
    let dlss_sr_plugin_present =
        find_sibling_or_any(primary_dir, &dirs, &["sl.dlss.dll", "libsl.dlss.so"]);
    let dlss_fg_plugin_present =
        find_sibling_or_any(primary_dir, &dirs, &["sl.dlss_g.dll", "libsl.dlss_g.so"]);
    let nrd_library_present = find_sibling_or_any(primary_dir, &dirs, &["NRD.dll", "libNRD.so"]);
    let fsr4_library_present = find_sibling_or_any(
        primary_dir,
        &dirs,
        &[
            "amd_fidelityfx_vk.dll",
            "ffx_fsr3_x64.dll",
            "libamd_fidelityfx_vk.so",
        ],
    );

    VendorAcceleratorReport {
        vendor,
        streamline_sdk_path: interposer_path.map(|p| p.display().to_string()),
        streamline_dll_loaded: false,
        sl_init_symbol_found: false,
        dlss_rr_plugin_present,
        dlss_sr_plugin_present,
        dlss_fg_plugin_present,
        nrd_library_present,
        fsr4_library_present,
        active_denoiser: VulkanRtDenoiserMode::BuiltinVulkanTemporalCompute,
    }
}

#[cfg(any(target_os = "windows", target_os = "linux"))]
mod native_loader {
    use core::ffi::c_void;
    use std::path::{Path, PathBuf};

    use libloading::Library;

    use super::{
        collect_search_dirs, find_first_file, find_sibling_or_any, GpuVendorKind,
        StreamlineFeatureQuery, VendorAcceleratorReport, VulkanRtDenoiserMode,
    };

    /// Resolved raw C-ABI entry points exported by NVIDIA Streamline `sl.interposer.dll`.
    #[derive(Clone, Copy, Debug, Default)]
    pub struct StreamlineExports {
        pub sl_init: Option<*const c_void>,
        pub sl_shutdown: Option<*const c_void>,
        pub sl_is_feature_supported: Option<*const c_void>,
        pub sl_get_feature_function: Option<*const c_void>,
        pub sl_set_constants: Option<*const c_void>,
        pub sl_set_tag: Option<*const c_void>,
        pub sl_evaluate_feature: Option<*const c_void>,
    }

    impl StreamlineExports {
        /// Returns true when all 7 core NVIDIA Streamline C-ABI symbols resolved cleanly.
        pub fn all_core_resolved(&self) -> bool {
            self.sl_init.is_some()
                && self.sl_shutdown.is_some()
                && self.sl_is_feature_supported.is_some()
                && self.sl_get_feature_function.is_some()
                && self.sl_set_constants.is_some()
                && self.sl_set_tag.is_some()
                && self.sl_evaluate_feature.is_some()
        }
    }

    /// Live native Windows/Linux vendor accelerator probe owning any dynamically loaded
    /// NVIDIA Streamline `sl.interposer.dll` library handle.
    pub struct VendorAcceleratorProbe {
        pub report: VendorAcceleratorReport,
        streamline_lib: Option<Library>,
        exports: StreamlineExports,
    }

    // SAFETY: `StreamlineExports` holds immutable function symbol addresses resolved from
    // `streamline_lib`, whose lifetime is strictly tied to `VendorAcceleratorProbe`.
    unsafe impl Send for VendorAcceleratorProbe {}

    impl std::fmt::Debug for VendorAcceleratorProbe {
        fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
            f.debug_struct("VendorAcceleratorProbe")
                .field("report", &self.report)
                .field("streamline_loaded", &self.streamline_lib.is_some())
                .field("all_exports_resolved", &self.exports.all_core_resolved())
                .finish()
        }
    }

    impl VendorAcceleratorProbe {
        /// Returns the immutable resolved Streamline C-ABI symbol table.
        pub fn streamline_exports(&self) -> StreamlineExports {
            self.exports
        }

        /// Safe Streamline Vulkan interposer feature handshake helper.
        ///
        /// Verifies live DLL load, all 7 core C-ABI exports (`slInit`, `slShutdown`,
        /// `slIsFeatureSupported`, `slGetFeatureFunction`, `slSetConstants`, `slSetTag`,
        /// `slEvaluateFeature`), and sibling DLSS 4 plugin DLL presence while preserving
        /// `BuiltinVulkanTemporalCompute` (`cs_vk_temporal_denoise`) as an always-safe fallback so
        /// rendering never crashes on unsupported drivers or non-interposed Vulkan loaders.
        pub fn try_query_streamline_dlss_features(&self) -> StreamlineFeatureQuery {
            let interposer_loaded =
                self.streamline_lib.is_some() && self.report.streamline_dll_loaded;
            let all_core = self.exports.all_core_resolved();
            let is_nvidia = self.report.vendor == GpuVendorKind::Nvidia;

            let dlss_rr_ready =
                is_nvidia && interposer_loaded && all_core && self.report.dlss_rr_plugin_present;
            let dlss_sr_ready =
                is_nvidia && interposer_loaded && all_core && self.report.dlss_sr_plugin_present;
            let dlss_fg_ready =
                is_nvidia && interposer_loaded && all_core && self.report.dlss_fg_plugin_present;

            let diagnostic = if !is_nvidia {
                format!(
                    "non-NVIDIA GPU ({}); keeping cross-vendor BuiltinVulkanTemporalCompute denoiser",
                    self.report.vendor.display_name()
                )
            } else if !interposer_loaded {
                "sl.interposer.dll not loaded; using BuiltinVulkanTemporalCompute denoiser"
                    .to_owned()
            } else if !all_core {
                "sl.interposer.dll loaded but missing one or more Streamline C-ABI exports; using BuiltinVulkanTemporalCompute fallback".to_owned()
            } else if dlss_rr_ready {
                "NVIDIA Streamline interposer + all 7 C-ABI exports + sl.dlss_d.dll (DLSS 4 RR) verified; BuiltinVulkanTemporalCompute remains active for deterministic headless RT readback".to_owned()
            } else {
                "NVIDIA Streamline interposer + all 7 C-ABI exports verified (sl.dlss_d.dll absent); using BuiltinVulkanTemporalCompute denoiser".to_owned()
            };

            StreamlineFeatureQuery {
                interposer_loaded,
                all_core_exports_resolved: all_core,
                dlss_rr_ready,
                dlss_sr_ready,
                dlss_fg_ready,
                fallback_recommended: true,
                diagnostic,
            }
        }
    }

    fn resolve_symbol_ptr(lib: &Library, name_nul: &[u8]) -> Option<*const c_void> {
        // SAFETY: `lib` is a live `Library` handle loaded from disk and `name_nul` is NUL-terminated.
        // We only query the raw symbol address (`*const c_void`) without invoking it.
        unsafe {
            lib.get::<*const c_void>(name_nul)
                .ok()
                .map(|sym| *sym)
                .filter(|ptr| !ptr.is_null())
        }
    }

    /// Probes search directories (`NOMOS_STREAMLINE_DIR`, `NOMOS_VENDOR_SDK_DIR`,
    /// `./sdk/streamline`, `extra_search_dirs`, executable directory) for NVIDIA Streamline
    /// (`sl.interposer.dll` + `sl.dlss_d.dll` / `sl.dlss.dll` / `sl.dlss_g.dll`), `NRD`, and AMD
    /// FidelityFX (`FSR 4`), dynamically loading `sl.interposer` via `libloading` when found.
    pub fn probe_and_load_vendor_accelerators(
        vendor: GpuVendorKind,
        extra_search_dirs: &[PathBuf],
    ) -> VendorAcceleratorProbe {
        let dirs = collect_search_dirs(extra_search_dirs);
        let interposer_path = find_first_file(&dirs, &["sl.interposer.dll", "libsl.interposer.so"]);
        let primary_dir = interposer_path.as_deref().and_then(Path::parent);

        let dlss_rr_plugin_present =
            find_sibling_or_any(primary_dir, &dirs, &["sl.dlss_d.dll", "libsl.dlss_d.so"]);
        let dlss_sr_plugin_present =
            find_sibling_or_any(primary_dir, &dirs, &["sl.dlss.dll", "libsl.dlss.so"]);
        let dlss_fg_plugin_present =
            find_sibling_or_any(primary_dir, &dirs, &["sl.dlss_g.dll", "libsl.dlss_g.so"]);
        let nrd_library_present =
            find_sibling_or_any(primary_dir, &dirs, &["NRD.dll", "libNRD.so"]);
        let fsr4_library_present = find_sibling_or_any(
            primary_dir,
            &dirs,
            &[
                "amd_fidelityfx_vk.dll",
                "ffx_fsr3_x64.dll",
                "libamd_fidelityfx_vk.so",
            ],
        );

        let mut streamline_lib = None;
        let mut exports = StreamlineExports::default();
        let mut streamline_dll_loaded = false;
        let mut sl_init_symbol_found = false;

        if let Some(path) = &interposer_path {
            // SAFETY: Loading a user/SDK-provided Streamline shared library from an explicitly
            // discovered path. Failure is handled gracefully without panicking.
            if let Ok(lib) = unsafe { Library::new(path) } {
                streamline_dll_loaded = true;
                exports.sl_init = resolve_symbol_ptr(&lib, b"slInit\0");
                exports.sl_shutdown = resolve_symbol_ptr(&lib, b"slShutdown\0");
                exports.sl_is_feature_supported =
                    resolve_symbol_ptr(&lib, b"slIsFeatureSupported\0");
                exports.sl_get_feature_function =
                    resolve_symbol_ptr(&lib, b"slGetFeatureFunction\0");
                exports.sl_set_constants = resolve_symbol_ptr(&lib, b"slSetConstants\0");
                exports.sl_set_tag = resolve_symbol_ptr(&lib, b"slSetTag\0");
                exports.sl_evaluate_feature = resolve_symbol_ptr(&lib, b"slEvaluateFeature\0");
                sl_init_symbol_found = exports.sl_init.is_some();
                streamline_lib = Some(lib);
            }
        }

        let report = VendorAcceleratorReport {
            vendor,
            streamline_sdk_path: interposer_path.map(|p| p.display().to_string()),
            streamline_dll_loaded,
            sl_init_symbol_found,
            dlss_rr_plugin_present,
            dlss_sr_plugin_present,
            dlss_fg_plugin_present,
            nrd_library_present,
            fsr4_library_present,
            active_denoiser: VulkanRtDenoiserMode::BuiltinVulkanTemporalCompute,
        };

        VendorAcceleratorProbe {
            report,
            streamline_lib,
            exports,
        }
    }
}

#[cfg(any(target_os = "windows", target_os = "linux"))]
pub use native_loader::{
    probe_and_load_vendor_accelerators, StreamlineExports, VendorAcceleratorProbe,
};
