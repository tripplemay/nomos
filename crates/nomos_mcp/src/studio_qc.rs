//! 3-Stage Headless Studio QC Gate (`StudioQcGate`) for the 2026 Neuro-Symbolic 3D Asset Pipeline.
//!
//! Validates compiled 3D meshes, skeletal/articulated deformations, and OpenPBR material probes
//! against an authoritative [`AssetSpecDocument`] before CAS prefab admission:
//! 1. **Stage 1 (`MetricCollisionContractReport`)**: Actual micrometer AABB vs `spec.bounds_um`,
//!    strict closed 2-manifold watertight edge pairing (every undirected edge shared by exactly 2
//!    triangles), `SemanticSocket` hull containment, and `walkway_clearance_um`.
//! 2. **Stage 2 (`ExtremePoseDeformationReport`)**: 8 azimuthal camera angles (`0°, 45°, ..., 315°`
//!    via `DetMath::sin_cos_f64`) across extreme poses, verifying skinning weights, edge stretch /
//!    compression ratios (catching tearing & candy-wrapper collapse), and zero degenerate triangles.
//! 3. **Stage 3 (`TurntableGrazingPbrReport`)**: De-lighted albedo luminance bounds (catching baked
//!    shadows & blown-out highlights), OpenPBR `StyleBibleProfile` roughness/metallic compliance,
//!    3-lighting grazing-angle turntable shading (`OvercastNeutral`, `TwilightRim`,
//!    `HarshNoonGrazing`), and optional diagnostic PNG output (`studio_qc_turntable.png`) via
//!    [`RgbaCanvas`].

use std::collections::BTreeMap;
use std::fs;
use std::path::Path;

use nomos_core::math::DetMath;
use nomos_world_ir::{
    validate_asset_spec, AssetPipelineRoute, AssetSpecDocument, BoundsUm, JointAxis,
    JointAxisConstraint, MicroSurfaceTier, PrefabColliderSpec, PrefabRef, RiggingProfile,
    SemanticSocket, StyleBibleProfile,
};
use serde::{Deserialize, Serialize};

use crate::canvas::{PixelRect, Rgba8, RgbaCanvas};
use crate::McpError;

/// The 8 azimuthal camera angles (in degrees) evaluated in Stage 2 extreme-pose checks.
pub const STUDIO_QC_AZIMUTH_ANGLES_DEG: [u16; 8] = [0, 45, 90, 135, 180, 225, 270, 315];

/// Default maximum allowed per-axis deviation between mesh AABB and `spec.bounds_um` (`2 cm`).
pub const DEFAULT_MAX_BOUNDS_DEVIATION_UM: i64 = 20_000;

/// Default maximum allowed distance outside actual mesh AABB for a `SemanticSocket` (`10 cm`).
pub const DEFAULT_SOCKET_HULL_TOLERANCE_UM: i64 = 100_000;

/// Default maximum allowed deformed-to-rest edge length ratio in permille (`1.80x`).
pub const DEFAULT_MAX_EDGE_STRETCH_PERMILLE: u32 = 1_800;

/// Default minimum allowed deformed-to-rest edge length ratio in permille (`0.25x`).
pub const DEFAULT_MIN_EDGE_COMPRESSION_PERMILLE: u32 = 250;

/// Default minimum non-degenerate triangle area in `μm²`.
pub const DEFAULT_MIN_TRIANGLE_AREA_UM2: u128 = 100;

/// Default minimum de-lighted albedo luminance in permille (`0.05` catches baked pitch-black AO).
pub const DEFAULT_MIN_ALBEDO_LUMA_PERMILLE: u16 = 50;

/// Default maximum de-lighted albedo luminance in permille (`0.92` catches blown-out highlights).
pub const DEFAULT_MAX_ALBEDO_LUMA_PERMILLE: u16 = 920;

/// Default per-lighting panel width in pixels for `studio_qc_turntable.png`.
pub const DEFAULT_TURNTABLE_PANEL_WIDTH: u32 = 260;

/// Default strip height in pixels for `studio_qc_turntable.png`.
pub const DEFAULT_TURNTABLE_PANEL_HEIGHT: u32 = 280;

/// Deterministic 4-influence skinning weight record for a single vertex (`weights_permille` sum = 1000).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct VertexBoneWeights {
    pub bone_indices: [u16; 4],
    pub weights_permille: [u16; 4],
}

impl VertexBoneWeights {
    /// Sum of the 4 skinning weights in permille (valid normalized weights sum to `1000`).
    #[inline]
    pub const fn weight_sum(self) -> u32 {
        (self.weights_permille[0] as u32)
            + (self.weights_permille[1] as u32)
            + (self.weights_permille[2] as u32)
            + (self.weights_permille[3] as u32)
    }
}

/// Deformed vertex positions captured at an extreme animation or articulation pose.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct ExtremePoseSnapshot {
    pub pose_name: String,
    /// Deformed local-space vertex positions in signed micrometers (same length as rest vertices).
    pub deformed_vertices_um: Vec<[i64; 3]>,
}

/// Sampled OpenPBR texel record from the compiled asset's de-lighted material maps.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct PbrTexelSample {
    /// 8-bit RGB de-lighted base color `[0..=255]`.
    pub albedo_rgb: [u8; 3],
    /// Surface roughness in permille `[0..=1000]`.
    pub roughness_permille: u16,
    /// Metallic factor in permille `[0..=1000]`.
    pub metallic_permille: u16,
}

impl PbrTexelSample {
    /// Pure-integer Rec. 709 relative luminance in permille `[0..=1000]` (zero float drift).
    #[inline]
    pub const fn luma_permille(self) -> u16 {
        let weighted = 2_126_u64 * (self.albedo_rgb[0] as u64)
            + 7_152_u64 * (self.albedo_rgb[1] as u64)
            + 722_u64 * (self.albedo_rgb[2] as u64);
        // Scale [0, 255 * 10_000] -> [0, 1_000] with half-up rounding.
        let denom = 255_u64 * 10_000_u64;
        ((weighted * 1_000_u64 + (denom / 2)) / denom) as u16
    }
}

/// Headless asset probe submitted to [`evaluate_studio_qc`] for 3-stage verification.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct StudioAssetMeshProbe {
    /// Rest/bind-pose vertices in local signed micrometers.
    pub vertices_um: Vec<[i64; 3]>,
    /// Triangle index triples (CCW outward winding in Right-Handed `+Y Up, -Z Forward` space).
    pub triangles: Vec<[u32; 3]>,
    /// Optional per-vertex skinning weights for rigged/articulated assets.
    pub bone_weights: Option<Vec<VertexBoneWeights>>,
    /// Extreme deformation poses evaluated across 8 azimuthal camera angles.
    pub extreme_poses: Vec<ExtremePoseSnapshot>,
    /// Sampled OpenPBR material texels (albedo, roughness, metallic).
    pub pbr_samples: Vec<PbrTexelSample>,
    /// Observed navigation walkway corridor clearance in micrometers.
    pub observed_walkway_clearance_um: i64,
}

/// Threshold configuration controlling the 3-stage [`StudioQcGate`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct StudioQcConfig {
    pub max_bounds_deviation_um: i64,
    pub socket_hull_tolerance_um: i64,
    pub require_watertight: bool,
    pub max_edge_stretch_permille: u32,
    pub min_edge_compression_permille: u32,
    pub min_triangle_area_um2: u128,
    pub require_extreme_poses_for_rigged: bool,
    pub min_albedo_luma_permille: u16,
    pub max_albedo_luma_permille: u16,
    pub max_pbr_outlier_permille: u16,
    pub turntable_panel_width: u32,
    pub turntable_panel_height: u32,
}

impl Default for StudioQcConfig {
    fn default() -> Self {
        Self {
            max_bounds_deviation_um: DEFAULT_MAX_BOUNDS_DEVIATION_UM,
            socket_hull_tolerance_um: DEFAULT_SOCKET_HULL_TOLERANCE_UM,
            require_watertight: true,
            max_edge_stretch_permille: DEFAULT_MAX_EDGE_STRETCH_PERMILLE,
            min_edge_compression_permille: DEFAULT_MIN_EDGE_COMPRESSION_PERMILLE,
            min_triangle_area_um2: DEFAULT_MIN_TRIANGLE_AREA_UM2,
            require_extreme_poses_for_rigged: true,
            min_albedo_luma_permille: DEFAULT_MIN_ALBEDO_LUMA_PERMILLE,
            max_albedo_luma_permille: DEFAULT_MAX_ALBEDO_LUMA_PERMILLE,
            max_pbr_outlier_permille: 0,
            turntable_panel_width: DEFAULT_TURNTABLE_PANEL_WIDTH,
            turntable_panel_height: DEFAULT_TURNTABLE_PANEL_HEIGHT,
        }
    }
}

/// Reusable stateful handle wrapping [`StudioQcConfig`] for invoking [`evaluate_studio_qc`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct StudioQcGate {
    pub config: StudioQcConfig,
}

impl StudioQcGate {
    /// Creates a [`StudioQcGate`] with explicit tolerances.
    #[inline]
    pub const fn new(config: StudioQcConfig) -> Self {
        Self { config }
    }

    /// Evaluates all 3 QC stages against `spec` and `probe`, optionally rendering `studio_qc_turntable.png`.
    pub fn evaluate(
        &self,
        spec: &AssetSpecDocument,
        probe: &StudioAssetMeshProbe,
        out_dir: Option<&Path>,
    ) -> Result<StudioQcReport, McpError> {
        evaluate_studio_qc(spec, probe, out_dir, &self.config)
    }
}

/// Stage 1 report: Metric bounds, closed-manifold watertightness, sockets, and walkway clearance.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct MetricCollisionContractReport {
    pub passed: bool,
    pub spec_valid: bool,
    pub actual_bounds_um: BoundsUm,
    pub expected_bounds_um: BoundsUm,
    pub max_bounds_deviation_um: i64,
    pub bounds_within_tolerance: bool,
    pub vertex_count: u32,
    pub triangle_count: u32,
    pub unique_edge_count: u32,
    pub boundary_edge_count: u32,
    pub non_manifold_edge_count: u32,
    pub inconsistent_winding_edge_count: u32,
    pub is_watertight: bool,
    pub sockets_checked: u32,
    pub out_of_hull_sockets: Vec<String>,
    pub required_walkway_clearance_um: i64,
    pub observed_walkway_clearance_um: i64,
    pub walkway_clearance_ok: bool,
    pub failures: Vec<String>,
}

/// Per-azimuth camera angle silhouette & visible stretch evaluation in Stage 2.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct AzimuthAngleCheck {
    pub azimuth_deg: u16,
    pub front_facing_triangles: u32,
    pub visible_max_edge_stretch_permille: u32,
    pub silhouette_width_um: i64,
    pub silhouette_height_um: i64,
}

/// Per-pose deformation summary across all 8 azimuthal angles.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct PoseDeformationSummary {
    pub pose_name: String,
    pub passed: bool,
    pub max_edge_stretch_permille: u32,
    pub min_edge_compression_permille: u32,
    pub degenerate_triangle_count: u32,
    pub azimuth_checks: Vec<AzimuthAngleCheck>,
}

/// Stage 2 report: 8-angle extreme-pose deformation & skinning integrity verification.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct ExtremePoseDeformationReport {
    pub passed: bool,
    pub poses_evaluated: u32,
    pub azimuth_angles_evaluated: u32,
    pub bone_weights_valid: bool,
    pub max_edge_stretch_permille: u32,
    pub min_edge_compression_permille: u32,
    pub degenerate_triangle_count: u32,
    pub pose_reports: Vec<PoseDeformationSummary>,
    pub failures: Vec<String>,
}

/// The three studio grazing-angle lighting environments evaluated in Stage 3.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub enum TurntableLightingEnv {
    /// Soft neutral sky dome + balanced bounce revealing baked shadows / albedo defects.
    OvercastNeutral,
    /// Cool dusk fill + warm grazing rim revealing normal seams & Fresnel roughness response.
    TwilightRim,
    /// High-contrast noon directional sun + grazing ground bounce revealing highlight clipping.
    HarshNoonGrazing,
}

impl TurntableLightingEnv {
    /// Ordered canonical list of the 3 studio lighting environments.
    pub const ALL: [Self; 3] = [
        Self::OvercastNeutral,
        Self::TwilightRim,
        Self::HarshNoonGrazing,
    ];

    /// Short uppercase label rendered on the diagnostic turntable strip.
    #[inline]
    pub const fn panel_title(self) -> &'static str {
        match self {
            Self::OvercastNeutral => "OVERCAST NEUTRAL",
            Self::TwilightRim => "TWILIGHT RIM",
            Self::HarshNoonGrazing => "HARSH NOON GRAZE",
        }
    }

    /// Canonical turntable camera azimuth angle in degrees for this lighting pass.
    #[inline]
    pub const fn turntable_azimuth_deg(self) -> u16 {
        match self {
            Self::OvercastNeutral => 25,
            Self::TwilightRim => 145,
            Self::HarshNoonGrazing => 265,
        }
    }

    /// Canonical camera elevation angle in degrees for this lighting pass.
    #[inline]
    pub const fn turntable_elevation_deg(self) -> i16 {
        match self {
            Self::OvercastNeutral => 18,
            Self::TwilightRim => 14,
            Self::HarshNoonGrazing => 22,
        }
    }
}

/// Deterministic OpenPBR shading telemetry computed for a single turntable lighting environment.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct LightingTurntableEval {
    pub environment: TurntableLightingEnv,
    pub turntable_azimuth_deg: u16,
    pub mean_shaded_luma_permille: u16,
    pub grazing_fresnel_peak_permille: u16,
    pub clipped_white_triangle_permille: u16,
}

/// Stage 3 report: De-lighted albedo luminance, Style Bible roughness/metallic, and 3-lighting PBR.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct TurntableGrazingPbrReport {
    pub passed: bool,
    pub texels_sampled: u32,
    pub min_albedo_luma_permille: u16,
    pub max_albedo_luma_permille: u16,
    pub mean_albedo_luma_permille: u16,
    pub baked_shadow_texel_count: u32,
    pub clipped_highlight_texel_count: u32,
    pub min_roughness_permille: u16,
    pub max_roughness_permille: u16,
    pub roughness_violation_count: u32,
    pub min_metallic_permille: u16,
    pub max_metallic_permille: u16,
    pub metallic_violation_count: u32,
    pub lighting_evals: Vec<LightingTurntableEval>,
    pub failures: Vec<String>,
}

/// Complete 3-stage deterministic Headless Studio QC Gate report.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct StudioQcReport {
    pub passed: bool,
    pub stage1_metric: MetricCollisionContractReport,
    pub stage2_extreme_pose: ExtremePoseDeformationReport,
    pub stage3_turntable_pbr: TurntableGrazingPbrReport,
    pub turntable_png_path: Option<String>,
    pub report_blake3: String,
}

/// Runs the 3-stage headless Studio QC Gate on `probe` against `spec`.
///
/// When `out_dir` is `Some`, renders a 3-panel grazing-angle diagnostic strip PNG to
/// `<out_dir>/studio_qc_turntable.png` via [`RgbaCanvas`].
pub fn evaluate_studio_qc(
    spec: &AssetSpecDocument,
    probe: &StudioAssetMeshProbe,
    out_dir: Option<&Path>,
    config: &StudioQcConfig,
) -> Result<StudioQcReport, McpError> {
    if out_dir.is_some()
        && (config.turntable_panel_width < 64 || config.turntable_panel_height < 64)
    {
        return Err(McpError::InvalidCanvasDimensions {
            width: config.turntable_panel_width,
            height: config.turntable_panel_height,
        });
    }

    let stage1_metric = evaluate_stage1_metric_contract(spec, probe, config);
    let stage2_extreme_pose = evaluate_stage2_extreme_pose(spec, probe, config);
    let stage3_turntable_pbr = evaluate_stage3_turntable_pbr(spec, probe, config);

    let passed =
        stage1_metric.passed && stage2_extreme_pose.passed && stage3_turntable_pbr.passed;

    let turntable_png_path = if let Some(dir) = out_dir {
        fs::create_dir_all(dir).map_err(|e| McpError::Io(e.to_string()))?;
        let canvas = render_turntable_strip(
            spec,
            probe,
            &stage1_metric,
            &stage3_turntable_pbr,
            passed,
            config,
        );
        let png_path = dir.join("studio_qc_turntable.png");
        canvas.write_png(&png_path)?;
        Some(png_path.to_string_lossy().into_owned())
    } else {
        None
    };

    let report_blake3 = compute_report_blake3(
        spec,
        passed,
        &stage1_metric,
        &stage2_extreme_pose,
        &stage3_turntable_pbr,
    );

    Ok(StudioQcReport {
        passed,
        stage1_metric,
        stage2_extreme_pose,
        stage3_turntable_pbr,
        turntable_png_path,
        report_blake3,
    })
}

/// Built-in 10 cm close-up 8K asset self-test for `nomos_cli doctor` and regression checks.
///
/// Builds a watertight Song dynasty repeating crossbow (`cas://qinghe_1122/repeating_crossbow_10cm_v1`)
/// with articulated bow limbs, normalized skin weights, an extreme draw pose, semantic sockets,
/// and de-lighted OpenPBR texel samples, then runs all 3 Studio QC stages.
pub fn run_builtin_studio_qc_self_test(
    out_dir: Option<&Path>,
) -> Result<StudioQcReport, McpError> {
    let (spec, probe) = build_builtin_closeup_crossbow_fixture();
    evaluate_studio_qc(&spec, &probe, out_dir, &StudioQcConfig::default())
}

// ============================================================================
// Stage 1: Metric & Closed-Manifold Watertight Collision Contract
// ============================================================================

fn evaluate_stage1_metric_contract(
    spec: &AssetSpecDocument,
    probe: &StudioAssetMeshProbe,
    config: &StudioQcConfig,
) -> MetricCollisionContractReport {
    let mut failures = Vec::new();
    let spec_valid = match validate_asset_spec(spec) {
        Ok(_) => true,
        Err(err) => {
            failures.push(format!("invalid asset_spec: {err}"));
            false
        }
    };

    let vertex_count = probe.vertices_um.len() as u32;
    let triangle_count = probe.triangles.len() as u32;

    if probe.vertices_um.is_empty() {
        failures.push("mesh probe has 0 vertices".to_owned());
    }
    if probe.triangles.is_empty() {
        failures.push("mesh probe has 0 triangles".to_owned());
    }

    let actual_bounds_um = compute_mesh_aabb_um(&probe.vertices_um);
    let max_bounds_deviation_um = if probe.vertices_um.is_empty() {
        i64::MAX
    } else {
        compute_bounds_deviation_um(actual_bounds_um, spec.bounds_um)
    };
    let bounds_within_tolerance =
        !probe.vertices_um.is_empty() && max_bounds_deviation_um <= config.max_bounds_deviation_um;
    if !bounds_within_tolerance {
        failures.push(format!(
            "mesh AABB deviates by {max_bounds_deviation_um} um (limit: {} um)",
            config.max_bounds_deviation_um
        ));
    }

    // Strict undirected edge counting (closed 2-manifold requires count == 2 on every edge)
    // plus directed half-edge orientation check using deterministic BTreeMap (zero HashMap!).
    let mut undirected_counts: BTreeMap<(u32, u32), u32> = BTreeMap::new();
    let mut directed_counts: BTreeMap<(u32, u32), u32> = BTreeMap::new();
    let mut invalid_triangles = 0_u32;

    for (tri_idx, &[a, b, c]) in probe.triangles.iter().enumerate() {
        if (a as usize) >= probe.vertices_um.len()
            || (b as usize) >= probe.vertices_um.len()
            || (c as usize) >= probe.vertices_um.len()
        {
            invalid_triangles = invalid_triangles.saturating_add(1);
            if invalid_triangles <= 4 {
                failures.push(format!(
                    "triangle {tri_idx} references out-of-range vertex index [{a}, {b}, {c}] (len={vertex_count})"
                ));
            }
            continue;
        }
        if a == b || b == c || c == a {
            invalid_triangles = invalid_triangles.saturating_add(1);
            if invalid_triangles <= 4 {
                failures.push(format!(
                    "triangle {tri_idx} has repeated vertex indices [{a}, {b}, {c}]"
                ));
            }
            continue;
        }
        for (u, v) in [(a, b), (b, c), (c, a)] {
            let key = if u < v { (u, v) } else { (v, u) };
            *undirected_counts.entry(key).or_insert(0) += 1;
            *directed_counts.entry((u, v)).or_insert(0) += 1;
        }
    }

    let unique_edge_count = undirected_counts.len() as u32;
    let mut boundary_edge_count = 0_u32;
    let mut non_manifold_edge_count = 0_u32;
    let mut inconsistent_winding_edge_count = 0_u32;

    for (&(u, v), &count) in &undirected_counts {
        if count == 1 {
            boundary_edge_count += 1;
        } else if count > 2 {
            non_manifold_edge_count += 1;
        } else if count == 2 {
            let fwd = directed_counts.get(&(u, v)).copied().unwrap_or(0);
            let rev = directed_counts.get(&(v, u)).copied().unwrap_or(0);
            if fwd != 1 || rev != 1 {
                inconsistent_winding_edge_count += 1;
            }
        }
    }

    let is_watertight = triangle_count >= 4
        && invalid_triangles == 0
        && boundary_edge_count == 0
        && non_manifold_edge_count == 0;
    if config.require_watertight && !is_watertight {
        failures.push(format!(
            "mesh is not watertight closed-manifold (boundary_edges={boundary_edge_count}, non_manifold_edges={non_manifold_edge_count}, invalid_triangles={invalid_triangles})"
        ));
    }

    // Verify every SemanticSocket lies within actual mesh AABB expanded by socket_hull_tolerance_um.
    let mut out_of_hull_sockets = Vec::new();
    let tol = i128::from(config.socket_hull_tolerance_um.max(0));
    for (name, socket) in &spec.sockets {
        let mut inside = !probe.vertices_um.is_empty();
        if inside {
            for axis in 0..3 {
                let p = i128::from(socket.local_offset_um[axis]);
                let lo = i128::from(actual_bounds_um.min_um[axis]) - tol;
                let hi = i128::from(actual_bounds_um.max_um[axis]) + tol;
                if p < lo || p > hi {
                    inside = false;
                    break;
                }
            }
        }
        if !inside {
            out_of_hull_sockets.push(name.clone());
        }
    }
    if !out_of_hull_sockets.is_empty() {
        failures.push(format!(
            "socket(s) outside mesh hull tolerance ({} um): {:?}",
            config.socket_hull_tolerance_um, out_of_hull_sockets
        ));
    }

    let walkway_clearance_ok = probe.observed_walkway_clearance_um >= spec.walkway_clearance_um;
    if !walkway_clearance_ok {
        failures.push(format!(
            "walkway clearance violation: observed {} um < required {} um",
            probe.observed_walkway_clearance_um, spec.walkway_clearance_um
        ));
    }

    let passed = spec_valid
        && !probe.vertices_um.is_empty()
        && !probe.triangles.is_empty()
        && invalid_triangles == 0
        && bounds_within_tolerance
        && (!config.require_watertight || is_watertight)
        && out_of_hull_sockets.is_empty()
        && walkway_clearance_ok;

    MetricCollisionContractReport {
        passed,
        spec_valid,
        actual_bounds_um,
        expected_bounds_um: spec.bounds_um,
        max_bounds_deviation_um,
        bounds_within_tolerance,
        vertex_count,
        triangle_count,
        unique_edge_count,
        boundary_edge_count,
        non_manifold_edge_count,
        inconsistent_winding_edge_count,
        is_watertight,
        sockets_checked: spec.sockets.len() as u32,
        out_of_hull_sockets,
        required_walkway_clearance_um: spec.walkway_clearance_um,
        observed_walkway_clearance_um: probe.observed_walkway_clearance_um,
        walkway_clearance_ok,
        failures,
    }
}

fn compute_mesh_aabb_um(vertices_um: &[[i64; 3]]) -> BoundsUm {
    let Some(&first) = vertices_um.first() else {
        return BoundsUm::default();
    };
    let mut min_um = first;
    let mut max_um = first;
    for v in &vertices_um[1..] {
        for axis in 0..3 {
            if v[axis] < min_um[axis] {
                min_um[axis] = v[axis];
            }
            if v[axis] > max_um[axis] {
                max_um[axis] = v[axis];
            }
        }
    }
    BoundsUm { min_um, max_um }
}

fn compute_bounds_deviation_um(actual: BoundsUm, expected: BoundsUm) -> i64 {
    let mut max_dev = 0_i128;
    for axis in 0..3 {
        let min_dev = (i128::from(actual.min_um[axis]) - i128::from(expected.min_um[axis])).abs();
        let max_dev_a =
            (i128::from(actual.max_um[axis]) - i128::from(expected.max_um[axis])).abs();
        if min_dev > max_dev {
            max_dev = min_dev;
        }
        if max_dev_a > max_dev {
            max_dev = max_dev_a;
        }
    }
    max_dev.min(i128::from(i64::MAX)) as i64
}

// ============================================================================
// Stage 2: 8-Angle Extreme-Pose Deformation & Skinning Integrity
// ============================================================================

fn evaluate_stage2_extreme_pose(
    spec: &AssetSpecDocument,
    probe: &StudioAssetMeshProbe,
    config: &StudioQcConfig,
) -> ExtremePoseDeformationReport {
    let mut failures = Vec::new();
    let mut bone_weights_valid = true;

    if let Some(weights) = &probe.bone_weights {
        if weights.len() != probe.vertices_um.len() {
            bone_weights_valid = false;
            failures.push(format!(
                "bone_weights length ({}) does not match vertices_um length ({})",
                weights.len(),
                probe.vertices_um.len()
            ));
        } else {
            for (v_idx, w) in weights.iter().enumerate() {
                let sum = w.weight_sum();
                if !(999..=1_001).contains(&sum) {
                    bone_weights_valid = false;
                    failures.push(format!(
                        "vertex {v_idx} skinning weights sum to {sum} permille (expected 1000)"
                    ));
                    break;
                }
            }
        }
    } else if spec.rigging.is_deformable() && !probe.extreme_poses.is_empty() {
        // Deformable assets with extreme poses may provide pre-baked pose meshes without explicit
        // bone weights; only fail if weights are provided and malformed.
    }

    if spec.rigging.is_deformable()
        && config.require_extreme_poses_for_rigged
        && probe.extreme_poses.is_empty()
    {
        failures.push(format!(
            "rigged asset ({}) must supply at least one ExtremePoseSnapshot",
            spec.rigging.as_str()
        ));
    }

    // Collect poses to evaluate: provided extreme poses, or rest pose for static meshes.
    let rest_fallback;
    let poses_slice: &[ExtremePoseSnapshot] = if !probe.extreme_poses.is_empty() {
        &probe.extreme_poses
    } else if !spec.rigging.is_deformable() {
        rest_fallback = [ExtremePoseSnapshot {
            pose_name: "static_rest_pose".to_owned(),
            deformed_vertices_um: probe.vertices_um.clone(),
        }];
        &rest_fallback
    } else {
        &[]
    };

    // Precompute rest edge lengths per triangle.
    let rest_edges: Vec<[f64; 3]> = probe
        .triangles
        .iter()
        .map(|&[a, b, c]| {
            if (a as usize) < probe.vertices_um.len()
                && (b as usize) < probe.vertices_um.len()
                && (c as usize) < probe.vertices_um.len()
            {
                let va = probe.vertices_um[a as usize];
                let vb = probe.vertices_um[b as usize];
                let vc = probe.vertices_um[c as usize];
                [
                    edge_len_um_f64(va, vb),
                    edge_len_um_f64(vb, vc),
                    edge_len_um_f64(vc, va),
                ]
            } else {
                [0.0, 0.0, 0.0]
            }
        })
        .collect();

    let mut global_max_stretch = 1_000_u32;
    let mut global_min_compression = 1_000_u32;
    let mut global_degenerate = 0_u32;
    let mut pose_reports = Vec::with_capacity(poses_slice.len());

    // Precompute exact 8 azimuthal trig basis vectors via DetMath::sin_cos_f64.
    let azimuth_basis: [(u16, f64, f64); 8] = STUDIO_QC_AZIMUTH_ANGLES_DEG.map(|deg| {
        let rad = (f64::from(deg) * core::f64::consts::PI) / 180.0;
        let (sin_a, cos_a) = DetMath::sin_cos_f64(rad);
        (deg, sin_a, cos_a)
    });

    for pose in poses_slice {
        if pose.deformed_vertices_um.len() != probe.vertices_um.len() {
            failures.push(format!(
                "pose '{}' vertex count ({}) != rest vertex count ({})",
                pose.pose_name,
                pose.deformed_vertices_um.len(),
                probe.vertices_um.len()
            ));
            pose_reports.push(PoseDeformationSummary {
                pose_name: pose.pose_name.clone(),
                passed: false,
                max_edge_stretch_permille: u32::MAX,
                min_edge_compression_permille: 0,
                degenerate_triangle_count: probe.triangles.len() as u32,
                azimuth_checks: Vec::new(),
            });
            continue;
        }

        let mut pose_max_stretch = 1_000_u32;
        let mut pose_min_compression = 1_000_u32;
        let mut pose_degenerate = 0_u32;

        // Per-triangle deformed stretch & outward normal for 8-angle visibility checks.
        let mut tri_metrics: Vec<([f64; 3], u32)> = Vec::with_capacity(probe.triangles.len());

        for (tri_idx, &[a, b, c]) in probe.triangles.iter().enumerate() {
            if (a as usize) >= pose.deformed_vertices_um.len()
                || (b as usize) >= pose.deformed_vertices_um.len()
                || (c as usize) >= pose.deformed_vertices_um.len()
            {
                pose_degenerate += 1;
                tri_metrics.push(([0.0, 0.0, 0.0], 0));
                continue;
            }
            let va = pose.deformed_vertices_um[a as usize];
            let vb = pose.deformed_vertices_um[b as usize];
            let vc = pose.deformed_vertices_um[c as usize];

            let def_edges = [
                edge_len_um_f64(va, vb),
                edge_len_um_f64(vb, vc),
                edge_len_um_f64(vc, va),
            ];
            let r_edges = rest_edges[tri_idx];
            let mut tri_max_stretch = 1_000_u32;

            for e in 0..3 {
                if r_edges[e] > 0.0 {
                    let ratio =
                        DetMath::round_f64((def_edges[e] / r_edges[e]) * 1_000.0)
                            .clamp(0.0, f64::from(u32::MAX)) as u32;
                    if ratio > tri_max_stretch {
                        tri_max_stretch = ratio;
                    }
                    if ratio > pose_max_stretch {
                        pose_max_stretch = ratio;
                    }
                    if ratio < pose_min_compression {
                        pose_min_compression = ratio;
                    }
                }
            }

            let normal = triangle_cross_f64(va, vb, vc);
            let cross_mag = DetMath::sqrt_f64(
                normal[0] * normal[0] + normal[1] * normal[1] + normal[2] * normal[2],
            );
            let area_um2 = DetMath::floor_f64(0.5 * cross_mag).max(0.0) as u128;
            if area_um2 < config.min_triangle_area_um2 {
                pose_degenerate += 1;
            }
            tri_metrics.push((normal, tri_max_stretch));
        }

        // Evaluate all 8 azimuthal angles (0°, 45°, ..., 315°).
        let mut azimuth_checks = Vec::with_capacity(8);
        let mut silhouette_ok = true;
        for &(deg, sin_a, cos_a) in &azimuth_basis {
            // Camera sits at azimuth direction `(sin_a, 0, cos_a)` looking toward origin.
            let view_x = sin_a;
            let view_z = cos_a;

            let mut min_u = f64::INFINITY;
            let mut max_u = f64::NEG_INFINITY;
            let mut min_v = f64::INFINITY;
            let mut max_v = f64::NEG_INFINITY;

            for v in &pose.deformed_vertices_um {
                let x = v[0] as f64;
                let y = v[1] as f64;
                let z = v[2] as f64;
                // Camera horizontal axis = `(cos_a, 0, -sin_a)`, vertical axis = `+Y`.
                let u = x * cos_a - z * sin_a;
                if u < min_u {
                    min_u = u;
                }
                if u > max_u {
                    max_u = u;
                }
                if y < min_v {
                    min_v = y;
                }
                if y > max_v {
                    max_v = y;
                }
            }

            let silhouette_width_um = if min_u.is_finite() && max_u.is_finite() {
                DetMath::round_f64((max_u - min_u).max(0.0)) as i64
            } else {
                0
            };
            let silhouette_height_um = if min_v.is_finite() && max_v.is_finite() {
                DetMath::round_f64((max_v - min_v).max(0.0)) as i64
            } else {
                0
            };
            if silhouette_width_um <= 0 || silhouette_height_um <= 0 {
                silhouette_ok = false;
            }

            let mut front_facing_triangles = 0_u32;
            let mut visible_max_stretch = 1_000_u32;
            for &(normal, tri_stretch) in &tri_metrics {
                let dot = normal[0] * view_x + normal[2] * view_z;
                if dot > 0.0 {
                    front_facing_triangles += 1;
                    if tri_stretch > visible_max_stretch {
                        visible_max_stretch = tri_stretch;
                    }
                }
            }

            azimuth_checks.push(AzimuthAngleCheck {
                azimuth_deg: deg,
                front_facing_triangles,
                visible_max_edge_stretch_permille: visible_max_stretch,
                silhouette_width_um,
                silhouette_height_um,
            });
        }

        if pose_max_stretch > global_max_stretch {
            global_max_stretch = pose_max_stretch;
        }
        if pose_min_compression < global_min_compression {
            global_min_compression = pose_min_compression;
        }
        global_degenerate = global_degenerate.saturating_add(pose_degenerate);

        let pose_passed = pose_max_stretch <= config.max_edge_stretch_permille
            && pose_min_compression >= config.min_edge_compression_permille
            && pose_degenerate == 0
            && silhouette_ok;

        if pose_max_stretch > config.max_edge_stretch_permille {
            failures.push(format!(
                "pose '{}' edge stretch {} permille exceeds limit {} permille (skinning tearing)",
                pose.pose_name, pose_max_stretch, config.max_edge_stretch_permille
            ));
        }
        if pose_min_compression < config.min_edge_compression_permille {
            failures.push(format!(
                "pose '{}' edge compression {} permille below limit {} permille (candy-wrapper collapse)",
                pose.pose_name, pose_min_compression, config.min_edge_compression_permille
            ));
        }
        if pose_degenerate > 0 {
            failures.push(format!(
                "pose '{}' produced {} degenerate/collapsed triangle(s)",
                pose.pose_name, pose_degenerate
            ));
        }
        if !silhouette_ok {
            failures.push(format!(
                "pose '{}' collapsed to zero silhouette on at least one of the 8 azimuth angles",
                pose.pose_name
            ));
        }

        pose_reports.push(PoseDeformationSummary {
            pose_name: pose.pose_name.clone(),
            passed: pose_passed,
            max_edge_stretch_permille: pose_max_stretch,
            min_edge_compression_permille: pose_min_compression,
            degenerate_triangle_count: pose_degenerate,
            azimuth_checks,
        });
    }

    let poses_evaluated = pose_reports.len() as u32;
    let passed = poses_evaluated > 0
        && bone_weights_valid
        && failures.is_empty()
        && pose_reports.iter().all(|p| p.passed);

    ExtremePoseDeformationReport {
        passed,
        poses_evaluated,
        azimuth_angles_evaluated: STUDIO_QC_AZIMUTH_ANGLES_DEG.len() as u32,
        bone_weights_valid,
        max_edge_stretch_permille: global_max_stretch,
        min_edge_compression_permille: global_min_compression,
        degenerate_triangle_count: global_degenerate,
        pose_reports,
        failures,
    }
}

#[inline]
fn edge_len_um_f64(a: [i64; 3], b: [i64; 3]) -> f64 {
    let dx = (i128::from(b[0]) - i128::from(a[0])) as f64;
    let dy = (i128::from(b[1]) - i128::from(a[1])) as f64;
    let dz = (i128::from(b[2]) - i128::from(a[2])) as f64;
    DetMath::sqrt_f64(dx * dx + dy * dy + dz * dz)
}

#[inline]
fn triangle_cross_f64(a: [i64; 3], b: [i64; 3], c: [i64; 3]) -> [f64; 3] {
    let abx = (i128::from(b[0]) - i128::from(a[0])) as f64;
    let aby = (i128::from(b[1]) - i128::from(a[1])) as f64;
    let abz = (i128::from(b[2]) - i128::from(a[2])) as f64;
    let acx = (i128::from(c[0]) - i128::from(a[0])) as f64;
    let acy = (i128::from(c[1]) - i128::from(a[1])) as f64;
    let acz = (i128::from(c[2]) - i128::from(a[2])) as f64;
    [
        aby * acz - abz * acy,
        abz * acx - abx * acz,
        abx * acy - aby * acx,
    ]
}

// ============================================================================
// Stage 3: De-Lighted Albedo, OpenPBR Style Bible & 3-Lighting Turntable
// ============================================================================

fn evaluate_stage3_turntable_pbr(
    spec: &AssetSpecDocument,
    probe: &StudioAssetMeshProbe,
    config: &StudioQcConfig,
) -> TurntableGrazingPbrReport {
    let mut failures = Vec::new();
    let texels_sampled = probe.pbr_samples.len() as u32;

    if !spec.style_bible.require_delighted_albedo {
        failures.push("StyleBibleProfile.require_delighted_albedo must be true".to_owned());
    }

    if probe.pbr_samples.is_empty() {
        failures.push("probe supplied 0 OpenPBR texel samples".to_owned());
        return TurntableGrazingPbrReport {
            passed: false,
            texels_sampled: 0,
            min_albedo_luma_permille: 0,
            max_albedo_luma_permille: 0,
            mean_albedo_luma_permille: 0,
            baked_shadow_texel_count: 0,
            clipped_highlight_texel_count: 0,
            min_roughness_permille: 0,
            max_roughness_permille: 0,
            roughness_violation_count: 0,
            min_metallic_permille: 0,
            max_metallic_permille: 0,
            metallic_violation_count: 0,
            lighting_evals: Vec::new(),
            failures,
        };
    }

    let (r_min_allowed, r_max_allowed) = spec.style_bible.roughness_range_permille;
    let (m_min_allowed, m_max_allowed) = spec.style_bible.metallic_range_permille;

    let mut min_luma = u16::MAX;
    let mut max_luma = 0_u16;
    let mut sum_luma = 0_u64;
    let mut baked_shadow_texel_count = 0_u32;
    let mut clipped_highlight_texel_count = 0_u32;

    let mut min_roughness = u16::MAX;
    let mut max_roughness = 0_u16;
    let mut roughness_violation_count = 0_u32;

    let mut min_metallic = u16::MAX;
    let mut max_metallic = 0_u16;
    let mut metallic_violation_count = 0_u32;

    for sample in &probe.pbr_samples {
        let luma = sample.luma_permille();
        if luma < min_luma {
            min_luma = luma;
        }
        if luma > max_luma {
            max_luma = luma;
        }
        sum_luma += u64::from(luma);

        if luma < config.min_albedo_luma_permille {
            baked_shadow_texel_count += 1;
        }
        if luma > config.max_albedo_luma_permille {
            clipped_highlight_texel_count += 1;
        }

        let rough = sample.roughness_permille;
        if rough < min_roughness {
            min_roughness = rough;
        }
        if rough > max_roughness {
            max_roughness = rough;
        }
        if rough < r_min_allowed || rough > r_max_allowed || rough > 1_000 {
            roughness_violation_count += 1;
        }

        let metal = sample.metallic_permille;
        if metal < min_metallic {
            min_metallic = metal;
        }
        if metal > max_metallic {
            max_metallic = metal;
        }
        if metal < m_min_allowed || metal > m_max_allowed || metal > 1_000 {
            metallic_violation_count += 1;
        }
    }

    let mean_albedo_luma_permille =
        ((sum_luma + u64::from(texels_sampled / 2)) / u64::from(texels_sampled)) as u16;

    let outlier_permille = |count: u32| -> u16 {
        ((u64::from(count) * 1_000_u64) / u64::from(texels_sampled)).min(1_000) as u16
    };

    if baked_shadow_texel_count > 0 {
        failures.push(format!(
            "detected {baked_shadow_texel_count} baked-shadow albedo texel(s) below min_luma={} permille (min observed={min_luma})",
            config.min_albedo_luma_permille
        ));
    }
    if clipped_highlight_texel_count > 0 {
        failures.push(format!(
            "detected {clipped_highlight_texel_count} clipped-highlight albedo texel(s) above max_luma={} permille (max observed={max_luma})",
            config.max_albedo_luma_permille
        ));
    }
    if roughness_violation_count > 0
        && (config.max_pbr_outlier_permille == 0
            || outlier_permille(roughness_violation_count) > config.max_pbr_outlier_permille)
    {
        failures.push(format!(
            "{roughness_violation_count} texel(s) violate StyleBible roughness [{r_min_allowed}, {r_max_allowed}] (observed [{min_roughness}, {max_roughness}])"
        ));
    }
    if metallic_violation_count > 0
        && (config.max_pbr_outlier_permille == 0
            || outlier_permille(metallic_violation_count) > config.max_pbr_outlier_permille)
    {
        failures.push(format!(
            "{metallic_violation_count} texel(s) violate StyleBible metallic [{m_min_allowed}, {m_max_allowed}] (observed [{min_metallic}, {max_metallic}])"
        ));
    }

    // Evaluate deterministic 3-lighting grazing-angle turntable shading telemetry.
    let lighting_evals: Vec<LightingTurntableEval> = TurntableLightingEnv::ALL
        .iter()
        .map(|&env| evaluate_lighting_environment(env, probe))
        .collect();

    let passed = failures.is_empty();

    TurntableGrazingPbrReport {
        passed,
        texels_sampled,
        min_albedo_luma_permille: min_luma,
        max_albedo_luma_permille: max_luma,
        mean_albedo_luma_permille,
        baked_shadow_texel_count,
        clipped_highlight_texel_count,
        min_roughness_permille: min_roughness,
        max_roughness_permille: max_roughness,
        roughness_violation_count,
        min_metallic_permille: min_metallic,
        max_metallic_permille: max_metallic,
        metallic_violation_count,
        lighting_evals,
        failures,
    }
}

fn evaluate_lighting_environment(
    env: TurntableLightingEnv,
    probe: &StudioAssetMeshProbe,
) -> LightingTurntableEval {
    let az_deg = env.turntable_azimuth_deg();
    let el_deg = env.turntable_elevation_deg();
    let (sin_az, cos_az) =
        DetMath::sin_cos_f64((f64::from(az_deg) * core::f64::consts::PI) / 180.0);
    let (sin_el, cos_el) =
        DetMath::sin_cos_f64((f64::from(el_deg) * core::f64::consts::PI) / 180.0);

    let mut sum_luma = 0_u64;
    let mut max_fresnel = 0_u16;
    let mut clipped_count = 0_u64;
    let mut shaded_count = 0_u64;

    for (tri_idx, &[a, b, c]) in probe.triangles.iter().enumerate() {
        if (a as usize) >= probe.vertices_um.len()
            || (b as usize) >= probe.vertices_um.len()
            || (c as usize) >= probe.vertices_um.len()
        {
            continue;
        }
        let va = rotate_to_camera(probe.vertices_um[a as usize], sin_az, cos_az, sin_el, cos_el);
        let vb = rotate_to_camera(probe.vertices_um[b as usize], sin_az, cos_az, sin_el, cos_el);
        let vc = rotate_to_camera(probe.vertices_um[c as usize], sin_az, cos_az, sin_el, cos_el);

        let normal = normalize_vec3_f32(cross_vec3_f32(sub_vec3_f32(vb, va), sub_vec3_f32(vc, va)));
        let n_facing = if normal[2] < 0.0 {
            [-normal[0], -normal[1], -normal[2]]
        } else {
            normal
        };
        let sample = probe.pbr_samples[tri_idx % probe.pbr_samples.len()];
        let (rgb, fresnel_pm, is_clipped) = shade_openpbr_turntable(n_facing, sample, env);
        let shaded_sample = PbrTexelSample {
            albedo_rgb: rgb,
            roughness_permille: sample.roughness_permille,
            metallic_permille: sample.metallic_permille,
        };
        sum_luma += u64::from(shaded_sample.luma_permille());
        if fresnel_pm > max_fresnel {
            max_fresnel = fresnel_pm;
        }
        if is_clipped {
            clipped_count += 1;
        }
        shaded_count += 1;
    }

    let mean_shaded_luma_permille = (sum_luma + shaded_count / 2)
        .checked_div(shaded_count)
        .unwrap_or(0) as u16;
    let clipped_white_triangle_permille = (clipped_count * 1_000)
        .checked_div(shaded_count)
        .unwrap_or(0)
        .min(1_000) as u16;

    LightingTurntableEval {
        environment: env,
        turntable_azimuth_deg: az_deg,
        mean_shaded_luma_permille,
        grazing_fresnel_peak_permille: max_fresnel,
        clipped_white_triangle_permille,
    }
}

/// Deterministic OpenPBR-inspired Lambert + Schlick Fresnel + grazing rim shading for turntable QC.
///
/// Returns `(srgb_rgb, fresnel_response_permille, raw_radiance_clipped)`.
fn shade_openpbr_turntable(
    normal_cam: [f32; 3],
    sample: PbrTexelSample,
    env: TurntableLightingEnv,
) -> ([u8; 3], u16, bool) {
    let albedo = [
        f32::from(sample.albedo_rgb[0]) / 255.0,
        f32::from(sample.albedo_rgb[1]) / 255.0,
        f32::from(sample.albedo_rgb[2]) / 255.0,
    ];
    let roughness = (f32::from(sample.roughness_permille) / 1_000.0).clamp(0.04, 1.0);
    let metallic = (f32::from(sample.metallic_permille) / 1_000.0).clamp(0.0, 1.0);

    // Orthographic camera views along -Z_cam -> view vector toward eye is (0, 0, +1).
    let ndotv = normal_cam[2].clamp(0.0, 1.0);
    let one_minus_nv = 1.0 - ndotv;
    let f5 = one_minus_nv * one_minus_nv * one_minus_nv * one_minus_nv * one_minus_nv;

    let f0 = [
        0.04 * (1.0 - metallic) + albedo[0] * metallic,
        0.04 * (1.0 - metallic) + albedo[1] * metallic,
        0.04 * (1.0 - metallic) + albedo[2] * metallic,
    ];
    let fresnel = [
        f0[0] + (1.0 - f0[0]) * f5,
        f0[1] + (1.0 - f0[1]) * f5,
        f0[2] + (1.0 - f0[2]) * f5,
    ];
    let fresnel_avg = (fresnel[0] + fresnel[1] + fresnel[2]) / 3.0;
    let fresnel_pm = DetMath::round_f32((fresnel_avg * 1_000.0).clamp(0.0, 1_000.0)) as u16;

    // Specular lobe sharpness derived deterministically from OpenPBR roughness.
    let alpha = roughness * roughness;
    let spec_exp = ((2.0 / alpha.max(0.003)) - 2.0).clamp(2.0, 64.0);
    let spec_norm = (spec_exp + 2.0) / 12.0;

    // Lighting rig parameters: (key_dir, key_color, rim_dir, rim_color, ambient_color)
    let (key_dir, key_col, rim_dir, rim_col, ambient_col) = match env {
        TurntableLightingEnv::OvercastNeutral => (
            normalize_vec3_f32([-0.25, 0.90, 0.36]),
            [0.82_f32, 0.84, 0.86],
            normalize_vec3_f32([0.65, 0.35, -0.15]),
            [0.24_f32, 0.25, 0.26],
            [0.34_f32, 0.35, 0.37],
        ),
        TurntableLightingEnv::TwilightRim => (
            normalize_vec3_f32([-0.55, 0.48, 0.68]),
            [0.44_f32, 0.56, 0.84],
            normalize_vec3_f32([0.86, 0.24, -0.45]),
            [1.35_f32, 0.78, 0.38],
            [0.11_f32, 0.13, 0.22],
        ),
        TurntableLightingEnv::HarshNoonGrazing => (
            normalize_vec3_f32([0.32, 0.88, 0.35]),
            [1.26_f32, 1.20, 1.08],
            normalize_vec3_f32([-0.82, -0.20, 0.54]),
            [0.36_f32, 0.30, 0.22],
            [0.18_f32, 0.20, 0.25],
        ),
    };

    let kd = 1.0 - metallic;
    let ndotl_key = dot_vec3_f32(normal_cam, key_dir).max(0.0);
    let half_key = normalize_vec3_f32([key_dir[0], key_dir[1], key_dir[2] + 1.0]);
    let ndoth_key = dot_vec3_f32(normal_cam, half_key).max(0.0);
    let spec_key = DetMath::pow_f32(ndoth_key, spec_exp) * spec_norm * ndotl_key;

    let ndotl_rim = dot_vec3_f32(normal_cam, rim_dir).max(0.0);
    // Grazing Fresnel rim boost catches glancing-angle silhouettes and roughness transitions.
    let grazing_rim = one_minus_nv * one_minus_nv * (1.0 - 0.5 * roughness);

    let mut raw = [0.0_f32; 3];
    for c in 0..3 {
        let diff_key = kd * albedo[c] * key_col[c] * ndotl_key;
        let spec_term = fresnel[c] * key_col[c] * spec_key;
        let rim_term = (kd * albedo[c] * ndotl_rim + fresnel[c] * grazing_rim) * rim_col[c];
        let amb_term = (kd * albedo[c] + 0.25 * fresnel[c]) * ambient_col[c];
        raw[c] = DetMath::canonicalize_f32(diff_key + spec_term + rim_term + amb_term);
    }

    let is_clipped = raw[0] > 1.8 || raw[1] > 1.8 || raw[2] > 1.8;

    // Soft shoulder tone-mapping into [0..=255].
    let mut rgb = [0_u8; 3];
    for c in 0..3 {
        let mapped = (raw[c] / (1.0 + 0.35 * raw[c])).clamp(0.0, 1.0);
        rgb[c] = DetMath::round_f32(mapped * 255.0).clamp(0.0, 255.0) as u8;
    }

    (rgb, fresnel_pm, is_clipped)
}

// ============================================================================
// Diagnostic 3-Lighting Turntable Strip Rasterizer (RgbaCanvas)
// ============================================================================

fn render_turntable_strip(
    spec: &AssetSpecDocument,
    probe: &StudioAssetMeshProbe,
    stage1: &MetricCollisionContractReport,
    stage3: &TurntableGrazingPbrReport,
    overall_passed: bool,
    config: &StudioQcConfig,
) -> RgbaCanvas {
    let pw = config.turntable_panel_width;
    let ph = config.turntable_panel_height;
    let total_w = pw.saturating_mul(3);
    let mut strip = RgbaCanvas::new(total_w, ph, Rgba8::rgb(14, 18, 26));

    let aabb = stage1.actual_bounds_um;
    let center_um = [
        (i128::from(aabb.min_um[0]) + i128::from(aabb.max_um[0])) / 2,
        (i128::from(aabb.min_um[1]) + i128::from(aabb.max_um[1])) / 2,
        (i128::from(aabb.min_um[2]) + i128::from(aabb.max_um[2])) / 2,
    ];
    let size = aabb.size_um();
    let diag_um = DetMath::sqrt_f64(
        (size[0] as f64) * (size[0] as f64)
            + (size[1] as f64) * (size[1] as f64)
            + (size[2] as f64) * (size[2] as f64),
    )
    .max(1.0);

    for (panel_idx, &env) in TurntableLightingEnv::ALL.iter().enumerate() {
        let panel = render_single_turntable_panel(
            spec,
            probe,
            stage3,
            overall_passed,
            env,
            center_um,
            diag_um,
            pw,
            ph,
        );
        strip.blit(&panel, (panel_idx as i32) * (pw as i32), 0);
        if panel_idx > 0 {
            let sep_x = (panel_idx as i32) * (pw as i32);
            strip.draw_line_thick(sep_x, 0, sep_x, (ph as i32) - 1, 2, Rgba8::rgb(52, 68, 94));
        }
    }

    strip
}

#[allow(clippy::too_many_arguments)]
fn render_single_turntable_panel(
    spec: &AssetSpecDocument,
    probe: &StudioAssetMeshProbe,
    stage3: &TurntableGrazingPbrReport,
    overall_passed: bool,
    env: TurntableLightingEnv,
    center_um: [i128; 3],
    diag_um: f64,
    width: u32,
    height: u32,
) -> RgbaCanvas {
    let mut canvas = RgbaCanvas::new(width, height, Rgba8::rgb(18, 22, 32));
    let title_h = 24_i32;
    let footer_h = 34_i32;

    // 1. Studio backdrop vertical gradient per lighting environment.
    let (top_col, bot_col) = match env {
        TurntableLightingEnv::OvercastNeutral => ([48_i32, 54, 64], [28_i32, 33, 40]),
        TurntableLightingEnv::TwilightRim => ([14_i32, 18, 36], [34_i32, 24, 46]),
        TurntableLightingEnv::HarshNoonGrazing => ([58_i32, 66, 78], [34_i32, 38, 44]),
    };
    let h_denom = (height.saturating_sub(1)).max(1) as i32;
    for y in title_h..(height as i32 - footer_h) {
        let r = (top_col[0] * (h_denom - y) + bot_col[0] * y) / h_denom;
        let g = (top_col[1] * (h_denom - y) + bot_col[1] * y) / h_denom;
        let b = (top_col[2] * (h_denom - y) + bot_col[2] * y) / h_denom;
        canvas.fill_rect(0, y, width as i32, 1, Rgba8::rgb(r as u8, g as u8, b as u8));
    }

    // 2. Turntable pedestal disc cue in lower viewport.
    let view_top = title_h + 6;
    let view_bot = (height as i32 - footer_h - 6).max(view_top + 16);
    let view_w = (width as i32 - 20).max(16) as f32;
    let view_h = (view_bot - view_top) as f32;
    let cx = (width as f32) * 0.5;
    let cy = (view_top as f32) + view_h * 0.52;
    let ped_y = (view_bot - 12).min((height as i32) - footer_h - 8);
    let ped_rx = ((width as i32) * 32) / 100;
    canvas.draw_line(
        (cx as i32) - ped_rx,
        ped_y,
        (cx as i32) + ped_rx,
        ped_y,
        Rgba8::rgba(130, 152, 186, 120),
    );
    canvas.draw_line(
        cx as i32,
        ped_y - 6,
        cx as i32,
        ped_y + 6,
        Rgba8::rgba(130, 152, 186, 100),
    );

    // 3. Z-buffered software triangle rasterizer.
    let az_deg = env.turntable_azimuth_deg();
    let el_deg = env.turntable_elevation_deg();
    let (sin_az, cos_az) =
        DetMath::sin_cos_f64((f64::from(az_deg) * core::f64::consts::PI) / 180.0);
    let (sin_el, cos_el) =
        DetMath::sin_cos_f64((f64::from(el_deg) * core::f64::consts::PI) / 180.0);
    let scale = (view_w.min(view_h) * 0.84) / (diag_um as f32);

    let project_pt = |pt_um: [i64; 3]| -> [f32; 3] {
        let rel = [
            (i128::from(pt_um[0]) - center_um[0]) as f64,
            (i128::from(pt_um[1]) - center_um[1]) as f64,
            (i128::from(pt_um[2]) - center_um[2]) as f64,
        ];
        let cam = rotate_f64_to_camera(rel, sin_az, cos_az, sin_el, cos_el);
        [cx + cam[0] * scale, cy - cam[1] * scale, cam[2] * scale]
    };

    let projected_verts: Vec<[f32; 3]> = probe.vertices_um.iter().map(|&v| project_pt(v)).collect();
    let mut zbuf = vec![f32::NEG_INFINITY; (width as usize).saturating_mul(height as usize)];

    let default_sample = PbrTexelSample {
        albedo_rgb: [150, 150, 150],
        roughness_permille: 500,
        metallic_permille: 0,
    };

    for (tri_idx, &[ia, ib, ic]) in probe.triangles.iter().enumerate() {
        if (ia as usize) >= projected_verts.len()
            || (ib as usize) >= projected_verts.len()
            || (ic as usize) >= projected_verts.len()
        {
            continue;
        }
        let p0 = projected_verts[ia as usize];
        let p1 = projected_verts[ib as usize];
        let p2 = projected_verts[ic as usize];

        let va = rotate_to_camera(probe.vertices_um[ia as usize], sin_az, cos_az, sin_el, cos_el);
        let vb = rotate_to_camera(probe.vertices_um[ib as usize], sin_az, cos_az, sin_el, cos_el);
        let vc = rotate_to_camera(probe.vertices_um[ic as usize], sin_az, cos_az, sin_el, cos_el);
        let normal = normalize_vec3_f32(cross_vec3_f32(sub_vec3_f32(vb, va), sub_vec3_f32(vc, va)));
        let n_facing = if normal[2] < 0.0 {
            [-normal[0], -normal[1], -normal[2]]
        } else {
            normal
        };

        let sample = if probe.pbr_samples.is_empty() {
            default_sample
        } else {
            probe.pbr_samples[tri_idx % probe.pbr_samples.len()]
        };
        let (rgb, _, _) = shade_openpbr_turntable(n_facing, sample, env);
        let color = Rgba8::rgb(rgb[0], rgb[1], rgb[2]);
        rasterize_triangle_zbuf(&mut canvas, &mut zbuf, p0, p1, p2, view_top, view_bot, color);
    }

    // 4. Overlay SemanticSocket anchor markers in bright cyan.
    for socket in spec.sockets.values() {
        let sp = project_pt(socket.local_offset_um);
        let sx = DetMath::round_f32(sp[0]) as i32;
        let sy = DetMath::round_f32(sp[1]) as i32;
        if sy >= view_top && sy <= view_bot {
            canvas.fill_circle(sx, sy, 3, Rgba8::rgb(46, 226, 240));
            canvas.stroke_circle(sx, sy, 4, Rgba8::rgb(12, 24, 34));
        }
    }

    // 5. Title bar + PASS/FAIL badge pill.
    canvas.fill_rect(0, 0, width as i32, title_h, Rgba8::rgb(22, 30, 44));
    canvas.draw_line(0, title_h - 1, width as i32 - 1, title_h - 1, Rgba8::rgb(58, 78, 108));
    let title = format!("{} {}d", env.panel_title(), az_deg);
    canvas.draw_text(6, 8, &title, 1, Rgba8::rgb(232, 240, 250));

    let badge_label = if overall_passed { "PASS" } else { "FAIL" };
    let (bw, bh) = RgbaCanvas::measure_badge_pill(badge_label, 1);
    let badge_rect = PixelRect::new((width as i32) - bw - 5, 5, bw, bh);
    let (bg, border) = if overall_passed {
        (Rgba8::rgb(34, 134, 78), Rgba8::rgb(104, 224, 152))
    } else {
        (Rgba8::rgb(186, 42, 54), Rgba8::rgb(252, 128, 136))
    };
    canvas.draw_badge_pill(badge_rect, badge_label, 1, bg, border, Rgba8::rgb(255, 255, 255));

    // 6. Footer bar with OpenPBR telemetry & micro-surface tier.
    let fy = (height as i32) - footer_h;
    canvas.fill_rect(0, fy, width as i32, footer_h, Rgba8::rgb(18, 24, 36));
    canvas.draw_line(0, fy, width as i32 - 1, fy, Rgba8::rgb(52, 70, 96));
    let tier_tag = match spec.style_bible.microsurface_tier {
        MicroSurfaceTier::CloseUp10Cm8K => "8K 10cm",
        MicroSurfaceTier::MidRange4K => "4K MID",
        MicroSurfaceTier::Vista2K => "2K VISTA",
    };
    let line1 = format!("{} | {}", spec.asset_id, tier_tag);
    let line2 = format!(
        "LUMA:{}-{} RGH:{}-{}",
        stage3.min_albedo_luma_permille,
        stage3.max_albedo_luma_permille,
        stage3.min_roughness_permille,
        stage3.max_roughness_permille,
    );
    canvas.draw_text(6, fy + 6, &line1, 1, Rgba8::rgb(198, 214, 236));
    canvas.draw_text(6, fy + 19, &line2, 1, Rgba8::rgb(148, 174, 208));

    canvas
}

#[allow(clippy::too_many_arguments)]
fn rasterize_triangle_zbuf(
    canvas: &mut RgbaCanvas,
    zbuf: &mut [f32],
    p0: [f32; 3],
    p1: [f32; 3],
    p2: [f32; 3],
    clip_top: i32,
    clip_bot: i32,
    color: Rgba8,
) {
    let area = edge_fn_2d(p0, p1, p2);
    if area.abs() < 1e-4 {
        return;
    }
    let inv_area = 1.0 / area;

    let min_x = (DetMath::floor_f64(f64::from(p0[0].min(p1[0]).min(p2[0]))) as i32).max(0);
    let max_x = (DetMath::ceil_f64(f64::from(p0[0].max(p1[0]).max(p2[0]))) as i32)
        .min((canvas.width as i32) - 1);
    let min_y = (DetMath::floor_f64(f64::from(p0[1].min(p1[1]).min(p2[1]))) as i32).max(clip_top);
    let max_y = (DetMath::ceil_f64(f64::from(p0[1].max(p1[1]).max(p2[1]))) as i32)
        .min(clip_bot)
        .min((canvas.height as i32) - 1);

    if min_x > max_x || min_y > max_y {
        return;
    }

    let w_usize = canvas.width as usize;
    for py in min_y..=max_y {
        let fy = (py as f32) + 0.5;
        for px in min_x..=max_x {
            let fx = (px as f32) + 0.5;
            let pt = [fx, fy, 0.0];
            let w0 = edge_fn_2d(p1, p2, pt) * inv_area;
            let w1 = edge_fn_2d(p2, p0, pt) * inv_area;
            let w2 = edge_fn_2d(p0, p1, pt) * inv_area;
            if w0 >= -1e-4 && w1 >= -1e-4 && w2 >= -1e-4 {
                let z = w0 * p0[2] + w1 * p1[2] + w2 * p2[2];
                let idx = (py as usize) * w_usize + (px as usize);
                if z > zbuf[idx] {
                    zbuf[idx] = z;
                    canvas.blend_pixel(px, py, color);
                }
            }
        }
    }
}

#[inline]
fn edge_fn_2d(a: [f32; 3], b: [f32; 3], p: [f32; 3]) -> f32 {
    (p[0] - a[0]) * (b[1] - a[1]) - (p[1] - a[1]) * (b[0] - a[0])
}

#[inline]
fn rotate_to_camera(
    pt_um: [i64; 3],
    sin_az: f64,
    cos_az: f64,
    sin_el: f64,
    cos_el: f64,
) -> [f32; 3] {
    rotate_f64_to_camera(
        [pt_um[0] as f64, pt_um[1] as f64, pt_um[2] as f64],
        sin_az,
        cos_az,
        sin_el,
        cos_el,
    )
}

#[inline]
fn rotate_f64_to_camera(
    pt: [f64; 3],
    sin_az: f64,
    cos_az: f64,
    sin_el: f64,
    cos_el: f64,
) -> [f32; 3] {
    // Orbit camera at azimuth `az` and elevation `el` looking toward origin:
    // x_cam = x * cos_az - z * sin_az
    // z_yaw = x * sin_az + z * cos_az
    // y_cam = y * cos_el - z_yaw * sin_el
    // z_cam = y * sin_el + z_yaw * cos_el
    let x_cam = pt[0] * cos_az - pt[2] * sin_az;
    let z_yaw = pt[0] * sin_az + pt[2] * cos_az;
    let y_cam = pt[1] * cos_el - z_yaw * sin_el;
    let z_cam = pt[1] * sin_el + z_yaw * cos_el;
    [
        DetMath::canonicalize_f32(x_cam as f32),
        DetMath::canonicalize_f32(y_cam as f32),
        DetMath::canonicalize_f32(z_cam as f32),
    ]
}

#[inline]
fn sub_vec3_f32(a: [f32; 3], b: [f32; 3]) -> [f32; 3] {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}

#[inline]
fn cross_vec3_f32(a: [f32; 3], b: [f32; 3]) -> [f32; 3] {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}

#[inline]
fn dot_vec3_f32(a: [f32; 3], b: [f32; 3]) -> f32 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

#[inline]
fn normalize_vec3_f32(v: [f32; 3]) -> [f32; 3] {
    let len = DetMath::sqrt_f32(v[0] * v[0] + v[1] * v[1] + v[2] * v[2]);
    if len <= 1e-12 {
        [0.0, 0.0, 1.0]
    } else {
        [
            DetMath::canonicalize_f32(v[0] / len),
            DetMath::canonicalize_f32(v[1] / len),
            DetMath::canonicalize_f32(v[2] / len),
        ]
    }
}

// ============================================================================
// Deterministic BLAKE3 Report Digest (Path-Independent)
// ============================================================================

fn compute_report_blake3(
    spec: &AssetSpecDocument,
    passed: bool,
    stage1: &MetricCollisionContractReport,
    stage2: &ExtremePoseDeformationReport,
    stage3: &TurntableGrazingPbrReport,
) -> String {
    let mut hasher = blake3::Hasher::new();
    hasher.update(b"NOMOS_STUDIO_QC_REPORT_V1");
    hash_str(&mut hasher, &spec.compute_blake3());
    hasher.update(&[u8::from(passed)]);

    // Stage 1
    hasher.update(&[u8::from(stage1.passed), u8::from(stage1.spec_valid)]);
    for v in stage1.actual_bounds_um.min_um {
        hasher.update(&v.to_le_bytes());
    }
    for v in stage1.actual_bounds_um.max_um {
        hasher.update(&v.to_le_bytes());
    }
    hasher.update(&stage1.max_bounds_deviation_um.to_le_bytes());
    hasher.update(&stage1.vertex_count.to_le_bytes());
    hasher.update(&stage1.triangle_count.to_le_bytes());
    hasher.update(&stage1.unique_edge_count.to_le_bytes());
    hasher.update(&stage1.boundary_edge_count.to_le_bytes());
    hasher.update(&stage1.non_manifold_edge_count.to_le_bytes());
    hasher.update(&stage1.inconsistent_winding_edge_count.to_le_bytes());
    hasher.update(&[u8::from(stage1.is_watertight), u8::from(stage1.walkway_clearance_ok)]);
    hasher.update(&stage1.observed_walkway_clearance_um.to_le_bytes());
    hasher.update(&(stage1.out_of_hull_sockets.len() as u64).to_le_bytes());
    for s in &stage1.out_of_hull_sockets {
        hash_str(&mut hasher, s);
    }

    // Stage 2
    hasher.update(&[u8::from(stage2.passed), u8::from(stage2.bone_weights_valid)]);
    hasher.update(&stage2.poses_evaluated.to_le_bytes());
    hasher.update(&stage2.azimuth_angles_evaluated.to_le_bytes());
    hasher.update(&stage2.max_edge_stretch_permille.to_le_bytes());
    hasher.update(&stage2.min_edge_compression_permille.to_le_bytes());
    hasher.update(&stage2.degenerate_triangle_count.to_le_bytes());
    for pr in &stage2.pose_reports {
        hash_str(&mut hasher, &pr.pose_name);
        hasher.update(&[u8::from(pr.passed)]);
        hasher.update(&pr.max_edge_stretch_permille.to_le_bytes());
        hasher.update(&pr.min_edge_compression_permille.to_le_bytes());
        hasher.update(&pr.degenerate_triangle_count.to_le_bytes());
        for az in &pr.azimuth_checks {
            hasher.update(&az.azimuth_deg.to_le_bytes());
            hasher.update(&az.front_facing_triangles.to_le_bytes());
            hasher.update(&az.visible_max_edge_stretch_permille.to_le_bytes());
            hasher.update(&az.silhouette_width_um.to_le_bytes());
            hasher.update(&az.silhouette_height_um.to_le_bytes());
        }
    }

    // Stage 3
    hasher.update(&[u8::from(stage3.passed)]);
    hasher.update(&stage3.texels_sampled.to_le_bytes());
    hasher.update(&stage3.min_albedo_luma_permille.to_le_bytes());
    hasher.update(&stage3.max_albedo_luma_permille.to_le_bytes());
    hasher.update(&stage3.mean_albedo_luma_permille.to_le_bytes());
    hasher.update(&stage3.baked_shadow_texel_count.to_le_bytes());
    hasher.update(&stage3.clipped_highlight_texel_count.to_le_bytes());
    hasher.update(&stage3.min_roughness_permille.to_le_bytes());
    hasher.update(&stage3.max_roughness_permille.to_le_bytes());
    hasher.update(&stage3.roughness_violation_count.to_le_bytes());
    hasher.update(&stage3.min_metallic_permille.to_le_bytes());
    hasher.update(&stage3.max_metallic_permille.to_le_bytes());
    hasher.update(&stage3.metallic_violation_count.to_le_bytes());
    for le in &stage3.lighting_evals {
        hash_str(&mut hasher, le.environment.panel_title());
        hasher.update(&le.turntable_azimuth_deg.to_le_bytes());
        hasher.update(&le.mean_shaded_luma_permille.to_le_bytes());
        hasher.update(&le.grazing_fresnel_peak_permille.to_le_bytes());
        hasher.update(&le.clipped_white_triangle_permille.to_le_bytes());
    }

    hasher.finalize().to_hex().to_string()
}

fn hash_str(hasher: &mut blake3::Hasher, s: &str) {
    hasher.update(&(s.len() as u64).to_le_bytes());
    hasher.update(s.as_bytes());
}

// ============================================================================
// Built-in 10 cm Close-Up 8K Asset Fixture (Watertight Multi-Shell Crossbow)
// ============================================================================

/// Appends a closed oriented 2-manifold rectangular extrusion along X with `segments` subdivisions.
///
/// Every undirected edge is shared by exactly 2 triangles with consistent outward CCW winding.
fn append_watertight_x_tube(
    vertices: &mut Vec<[i64; 3]>,
    triangles: &mut Vec<[u32; 3]>,
    weights: &mut Vec<VertexBoneWeights>,
    x_stations: &[i64],
    y_range: (i64, i64),
    z_range: (i64, i64),
    weight_fn: impl Fn(usize, i64) -> VertexBoneWeights,
) {
    assert!(x_stations.len() >= 2);
    let (y_min, y_max) = y_range;
    let (z_min, z_max) = z_range;
    let base = vertices.len() as u32;
    for (s_idx, &x) in x_stations.iter().enumerate() {
        let w = weight_fn(s_idx, x);
        // Ring order looking from +X toward -X: bottom-back, bottom-front, top-front, top-back.
        vertices.push([x, y_min, z_min]);
        vertices.push([x, y_min, z_max]);
        vertices.push([x, y_max, z_max]);
        vertices.push([x, y_max, z_min]);
        weights.extend_from_slice(&[w, w, w, w]);
    }

    // Side quads between adjacent stations
    for s in 0..(x_stations.len() - 1) {
        let r0 = base + (s as u32) * 4;
        let r1 = base + ((s + 1) as u32) * 4;
        for k in 0..4_u32 {
            let kn = (k + 1) % 4;
            let a = r0 + k;
            let b = r0 + kn;
            let c = r1 + kn;
            let d = r1 + k;
            triangles.push([a, c, b]);
            triangles.push([a, d, c]);
        }
    }

    // -X end cap (outward normal -X)
    triangles.push([base, base + 1, base + 2]);
    triangles.push([base, base + 2, base + 3]);

    // +X end cap (outward normal +X)
    let end = base + ((x_stations.len() - 1) as u32) * 4;
    triangles.push([end, end + 2, end + 1]);
    triangles.push([end, end + 3, end + 2]);
}

/// Builds the built-in 10 cm close-up 8K Song repeating crossbow fixture (spec + watertight probe).
fn build_builtin_closeup_crossbow_fixture() -> (AssetSpecDocument, StudioAssetMeshProbe) {
    let mut sockets = BTreeMap::new();
    sockets.insert(
        "grip_hand".to_owned(),
        SemanticSocket {
            name: "grip_hand".to_owned(),
            local_offset_um: [0, -50_000, 210_000],
            local_yaw_micro_rad: 0,
        },
    );
    sockets.insert(
        "bolt_muzzle".to_owned(),
        SemanticSocket {
            name: "bolt_muzzle".to_owned(),
            local_offset_um: [0, 20_000, -420_000],
            local_yaw_micro_rad: 0,
        },
    );
    sockets.insert(
        "sight_eye_10cm".to_owned(),
        SemanticSocket {
            name: "sight_eye_10cm".to_owned(),
            local_offset_um: [0, 110_000, 180_000],
            local_yaw_micro_rad: 0,
        },
    );

    let spec = AssetSpecDocument {
        asset_id: "repeating_crossbow_10cm_v1".to_owned(),
        prefab_uri: PrefabRef("cas://qinghe_1122/repeating_crossbow_10cm_v1".to_owned()),
        pipeline: AssetPipelineRoute::HardSurfaceBlenderGeoNodes,
        commercial_fallback: None,
        bounds_um: BoundsUm {
            min_um: [-360_000, -80_000, -420_000],
            max_um: [360_000, 120_000, 320_000],
        },
        walkway_clearance_um: 0,
        sockets,
        collider: PrefabColliderSpec::Box {
            half_extents_um: [360_000, 100_000, 370_000],
        },
        rigging: RiggingProfile::MechanicalMagicArticulate,
        joint_constraints: vec![
            JointAxisConstraint {
                joint_name: "bow_limb_left".to_owned(),
                axis: JointAxis::YawY,
                min_millidegrees: 0,
                max_millidegrees: 28_000,
            },
            JointAxisConstraint {
                joint_name: "bow_limb_right".to_owned(),
                axis: JointAxis::YawY,
                min_millidegrees: -28_000,
                max_millidegrees: 0,
            },
        ],
        audio2face_blendshapes: false,
        style_bible: StyleBibleProfile {
            microsurface_tier: MicroSurfaceTier::CloseUp10Cm8K,
            require_delighted_albedo: true,
            metallic_range_permille: (0, 900),
            roughness_range_permille: (200, 820),
        },
        default_fields: BTreeMap::new(),
    };

    let mut vertices = Vec::new();
    let mut triangles = Vec::new();
    let mut weights = Vec::new();

    // Shell 1: Main hardwood stock (`x in [-45mm, +45mm], y in [-80mm, +40mm], z in [-420mm, +320mm]`)
    append_watertight_x_tube(
        &mut vertices,
        &mut triangles,
        &mut weights,
        &[-45_000, 45_000],
        (-80_000, 40_000),
        (-420_000, 320_000),
        |_, _| VertexBoneWeights {
            bone_indices: [0, 0, 0, 0],
            weights_permille: [1_000, 0, 0, 0],
        },
    );

    // Shell 2: Articulated laminated bow prod (`x in [-360mm, +360mm], y in [-15mm, +35mm], z in [-340mm, -280mm]`)
    let prod_start = vertices.len();
    append_watertight_x_tube(
        &mut vertices,
        &mut triangles,
        &mut weights,
        &[-360_000, -200_000, -60_000, 60_000, 200_000, 360_000],
        (-15_000, 35_000),
        (-340_000, -280_000),
        |_, x| {
            if x < -60_000 {
                let t = ((-x - 60_000) * 1_000 / 300_000).clamp(0, 1_000) as u16;
                VertexBoneWeights {
                    bone_indices: [0, 1, 0, 0],
                    weights_permille: [1_000 - t, t, 0, 0],
                }
            } else if x > 60_000 {
                let t = ((x - 60_000) * 1_000 / 300_000).clamp(0, 1_000) as u16;
                VertexBoneWeights {
                    bone_indices: [0, 2, 0, 0],
                    weights_permille: [1_000 - t, t, 0, 0],
                }
            } else {
                VertexBoneWeights {
                    bone_indices: [0, 0, 0, 0],
                    weights_permille: [1_000, 0, 0, 0],
                }
            }
        },
    );
    let prod_end = vertices.len();

    // Shell 3: Upper bronze-trimmed repeating bolt magazine (`x in [-32mm, +32mm], y in [42mm, 120mm], z in [-140mm, +180mm]`)
    append_watertight_x_tube(
        &mut vertices,
        &mut triangles,
        &mut weights,
        &[-32_000, 32_000],
        (42_000, 120_000),
        (-140_000, 180_000),
        |_, _| VertexBoneWeights {
            bone_indices: [0, 0, 0, 0],
            weights_permille: [1_000, 0, 0, 0],
        },
    );

    // Build smooth extreme draw pose flexing the outer bow limbs backward (+Z) by up to 55 mm.
    let mut full_draw_verts = vertices.clone();
    for v in &mut full_draw_verts[prod_start..prod_end] {
        let ax = v[0].abs();
        if ax > 60_000 {
            let frac = (ax - 60_000) as f64 / 300_000.0;
            let bend_z = DetMath::round_f64(55_000.0 * frac * frac) as i64;
            let pullback_x = DetMath::round_f64(14_000.0 * frac * frac) as i64;
            v[2] += bend_z;
            if v[0] < 0 {
                v[0] += pullback_x;
            } else {
                v[0] -= pullback_x;
            }
        }
    }

    // De-lighted OpenPBR material samples: oiled walnut wood, aged Song bronze, blued steel.
    let pbr_samples = vec![
        PbrTexelSample {
            albedo_rgb: [118, 82, 54], // oiled walnut wood
            roughness_permille: 640,
            metallic_permille: 0,
        },
        PbrTexelSample {
            albedo_rgb: [132, 96, 62], // warm wood grain
            roughness_permille: 580,
            metallic_permille: 0,
        },
        PbrTexelSample {
            albedo_rgb: [176, 146, 88], // Song cast bronze fittings
            roughness_permille: 340,
            metallic_permille: 860,
        },
        PbrTexelSample {
            albedo_rgb: [104, 112, 122], // hand-forged blued steel trigger & latch
            roughness_permille: 280,
            metallic_permille: 880,
        },
        PbrTexelSample {
            albedo_rgb: [164, 152, 126], // laminated horn/sinew bow belly
            roughness_permille: 480,
            metallic_permille: 0,
        },
        PbrTexelSample {
            albedo_rgb: [94, 70, 52], // dark lacquered grip wrap
            roughness_permille: 720,
            metallic_permille: 0,
        },
    ];

    let probe = StudioAssetMeshProbe {
        vertices_um: vertices,
        triangles,
        bone_weights: Some(weights),
        extreme_poses: vec![ExtremePoseSnapshot {
            pose_name: "full_draw_extreme".to_owned(),
            deformed_vertices_um: full_draw_verts,
        }],
        pbr_samples,
        observed_walkway_clearance_um: 0,
    };

    (spec, probe)
}

#[cfg(test)]
mod tests {
    use std::io::Cursor;
    use std::path::PathBuf;

    use super::*;

    fn workspace_root() -> PathBuf {
        Path::new(env!("CARGO_MANIFEST_DIR")).join("../..")
    }

    #[test]
    fn proof_a_valid_closeup_10cm_asset_passes_all_3_stages_and_emits_png() {
        let out_a = workspace_root().join("target/nomos_preview/studio_qc_self_test_a");
        let out_b = workspace_root().join("target/nomos_preview/studio_qc_self_test_b");

        let report = run_builtin_studio_qc_self_test(Some(&out_a))
            .expect("builtin 10cm studio QC self-test");

        assert!(
            report.passed,
            "expected valid 10cm close-up asset to pass all 3 stages: s1={:?} s2={:?} s3={:?}",
            report.stage1_metric.failures,
            report.stage2_extreme_pose.failures,
            report.stage3_turntable_pbr.failures
        );

        // Stage 1 checks
        assert!(report.stage1_metric.passed);
        assert!(report.stage1_metric.spec_valid);
        assert!(report.stage1_metric.is_watertight);
        assert_eq!(report.stage1_metric.boundary_edge_count, 0);
        assert_eq!(report.stage1_metric.non_manifold_edge_count, 0);
        assert_eq!(report.stage1_metric.inconsistent_winding_edge_count, 0);
        assert_eq!(report.stage1_metric.max_bounds_deviation_um, 0);
        assert!(report.stage1_metric.out_of_hull_sockets.is_empty());
        assert!(report.stage1_metric.walkway_clearance_ok);

        // Stage 2 checks
        assert!(report.stage2_extreme_pose.passed);
        assert_eq!(report.stage2_extreme_pose.poses_evaluated, 1);
        assert_eq!(report.stage2_extreme_pose.azimuth_angles_evaluated, 8);
        assert!(report.stage2_extreme_pose.bone_weights_valid);
        assert_eq!(report.stage2_extreme_pose.degenerate_triangle_count, 0);
        assert!(
            report.stage2_extreme_pose.max_edge_stretch_permille <= DEFAULT_MAX_EDGE_STRETCH_PERMILLE
        );
        assert_eq!(
            report.stage2_extreme_pose.pose_reports[0].azimuth_checks.len(),
            8
        );

        // Stage 3 checks
        assert!(report.stage3_turntable_pbr.passed);
        assert_eq!(report.stage3_turntable_pbr.baked_shadow_texel_count, 0);
        assert_eq!(report.stage3_turntable_pbr.clipped_highlight_texel_count, 0);
        assert_eq!(report.stage3_turntable_pbr.roughness_violation_count, 0);
        assert_eq!(report.stage3_turntable_pbr.metallic_violation_count, 0);
        assert_eq!(report.stage3_turntable_pbr.lighting_evals.len(), 3);
        assert_eq!(
            report.stage3_turntable_pbr.lighting_evals[0].environment,
            TurntableLightingEnv::OvercastNeutral
        );
        assert_eq!(
            report.stage3_turntable_pbr.lighting_evals[1].environment,
            TurntableLightingEnv::TwilightRim
        );
        assert_eq!(
            report.stage3_turntable_pbr.lighting_evals[2].environment,
            TurntableLightingEnv::HarshNoonGrazing
        );

        // Verify emitted PNG decodes cleanly at expected 3-panel strip dimensions.
        let png_path = report
            .turntable_png_path
            .as_deref()
            .expect("turntable_png_path must be set");
        let raw_bytes = fs::read(png_path).expect("read studio_qc_turntable.png");
        assert!(raw_bytes.len() > 1024);
        assert_eq!(&raw_bytes[..8], b"\x89PNG\r\n\x1a\n");

        let decoder = png::Decoder::new(Cursor::new(&raw_bytes));
        let mut reader = decoder.read_info().expect("decode PNG header");
        assert_eq!(reader.info().width, DEFAULT_TURNTABLE_PANEL_WIDTH * 3);
        assert_eq!(reader.info().height, DEFAULT_TURNTABLE_PANEL_HEIGHT);
        let mut decoded = vec![0_u8; reader.output_buffer_size().expect("PNG buffer size")];
        let out_info = reader.next_frame(&mut decoded).expect("decode PNG frame");
        assert_eq!(out_info.width, DEFAULT_TURNTABLE_PANEL_WIDTH * 3);
        assert_eq!(out_info.height, DEFAULT_TURNTABLE_PANEL_HEIGHT);

        // Bit-exact determinism across runs and path-independent report_blake3.
        let report_b =
            run_builtin_studio_qc_self_test(Some(&out_b)).expect("second studio QC run");
        let report_headless =
            run_builtin_studio_qc_self_test(None).expect("headless no-PNG studio QC run");
        assert_eq!(report.report_blake3, report_b.report_blake3);
        assert_eq!(report.report_blake3, report_headless.report_blake3);
        assert_eq!(
            raw_bytes,
            fs::read(report_b.turntable_png_path.as_deref().unwrap()).unwrap(),
            "studio_qc_turntable.png must be bit-for-bit deterministic"
        );
    }

    #[test]
    fn proof_b_non_watertight_and_oversized_mesh_fails_stage1() {
        let gate = StudioQcGate::default();

        // Sub-case 1: Drop 1 triangle to open a hole -> fails watertight closed-manifold check.
        let (spec, mut open_probe) = build_builtin_closeup_crossbow_fixture();
        open_probe.triangles.pop();
        let report_open = gate
            .evaluate(&spec, &open_probe, None)
            .expect("evaluate open mesh");
        assert!(!report_open.passed);
        assert!(!report_open.stage1_metric.passed);
        assert!(!report_open.stage1_metric.is_watertight);
        assert_eq!(report_open.stage1_metric.boundary_edge_count, 3);
        assert!(report_open.stage2_extreme_pose.passed);
        assert!(report_open.stage3_turntable_pbr.passed);

        // Sub-case 2: Oversized mesh (+15 cm beyond spec.bounds_um on -X bow tip) -> fails metric AABB contract.
        let (spec2, mut big_probe) = build_builtin_closeup_crossbow_fixture();
        // Vertex 8 sits on the -X bow prod tip (min_um[0] = -360_000); shifting it pushes AABB out by 15 cm.
        big_probe.vertices_um[8][0] -= 150_000;
        let report_big = gate
            .evaluate(&spec2, &big_probe, None)
            .expect("evaluate oversized mesh");
        assert!(!report_big.passed);
        assert!(!report_big.stage1_metric.passed);
        assert!(!report_big.stage1_metric.bounds_within_tolerance);
        assert!(report_big.stage1_metric.max_bounds_deviation_um >= 150_000);

        // Sub-case 3: Walkway clearance violation + out-of-hull socket -> fails Stage 1.
        let (mut spec3, mut probe3) = build_builtin_closeup_crossbow_fixture();
        spec3.walkway_clearance_um = 1_000_000;
        probe3.observed_walkway_clearance_um = 400_000;
        spec3.sockets.insert(
            "protruding_socket".to_owned(),
            SemanticSocket {
                name: "protruding_socket".to_owned(),
                local_offset_um: [0, 0, 460_000], // inside expanded spec hull (<=505mm), outside 10cm QC hull (<=420mm)
                local_yaw_micro_rad: 0,
            },
        );
        let report_walk = gate
            .evaluate(&spec3, &probe3, None)
            .expect("evaluate walkway/socket violation");
        assert!(!report_walk.passed);
        assert!(report_walk.stage1_metric.spec_valid);
        assert!(!report_walk.stage1_metric.passed);
        assert!(!report_walk.stage1_metric.walkway_clearance_ok);
        assert!(report_walk
            .stage1_metric
            .out_of_hull_sockets
            .contains(&"protruding_socket".to_owned()));
    }

    #[test]
    fn proof_c_torn_skinning_vertex_and_collapse_fails_stage2() {
        let gate = StudioQcGate::default();

        // Sub-case 1: Torn skinning vertex yanked +60 cm in extreme pose.
        let (spec, mut torn_probe) = build_builtin_closeup_crossbow_fixture();
        torn_probe.extreme_poses[0].deformed_vertices_um[8][2] += 600_000;
        let report_torn = gate
            .evaluate(&spec, &torn_probe, None)
            .expect("evaluate torn skinning probe");
        assert!(!report_torn.passed);
        assert!(report_torn.stage1_metric.passed);
        assert!(!report_torn.stage2_extreme_pose.passed);
        assert!(
            report_torn.stage2_extreme_pose.max_edge_stretch_permille
                > DEFAULT_MAX_EDGE_STRETCH_PERMILLE
        );
        assert!(report_torn.stage3_turntable_pbr.passed);

        // Sub-case 2: Candy-wrapper collapse (collapse all 3 vertices of triangle 0 onto one point).
        let (spec2, mut collapsed_probe) = build_builtin_closeup_crossbow_fixture();
        let [a, b, c] = collapsed_probe.triangles[0];
        let anchor = collapsed_probe.extreme_poses[0].deformed_vertices_um[a as usize];
        collapsed_probe.extreme_poses[0].deformed_vertices_um[b as usize] = anchor;
        collapsed_probe.extreme_poses[0].deformed_vertices_um[c as usize] = anchor;
        let report_collapsed = gate
            .evaluate(&spec2, &collapsed_probe, None)
            .expect("evaluate collapsed mesh probe");
        assert!(!report_collapsed.passed);
        assert!(!report_collapsed.stage2_extreme_pose.passed);
        assert!(report_collapsed.stage2_extreme_pose.degenerate_triangle_count >= 1);
        assert!(
            report_collapsed.stage2_extreme_pose.min_edge_compression_permille
                < DEFAULT_MIN_EDGE_COMPRESSION_PERMILLE
        );
    }

    #[test]
    fn proof_d_baked_shadow_blown_out_albedo_and_roughness_violation_fails_stage3() {
        let gate = StudioQcGate::default();

        // Sub-case 1: Baked pitch-black AO shadow texel fails Stage 3.
        let (spec, mut shadow_probe) = build_builtin_closeup_crossbow_fixture();
        shadow_probe.pbr_samples.push(PbrTexelSample {
            albedo_rgb: [4, 4, 5],
            roughness_permille: 550,
            metallic_permille: 0,
        });
        let report_shadow = gate
            .evaluate(&spec, &shadow_probe, None)
            .expect("evaluate baked shadow albedo");
        assert!(!report_shadow.passed);
        assert!(report_shadow.stage1_metric.passed);
        assert!(report_shadow.stage2_extreme_pose.passed);
        assert!(!report_shadow.stage3_turntable_pbr.passed);
        assert_eq!(report_shadow.stage3_turntable_pbr.baked_shadow_texel_count, 1);

        // Sub-case 2: Blown-out clipped highlight albedo texel fails Stage 3.
        let (spec2, mut blown_probe) = build_builtin_closeup_crossbow_fixture();
        blown_probe.pbr_samples.push(PbrTexelSample {
            albedo_rgb: [254, 253, 252],
            roughness_permille: 400,
            metallic_permille: 0,
        });
        let report_blown = gate
            .evaluate(&spec2, &blown_probe, None)
            .expect("evaluate blown-out albedo");
        assert!(!report_blown.passed);
        assert!(!report_blown.stage3_turntable_pbr.passed);
        assert_eq!(
            report_blown.stage3_turntable_pbr.clipped_highlight_texel_count,
            1
        );

        // Sub-case 3: Out-of-range roughness violates StyleBibleProfile in Stage 3.
        let (spec3, mut rough_probe) = build_builtin_closeup_crossbow_fixture();
        rough_probe.pbr_samples.push(PbrTexelSample {
            albedo_rgb: [130, 120, 110],
            roughness_permille: 50, // below StyleBible min 200
            metallic_permille: 0,
        });
        let report_rough = gate
            .evaluate(&spec3, &rough_probe, None)
            .expect("evaluate roughness violation");
        assert!(!report_rough.passed);
        assert!(!report_rough.stage3_turntable_pbr.passed);
        assert_eq!(report_rough.stage3_turntable_pbr.roughness_violation_count, 1);
    }
}
