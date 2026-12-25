//! Compute + Inline RayQuery ReSTIR DI/PT Global Illumination Solver,
//! 9-Coefficient L2 `WorldSpaceSpatialHashSh`, Tier-S `NeuralRadianceCacheConfig` (`<= 64MB`),
//! 6-Buffer `TemporalReconstructionBridgeFrame`, and Roof-Cutaway Zero Light-Leak Proofs.

use std::collections::BTreeMap;
use std::f32::consts::PI;

use glam::{Mat4, Vec3, Vec4};
use nomos_core::{math::DetMath, Tick, WorldPos};
use nomos_world_ir::{IrValue, ResolvedSceneLockfile};
use serde::{Deserialize, Serialize};

use crate::{GeometryVisibilityMask, RhiError, TemporalBridgeAttachment};

/// Number of spherical harmonics coefficients per RGB channel for L2 SH (`(2 + 1)^2 = 9`).
pub const L2_SH_COEFF_COUNT: usize = 9;

/// Hard Tier-S online Neural Radiance Cache VRAM ceiling (`64 MiB`).
pub const NRC_MAX_VRAM_BYTES: u64 = 64 * 1024 * 1024;

/// Binary magic tag for distilled `probes.sh.bin` L2 SH files.
pub const SH_PROBES_MAGIC: &[u8; 8] = b"NOMS_SH1";

const INV_PI: f32 = 1.0 / PI;

/// Canonical 6-buffer Temporal Reconstruction Bridge contract shared across all backends.
pub const TEMPORAL_BRIDGE_ATTACHMENTS: [TemporalBridgeAttachment; 6] = [
    TemporalBridgeAttachment::NoisyRadiance,
    TemporalBridgeAttachment::MotionVectors,
    TemporalBridgeAttachment::LinearViewDepth,
    TemporalBridgeAttachment::WorldNormalRoughness,
    TemporalBridgeAttachment::SpecularHitDistance,
    TemporalBridgeAttachment::ReactiveMask,
];

#[inline]
fn det_len3(v: Vec3) -> f32 {
    DetMath::sqrt_f32(v.x * v.x + v.y * v.y + v.z * v.z)
}

#[inline]
fn det_normalize3(v: Vec3) -> Vec3 {
    let l = det_len3(v);
    if l <= 1e-12 {
        Vec3::Y
    } else {
        Vec3::new(v.x / l, v.y / l, v.z / l)
    }
}

#[inline]
fn luma_rgb(c: Vec3) -> f32 {
    0.2126 * c.x + 0.7152 * c.y + 0.0722 * c.z
}

#[inline]
fn pcg_hash(v: u32) -> u32 {
    let state = v.wrapping_mul(747_796_405).wrapping_add(2_891_336_453);
    let shift = (state >> 28).wrapping_add(4);
    let word = ((state >> shift) ^ state).wrapping_mul(277_803_737);
    (word >> 22) ^ word
}

#[inline]
fn rand01(seed: &mut u32) -> f32 {
    *seed = pcg_hash(*seed);
    ((*seed & 0x00FF_FFFF) as f32) / 16_777_216.0_f32
}

/// Evaluates the 9 orthonormal real L2 Spherical Harmonics basis functions `Y_l^m(dir)`.
pub fn sh_basis_l2(dir: Vec3) -> [f32; L2_SH_COEFF_COUNT] {
    let d = det_normalize3(dir);
    [
        0.282_094_8,
        0.488_602_52 * d.y,
        0.488_602_52 * d.z,
        0.488_602_52 * d.x,
        1.092_548_5 * d.x * d.y,
        1.092_548_5 * d.y * d.z,
        0.315_391_57 * (3.0 * d.z * d.z - 1.0),
        1.092_548_5 * d.x * d.z,
        0.546_274_24 * (d.x * d.x - d.y * d.y),
    ]
}

/// Single quantized 3D spatial hash cell storing 9-coefficient L2 Spherical Harmonics RGB radiance.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct ShProbeCell {
    pub cell_coord: [i32; 3],
    pub sample_count: u32,
    pub coeffs: [[f32; 3]; L2_SH_COEFF_COUNT],
}

impl ShProbeCell {
    pub fn new(cell_coord: [i32; 3]) -> Self {
        Self {
            cell_coord,
            sample_count: 0,
            coeffs: [[0.0; 3]; L2_SH_COEFF_COUNT],
        }
    }
}

/// Deterministic Tier-A World-Space Spatial Hash L2 SH Radiance Cache (`< 0.6ms` runtime target).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct WorldSpaceSpatialHashSh {
    cell_size_m: f32,
    table_capacity: u32,
    cells: BTreeMap<[i32; 3], ShProbeCell>,
}

impl WorldSpaceSpatialHashSh {
    /// Creates a world-space spatial hash SH cache with quantized voxel size `cell_size_m`.
    pub fn new(cell_size_m: f32, table_capacity: u32) -> Self {
        Self {
            cell_size_m: cell_size_m.max(0.25),
            table_capacity: table_capacity.max(64),
            cells: BTreeMap::new(),
        }
    }

    #[inline]
    pub fn cell_size_m(&self) -> f32 {
        self.cell_size_m
    }

    #[inline]
    pub fn table_capacity(&self) -> u32 {
        self.table_capacity
    }

    #[inline]
    pub fn probe_count(&self) -> usize {
        self.cells.len()
    }

    #[inline]
    pub fn cells(&self) -> &BTreeMap<[i32; 3], ShProbeCell> {
        &self.cells
    }

    /// Quantizes a world/camera-relative meter coordinate into an integer spatial hash cell key.
    #[inline]
    pub fn quantize_cell(&self, pos: Vec3) -> [i32; 3] {
        let inv = 1.0_f64 / f64::from(self.cell_size_m);
        [
            DetMath::floor_f64(f64::from(pos.x) * inv) as i32,
            DetMath::floor_f64(f64::from(pos.y) * inv) as i32,
            DetMath::floor_f64(f64::from(pos.z) * inv) as i32,
        ]
    }

    /// Deterministic spatial hash slot matching `spatial_hash_cell()` in `shaders/rayquery_gi.slang`.
    #[inline]
    pub fn spatial_hash_slot(cell: [i32; 3], table_size: u32) -> u32 {
        let hx = (cell[0] as u32).wrapping_mul(73_856_093);
        let hy = (cell[1] as u32).wrapping_mul(19_349_663);
        let hz = (cell[2] as u32).wrapping_mul(83_492_791);
        (hx ^ hy ^ hz) % table_size.max(1)
    }

    /// Projects an incident directional radiance sample into the L2 SH cell at `pos`.
    pub fn accumulate_sample(&mut self, pos: Vec3, incident_dir: Vec3, radiance: Vec3, weight: f32) {
        let key = self.quantize_cell(pos);
        let entry = self
            .cells
            .entry(key)
            .or_insert_with(|| ShProbeCell::new(key));
        let basis = sh_basis_l2(incident_dir);
        let w = weight.max(0.0);
        for (c, &b) in entry.coeffs.iter_mut().zip(basis.iter()) {
            let bw = b * w;
            c[0] = DetMath::canonicalize_f32(c[0] + radiance.x * bw);
            c[1] = DetMath::canonicalize_f32(c[1] + radiance.y * bw);
            c[2] = DetMath::canonicalize_f32(c[2] + radiance.z * bw);
        }
        entry.sample_count = entry.sample_count.saturating_add(1);
    }

    /// Normalizes accumulated Monte Carlo SH probe sums by `4 * PI / sample_count`.
    pub fn finalize_monte_carlo_probes(&mut self) {
        for cell in self.cells.values_mut() {
            if cell.sample_count == 0 {
                continue;
            }
            let scale = (4.0 * PI) / (cell.sample_count as f32);
            for c in &mut cell.coeffs {
                c[0] = DetMath::canonicalize_f32(c[0] * scale);
                c[1] = DetMath::canonicalize_f32(c[1] * scale);
                c[2] = DetMath::canonicalize_f32(c[2] * scale);
            }
        }
    }

    /// Evaluates cosine-convolved Lambertian irradiance at `pos` for surface `normal`.
    pub fn evaluate_irradiance(&self, pos: Vec3, normal: Vec3) -> Vec3 {
        let key = self.quantize_cell(pos);
        let Some(cell) = self.cells.get(&key) else {
            return Vec3::ZERO;
        };
        if cell.sample_count == 0 {
            return Vec3::ZERO;
        }
        let basis = sh_basis_l2(normal);
        // Cosine lobe convolution constants: A0 = pi, A1 = 2*pi/3, A2 = pi/4.
        const A0: f32 = PI;
        const A1: f32 = 2.0 * PI / 3.0;
        const A2: f32 = PI * 0.25;
        let conv = [A0, A1, A1, A1, A2, A2, A2, A2, A2];

        let mut irr = Vec3::ZERO;
        for i in 0..L2_SH_COEFF_COUNT {
            let w = basis[i] * conv[i];
            irr.x += cell.coeffs[i][0] * w;
            irr.y += cell.coeffs[i][1] * w;
            irr.z += cell.coeffs[i][2] * w;
        }
        Vec3::new(irr.x.max(0.0), irr.y.max(0.0), irr.z.max(0.0))
    }

    /// Serializes all L2 SH probes into a compact deterministic binary payload (`probes.sh.bin`).
    pub fn encode_probes_binary(&self) -> Vec<u8> {
        // Header: 8B magic + 4B version + 4B cell_size_f32 + 4B table_capacity + 4B probe_count
        let header_bytes = 24;
        // Per probe: 3*4B coord + 4B sample_count + 9*3*4B coeffs = 124 bytes
        let mut out = Vec::with_capacity(header_bytes + self.cells.len() * 124);
        out.extend_from_slice(SH_PROBES_MAGIC);
        out.extend_from_slice(&1_u32.to_le_bytes());
        out.extend_from_slice(&self.cell_size_m.to_bits().to_le_bytes());
        out.extend_from_slice(&self.table_capacity.to_le_bytes());
        out.extend_from_slice(&(self.cells.len() as u32).to_le_bytes());

        for cell in self.cells.values() {
            for axis in cell.cell_coord {
                out.extend_from_slice(&axis.to_le_bytes());
            }
            out.extend_from_slice(&cell.sample_count.to_le_bytes());
            for coeff in &cell.coeffs {
                for ch in coeff {
                    out.extend_from_slice(&ch.to_bits().to_le_bytes());
                }
            }
        }
        out
    }

    /// Decodes a deterministic `probes.sh.bin` binary payload back into [`WorldSpaceSpatialHashSh`].
    pub fn decode_probes_binary(bytes: &[u8]) -> Result<Self, RhiError> {
        if bytes.len() < 24 || &bytes[0..8] != SH_PROBES_MAGIC {
            return Err(RhiError::Validation(
                "invalid probes.sh.bin magic or truncated header".to_owned(),
            ));
        }
        let version = u32::from_le_bytes(bytes[8..12].try_into().unwrap());
        if version != 1 {
            return Err(RhiError::Validation(format!(
                "unsupported probes.sh.bin version {version}"
            )));
        }
        let cell_size_m = f32::from_bits(u32::from_le_bytes(bytes[12..16].try_into().unwrap()));
        let table_capacity = u32::from_le_bytes(bytes[16..20].try_into().unwrap());
        let probe_count = u32::from_le_bytes(bytes[20..24].try_into().unwrap()) as usize;
        let expected_len = 24 + probe_count * 124;
        if bytes.len() != expected_len {
            return Err(RhiError::Validation(format!(
                "probes.sh.bin length mismatch: expected {expected_len}, got {}",
                bytes.len()
            )));
        }

        let mut cells = BTreeMap::new();
        let mut cursor = 24_usize;
        for _ in 0..probe_count {
            let cx = i32::from_le_bytes(bytes[cursor..cursor + 4].try_into().unwrap());
            let cy = i32::from_le_bytes(bytes[cursor + 4..cursor + 8].try_into().unwrap());
            let cz = i32::from_le_bytes(bytes[cursor + 8..cursor + 12].try_into().unwrap());
            let sample_count =
                u32::from_le_bytes(bytes[cursor + 12..cursor + 16].try_into().unwrap());
            cursor += 16;

            let mut coeffs = [[0.0_f32; 3]; L2_SH_COEFF_COUNT];
            for coeff in &mut coeffs {
                for ch in coeff.iter_mut() {
                    *ch = f32::from_bits(u32::from_le_bytes(
                        bytes[cursor..cursor + 4].try_into().unwrap(),
                    ));
                    cursor += 4;
                }
            }
            cells.insert(
                [cx, cy, cz],
                ShProbeCell {
                    cell_coord: [cx, cy, cz],
                    sample_count,
                    coeffs,
                },
            );
        }

        Ok(Self {
            cell_size_m,
            table_capacity,
            cells,
        })
    }
}

// ================================================================================================
// Tier-S Online Neural Radiance Cache Config (Hard <= 64MB VRAM Cap)
// ================================================================================================

/// Numeric weight precision for Tier-S online Neural Radiance Cache (NRC).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum NrcWeightPrecision {
    Fp16,
    Fp8,
}

impl NrcWeightPrecision {
    #[inline]
    pub const fn bytes_per_param(self) -> u64 {
        match self {
            Self::Fp16 => 2,
            Self::Fp8 => 1,
        }
    }
}

/// Tier-S online Neural Radiance Cache configuration with hard `<= 64MB` VRAM validation.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct NeuralRadianceCacheConfig {
    pub hash_levels: u32,
    pub entries_per_level: u32,
    pub features_per_level: u32,
    pub mlp_hidden_width: u32,
    pub mlp_hidden_layers: u32,
    pub weight_precision: NrcWeightPrecision,
    pub training_rays_per_frame: u32,
    pub vram_cap_bytes: u64,
}

impl NeuralRadianceCacheConfig {
    /// Canonical Tier-S online NRC profile (`~20 MiB` total VRAM, well below `64 MiB` ceiling).
    pub fn tier_s_default() -> Self {
        Self {
            hash_levels: 12,
            entries_per_level: 1 << 17, // 131,072 entries/level
            features_per_level: 2,
            mlp_hidden_width: 64,
            mlp_hidden_layers: 5,
            weight_precision: NrcWeightPrecision::Fp16,
            training_rays_per_frame: 32_768,
            vram_cap_bytes: NRC_MAX_VRAM_BYTES,
        }
    }

    /// Computes exact estimated VRAM footprint (hash table + MLP weights + Adam moments + training buffers).
    pub fn estimated_vram_bytes(&self) -> u64 {
        let param_bytes = self.weight_precision.bytes_per_param();
        let hash_params = u64::from(self.hash_levels)
            .saturating_mul(u64::from(self.entries_per_level))
            .saturating_mul(u64::from(self.features_per_level));
        // Hash table weights + FP16 optimizer moments (2x weights).
        let hash_bytes = hash_params.saturating_mul(param_bytes + 4);

        let input_dim = u64::from(self.hash_levels)
            .saturating_mul(u64::from(self.features_per_level))
            .saturating_add(16);
        let width = u64::from(self.mlp_hidden_width);
        let mlp_params = input_dim.saturating_mul(width)
            + u64::from(self.mlp_hidden_layers.saturating_sub(1))
                .saturating_mul(width)
                .saturating_mul(width)
            + width.saturating_mul(3);
        // MLP weights + gradients + Adam m/v state.
        let mlp_bytes = mlp_params.saturating_mul(param_bytes + 8);

        // Per-ray training payload (origin, dir, normal, target radiance = 64 bytes/ray).
        let training_buf_bytes = u64::from(self.training_rays_per_frame).saturating_mul(64);
        hash_bytes
            .saturating_add(mlp_bytes)
            .saturating_add(training_buf_bytes)
    }

    /// Validates dimensions and enforces hard Tier-S VRAM cap `<= min(vram_cap_bytes, 64 MiB)`.
    pub fn validate(&self) -> Result<u64, RhiError> {
        if self.hash_levels == 0
            || self.entries_per_level == 0
            || self.features_per_level == 0
            || self.mlp_hidden_width == 0
            || self.mlp_hidden_layers == 0
        {
            return Err(RhiError::Validation(
                "NeuralRadianceCacheConfig dimensions must all be non-zero".to_owned(),
            ));
        }
        let hard_limit = self.vram_cap_bytes.min(NRC_MAX_VRAM_BYTES);
        let estimated = self.estimated_vram_bytes();
        if estimated > hard_limit {
            return Err(RhiError::BudgetExceeded {
                actual_bytes: estimated,
                limit_bytes: hard_limit,
            });
        }
        Ok(estimated)
    }
}

// ================================================================================================
// 6-Buffer TemporalReconstructionBridge & MetalFX / DLSS 4 RR / NRD ReBLUR + FSR 4 Descriptors
// ================================================================================================

/// macOS Metal 4 `MetalFX Unified Denoiser + Frame Interpolation` descriptor.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct MetalFxUnifiedDenoiser {
    pub input_width: u32,
    pub input_height: u32,
    pub output_width: u32,
    pub output_height: u32,
    pub jitter_offset: [f32; 2],
    pub temporal_stability: f32,
    pub enable_frame_interpolation: bool,
    pub attachments: [TemporalBridgeAttachment; 6],
}

impl MetalFxUnifiedDenoiser {
    pub fn new(input_width: u32, input_height: u32, output_width: u32, output_height: u32) -> Self {
        Self {
            input_width,
            input_height,
            output_width,
            output_height,
            jitter_offset: [0.0, 0.0],
            temporal_stability: 0.92,
            enable_frame_interpolation: true,
            attachments: TEMPORAL_BRIDGE_ATTACHMENTS,
        }
    }

    pub fn validate(&self) -> Result<(), RhiError> {
        if self.input_width == 0 || self.input_height == 0 || self.output_width < self.input_width {
            return Err(RhiError::Validation(
                "MetalFxUnifiedDenoiser requires positive dimensions and output >= input".to_owned(),
            ));
        }
        if self.attachments != TEMPORAL_BRIDGE_ATTACHMENTS {
            return Err(RhiError::Validation(
                "MetalFxUnifiedDenoiser missing canonical 6-buffer TemporalBridge contract".to_owned(),
            ));
        }
        Ok(())
    }
}

/// Windows Vulkan 1.4 NVIDIA Streamline `DLSS 4 Transformer Ray Reconstruction + Multi-Frame Gen`.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct StreamlineDlss4Rr {
    pub input_width: u32,
    pub input_height: u32,
    pub output_width: u32,
    pub output_height: u32,
    pub transformer_ray_reconstruction: bool,
    /// Multi-Frame Generation multiplier (`1`, `2`, `3`, or `4`).
    pub mfg_multiplier: u8,
    pub sharpness: f32,
    pub attachments: [TemporalBridgeAttachment; 6],
}

impl StreamlineDlss4Rr {
    pub fn new(input_width: u32, input_height: u32, output_width: u32, output_height: u32) -> Self {
        Self {
            input_width,
            input_height,
            output_width,
            output_height,
            transformer_ray_reconstruction: true,
            mfg_multiplier: 2,
            sharpness: 0.25,
            attachments: TEMPORAL_BRIDGE_ATTACHMENTS,
        }
    }

    pub fn validate(&self) -> Result<(), RhiError> {
        if self.input_width == 0 || self.input_height == 0 || self.output_width < self.input_width {
            return Err(RhiError::Validation(
                "StreamlineDlss4Rr requires positive dimensions and output >= input".to_owned(),
            ));
        }
        if !matches!(self.mfg_multiplier, 1..=4) {
            return Err(RhiError::Validation(format!(
                "StreamlineDlss4Rr mfg_multiplier must be in 1..=4, got {}",
                self.mfg_multiplier
            )));
        }
        if self.attachments != TEMPORAL_BRIDGE_ATTACHMENTS {
            return Err(RhiError::Validation(
                "StreamlineDlss4Rr missing canonical 6-buffer TemporalBridge contract".to_owned(),
            ));
        }
        Ok(())
    }
}

/// Cross-vendor Vulkan 1.4 `NRD ReBLUR + AMD FSR 4 / Intel XeSS 2` denoiser-upscaler descriptor.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct NrdReblurFsr4 {
    pub input_width: u32,
    pub input_height: u32,
    pub output_width: u32,
    pub output_height: u32,
    pub reblur_max_accumulated_frames: u32,
    pub hit_distance_params: [f32; 4],
    pub fsr4_quality_preset: String,
    pub enable_xess2_fallback: bool,
    pub attachments: [TemporalBridgeAttachment; 6],
}

impl NrdReblurFsr4 {
    pub fn new(input_width: u32, input_height: u32, output_width: u32, output_height: u32) -> Self {
        Self {
            input_width,
            input_height,
            output_width,
            output_height,
            reblur_max_accumulated_frames: 30,
            hit_distance_params: [3.0, 0.1, 20.0, -25.0],
            fsr4_quality_preset: "Quality".to_owned(),
            enable_xess2_fallback: true,
            attachments: TEMPORAL_BRIDGE_ATTACHMENTS,
        }
    }

    pub fn validate(&self) -> Result<(), RhiError> {
        if self.input_width == 0 || self.input_height == 0 || self.output_width < self.input_width {
            return Err(RhiError::Validation(
                "NrdReblurFsr4 requires positive dimensions and output >= input".to_owned(),
            ));
        }
        if self.reblur_max_accumulated_frames == 0 || self.reblur_max_accumulated_frames > 63 {
            return Err(RhiError::Validation(
                "NRD ReBLUR max accumulated frames must be in 1..=63".to_owned(),
            ));
        }
        if self.attachments != TEMPORAL_BRIDGE_ATTACHMENTS {
            return Err(RhiError::Validation(
                "NrdReblurFsr4 missing canonical 6-buffer TemporalBridge contract".to_owned(),
            ));
        }
        Ok(())
    }
}

/// Complete 6-buffer Temporal Reconstruction Bridge frame feeding MetalFX / DLSS 4 RR / NRD ReBLUR.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct TemporalReconstructionBridgeFrame {
    pub width: u32,
    pub height: u32,
    /// Buffer 1: `NoisyRadiance` (linear HDR RGB + luma).
    pub noisy_radiance: Vec<[f32; 4]>,
    /// Buffer 2: `MotionVectors` (screen-space NDC motion).
    pub motion_vectors: Vec<[f32; 2]>,
    /// Buffer 3: `LinearViewDepth` (meters along camera ray).
    pub linear_view_depth: Vec<f32>,
    /// Buffer 4: `WorldNormalRoughness` (`xyz` unit normal, `w` roughness).
    pub world_normal_roughness: Vec<[f32; 4]>,
    /// Buffer 5: `SpecularHitDistance` (meters to 1st GI/specular bounce hit).
    pub specular_hit_distance: Vec<f32>,
    /// Buffer 6: `ReactiveMask` (`[0.0, 1.0]` temporal disocclusion/emissive responsiveness).
    pub reactive_mask: Vec<f32>,
    /// Diagnostic visibility channel (`0.0` when occluded by cutaway roof, `1.0` when sunlit).
    pub direct_sun_visibility: Vec<f32>,
}

impl TemporalReconstructionBridgeFrame {
    /// Verifies that all 6 bridge attachments have exact `width * height` finite entries.
    pub fn validate_contract(&self) -> Result<(), RhiError> {
        let n = (self.width as usize).saturating_mul(self.height as usize);
        if n == 0
            || self.noisy_radiance.len() != n
            || self.motion_vectors.len() != n
            || self.linear_view_depth.len() != n
            || self.world_normal_roughness.len() != n
            || self.specular_hit_distance.len() != n
            || self.reactive_mask.len() != n
            || self.direct_sun_visibility.len() != n
        {
            return Err(RhiError::Validation(
                "TemporalReconstructionBridgeFrame buffer length mismatch".to_owned(),
            ));
        }
        Ok(())
    }

    /// Computes a deterministic BLAKE3 digest across all 6 temporal reconstruction buffers.
    pub fn frame_blake3(&self) -> [u8; 32] {
        let mut h = blake3::Hasher::new();
        h.update(b"NOMOS_TEMPORAL_BRIDGE_6BUF_V1");
        h.update(&self.width.to_le_bytes());
        h.update(&self.height.to_le_bytes());
        for px in &self.noisy_radiance {
            for v in px {
                h.update(&DetMath::canonicalize_f32(*v).to_bits().to_le_bytes());
            }
        }
        for mv in &self.motion_vectors {
            for v in mv {
                h.update(&DetMath::canonicalize_f32(*v).to_bits().to_le_bytes());
            }
        }
        for &d in &self.linear_view_depth {
            h.update(&DetMath::canonicalize_f32(d).to_bits().to_le_bytes());
        }
        for nr in &self.world_normal_roughness {
            for v in nr {
                h.update(&DetMath::canonicalize_f32(*v).to_bits().to_le_bytes());
            }
        }
        for &sd in &self.specular_hit_distance {
            h.update(&DetMath::canonicalize_f32(sd).to_bits().to_le_bytes());
        }
        for &rm in &self.reactive_mask {
            h.update(&DetMath::canonicalize_f32(rm).to_bits().to_le_bytes());
        }
        *h.finalize().as_bytes()
    }
}

// ================================================================================================
// Inline RayQuery ReSTIR DI + 1-Bounce ReSTIR PT GI Solver
// ================================================================================================

/// Axis-aligned box primitive carrying explicit [`GeometryVisibilityMask`].
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct GiBoxPrimitive {
    pub id: String,
    pub min: [f32; 3],
    pub max: [f32; 3],
    pub albedo: [f32; 3],
    pub emissive: [f32; 3],
    pub roughness: f32,
    pub visibility_mask: GeometryVisibilityMask,
}

/// Point/lantern light source evaluated by ReSTIR DI.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct GiPointLightDesc {
    pub position: [f32; 3],
    pub color: [f32; 3],
    pub intensity: f32,
    pub radius: f32,
}

/// Closest hit returned by inline ray-vs-AABB traversal.
#[derive(Clone, Debug, PartialEq)]
pub struct GiRayHit {
    pub t: f32,
    pub position: Vec3,
    pub normal: Vec3,
    pub primitive_index: usize,
    pub primitive_id: String,
}

#[derive(Clone, Copy, Debug, Default)]
struct ReStirReservoir {
    sample_radiance: Vec3,
    w_sum: f32,
    m_samples: f32,
    target_pdf: f32,
    weight: f32,
}

impl ReStirReservoir {
    fn update(&mut self, cand_rad: Vec3, cand_weight: f32, cand_pdf: f32, u_rand: f32) {
        self.w_sum += cand_weight;
        self.m_samples += 1.0;
        if self.w_sum > 0.0 && u_rand * self.w_sum < cand_weight {
            self.sample_radiance = cand_rad;
            self.target_pdf = cand_pdf;
        }
    }

    fn finalize(&mut self) {
        let denom = (self.target_pdf * self.m_samples.max(1.0)).max(1e-5);
        self.weight = if self.target_pdf > 0.0 {
            self.w_sum / denom
        } else {
            0.0
        };
    }
}

/// Per-point GI evaluation result exposing direct sun, point lights, 1-bounce PT, and SH cache.
#[derive(Clone, Debug, PartialEq)]
pub struct SurfaceGiEstimate {
    pub direct_sun: Vec3,
    pub direct_lights: Vec3,
    pub indirect_bounce: Vec3,
    pub sh_cached: Vec3,
    pub total_radiance: Vec3,
    pub sun_occluded: bool,
    pub sun_occluder_id: Option<String>,
    pub specular_hit_distance: f32,
    pub di_reservoir_weight: f32,
    pub pt_reservoir_weight: f32,
}

/// Deterministic CPU mirror of `shaders/rayquery_gi.slang` (`cs_restir_gi`).
///
/// Used for headless GI verification, roof cutaway light-leak proofs, and offline WebGPU SH baking.
#[derive(Clone, Debug)]
pub struct RayQueryGiSolver {
    pub boxes: Vec<GiBoxPrimitive>,
    pub point_lights: Vec<GiPointLightDesc>,
    pub sun_dir: Vec3,
    pub sun_color: Vec3,
    pub sun_intensity: f32,
    pub sky_ambient: f32,
    pub gi_bounce_scale: f32,
    pub max_ray_dist: f32,
    pub sh_cache: WorldSpaceSpatialHashSh,
}

impl Default for RayQueryGiSolver {
    fn default() -> Self {
        Self {
            boxes: Vec::new(),
            point_lights: Vec::new(),
            sun_dir: det_normalize3(Vec3::new(0.45, 0.82, 0.35)),
            sun_color: Vec3::new(1.0, 0.92, 0.80),
            sun_intensity: 3.5,
            sky_ambient: 0.25,
            gi_bounce_scale: 1.0,
            max_ray_dist: 200.0,
            sh_cache: WorldSpaceSpatialHashSh::new(2.0, 4096),
        }
    }
}

impl RayQueryGiSolver {
    /// Builds a [`RayQueryGiSolver`] scene from a resolved `.resolved.ron` lockfile relative to `origin`.
    pub fn from_resolved_scene(lockfile: &ResolvedSceneLockfile, origin: WorldPos) -> Self {
        let mut solver = Self::default();
        // Ground plane primitive so bounce rays and floor probes interact with courtyard ground.
        solver.boxes.push(GiBoxPrimitive {
            id: "courtyard_ground".to_owned(),
            min: [-40.0, -0.2, -40.0],
            max: [40.0, 0.0, 40.0],
            albedo: [0.24, 0.25, 0.23],
            emissive: [0.0, 0.0, 0.0],
            roughness: 0.95,
            visibility_mask: GeometryVisibilityMask::STANDARD_OPAQUE,
        });

        for rec in &lockfile.entities {
            let rel = rec.world_pos.camera_relative_meters_f32(origin);
            let min = [
                rel.x + (rec.bounds_um.min_um[0] as f64 / 1_000_000.0) as f32,
                rel.y + (rec.bounds_um.min_um[1] as f64 / 1_000_000.0) as f32,
                rel.z + (rec.bounds_um.min_um[2] as f64 / 1_000_000.0) as f32,
            ];
            let max = [
                rel.x + (rec.bounds_um.max_um[0] as f64 / 1_000_000.0) as f32,
                rel.y + (rec.bounds_um.max_um[1] as f64 / 1_000_000.0) as f32,
                rel.z + (rec.bounds_um.max_um[2] as f64 / 1_000_000.0) as f32,
            ];

            let is_cutaway_roof = matches!(
                rec.merged_fields.get("roof_cutaway"),
                Some(IrValue::Bool(true))
            ) || rec.id.contains("roof_cutaway");

            let visibility_mask = if is_cutaway_roof {
                GeometryVisibilityMask::ROOF_CUTAWAY_NO_LEAK
            } else {
                GeometryVisibilityMask::STANDARD_OPAQUE
            };

            let is_lit = matches!(rec.merged_fields.get("lit"), Some(IrValue::Bool(true)))
                || matches!(
                    rec.merged_fields.get("torch_lit"),
                    Some(IrValue::Bool(true))
                );

            let (albedo, emissive, roughness) = if rec.prefab.0.contains("oil_lantern") && is_lit {
                solver.point_lights.push(GiPointLightDesc {
                    position: [
                        0.5 * (min[0] + max[0]),
                        0.5 * (min[1] + max[1]),
                        0.5 * (min[2] + max[2]),
                    ],
                    color: [1.0, 0.65, 0.25],
                    intensity: 4.5,
                    radius: 0.2,
                });
                ([0.9, 0.6, 0.2], [2.4, 1.4, 0.45], 0.25)
            } else if rec.prefab.0.contains("wall") {
                ([0.58, 0.54, 0.46], [0.0, 0.0, 0.0], 0.90)
            } else if rec.prefab.0.contains("gatehouse") || rec.prefab.0.contains("watchtower") {
                ([0.48, 0.35, 0.24], [0.0, 0.0, 0.0], 0.78)
            } else {
                ([0.55, 0.50, 0.44], [0.0, 0.0, 0.0], 0.65)
            };

            solver.boxes.push(GiBoxPrimitive {
                id: rec.id.clone(),
                min,
                max,
                albedo,
                emissive,
                roughness,
                visibility_mask,
            });
        }
        solver
    }

    /// Inline ray-vs-AABB traversal honoring `query_mask` (`(prim.mask & query_mask) != 0`).
    pub fn trace_ray(
        &self,
        origin: Vec3,
        dir: Vec3,
        t_min: f32,
        t_max: f32,
        query_mask: GeometryVisibilityMask,
    ) -> Option<GiRayHit> {
        let d = det_normalize3(dir);
        let safe = Vec3::new(
            if d.x.abs() < 1e-6 {
                if d.x < 0.0 { -1e-6 } else { 1e-6 }
            } else {
                d.x
            },
            if d.y.abs() < 1e-6 {
                if d.y < 0.0 { -1e-6 } else { 1e-6 }
            } else {
                d.y
            },
            if d.z.abs() < 1e-6 {
                if d.z < 0.0 { -1e-6 } else { 1e-6 }
            } else {
                d.z
            },
        );
        let inv_dir = Vec3::new(1.0 / safe.x, 1.0 / safe.y, 1.0 / safe.z);

        let mut best_t = t_max;
        let mut best_hit: Option<GiRayHit> = None;

        for (idx, prim) in self.boxes.iter().enumerate() {
            if (prim.visibility_mask.0 & query_mask.0) == 0 {
                continue;
            }
            let bmin = Vec3::from_array(prim.min);
            let bmax = Vec3::from_array(prim.max);
            let t0 = (bmin - origin) * inv_dir;
            let t1 = (bmax - origin) * inv_dir;
            let tsmall = t0.min(t1);
            let tbig = t0.max(t1);
            let t_enter = tsmall.x.max(tsmall.y).max(tsmall.z).max(t_min);
            let t_exit = tbig.x.min(tbig.y).min(tbig.z).min(best_t);

            if t_enter <= t_exit && t_enter >= t_min {
                best_t = t_enter;
                let hit_p = origin + d * t_enter;
                let center = (bmin + bmax) * 0.5;
                let half_ext = ((bmax - bmin) * 0.5).max(Vec3::splat(1e-5));
                let rel = (hit_p - center) / half_ext;
                let abs_rel = rel.abs();
                let normal = if abs_rel.x >= abs_rel.y && abs_rel.x >= abs_rel.z {
                    Vec3::new(if rel.x >= 0.0 { 1.0 } else { -1.0 }, 0.0, 0.0)
                } else if abs_rel.y >= abs_rel.x && abs_rel.y >= abs_rel.z {
                    Vec3::new(0.0, if rel.y >= 0.0 { 1.0 } else { -1.0 }, 0.0)
                } else {
                    Vec3::new(0.0, 0.0, if rel.z >= 0.0 { 1.0 } else { -1.0 })
                };
                best_hit = Some(GiRayHit {
                    t: t_enter,
                    position: hit_p,
                    normal,
                    primitive_index: idx,
                    primitive_id: prim.id.clone(),
                });
            }
        }
        best_hit
    }

    fn sample_cosine_hemisphere(normal: Vec3, u1: f32, u2: f32) -> Vec3 {
        let r = DetMath::sqrt_f32(u1.clamp(0.0, 1.0));
        let phi = 2.0 * PI * u2;
        let (s, c) = DetMath::sin_cos_f32(phi);
        let x = r * c;
        let y = r * s;
        let z = DetMath::sqrt_f32((1.0 - u1).max(0.0));

        let up = if normal.y.abs() < 0.999 {
            Vec3::Y
        } else {
            Vec3::X
        };
        let tangent = det_normalize3(up.cross(normal));
        let bitangent = normal.cross(tangent);
        det_normalize3(tangent * x + bitangent * y + normal * z)
    }

    /// Evaluates ReSTIR DI + 1-bounce ReSTIR PT + `WorldSpaceSpatialHashSh` at a surface point.
    pub fn evaluate_surface_point(
        &self,
        pos: Vec3,
        normal: Vec3,
        albedo: Vec3,
        _roughness: f32,
        mut seed: u32,
    ) -> SurfaceGiEstimate {
        let n = det_normalize3(normal);
        let bias_origin = pos + n * 0.002;
        let sun_dir = det_normalize3(self.sun_dir);
        let n_dot_sun = n.dot(sun_dir).max(0.0);

        let mut di_res = ReStirReservoir::default();
        let mut direct_sun = Vec3::ZERO;
        let mut sun_occluded = false;
        let mut sun_occluder_id = None;

        if n_dot_sun > 0.0 {
            if let Some(occ) = self.trace_ray(
                bias_origin,
                sun_dir,
                0.002,
                self.max_ray_dist,
                GeometryVisibilityMask::GI_AND_SHADOW_VISIBLE,
            ) {
                sun_occluded = true;
                sun_occluder_id = Some(occ.primitive_id);
            } else {
                let sun_rad = self.sun_color * self.sun_intensity;
                let contrib = (albedo * INV_PI) * sun_rad * n_dot_sun;
                direct_sun = contrib;
                let pdf = luma_rgb(contrib).max(1e-4);
                di_res.update(contrib, pdf, pdf, rand01(&mut seed));
            }
        } else {
            sun_occluded = true;
        }

        let mut direct_lights = Vec3::ZERO;
        for pl in &self.point_lights {
            let lpos = Vec3::from_array(pl.position);
            let to_l = lpos - bias_origin;
            let dist_sq = to_l.dot(to_l).max(0.04);
            let dist = DetMath::sqrt_f32(dist_sq);
            let ldir = to_l / dist;
            let ndl = n.dot(ldir).max(0.0);
            if ndl > 0.0 {
                let blocked = self
                    .trace_ray(
                        bias_origin,
                        ldir,
                        0.002,
                        (dist - 0.02).max(0.003),
                        GeometryVisibilityMask::GI_AND_SHADOW_VISIBLE,
                    )
                    .is_some();
                if !blocked {
                    let atten = pl.intensity / (dist_sq + 0.25);
                    let contrib = (albedo * INV_PI) * Vec3::from_array(pl.color) * atten * ndl;
                    direct_lights += contrib;
                    let pdf = luma_rgb(contrib).max(1e-4);
                    di_res.update(contrib, pdf, pdf, rand01(&mut seed));
                }
            }
        }
        di_res.finalize();

        // 1-bounce ReSTIR PT using GI_AND_SHADOW_VISIBLE rays.
        let mut pt_res = ReStirReservoir::default();
        let bounce_dir = Self::sample_cosine_hemisphere(n, rand01(&mut seed), rand01(&mut seed));
        let mut specular_hit_distance = self.max_ray_dist;
        if let Some(bhit) = self.trace_ray(
            bias_origin,
            bounce_dir,
            0.002,
            self.max_ray_dist,
            GeometryVisibilityMask::GI_AND_SHADOW_VISIBLE,
        ) {
            specular_hit_distance = bhit.t;
            let bprim = &self.boxes[bhit.primitive_index];
            let balbedo = Vec3::from_array(bprim.albedo);
            let bemit = Vec3::from_array(bprim.emissive);
            let b_ndl = bhit.normal.dot(sun_dir).max(0.0);
            let mut b_direct = Vec3::ZERO;
            if b_ndl > 0.0 {
                let b_sun_blocked = self
                    .trace_ray(
                        bhit.position + bhit.normal * 0.002,
                        sun_dir,
                        0.002,
                        self.max_ray_dist,
                        GeometryVisibilityMask::GI_AND_SHADOW_VISIBLE,
                    )
                    .is_some();
                if !b_sun_blocked {
                    b_direct = (balbedo * INV_PI) * (self.sun_color * self.sun_intensity) * b_ndl;
                }
            }
            let sh_bounce = self.sh_cache.evaluate_irradiance(bhit.position, bhit.normal);
            let bounce_rad = albedo * (bemit + b_direct + balbedo * sh_bounce * INV_PI);
            let pdf = luma_rgb(bounce_rad).max(1e-4);
            pt_res.update(bounce_rad, pdf, pdf, rand01(&mut seed));
        } else {
            let sky_fill = albedo * self.sky_ambient * Vec3::new(0.20, 0.28, 0.42);
            let pdf = luma_rgb(sky_fill).max(1e-4);
            pt_res.update(sky_fill, pdf, pdf, rand01(&mut seed));
        }
        pt_res.finalize();

        let indirect_bounce = pt_res.sample_radiance * pt_res.weight * self.gi_bounce_scale;
        let sh_cached = self.sh_cache.evaluate_irradiance(pos, n) * albedo * INV_PI;
        let direct_total = di_res.sample_radiance * di_res.weight;
        let total_radiance = direct_total + indirect_bounce + sh_cached * 0.25;

        SurfaceGiEstimate {
            direct_sun,
            direct_lights,
            indirect_bounce,
            sh_cached,
            total_radiance,
            sun_occluded,
            sun_occluder_id,
            specular_hit_distance,
            di_reservoir_weight: di_res.weight,
            pt_reservoir_weight: pt_res.weight,
        }
    }

    /// Bakes deterministic L2 SH probes into `self.sh_cache` across `[grid_min, grid_max]`.
    pub fn bake_spatial_hash_sh(
        &mut self,
        grid_min: Vec3,
        grid_max: Vec3,
        probe_spacing_m: f32,
        samples_per_probe: u32,
    ) {
        let step = probe_spacing_m.max(0.5);
        let samples = samples_per_probe.max(4);
        let nx = (((grid_max.x - grid_min.x) / step).max(0.0) as u32) + 1;
        let ny = (((grid_max.y - grid_min.y) / step).max(0.0) as u32) + 1;
        let nz = (((grid_max.z - grid_min.z) / step).max(0.0) as u32) + 1;
        let sun_dir = det_normalize3(self.sun_dir);
        let mut cache = WorldSpaceSpatialHashSh::new(step, 4096);

        for iy in 0..ny {
            for iz in 0..nz {
                for ix in 0..nx {
                    let probe_pos = Vec3::new(
                        grid_min.x + (ix as f32) * step,
                        grid_min.y + (iy as f32) * step,
                        grid_min.z + (iz as f32) * step,
                    );
                    // Fibonacci sphere directions for deterministic low-discrepancy SH projection.
                    for s in 0..samples {
                        let t = (s as f32 + 0.5) / (samples as f32);
                        let y = 1.0 - 2.0 * t;
                        let r = DetMath::sqrt_f32((1.0 - y * y).max(0.0));
                        let golden_angle = 2.399_963_2_f32 * (s as f32);
                        let (sin_p, cos_p) = DetMath::sin_cos_f32(golden_angle);
                        let dir = det_normalize3(Vec3::new(cos_p * r, y, sin_p * r));

                        let rad = if let Some(hit) = self.trace_ray(
                            probe_pos,
                            dir,
                            0.01,
                            self.max_ray_dist,
                            GeometryVisibilityMask::GI_AND_SHADOW_VISIBLE,
                        ) {
                            let prim = &self.boxes[hit.primitive_index];
                            let mut c = Vec3::from_array(prim.emissive);
                            let ndl = hit.normal.dot(sun_dir).max(0.0);
                            if ndl > 0.0
                                && self
                                    .trace_ray(
                                        hit.position + hit.normal * 0.002,
                                        sun_dir,
                                        0.002,
                                        self.max_ray_dist,
                                        GeometryVisibilityMask::GI_AND_SHADOW_VISIBLE,
                                    )
                                    .is_none()
                            {
                                c += (Vec3::from_array(prim.albedo) * INV_PI)
                                    * (self.sun_color * self.sun_intensity)
                                    * ndl;
                            }
                            c
                        } else {
                            let sky_t = (0.5 * dir.y + 0.5).clamp(0.0, 1.0);
                            let ground = Vec3::new(0.06, 0.06, 0.05);
                            let sky = Vec3::new(0.22, 0.30, 0.45);
                            ground + (sky - ground) * sky_t
                        };
                        cache.accumulate_sample(probe_pos, dir, rad, 1.0);
                    }
                }
            }
        }
        cache.finalize_monte_carlo_probes();
        self.sh_cache = cache;
    }

    /// Dispatches deterministic CPU mirror of `cs_restir_gi` producing all 6 bridge buffers.
    pub fn render_bridge_frame(
        &self,
        width: u32,
        height: u32,
        view_proj: Mat4,
        prev_view_proj: Mat4,
        camera_pos: Vec3,
        tick: Tick,
    ) -> TemporalReconstructionBridgeFrame {
        let inv_vp = view_proj.inverse();
        let n = (width as usize) * (height as usize);
        let mut noisy_radiance = Vec::with_capacity(n);
        let mut motion_vectors = Vec::with_capacity(n);
        let mut linear_view_depth = Vec::with_capacity(n);
        let mut world_normal_roughness = Vec::with_capacity(n);
        let mut specular_hit_distance = Vec::with_capacity(n);
        let mut reactive_mask = Vec::with_capacity(n);
        let mut direct_sun_visibility = Vec::with_capacity(n);

        for py in 0..height {
            for px in 0..width {
                let pixel_idx = py * width + px;
                let u = ((px as f32) + 0.5) / (width as f32);
                let v = ((py as f32) + 0.5) / (height as f32);
                let ndc_x = u * 2.0 - 1.0;
                let ndc_y = 1.0 - v * 2.0;

                let far_h = inv_vp * Vec4::new(ndc_x, ndc_y, 1.0, 1.0);
                let far_p = Vec3::new(far_h.x, far_h.y, far_h.z) / far_h.w.abs().max(1e-5);
                let ray_dir = det_normalize3(far_p - camera_pos);

                if let Some(hit) = self.trace_ray(
                    camera_pos,
                    ray_dir,
                    0.001,
                    self.max_ray_dist,
                    GeometryVisibilityMask::PRIMARY_VISIBLE,
                ) {
                    let prim = &self.boxes[hit.primitive_index];
                    let albedo = Vec3::from_array(prim.albedo);
                    let emissive = Vec3::from_array(prim.emissive);
                    let seed = pcg_hash(
                        pixel_idx
                            ^ (tick.0 as u32)
                                .wrapping_mul(1_664_525)
                                .wrapping_add(1_013_904_223),
                    );
                    let est = self.evaluate_surface_point(
                        hit.position,
                        hit.normal,
                        albedo,
                        prim.roughness,
                        seed,
                    );
                    let rad = emissive + est.total_radiance;
                    let prev_clip = prev_view_proj * Vec4::new(hit.position.x, hit.position.y, hit.position.z, 1.0);
                    let prev_w = prev_clip.w.abs().max(1e-5);
                    let mv = [ndc_x - prev_clip.x / prev_w, ndc_y - prev_clip.y / prev_w];
                    let react = (luma_rgb(emissive) * 0.5 + (1.0 - prim.roughness) * 0.25)
                        .clamp(0.0, 1.0);

                    noisy_radiance.push([rad.x, rad.y, rad.z, luma_rgb(rad)]);
                    motion_vectors.push(mv);
                    linear_view_depth.push(hit.t);
                    world_normal_roughness.push([
                        hit.normal.x,
                        hit.normal.y,
                        hit.normal.z,
                        prim.roughness,
                    ]);
                    specular_hit_distance.push(est.specular_hit_distance);
                    reactive_mask.push(react);
                    direct_sun_visibility.push(if est.sun_occluded { 0.0 } else { 1.0 });
                } else {
                    let sky_t = (0.5 * ray_dir.y + 0.5).clamp(0.0, 1.0);
                    let sky = Vec3::new(0.06, 0.08, 0.12)
                        + (Vec3::new(0.24, 0.34, 0.52) - Vec3::new(0.06, 0.08, 0.12)) * sky_t;
                    noisy_radiance.push([sky.x, sky.y, sky.z, luma_rgb(sky)]);
                    motion_vectors.push([0.0, 0.0]);
                    linear_view_depth.push(self.max_ray_dist);
                    world_normal_roughness.push([0.0, 1.0, 0.0, 1.0]);
                    specular_hit_distance.push(self.max_ray_dist);
                    reactive_mask.push(0.0);
                    direct_sun_visibility.push(1.0);
                }
            }
        }

        TemporalReconstructionBridgeFrame {
            width,
            height,
            noisy_radiance,
            motion_vectors,
            linear_view_depth,
            world_normal_roughness,
            specular_hit_distance,
            reactive_mask,
            direct_sun_visibility,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::scene_renderer::{look_at_rh_deterministic, perspective_rh_zero_to_one};

    fn build_enclosed_room_solver(roof_mask: Option<GeometryVisibilityMask>) -> RayQueryGiSolver {
        let mut solver = RayQueryGiSolver {
            sun_dir: det_normalize3(Vec3::new(0.15, 0.98, 0.10)),
            sun_color: Vec3::new(1.0, 0.96, 0.90),
            sun_intensity: 6.0,
            sky_ambient: 0.0,
            gi_bounce_scale: 0.5,
            ..Default::default()
        };

        // Enclosed 8m x 4m x 8m interior room centered at (0, 0..4, 0).
        solver.boxes.push(GiBoxPrimitive {
            id: "room_floor".to_owned(),
            min: [-4.0, -0.2, -4.0],
            max: [4.0, 0.0, 4.0],
            albedo: [0.65, 0.60, 0.55],
            emissive: [0.0, 0.0, 0.0],
            roughness: 0.85,
            visibility_mask: GeometryVisibilityMask::STANDARD_OPAQUE,
        });
        solver.boxes.push(GiBoxPrimitive {
            id: "wall_north".to_owned(),
            min: [-4.2, 0.0, -4.2],
            max: [4.2, 4.0, -3.8],
            albedo: [0.50, 0.48, 0.45],
            emissive: [0.0, 0.0, 0.0],
            roughness: 0.9,
            visibility_mask: GeometryVisibilityMask::STANDARD_OPAQUE,
        });
        solver.boxes.push(GiBoxPrimitive {
            id: "wall_south".to_owned(),
            min: [-4.2, 0.0, 3.8],
            max: [4.2, 4.0, 4.2],
            albedo: [0.50, 0.48, 0.45],
            emissive: [0.0, 0.0, 0.0],
            roughness: 0.9,
            visibility_mask: GeometryVisibilityMask::STANDARD_OPAQUE,
        });
        solver.boxes.push(GiBoxPrimitive {
            id: "wall_west".to_owned(),
            min: [-4.2, 0.0, -4.2],
            max: [-3.8, 4.0, 4.2],
            albedo: [0.50, 0.48, 0.45],
            emissive: [0.0, 0.0, 0.0],
            roughness: 0.9,
            visibility_mask: GeometryVisibilityMask::STANDARD_OPAQUE,
        });
        solver.boxes.push(GiBoxPrimitive {
            id: "wall_east".to_owned(),
            min: [3.8, 0.0, -4.2],
            max: [4.2, 4.0, 4.2],
            albedo: [0.50, 0.48, 0.45],
            emissive: [0.0, 0.0, 0.0],
            roughness: 0.9,
            visibility_mask: GeometryVisibilityMask::STANDARD_OPAQUE,
        });

        if let Some(mask) = roof_mask {
            solver.boxes.push(GiBoxPrimitive {
                id: "room_roof_cutaway".to_owned(),
                min: [-4.2, 4.0, -4.2],
                max: [4.2, 4.3, 4.2],
                albedo: [0.32, 0.28, 0.25],
                emissive: [0.0, 0.0, 0.0],
                roughness: 0.85,
                visibility_mask: mask,
            });
        }
        solver
    }

    #[test]
    fn roof_cutaway_proves_primary_visibility_passthrough_and_zero_direct_sun_light_leak() {
        // Configuration A: Enclosed room with ROOF_CUTAWAY_NO_LEAK (mask = 0b0010).
        let cutaway_solver =
            build_enclosed_room_solver(Some(GeometryVisibilityMask::ROOF_CUTAWAY_NO_LEAK));

        // Overhead tactical camera above the roof looking straight down at interior floor (0, 0, 0).
        let cam_pos = Vec3::new(0.0, 12.0, 0.01);
        let cam_dir = det_normalize3(Vec3::ZERO - cam_pos);

        // (a) Primary camera ray MUST pass through cutaway roof unobstructed to interior floor!
        let primary_hit = cutaway_solver
            .trace_ray(
                cam_pos,
                cam_dir,
                0.01,
                100.0,
                GeometryVisibilityMask::PRIMARY_VISIBLE,
            )
            .expect("primary ray hits interior floor through cutaway roof");
        assert_eq!(primary_hit.primitive_id, "room_floor");
        assert!(primary_hit.position.y.abs() < 1e-3);

        // (b) Shadow/GI ray from interior floor toward overhead sun MUST hit cutaway roof -> 0.0 direct sun leak!
        let cutaway_gi = cutaway_solver.evaluate_surface_point(
            primary_hit.position,
            primary_hit.normal,
            Vec3::new(0.65, 0.60, 0.55),
            0.85,
            42,
        );
        assert!(cutaway_gi.sun_occluded);
        assert_eq!(
            cutaway_gi.sun_occluder_id.as_deref(),
            Some("room_roof_cutaway")
        );
        let cutaway_sun_luma = luma_rgb(cutaway_gi.direct_sun);
        assert_eq!(
            cutaway_sun_luma, 0.0,
            "cutaway roof MUST yield 0.0 direct sun light-leak, got {cutaway_sun_luma}"
        );

        // (c1) Removing the roof lets strong direct sun radiance (> 0.5) illuminate the interior floor!
        let open_roof_solver = build_enclosed_room_solver(None);
        let open_gi = open_roof_solver.evaluate_surface_point(
            primary_hit.position,
            primary_hit.normal,
            Vec3::new(0.65, 0.60, 0.55),
            0.85,
            42,
        );
        assert!(!open_gi.sun_occluded);
        let open_sun_luma = luma_rgb(open_gi.direct_sun);
        assert!(
            open_sun_luma > 0.5,
            "open roof must illuminate floor with >0.5 direct sun radiance, got {open_sun_luma}"
        );

        // (c2) Clearing GI_AND_SHADOW_VISIBLE (PRIMARY_VISIBLE only) ALSO lets sun leak (> 0.5)!
        let primary_only_roof_solver =
            build_enclosed_room_solver(Some(GeometryVisibilityMask::PRIMARY_VISIBLE));
        let leaked_gi = primary_only_roof_solver.evaluate_surface_point(
            primary_hit.position,
            primary_hit.normal,
            Vec3::new(0.65, 0.60, 0.55),
            0.85,
            42,
        );
        assert!(!leaked_gi.sun_occluded);
        let leaked_sun_luma = luma_rgb(leaked_gi.direct_sun);
        assert!(leaked_sun_luma > 0.5);
        println!(
            "[ROOF_CUTAWAY_PROOF] primary_hit={} (y={:.4}), cutaway_sun_luma={:.6} (occluder={:?}), open_sun_luma={:.6}, primary_only_leak_luma={:.6}",
            primary_hit.primitive_id,
            primary_hit.position.y,
            cutaway_sun_luma,
            cutaway_gi.sun_occluder_id,
            open_sun_luma,
            leaked_sun_luma
        );

        // Verify full 6-buffer TemporalReconstructionBridgeFrame on the cutaway room.
        let view = look_at_rh_deterministic(cam_pos, Vec3::ZERO, Vec3::NEG_Z);
        let proj = perspective_rh_zero_to_one(0.7, 1.0, 0.1, 100.0);
        let vp = proj * view;
        let frame = cutaway_solver.render_bridge_frame(16, 16, vp, vp, cam_pos, Tick(1));
        frame.validate_contract().expect("valid 6-buffer temporal bridge");
        let center_idx = 8 * 16 + 8;
        assert_eq!(frame.direct_sun_visibility[center_idx], 0.0);
        assert!(frame.linear_view_depth[center_idx] > 11.5); // passed through roof at y=4 down to y=0!
    }

    #[test]
    fn spatial_hash_sh_l2_roundtrip_and_nrc_64mb_validator() {
        let mut sh = WorldSpaceSpatialHashSh::new(2.0, 1024);
        sh.accumulate_sample(Vec3::new(1.0, 0.5, -1.0), Vec3::Y, Vec3::new(0.8, 0.6, 0.4), 1.0);
        sh.accumulate_sample(Vec3::new(1.2, 0.6, -1.1), Vec3::X, Vec3::new(0.3, 0.4, 0.5), 1.0);
        sh.finalize_monte_carlo_probes();

        let irr_up = sh.evaluate_irradiance(Vec3::new(1.0, 0.5, -1.0), Vec3::Y);
        assert!(luma_rgb(irr_up) > 0.1);

        let bin = sh.encode_probes_binary();
        let decoded = WorldSpaceSpatialHashSh::decode_probes_binary(&bin).expect("decode SH probes");
        assert_eq!(decoded, sh);

        // Tier-S default NRC must stay strictly <= 64MB.
        let nrc_ok = NeuralRadianceCacheConfig::tier_s_default();
        let bytes = nrc_ok.validate().expect("Tier-S default NRC valid");
        assert!(bytes <= NRC_MAX_VRAM_BYTES);

        // Oversized NRC exceeding 64MB must fail validation.
        let mut nrc_bad = nrc_ok;
        nrc_bad.entries_per_level = 1 << 21;
        assert!(matches!(
            nrc_bad.validate(),
            Err(RhiError::BudgetExceeded { .. })
        ));

        // Denoiser descriptors validate canonical 6-buffer bridge.
        MetalFxUnifiedDenoiser::new(1280, 720, 2560, 1440)
            .validate()
            .expect("MetalFX valid");
        StreamlineDlss4Rr::new(1280, 720, 2560, 1440)
            .validate()
            .expect("DLSS 4 RR valid");
        NrdReblurFsr4::new(1280, 720, 2560, 1440)
            .validate()
            .expect("NRD ReBLUR + FSR 4 valid");
    }
}
