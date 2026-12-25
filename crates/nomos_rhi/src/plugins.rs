//! Phase 5 Optional Non-Blocking Gain Plugin Contracts (`nomos_rhi::plugins`).
//!
//! 1. [`Relightable2dgsHorizonSpec`] + [`ProxyHorizonMeshDescriptor`]: distant skyline-only
//!    (`>= 100.0 m`) 2D Gaussian Splatting backed by a proxy horizon mesh and L2 SH relighting.
//! 2. [`NeuralTextureCompressionPlugin`]: Tier-S opt-in `NTC` / `Neural Materials` strictly gated
//!    to `>= 16GB dGPU` or `>= 24GB UMA`, and hard-locked to `0 MB` on 8GB PC / WebGPU / Mobile.

use std::f32::consts::PI;

use glam::Vec3;
use nomos_core::math::DetMath;
use serde::{Deserialize, Serialize};

use crate::rayquery_gi::{sh_basis_l2, L2_SH_COEFF_COUNT};
use crate::RhiError;

/// Hard near-field exclusion floor for `Relightable 2DGS` splats (`100.0 m`).
pub const MIN_HORIZON_DISTANCE_M: f32 = 100.0;
/// Hard VRAM ceiling for optional `Relightable 2DGS` skyline plugins (`128 MiB`).
pub const MAX_2DGS_HORIZON_VRAM_BYTES: u64 = 128 * 1024 * 1024;
/// Compact per-splat GPU footprint (center, tangent axes, opacity, albedo, SH index).
pub const BYTES_PER_2DGS_SPLAT: u64 = 64;
/// Hard Tier-S VRAM ceiling for optional `NTC` / `Neural Materials` (`256 MiB`).
pub const NTC_TIER_S_MAX_VRAM_BYTES: u64 = 256 * 1024 * 1024;

#[inline]
fn det_normalize3(v: Vec3) -> Vec3 {
    let len = DetMath::sqrt_f32(v.x * v.x + v.y * v.y + v.z * v.z);
    if len <= 1e-12 { Vec3::Y } else { Vec3::new(v.x / len, v.y / len, v.z / len) }
}

/// Low-poly proxy horizon mesh backing a distant `>= 100 m` [`Relightable2dgsHorizonSpec`].
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct ProxyHorizonMeshDescriptor {
    pub mesh_id: String,
    pub min_distance_m: f32,
    pub max_distance_m: f32,
    pub vertex_count: u32,
    pub triangle_count: u32,
    pub casts_horizon_shadow: bool,
    pub proxy_mesh_blake3: [u8; 32],
}

impl ProxyHorizonMeshDescriptor {
    #[inline]
    pub const fn estimated_vram_bytes(&self) -> u64 {
        (self.vertex_count as u64)
            .saturating_mul(32)
            .saturating_add((self.triangle_count as u64).saturating_mul(12))
    }

    pub fn validate(&self) -> Result<(), RhiError> {
        if self.mesh_id.trim().is_empty() {
            return Err(RhiError::Validation("proxy mesh_id must be non-empty".to_owned()));
        }
        if !self.min_distance_m.is_finite() || !self.max_distance_m.is_finite() {
            return Err(RhiError::Validation("proxy horizon distances must be finite".to_owned()));
        }
        if self.min_distance_m < MIN_HORIZON_DISTANCE_M {
            return Err(RhiError::Validation(format!(
                "proxy '{}' min_distance_m ({:.2}m) < MIN_HORIZON_DISTANCE_M ({:.1}m)",
                self.mesh_id, self.min_distance_m, MIN_HORIZON_DISTANCE_M
            )));
        }
        if self.max_distance_m <= self.min_distance_m {
            return Err(RhiError::Validation(format!(
                "proxy '{}' max_distance_m must exceed min_distance_m",
                self.mesh_id
            )));
        }
        if self.vertex_count < 3 || self.triangle_count == 0 {
            return Err(RhiError::Validation(format!(
                "proxy '{}' requires >= 3 vertices and >= 1 triangle",
                self.mesh_id
            )));
        }
        if self.proxy_mesh_blake3 == [0u8; 32] {
            return Err(RhiError::Validation(format!(
                "proxy '{}' requires non-zero proxy_mesh_blake3",
                self.mesh_id
            )));
        }
        Ok(())
    }
}

/// Verified contract report produced by [`Relightable2dgsHorizonSpec::validate`].
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Relightable2dgsValidationReport {
    pub skyline_id: String,
    pub splat_count: u32,
    pub min_splat_distance_m: f32,
    pub estimated_vram_bytes: u64,
    pub vram_limit_bytes: u64,
    pub descriptor_blake3: [u8; 32],
}

/// Optional Phase 5 `Relightable 2DGS` distant skyline contract (`>= 100 m` horizon only).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Relightable2dgsHorizonSpec {
    pub skyline_id: String,
    pub min_splat_distance_m: f32,
    pub splat_count: u32,
    pub proxy_mesh: ProxyHorizonMeshDescriptor,
    pub relight_sh_l2: [[f32; 3]; L2_SH_COEFF_COUNT],
    pub vram_budget_bytes: u64,
}

impl Relightable2dgsHorizonSpec {
    /// Canonical distant Song-dynasty mountain skyline preset (`140 m .. 4,500 m`).
    pub fn song_mountain_skyline_default() -> Self {
        let mut relight_sh_l2 = [[0.0_f32; 3]; L2_SH_COEFF_COUNT];
        relight_sh_l2[0] = [0.42, 0.46, 0.54];
        relight_sh_l2[1] = [0.16, 0.19, 0.24];
        relight_sh_l2[2] = [0.05, 0.04, 0.03];
        relight_sh_l2[3] = [0.08, 0.06, 0.04];
        relight_sh_l2[6] = [0.03, 0.03, 0.04];

        Self {
            skyline_id: "qinghe_north_ridge_skyline_v1".to_owned(),
            min_splat_distance_m: 140.0,
            splat_count: 131_072,
            proxy_mesh: ProxyHorizonMeshDescriptor {
                mesh_id: "qinghe_north_ridge_proxy_v1".to_owned(),
                min_distance_m: 120.0,
                max_distance_m: 4_500.0,
                vertex_count: 4_096,
                triangle_count: 6_144,
                casts_horizon_shadow: true,
                proxy_mesh_blake3: *blake3::hash(b"NOMOS_PROXY_HORIZON_QINGHE_V1").as_bytes(),
            },
            relight_sh_l2,
            vram_budget_bytes: 32 * 1024 * 1024,
        }
    }

    #[inline]
    pub const fn estimated_vram_bytes(&self) -> u64 {
        (self.splat_count as u64)
            .saturating_mul(BYTES_PER_2DGS_SPLAT)
            .saturating_add(self.proxy_mesh.estimated_vram_bytes())
    }

    pub fn descriptor_blake3(&self) -> [u8; 32] {
        let mut h = blake3::Hasher::new();
        h.update(b"NOMOS_RELIGHTABLE_2DGS_HORIZON_V1");
        h.update(&(self.skyline_id.len() as u32).to_le_bytes());
        h.update(self.skyline_id.as_bytes());
        h.update(&DetMath::canonicalize_f32(self.min_splat_distance_m).to_bits().to_le_bytes());
        h.update(&self.splat_count.to_le_bytes());
        h.update(&self.vram_budget_bytes.to_le_bytes());
        h.update(&(self.proxy_mesh.mesh_id.len() as u32).to_le_bytes());
        h.update(self.proxy_mesh.mesh_id.as_bytes());
        h.update(&DetMath::canonicalize_f32(self.proxy_mesh.min_distance_m).to_bits().to_le_bytes());
        h.update(&DetMath::canonicalize_f32(self.proxy_mesh.max_distance_m).to_bits().to_le_bytes());
        h.update(&self.proxy_mesh.vertex_count.to_le_bytes());
        h.update(&self.proxy_mesh.triangle_count.to_le_bytes());
        h.update(&[u8::from(self.proxy_mesh.casts_horizon_shadow)]);
        h.update(&self.proxy_mesh.proxy_mesh_blake3);
        for rgb in &self.relight_sh_l2 {
            for &ch in rgb {
                h.update(&DetMath::canonicalize_f32(ch).to_bits().to_le_bytes());
            }
        }
        *h.finalize().as_bytes()
    }

    pub fn validate(&self) -> Result<Relightable2dgsValidationReport, RhiError> {
        if self.skyline_id.trim().is_empty() || !self.min_splat_distance_m.is_finite() {
            return Err(RhiError::Validation("invalid skyline_id or non-finite splat distance".to_owned()));
        }
        if self.min_splat_distance_m < MIN_HORIZON_DISTANCE_M {
            return Err(RhiError::Validation(format!(
                "2DGS splat distance {:.2}m violates horizon-only floor (>= {:.1}m)",
                self.min_splat_distance_m, MIN_HORIZON_DISTANCE_M
            )));
        }
        if self.splat_count == 0 {
            return Err(RhiError::Validation("splat_count must be > 0".to_owned()));
        }
        self.proxy_mesh.validate()?;
        if self.min_splat_distance_m < self.proxy_mesh.min_distance_m
            || self.min_splat_distance_m > self.proxy_mesh.max_distance_m
        {
            return Err(RhiError::Validation(
                "min_splat_distance_m must lie within proxy horizon depth range".to_owned(),
            ));
        }
        if self.relight_sh_l2.iter().flatten().any(|v| !v.is_finite()) {
            return Err(RhiError::Validation("non-finite L2 SH relighting coefficient".to_owned()));
        }
        if self.vram_budget_bytes == 0 {
            return Err(RhiError::Validation("vram_budget_bytes must be > 0".to_owned()));
        }
        let hard_limit = self.vram_budget_bytes.min(MAX_2DGS_HORIZON_VRAM_BYTES);
        let estimated = self.estimated_vram_bytes();
        if estimated > hard_limit {
            return Err(RhiError::BudgetExceeded { actual_bytes: estimated, limit_bytes: hard_limit });
        }
        Ok(Relightable2dgsValidationReport {
            skyline_id: self.skyline_id.clone(),
            splat_count: self.splat_count,
            min_splat_distance_m: self.min_splat_distance_m,
            estimated_vram_bytes: estimated,
            vram_limit_bytes: hard_limit,
            descriptor_blake3: self.descriptor_blake3(),
        })
    }

    /// Evaluates deterministic cosine-convolved L2 SH sky irradiance + directional sun relighting.
    pub fn evaluate_relight_irradiance(
        &self,
        surface_normal: Vec3,
        sun_dir: Vec3,
        sun_color: Vec3,
    ) -> Vec3 {
        let n = det_normalize3(surface_normal);
        let l = det_normalize3(sun_dir);
        let basis = sh_basis_l2(n);
        const A0: f32 = PI;
        const A1: f32 = 2.0 * PI / 3.0;
        const A2: f32 = PI * 0.25;
        let conv = [A0, A1, A1, A1, A2, A2, A2, A2, A2];

        let mut irr = Vec3::ZERO;
        for i in 0..L2_SH_COEFF_COUNT {
            let w = basis[i] * conv[i];
            irr.x += self.relight_sh_l2[i][0] * w;
            irr.y += self.relight_sh_l2[i][1] * w;
            irr.z += self.relight_sh_l2[i][2] * w;
        }
        let n_dot_l = n.dot(l).max(0.0);
        Vec3::new(
            DetMath::canonicalize_f32(irr.x.max(0.0) + sun_color.x.max(0.0) * n_dot_l),
            DetMath::canonicalize_f32(irr.y.max(0.0) + sun_color.y.max(0.0) * n_dot_l),
            DetMath::canonicalize_f32(irr.z.max(0.0) + sun_color.z.max(0.0) * n_dot_l),
        )
    }
}

/// Hardware VRAM tier classification for optional Tier-S neural material plugins.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
pub enum RhiVramTier {
    Pc8GbDgpu,
    WebGpuBrowser,
    MobileDevice,
    Pc12GbDgpu,
    Mac16GbUma,
    Pc16GbPlusDgpu,
    Mac24GbPlusUma,
}

impl RhiVramTier {
    /// Returns `true` ONLY on Tier-S high-VRAM hardware (`>= 16GB dGPU` or `>= 24GB UMA`).
    #[inline]
    pub const fn supports_tier_s_neural_materials(self) -> bool {
        matches!(self, Self::Pc16GbPlusDgpu | Self::Mac24GbPlusUma)
    }

    /// Hard VRAM ceiling for NTC (`0` on 8GB PC, WebGPU, Mobile, 12GB dGPU, 16GB UMA).
    #[inline]
    pub const fn ntc_vram_cap_bytes(self) -> u64 {
        if self.supports_tier_s_neural_materials() { NTC_TIER_S_MAX_VRAM_BYTES } else { 0 }
    }
}

/// Resolved activation state for [`NeuralTextureCompressionPlugin`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct NtcActivationState {
    pub tier: RhiVramTier,
    pub active: bool,
    pub allocated_vram_bytes: u64,
    pub fallback_standard_bc7_astc: bool,
    pub descriptor_blake3: [u8; 32],
}

/// Optional Phase 5 `NTC` / `Neural Materials` Tier-S opt-in plugin (`0 MB` on 8GB/WebGPU/Mobile).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct NeuralTextureCompressionPlugin {
    pub enabled_opt_in: bool,
    pub material_sets: u32,
    pub latent_channels: u32,
    pub latent_grid_dim: u32,
    pub mlp_hidden_width: u32,
    pub mlp_hidden_layers: u32,
    pub vram_budget_bytes: u64,
}

impl NeuralTextureCompressionPlugin {
    pub const fn tier_s_opt_in_default() -> Self {
        Self {
            enabled_opt_in: true,
            material_sets: 16,
            latent_channels: 8,
            latent_grid_dim: 256,
            mlp_hidden_width: 64,
            mlp_hidden_layers: 3,
            vram_budget_bytes: 64 * 1024 * 1024,
        }
    }

    pub const fn disabled() -> Self {
        Self {
            enabled_opt_in: false,
            material_sets: 0,
            latent_channels: 0,
            latent_grid_dim: 0,
            mlp_hidden_width: 0,
            mlp_hidden_layers: 0,
            vram_budget_bytes: 0,
        }
    }

    pub const fn estimated_vram_bytes(&self) -> u64 {
        if !self.enabled_opt_in {
            return 0;
        }
        let texels = (self.latent_grid_dim as u64).saturating_mul(self.latent_grid_dim as u64);
        let latent_bytes = (self.material_sets as u64)
            .saturating_mul(texels)
            .saturating_mul(self.latent_channels as u64)
            .saturating_mul(2);
        let w = self.mlp_hidden_width as u64;
        let mlp_params = (self.latent_channels as u64)
            .saturating_mul(w)
            .saturating_add((self.mlp_hidden_layers.saturating_sub(1) as u64).saturating_mul(w).saturating_mul(w))
            .saturating_add(w.saturating_mul(12));
        latent_bytes.saturating_add((self.material_sets as u64).saturating_mul(mlp_params).saturating_mul(2))
    }

    pub fn descriptor_blake3(&self) -> [u8; 32] {
        let mut h = blake3::Hasher::new();
        h.update(b"NOMOS_NTC_NEURAL_MATERIALS_V1");
        h.update(&[u8::from(self.enabled_opt_in)]);
        for val in [
            self.material_sets,
            self.latent_channels,
            self.latent_grid_dim,
            self.mlp_hidden_width,
            self.mlp_hidden_layers,
        ] {
            h.update(&val.to_le_bytes());
        }
        h.update(&self.vram_budget_bytes.to_le_bytes());
        *h.finalize().as_bytes()
    }

    pub fn validate_for_tier(&self, tier: RhiVramTier) -> Result<NtcActivationState, RhiError> {
        let digest = self.descriptor_blake3();
        if !self.enabled_opt_in {
            return Ok(NtcActivationState {
                tier,
                active: false,
                allocated_vram_bytes: 0,
                fallback_standard_bc7_astc: true,
                descriptor_blake3: digest,
            });
        }
        if self.material_sets == 0
            || self.latent_channels == 0
            || self.latent_grid_dim == 0
            || self.mlp_hidden_width == 0
            || self.mlp_hidden_layers == 0
        {
            return Err(RhiError::Validation("NTC dimensions must be non-zero".to_owned()));
        }
        let estimated = self.estimated_vram_bytes();
        let tier_cap = tier.ntc_vram_cap_bytes();
        if tier_cap == 0 {
            return Err(RhiError::BudgetExceeded { actual_bytes: estimated, limit_bytes: 0 });
        }
        let hard_limit = self.vram_budget_bytes.min(tier_cap);
        if hard_limit == 0 || estimated > hard_limit {
            return Err(RhiError::BudgetExceeded { actual_bytes: estimated, limit_bytes: hard_limit });
        }
        Ok(NtcActivationState {
            tier,
            active: true,
            allocated_vram_bytes: estimated,
            fallback_standard_bc7_astc: false,
            descriptor_blake3: digest,
        })
    }

    pub fn resolve_non_blocking(&self, tier: RhiVramTier) -> NtcActivationState {
        self.validate_for_tier(tier).unwrap_or(NtcActivationState {
            tier,
            active: false,
            allocated_vram_bytes: 0,
            fallback_standard_bc7_astc: true,
            descriptor_blake3: self.descriptor_blake3(),
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn horizon_2dgs_rejects_near_field_under_100m_and_missing_proxy() {
        let mut near_splat = Relightable2dgsHorizonSpec::song_mountain_skyline_default();
        near_splat.min_splat_distance_m = 99.5;
        assert!(matches!(near_splat.validate(), Err(RhiError::Validation(_))));

        let mut near_proxy = Relightable2dgsHorizonSpec::song_mountain_skyline_default();
        near_proxy.proxy_mesh.min_distance_m = 45.0;
        assert!(matches!(near_proxy.validate(), Err(RhiError::Validation(_))));

        let mut empty_proxy = Relightable2dgsHorizonSpec::song_mountain_skyline_default();
        empty_proxy.proxy_mesh.triangle_count = 0;
        assert!(matches!(empty_proxy.validate(), Err(RhiError::Validation(_))));

        let mut over_budget = Relightable2dgsHorizonSpec::song_mountain_skyline_default();
        over_budget.vram_budget_bytes = 1024;
        assert!(matches!(over_budget.validate(), Err(RhiError::BudgetExceeded { .. })));
    }

    #[test]
    fn horizon_2dgs_validates_skyline_relighting_and_deterministic_blake3() {
        let spec = Relightable2dgsHorizonSpec::song_mountain_skyline_default();
        let rep_a = spec.validate().expect("valid >=100m skyline");
        let rep_b = spec.validate().expect("deterministic repeat");
        assert_eq!(rep_a.descriptor_blake3, rep_b.descriptor_blake3);
        assert!(rep_a.min_splat_distance_m >= MIN_HORIZON_DISTANCE_M);
        assert!(rep_a.estimated_vram_bytes <= rep_a.vram_limit_bytes);

        let noon = spec.evaluate_relight_irradiance(Vec3::Y, Vec3::new(0.2, 0.95, 0.2), Vec3::new(1.0, 0.95, 0.88));
        let backlit = spec.evaluate_relight_irradiance(Vec3::NEG_Y, Vec3::new(0.2, 0.95, 0.2), Vec3::new(1.0, 0.95, 0.88));
        assert!(noon.x.is_finite() && noon.x > backlit.x && noon.y > backlit.y);
    }

    #[test]
    fn ntc_plugin_enforces_tier_s_gating_and_zero_mb_on_8gb_webgpu_mobile() {
        let ntc = NeuralTextureCompressionPlugin::tier_s_opt_in_default();
        for tier in [RhiVramTier::Pc16GbPlusDgpu, RhiVramTier::Mac24GbPlusUma] {
            let state = ntc.validate_for_tier(tier).expect("Tier-S admits NTC");
            assert!(state.active && !state.fallback_standard_bc7_astc);
            assert!(state.allocated_vram_bytes > 0 && state.allocated_vram_bytes <= ntc.vram_budget_bytes);
        }
        for blocked in [
            RhiVramTier::Pc8GbDgpu,
            RhiVramTier::WebGpuBrowser,
            RhiVramTier::MobileDevice,
            RhiVramTier::Pc12GbDgpu,
            RhiVramTier::Mac16GbUma,
        ] {
            assert!(matches!(ntc.validate_for_tier(blocked), Err(RhiError::BudgetExceeded { limit_bytes: 0, .. })));
            let resolved = ntc.resolve_non_blocking(blocked);
            assert!(!resolved.active && resolved.allocated_vram_bytes == 0 && resolved.fallback_standard_bc7_astc);
        }
        let off = NeuralTextureCompressionPlugin::disabled()
            .validate_for_tier(RhiVramTier::Pc8GbDgpu)
            .expect("disabled NTC allowed on 8GB");
        assert!(!off.active && off.allocated_vram_bytes == 0);
    }
}
