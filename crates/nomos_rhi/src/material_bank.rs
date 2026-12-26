//! Deterministic 16-layer OpenPBR material texture bank (`Texture2DArray`) for Nomos Engine.
//!
//! Stores tightly packed `RGBA8` albedo (linear-calibrated de-lighted), tangent-space normal,
//! and ORM (`R=AO, G=Roughness, B=Metallic, A=WetPuddleMask`) layers across 16 semantic slots
//! (`SongMaterialId`). Procedural synthesis uses pure integer hashing + [`DetMath`] so output
//! is bit-exact across macOS ARM64, Linux/Windows x86_64, and `wasm32-unknown-unknown`.

use std::sync::{Arc, OnceLock};

#[cfg(not(target_arch = "wasm32"))]
use std::path::Path;

use nomos_core::math::DetMath;
use serde::{Deserialize, Serialize};

/// Fixed layer count of the engine-wide OpenPBR `Texture2DArray` bank.
pub const PBR_MATERIAL_LAYER_COUNT: usize = 16;

/// Default square texture resolution per material layer (`256x256`).
pub const DEFAULT_MATERIAL_TEX_SIZE: u32 = 256;

/// Canonical 16-slot material IDs matching `g_albedo_array` / `g_normal_array` / `g_orm_array`.
#[repr(u32)]
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub enum SongMaterialId {
    WetBlueFlagstone = 0,
    AgedCamphorTimber = 1,
    VermilionLacquer = 2,
    RammedEarthLime = 3,
    WovenCrateWood = 4,
    OiledLanternPaper = 5,
    JinIronLamellar = 6,
    SongNightCloak = 7,
    SongSlateRoofTile = 8,
    CarvedLimestone = 9,
    PatinatedBronze = 10,
    TacticalOverlayClean = 11,
    DarkPineFoliage = 12,
    HempGrainSack = 13,
    CharredBrazierEmber = 14,
    BarricadeTimberSteel = 15,
}

impl SongMaterialId {
    /// Ordered table of all 16 material IDs matching array layer indices `0..16`.
    pub const ALL: [Self; PBR_MATERIAL_LAYER_COUNT] = [
        Self::WetBlueFlagstone,
        Self::AgedCamphorTimber,
        Self::VermilionLacquer,
        Self::RammedEarthLime,
        Self::WovenCrateWood,
        Self::OiledLanternPaper,
        Self::JinIronLamellar,
        Self::SongNightCloak,
        Self::SongSlateRoofTile,
        Self::CarvedLimestone,
        Self::PatinatedBronze,
        Self::TacticalOverlayClean,
        Self::DarkPineFoliage,
        Self::HempGrainSack,
        Self::CharredBrazierEmber,
        Self::BarricadeTimberSteel,
    ];

    /// Stable filesystem slug used for `<dir>/<name>_{albedo,normal,orm}.png` overrides.
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::WetBlueFlagstone => "wet_blue_flagstone",
            Self::AgedCamphorTimber => "aged_camphor_timber",
            Self::VermilionLacquer => "vermilion_lacquer",
            Self::RammedEarthLime => "rammed_earth_lime",
            Self::WovenCrateWood => "woven_crate_wood",
            Self::OiledLanternPaper => "oiled_lantern_paper",
            Self::JinIronLamellar => "jin_iron_lamellar",
            Self::SongNightCloak => "song_night_cloak",
            Self::SongSlateRoofTile => "song_slate_roof_tile",
            Self::CarvedLimestone => "carved_limestone",
            Self::PatinatedBronze => "patinated_bronze",
            Self::TacticalOverlayClean => "tactical_overlay_clean",
            Self::DarkPineFoliage => "dark_pine_foliage",
            Self::HempGrainSack => "hemp_grain_sack",
            Self::CharredBrazierEmber => "charred_brazier_ember",
            Self::BarricadeTimberSteel => "barricade_timber_steel",
        }
    }

    /// Maps an arbitrary glTF / prefab material name substring to a canonical [`SongMaterialId`].
    pub fn from_name_hint(name: &str) -> Self {
        let lower = name.to_ascii_lowercase();
        if lower.contains("tactical") || lower.contains("overlay") || lower.contains("beacon") {
            Self::TacticalOverlayClean
        } else if lower.contains("flagstone") || lower.contains("stone_floor") || lower.contains("courtyard") {
            Self::WetBlueFlagstone
        } else if lower.contains("roof") || lower.contains("tile") || lower.contains("slate") || lower.contains("eave") {
            Self::SongSlateRoofTile
        } else if lower.contains("vermilion") || lower.contains("lacquer") || lower.contains("dougong") {
            Self::VermilionLacquer
        } else if lower.contains("lantern") || lower.contains("paper") {
            Self::OiledLanternPaper
        } else if lower.contains("ember") || lower.contains("brazier") || lower.contains("coal") || lower.contains("charred") {
            Self::CharredBrazierEmber
        } else if lower.contains("barricade") {
            Self::BarricadeTimberSteel
        } else if lower.contains("crate") || lower.contains("chest") {
            Self::WovenCrateWood
        } else if lower.contains("sack") || lower.contains("burlap") || lower.contains("hemp") || lower.contains("grain") {
            Self::HempGrainSack
        } else if lower.contains("foliage") || lower.contains("pine") || lower.contains("bamboo") || lower.contains("leaf") {
            Self::DarkPineFoliage
        } else if lower.contains("bronze") || lower.contains("brass") || lower.contains("copper") {
            Self::PatinatedBronze
        } else if lower.contains("iron") || lower.contains("armor") || lower.contains("lamellar") || lower.contains("steel") || lower.contains("metal") {
            Self::JinIronLamellar
        } else if lower.contains("cloak") || lower.contains("cloth") || lower.contains("fabric") || lower.contains("silk") || lower.contains("scout") {
            Self::SongNightCloak
        } else if lower.contains("limestone") || lower.contains("pillar") || lower.contains("plinth") || lower.contains("stone") {
            Self::CarvedLimestone
        } else if lower.contains("rammed") || lower.contains("earth") || lower.contains("plaster") || lower.contains("wall") {
            Self::RammedEarthLime
        } else if lower.contains("timber") || lower.contains("wood") || lower.contains("camphor") || lower.contains("beam") {
            Self::AgedCamphorTimber
        } else {
            Self::CarvedLimestone
        }
    }
}

/// One mipmap level across all layers of a [`PbrMaterialBank`] `Texture2DArray`.
#[derive(Clone, Debug)]
pub struct PbrMaterialBankMipLevel {
    pub size: u32,
    pub albedo_rgba8: Vec<u8>,
    pub normal_rgba8: Vec<u8>,
    pub orm_rgba8: Vec<u8>,
}

/// Complete deterministic mipmap chain (`tex_size -> 1`) across all layers of a [`PbrMaterialBank`].
#[derive(Clone, Debug)]
pub struct PbrMaterialBankMipChain {
    pub layer_count: u32,
    pub levels: Vec<PbrMaterialBankMipLevel>,
}

/// Shared 16-layer OpenPBR `Texture2DArray` bank uploaded once per BLAKE3 hash by GPU backends.
#[derive(Clone, Debug)]
pub struct PbrMaterialBank {
    pub tex_size: u32,
    pub layer_count: u32,
    pub albedo_layers_rgba8: Vec<u8>,
    pub normal_layers_rgba8: Vec<u8>,
    pub orm_layers_rgba8: Vec<u8>,
    pub content_blake3: [u8; 32],
}

impl PbrMaterialBank {
    /// Returns the cached default procedural Northern Song 16-layer OpenPBR bank (`256x256`).
    pub fn default_song_night_bank() -> Arc<Self> {
        static BANK: OnceLock<Arc<PbrMaterialBank>> = OnceLock::new();
        Arc::clone(BANK.get_or_init(|| Arc::new(Self::generate_song_night_bank(DEFAULT_MATERIAL_TEX_SIZE))))
    }

    /// Generates a deterministic Northern Song 16-layer OpenPBR bank at square resolution `tex_size`.
    pub fn generate_song_night_bank(tex_size: u32) -> Self {
        let size = tex_size.max(8);
        let layer_count = PBR_MATERIAL_LAYER_COUNT as u32;
        let per_layer_bytes = (size as usize) * (size as usize) * 4;
        let total_bytes = per_layer_bytes * PBR_MATERIAL_LAYER_COUNT;

        let mut albedo_layers_rgba8 = vec![255_u8; total_bytes];
        let mut normal_layers_rgba8 = vec![0_u8; total_bytes];
        let mut orm_layers_rgba8 = vec![0_u8; total_bytes];

        for mat in SongMaterialId::ALL {
            let offset = (mat as usize) * per_layer_bytes;
            let (alb, nrm, orm) = synthesize_layer(mat, size);
            albedo_layers_rgba8[offset..offset + per_layer_bytes].copy_from_slice(&alb);
            normal_layers_rgba8[offset..offset + per_layer_bytes].copy_from_slice(&nrm);
            orm_layers_rgba8[offset..offset + per_layer_bytes].copy_from_slice(&orm);
        }

        let content_blake3 = compute_bank_blake3(
            size,
            layer_count,
            &albedo_layers_rgba8,
            &normal_layers_rgba8,
            &orm_layers_rgba8,
        );

        Self {
            tex_size: size,
            layer_count,
            albedo_layers_rgba8,
            normal_layers_rgba8,
            orm_layers_rgba8,
            content_blake3,
        }
    }

    /// Loads optional PNG overrides (`<dir>/<slot>_{albedo,normal,orm}.png`) over the default
    /// procedural Northern Song bank, recomputing `content_blake3` deterministically.
    #[cfg(not(target_arch = "wasm32"))]
    pub fn load_from_dir_or_default(dir: &Path) -> Arc<Self> {
        if !dir.is_dir() {
            return Self::default_song_night_bank();
        }

        // Probe first existing override to decide uniform layer resolution (clamped to 256..=1024).
        let mut target_size = DEFAULT_MATERIAL_TEX_SIZE;
        let mut any_found = false;
        'probe: for mat in SongMaterialId::ALL {
            for suffix in ["albedo", "normal", "orm"] {
                let p = dir.join(format!("{}_{suffix}.png", mat.as_str()));
                if p.is_file() {
                    if let Ok((w, h, _)) = decode_png_rgba8(&p) {
                        target_size = w.max(h).clamp(DEFAULT_MATERIAL_TEX_SIZE, 1024);
                        any_found = true;
                        break 'probe;
                    }
                }
            }
        }
        if !any_found {
            return Self::default_song_night_bank();
        }

        let mut bank = Self::generate_song_night_bank(target_size);
        let per_layer_bytes = (target_size as usize) * (target_size as usize) * 4;
        for mat in SongMaterialId::ALL {
            let offset = (mat as usize) * per_layer_bytes;
            let name = mat.as_str();
            for (suffix, dst) in [
                ("albedo", &mut bank.albedo_layers_rgba8),
                ("normal", &mut bank.normal_layers_rgba8),
                ("orm", &mut bank.orm_layers_rgba8),
            ] {
                let path = dir.join(format!("{name}_{suffix}.png"));
                if path.is_file() {
                    if let Ok((w, h, mut px)) = decode_png_rgba8(&path) {
                        if w != target_size || h != target_size {
                            px = resize_bilinear_rgba8(&px, w, h, target_size, target_size);
                        }
                        if px.len() == per_layer_bytes {
                            dst[offset..offset + per_layer_bytes].copy_from_slice(&px);
                        }
                    }
                }
            }
        }
        bank.content_blake3 = compute_bank_blake3(
            bank.tex_size,
            bank.layer_count,
            &bank.albedo_layers_rgba8,
            &bank.normal_layers_rgba8,
            &bank.orm_layers_rgba8,
        );
        Arc::new(bank)
    }

    /// Returns a slice covering the RGBA8 albedo bytes for one material layer.
    pub fn albedo_slice(&self, mat: SongMaterialId) -> &[u8] {
        let len = (self.tex_size as usize) * (self.tex_size as usize) * 4;
        let off = (mat as usize) * len;
        &self.albedo_layers_rgba8[off..off + len]
    }

    /// Returns a slice covering the RGBA8 tangent-normal bytes for one material layer.
    pub fn normal_slice(&self, mat: SongMaterialId) -> &[u8] {
        let len = (self.tex_size as usize) * (self.tex_size as usize) * 4;
        let off = (mat as usize) * len;
        &self.normal_layers_rgba8[off..off + len]
    }

    /// Returns a slice covering the RGBA8 ORM (`AO, Rough, Metal, Puddle`) bytes for one layer.
    pub fn orm_slice(&self, mat: SongMaterialId) -> &[u8] {
        let len = (self.tex_size as usize) * (self.tex_size as usize) * 4;
        let off = (mat as usize) * len;
        &self.orm_layers_rgba8[off..off + len]
    }

    /// Number of mip levels from `self.tex_size` down to `1x1` (`256 -> 9`).
    pub fn mip_level_count(&self) -> u32 {
        self.tex_size.max(1).ilog2() + 1
    }

    /// Builds a deterministic full mipmap chain (`tex_size -> 1`) across all layers with:
    /// - Linear-space `2x2` box filtering for albedo and ORM AO/metallic/puddle channels;
    /// - Vector re-normalization for tangent-space normals;
    /// - Toksvig normal-variance roughness widening to prevent grazing specular aliasing.
    pub fn build_mip_chains(&self) -> PbrMaterialBankMipChain {
        let mut levels = Vec::with_capacity(self.mip_level_count() as usize);
        levels.push(PbrMaterialBankMipLevel {
            size: self.tex_size.max(1),
            albedo_rgba8: self.albedo_layers_rgba8.clone(),
            normal_rgba8: self.normal_layers_rgba8.clone(),
            orm_rgba8: self.orm_layers_rgba8.clone(),
        });

        let layer_count = self.layer_count as usize;
        while let Some(prev) = levels.last() {
            if prev.size <= 1 {
                break;
            }
            let prev_sz = prev.size as usize;
            let next_sz = (prev_sz / 2).max(1);
            let prev_layer_bytes = prev_sz * prev_sz * 4;
            let next_layer_bytes = next_sz * next_sz * 4;
            let total_bytes = next_layer_bytes * layer_count;

            let mut albedo_rgba8 = vec![0_u8; total_bytes];
            let mut normal_rgba8 = vec![0_u8; total_bytes];
            let mut orm_rgba8 = vec![0_u8; total_bytes];

            for layer in 0..layer_count {
                let src_base = layer * prev_layer_bytes;
                let dst_base = layer * next_layer_bytes;
                for y in 0..next_sz {
                    let sy0 = (y * 2).min(prev_sz - 1);
                    let sy1 = (y * 2 + 1).min(prev_sz - 1);
                    for x in 0..next_sz {
                        let sx0 = (x * 2).min(prev_sz - 1);
                        let sx1 = (x * 2 + 1).min(prev_sz - 1);
                        let i00 = src_base + (sy0 * prev_sz + sx0) * 4;
                        let i10 = src_base + (sy0 * prev_sz + sx1) * 4;
                        let i01 = src_base + (sy1 * prev_sz + sx0) * 4;
                        let i11 = src_base + (sy1 * prev_sz + sx1) * 4;
                        let dst = dst_base + (y * next_sz + x) * 4;

                        // Albedo (linear RGBA8): exact 2x2 box filter.
                        for c in 0..4 {
                            let s = u32::from(prev.albedo_rgba8[i00 + c])
                                + u32::from(prev.albedo_rgba8[i10 + c])
                                + u32::from(prev.albedo_rgba8[i01 + c])
                                + u32::from(prev.albedo_rgba8[i11 + c]);
                            albedo_rgba8[dst + c] = ((s + 2) / 4) as u8;
                        }

                        // Tangent-space normal: average vectors and re-normalize; measure length for Toksvig AA.
                        let mut nx = 0.0_f32;
                        let mut ny = 0.0_f32;
                        let mut nz = 0.0_f32;
                        for idx in [i00, i10, i01, i11] {
                            nx += (f32::from(prev.normal_rgba8[idx]) / 255.0) * 2.0 - 1.0;
                            ny += (f32::from(prev.normal_rgba8[idx + 1]) / 255.0) * 2.0 - 1.0;
                            nz += (f32::from(prev.normal_rgba8[idx + 2]) / 255.0) * 2.0 - 1.0;
                        }
                        nx *= 0.25;
                        ny *= 0.25;
                        nz *= 0.25;
                        let avg_len = DetMath::sqrt_f32((nx * nx + ny * ny + nz * nz).max(1e-10));
                        let inv_len = 1.0_f32 / avg_len.max(1e-5);
                        let round_u8 = |v: f32| -> u8 { (v.clamp(0.0, 1.0) * 255.0 + 0.5) as u8 };
                        normal_rgba8[dst] = round_u8(nx * inv_len * 0.5 + 0.5);
                        normal_rgba8[dst + 1] = round_u8(ny * inv_len * 0.5 + 0.5);
                        normal_rgba8[dst + 2] = round_u8(nz * inv_len * 0.5 + 0.5);
                        normal_rgba8[dst + 3] = 255;

                        // ORM: box-average AO/Metallic/Puddle; Toksvig roughness widening from normal dispersion.
                        let ao_s = u32::from(prev.orm_rgba8[i00])
                            + u32::from(prev.orm_rgba8[i10])
                            + u32::from(prev.orm_rgba8[i01])
                            + u32::from(prev.orm_rgba8[i11]);
                        let rough_s = u32::from(prev.orm_rgba8[i00 + 1])
                            + u32::from(prev.orm_rgba8[i10 + 1])
                            + u32::from(prev.orm_rgba8[i01 + 1])
                            + u32::from(prev.orm_rgba8[i11 + 1]);
                        let metal_s = u32::from(prev.orm_rgba8[i00 + 2])
                            + u32::from(prev.orm_rgba8[i10 + 2])
                            + u32::from(prev.orm_rgba8[i01 + 2])
                            + u32::from(prev.orm_rgba8[i11 + 2]);
                        let puddle_s = u32::from(prev.orm_rgba8[i00 + 3])
                            + u32::from(prev.orm_rgba8[i10 + 3])
                            + u32::from(prev.orm_rgba8[i01 + 3])
                            + u32::from(prev.orm_rgba8[i11 + 3]);

                        let avg_rough = (rough_s as f32) / (4.0 * 255.0);
                        let toksvig_var = ((1.0_f32 - avg_len.min(1.0)) / avg_len.max(0.25)) * 0.50;
                        let filtered_rough = DetMath::sqrt_f32((avg_rough * avg_rough + toksvig_var).clamp(0.0, 1.0));

                        orm_rgba8[dst] = ((ao_s + 2) / 4) as u8;
                        orm_rgba8[dst + 1] = round_u8(filtered_rough);
                        orm_rgba8[dst + 2] = ((metal_s + 2) / 4) as u8;
                        orm_rgba8[dst + 3] = ((puddle_s + 2) / 4) as u8;
                    }
                }
            }

            levels.push(PbrMaterialBankMipLevel {
                size: next_sz as u32,
                albedo_rgba8,
                normal_rgba8,
                orm_rgba8,
            });
        }

        PbrMaterialBankMipChain {
            layer_count: self.layer_count,
            levels,
        }
    }
}

fn compute_bank_blake3(
    tex_size: u32,
    layer_count: u32,
    albedo: &[u8],
    normal: &[u8],
    orm: &[u8],
) -> [u8; 32] {
    let mut hasher = blake3::Hasher::new();
    hasher.update(&tex_size.to_le_bytes());
    hasher.update(&layer_count.to_le_bytes());
    hasher.update(albedo);
    hasher.update(normal);
    hasher.update(orm);
    *hasher.finalize().as_bytes()
}

// -----------------------------------------------------------------------------
// Pure integer noise & tileable heightfield helpers (100% deterministic)
// -----------------------------------------------------------------------------

#[inline]
fn hash_u32(mut x: u32) -> u32 {
    x = x.wrapping_mul(0x27d4_eb2d);
    x ^= x >> 15;
    x = x.wrapping_mul(0x85eb_ca6b);
    x ^= x >> 13;
    x = x.wrapping_mul(0xc2b2_ae35);
    x ^ (x >> 16)
}

#[inline]
fn hash_2d_tileable(x: i32, y: i32, period: i32, seed: u32) -> f32 {
    let p = period.max(1);
    let tx = x.rem_euclid(p) as u32;
    let ty = y.rem_euclid(p) as u32;
    let h = hash_u32(tx.wrapping_mul(1973) ^ ty.wrapping_mul(9277) ^ seed.wrapping_mul(26699));
    (h & 0x00FF_FFFF) as f32 / 16_777_215.0
}

#[inline]
fn floor_f32(x: f32) -> f32 {
    DetMath::floor_f64(f64::from(x)) as f32
}

fn value_noise_tileable(u: f32, v: f32, freq: i32, seed: u32) -> f32 {
    let f = freq.max(1);
    let px = u * (f as f32);
    let py = v * (f as f32);
    let ix = floor_f32(px) as i32;
    let iy = floor_f32(py) as i32;
    let fx = px - (ix as f32);
    let fy = py - (iy as f32);
    let sx = fx * fx * (3.0 - 2.0 * fx);
    let sy = fy * fy * (3.0 - 2.0 * fy);

    let n00 = hash_2d_tileable(ix, iy, f, seed);
    let n10 = hash_2d_tileable(ix + 1, iy, f, seed);
    let n01 = hash_2d_tileable(ix, iy + 1, f, seed);
    let n11 = hash_2d_tileable(ix + 1, iy + 1, f, seed);
    let nx0 = n00 + (n10 - n00) * sx;
    let nx1 = n01 + (n11 - n01) * sx;
    nx0 + (nx1 - nx0) * sy
}

fn fbm_tileable(u: f32, v: f32, base_freq: i32, seed: u32) -> f32 {
    let mut sum = 0.0_f32;
    let mut amp = 0.5_f32;
    let mut norm = 0.0_f32;
    let mut freq = base_freq.max(1);
    for oct in 0..4_u32 {
        sum += amp * value_noise_tileable(u, v, freq, seed.wrapping_add(oct * 131));
        norm += amp;
        amp *= 0.5;
        freq *= 2;
    }
    sum / norm.max(1e-6)
}

#[inline]
fn srgb_to_linear(c: f32) -> f32 {
    let x = c.clamp(0.0, 1.0);
    DetMath::pow_f32(x, 2.2)
}

#[inline]
fn to_u8_linear_rgb(srgb: [f32; 3]) -> [u8; 3] {
    [
        (srgb_to_linear(srgb[0]) * 255.0).clamp(0.0, 255.0) as u8,
        (srgb_to_linear(srgb[1]) * 255.0).clamp(0.0, 255.0) as u8,
        (srgb_to_linear(srgb[2]) * 255.0).clamp(0.0, 255.0) as u8,
    ]
}

#[inline]
fn to_u8_unit(v: f32) -> u8 {
    (v.clamp(0.0, 1.0) * 255.0) as u8
}

#[inline]
fn mix3(a: [f32; 3], b: [f32; 3], t: f32) -> [f32; 3] {
    let k = t.clamp(0.0, 1.0);
    [a[0] + (b[0] - a[0]) * k, a[1] + (b[1] - a[1]) * k, a[2] + (b[2] - a[2]) * k]
}

fn smoothstep(e0: f32, e1: f32, x: f32) -> f32 {
    let t = ((x - e0) / (e1 - e0).max(1e-6)).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

fn synthesize_layer(mat: SongMaterialId, size: u32) -> (Vec<u8>, Vec<u8>, Vec<u8>) {
    let sz = size as usize;
    let n = sz * sz;
    let mut albedo = vec![255_u8; n * 4];
    let mut orm = vec![255_u8; n * 4];
    let mut height = vec![0.5_f32; n];
    let mut normal_strength = 3.2_f32;

    if mat == SongMaterialId::TacticalOverlayClean {
        let mut flat_nrm = vec![0_u8; n * 4];
        for i in 0..n {
            let o = i * 4;
            albedo[o..o + 4].copy_from_slice(&[255, 255, 255, 255]);
            flat_nrm[o..o + 4].copy_from_slice(&[128, 128, 255, 255]);
            orm[o..o + 4].copy_from_slice(&[255, 160, 0, 0]);
        }
        return (albedo, flat_nrm, orm);
    }

    const TAU: f32 = 6.283_185_5;

    for y in 0..sz {
        let v = (y as f32 + 0.5) / (sz as f32);
        for x in 0..sz {
            let u = (x as f32 + 0.5) / (sz as f32);
            let idx = y * sz + x;
            let o = idx * 4;
            let f_fine = fbm_tileable(u, v, 8, (mat as u32) * 97 + 11);
            let f_med = fbm_tileable(u, v, 4, (mat as u32) * 53 + 7);
            let f_micro = value_noise_tileable(u, v, 32, (mat as u32) * 19 + 3);

            let (srgb, h, ao, rough, metal, puddle) = match mat {
                SongMaterialId::WetBlueFlagstone => {
                    normal_strength = 4.6;
                    let rows = 4.0_f32;
                    let cols = 4.0_f32;
                    let ry = v * rows;
                    let row_i = floor_f32(ry) as i32;
                    let stagger = if row_i.rem_euclid(2) == 0 { 0.0 } else { 0.5 };
                    let rx = u * cols + stagger;
                    let col_i = floor_f32(rx) as i32;
                    let fx = rx - (col_i as f32);
                    let fy = ry - (row_i as f32);
                    let slab_rng = hash_2d_tileable(col_i, row_i, 8, 101);
                    let edge_x = fx.min(1.0 - fx);
                    let edge_y = fy.min(1.0 - fy);
                    let bevel = smoothstep(0.02, 0.065, edge_x.min(edge_y));
                    let mortar = 1.0 - smoothstep(0.015, 0.042, edge_x.min(edge_y));
                    let wear = (f_fine * 0.65 + f_micro * 0.35) - 0.5;
                    let puddle_field = fbm_tileable(u, v, 2, 777);
                    let puddle = smoothstep(0.56, 0.72, puddle_field) * (1.0 - mortar * 0.45);
                    let base = mix3([0.27, 0.31, 0.36], [0.40, 0.44, 0.49], slab_rng);
                    let slab_c = [
                        (base[0] + wear * 0.08).clamp(0.14, 0.62),
                        (base[1] + wear * 0.08).clamp(0.16, 0.66),
                        (base[2] + wear * 0.09).clamp(0.20, 0.72),
                    ];
                    let col = mix3(slab_c, [0.09, 0.10, 0.12], mortar);
                    let h = bevel * (0.68 + slab_rng * 0.14 + wear * 0.14) - mortar * 0.28 - puddle * 0.06;
                    let ao = (1.0 - mortar * 0.62) * (0.86 + 0.14 * f_fine);
                    let rough = (0.48 + (1.0 - slab_rng) * 0.22 + f_micro * 0.10 - puddle * 0.34).clamp(0.08, 0.90);
                    (col, h, ao, rough, 0.02, puddle)
                }
                SongMaterialId::AgedCamphorTimber => {
                    normal_strength = 3.8;
                    let planks = 6.0_f32;
                    let py = v * planks;
                    let pi = floor_f32(py) as i32;
                    let fy = py - (pi as f32);
                    let seam_y = 1.0 - smoothstep(0.012, 0.045, fy.min(1.0 - fy));
                    let prng = hash_2d_tileable(pi, 0, 12, 202);
                    let sx = (u * 2.0 + if pi.rem_euclid(2) == 0 { 0.0 } else { 0.5 }).fract();
                    let seam_x = 1.0 - smoothstep(0.008, 0.024, sx.min(1.0 - sx));
                    let seam = seam_y.max(seam_x);
                    let ring = 0.5 + 0.5 * DetMath::sin_f32((fy * 14.0 + f_med * 3.8 + prng * 6.0) * TAU);
                    let grain = ring * 0.55 + f_micro * 0.45;
                    let dark_w = [0.22, 0.17, 0.12];
                    let warm_w = [0.39, 0.30, 0.21];
                    let col = mix3(mix3(dark_w, warm_w, grain * 0.72 + prng * 0.28), [0.09, 0.06, 0.04], seam);
                    let h = (1.0 - seam * 0.65) * (0.58 + grain * 0.26);
                    let ao = (1.0 - seam * 0.58) * (0.85 + grain * 0.15);
                    let rough = (0.56 + (1.0 - grain) * 0.24 + seam * 0.12).clamp(0.32, 0.94);
                    (col, h, ao, rough, 0.0, 0.0)
                }
                SongMaterialId::VermilionLacquer => {
                    normal_strength = 2.4;
                    let brush = 0.5 + 0.5 * DetMath::sin_f32((u * 18.0 + f_fine * 2.5) * TAU);
                    let wear = smoothstep(0.62, 0.85, f_med);
                    let col = mix3([0.58, 0.15, 0.10], [0.74, 0.21, 0.14], brush * 0.45 + f_fine * 0.55);
                    let patinated = mix3(col, [0.24, 0.09, 0.07], wear * 0.55);
                    let h = 0.55 + brush * 0.08 - wear * 0.22 + f_micro * 0.06;
                    let ao = 0.88 + (1.0 - wear) * 0.12;
                    let rough = (0.28 + wear * 0.42 + f_micro * 0.08).clamp(0.18, 0.82);
                    (patinated, h, ao, rough, 0.04, 0.0)
                }
                SongMaterialId::RammedEarthLime => {
                    normal_strength = 4.2;
                    let strata = 0.5 + 0.5 * DetMath::sin_f32((v * 9.0 + f_med * 0.85) * TAU);
                    let grit = f_fine * 0.55 + f_micro * 0.45;
                    let stain = smoothstep(0.58, 0.82, fbm_tileable(u, v, 3, 309));
                    let col = mix3([0.46, 0.40, 0.32], [0.60, 0.54, 0.44], strata * 0.4 + grit * 0.6);
                    let col = mix3(col, [0.28, 0.25, 0.21], stain * 0.45);
                    let h = 0.45 + strata * 0.20 + grit * 0.28 - stain * 0.12;
                    let ao = 0.78 + grit * 0.22;
                    let rough = (0.80 + grit * 0.16 - stain * 0.10).clamp(0.60, 0.98);
                    (col, h, ao, rough, 0.0, stain * 0.18)
                }
                SongMaterialId::WovenCrateWood => {
                    normal_strength = 3.9;
                    let slat = (v * 5.0).fract();
                    let seam_y = 1.0 - smoothstep(0.02, 0.06, slat.min(1.0 - slat));
                    let border = 1.0 - smoothstep(0.08, 0.11, u.min(1.0 - u).min(v.min(1.0 - v)));
                    let grain = 0.5 + 0.5 * DetMath::sin_f32((v * 40.0 + f_fine * 3.0) * TAU);
                    let col = mix3([0.44, 0.30, 0.16], [0.58, 0.42, 0.24], grain * 0.5 + f_med * 0.5);
                    let col = mix3(col, [0.16, 0.11, 0.07], seam_y * (1.0 - border * 0.8));
                    let h = 0.55 + border * 0.22 - seam_y * (1.0 - border) * 0.45 + grain * 0.10;
                    let ao = 0.85 - seam_y * (1.0 - border) * 0.40;
                    let rough = (0.68 + grain * 0.20).clamp(0.45, 0.92);
                    (col, h, ao, rough, 0.0, 0.0)
                }
                SongMaterialId::OiledLanternPaper => {
                    normal_strength = 2.6;
                    let gx = (u * 4.0).fract();
                    let gy = (v * 6.0).fract();
                    let rib = 1.0 - smoothstep(0.035, 0.085, gx.min(1.0 - gx).min(gy.min(1.0 - gy)));
                    let paper = [0.96, 0.78, 0.44];
                    let fiber = [0.84, 0.64, 0.32];
                    let col = mix3(mix3(fiber, paper, 0.55 + 0.45 * f_fine), [0.16, 0.10, 0.06], rib);
                    let h = 0.45 + rib * 0.42 + f_micro * 0.08;
                    let ao = 1.0 - rib * 0.35;
                    let rough = mix3([0.38, 0.0, 0.0], [0.76, 0.0, 0.0], rib)[0];
                    (col, h, ao, rough, 0.0, 0.0)
                }
                SongMaterialId::JinIronLamellar => {
                    normal_strength = 4.8;
                    let rows = 6.0_f32;
                    let cols = 8.0_f32;
                    let ry = v * rows;
                    let ri = floor_f32(ry) as i32;
                    let rx = u * cols + if ri.rem_euclid(2) == 0 { 0.0 } else { 0.5 };
                    let ci = floor_f32(rx) as i32;
                    let fx = rx - (ci as f32);
                    let fy = ry - (ri as f32);
                    let seam_x = 1.0 - smoothstep(0.04, 0.11, fx.min(1.0 - fx));
                    let seam_y = 1.0 - smoothstep(0.05, 0.14, fy);
                    let seam = seam_x.max(seam_y);
                    let lace = smoothstep(0.07, 0.02, ((fx - 0.5).abs() + (fy - 0.30).abs()) * 1.4);
                    let hammer = f_micro * 0.4 + f_fine * 0.6;
                    let iron = mix3([0.22, 0.24, 0.28], [0.42, 0.45, 0.50], hammer);
                    let col = mix3(iron, [0.42, 0.12, 0.09], lace * 0.85);
                    let col = mix3(col, [0.06, 0.07, 0.08], seam * 0.8);
                    let h = (1.0 - seam * 0.6) * (0.55 + fy * 0.32 + hammer * 0.10) + lace * 0.12;
                    let ao = (1.0 - seam * 0.62) * (0.86 + 0.14 * fy);
                    let rough = (0.28 + (1.0 - hammer) * 0.26 + lace * 0.48).clamp(0.18, 0.86);
                    let metal = (0.86 * (1.0 - lace * 0.9) * (1.0 - seam * 0.35)).clamp(0.0, 0.95);
                    (col, h, ao, rough, metal, 0.0)
                }
                SongMaterialId::SongNightCloak => {
                    normal_strength = 1.6;
                    let twill = 0.5 + 0.5 * DetMath::sin_f32(((u + v) * 12.0) * TAU);
                    let cross = 0.5 + 0.5 * DetMath::sin_f32(((u - v) * 12.0) * TAU);
                    let weave = twill * 0.55 + cross * 0.45;
                    let col = mix3([0.14, 0.22, 0.26], [0.20, 0.30, 0.34], weave * 0.45 + f_med * 0.55);
                    let h = 0.42 + weave * 0.20 + f_fine * 0.18;
                    let ao = 0.78 + weave * 0.22;
                    let rough = (0.74 + (1.0 - weave) * 0.18).clamp(0.60, 0.95);
                    (col, h, ao, rough, 0.0, 0.0)
                }
                SongMaterialId::SongSlateRoofTile => {
                    normal_strength = 5.4;
                    let flutes = 8.0_f32;
                    let courses = 5.0_f32;
                    let arc = 0.5 + 0.5 * DetMath::sin_f32((u * flutes) * TAU);
                    let cy = (v * courses).fract();
                    let drip = 1.0 - smoothstep(0.03, 0.11, cy);
                    let course_rng = hash_2d_tileable(
                        floor_f32(u * flutes) as i32,
                        floor_f32(v * courses) as i32,
                        16,
                        808,
                    );
                    let moss = smoothstep(0.60, 0.85, f_med) * (1.0 - arc * 0.75);
                    let tile = mix3([0.17, 0.20, 0.25], [0.31, 0.35, 0.41], arc * 0.6 + course_rng * 0.4);
                    let col = mix3(tile, [0.14, 0.22, 0.15], moss * 0.55);
                    let col = mix3(col, [0.06, 0.07, 0.09], drip * 0.75);
                    let h = arc * 0.62 + (1.0 - cy) * 0.28 - drip * 0.40 + f_micro * 0.06;
                    let ao = (0.48 + arc * 0.52) * (1.0 - drip * 0.48);
                    let puddle = (1.0 - arc) * 0.45;
                    let rough = (0.36 + (1.0 - arc) * 0.20 + moss * 0.30 - puddle * 0.18).clamp(0.16, 0.88);
                    (col, h, ao, rough, 0.04, puddle)
                }
                SongMaterialId::CarvedLimestone => {
                    normal_strength = 3.6;
                    let ry = v * 4.0;
                    let ri = floor_f32(ry) as i32;
                    let rx = u * 2.0 + if ri.rem_euclid(2) == 0 { 0.0 } else { 0.5 };
                    let ci = floor_f32(rx) as i32;
                    let edge = (rx - ci as f32).min(1.0 - (rx - ci as f32)).min((ry - ri as f32).min(1.0 - (ry - ri as f32)));
                    let seam = 1.0 - smoothstep(0.015, 0.048, edge);
                    let brng = hash_2d_tileable(ci, ri, 8, 909);
                    let col = mix3([0.48, 0.46, 0.42], [0.64, 0.61, 0.55], brng * 0.45 + f_fine * 0.55);
                    let col = mix3(col, [0.22, 0.21, 0.19], seam * 0.75);
                    let h = (1.0 - seam * 0.58) * (0.62 + f_micro * 0.18 + brng * 0.12);
                    let ao = 1.0 - seam * 0.55;
                    let rough = (0.72 + f_micro * 0.18).clamp(0.55, 0.94);
                    (col, h, ao, rough, 0.0, 0.0)
                }
                SongMaterialId::PatinatedBronze => {
                    normal_strength = 3.0;
                    let patina = smoothstep(0.50, 0.76, f_med);
                    let bronze = mix3([0.46, 0.36, 0.20], [0.68, 0.54, 0.32], f_fine);
                    let verdigris = [0.22, 0.42, 0.36];
                    let col = mix3(bronze, verdigris, patina * 0.65);
                    let h = 0.55 + f_fine * 0.25 - patina * 0.18;
                    let ao = 0.85 + 0.15 * (1.0 - patina);
                    let rough = (0.24 + patina * 0.56).clamp(0.16, 0.88);
                    let metal = (0.90 * (1.0 - patina * 0.72)).clamp(0.18, 0.95);
                    (col, h, ao, rough, metal, 0.0)
                }
                SongMaterialId::DarkPineFoliage => {
                    normal_strength = 4.4;
                    let needle = 0.5 + 0.5 * DetMath::sin_f32((u * 24.0 + f_fine * 5.0) * TAU);
                    let tuft = f_med * 0.6 + needle * 0.4;
                    let col = mix3([0.08, 0.16, 0.10], [0.19, 0.32, 0.20], tuft);
                    let h = 0.25 + tuft * 0.65;
                    let ao = 0.45 + tuft * 0.55;
                    let rough = (0.58 + (1.0 - tuft) * 0.26).clamp(0.45, 0.90);
                    (col, h, ao, rough, 0.0, 0.0)
                }
                SongMaterialId::HempGrainSack => {
                    normal_strength = 3.5;
                    let wx = 0.5 + 0.5 * DetMath::sin_f32(u * 28.0 * TAU);
                    let wy = 0.5 + 0.5 * DetMath::sin_f32(v * 28.0 * TAU);
                    let burlap = wx * 0.5 + wy * 0.5;
                    let col = mix3([0.48, 0.39, 0.27], [0.68, 0.56, 0.40], burlap * 0.5 + f_med * 0.5);
                    let h = 0.40 + burlap * 0.32 + f_fine * 0.15;
                    let ao = 0.72 + burlap * 0.28;
                    let rough = (0.86 + (1.0 - burlap) * 0.10).clamp(0.75, 0.98);
                    (col, h, ao, rough, 0.0, 0.0)
                }
                SongMaterialId::CharredBrazierEmber => {
                    normal_strength = 4.8;
                    let cracks = smoothstep(0.58, 0.78, f_fine);
                    let coal = mix3([0.07, 0.06, 0.06], [0.18, 0.15, 0.14], f_med);
                    let col = mix3(coal, [0.98, 0.38, 0.08], cracks);
                    let h = (1.0 - cracks) * (0.45 + f_micro * 0.45);
                    let ao = 0.55 + cracks * 0.45;
                    let rough = (0.88 - cracks * 0.45).clamp(0.35, 0.96);
                    (col, h, ao, rough, 0.05, 0.0)
                }
                SongMaterialId::BarricadeTimberSteel => {
                    normal_strength = 4.2;
                    let strap = 1.0 - smoothstep(0.08, 0.11, ((v - 0.25).abs()).min((v - 0.75).abs()));
                    let grain = 0.5 + 0.5 * DetMath::sin_f32((u * 18.0 + f_fine * 3.0) * TAU);
                    let wood = mix3([0.36, 0.22, 0.10], [0.55, 0.35, 0.17], grain * 0.6 + f_med * 0.4);
                    let steel = mix3([0.24, 0.26, 0.30], [0.46, 0.48, 0.52], f_micro);
                    let col = mix3(wood, steel, strap);
                    let h = 0.48 + grain * 0.18 + strap * 0.28;
                    let ao = 0.80 + 0.20 * (1.0 - strap * 0.2);
                    let rough = (0.72 * (1.0 - strap) + 0.34 * strap).clamp(0.24, 0.92);
                    let metal = strap * 0.85;
                    (col, h, ao, rough, metal, 0.0)
                }
                SongMaterialId::TacticalOverlayClean => unreachable!(),
            };

            let rgb_lin = to_u8_linear_rgb(srgb);
            albedo[o] = rgb_lin[0];
            albedo[o + 1] = rgb_lin[1];
            albedo[o + 2] = rgb_lin[2];
            albedo[o + 3] = 255;

            orm[o] = to_u8_unit(ao);
            orm[o + 1] = to_u8_unit(rough);
            orm[o + 2] = to_u8_unit(metal);
            orm[o + 3] = to_u8_unit(puddle);

            height[idx] = h;
        }
    }

    // Tileable Sobel gradient -> tangent-space normal map (+X right, +Y up, +Z out).
    let mut normal = vec![0_u8; n * 4];
    let sample_h = |ix: isize, iy: isize| -> f32 {
        let wx = ix.rem_euclid(sz as isize) as usize;
        let wy = iy.rem_euclid(sz as isize) as usize;
        height[wy * sz + wx]
    };
    for y in 0..sz {
        let iy = y as isize;
        for x in 0..sz {
            let ix = x as isize;
            let tl = sample_h(ix - 1, iy - 1);
            let tc = sample_h(ix, iy - 1);
            let tr = sample_h(ix + 1, iy - 1);
            let ml = sample_h(ix - 1, iy);
            let mr = sample_h(ix + 1, iy);
            let bl = sample_h(ix - 1, iy + 1);
            let bc = sample_h(ix, iy + 1);
            let br = sample_h(ix + 1, iy + 1);
            let dx = (tr + 2.0 * mr + br) - (tl + 2.0 * ml + bl);
            let dy = (bl + 2.0 * bc + br) - (tl + 2.0 * tc + tr);
            let mut nx = -dx * normal_strength;
            let mut ny = dy * normal_strength;
            let mut nz = 1.0_f32;
            let inv_len = 1.0_f32 / DetMath::sqrt_f32((nx * nx + ny * ny + nz * nz).max(1e-12));
            nx *= inv_len;
            ny *= inv_len;
            nz *= inv_len;
            let o = (y * sz + x) * 4;
            normal[o] = to_u8_unit(nx * 0.5 + 0.5);
            normal[o + 1] = to_u8_unit(ny * 0.5 + 0.5);
            normal[o + 2] = to_u8_unit(nz * 0.5 + 0.5);
            normal[o + 3] = 255;
        }
    }

    (albedo, normal, orm)
}

#[cfg(not(target_arch = "wasm32"))]
fn decode_png_rgba8(path: &Path) -> Result<(u32, u32, Vec<u8>), String> {
    let file = std::fs::File::open(path).map_err(|e| e.to_string())?;
    let mut decoder = png::Decoder::new(std::io::BufReader::new(file));
    decoder.set_transformations(png::Transformations::EXPAND | png::Transformations::STRIP_16);
    let mut reader = decoder.read_info().map_err(|e| e.to_string())?;
    let buf_size = reader.output_buffer_size().ok_or_else(|| "invalid png buffer size".to_owned())?;
    let mut buf = vec![0_u8; buf_size];
    let info = reader.next_frame(&mut buf).map_err(|e| e.to_string())?;
    let raw = &buf[..info.buffer_size()];
    let (w, h) = (info.width, info.height);
    let out = match info.color_type {
        png::ColorType::Rgba => raw.to_vec(),
        png::ColorType::Rgb => {
            let mut rgba = Vec::with_capacity((w as usize) * (h as usize) * 4);
            for p in raw.as_chunks::<3>().0 {
                rgba.extend_from_slice(&[p[0], p[1], p[2], 255]);
            }
            rgba
        }
        png::ColorType::Grayscale => {
            let mut rgba = Vec::with_capacity((w as usize) * (h as usize) * 4);
            for &g in raw {
                rgba.extend_from_slice(&[g, g, g, 255]);
            }
            rgba
        }
        png::ColorType::GrayscaleAlpha => {
            let mut rgba = Vec::with_capacity((w as usize) * (h as usize) * 4);
            for p in raw.as_chunks::<2>().0 {
                rgba.extend_from_slice(&[p[0], p[0], p[0], p[1]]);
            }
            rgba
        }
        other => return Err(format!("unsupported PNG color type {other:?}")),
    };
    Ok((w, h, out))
}

#[cfg(not(target_arch = "wasm32"))]
fn resize_bilinear_rgba8(src: &[u8], sw: u32, sh: u32, dw: u32, dh: u32) -> Vec<u8> {
    let mut out = vec![0_u8; (dw as usize) * (dh as usize) * 4];
    for y in 0..dh {
        let fy = ((y as f32 + 0.5) * (sh as f32) / (dh as f32) - 0.5).clamp(0.0, (sh - 1) as f32);
        let y0 = floor_f32(fy) as u32;
        let y1 = (y0 + 1).min(sh - 1);
        let wy = fy - (y0 as f32);
        for x in 0..dw {
            let fx = ((x as f32 + 0.5) * (sw as f32) / (dw as f32) - 0.5).clamp(0.0, (sw - 1) as f32);
            let x0 = floor_f32(fx) as u32;
            let x1 = (x0 + 1).min(sw - 1);
            let wx = fx - (x0 as f32);
            let dst = ((y * dw + x) * 4) as usize;
            let i00 = ((y0 * sw + x0) * 4) as usize;
            let i10 = ((y0 * sw + x1) * 4) as usize;
            let i01 = ((y1 * sw + x0) * 4) as usize;
            let i11 = ((y1 * sw + x1) * 4) as usize;
            for c in 0..4 {
                let top = src[i00 + c] as f32 + (src[i10 + c] as f32 - src[i00 + c] as f32) * wx;
                let bot = src[i01 + c] as f32 + (src[i11 + c] as f32 - src[i01 + c] as f32) * wx;
                out[dst + c] = (top + (bot - top) * wy).clamp(0.0, 255.0) as u8;
            }
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn song_night_bank_16_layers_are_deterministic_and_valid_normals() {
        let a = PbrMaterialBank::generate_song_night_bank(64);
        let b = PbrMaterialBank::generate_song_night_bank(64);
        assert_eq!(a.layer_count, PBR_MATERIAL_LAYER_COUNT as u32);
        assert_eq!(a.content_blake3, b.content_blake3);
        assert_eq!(a.albedo_layers_rgba8.len(), 16 * 64 * 64 * 4);
        assert_eq!(a.normal_layers_rgba8.len(), 16 * 64 * 64 * 4);
        assert_eq!(a.orm_layers_rgba8.len(), 16 * 64 * 64 * 4);

        // Tactical overlay slot MUST stay neutral white with flat tangent normal.
        assert_eq!(&a.albedo_slice(SongMaterialId::TacticalOverlayClean)[..4], &[255, 255, 255, 255]);
        assert_eq!(&a.normal_slice(SongMaterialId::TacticalOverlayClean)[..4], &[128, 128, 255, 255]);

        // Flagstone normals must have non-trivial XY perturbation (real heightfield slopes).
        let nrm = a.normal_slice(SongMaterialId::WetBlueFlagstone);
        let perturbed = nrm.as_chunks::<4>().0.iter().filter(|p| p[0].abs_diff(128) > 8 || p[1].abs_diff(128) > 8).count();
        assert!(perturbed > 100, "expected flagstone mortar normal gradients, got {perturbed}");
        assert!(nrm.as_chunks::<4>().0.iter().all(|p| p[2] >= 120), "all tangent normals must face +Z hemisphere");
        assert_eq!(SongMaterialId::from_name_hint("song_slate_roof_eaves"), SongMaterialId::SongSlateRoofTile);
        assert_eq!(SongMaterialId::from_name_hint("Jin_Lamellar_Iron"), SongMaterialId::JinIronLamellar);
    }

    #[test]
    fn song_night_bank_mip_chain_toksvig_is_deterministic_and_valid() {
        let bank = PbrMaterialBank::generate_song_night_bank(64);
        let chain_a = bank.build_mip_chains();
        let chain_b = bank.build_mip_chains();
        assert_eq!(chain_a.levels.len(), 7);
        assert_eq!(bank.mip_level_count(), 7);
        let sizes: Vec<u32> = chain_a.levels.iter().map(|l| l.size).collect();
        assert_eq!(sizes, vec![64, 32, 16, 8, 4, 2, 1]);

        let mean_rough = |lvl: &PbrMaterialBankMipLevel| -> f64 {
            let per_layer = (lvl.size as usize) * (lvl.size as usize) * 4;
            let off = (SongMaterialId::WetBlueFlagstone as usize) * per_layer;
            let slice = &lvl.orm_rgba8[off..off + per_layer];
            let sum: u64 = slice.as_chunks::<4>().0.iter().map(|p| u64::from(p[1])).sum();
            sum as f64 / ((lvl.size as usize * lvl.size as usize) as f64 * 255.0)
        };

        for (la, lb) in chain_a.levels.iter().zip(chain_b.levels.iter()) {
            assert_eq!(la.albedo_rgba8, lb.albedo_rgba8);
            assert_eq!(la.normal_rgba8, lb.normal_rgba8);
            assert_eq!(la.orm_rgba8, lb.orm_rgba8);
            assert!(
                la.normal_rgba8.as_chunks::<4>().0.iter().all(|p| p[2] >= 120),
                "mip {} normal escaped +Z hemisphere",
                la.size
            );
        }

        let mut prev_r = mean_rough(&chain_a.levels[0]);
        for lvl in &chain_a.levels[1..] {
            let cur_r = mean_rough(lvl);
            assert!(
                cur_r + 1e-4 >= prev_r,
                "Toksvig roughness dropped at mip {}: {cur_r} < {prev_r}",
                lvl.size
            );
            prev_r = cur_r;
        }
    }
}
