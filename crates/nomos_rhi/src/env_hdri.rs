//! Equirectangular Radiance `.hdr` Environment Loader & 6-Level Prefiltered IBL Mip Chain.
//!
//! Pure-Rust, zero-`unsafe` implementation compiling on both native and `wasm32-unknown-unknown`.
//! Produces linear `Rgba16Float` packed bytes with spherical-wrap prefiltered mip levels:
//! - `mip 0`: crisp moonlit sky dome & specular mirror reflections
//! - `mip 1..=4`: progressively rougher GGX specular IBL approximations
//! - `mip 5`: smooth diffuse irradiance hemisphere lookup

use std::io::Cursor;
#[cfg(not(target_arch = "wasm32"))]
use std::path::Path;

use crate::RhiError;

/// Number of mip levels generated for prefiltered HDRI specular/diffuse IBL (`mip 0..=5`).
pub const ENV_HDRI_MIP_COUNT: u32 = 6;

/// One mip level of packed little-endian IEEE-754 `f16` RGBA pixels (`8` bytes per texel).
#[derive(Clone, Debug)]
pub struct EnvHdriMipLevel {
    pub width: u32,
    pub height: u32,
    pub rgba16f_bytes: Vec<u8>,
}

/// Decoded Radiance `.hdr` environment map with prefiltered roughness mip chain.
#[derive(Clone, Debug)]
pub struct EnvHdriMap {
    pub width: u32,
    pub height: u32,
    pub mips: Vec<EnvHdriMipLevel>,
    pub blake3: [u8; 32],
}

/// Pure-Rust IEEE-754 binary32 -> binary16 conversion (clamps non-finite values to zero).
pub fn f32_to_f16_bits(val: f32) -> u16 {
    if !val.is_finite() {
        return 0;
    }
    let bits = val.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    let exp = ((bits >> 23) & 0xFF) as i32;
    let mant = bits & 0x007F_FFFF;
    if exp == 0 {
        return sign;
    }
    let new_exp = exp - 127 + 15;
    if new_exp >= 31 {
        return sign | 0x7BFF; // max finite f16 (65504.0)
    }
    if new_exp <= 0 {
        if new_exp < -10 {
            return sign;
        }
        let m = mant | 0x0080_0000;
        let shift = (14 - new_exp) as u32;
        return sign | ((m >> shift) as u16);
    }
    sign | ((new_exp as u16) << 10) | ((mant >> 13) as u16)
}

fn pack_rgba_f32_to_f16(pixels: &[[f32; 3]]) -> Vec<u8> {
    let mut out = Vec::with_capacity(pixels.len() * 8);
    for p in pixels {
        out.extend_from_slice(&f32_to_f16_bits(p[0]).to_le_bytes());
        out.extend_from_slice(&f32_to_f16_bits(p[1]).to_le_bytes());
        out.extend_from_slice(&f32_to_f16_bits(p[2]).to_le_bytes());
        out.extend_from_slice(&0x3C00_u16.to_le_bytes()); // alpha = 1.0f16
    }
    out
}

fn downsample_equirect(src: &[[f32; 3]], sw: u32, sh: u32) -> (Vec<[f32; 3]>, u32, u32) {
    let dw = (sw / 2).max(1);
    let dh = (sh / 2).max(1);
    let mut dst = vec![[0.0_f32; 3]; (dw * dh) as usize];
    // Spherical-aware 3x3 weighted box filter wrapping horizontally across longitude seam.
    for dy in 0..dh {
        let sy_c = ((dy * 2) as i32).min(sh as i32 - 1);
        for dx in 0..dw {
            let sx_c = (dx * 2) as i32;
            let mut sum = [0.0_f32; 3];
            let mut wsum = 0.0_f32;
            for oy in -1_i32..=1 {
                let sy = (sy_c + oy).clamp(0, sh as i32 - 1) as u32;
                let wy = if oy == 0 { 2.0 } else { 1.0 };
                for ox in -1_i32..=1 {
                    let sx = (sx_c + ox).rem_euclid(sw as i32) as u32;
                    let wx = if ox == 0 { 2.0 } else { 1.0 };
                    let w = wx * wy;
                    let p = src[(sy * sw + sx) as usize];
                    sum[0] += p[0] * w;
                    sum[1] += p[1] * w;
                    sum[2] += p[2] * w;
                    wsum += w;
                }
            }
            dst[(dy * dw + dx) as usize] = [sum[0] / wsum, sum[1] / wsum, sum[2] / wsum];
        }
    }
    (dst, dw, dh)
}

fn blur_equirect_irradiance(src: &[[f32; 3]], w: u32, h: u32, radius: i32) -> Vec<[f32; 3]> {
    let mut tmp = vec![[0.0_f32; 3]; src.len()];
    let mut out = vec![[0.0_f32; 3]; src.len()];
    // Horizontal wrap pass.
    for y in 0..h {
        let lat_w = nomos_core::math::DetMath::sin_f32((y as f32 + 0.5) / h as f32 * core::f32::consts::PI)
            .max(0.15);
        for x in 0..w {
            let mut sum = [0.0_f32; 3];
            let mut wsum = 0.0_f32;
            for ox in -radius..=radius {
                let sx = (x as i32 + ox).rem_euclid(w as i32) as u32;
                let p = src[(y * w + sx) as usize];
                sum[0] += p[0] * lat_w;
                sum[1] += p[1] * lat_w;
                sum[2] += p[2] * lat_w;
                wsum += lat_w;
            }
            tmp[(y * w + x) as usize] = [sum[0] / wsum, sum[1] / wsum, sum[2] / wsum];
        }
    }
    // Vertical clamped pass.
    for y in 0..h {
        for x in 0..w {
            let mut sum = [0.0_f32; 3];
            let mut wsum = 0.0_f32;
            for oy in -radius..=radius {
                let sy = (y as i32 + oy).clamp(0, h as i32 - 1) as u32;
                let p = tmp[(sy * w + x) as usize];
                sum[0] += p[0];
                sum[1] += p[1];
                sum[2] += p[2];
                wsum += 1.0;
            }
            out[(y * w + x) as usize] = [sum[0] / wsum, sum[1] / wsum, sum[2] / wsum];
        }
    }
    out
}

impl EnvHdriMap {
    /// Decodes Radiance `.hdr` bytes into a clamped linear `Rgba16Float` 6-level prefiltered mip chain.
    pub fn from_hdr_bytes(bytes: &[u8]) -> Result<Self, RhiError> {
        let blake3 = *blake3::hash(bytes).as_bytes();
        let decoder = image::codecs::hdr::HdrDecoder::new(Cursor::new(bytes))
            .map_err(|e| RhiError::Validation(format!("invalid HDR image: {e}")))?;
        let img = image::DynamicImage::from_decoder(decoder)
            .map_err(|e| RhiError::Validation(format!("HDR decode failed: {e}")))?;
        let rgb = img.to_rgb32f();
        let (w, h) = (rgb.width().max(1), rgb.height().max(1));
        let mut level_pixels: Vec<[f32; 3]> = rgb
            .pixels()
            .map(|p| {
                // Clamp extreme sun/moon spikes cleanly so prefiltered mips never produce NaN/fireflies.
                [
                    p[0].clamp(0.0, 24.0),
                    p[1].clamp(0.0, 24.0),
                    p[2].clamp(0.0, 24.0),
                ]
            })
            .collect();

        let mut mips = Vec::with_capacity(ENV_HDRI_MIP_COUNT as usize);
        let (mut cw, mut ch) = (w, h);
        for mip_idx in 0..ENV_HDRI_MIP_COUNT {
            let stored = if mip_idx == ENV_HDRI_MIP_COUNT - 1 {
                blur_equirect_irradiance(&level_pixels, cw, ch, 5)
            } else if mip_idx >= 3 {
                blur_equirect_irradiance(&level_pixels, cw, ch, mip_idx as i32)
            } else {
                level_pixels.clone()
            };
            mips.push(EnvHdriMipLevel {
                width: cw,
                height: ch,
                rgba16f_bytes: pack_rgba_f32_to_f16(&stored),
            });
            if mip_idx + 1 < ENV_HDRI_MIP_COUNT {
                let (next, nw, nh) = downsample_equirect(&level_pixels, cw, ch);
                level_pixels = next;
                cw = nw;
                ch = nh;
            }
        }

        Ok(Self {
            width: w,
            height: h,
            mips,
            blake3,
        })
    }

    /// Loads a Radiance `.hdr` file from disk.
    #[cfg(not(target_arch = "wasm32"))]
    pub fn from_hdr_path(path: &Path) -> Result<Self, RhiError> {
        let bytes = std::fs::read(path)
            .map_err(|e| RhiError::Io(format!("{}: {e}", path.display())))?;
        Self::from_hdr_bytes(&bytes)
    }

    /// Returns a subtle dark nocturnal fallback 16x8 HDRI if no `.hdr` file is loaded.
    pub fn fallback_night() -> Self {
        let (w, h) = (16_u32, 8_u32);
        let mut pixels = Vec::with_capacity((w * h) as usize);
        for y in 0..h {
            let v = (y as f32 + 0.5) / h as f32; // 0 = zenith, 1 = nadir
            let col = if v < 0.5 {
                let t = nomos_core::math::DetMath::pow_f32(1.0 - v * 2.0, 0.6);
                [0.018 + 0.010 * (1.0 - t), 0.030 + 0.020 * (1.0 - t), 0.062 + 0.024 * (1.0 - t)]
            } else {
                [0.012, 0.016, 0.024]
            };
            for _ in 0..w {
                pixels.push(col);
            }
        }
        let mut mips = Vec::with_capacity(ENV_HDRI_MIP_COUNT as usize);
        let (mut cw, mut ch) = (w, h);
        for _ in 0..ENV_HDRI_MIP_COUNT {
            mips.push(EnvHdriMipLevel {
                width: cw,
                height: ch,
                rgba16f_bytes: pack_rgba_f32_to_f16(&pixels),
            });
            let (next, nw, nh) = downsample_equirect(&pixels, cw, ch);
            pixels = next;
            cw = nw;
            ch = nh;
        }
        Self {
            width: w,
            height: h,
            mips,
            blake3: *blake3::hash(b"nomos_fallback_night_hdri").as_bytes(),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn f32_to_f16_handles_zero_one_and_overflow() {
        assert_eq!(f32_to_f16_bits(0.0), 0x0000);
        assert_eq!(f32_to_f16_bits(1.0), 0x3C00);
        assert_eq!(f32_to_f16_bits(100_000.0), 0x7BFF);
        assert_eq!(f32_to_f16_bits(f32::NAN), 0);
    }

    #[test]
    fn fallback_night_builds_six_valid_mips() {
        let env = EnvHdriMap::fallback_night();
        assert_eq!(env.mips.len(), ENV_HDRI_MIP_COUNT as usize);
        for m in &env.mips {
            assert_eq!(m.rgba16f_bytes.len(), (m.width * m.height * 8) as usize);
        }
    }
}
