#!/usr/bin/env python3
"""Deterministic 512x512 seamless OpenPBR texture baker for Nomos Engine (Phase B).

Converts raw overhead AI textures (from Nano Banana / Dreamina) into:
  - linear-calibrated de-lighted albedo (`*_albedo.png`, RGBA8)
  - seamless Sobel tangent-space normal map (`*_normal.png`, RGBA8, +Z out)
  - packed ORM + wet puddle mask (`*_orm.png`, R=AO, G=Rough, B=Metal, A=Puddle)

For any material slot missing a raw AI image, synthesizes a crisp 512x512 tileable
fallback deterministically so the pipeline always produces a complete material set.
"""

from __future__ import annotations

import os
from pathlib import Path
import numpy as np
from PIL import Image

SIZE = 512
RAW_DIR = Path("target/nomos_preview/ai_tex_raw")
OUT_DIR = Path("assets/materials/song_night")


def smoothstep(e0: float, e1: float, x: np.ndarray) -> np.ndarray:
    t = np.clip((x - e0) / max(e1 - e0, 1e-6), 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def make_seamless_toroidal(arr: np.ndarray) -> np.ndarray:
    """Blend a square image with its half-period shifted copy via cosine diamond mask."""
    h, w, _ = arr.shape
    shifted = np.roll(np.roll(arr, h // 2, axis=0), w // 2, axis=1)
    y = np.linspace(0.0, 1.0, h, endpoint=False)[:, None]
    x = np.linspace(0.0, 1.0, w, endpoint=False)[None, :]
    # 0 at center, 1 at all 4 wrap edges.
    dx = np.abs(x - 0.5) * 2.0
    dy = np.abs(y - 0.5) * 2.0
    d = np.maximum(dx, dy)
    w_shift = smoothstep(0.58, 0.96, d)[..., None]
    return arr * (1.0 - w_shift) + shifted * w_shift


def delight_low_freq(lin_rgb: np.ndarray, sigma_frac: float = 0.12) -> np.ndarray:
    """Remove broad lighting gradients via FFT Gaussian high-pass normalization."""
    h, w, _ = lin_rgb.shape
    mean_col = lin_rgb.mean(axis=(0, 1), keepdims=True)
    fy = np.fft.fftfreq(h)[:, None]
    fx = np.fft.fftfreq(w)[None, :]
    sigma = sigma_frac
    gauss = np.exp(-2.0 * (np.pi ** 2) * (fx ** 2 + fy ** 2) * ((sigma * h) ** 2) / (h ** 2))
    out = np.empty_like(lin_rgb)
    for c in range(3):
        spec = np.fft.fft2(lin_rgb[:, :, c])
        low = np.real(np.fft.ifft2(spec * gauss))
        low_mean = max(float(low.mean()), 1e-4)
        out[:, :, c] = lin_rgb[:, :, c] * (low_mean / np.maximum(low, low_mean * 0.45))
    # Softly pull back toward original mean chromaticity.
    out_mean = np.maximum(out.mean(axis=(0, 1), keepdims=True), 1e-4)
    return np.clip(out * (mean_col / out_mean), 0.0, 1.0)


def sobel_normal_from_height(height: np.ndarray, strength: float) -> np.ndarray:
    """Tileable Sobel gradient -> tangent-space normal map RGBA8 (+X right, +Y up, +Z out)."""
    tl = np.roll(np.roll(height, 1, axis=0), 1, axis=1)
    tc = np.roll(height, 1, axis=0)
    tr = np.roll(np.roll(height, 1, axis=0), -1, axis=1)
    ml = np.roll(height, 1, axis=1)
    mr = np.roll(height, -1, axis=1)
    bl = np.roll(np.roll(height, -1, axis=0), 1, axis=1)
    bc = np.roll(height, -1, axis=0)
    br = np.roll(np.roll(height, -1, axis=0), -1, axis=1)

    dx = (tr + 2.0 * mr + br) - (tl + 2.0 * ml + bl)
    dy = (bl + 2.0 * bc + br) - (tl + 2.0 * tc + tr)

    nx = -dx * strength
    ny = dy * strength
    nz = np.ones_like(height)
    inv_len = 1.0 / np.sqrt(np.maximum(nx * nx + ny * ny + nz * nz, 1e-12))
    nx *= inv_len
    ny *= inv_len
    nz *= inv_len

    rgba = np.empty((height.shape[0], height.shape[1], 4), dtype=np.uint8)
    rgba[:, :, 0] = np.clip((nx * 0.5 + 0.5) * 255.0 + 0.5, 0, 255).astype(np.uint8)
    rgba[:, :, 1] = np.clip((ny * 0.5 + 0.5) * 255.0 + 0.5, 0, 255).astype(np.uint8)
    rgba[:, :, 2] = np.clip((nz * 0.5 + 0.5) * 255.0 + 0.5, 0, 255).astype(np.uint8)
    rgba[:, :, 3] = 255
    return rgba


def tileable_fbm(size: int, base_freq: int, seed: int, octaves: int = 5) -> np.ndarray:
    """Deterministic tileable Fourier-summed value noise in [0, 1]."""
    rng = np.random.default_rng(seed)
    acc = np.zeros((size, size), dtype=np.float32)
    amp = 0.5
    norm = 0.0
    yy = np.linspace(0.0, 1.0, size, endpoint=False)[:, None]
    xx = np.linspace(0.0, 1.0, size, endpoint=False)[None, :]
    for oct_idx in range(octaves):
        f = base_freq * (2 ** oct_idx)
        grid = rng.random((f, f), dtype=np.float32)
        py = yy * f
        px = xx * f
        iy = np.floor(py).astype(np.int32) % f
        ix = np.floor(px).astype(np.int32) % f
        iy1 = (iy + 1) % f
        ix1 = (ix + 1) % f
        fy = py - np.floor(py)
        fx = px - np.floor(px)
        sy = fy * fy * (3.0 - 2.0 * fy)
        sx = fx * fx * (3.0 - 2.0 * fx)
        n00 = grid[iy, ix]
        n10 = grid[iy, ix1]
        n01 = grid[iy1, ix]
        n11 = grid[iy1, ix1]
        nx0 = n00 + (n10 - n00) * sx
        nx1 = n01 + (n11 - n01) * sx
        acc += amp * (nx0 + (nx1 - nx0) * sy)
        norm += amp
        amp *= 0.5
    return acc / max(norm, 1e-6)


def load_raw_square(path: Path) -> np.ndarray:
    img = Image.open(path).convert("RGB")
    w, h = img.size
    side = min(w, h)
    left = (w - side) // 2
    top = (h - side) // 2
    img = img.crop((left, top, left + side, top + side)).resize((SIZE, SIZE), Image.Resampling.LANCZOS)
    return np.asarray(img, dtype=np.float32) / 255.0


def calibrate_linear_mean(lin: np.ndarray, target_luma: float) -> np.ndarray:
    luma = 0.2126 * lin[:, :, 0] + 0.7152 * lin[:, :, 1] + 0.0722 * lin[:, :, 2]
    cur = max(float(luma.mean()), 1e-4)
    scale = target_luma / cur
    return np.clip(lin * scale, 0.004, 0.92)


def write_outputs(name: str, lin_rgb: np.ndarray, normal_rgba: np.ndarray, ao: np.ndarray, rough: np.ndarray, metal: np.ndarray, puddle: np.ndarray) -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    alb = np.empty((SIZE, SIZE, 4), dtype=np.uint8)
    alb[:, :, :3] = np.clip(lin_rgb * 255.0 + 0.5, 0, 255).astype(np.uint8)
    alb[:, :, 3] = 255
    orm = np.empty((SIZE, SIZE, 4), dtype=np.uint8)
    orm[:, :, 0] = np.clip(ao * 255.0 + 0.5, 0, 255).astype(np.uint8)
    orm[:, :, 1] = np.clip(rough * 255.0 + 0.5, 0, 255).astype(np.uint8)
    orm[:, :, 2] = np.clip(metal * 255.0 + 0.5, 0, 255).astype(np.uint8)
    orm[:, :, 3] = np.clip(puddle * 255.0 + 0.5, 0, 255).astype(np.uint8)

    Image.fromarray(alb).save(OUT_DIR / f"{name}_albedo.png", optimize=True)
    Image.fromarray(normal_rgba).save(OUT_DIR / f"{name}_normal.png", optimize=True)
    Image.fromarray(orm).save(OUT_DIR / f"{name}_orm.png", optimize=True)
    mean_l = float((0.2126 * lin_rgb[:, :, 0] + 0.7152 * lin_rgb[:, :, 1] + 0.0722 * lin_rgb[:, :, 2]).mean())
    print(f"  baked {name:24s} | mean_lin_luma={mean_l:.3f} | nrm_min_z={int(normal_rgba[:, :, 2].min())} | rough=[{rough.min():.2f},{rough.max():.2f}]")


def bake_flagstone() -> None:
    raw_path = RAW_DIR / "wet_blue_flagstone_raw.png"
    if not raw_path.exists():
        # Check artifact jpg copy fallback.
        jpgs = sorted(RAW_DIR.glob("wet_blue_flagstone_raw.*"))
        if jpgs:
            raw_path = jpgs[0]
    if raw_path.exists():
        srgb = load_raw_square(raw_path)
        lin = np.power(np.clip(srgb, 0.0, 1.0), 2.2)
        lin = delight_low_freq(lin, sigma_frac=0.14)
        lin = make_seamless_toroidal(lin)
        # Subtle slate-blue Northern Song damp stone calibration.
        lin = np.clip(lin * np.array([0.88, 0.96, 1.12], dtype=np.float32), 0.0, 1.0)
        lin = calibrate_linear_mean(lin, 0.115)
        h_raw = 0.299 * lin[:, :, 0] + 0.587 * lin[:, :, 1] + 0.114 * lin[:, :, 2]
        h_norm = (h_raw - h_raw.min()) / max(float(h_raw.max() - h_raw.min()), 1e-4)
        mortar = 1.0 - smoothstep(0.14, 0.36, h_norm)
        # Keep baked puddle mask subtle and mortar/relief-driven (no low-freq oval blotches)
        # so the shader's world-anchored macro wave shapes organic non-repeating courtyard puddles.
        puddle = np.clip(0.34 + h_norm * 0.18 - mortar * 0.24, 0.12, 0.56)
        ao = np.clip(1.0 - mortar * 0.58 + (h_norm - 0.5) * 0.12, 0.35, 1.0)
        rough = np.clip(0.48 + (1.0 - h_norm) * 0.24 - puddle * 0.18, 0.24, 0.88)
        metal = np.full((SIZE, SIZE), 0.02, dtype=np.float32)
        normal = sobel_normal_from_height(h_norm, strength=5.0)
        print("  source: AI raw", raw_path)
    else:
        raise FileNotFoundError(f"missing {raw_path}")
    write_outputs("wet_blue_flagstone", lin, normal, ao, rough, metal, puddle)


def bake_roof_tile() -> None:
    raw_candidates = sorted(RAW_DIR.glob("song_slate_roof_tile_raw.*"))
    if raw_candidates:
        srgb = load_raw_square(raw_candidates[0])
        lin = np.power(np.clip(srgb, 0.0, 1.0), 2.2)
        lin = delight_low_freq(lin, sigma_frac=0.14)
        lin = make_seamless_toroidal(lin)
        lin = np.clip(lin * np.array([0.86, 0.96, 1.16], dtype=np.float32), 0.0, 1.0)
        lin = calibrate_linear_mean(lin, 0.085)
        h_raw = 0.299 * lin[:, :, 0] + 0.587 * lin[:, :, 1] + 0.114 * lin[:, :, 2]
        h_norm = (h_raw - h_raw.min()) / max(float(h_raw.max() - h_raw.min()), 1e-4)
        puddle = np.clip((1.0 - h_norm) * 0.45, 0.0, 0.55)
        ao = np.clip(0.55 + h_norm * 0.45, 0.38, 1.0)
        rough = np.clip(0.36 + (1.0 - h_norm) * 0.28 - puddle * 0.14, 0.18, 0.86)
        metal = np.full((SIZE, SIZE), 0.05, dtype=np.float32)
        normal = sobel_normal_from_height(h_norm, strength=6.2)
        print("  source: AI raw", raw_candidates[0])
    else:
        u = np.linspace(0.0, 1.0, SIZE, endpoint=False)[None, :]
        v = np.linspace(0.0, 1.0, SIZE, endpoint=False)[:, None]
        f_med = tileable_fbm(SIZE, 4, seed=808, octaves=4)
        f_fine = tileable_fbm(SIZE, 16, seed=811, octaves=4)
        flutes = 10.0
        courses = 6.0
        arc = 0.5 + 0.5 * np.cos(u * flutes * 2.0 * np.pi)
        arc_shaped = np.power(arc, 0.72)
        cy = (v * courses) % 1.0
        drip = 1.0 - smoothstep(0.03, 0.12, cy)
        row_i = np.floor(v * courses).astype(np.int32)
        col_i = np.floor(u * flutes).astype(np.int32)
        rng = np.random.default_rng(809)
        lut = rng.random((int(courses), int(flutes)), dtype=np.float32)
        var = lut[row_i % int(courses), col_i % int(flutes)]
        moss = smoothstep(0.62, 0.86, f_med) * (1.0 - arc_shaped * 0.75)
        base = np.array([0.16, 0.19, 0.24])[None, None, :] * (0.76 + 0.44 * arc_shaped[..., None] * (0.7 + 0.6 * var[..., None]))
        base = base * (1.0 - moss[..., None] * 0.55) + np.array([0.12, 0.20, 0.14])[None, None, :] * (moss[..., None] * 0.55)
        base = base * (1.0 - drip[..., None] * 0.72) + np.array([0.05, 0.06, 0.08])[None, None, :] * (drip[..., None] * 0.72)
        base = np.clip(base + (f_fine[..., None] - 0.5) * 0.05, 0.0, 1.0)
        lin = calibrate_linear_mean(np.power(base, 2.2), 0.082)
        h_norm = np.clip(arc_shaped * 0.62 + (1.0 - cy) * 0.28 - drip * 0.36 + f_fine * 0.08, 0.0, 1.0)
        ao = np.clip((0.50 + arc_shaped * 0.50) * (1.0 - drip * 0.46), 0.32, 1.0)
        puddle = np.clip((1.0 - arc_shaped) * 0.42, 0.0, 0.50)
        rough = np.clip(0.38 + (1.0 - arc_shaped) * 0.18 + moss * 0.28 - puddle * 0.15, 0.18, 0.88)
        metal = np.full((SIZE, SIZE), 0.05, dtype=np.float32)
        normal = sobel_normal_from_height(h_norm, strength=6.0)
        print("  source: procedural 512x512 fluted slate fallback")
    write_outputs("song_slate_roof_tile", lin, normal, ao, rough, metal, puddle)


def bake_camphor_timber() -> None:
    raw_candidates = sorted(RAW_DIR.glob("aged_camphor_timber_raw.*"))
    if raw_candidates:
        srgb = load_raw_square(raw_candidates[0])
        lin = np.power(np.clip(srgb, 0.0, 1.0), 2.2)
        lin = delight_low_freq(lin, sigma_frac=0.14)
        lin = make_seamless_toroidal(lin)
        lin = calibrate_linear_mean(lin, 0.095)
        h_raw = 0.299 * lin[:, :, 0] + 0.587 * lin[:, :, 1] + 0.114 * lin[:, :, 2]
        h_norm = (h_raw - h_raw.min()) / max(float(h_raw.max() - h_raw.min()), 1e-4)
        ao = np.clip(0.72 + h_norm * 0.28, 0.45, 1.0)
        rough = np.clip(0.56 + (1.0 - h_norm) * 0.26, 0.34, 0.90)
        metal = np.zeros((SIZE, SIZE), dtype=np.float32)
        puddle = np.zeros((SIZE, SIZE), dtype=np.float32)
        normal = sobel_normal_from_height(h_norm, strength=3.6)
        print("  source: AI raw", raw_candidates[0])
    else:
        u = np.linspace(0.0, 1.0, SIZE, endpoint=False)[None, :]
        v = np.linspace(0.0, 1.0, SIZE, endpoint=False)[:, None]
        f_med = tileable_fbm(SIZE, 4, seed=202, octaves=4)
        f_fine = tileable_fbm(SIZE, 16, seed=207, octaves=4)
        planks = 6.0
        py = v * planks
        pi = np.floor(py).astype(np.int32)
        fy = py - np.floor(py)
        seam_y = 1.0 - smoothstep(0.012, 0.042, np.minimum(fy, 1.0 - fy))
        rng = np.random.default_rng(203)
        plut = rng.random(int(planks), dtype=np.float32)
        prng = plut[pi % int(planks)]
        ring = 0.5 + 0.5 * np.sin((fy * 12.0 + f_med * 3.0 + prng * 5.0) * 2.0 * np.pi)
        grain = ring * 0.55 + f_fine * 0.45
        dark = np.array([0.21, 0.15, 0.10])[None, None, :]
        warm = np.array([0.38, 0.28, 0.19])[None, None, :]
        t = (grain * 0.72 + prng * 0.28)[..., None]
        col = dark * (1.0 - t) + warm * t
        col = col * (1.0 - seam_y[..., None] * 0.72) + np.array([0.07, 0.05, 0.03])[None, None, :] * (seam_y[..., None] * 0.72)
        lin = calibrate_linear_mean(np.power(np.clip(col, 0.0, 1.0), 2.2), 0.095)
        h_norm = np.clip((1.0 - seam_y * 0.58) * (0.55 + grain * 0.30), 0.0, 1.0)
        ao = np.clip((1.0 - seam_y * 0.52) * (0.85 + grain * 0.15), 0.40, 1.0)
        rough = np.clip(0.56 + (1.0 - grain) * 0.24 + seam_y * 0.12, 0.34, 0.92)
        metal = np.zeros((SIZE, SIZE), dtype=np.float32)
        puddle = np.zeros((SIZE, SIZE), dtype=np.float32)
        normal = sobel_normal_from_height(h_norm, strength=3.4)
        print("  source: procedural 512x512 camphor timber fallback")
    write_outputs("aged_camphor_timber", lin, normal, ao, rough, metal, puddle)


def bake_rammed_earth() -> None:
    raw_candidates = sorted(RAW_DIR.glob("rammed_earth_lime_raw.*"))
    if raw_candidates:
        srgb = load_raw_square(raw_candidates[0])
        lin = np.power(np.clip(srgb, 0.0, 1.0), 2.2)
        lin = delight_low_freq(lin, sigma_frac=0.14)
        lin = make_seamless_toroidal(lin)
        lin = calibrate_linear_mean(lin, 0.185)
        h_raw = 0.299 * lin[:, :, 0] + 0.587 * lin[:, :, 1] + 0.114 * lin[:, :, 2]
        h_norm = (h_raw - h_raw.min()) / max(float(h_raw.max() - h_raw.min()), 1e-4)
        ao = np.clip(0.84 + h_norm * 0.16, 0.60, 1.0)
        rough = np.clip(0.84 + (1.0 - h_norm) * 0.12, 0.68, 0.98)
        metal = np.zeros((SIZE, SIZE), dtype=np.float32)
        puddle = np.zeros((SIZE, SIZE), dtype=np.float32)
        normal = sobel_normal_from_height(h_norm, strength=2.4)
        print("  source: AI raw", raw_candidates[0])
    else:
        f_med = tileable_fbm(SIZE, 4, seed=309, octaves=4)
        f_fine = tileable_fbm(SIZE, 16, seed=313, octaves=4)
        v = np.linspace(0.0, 1.0, SIZE, endpoint=False)[:, None]
        strata = 0.5 + 0.5 * np.sin((v * 3.0 + f_med * 0.45) * 2.0 * np.pi)
        grit = f_med * 0.50 + f_fine * 0.50
        stain = smoothstep(0.62, 0.88, tileable_fbm(SIZE, 3, seed=317, octaves=4))
        c0 = np.array([0.55, 0.48, 0.37])[None, None, :]
        c1 = np.array([0.67, 0.59, 0.46])[None, None, :]
        t = (strata * 0.14 + grit * 0.86)[..., None]
        col = c0 * (1.0 - t) + c1 * t
        col = col * (1.0 - stain[..., None] * 0.24) + np.array([0.36, 0.32, 0.25])[None, None, :] * (stain[..., None] * 0.24)
        lin = calibrate_linear_mean(np.power(np.clip(col, 0.0, 1.0), 2.2), 0.185)
        h_norm = np.clip(0.50 + strata * 0.04 + grit * 0.22 - stain * 0.05, 0.0, 1.0)
        ao = np.clip(0.86 + grit * 0.14, 0.65, 1.0)
        rough = np.clip(0.84 + grit * 0.12 - stain * 0.05, 0.70, 0.98)
        metal = np.zeros((SIZE, SIZE), dtype=np.float32)
        puddle = np.zeros((SIZE, SIZE), dtype=np.float32)
        normal = sobel_normal_from_height(h_norm, strength=2.0)
        print("  source: procedural 512x512 rammed earth fallback")
    write_outputs("rammed_earth_lime", lin, normal, ao, rough, metal, puddle)


def main() -> None:
    os.makedirs(OUT_DIR, exist_ok=True)
    print(f"Baking 512x512 seamless OpenPBR maps into {OUT_DIR} ...")
    bake_flagstone()
    bake_roof_tile()
    bake_camphor_timber()
    bake_rammed_earth()
    print("Done.")


if __name__ == "__main__":
    main()
