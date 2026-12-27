#!/usr/bin/env python3
"""Deterministic 512x512 seamless OpenPBR texture baker for Nomos Engine (VS-3).

Converts raw overhead AI textures (from Nano Banana / Dreamina) into:
  - linear-calibrated de-lighted albedo (`*_albedo.png`, RGBA8)
  - seamless Sobel tangent-space normal map (`*_normal.png`, RGBA8, +Z out)
  - packed ORM + wet puddle mask (`*_orm.png`, R=AO, G=Rough, B=Metal, A=Puddle)

Supports all 10 Northern Song core material slots with strict physical roughness
and zero puddle masking on vertical/matte architectural surfaces.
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
    dx = np.abs(x - 0.5) * 2.0
    dy = np.abs(y - 0.5) * 2.0
    d = np.maximum(dx, dy)
    w_shift = smoothstep(0.58, 0.96, d)[..., None]
    return arr * (1.0 - w_shift) + shifted * w_shift


def delight_low_freq(lin_rgb: np.ndarray, sigma_frac: float = 0.14) -> np.ndarray:
    """Remove broad lighting gradients via FFT Gaussian high-pass normalization."""
    h, w, _ = lin_rgb.shape
    mean_col = lin_rgb.mean(axis=(0, 1), keepdims=True)
    fy = np.fft.fftfreq(h)[:, None]
    fx = np.fft.fftfreq(w)[None, :]
    gauss = np.exp(-2.0 * (np.pi ** 2) * (fx ** 2 + fy ** 2) * ((sigma_frac * h) ** 2) / (h ** 2))
    out = np.empty_like(lin_rgb)
    for c in range(3):
        spec = np.fft.fft2(lin_rgb[:, :, c])
        low = np.real(np.fft.ifft2(spec * gauss))
        low_mean = max(float(low.mean()), 1e-4)
        out[:, :, c] = lin_rgb[:, :, c] * (low_mean / np.maximum(low, low_mean * 0.45))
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
    """Deterministic tileable value noise in [0, 1]."""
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


def find_raw(slot: str) -> Path | None:
    for ext in ("png", "jpg", "jpeg", "webp"):
        p = RAW_DIR / f"{slot}_raw.{ext}"
        if p.is_file():
            return p
    return None


def load_raw_linear(path: Path, tint: tuple[float, float, float], target_luma: float) -> tuple[np.ndarray, np.ndarray]:
    img = Image.open(path).convert("RGB")
    w, h = img.size
    side = min(w, h)
    left = (w - side) // 2
    top = (h - side) // 2
    img = img.crop((left, top, left + side, top + side)).resize((SIZE, SIZE), Image.Resampling.LANCZOS)
    srgb = np.asarray(img, dtype=np.float32) / 255.0
    lin = np.power(np.clip(srgb, 0.0, 1.0), 2.2)
    lin = delight_low_freq(lin, sigma_frac=0.14)
    lin = make_seamless_toroidal(lin)
    lin = np.clip(lin * np.array(tint, dtype=np.float32), 0.0, 1.0)
    luma = 0.2126 * lin[:, :, 0] + 0.7152 * lin[:, :, 1] + 0.0722 * lin[:, :, 2]
    scale = target_luma / max(float(luma.mean()), 1e-4)
    lin = np.clip(lin * scale, 0.004, 0.92)
    h_raw = 0.299 * lin[:, :, 0] + 0.587 * lin[:, :, 1] + 0.114 * lin[:, :, 2]
    h_norm = (h_raw - h_raw.min()) / max(float(h_raw.max() - h_raw.min()), 1e-4)
    return lin, h_norm


def calibrate_linear_mean(lin: np.ndarray, target_luma: float) -> np.ndarray:
    luma = 0.2126 * lin[:, :, 0] + 0.7152 * lin[:, :, 1] + 0.0722 * lin[:, :, 2]
    scale = target_luma / max(float(luma.mean()), 1e-4)
    return np.clip(lin * scale, 0.004, 0.92)


def write_outputs(name: str, lin_rgb: np.ndarray, normal_rgba: np.ndarray, ao: np.ndarray, rough: np.ndarray, metal: np.ndarray, puddle: np.ndarray, source: str) -> None:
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
    print(f"  [{source:4s}] {name:24s} | luma={mean_l:.3f} | nrm_z>={int(normal_rgba[:, :, 2].min()):3d} | rough=[{rough.min():.2f},{rough.max():.2f}] | metal=[{metal.min():.2f},{metal.max():.2f}] | puddle={puddle.mean():.2f}")


def bake_ai_or_procedural(
    slot: str,
    tint: tuple[float, float, float],
    target_luma: float,
    normal_strength: float,
    ao_range: tuple[float, float],
    rough_range: tuple[float, float],
    metal_range: tuple[float, float],
    puddle_mode: str,
    fallback_seed: int,
    fallback_rgb: tuple[float, float, float],
    fallback_freq: int = 6,
) -> None:
    raw_path = find_raw(slot)
    if raw_path is not None:
        lin, h_norm = load_raw_linear(raw_path, tint, target_luma)
        src = "AI"
    else:
        f_med = tileable_fbm(SIZE, fallback_freq, seed=fallback_seed, octaves=5)
        f_fine = tileable_fbm(SIZE, fallback_freq * 4, seed=fallback_seed + 17, octaves=4)
        h_norm = np.clip(f_med * 0.65 + f_fine * 0.35, 0.0, 1.0)
        base = np.array(fallback_rgb, dtype=np.float32)[None, None, :] * (0.72 + 0.56 * h_norm[..., None])
        lin = calibrate_linear_mean(np.power(np.clip(base, 0.0, 1.0), 2.2), target_luma)
        src = "PROC"

    ao = np.clip(ao_range[0] + (ao_range[1] - ao_range[0]) * h_norm, 0.25, 1.0)
    if puddle_mode == "flagstone":
        mortar = 1.0 - smoothstep(0.14, 0.36, h_norm)
        puddle = np.clip(0.36 + h_norm * 0.18 - mortar * 0.26, 0.10, 0.58)
        ao = np.clip(1.0 - mortar * 0.58 + (h_norm - 0.5) * 0.12, 0.32, 1.0)
        rough = np.clip(rough_range[0] + (1.0 - h_norm) * (rough_range[1] - rough_range[0]) - puddle * 0.18, 0.20, 0.90)
    elif puddle_mode == "roof":
        puddle = np.clip((1.0 - h_norm) * 0.36, 0.0, 0.45)
        rough = np.clip(rough_range[0] + (1.0 - h_norm) * (rough_range[1] - rough_range[0]) - puddle * 0.12, 0.18, 0.88)
    else:
        puddle = np.zeros((SIZE, SIZE), dtype=np.float32)
        rough = np.clip(rough_range[0] + (1.0 - h_norm) * (rough_range[1] - rough_range[0]), 0.18, 0.98)

    metal = np.clip(metal_range[0] + h_norm * (metal_range[1] - metal_range[0]), 0.0, 1.0)
    normal = sobel_normal_from_height(h_norm, strength=normal_strength)
    write_outputs(slot, lin, normal, ao, rough, metal, puddle, src)


def main() -> None:
    os.makedirs(OUT_DIR, exist_ok=True)
    print(f"Baking 10 Northern Song 512x512 seamless OpenPBR slots into {OUT_DIR} ...")
    bake_ai_or_procedural(
        "wet_blue_flagstone", (0.88, 0.96, 1.12), 0.115, 5.2,
        (0.40, 1.00), (0.48, 0.72), (0.02, 0.02), "flagstone", 101, (0.28, 0.32, 0.38),
    )
    bake_ai_or_procedural(
        "song_slate_roof_tile", (0.86, 0.96, 1.16), 0.088, 5.8,
        (0.46, 1.00), (0.36, 0.68), (0.04, 0.06), "roof", 202, (0.20, 0.23, 0.28),
    )
    bake_ai_or_procedural(
        "aged_camphor_timber", (1.00, 0.95, 0.88), 0.105, 4.0,
        (0.58, 1.00), (0.58, 0.86), (0.00, 0.00), "none", 303, (0.34, 0.24, 0.16),
    )
    bake_ai_or_procedural(
        "rammed_earth_lime", (1.00, 0.96, 0.90), 0.195, 2.8,
        (0.76, 1.00), (0.86, 0.98), (0.00, 0.00), "none", 404, (0.56, 0.50, 0.40),
    )
    bake_ai_or_procedural(
        "carved_limestone", (0.94, 0.96, 1.02), 0.175, 4.6,
        (0.56, 1.00), (0.64, 0.88), (0.00, 0.02), "none", 505, (0.45, 0.46, 0.47),
    )
    bake_ai_or_procedural(
        "vermilion_lacquer", (1.06, 0.88, 0.82), 0.135, 3.0,
        (0.66, 1.00), (0.34, 0.62), (0.02, 0.06), "none", 606, (0.52, 0.18, 0.14),
    )
    bake_ai_or_procedural(
        "jin_iron_lamellar", (0.92, 0.94, 1.00), 0.115, 5.4,
        (0.52, 1.00), (0.28, 0.52), (0.72, 0.88), "none", 707, (0.28, 0.29, 0.32),
    )
    bake_ai_or_procedural(
        "woven_crate_wood", (1.00, 0.95, 0.86), 0.185, 4.2,
        (0.62, 1.00), (0.68, 0.92), (0.00, 0.00), "none", 808, (0.48, 0.37, 0.24),
    )
    bake_ai_or_procedural(
        "hemp_grain_sack", (1.00, 0.96, 0.86), 0.215, 4.0,
        (0.66, 1.00), (0.88, 0.98), (0.00, 0.00), "none", 909, (0.54, 0.47, 0.34),
    )
    bake_ai_or_procedural(
        "dark_pine_foliage", (0.88, 1.04, 0.94), 0.085, 4.4,
        (0.48, 1.00), (0.74, 0.92), (0.00, 0.00), "none", 1009, (0.14, 0.22, 0.16),
    )
    print("Done.")


if __name__ == "__main__":
    main()
