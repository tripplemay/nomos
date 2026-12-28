#!/usr/bin/env python3
"""Industrial 2K Multi-Scale Song Granite PBR Synthesizer (Stage A2-2).

Reads Blender Cycles `selected_to_active` 2K baked maps from `bake_dir`:
  - `lion_hp_normal_2k.png` (16-bit tangent-space normal from high-poly -> low-poly)
  - `lion_hp_ao_2k.png`     (16-bit Cycles ray-traced AO)
  - `lion_hp_wpos_2k.png`   (16-bit normalized bbox world position)
  - `lion_hp_wnrm_2k.png`   (16-bit world normal * 0.5 + 0.5)
  - `bake_meta.json`        (bbox min/max for exact world position decoding)

Blends Poly Haven CC0 `rock_01` + `rock_boulder_dry` triplanar granite grain with 5
weathering passes (cavity grime, convex ridge chalk, rainwater streaks, basal moss,
and exact RNM macro+micro normal fusion) into `lion_a2_{diff,arm,nor}.jpg`.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image


def _load_rgb_u16_or_u8(path: Path) -> np.ndarray:
    im = Image.open(path)
    arr = np.asarray(im)
    if arr.dtype == np.uint16:
        out = arr.astype(np.float32) / 65535.0
    elif arr.dtype == np.int32:
        out = np.clip(arr.astype(np.float32) / 65535.0, 0.0, 1.0)
    else:
        out = arr.astype(np.float32) / 255.0
    if out.ndim == 2:
        out = np.stack([out, out, out], axis=-1)
    elif out.shape[-1] == 4:
        out = out[..., :3]
    return out


def _sample_tile_bilinear(tex: np.ndarray, u: np.ndarray, v: np.ndarray) -> np.ndarray:
    h, w = tex.shape[:2]
    fu = np.mod(u, 1.0) * (w - 1)
    fv = np.mod(v, 1.0) * (h - 1)
    x0 = np.floor(fu).astype(np.int32)
    y0 = np.floor(fv).astype(np.int32)
    x1 = (x0 + 1) % w
    y1 = (y0 + 1) % h
    fx = (fu - x0)[..., None]
    fy = (fv - y0)[..., None]
    c00 = tex[y0, x0]
    c10 = tex[y0, x1]
    c01 = tex[y1, x0]
    c11 = tex[y1, x1]
    return (c00 * (1.0 - fx) + c10 * fx) * (1.0 - fy) + (c01 * (1.0 - fx) + c11 * fx) * fy


def _triplanar_sample(tex: np.ndarray, wpos: np.ndarray, wnrm: np.ndarray, scale: float) -> np.ndarray:
    w = np.abs(wnrm) ** 4.0
    w = w / np.maximum(w.sum(axis=-1, keepdims=True), 1e-5)
    # Blender Z-up: XY (top/bottom), YZ (side X), XZ (front/back Y).
    cx = _sample_tile_bilinear(tex, wpos[..., 1] * scale, wpos[..., 2] * scale)
    cy = _sample_tile_bilinear(tex, wpos[..., 0] * scale, wpos[..., 2] * scale)
    cz = _sample_tile_bilinear(tex, wpos[..., 0] * scale, wpos[..., 1] * scale)
    return cx * w[..., 0:1] + cy * w[..., 1:2] + cz * w[..., 2:3]


def _box_blur(img: np.ndarray, radius: int) -> np.ndarray:
    """Fast separable box blur for curvature divergence smoothing."""
    if radius <= 0:
        return img
    k = 2 * radius + 1
    out = img.copy()
    # Horizontal
    p = np.pad(out, ((0, 0), (radius, radius)) + ((0, 0),) * (out.ndim - 2), mode="edge")
    cs = np.cumsum(p, axis=1, dtype=np.float32)
    zero = np.zeros((cs.shape[0], 1) + cs.shape[2:], dtype=np.float32)
    cs = np.concatenate([zero, cs], axis=1)
    out = (cs[:, k:] - cs[:, :-k]) / float(k)
    # Vertical
    p = np.pad(out, ((radius, radius), (0, 0)) + ((0, 0),) * (out.ndim - 2), mode="edge")
    cs = np.cumsum(p, axis=0, dtype=np.float32)
    zero = np.zeros((1,) + cs.shape[1:], dtype=np.float32)
    cs = np.concatenate([zero, cs], axis=0)
    out = (cs[k:, :] - cs[:-k, :]) / float(k)
    return out


def _rnm_blend(n_macro: np.ndarray, n_micro: np.ndarray) -> np.ndarray:
    """Reoriented Normal Mapping (exact tangent-space composition)."""
    t = n_macro.copy()
    t[..., 2] += 1.0
    u = n_micro.copy()
    u[..., 0] = -u[..., 0]
    u[..., 1] = -u[..., 1]
    dtu = np.sum(t * u, axis=-1, keepdims=True)
    res = t * dtu / np.maximum(t[..., 2:3], 1e-4) - u
    inv_l = 1.0 / np.maximum(np.sqrt(np.sum(res * res, axis=-1, keepdims=True)), 1e-6)
    res = res * inv_l
    res[..., 2] = np.maximum(res[..., 2], 0.08)
    inv_l2 = 1.0 / np.maximum(np.sqrt(np.sum(res * res, axis=-1, keepdims=True)), 1e-6)
    return res * inv_l2


def synthesize(bake_dir: Path, ph_dir: Path, out_size: int = 1536) -> None:
    meta = json.loads((bake_dir / "bake_meta.json").read_text(encoding="utf-8"))
    bmin = np.array(meta["bmin"], dtype=np.float32)
    bmax = np.array(meta["bmax"], dtype=np.float32)

    nor_raw = _load_rgb_u16_or_u8(bake_dir / "lion_hp_normal_2k.png")
    ao_raw = _load_rgb_u16_or_u8(bake_dir / "lion_hp_ao_2k.png")[..., 0]
    wpos_norm = _load_rgb_u16_or_u8(bake_dir / "lion_hp_wpos_2k.png")
    wnrm_raw = _load_rgb_u16_or_u8(bake_dir / "lion_hp_wnrm_2k.png")

    wpos = bmin + wpos_norm * (bmax - bmin)
    wnrm = wnrm_raw * 2.0 - 1.0
    wnrm = wnrm / np.maximum(np.sqrt(np.sum(wnrm * wnrm, axis=-1, keepdims=True)), 1e-5)

    # Load Poly Haven CC0 rock maps for multi-scale triplanar crystalline granite grain + patina.
    r1_diff = _load_rgb_u16_or_u8(ph_dir / "rock_01_diffuse_1k.jpg")
    rb_diff = _load_rgb_u16_or_u8(ph_dir / "rock_boulder_dry_diffuse_1k.jpg")
    r1_nor = _load_rgb_u16_or_u8(ph_dir / "rock_01_nor_prep_1k.jpg")
    r1_arm = _load_rgb_u16_or_u8(ph_dir / "rock_01_arm_prep_1k.jpg")

    # Multi-scale granite base (cool-neutral Song carved granite).
    d_fine = _triplanar_sample(r1_diff, wpos, wnrm, scale=1.85)
    d_macro = _triplanar_sample(rb_diff, wpos, wnrm, scale=0.72)
    # Desaturate macro patina so it reads as weathered granite minerals rather than tan sandstone.
    lum_m = (d_macro[..., 0] * 0.2126 + d_macro[..., 1] * 0.7152 + d_macro[..., 2] * 0.0722)[..., None]
    d_macro = d_macro * 0.22 + lum_m * 0.78
    lum_f = (d_fine[..., 0] * 0.2126 + d_fine[..., 1] * 0.7152 + d_fine[..., 2] * 0.0722)[..., None]
    d_fine = d_fine * 0.42 + lum_f * 0.58

    albedo = np.clip((d_fine * 0.76 + d_macro * 0.24) * np.array([0.86, 0.89, 0.93], dtype=np.float32), 0.06, 0.92)
    micro_rough = _triplanar_sample(r1_arm, wpos, wnrm, scale=1.85)[..., 1]
    rough = np.clip(0.80 + (micro_rough - 0.78) * 0.90, 0.78, 0.98)

    # Pixel-level 2K curvature / cavity smoothed past marching-cubes stair-stepping.
    wnrm_s = _box_blur(wnrm, 2)
    wpos_s = _box_blur(wpos, 2)
    wpos_blur_l = _box_blur(wpos, 10)
    curv_l = np.sum(wnrm_s * (wpos_s - wpos_blur_l), axis=-1)
    convex = np.clip(curv_l * 48.0, 0.0, 1.0)
    concave = np.clip(-curv_l * 60.0, 0.0, 1.0)

    # Suppress seams/background outside UV islands (where ao_raw is almost zero or wnrm is flat-invalid).
    ao_clean = np.clip(ao_raw, 0.08, 1.0)

    # Pass 1: Deep Carved Cavity Grime (eye sockets, mouth, mane curls, lotus petals).
    cavity_mask = np.clip((1.0 - np.power(ao_clean, 1.35)) * 0.85 + concave * 0.45, 0.0, 1.0)
    albedo = albedo * (1.0 - cavity_mask[..., None] * 0.56)
    rough = np.maximum(rough, 0.88 + cavity_mask * 0.09)

    # Pass 2: Chalky Convex Ridge Weathering (mane crests, brows, nose bridge, claws, lotus rims).
    ridge = np.clip((convex - 0.14) / 0.65, 0.0, 1.0)
    albedo = np.clip(albedo * (1.0 + ridge[..., None] * 0.30) + np.array([0.02, 0.022, 0.024], dtype=np.float32) * ridge[..., None], 0.04, 0.92)
    rough = np.clip(rough + ridge * 0.05, 0.78, 0.98)

    # Pass 3: Downward Rainwater Streak Patina (under overhangs / vertical surfaces).
    streak_h = 0.5 + 0.5 * np.sin(wpos[..., 0] * 38.0 + np.sin(wpos[..., 1] * 29.0) * 1.6 + np.cos(wpos[..., 2] * 3.5) * 0.8)
    streak_l = 0.5 + 0.5 * np.cos(wpos[..., 1] * 52.0 - np.sin(wpos[..., 0] * 41.0) * 1.4)
    rain_streak = np.clip((streak_h * 0.6 + streak_l * 0.4 - 0.32) * 1.45, 0.0, 1.0)
    vert_mask = np.clip(1.0 - np.abs(wnrm[..., 2]) * 1.15, 0.0, 1.0)
    under_mask = np.clip(0.35 + (0.28 - wnrm[..., 2]) * 1.1, 0.0, 1.0) * vert_mask
    streak_amt = rain_streak * under_mask * (0.25 + 0.75 * (1.0 - ao_clean)) * 0.34
    albedo = albedo * (1.0 - streak_amt[..., None] * np.array([0.62, 0.60, 0.58], dtype=np.float32))

    # Pass 4: Basal Courtyard Moss & Damp Plinth (lotus plinth base wpos.z < 0.46m).
    z_m = wpos[..., 2]
    basal = np.clip((0.46 - z_m) / 0.46, 0.0, 1.0)
    basal = basal * basal * (3.0 - 2.0 * basal)
    moss_noise = np.clip((d_macro[..., 1] - 0.36) * 2.6 + (1.0 - ao_clean) * 0.75, 0.0, 1.0)
    up_bonus = np.clip(wnrm[..., 2] * 0.65 + 0.35, 0.0, 1.0)
    moss_mask = np.clip(basal * moss_noise * up_bonus * 0.92, 0.0, 0.78)
    moss_col = np.array([0.14, 0.21, 0.11], dtype=np.float32)
    albedo = albedo * (1.0 - moss_mask[..., None]) + moss_col * moss_mask[..., None]
    # Damp basal stone darkening.
    albedo = albedo * (1.0 - basal[..., None] * 0.24)
    rough = np.clip(rough + moss_mask * 0.08, 0.78, 0.98)

    # Subtle upward calcium dust/lichen highlight on shoulders & crown.
    up_dust = np.clip((wnrm[..., 2] - 0.55) / 0.45, 0.0, 1.0) * np.clip(ao_clean - 0.25, 0.0, 1.0) * 0.14
    albedo = np.clip(albedo * (1.0 + up_dust[..., None] * np.array([0.92, 0.95, 1.0], dtype=np.float32)), 0.04, 0.92)

    # Pass 5: Exact RNM Normal Blending (2K High-to-Low Sculpt Normal + triplanar rock_01 micro normal).
    n_macro = nor_raw * 2.0 - 1.0
    n_macro_len = np.maximum(np.sqrt(np.sum(n_macro * n_macro, axis=-1, keepdims=True)), 1e-6)
    n_macro = n_macro / n_macro_len

    # Sample micro normal as XY perturbation scaled 0.65 (authentic fine granite pores & chisel grit).
    n_micro_raw = _triplanar_sample(r1_nor, wpos, wnrm, scale=2.65) * 2.0 - 1.0
    n_micro = np.empty_like(n_micro_raw)
    n_micro[..., 0] = n_micro_raw[..., 0] * 0.65
    n_micro[..., 1] = n_micro_raw[..., 1] * 0.65
    n_micro[..., 2] = np.maximum(n_micro_raw[..., 2], 0.25)
    n_micro = n_micro / np.maximum(np.sqrt(np.sum(n_micro * n_micro, axis=-1, keepdims=True)), 1e-6)
    n_final = _rnm_blend(n_macro, n_micro)
    nor_out = np.clip(n_final * 0.5 + 0.5, 0.0, 1.0)

    # Pack ARM: R = 2K Cycles AO, G = strictly matte stone roughness [0.78..0.98], B = 0.0 metallic.
    ao_out = np.clip(ao_clean, 0.14, 1.0)
    arm_out = np.stack([ao_out, np.clip(rough, 0.78, 0.98), np.zeros_like(ao_out)], axis=-1)

    def _save(arr: np.ndarray, name: str, q: int) -> None:
        im = Image.fromarray(np.clip(arr * 255.0 + 0.5, 0, 255).astype(np.uint8))
        if im.size[0] != out_size or im.size[1] != out_size:
            im = im.resize((out_size, out_size), Image.Resampling.LANCZOS)
        dst = bake_dir / name
        im.save(dst, quality=q, optimize=True)
        print(
            f"  [synth] {name:18s} {out_size}x{out_size} {dst.stat().st_size//1024:4d} KiB "
            f"mean={[round(float(arr[...,c].mean()),3) for c in range(3)]} "
            f"std={[round(float(arr[...,c].std()),3) for c in range(3)]}"
        )

    _save(albedo, "lion_a2_diff.jpg", 88)
    _save(arm_out, "lion_a2_arm.jpg", 90)
    _save(nor_out, "lion_a2_nor.jpg", 90)


if __name__ == "__main__":
    bdir = Path(sys.argv[1]).resolve()
    pdir = Path(sys.argv[2]).resolve()
    sz = int(sys.argv[3]) if len(sys.argv) > 3 else 1536
    synthesize(bdir, pdir, sz)
