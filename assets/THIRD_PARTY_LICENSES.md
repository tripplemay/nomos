# Third-Party Assets & Licenses — Nomos Engine (`assets/`)

All third-party photogrammetry scans, HDRIs, and botanical alpha-card assets included in `assets/` are **CC0 1.0 Universal (Public Domain Dedication)** and verified free for commercial use, modification, and redistribution.

| Engine Asset Path | Upstream Asset ID | Source | License | Author / Processing |
| --- | --- | --- | --- | --- |
| `assets/env/rogland_moonlit_night_1k.hdr` | `rogland_moonlit_night` (1K Radiance `.hdr`) | [Poly Haven](https://polyhaven.com/a/rogland_moonlit_night) | CC0 1.0 | Greg Zaal / Poly Haven (unmodified 1K equirectangular HDRI) |
| `assets/meshes/qinghe_1122/scan_moss_boulder_v1.glb` | `namaqualand_boulder_02` (2K photogrammetry) | [Poly Haven](https://polyhaven.com/a/namaqualand_boulder_02) | CC0 1.0 | Poly Haven; decimated & packed into glTF 2.0 via `tools/asset_factory/ingest_scanned_assets.py` |
| `assets/meshes/qinghe_1122/scan_antique_jar_v1.glb` | `antique_ceramic_vase_01` (2K photogrammetry) | [Poly Haven](https://polyhaven.com/a/antique_ceramic_vase_01) | CC0 1.0 | Poly Haven; scaled to courtyard urn (0.82 m) & packed via `ingest_scanned_assets.py` |
| `assets/meshes/qinghe_1122/scan_courtyard_fern_v1.glb` | `fern_02` (1K botanical `ALPHA_MASK` scan) | [Poly Haven](https://polyhaven.com/a/fern_02) | CC0 1.0 | Poly Haven; alpha mask merged into RGBA PNG, clump arranged, `doubleSided=True` |
| `assets/meshes/qinghe_1122/scan_stone_statue_v1.glb` | `concrete_cat_statue` (2K photogrammetry) | [Poly Haven](https://polyhaven.com/a/concrete_cat_statue) | CC0 1.0 | Rico Cilliers & Riley Queen / Poly Haven; unmodified textures resized to `1536px`, scaled to `1.18 m`, `metallicFactor=0` |
| `assets/meshes/qinghe_1122/ai_song_guardian_lion_v1.glb` | Generated from studio concept image via Tencent `Hunyuan3D 3.6` (`hy-3d-3.6` via TokenHub) | Internal + Tencent Cloud TokenHub (`hy-3d-3.6`) | Tencent Cloud / Hunyuan3D 3.6 Commercial API Terms | Generated at `1,998,640` tris with native `4096x4096` PBR maps; decimated to `37,994` tris preserving UV0 & outward winding, maps scaled to `1536px` with `1024px` Cycles `0.55m` AO, `roughness >= 0.76`, `metallicFactor=0` via `ingest_scanned_assets.py` |
| `assets/meshes/qinghe_1122/ai_song_guardian_lion_v1.glb` (legacy fallback PBR maps) | `rock_01` & `rock_boulder_dry` (1K Diffuse, ARM, OpenGL Normal) | [Poly Haven](https://polyhaven.com/a/rock_01) / [Poly Haven](https://polyhaven.com/a/rock_boulder_dry) | CC0 1.0 | Used by `--force-retexture` / shape-only A2 bake path (`bake_lion_pbr.py`) |
