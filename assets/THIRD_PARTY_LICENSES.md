# Third-Party Assets & Licenses — Nomos Engine (`assets/`)

All third-party photogrammetry scans, HDRIs, and botanical alpha-card assets included in `assets/` are **CC0 1.0 Universal (Public Domain Dedication)** and verified free for commercial use, modification, and redistribution.

| Engine Asset Path | Upstream Asset ID | Source | License | Author / Processing |
| --- | --- | --- | --- | --- |
| `assets/env/rogland_moonlit_night_1k.hdr` | `rogland_moonlit_night` (1K Radiance `.hdr`) | [Poly Haven](https://polyhaven.com/a/rogland_moonlit_night) | CC0 1.0 | Greg Zaal / Poly Haven (unmodified 1K equirectangular HDRI) |
| `assets/meshes/qinghe_1122/scan_moss_boulder_v1.glb` | `namaqualand_boulder_02` (2K photogrammetry) | [Poly Haven](https://polyhaven.com/a/namaqualand_boulder_02) | CC0 1.0 | Poly Haven; decimated & packed into glTF 2.0 via `tools/asset_factory/ingest_scanned_assets.py` |
| `assets/meshes/qinghe_1122/scan_antique_jar_v1.glb` | `antique_ceramic_vase_01` (2K photogrammetry) | [Poly Haven](https://polyhaven.com/a/antique_ceramic_vase_01) | CC0 1.0 | Poly Haven; scaled to courtyard urn (0.82 m) & packed via `ingest_scanned_assets.py` |
| `assets/meshes/qinghe_1122/scan_courtyard_fern_v1.glb` | `fern_02` (1K botanical `ALPHA_MASK` scan) | [Poly Haven](https://polyhaven.com/a/fern_02) | CC0 1.0 | Poly Haven; alpha mask merged into RGBA PNG, clump arranged, `doubleSided=True` |
| `assets/meshes/qinghe_1122/ai_song_guardian_lion_v1.glb` | Generated from studio concept image via `tencent/Hunyuan3D-2mini` + `rock_01` (1K PBR) | Internal + HuggingFace (`tencent/Hunyuan3D-2mini`) + [Poly Haven](https://polyhaven.com/a/rock_01) | Tencent Hunyuan3D-2 Community License / CC0 1.0 | Generated on Google Colab GPU; decimated, box-projected UVs, BVH AO/curvature baked, and `rock_01` granite PBR packed via `ingest_scanned_assets.py` |
| `assets/meshes/qinghe_1122/ai_song_guardian_lion_v1.glb` (embedded granite PBR) | `rock_01` (1K Diffuse, ARM, OpenGL Normal) | [Poly Haven](https://polyhaven.com/a/rock_01) | CC0 1.0 | Poly Haven; desaturated/cooled, ARM roughness remapped to `[0.78, 0.98]` with zero metallic, normal XY recentered |
