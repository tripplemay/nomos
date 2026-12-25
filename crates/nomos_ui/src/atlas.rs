//! Dynamic incremental CJK / ASCII Signed-Distance-Field (SDF) glyph atlas.
//!
//! Uses a deterministic shelf bin-packer over a single-channel `u8` SDF texture, software
//! `DetMath::sqrt_f32` distance evaluation, `BTreeMap<char, GlyphAtlasEntry>` UV lookup,
//! and deterministic LRU eviction (with automatic shelf compaction when narrow slots fragment).

use std::collections::BTreeMap;

use nomos_core::math::DetMath;
use serde::{Deserialize, Serialize};

use crate::UiError;

/// Returns `true` if `ch` is a full-width CJK / East Asian wide codepoint.
#[inline]
pub fn is_cjk_wide(ch: char) -> bool {
    let cp = ch as u32;
    (0x2E80..=0x9FFF).contains(&cp)
        || (0xF900..=0xFAFF).contains(&cp)
        || (0xFF00..=0xFFEF).contains(&cp)
        || (0x20000..=0x2FA1F).contains(&cp)
}

/// Deterministic horizontal text width estimator (in pixels) for mixed CJK / ASCII strings.
///
/// Matches `nomos_mcp::ui_som::UiWidgetProbe::estimate_text_width_px`: wide CJK glyphs advance
/// `font_size_px`, while ASCII / narrow glyphs advance `(font_size_px * 6 + 5) / 10`.
#[inline]
pub fn measure_text_width_px(text: &str, font_size_px: u16) -> i32 {
    let f = i32::from(font_size_px.max(1));
    let ascii_w = (f * 6 + 5) / 10;
    let mut total = 0_i32;
    for ch in text.chars() {
        let advance = if is_cjk_wide(ch) { f } else { ascii_w };
        total = total.saturating_add(advance);
    }
    total
}

/// Configuration for [`CjkSdfAtlas`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct SdfAtlasConfig {
    /// Atlas texture width in texels (e.g. `512`).
    pub width: u32,
    /// Atlas texture height in texels (e.g. `512`).
    pub height: u32,
    /// Nominal glyph cell height (and full-width CJK glyph width) in texels (e.g. `32`).
    pub glyph_px: u32,
    /// Border padding around each packed glyph in texels to avoid bilinear bleed (e.g. `2`).
    pub padding_px: u32,
    /// Signed-distance spread radius in texels mapped across `0..=255` (e.g. `4`).
    pub sdf_spread_px: u32,
}

impl Default for SdfAtlasConfig {
    fn default() -> Self {
        Self {
            width: 512,
            height: 512,
            glyph_px: 32,
            padding_px: 2,
            sdf_spread_px: 4,
        }
    }
}

/// Metadata and normalized UV rectangle for a single cached glyph inside [`CjkSdfAtlas`].
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct GlyphAtlasEntry {
    pub codepoint: char,
    /// Inner glyph bitmap X origin inside the atlas (excluding outer padding).
    pub atlas_x: u32,
    /// Inner glyph bitmap Y origin inside the atlas (excluding outer padding).
    pub atlas_y: u32,
    /// Packed outer slot origin X (including padding).
    pub slot_x: u32,
    /// Packed outer slot origin Y (including padding).
    pub slot_y: u32,
    /// Packed outer slot width (including `2 * padding_px`).
    pub slot_w: u32,
    /// Packed outer slot height (including `2 * padding_px`).
    pub slot_h: u32,
    /// Inner glyph bitmap width in texels.
    pub width_px: u32,
    /// Inner glyph bitmap height in texels.
    pub height_px: u32,
    /// Logical horizontal advance in pixels at `glyph_px`.
    pub advance_px: u32,
    /// Normalized UV coordinates `(u0, v0, u1, v1)` in `[0.0, 1.0]`.
    pub u0: f32,
    pub v0: f32,
    pub u1: f32,
    pub v1: f32,
    /// Monotonic logical access counter for deterministic LRU eviction.
    pub last_used_seq: u64,
    /// `true` for wide CJK / full-width punctuation glyphs.
    pub is_cjk_wide: bool,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct AtlasShelf {
    y: u32,
    height: u32,
    cursor_x: u32,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct RecycledSlot {
    x: u32,
    y: u32,
    w: u32,
    h: u32,
}

/// Dynamic incremental single-channel (`u8`) CJK & ASCII SDF glyph atlas with shelf packing
/// and deterministic LRU eviction.
#[derive(Clone, Debug)]
pub struct CjkSdfAtlas {
    config: SdfAtlasConfig,
    pixels: Vec<u8>,
    entries: BTreeMap<char, GlyphAtlasEntry>,
    shelves: Vec<AtlasShelf>,
    recycled_slots: Vec<RecycledSlot>,
    next_shelf_y: u32,
    access_seq: u64,
    eviction_count: u64,
}

impl CjkSdfAtlas {
    /// Creates a new empty single-channel `u8` SDF atlas with the given [`SdfAtlasConfig`].
    pub fn new(config: SdfAtlasConfig) -> Result<Self, UiError> {
        if config.glyph_px < 8 {
            return Err(UiError::InvalidAtlasConfig(
                "glyph_px must be >= 8".to_owned(),
            ));
        }
        if config.sdf_spread_px == 0 {
            return Err(UiError::InvalidAtlasConfig(
                "sdf_spread_px must be >= 1".to_owned(),
            ));
        }
        let min_slot = config
            .glyph_px
            .checked_add(config.padding_px.saturating_mul(2))
            .ok_or_else(|| UiError::InvalidAtlasConfig("glyph slot size overflow".to_owned()))?;
        if config.width < min_slot || config.height < min_slot {
            return Err(UiError::InvalidAtlasConfig(format!(
                "atlas {}x{} too small for minimum full-width glyph slot {}x{}",
                config.width, config.height, min_slot, min_slot
            )));
        }
        let total_texels = (config.width as usize)
            .checked_mul(config.height as usize)
            .ok_or_else(|| UiError::InvalidAtlasConfig("atlas area overflow".to_owned()))?;
        if total_texels == 0 || total_texels > 16 * 1024 * 1024 {
            return Err(UiError::InvalidAtlasConfig(
                "atlas texel budget must be in 1..=16_777_216".to_owned(),
            ));
        }

        Ok(Self {
            config,
            pixels: vec![0_u8; total_texels],
            entries: BTreeMap::new(),
            shelves: Vec::new(),
            recycled_slots: Vec::new(),
            next_shelf_y: 0,
            access_seq: 0,
            eviction_count: 0,
        })
    }

    /// Atlas `(width, height)` in texels.
    #[inline]
    pub const fn dimensions(&self) -> (u32, u32) {
        (self.config.width, self.config.height)
    }

    /// Atlas configuration.
    #[inline]
    pub const fn config(&self) -> SdfAtlasConfig {
        self.config
    }

    /// Raw single-channel `u8` SDF texel buffer (`width * height`, row-major).
    #[inline]
    pub fn pixels(&self) -> &[u8] {
        &self.pixels
    }

    /// Deterministic `BTreeMap` of currently resident glyphs and their UV rectangles.
    #[inline]
    pub fn entries(&self) -> &BTreeMap<char, GlyphAtlasEntry> {
        &self.entries
    }

    /// Looks up a currently resident glyph without mutating LRU timestamps.
    #[inline]
    pub fn get(&self, ch: char) -> Option<&GlyphAtlasEntry> {
        self.entries.get(&ch)
    }

    /// Number of currently cached glyphs.
    #[inline]
    pub fn cached_glyph_count(&self) -> usize {
        self.entries.len()
    }

    /// Total number of deterministic LRU evictions performed over this atlas's lifetime.
    #[inline]
    pub const fn eviction_count(&self) -> u64 {
        self.eviction_count
    }

    /// Area occupancy of currently cached glyph slots in permille (`0..=1000`).
    pub fn occupancy_permille(&self) -> u16 {
        let total_area = u64::from(self.config.width) * u64::from(self.config.height);
        if total_area == 0 {
            return 0;
        }
        let used_area: u64 = self
            .entries
            .values()
            .map(|e| u64::from(e.slot_w) * u64::from(e.slot_h))
            .sum();
        ((used_area.saturating_mul(1000)) / total_area).min(1000) as u16
    }

    /// Ensures every codepoint in `text` is rasterized and resident in the atlas.
    ///
    /// Already-cached codepoints update their LRU sequence without re-rasterizing.
    /// Returns the resolved [`GlyphAtlasEntry`] for each character in `text` in string order.
    pub fn ensure_string(&mut self, text: &str) -> Result<Vec<GlyphAtlasEntry>, UiError> {
        let mut out = Vec::with_capacity(text.chars().count());
        for ch in text.chars() {
            out.push(self.ensure_char(ch)?);
        }
        Ok(out)
    }

    /// Ensures a single codepoint `ch` is cached in the atlas, dynamically rasterizing its SDF
    /// bitmap and performing deterministic LRU eviction if the atlas is full.
    pub fn ensure_char(&mut self, ch: char) -> Result<GlyphAtlasEntry, UiError> {
        self.access_seq = self.access_seq.saturating_add(1);
        let seq = self.access_seq;

        if let Some(existing) = self.entries.get_mut(&ch) {
            existing.last_used_seq = seq;
            return Ok(*existing);
        }

        let wide = is_cjk_wide(ch);
        let width_px = if wide {
            self.config.glyph_px
        } else {
            ((self.config.glyph_px * 6 + 5) / 10).max(6)
        };
        let height_px = self.config.glyph_px;
        let pad = self.config.padding_px;
        let slot_w = width_px + 2 * pad;
        let slot_h = height_px + 2 * pad;

        if slot_w > self.config.width || slot_h > self.config.height {
            return Err(UiError::GlyphTooLargeForAtlas {
                codepoint: ch,
                slot_w,
                slot_h,
                atlas_w: self.config.width,
                atlas_h: self.config.height,
            });
        }

        let (slot_x, slot_y) = self.allocate_slot_or_evict(slot_w, slot_h)?;
        let bitmap = rasterize_glyph_sdf(ch, width_px, height_px, self.config.sdf_spread_px, wide);
        self.clear_slot_pixels(slot_x, slot_y, slot_w, slot_h);
        let atlas_x = slot_x + pad;
        let atlas_y = slot_y + pad;
        self.blit_bitmap(atlas_x, atlas_y, width_px, height_px, &bitmap);

        let entry = self.make_entry(
            ch, slot_x, slot_y, slot_w, slot_h, width_px, height_px, wide, seq,
        );
        self.entries.insert(ch, entry);
        Ok(entry)
    }

    /// Computes a cross-platform deterministic BLAKE3 digest over atlas dimensions, full `u8`
    /// pixel texture bytes, and canonicalized UV entries in `BTreeMap` key order.
    pub fn atlas_blake3(&self) -> [u8; 32] {
        let mut hasher = blake3::Hasher::new();
        hasher.update(b"NOMOS_CJK_SDF_ATLAS_V1");
        hasher.update(&self.config.width.to_le_bytes());
        hasher.update(&self.config.height.to_le_bytes());
        hasher.update(&self.config.glyph_px.to_le_bytes());
        hasher.update(&self.config.padding_px.to_le_bytes());
        hasher.update(&self.config.sdf_spread_px.to_le_bytes());
        hasher.update(&self.pixels);
        hasher.update(&(self.entries.len() as u64).to_le_bytes());
        for (&ch, e) in &self.entries {
            hasher.update(&(ch as u32).to_le_bytes());
            hasher.update(&e.atlas_x.to_le_bytes());
            hasher.update(&e.atlas_y.to_le_bytes());
            hasher.update(&e.width_px.to_le_bytes());
            hasher.update(&e.height_px.to_le_bytes());
            hasher.update(&e.u0.to_le_bytes());
            hasher.update(&e.v0.to_le_bytes());
            hasher.update(&e.u1.to_le_bytes());
            hasher.update(&e.v1.to_le_bytes());
        }
        *hasher.finalize().as_bytes()
    }

    #[allow(clippy::too_many_arguments)]
    fn make_entry(
        &self,
        codepoint: char,
        slot_x: u32,
        slot_y: u32,
        slot_w: u32,
        slot_h: u32,
        width_px: u32,
        height_px: u32,
        is_cjk_wide: bool,
        last_used_seq: u64,
    ) -> GlyphAtlasEntry {
        let pad = self.config.padding_px;
        let atlas_x = slot_x + pad;
        let atlas_y = slot_y + pad;
        let inv_w = 1.0_f32 / (self.config.width as f32);
        let inv_h = 1.0_f32 / (self.config.height as f32);
        GlyphAtlasEntry {
            codepoint,
            atlas_x,
            atlas_y,
            slot_x,
            slot_y,
            slot_w,
            slot_h,
            width_px,
            height_px,
            advance_px: width_px,
            u0: DetMath::canonicalize_f32((atlas_x as f32) * inv_w),
            v0: DetMath::canonicalize_f32((atlas_y as f32) * inv_h),
            u1: DetMath::canonicalize_f32(((atlas_x + width_px) as f32) * inv_w),
            v1: DetMath::canonicalize_f32(((atlas_y + height_px) as f32) * inv_h),
            last_used_seq,
            is_cjk_wide,
        }
    }

    fn try_allocate_slot(&mut self, slot_w: u32, slot_h: u32) -> Option<(u32, u32)> {
        // 1. Best-fit recycled slot (deterministic tie-break by (waste, y, x)).
        let mut best_idx: Option<usize> = None;
        let mut best_key: (u64, u32, u32) = (u64::MAX, u32::MAX, u32::MAX);
        for (idx, slot) in self.recycled_slots.iter().enumerate() {
            if slot.w >= slot_w && slot.h >= slot_h {
                let waste = u64::from(slot.w) * u64::from(slot.h)
                    - u64::from(slot_w) * u64::from(slot_h);
                let key = (waste, slot.y, slot.x);
                if key < best_key {
                    best_key = key;
                    best_idx = Some(idx);
                }
            }
        }
        if let Some(idx) = best_idx {
            let slot = self.recycled_slots.swap_remove(idx);
            return Some((slot.x, slot.y));
        }

        // 2. Existing shelf with sufficient height and horizontal space.
        for shelf in &mut self.shelves {
            if shelf.height >= slot_h && shelf.cursor_x + slot_w <= self.config.width {
                let x = shelf.cursor_x;
                let y = shelf.y;
                shelf.cursor_x += slot_w;
                return Some((x, y));
            }
        }

        // 3. Allocate a new shelf.
        if self.next_shelf_y + slot_h <= self.config.height {
            let y = self.next_shelf_y;
            self.next_shelf_y += slot_h;
            self.shelves.push(AtlasShelf {
                y,
                height: slot_h,
                cursor_x: slot_w,
            });
            return Some((0, y));
        }

        None
    }

    fn allocate_slot_or_evict(&mut self, slot_w: u32, slot_h: u32) -> Result<(u32, u32), UiError> {
        if let Some(pos) = self.try_allocate_slot(slot_w, slot_h) {
            return Ok(pos);
        }

        // Fast-path deterministic LRU eviction: pick oldest resident glyph whose slot can directly
        // fit the incoming glyph (tie-broken by codepoint).
        let direct_victim = self
            .entries
            .values()
            .filter(|e| e.slot_w >= slot_w && e.slot_h >= slot_h)
            .min_by_key(|e| (e.last_used_seq, e.codepoint))
            .map(|e| e.codepoint);

        if let Some(victim_ch) = direct_victim {
            let evicted = self
                .entries
                .remove(&victim_ch)
                .expect("victim exists in entries");
            self.eviction_count = self.eviction_count.saturating_add(1);
            self.clear_slot_pixels(evicted.slot_x, evicted.slot_y, evicted.slot_w, evicted.slot_h);
            return Ok((evicted.slot_x, evicted.slot_y));
        }

        // Fragmented fallback (e.g. atlas packed with narrow ASCII glyphs, incoming wide CJK):
        // deterministically evict oldest LRU entries and repack remaining glyphs cleanly until fit.
        loop {
            let oldest = self
                .entries
                .values()
                .min_by_key(|e| (e.last_used_seq, e.codepoint))
                .map(|e| e.codepoint);
            let Some(victim_ch) = oldest else {
                return Err(UiError::InvalidAtlasConfig(
                    "unable to allocate glyph even in empty atlas".to_owned(),
                ));
            };
            self.entries.remove(&victim_ch);
            self.eviction_count = self.eviction_count.saturating_add(1);
            self.compact_shelves();
            if let Some(pos) = self.try_allocate_slot(slot_w, slot_h) {
                return Ok(pos);
            }
        }
    }

    fn compact_shelves(&mut self) {
        // Snapshot resident bitmaps in deterministic codepoint order, wipe shelves, and re-pack.
        let mut snapshots: Vec<(GlyphAtlasEntry, Vec<u8>)> = Vec::with_capacity(self.entries.len());
        for entry in self.entries.values() {
            let mut tile = Vec::with_capacity((entry.width_px * entry.height_px) as usize);
            for row in 0..entry.height_px {
                let start = ((entry.atlas_y + row) * self.config.width + entry.atlas_x) as usize;
                let end = start + entry.width_px as usize;
                tile.extend_from_slice(&self.pixels[start..end]);
            }
            snapshots.push((*entry, tile));
        }

        self.pixels.fill(0);
        self.shelves.clear();
        self.recycled_slots.clear();
        self.next_shelf_y = 0;
        self.entries.clear();

        let pad = self.config.padding_px;
        for (old, tile) in snapshots {
            let slot_w = old.width_px + 2 * pad;
            let slot_h = old.height_px + 2 * pad;
            let (slot_x, slot_y) = self
                .try_allocate_slot(slot_w, slot_h)
                .expect("compacted remaining glyphs always fit inside atlas");
            let atlas_x = slot_x + pad;
            let atlas_y = slot_y + pad;
            self.blit_bitmap(atlas_x, atlas_y, old.width_px, old.height_px, &tile);
            let updated = self.make_entry(
                old.codepoint,
                slot_x,
                slot_y,
                slot_w,
                slot_h,
                old.width_px,
                old.height_px,
                old.is_cjk_wide,
                old.last_used_seq,
            );
            self.entries.insert(old.codepoint, updated);
        }
    }

    fn clear_slot_pixels(&mut self, slot_x: u32, slot_y: u32, slot_w: u32, slot_h: u32) {
        let atlas_w = self.config.width as usize;
        for row in 0..slot_h as usize {
            let start = (slot_y as usize + row) * atlas_w + slot_x as usize;
            let end = start + slot_w as usize;
            self.pixels[start..end].fill(0);
        }
    }

    fn blit_bitmap(&mut self, x: u32, y: u32, w: u32, h: u32, bitmap: &[u8]) {
        let atlas_w = self.config.width as usize;
        let w_usize = w as usize;
        for row in 0..h as usize {
            let dst_start = (y as usize + row) * atlas_w + x as usize;
            let src_start = row * w_usize;
            self.pixels[dst_start..dst_start + w_usize]
                .copy_from_slice(&bitmap[src_start..src_start + w_usize]);
        }
    }
}

#[derive(Clone, Copy)]
struct StrokeSegment {
    ax: f32,
    ay: f32,
    bx: f32,
    by: f32,
}

/// Synthesizes deterministic normalized stroke geometry (`[0.12, 0.88]²`) for any ASCII or CJK
/// Unicode codepoint using BLAKE3-derived radicals so bitmaps are 100% OS-independent and
/// bit-identical across macOS ARM64, x86_64, and `wasm32-unknown-unknown`.
fn synthesize_glyph_strokes(ch: char, wide: bool) -> Vec<StrokeSegment> {
    if ch.is_whitespace() {
        return Vec::new();
    }

    // Explicit canonical strokes for common numerals/punctuation so HUD counters look crisp.
    match ch {
        '0' => {
            return vec![
                StrokeSegment { ax: 0.25, ay: 0.18, bx: 0.75, by: 0.18 },
                StrokeSegment { ax: 0.75, ay: 0.18, bx: 0.75, by: 0.82 },
                StrokeSegment { ax: 0.75, ay: 0.82, bx: 0.25, by: 0.82 },
                StrokeSegment { ax: 0.25, ay: 0.82, bx: 0.25, by: 0.18 },
            ];
        }
        '1' => {
            return vec![
                StrokeSegment { ax: 0.35, ay: 0.28, bx: 0.52, by: 0.18 },
                StrokeSegment { ax: 0.52, ay: 0.18, bx: 0.52, by: 0.82 },
                StrokeSegment { ax: 0.30, ay: 0.82, bx: 0.74, by: 0.82 },
            ];
        }
        '2' => {
            return vec![
                StrokeSegment { ax: 0.25, ay: 0.24, bx: 0.75, by: 0.24 },
                StrokeSegment { ax: 0.75, ay: 0.24, bx: 0.25, by: 0.82 },
                StrokeSegment { ax: 0.25, ay: 0.82, bx: 0.78, by: 0.82 },
            ];
        }
        ':' | '：' => {
            return vec![
                StrokeSegment { ax: 0.50, ay: 0.34, bx: 0.50, by: 0.38 },
                StrokeSegment { ax: 0.50, ay: 0.66, bx: 0.50, by: 0.70 },
            ];
        }
        '-' | '—' => {
            return vec![StrokeSegment { ax: 0.20, ay: 0.50, bx: 0.80, by: 0.50 }];
        }
        '/' => {
            return vec![StrokeSegment { ax: 0.72, ay: 0.18, bx: 0.28, by: 0.82 }];
        }
        _ => {}
    }

    // Deterministic BLAKE3 stroke synthesizer: 5–7 structured strokes for CJK ideographs,
    // 3–4 strokes for Latin/symbol glyphs.
    let mut hasher = blake3::Hasher::new();
    hasher.update(b"NOMOS_GLYPH_SDF_STROKES_V1");
    hasher.update(&(ch as u32).to_le_bytes());
    let digest = hasher.finalize();
    let bytes = digest.as_bytes();

    let stroke_count = if wide {
        5 + (usize::from(bytes[0]) % 3)
    } else {
        3 + (usize::from(bytes[0]) % 2)
    };

    let mut strokes = Vec::with_capacity(stroke_count);
    for i in 0..stroke_count {
        let base = 1 + i * 4;
        let quant = |b: u8| -> f32 { 0.15 + (f32::from(b % 15) / 14.0) * 0.70 };
        let ax = quant(bytes[base]);
        let ay = quant(bytes[base + 1]);
        let mut bx = quant(bytes[base + 2]);
        let mut by = quant(bytes[base + 3]);
        // Bias CJK strokes toward clean horizontal/vertical/diagonal calligraphic axes.
        if wide {
            match bytes[base] % 3 {
                0 => by = ay,
                1 => bx = ax,
                _ => {}
            }
        }
        strokes.push(StrokeSegment { ax, ay, bx, by });
    }
    strokes
}

/// Evaluates exact point-to-segment Euclidean distance using software [`DetMath::sqrt_f32`].
#[inline]
fn distance_point_to_segment(px: f32, py: f32, ax: f32, ay: f32, bx: f32, by: f32) -> f32 {
    let abx = bx - ax;
    let aby = by - ay;
    let apx = px - ax;
    let apy = py - ay;
    let ab_len_sq = abx * abx + aby * aby;
    let t = if ab_len_sq <= 1e-8_f32 {
        0.0_f32
    } else {
        ((apx * abx + apy * aby) / ab_len_sq).clamp(0.0_f32, 1.0_f32)
    };
    let cx = ax + abx * t;
    let cy = ay + aby * t;
    let dx = px - cx;
    let dy = py - cy;
    DetMath::sqrt_f32(dx * dx + dy * dy)
}

/// Rasterizes a deterministic single-channel `u8` SDF bitmap (`128` = stroke edge, `>128` = inside).
fn rasterize_glyph_sdf(
    ch: char,
    width_px: u32,
    height_px: u32,
    sdf_spread_px: u32,
    wide: bool,
) -> Vec<u8> {
    let total = (width_px * height_px) as usize;
    let strokes = synthesize_glyph_strokes(ch, wide);
    if strokes.is_empty() {
        return vec![0_u8; total];
    }

    let w_f = width_px as f32;
    let h_f = height_px as f32;
    let stroke_radius_px = (h_f * 0.065).max(1.25);
    let spread_f = sdf_spread_px as f32;
    let inv_two_spread = 1.0_f32 / (2.0_f32 * spread_f);

    let mut pixels = vec![0_u8; total];
    for py in 0..height_px {
        let cy = (py as f32) + 0.5_f32;
        for px in 0..width_px {
            let cx = (px as f32) + 0.5_f32;
            let mut min_dist = f32::MAX;
            for seg in &strokes {
                let d = distance_point_to_segment(
                    cx,
                    cy,
                    seg.ax * w_f,
                    seg.ay * h_f,
                    seg.bx * w_f,
                    seg.by * h_f,
                );
                if d < min_dist {
                    min_dist = d;
                }
            }
            let signed_dist = stroke_radius_px - min_dist;
            let normalized = (0.5_f32 + signed_dist * inv_two_spread).clamp(0.0_f32, 1.0_f32);
            let encoded = DetMath::round_f32(normalized * 255.0_f32) as u8;
            pixels[(py * width_px + px) as usize] = encoded;
        }
    }
    pixels
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cjk_sdf_atlas_incremental_caching_and_deterministic_blake3() {
        let mut atlas_a = CjkSdfAtlas::new(SdfAtlasConfig::default()).unwrap();
        let mut atlas_b = CjkSdfAtlas::new(SdfAtlasConfig::default()).unwrap();

        let entries_1 = atlas_a.ensure_string("清河寨：1122 弹药 警戒").unwrap();
        let entries_2 = atlas_b.ensure_string("清河寨：1122 弹药 警戒").unwrap();
        assert_eq!(entries_1, entries_2);
        assert_eq!(atlas_a.atlas_blake3(), atlas_b.atlas_blake3());
        assert_eq!(atlas_a.pixels(), atlas_b.pixels());

        // Unique characters in "清河寨：1122 弹药 警戒":
        // 清, 河, 寨, ：, 1, 2, ' ', 弹, 药, 警, 戒 => 11 unique glyphs
        assert_eq!(atlas_a.cached_glyph_count(), 11);
        assert_eq!(atlas_a.eviction_count(), 0);
        assert!(atlas_a.occupancy_permille() > 0);
        assert!(atlas_a.occupancy_permille() < 1000);

        // Verify UV invariants and actual non-zero SDF interior texels (> 128) for CJK glyph '清'
        let qing = atlas_a.get('清').unwrap();
        assert!(qing.is_cjk_wide);
        assert!(qing.u0 >= 0.0 && qing.u1 <= 1.0 && qing.u0 < qing.u1);
        assert!(qing.v0 >= 0.0 && qing.v1 <= 1.0 && qing.v0 < qing.v1);

        let mut max_texel = 0_u8;
        let mut min_texel = 255_u8;
        let atlas_w = atlas_a.dimensions().0 as usize;
        for row in 0..qing.height_px as usize {
            let start = (qing.atlas_y as usize + row) * atlas_w + qing.atlas_x as usize;
            for &px in &atlas_a.pixels()[start..start + qing.width_px as usize] {
                max_texel = max_texel.max(px);
                min_texel = min_texel.min(px);
            }
        }
        assert!(max_texel > 128, "SDF interior must exceed 128, got {max_texel}");
        assert!(min_texel < 128, "SDF exterior must fall below 128, got {min_texel}");

        // Re-ensuring an already cached string must not change atlas_blake3 or allocate new slots.
        let digest_before = atlas_a.atlas_blake3();
        atlas_a.ensure_string("清河寨：1122").unwrap();
        assert_eq!(atlas_a.cached_glyph_count(), 11);
        assert_eq!(atlas_a.atlas_blake3(), digest_before);
    }

    #[test]
    fn cjk_sdf_atlas_deterministic_lru_eviction_when_full() {
        // 40x40 atlas with glyph_px=16, padding_px=2 -> each full-width CJK slot is 20x20.
        // Capacity = exactly 2x2 = 4 full-width CJK glyphs!
        let cfg = SdfAtlasConfig {
            width: 40,
            height: 40,
            glyph_px: 16,
            padding_px: 2,
            sdf_spread_px: 3,
        };
        let mut atlas = CjkSdfAtlas::new(cfg).unwrap();

        atlas.ensure_string("清河寨弹").unwrap();
        assert_eq!(atlas.cached_glyph_count(), 4);
        assert_eq!(atlas.occupancy_permille(), 1000);
        assert_eq!(atlas.eviction_count(), 0);

        // Touch '清' so '河' becomes the least-recently-used glyph!
        atlas.ensure_char('清').unwrap();

        // Inserting '药' must evict '河' (not '清'!)
        let yao = atlas.ensure_char('药').unwrap();
        assert_eq!(yao.codepoint, '药');
        assert_eq!(atlas.eviction_count(), 1);
        assert_eq!(atlas.cached_glyph_count(), 4);
        assert!(atlas.get('清').is_some(), "'清' was refreshed and must stay cached");
        assert!(atlas.get('河').is_none(), "'河' was LRU and must be evicted");
        assert!(atlas.get('药').is_some());

        // Mixed narrow ASCII -> wide CJK compaction eviction test (deterministic across instances)
        let mut mixed_a = CjkSdfAtlas::new(cfg).unwrap();
        let mut mixed_b = CjkSdfAtlas::new(cfg).unwrap();
        // Fill with narrow ASCII glyphs (slot 14x20 -> 2 per shelf * 2 shelves = 4 ASCII glyphs)
        mixed_a.ensure_string("ABCD").unwrap();
        mixed_b.ensure_string("ABCD").unwrap();
        assert_eq!(mixed_a.eviction_count(), 0);
        // Now insert wide CJK '警' (slot 20x20) -> triggers deterministic eviction + compaction!
        let jing_a = mixed_a.ensure_char('警').unwrap();
        let jing_b = mixed_b.ensure_char('警').unwrap();
        assert_eq!(jing_a, jing_b);
        assert!(mixed_a.eviction_count() >= 1);
        assert!(mixed_a.get('警').is_some());
        assert_eq!(mixed_a.pixels(), mixed_b.pixels());
        assert_eq!(mixed_a.atlas_blake3(), mixed_b.atlas_blake3());
    }
}
