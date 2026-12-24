//! 100% safe Rust RGBA8 software rasterizer & 5x7 bitmap font renderer for `3D-SoM` panels.
//!
//! Zero external font dependencies, zero `unsafe`, deterministic software math (`DetMath`) only.

use std::fs::File;
use std::io::BufWriter;
use std::path::Path;

use nomos_core::math::DetMath;

use crate::McpError;

/// Straight-alpha 8-bit RGBA color.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Rgba8(pub [u8; 4]);

impl Rgba8 {
    pub const fn rgb(r: u8, g: u8, b: u8) -> Self {
        Self([r, g, b, 255])
    }

    pub const fn rgba(r: u8, g: u8, b: u8, a: u8) -> Self {
        Self([r, g, b, a])
    }

    pub const fn with_alpha(self, a: u8) -> Self {
        Self([self.0[0], self.0[1], self.0[2], a])
    }
}

/// Axis-aligned integer pixel rectangle.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PixelRect {
    pub x: i32,
    pub y: i32,
    pub w: i32,
    pub h: i32,
}

impl PixelRect {
    pub const fn new(x: i32, y: i32, w: i32, h: i32) -> Self {
        Self { x, y, w, h }
    }

    /// Returns `true` iff two rectangles overlap (padded by `pad` pixels on all sides).
    #[inline]
    pub const fn intersects_padded(self, other: Self, pad: i32) -> bool {
        self.x - pad < other.x + other.w
            && self.x + self.w + pad > other.x
            && self.y - pad < other.y + other.h
            && self.y + self.h + pad > other.y
    }
}

/// Tightly packed RGBA8 software drawing canvas.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RgbaCanvas {
    pub width: u32,
    pub height: u32,
    pub pixels: Vec<u8>,
}

impl RgbaCanvas {
    /// Creates a solid-filled RGBA8 canvas.
    pub fn new(width: u32, height: u32, clear: Rgba8) -> Self {
        let count = (width as usize).saturating_mul(height as usize);
        let mut pixels = Vec::with_capacity(count.saturating_mul(4));
        for _ in 0..count {
            pixels.extend_from_slice(&clear.0);
        }
        Self {
            width,
            height,
            pixels,
        }
    }

    /// Wraps an existing tightly packed RGBA8 buffer, validating its exact byte length.
    pub fn from_rgba8(width: u32, height: u32, pixels: Vec<u8>) -> Result<Self, McpError> {
        let expected = (width as usize)
            .checked_mul(height as usize)
            .and_then(|px| px.checked_mul(4))
            .ok_or(McpError::InvalidCanvasDimensions { width, height })?;
        if pixels.len() != expected {
            return Err(McpError::InvalidBufferLength {
                expected,
                actual: pixels.len(),
            });
        }
        Ok(Self {
            width,
            height,
            pixels,
        })
    }

    /// Resizes this canvas deterministically using integer-indexed nearest-neighbor sampling.
    pub fn resize_nearest(&self, target_width: u32, target_height: u32) -> Self {
        if self.width == target_width && self.height == target_height {
            return self.clone();
        }
        let mut out = Self::new(target_width, target_height, Rgba8::rgb(0, 0, 0));
        if self.width == 0 || self.height == 0 || target_width == 0 || target_height == 0 {
            return out;
        }
        for y in 0..target_height {
            let sy = ((u64::from(y) * u64::from(self.height)) / u64::from(target_height)) as u32;
            for x in 0..target_width {
                let sx = ((u64::from(x) * u64::from(self.width)) / u64::from(target_width)) as u32;
                let src_idx = ((sy as usize) * (self.width as usize) + (sx as usize)) * 4;
                let dst_idx = ((y as usize) * (target_width as usize) + (x as usize)) * 4;
                out.pixels[dst_idx..dst_idx + 4].copy_from_slice(&self.pixels[src_idx..src_idx + 4]);
            }
        }
        out
    }

    /// Deterministic BLAKE3 hex digest of the RGBA8 pixel buffer.
    pub fn blake3_hex(&self) -> String {
        blake3::hash(&self.pixels).to_hex().to_string()
    }

    /// Alpha-blends a single pixel (bounds-checked, ignores out-of-range coordinates).
    #[inline]
    pub fn blend_pixel(&mut self, x: i32, y: i32, color: Rgba8) {
        if x < 0 || y < 0 {
            return;
        }
        let ux = x as u32;
        let uy = y as u32;
        if ux >= self.width || uy >= self.height {
            return;
        }
        let idx = ((uy as usize) * (self.width as usize) + (ux as usize)) * 4;
        let a = u16::from(color.0[3]);
        if a == 255 {
            self.pixels[idx..idx + 4].copy_from_slice(&color.0);
        } else if a > 0 {
            let inv_a = 255 - a;
            for c in 0..3 {
                let src = u16::from(color.0[c]);
                let dst = u16::from(self.pixels[idx + c]);
                self.pixels[idx + c] = ((src * a + dst * inv_a + 127) / 255) as u8;
            }
            let dst_a = u16::from(self.pixels[idx + 3]);
            self.pixels[idx + 3] = (a + ((dst_a * inv_a + 127) / 255)).min(255) as u8;
        }
    }

    /// Fills an axis-aligned rectangle `[x, x + w) x [y, y + h)`.
    pub fn fill_rect(&mut self, x: i32, y: i32, w: i32, h: i32, color: Rgba8) {
        if w <= 0 || h <= 0 {
            return;
        }
        let x0 = x.max(0);
        let y0 = y.max(0);
        let x1 = (x.saturating_add(w)).min(self.width as i32);
        let y1 = (y.saturating_add(h)).min(self.height as i32);
        for py in y0..y1 {
            for px in x0..x1 {
                self.blend_pixel(px, py, color);
            }
        }
    }

    /// Strokes an axis-aligned rectangle outline with `thickness` pixels.
    pub fn stroke_rect(&mut self, x: i32, y: i32, w: i32, h: i32, thickness: i32, color: Rgba8) {
        if w <= 0 || h <= 0 || thickness <= 0 {
            return;
        }
        let t = thickness.min(w).min(h);
        self.fill_rect(x, y, w, t, color);
        self.fill_rect(x, y + h - t, w, t, color);
        self.fill_rect(x, y + t, t, h - 2 * t, color);
        self.fill_rect(x + w - t, y + t, t, h - 2 * t, color);
    }

    /// Fills a convex 4-vertex polygon via deterministic scanline rasterization.
    pub fn fill_quad(&mut self, pts: [(i32, i32); 4], color: Rgba8) {
        let min_y = pts
            .iter()
            .map(|p| p.1)
            .min()
            .unwrap_or(0)
            .max(0);
        let max_y = pts
            .iter()
            .map(|p| p.1)
            .max()
            .unwrap_or(-1)
            .min((self.height as i32) - 1);
        if min_y > max_y {
            return;
        }
        let mut xs = [0_i32; 4];
        for y in min_y..=max_y {
            let mut n = 0usize;
            for i in 0..4 {
                let (x0, y0) = pts[i];
                let (x1, y1) = pts[(i + 1) % 4];
                if (y0 <= y && y1 > y) || (y1 <= y && y0 > y) {
                    let dy = i64::from(y1 - y0);
                    let num = i64::from(y - y0) * i64::from(x1 - x0);
                    let ix = x0 + (num / dy) as i32;
                    xs[n] = ix;
                    n += 1;
                }
            }
            if n >= 2 {
                xs[..n].sort_unstable();
                let mut pair = 0;
                while pair + 1 < n {
                    let sx = xs[pair].max(0);
                    let ex = xs[pair + 1].min((self.width as i32) - 1);
                    for px in sx..=ex {
                        self.blend_pixel(px, y, color);
                    }
                    pair += 2;
                }
            }
        }
    }

    /// Strokes a 4-vertex closed polygon outline.
    pub fn stroke_quad(&mut self, pts: [(i32, i32); 4], thickness: i32, color: Rgba8) {
        for i in 0..4 {
            let (x0, y0) = pts[i];
            let (x1, y1) = pts[(i + 1) % 4];
            self.draw_line_thick(x0, y0, x1, y1, thickness, color);
        }
    }

    /// Draws an integer Bresenham line segment from `(x0, y0)` to `(x1, y1)`.
    pub fn draw_line(&mut self, mut x0: i32, mut y0: i32, x1: i32, y1: i32, color: Rgba8) {
        let dx = (x1 - x0).abs();
        let sx = if x0 < x1 { 1 } else { -1 };
        let dy = -(y1 - y0).abs();
        let sy = if y0 < y1 { 1 } else { -1 };
        let mut err = dx + dy;

        loop {
            self.blend_pixel(x0, y0, color);
            if x0 == x1 && y0 == y1 {
                break;
            }
            let e2 = 2 * err;
            if e2 >= dy {
                if x0 == x1 {
                    break;
                }
                err += dy;
                x0 += sx;
            }
            if e2 <= dx {
                if y0 == y1 {
                    break;
                }
                err += dx;
                y0 += sy;
            }
        }
    }

    /// Draws a dashed Bresenham line segment (`dash_len` on, `gap_len` off).
    pub fn draw_dashed_line(
        &mut self,
        from: (i32, i32),
        to: (i32, i32),
        dash_len: i32,
        gap_len: i32,
        color: Rgba8,
    ) {
        let (mut x0, mut y0) = from;
        let (x1, y1) = to;
        let period = (dash_len.max(1) + gap_len.max(1)) as u32;
        let on = dash_len.max(1) as u32;
        let dx = (x1 - x0).abs();
        let sx = if x0 < x1 { 1 } else { -1 };
        let dy = -(y1 - y0).abs();
        let sy = if y0 < y1 { 1 } else { -1 };
        let mut err = dx + dy;
        let mut step = 0_u32;

        loop {
            if step % period < on {
                self.blend_pixel(x0, y0, color);
            }
            step = step.wrapping_add(1);
            if x0 == x1 && y0 == y1 {
                break;
            }
            let e2 = 2 * err;
            if e2 >= dy {
                if x0 == x1 {
                    break;
                }
                err += dy;
                x0 += sx;
            }
            if e2 <= dx {
                if y0 == y1 {
                    break;
                }
                err += dx;
                y0 += sy;
            }
        }
    }

    /// Draws a thick Bresenham line segment by stamping a centered square brush.
    pub fn draw_line_thick(
        &mut self,
        mut x0: i32,
        mut y0: i32,
        x1: i32,
        y1: i32,
        thickness: i32,
        color: Rgba8,
    ) {
        if thickness <= 1 {
            self.draw_line(x0, y0, x1, y1, color);
            return;
        }
        let half = thickness / 2;
        let dx = (x1 - x0).abs();
        let sx = if x0 < x1 { 1 } else { -1 };
        let dy = -(y1 - y0).abs();
        let sy = if y0 < y1 { 1 } else { -1 };
        let mut err = dx + dy;

        loop {
            self.fill_rect(x0 - half, y0 - half, thickness, thickness, color);
            if x0 == x1 && y0 == y1 {
                break;
            }
            let e2 = 2 * err;
            if e2 >= dy {
                if x0 == x1 {
                    break;
                }
                err += dy;
                x0 += sx;
            }
            if e2 <= dx {
                if y0 == y1 {
                    break;
                }
                err += dx;
                y0 += sy;
            }
        }
    }

    /// Draws a filled circle (used for anchor markers & compass rose hub).
    pub fn fill_circle(&mut self, cx: i32, cy: i32, radius: i32, color: Rgba8) {
        if radius <= 0 {
            self.blend_pixel(cx, cy, color);
            return;
        }
        let r2 = radius * radius;
        for dy in -radius..=radius {
            for dx in -radius..=radius {
                if dx * dx + dy * dy <= r2 {
                    self.blend_pixel(cx + dx, cy + dy, color);
                }
            }
        }
    }

    /// Draws a circle outline using midpoint integer stepping.
    pub fn stroke_circle(&mut self, cx: i32, cy: i32, radius: i32, color: Rgba8) {
        if radius <= 0 {
            self.blend_pixel(cx, cy, color);
            return;
        }
        let mut x = radius;
        let mut y = 0;
        let mut d = 1 - radius;
        while x >= y {
            for (px, py) in [
                (cx + x, cy + y),
                (cx + y, cy + x),
                (cx - y, cy + x),
                (cx - x, cy + y),
                (cx - x, cy - y),
                (cx - y, cy - x),
                (cx + y, cy - x),
                (cx + x, cy - y),
            ] {
                self.blend_pixel(px, py, color);
            }
            y += 1;
            if d < 0 {
                d += 2 * y + 1;
            } else {
                x -= 1;
                d += 2 * (y - x) + 1;
            }
        }
    }

    /// Draws a directional arrow with triangular head using deterministic `DetMath::sqrt_f32`.
    pub fn draw_arrow(
        &mut self,
        from: (i32, i32),
        to: (i32, i32),
        thickness: i32,
        head_len: f32,
        color: Rgba8,
    ) {
        let (x0, y0) = from;
        let (x1, y1) = to;
        self.draw_line_thick(x0, y0, x1, y1, thickness, color);
        let dx = (x1 - x0) as f32;
        let dy = (y1 - y0) as f32;
        let len = DetMath::sqrt_f32(dx * dx + dy * dy);
        if len < 1.0 {
            return;
        }
        let ux = dx / len;
        let uy = dy / len;
        let px = -uy;
        let py = ux;
        let back_x = (x1 as f32) - ux * head_len;
        let back_y = (y1 as f32) - uy * head_len;
        let wing = head_len * 0.55;
        let left_x = DetMath::round_f32(back_x + px * wing) as i32;
        let left_y = DetMath::round_f32(back_y + py * wing) as i32;
        let right_x = DetMath::round_f32(back_x - px * wing) as i32;
        let right_y = DetMath::round_f32(back_y - py * wing) as i32;

        self.draw_line_thick(x1, y1, left_x, left_y, thickness, color);
        self.draw_line_thick(x1, y1, right_x, right_y, thickness, color);
        self.draw_line(left_x, left_y, right_x, right_y, color);
    }

    /// Measures pixel width and height of `text` rendered with the built-in 5x7 font at `scale`.
    pub fn measure_text(text: &str, scale: i32) -> (i32, i32) {
        let s = scale.max(1);
        let chars = text.chars().count() as i32;
        if chars == 0 {
            return (0, 7 * s);
        }
        let w = chars * 6 * s - s;
        let h = 7 * s;
        (w, h)
    }

    /// Draws a single ASCII glyph from the 5x7 bitmap table at `(x, y)` with integer `scale`.
    pub fn draw_char_5x7(&mut self, x: i32, y: i32, ch: char, scale: i32, color: Rgba8) {
        let s = scale.max(1);
        let rows = glyph_5x7(ch);
        for (row_idx, &bits) in rows.iter().enumerate() {
            for col_idx in 0..5 {
                if (bits & (1 << (4 - col_idx))) != 0 {
                    self.fill_rect(
                        x + col_idx * s,
                        y + (row_idx as i32) * s,
                        s,
                        s,
                        color,
                    );
                }
            }
        }
    }

    /// Draws an ASCII string at `(x, y)` using the built-in 5x7 bitmap font.
    pub fn draw_text(&mut self, x: i32, y: i32, text: &str, scale: i32, color: Rgba8) {
        let s = scale.max(1);
        let mut cursor_x = x;
        for ch in text.chars() {
            self.draw_char_5x7(cursor_x, y, ch, s, color);
            cursor_x += 6 * s;
        }
    }

    /// Measures the pixel bounding box of a `[#ID]` badge pill centered at `(cx, cy)`.
    pub fn measure_badge_pill(label: &str, scale: i32) -> (i32, i32) {
        let (tw, th) = Self::measure_text(label, scale);
        (tw + 8, th + 6)
    }

    /// Renders a high-contrast `[#ID]` Set-of-Mark badge pill at top-left `(rect.x, rect.y)`.
    pub fn draw_badge_pill(
        &mut self,
        rect: PixelRect,
        label: &str,
        scale: i32,
        bg: Rgba8,
        border: Rgba8,
        fg: Rgba8,
    ) {
        // Subtle 1px drop shadow for legibility over bright or dark 3D backgrounds.
        self.fill_rect(rect.x + 1, rect.y + 1, rect.w, rect.h, Rgba8::rgba(0, 0, 0, 150));
        self.fill_rect(rect.x, rect.y, rect.w, rect.h, bg);
        self.stroke_rect(rect.x, rect.y, rect.w, rect.h, 1, border);
        let (tw, th) = Self::measure_text(label, scale);
        let tx = rect.x + (rect.w - tw) / 2;
        let ty = rect.y + (rect.h - th) / 2;
        self.draw_text(tx, ty, label, scale, fg);
    }

    /// Draws a top-down Right-Handed (`-Z` North, `+X` East) compass rose centered at `(cx, cy)`.
    pub fn draw_compass_rose(&mut self, cx: i32, cy: i32, radius: i32) {
        let bg = Rgba8::rgba(14, 20, 30, 220);
        let ring = Rgba8::rgb(112, 138, 174);
        let north_red = Rgba8::rgb(245, 92, 92);
        let axis_dim = Rgba8::rgb(172, 194, 222);

        self.fill_circle(cx, cy, radius + 3, bg);
        self.stroke_circle(cx, cy, radius + 3, ring);

        // E (+X), S (+Z), W (-X) ticks
        self.draw_line(cx - radius + 4, cy, cx + radius - 4, cy, axis_dim);
        self.draw_line(cx, cy, cx, cy + radius - 4, axis_dim);
        // Prominent North (-Z) arrow pointing up
        self.draw_arrow((cx, cy + 2), (cx, cy - radius + 3), 2, 6.0, north_red);

        self.draw_text(cx - 14, cy - radius - 12, "N -Z", 1, north_red);
        self.draw_text(cx + radius + 6, cy - 3, "E+X", 1, axis_dim);
        self.draw_text(cx - 10, cy + radius + 5, "S+Z", 1, axis_dim);
        self.draw_text(cx - radius - 22, cy - 3, "W-X", 1, axis_dim);
    }

    /// Draws a vertical elevation ruler with `1 m` ticks from `0m` up to `max_meter`.
    pub fn draw_elevation_ruler(
        &mut self,
        ruler_x: i32,
        plot_right_x: i32,
        y_zero_px: f32,
        px_per_meter: f32,
        max_meter: i32,
    ) {
        let axis_col = Rgba8::rgb(138, 164, 198);
        let grid_col = Rgba8::rgba(72, 96, 128, 125);
        let label_col = Rgba8::rgb(212, 226, 244);

        let top_y = DetMath::round_f32(y_zero_px - (max_meter as f32) * px_per_meter) as i32;
        let base_y = DetMath::round_f32(y_zero_px) as i32;
        self.draw_line_thick(ruler_x, top_y.max(24), ruler_x, base_y, 2, axis_col);

        for m in 0..=max_meter {
            let py = DetMath::round_f32(y_zero_px - (m as f32) * px_per_meter) as i32;
            if py < 26 || py >= (self.height as i32) - 8 {
                continue;
            }
            if m == 0 {
                self.draw_line_thick(ruler_x, py, plot_right_x, py, 2, Rgba8::rgb(120, 178, 118));
            } else {
                self.draw_dashed_line((ruler_x + 2, py), (plot_right_x, py), 4, 4, grid_col);
            }
            self.draw_line(ruler_x - 5, py, ruler_x + 2, py, axis_col);
            let label = format!("{m}m");
            let (tw, _) = Self::measure_text(&label, 1);
            self.draw_text(ruler_x - tw - 8, py - 3, &label, 1, label_col);
        }
    }

    /// Copies `src` into `self` at `(dst_x, dst_y)` (opaque fast overwrite inside bounds).
    pub fn blit(&mut self, src: &Self, dst_x: i32, dst_y: i32) {
        for sy in 0..src.height {
            let ty = dst_y + sy as i32;
            if ty < 0 || ty >= self.height as i32 {
                continue;
            }
            for sx in 0..src.width {
                let tx = dst_x + sx as i32;
                if tx < 0 || tx >= self.width as i32 {
                    continue;
                }
                let src_idx = ((sy as usize) * (src.width as usize) + (sx as usize)) * 4;
                let dst_idx = ((ty as usize) * (self.width as usize) + (tx as usize)) * 4;
                self.pixels[dst_idx..dst_idx + 4]
                    .copy_from_slice(&src.pixels[src_idx..src_idx + 4]);
            }
        }
    }

    /// Encodes this RGBA8 canvas as a deterministic PNG (`Compression::Fast`, `Filter::NoFilter`).
    pub fn write_png(&self, path: &Path) -> Result<(), McpError> {
        if let Some(parent) = path.parent() {
            std::fs::create_dir_all(parent).map_err(|e| McpError::Io(e.to_string()))?;
        }
        let file = File::create(path).map_err(|e| McpError::Io(e.to_string()))?;
        let writer = BufWriter::new(file);
        let mut encoder = png::Encoder::new(writer, self.width, self.height);
        encoder.set_color(png::ColorType::Rgba);
        encoder.set_depth(png::BitDepth::Eight);
        encoder.set_compression(png::Compression::Fast);
        encoder.set_filter(png::Filter::NoFilter);
        let mut png_writer = encoder
            .write_header()
            .map_err(|e| McpError::Png(e.to_string()))?;
        png_writer
            .write_image_data(&self.pixels)
            .map_err(|e| McpError::Png(e.to_string()))?;
        Ok(())
    }
}

/// Built-in 5x7 uppercase/lowercase/symbol bitmap glyphs (bit 4 = leftmost pixel).
fn glyph_5x7(ch: char) -> [u8; 7] {
    match ch {
        ' ' => [0, 0, 0, 0, 0, 0, 0],
        '!' => [0b00100, 0b00100, 0b00100, 0b00100, 0b00100, 0b00000, 0b00100],
        '#' => [0b01010, 0b01010, 0b11111, 0b01010, 0b11111, 0b01010, 0b01010],
        '%' => [0b11001, 0b11010, 0b00100, 0b00100, 0b01011, 0b10011, 0b00000],
        '(' => [0b00010, 0b00100, 0b01000, 0b01000, 0b01000, 0b00100, 0b00010],
        ')' => [0b01000, 0b00100, 0b00010, 0b00010, 0b00010, 0b00100, 0b01000],
        '+' => [0b00000, 0b00100, 0b00100, 0b11111, 0b00100, 0b00100, 0b00000],
        ',' => [0b00000, 0b00000, 0b00000, 0b00000, 0b00100, 0b00100, 0b01000],
        '-' => [0b00000, 0b00000, 0b00000, 0b11111, 0b00000, 0b00000, 0b00000],
        '.' => [0b00000, 0b00000, 0b00000, 0b00000, 0b00000, 0b01100, 0b01100],
        '/' => [0b00001, 0b00010, 0b00010, 0b00100, 0b01000, 0b01000, 0b10000],
        '0' => [0b01110, 0b10001, 0b10011, 0b10101, 0b11001, 0b10001, 0b01110],
        '1' => [0b00100, 0b01100, 0b00100, 0b00100, 0b00100, 0b00100, 0b01110],
        '2' => [0b01110, 0b10001, 0b00001, 0b00110, 0b01000, 0b10000, 0b11111],
        '3' => [0b01110, 0b10001, 0b00001, 0b00110, 0b00001, 0b10001, 0b01110],
        '4' => [0b00010, 0b00110, 0b01010, 0b10010, 0b11111, 0b00010, 0b00010],
        '5' => [0b11111, 0b10000, 0b11110, 0b00001, 0b00001, 0b10001, 0b01110],
        '6' => [0b00110, 0b01000, 0b10000, 0b11110, 0b10001, 0b10001, 0b01110],
        '7' => [0b11111, 0b00001, 0b00010, 0b00100, 0b01000, 0b01000, 0b01000],
        '8' => [0b01110, 0b10001, 0b10001, 0b01110, 0b10001, 0b10001, 0b01110],
        '9' => [0b01110, 0b10001, 0b10001, 0b01111, 0b00001, 0b00010, 0b01100],
        ':' => [0b00000, 0b00100, 0b00100, 0b00000, 0b00100, 0b00100, 0b00000],
        '<' => [0b00010, 0b00100, 0b01000, 0b10000, 0b01000, 0b00100, 0b00010],
        '=' => [0b00000, 0b00000, 0b11111, 0b00000, 0b11111, 0b00000, 0b00000],
        '>' => [0b01000, 0b00100, 0b00010, 0b00001, 0b00010, 0b00100, 0b01000],
        '?' => [0b01110, 0b10001, 0b00001, 0b00110, 0b00100, 0b00000, 0b00100],
        'A' => [0b01110, 0b10001, 0b10001, 0b11111, 0b10001, 0b10001, 0b10001],
        'B' => [0b11110, 0b10001, 0b10001, 0b11110, 0b10001, 0b10001, 0b11110],
        'C' => [0b01110, 0b10001, 0b10000, 0b10000, 0b10000, 0b10001, 0b01110],
        'D' => [0b11100, 0b10010, 0b10001, 0b10001, 0b10001, 0b10010, 0b11100],
        'E' => [0b11111, 0b10000, 0b10000, 0b11110, 0b10000, 0b10000, 0b11111],
        'F' => [0b11111, 0b10000, 0b10000, 0b11110, 0b10000, 0b10000, 0b10000],
        'G' => [0b01110, 0b10001, 0b10000, 0b10111, 0b10001, 0b10001, 0b01111],
        'H' => [0b10001, 0b10001, 0b10001, 0b11111, 0b10001, 0b10001, 0b10001],
        'I' => [0b01110, 0b00100, 0b00100, 0b00100, 0b00100, 0b00100, 0b01110],
        'J' => [0b00111, 0b00010, 0b00010, 0b00010, 0b00010, 0b10010, 0b01100],
        'K' => [0b10001, 0b10010, 0b10100, 0b11000, 0b10100, 0b10010, 0b10001],
        'L' => [0b10000, 0b10000, 0b10000, 0b10000, 0b10000, 0b10000, 0b11111],
        'M' => [0b10001, 0b11011, 0b10101, 0b10101, 0b10001, 0b10001, 0b10001],
        'N' => [0b10001, 0b11001, 0b10101, 0b10011, 0b10001, 0b10001, 0b10001],
        'O' => [0b01110, 0b10001, 0b10001, 0b10001, 0b10001, 0b10001, 0b01110],
        'P' => [0b11110, 0b10001, 0b10001, 0b11110, 0b10000, 0b10000, 0b10000],
        'Q' => [0b01110, 0b10001, 0b10001, 0b10001, 0b10101, 0b10010, 0b01101],
        'R' => [0b11110, 0b10001, 0b10001, 0b11110, 0b10100, 0b10010, 0b10001],
        'S' => [0b01111, 0b10000, 0b10000, 0b01110, 0b00001, 0b00001, 0b11110],
        'T' => [0b11111, 0b00100, 0b00100, 0b00100, 0b00100, 0b00100, 0b00100],
        'U' => [0b10001, 0b10001, 0b10001, 0b10001, 0b10001, 0b10001, 0b01110],
        'V' => [0b10001, 0b10001, 0b10001, 0b10001, 0b10001, 0b01010, 0b00100],
        'W' => [0b10001, 0b10001, 0b10001, 0b10101, 0b10101, 0b11011, 0b10001],
        'X' => [0b10001, 0b10001, 0b01010, 0b00100, 0b01010, 0b10001, 0b10001],
        'Y' => [0b10001, 0b10001, 0b01010, 0b00100, 0b00100, 0b00100, 0b00100],
        'Z' => [0b11111, 0b00001, 0b00010, 0b00100, 0b01000, 0b10000, 0b11111],
        '[' => [0b01110, 0b01000, 0b01000, 0b01000, 0b01000, 0b01000, 0b01110],
        ']' => [0b01110, 0b00010, 0b00010, 0b00010, 0b00010, 0b00010, 0b01110],
        '_' => [0b00000, 0b00000, 0b00000, 0b00000, 0b00000, 0b00000, 0b11111],
        'a' => [0b00000, 0b00000, 0b01110, 0b00001, 0b01111, 0b10001, 0b01111],
        'b' => [0b10000, 0b10000, 0b11110, 0b10001, 0b10001, 0b10001, 0b11110],
        'c' => [0b00000, 0b00000, 0b01110, 0b10000, 0b10000, 0b10001, 0b01110],
        'd' => [0b00001, 0b00001, 0b01111, 0b10001, 0b10001, 0b10001, 0b01111],
        'e' => [0b00000, 0b00000, 0b01110, 0b10001, 0b11111, 0b10000, 0b01110],
        'f' => [0b00110, 0b01001, 0b01000, 0b11100, 0b01000, 0b01000, 0b01000],
        'g' => [0b00000, 0b00000, 0b01111, 0b10001, 0b01111, 0b00001, 0b01110],
        'h' => [0b10000, 0b10000, 0b11110, 0b10001, 0b10001, 0b10001, 0b10001],
        'i' => [0b00100, 0b00000, 0b01100, 0b00100, 0b00100, 0b00100, 0b01110],
        'j' => [0b00010, 0b00000, 0b00110, 0b00010, 0b00010, 0b10010, 0b01100],
        'k' => [0b10000, 0b10000, 0b10010, 0b10100, 0b11000, 0b10100, 0b10010],
        'l' => [0b01100, 0b00100, 0b00100, 0b00100, 0b00100, 0b00100, 0b01110],
        'm' => [0b00000, 0b00000, 0b11010, 0b10101, 0b10101, 0b10101, 0b10001],
        'n' => [0b00000, 0b00000, 0b11110, 0b10001, 0b10001, 0b10001, 0b10001],
        'o' => [0b00000, 0b00000, 0b01110, 0b10001, 0b10001, 0b10001, 0b01110],
        'p' => [0b00000, 0b00000, 0b11110, 0b10001, 0b11110, 0b10000, 0b10000],
        'q' => [0b00000, 0b00000, 0b01111, 0b10001, 0b01111, 0b00001, 0b00001],
        'r' => [0b00000, 0b00000, 0b10110, 0b11001, 0b10000, 0b10000, 0b10000],
        's' => [0b00000, 0b00000, 0b01111, 0b10000, 0b01110, 0b00001, 0b11110],
        't' => [0b01000, 0b01000, 0b11100, 0b01000, 0b01000, 0b01001, 0b00110],
        'u' => [0b00000, 0b00000, 0b10001, 0b10001, 0b10001, 0b10011, 0b01101],
        'v' => [0b00000, 0b00000, 0b10001, 0b10001, 0b10001, 0b01010, 0b00100],
        'w' => [0b00000, 0b00000, 0b10001, 0b10001, 0b10101, 0b10101, 0b01010],
        'x' => [0b00000, 0b00000, 0b10001, 0b01010, 0b00100, 0b01010, 0b10001],
        'y' => [0b00000, 0b10001, 0b10001, 0b01111, 0b00001, 0b10001, 0b01110],
        'z' => [0b00000, 0b00000, 0b11111, 0b00010, 0b00100, 0b01000, 0b11111],
        '|' => [0b00100, 0b00100, 0b00100, 0b00100, 0b00100, 0b00100, 0b00100],
        _ => [0b01110, 0b10001, 0b00010, 0b00100, 0b00000, 0b00100, 0b00000],
    }
}
