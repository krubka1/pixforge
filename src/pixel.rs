//! The pixel look: turns the painted texture into pixel art as the last step
//! of compositing, without touching the layers.
//!
//! Per block of `pixel_size`×`pixel_size` texels, in this order:
//!
//! 1. **Pixelate**: one colour for the block, the centre texel or the
//!    coverage-weighted average.
//! 2. **Shade**: optional lighting baked from the mesh maps (world normal,
//!    AO, curvature): a light direction, stepped bands, a shadow tint, lit
//!    convex edges and dark cavities. It runs before colour reduction so the
//!    palette and dither turn it into pixel-art shading.
//! 3. **Reduce colours**: to a palette (nearest in OKLab) or to a bit depth
//!    per channel, with ordered dithering anchored to the block grid.
//!
//! Every step is per block, so a block-aligned region gives exactly the
//! texels the full atlas would: painting recomposites only what it touched.
//! Material maps (roughness, metallic, height…) are only pixelated.

use std::sync::Arc;

use glam::Vec3;
use rayon::prelude::*;
use serde::{Deserialize, Serialize};

use crate::bake::{BakedMaps, Sample};
use crate::io::TextureData;

pub const MAX_PIXEL_SIZE: u32 = 64;
pub const MAX_PALETTE: usize = 256;
/// Largest custom dither pattern side, in texels.
pub const MAX_PATTERN_SIDE: u32 = 64;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize, Default)]
pub enum Resample {
    /// The block's centre texel: crisp, keeps thin lines.
    #[default]
    Nearest,
    /// The block's average: smoother, catches detail smaller than a pixel.
    Average,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize, Default)]
pub enum Colors {
    /// Keep every colour.
    #[default]
    Full,
    /// Snap to the look's palette.
    Palette,
    /// Reduce each channel to `bits` bits.
    BitDepth,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize, Default)]
pub enum Dither {
    #[default]
    Off,
    Bayer2,
    Bayer4,
    Bayer8,
    /// Interleaved-gradient noise: no visible grid.
    Noise,
    /// The look's own threshold image.
    Custom,
}

/// A tiling dither threshold map: grey values, row-major.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct ThresholdMap {
    pub width: u32,
    pub height: u32,
    pub values: Vec<u8>,
}

impl ThresholdMap {
    /// From an RGBA image (luminance), scaled down to `MAX_PATTERN_SIDE`.
    pub fn from_rgba(tex: &TextureData) -> Option<Self> {
        if tex.width == 0 || tex.height == 0 {
            return None;
        }
        let w = tex.width.min(MAX_PATTERN_SIDE);
        let h = tex.height.min(MAX_PATTERN_SIDE);
        let mut values = Vec::with_capacity((w * h) as usize);
        for y in 0..h {
            for x in 0..w {
                let sx = x * tex.width / w;
                let sy = y * tex.height / h;
                let i = ((sy * tex.width + sx) * 4) as usize;
                let p = &tex.rgba[i..i + 3];
                let l = 0.299 * p[0] as f32 + 0.587 * p[1] as f32 + 0.114 * p[2] as f32;
                values.push(l.round() as u8);
            }
        }
        Some(Self {
            width: w,
            height: h,
            values,
        })
    }

    fn valid(&self) -> bool {
        self.width > 0
            && self.height > 0
            && self.width <= MAX_PATTERN_SIDE
            && self.height <= MAX_PATTERN_SIDE
            && self.values.len() == (self.width * self.height) as usize
    }
}

/// Lighting baked into the colour, from the mesh maps.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct Shading {
    pub enabled: bool,
    /// Degrees around the model; 0 lights it from the front (+Z).
    pub azimuth: f32,
    /// Degrees above the horizon.
    pub elevation: f32,
    /// Light steps; 0 or 1 = smooth.
    pub bands: u8,
    /// How dark the side away from the light gets, 0..=1.
    pub strength: f32,
    /// Colour the shadows lean towards (pixel art rarely shades to grey).
    pub shadow_tint: [u8; 3],
    /// Ambient occlusion, 0..=1.
    pub ao: f32,
    /// Brightens convex edges, 0..=1.
    pub edge_light: f32,
    /// Darkens creases and cavities, 0..=1.
    pub cavity: f32,
}

impl Default for Shading {
    fn default() -> Self {
        Self {
            enabled: false,
            azimuth: 35.0,
            elevation: 50.0,
            bands: 3,
            strength: 0.65,
            shadow_tint: [52, 40, 92],
            ao: 0.6,
            edge_light: 0.5,
            cavity: 0.4,
        }
    }
}

impl Shading {
    pub fn light_dir(&self) -> Vec3 {
        let (az, el) = (self.azimuth.to_radians(), self.elevation.to_radians());
        Vec3::new(el.cos() * az.sin(), el.sin(), el.cos() * az.cos()).normalize_or_zero()
    }
}

/// The document's pixel-look settings (saved with the project).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct LookSettings {
    pub enabled: bool,
    /// Texels per art pixel along each side; 1 = every texel is a pixel.
    pub pixel_size: u32,
    pub resample: Resample,
    pub colors: Colors,
    /// Used with `Colors::Palette`.
    pub palette: Vec<[u8; 3]>,
    /// Used with `Colors::BitDepth`, 1..=8.
    pub bits: u8,
    pub dither: Dither,
    /// 0..=1.
    pub dither_strength: f32,
    pub custom_dither: Option<ThresholdMap>,
    /// Alpha snaps to fully opaque or fully clear.
    pub hard_alpha: bool,
    /// Pixelate roughness, metallic, height and the other material maps too.
    pub pixelate_materials: bool,
    pub shading: Shading,
}

impl Default for LookSettings {
    fn default() -> Self {
        Self {
            enabled: false,
            pixel_size: 4,
            resample: Resample::Nearest,
            colors: Colors::Palette,
            palette: DEFAULT_PALETTE.to_vec(),
            bits: 4,
            dither: Dither::Bayer4,
            dither_strength: 0.35,
            custom_dither: None,
            hard_alpha: true,
            pixelate_materials: true,
            shading: Shading::default(),
        }
    }
}

/// A 16-colour starting palette with warm-to-cool ramps.
pub const DEFAULT_PALETTE: [[u8; 3]; 16] = [
    [20, 16, 28],
    [68, 36, 52],
    [48, 52, 109],
    [78, 74, 78],
    [133, 76, 48],
    [52, 101, 36],
    [208, 70, 72],
    [117, 113, 97],
    [89, 125, 206],
    [210, 125, 44],
    [133, 149, 161],
    [109, 170, 44],
    [210, 170, 153],
    [109, 194, 202],
    [218, 212, 94],
    [222, 238, 214],
];

impl LookSettings {
    /// Clamps everything a file or the UI could have put out of range.
    pub fn sanitized(mut self) -> Self {
        self.pixel_size = self.pixel_size.clamp(1, MAX_PIXEL_SIZE);
        self.bits = self.bits.clamp(1, 8);
        self.palette.truncate(MAX_PALETTE);
        let unit = |v: f32| {
            if v.is_finite() {
                v.clamp(0.0, 1.0)
            } else {
                0.0
            }
        };
        self.dither_strength = unit(self.dither_strength);
        if self.custom_dither.as_ref().is_some_and(|m| !m.valid()) {
            self.custom_dither = None;
        }
        let s = &mut self.shading;
        for v in [&mut s.strength, &mut s.ao, &mut s.edge_light, &mut s.cavity] {
            *v = unit(*v);
        }
        let deg = |v: f32, lo: f32, hi: f32| if v.is_finite() { v.clamp(lo, hi) } else { 0.0 };
        s.azimuth = deg(s.azimuth, -360.0, 360.0);
        s.elevation = deg(s.elevation, -89.0, 89.0);
        s.bands = s.bands.min(16);
        self
    }
}

/// Settings ready to apply: the palette lookup is built once, and the baked
/// maps shading reads are attached.
pub struct Look {
    pub settings: LookSettings,
    /// The bake the shading was built against (`None`: no shading).
    pub maps: Option<Arc<BakedMaps>>,
    palette_lab: Vec<[f32; 3]>,
    /// Nearest palette entry for every 6-bit-per-channel colour.
    lut: Vec<u8>,
    /// Typical distance between neighbouring palette colours (0..255 RGB
    /// units): how far the dither nudges a colour.
    palette_spread: f32,
}

impl std::fmt::Debug for Look {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Look")
            .field("settings", &self.settings)
            .field("maps", &self.maps.is_some())
            .finish()
    }
}

impl Look {
    pub fn new(settings: LookSettings, maps: Option<Arc<BakedMaps>>) -> Self {
        let settings = settings.sanitized();
        let use_palette = settings.colors == Colors::Palette && !settings.palette.is_empty();
        let palette_lab: Vec<[f32; 3]> = if use_palette {
            settings.palette.iter().map(|&c| oklab(c)).collect()
        } else {
            Vec::new()
        };
        let lut = if use_palette {
            (0..64 * 64 * 64u32)
                .into_par_iter()
                .map(|i| {
                    let c = [(i >> 12) & 63, (i >> 6) & 63, i & 63].map(|v| (v * 255 / 63) as u8);
                    nearest(&palette_lab, oklab(c)) as u8
                })
                .collect()
        } else {
            Vec::new()
        };
        let palette_spread = if use_palette {
            spread(&settings.palette)
        } else {
            0.0
        };
        let maps = maps.filter(|_| settings.shading.enabled);
        Self {
            settings,
            maps,
            palette_lab,
            lut,
            palette_spread,
        }
    }

    pub fn enabled(&self) -> bool {
        self.settings.enabled
    }

    /// Side of the block grid in texels (1 when off).
    pub fn block(&self) -> u32 {
        if self.enabled() {
            self.settings.pixel_size
        } else {
            1
        }
    }

    pub fn touches_materials(&self) -> bool {
        self.enabled() && self.settings.pixelate_materials && self.block() > 1
    }

    /// The same look for the atlas scaled by `factor` (the live link sends
    /// smaller maps): the pixel size follows, so the art reads the same.
    pub fn scaled(&self, factor: f32) -> Self {
        let mut s = self.settings.clone();
        s.pixel_size = ((s.pixel_size as f32 * factor).round() as u32).max(1);
        Self::new(s, self.maps.clone())
    }

    /// Applies the colour look to `tex`, a region whose top-left texel is
    /// `(x0, y0)` in an atlas of `atlas_w`×`atlas_h`. The region must start
    /// on the block grid; it may end mid-block only at the atlas edge.
    pub fn apply_color(&self, tex: &mut TextureData, x0: u32, y0: u32, atlas_w: u32, atlas_h: u32) {
        if !self.enabled() || tex.width == 0 || tex.height == 0 {
            return;
        }
        let b = self.block();
        let (w, h) = (tex.width, tex.height);
        let light = self.settings.shading.light_dir();
        let row_bytes = (w * 4) as usize;
        let band_bytes = row_bytes * b as usize;
        tex.rgba
            .par_chunks_mut(band_bytes)
            .enumerate()
            .for_each(|(band, rows)| {
                let ly0 = band as u32 * b;
                let bh = b.min(h - ly0);
                let mut lx0 = 0;
                while lx0 < w {
                    let bw = b.min(w - lx0);
                    let mut px = block_color(rows, w, lx0, bw, bh, self.settings.resample);
                    if self.settings.hard_alpha {
                        px[3] = if px[3] >= 128 { 255 } else { 0 };
                    }
                    if px[3] > 0 {
                        let (gx, gy) = ((x0 + lx0) / b, (y0 + ly0) / b);
                        let mut rgb = [px[0], px[1], px[2]].map(|v| v as f32);
                        if let Some(maps) = &self.maps {
                            let cx = (x0 + lx0) as f32 + bw as f32 * 0.5;
                            let cy = (y0 + ly0) as f32 + bh as f32 * 0.5;
                            let uv = (cx / atlas_w as f32, cy / atlas_h as f32);
                            if let Some(s) = maps.sample(uv) {
                                rgb = shade(rgb, &s, &self.settings.shading, light);
                            }
                        }
                        let t = self.threshold(gx, gy);
                        let out = self.reduce(rgb, t);
                        px[0] = out[0];
                        px[1] = out[1];
                        px[2] = out[2];
                    }
                    for yy in 0..bh as usize {
                        for xx in lx0 as usize..(lx0 + bw) as usize {
                            let i = yy * row_bytes + xx * 4;
                            rows[i..i + 4].copy_from_slice(&px);
                        }
                    }
                    lx0 += bw;
                }
            });
    }

    /// Pixelates a material map region (same placement rules as
    /// `apply_color`), every channel averaged or centre-sampled.
    pub fn apply_material(&self, tex: &mut TextureData) {
        if !self.touches_materials() || tex.width == 0 || tex.height == 0 {
            return;
        }
        let b = self.block();
        let (w, h) = (tex.width, tex.height);
        let row_bytes = (w * 4) as usize;
        tex.rgba
            .par_chunks_mut(row_bytes * b as usize)
            .enumerate()
            .for_each(|(band, rows)| {
                let bh = b.min(h - band as u32 * b);
                let mut lx0 = 0;
                while lx0 < w {
                    let bw = b.min(w - lx0);
                    let px = match self.settings.resample {
                        Resample::Nearest => {
                            let i = (bh / 2) as usize * row_bytes + (lx0 + bw / 2) as usize * 4;
                            [rows[i], rows[i + 1], rows[i + 2], rows[i + 3]]
                        }
                        Resample::Average => {
                            let mut sum = [0u32; 4];
                            for yy in 0..bh as usize {
                                for xx in lx0 as usize..(lx0 + bw) as usize {
                                    let i = yy * row_bytes + xx * 4;
                                    for c in 0..4 {
                                        sum[c] += rows[i + c] as u32;
                                    }
                                }
                            }
                            let n = bw * bh;
                            sum.map(|s| ((s + n / 2) / n) as u8)
                        }
                    };
                    for yy in 0..bh as usize {
                        for xx in lx0 as usize..(lx0 + bw) as usize {
                            let i = yy * row_bytes + xx * 4;
                            rows[i..i + 4].copy_from_slice(&px);
                        }
                    }
                    lx0 += bw;
                }
            });
    }

    /// Dither threshold for block `(gx, gy)`, in -0.5..0.5.
    fn threshold(&self, gx: u32, gy: u32) -> f32 {
        let s = &self.settings;
        if s.dither_strength <= 0.0 || s.colors == Colors::Full {
            return 0.0;
        }
        let t = match s.dither {
            Dither::Off => return 0.0,
            Dither::Bayer2 => bayer(1, gx, gy),
            Dither::Bayer4 => bayer(2, gx, gy),
            Dither::Bayer8 => bayer(3, gx, gy),
            Dither::Noise => {
                let v = 0.067_110_56 * gx as f32 + 0.005_837_15 * gy as f32;
                (52.982_918 * v.fract()).fract()
            }
            Dither::Custom => match &s.custom_dither {
                Some(m) => {
                    let i = ((gy % m.height) * m.width + gx % m.width) as usize;
                    (m.values[i] as f32 + 0.5) / 256.0
                }
                None => return 0.0,
            },
        };
        (t - 0.5) * s.dither_strength
    }

    fn reduce(&self, rgb: [f32; 3], t: f32) -> [u8; 3] {
        let s = &self.settings;
        match s.colors {
            Colors::Full => rgb.map(to_u8),
            Colors::BitDepth => {
                let step = 255.0 / ((1u32 << s.bits) - 1) as f32;
                rgb.map(|v| to_u8(((v + t * step) / step).round() * step))
            }
            Colors::Palette => {
                if self.palette_lab.is_empty() {
                    return rgb.map(to_u8);
                }
                let c = rgb.map(|v| to_u8(v + t * self.palette_spread));
                let i = ((c[0] as usize >> 2) << 12)
                    | ((c[1] as usize >> 2) << 6)
                    | (c[2] as usize >> 2);
                s.palette[self.lut[i] as usize]
            }
        }
    }
}

fn to_u8(v: f32) -> u8 {
    v.round().clamp(0.0, 255.0) as u8
}

/// One colour for a block: its centre texel, or the coverage-weighted mean
/// so empty texels around an island don't darken its edge. A centre texel
/// with no paint falls back to the mean.
fn block_color(rows: &[u8], w: u32, x0: u32, bw: u32, bh: u32, mode: Resample) -> [u8; 4] {
    let row_bytes = (w * 4) as usize;
    if mode == Resample::Nearest {
        let i = (bh / 2) as usize * row_bytes + (x0 + bw / 2) as usize * 4;
        if rows[i + 3] > 0 {
            return [rows[i], rows[i + 1], rows[i + 2], rows[i + 3]];
        }
    }
    let (mut r, mut g, mut b, mut a) = (0u64, 0u64, 0u64, 0u64);
    for yy in 0..bh as usize {
        for xx in x0 as usize..(x0 + bw) as usize {
            let i = yy * row_bytes + xx * 4;
            let al = rows[i + 3] as u64;
            r += rows[i] as u64 * al;
            g += rows[i + 1] as u64 * al;
            b += rows[i + 2] as u64 * al;
            a += al;
        }
    }
    if a == 0 {
        return [0, 0, 0, 0];
    }
    let n = (bw * bh) as u64;
    [
        ((r + a / 2) / a) as u8,
        ((g + a / 2) / a) as u8,
        ((b + a / 2) / a) as u8,
        if mode == Resample::Nearest {
            0
        } else {
            ((a + n / 2) / n) as u8
        },
    ]
}

/// Lighting at one surface point, applied to an sRGB colour (0..255).
fn shade(rgb: [f32; 3], s: &Sample, sh: &Shading, light: Vec3) -> [f32; 3] {
    let ndl = s.normal.dot(light);
    let mut lit = (ndl * 0.5 + 0.5).clamp(0.0, 1.0);
    if sh.bands >= 2 {
        let n = sh.bands as f32;
        lit = ((lit * n).floor().min(n - 1.0) / (n - 1.0)).clamp(0.0, 1.0);
    }
    let occlusion = 1.0 - sh.ao * (1.0 - s.ao);
    let dark = ((1.0 - lit * occlusion) * sh.strength).clamp(0.0, 1.0);
    let tint = sh.shadow_tint.map(|c| c as f32 / 255.0);
    let mut out = [0.0f32; 3];
    for c in 0..3 {
        out[c] = rgb[c] * (1.0 + (tint[c] - 1.0) * dark);
    }
    let edge = smoothstep(0.15, 0.6, s.curvature) * sh.edge_light;
    let cavity = smoothstep(0.15, 0.6, -s.curvature) * sh.cavity;
    out.map(|v| {
        let v = v + (255.0 - v) * edge * 0.6;
        v * (1.0 - cavity * 0.6)
    })
}

fn smoothstep(a: f32, b: f32, x: f32) -> f32 {
    let t = ((x - a) / (b - a)).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

/// Bayer matrix value at `(x, y)` for a 2^`order` matrix, in 0..1.
fn bayer(order: u32, x: u32, y: u32) -> f32 {
    let n = 1u32 << order;
    let (mut x, mut y) = (x % n, y % n);
    let mut v = 0u32;
    for _ in 0..order {
        v = (v << 2) | ((x & 1) ^ (y & 1)) << 1 | (y & 1);
        x >>= 1;
        y >>= 1;
    }
    // The coordinates' lowest bits land highest in `v`: neighbouring cells
    // get far-apart thresholds, which is what keeps the pattern even.
    (v as f32 + 0.5) / (n * n) as f32
}

/// sRGB bytes to OKLab.
fn oklab(c: [u8; 3]) -> [f32; 3] {
    let lin = c.map(|v| {
        let v = v as f32 / 255.0;
        if v <= 0.04045 {
            v / 12.92
        } else {
            ((v + 0.055) / 1.055).powf(2.4)
        }
    });
    let l = 0.412_221_46 * lin[0] + 0.536_332_55 * lin[1] + 0.051_445_995 * lin[2];
    let m = 0.211_903_5 * lin[0] + 0.680_699_5 * lin[1] + 0.107_396_96 * lin[2];
    let s = 0.088_302_46 * lin[0] + 0.281_718_85 * lin[1] + 0.629_978_7 * lin[2];
    let (l, m, s) = (l.cbrt(), m.cbrt(), s.cbrt());
    [
        0.210_454_26 * l + 0.793_617_8 * m - 0.004_072_047 * s,
        1.977_998_5 * l - 2.428_592_2 * m + 0.450_593_7 * s,
        0.025_904_037 * l + 0.782_771_77 * m - 0.808_675_77 * s,
    ]
}

fn nearest(palette: &[[f32; 3]], c: [f32; 3]) -> usize {
    let mut best = (f32::MAX, 0);
    for (i, p) in palette.iter().enumerate() {
        let d = (p[0] - c[0]).powi(2) + (p[1] - c[1]).powi(2) + (p[2] - c[2]).powi(2);
        if d < best.0 {
            best = (d, i);
        }
    }
    best.1
}

/// Median distance (RGB) from each palette colour to its nearest neighbour.
fn spread(palette: &[[u8; 3]]) -> f32 {
    if palette.len() < 2 {
        return 0.0;
    }
    let mut d: Vec<f32> = palette
        .iter()
        .enumerate()
        .map(|(i, a)| {
            palette
                .iter()
                .enumerate()
                .filter(|&(j, _)| j != i)
                .map(|(_, b)| {
                    (0..3)
                        .map(|c| (a[c] as f32 - b[c] as f32).powi(2))
                        .sum::<f32>()
                        .sqrt()
                })
                .fold(f32::MAX, f32::min)
        })
        .collect();
    d.sort_by(f32::total_cmp);
    d[d.len() / 2]
}

/// A palette of up to `n` colours that represents `tex` (median cut over its
/// painted texels). Empty if nothing is painted.
pub fn palette_from(tex: &TextureData, n: usize) -> Vec<[u8; 3]> {
    let n = n.clamp(1, MAX_PALETTE);
    // Every texel would be slow on a big atlas and adds nothing: sample.
    let step = ((tex.width as usize * tex.height as usize) / 262_144).max(1);
    let colors: Vec<[u8; 3]> = tex
        .rgba
        .chunks_exact(4)
        .step_by(step)
        .filter(|p| p[3] >= 128)
        .map(|p| [p[0], p[1], p[2]])
        .collect();
    if colors.is_empty() {
        return Vec::new();
    }
    let mut boxes = vec![colors];
    while boxes.len() < n {
        // Split the box with the widest channel range.
        let Some((bi, ch, range)) = boxes
            .iter()
            .enumerate()
            .filter(|(_, b)| b.len() > 1)
            .map(|(i, b)| {
                let (c, r) = (0..3)
                    .map(|c| {
                        let lo = b.iter().map(|p| p[c]).min().unwrap_or(0);
                        let hi = b.iter().map(|p| p[c]).max().unwrap_or(0);
                        (c, hi - lo)
                    })
                    .max_by_key(|&(_, r)| r)
                    .unwrap_or((0, 0));
                (i, c, r)
            })
            .max_by_key(|&(_, _, r)| r)
        else {
            break;
        };
        if range == 0 {
            break;
        }
        let mut b = boxes.swap_remove(bi);
        b.sort_unstable_by_key(|p| p[ch]);
        let upper = b.split_off(b.len() / 2);
        boxes.push(b);
        boxes.push(upper);
    }
    let mut out: Vec<[u8; 3]> = boxes
        .iter()
        .map(|b| {
            let mut s = [0u64; 3];
            for p in b {
                for c in 0..3 {
                    s[c] += p[c] as u64;
                }
            }
            let k = b.len() as u64;
            s.map(|v| ((v + k / 2) / k) as u8)
        })
        .collect();
    // Dark to light reads best in the palette strip.
    out.sort_by_key(|c| c[0] as u32 * 3 + c[1] as u32 * 6 + c[2] as u32);
    out.dedup();
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    fn tex(w: u32, h: u32, f: impl Fn(u32, u32) -> [u8; 4]) -> TextureData {
        let mut rgba = Vec::with_capacity((w * h * 4) as usize);
        for y in 0..h {
            for x in 0..w {
                rgba.extend_from_slice(&f(x, y));
            }
        }
        TextureData {
            width: w,
            height: h,
            rgba,
        }
    }

    fn at(t: &TextureData, x: u32, y: u32) -> [u8; 4] {
        let i = ((y * t.width + x) * 4) as usize;
        [t.rgba[i], t.rgba[i + 1], t.rgba[i + 2], t.rgba[i + 3]]
    }

    fn plain(pixel_size: u32) -> LookSettings {
        LookSettings {
            enabled: true,
            pixel_size,
            colors: Colors::Full,
            dither: Dither::Off,
            hard_alpha: false,
            ..LookSettings::default()
        }
    }

    #[test]
    fn off_changes_nothing() {
        let mut t = tex(8, 8, |x, y| [x as u8 * 30, y as u8 * 30, 7, 255]);
        let before = t.clone();
        let look = Look::new(LookSettings::default(), None); // disabled
        look.apply_color(&mut t, 0, 0, 8, 8);
        assert_eq!(t, before);
    }

    #[test]
    fn blocks_take_one_colour() {
        let mut t = tex(8, 8, |x, y| [x as u8 * 30, y as u8 * 30, 0, 255]);
        Look::new(plain(4), None).apply_color(&mut t, 0, 0, 8, 8);
        for (bx, by) in [(0, 0), (4, 0), (0, 4), (4, 4)] {
            let c = at(&t, bx, by);
            for y in by..by + 4 {
                for x in bx..bx + 4 {
                    assert_eq!(at(&t, x, y), c, "block at {bx},{by}");
                }
            }
        }
        // Nearest takes the block's centre texel (2, 2).
        assert_eq!(at(&t, 0, 0), [60, 60, 0, 255]);
    }

    #[test]
    fn average_ignores_unpainted_texels() {
        // Half the block painted red, half empty: the block stays pure red
        // and half covered, not a dark red.
        let mut t = tex(2, 2, |x, _| {
            if x == 0 {
                [200, 0, 0, 255]
            } else {
                [0, 0, 0, 0]
            }
        });
        let s = LookSettings {
            resample: Resample::Average,
            ..plain(2)
        };
        Look::new(s, None).apply_color(&mut t, 0, 0, 2, 2);
        assert_eq!(at(&t, 1, 1), [200, 0, 0, 128]);
    }

    #[test]
    fn a_region_matches_the_full_atlas() {
        let f = |x: u32, y: u32| {
            [
                (x * 13 % 256) as u8,
                (y * 29 % 256) as u8,
                ((x ^ y) * 7 % 256) as u8,
                255,
            ]
        };
        let s = LookSettings {
            enabled: true,
            pixel_size: 4,
            colors: Colors::Palette,
            dither: Dither::Bayer4,
            dither_strength: 0.8,
            ..LookSettings::default()
        };
        let look = Look::new(s, None);
        let mut full = tex(32, 32, f);
        look.apply_color(&mut full, 0, 0, 32, 32);
        // The 8..20 × 12..32 region, composited and filtered on its own.
        let mut part = tex(12, 20, |x, y| f(x + 8, y + 12));
        look.apply_color(&mut part, 8, 12, 32, 32);
        for y in 0..20 {
            for x in 0..12 {
                assert_eq!(at(&part, x, y), at(&full, x + 8, y + 12), "at {x},{y}");
            }
        }
    }

    #[test]
    fn palette_mode_only_outputs_palette_colours() {
        let pal = vec![[0, 0, 0], [255, 0, 0], [0, 0, 255], [255, 255, 255]];
        let s = LookSettings {
            enabled: true,
            pixel_size: 1,
            colors: Colors::Palette,
            palette: pal.clone(),
            dither: Dither::Bayer8,
            dither_strength: 1.0,
            ..LookSettings::default()
        };
        let mut t = tex(16, 16, |x, y| [x as u8 * 16, y as u8 * 16, 128, 255]);
        Look::new(s, None).apply_color(&mut t, 0, 0, 16, 16);
        for p in t.rgba.chunks_exact(4) {
            assert!(pal.contains(&[p[0], p[1], p[2]]), "{p:?} not in palette");
        }
    }

    #[test]
    fn nearest_palette_colour_is_perceptual() {
        let pal = vec![[0, 0, 0], [255, 255, 255], [200, 30, 30]];
        let s = LookSettings {
            enabled: true,
            pixel_size: 1,
            colors: Colors::Palette,
            palette: pal,
            dither: Dither::Off,
            ..LookSettings::default()
        };
        let mut t = tex(1, 1, |_, _| [180, 50, 40, 255]);
        Look::new(s, None).apply_color(&mut t, 0, 0, 1, 1);
        assert_eq!(at(&t, 0, 0), [200, 30, 30, 255]);
    }

    #[test]
    fn bit_depth_reduces_levels() {
        let s = LookSettings {
            enabled: true,
            pixel_size: 1,
            colors: Colors::BitDepth,
            bits: 1,
            dither: Dither::Off,
            ..LookSettings::default()
        };
        let mut t = tex(4, 1, |x, _| [x as u8 * 80, 100, 200, 255]);
        Look::new(s, None).apply_color(&mut t, 0, 0, 4, 1);
        for p in t.rgba.chunks_exact(4) {
            assert!(p[..3].iter().all(|&v| v == 0 || v == 255), "{p:?}");
        }
    }

    #[test]
    fn dither_mixes_a_flat_midtone() {
        // A flat 50% grey between black and white palette entries dithers
        // into both, not one solid colour.
        let s = LookSettings {
            enabled: true,
            pixel_size: 1,
            colors: Colors::Palette,
            palette: vec![[0, 0, 0], [255, 255, 255]],
            dither: Dither::Bayer4,
            dither_strength: 1.0,
            ..LookSettings::default()
        };
        let mut t = tex(4, 4, |_, _| [128, 128, 128, 255]);
        Look::new(s, None).apply_color(&mut t, 0, 0, 4, 4);
        let whites = t.rgba.chunks_exact(4).filter(|p| p[0] == 255).count();
        assert!((4..=12).contains(&whites), "{whites} white of 16");
    }

    #[test]
    fn bayer_matrices_hold_every_threshold_once() {
        for order in 1..=3 {
            let n = 1u32 << order;
            let mut seen: Vec<u32> = (0..n * n)
                .map(|i| (bayer(order, i % n, i / n) * (n * n) as f32 - 0.5).round() as u32)
                .collect();
            seen.sort_unstable();
            assert_eq!(seen, (0..n * n).collect::<Vec<_>>(), "order {order}");
        }
    }

    #[test]
    fn bayer4_is_the_standard_matrix() {
        let m: Vec<u32> = (0..16)
            .map(|i| (bayer(2, i % 4, i / 4) * 16.0 - 0.5).round() as u32)
            .collect();
        assert_eq!(m, [0, 8, 2, 10, 12, 4, 14, 6, 3, 11, 1, 9, 15, 7, 13, 5]);
    }

    #[test]
    fn hard_alpha_snaps() {
        let mut t = tex(2, 1, |x, _| [10, 10, 10, if x == 0 { 100 } else { 200 }]);
        let s = LookSettings {
            hard_alpha: true,
            ..plain(1)
        };
        Look::new(s, None).apply_color(&mut t, 0, 0, 2, 1);
        assert_eq!(at(&t, 0, 0)[3], 0);
        assert_eq!(at(&t, 1, 0)[3], 255);
    }

    #[test]
    fn shading_darkens_the_side_away_from_the_light() {
        let sh = Shading {
            enabled: true,
            bands: 0,
            ao: 0.0,
            edge_light: 0.0,
            cavity: 0.0,
            ..Shading::default()
        };
        let light = sh.light_dir();
        let sample = |n: Vec3| Sample {
            ao: 1.0,
            curvature: 0.0,
            thickness: 1.0,
            normal: n,
            position: Vec3::ZERO,
        };
        let lit = shade([200.0; 3], &sample(light), &sh, light);
        let dark = shade([200.0; 3], &sample(-light), &sh, light);
        assert!(lit[0] > dark[0] + 50.0, "{lit:?} vs {dark:?}");
        // Shadows lean towards the tint (blue-violet: blue stays highest).
        assert!(dark[2] > dark[0]);
    }

    #[test]
    fn bands_step_the_light() {
        let sh = Shading {
            enabled: true,
            bands: 3,
            ao: 0.0,
            edge_light: 0.0,
            cavity: 0.0,
            ..Shading::default()
        };
        let light = sh.light_dir();
        let mut levels: Vec<u32> = (0..50)
            .map(|i| {
                let a = i as f32 / 49.0 * std::f32::consts::PI;
                let n = Vec3::new(a.cos(), a.sin(), 0.0);
                let s = Sample {
                    ao: 1.0,
                    curvature: 0.0,
                    thickness: 1.0,
                    normal: n,
                    position: Vec3::ZERO,
                };
                shade([200.0; 3], &s, &sh, light)[0].round() as u32
            })
            .collect();
        levels.sort_unstable();
        levels.dedup();
        assert!(levels.len() <= 3, "{levels:?}");
    }

    #[test]
    fn palette_from_finds_the_main_colours() {
        let t = tex(16, 16, |x, _| {
            if x < 8 {
                [220, 20, 20, 255]
            } else {
                [20, 20, 220, 255]
            }
        });
        let p = palette_from(&t, 4);
        assert!(
            p.contains(&[220, 20, 20]) && p.contains(&[20, 20, 220]),
            "{p:?}"
        );
        assert!(palette_from(&tex(4, 4, |_, _| [0; 4]), 8).is_empty());
    }

    #[test]
    fn material_maps_pixelate() {
        let s = plain(2);
        let look = Look::new(s, None);
        let mut t = tex(4, 4, |x, y| [x as u8 * 50, y as u8 * 50, 0, 255]);
        look.apply_material(&mut t);
        assert_eq!(at(&t, 0, 0), at(&t, 1, 1));
        assert_ne!(at(&t, 0, 0), at(&t, 2, 0));
    }

    #[test]
    fn hostile_settings_are_clamped() {
        let s = LookSettings {
            pixel_size: 0,
            bits: 99,
            dither_strength: f32::NAN,
            custom_dither: Some(ThresholdMap {
                width: 4,
                height: 4,
                values: vec![0; 3],
            }),
            palette: vec![[1, 2, 3]; 1000],
            ..LookSettings::default()
        }
        .sanitized();
        assert_eq!(s.pixel_size, 1);
        assert_eq!(s.bits, 8);
        assert_eq!(s.dither_strength, 0.0);
        assert!(s.custom_dither.is_none());
        assert_eq!(s.palette.len(), MAX_PALETTE);
    }
}

#[cfg(test)]
mod timing {
    use super::*;

    /// `cargo test --lib pixel::timing -- --ignored --nocapture`
    #[test]
    #[ignore]
    fn full_atlas_cost() {
        let side = 1024u32;
        let mut rgba = Vec::with_capacity((side * side * 4) as usize);
        for y in 0..side {
            for x in 0..side {
                rgba.extend_from_slice(&[
                    (x % 251) as u8,
                    (y % 241) as u8,
                    ((x ^ y) % 239) as u8,
                    255,
                ]);
            }
        }
        let tex = TextureData {
            width: side,
            height: side,
            rgba,
        };
        for (name, palette, ps) in [
            ("16 colours, 1 tx", DEFAULT_PALETTE.to_vec(), 1),
            ("256 colours, 1 tx", palette_from(&tex, 256), 1),
            ("16 colours, 4 tx", DEFAULT_PALETTE.to_vec(), 4),
        ] {
            let t = std::time::Instant::now();
            let look = Look::new(
                LookSettings {
                    enabled: true,
                    pixel_size: ps,
                    palette,
                    ..LookSettings::default()
                },
                None,
            );
            let build = t.elapsed();
            let mut t2 = tex.clone();
            let t = std::time::Instant::now();
            look.apply_color(&mut t2, 0, 0, side, side);
            println!("{name}: build {:?}, apply {:?}", build, t.elapsed());
        }
        let t = std::time::Instant::now();
        let p = palette_from(&tex, 64);
        println!("palette_from 64: {:?} ({} colours)", t.elapsed(), p.len());
    }
}

#[cfg(test)]
mod timing_doc {
    /// `cargo test --lib pixel::timing_doc -- --ignored --nocapture`
    #[test]
    #[ignore]
    fn document_cost() {
        use crate::io::{Layer, MeshData, TextureData};
        let side = 1024u32;
        let rgba: Vec<u8> = (0..side * side)
            .flat_map(|i| [(i % 251) as u8, (i / 997 % 241) as u8, 90, 255])
            .collect();
        let tex = TextureData {
            width: side,
            height: side,
            rgba,
        };
        let mut mesh = MeshData {
            layers: vec![
                Layer::new("a", tex.clone()),
                Layer::new("b", tex.clone()),
                Layer::new("c", tex),
            ],
            ..Default::default()
        };
        let t = |name: &str, m: &MeshData| {
            for (n, f) in [
                (
                    "color",
                    MeshData::flattened_atlas as fn(&MeshData) -> Option<TextureData>,
                ),
                ("material", MeshData::flattened_material_atlas),
                ("height", MeshData::flattened_height_atlas),
                ("extras", MeshData::flattened_extras_atlas),
            ] {
                let s = std::time::Instant::now();
                f(m);
                println!("{name} {n}: {:?}", s.elapsed());
            }
        };
        t("raw", &mesh);
        mesh.look = Some(std::sync::Arc::new(super::Look::new(
            super::LookSettings {
                enabled: true,
                ..Default::default()
            },
            None,
        )));
        t("look", &mesh);
    }
}
