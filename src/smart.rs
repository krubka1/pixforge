//! Smart materials: named stacks of layers whose coverage is generated from
//! the baked mesh maps (`bake`) instead of painted.
//!
//! Each `SmartLayer` is a colour plus the usual per-layer material scalars and
//! a mask: a product of `MaskTerm`s (a baked source through a levels ramp),
//! optionally broken up by world-space noise so wear and dirt don't follow
//! the geometry too perfectly. Applying a smart material rasterizes every
//! mask into an ordinary `Layer` (colour in RGB, mask in alpha) and inserts
//! the layers into the stack, so they behave like painted layers afterwards:
//! erase, paint over, reorder, undo.
//!
//! Presets are built in or loaded from JSON files in the user config dir, so
//! they can be shared and edited by hand. The files are untrusted input:
//! every value is clamped and list lengths are capped on load.

use std::path::{Path, PathBuf};

use glam::Vec3;
use rayon::prelude::*;
use serde::{Deserialize, Serialize};

use crate::bake::{hash, BakedMaps, Sample};
use crate::io::{BlendMode, Layer, TextureData};

const MAX_LAYERS: usize = 16;
const MAX_TERMS: usize = 8;

/// What a mask term reads from the bake, each mapped to 0..=1.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum MaskSource {
    /// Crevices and contact shadows: 1 - ambient occlusion.
    Occlusion,
    /// Convex edges.
    Edges,
    /// Concave creases.
    Cavities,
    /// Thin parts (1 = thin), where light would scatter through.
    Thinness,
    /// Surfaces facing up (+Y, glTF's up axis).
    Upward,
    /// World height, 0 at the bottom of the model and 1 at the top.
    Height,
    /// Everywhere; combined with noise breakup it gives patches.
    Uniform,
}

impl MaskSource {
    pub const ALL: [MaskSource; 7] = [
        MaskSource::Occlusion,
        MaskSource::Edges,
        MaskSource::Cavities,
        MaskSource::Thinness,
        MaskSource::Upward,
        MaskSource::Height,
        MaskSource::Uniform,
    ];

    pub fn name(self) -> &'static str {
        match self {
            MaskSource::Occlusion => "Occlusion",
            MaskSource::Edges => "Edges",
            MaskSource::Cavities => "Cavities",
            MaskSource::Thinness => "Thinness",
            MaskSource::Upward => "Facing up",
            MaskSource::Height => "Height",
            MaskSource::Uniform => "Uniform",
        }
    }

    fn eval(self, s: &Sample) -> f32 {
        match self {
            MaskSource::Occlusion => 1.0 - s.ao,
            // Curvature reads ~0.5 at a right-angle edge, so double it to put
            // a typical edge near the top of the range.
            MaskSource::Edges => (s.curvature * 2.0).clamp(0.0, 1.0),
            MaskSource::Cavities => (-s.curvature * 2.0).clamp(0.0, 1.0),
            MaskSource::Thinness => 1.0 - s.thickness,
            MaskSource::Upward => s.normal.y * 0.5 + 0.5,
            MaskSource::Height => s.position.y,
            MaskSource::Uniform => 1.0,
        }
    }
}

/// One factor of a mask: `source` through a smoothstep from `low` to `high`,
/// optionally inverted.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct MaskTerm {
    pub source: MaskSource,
    #[serde(default)]
    pub low: f32,
    #[serde(default = "one")]
    pub high: f32,
    #[serde(default)]
    pub invert: bool,
}

impl MaskTerm {
    pub fn new(source: MaskSource, low: f32, high: f32) -> Self {
        Self {
            source,
            low,
            high,
            invert: false,
        }
    }

    fn eval(&self, s: &Sample) -> f32 {
        let v = levels(self.source.eval(s), self.low, self.high);
        if self.invert {
            1.0 - v
        } else {
            v
        }
    }
}

/// World-space fBm noise that eats into the mask: where the noise is low the
/// mask is removed, by up to `amount`.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct Breakup {
    #[serde(default)]
    pub amount: f32,
    /// Noise features across the model's longest side.
    #[serde(default = "default_scale")]
    pub scale: f32,
    #[serde(default)]
    pub seed: u32,
}

impl Default for Breakup {
    fn default() -> Self {
        Self {
            amount: 0.0,
            scale: default_scale(),
            seed: 0,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SmartLayer {
    pub name: String,
    /// sRGB.
    pub color: [u8; 3],
    #[serde(default = "one")]
    pub opacity: f32,
    /// `BlendMode::to_byte`; kept as the byte so the JSON stays stable if the
    /// enum grows.
    #[serde(default)]
    pub blend: u8,
    #[serde(default = "default_roughness")]
    pub roughness: f32,
    #[serde(default)]
    pub metallic: f32,
    #[serde(default)]
    pub height: f32,
    #[serde(default = "default_bump")]
    pub bump_strength: f32,
    #[serde(default)]
    pub terms: Vec<MaskTerm>,
    #[serde(default)]
    pub breakup: Breakup,
}

impl SmartLayer {
    pub fn new(name: &str, color: [u8; 3]) -> Self {
        Self {
            name: name.to_string(),
            color,
            opacity: 1.0,
            blend: 0,
            roughness: default_roughness(),
            metallic: 0.0,
            height: 0.0,
            bump_strength: default_bump(),
            terms: vec![MaskTerm::new(MaskSource::Uniform, 0.0, 1.0)],
            breakup: Breakup::default(),
        }
    }

    fn material(mut self, roughness: f32, metallic: f32) -> Self {
        self.roughness = roughness;
        self.metallic = metallic;
        self
    }

    fn mask(mut self, terms: &[MaskTerm]) -> Self {
        self.terms = terms.to_vec();
        self
    }

    fn breakup(mut self, amount: f32, scale: f32, seed: u32) -> Self {
        self.breakup = Breakup {
            amount,
            scale,
            seed,
        };
        self
    }

    fn opacity(mut self, opacity: f32) -> Self {
        self.opacity = opacity;
        self
    }

    fn blend(mut self, mode: BlendMode) -> Self {
        self.blend = mode.to_byte();
        self
    }

    fn relief(mut self, height: f32) -> Self {
        self.height = height;
        self
    }

    /// Mask coverage at one sample, 0..=1.
    pub fn coverage(&self, s: &Sample) -> f32 {
        coverage_of(&self.terms, &self.breakup, s)
    }

    fn sanitize(&mut self) {
        self.name.truncate(64);
        self.opacity = finite_clamp(self.opacity, 0.0, 1.0, 1.0);
        self.blend = BlendMode::from_byte(self.blend).to_byte();
        self.roughness = finite_clamp(self.roughness, 0.0, 1.0, default_roughness());
        self.metallic = finite_clamp(self.metallic, 0.0, 1.0, 0.0);
        self.height = finite_clamp(self.height, -1.0, 1.0, 0.0);
        self.bump_strength = finite_clamp(self.bump_strength, 0.0, 8.0, default_bump());
        self.terms.truncate(MAX_TERMS);
        for t in &mut self.terms {
            t.low = finite_clamp(t.low, 0.0, 1.0, 0.0);
            t.high = finite_clamp(t.high, 0.0, 1.0, 1.0);
        }
        self.breakup.amount = finite_clamp(self.breakup.amount, 0.0, 1.0, 0.0);
        self.breakup.scale = finite_clamp(self.breakup.scale, 0.5, 64.0, default_scale());
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SmartMaterial {
    pub name: String,
    pub layers: Vec<SmartLayer>,
    /// Shipped with the app: can't be deleted or overwritten, only saved
    /// under a new name.
    #[serde(skip)]
    pub builtin: bool,
}

impl SmartMaterial {
    fn builtin(name: &str, layers: Vec<SmartLayer>) -> Self {
        Self {
            name: name.to_string(),
            layers,
            builtin: true,
        }
    }

    pub fn from_json(bytes: &[u8]) -> Result<Self, String> {
        let mut m: SmartMaterial = serde_json::from_slice(bytes).map_err(|e| e.to_string())?;
        m.name.truncate(64);
        if m.name.trim().is_empty() {
            return Err("smart material has no name".to_string());
        }
        m.layers.truncate(MAX_LAYERS);
        for l in &mut m.layers {
            l.sanitize();
        }
        m.builtin = false;
        Ok(m)
    }

    pub fn to_json(&self) -> String {
        serde_json::to_string_pretty(self).unwrap_or_default()
    }

    /// Rasterizes every layer's mask into an atlas-sized `Layer`, bottom
    /// first. Texels off every UV island get no coverage.
    pub fn generate(&self, maps: &BakedMaps, width: u32, height: u32) -> Vec<Layer> {
        let samples = sample_grid(maps, width, height);
        self.layers
            .iter()
            .map(|spec| generate_layer(&self.name, spec, &samples, width, height))
            .collect()
    }
}

/// A product of mask terms broken up by noise, at one sample, 0..=1.
fn coverage_of(terms: &[MaskTerm], breakup: &Breakup, s: &Sample) -> f32 {
    let mut m: f32 = terms.iter().map(|t| t.eval(s)).product();
    if breakup.amount > 0.0 && m > 0.0 {
        let n = fbm(s.position * breakup.scale, breakup.seed);
        m *= 1.0 - breakup.amount * (1.0 - levels(n, 0.35, 0.65));
    }
    m.clamp(0.0, 1.0)
}

/// A smart mask: per-texel coverage (row-major, 0..=1) of an atlas-sized
/// layer mask generated from the bake, the same way a smart-material layer
/// gets its alpha. Texels off every UV island get 0.
pub fn mask_values(
    terms: &[MaskTerm],
    breakup: &Breakup,
    maps: &BakedMaps,
    width: u32,
    height: u32,
) -> Vec<f32> {
    sample_grid(maps, width, height)
        .par_iter()
        .map(|s| s.as_ref().map_or(0.0, |s| coverage_of(terms, breakup, s)))
        .collect()
}

/// The bake sampled at every atlas texel centre, shared by all of a
/// material's layers so each texel's bilinear lookup runs once.
fn sample_grid(maps: &BakedMaps, width: u32, height: u32) -> Vec<Option<Sample>> {
    let (w, h) = (width.max(1), height.max(1));
    (0..w * h)
        .into_par_iter()
        .map(|i| {
            let (x, y) = (i % w, i / w);
            maps.sample(((x as f32 + 0.5) / w as f32, (y as f32 + 0.5) / h as f32))
        })
        .collect()
}

fn generate_layer(
    material: &str,
    spec: &SmartLayer,
    samples: &[Option<Sample>],
    width: u32,
    height: u32,
) -> Layer {
    let [r, g, b] = spec.color;
    let mut rgba = vec![0u8; samples.len() * 4];
    rgba.par_chunks_exact_mut(4)
        .zip(samples.par_iter())
        .for_each(|(px, s)| {
            let a = s.as_ref().map_or(0.0, |s| spec.coverage(s));
            px.copy_from_slice(&[r, g, b, (a * 255.0).round() as u8]);
        });
    let mut layer = Layer::new(
        format!("{material} · {}", spec.name),
        TextureData {
            width,
            height,
            rgba,
        },
    );
    layer.opacity = spec.opacity;
    layer.blend = BlendMode::from_byte(spec.blend);
    layer.roughness = spec.roughness;
    layer.metallic = spec.metallic;
    layer.height = spec.height;
    layer.bump_strength = spec.bump_strength;
    layer
}

/// The presets shipped with the app, tuned for the stylized preview.
pub fn builtin_materials() -> Vec<SmartMaterial> {
    use MaskSource::*;
    let t = MaskTerm::new;
    let inv = |mut m: MaskTerm| {
        m.invert = true;
        m
    };
    vec![
        SmartMaterial::builtin(
            "Painted Metal",
            vec![
                SmartLayer::new("Paint", [70, 96, 128]).material(0.6, 0.0),
                SmartLayer::new("Edge wear", [196, 196, 200])
                    .material(0.3, 1.0)
                    .mask(&[t(Edges, 0.15, 0.5)])
                    .breakup(0.6, 12.0, 1),
                SmartLayer::new("Grime", [45, 35, 28])
                    .material(0.9, 0.0)
                    .mask(&[t(Occlusion, 0.25, 0.8)])
                    .breakup(0.4, 6.0, 2)
                    .opacity(0.75),
            ],
        ),
        SmartMaterial::builtin(
            "Rusty Iron",
            vec![
                SmartLayer::new("Iron", [88, 84, 80]).material(0.45, 1.0),
                SmartLayer::new("Rust patches", [128, 60, 28])
                    .material(0.9, 0.0)
                    .breakup(1.0, 4.0, 3)
                    .opacity(0.7),
                SmartLayer::new("Rust in crevices", [110, 48, 22])
                    .material(0.95, 0.0)
                    .mask(&[t(Occlusion, 0.15, 0.6)])
                    .breakup(0.5, 9.0, 4),
                SmartLayer::new("Bright edges", [150, 146, 140])
                    .material(0.3, 1.0)
                    .mask(&[t(Edges, 0.2, 0.55)])
                    .breakup(0.4, 14.0, 5),
            ],
        ),
        SmartMaterial::builtin(
            "Mossy Stone",
            vec![
                SmartLayer::new("Stone", [122, 118, 110]).material(0.85, 0.0),
                SmartLayer::new("Stone variation", [96, 94, 90])
                    .material(0.9, 0.0)
                    .breakup(1.0, 6.0, 6)
                    .opacity(0.6),
                SmartLayer::new("Dirt", [58, 52, 44])
                    .material(0.95, 0.0)
                    .mask(&[t(Cavities, 0.05, 0.4)])
                    .relief(-0.2),
                SmartLayer::new("Moss", [84, 118, 46])
                    .material(0.95, 0.0)
                    .mask(&[t(Upward, 0.6, 0.85)])
                    .breakup(0.6, 8.0, 7)
                    .relief(0.25),
            ],
        ),
        SmartMaterial::builtin(
            "Gold Trim",
            vec![
                SmartLayer::new("Gold", [212, 170, 70]).material(0.25, 1.0),
                SmartLayer::new("Tarnish", [92, 62, 26])
                    .material(0.6, 0.6)
                    .mask(&[t(Occlusion, 0.3, 0.85)]),
                SmartLayer::new("Polished edges", [255, 228, 158])
                    .material(0.12, 1.0)
                    .mask(&[t(Edges, 0.2, 0.5)]),
            ],
        ),
        SmartMaterial::builtin(
            "Dusty",
            vec![SmartLayer::new("Dust", [190, 176, 152])
                .material(0.95, 0.0)
                .mask(&[t(Upward, 0.65, 0.9), inv(t(Edges, 0.2, 0.6))])
                .breakup(0.5, 10.0, 8)
                .opacity(0.85)],
        ),
        // Painterly light and shade over whatever is already there: no base
        // layer, and the blend modes act on the colour below.
        SmartMaterial::builtin(
            "Hand-painted Shading",
            vec![
                SmartLayer::new("Cavity shade", [52, 40, 78])
                    .mask(&[t(Occlusion, 0.15, 0.85)])
                    .blend(BlendMode::Multiply)
                    .opacity(0.6),
                SmartLayer::new("Top light", [255, 236, 196])
                    .mask(&[t(Upward, 0.5, 1.0)])
                    .blend(BlendMode::Overlay)
                    .opacity(0.4),
                SmartLayer::new("Edge highlight", [255, 246, 226])
                    .mask(&[t(Edges, 0.1, 0.4)])
                    .blend(BlendMode::Screen)
                    .opacity(0.55),
            ],
        ),
    ]
}

/// Where user presets live: one JSON file per material.
pub fn user_dir(config_dir: &Path) -> PathBuf {
    config_dir.join("smart_materials")
}

/// Every `.json` preset in `dir`, sorted by name. Unreadable or invalid files
/// are skipped with a warning.
pub fn load_user_materials(dir: &Path) -> Vec<SmartMaterial> {
    let Ok(entries) = std::fs::read_dir(dir) else {
        return Vec::new();
    };
    let mut out: Vec<SmartMaterial> = entries
        .flatten()
        .map(|e| e.path())
        .filter(|p| {
            p.extension()
                .is_some_and(|e| e.eq_ignore_ascii_case("json"))
        })
        .filter_map(|p| {
            // Presets are a few KB; refuse anything big enough to be a
            // mistake rather than reading it whole.
            if std::fs::metadata(&p).map_or(true, |m| m.len() > 1 << 20) {
                log::warn!("skipping oversized smart material {}", p.display());
                return None;
            }
            match std::fs::read(&p)
                .map_err(|e| e.to_string())
                .and_then(|b| SmartMaterial::from_json(&b))
            {
                Ok(m) => Some(m),
                Err(e) => {
                    log::warn!("skipping smart material {}: {e}", p.display());
                    None
                }
            }
        })
        .collect();
    out.sort_by_key(|m| m.name.to_lowercase());
    out
}

/// File name for a preset: its name with anything that isn't safe in a path
/// component replaced, so a name can never escape `dir`.
pub fn file_for(dir: &Path, name: &str) -> PathBuf {
    let stem: String = name
        .trim()
        .chars()
        .map(|c| {
            if c.is_alphanumeric() || c == ' ' || c == '-' || c == '_' {
                c
            } else {
                '_'
            }
        })
        .collect();
    let stem = if stem.trim().is_empty() {
        "material".to_string()
    } else {
        stem
    };
    dir.join(format!("{stem}.json"))
}

pub fn save_user_material(dir: &Path, m: &SmartMaterial) -> std::io::Result<PathBuf> {
    std::fs::create_dir_all(dir)?;
    let path = file_for(dir, &m.name);
    std::fs::write(&path, m.to_json())?;
    Ok(path)
}

pub fn delete_user_material(dir: &Path, name: &str) -> std::io::Result<()> {
    std::fs::remove_file(file_for(dir, name))
}

fn levels(v: f32, low: f32, high: f32) -> f32 {
    if high <= low {
        return if v >= low { 1.0 } else { 0.0 };
    }
    let t = ((v - low) / (high - low)).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

/// Four-octave value-noise fBm in 0..=1. 3D, from the baked world position,
/// so it has no UV seams.
fn fbm(p: Vec3, seed: u32) -> f32 {
    let (mut sum, mut amp, mut freq, mut norm) = (0.0, 0.5, 1.0, 0.0);
    for octave in 0..4u32 {
        sum += value_noise(
            p * freq,
            seed.wrapping_add(octave.wrapping_mul(0x9e37_79b9)),
        ) * amp;
        norm += amp;
        amp *= 0.5;
        freq *= 2.03;
    }
    sum / norm
}

fn value_noise(p: Vec3, seed: u32) -> f32 {
    let i = p.floor();
    let f = p - i;
    let u = f * f * (Vec3::splat(3.0) - 2.0 * f);
    let lattice = |dx: i32, dy: i32, dz: i32| -> f32 {
        let (x, y, z) = (i.x as i32 + dx, i.y as i32 + dy, i.z as i32 + dz);
        let h = hash(
            (x as u32).wrapping_mul(0x8da6_b343)
                ^ (y as u32).wrapping_mul(0xd816_3841)
                ^ (z as u32).wrapping_mul(0xcb1a_b31f)
                ^ seed,
        );
        h as f32 / u32::MAX as f32
    };
    let lerp = |a: f32, b: f32, t: f32| a + (b - a) * t;
    let x00 = lerp(lattice(0, 0, 0), lattice(1, 0, 0), u.x);
    let x10 = lerp(lattice(0, 1, 0), lattice(1, 1, 0), u.x);
    let x01 = lerp(lattice(0, 0, 1), lattice(1, 0, 1), u.x);
    let x11 = lerp(lattice(0, 1, 1), lattice(1, 1, 1), u.x);
    lerp(lerp(x00, x10, u.y), lerp(x01, x11, u.y), u.z)
}

fn finite_clamp(v: f32, lo: f32, hi: f32, fallback: f32) -> f32 {
    if v.is_finite() {
        v.clamp(lo, hi)
    } else {
        fallback
    }
}

fn one() -> f32 {
    1.0
}

fn default_scale() -> f32 {
    8.0
}

fn default_roughness() -> f32 {
    0.55
}

fn default_bump() -> f32 {
    2.0
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sample(ao: f32, curvature: f32, up: f32) -> Sample {
        Sample {
            ao,
            curvature,
            thickness: 1.0,
            normal: Vec3::new(0.0, up, (1.0 - up * up).max(0.0).sqrt()),
            position: Vec3::splat(0.5),
        }
    }

    #[test]
    fn levels_ramps_and_steps() {
        assert_eq!(levels(0.1, 0.2, 0.8), 0.0);
        assert_eq!(levels(0.9, 0.2, 0.8), 1.0);
        assert!((levels(0.5, 0.2, 0.8) - 0.5).abs() < 1e-6);
        // A collapsed ramp is a hard threshold.
        assert_eq!(levels(0.5, 0.5, 0.5), 1.0);
        assert_eq!(levels(0.49, 0.5, 0.5), 0.0);
    }

    #[test]
    fn terms_multiply_and_invert() {
        let mut l = SmartLayer::new("x", [0; 3]).mask(&[
            MaskTerm::new(MaskSource::Edges, 0.0, 0.5),
            MaskTerm::new(MaskSource::Upward, 0.0, 1.0),
        ]);
        let edge_up = sample(1.0, 0.5, 1.0);
        let edge_down = sample(1.0, 0.5, -1.0);
        let flat_up = sample(1.0, 0.0, 1.0);
        assert!(l.coverage(&edge_up) > 0.99);
        assert!(l.coverage(&edge_down) < 0.01);
        assert!(l.coverage(&flat_up) < 0.01);
        l.terms[0].invert = true;
        assert!(l.coverage(&flat_up) > 0.99);
    }

    #[test]
    fn breakup_only_removes_coverage() {
        let l = SmartLayer::new("x", [0; 3]).breakup(1.0, 8.0, 3);
        let mut lo: f32 = 1.0;
        for k in 0..200 {
            let mut s = sample(1.0, 0.0, 0.0);
            s.position = Vec3::new(k as f32 * 0.013, 0.3, k as f32 * 0.007);
            let c = l.coverage(&s);
            assert!((0.0..=1.0).contains(&c));
            lo = lo.min(c);
        }
        assert!(lo < 0.5, "full breakup should carve holes, min {lo}");
    }

    #[test]
    fn noise_is_deterministic_and_seeded() {
        let p = Vec3::new(1.3, 2.7, 0.4);
        assert_eq!(fbm(p, 1), fbm(p, 1));
        assert_ne!(fbm(p, 1), fbm(p, 2));
        for k in 0..100 {
            let v = fbm(Vec3::splat(k as f32 * 0.37), 9);
            assert!((0.0..=1.0).contains(&v));
        }
    }

    #[test]
    fn smart_mask_covers_islands_only() {
        let mesh = crate::io::MeshData::uv_sphere(0.5, 8, 12);
        let settings = crate::bake::BakeSettings {
            resolution: 32,
            ..Default::default()
        };
        let maps = crate::bake::bake(
            &crate::bake::BakeGeometry::of(&mesh),
            settings,
            &crate::bake::BakeProgress::default(),
        )
        .unwrap();
        let up = MaskTerm::new(MaskSource::Upward, 0.6, 0.9);
        let v = mask_values(&[up], &Breakup::default(), &maps, 16, 16);
        assert_eq!(v.len(), 256);
        assert!(v.iter().all(|c| (0.0..=1.0).contains(c)));
        // The sphere's top (v near 0) faces up, its bottom faces down.
        let row = |y: usize| v[y * 16..y * 16 + 16].iter().sum::<f32>() / 16.0;
        assert!(row(1) > 0.9, "top row {}", row(1));
        assert!(row(14) < 0.1, "bottom row {}", row(14));
    }

    #[test]
    fn json_round_trips_and_sanitizes() {
        for m in builtin_materials() {
            let back = SmartMaterial::from_json(m.to_json().as_bytes()).unwrap();
            assert_eq!(back.layers, m.layers);
            assert!(!back.builtin);
        }
        let hostile = br#"{"name":"x","layers":[{"name":"a","color":[1,2,3],
            "opacity":7,"roughness":-3,"blend":99,
            "terms":[{"source":"Edges","low":-1,"high":5}],
            "breakup":{"amount":4,"scale":0,"seed":1}}]}"#;
        let m = SmartMaterial::from_json(hostile).unwrap();
        let l = &m.layers[0];
        assert_eq!(l.opacity, 1.0);
        assert_eq!(l.roughness, 0.0);
        assert_eq!(l.blend, 0);
        assert_eq!((l.terms[0].low, l.terms[0].high), (0.0, 1.0));
        assert_eq!(l.breakup.amount, 1.0);
        assert_eq!(l.breakup.scale, 0.5);
        assert!(SmartMaterial::from_json(br#"{"name":"  ","layers":[]}"#).is_err());
        assert!(SmartMaterial::from_json(b"not json").is_err());
    }

    #[test]
    fn preset_file_names_stay_in_their_dir() {
        let dir = Path::new("presets");
        for name in ["../../etc/passwd", "a/b\\c", "..", "", "C:evil"] {
            let p = file_for(dir, name);
            assert_eq!(p.parent(), Some(dir), "{name:?} -> {p:?}");
            assert!(!p.file_name().unwrap().to_string_lossy().contains(".."));
        }
    }

    #[test]
    fn user_presets_save_load_and_delete() {
        let dir = std::env::temp_dir().join(format!("pixforge-smart-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        let mut m = builtin_materials().remove(0);
        m.name = "My Metal".to_string();
        save_user_material(&dir, &m).unwrap();
        std::fs::write(dir.join("broken.json"), b"{").unwrap();
        let loaded = load_user_materials(&dir);
        assert_eq!(loaded.len(), 1);
        assert_eq!(loaded[0].name, "My Metal");
        delete_user_material(&dir, "My Metal").unwrap();
        assert!(load_user_materials(&dir).is_empty());
        let _ = std::fs::remove_dir_all(&dir);
    }
}
