//! The material library: what a stroke paints when it paints a material
//! instead of a flat colour.
//!
//! A material is colour variation, roughness, metallic and a relief pattern
//! together. Painting one creates a *material layer*: its paint holds the
//! material's colours across the whole model, its relief map
//! ([`LayerPattern`]) makes it bumpy, and a mask (black at first) decides
//! where it shows. Brush strokes paint that mask, so the material can be
//! revealed, erased and repainted with any brush tip.
//!
//! The pattern is laid on the model in 3D (tri-planar: each texel takes
//! the pattern from the axis planes it faces, blended by its normal), so it
//! runs continuously across UV seams and keeps one size everywhere, however
//! the UVs are laid out.

use std::collections::HashMap;
use std::sync::{Arc, Mutex, OnceLock};

use glam::{Vec2, Vec3};

use crate::io::{Layer, LayerPattern, MaskFill, MeshData, TextureData};

/// One entry of the material library.
#[derive(Debug, Clone, Copy)]
pub struct Material {
    pub name: &'static str,
    pub category: &'static str,
    /// Procedural pattern (see `brushes::material_pattern`).
    pattern: &'static str,
    /// Colours at the pattern's low and high values.
    low: [u8; 3],
    high: [u8; 3],
    pub roughness: f32,
    pub metallic: f32,
    /// Relief depth as a fraction of the pattern's tile size (so the relief
    /// looks the same on a small or a large model; the layer's height is in
    /// world units), and how hard it bends the shading.
    pub height: f32,
    pub bump: f32,
    /// Pattern tile size as a fraction of the model's bounding diagonal.
    tile: f32,
}

#[allow(clippy::too_many_arguments)] // one row of the library table
const fn m(
    name: &'static str,
    category: &'static str,
    pattern: &'static str,
    low: [u8; 3],
    high: [u8; 3],
    roughness: f32,
    metallic: f32,
    height: f32,
    bump: f32,
    tile: f32,
) -> Material {
    Material {
        name,
        category,
        pattern,
        low,
        high,
        roughness,
        metallic,
        height,
        bump,
        tile,
    }
}

/// The built-in library, grouped by category.
pub const LIBRARY: &[Material] = &[
    m(
        "Steel",
        "Metal",
        "Brushed Metal",
        [118, 121, 126],
        [196, 199, 204],
        0.32,
        1.0,
        0.01,
        1.0,
        0.5,
    ),
    m(
        "Gold",
        "Metal",
        "Grain",
        [176, 128, 38],
        [236, 186, 84],
        0.25,
        1.0,
        0.005,
        1.0,
        0.3,
    ),
    m(
        "Hammered Copper",
        "Metal",
        "Hammered Metal",
        [128, 62, 36],
        [212, 122, 78],
        0.3,
        1.0,
        0.05,
        2.0,
        0.25,
    ),
    m(
        "Diamond Plate",
        "Metal",
        "Diamond Plate",
        [104, 106, 110],
        [184, 186, 190],
        0.38,
        1.0,
        0.08,
        3.0,
        0.12,
    ),
    m(
        "Rust",
        "Metal",
        "Rust",
        [74, 32, 16],
        [182, 92, 40],
        0.92,
        0.15,
        0.05,
        2.5,
        0.3,
    ),
    m(
        "Wood",
        "Natural",
        "Wood",
        [88, 52, 28],
        [170, 116, 66],
        0.6,
        0.0,
        0.03,
        1.5,
        0.35,
    ),
    m(
        "Marble",
        "Natural",
        "Marble",
        [150, 150, 148],
        [240, 238, 234],
        0.15,
        0.0,
        0.005,
        0.5,
        0.6,
    ),
    m(
        "Stone",
        "Natural",
        "Stone",
        [84, 82, 78],
        [164, 158, 150],
        0.85,
        0.0,
        0.06,
        2.5,
        0.35,
    ),
    m(
        "Concrete",
        "Natural",
        "Concrete",
        [108, 106, 102],
        [172, 170, 164],
        0.95,
        0.0,
        0.03,
        1.5,
        0.4,
    ),
    m(
        "Sand",
        "Natural",
        "Sand",
        [168, 140, 98],
        [226, 202, 154],
        0.95,
        0.0,
        0.03,
        1.5,
        0.25,
    ),
    m(
        "Dirt",
        "Natural",
        "Grunge",
        [52, 40, 28],
        [112, 90, 66],
        0.95,
        0.0,
        0.025,
        1.5,
        0.4,
    ),
    m(
        "Leather",
        "Fabric",
        "Pebbled Leather",
        [58, 34, 22],
        [122, 78, 50],
        0.55,
        0.0,
        0.04,
        1.5,
        0.2,
    ),
    m(
        "Denim",
        "Fabric",
        "Denim",
        [26, 44, 82],
        [88, 118, 166],
        0.85,
        0.0,
        0.03,
        1.5,
        0.08,
    ),
    m(
        "Canvas",
        "Fabric",
        "Canvas",
        [150, 136, 108],
        [212, 198, 168],
        0.9,
        0.0,
        0.035,
        1.5,
        0.1,
    ),
    m(
        "Linen",
        "Fabric",
        "Linen",
        [182, 172, 152],
        [236, 230, 216],
        0.85,
        0.0,
        0.025,
        1.2,
        0.07,
    ),
    m(
        "Burlap",
        "Fabric",
        "Burlap",
        [118, 90, 54],
        [190, 160, 112],
        0.92,
        0.0,
        0.05,
        2.0,
        0.12,
    ),
    m(
        "Corduroy",
        "Fabric",
        "Corduroy",
        [82, 60, 40],
        [150, 118, 86],
        0.85,
        0.0,
        0.045,
        2.0,
        0.12,
    ),
    m(
        "Velvet",
        "Fabric",
        "Velvet",
        [78, 14, 34],
        [156, 40, 72],
        0.7,
        0.0,
        0.015,
        1.0,
        0.3,
    ),
    m(
        "Silk",
        "Fabric",
        "Silk",
        [168, 158, 192],
        [234, 228, 244],
        0.3,
        0.0,
        0.008,
        0.8,
        0.3,
    ),
];

/// The library entry called `name`.
pub fn find(name: &str) -> Option<&'static Material> {
    LIBRARY.iter().find(|m| m.name == name)
}

/// Resolution of the cached pattern tiles.
const PATTERN_SIZE: u32 = 256;

impl Material {
    /// The material's pattern tile (cached; generated on first use).
    fn pattern(&self) -> Arc<TextureData> {
        static CACHE: OnceLock<Mutex<HashMap<&'static str, Arc<TextureData>>>> = OnceLock::new();
        let cache = CACHE.get_or_init(Default::default);
        if let Some(t) = cache
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .get(self.pattern)
        {
            return t.clone();
        }
        let tex = Arc::new(
            crate::brushes::material_pattern(self.pattern, PATTERN_SIZE).unwrap_or(TextureData {
                width: 1,
                height: 1,
                rgba: vec![255, 255, 255, 128],
            }),
        );
        cache
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .insert(self.pattern, tex.clone());
        tex
    }

    /// Colour at pattern value `v` (0..1).
    fn color(&self, v: f32) -> [u8; 3] {
        let v = v.clamp(0.0, 1.0);
        std::array::from_fn(|c| {
            (self.low[c] as f32 + (self.high[c] as f32 - self.low[c] as f32) * v).round() as u8
        })
    }

    /// A new material layer for `mesh`, `w`×`h` texels, with the pattern at
    /// `scale` times its default size. Hidden everywhere (black mask) until
    /// painted.
    pub fn bake_layer(&self, mesh: &MeshData, w: u32, h: u32, scale: f32) -> Layer {
        let (paint, relief) = self.bake_maps(mesh, w, h, scale);
        let mut layer = Layer::new(self.name, paint);
        layer.roughness = self.roughness;
        layer.metallic = self.metallic;
        layer.height = self.layer_height(mesh, scale);
        layer.bump_strength = self.bump;
        layer.add_mask(MaskFill::Hide);
        layer.pattern = Some(Arc::new(LayerPattern {
            material: self.name.to_string(),
            scale,
            height: relief,
        }));
        layer
    }

    /// The pattern's tile size in world units on `mesh`.
    fn tile_world(&self, mesh: &MeshData, scale: f32) -> f32 {
        let (lo, hi) = mesh.positions.iter().fold(
            (Vec3::splat(f32::MAX), Vec3::splat(f32::MIN)),
            |(lo, hi), p| (lo.min(*p), hi.max(*p)),
        );
        let diag = if lo.x <= hi.x {
            (hi - lo).length()
        } else {
            1.0
        };
        (diag.max(1e-6) * self.tile * scale.max(0.01)).max(1e-6)
    }

    /// The layer height (world units) giving this material's relief on `mesh`.
    fn layer_height(&self, mesh: &MeshData, scale: f32) -> f32 {
        (self.height * self.tile_world(mesh, scale)).clamp(0.0, 1.0)
    }

    /// Re-lays the pattern of an existing material layer at a new `scale`,
    /// keeping its mask and settings (the relief depth follows the pattern
    /// size, so a bigger pattern isn't flatter).
    pub fn rebake(&self, mesh: &MeshData, layer: &mut Layer, scale: f32) {
        let old_scale = layer.pattern.as_ref().map_or(scale, |p| p.scale);
        if old_scale > 0.0 {
            layer.height = (layer.height * scale / old_scale).clamp(-1.0, 1.0);
        }
        let (w, h) = (layer.texture.width, layer.texture.height);
        let (paint, relief) = self.bake_maps(mesh, w, h, scale);
        layer.texture = paint;
        layer.pattern = Some(Arc::new(LayerPattern {
            material: self.name.to_string(),
            scale,
            height: relief,
        }));
    }

    /// The paint (pattern colours, opaque) and relief (pattern in alpha)
    /// atlases, tri-planar projected over the mesh.
    fn bake_maps(&self, mesh: &MeshData, w: u32, h: u32, scale: f32) -> (TextureData, TextureData) {
        let n = (w as usize) * (h as usize);
        let mut value = vec![f32::NAN; n];
        let pattern = self.pattern();
        let tile = self.tile_world(mesh, scale);

        for t in mesh.indices.chunks_exact(3) {
            let ix = [t[0] as usize, t[1] as usize, t[2] as usize];
            if ix
                .iter()
                .any(|&i| i >= mesh.positions.len() || i >= mesh.uvs.len())
            {
                continue;
            }
            let uv = ix.map(|i| Vec2::new(mesh.uvs[i].0 * w as f32, mesh.uvs[i].1 * h as f32));
            let p = ix.map(|i| mesh.positions[i]);
            let face_n = (p[1] - p[0]).cross(p[2] - p[0]).normalize_or_zero();
            let nrm = ix.map(|i| mesh.normals.get(i).copied().unwrap_or(face_n));
            let d = (uv[1] - uv[0]).perp_dot(uv[2] - uv[0]);
            if d.abs() < 1e-9 || !d.is_finite() {
                continue;
            }
            let lo = uv[0].min(uv[1]).min(uv[2]);
            let hi = uv[0].max(uv[1]).max(uv[2]);
            let x0 = (lo.x - 0.5).floor().max(0.0) as u32;
            let y0 = (lo.y - 0.5).floor().max(0.0) as u32;
            let x1 = ((hi.x - 0.5).ceil().max(0.0) as u32).min(w.saturating_sub(1));
            let y1 = ((hi.y - 0.5).ceil().max(0.0) as u32).min(h.saturating_sub(1));
            for y in y0..=y1 {
                for x in x0..=x1 {
                    let c = Vec2::new(x as f32 + 0.5, y as f32 + 0.5);
                    let b1 = (c - uv[0]).perp_dot(uv[2] - uv[0]) / d;
                    let b2 = (uv[1] - uv[0]).perp_dot(c - uv[0]) / d;
                    let b0 = 1.0 - b1 - b2;
                    const E: f32 = -1e-3;
                    if b0 < E || b1 < E || b2 < E {
                        continue;
                    }
                    let pos = p[0] * b0 + p[1] * b1 + p[2] * b2;
                    let nor = (nrm[0] * b0 + nrm[1] * b1 + nrm[2] * b2).normalize_or(face_n);
                    value[y as usize * w as usize + x as usize] =
                        triplanar(&pattern, pos / tile, nor);
                }
            }
        }

        // Grow each island outward a few texels, so filtering and the bump
        // gradient at an island's edge (a UV seam) read the island's own
        // values instead of a step to an unrelated one.
        let (wi, hi_) = (w as usize, h as usize);
        for _ in 0..8 {
            let prev = value.clone();
            let mut grew = false;
            for y in 0..hi_ {
                for x in 0..wi {
                    if prev[y * wi + x].is_finite() {
                        continue;
                    }
                    let (mut sum, mut cnt) = (0.0f32, 0u32);
                    for (dx, dy) in [
                        (-1i32, 0i32),
                        (1, 0),
                        (0, -1),
                        (0, 1),
                        (-1, -1),
                        (1, -1),
                        (-1, 1),
                        (1, 1),
                    ] {
                        let (nx, ny) = (x as i32 + dx, y as i32 + dy);
                        if nx < 0 || ny < 0 || nx >= wi as i32 || ny >= hi_ as i32 {
                            continue;
                        }
                        let v = prev[ny as usize * wi + nx as usize];
                        if v.is_finite() {
                            sum += v;
                            cnt += 1;
                        }
                    }
                    if cnt > 0 {
                        value[y * wi + x] = sum / cnt as f32;
                        grew = true;
                    }
                }
            }
            if !grew {
                break;
            }
        }
        // Whatever is still empty (far from any island) takes the average.
        let (sum, cnt) = value
            .iter()
            .filter(|v| v.is_finite())
            .fold((0.0f32, 0u32), |(s, c), v| (s + v, c + 1));
        let mean = if cnt > 0 { sum / cnt as f32 } else { 0.5 };
        let mut paint = Vec::with_capacity(n * 4);
        let mut relief = Vec::with_capacity(n * 4);
        for v in value {
            let v = if v.is_finite() { v } else { mean };
            let [r, g, b] = self.color(v);
            paint.extend_from_slice(&[r, g, b, 255]);
            // Relief centred on the pattern's mean: the material carves as
            // much as it raises, so a stroke doesn't become a raised (or
            // sunken) plateau with a bevel catching the light all round it.
            let r = (v - mean + 0.5).clamp(0.0, 1.0);
            relief.extend_from_slice(&[255, 255, 255, (r * 255.0).round() as u8]);
        }
        (
            TextureData {
                width: w,
                height: h,
                rgba: paint,
            },
            TextureData {
                width: w,
                height: h,
                rgba: relief,
            },
        )
    }

    /// A `size`×`size` RGBA preview: a lit ball wearing the material.
    pub fn preview(&self, size: u32) -> Vec<u8> {
        let pattern = self.pattern();
        let s = size as f32;
        let light = Vec3::new(-0.45, 0.6, 0.66).normalize();
        let view = Vec3::Z;
        let half = (light + view).normalize();
        // The ball shows about two pattern tiles across, whatever the tile.
        let tile = 1.0;
        let mut out = vec![0u8; (size * size * 4) as usize];
        for y in 0..size {
            for x in 0..size {
                let nx = (x as f32 + 0.5) / s * 2.0 - 1.0;
                let ny = 1.0 - (y as f32 + 0.5) / s * 2.0;
                let r2 = nx * nx + ny * ny;
                let cover = ((1.0 - r2.sqrt()) * s * 0.5).clamp(0.0, 1.0);
                if cover <= 0.0 {
                    continue;
                }
                let mut n = Vec3::new(nx, ny, (1.0 - r2).max(0.0).sqrt());
                let v = triplanar(&pattern, n / tile, n);
                // Bump: bend the normal down the relief's slope.
                let e = 0.02;
                let vx = triplanar(&pattern, (n + Vec3::X * e) / tile, n);
                let vy = triplanar(&pattern, (n + Vec3::Y * e) / tile, n);
                let k = self.height * self.bump * 0.6 / e;
                n = (n - Vec3::new(vx - v, vy - v, 0.0) * k).normalize();
                let base = self.color(v).map(|c| (c as f32 / 255.0).powf(2.2));
                let base = Vec3::from_array(base);
                let diffuse = n.dot(light).max(0.0) * (1.0 - self.metallic) + 0.18;
                let shine = 2.0 / (self.roughness * self.roughness).max(0.02);
                let spec = n.dot(half).max(0.0).powf(shine) * (1.2 - self.roughness);
                let spec_col = Vec3::splat(0.04).lerp(base, self.metallic);
                let env = if self.metallic > 0.0 {
                    base * 0.35 * self.metallic
                } else {
                    Vec3::ZERO
                };
                let c = base * diffuse + spec_col * spec * 3.0 + env;
                let i = ((y * size + x) * 4) as usize;
                for (k, ch) in c.to_array().into_iter().enumerate() {
                    out[i + k] = (ch.max(0.0).powf(1.0 / 2.2).min(1.0) * 255.0) as u8;
                }
                out[i + 3] = (cover * 255.0) as u8;
            }
        }
        out
    }
}

/// The pattern value at world point `p` (in tile units) on a surface facing
/// `n`: the three axis-plane projections blended by how squarely the surface
/// faces each axis.
fn triplanar(pattern: &TextureData, p: Vec3, n: Vec3) -> f32 {
    let w = n.abs().powf(4.0);
    let w = w / (w.x + w.y + w.z).max(1e-6);
    let mut v = 0.0;
    if w.x > 0.01 {
        v += w.x * sample(pattern, p.z, p.y);
    }
    if w.y > 0.01 {
        v += w.y * sample(pattern, p.x, p.z);
    }
    if w.z > 0.01 {
        v += w.z * sample(pattern, p.x, p.y);
    }
    v / (w.x * (w.x > 0.01) as u8 as f32
        + w.y * (w.y > 0.01) as u8 as f32
        + w.z * (w.z > 0.01) as u8 as f32)
        .max(1e-6)
}

/// Bilinear, wrapping read of the pattern's alpha at tile coordinates.
fn sample(t: &TextureData, u: f32, v: f32) -> f32 {
    let (w, h) = (t.width as i64, t.height as i64);
    if w == 0 || h == 0 {
        return 0.5;
    }
    let x = u.rem_euclid(1.0) * w as f32 - 0.5;
    let y = v.rem_euclid(1.0) * h as f32 - 0.5;
    let (x0, y0) = (x.floor(), y.floor());
    let (fx, fy) = (x - x0, y - y0);
    let at = |xi: i64, yi: i64| -> f32 {
        let i = (yi.rem_euclid(h) * w + xi.rem_euclid(w)) as usize * 4 + 3;
        t.rgba.get(i).copied().unwrap_or(128) as f32 / 255.0
    };
    let (x0, y0) = (x0 as i64, y0 as i64);
    let top = at(x0, y0) * (1.0 - fx) + at(x0 + 1, y0) * fx;
    let bot = at(x0, y0 + 1) * (1.0 - fx) + at(x0 + 1, y0 + 1) * fx;
    top * (1.0 - fy) + bot * fy
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn every_material_has_a_pattern() {
        for m in LIBRARY {
            assert!(
                crate::brushes::material_pattern(m.pattern, 16).is_some(),
                "{}: unknown pattern {:?}",
                m.name,
                m.pattern
            );
        }
    }

    #[test]
    fn a_material_layer_starts_hidden_and_varies_across_the_model() {
        let mut mesh = MeshData::uv_sphere(1.0, 16, 24);
        mesh.layers.push(Layer::blank("Base", 64, 64, [255; 4]));
        let wood = find("Wood").unwrap();
        let layer = wood.bake_layer(&mesh, 64, 64, 1.0);
        assert_eq!(layer.name, "Wood");
        assert!(layer
            .mask
            .as_ref()
            .unwrap()
            .rgba
            .chunks_exact(4)
            .all(|p| p[3] == 0));
        let relief = &layer.pattern.as_ref().unwrap().height;
        let (lo, hi) = relief
            .rgba
            .chunks_exact(4)
            .fold((255u8, 0u8), |(lo, hi), p| (lo.min(p[3]), hi.max(p[3])));
        assert!(hi - lo > 60, "the pattern varies ({lo}..{hi})");
        assert!(layer.texture.rgba.chunks_exact(4).all(|p| p[3] == 255));
        let mean = relief
            .rgba
            .chunks_exact(4)
            .map(|p| p[3] as f32)
            .sum::<f32>()
            / (relief.rgba.len() / 4) as f32;
        assert!((mean - 127.5).abs() < 6.0, "relief is centred ({mean})");
        assert!(layer.height > 0.0 && layer.height < 0.1, "{}", layer.height);
    }

    #[test]
    fn the_pattern_is_continuous_across_a_uv_seam() {
        // Tri-planar projection reads the pattern by world position, so two
        // texels at the same point on either side of the sphere's UV seam
        // get the same value.
        let mut mesh = MeshData::uv_sphere(1.0, 16, 24);
        mesh.layers.push(Layer::blank("Base", 128, 128, [255; 4]));
        let layer = find("Stone").unwrap().bake_layer(&mesh, 128, 128, 1.0);
        let relief = &layer.pattern.as_ref().unwrap().height;
        let a = |x: u32, y: u32| relief.rgba[((y * 128 + x) * 4 + 3) as usize] as i32;
        let mut worst = 0;
        for y in 40..88 {
            worst = worst.max((a(0, y) - a(127, y)).abs());
        }
        assert!(worst < 40, "seam jump {worst}");
    }

    #[test]
    fn previews_are_opaque_balls() {
        let px = find("Rust").unwrap().preview(32);
        let at = |x: usize, y: usize| px[(y * 32 + x) * 4 + 3];
        assert_eq!(at(16, 16), 255);
        assert_eq!(at(0, 0), 0);
    }
}
