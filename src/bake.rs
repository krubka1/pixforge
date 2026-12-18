//! Mesh bakers: per-texel maps derived from the geometry alone, which the
//! smart-material mask generators read (see `smart`).
//!
//! Every map is baked in UV space at its own resolution (independent of the
//! paint atlas) and sampled bilinearly when a mask is generated, so one bake
//! serves any atlas size. Triangles are rasterized into the bake grid first;
//! each covered texel then gets its world position and normals from its
//! triangle's barycentrics, and the ray-traced maps cast from there through a
//! triangle BVH. Uncovered texels within a few texels of an island take the
//! values of their nearest covered neighbour (edge padding), so bilinear
//! sampling and mipmaps don't pull in the empty background at UV seams.
//!
//! Baking is CPU work that takes seconds on a dense mesh, so the app runs it
//! on a background thread with a `BakeProgress` it polls each frame.

use std::sync::atomic::{AtomicBool, AtomicU32, Ordering};

use glam::{Vec2, Vec3};
use rayon::prelude::*;

use crate::io::MeshData;
use crate::paint::TriangleBvh;

/// No covered texel supplies this one's values.
const NONE: u32 = u32::MAX;

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BakeSettings {
    /// Bake grid size (square), independent of the paint atlas.
    pub resolution: u32,
    /// Ambient-occlusion rays per texel; thickness uses half as many.
    pub ao_rays: u32,
    /// How far an occluder still counts, as a fraction of the model's
    /// bounding-box diagonal.
    pub ao_distance: f32,
    /// Width of the band the curvature map sees around each texel, as a
    /// fraction of the bounding-box diagonal: wider bands give softer,
    /// broader edge and cavity masks.
    pub edge_width: f32,
}

impl Default for BakeSettings {
    fn default() -> Self {
        Self {
            resolution: 1024,
            ao_rays: 32,
            ao_distance: 0.15,
            edge_width: 0.015,
        }
    }
}

/// The geometry a bake reads, cloned out of the mesh so the bake can run on a
/// worker thread while the user keeps painting (painting never changes it).
#[derive(Clone)]
pub struct BakeGeometry {
    positions: Vec<Vec3>,
    normals: Vec<Vec3>,
    uvs: Vec<(f32, f32)>,
    indices: Vec<u32>,
}

impl BakeGeometry {
    pub fn of(mesh: &MeshData) -> Self {
        Self {
            positions: mesh.positions.clone(),
            normals: mesh.normals.clone(),
            uvs: mesh.uvs.clone(),
            indices: mesh.indices.clone(),
        }
    }
}

/// Shared between a running bake and the UI: rows finished out of the total,
/// and a cancel flag the bake checks between rows.
#[derive(Default)]
pub struct BakeProgress {
    done: AtomicU32,
    total: AtomicU32,
    cancel: AtomicBool,
}

impl BakeProgress {
    /// 0..=1, or 0 before the bake has sized its work.
    pub fn fraction(&self) -> f32 {
        let total = self.total.load(Ordering::Relaxed);
        if total == 0 {
            return 0.0;
        }
        self.done.load(Ordering::Relaxed) as f32 / total as f32
    }

    pub fn cancel(&self) {
        self.cancel.store(true, Ordering::Relaxed);
    }

    fn cancelled(&self) -> bool {
        self.cancel.load(Ordering::Relaxed)
    }

    fn tick(&self) {
        self.done.fetch_add(1, Ordering::Relaxed);
    }
}

/// Which baked map a preview shows.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BakedMap {
    Ao,
    Curvature,
    Thickness,
    Normal,
    Position,
}

impl BakedMap {
    pub const ALL: [BakedMap; 5] = [
        BakedMap::Ao,
        BakedMap::Curvature,
        BakedMap::Thickness,
        BakedMap::Normal,
        BakedMap::Position,
    ];

    pub fn name(self) -> &'static str {
        match self {
            BakedMap::Ao => "Ambient occlusion",
            BakedMap::Curvature => "Curvature",
            BakedMap::Thickness => "Thickness",
            BakedMap::Normal => "World normal",
            BakedMap::Position => "Position",
        }
    }
}

/// The values the mask generators read at one point of the surface, all
/// 0..=1 except `curvature` (-1 concave .. 1 convex) and `normal`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Sample {
    /// Fraction of the hemisphere open to the sky (1 = unoccluded).
    pub ao: f32,
    pub curvature: f32,
    /// Mean inward ray length over the thickness range (1 = thick or open).
    pub thickness: f32,
    /// Smooth world-space normal.
    pub normal: Vec3,
    /// World position over the bounding box, scaled by its longest side so
    /// distances stay isotropic (each axis spans at most 0..=1).
    pub position: Vec3,
}

pub struct BakedMaps {
    pub width: u32,
    pub height: u32,
    pub settings: BakeSettings,
    /// Texel holds data: covered by a triangle or inside the edge padding.
    filled: Vec<bool>,
    ao: Vec<u8>,
    /// 128 = flat, 255 = fully convex, 0 = fully concave.
    curvature: Vec<u8>,
    thickness: Vec<u8>,
    /// Smooth normal, each component (n + 1) / 2.
    normal: Vec<[u8; 3]>,
    position: Vec<[u16; 3]>,
}

impl BakedMaps {
    /// Bilinear sample at `uv` (0,0 = top-left, rows follow v unflipped like
    /// the paint atlas). Only texels holding data are blended; `None` where
    /// none of the four does (off every island).
    pub fn sample(&self, uv: (f32, f32)) -> Option<Sample> {
        let (w, h) = (self.width as i64, self.height as i64);
        let fx = uv.0 * w as f32 - 0.5;
        let fy = uv.1 * h as f32 - 0.5;
        let (x0, y0) = (fx.floor() as i64, fy.floor() as i64);
        let (tx, ty) = (fx - x0 as f32, fy - y0 as f32);
        let mut acc = [0.0f32; 9];
        let mut wsum = 0.0;
        for (dx, dy, wt) in [
            (0, 0, (1.0 - tx) * (1.0 - ty)),
            (1, 0, tx * (1.0 - ty)),
            (0, 1, (1.0 - tx) * ty),
            (1, 1, tx * ty),
        ] {
            let (x, y) = ((x0 + dx).clamp(0, w - 1), (y0 + dy).clamp(0, h - 1));
            let i = (y * w + x) as usize;
            if !self.filled[i] || wt <= 0.0 {
                continue;
            }
            let n = self.normal[i];
            let p = self.position[i];
            let vals = [
                self.ao[i] as f32 / 255.0,
                self.curvature[i] as f32,
                self.thickness[i] as f32 / 255.0,
                n[0] as f32,
                n[1] as f32,
                n[2] as f32,
                p[0] as f32,
                p[1] as f32,
                p[2] as f32,
            ];
            for (a, v) in acc.iter_mut().zip(vals) {
                *a += v * wt;
            }
            wsum += wt;
        }
        if wsum <= 0.0 {
            return None;
        }
        let a = acc.map(|v| v / wsum);
        let normal = Vec3::new(a[3], a[4], a[5]) / 127.5 - Vec3::ONE;
        Some(Sample {
            ao: a[0],
            curvature: ((a[1] - 128.0) / 127.0).clamp(-1.0, 1.0),
            thickness: a[2],
            normal: normal.normalize_or_zero(),
            position: Vec3::new(a[6], a[7], a[8]) / 65535.0,
        })
    }

    /// One map as an RGBA image for the panel preview. Texels with no data
    /// are transparent.
    pub fn preview_rgba(&self, map: BakedMap) -> Vec<u8> {
        let mut out = vec![0u8; self.filled.len() * 4];
        for (i, px) in out.chunks_exact_mut(4).enumerate() {
            if !self.filled[i] {
                continue;
            }
            let rgb = match map {
                BakedMap::Ao => [self.ao[i]; 3],
                BakedMap::Curvature => [self.curvature[i]; 3],
                BakedMap::Thickness => [self.thickness[i]; 3],
                BakedMap::Normal => self.normal[i],
                BakedMap::Position => self.position[i].map(|c| (c >> 8) as u8),
            };
            px[..3].copy_from_slice(&rgb);
            px[3] = 255;
        }
        out
    }
}

/// Bakes every map. Returns `None` if the mesh has nothing to bake or the bake
/// was cancelled through `progress`.
pub fn bake(
    geom: &BakeGeometry,
    settings: BakeSettings,
    progress: &BakeProgress,
) -> Option<BakedMaps> {
    let res = settings.resolution.clamp(16, 4096);
    let (w, h) = (res, res);
    let n_tris = geom.indices.len() / 3;
    if n_tris == 0 || geom.positions.is_empty() {
        return None;
    }
    // Three per-row passes: surface + curvature, ambient occlusion, thickness.
    progress.total.store(h * 3, Ordering::Relaxed);

    let (bb_min, bb_max) = geom.positions.iter().fold(
        (Vec3::splat(f32::INFINITY), Vec3::splat(f32::NEG_INFINITY)),
        |(lo, hi), p| (lo.min(*p), hi.max(*p)),
    );
    let diag = (bb_max - bb_min).length().max(1e-6);
    let extent = (bb_max - bb_min).max_element().max(1e-6);
    let eps = diag * 1e-4;

    let raster = rasterize(geom, w, h);
    let bvh = TriangleBvh::new(&geom.positions, &geom.indices);
    let face_normals: Vec<Vec3> = geom
        .indices
        .chunks_exact(3)
        .map(|t| {
            let [a, b, c] = [t[0], t[1], t[2]].map(|i| geom.positions[i as usize]);
            (b - a).cross(c - a).normalize_or_zero()
        })
        .collect();
    let face_areas: Vec<f32> = geom
        .indices
        .chunks_exact(3)
        .map(|t| {
            let [a, b, c] = [t[0], t[1], t[2]].map(|i| geom.positions[i as usize]);
            (b - a).cross(c - a).length() * 0.5
        })
        .collect();

    let texels = (w * h) as usize;
    let row = w as usize;

    // Surface pass: position, normals and curvature for every covered texel.
    let mut surf: Vec<Option<Surface>> = vec![None; texels];
    let edge_r = (settings.edge_width * diag).max(eps * 10.0);
    surf.par_chunks_mut(row)
        .enumerate()
        .for_each_init(Vec::new, |cands, (y, out)| {
            if progress.cancelled() {
                return;
            }
            for (x, s) in out.iter_mut().enumerate() {
                let i = y * row + x;
                let Some((tri, bary)) = raster[i] else {
                    continue;
                };
                *s = Some(surface_at(geom, &face_normals, tri, bary));
                if let Some(s) = s.as_mut() {
                    s.curvature =
                        curvature_at(geom, &bvh, &face_normals, &face_areas, s, edge_r, cands);
                }
            }
            progress.tick();
        });
    if progress.cancelled() {
        return None;
    }

    // Ambient occlusion: cosine-weighted hemisphere rays, any hit within range.
    let ao_n = settings.ao_rays.clamp(1, 1024);
    let ao_max = (settings.ao_distance * diag).max(eps * 10.0);
    let mut ao = vec![255u8; texels];
    ao.par_chunks_mut(row)
        .enumerate()
        .for_each_init(Vec::new, |stack, (y, out)| {
            if progress.cancelled() {
                return;
            }
            for (x, v) in out.iter_mut().enumerate() {
                let i = y * row + x;
                let Some(s) = &surf[i] else {
                    continue;
                };
                let origin = s.position + s.geo_normal * eps;
                let mut open = 0u32;
                for k in 0..ao_n {
                    let dir = hemisphere_dir(s.normal, s.geo_normal, k, ao_n, i as u32);
                    let hit = bvh.raycast(
                        &geom.positions,
                        &geom.indices,
                        origin,
                        dir,
                        eps,
                        ao_max,
                        true,
                        stack,
                    );
                    if hit.is_none() {
                        open += 1;
                    }
                }
                *v = (open as f32 / ao_n as f32 * 255.0).round() as u8;
            }
            progress.tick();
        });
    if progress.cancelled() {
        return None;
    }

    // Thickness: nearest hit along rays into the surface, capped at half the
    // model's size; rays leaving an open mesh count as fully thick.
    let th_n = (ao_n / 2).max(4);
    let th_max = diag * 0.5;
    let mut thickness = vec![255u8; texels];
    thickness
        .par_chunks_mut(row)
        .enumerate()
        .for_each_init(Vec::new, |stack, (y, out)| {
            if progress.cancelled() {
                return;
            }
            for (x, v) in out.iter_mut().enumerate() {
                let i = y * row + x;
                let Some(s) = &surf[i] else {
                    continue;
                };
                let origin = s.position - s.geo_normal * eps;
                let mut sum = 0.0;
                for k in 0..th_n {
                    let dir = hemisphere_dir(-s.geo_normal, -s.geo_normal, k, th_n, i as u32);
                    let t = bvh
                        .raycast(
                            &geom.positions,
                            &geom.indices,
                            origin,
                            dir,
                            eps,
                            th_max,
                            false,
                            stack,
                        )
                        .unwrap_or(th_max);
                    sum += t / th_max;
                }
                *v = (sum / th_n as f32 * 255.0).round().clamp(0.0, 255.0) as u8;
            }
            progress.tick();
        });
    if progress.cancelled() {
        return None;
    }

    // Pack, then pad: each empty texel near an island copies the values of
    // its nearest covered texel.
    let mut maps = BakedMaps {
        width: w,
        height: h,
        settings,
        filled: surf.iter().map(Option::is_some).collect(),
        ao,
        curvature: vec![128; texels],
        thickness,
        normal: vec![[128, 128, 255]; texels],
        position: vec![[0; 3]; texels],
    };
    for (i, s) in surf.iter().enumerate() {
        let Some(s) = s else { continue };
        maps.curvature[i] = (128.0 + s.curvature.clamp(-1.0, 1.0) * 127.0).round() as u8;
        maps.normal[i] = s
            .normal
            .to_array()
            .map(|c| ((c * 0.5 + 0.5) * 255.0).round() as u8);
        let p = (s.position - bb_min) / extent;
        maps.position[i] = p
            .to_array()
            .map(|c| (c.clamp(0.0, 1.0) * 65535.0).round() as u16);
    }
    pad(&mut maps, (res / 128).max(4));
    Some(maps)
}

#[derive(Clone, Copy)]
struct Surface {
    position: Vec3,
    /// Interpolated vertex normal (falls back to the face normal).
    normal: Vec3,
    /// Face normal of the texel's triangle, oriented to agree with `normal`.
    geo_normal: Vec3,
    triangle: usize,
    curvature: f32,
}

/// Rasterizes every triangle into a `w`x`h` grid at texel centers, recording
/// the covering triangle and its barycentrics. Overlapping (mirrored or
/// stacked) UVs keep the last triangle drawn, as the paint atlas would.
fn rasterize(geom: &BakeGeometry, w: u32, h: u32) -> Vec<Option<(usize, [f32; 3])>> {
    let mut out = vec![None; (w * h) as usize];
    for (tri, t) in geom.indices.chunks_exact(3).enumerate() {
        let [a, b, c] = [t[0], t[1], t[2]].map(|i| {
            let uv = geom.uvs.get(i as usize).copied().unwrap_or((0.0, 0.0));
            Vec2::new(uv.0 * w as f32, uv.1 * h as f32)
        });
        let area = (b - a).perp_dot(c - a);
        if !area.is_finite() || area.abs() < 1e-12 {
            continue;
        }
        let x0 = a.x.min(b.x).min(c.x).floor().max(0.0) as u32;
        let y0 = a.y.min(b.y).min(c.y).floor().max(0.0) as u32;
        let x1 = (a.x.max(b.x).max(c.x).ceil().max(0.0) as u32).min(w);
        let y1 = (a.y.max(b.y).max(c.y).ceil().max(0.0) as u32).min(h);
        for y in y0..y1 {
            for x in x0..x1 {
                let p = Vec2::new(x as f32 + 0.5, y as f32 + 0.5);
                let w0 = (b - p).perp_dot(c - p) / area;
                let w1 = (c - p).perp_dot(a - p) / area;
                let w2 = 1.0 - w0 - w1;
                if w0 >= 0.0 && w1 >= 0.0 && w2 >= 0.0 {
                    out[(y * w + x) as usize] = Some((tri, [w0, w1, w2]));
                }
            }
        }
    }
    out
}

fn surface_at(geom: &BakeGeometry, face_normals: &[Vec3], tri: usize, bary: [f32; 3]) -> Surface {
    let idx = [0, 1, 2].map(|k| geom.indices[tri * 3 + k] as usize);
    let position = idx
        .iter()
        .zip(bary)
        .map(|(&i, b)| geom.positions[i] * b)
        .sum::<Vec3>();
    let face = face_normals[tri];
    let smooth = idx
        .iter()
        .zip(bary)
        .map(|(&i, b)| geom.normals.get(i).copied().unwrap_or(Vec3::ZERO) * b)
        .sum::<Vec3>()
        .normalize_or_zero();
    let normal = if smooth == Vec3::ZERO { face } else { smooth };
    // Winding can disagree with the authored normals (mirrored parts); the
    // shading normal decides which side is outside.
    let geo_normal = if face.dot(normal) < 0.0 { -face } else { face };
    Surface {
        position,
        normal,
        geo_normal,
        triangle: tri,
        curvature: 0.0,
    }
}

/// Signed convexity of the surface within `radius` of `s`: the area- and
/// distance-weighted mean, over nearby triangles, of how far each one's normal
/// leans away from (convex, > 0) or towards (concave, < 0) the texel along
/// the direction to it. Coplanar neighbours contribute zero but still count
/// towards the weight, so a texel reads ~0.5 right at a 90° edge and fades to
/// 0 at `radius` from it — an edge band rather than a per-vertex value
/// smeared across a whole face, which is what wear and dirt masks want on
/// low-poly hard-surface models.
fn curvature_at(
    geom: &BakeGeometry,
    bvh: &TriangleBvh,
    face_normals: &[Vec3],
    face_areas: &[f32],
    s: &Surface,
    radius: f32,
    cands: &mut Vec<u32>,
) -> f32 {
    cands.clear();
    bvh.query(s.position, radius, cands);
    let n0 = s.geo_normal;
    let disc = std::f32::consts::PI * radius * radius;
    let (mut sum, mut wsum) = (0.0f32, 0.0f32);
    for &t in cands.iter() {
        let t = t as usize;
        let [a, b, c] = [0, 1, 2].map(|k| geom.positions[geom.indices[t * 3 + k] as usize]);
        let q = closest_point_on_triangle(s.position, a, b, c);
        let d = q - s.position;
        let dist = d.length();
        if dist > radius {
            continue;
        }
        let w = face_areas[t].min(disc) * (1.0 - dist / radius).powi(2);
        if w <= 0.0 {
            continue;
        }
        let nf = face_normals[t];
        if t == s.triangle {
            wsum += w;
            continue;
        }
        if nf == Vec3::ZERO {
            continue;
        }
        // The far wall of a thin part, reached through it rather than across
        // an edge: it faces away and lies behind the texel.
        if nf.dot(n0) < -0.5 && d.dot(n0) < -0.5 * dist {
            continue;
        }
        // At (or within float noise of) a shared edge the direction is
        // undefined; aim at the neighbour's centroid within the texel's plane.
        let dir = if dist > radius * 1e-3 {
            d / dist
        } else {
            let to_c = (a + b + c) / 3.0 - s.position;
            (to_c - n0 * to_c.dot(n0)).normalize_or_zero()
        };
        if dir == Vec3::ZERO {
            wsum += w;
            continue;
        }
        sum += w * (nf - n0).dot(dir);
        wsum += w;
    }
    if wsum > 0.0 {
        (sum / wsum).clamp(-1.0, 1.0)
    } else {
        0.0
    }
}

/// Closest point to `p` on triangle `abc` (Ericson, Real-Time Collision
/// Detection §5.1.5).
fn closest_point_on_triangle(p: Vec3, a: Vec3, b: Vec3, c: Vec3) -> Vec3 {
    let (ab, ac, ap) = (b - a, c - a, p - a);
    let (d1, d2) = (ab.dot(ap), ac.dot(ap));
    if d1 <= 0.0 && d2 <= 0.0 {
        return a;
    }
    let bp = p - b;
    let (d3, d4) = (ab.dot(bp), ac.dot(bp));
    if d3 >= 0.0 && d4 <= d3 {
        return b;
    }
    let vc = d1 * d4 - d3 * d2;
    if vc <= 0.0 && d1 >= 0.0 && d3 <= 0.0 {
        return a + ab * (d1 / (d1 - d3));
    }
    let cp = p - c;
    let (d5, d6) = (ab.dot(cp), ac.dot(cp));
    if d6 >= 0.0 && d5 <= d6 {
        return c;
    }
    let vb = d5 * d2 - d1 * d6;
    if vb <= 0.0 && d2 >= 0.0 && d6 <= 0.0 {
        return a + ac * (d2 / (d2 - d6));
    }
    let va = d3 * d6 - d5 * d4;
    if va <= 0.0 && (d4 - d3) >= 0.0 && (d5 - d6) >= 0.0 {
        return b + (c - b) * ((d4 - d3) / ((d4 - d3) + (d5 - d6)));
    }
    let denom = 1.0 / (va + vb + vc);
    a + ab * (vb * denom) + ac * (vc * denom)
}

/// The `k`-th of `n` cosine-weighted directions about `normal`: a Hammersley
/// point set, rotated per texel by a hash of `seed` so neighbouring texels
/// don't share one sampling pattern (which would band). Deterministic, so a
/// rebake of the same mesh is identical. Directions below the face plane
/// (`geo_normal`) are mirrored above it rather than tunnelling into the mesh.
fn hemisphere_dir(normal: Vec3, geo_normal: Vec3, k: u32, n: u32, seed: u32) -> Vec3 {
    let h = hash(seed);
    let u = (k as f32 + 0.5) / n as f32;
    let v = (k.reverse_bits() as f32 / 4_294_967_296.0 + (h & 0xffff) as f32 / 65536.0).fract();
    let r = u.sqrt();
    let phi = v * std::f32::consts::TAU;
    let (t, b) = normal.any_orthonormal_pair();
    let mut dir = (t * (r * phi.cos()) + b * (r * phi.sin()) + normal * (1.0 - u).max(0.0).sqrt())
        .normalize_or_zero();
    let below = dir.dot(geo_normal);
    if below < 0.0 {
        dir -= geo_normal * (2.0 * below);
    }
    dir
}

pub(crate) fn hash(mut x: u32) -> u32 {
    x ^= x >> 16;
    x = x.wrapping_mul(0x7feb_352d);
    x ^= x >> 15;
    x = x.wrapping_mul(0x846c_a68b);
    x ^ (x >> 16)
}

/// Grows the filled region `passes` texels outward, each new texel copying
/// one filled 8-neighbour (the first found, so islands never blend into each
/// other's padding).
fn pad(maps: &mut BakedMaps, passes: u32) {
    let (w, h) = (maps.width as i64, maps.height as i64);
    let mut src: Vec<u32> = (0..maps.filled.len() as u32)
        .map(|i| if maps.filled[i as usize] { i } else { NONE })
        .collect();
    for _ in 0..passes {
        let prev = src.clone();
        let mut grew = false;
        for y in 0..h {
            for x in 0..w {
                let i = (y * w + x) as usize;
                if prev[i] != NONE {
                    continue;
                }
                'n: for (dx, dy) in [
                    (-1, 0),
                    (1, 0),
                    (0, -1),
                    (0, 1),
                    (-1, -1),
                    (1, -1),
                    (-1, 1),
                    (1, 1),
                ] {
                    let (nx, ny) = (x + dx, y + dy);
                    if nx < 0 || ny < 0 || nx >= w || ny >= h {
                        continue;
                    }
                    let s = prev[(ny * w + nx) as usize];
                    if s != NONE {
                        src[i] = s;
                        grew = true;
                        break 'n;
                    }
                }
            }
        }
        if !grew {
            break;
        }
    }
    for (i, &s) in src.iter().enumerate() {
        if s == NONE || maps.filled[i] {
            continue;
        }
        let s = s as usize;
        maps.ao[i] = maps.ao[s];
        maps.curvature[i] = maps.curvature[s];
        maps.thickness[i] = maps.thickness[s];
        maps.normal[i] = maps.normal[s];
        maps.position[i] = maps.position[s];
    }
    for (f, &s) in maps.filled.iter_mut().zip(&src) {
        *f = s != NONE;
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::io::{Layer, TextureData};

    fn mesh_of(
        positions: Vec<Vec3>,
        normals: Vec<Vec3>,
        uvs: Vec<(f32, f32)>,
        indices: Vec<u32>,
    ) -> MeshData {
        MeshData {
            positions,
            normals,
            uvs,
            indices,
            layers: vec![Layer::new(
                "Layer 1",
                TextureData {
                    width: 4,
                    height: 4,
                    rgba: vec![0; 64],
                },
            )],
            active_layer: 0,
            dirty: None,
            look: None,
        }
    }

    /// Appends a quad with corners in order and its own UV rectangle.
    fn quad(m: &mut MeshData, p: [Vec3; 4], uv0: (f32, f32), uv1: (f32, f32)) {
        let base = m.positions.len() as u32;
        let n = (p[1] - p[0]).cross(p[2] - p[0]).normalize();
        m.positions.extend_from_slice(&p);
        m.normals.extend_from_slice(&[n; 4]);
        m.uvs.extend_from_slice(&[
            (uv0.0, uv0.1),
            (uv1.0, uv0.1),
            (uv1.0, uv1.1),
            (uv0.0, uv1.1),
        ]);
        m.indices
            .extend_from_slice(&[base, base + 1, base + 2, base, base + 2, base + 3]);
    }

    /// Unit cube (±0.5) with outward faces, each face its own cell of a 3x2
    /// UV grid, as an exported hard-surface model would be laid out.
    fn cube() -> MeshData {
        let mut m = mesh_of(vec![], vec![], vec![], vec![]);
        let s = 0.5;
        let faces = [
            [[-s, -s, s], [s, -s, s], [s, s, s], [-s, s, s]],
            [[s, -s, -s], [-s, -s, -s], [-s, s, -s], [s, s, -s]],
            [[s, -s, s], [s, -s, -s], [s, s, -s], [s, s, s]],
            [[-s, -s, -s], [-s, -s, s], [-s, s, s], [-s, s, -s]],
            [[-s, s, s], [s, s, s], [s, s, -s], [-s, s, -s]],
            [[-s, -s, -s], [s, -s, -s], [s, -s, s], [-s, -s, s]],
        ];
        for (k, f) in faces.iter().enumerate() {
            let (cx, cy) = ((k % 3) as f32 / 3.0, (k / 3) as f32 / 2.0);
            let pad = 0.02;
            quad(
                &mut m,
                f.map(Vec3::from),
                (cx + pad, cy + pad),
                (cx + 1.0 / 3.0 - pad, cy + 0.5 - pad),
            );
        }
        m
    }

    fn settings(res: u32) -> BakeSettings {
        BakeSettings {
            resolution: res,
            ao_rays: 32,
            ao_distance: 0.5,
            edge_width: 0.05,
        }
    }

    fn bake_mesh(m: &MeshData, res: u32) -> BakedMaps {
        bake(
            &BakeGeometry::of(m),
            settings(res),
            &BakeProgress::default(),
        )
        .expect("bakes")
    }

    #[test]
    fn open_plane_is_unoccluded_and_flat() {
        let mut m = mesh_of(vec![], vec![], vec![], vec![]);
        quad(
            &mut m,
            [
                Vec3::new(-1.0, 0.0, 1.0),
                Vec3::new(1.0, 0.0, 1.0),
                Vec3::new(1.0, 0.0, -1.0),
                Vec3::new(-1.0, 0.0, -1.0),
            ],
            (0.0, 0.0),
            (1.0, 1.0),
        );
        let maps = bake_mesh(&m, 32);
        let s = maps.sample((0.5, 0.5)).unwrap();
        assert!(s.ao > 0.99, "ao {}", s.ao);
        assert!(s.curvature.abs() < 0.01, "curvature {}", s.curvature);
        assert!(s.normal.y > 0.99);
        // An open plane has nothing behind it: fully thick.
        assert!(s.thickness > 0.99);
    }

    #[test]
    fn inside_corner_is_occluded_and_concave() {
        // A floor meeting a wall at 90°: texels near the crease see the wall.
        let mut m = mesh_of(vec![], vec![], vec![], vec![]);
        quad(
            &mut m,
            [
                Vec3::new(0.0, 0.0, 1.0),
                Vec3::new(1.0, 0.0, 1.0),
                Vec3::new(1.0, 0.0, 0.0),
                Vec3::new(0.0, 0.0, 0.0),
            ],
            (0.0, 0.0),
            (0.5, 1.0),
        );
        quad(
            &mut m,
            [
                Vec3::new(0.0, 0.0, 0.0),
                Vec3::new(1.0, 0.0, 0.0),
                Vec3::new(1.0, 1.0, 0.0),
                Vec3::new(0.0, 1.0, 0.0),
            ],
            (0.5, 0.0),
            (1.0, 1.0),
        );
        let maps = bake_mesh(&m, 64);
        // Floor UV v runs 0 (z = 1, far from the wall) to 1 (z = 0, crease).
        let far = maps.sample((0.25, 0.1)).unwrap();
        let near = maps.sample((0.25, 0.97)).unwrap();
        assert!(near.ao < far.ao - 0.2, "near {} far {}", near.ao, far.ao);
        assert!(near.curvature < -0.1, "crease curvature {}", near.curvature);
        assert!(
            far.curvature.abs() < 0.01,
            "open floor curvature {}",
            far.curvature
        );
    }

    #[test]
    fn cube_edges_are_convex_and_face_centres_flat() {
        let m = cube();
        let maps = bake_mesh(&m, 96);
        // Face 0 occupies u 0.02..0.313, v 0.02..0.48.
        let centre = maps.sample((0.167, 0.25)).unwrap();
        let edge = maps.sample((0.025, 0.25)).unwrap();
        assert!(centre.curvature.abs() < 0.02, "centre {}", centre.curvature);
        assert!(edge.curvature > 0.2, "edge {}", edge.curvature);
        // A closed cube is unoccluded outside and finite inside.
        assert!(centre.ao > 0.95, "ao {}", centre.ao);
        assert!(centre.thickness < 0.99, "thickness {}", centre.thickness);
    }

    #[test]
    fn padding_fills_the_gutter_but_not_the_background() {
        let m = cube();
        let maps = bake_mesh(&m, 96);
        // Just outside face 0's island (u < 0.02) lies in its padding...
        assert!(maps.sample((0.012, 0.25)).is_some());
        // ...but a texel far from any island stays empty.
        let mut m2 = mesh_of(vec![], vec![], vec![], vec![]);
        quad(
            &mut m2,
            [Vec3::ZERO, Vec3::X, Vec3::new(1.0, 1.0, 0.0), Vec3::Y],
            (0.0, 0.0),
            (0.25, 0.25),
        );
        let maps2 = bake_mesh(&m2, 64);
        assert!(maps2.sample((0.9, 0.9)).is_none());
    }

    #[test]
    fn smart_material_masks_follow_the_bake() {
        let maps = bake_mesh(&cube(), 96);
        let metal = crate::smart::builtin_materials()
            .into_iter()
            .find(|m| m.name == "Painted Metal")
            .unwrap();
        let layers = metal.generate(&maps, 128, 128);
        assert_eq!(layers.len(), metal.layers.len());
        let alpha = |l: &Layer, u: f32, v: f32| {
            let (x, y) = ((u * 128.0) as usize, (v * 128.0) as usize);
            l.texture.rgba[(y * 128 + x) * 4 + 3]
        };
        let (paint, wear) = (&layers[0], &layers[1]);
        assert_eq!((paint.texture.width, paint.texture.height), (128, 128));
        assert_eq!(paint.metallic, 0.0);
        assert_eq!(wear.metallic, 1.0);
        // The base coat covers the whole island.
        assert_eq!(alpha(paint, 0.167, 0.25), 255);
        // Wear sits on the edges, never in the middle of a face.
        assert_eq!(alpha(wear, 0.167, 0.25), 0);
        let edge_max = (0..20)
            .map(|k| alpha(wear, 0.024, 0.05 + k as f32 * 0.02))
            .max()
            .unwrap();
        assert!(edge_max > 128, "edge wear peak {edge_max}");
    }

    #[test]
    #[ignore = "performance probe: cargo test --release -- --ignored bench_bake"]
    fn bench_bake_dense_sphere() {
        let m = MeshData::uv_sphere(1.0, 128, 256);
        for res in [512, 1024] {
            let t = std::time::Instant::now();
            let maps = bake(
                &BakeGeometry::of(&m),
                BakeSettings {
                    resolution: res,
                    ..Default::default()
                },
                &BakeProgress::default(),
            )
            .unwrap();
            let bake_t = t.elapsed();
            let t = std::time::Instant::now();
            let layers = crate::smart::builtin_materials()[2].generate(&maps, 2048, 2048);
            eprintln!(
                "{} tris, bake {res}px: {bake_t:?}; generate {} layers at 2048px: {:?}",
                m.indices.len() / 3,
                layers.len(),
                t.elapsed()
            );
        }
    }

    #[test]
    #[ignore = "writes PNGs: PIXFORGE_BAKE_DUMP=<dir> cargo test --release -- --ignored dump_bake"]
    fn dump_bake_maps() {
        let dir = std::path::PathBuf::from(
            std::env::var("PIXFORGE_BAKE_DUMP").expect("set PIXFORGE_BAKE_DUMP"),
        );
        std::fs::create_dir_all(&dir).unwrap();
        let maps = bake_mesh(&cube(), 256);
        for m in BakedMap::ALL {
            let path = dir.join(format!("cube_{:?}.png", m));
            image::RgbaImage::from_raw(256, 256, maps.preview_rgba(m))
                .unwrap()
                .save(path)
                .unwrap();
        }
        for preset in crate::smart::builtin_materials() {
            let layers = preset.generate(&maps, 256, 256);
            let mut mesh = cube();
            mesh.layers = layers;
            let flat = mesh.flattened_atlas().unwrap();
            let path = dir.join(format!("cube_{}.png", preset.name.replace(' ', "_")));
            image::RgbaImage::from_raw(256, 256, flat.rgba)
                .unwrap()
                .save(path)
                .unwrap();
        }
    }

    #[test]
    fn cancelled_bake_returns_none() {
        let progress = BakeProgress::default();
        progress.cancel();
        assert!(bake(&BakeGeometry::of(&cube()), settings(32), &progress).is_none());
    }

    #[test]
    fn empty_mesh_bakes_nothing() {
        let m = mesh_of(vec![], vec![], vec![], vec![]);
        assert!(bake(
            &BakeGeometry::of(&m),
            settings(16),
            &BakeProgress::default()
        )
        .is_none());
    }
}
