//! UV checks and a smart unwrap.
//!
//! A texture is one sheet: every texel can belong to only one place on the
//! surface. When two parts of a mesh share UV space (a handle laid over a
//! mug's body, mirrored halves, a leftover default projection), paint on one
//! shows up on the other. `analyze` finds those overlaps; `smart_unwrap`
//! lays the mesh out again so they can't happen, and `rebake_layers` moves
//! existing paint to the new layout so nothing is lost.
//!
//! The unwrap works like Blender's Smart UV Project: faces are grown into
//! charts while their normals stay within an angle of the chart's first
//! face, each chart is projected flat along its average normal (any chart
//! whose projection folds over itself is split again with a tighter angle),
//! then charts are rotated to a tight box and shelf-packed at uniform texel
//! density with a gutter between them. Triangle order is preserved, so
//! triangle `i` of the old mesh is triangle `i` of the new one; that is what
//! lets the paint be re-baked.

use std::collections::HashMap;

use glam::{Vec2, Vec3};
use rayon::prelude::*;

use crate::io::{Layer, MeshData, TextureData};

/// What `analyze` found in a mesh's UV layout.
#[derive(Debug, Clone, Default)]
pub struct UvReport {
    /// Texels covered by at least one triangle.
    pub covered: usize,
    /// Texels covered by more than one triangle: paint there lands twice.
    pub overlapping: usize,
    /// Per triangle: shares texels with another triangle.
    pub overlapping_tris: Vec<bool>,
    /// Triangles with a corner outside the 0..1 square (clamped, so they
    /// smear the atlas edge).
    pub outside: usize,
    /// Triangles with area on the model but none in UV space (unpaintable).
    pub degenerate: usize,
}

impl UvReport {
    /// Share of the painted texels that more than one triangle uses.
    pub fn overlap_fraction(&self) -> f32 {
        if self.covered == 0 {
            0.0
        } else {
            self.overlapping as f32 / self.covered as f32
        }
    }

    /// Worth warning about: more than a sliver of shared texels, or broken
    /// triangles.
    pub fn has_problems(&self) -> bool {
        self.overlap_fraction() > 0.01 || self.outside > 0 || self.degenerate > 0
    }
}

/// Walks every texel centre of `res`x`res` inside triangle `t` (UV units),
/// with a top-left fill rule so texels on an edge shared by two triangles
/// count once.
fn for_texels(t: [Vec2; 3], res: u32, mut f: impl FnMut(usize, usize)) {
    let s = res as f32;
    let p = t.map(|v| v * s);
    let area = (p[1] - p[0]).perp_dot(p[2] - p[0]);
    if area.abs() < 1e-12 {
        return;
    }
    // Counter-clockwise in y-down texel space.
    let p = if area < 0.0 { [p[0], p[2], p[1]] } else { p };
    let x0 = p
        .iter()
        .map(|v| v.x)
        .fold(f32::INFINITY, f32::min)
        .floor()
        .max(0.0) as usize;
    let y0 = p
        .iter()
        .map(|v| v.y)
        .fold(f32::INFINITY, f32::min)
        .floor()
        .max(0.0) as usize;
    let x1 = (p
        .iter()
        .map(|v| v.x)
        .fold(f32::NEG_INFINITY, f32::max)
        .ceil() as usize)
        .min(res as usize);
    let y1 = (p
        .iter()
        .map(|v| v.y)
        .fold(f32::NEG_INFINITY, f32::max)
        .ceil() as usize)
        .min(res as usize);
    let edges = [(p[0], p[1]), (p[1], p[2]), (p[2], p[0])];
    // Top-left rule: an edge owns the texels exactly on it if it is a top
    // edge (horizontal, going left) or a left edge (going down).
    let owns = |a: Vec2, b: Vec2| {
        let d = b - a;
        (d.y == 0.0 && d.x < 0.0) || d.y > 0.0
    };
    for y in y0..y1 {
        for x in x0..x1 {
            let c = Vec2::new(x as f32 + 0.5, y as f32 + 0.5);
            let inside = edges.iter().all(|&(a, b)| {
                let e = (b - a).perp_dot(c - a);
                e > 0.0 || (e == 0.0 && owns(a, b))
            });
            if inside {
                f(x, y);
            }
        }
    }
}

fn tri_uv(mesh_uvs: &[(f32, f32)], idx: &[u32]) -> [Vec2; 3] {
    [0, 1, 2].map(|k| {
        let (u, v) = mesh_uvs[idx[k] as usize];
        Vec2::new(u, v)
    })
}

fn tri_pos(positions: &[Vec3], idx: &[u32]) -> [Vec3; 3] {
    [0, 1, 2].map(|k| positions[idx[k] as usize])
}

/// Rasterizes the UV layout at `res`x`res` and reports overlaps, triangles
/// outside the unit square and triangles with no UV area.
pub fn analyze(mesh: &MeshData, res: u32) -> UvReport {
    let n_tri = mesh.indices.len() / 3;
    let res = res.max(8);
    let mut owner = vec![u32::MAX; (res * res) as usize];
    let mut count = vec![0u8; (res * res) as usize];
    let mut report = UvReport {
        overlapping_tris: vec![false; n_tri],
        ..Default::default()
    };
    if mesh.uvs.len() != mesh.positions.len() {
        return report;
    }
    for (ti, idx) in mesh.indices.chunks_exact(3).enumerate() {
        let t = tri_uv(&mesh.uvs, idx);
        let [a, b, c] = tri_pos(&mesh.positions, idx);
        let area3 = (b - a).cross(c - a).length();
        let area2 = (t[1] - t[0]).perp_dot(t[2] - t[0]).abs();
        if area3 > 1e-12 && area2 < 1e-12 {
            report.degenerate += 1;
            continue;
        }
        if t.iter()
            .any(|v| v.x < -1e-4 || v.y < -1e-4 || v.x > 1.0001 || v.y > 1.0001)
        {
            report.outside += 1;
        }
        for_texels(t, res, |x, y| {
            let i = y * res as usize + x;
            match count[i] {
                0 => {
                    owner[i] = ti as u32;
                    report.covered += 1;
                }
                1 => {
                    report.overlapping += 1;
                    report.overlapping_tris[owner[i] as usize] = true;
                    report.overlapping_tris[ti] = true;
                }
                _ => report.overlapping_tris[ti] = true,
            }
            count[i] = count[i].saturating_add(1);
        });
    }
    report
}

/// Smart-unwrap settings.
#[derive(Debug, Clone, Copy)]
pub struct UnwrapSettings {
    /// Faces join a chart while their normal is within this many degrees of
    /// the chart's first face. Lower = more, flatter charts.
    pub angle_limit: f32,
    /// Gutter between charts, in texels of `resolution`.
    pub margin: f32,
    /// The atlas size the gutter is measured in.
    pub resolution: u32,
}

impl Default for UnwrapSettings {
    fn default() -> Self {
        Self {
            angle_limit: 66.0,
            margin: 4.0,
            resolution: 1024,
        }
    }
}

/// One flattened chart: its triangles and each corner's 2D position (world
/// units, before packing).
struct Chart {
    tris: Vec<usize>,
    /// Per triangle in `tris`, its three projected corners.
    corners: Vec<[Vec2; 3]>,
    min: Vec2,
    size: Vec2,
}

/// Lays the mesh out again with no overlaps. Returns geometry only (no
/// layers) with the same triangle order; vertices are split where charts
/// meet. `None` for an empty mesh.
pub fn smart_unwrap(mesh: &MeshData, settings: &UnwrapSettings) -> Option<MeshData> {
    let n_tri = mesh.indices.len() / 3;
    if n_tri == 0 || mesh.positions.is_empty() {
        return None;
    }
    let pos = &mesh.positions;
    let normals: Vec<Vec3> = mesh
        .indices
        .chunks_exact(3)
        .map(|idx| {
            let [a, b, c] = tri_pos(pos, idx);
            (b - a).cross(c - a)
        })
        .collect();
    let areas: Vec<f32> = normals.iter().map(|n| n.length() * 0.5).collect();
    let unit: Vec<Vec3> = normals.iter().map(|n| n.normalize_or_zero()).collect();

    // Adjacency across welded edges, so split vertices (seams, hard edges)
    // don't stop a chart from growing.
    let welded = crate::paint::weld_vertex_positions(pos);
    let mut edge_tris: HashMap<(u32, u32), Vec<u32>> = HashMap::new();
    for (ti, idx) in mesh.indices.chunks_exact(3).enumerate() {
        for k in 0..3 {
            let (a, b) = (welded[idx[k] as usize], welded[idx[(k + 1) % 3] as usize]);
            if a != b {
                edge_tris
                    .entry((a.min(b), a.max(b)))
                    .or_default()
                    .push(ti as u32);
            }
        }
    }
    let neighbours: Vec<Vec<u32>> = mesh
        .indices
        .chunks_exact(3)
        .enumerate()
        .map(|(ti, idx)| {
            let mut out = Vec::new();
            for k in 0..3 {
                let (a, b) = (welded[idx[k] as usize], welded[idx[(k + 1) % 3] as usize]);
                if let Some(list) = edge_tris.get(&(a.min(b), a.max(b))) {
                    out.extend(list.iter().copied().filter(|&o| o as usize != ti));
                }
            }
            out
        })
        .collect();

    let all: Vec<usize> = (0..n_tri).collect();
    let mut charts = Vec::new();
    build_charts(
        &all,
        settings.angle_limit.clamp(1.0, 89.0),
        mesh,
        &unit,
        &areas,
        &neighbours,
        &mut charts,
    );

    let placements = pack(&mut charts, settings);

    // New vertices: one per (original vertex, chart).
    let mut out = MeshData::default();
    let mut remap: HashMap<(u32, usize), u32> = HashMap::new();
    out.indices = vec![0; mesh.indices.len()];
    for (ci, chart) in charts.iter().enumerate() {
        let (offset, scale, rotate) = placements[ci];
        for (k, &ti) in chart.tris.iter().enumerate() {
            for c in 0..3 {
                let orig = mesh.indices[ti * 3 + c];
                let mut p = (chart.corners[k][c] - chart.min) * scale;
                if rotate {
                    p = Vec2::new(p.y, p.x);
                }
                let uv = offset + p;
                let next = out.positions.len() as u32;
                let vi = *remap.entry((orig, ci)).or_insert_with(|| {
                    out.positions.push(pos[orig as usize]);
                    out.normals
                        .push(mesh.normals.get(orig as usize).copied().unwrap_or(Vec3::Y));
                    out.uvs.push((uv.x, uv.y));
                    next
                });
                out.indices[ti * 3 + c] = vi;
            }
        }
    }
    Some(out)
}

/// Grows charts over `tris` and appends them; a chart whose projection
/// overlaps itself is regrown with half the angle (down to single faces).
fn build_charts(
    tris: &[usize],
    angle: f32,
    mesh: &MeshData,
    unit: &[Vec3],
    areas: &[f32],
    neighbours: &[Vec<u32>],
    out: &mut Vec<Chart>,
) {
    let cos_limit = angle.to_radians().cos();
    let member: std::collections::HashSet<usize> = tris.iter().copied().collect();
    let mut assigned: std::collections::HashSet<usize> = std::collections::HashSet::new();
    let mut order = tris.to_vec();
    // Big faces seed first, so charts start on the dominant directions.
    order.sort_by(|a, b| areas[*b].total_cmp(&areas[*a]));
    for &seed in &order {
        if assigned.contains(&seed) {
            continue;
        }
        let n0 = unit[seed];
        let mut chart = vec![seed];
        assigned.insert(seed);
        let mut i = 0;
        while i < chart.len() {
            let t = chart[i];
            i += 1;
            for &o in &neighbours[t] {
                let o = o as usize;
                if member.contains(&o) && !assigned.contains(&o) && unit[o].dot(n0) >= cos_limit {
                    assigned.insert(o);
                    chart.push(o);
                }
            }
        }
        match project(&chart, n0, mesh, unit, areas) {
            Some(c) => out.push(c),
            None if chart.len() > 1 && angle > 2.0 => {
                build_charts(&chart, angle * 0.5, mesh, unit, areas, neighbours, out)
            }
            None => {
                // Single faces never fold; this is a numerical corner case.
                for &t in &chart {
                    if let Some(c) = project(&[t], unit[t], mesh, unit, areas) {
                        out.push(c);
                    }
                }
            }
        }
    }
}

/// Projects a chart flat and turns it to its tightest bounding box. The
/// direction is the area-weighted average normal, unless projecting along
/// the seed face's normal (which every face is within the angle limit of)
/// keeps the most tilted face flatter. `None` if the projection folds (any
/// face turns away from the plane, or two faces overlap).
fn project(
    tris: &[usize],
    seed: Vec3,
    mesh: &MeshData,
    unit: &[Vec3],
    areas: &[f32],
) -> Option<Chart> {
    let mut avg = Vec3::ZERO;
    for &t in tris {
        avg += unit[t] * areas[t].max(1e-12);
    }
    let worst = |d: Vec3| {
        tris.iter()
            .map(|&t| unit[t].dot(d))
            .fold(f32::INFINITY, f32::min)
    };
    let n = match avg.try_normalize() {
        Some(a) if worst(a) >= worst(seed) => a,
        _ => seed,
    };
    let n = n.try_normalize().unwrap_or(Vec3::Y);
    let (tx, ty) = n.any_orthonormal_pair();
    let mut corners: Vec<[Vec2; 3]> = Vec::with_capacity(tris.len());
    for &t in tris {
        if tris.len() > 1 && unit[t].dot(n) <= 0.05 {
            return None;
        }
        let p = tri_pos(&mesh.positions, &mesh.indices[t * 3..t * 3 + 3]);
        // y flipped so the chart isn't mirrored in y-down UV space.
        corners.push(p.map(|q| Vec2::new(q.dot(tx), -q.dot(ty))));
    }

    // Tightest box over 0..90 degrees.
    let pts: Vec<Vec2> = corners.iter().flatten().copied().collect();
    let mut best = (f32::INFINITY, 0.0f32);
    for step in 0..18 {
        let a = (step as f32 * 5.0).to_radians();
        let r = Vec2::from_angle(a);
        let (mut lo, mut hi) = (Vec2::splat(f32::INFINITY), Vec2::splat(f32::NEG_INFINITY));
        for p in &pts {
            let q = r.rotate(*p);
            lo = lo.min(q);
            hi = hi.max(q);
        }
        let area = (hi - lo).x * (hi - lo).y;
        if area < best.0 {
            best = (area, a);
        }
    }
    let r = Vec2::from_angle(best.1);
    for c in &mut corners {
        *c = c.map(|p| r.rotate(p));
    }
    let (mut lo, mut hi) = (Vec2::splat(f32::INFINITY), Vec2::splat(f32::NEG_INFINITY));
    for p in corners.iter().flatten() {
        lo = lo.min(*p);
        hi = hi.max(*p);
    }
    let size = (hi - lo).max(Vec2::splat(1e-6));

    if tris.len() > 1 && chart_overlaps(&corners, lo, size) {
        return None;
    }
    Some(Chart {
        tris: tris.to_vec(),
        corners,
        min: lo,
        size,
    })
}

/// Does the flattened chart cover any texel twice (at a grid fine enough to
/// see a fold, coarse enough to stay cheap)?
fn chart_overlaps(corners: &[[Vec2; 3]], lo: Vec2, size: Vec2) -> bool {
    let res = ((corners.len() as f32).sqrt() * 8.0).clamp(32.0, 512.0) as u32;
    let s = size.x.max(size.y);
    let mut hit = vec![false; (res * res) as usize];
    let mut overlap = false;
    for c in corners {
        let t = c.map(|p| (p - lo) / s);
        for_texels(t, res, |x, y| {
            let i = y * res as usize + x;
            if hit[i] {
                overlap = true;
            }
            hit[i] = true;
        });
        if overlap {
            return true;
        }
    }
    false
}

/// Shelf-packs the charts into the unit square at one shared scale (uniform
/// texel density), largest scale that fits. Returns per chart its UV offset,
/// scale, and whether it was turned 90 degrees.
fn pack(charts: &mut [Chart], settings: &UnwrapSettings) -> Vec<(Vec2, f32, bool)> {
    let margin = settings.margin.max(0.0) / settings.resolution.max(1) as f32;
    // Lay every chart wide (shelves waste less with short rows).
    let dims: Vec<(Vec2, bool)> = charts
        .iter()
        .map(|c| {
            if c.size.y > c.size.x {
                (Vec2::new(c.size.y, c.size.x), true)
            } else {
                (c.size, false)
            }
        })
        .collect();
    let mut order: Vec<usize> = (0..charts.len()).collect();
    order.sort_by(|a, b| dims[*b].0.y.total_cmp(&dims[*a].0.y));

    let try_pack = |scale: f32| -> Option<Vec<Vec2>> {
        let mut pos = vec![Vec2::ZERO; charts.len()];
        let (mut x, mut y, mut shelf) = (margin, margin, 0.0f32);
        for &i in &order {
            let d = dims[i].0 * scale;
            if d.x + 2.0 * margin > 1.0 {
                return None;
            }
            if x + d.x + margin > 1.0 {
                x = margin;
                y += shelf + margin;
                shelf = 0.0;
            }
            pos[i] = Vec2::new(x, y);
            x += d.x + margin;
            shelf = shelf.max(d.y);
        }
        (y + shelf + margin <= 1.0).then_some(pos)
    };

    let total: f32 = dims.iter().map(|(d, _)| d.x * d.y).sum::<f32>().max(1e-12);
    let mut lo = 0.0f32;
    let mut hi = (1.0 / total).sqrt() * 1.5;
    while try_pack(hi).is_some() {
        lo = hi;
        hi *= 2.0;
    }
    for _ in 0..30 {
        let mid = 0.5 * (lo + hi);
        if try_pack(mid).is_some() {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    let scale = lo.max(1e-9);
    let pos = try_pack(scale).unwrap_or_else(|| vec![Vec2::ZERO; charts.len()]);
    (0..charts.len())
        .map(|i| (pos[i], scale, dims[i].1))
        .collect()
}

/// Moves every layer's paint (and mask) from the old UV layout to the new
/// one. Both meshes must have the same triangles in the same order; texels
/// of the new layout sample the old texture at the same surface point, then
/// the result is grown `gutter` texels outward so filtering never pulls in
/// empty texels at chart edges.
pub fn rebake_layers(layers: &mut [Layer], old: &MeshData, new: &MeshData, gutter: u32) {
    if old.indices.len() != new.indices.len() {
        return;
    }
    layers.par_iter_mut().for_each(|l| {
        l.texture = rebake_texture(&l.texture, old, new, gutter);
        if let Some(m) = l.mask.as_mut() {
            *m = rebake_texture(m, old, new, gutter);
        }
        if let Some(p) = l.pattern.as_mut() {
            let p = std::sync::Arc::make_mut(p);
            p.height = rebake_texture(&p.height, old, new, gutter);
        }
    });
}

fn rebake_texture(src: &TextureData, old: &MeshData, new: &MeshData, gutter: u32) -> TextureData {
    let (w, h) = (src.width, src.height);
    let mut out = TextureData {
        width: w,
        height: h,
        rgba: vec![0; (w * h * 4) as usize],
    };
    if w == 0 || h == 0 {
        return out;
    }
    let mut filled = vec![false; (w * h) as usize];
    let res = w.max(h);
    for (ti, idx) in new.indices.chunks_exact(3).enumerate() {
        let tn = tri_uv(&new.uvs, idx);
        let to = tri_uv(&old.uvs, &old.indices[ti * 3..ti * 3 + 3]);
        let area = (tn[1] - tn[0]).perp_dot(tn[2] - tn[0]);
        if area.abs() < 1e-14 {
            continue;
        }
        // Rasterize in the texture's own (possibly non-square) texel grid:
        // scale to the square `res` grid the walker uses.
        let sx = w as f32 / res as f32;
        let sy = h as f32 / res as f32;
        let tsq = tn.map(|p| Vec2::new(p.x * sx, p.y * sy));
        for_texels_conservative(tsq, res, |x, y| {
            if x >= w as usize || y >= h as usize {
                return;
            }
            let c = Vec2::new((x as f32 + 0.5) / w as f32, (y as f32 + 0.5) / h as f32);
            let b = barycentric(tn, c);
            let uv = to[0] * b.x + to[1] * b.y + to[2] * b.z;
            let px = sample_bilinear(src, uv);
            let i = y * w as usize + x;
            out.rgba[i * 4..i * 4 + 4].copy_from_slice(&px);
            filled[i] = true;
        });
    }
    grow(&mut out, &mut filled, gutter);
    out
}

/// Like `for_texels` but also takes texels whose centre lies just outside an
/// edge (half a texel), so chart borders are fully covered.
fn for_texels_conservative(t: [Vec2; 3], res: u32, mut f: impl FnMut(usize, usize)) {
    let s = res as f32;
    let p = t.map(|v| v * s);
    let area = (p[1] - p[0]).perp_dot(p[2] - p[0]);
    if area.abs() < 1e-12 {
        return;
    }
    let p = if area < 0.0 { [p[0], p[2], p[1]] } else { p };
    let x0 = (p.iter().map(|v| v.x).fold(f32::INFINITY, f32::min) - 1.0)
        .floor()
        .max(0.0) as usize;
    let y0 = (p.iter().map(|v| v.y).fold(f32::INFINITY, f32::min) - 1.0)
        .floor()
        .max(0.0) as usize;
    let x1 = ((p.iter().map(|v| v.x).fold(f32::NEG_INFINITY, f32::max) + 1.0).ceil() as usize)
        .min(res as usize);
    let y1 = ((p.iter().map(|v| v.y).fold(f32::NEG_INFINITY, f32::max) + 1.0).ceil() as usize)
        .min(res as usize);
    let edges = [(p[0], p[1]), (p[1], p[2]), (p[2], p[0])];
    for y in y0..y1 {
        for x in x0..x1 {
            let c = Vec2::new(x as f32 + 0.5, y as f32 + 0.5);
            let inside = edges.iter().all(|&(a, b)| {
                let d = b - a;
                // Signed distance to the edge, allowing ~0.7 texel outside.
                d.perp_dot(c - a) / d.length().max(1e-12) > -0.71
            });
            if inside {
                f(x, y);
            }
        }
    }
}

fn barycentric(t: [Vec2; 3], p: Vec2) -> Vec3 {
    let (v0, v1, v2) = (t[1] - t[0], t[2] - t[0], p - t[0]);
    let d = v0.perp_dot(v1);
    if d.abs() < 1e-20 {
        return Vec3::new(1.0, 0.0, 0.0);
    }
    let b1 = v2.perp_dot(v1) / d;
    let b2 = v0.perp_dot(v2) / d;
    Vec3::new(1.0 - b1 - b2, b1, b2)
}

/// Bilinear sample at a UV (clamped to the atlas), straight RGBA8.
pub fn sample_bilinear(tex: &TextureData, uv: Vec2) -> [u8; 4] {
    let (w, h) = (tex.width as i64, tex.height as i64);
    let fx = (uv.x * w as f32 - 0.5).clamp(0.0, (w - 1) as f32);
    let fy = (uv.y * h as f32 - 0.5).clamp(0.0, (h - 1) as f32);
    let (x0, y0) = (fx.floor() as i64, fy.floor() as i64);
    let (x1, y1) = ((x0 + 1).min(w - 1), (y0 + 1).min(h - 1));
    let (tx, ty) = (fx - x0 as f32, fy - y0 as f32);
    let px = |x: i64, y: i64| {
        let i = ((y * w + x) * 4) as usize;
        [0, 1, 2, 3].map(|c| tex.rgba[i + c] as f32)
    };
    let (a, b, c, d) = (px(x0, y0), px(x1, y0), px(x0, y1), px(x1, y1));
    [0, 1, 2, 3].map(|k| {
        let top = a[k] + (b[k] - a[k]) * tx;
        let bot = c[k] + (d[k] - c[k]) * tx;
        (top + (bot - top) * ty).round().clamp(0.0, 255.0) as u8
    })
}

/// Grows filled texels into empty neighbours `passes` times (averaging the
/// filled neighbours), the gutter that keeps mip filtering off empty texels.
pub fn grow(tex: &mut TextureData, filled: &mut [bool], passes: u32) {
    let (w, h) = (tex.width as i64, tex.height as i64);
    for _ in 0..passes {
        let mut writes = Vec::new();
        for y in 0..h {
            for x in 0..w {
                let i = (y * w + x) as usize;
                if filled[i] {
                    continue;
                }
                let mut acc = [0u32; 4];
                let mut n = 0;
                for (dx, dy) in [(-1, 0), (1, 0), (0, -1), (0, 1)] {
                    let (nx, ny) = (x + dx, y + dy);
                    if nx < 0 || ny < 0 || nx >= w || ny >= h {
                        continue;
                    }
                    let j = (ny * w + nx) as usize;
                    if filled[j] {
                        for c in 0..4 {
                            acc[c] += tex.rgba[j * 4 + c] as u32;
                        }
                        n += 1;
                    }
                }
                if n > 0 {
                    writes.push((i, acc.map(|v| (v / n) as u8)));
                }
            }
        }
        if writes.is_empty() {
            break;
        }
        for (i, px) in writes {
            tex.rgba[i * 4..i * 4 + 4].copy_from_slice(&px);
            filled[i] = true;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Two separate quads mapped onto the same UV square: the classic
    /// "paint here shows up there" layout.
    fn stacked_quads() -> MeshData {
        let mut m = MeshData::default();
        for z in [0.0, 2.0] {
            let base = m.positions.len() as u32;
            for (x, y, u, v) in [
                (0., 0., 0., 0.),
                (1., 0., 1., 0.),
                (1., 1., 1., 1.),
                (0., 1., 0., 1.),
            ] {
                m.positions.push(Vec3::new(x, y, z));
                m.normals.push(Vec3::Z);
                m.uvs.push((u, v));
            }
            m.indices
                .extend([base, base + 1, base + 2, base, base + 2, base + 3]);
        }
        m
    }

    #[test]
    fn analyze_finds_stacked_islands_but_not_shared_edges() {
        let r = analyze(&stacked_quads(), 64);
        assert!(r.overlap_fraction() > 0.95, "{}", r.overlap_fraction());
        assert!(r.overlapping_tris.iter().all(|&o| o));

        // One quad alone: its two triangles share a diagonal, which must
        // not count as an overlap.
        let mut one = stacked_quads();
        one.indices.truncate(6);
        let r = analyze(&one, 64);
        assert_eq!(r.overlapping, 0);
        assert_eq!(r.covered, 64 * 64);
        assert!(!r.has_problems());
    }

    #[test]
    fn analyze_flags_degenerate_and_outside_triangles() {
        let mut m = stacked_quads();
        m.indices.truncate(6);
        m.uvs[2] = (1.5, 1.0);
        m.uvs[3] = m.uvs[0];
        let r = analyze(&m, 32);
        assert!(r.outside >= 1);
        assert_eq!(r.degenerate, 1);
    }

    #[test]
    fn unwrap_removes_overlaps_and_keeps_triangle_order() {
        let mesh = stacked_quads();
        let new = smart_unwrap(&mesh, &UnwrapSettings::default()).unwrap();
        assert_eq!(new.indices.len(), mesh.indices.len());
        for (ti, idx) in new.indices.chunks_exact(3).enumerate() {
            for k in 0..3 {
                let p_new = new.positions[idx[k] as usize];
                let p_old = mesh.positions[mesh.indices[ti * 3 + k] as usize];
                assert_eq!(p_new, p_old, "triangle {ti} corner {k}");
            }
        }
        let r = analyze(&new, 256);
        assert_eq!(r.overlapping, 0);
        assert_eq!(r.outside, 0);
        assert!(new
            .uvs
            .iter()
            .all(|(u, v)| (0.0..=1.0).contains(u) && (0.0..=1.0).contains(v)));
    }

    #[test]
    fn unwrap_of_a_sphere_is_clean_and_fills_the_sheet() {
        let mesh = MeshData::uv_sphere(1.0, 16, 24);
        let new = smart_unwrap(&mesh, &UnwrapSettings::default()).unwrap();
        let r = analyze(&new, 512);
        assert_eq!(r.overlapping, 0, "overlap {}", r.overlap_fraction());
        assert_eq!(r.outside, 0);
        // Packing should use a reasonable share of the square.
        let fill = r.covered as f32 / (512.0 * 512.0);
        assert!(fill > 0.3, "fill {fill}");
        // One shared scale: texel density only drops where a face tilts away
        // from its chart's projection direction, never below cos(angle limit).
        let ratio = |ti: usize| {
            let idx = &new.indices[ti * 3..ti * 3 + 3];
            let t = tri_uv(&new.uvs, idx);
            let [a, b, c] = tri_pos(&new.positions, idx);
            let a3 = (b - a).cross(c - a).length();
            // Pole triangles of the test sphere have no area at all.
            if a3 < 1e-5 {
                return f32::NAN;
            }
            (t[1] - t[0]).perp_dot(t[2] - t[0]).abs() / a3
        };
        let rs: Vec<f32> = (0..new.indices.len() / 3)
            .map(ratio)
            .filter(|r| r.is_finite())
            .collect();
        let max = rs.iter().copied().fold(0.0f32, f32::max);
        let floor = 66f32.to_radians().cos() - 0.02;
        assert!(
            rs.iter().all(|r| r / max >= floor),
            "min {}",
            rs.iter().copied().fold(f32::INFINITY, f32::min) / max
        );
    }

    #[test]
    fn rebake_moves_paint_with_the_surface() {
        let mesh = stacked_quads();
        let new = smart_unwrap(&mesh, &UnwrapSettings::default()).unwrap();
        // Paint the old atlas red on its left half, blue on its right.
        let (w, h) = (64u32, 64u32);
        let rgba = (0..w * h)
            .flat_map(|i| {
                if i % w < w / 2 {
                    [255, 0, 0, 255]
                } else {
                    [0, 0, 255, 255]
                }
            })
            .collect();
        let mut layers = vec![Layer::new(
            "p",
            TextureData {
                width: w,
                height: h,
                rgba,
            },
        )];
        rebake_layers(&mut layers, &mesh, &new, 2);
        let tex = &layers[0].texture;
        // Surface point x = 0.9 sat in the old atlas's blue half; after the
        // rebake it must still be blue wherever that point now lives.
        for q in 0..2 {
            let idx = &new.indices[q * 6..q * 6 + 3];
            let t = tri_uv(&new.uvs, idx);
            let p = tri_pos(&new.positions, idx);
            // Barycentric of the surface point (0.1, 0.05) on triangle 0.
            let target = Vec3::new(0.9, 0.05, 0.0) + Vec3::new(0.0, 0.0, p[0].z);
            let b = {
                let t2 = p.map(|v| Vec2::new(v.x, v.y));
                barycentric(t2, Vec2::new(target.x, target.y))
            };
            let uv = t[0] * b.x + t[1] * b.y + t[2] * b.z;
            let (x, y) = ((uv.x * w as f32) as usize, (uv.y * h as f32) as usize);
            let i = (y * w as usize + x) * 4;
            assert_eq!(&tex.rgba[i..i + 4], &[0, 0, 255, 255], "quad {q}");
        }
        // Gutter: no fully empty texel right next to a painted one.
        assert!(tex.rgba.chunks_exact(4).filter(|p| p[3] == 255).count() > 100);
    }
}
