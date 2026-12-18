//! Decals: an image projected onto the model through a movable, scalable,
//! rotatable box, stored on a layer and re-projected whenever it moves.
//!
//! The projector sits on the surface at `center`, looks down `-normal`, and
//! is `size` wide (height follows the image's aspect). Every atlas texel
//! whose surface point falls inside the box, faces the projector and isn't
//! hidden behind other geometry (the handle in front of a mug's body) gets
//! the image; the rest of the layer stays empty. Because the projection is
//! in world space, it doesn't care how the UVs are laid out: a decal
//! crossing a UV seam lands continuously, and an unwrap simply re-projects.

use std::sync::Arc;

use glam::{Vec2, Vec3};
use rayon::prelude::*;

use crate::io::{MeshData, TextureData};

#[derive(Debug, Clone, PartialEq)]
pub struct Decal {
    pub image: Arc<TextureData>,
    /// Point on the surface the decal is centred on.
    pub center: Vec3,
    /// Direction the projector looks back from (the surface normal at
    /// `center` when placed).
    pub normal: Vec3,
    /// The image's up direction, perpendicular to `normal`.
    pub up: Vec3,
    /// Width of the image in world units.
    pub size: f32,
    /// Extra turn about `normal`, radians.
    pub rotation: f32,
    /// Height multiplier on top of the image's own aspect (1 = undistorted).
    pub stretch: f32,
    pub flip_x: bool,
    /// How far in front of and behind the surface point the box reaches, as
    /// a fraction of `size`. Small values keep a decal off the far side of
    /// thin parts.
    pub depth: f32,
    /// Fade the decal out on faces turned away from the projector (0 = hard
    /// cutoff, 1 = long fade).
    pub fade: f32,
}

impl Decal {
    pub fn new(
        image: Arc<TextureData>,
        center: Vec3,
        normal: Vec3,
        up_hint: Vec3,
        size: f32,
    ) -> Self {
        let normal = normal.try_normalize().unwrap_or(Vec3::Z);
        Self {
            image,
            center,
            normal,
            up: orthogonal_up(normal, up_hint),
            size: size.max(1e-6),
            rotation: 0.0,
            stretch: 1.0,
            flip_x: false,
            depth: 0.5,
            fade: 0.3,
        }
    }

    /// Moves the decal to a new surface point, keeping its up direction as
    /// close as possible to the old one.
    pub fn place(&mut self, center: Vec3, normal: Vec3) {
        self.center = center;
        if let Some(n) = normal.try_normalize() {
            self.normal = n;
            self.up = orthogonal_up(n, self.up);
        }
    }

    /// The projector's (right, up, normal) axes after rotation.
    pub fn frame(&self) -> (Vec3, Vec3, Vec3) {
        let n = self.normal;
        let (s, c) = self.rotation.sin_cos();
        let u0 = self.up;
        let r0 = u0.cross(n);
        let up = u0 * c + r0 * s;
        let right = up.cross(n);
        (right, up, n)
    }

    /// Half-width and half-height in world units.
    pub fn half_extents(&self) -> Vec2 {
        let aspect = self.image.height as f32 / self.image.width.max(1) as f32;
        Vec2::new(
            self.size * 0.5,
            self.size * 0.5 * aspect * self.stretch.max(1e-3),
        )
    }

    /// The four corners of the decal's rectangle in world space (top-left,
    /// top-right, bottom-right, bottom-left), for the viewport outline.
    pub fn corners(&self) -> [Vec3; 4] {
        let (r, u, _) = self.frame();
        let h = self.half_extents();
        let c = self.center;
        [
            c - r * h.x + u * h.y,
            c + r * h.x + u * h.y,
            c + r * h.x - u * h.y,
            c - r * h.x - u * h.y,
        ]
    }

    /// Image coordinates (0..1, top-down) and depth of a world point, or
    /// `None` outside the box.
    fn map(&self, p: Vec3, frame: (Vec3, Vec3, Vec3), half: Vec2) -> Option<(Vec2, f32)> {
        let (r, u, n) = frame;
        let d = p - self.center;
        let (x, y, z) = (d.dot(r) / half.x, d.dot(u) / half.y, d.dot(n));
        if x.abs() > 1.0 || y.abs() > 1.0 || z.abs() > self.depth * self.size {
            return None;
        }
        let x = if self.flip_x { -x } else { x };
        Some((Vec2::new(x * 0.5 + 0.5, 0.5 - y * 0.5), z))
    }

    /// Projects the decal into a fresh `width`x`height` layer atlas for
    /// `mesh`. `occlusion` raycasts every texel toward the projector so the
    /// decal stays off hidden surfaces; it can be skipped for a fast preview
    /// while dragging.
    pub fn render(&self, mesh: &MeshData, width: u32, height: u32, occlusion: bool) -> TextureData {
        let mut out = TextureData {
            width,
            height,
            rgba: vec![0; (width * height * 4) as usize],
        };
        if width == 0 || height == 0 || mesh.uvs.len() != mesh.positions.len() {
            return out;
        }
        let frame = self.frame();
        let half = self.half_extents();
        let (r, u, n) = frame;
        let reach = self.depth * self.size;
        let has_normals = mesh.normals.len() == mesh.positions.len();
        let eps = self.size * 1e-3;
        let fade_lo = 0.05;
        let fade_hi = fade_lo + self.fade.clamp(0.0, 1.0) * 0.6;

        let writes: Vec<(usize, [u8; 4])> = mesh
            .indices
            .par_chunks_exact(3)
            .flat_map_iter(|idx| {
                let i = [idx[0] as usize, idx[1] as usize, idx[2] as usize];
                let p = i.map(|k| mesh.positions[k]);
                // Cull triangles entirely on one side of the box.
                let local = p.map(|q| {
                    let d = q - self.center;
                    Vec3::new(
                        d.dot(r) / half.x,
                        d.dot(u) / half.y,
                        d.dot(n) / reach.max(1e-9),
                    )
                });
                let outside = (0..3).any(|axis| {
                    local.iter().all(|l| l[axis] > 1.0) || local.iter().all(|l| l[axis] < -1.0)
                });
                let face = (p[1] - p[0]).cross(p[2] - p[0]);
                let mut texels = Vec::new();
                if outside || face.length_squared() < 1e-20 {
                    return texels.into_iter();
                }
                let face = face.normalize();
                let t = i.map(|k| Vec2::new(mesh.uvs[k].0, mesh.uvs[k].1));
                raster(t, width, height, |x, y, b| {
                    let pos = p[0] * b.x + p[1] * b.y + p[2] * b.z;
                    let nrm = if has_normals {
                        let m = mesh.normals[i[0]] * b.x
                            + mesh.normals[i[1]] * b.y
                            + mesh.normals[i[2]] * b.z;
                        m.try_normalize().unwrap_or(face)
                    } else {
                        face
                    };
                    let facing = nrm.dot(n).min(face.dot(n) + 0.5);
                    if facing <= fade_lo {
                        return;
                    }
                    let Some((img_uv, z)) = self.map(pos, frame, half) else {
                        return;
                    };
                    if occlusion {
                        let origin = pos + n * eps;
                        if let Some(hit) = crate::paint::mesh_raycast(mesh, origin, n) {
                            if (hit.position - origin).dot(n) < reach - z {
                                return;
                            }
                        }
                    }
                    let mut px = crate::uv::sample_bilinear(&self.image, img_uv);
                    let w = smoothstep(fade_lo, fade_hi.max(fade_lo + 1e-3), facing);
                    px[3] = (px[3] as f32 * w).round() as u8;
                    if px[3] > 0 {
                        texels.push(((y * width as usize + x) * 4, px));
                    }
                });
                texels.into_iter()
            })
            .collect();
        for (i, px) in writes {
            // Shared edges are rasterized twice; keep the stronger texel.
            if px[3] >= out.rgba[i + 3] {
                out.rgba[i..i + 4].copy_from_slice(&px);
            }
        }
        out
    }
}

fn smoothstep(a: f32, b: f32, x: f32) -> f32 {
    let t = ((x - a) / (b - a)).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

/// An up vector perpendicular to `n`, as close to `hint` as possible.
fn orthogonal_up(n: Vec3, hint: Vec3) -> Vec3 {
    let u = hint - n * hint.dot(n);
    u.try_normalize()
        .unwrap_or_else(|| n.any_orthonormal_vector())
}

/// Texels of a UV triangle (texel centres within ~0.7 texel of it, so seams
/// stay covered) with their barycentric coordinates.
fn raster(t: [Vec2; 3], w: u32, h: u32, mut f: impl FnMut(usize, usize, Vec3)) {
    let s = Vec2::new(w as f32, h as f32);
    let p = t.map(|v| v * s);
    let d = (p[1] - p[0]).perp_dot(p[2] - p[0]);
    if d.abs() < 1e-12 {
        return;
    }
    let lo = p[0].min(p[1]).min(p[2]) - Vec2::ONE;
    let hi = p[0].max(p[1]).max(p[2]) + Vec2::ONE;
    let (x0, y0) = (
        lo.x.floor().max(0.0) as usize,
        lo.y.floor().max(0.0) as usize,
    );
    let (x1, y1) = (
        (hi.x.ceil() as usize).min(w as usize),
        (hi.y.ceil() as usize).min(h as usize),
    );
    let sign = d.signum();
    let edges = [(p[0], p[1]), (p[1], p[2]), (p[2], p[0])];
    for y in y0..y1 {
        for x in x0..x1 {
            let c = Vec2::new(x as f32 + 0.5, y as f32 + 0.5);
            let near = edges.iter().all(|&(a, b)| {
                let e = b - a;
                sign * e.perp_dot(c - a) / e.length().max(1e-12) > -0.71
            });
            if !near {
                continue;
            }
            let b1 = (c - p[0]).perp_dot(p[2] - p[0]) / d;
            let b2 = (p[1] - p[0]).perp_dot(c - p[0]) / d;
            f(x, y, Vec3::new(1.0 - b1 - b2, b1, b2));
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A unit quad in the XY plane facing +Z, UVs covering the atlas.
    fn plane() -> MeshData {
        MeshData {
            positions: vec![
                Vec3::new(-1.0, -1.0, 0.0),
                Vec3::new(1.0, -1.0, 0.0),
                Vec3::new(1.0, 1.0, 0.0),
                Vec3::new(-1.0, 1.0, 0.0),
            ],
            normals: vec![Vec3::Z; 4],
            // glTF UVs: v grows downward, so +Y (top) is v = 0.
            uvs: vec![(0.0, 1.0), (1.0, 1.0), (1.0, 0.0), (0.0, 0.0)],
            indices: vec![0, 1, 2, 0, 2, 3],
            ..Default::default()
        }
    }

    /// Left half red, right half green; top row blue.
    fn image() -> Arc<TextureData> {
        let (w, h) = (4u32, 4u32);
        let rgba = (0..w * h)
            .flat_map(|i| {
                let (x, y) = (i % w, i / w);
                if y == 0 {
                    [0, 0, 255, 255]
                } else if x < 2 {
                    [255, 0, 0, 255]
                } else {
                    [0, 255, 0, 255]
                }
            })
            .collect();
        Arc::new(TextureData {
            width: w,
            height: h,
            rgba,
        })
    }

    fn at(t: &TextureData, u: f32, v: f32) -> [u8; 4] {
        let (x, y) = ((u * t.width as f32) as u32, (v * t.height as f32) as u32);
        let i = ((y * t.width + x) * 4) as usize;
        t.rgba[i..i + 4].try_into().unwrap()
    }

    #[test]
    fn projects_upright_and_unmirrored_inside_its_box() {
        let d = Decal::new(image(), Vec3::ZERO, Vec3::Z, Vec3::Y, 1.0);
        let tex = d.render(&plane(), 64, 64, true);
        // The decal spans x,y in -0.5..0.5 = UV 0.25..0.75.
        assert_eq!(at(&tex, 0.3, 0.6), [255, 0, 0, 255], "left is red");
        assert_eq!(at(&tex, 0.7, 0.6), [0, 255, 0, 255], "right is green");
        assert_eq!(at(&tex, 0.5, 0.27)[2], 255, "top row is blue");
        assert_eq!(at(&tex, 0.1, 0.5)[3], 0, "outside the box stays empty");
    }

    #[test]
    fn rotation_flip_and_size_change_the_footprint() {
        let mut d = Decal::new(image(), Vec3::ZERO, Vec3::Z, Vec3::Y, 1.0);
        d.flip_x = true;
        let tex = d.render(&plane(), 64, 64, false);
        assert_eq!(at(&tex, 0.3, 0.6), [0, 255, 0, 255]);
        d.flip_x = false;
        d.rotation = std::f32::consts::PI;
        let tex = d.render(&plane(), 64, 64, false);
        assert_eq!(
            at(&tex, 0.7, 0.45),
            [255, 0, 0, 255],
            "turned upside down: red on the right"
        );
        d.rotation = 0.0;
        d.size = 1.8;
        let tex = d.render(&plane(), 64, 64, false);
        assert_eq!(at(&tex, 0.1, 0.5), [255, 0, 0, 255]);
    }

    #[test]
    fn back_faces_and_occluded_surfaces_get_nothing() {
        // Projector facing the plane's back.
        let d = Decal::new(image(), Vec3::ZERO, -Vec3::Z, Vec3::Y, 1.0);
        let tex = d.render(&plane(), 32, 32, true);
        assert!(tex.rgba.chunks_exact(4).all(|p| p[3] == 0));

        // A second plane hovering in front hides the first.
        let mut m = plane();
        for k in 0..4 {
            m.positions.push(m.positions[k] + Vec3::Z * 0.2);
            m.normals.push(Vec3::Z);
            // Park its UVs in a corner so its texels don't mix with the first.
            m.uvs.push((0.0, 0.0));
        }
        m.indices.extend([4, 5, 6, 4, 6, 7]);
        let mut d = Decal::new(image(), Vec3::ZERO, Vec3::Z, Vec3::Y, 1.0);
        d.depth = 0.5;
        let hidden = d.render(&m, 32, 32, true);
        assert_eq!(at(&hidden, 0.5, 0.6)[3], 0, "covered by the front plane");
        let preview = d.render(&m, 32, 32, false);
        assert_eq!(
            at(&preview, 0.5, 0.6)[3],
            255,
            "no occlusion in a fast preview"
        );
    }

    #[test]
    fn placing_keeps_up_as_close_as_possible() {
        let mut d = Decal::new(image(), Vec3::ZERO, Vec3::Z, Vec3::Y, 1.0);
        d.place(Vec3::X, Vec3::new(1.0, 0.0, 1.0));
        let (r, u, n) = d.frame();
        assert!((u.dot(n)).abs() < 1e-5 && (r.dot(n)).abs() < 1e-5);
        assert!(u.dot(Vec3::Y) > 0.99);
        assert_eq!(d.corners().len(), 4);
    }
}
