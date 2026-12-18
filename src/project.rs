//! Custom `.pixforge` project format: the full mesh geometry plus every layer
//! atlas (name, visibility, opacity) and the active layer index, one file.
//!
//! Layout (little-endian):
//!   magic     = b"PIXFORGE\0" | u32 version
//!   positions : u32 count, then count * f32x3
//!   normals   : u32 count, then count * f32x3
//!   uvs       : u32 count, then count * f32x2
//!   indices   : u32 count, then count * u32
//!   active_layer : u32
//!   layer_count  : u32
//!   per layer:
//!     name_len u32 + utf8 bytes, visible u8, opacity f32,
//!     width u32, height u32, rgba_len u32, then raw RGBA bytes
//!
//! Version 2 appends a single `blend` byte after each layer's atlas bytes;
//! version 3 appends the layer's four material f32s (roughness, metallic,
//! emissive, ambient occlusion) after that blend byte; version 4 adds the
//! layer's height and bump-strength f32s after those; version 5 appends a
//! single `locked` byte; version 6 appends the layer's clearcoat, clearcoat
//! roughness, specular IOR and emissive color (RGBA) f32s after the locked
//! byte. Version 7 appends a mask block: a `has_mask` byte, and when it is
//! set a `mask_enabled` byte plus the mask atlas (rgba_len u32 + PNG bytes,
//! the layer's width and height). Version 8 appends a decal block: a
//! `has_decal` byte, and when set the decal image (width u32, height u32,
//! len u32 + PNG bytes), centre / normal / up (3 f32 each), size, rotation, stretch,
//! a flip byte, depth and fade (f32). Version 9 appends a material block:
//! a `has_pattern` byte, and when set the material name (len u32 + UTF-8),
//! its scale (f32) and the relief map (len u32 + PNG, the layer's size).
//! Version 10 appends, after the last layer, the document's pixel look: a
//! `has_look` byte and, when set, its settings (len u32 + MessagePack).
//! Older files load fine and default the missing pieces (`Normal` blend,
//! default material, flat height, default bump strength, unlocked, no coat,
//! neutral 1.5 IOR, white emission).
//!
//! The atlas bytes are embedded as PNGs (via the `image` crate) so a
//! multi-megabyte canvas stays small; on load they are decoded back into the
//! exact `width * height * 4` RGBA run.

use std::io::{self, Read, Write};

use crate::io::{BlendMode, Layer, MeshData, TextureData};

const MAGIC: &[u8; 9] = b"PIXFORGE\0";
const VERSION: u32 = 10;

struct Writer {
    buf: Vec<u8>,
}

impl Writer {
    fn new() -> Self {
        Self { buf: Vec::new() }
    }
    fn u32(&mut self, v: u32) {
        self.buf.extend_from_slice(&v.to_le_bytes());
    }
    fn f32(&mut self, v: f32) {
        self.buf.extend_from_slice(&v.to_le_bytes());
    }
    fn bytes(&mut self, b: &[u8]) {
        self.buf.extend_from_slice(b);
    }
}

struct Reader<'a> {
    cur: std::io::Cursor<&'a [u8]>,
}

impl<'a> Reader<'a> {
    fn new(data: &'a [u8]) -> Self {
        Self {
            cur: std::io::Cursor::new(data),
        }
    }
    fn u32(&mut self) -> io::Result<u32> {
        let mut b = [0u8; 4];
        self.cur.read_exact(&mut b)?;
        Ok(u32::from_le_bytes(b))
    }
    fn f32(&mut self) -> io::Result<f32> {
        let mut b = [0u8; 4];
        self.cur.read_exact(&mut b)?;
        Ok(f32::from_le_bytes(b))
    }
    /// Bytes still unread; used to bound lengths read from a hostile file
    /// before allocating anything sized from them.
    fn remaining(&self) -> usize {
        (self.cur.get_ref().len() as u64)
            .saturating_sub(self.cur.position())
            .min(usize::MAX as u64) as usize
    }
    fn bytes(&mut self, n: usize) -> io::Result<Vec<u8>> {
        if n > self.remaining() {
            return Err(io::Error::new(
                io::ErrorKind::UnexpectedEof,
                "length exceeds remaining project data",
            ));
        }
        let mut b = vec![0u8; n];
        self.cur.read_exact(&mut b)?;
        Ok(b)
    }
    fn string(&mut self) -> io::Result<String> {
        let len = self.u32()? as usize;
        let buf = self.bytes(len)?;
        String::from_utf8(buf)
            .map_err(|_| io::Error::new(io::ErrorKind::InvalidData, "bad utf8 string"))
    }
}

fn compress(width: u32, height: u32, rgba: &[u8]) -> io::Result<Vec<u8>> {
    use image::ImageEncoder;
    let mut buf = Vec::new();
    let enc = image::codecs::png::PngEncoder::new(&mut buf);
    enc.write_image(rgba, width, height, image::ExtendedColorType::Rgba8)
        .map_err(|e| io::Error::new(io::ErrorKind::InvalidData, e.to_string()))?;
    Ok(buf)
}

/// A length as the format's u32, failing instead of silently wrapping.
fn len_u32(n: usize) -> io::Result<u32> {
    u32::try_from(n)
        .map_err(|_| io::Error::new(io::ErrorKind::InvalidInput, "too large for project format"))
}

fn decompress(data: &[u8]) -> io::Result<Vec<u8>> {
    let img = image::load_from_memory(data)
        .map_err(|e| io::Error::new(io::ErrorKind::InvalidData, e.to_string()))?;
    Ok(img.to_rgba8().into_raw())
}

/// A layer scalar from the file, or the format's default if it is NaN or
/// infinite. Unlike geometry these have an obvious safe fallback, so a single
/// bad value doesn't cost the user the whole project.
fn finite_or(v: f32, default: f32) -> f32 {
    if v.is_finite() {
        v
    } else {
        default
    }
}

/// Bilinear resample of `tex` to exactly `w`x`h`.
fn resample(tex: &TextureData, w: u32, h: u32) -> io::Result<TextureData> {
    let img = image::RgbaImage::from_raw(tex.width, tex.height, tex.rgba.clone())
        .ok_or_else(|| io::Error::new(io::ErrorKind::InvalidData, "layer atlas size mismatch"))?;
    let out = image::imageops::resize(&img, w, h, image::imageops::FilterType::Triangle);
    Ok(TextureData {
        width: w,
        height: h,
        rgba: out.into_raw(),
    })
}

/// Reads a version-8 decal block; non-finite or degenerate placements are
/// rejected rather than projected.
fn read_decal(r: &mut Reader) -> io::Result<crate::decal::Decal> {
    let (iw, ih) = (r.u32()?, r.u32()?);
    if iw == 0 || ih == 0 || iw > 16384 || ih > 16384 {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            "bad decal image size",
        ));
    }
    let size = r.u32()? as usize;
    let rgba = decompress(&r.bytes(size)?)?;
    if rgba.len() as u64 != iw as u64 * ih as u64 * 4 {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            "decal image size mismatch",
        ));
    }
    let mut v3 = || -> io::Result<glam::Vec3> { Ok(glam::Vec3::new(r.f32()?, r.f32()?, r.f32()?)) };
    let (center, normal, up) = (v3()?, v3()?, v3()?);
    let (dsize, rotation, stretch) = (r.f32()?, r.f32()?, r.f32()?);
    let flip_x = r.bytes(1)?[0] != 0;
    let (depth, fade) = (r.f32()?, r.f32()?);
    let normal = normal.try_normalize();
    if !center.is_finite()
        || normal.is_none()
        || !up.is_finite()
        || !(dsize.is_finite() && dsize > 0.0)
    {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            "bad decal placement",
        ));
    }
    let image = std::sync::Arc::new(TextureData {
        width: iw,
        height: ih,
        rgba,
    });
    let mut d = crate::decal::Decal::new(image, center, normal.unwrap(), up, dsize);
    d.rotation = finite_or(rotation, 0.0);
    d.stretch = finite_or(stretch, 1.0).clamp(0.01, 100.0);
    d.flip_x = flip_x;
    d.depth = finite_or(depth, 0.5).clamp(0.01, 4.0);
    d.fade = finite_or(fade, 0.3).clamp(0.0, 1.0);
    Ok(d)
}

/// Serializes the full mesh + layer stack into the `.pixforge` binary format.
pub fn save_project(path: &str, mesh: &MeshData) -> io::Result<()> {
    let mut w = Writer::new();
    w.bytes(MAGIC);
    w.u32(VERSION);
    w.u32(len_u32(mesh.positions.len())?);
    for v in &mesh.positions {
        w.f32(v.x);
        w.f32(v.y);
        w.f32(v.z);
    }
    w.u32(len_u32(mesh.normals.len())?);
    for v in &mesh.normals {
        w.f32(v.x);
        w.f32(v.y);
        w.f32(v.z);
    }
    w.u32(len_u32(mesh.uvs.len())?);
    for (u, v) in &mesh.uvs {
        w.f32(*u);
        w.f32(*v);
    }
    w.u32(len_u32(mesh.indices.len())?);
    for i in &mesh.indices {
        w.u32(*i);
    }
    w.u32(len_u32(mesh.active_layer)?);
    w.u32(len_u32(mesh.layers.len())?);
    for layer in &mesh.layers {
        w.u32(len_u32(layer.name.len())?);
        w.bytes(layer.name.as_bytes());
        w.bytes(&[layer.visible as u8]);
        w.f32(layer.opacity);
        w.u32(layer.texture.width);
        w.u32(layer.texture.height);
        let compressed = compress(
            layer.texture.width,
            layer.texture.height,
            &layer.texture.rgba,
        )?;
        w.u32(len_u32(compressed.len())?);
        w.bytes(&compressed);
        w.bytes(&[layer.blend.to_byte()]);
        w.f32(layer.roughness);
        w.f32(layer.metallic);
        w.f32(layer.emissive);
        w.f32(layer.ambient_occlusion);
        w.f32(layer.height);
        w.f32(layer.bump_strength);
        w.bytes(&[layer.locked as u8]);
        w.f32(layer.clearcoat);
        w.f32(layer.clearcoat_roughness);
        w.f32(layer.specular_ior);
        w.f32(layer.emissive_color[0]);
        w.f32(layer.emissive_color[1]);
        w.f32(layer.emissive_color[2]);
        // A mask of the wrong size can't be composited; don't persist it.
        match layer
            .mask
            .as_ref()
            .filter(|m| m.width == layer.texture.width && m.height == layer.texture.height)
        {
            Some(mask) => {
                w.bytes(&[1, layer.mask_enabled as u8]);
                let compressed = compress(mask.width, mask.height, &mask.rgba)?;
                w.u32(len_u32(compressed.len())?);
                w.bytes(&compressed);
            }
            None => w.bytes(&[0]),
        }
        match layer.decal.as_ref() {
            Some(d) => {
                w.bytes(&[1]);
                w.u32(d.image.width);
                w.u32(d.image.height);
                let png = compress(d.image.width, d.image.height, &d.image.rgba)?;
                w.u32(len_u32(png.len())?);
                w.bytes(&png);
                for v in [d.center, d.normal, d.up] {
                    w.f32(v.x);
                    w.f32(v.y);
                    w.f32(v.z);
                }
                w.f32(d.size);
                w.f32(d.rotation);
                w.f32(d.stretch);
                w.bytes(&[d.flip_x as u8]);
                w.f32(d.depth);
                w.f32(d.fade);
            }
            None => w.bytes(&[0]),
        }
        match layer.pattern.as_ref().filter(|p| {
            p.height.width == layer.texture.width && p.height.height == layer.texture.height
        }) {
            Some(p) => {
                w.bytes(&[1]);
                w.u32(len_u32(p.material.len())?);
                w.bytes(p.material.as_bytes());
                w.f32(p.scale);
                let png = compress(p.height.width, p.height.height, &p.height.rgba)?;
                w.u32(len_u32(png.len())?);
                w.bytes(&png);
            }
            None => w.bytes(&[0]),
        }
    }

    match mesh.look.as_ref() {
        Some(look) => {
            let blob = rmp_serde::to_vec_named(&look.settings)
                .map_err(|e| io::Error::other(e.to_string()))?;
            w.bytes(&[1]);
            w.u32(len_u32(blob.len())?);
            w.bytes(&blob);
        }
        None => w.bytes(&[0]),
    }

    // Write beside the target and rename over it, so a crash or full disk
    // mid-save leaves the previous project intact instead of a truncated one.
    let tmp = format!("{path}.tmp");
    let written = (|| {
        let mut file = std::fs::File::create(&tmp)?;
        file.write_all(&w.buf)?;
        file.sync_all()
    })();
    if let Err(e) = written.and_then(|()| std::fs::rename(&tmp, path)) {
        let _ = std::fs::remove_file(&tmp);
        return Err(e);
    }
    Ok(())
}

/// Loads a `.pixforge` project back into a `MeshData`.
pub fn load_project(path: &str) -> io::Result<MeshData> {
    load_project_bytes(&std::fs::read(path)?)
}

/// `load_project` on bytes already in memory; the fuzz target's entry point.
pub fn load_project_bytes(data: &[u8]) -> io::Result<MeshData> {
    let mut r = Reader::new(data);
    if r.bytes(MAGIC.len())? != MAGIC {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            "not a pixforge project file",
        ));
    }
    let version = r.u32()?;
    if version == 0 || version > VERSION {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            "unsupported pixforge version",
        ));
    }

    let n_pos = r.u32()? as usize;
    // Validate each count against what the buffer still holds so a broken
    // header can't trigger a giant pre-allocation before the reads fail.
    if n_pos > r.remaining() / 12 {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            "position count exceeds file size",
        ));
    }
    let mut positions = Vec::with_capacity(n_pos);
    for _ in 0..n_pos {
        positions.push(glam::Vec3::new(r.f32()?, r.f32()?, r.f32()?));
    }
    let n_nrm = r.u32()? as usize;
    if n_nrm > r.remaining() / 12 {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            "normal count exceeds file size",
        ));
    }
    let mut normals = Vec::with_capacity(n_nrm);
    for _ in 0..n_nrm {
        normals.push(glam::Vec3::new(r.f32()?, r.f32()?, r.f32()?));
    }
    let n_uv = r.u32()? as usize;
    if n_uv > r.remaining() / 8 {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            "uv count exceeds file size",
        ));
    }
    let mut uvs = Vec::with_capacity(n_uv);
    for _ in 0..n_uv {
        uvs.push((r.f32()?, r.f32()?));
    }
    let n_idx = r.u32()? as usize;
    if n_idx > r.remaining() / 4 {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            "index count exceeds file size",
        ));
    }
    let mut indices = Vec::with_capacity(n_idx);
    for _ in 0..n_idx {
        indices.push(r.u32()?);
    }
    // Geometry can't be repaired sensibly, so a NaN or infinite coordinate
    // rejects the file: it would poison the bounds, camera fit and BVH.
    let vec_finite = |v: &glam::Vec3| v.is_finite();
    if !positions.iter().all(vec_finite)
        || !normals.iter().all(vec_finite)
        || !uvs.iter().all(|(u, v)| u.is_finite() && v.is_finite())
    {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            "non-finite vertex data",
        ));
    }
    if n_nrm != n_pos || n_uv != n_pos {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            "mismatched vertex counts",
        ));
    }
    if !indices.is_empty() && indices.len() % 3 != 0 {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            "non-triangle index count",
        ));
    }
    // Picking, painting and UV remake index `positions[i]` unchecked, so an
    // out-of-range index would panic (and abort, in release) on first hover.
    if indices.iter().any(|&i| i as usize >= n_pos) {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            "index out of range",
        ));
    }

    let active_layer = r.u32()? as usize;
    let layer_count = r.u32()? as usize;
    // Bare minimum fixed per-layer overhead (name length + visible + opacity +
    // width + height + compressed length) — an upper bound guard against a
    // corrupt count allocating an absurd `layers` vec.
    if layer_count > r.remaining() / 21 {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            "layer count exceeds file size",
        ));
    }
    let mut layers = Vec::with_capacity(layer_count);
    for _ in 0..layer_count {
        let name = r.string()?;
        let visible = r.bytes(1)?[0] != 0;
        let opacity = finite_or(r.f32()?, 1.0);
        let width = r.u32()?;
        let height = r.u32()?;
        let size = r.u32()? as usize;
        let compressed = r.bytes(size)?;
        let rgba = decompress(&compressed)?;
        // Compute the expected RGBA run in u64 so `width * height * 4` can't
        // wrap in u32 for absurd dimensions from a corrupt file.
        if rgba.len() as u64
            != (width as u64)
                .saturating_mul(height as u64)
                .saturating_mul(4)
        {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "layer atlas size mismatch",
            ));
        }
        let blend = if version >= 2 {
            BlendMode::from_byte(r.bytes(1)?[0])
        } else {
            BlendMode::Normal
        };
        let (roughness, metallic, emissive, ambient_occlusion) = if version >= 3 {
            (
                finite_or(r.f32()?, 0.55),
                finite_or(r.f32()?, 0.0),
                finite_or(r.f32()?, 0.0),
                finite_or(r.f32()?, 1.0),
            )
        } else {
            (0.55, 0.0, 0.0, 1.0)
        };
        let layer_height = if version >= 4 {
            finite_or(r.f32()?, 0.0)
        } else {
            0.0
        };
        let bump_strength = if version >= 4 {
            finite_or(r.f32()?, 2.0)
        } else {
            2.0
        };
        let locked = if version >= 5 {
            r.bytes(1)?[0] != 0
        } else {
            false
        };
        let (clearcoat, clearcoat_roughness, specular_ior) = if version >= 6 {
            (
                finite_or(r.f32()?, 0.0),
                finite_or(r.f32()?, 0.6),
                finite_or(r.f32()?, 1.5),
            )
        } else {
            (0.0, 0.6, 1.5)
        };
        let emissive_color = if version >= 6 {
            [
                finite_or(r.f32()?, 1.0),
                finite_or(r.f32()?, 1.0),
                finite_or(r.f32()?, 1.0),
            ]
        } else {
            [1.0, 1.0, 1.0]
        };
        let (mask, mask_enabled) = if version >= 7 && r.bytes(1)?[0] != 0 {
            let enabled = r.bytes(1)?[0] != 0;
            let size = r.u32()? as usize;
            let mask_rgba = decompress(&r.bytes(size)?)?;
            if mask_rgba.len() != rgba.len() {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidData,
                    "layer mask size mismatch",
                ));
            }
            (
                Some(TextureData {
                    width,
                    height,
                    rgba: mask_rgba,
                }),
                enabled,
            )
        } else {
            (None, true)
        };
        let decal = if version >= 8 && r.bytes(1)?[0] != 0 {
            Some(read_decal(&mut r)?)
        } else {
            None
        };
        let pattern = if version >= 9 && r.bytes(1)?[0] != 0 {
            let material = r.string()?;
            let scale = finite_or(r.f32()?, 1.0).clamp(0.01, 100.0);
            let size = r.u32()? as usize;
            let relief = decompress(&r.bytes(size)?)?;
            if relief.len() != rgba.len() {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidData,
                    "material relief size mismatch",
                ));
            }
            Some(std::sync::Arc::new(crate::io::LayerPattern {
                material,
                scale,
                height: TextureData {
                    width,
                    height,
                    rgba: relief,
                },
            }))
        } else {
            None
        };
        layers.push(Layer {
            name,
            visible,
            opacity,
            blend,
            locked,
            roughness,
            metallic,
            emissive,
            ambient_occlusion,
            height: layer_height,
            bump_strength,
            clearcoat,
            clearcoat_roughness,
            specular_ior,
            emissive_color,
            texture: TextureData {
                width,
                height,
                rgba,
            },
            mask,
            mask_enabled,
            decal,
            pattern,
        });
    }

    // The app keeps every layer the same size (Resize applies to all of them)
    // and compositing skips any layer that differs, so a mismatched layer from
    // an outside file would silently never show. Resample it to match instead.
    if let Some((w, h)) = layers.first().map(|l| (l.texture.width, l.texture.height)) {
        for layer in &mut layers[1..] {
            if (layer.texture.width, layer.texture.height) != (w, h) {
                layer.texture = resample(&layer.texture, w, h)?;
                if let Some(m) = layer.mask.as_mut() {
                    *m = resample(m, w, h)?;
                }
                if let Some(p) = layer.pattern.as_mut() {
                    let height = resample(&p.height, w, h)?;
                    std::sync::Arc::make_mut(p).height = height;
                }
            }
        }
    }

    // An unreadable look loses only the look, never the document.
    let look = if version >= 10 && r.remaining() > 0 && r.bytes(1)?[0] != 0 {
        let len = r.u32()? as usize;
        let blob = r.bytes(len)?;
        rmp_serde::from_slice::<crate::pixel::LookSettings>(&blob)
            .ok()
            .map(|s| std::sync::Arc::new(crate::pixel::Look::new(s, None)))
    } else {
        None
    };

    let active_layer = active_layer.min(layers.len().saturating_sub(1));
    Ok(MeshData {
        look,
        positions,
        normals,
        uvs,
        indices,
        layers,
        active_layer,
        dirty: None,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::io::{MeshData, TextureData};

    fn sample_mesh() -> MeshData {
        let mut mesh = MeshData::uv_sphere(0.6, 4, 6);
        mesh.layers = vec![
            Layer {
                mask: None,
                mask_enabled: true,
                decal: None,
                pattern: None,
                name: "Base".into(),
                visible: true,
                opacity: 1.0,
                blend: BlendMode::Normal,
                locked: false,
                roughness: 0.55,
                metallic: 0.0,
                emissive: 0.0,
                ambient_occlusion: 1.0,
                height: 0.4,
                bump_strength: 2.0,
                clearcoat: 1.0,
                clearcoat_roughness: 0.25,
                specular_ior: 1.9,
                emissive_color: [0.9, 0.2, 0.1],
                texture: TextureData {
                    width: 4,
                    height: 4,
                    rgba: (0..4 * 4 * 4).map(|i| (i * 7) as u8).collect(),
                },
            },
            Layer {
                // A bypassed mask: both the pixels and the flag must survive.
                mask: Some(TextureData {
                    width: 4,
                    height: 4,
                    rgba: (0..16u8).flat_map(|i| [255, 255, 255, i * 16]).collect(),
                }),
                mask_enabled: false,
                pattern: Some(std::sync::Arc::new(crate::io::LayerPattern {
                    material: "Rust".into(),
                    scale: 1.5,
                    height: TextureData {
                        width: 4,
                        height: 4,
                        rgba: (0..16u8).flat_map(|i| [0, 0, 0, i * 15]).collect(),
                    },
                })),
                decal: Some({
                    let mut d = crate::decal::Decal::new(
                        std::sync::Arc::new(TextureData {
                            width: 3,
                            height: 2,
                            rgba: (0..24u8).collect(),
                        }),
                        glam::Vec3::new(0.1, 0.2, 0.6),
                        glam::Vec3::Z,
                        glam::Vec3::Y,
                        0.4,
                    );
                    d.rotation = 1.25;
                    d.stretch = 0.6;
                    d.flip_x = true;
                    d.depth = 0.3;
                    d.fade = 0.7;
                    d
                }),
                name: "Paint 😀".into(), // unicode name survives the round trip
                visible: false,
                opacity: 0.35,
                blend: crate::io::BlendMode::Multiply,
                locked: true,
                roughness: 0.2,
                metallic: 0.8,
                emissive: 0.5,
                ambient_occlusion: 0.7,
                height: 0.0,
                bump_strength: 6.0,
                clearcoat: 0.0,
                clearcoat_roughness: 0.6,
                specular_ior: 1.5,
                emissive_color: [1.0, 1.0, 1.0],
                texture: TextureData {
                    width: 4,
                    height: 4,
                    rgba: [255, 0, 0, 128].repeat(16),
                },
            },
        ];
        mesh.active_layer = 1;
        mesh
    }

    #[test]
    fn round_trips_geometry_and_layers() {
        let mesh = sample_mesh();
        let path = std::env::temp_dir().join(format!(
            "pixforge_roundtrip_{}.pixforge",
            std::process::id()
        ));
        let ps = path.to_string_lossy().to_string();
        save_project(&ps, &mesh).expect("save");
        let loaded = load_project(&ps).expect("load");
        let _ = std::fs::remove_file(&path);

        assert_eq!(loaded.positions, mesh.positions);
        assert_eq!(loaded.normals, mesh.normals);
        assert_eq!(loaded.uvs, mesh.uvs);
        assert_eq!(loaded.indices, mesh.indices);
        assert_eq!(loaded.active_layer, mesh.active_layer);
        assert_eq!(loaded.layers.len(), mesh.layers.len());
        for (l, r) in loaded.layers.iter().zip(&mesh.layers) {
            assert_eq!(l.name, r.name);
            assert_eq!(l.visible, r.visible);
            assert_eq!(l.locked, r.locked);
            assert_eq!(l.opacity, r.opacity);
            assert_eq!(l.blend, r.blend);
            assert_eq!(l.height, r.height);
            assert_eq!(l.bump_strength, r.bump_strength);
            assert_eq!(l.clearcoat, r.clearcoat);
            assert_eq!(l.clearcoat_roughness, r.clearcoat_roughness);
            assert_eq!(l.specular_ior, r.specular_ior);
            assert_eq!(l.emissive_color, r.emissive_color);
            assert_eq!(l.texture.width, r.texture.width);
            assert_eq!(l.texture.height, r.texture.height);
            assert_eq!(l.texture.rgba, r.texture.rgba);
            assert_eq!(l.mask, r.mask);
            assert_eq!(l.mask_enabled, r.mask_enabled);
            assert_eq!(l.decal, r.decal);
            assert_eq!(l.pattern, r.pattern);
        }
        assert_eq!(loaded.layers[1].pattern.as_ref().unwrap().material, "Rust");
        assert!(loaded.layers[1].decal.is_some());
        assert!(loaded.layers[1].mask.is_some());
    }

    #[test]
    fn round_trips_the_pixel_look() {
        let mut mesh = sample_mesh();
        let settings = crate::pixel::LookSettings {
            enabled: true,
            pixel_size: 3,
            colors: crate::pixel::Colors::BitDepth,
            bits: 2,
            dither: crate::pixel::Dither::Noise,
            shading: crate::pixel::Shading {
                enabled: true,
                bands: 4,
                ..Default::default()
            },
            ..Default::default()
        };
        mesh.look = Some(std::sync::Arc::new(crate::pixel::Look::new(
            settings.clone(),
            None,
        )));
        let path =
            std::env::temp_dir().join(format!("pixforge_look_{}.pixforge", std::process::id()));
        let ps = path.to_string_lossy().to_string();
        save_project(&ps, &mesh).expect("save");
        let loaded = load_project(&ps).expect("load");
        let _ = std::fs::remove_file(&path);
        assert_eq!(loaded.look.expect("look loads").settings, settings);

        // A project without a look stays without one.
        mesh.look = None;
        save_project(&ps, &mesh).expect("save");
        let loaded = load_project(&ps).expect("load");
        let _ = std::fs::remove_file(&path);
        assert!(loaded.look.is_none());
    }

    #[test]
    fn a_broken_look_block_loses_only_the_look() {
        let mesh = sample_mesh();
        let path =
            std::env::temp_dir().join(format!("pixforge_badlook_{}.pixforge", std::process::id()));
        let ps = path.to_string_lossy().to_string();
        save_project(&ps, &mesh).expect("save");
        let saved = std::fs::read(&path).unwrap();
        let _ = std::fs::remove_file(&path);
        // Replace the trailing "no look" byte with a look of garbage.
        let mut bytes = saved.clone();
        assert_eq!(bytes.pop(), Some(0));
        bytes.push(1);
        bytes.extend_from_slice(&4u32.to_le_bytes());
        bytes.extend_from_slice(&[0xc1, 0xc1, 0xc1, 0xc1]);
        let loaded = load_project_bytes(&bytes).expect("document still loads");
        assert!(loaded.look.is_none());
        assert_eq!(loaded.layers.len(), mesh.layers.len());
        // And a version-9 file (no look block at all) loads as before.
        let mut v9 = saved;
        v9.pop();
        v9[MAGIC.len()..MAGIC.len() + 4].copy_from_slice(&9u32.to_le_bytes());
        assert!(load_project_bytes(&v9).expect("v9 loads").look.is_none());
    }

    #[test]
    fn rejects_a_mask_of_the_wrong_size() {
        let mut mesh = sample_mesh();
        mesh.layers[1].mask = Some(TextureData {
            width: 2,
            height: 2,
            rgba: vec![255; 16],
        });
        // A mismatched mask is dropped on save rather than written.
        let path = temp_path("mask_size");
        save_project(&path, &mesh).unwrap();
        let loaded = load_project(&path).unwrap();
        let _ = std::fs::remove_file(&path);
        assert!(loaded.layers[1].mask.is_none());
    }

    #[test]
    fn rejects_garbage_and_truncated_files() {
        // Wrong magic.
        let path = std::env::temp_dir().join(format!(
            "pixforge_bad_magic_{}.pixforge",
            std::process::id()
        ));
        std::fs::write(&path, b"not a project at all").expect("write");
        let ps = path.to_string_lossy().to_string();
        assert!(load_project(&ps).is_err());
        let _ = std::fs::remove_file(&path);

        // Valid header but cut-off body.
        let mesh = sample_mesh();
        let path2 = std::env::temp_dir().join(format!(
            "pixforge_truncated_{}.pixforge",
            std::process::id()
        ));
        save_project(&path2.to_string_lossy(), &mesh).expect("save");
        let bytes = std::fs::read(&path2).expect("read");
        std::fs::write(&path2, &bytes[..bytes.len() / 2]).expect("truncate");
        assert!(load_project(&path2.to_string_lossy()).is_err());
        let _ = std::fs::remove_file(&path2);
    }

    #[test]
    fn reads_v1_files_and_defaults_blend_to_normal() {
        // Minimal version-1 layout: empty mesh, no layers (so no per-layer
        // blend bytes).
        let mut b = Vec::new();
        b.extend_from_slice(MAGIC);
        b.extend_from_slice(&1u32.to_le_bytes());
        b.extend_from_slice(&0u32.to_le_bytes()); // positions
        b.extend_from_slice(&0u32.to_le_bytes()); // normals
        b.extend_from_slice(&0u32.to_le_bytes()); // uvs
        b.extend_from_slice(&0u32.to_le_bytes()); // indices
        b.extend_from_slice(&0u32.to_le_bytes()); // active layer
        b.extend_from_slice(&0u32.to_le_bytes()); // layer count
        let path =
            std::env::temp_dir().join(format!("pixforge_v1_{}.pixforge", std::process::id()));
        std::fs::write(&path, &b).expect("write v1");
        let loaded = load_project(&path.to_string_lossy()).expect("load v1");
        let _ = std::fs::remove_file(&path);
        assert!(loaded.layers.is_empty());
        assert_eq!(loaded.active_layer, 0);

        // A future version is rejected rather than misparsed.
        b[9..13].copy_from_slice(&999u32.to_le_bytes());
        let path2 =
            std::env::temp_dir().join(format!("pixforge_v999_{}.pixforge", std::process::id()));
        std::fs::write(&path2, &b).expect("write v999");
        assert!(load_project(&path2.to_string_lossy()).is_err());
        let _ = std::fs::remove_file(&path2);
    }

    #[test]
    fn rejects_huge_counts_and_atlas_overflow() {
        let tmp = |name: &str| -> String {
            std::env::temp_dir()
                .join(format!("{name}_{}.pixforge", std::process::id()))
                .to_string_lossy()
                .to_string()
        };

        // A position count dwarfing the remaining bytes must be rejected
        // (previously this reserved an absurd `Vec`).
        let mut b = Vec::new();
        b.extend_from_slice(MAGIC);
        b.extend_from_slice(&VERSION.to_le_bytes());
        b.extend_from_slice(&u32::MAX.to_le_bytes()); // positions, no data follows
        let p1 = tmp("pixforge_hugecount");
        std::fs::write(&p1, &b).expect("write");
        assert!(load_project(&p1).is_err());
        let _ = std::fs::remove_file(&p1);

        // A layer whose declared width*height*4 overflows u32 must be caught by
        // the u64 comparison (65535^2 * 4 wraps in u32).
        let mut b = Vec::new();
        b.extend_from_slice(MAGIC);
        b.extend_from_slice(&VERSION.to_le_bytes());
        b.extend_from_slice(&1u32.to_le_bytes()); // 1 position
        for v in [0.0f32, 0.0, 0.0] {
            b.extend_from_slice(&v.to_le_bytes());
        }
        b.extend_from_slice(&1u32.to_le_bytes()); // 1 normal
        for v in [0.0f32, 0.0, 0.0] {
            b.extend_from_slice(&v.to_le_bytes());
        }
        b.extend_from_slice(&1u32.to_le_bytes()); // 1 uv
        for v in [0.0f32, 0.0] {
            b.extend_from_slice(&v.to_le_bytes());
        }
        // One whole triangle, so the file gets past the index checks and the
        // rejection really comes from the atlas size comparison.
        b.extend_from_slice(&3u32.to_le_bytes()); // 3 indices
        for _ in 0..3 {
            b.extend_from_slice(&0u32.to_le_bytes());
        }
        b.extend_from_slice(&0u32.to_le_bytes()); // active layer
        b.extend_from_slice(&1u32.to_le_bytes()); // layer count
        b.extend_from_slice(&4u32.to_le_bytes()); // name len
        b.extend_from_slice(b"base");
        b.push(1); // visible
        b.extend_from_slice(&1.0f32.to_le_bytes()); // opacity
        b.extend_from_slice(&65535u32.to_le_bytes()); // width
        b.extend_from_slice(&65535u32.to_le_bytes()); // height
        let tiny = compress(2, 2, &[0, 0, 0, 255].repeat(4)).unwrap();
        b.extend_from_slice(&(tiny.len() as u32).to_le_bytes());
        b.extend_from_slice(&tiny); // a real 2x2 PNGS
        let p2 = tmp("pixforge_atlas_overflow");
        std::fs::write(&p2, &b).expect("write");
        let Err(err) = load_project(&p2) else {
            panic!("overflowing atlas must fail");
        };
        assert_eq!(err.to_string(), "layer atlas size mismatch");
        let _ = std::fs::remove_file(&p2);
    }

    #[test]
    fn rejects_out_of_range_index() {
        // A valid project whose triangle points past the vertex arrays must
        // fail to load: picking would otherwise index `positions` out of
        // bounds and abort the app on the first hover.
        let mut b = Vec::new();
        b.extend_from_slice(MAGIC);
        b.extend_from_slice(&VERSION.to_le_bytes());
        for stride in [3, 3, 2] {
            b.extend_from_slice(&3u32.to_le_bytes()); // positions / normals / uvs
            for _ in 0..3 * stride {
                b.extend_from_slice(&0.0f32.to_le_bytes());
            }
        }
        b.extend_from_slice(&3u32.to_le_bytes());
        for i in [0u32, 1, 99] {
            b.extend_from_slice(&i.to_le_bytes());
        }
        b.extend_from_slice(&0u32.to_le_bytes()); // active layer
        b.extend_from_slice(&0u32.to_le_bytes()); // no layers
        let path = std::env::temp_dir().join(format!(
            "pixforge_bad_index_{}.pixforge",
            std::process::id()
        ));
        std::fs::write(&path, &b).expect("write");
        let Err(err) = load_project(&path.to_string_lossy()) else {
            panic!("out-of-range index must fail");
        };
        assert_eq!(err.to_string(), "index out of range");
        let _ = std::fs::remove_file(&path);
    }

    #[test]
    fn save_replaces_existing_file_and_leaves_no_temp() {
        let path =
            std::env::temp_dir().join(format!("pixforge_atomic_{}.pixforge", std::process::id()));
        let ps = path.to_string_lossy().to_string();
        std::fs::write(&path, b"old contents").expect("write");
        save_project(&ps, &sample_mesh()).expect("save");
        assert!(load_project(&ps).is_ok());
        assert!(!std::path::Path::new(&format!("{ps}.tmp")).exists());
        let _ = std::fs::remove_file(&path);
    }

    fn temp_path(name: &str) -> String {
        std::env::temp_dir()
            .join(format!("{name}_{}.pixforge", std::process::id()))
            .to_string_lossy()
            .to_string()
    }

    #[test]
    fn resamples_mismatched_layers_to_the_first() {
        let mut mesh = sample_mesh();
        mesh.layers[1].texture = TextureData {
            width: 2,
            height: 3,
            rgba: [255, 0, 0, 128].repeat(6),
        };
        let ps = temp_path("pixforge_mismatch");
        save_project(&ps, &mesh).expect("save");
        let loaded = load_project(&ps).expect("load");
        let _ = std::fs::remove_file(&ps);
        let t = &loaded.layers[1].texture;
        assert_eq!((t.width, t.height), (4, 4));
        assert_eq!(t.rgba, [255, 0, 0, 128].repeat(16), "solid colour survives");
    }

    #[test]
    fn non_finite_values_reject_geometry_and_default_layer_scalars() {
        let mut mesh = sample_mesh();
        mesh.layers[0].opacity = f32::NAN;
        mesh.layers[0].roughness = f32::INFINITY;
        let ps = temp_path("pixforge_nan_layer");
        save_project(&ps, &mesh).expect("save");
        let loaded = load_project(&ps).expect("bad layer scalars still load");
        assert_eq!(loaded.layers[0].opacity, 1.0);
        assert_eq!(loaded.layers[0].roughness, 0.55);

        mesh.positions[0].x = f32::NAN;
        save_project(&ps, &mesh).expect("save");
        let Err(err) = load_project(&ps) else {
            panic!("NaN position must fail");
        };
        assert_eq!(err.to_string(), "non-finite vertex data");
        let _ = std::fs::remove_file(&ps);
    }
}
