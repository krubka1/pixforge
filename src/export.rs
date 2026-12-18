//! Texture-set export: the flattened layer stack written out as separate PNG
//! maps, packed and named for a target engine, the way a texture painter's
//! export presets work.
//!
//! Every preset reads the same four composites (albedo, material, height,
//! extras) and only differs in which channels go into which file, the normal
//! map's green convention (OpenGL +Y for glTF, Unity and Godot; DirectX -Y
//! for Unreal) and the file names.

use std::path::{Path, PathBuf};

use crate::io::{
    emissive_from_maps, normal_map_from_height, orm_from_material, png_bytes, MeshData, TextureData,
};

#[derive(Debug, Clone, Copy, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub enum ExportPreset {
    /// glTF 2.0 / Godot / Three.js: ORM packing, OpenGL normals.
    Gltf,
    /// Unreal Engine: ORM packing, DirectX normals, `T_` prefix.
    Unreal,
    /// Unity URP / Built-in: metallic + smoothness in one map, separate AO.
    UnityUrp,
    /// Unity HDRP: the Lit shader's mask map (metallic, AO, detail, smoothness).
    UnityHdrp,
    /// One greyscale file per channel, for anything else.
    Separate,
}

impl ExportPreset {
    pub const ALL: [ExportPreset; 5] = [
        ExportPreset::Gltf,
        ExportPreset::Unreal,
        ExportPreset::UnityUrp,
        ExportPreset::UnityHdrp,
        ExportPreset::Separate,
    ];

    pub fn name(self) -> &'static str {
        match self {
            ExportPreset::Gltf => "glTF / Godot (ORM)",
            ExportPreset::Unreal => "Unreal Engine",
            ExportPreset::UnityUrp => "Unity URP / Built-in",
            ExportPreset::UnityHdrp => "Unity HDRP",
            ExportPreset::Separate => "Separate channels",
        }
    }

    pub fn description(self) -> &'static str {
        match self {
            ExportPreset::Gltf => {
                "BaseColor, OcclusionRoughnessMetallic, Normal (OpenGL), Emissive"
            }
            ExportPreset::Unreal => {
                "T_BaseColor, T_OcclusionRoughnessMetallic, T_Normal (DirectX), T_Emissive"
            }
            ExportPreset::UnityUrp => {
                "BaseMap, MetallicSmoothness, Normal (OpenGL), Occlusion, Emission"
            }
            ExportPreset::UnityHdrp => "BaseMap, MaskMap (M·AO·D·S), Normal (OpenGL), Emission",
            ExportPreset::Separate => {
                "BaseColor, Roughness, Metallic, AO, Height, Normal (OpenGL), Emissive"
            }
        }
    }
}

/// One output file: its name (with extension) and RGBA pixels at the set's
/// size.
pub struct ExportMap {
    pub file_name: String,
    pub rgba: Vec<u8>,
}

/// The maps a preset produces, all `width` x `height`.
pub struct TextureSet {
    pub width: u32,
    pub height: u32,
    pub maps: Vec<ExportMap>,
}

/// Builds every map of `preset` from the mesh's layer stack. `base` names the
/// set (sanitized for the file system). `None` when there are no visible
/// layers to export.
pub fn texture_set(mesh: &MeshData, preset: ExportPreset, base: &str) -> Option<TextureSet> {
    let albedo = mesh.flattened_atlas()?;
    let (w, h) = (albedo.width, albedo.height);
    if w == 0 || h == 0 {
        return None;
    }
    let n = (w * h) as usize;
    let sheet = |seed: [u8; 4]| TextureData {
        width: w,
        height: h,
        rgba: seed.repeat(n),
    };
    // With every layer hidden the albedo is still returned (transparent), but
    // the material composites aren't: fall back to their seed values.
    let material = mesh
        .flattened_material_atlas()
        .unwrap_or_else(|| sheet([140, 0, 0, 255]));
    let height = mesh
        .flattened_height_atlas()
        .unwrap_or_else(|| sheet([128, 0, 0, 85]));

    // Per-texel channel views of the composites.
    let grey = |f: &dyn Fn(usize) -> u8| -> Vec<u8> {
        let mut out = vec![255u8; n * 4];
        for (i, px) in out.chunks_exact_mut(4).enumerate() {
            let v = f(i * 4);
            px[..3].copy_from_slice(&[v, v, v]);
        }
        out
    };
    let roughness = |i: usize| material.rgba[i];
    let metallic = |i: usize| material.rgba[i + 1];
    let ao = |i: usize| material.rgba[i + 3];
    let smoothness = |i: usize| 255 - material.rgba[i];

    let normal_gl = normal_map_from_height(&height);
    let normal_dx = || {
        let mut v = normal_gl.clone();
        for px in v.chunks_exact_mut(4) {
            px[1] = 255 - px[1];
        }
        v
    };
    let emissive = emissive_from_maps(&albedo, &material);

    let base = sanitize(base);
    let file = |suffix: &str| format!("{base}_{suffix}.png");
    let map = |file_name: String, rgba: Vec<u8>| ExportMap { file_name, rgba };

    let maps = match preset {
        ExportPreset::Gltf => vec![
            map(file("BaseColor"), albedo.rgba.clone()),
            map(
                file("OcclusionRoughnessMetallic"),
                orm_from_material(&material),
            ),
            map(file("Normal"), normal_gl.clone()),
            map(file("Emissive"), emissive),
        ],
        ExportPreset::Unreal => {
            let file = |suffix: &str| format!("T_{base}_{suffix}.png");
            vec![
                map(file("BaseColor"), albedo.rgba.clone()),
                map(
                    file("OcclusionRoughnessMetallic"),
                    orm_from_material(&material),
                ),
                map(file("Normal"), normal_dx()),
                map(file("Emissive"), emissive),
            ]
        }
        ExportPreset::UnityUrp => {
            // Unity's metallic workflow reads metallic from R and smoothness
            // from A of the same map.
            let mut ms = vec![0u8; n * 4];
            for (i, px) in ms.chunks_exact_mut(4).enumerate() {
                let j = i * 4;
                let m = metallic(j);
                px.copy_from_slice(&[m, m, m, smoothness(j)]);
            }
            vec![
                map(file("BaseMap"), albedo.rgba.clone()),
                map(file("MetallicSmoothness"), ms),
                map(file("Normal"), normal_gl.clone()),
                map(file("Occlusion"), grey(&ao)),
                map(file("Emission"), emissive),
            ]
        }
        ExportPreset::UnityHdrp => {
            // HDRP Lit mask map: R metallic, G occlusion, B detail mask, A
            // smoothness. The detail mask is white (Unity's default), so a
            // detail map added later in the engine applies everywhere.
            let mut mask = vec![0u8; n * 4];
            for (i, px) in mask.chunks_exact_mut(4).enumerate() {
                let j = i * 4;
                px.copy_from_slice(&[metallic(j), ao(j), 255, smoothness(j)]);
            }
            vec![
                map(file("BaseMap"), albedo.rgba.clone()),
                map(file("MaskMap"), mask),
                map(file("Normal"), normal_gl.clone()),
                map(file("Emission"), emissive),
            ]
        }
        ExportPreset::Separate => vec![
            map(file("BaseColor"), albedo.rgba.clone()),
            map(file("Roughness"), grey(&roughness)),
            map(file("Metallic"), grey(&metallic)),
            map(file("AmbientOcclusion"), grey(&ao)),
            // Signed height, 128 = the untouched surface.
            map(file("Height"), grey(&|i| height.rgba[i])),
            map(file("Normal"), normal_gl.clone()),
            map(file("Emissive"), emissive),
        ],
    };
    Some(TextureSet {
        width: w,
        height: h,
        maps,
    })
}

/// Writes `preset`'s maps into `dir` as PNGs and returns the written paths.
pub fn export_texture_set(
    dir: &Path,
    base: &str,
    mesh: &MeshData,
    preset: ExportPreset,
) -> std::io::Result<Vec<PathBuf>> {
    let set = texture_set(mesh, preset, base).ok_or_else(|| {
        std::io::Error::new(
            std::io::ErrorKind::InvalidData,
            "nothing to export: no layers",
        )
    })?;
    std::fs::create_dir_all(dir)?;
    let mut written = Vec::with_capacity(set.maps.len());
    for m in &set.maps {
        let png = png_bytes(set.width, set.height, &m.rgba);
        if png.is_empty() {
            return Err(std::io::Error::other(format!(
                "failed to encode {}",
                m.file_name
            )));
        }
        let path = dir.join(&m.file_name);
        std::fs::write(&path, png)?;
        written.push(path);
    }
    Ok(written)
}

/// A file-name stem from a document name: path separators, reserved and
/// control characters become `_`, so the set can never land outside `dir`.
fn sanitize(name: &str) -> String {
    let stem: String = name
        .trim()
        .chars()
        .map(|c| {
            if c.is_alphanumeric() || matches!(c, '-' | '_' | ' ' | '.') {
                c
            } else {
                '_'
            }
        })
        .collect();
    let stem = stem
        .trim_matches(|c| c == '.' || c == ' ')
        .replace(' ', "_");
    if stem.is_empty() {
        "Texture".to_string()
    } else {
        stem.chars().take(64).collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::io::Layer;

    fn painted_mesh() -> MeshData {
        let mut mesh = MeshData::uv_sphere(0.5, 4, 6);
        let mut layer = Layer::blank("Base", 4, 4, [200, 100, 50, 255]);
        layer.roughness = 0.2;
        layer.metallic = 1.0;
        layer.emissive = 0.5;
        mesh.layers = vec![layer];
        mesh
    }

    fn find<'a>(set: &'a TextureSet, name: &str) -> &'a ExportMap {
        set.maps
            .iter()
            .find(|m| m.file_name == name)
            .unwrap_or_else(|| panic!("no {name}"))
    }

    #[test]
    fn every_preset_writes_full_size_maps() {
        let mesh = painted_mesh();
        for p in ExportPreset::ALL {
            let set = texture_set(&mesh, p, "crate").unwrap();
            assert_eq!((set.width, set.height), (4, 4));
            assert!(set.maps.len() >= 4, "{p:?}");
            for m in &set.maps {
                assert_eq!(m.rgba.len(), 4 * 4 * 4, "{}", m.file_name);
                assert!(m.file_name.ends_with(".png"));
            }
        }
    }

    #[test]
    fn channels_are_packed_per_engine() {
        let mesh = painted_mesh();
        let r = (0.2f32 * 255.0).round() as u8;

        let gltf = texture_set(&mesh, ExportPreset::Gltf, "a").unwrap();
        let orm = &find(&gltf, "a_OcclusionRoughnessMetallic.png").rgba;
        assert_eq!(&orm[..3], &[255, r, 255]);
        let e = &find(&gltf, "a_Emissive.png").rgba;
        // The paint (200, 100, 50) glows in its own colour at half strength.
        // (Strength is stored /3 in a byte, so allow rounding.)
        for (got, want) in e[..4].iter().zip([100u8, 50, 25, 255]) {
            assert!(got.abs_diff(want) <= 2, "{:?}", &e[..4]);
        }

        let urp = texture_set(&mesh, ExportPreset::UnityUrp, "a").unwrap();
        assert_eq!(
            find(&urp, "a_MetallicSmoothness.png").rgba[..4],
            [255, 255, 255, 255 - r]
        );

        let hdrp = texture_set(&mesh, ExportPreset::UnityHdrp, "a").unwrap();
        assert_eq!(
            find(&hdrp, "a_MaskMap.png").rgba[..4],
            [255, 255, 255, 255 - r]
        );

        let ue = texture_set(&mesh, ExportPreset::Unreal, "a").unwrap();
        assert!(ue.maps.iter().all(|m| m.file_name.starts_with("T_a_")));
    }

    #[test]
    fn unreal_normals_flip_green() {
        let mut mesh = painted_mesh();
        // A height ramp so the normal map isn't flat.
        mesh.layers[0].height = 1.0;
        mesh.layers[0].texture = TextureData {
            width: 4,
            height: 4,
            rgba: (0..16u32)
                .flat_map(|i| [255, 255, 255, if i / 4 < 2 { 255 } else { 0 }])
                .collect(),
        };
        let gl = texture_set(&mesh, ExportPreset::Gltf, "a").unwrap();
        let dx = texture_set(&mesh, ExportPreset::Unreal, "a").unwrap();
        let ngl = &find(&gl, "a_Normal.png").rgba;
        let ndx = &find(&dx, "T_a_Normal.png").rgba;
        assert!(ngl.chunks_exact(4).any(|p| p[1] != 128), "ramp must tilt");
        for (a, b) in ngl.chunks_exact(4).zip(ndx.chunks_exact(4)) {
            assert_eq!((a[0], a[2]), (b[0], b[2]));
            assert_eq!(a[1], 255 - b[1]);
        }
    }

    #[test]
    fn names_cannot_escape_the_folder() {
        for (input, want) in [
            ("../../etc/passwd", "_.._etc_passwd"),
            ("my crate", "my_crate"),
            ("   ", "Texture"),
            ("a\\b:c", "a_b_c"),
        ] {
            assert_eq!(sanitize(input), want, "{input:?}");
        }
    }

    #[test]
    fn writes_files_to_disk() {
        let dir = std::env::temp_dir().join(format!("pixforge-export-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        let paths =
            export_texture_set(&dir, "box", &painted_mesh(), ExportPreset::Separate).unwrap();
        assert_eq!(paths.len(), 7);
        for p in &paths {
            assert!(p.starts_with(&dir));
            let img = image::open(p).unwrap();
            assert_eq!((img.width(), img.height()), (4, 4));
        }
        let _ = std::fs::remove_dir_all(&dir);
    }
}
