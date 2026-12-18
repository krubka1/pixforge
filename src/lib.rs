//! PixForge as a library, so the binary, fuzz targets and any future benches
//! or integration tests share one build of the code. The modules stay private
//! and only what those callers need is exported: an unused `pub` item in a
//! library is never reported as dead code, so keeping the surface narrow keeps
//! that warning useful.

// `as_chunks` is the newer spelling of `chunks_exact(N)`; the ~90 pixel
// loops written the old way are correct, and clippy's own rewrite of them
// doesn't compile everywhere.
#![allow(clippy::chunks_exact_to_as_chunks)]

mod app;
mod bake;
mod brush;
mod brushes;
mod decal;
mod export;
mod io;
mod livelink;
mod materials;
mod paint;
mod palette;
mod pixel;
mod project;
mod recovery;
mod render;
mod smart;
mod ui_kit;
mod uv;

pub use app::PixForgeApp;
pub use brushes::generate_ship_pack;

/// Entry points for the `cargo fuzz` targets in `fuzz/`. Each feeds arbitrary
/// bytes to one untrusted-file parser and must never panic.
///
/// A parser that accepts a file is not the end of it: the out-of-range index
/// bug passed every loader check and only panicked on the first ray pick. So
/// accepted meshes are also run through what the app does with them first.
#[doc(hidden)]
pub mod fuzz {
    use crate::io::{LoadedModel, MeshData};

    pub fn project(data: &[u8]) {
        if let Ok(mesh) = crate::project::load_project_bytes(data) {
            exercise(&mesh);
        }
    }

    pub fn gltf(data: &[u8]) {
        if let LoadedModel::Mesh(mesh) = crate::io::load_gltf_slice(data) {
            exercise(&mesh);
        }
    }

    /// One Blender live-link message: first byte is the frame kind.
    pub fn livelink(data: &[u8]) {
        let Some((&kind, payload)) = data.split_first() else {
            return;
        };
        if let Ok(Some(crate::livelink::Incoming::Mesh { mesh, .. })) =
            crate::livelink::parse_message(kind, payload)
        {
            exercise(&mesh);
        }
    }

    pub fn gbr(data: &[u8]) {
        let _ = crate::brushes::parse_gbr(data);
    }

    pub fn palette(data: &[u8]) {
        let _ = crate::palette::parse_palette(data, "fuzz");
    }

    fn exercise(mesh: &MeshData) {
        let _ = mesh.flattened_atlas();
        let origin = glam::Vec3::new(0.0, 0.0, 5.0);
        for dir in [-glam::Vec3::Z, glam::Vec3::new(0.3, -0.2, -1.0)] {
            let _ = crate::paint::mesh_raycast(mesh, origin, dir);
        }
        let _ = crate::paint::uv_island_mask(mesh, (0.5, 0.5));
        let _ = crate::paint::triangle_components_mesh(&mesh.positions, &mesh.indices);
    }
}
