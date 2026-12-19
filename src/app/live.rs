//! App side of the Blender live link (`crate::livelink`): starting and
//! stopping the server, adopting Blender's object as the document, swapping
//! in its geometry as it changes, and streaming the painted maps back.

use std::hash::{Hash, Hasher};
use std::time::{Duration, Instant};

use super::*;
use crate::io::TextureData;
use crate::livelink::{Incoming, LiveLink};
use crate::ui_kit;

/// The Blender add-on, shipped inside the binary so it can be saved from the
/// Live Link menu.
const ADDON_SOURCE: &str = include_str!("../../blender/pixforge_livelink.py");

/// Quiet time between texture sends: right after an edit when idle, and a
/// slower cadence while a stroke is still going.
const SEND_IDLE: Duration = Duration::from_millis(120);
const SEND_STROKE: Duration = Duration::from_millis(400);

pub(super) struct LiveState {
    link: Option<LiveLink>,
    port: u16,
    /// Longest side of the maps sent to Blender (0 = the atlas size).
    max_side: u32,
    /// Blender object the open document is linked to.
    object: Option<String>,
    /// Name the add-on reported when it connected.
    client: Option<String>,
    /// Set when the connected add-on is older than the one bundled here:
    /// what to tell the user.
    outdated: Option<String>,
    /// Base-colour image Blender sent for an object, used as its first layer.
    seed: Option<(String, TextureData)>,
    /// A new object waiting for "replace the current document?".
    pending: Option<(String, MeshData)>,
    /// Object the user chose not to load (ignored until it reconnects).
    declined: Option<String>,
    /// Geometry that arrived mid-stroke, applied when the stroke ends.
    deferred: Option<MeshData>,
    sent: Option<u64>,
    last_send: Instant,
}

impl Default for LiveState {
    fn default() -> Self {
        Self {
            link: None,
            port: crate::livelink::DEFAULT_PORT,
            max_side: 2048,
            object: None,
            client: None,
            outdated: None,
            seed: None,
            pending: None,
            declined: None,
            deferred: None,
            sent: None,
            last_send: Instant::now(),
        }
    }
}

impl LiveState {
    /// The open document is a Blender object and Blender is connected.
    pub(super) fn linked_and_connected(&self) -> bool {
        self.object.is_some() && self.is_connected()
    }

    /// The open document came from Blender (connected or not).
    pub(super) fn is_linked(&self) -> bool {
        self.object.is_some()
    }

    pub(super) fn request_unwrap(&self, angle_limit: f32, margin: f32) {
        if let Some(link) = self.link.as_ref() {
            link.request_unwrap(angle_limit, margin);
        }
    }

    pub(super) fn is_running(&self) -> bool {
        self.link.is_some()
    }

    pub(super) fn is_connected(&self) -> bool {
        self.link.as_ref().is_some_and(|l| l.is_connected())
    }

    /// The document stops being Blender's (another model or project opened).
    pub(super) fn unlink_document(&mut self) {
        self.object = None;
        self.deferred = None;
        self.sent = None;
    }
}

fn start(core: &mut Core, ctx: &egui::Context) {
    let ctx = ctx.clone();
    match LiveLink::start(core.live.port, move || ctx.request_repaint()) {
        Ok(link) => {
            core.status = format!(
                "Live link listening on 127.0.0.1:{} — press Connect in Blender's PixForge panel",
                link.port()
            );
            core.live.link = Some(link);
        }
        Err(e) => {
            core.status = format!(
                "Could not start the live link on port {}: {e}",
                core.live.port
            )
        }
    }
}

fn stop(core: &mut Core) {
    core.live.link = None;
    core.live.client = None;
    core.live.pending = None;
    core.live.deferred = None;
    core.status = "Live link stopped".to_string();
}

/// Handles everything that arrived from Blender and sends the maps back when
/// the painting changed. Runs once per frame.
pub(super) fn tick(core: &mut Core, ctx: &egui::Context) {
    let Some(link) = core.live.link.as_ref() else {
        return;
    };
    for msg in link.poll() {
        match msg {
            Incoming::Connected { client } => {
                core.live.outdated = outdated_addon_message(&client);
                core.status = match &core.live.outdated {
                    Some(warn) => warn.clone(),
                    None => format!("{client} connected over the live link"),
                };
                core.live.client = Some(client);
                core.live.declined = None;
                core.live.sent = None;
            }
            Incoming::Disconnected { reason } => {
                core.status = format!("Live link: {reason}");
                core.live.client = None;
                core.live.outdated = None;
                core.live.pending = None;
            }
            Incoming::Image { object, texture } => core.live.seed = Some((object, texture)),
            // While an unwrap is out, Blender's own change notification can
            // race ahead of its answer; the UNWRAPPED reply carries the same
            // geometry and moves the paint, so the plain update is skipped.
            Incoming::Mesh { .. } if core.uv.awaiting_blender => {}
            Incoming::Mesh { object, mesh } => receive_mesh(core, object, mesh),
            Incoming::Unwrapped { object, mesh } => {
                core.uv.awaiting_blender = false;
                if core.live.object.as_deref() == Some(object.as_str()) {
                    super::uvfix::replace_geometry_rebaking(
                        core,
                        mesh,
                        "Blender's Smart UV Project",
                    );
                }
            }
            Incoming::Status(text) => {
                core.uv.awaiting_blender = false;
                core.status = format!("Blender: {text}");
            }
        }
    }

    let stroking = core.stroke.is_some() || core.stroke_2d.is_some();
    if !stroking {
        if let Some(geom) = core.live.deferred.take() {
            update_geometry(core, geom);
        }
    }

    if !core.live.is_connected() || core.live.object.is_none() {
        return;
    }
    let Some(mesh) = core.mesh.as_ref() else {
        return;
    };
    let sig = content_signature(core, mesh);
    if core.live.sent == Some(sig) {
        return;
    }
    let wait = if stroking { SEND_STROKE } else { SEND_IDLE };
    let since = core.live.last_send.elapsed();
    if since < wait {
        ctx.request_repaint_after(wait - since);
        return;
    }
    let max = core.live.max_side;
    let layers = mesh.layers.iter().map(|l| l.scaled_copy(max)).collect();
    if let Some(link) = core.live.link.as_ref() {
        link.send_layers(layers, max, mesh.look.clone());
    }
    core.live.sent = Some(sig);
    core.live.last_send = Instant::now();
}

/// Cheap identity of what the maps would show: the edit and preview
/// counters (every stroke, fill and layer op bumps one) plus every layer's
/// scalar properties, which slider drags change without recording history.
fn content_signature(core: &Core, mesh: &MeshData) -> u64 {
    let mut h = std::collections::hash_map::DefaultHasher::new();
    (core.history.edits, core.preview_gen, mesh.layers.len()).hash(&mut h);
    // A new look is a new Arc: compare by identity.
    mesh.look
        .as_ref()
        .map(|l| Arc::as_ptr(l) as usize)
        .hash(&mut h);
    for l in &mesh.layers {
        (
            l.visible,
            l.blend.to_byte(),
            l.mask_enabled,
            l.mask.is_some(),
        )
            .hash(&mut h);
        for v in [
            l.opacity,
            l.roughness,
            l.metallic,
            l.emissive,
            l.ambient_occlusion,
            l.height,
            l.bump_strength,
            l.clearcoat,
            l.clearcoat_roughness,
            l.specular_ior,
            l.emissive_color[0],
            l.emissive_color[1],
            l.emissive_color[2],
        ] {
            v.to_bits().hash(&mut h);
        }
    }
    h.finish()
}

fn receive_mesh(core: &mut Core, object: String, geom: MeshData) {
    let linked = core.live.object.as_deref() == Some(object.as_str()) && core.mesh.is_some();
    if linked {
        if core.stroke.is_some() || core.stroke_2d.is_some() {
            core.live.deferred = Some(geom);
        } else {
            update_geometry(core, geom);
        }
    } else if core.live.declined.as_deref() == Some(object.as_str()) {
        // The user kept their document; ignore this object's updates.
    } else if core.mesh.is_some() && core.history.can_undo() {
        core.live.pending = Some((object, geom));
    } else {
        adopt(core, object, geom);
    }
}

/// Makes Blender's object the document: its geometry, and one layer seeded
/// with its base-colour image if it sent one.
fn adopt(core: &mut Core, object: String, mut mesh: MeshData) {
    let layer = match core.live.seed.take() {
        Some((name, tex)) if name == object => {
            let tex = if tex.width.max(tex.height) > 4096 {
                crate::io::resize_atlas(&tex, 4096)
            } else {
                tex
            };
            crate::io::Layer::new("Base Color (Blender)", tex)
        }
        _ => {
            let r = core.atlas_res;
            crate::io::Layer::blank("Layer 1", r, r, [200, 200, 200, 255])
        }
    };
    mesh.layers = vec![layer];
    mesh.active_layer = 0;
    let center = mesh_center(&mesh);
    core.renderer.set_mesh(&mesh);
    crate::paint::prewarm_mesh(&mesh);
    core.smart.invalidate();
    core.bounds_radius = mesh_bounds_radius(&mesh, center);
    core.center = center;
    core.mesh = Some(mesh);
    core.needs_fit = true;
    core.canvas2d.refit();
    core.needs_texture_upload = true;
    core.needs_material_upload = true;
    core.preview_gen += 1;
    core.stroke = None;
    core.stroke_2d = None;
    core.hover_unwrap = None;
    core.edit_mask = false;
    core.history.clear();
    core.doc_name = Some(format!("{object} · Blender"));
    core.project_path = None;
    core.status = format!("Linked to Blender object {object} — paint and watch it update");
    core.live.object = Some(object);
    core.live.deferred = None;
    core.live.sent = None;
}

/// Swaps in new geometry for the linked object and keeps every layer: paint
/// lives in UV space, so it stays where the UVs put it.
fn update_geometry(core: &mut Core, geom: MeshData) {
    let Some(mesh) = core.mesh.as_mut() else {
        return;
    };
    // Add-ons before 1.1.0 send the mesh again after every texture update,
    // unchanged. Rebuilding for it re-projects the decals, which counts as
    // an edit, which sends textures, which brings the mesh back: a loop
    // that kept the app busy for as long as Blender stayed linked.
    if same_geometry(mesh, &geom) {
        return;
    }
    mesh.positions = geom.positions;
    mesh.normals = geom.normals;
    mesh.uvs = geom.uvs;
    mesh.indices = geom.indices;
    mesh.dirty = None;
    core.renderer.set_mesh(mesh);
    crate::paint::prewarm_mesh(mesh);
    core.center = mesh_center(mesh);
    core.bounds_radius = mesh_bounds_radius(mesh, core.center);
    core.smart.invalidate();
    core.hover_unwrap = None;
    core.needs_material_upload = true;
    let tris = mesh.indices.len() / 3;
    super::decals::rerender_all(core);
    core.status = format!(
        "Updated geometry from Blender ({} triangles)",
        super::shell::group_thousands(tris)
    );
}

/// Whether `geom` would change nothing about `mesh`'s surface or UVs.
fn same_geometry(mesh: &MeshData, geom: &MeshData) -> bool {
    mesh.indices == geom.indices
        && mesh.uvs == geom.uvs
        && mesh.positions == geom.positions
        && mesh.normals == geom.normals
}

/// "Blender sent a new object — replace the document?"
pub(super) fn confirm_modal(ctx: &egui::Context, core: &mut Core) {
    let Some((object, _)) = core.live.pending.as_ref() else {
        return;
    };
    let object = object.clone();
    let mut choice = None;
    egui::Modal::new(Id::new("live_link_replace")).show(ctx, |ui| {
        ui.set_max_width(360.0);
        ui.heading(format!("Paint “{object}” from Blender?"));
        ui.add_space(4.0);
        ui.label(
            "Blender linked a new object. Loading it replaces the open document \
             and its undo history; save it first if you want to keep it.",
        );
        ui.add_space(10.0);
        ui.horizontal(|ui| {
            if ui_kit::button(ui, "Load from Blender", ui_kit::Btn::Danger).clicked() {
                choice = Some(true);
            }
            if ui_kit::button(ui, "Keep my document", ui_kit::Btn::Normal).clicked()
                || ui.input(|i| i.key_pressed(egui::Key::Escape))
            {
                choice = Some(false);
            }
        });
    });
    match choice {
        Some(true) => {
            if let Some((object, mesh)) = core.live.pending.take() {
                adopt(core, object, mesh);
            }
        }
        Some(false) => {
            core.live.pending = None;
            core.live.declined = Some(object.clone());
            core.status = format!("Kept the document; ignoring {object} from Blender");
        }
        None => {}
    }
}

/// Contents of the top-bar "Live Link" menu.
pub(super) fn menu_ui(ui: &mut Ui, core: &mut Core) {
    let pal = UiPalette::of(ui);
    ui.set_min_width(260.0);
    let running = core.live.is_running();
    let state = if !running {
        "Off".to_string()
    } else if let Some(client) = core
        .live
        .client
        .as_deref()
        .filter(|_| core.live.is_connected())
    {
        match core.live.object.as_deref() {
            Some(o) => format!("{client} · painting {o}"),
            None => format!("{client} · no object linked yet"),
        }
    } else {
        "Waiting for Blender…".to_string()
    };
    ui.label(egui::RichText::new(state).color(pal.chrome_text_weak));
    if let Some(warn) = core
        .live
        .outdated
        .as_deref()
        .filter(|_| core.live.is_connected())
    {
        ui.label(egui::RichText::new(warn).color(ui.visuals().warn_fg_color));
    }
    ui.separator();
    if running {
        if ui.button("Stop Live Link").clicked() {
            ui.close();
            stop(core);
        }
    } else {
        ui.horizontal(|ui| {
            ui.label("Port");
            ui.add(egui::DragValue::new(&mut core.live.port).range(1024..=65535));
        });
        if ui
            .button("Start Live Link")
            .on_hover_text("Listen for the Blender add-on on this computer (127.0.0.1 only)")
            .clicked()
        {
            ui.close();
            start(core, ui.ctx());
        }
    }
    ui.horizontal(|ui| {
        ui.label("Send maps at");
        let label = |s: u32| {
            if s == 0 {
                "Full size".to_string()
            } else {
                format!("{s} px")
            }
        };
        egui::ComboBox::from_id_salt("live_max_side")
            .selected_text(label(core.live.max_side))
            .show_ui(ui, |ui| {
                for s in [0, 4096, 2048, 1024, 512] {
                    if ui
                        .selectable_value(&mut core.live.max_side, s, label(s))
                        .changed()
                    {
                        core.live.sent = None;
                    }
                }
            });
    })
    .response
    .on_hover_text(
        "Smaller maps update Blender faster while you paint; exports are always full size",
    );
    ui.separator();
    if ui
        .button("Save Blender Add-on…")
        .on_hover_text(
            "Save pixforge_livelink.py, then in Blender: Edit › Preferences › Add-ons › \
             Install from Disk",
        )
        .clicked()
    {
        ui.close();
        save_addon(core);
    }
}

/// `major.minor.patch` from the bundled add-on's `bl_info`.
fn bundled_addon_version() -> Option<(u32, u32, u32)> {
    let line = ADDON_SOURCE
        .lines()
        .find(|l| l.trim_start().starts_with("\"version\":"))?;
    let inner = line.split_once('(')?.1.split_once(')')?.0;
    parse_version(inner, ',')
}

fn parse_version(s: &str, sep: char) -> Option<(u32, u32, u32)> {
    let mut it = s.split(sep).map(|p| p.trim().parse::<u32>());
    let v = (it.next()?.ok()?, it.next()?.ok()?, it.next()?.ok()?);
    Some(v)
}

/// The warning to show when the add-on that connected (`client` is its
/// HELLO text, "Blender 5.3.1 · add-on 1.1.1") is older than the bundled
/// one. Add-ons before 1.1.1 don't report a version at all.
fn outdated_addon_message(client: &str) -> Option<String> {
    let bundled = bundled_addon_version()?;
    let theirs = client
        .rsplit_once("add-on ")
        .and_then(|(_, v)| parse_version(v, '.'));
    if theirs.is_some_and(|v| v >= bundled) {
        return None;
    }
    let (a, b, c) = bundled;
    let have = match theirs {
        Some((x, y, z)) => format!("add-on {x}.{y}.{z}"),
        None => "an older add-on".to_string(),
    };
    Some(format!(
        "Blender has {have}; this PixForge ships {a}.{b}.{c}. \
         Live Link › Save Blender Add-on…, then reinstall it in Blender"
    ))
}

fn save_addon(core: &mut Core) {
    super::dialogs::ask(
        core,
        rfd::AsyncFileDialog::new()
            .add_filter("Blender add-on", &["py"])
            .set_file_name("pixforge_livelink.py"),
        super::dialogs::Ask::Save,
        super::dialogs::Then::SaveAddon,
    );
}

/// Writes the bundled add-on to `path`.
pub(super) fn save_addon_to(core: &mut Core, path: &std::path::Path) {
    core.status = match std::fs::write(path, ADDON_SOURCE) {
        Ok(()) => format!(
            "Saved the add-on to {} — install it in Blender's Add-ons preferences",
            path.display()
        ),
        Err(e) => format!("Could not save the add-on: {e}"),
    };
}

/// Small "Blender" indicator for the top bar while the link is running.
pub(super) fn indicator(ui: &mut Ui, core: &Core) {
    if !core.live.is_running() {
        return;
    }
    let (color, tip) = if core.live.is_connected() {
        (
            egui::Color32::from_rgb(90, 200, 120),
            "Blender is connected",
        )
    } else {
        (
            egui::Color32::from_rgb(220, 170, 60),
            "Waiting for Blender to connect",
        )
    };
    ui.label(egui::RichText::new("● Blender").color(color))
        .on_hover_text(tip);
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn addon_is_bundled_and_speaks_our_protocol() {
        assert!(ADDON_SOURCE.contains("bl_info"));
        assert!(ADDON_SOURCE.contains(&format!("PROTOCOL = {}", crate::livelink::PROTOCOL)));
        assert!(ADDON_SOURCE.contains(&format!("DEFAULT_PORT = {}", crate::livelink::DEFAULT_PORT)));
    }

    #[test]
    fn an_unchanged_mesh_is_recognised() {
        let mesh = MeshData {
            positions: vec![glam::Vec3::ZERO, glam::Vec3::X, glam::Vec3::Y],
            normals: vec![glam::Vec3::Z; 3],
            uvs: vec![(0.0, 0.0), (1.0, 0.0), (0.0, 1.0)],
            indices: vec![0, 1, 2],
            ..MeshData::default()
        }
        .with_texture(crate::io::TextureData {
            width: 1,
            height: 1,
            rgba: vec![255; 4],
        });
        let mut same = mesh.clone();
        same.layers.clear(); // layers don't travel with geometry
        assert!(same_geometry(&mesh, &same));
        let mut moved = same.clone();
        moved.positions[0].x += 0.001;
        assert!(!same_geometry(&mesh, &moved));
        let mut new_uvs = same;
        new_uvs.uvs[0].0 += 0.001;
        assert!(!same_geometry(&mesh, &new_uvs));
    }

    #[test]
    fn outdated_addons_are_flagged() {
        let (a, b, c) = bundled_addon_version().expect("bl_info version parses");
        let same = format!("Blender 5.3.1 · add-on {a}.{b}.{c}");
        assert_eq!(outdated_addon_message(&same), None);
        let newer = format!("Blender 5.3.1 · add-on {a}.{b}.{}", c + 1);
        assert_eq!(outdated_addon_message(&newer), None);
        // 1.0.x and 1.1.0 only sent "Blender <version>".
        assert!(outdated_addon_message("Blender 5.3.1").is_some());
        assert!(outdated_addon_message("Blender 4.2.0 · add-on 0.9.0").is_some());
        assert!(outdated_addon_message("Blender 4.2.0 · add-on garbage").is_some());
    }
}
