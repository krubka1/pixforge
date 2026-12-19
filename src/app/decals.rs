//! Decal layers in the app: images that sit on the model like stickers.
//!
//! Add one with the toolbar's sticker button, **Layers → … → New Decal from
//! Image…**, or by dropping an image file onto the model (it lands where it
//! was dropped). While a decal layer is selected, the 3D view shows the
//! sticker's frame with handles:
//!
//! * drag inside the frame: move it over the surface (it turns to follow it)
//! * drag a corner: resize; drag an edge's middle handle: stretch one way
//! * drag the round knob above it: rotate
//! * click elsewhere on the model: move it there
//! * Shift-drag anywhere scales, Ctrl-drag anywhere rotates
//!
//! The layer's pixels are generated from the decal; while dragging they're
//! projected without occlusion (fast), and once the mouse is released the
//! full projection runs, which keeps the decal off hidden surfaces (a mug's
//! body behind its handle).

use std::sync::Arc;

use super::*;
use crate::decal::Decal;
use crate::io::{Layer, TextureData};
use crate::ui_kit;

/// Largest side a decal image is kept at.
const MAX_DECAL_SIDE: u32 = 2048;

#[derive(Default)]
pub(super) struct DecalState {
    drag: Option<Drag>,
    /// Thumbnails for the sticker panel, by path.
    thumbs: std::collections::HashMap<String, Thumb>,
    /// Thumbnails decoded off the UI thread.
    thumb_rx: Option<std::sync::mpsc::Receiver<(String, Option<egui::ColorImage>)>>,
    thumb_tx: Option<std::sync::mpsc::Sender<(String, Option<egui::ColorImage>)>>,
    /// The layer was last rendered as a fast preview; render it in full
    /// once interaction stops.
    needs_full: bool,
}

#[derive(Clone, Copy, PartialEq, Debug)]
enum Handle {
    /// Move, keeping the grab point under the cursor.
    Inside,
    /// Corner `i` of `[top-left, top-right, bottom-right, bottom-left]`.
    Corner(usize),
    /// Middle of edge `i` of `[top, right, bottom, left]`.
    Edge(usize),
    Knob,
    /// Shift-drag / Ctrl-drag anywhere.
    FreeScale,
    FreeRotate,
}

#[derive(Clone, Copy)]
struct Drag {
    handle: Handle,
    start: egui::Pos2,
    /// The decal's centre on screen when the drag began.
    center: egui::Pos2,
    size: f32,
    stretch: f32,
    rotation: f32,
    /// +1 / -1: which way `rotation` turns the decal on screen.
    spin: f32,
}

/// The sticker frame on screen.
struct Frame {
    center: egui::Pos2,
    corners: [egui::Pos2; 4],
    edges: [egui::Pos2; 4],
    knob: egui::Pos2,
    knob_base: egui::Pos2,
}

const HANDLE_HIT: f32 = 9.0;

fn frame_on_screen(core: &Core, rect: egui::Rect) -> Option<Frame> {
    let d = active_decal(core)?;
    let cam = &core.viewport.as_ref()?.camera;
    let (w, h) = (rect.width().max(1.0) as u32, rect.height().max(1.0) as u32);
    let to = |p: glam::Vec3| project_to_screen(cam, p, rect, w, h);
    let c3 = d.corners();
    let corners = [to(c3[0])?, to(c3[1])?, to(c3[2])?, to(c3[3])?];
    let center = to(d.center)?;
    let mid = |a: egui::Pos2, b: egui::Pos2| a + (b - a) * 0.5;
    let edges = [
        mid(corners[0], corners[1]),
        mid(corners[1], corners[2]),
        mid(corners[2], corners[3]),
        mid(corners[3], corners[0]),
    ];
    let out = (edges[0] - center).normalized();
    let out = if out.x.is_finite() {
        out
    } else {
        egui::vec2(0.0, -1.0)
    };
    Some(Frame {
        center,
        corners,
        edges,
        knob: edges[0] + out * 28.0,
        knob_base: edges[0],
    })
}

/// Which handle (if any) is under `p`.
fn hit_test(f: &Frame, p: egui::Pos2) -> Option<Handle> {
    if f.knob.distance(p) <= HANDLE_HIT + 2.0 {
        return Some(Handle::Knob);
    }
    if let Some(i) = (0..4).find(|&i| f.corners[i].distance(p) <= HANDLE_HIT) {
        return Some(Handle::Corner(i));
    }
    if let Some(i) = (0..4).find(|&i| f.edges[i].distance(p) <= HANDLE_HIT) {
        return Some(Handle::Edge(i));
    }
    inside_quad(&f.corners, p).then_some(Handle::Inside)
}

fn inside_quad(q: &[egui::Pos2; 4], p: egui::Pos2) -> bool {
    let mut sign = 0.0f32;
    for i in 0..4 {
        let (a, b) = (q[i], q[(i + 1) % 4]);
        let c = (b - a).x * (p - a).y - (b - a).y * (p - a).x;
        if c.abs() < 1e-6 {
            continue;
        }
        if sign == 0.0 {
            sign = c.signum();
        } else if c.signum() != sign {
            return false;
        }
    }
    true
}

fn cursor_for(h: Handle) -> egui::CursorIcon {
    match h {
        Handle::Inside => egui::CursorIcon::Grab,
        Handle::Corner(0 | 2) => egui::CursorIcon::ResizeNwSe,
        Handle::Corner(_) => egui::CursorIcon::ResizeNeSw,
        Handle::Edge(0 | 2) => egui::CursorIcon::ResizeVertical,
        Handle::Edge(_) => egui::CursorIcon::ResizeHorizontal,
        Handle::Knob | Handle::FreeRotate => egui::CursorIcon::Alias,
        Handle::FreeScale => egui::CursorIcon::ResizeNwSe,
    }
}

/// The active layer is a decal and the transform tool is on.
pub(super) fn active(core: &Core) -> bool {
    !core.edit_mask
        && core
            .mesh
            .as_ref()
            .and_then(|m| m.layers.get(m.active_layer))
            .is_some_and(|l| l.decal.is_some() && !l.locked)
}

fn active_decal(core: &Core) -> Option<&Decal> {
    core.mesh
        .as_ref()
        .and_then(|m| m.layers.get(m.active_layer))
        .and_then(|l| l.decal.as_ref())
}

fn active_decal_mut(core: &mut Core) -> Option<&mut Decal> {
    core.mesh
        .as_mut()
        .and_then(|m| {
            let i = m.active_layer;
            m.layers.get_mut(i)
        })
        .and_then(|l| l.decal.as_mut())
}

/// Re-projects layer `i`'s decal into its pixels.
fn render_layer(core: &mut Core, i: usize, full: bool) {
    let Some(mesh) = core.mesh.as_mut() else {
        return;
    };
    let Some(layer) = mesh.layers.get(i) else {
        return;
    };
    let Some(decal) = layer.decal.as_ref() else {
        return;
    };
    let (w, h) = (layer.texture.width, layer.texture.height);
    let tex = decal.render(mesh, w, h, full);
    mesh.layers[i].texture = tex;
    mesh.dirty = None;
    core.stroke = None;
    core.stroke_2d = None;
    request_upload!(core, texture);
    request_upload!(core, material);
    core.preview_gen += 1;
}

fn render_active(core: &mut Core, full: bool) {
    if let Some(i) = core.mesh.as_ref().map(|m| m.active_layer) {
        render_layer(core, i, full);
        core.decals.needs_full = !full;
    }
}

/// Re-projects every decal layer (after the geometry or UVs changed).
pub(super) fn rerender_all(core: &mut Core) {
    let n = core.mesh.as_ref().map_or(0, |m| m.layers.len());
    for i in 0..n {
        render_layer(core, i, true);
    }
}

/// Loads an image for a decal, capped at `MAX_DECAL_SIDE`.
fn load_decal_image(path: &std::path::Path) -> Result<TextureData, String> {
    let img = crate::io::open_image(path).map_err(|e| e.to_string())?;
    let img = if img.width().max(img.height()) > MAX_DECAL_SIDE {
        img.resize(
            MAX_DECAL_SIDE,
            MAX_DECAL_SIDE,
            image::imageops::FilterType::Triangle,
        )
    } else {
        img
    };
    let rgba = img.to_rgba8();
    Ok(TextureData {
        width: rgba.width(),
        height: rgba.height(),
        rgba: rgba.into_raw(),
    })
}

/// The surface point (and its facing normal) under the middle of the view,
/// or the model's centre seen from the camera when the middle is empty.
fn placement(core: &Core) -> Option<(glam::Vec3, glam::Vec3, glam::Vec3)> {
    let vp = core.viewport.as_ref()?;
    let mesh = core.mesh.as_ref()?;
    let cam = &vp.camera;
    let (origin, dir) = cam.ray(0.0, 0.0);
    let hit = crate::paint::mesh_raycast(mesh, origin, dir).or_else(|| {
        let d = (core.center - cam.eye).normalize_or_zero();
        crate::paint::mesh_raycast(mesh, cam.eye, d)
    })?;
    let n = face_normal(mesh, hit.triangle, dir);
    Some((hit.position, n, cam.up))
}

/// The triangle's normal, turned to face against `dir` (toward the viewer).
fn face_normal(mesh: &MeshData, tri: usize, dir: glam::Vec3) -> glam::Vec3 {
    let idx = &mesh.indices[tri * 3..tri * 3 + 3];
    let [a, b, c] = [0, 1, 2].map(|k| mesh.positions[idx[k] as usize]);
    let n = (b - a).cross(c - a).normalize_or_zero();
    if n.dot(dir) > 0.0 {
        -n
    } else {
        n
    }
}

/// Smoothed surface normal around a hit, so sliding a decal over a curved
/// body turns it smoothly instead of snapping per triangle.
fn smooth_normal(mesh: &MeshData, tri: usize, pos: glam::Vec3, dir: glam::Vec3) -> glam::Vec3 {
    let face = face_normal(mesh, tri, dir);
    if mesh.normals.len() != mesh.positions.len() {
        return face;
    }
    let idx = &mesh.indices[tri * 3..tri * 3 + 3];
    let [a, b, c] = [0, 1, 2].map(|k| mesh.positions[idx[k] as usize]);
    let (w0, w1, w2) = crate::paint::barycentric_3d(pos, a, b, c);
    let n = (mesh.normals[idx[0] as usize] * w0
        + mesh.normals[idx[1] as usize] * w1
        + mesh.normals[idx[2] as usize] * w2)
        .normalize_or_zero();
    if n == glam::Vec3::ZERO {
        face
    } else if n.dot(face) < 0.0 {
        -n
    } else {
        n
    }
}

/// Asks for an image and adds it as a decal layer above the active one.
pub(super) fn prompt_new_decal(core: &mut Core) {
    if core.mesh.is_none() {
        core.status = "Load a model before adding a decal".to_string();
        return;
    }
    super::dialogs::ask(
        core,
        rfd::AsyncFileDialog::new()
            .set_title("Image for the decal")
            .add_filter("Images", &IMAGE_EXTS),
        super::dialogs::Ask::Open,
        super::dialogs::Then::NewDecal,
    );
}

/// Loads `path` as a new sticker layer (at `spot`, or the middle of the
/// view) and remembers it in the recent list.
pub(super) fn add_from_path(
    core: &mut Core,
    path: &std::path::Path,
    spot: Option<(glam::Vec3, glam::Vec3, glam::Vec3)>,
) {
    match load_decal_image(path) {
        Ok(img) => {
            let name = path
                .file_stem()
                .map(|s| s.to_string_lossy().into_owned())
                .unwrap_or_else(|| "Decal".to_string());
            add_decal_layer_at(core, img, &name, spot);
            remember(&mut core.recent_stickers, &path.to_string_lossy());
        }
        Err(e) => core.status = format!("Couldn't open {}: {e}", path.display()),
    }
}

/// How many images the sticker panel remembers.
const RECENT_STICKERS: usize = 12;

fn remember(recent: &mut Vec<String>, path: &str) {
    recent.retain(|p| p != path);
    recent.insert(0, path.to_string());
    recent.truncate(RECENT_STICKERS);
}

enum Thumb {
    Loading,
    Ready(egui::TextureHandle),
    Missing,
}

/// Thumbnail side in the sticker panel, in points.
const THUMB: f32 = 58.0;

/// The toolbar's sticker panel: recent images (one click places one), a
/// Browse button and the drag-and-drop hint. Opens beside `button`.
pub(super) fn sticker_panel(button: &egui::Response, core: &mut Core) {
    egui::Popup::from_toggle_button_response(button)
        .close_behavior(egui::PopupCloseBehavior::CloseOnClickOutside)
        .align(egui::RectAlign::RIGHT_START)
        .gap(6.0)
        .show(|ui| {
            let width = THUMB * 4.0 + 6.0 * 3.0;
            ui.set_width(width);
            ui.label(egui::RichText::new("Stickers").strong());
            ui.add_space(4.0);
            receive_thumbs(ui.ctx(), &mut core.decals);
            let mut chosen = None;
            let mut gone = Vec::new();
            if core.recent_stickers.is_empty() {
                ui_kit::hint(ui, "Images you use as stickers show up here.");
            } else {
                let recent = core.recent_stickers.clone();
                for row in recent.chunks(4) {
                    ui.horizontal(|ui| {
                        ui.spacing_mut().item_spacing.x = 6.0;
                        for path in row {
                            match thumb_cell(ui, &mut core.decals, path) {
                                Cell::Clicked => chosen = Some(path.clone()),
                                Cell::Missing => gone.push(path.clone()),
                                Cell::Idle => {}
                            }
                        }
                    });
                    ui.add_space(2.0);
                }
            }
            core.recent_stickers.retain(|p| !gone.contains(p));
            ui.add_space(6.0);
            if ui_kit::button_wide(ui, "Browse…", ui_kit::Btn::Normal).clicked() {
                ui.close();
                core.command = Some(super::shell::AppCommand::NewDecal);
            }
            ui.add_space(2.0);
            ui_kit::hint(ui, "Or drop an image file onto the model.");
            if let Some(path) = chosen {
                ui.close();
                add_from_path(core, std::path::Path::new(&path), None);
            }
        });
}

enum Cell {
    Idle,
    Clicked,
    Missing,
}

fn thumb_cell(ui: &mut Ui, state: &mut DecalState, path: &str) -> Cell {
    if !state.thumbs.contains_key(path) {
        request_thumb(ui.ctx(), state, path);
    }
    let (rect, resp) = ui.allocate_exact_size(egui::vec2(THUMB, THUMB), egui::Sense::click());
    let pal = UiPalette::of(ui);
    let p = ui.painter();
    p.rect_filled(rect, RADIUS_CONTROL, pal.field);
    match state.thumbs.get(path) {
        Some(Thumb::Ready(tex)) => {
            let size = tex.size_vec2();
            let fit = (rect.shrink(4.0).size() / size).min_elem();
            let img = egui::Rect::from_center_size(rect.center(), size * fit);
            p.image(
                tex.id(),
                img,
                egui::Rect::from_min_max(egui::pos2(0.0, 0.0), egui::pos2(1.0, 1.0)),
                egui::Color32::WHITE,
            );
        }
        Some(Thumb::Missing) => return Cell::Missing,
        _ => {}
    }
    if resp.hovered() {
        p.rect_stroke(
            rect,
            RADIUS_CONTROL,
            egui::Stroke::new(1.5, pal.card_border_active),
            egui::StrokeKind::Inside,
        );
    }
    let name = std::path::Path::new(path)
        .file_name()
        .map_or_else(|| path.to_string(), |n| n.to_string_lossy().into_owned());
    if resp.on_hover_text(name).clicked() {
        Cell::Clicked
    } else {
        Cell::Idle
    }
}

fn request_thumb(ctx: &egui::Context, state: &mut DecalState, path: &str) {
    if state.thumb_tx.is_none() {
        let (tx, rx) = std::sync::mpsc::channel();
        state.thumb_tx = Some(tx);
        state.thumb_rx = Some(rx);
    }
    let Some(tx) = state.thumb_tx.clone() else {
        return;
    };
    state.thumbs.insert(path.to_string(), Thumb::Loading);
    let (path, ctx) = (path.to_string(), ctx.clone());
    std::thread::spawn(move || {
        let img = crate::io::open_image(&path).ok().map(|img| {
            let t = img.thumbnail(128, 128).to_rgba8();
            egui::ColorImage::from_rgba_unmultiplied(
                [t.width() as usize, t.height() as usize],
                t.as_raw(),
            )
        });
        let _ = tx.send((path, img));
        ctx.request_repaint();
    });
}

fn receive_thumbs(ctx: &egui::Context, state: &mut DecalState) {
    let Some(rx) = state.thumb_rx.as_ref() else {
        return;
    };
    while let Ok((path, img)) = rx.try_recv() {
        let thumb = match img {
            Some(img) => Thumb::Ready(ctx.load_texture(
                format!("sticker_thumb:{path}"),
                img,
                egui::TextureOptions::LINEAR,
            )),
            None => Thumb::Missing,
        };
        state.thumbs.insert(path, thumb);
    }
}

const IMAGE_EXTS: [&str; 6] = ["png", "jpg", "jpeg", "bmp", "webp", "tga"];

/// Image files dropped on the 3D view become stickers where they land.
pub(super) fn handle_drop(ui: &Ui, rect: egui::Rect, core: &mut Core) {
    let (files, at) = ui.input(|i| (i.raw.dropped_files.clone(), i.pointer.latest_pos()));
    if files.is_empty() || core.mesh.is_none() {
        return;
    }
    if at.is_some_and(|p| !rect.contains(p)) {
        return;
    }
    for f in files {
        let path = f.path().to_path_buf();
        if path.as_os_str().is_empty() {
            continue;
        }
        let ext = path
            .extension()
            .map(|e| e.to_string_lossy().to_ascii_lowercase())
            .unwrap_or_default();
        if !IMAGE_EXTS.contains(&ext.as_str()) {
            continue;
        }
        let spot = at.and_then(|p| {
            let (origin, dir) = ray_at(core, p, rect)?;
            let mesh = core.mesh.as_ref()?;
            let hit = crate::paint::mesh_raycast(mesh, origin, dir)?;
            let n = smooth_normal(mesh, hit.triangle, hit.position, dir);
            let up = core.viewport.as_ref()?.camera.up;
            Some((hit.position, n, up))
        });
        add_from_path(core, &path, spot);
    }
}

fn add_decal_layer_at(
    core: &mut Core,
    image: TextureData,
    name: &str,
    spot: Option<(glam::Vec3, glam::Vec3, glam::Vec3)>,
) {
    let Some((center, normal, up)) = spot.or_else(|| placement(core)) else {
        core.status = "Point the view at the model to place the decal".to_string();
        return;
    };
    let size = core.bounds_radius.max(1e-3) * 0.5;
    let decal = Decal::new(Arc::new(image), center, normal, up, size);
    let res = core.atlas_res;
    let Some(mesh) = core.mesh.as_mut() else {
        return;
    };
    core.history.record(snapshot_of(mesh));
    let (w, h) = mesh
        .active_layer_texture()
        .map_or((res, res), |t| (t.width, t.height));
    let at = if mesh.layers.is_empty() {
        0
    } else {
        mesh.active_layer + 1
    };
    let mut layer = Layer::blank(format!("Decal · {name}"), w, h, [0, 0, 0, 0]);
    layer.decal = Some(decal);
    mesh.layers.insert(at, layer);
    mesh.active_layer = at;
    core.edit_mask = false;
    render_active(core, true);
    core.status = "Sticker added: drag it to move, corners resize, the knob rotates".to_string();
}

/// Viewport input while a decal layer is active. `can_start` is true when a
/// press began over the view and isn't navigation or a menu.
pub(super) fn viewport_input(ui: &Ui, rect: egui::Rect, core: &mut Core, can_start: bool) {
    let (pressed, down, pos, mods) = ui.input(|i| {
        (
            i.pointer.primary_pressed(),
            i.pointer.primary_down(),
            i.pointer.hover_pos(),
            i.modifiers,
        )
    });
    let frame = frame_on_screen(core, rect);
    if !down {
        if core.decals.drag.take().is_some() || core.decals.needs_full {
            render_active(core, true);
        }
        // Hover feedback: show what a press would do.
        if let (Some(f), Some(p)) = (frame.as_ref(), pos) {
            if rect.contains(p) {
                if let Some(h) = hit_test(f, p) {
                    ui.ctx().set_cursor_icon(cursor_for(h));
                }
            }
        }
        return;
    }
    let Some(pos) = pos else {
        return;
    };
    if pressed && can_start {
        let Some(d) = active_decal(core) else {
            return;
        };
        let (size, stretch, rotation) = (d.size, d.stretch, d.rotation);
        let handle = if mods.shift {
            Some(Handle::FreeScale)
        } else if mods.command || mods.ctrl {
            Some(Handle::FreeRotate)
        } else {
            frame.as_ref().and_then(|f| hit_test(f, pos))
        };
        let center = frame.as_ref().map_or(pos, |f| f.center);
        let spin = rotation_sign(core, rect);
        let Some(snap) = core.mesh.as_ref().map(snapshot_of) else {
            return;
        };
        let handle = match handle {
            Some(h) => h,
            None => {
                // A click on the model away from the sticker moves it there;
                // a click on empty space does nothing.
                if !place_at(core, rect, pos) {
                    return;
                }
                render_active(core, false);
                Handle::Inside
            }
        };
        core.history.record(snap);
        let center = if handle == Handle::Inside
            && !frame.as_ref().is_some_and(|f| inside_quad(&f.corners, pos))
        {
            pos
        } else {
            center
        };
        core.decals.drag = Some(Drag {
            handle,
            start: pos,
            center,
            size,
            stretch,
            rotation,
            spin,
        });
    }
    let Some(drag) = core.decals.drag else {
        return;
    };
    ui.ctx().set_cursor_icon(match drag.handle {
        Handle::Inside => egui::CursorIcon::Grabbing,
        h => cursor_for(h),
    });
    ui.ctx().request_repaint();
    let from_c = |p: egui::Pos2| p - drag.center;
    match drag.handle {
        Handle::Inside => {
            // Keep the grab point under the cursor.
            let target = pos - (drag.start - drag.center);
            if !place_at(core, rect, target) {
                return;
            }
        }
        Handle::Corner(_) | Handle::FreeScale => {
            let ratio = if drag.handle == Handle::FreeScale {
                let d = pos - drag.start;
                ((d.x - d.y) * 0.006).exp()
            } else {
                from_c(pos).length() / from_c(drag.start).length().max(1.0)
            };
            if let Some(d) = active_decal_mut(core) {
                d.size = (drag.size * ratio).max(1e-4);
            }
        }
        Handle::Edge(i) => {
            // Distance along the handle's own direction from the centre.
            let axis = from_c(drag.start);
            let len = axis.length().max(1.0);
            let ratio = (from_c(pos).dot(axis) / len / len).max(0.02);
            if let Some(d) = active_decal_mut(core) {
                if i % 2 == 0 {
                    // Top / bottom: height only.
                    d.stretch = (drag.stretch * ratio).clamp(0.01, 100.0);
                } else {
                    // Left / right: width only (keep the height).
                    d.size = (drag.size * ratio).max(1e-4);
                    d.stretch = (drag.stretch / ratio).clamp(0.01, 100.0);
                }
            }
        }
        Handle::Knob | Handle::FreeRotate => {
            let turn = if drag.handle == Handle::FreeRotate {
                (pos - drag.start).x * 0.01
            } else {
                let a0 = from_c(drag.start).angle();
                let a1 = from_c(pos).angle();
                a1 - a0
            };
            let mut r = drag.rotation + drag.spin * turn;
            // Shift snaps the knob to 15° steps.
            if mods.shift && drag.handle == Handle::Knob {
                let step = 15f32.to_radians();
                r = (r / step).round() * step;
            }
            if let Some(d) = active_decal_mut(core) {
                d.rotation = r;
            }
        }
    }
    render_active(core, false);
}

/// Moves the decal's centre to the surface under screen point `p`; false if
/// nothing is there.
fn place_at(core: &mut Core, rect: egui::Rect, p: egui::Pos2) -> bool {
    let Some((origin, dir)) = ray_at(core, p, rect) else {
        return false;
    };
    let Some(mesh) = core.mesh.as_ref() else {
        return false;
    };
    let Some(hit) = crate::paint::mesh_raycast(mesh, origin, dir) else {
        return false;
    };
    let n = smooth_normal(mesh, hit.triangle, hit.position, dir);
    if let Some(d) = active_decal_mut(core) {
        d.place(hit.position, n);
    }
    true
}

/// +1 if increasing `rotation` turns the sticker clockwise on screen (the
/// direction screen angles grow in, y down), else -1.
fn rotation_sign(core: &Core, rect: egui::Rect) -> f32 {
    let (Some(d), Some(vp)) = (active_decal(core), core.viewport.as_ref()) else {
        return 1.0;
    };
    let (w, h) = (rect.width().max(1.0) as u32, rect.height().max(1.0) as u32);
    let cam = &vp.camera;
    let angle = |rot: f32| {
        let mut t = d.clone();
        t.rotation = rot;
        let (_, up, _) = t.frame();
        let c = project_to_screen(cam, t.center, rect, w, h)?;
        let k = project_to_screen(cam, t.center + up * t.half_extents().y, rect, w, h)?;
        Some((k - c).angle())
    };
    match (angle(d.rotation), angle(d.rotation + 0.05)) {
        (Some(a), Some(b)) => {
            let mut delta = b - a;
            if delta > std::f32::consts::PI {
                delta -= std::f32::consts::TAU;
            } else if delta < -std::f32::consts::PI {
                delta += std::f32::consts::TAU;
            }
            if delta >= 0.0 {
                1.0
            } else {
                -1.0
            }
        }
        _ => 1.0,
    }
}

fn ray_at(core: &Core, pos: egui::Pos2, rect: egui::Rect) -> Option<(glam::Vec3, glam::Vec3)> {
    let vp = core.viewport.as_ref()?;
    let (x, y) = viewport_ndc(pos.x, pos.y, rect);
    Some(vp.camera.ray(x, y))
}

/// The sticker frame and its handles over the 3D view.
pub(super) fn draw_gizmo(ui: &Ui, rect: egui::Rect, core: &Core, _w: u32, _h: u32) {
    if !active(core) {
        return;
    }
    let Some(f) = frame_on_screen(core, rect) else {
        return;
    };
    let painter = ui.painter_at(rect);
    let col = egui::Color32::from_rgb(255, 196, 60);
    let dark = egui::Color32::from_black_alpha(140);
    let hover = ui
        .input(|i| i.pointer.hover_pos())
        .and_then(|p| hit_test(&f, p));
    let active_handle = core.decals.drag.map(|d| d.handle);
    let hot = |h: Handle| hover == Some(h) || active_handle == Some(h);

    for k in 0..4 {
        let seg = [f.corners[k], f.corners[(k + 1) % 4]];
        painter.line_segment(seg, egui::Stroke::new(3.0, dark));
        painter.line_segment(seg, egui::Stroke::new(1.5, col));
    }
    painter.line_segment([f.knob_base, f.knob], egui::Stroke::new(3.0, dark));
    painter.line_segment([f.knob_base, f.knob], egui::Stroke::new(1.5, col));
    let knob_r = if hot(Handle::Knob) { 7.5 } else { 6.0 };
    painter.circle(f.knob, knob_r, col, egui::Stroke::new(1.5, dark));

    let square = |p: egui::Pos2, s: f32, on: bool| {
        let r = egui::Rect::from_center_size(p, egui::vec2(s, s));
        painter.rect(
            r,
            1.5,
            if on { col } else { egui::Color32::WHITE },
            egui::Stroke::new(1.5, dark),
            egui::StrokeKind::Middle,
        );
    };
    for (i, c) in f.corners.iter().enumerate() {
        square(
            *c,
            if hot(Handle::Corner(i)) { 11.0 } else { 9.0 },
            hot(Handle::Corner(i)),
        );
    }
    for (i, e) in f.edges.iter().enumerate() {
        square(
            *e,
            if hot(Handle::Edge(i)) { 9.0 } else { 7.0 },
            hot(Handle::Edge(i)),
        );
    }
    painter.circle_stroke(f.center, 4.0, egui::Stroke::new(1.5, col));

    let hint = "Drag inside: move · Corners: resize · Edges: stretch · Knob: rotate (Shift snaps) · Click the model: place there";
    let at = rect.center_bottom() - egui::vec2(0.0, 14.0);
    let galley = painter.layout_no_wrap(
        hint.to_string(),
        egui::FontId::proportional(12.0),
        egui::Color32::WHITE,
    );
    let bg = egui::Rect::from_center_size(
        at - egui::vec2(0.0, galley.size().y * 0.5),
        galley.size() + egui::vec2(16.0, 8.0),
    );
    painter.rect_filled(bg, 6.0, egui::Color32::from_black_alpha(150));
    painter.galley(
        bg.center() - galley.size() * 0.5,
        galley,
        egui::Color32::WHITE,
    );
}

/// The Decal panel (shown for decal layers).
pub(super) fn panel_ui(ui: &mut Ui, core: &mut Core) {
    let Some(d) = active_decal(core).cloned() else {
        return;
    };
    let mut e = d.clone();
    let mut changed = false;
    let mut released = false;
    let mut started = false;
    let mut track = |r: egui::Response, changed: &mut bool| {
        started |= r.drag_started() || (r.changed() && !r.dragged());
        released |= r.drag_stopped() || (r.changed() && !r.dragged());
        *changed |= r.changed();
    };
    egui::Grid::new("decal_grid").num_columns(2).show(ui, |ui| {
        ui.label("Size");
        let max = core.bounds_radius.max(1e-3) * 4.0;
        track(
            ui.add(egui::Slider::new(&mut e.size, (max * 0.005)..=max).logarithmic(true)),
            &mut changed,
        );
        ui.end_row();
        ui.label("Rotation");
        let mut deg = e.rotation.to_degrees().rem_euclid(360.0);
        let r = ui.add(egui::Slider::new(&mut deg, 0.0..=360.0).suffix("°"));
        if r.changed() {
            e.rotation = deg.to_radians();
        }
        track(r, &mut changed);
        ui.end_row();
        ui.label("Stretch");
        track(
            ui.add(egui::Slider::new(&mut e.stretch, 0.1..=10.0).logarithmic(true))
                .on_hover_text("Height relative to the image's own proportions"),
            &mut changed,
        );
        ui.end_row();
        ui.label("Depth");
        track(
            ui.add(egui::Slider::new(&mut e.depth, 0.02..=2.0))
                .on_hover_text(
                "How far through the model it projects; lower keeps it off thin parts' far side",
            ),
            &mut changed,
        );
        ui.end_row();
        ui.label("Edge fade");
        track(
            ui.add(egui::Slider::new(&mut e.fade, 0.0..=1.0))
                .on_hover_text("Fade out where the surface turns away from the decal"),
            &mut changed,
        );
        ui.end_row();
        ui.label("");
        track(ui.checkbox(&mut e.flip_x, "Mirror"), &mut changed);
        ui.end_row();
    });
    if started {
        if let Some(mesh) = core.mesh.as_ref() {
            core.history.record(snapshot_of(mesh));
        }
    }
    if changed {
        if let Some(slot) = active_decal_mut(core) {
            *slot = e;
        }
        render_active(core, released);
    }
    ui.add_space(4.0);
    ui.horizontal(|ui| {
        if ui_kit::button(ui, "Reset", ui_kit::Btn::Normal)
            .on_hover_text("Undo rotation, stretch and mirroring")
            .clicked()
        {
            if let Some(mesh) = core.mesh.as_ref() {
                core.history.record(snapshot_of(mesh));
            }
            if let Some(slot) = active_decal_mut(core) {
                slot.rotation = 0.0;
                slot.stretch = 1.0;
                slot.flip_x = false;
            }
            render_active(core, true);
        }
        if ui_kit::button(ui, "Replace Image…", ui_kit::Btn::Normal).clicked() {
            super::dialogs::ask(
                core,
                rfd::AsyncFileDialog::new()
                    .add_filter("Images", &["png", "jpg", "jpeg", "bmp", "webp", "tga"]),
                super::dialogs::Ask::Open,
                super::dialogs::Then::ReplaceDecalImage,
            );
        }
        if ui_kit::button(ui, "Apply", ui_kit::Btn::Accent)
            .on_hover_text(
                "Bake the decal into the layer's paint so you can paint over it (undoable)",
            )
            .clicked()
        {
            if let Some(mesh) = core.mesh.as_mut() {
                core.history.record(snapshot_of(mesh));
                let i = mesh.active_layer;
                if let Some(l) = mesh.layers.get_mut(i) {
                    l.decal = None;
                }
            }
            core.status = "Decal applied — the layer is ordinary paint now".to_string();
        }
    });
    ui.label(
        egui::RichText::new("Move, resize and rotate it with the handles in the 3D view.")
            .small()
            .weak(),
    );
}

/// Per frame: finish a preview render once the pointer is released
/// anywhere (a slider drag ends outside the viewport too).
impl DecalState {
    /// A gizmo drag is in progress (the layer rebuilds every frame).
    pub(super) fn dragging(&self) -> bool {
        self.drag.is_some()
    }
}

pub(super) fn tick(ctx: &egui::Context, core: &mut Core) {
    if core.decals.needs_full
        && core.decals.drag.is_none()
        && !ctx.input(|i| i.pointer.primary_down())
    {
        render_active(core, true);
    }
}

/// Swaps the active decal's image for the one at `path` (undoable).
pub(super) fn replace_image(core: &mut Core, path: &std::path::Path) {
    match load_decal_image(path) {
        Ok(img) => {
            if let Some(mesh) = core.mesh.as_ref() {
                core.history.record(snapshot_of(mesh));
            }
            if let Some(slot) = active_decal_mut(core) {
                slot.image = Arc::new(img);
            }
            render_active(core, true);
        }
        Err(e) => core.status = format!("Couldn't open the image: {e}"),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn recent_stickers_are_newest_first_unique_and_capped() {
        let mut r = Vec::new();
        for i in 0..20 {
            remember(&mut r, &format!("/img{i}.png"));
        }
        assert_eq!(r.len(), RECENT_STICKERS);
        assert_eq!(r[0], "/img19.png");
        remember(&mut r, "/img15.png");
        assert_eq!(r[0], "/img15.png");
        assert_eq!(r.iter().filter(|p| *p == "/img15.png").count(), 1);
        assert_eq!(r.len(), RECENT_STICKERS);
    }

    fn square_frame() -> Frame {
        let p = egui::pos2;
        Frame {
            center: p(100.0, 100.0),
            corners: [
                p(50.0, 50.0),
                p(150.0, 50.0),
                p(150.0, 150.0),
                p(50.0, 150.0),
            ],
            edges: [
                p(100.0, 50.0),
                p(150.0, 100.0),
                p(100.0, 150.0),
                p(50.0, 100.0),
            ],
            knob: p(100.0, 22.0),
            knob_base: p(100.0, 50.0),
        }
    }

    #[test]
    fn handles_win_over_the_inside_and_outside_misses() {
        let f = square_frame();
        let p = egui::pos2;
        assert_eq!(hit_test(&f, p(100.0, 100.0)), Some(Handle::Inside));
        assert_eq!(hit_test(&f, p(52.0, 148.0)), Some(Handle::Corner(3)));
        assert_eq!(hit_test(&f, p(148.0, 52.0)), Some(Handle::Corner(1)));
        assert_eq!(hit_test(&f, p(151.0, 101.0)), Some(Handle::Edge(1)));
        assert_eq!(hit_test(&f, p(100.0, 20.0)), Some(Handle::Knob));
        assert_eq!(hit_test(&f, p(10.0, 10.0)), None);
        assert_eq!(hit_test(&f, p(200.0, 100.0)), None);
        // Works for either winding (a mirrored projection flips it).
        let mut r = square_frame().corners;
        r.reverse();
        assert!(inside_quad(&r, p(100.0, 100.0)));
        assert!(!inside_quad(&r, p(170.0, 100.0)));
    }

    #[test]
    fn stretch_changes_only_the_height() {
        let img = TextureData {
            width: 4,
            height: 2,
            rgba: vec![255; 32],
        };
        let mut d = Decal::new(
            Arc::new(img),
            glam::Vec3::ZERO,
            glam::Vec3::Z,
            glam::Vec3::Y,
            1.0,
        );
        let h0 = d.half_extents();
        assert_eq!(h0, glam::Vec2::new(0.5, 0.25));
        d.stretch = 2.0;
        assert_eq!(d.half_extents(), glam::Vec2::new(0.5, 0.5));
    }

    #[test]
    fn decal_survives_undo_snapshots() {
        let mut mesh = MeshData::uv_sphere(1.0, 8, 12);
        let img = TextureData {
            width: 2,
            height: 2,
            rgba: vec![255; 16],
        };
        let mut layer = Layer::blank("d", 32, 32, [0, 0, 0, 0]);
        layer.decal = Some(Decal::new(
            Arc::new(img),
            glam::Vec3::Z,
            glam::Vec3::Z,
            glam::Vec3::Y,
            0.5,
        ));
        mesh.layers = vec![layer];
        let snap = snapshot_of(&mesh);
        mesh.layers[0].decal.as_mut().unwrap().size = 2.0;
        let restored = snap.layers[0].decal.as_ref().unwrap();
        assert_eq!(restored.size, 0.5);
        assert!(snap.footprint_bytes() > 0);
    }
}
