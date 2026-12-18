//! Smart UV in the app: watches the open model's UV layout for overlaps
//! (paint on one part showing up on another), warns about them, highlights
//! them in the UV overlay, and fixes them with a smart unwrap that carries
//! the existing paint over.
//!
//! A model linked from Blender is unwrapped *in Blender* (the add-on runs
//! Smart UV Project into a "PixForge UV" map), so Blender's copy stays the
//! source of truth and its next geometry update doesn't undo the fix. Any
//! other model is unwrapped here with `crate::uv::smart_unwrap`.

use std::hash::{Hash, Hasher};
use std::time::{Duration, Instant};

use super::*;
use crate::ui_kit;
use crate::uv::{UnwrapSettings, UvReport};

/// Resolution the layout is checked at: fine enough to catch a handle laid
/// over a body, coarse enough to run in a few milliseconds.
const CHECK_RES: u32 = 512;
/// How long to wait for Blender to answer an unwrap request.
const BLENDER_TIMEOUT: Duration = Duration::from_secs(20);

pub(super) struct UvState {
    /// The layout `report` describes, and what was found.
    report: Option<(u64, UvReport)>,
    /// Layout whose warning the user closed.
    dismissed: Option<u64>,
    pub(super) dialog_open: bool,
    pub(super) angle: f32,
    pub(super) margin_px: f32,
    /// An unwrap request is out to Blender.
    pub(super) awaiting_blender: bool,
    asked_at: Option<Instant>,
}

impl Default for UvState {
    fn default() -> Self {
        Self {
            report: None,
            dismissed: None,
            dialog_open: false,
            angle: 66.0,
            margin_px: 4.0,
            awaiting_blender: false,
            asked_at: None,
        }
    }
}

impl UvState {
    /// The latest report, for the overlay and menus.
    pub(super) fn report(&self) -> Option<&UvReport> {
        self.report.as_ref().map(|(_, r)| r)
    }
}

/// Cheap identity of a UV layout: buffer identity and length plus a sparse
/// sample of the values. Geometry is only ever replaced wholesale, so this
/// changes whenever the layout does without hashing every frame.
fn layout_key(mesh: &MeshData) -> u64 {
    let mut h = std::collections::hash_map::DefaultHasher::new();
    (mesh.uvs.as_ptr() as usize, mesh.uvs.len()).hash(&mut h);
    (mesh.indices.as_ptr() as usize, mesh.indices.len()).hash(&mut h);
    let step = (mesh.uvs.len() / 64).max(1);
    for (u, v) in mesh.uvs.iter().step_by(step) {
        (u.to_bits(), v.to_bits()).hash(&mut h);
    }
    h.finish()
}

/// Per frame: re-checks the layout when it changed, and gives up on a
/// Blender unwrap that never came back.
pub(super) fn tick(core: &mut Core) {
    if core.uv.awaiting_blender
        && (core
            .uv
            .asked_at
            .is_some_and(|t| t.elapsed() > BLENDER_TIMEOUT)
            || !core.live.is_connected())
    {
        core.uv.awaiting_blender = false;
        core.status = "Blender didn't answer the unwrap request".to_string();
    }
    let Some(mesh) = core.mesh.as_ref() else {
        core.uv.report = None;
        return;
    };
    let key = layout_key(mesh);
    if core.uv.report.as_ref().is_some_and(|(k, _)| *k == key) {
        return;
    }
    let report = crate::uv::analyze(mesh, CHECK_RES);
    core.uv.report = Some((key, report));
}

fn percent(r: &UvReport) -> String {
    let p = r.overlap_fraction() * 100.0;
    if p < 1.0 {
        format!("{p:.1}%")
    } else {
        format!("{p:.0}%")
    }
}

/// One-line description of what's wrong, or `None` when the layout is fine.
fn problem_text(r: &UvReport) -> Option<String> {
    if !r.has_problems() {
        return None;
    }
    let mut parts = Vec::new();
    if r.overlap_fraction() > 0.01 {
        parts.push(format!(
            "{} of the painted area is shared by more than one part of the model, so paint repeats there",
            percent(r)
        ));
    }
    if r.outside > 0 {
        parts.push(format!("{} triangles reach outside the texture", r.outside));
    }
    if r.degenerate > 0 {
        parts.push(format!(
            "{} triangles have no UV space and can't be painted",
            r.degenerate
        ));
    }
    Some(parts.join("; "))
}

/// The warning strip over the 3D viewport. Call inside the viewport rect.
pub(super) fn banner(ui: &mut Ui, rect: egui::Rect, core: &mut Core) {
    let Some((key, report)) = core.uv.report.as_ref() else {
        return;
    };
    if core.uv.dismissed == Some(*key) || core.uv.dialog_open {
        return;
    }
    let Some(text) = problem_text(report) else {
        return;
    };
    let key = *key;
    let pal = UiPalette::of(ui);
    let area = egui::Area::new(Id::new("uv_problem_banner"))
        .order(egui::Order::Foreground)
        .fixed_pos(rect.left_top() + egui::vec2(12.0, 10.0));
    area.show(ui.ctx(), |ui| {
        egui::Frame::new()
            .fill(if pal.dark {
                egui::Color32::from_rgb(62, 44, 20)
            } else {
                egui::Color32::from_rgb(255, 240, 210)
            })
            .stroke(egui::Stroke::new(
                1.0,
                egui::Color32::from_rgb(214, 150, 40),
            ))
            .corner_radius(6.0)
            .inner_margin(egui::Margin::symmetric(10, 6))
            .show(ui, |ui| {
                ui.set_max_width((rect.width() - 140.0).clamp(240.0, 560.0));
                ui.horizontal_wrapped(|ui| {
                    ui.label(egui::RichText::new("UV problem:").strong());
                    ui.label(text);
                });
                ui.horizontal(|ui| {
                    if ui_kit::button(ui, "Fix with Smart UV…", ui_kit::Btn::Accent).clicked() {
                        core.uv.dialog_open = true;
                    }
                    if ui_kit::button(ui, "Show in UV view", ui_kit::Btn::Normal)
                        .on_hover_text("Overlapping triangles are filled red in the UV overlay")
                        .clicked()
                    {
                        core.show_uv_overlay = true;
                    }
                    if ui_kit::button(ui, "Ignore", ui_kit::Btn::Normal)
                        .on_hover_text("Mirrored or stacked UVs can be on purpose")
                        .clicked()
                    {
                        core.uv.dismissed = Some(key);
                    }
                });
            });
    });
}

/// The "Smart UV" dialog.
pub(super) fn dialog(ctx: &egui::Context, core: &mut Core) {
    if !core.uv.dialog_open {
        return;
    }
    let linked = core.live.is_linked();
    let connected = core.live.linked_and_connected();
    let mut close = false;
    let mut run = false;
    egui::Modal::new(Id::new("smart_uv")).show(ctx, |ui| {
        ui.set_max_width(400.0);
        ui.heading("Smart UV Unwrap");
        ui.add_space(4.0);
        match core.uv.report() {
            Some(r) => match problem_text(r) {
                Some(t) => ui.label(format!("Current layout: {t}.")),
                None => ui.label("The current layout has no overlaps."),
            },
            None => ui.label(""),
        };
        ui.label(
            "The model is cut into flat pieces along sharp bends and laid out so \
             no two surfaces share texture space. Your paint moves with the \
             surface; the undo history is cleared.",
        );
        ui.add_space(6.0);
        egui::Grid::new("smart_uv_grid")
            .num_columns(2)
            .show(ui, |ui| {
                ui.label("Angle limit");
                ui.add(egui::Slider::new(&mut core.uv.angle, 15.0..=89.0).suffix("°"))
                    .on_hover_text(
                        "Lower makes more, flatter pieces (less stretching, more seams)",
                    );
                ui.end_row();
                ui.label("Gap between pieces");
                ui.add(egui::Slider::new(&mut core.uv.margin_px, 1.0..=32.0).suffix(" px"))
                    .on_hover_text("Room for the paint to bleed past each piece's edge");
                ui.end_row();
            });
        ui.add_space(6.0);
        if linked {
            ui.label(if connected {
                "This object is linked to Blender: Blender unwraps it into a \
                 \"PixForge UV\" map so both apps keep the same layout."
            } else {
                "This object is linked to Blender, which is not connected. \
                 Reconnect from Blender to unwrap it there."
            });
        }
        if core.uv.awaiting_blender {
            ui.horizontal(|ui| {
                ui.spinner();
                ui.label("Waiting for Blender…");
            });
        }
        ui.add_space(8.0);
        ui.horizontal(|ui| {
            let can = core.mesh.is_some() && !core.uv.awaiting_blender && (!linked || connected);
            if ui
                .add_enabled(
                    can,
                    egui::Button::new(if linked {
                        "Unwrap in Blender"
                    } else {
                        "Unwrap"
                    }),
                )
                .clicked()
            {
                run = true;
            }
            if ui_kit::button(ui, "Close", ui_kit::Btn::Normal).clicked()
                || ui.input(|i| i.key_pressed(egui::Key::Escape))
            {
                close = true;
            }
        });
    });
    if run {
        unwrap(core);
        if !core.uv.awaiting_blender {
            close = true;
        }
    }
    if close {
        core.uv.dialog_open = false;
    }
}

fn settings(core: &Core) -> UnwrapSettings {
    let res = core
        .mesh
        .as_ref()
        .and_then(|m| m.layers.first())
        .map_or(core.atlas_res, |l| l.texture.width.max(l.texture.height));
    UnwrapSettings {
        angle_limit: core.uv.angle,
        margin: core.uv.margin_px,
        resolution: res.max(64),
    }
}

/// Runs the unwrap: in Blender for a linked object, here otherwise.
pub(super) fn unwrap(core: &mut Core) {
    let s = settings(core);
    if core.live.is_linked() {
        if !core.live.linked_and_connected() {
            core.status = "Connect Blender to unwrap its object".to_string();
            return;
        }
        core.live
            .request_unwrap(s.angle_limit, s.margin / s.resolution as f32);
        core.uv.awaiting_blender = true;
        core.uv.asked_at = Some(Instant::now());
        core.status = "Asked Blender to unwrap…".to_string();
        return;
    }
    let Some(mesh) = core.mesh.as_ref() else {
        return;
    };
    let Some(new) = crate::uv::smart_unwrap(mesh, &s) else {
        core.status = "Nothing to unwrap".to_string();
        return;
    };
    replace_geometry_rebaking(core, new, "Smart UV");
}

/// Swaps in geometry with a new UV layout (same triangles, same order) and
/// moves every layer's paint onto it. Undo snapshots hold layers only, so
/// the history is cleared: undoing past this would put old-layout paint on
/// the new layout.
pub(super) fn replace_geometry_rebaking(core: &mut Core, new: MeshData, source: &str) {
    let Some(mesh) = core.mesh.as_mut() else {
        return;
    };
    if new.indices.len() != mesh.indices.len() {
        core.status = format!("{source}: the triangle count changed; paint was not moved");
        return;
    }
    let old = MeshData {
        positions: std::mem::take(&mut mesh.positions),
        normals: std::mem::take(&mut mesh.normals),
        uvs: std::mem::take(&mut mesh.uvs),
        indices: std::mem::take(&mut mesh.indices),
        ..Default::default()
    };
    mesh.positions = new.positions;
    mesh.normals = new.normals;
    mesh.uvs = new.uvs;
    mesh.indices = new.indices;
    mesh.dirty = None;
    let gutter = (core.uv.margin_px * 0.5).ceil().max(2.0) as u32;
    let mut layers = std::mem::take(&mut mesh.layers);
    crate::uv::rebake_layers(&mut layers, &old, mesh, gutter);
    mesh.layers = layers;
    core.renderer.set_mesh(mesh);
    crate::paint::prewarm_mesh(mesh);
    core.smart.invalidate();
    core.hover_unwrap = None;
    core.history.clear();
    // Counts as an unsaved change (and makes the live link resend maps).
    core.history.edits += 1;
    super::decals::rerender_all(core);
    let tris = core.mesh.as_ref().map_or(0, |m| m.indices.len() / 3);
    finish_texture_change(
        core,
        format!(
            "{source}: unwrapped {} triangles with no overlaps; paint moved to the new layout",
            super::shell::group_thousands(tris)
        ),
    );
}

/// Red fill over overlapping triangles, for the UV overlay.
pub(super) fn paint_overlaps(
    painter: &egui::Painter,
    core: &Core,
    to_pos: impl Fn(f32, f32) -> egui::Pos2,
) {
    let (Some(r), Some(mesh)) = (core.uv.report(), core.mesh.as_ref()) else {
        return;
    };
    if r.overlapping == 0 || r.overlapping_tris.len() != mesh.indices.len() / 3 {
        return;
    }
    let fill = egui::Color32::from_rgba_unmultiplied(235, 60, 50, 110);
    let mut shape = egui::Mesh::default();
    for (ti, idx) in mesh.indices.chunks_exact(3).enumerate() {
        if !r.overlapping_tris[ti] {
            continue;
        }
        let base = shape.vertices.len() as u32;
        for &i in idx {
            let (u, v) = mesh.uvs[i as usize];
            shape.colored_vertex(to_pos(u, v), fill);
        }
        shape.add_triangle(base, base + 1, base + 2);
        if shape.vertices.len() > 60_000 {
            painter.add(std::mem::take(&mut shape));
        }
    }
    painter.add(shape);
}

/// Texture-menu entries.
pub(super) fn menu_ui(ui: &mut Ui, core: &mut Core) {
    let label = match core.uv.report() {
        Some(r) if r.overlap_fraction() > 0.01 => {
            format!("Smart UV Unwrap…  ({} overlap)", percent(r))
        }
        _ => "Smart UV Unwrap…".to_string(),
    };
    if ui
        .add_enabled(core.mesh.is_some(), egui::Button::new(label))
        .on_hover_text("Lay the model out again so no two surfaces share texture space")
        .clicked()
    {
        ui.close();
        core.uv.dialog_open = true;
    }
}
