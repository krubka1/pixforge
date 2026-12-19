//! The window layout, modelled on Blender's screen:
//!
//! ```text
//! ┌ top bar: menus · Paint 3D / Paint 2D / Split tabs ········ document · Export ┐
//! ├────┬──────────────────────────────────────────────┬──────────────────────────┤
//! │tool│ header: brush · color · radius · strength …  │ Layers                   │
//! │rail│                                   Overlays ⏷ ├──┬───────────────────────┤
//! │    │        3D viewport / 2D texture / split      │▣ │ Properties (Tool,     │
//! │    │                                              │▣ │ Color, Layer, Bake)   │
//! ├────┴──────────────────────────────────────────────┴──┴───────────────────────┤
//! └ status bar: mouse hints ····································· message · stats ┘
//! ```
//!
//! Every region is an "area" (a rounded box) separated by thin gaps. Nothing
//! can be closed by accident; View › Reset Layout restores every size.

use super::*;
use crate::ui_kit::{self, Fmt, ROW_H};

/// Deferred actions requested from inside panels that need the whole app
/// (file dialogs, loading). Run once the frame's panels are drawn.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(super) enum AppCommand {
    OpenModel,
    ImportImage,
    NewDecal,
}

/// The frame of one area: rounded body color with a 1px outer margin, so two
/// neighbouring areas show a 2px gap of window background between them.
pub(super) fn area_frame(ui: &Ui, inner: i8) -> egui::Frame {
    let pal = UiPalette::of(ui);
    egui::Frame::new()
        .fill(pal.area)
        .corner_radius(ui_kit::RADIUS_BOX)
        .outer_margin(egui::Margin::same(1))
        .inner_margin(egui::Margin::same(inner))
}

impl PixForgeApp {
    /// The whole frame: regions outer to inner, then floating windows.
    pub(super) fn shell(&mut self, ui: &mut Ui) {
        let pal = UiPalette::of(ui);
        ui.painter().rect_filled(ui.max_rect(), 0.0, pal.gap);

        super::perf::section("top bar", || self.top_bar(ui));

        egui::Panel::bottom("status_bar")
            .exact_size(22.0)
            .show_separator_line(false)
            .frame(
                egui::Frame::new()
                    .fill(pal.header)
                    .inner_margin(egui::Margin::symmetric(10, 0)),
            )
            .show(ui, |ui| {
                super::perf::section("status bar", || status_bar_ui(ui, &mut self.core))
            });

        if self.core.show_tool_strip {
            egui::Panel::left("tool_rail")
                .exact_size(38.0)
                .resizable(false)
                .show_separator_line(false)
                .frame(area_frame(ui, 4))
                .show(ui, |ui| tool_rail_ui(ui, &mut self.core));
        }

        egui::Panel::right("sidebar")
            .resizable(true)
            .default_size(340.0)
            .size_range(280.0..=640.0)
            .show_separator_line(false)
            .frame(egui::Frame::NONE)
            .show(ui, |ui| {
                super::perf::section("sidebar", || sidebar_ui(ui, &mut self.core))
            });

        egui::CentralPanel::default()
            .frame(egui::Frame::NONE)
            .show(ui, |ui| {
                super::perf::section("workspace", || workspace_ui(ui, &mut self.core))
            });

        super::perf::section("floating windows", || self.floating_windows(ui));

        if let Some(cmd) = self.core.command.take() {
            match cmd {
                AppCommand::OpenModel => self.prompt_open_model(),
                AppCommand::ImportImage => self.prompt_import_image(),
                AppCommand::NewDecal => super::decals::prompt_new_decal(&mut self.core),
            }
        }
    }

    /// Menus, workspace tabs, document name and the Export button.
    fn top_bar(&mut self, ui: &mut Ui) {
        let pal = UiPalette::of(ui);
        egui::Panel::top("top_bar")
            .exact_size(32.0)
            .show_separator_line(false)
            .frame(
                egui::Frame::new()
                    .fill(pal.gap)
                    .inner_margin(egui::Margin::symmetric(6, 0)),
            )
            .show(ui, |ui| {
                egui::MenuBar::new()
                    .config(
                        egui::containers::menu::MenuConfig::new()
                            .style(crate::app::blender_menu_style),
                    )
                    .ui(ui, |ui| {
                        ui.set_min_height(32.0);
                        // Each title gets its own padded hit area, so the gap
                        // between titles is clearly wider than the space
                        // inside one ("Live Link").
                        ui.spacing_mut().button_padding = egui::vec2(8.0, 4.0);
                        ui.spacing_mut().item_spacing.x = 2.0;
                        self.menus(ui);
                        ui.add_space(12.0);
                        workspace_tabs(ui, &mut self.core.layout.workspace);

                        ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                            let has_mesh = self.core.mesh.is_some();
                            ui.add_space(4.0);
                            if ui
                                .add_enabled_ui(has_mesh, |ui| {
                                    ui_kit::button(ui, "Export GLB", ui_kit::Btn::Accent)
                                })
                                .inner
                                .on_hover_text("Bake every layer and save the model as a .glb")
                                .clicked()
                            {
                                self.prompt_export_glb();
                            }
                            ui.add_space(8.0);
                            super::live::indicator(ui, &self.core);
                            let name = self.core.doc_name.as_deref().unwrap_or("Untitled");
                            ui.add_space(4.0);
                            ui.label(egui::RichText::new(name).color(pal.chrome_text_weak))
                                .on_hover_text(
                                    self.core
                                        .project_path
                                        .as_deref()
                                        .unwrap_or("Not saved as a project yet"),
                                );
                        });
                    });
            });
    }

    fn menus(&mut self, ui: &mut Ui) {
        /// Room for the longest label plus a gap before its shortcut.
        const MENU_MIN_W: f32 = 220.0;
        ui.style_mut().visuals.widgets.inactive.fg_stroke.color =
            UiPalette::of(ui).chrome_text_weak;
        let sc = self.core.shortcuts.clone();
        let key = move |a: ShortcutAction| {
            let b = sc.get(a);
            if b.is_bound() {
                b.label()
            } else {
                String::new()
            }
        };
        let has_mesh = self.core.mesh.is_some();
        let has_layers = self
            .core
            .mesh
            .as_ref()
            .is_some_and(|m| !m.layers.is_empty());

        ui.menu_button("File", |ui| {
            ui.set_min_width(MENU_MIN_W);
            if ui
                .add(egui::Button::new("Open Model…").shortcut_text(key(ShortcutAction::OpenModel)))
                .on_hover_text("Load a .gltf / .glb to paint")
                .clicked()
            {
                ui.close();
                self.prompt_open_model();
            }
            if ui
                .add(
                    egui::Button::new("Open Project…")
                        .shortcut_text(key(ShortcutAction::OpenProject)),
                )
                .on_hover_text("Open a .pixforge project with all layers")
                .clicked()
            {
                ui.close();
                self.prompt_open_project();
            }
            ui.separator();
            if ui
                .add_enabled(
                    has_mesh,
                    egui::Button::new("Save Project")
                        .shortcut_text(key(ShortcutAction::SaveProject)),
                )
                .clicked()
            {
                ui.close();
                self.prompt_save_project();
            }
            if ui
                .add_enabled(has_mesh, egui::Button::new("Save Project As…"))
                .clicked()
            {
                ui.close();
                self.prompt_save_project_as();
            }
            ui.separator();
            ui.menu_button("Import", |ui| {
                ui.set_min_width(MENU_MIN_W);
                if ui
                    .add_enabled(has_layers, egui::Button::new("Image to Active Layer…"))
                    .on_hover_text("Fit a PNG/JPG onto the active layer")
                    .clicked()
                {
                    ui.close();
                    self.prompt_import_image();
                }
                if ui
                    .add(
                        egui::Button::new("Environment / Skybox…")
                            .shortcut_text(key(ShortcutAction::OpenEnvironment)),
                    )
                    .clicked()
                {
                    ui.close();
                    self.prompt_open_environment();
                }
                if ui
                    .add_enabled(
                        self.core.env_path.is_some(),
                        egui::Button::new("Clear Skybox"),
                    )
                    .on_hover_text("Back to the analytic sky")
                    .clicked()
                {
                    ui.close();
                    clear_environment(&mut self.core);
                }
            });
            ui.menu_button("Export", |ui| {
                ui.set_min_width(MENU_MIN_W);
                if ui
                    .add_enabled(has_mesh, egui::Button::new("Model (.glb)…"))
                    .on_hover_text("Bake every layer (albedo, material, height) into a .glb")
                    .clicked()
                {
                    ui.close();
                    self.prompt_export_glb();
                }
                if ui
                    .add_enabled(has_layers, egui::Button::new("Albedo Atlas (.png)…"))
                    .on_hover_text("Save the flattened color atlas as a PNG")
                    .clicked()
                {
                    ui.close();
                    self.prompt_export_albedo();
                }
                ui.separator();
                ui.menu_button("Texture Set (PNGs)", |ui| {
                    ui.set_min_width(MENU_MIN_W);
                    for preset in crate::export::ExportPreset::ALL {
                        let current = preset == self.core.export_preset;
                        let label = if current {
                            format!("{} ✓", preset.name())
                        } else {
                            preset.name().to_string()
                        };
                        if ui
                            .add_enabled(has_layers, egui::Button::new(label))
                            .on_hover_text(preset.description())
                            .clicked()
                        {
                            ui.close();
                            self.prompt_export_textures(preset);
                        }
                    }
                });
            });
            ui.separator();
            if ui.button("Quit").clicked() {
                ui.close();
                ui.ctx().send_viewport_cmd(egui::ViewportCommand::Close);
            }
        });

        ui.menu_button("Edit", |ui| {
            ui.set_min_width(MENU_MIN_W);
            if ui
                .add_enabled(
                    self.core.history.can_undo(),
                    egui::Button::new("Undo").shortcut_text(key(ShortcutAction::Undo)),
                )
                .clicked()
            {
                ui.close();
                self.undo();
            }
            if ui
                .add_enabled(
                    self.core.history.can_redo(),
                    egui::Button::new("Redo").shortcut_text(key(ShortcutAction::Redo)),
                )
                .clicked()
            {
                ui.close();
                self.redo();
            }
            ui.separator();
            if ui
                .add(
                    egui::Button::new("Swap Colors").shortcut_text(key(ShortcutAction::SwapColors)),
                )
                .clicked()
            {
                ui.close();
                swap_colors(&mut self.core);
            }
            ui.separator();
            if ui
                .add(
                    egui::Button::new("Preferences…")
                        .shortcut_text(key(ShortcutAction::Preferences)),
                )
                .clicked()
            {
                ui.close();
                self.core.prefs_open = true;
            }
        });

        ui.menu_button("View", |ui| {
            ui.set_min_width(MENU_MIN_W);
            let ws = &mut self.core.layout.workspace;
            ui.radio_value(ws, Workspace::View3d, "Paint 3D");
            ui.radio_value(ws, Workspace::Texture2d, "Paint 2D");
            ui.radio_value(ws, Workspace::Split, "Split");
            ui.separator();
            ui.checkbox(&mut self.core.show_tool_strip, "Toolbar")
                .on_hover_text(format!(
                    "The tool buttons on the left ({})",
                    key(ShortcutAction::ToggleTools3d)
                ));
            ui.separator();
            if ui
                .button("Reset Layout")
                .on_hover_text("Restore every region's default size and open state")
                .clicked()
            {
                ui.close();
                self.core.layout = LayoutMemory::default();
                self.core.show_tool_strip = true;
                // Region sizes and panel open states live in egui's data.
                ui.ctx().data_mut(|d| d.clear());
                self.core.status = "Layout reset".to_string();
            }
        });

        ui.menu_button("Texture", |ui| {
            ui.set_min_width(MENU_MIN_W);
            texture_menu_ui(ui, &mut self.core)
        });

        ui.menu_button("Live Link", |ui| {
            ui.set_min_width(MENU_MIN_W);
            super::live::menu_ui(ui, &mut self.core)
        });

        ui.menu_button("Help", |ui| {
            ui.set_min_width(MENU_MIN_W);
            if ui.button("Keyboard Shortcuts…").clicked() {
                ui.close();
                self.core.prefs_tab = PrefsTab::Shortcuts;
                self.core.prefs_open = true;
            }
            ui.separator();
            ui.label(
                egui::RichText::new(format!("PixForge {}", env!("CARGO_PKG_VERSION"))).strong(),
            );
            ui.label(
                egui::RichText::new("Stylized 3D texture painter")
                    .small()
                    .weak(),
            );
        });
    }

    fn floating_windows(&mut self, ui: &mut Ui) {
        let ctx = ui.ctx().clone();

        let mut open = self.core.prefs_open;
        // Fixed size: a resizable window grows with its content, and rows that
        // fill the available width then widen it every frame.
        egui::Window::new("Preferences")
            .open(&mut open)
            .collapsible(false)
            .resizable(false)
            .fixed_size([620.0, 420.0])
            .constrain(true)
            .frame(
                egui::Frame::window(ui.style())
                    .fill(UiPalette::of(ui).area)
                    .inner_margin(egui::Margin {
                        left: 6,
                        right: 6,
                        top: 6,
                        bottom: 6,
                    }),
            )
            .pivot(egui::Align2::CENTER_CENTER)
            .default_pos(ctx.content_rect().center())
            .show(&ctx, |ui| prefs_ui(ui, &mut self.core));
        self.core.prefs_open = open && self.core.prefs_open;

        if self.core.confirm_blank {
            let mut choice = None;
            egui::Modal::new(Id::new("confirm_blank")).show(&ctx, |ui| {
                ui.set_max_width(340.0);
                ui.heading("Start a blank canvas?");
                ui.add_space(4.0);
                ui.label(format!(
                    "Every layer is replaced by one empty {0}×{0} layer. \
                     You can undo this with {1}.",
                    self.core.atlas_res,
                    self.core.shortcuts.get(ShortcutAction::Undo).label(),
                ));
                ui.add_space(10.0);
                ui.horizontal(|ui| {
                    if ui_kit::button(ui, "Replace layers", ui_kit::Btn::Danger).clicked() {
                        choice = Some(true);
                    }
                    if ui_kit::button(ui, "Cancel", ui_kit::Btn::Normal).clicked()
                        || ui.input(|i| i.key_pressed(egui::Key::Escape))
                    {
                        choice = Some(false);
                    }
                });
            });
            if let Some(go) = choice {
                self.core.confirm_blank = false;
                if go {
                    new_blank_canvas(&mut self.core);
                }
            }
        }
    }

    fn prompt_import_image(&mut self) {
        super::dialogs::ask(
            &mut self.core,
            rfd::AsyncFileDialog::new()
                .add_filter("Images", &["png", "jpg", "jpeg", "bmp", "webp"]),
            super::dialogs::Ask::Open,
            super::dialogs::Then::ImportImage,
        );
    }

    fn prompt_export_glb(&mut self) {
        let name = suggested_name(&self.core, "glb");
        super::dialogs::ask(
            &mut self.core,
            rfd::AsyncFileDialog::new()
                .add_filter("glTF binary", &["glb"])
                .set_file_name(&name),
            super::dialogs::Ask::Save,
            super::dialogs::Then::ExportGlb,
        );
    }

    /// Picks a folder and writes the layer stack there as `preset`'s maps.
    fn prompt_export_textures(&mut self, preset: crate::export::ExportPreset) {
        self.core.export_preset = preset;
        super::dialogs::ask(
            &mut self.core,
            rfd::AsyncFileDialog::new().set_title(format!("Export {} textures to…", preset.name())),
            super::dialogs::Ask::Folder,
            super::dialogs::Then::ExportTextures,
        );
    }

    /// Writes the layer stack into `dir` as the export preset's maps.
    pub(super) fn finish_export_textures(&mut self, dir: &std::path::Path) {
        let preset = self.core.export_preset;
        let stem = suggested_name(&self.core, "png");
        let stem = stem.strip_suffix(".png").unwrap_or(&stem);
        let Some(mesh) = self.core.mesh.as_ref() else {
            self.core.status = "Nothing to export — no model loaded".to_string();
            return;
        };
        self.core.status = match crate::export::export_texture_set(dir, stem, mesh, preset) {
            Ok(files) => format!(
                "Exported {} {} maps to {}",
                files.len(),
                preset.name(),
                dir.display()
            ),
            Err(e) => format!("Texture export failed: {e}"),
        };
    }

    fn prompt_export_albedo(&mut self) {
        let name = suggested_name(&self.core, "png");
        super::dialogs::ask(
            &mut self.core,
            rfd::AsyncFileDialog::new()
                .add_filter("PNG image", &["png"])
                .set_file_name(&name),
            super::dialogs::Ask::Save,
            super::dialogs::Then::ExportAlbedo,
        );
    }
}

/// `<document stem>.<ext>`, falling back to `pixforge_model.<ext>`.
fn suggested_name(core: &Core, ext: &str) -> String {
    let stem = core
        .doc_name
        .as_deref()
        .map(|n| n.rsplit_once('.').map_or(n, |(s, _)| s).to_string())
        .unwrap_or_else(|| "pixforge_model".to_string());
    format!("{}.{ext}", sanitize_file_name(&stem))
}

pub(super) fn swap_colors(core: &mut Core) {
    std::mem::swap(&mut core.brush.color, &mut core.secondary_color);
    core.status = "Swapped primary and secondary colors".to_string();
}

pub(super) fn clear_environment(core: &mut Core) {
    core.renderer.set_environment(None);
    core.env_path = None;
    core.status = "Cleared skybox — analytic sky".to_string();
}

// ---------------------------------------------------------------- texture menu

fn texture_menu_ui(ui: &mut Ui, core: &mut Core) {
    let dims = core
        .mesh
        .as_ref()
        .and_then(|m| m.layers.first())
        .map(|l| (l.texture.width, l.texture.height));
    let pal = UiPalette::of(ui);
    ui.label(
        egui::RichText::new(match dims {
            Some((w, h)) => format!("Current atlas: {w} × {h}"),
            None => "No texture yet".to_string(),
        })
        .color(pal.chrome_text_weak),
    );
    ui.separator();
    ui.menu_button(format!("Target size: {} px", core.atlas_res), |ui| {
        for res in [256u32, 512, 1024, 2048, 4096] {
            if ui
                .radio_value(&mut core.atlas_res, res, format!("{res} px"))
                .clicked()
            {
                ui.close();
            }
        }
    });
    let differs = dims.is_some_and(|(w, h)| w.max(h) != core.atlas_res);
    if ui
        .add_enabled(
            differs,
            egui::Button::new(format!("Resize All Layers to {} px", core.atlas_res)),
        )
        .on_hover_text("Resample every layer so the atlas' longest side matches the target size")
        .clicked()
    {
        ui.close();
        resize_all_layers(core);
    }
    super::uvfix::menu_ui(ui, core);
    if ui
        .add_enabled(core.mesh.is_some(), egui::Button::new("New Blank Canvas…"))
        .on_hover_text("Replace all layers with one empty layer at the target size")
        .clicked()
    {
        ui.close();
        core.confirm_blank = true;
    }
}

pub(super) fn resize_all_layers(core: &mut Core) {
    let target = core.atlas_res;
    let Some(mesh) = core.mesh.as_mut() else {
        return;
    };
    let Some(tex) = mesh.active_layer_texture() else {
        return;
    };
    if tex.width.max(tex.height) == target {
        return;
    }
    core.history.record(snapshot_of(mesh));
    for layer in &mut mesh.layers {
        layer.texture = crate::io::resize_atlas(&layer.texture, target);
        if let Some(m) = layer.mask.as_mut() {
            *m = crate::io::resize_atlas(m, target);
        }
        if let Some(p) = layer.pattern.as_mut() {
            let p = std::sync::Arc::make_mut(p);
            p.height = crate::io::resize_atlas(&p.height, target);
        }
    }
    finish_texture_change(core, format!("Resized atlas to {target} px"));
}

pub(super) fn new_blank_canvas(core: &mut Core) {
    let target = core.atlas_res;
    let Some(mesh) = core.mesh.as_mut() else {
        return;
    };
    let (cw, ch) = mesh
        .active_layer_texture()
        .map_or((0, 0), |t| (t.width, t.height));
    let (bw, bh) = if cw.max(ch) == 0 {
        (target, target)
    } else {
        let scale = target as f32 / cw.max(ch).max(1) as f32;
        (
            (cw as f32 * scale).round().max(1.0) as u32,
            (ch as f32 * scale).round().max(1.0) as u32,
        )
    };
    core.history.record(snapshot_of(mesh));
    mesh.layers.clear();
    mesh.layers.push(crate::io::Layer::blank(
        "Layer 1",
        bw,
        bh,
        [240, 240, 240, 255],
    ));
    mesh.active_layer = 0;
    finish_texture_change(core, format!("New blank canvas {bw}×{bh}"));
}

/// Paint 3D / Paint 2D / Split as Blender-style workspace tabs after the menus.
fn workspace_tabs(ui: &mut Ui, ws: &mut Workspace) {
    for (w, label, tip) in [
        (Workspace::View3d, "Paint 3D", "Paint on the model"),
        (
            Workspace::Texture2d,
            "Paint 2D",
            "Paint on the flat texture atlas",
        ),
        (Workspace::Split, "Split", "Model and texture side by side"),
    ] {
        if ui_kit::header_button(ui, label, *ws == w)
            .on_hover_text(tip)
            .clicked()
        {
            *ws = w;
        }
    }
}

// ---------------------------------------------------------------- tool rail

/// Blender's toolbar: one button per tool, then undo / redo at the bottom.
fn tool_rail_ui(ui: &mut Ui, core: &mut Core) {
    ui.vertical_centered(|ui| {
        ui.spacing_mut().item_spacing.y = 2.0;
        for index in 0..TOOLS.len() {
            tool_strip_button(ui, core, index, 40.0);
            if index == 1 {
                ui.add_space(6.0);
            }
        }
        ui.add_space(6.0);
        let sticker = sticker_button(ui, core.mesh.is_some()).on_hover_text(
            "Stickers: place an image on the model, then move, resize and rotate it",
        );
        super::decals::sticker_panel(&sticker, core);
        ui.with_layout(egui::Layout::bottom_up(egui::Align::Center), |ui| {
            let pal = UiPalette::of(ui);
            let (can_undo, can_redo) = (core.history.can_undo(), core.history.can_redo());
            let tint = |on: bool| if on { pal.chrome_text } else { pal.card_border };
            let redo_tip = format!(
                "Redo ({})",
                core.shortcuts.get(ShortcutAction::Redo).label()
            );
            let undo_tip = format!(
                "Undo ({})",
                core.shortcuts.get(ShortcutAction::Undo).label()
            );
            if icon_button(
                ui,
                &core.icons.redo.clone(),
                17.0,
                can_redo,
                tint(can_redo),
                &redo_tip,
            )
            .clicked()
            {
                redo_action(core);
            }
            if icon_button(
                ui,
                &core.icons.undo.clone(),
                17.0,
                can_undo,
                tint(can_undo),
                &undo_tip,
            )
            .clicked()
            {
                undo_action(core);
            }
        });
    });
}

/// Toolbar button with a drawn "picture" glyph.
fn sticker_button(ui: &mut Ui, enabled: bool) -> egui::Response {
    let side = 34.0;
    let sense = if enabled {
        egui::Sense::click()
    } else {
        egui::Sense::hover()
    };
    let (rect, resp) = ui.allocate_exact_size(egui::vec2(side, side), sense);
    let pal = UiPalette::of(ui);
    let p = ui.painter();
    if resp.hovered() && enabled {
        p.rect_filled(rect, egui::CornerRadius::same(RADIUS_CONTROL), pal.field);
    }
    let tint = if enabled {
        pal.chrome_text
    } else {
        pal.card_border
    };
    let r = egui::Rect::from_center_size(rect.center(), egui::vec2(20.0, 16.0));
    p.rect_stroke(
        r,
        2.5,
        egui::Stroke::new(1.6, tint),
        egui::StrokeKind::Middle,
    );
    p.circle_filled(r.left_top() + egui::vec2(6.0, 5.0), 1.8, tint);
    p.add(egui::Shape::line(
        vec![
            r.left_bottom() + egui::vec2(2.0, -2.0),
            r.left_bottom() + egui::vec2(8.0, -8.0),
            r.left_bottom() + egui::vec2(12.0, -4.0),
            r.left_bottom() + egui::vec2(15.0, -7.0),
            r.right_bottom() + egui::vec2(-2.0, -2.0),
        ],
        egui::Stroke::new(1.6, tint),
    ));
    resp
}

// ---------------------------------------------------------------- status bar

fn tool_hint(core: &Core) -> &'static str {
    if super::decals::active(core) {
        return "Drag inside  Move    Drag corner  Resize    Drag edge  Stretch    Drag knob  Rotate    Click model  Place here    MMB  Orbit";
    }
    if core.layout.workspace == Workspace::Texture2d {
        // The 2D canvas pans and zooms instead of orbiting.
        return match core.active_tool {
            0 => "LMB  Paint    Shift LMB  Line    RMB  Brush menu    MMB / Space LMB  Pan    Wheel  Zoom    + −  Zoom step    Shift Wheel  Radius",
            1 => "LMB  Erase    Shift LMB  Line    MMB / Space LMB  Pan    Wheel  Zoom    Shift Wheel  Radius",
            2 => "LMB  Fill region    MMB / Space LMB  Pan    Wheel  Zoom",
            3 => "LMB  Sample color (back to Brush)    MMB / Space LMB  Pan    Wheel  Zoom",
            _ => "LMB  Paint squares (ignores the brush)    MMB / Space LMB  Pan    Wheel  Zoom",
        };
    }
    match core.active_tool {
        0 => "LMB  Paint    Shift LMB  Line    RMB  Brush menu    MMB  Orbit    Shift MMB  Pan    Shift Wheel  Radius",
        1 => "LMB  Erase    Shift LMB  Line    MMB  Orbit    Shift Wheel  Radius",
        2 => "LMB  Fill region    MMB  Orbit",
        3 => "LMB  Sample color (back to Brush)    MMB  Orbit",
        _ => "LMB  Paint squares (ignores the brush)    MMB  Orbit",
    }
}

fn status_bar_ui(ui: &mut Ui, core: &mut Core) {
    let pal = UiPalette::of(ui);
    let small = |t: String| {
        egui::RichText::new(t)
            .size(11.5)
            .color(pal.chrome_text_weak)
    };
    ui.horizontal_centered(|ui| {
        ui.spacing_mut().item_spacing.x = 10.0;
        ui.add_space(4.0);
        shortcut_hints(ui, tool_hint(core));
        ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
            if let Some(mesh) = core.mesh.as_ref() {
                let tris = mesh.indices.len() / 3;
                let mut parts = vec![format!("{} tris", group_thousands(tris))];
                if let Some(l) = mesh.layers.first() {
                    parts.push(format!("{} × {} px", l.texture.width, l.texture.height));
                }
                parts.push(format!(
                    "{} layer{}",
                    mesh.layers.len(),
                    if mesh.layers.len() == 1 { "" } else { "s" }
                ));
                ui.label(small(parts.join("     ")));
            }
            if core.smart.job.is_some() {
                ui.add(egui::Spinner::new().size(12.0));
                ui.label(small("Baking mesh maps…".to_string()));
            }
            // Reports fade out after a few seconds (like Blender's report
            // line) instead of sitting in the status bar forever.
            let id = egui::Id::new("status_since");
            let now = ui.input(|i| i.time);
            let since = ui.data_mut(|d| {
                let e = d.get_temp_mut_or_insert_with(id, || (String::new(), now));
                if e.0 != core.status {
                    *e = (core.status.clone(), now);
                }
                e.1
            });
            let age = now - since;
            if age < 5.0 && !core.status.is_empty() {
                let fade = ((5.0 - age) as f32).clamp(0.0, 1.0);
                ui.add(
                    egui::Label::new(
                        egui::RichText::new(&core.status)
                            .size(11.5)
                            .color(pal.chrome_text.gamma_multiply(fade)),
                    )
                    .truncate(),
                );
                ui.ctx()
                    .request_repaint_after(std::time::Duration::from_millis(if age > 4.0 {
                        33
                    } else {
                        250
                    }));
            }
        });
    });
}

/// Draws a hint line written as "Keys  Action    Keys  Action": the keys in
/// normal text, the action after them in quiet text.
fn shortcut_hints(ui: &mut Ui, hint: &str) {
    let pal = UiPalette::of(ui);
    let mut job = egui::text::LayoutJob::default();
    let fmt = |color| egui::TextFormat {
        font_id: egui::FontId::proportional(11.5),
        color,
        ..Default::default()
    };
    for (n, item) in hint
        .split("    ")
        .filter(|t| !t.trim().is_empty())
        .enumerate()
    {
        let (keys, action) = item.trim().split_once("  ").unwrap_or((item.trim(), ""));
        if n > 0 {
            job.append("", 22.0, fmt(pal.chrome_text_weak));
        }
        job.append(keys, 0.0, fmt(pal.chrome_text));
        job.append(action, 6.0, fmt(pal.chrome_text_weak));
    }
    job.wrap.max_rows = 1;
    job.wrap.max_width = ui.available_width() * 0.7;
    job.wrap.break_anywhere = true;
    ui.label(job);
}

pub(super) fn group_thousands(n: usize) -> String {
    let s = n.to_string();
    let mut out = String::new();
    for (i, ch) in s.chars().enumerate() {
        if i > 0 && (s.len() - i).is_multiple_of(3) {
            out.push(',');
        }
        out.push(ch);
    }
    out
}

// ---------------------------------------------------------------- sidebar

/// Right side: the Layers area on top, the Properties area below it.
fn sidebar_ui(ui: &mut Ui, core: &mut Core) {
    // Sized to the stack (3..10 rows visible; more scroll), so one layer
    // doesn't leave a tall empty box above the properties.
    // Sized to the stack (up to 7 rows visible; more scroll). An empty
    // stack still gets room for its "add a layer" hint.
    let n = core.mesh.as_ref().map_or(0, |m| m.layers.len());
    let rows = if n == 0 { 2.0 } else { n.min(7) as f32 };
    egui::Panel::top("layers_area")
        .resizable(false)
        .exact_size(52.0 + rows * 48.0)
        .show_separator_line(false)
        .frame(area_frame(ui, 6))
        .show(ui, |ui| {
            super::perf::section("layers", || layers_block_ui(ui, core))
        });

    area_frame(ui, 0).show(ui, |ui| {
        ui.set_min_size(ui.available_size());
        super::perf::section("properties", || properties_ui(ui, core));
    });
}

/// Properties area: labelled tabs across the top, the page below.
fn properties_ui(ui: &mut Ui, core: &mut Core) {
    let pal = UiPalette::of(ui);
    let color = core.brush.color;
    let tabs = [
        (SideTab::Tool, "Brush", "Brush, stroke and texture settings"),
        (SideTab::Color, "Color", "Color picker and palettes"),
        (
            SideTab::Layer,
            "Layer",
            "Blend, opacity, mask and surface material",
        ),
        (SideTab::Bake, "Maps", "Baked mesh maps and smart materials"),
        (
            SideTab::Look,
            "Look",
            "Pixel look: pixel size, palette, dither and baked shading",
        ),
    ];
    let (strip, _) =
        ui.allocate_exact_size(egui::vec2(ui.available_width(), 34.0), egui::Sense::hover());
    let inner = strip.shrink2(egui::vec2(8.0, 0.0));
    let w = inner.width() / tabs.len() as f32;
    ui.painter().hline(
        strip.x_range(),
        strip.bottom() - 0.5,
        egui::Stroke::new(1.0, pal.card_border),
    );
    for (i, (tab, label, tip)) in tabs.iter().enumerate() {
        let cell = egui::Rect::from_min_size(
            egui::pos2(inner.left() + w * i as f32, strip.top()),
            egui::vec2(w, strip.height()),
        );
        let resp = ui
            .interact(cell, egui::Id::new(("prop_tab", i)), egui::Sense::click())
            .on_hover_text(*tip);
        let active = core.layout.side_tab == *tab;
        let text_col = if active || resp.hovered() {
            pal.chrome_text
        } else {
            pal.chrome_text_weak
        };
        let galley = ui.painter().layout_no_wrap(
            label.to_string(),
            egui::FontId::proportional(ui_kit::FONT),
            text_col,
        );
        let dot = *tab == SideTab::Color;
        let total = galley.size().x + if dot { 14.0 } else { 0.0 };
        let mut x = cell.center().x - total / 2.0;
        if dot {
            let c = egui::pos2(x + 4.5, cell.center().y);
            ui.painter().circle_filled(
                c,
                4.5,
                egui::Color32::from_rgb(color[0], color[1], color[2]),
            );
            ui.painter().circle_stroke(
                c,
                4.5,
                egui::Stroke::new(1.0, egui::Color32::from_black_alpha(120)),
            );
            x += 14.0;
        }
        ui.painter().galley(
            egui::pos2(x, cell.center().y - galley.size().y / 2.0),
            galley,
            text_col,
        );
        if active {
            ui.painter().rect_filled(
                egui::Rect::from_min_max(
                    egui::pos2(cell.left() + 10.0, strip.bottom() - 2.0),
                    egui::pos2(cell.right() - 10.0, strip.bottom()),
                ),
                1.0,
                ACCENT,
            );
        }
        if resp.clicked() {
            core.layout.side_tab = *tab;
        }
    }

    let tab = core.layout.side_tab;
    egui::ScrollArea::vertical()
        .id_salt(("prop_page", tab as u8))
        .auto_shrink([false, false])
        .show(ui, |ui| {
            egui::Frame::new()
                .inner_margin(egui::Margin::same(6))
                .show(ui, |ui| {
                    ui.set_width(ui.available_width());
                    match tab {
                        SideTab::Tool => super::panels::tool_tab_ui(ui, core),
                        SideTab::Color => super::panels::color_tab_ui(ui, core),
                        SideTab::Layer => super::panels::layer_props_ui(ui, core),
                        SideTab::Bake => smart_materials_ui(ui, core),
                        SideTab::Look => super::look::look_tab_ui(ui, core),
                    }
                });
        });
}

/// Header (title + layer actions) above the layer list.
fn layers_block_ui(ui: &mut Ui, core: &mut Core) {
    let pal = UiPalette::of(ui);
    ui.horizontal(|ui| {
        ui.add_space(6.0);
        ui.label(
            egui::RichText::new("Layers")
                .font(crate::app::display_font(12.5))
                .color(pal.chrome_text),
        );
        ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
            ui.spacing_mut().item_spacing.x = 2.0;
            let theme = pal.chrome_text;
            let dim = pal.card_border;
            let icons = core.icons.clone();
            let mut op = None;
            ui_kit::menu_button(ui, "…", |ui| {
                if ui
                    .add_enabled(
                        layer_op_enabled(core, LayerOp::AddFill),
                        egui::Button::new("New Fill Layer"),
                    )
                    .on_hover_text(
                        "A layer of the brush color behind a black mask: give it a material, \
                         then paint to reveal it",
                    )
                    .clicked()
                {
                    ui.close();
                    op = Some(LayerOp::AddFill);
                }
                ui.separator();
                for (o, label) in [
                    (LayerOp::MoveUp, "Move Up"),
                    (LayerOp::MoveDown, "Move Down"),
                    (LayerOp::FlipX, "Flip Horizontally"),
                    (LayerOp::FlipY, "Flip Vertically"),
                ] {
                    if ui
                        .add_enabled(layer_op_enabled(core, o), egui::Button::new(label))
                        .clicked()
                    {
                        ui.close();
                        op = Some(o);
                    }
                }
                ui.separator();
                if ui
                    .add_enabled(
                        core.mesh.as_ref().is_some_and(|m| !m.layers.is_empty()),
                        egui::Button::new("Import Image to Layer…"),
                    )
                    .clicked()
                {
                    ui.close();
                    core.command = Some(AppCommand::ImportImage);
                }
                if ui
                    .add_enabled(
                        core.mesh.is_some(),
                        egui::Button::new("New Decal from Image…"),
                    )
                    .on_hover_text(
                        "Project an image onto the model as its own layer; move, scale and \
                         rotate it in the 3D view",
                    )
                    .clicked()
                {
                    ui.close();
                    core.command = Some(AppCommand::NewDecal);
                }
            })
            .response
            .on_hover_text("More layer actions");
            for (o, icon, tip) in [
                (LayerOp::Delete, &icons.trash, "Delete layer (undoable)"),
                (LayerOp::Duplicate, &icons.copy, "Duplicate layer"),
                (LayerOp::Add, &icons.plus, "New layer above the active one"),
            ] {
                let on = layer_op_enabled(core, o);
                if icon_button(ui, icon, 15.0, on, if on { theme } else { dim }, tip).clicked() {
                    op = Some(o);
                }
            }
            if let Some(o) = op {
                apply_layer_op(core, o);
            }
        });
    });
    ui.add_space(2.0);
    if core.mesh.is_none() {
        ui_kit::empty_state(
            ui,
            "No model loaded",
            "Open a .gltf / .glb to start painting",
        );
        ui.vertical_centered(|ui| {
            if ui_kit::button(ui, "Open Model…", ui_kit::Btn::Accent).clicked() {
                core.command = Some(AppCommand::OpenModel);
            }
        });
        return;
    }
    egui::ScrollArea::vertical()
        .id_salt("layer_list")
        .auto_shrink([false, false])
        .show(ui, |ui| layers_ui(ui, core));
}

// ---------------------------------------------------------------- workspace

/// The central area: one header row (tool settings, Overlays, Lighting), then
/// the 3D viewport, the 2D texture editor, or both side by side.
fn workspace_ui(ui: &mut Ui, core: &mut Core) {
    let pal = UiPalette::of(ui);
    egui::Frame::new()
        .fill(pal.area)
        .corner_radius(ui_kit::RADIUS_BOX)
        .outer_margin(egui::Margin::same(1))
        .show(ui, |ui| {
            ui.set_min_size(ui.available_size());
            egui::Panel::top("ws_header")
                .exact_size(28.0)
                .show_separator_line(false)
                .frame(
                    egui::Frame::new()
                        .fill(pal.header)
                        .corner_radius(egui::CornerRadius {
                            nw: ui_kit::RADIUS_BOX,
                            ne: ui_kit::RADIUS_BOX,
                            sw: 0,
                            se: 0,
                        })
                        .inner_margin(egui::Margin::symmetric(8, 0)),
                )
                .show(ui, |ui| {
                    ui.horizontal_centered(|ui| tool_header_ui(ui, core));
                });

            let rect = ui.available_rect_before_wrap();
            match core.layout.workspace {
                Workspace::View3d => {
                    ui.scope_builder(egui::UiBuilder::new().max_rect(rect), |ui| {
                        super::perf::section("3D view", || viewport_ui(ui, core))
                    });
                }
                Workspace::Texture2d => {
                    ui.scope_builder(egui::UiBuilder::new().max_rect(rect), |ui| {
                        texture_area(ui, core)
                    });
                }
                Workspace::Split => {
                    let mid = rect.center().x;
                    let left =
                        egui::Rect::from_min_max(rect.min, egui::pos2(mid - 1.0, rect.bottom()));
                    let right =
                        egui::Rect::from_min_max(egui::pos2(mid + 1.0, rect.top()), rect.max);
                    ui.scope_builder(egui::UiBuilder::new().max_rect(left), |ui| {
                        super::perf::section("3D view", || viewport_ui(ui, core))
                    });
                    ui.scope_builder(egui::UiBuilder::new().max_rect(right), |ui| {
                        texture_area(ui, core)
                    });
                    ui.painter()
                        .vline(mid, rect.y_range(), egui::Stroke::new(2.0, pal.gap));
                }
            }
        });
}

/// The 2D editor gets a little inner margin; the 3D render runs edge to edge.
fn texture_area(ui: &mut Ui, core: &mut Core) {
    egui::Frame::NONE
        .inner_margin(egui::Margin::same(4))
        .show(ui, |ui| {
            ui.set_min_size(ui.available_size());
            super::perf::section("2D view", || super::canvas2d::texture_ui(ui, core))
        });
}

/// The settings of the active tool, Blender-style, plus the Overlays and
/// Lighting popovers on the right.
fn tool_header_ui(ui: &mut Ui, core: &mut Core) {
    let pal = UiPalette::of(ui);
    ui.spacing_mut().item_spacing.x = 6.0;
    let tool = core.active_tool.min(TOOLS.len() - 1);

    // Right side first so the fields never push the popovers off screen.
    let right_w = 210.0;
    let left_w = (ui.available_width() - right_w).max(0.0);
    ui.allocate_ui_with_layout(
        egui::vec2(left_w, ROW_H),
        egui::Layout::left_to_right(egui::Align::Center),
        |ui| {
            ui.set_clip_rect(ui.max_rect().intersect(ui.clip_rect()));
            ui.label(egui::RichText::new(TOOL_LABELS[tool]).color(pal.chrome_text));
            if tool != 3 && painting_mask(core) {
                ui.label(
                    egui::RichText::new(" MASK ")
                        .strong()
                        .color(egui::Color32::BLACK)
                        .background_color(ACCENT),
                )
                .on_hover_text(
                    "Strokes edit the active layer's mask: brush reveals, eraser hides. \
                     Click the layer's name to paint the layer again",
                );
            }
            if tool != 3 && tool != 2 && core.symmetry.iter().any(|&a| a) {
                let axes: String = ["X", "Y", "Z"]
                    .iter()
                    .zip(core.symmetry)
                    .filter(|(_, on)| *on)
                    .map(|(a, _)| *a)
                    .collect();
                ui.label(egui::RichText::new(format!("Mirror {axes}")).color(ACCENT))
                    .on_hover_text("Symmetry is on (Tool tab)");
            }
            ui.add(egui::Separator::default().vertical().spacing(8.0));
            match tool {
                0 | 1 | 4 => {
                    super::panels::brush_button(ui, core);
                    if tool != 1 {
                        super::panels::color_button(ui, core);
                    }
                    ui_kit::field_sized(
                        ui,
                        130.0,
                        "Radius",
                        &mut core.brush.size,
                        1.0..=300.0,
                        Fmt::px().log(),
                    )
                    .on_hover_text("Brush radius in screen pixels  (Shift + wheel, or [ and ])");
                    ui_kit::field_sized(
                        ui,
                        130.0,
                        "Strength",
                        &mut core.brush.opacity,
                        0.0..=1.0,
                        Fmt::pct(),
                    )
                    .on_hover_text("Opacity of the paint each stroke lays down");
                    ui_kit::field_sized(
                        ui,
                        130.0,
                        "Hardness",
                        &mut core.brush.hardness,
                        0.0..=1.0,
                        Fmt::pct(),
                    )
                    .on_hover_text(
                        "How much of the radius paints at full strength before it fades",
                    );
                    if core.layout.workspace != Workspace::View3d {
                        ui_kit::check(ui, &mut core.clip_2d_to_island, "Clip to island")
                            .on_hover_text(
                                "2D strokes stay inside the UV island they start on. \
                                 Off: paint anywhere on the texture, margins included",
                            );
                    }
                }
                2 => {
                    super::panels::color_button(ui, core);
                    ui_kit::field_sized(
                        ui,
                        150.0,
                        "Tolerance",
                        &mut core.fill_tolerance,
                        0.0..=1.0,
                        Fmt::pct(),
                    )
                    .on_hover_text(
                        "How different a texel may be from the clicked color and still fill. \
                             0% = exact match",
                    );
                }
                _ => {
                    super::panels::color_button(ui, core);
                    ui.label(
                        egui::RichText::new("Click the model or the texture to sample a color")
                            .color(pal.chrome_text_weak),
                    );
                }
            }
        },
    );

    ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
        ui.spacing_mut().item_spacing.x = 4.0;
        ui_kit::popover(
            ui,
            "Lighting",
            "Sun, sky and exposure of the preview (not exported)",
            300.0,
            |ui| super::panels::lighting_ui(ui, core),
        );
        ui_kit::popover(ui, "Overlays", "Viewport overlays", 230.0, |ui| {
            overlays_ui(ui, core)
        });
    });
}

const TOOL_LABELS: [&str; 5] = ["Brush", "Eraser", "Fill", "Pick", "Rect Stamp"];

fn overlays_ui(ui: &mut Ui, core: &mut Core) {
    let pal = UiPalette::of(ui);
    let heading = |ui: &mut Ui, t: &str| {
        ui.label(
            egui::RichText::new(t)
                .size(11.5)
                .color(pal.chrome_text_weak),
        );
    };
    heading(ui, "3D viewport");
    ui_kit::check(ui, &mut core.show_uv_checker_3d, "UV checker")
        .on_hover_text("Checkerboard mapped through the UVs");
    ui_kit::check(ui, &mut core.show_uv_grid_3d, "UV grid")
        .on_hover_text("UV grid lines mapped through the UVs");
    ui_kit::check(
        ui,
        &mut core.renderer.show_world_background,
        "World background",
    )
    .on_hover_text("Show the sky / environment behind the model instead of the neutral grey");
    {
        let mut crisp = core.renderer.crisp_texels();
        if ui_kit::check(ui, &mut crisp, "Pixelated texels")
            .on_hover_text("Show each texel as a hard square when zoomed in (pixel-art look) instead of blending them smoothly")
            .changed()
        {
            core.renderer.set_crisp_texels(crisp);
        }
    }
    ui.add_space(4.0);
    heading(ui, "2D texture");
    ui_kit::check(ui, &mut core.show_uv_overlay, "UV wireframe")
        .on_hover_text("The UV layout drawn over the texture");
    ui_kit::check(ui, &mut core.show_pixel_grid, "Pixel grid")
        .on_hover_text("Texel grid over the texture when zoomed in to 800% or more");
}

// ---------------------------------------------------------------- layer ops

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(super) enum LayerOp {
    Add,
    /// A layer filled with the brush colour behind a black mask: set its
    /// material, then paint the mask to reveal it.
    AddFill,
    Duplicate,
    Delete,
    /// Up the *stack* (toward the top of the list, painted over the others).
    MoveUp,
    MoveDown,
    FlipX,
    FlipY,
}

pub(super) fn layer_op_enabled(core: &Core, op: LayerOp) -> bool {
    let Some(mesh) = core.mesh.as_ref() else {
        return false;
    };
    let len = mesh.layers.len();
    let active = mesh.active_layer;
    let locked = active_layer_locked(mesh);
    match op {
        LayerOp::Add | LayerOp::AddFill => true,
        LayerOp::Duplicate | LayerOp::Delete | LayerOp::FlipX | LayerOp::FlipY => {
            len > 0 && !locked
        }
        LayerOp::MoveUp => active + 1 < len && !locked,
        LayerOp::MoveDown => active > 0 && active < len && !locked,
    }
}

pub(super) fn apply_layer_op(core: &mut Core, op: LayerOp) {
    if !layer_op_enabled(core, op) {
        return;
    }
    let res = core.atlas_res;
    let Some(mesh) = core.mesh.as_mut() else {
        return;
    };
    core.history.record(snapshot_of(mesh));
    let len = mesh.layers.len();
    let active = mesh.active_layer.min(len.saturating_sub(1));
    core.status = match op {
        LayerOp::Add => {
            core.edit_mask = false;
            let (w, h) = mesh
                .active_layer_texture()
                .map(|t| (t.width, t.height))
                .unwrap_or((res, res));
            let at = if len == 0 { 0 } else { active + 1 };
            // The first layer of a bare model is an opaque light-grey base:
            // a transparent one would make the whole model vanish until
            // painted. Layers above it start transparent as usual.
            let (name, fill) = if len == 0 {
                ("Base".to_string(), [232, 232, 232, 255])
            } else {
                (format!("Layer {}", len + 1), [0, 0, 0, 0])
            };
            mesh.layers
                .insert(at, crate::io::Layer::blank(name.clone(), w, h, fill));
            mesh.active_layer = at;
            format!("Added {name}")
        }
        LayerOp::AddFill => {
            let (w, h) = mesh
                .active_layer_texture()
                .map(|t| (t.width, t.height))
                .unwrap_or((res, res));
            let at = if len == 0 { 0 } else { active + 1 };
            let [r, g, b, _] = core.brush.color;
            let mut layer =
                crate::io::Layer::blank(format!("Fill {}", len + 1), w, h, [r, g, b, 255]);
            layer.add_mask(crate::io::MaskFill::Hide);
            mesh.layers.insert(at, layer);
            mesh.active_layer = at;
            core.edit_mask = true;
            "Added a fill layer — set its material, then paint to reveal it".to_string()
        }
        LayerOp::Duplicate => {
            let mut copy = mesh.layers[active].clone();
            copy.name = format!("{} copy", copy.name);
            mesh.layers.insert(active + 1, copy);
            mesh.active_layer = active + 1;
            "Duplicated layer".to_string()
        }
        LayerOp::Delete => {
            let name = mesh.layers.remove(active).name;
            mesh.active_layer = active.min(mesh.layers.len().saturating_sub(1));
            format!("Deleted {name}")
        }
        LayerOp::MoveUp => {
            mesh.layers.swap(active, active + 1);
            mesh.active_layer = active + 1;
            "Layer moved up".to_string()
        }
        LayerOp::MoveDown => {
            mesh.layers.swap(active, active - 1);
            mesh.active_layer = active - 1;
            "Layer moved down".to_string()
        }
        LayerOp::FlipX | LayerOp::FlipY => {
            let fx = op == LayerOp::FlipX;
            let layer = &mut mesh.layers[active];
            crate::io::flip_texture(&mut layer.texture, fx, !fx);
            if let Some(m) = layer.mask.as_mut() {
                crate::io::flip_texture(m, fx, !fx);
            }
            if let Some(p) = layer.pattern.as_mut() {
                crate::io::flip_texture(&mut std::sync::Arc::make_mut(p).height, fx, !fx);
            }
            if fx {
                "Flipped layer horizontally".to_string()
            } else {
                "Flipped layer vertically".to_string()
            }
        }
    };
    core.renaming = None;
    core.stroke = None;
    core.stroke_2d = None;
    core.needs_texture_upload = true;
    core.needs_material_upload = true;
    core.preview_gen += 1;
}

#[cfg(test)]
mod tests {
    use super::group_thousands;

    #[test]
    fn thousands_are_grouped() {
        assert_eq!(group_thousands(0), "0");
        assert_eq!(group_thousands(999), "999");
        assert_eq!(group_thousands(1000), "1,000");
        assert_eq!(group_thousands(1234567), "1,234,567");
    }
}
