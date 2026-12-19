//! Property pages (Tool / Color / Layer), the header's brush and color
//! dropdowns, the brush library grid and the lighting popover — all built
//! from [`crate::ui_kit`] so they share Blender's layout: right-aligned labels,
//! filled number fields, collapsible panels.

use super::shell::{AppCommand, LayerOp};
use super::*;
use crate::ui_kit::{self, panel, prop_check, prop_field, prop_row, Fmt};

// ---------------------------------------------------------------- Tool page

/// Settings of the active tool: brush library, stroke, texture options.
pub(super) fn tool_tab_ui(ui: &mut Ui, core: &mut Core) {
    let tool = core.active_tool;
    match tool {
        2 => {
            panel(ui, "tool_fill", "Fill", true, |ui| {
                prop_field(
                    ui,
                    "Tolerance",
                    &mut core.fill_tolerance,
                    0.0..=1.0,
                    Fmt::pct(),
                )
                .on_hover_text(
                    "How different a texel may be from the clicked color and still fill. \
                         0% = exact match; raise it to flood soft gradients and anti-aliased edges",
                );
            });
            return;
        }
        3 => {
            panel(ui, "tool_pick", "Pick", true, |ui| {
                ui_kit::hint(
                    ui,
                    "Click the model or the texture to sample a color. The tool switches back \
                     to Brush afterwards.",
                );
            });
            return;
        }
        _ => {}
    }

    // Radius / Strength / Hardness live in the tool header (always visible),
    // and the brush library opens from the brush button — one place each.
    panel(ui, "tool_brush", "Brush", true, |ui| {
        prop_row(ui, "Brush", |ui| brush_button(ui, core));
        if tool != 4 {
            prop_field(
                ui,
                "Spacing",
                &mut core.brush.spacing,
                0.0..=200.0,
                Fmt::px(),
            )
            .on_hover_text("0 = continuous stroke. Higher = gaps of this many pixels between dabs");
        }
        prop_check(ui, &mut core.brush.accumulate, "Build-up").on_hover_text(
            "On: overlapping dabs in one stroke keep adding paint.\n\
             Off: a stroke never gets more opaque than its Strength.",
        );
        prop_check(ui, &mut core.surface_reach, "Stay on surface").on_hover_text(
            "Paint only what is within the brush radius along the surface, so a dab \
             can't jump a gap onto a nearby part (a mug's handle beside its body)",
        );
        prop_check(ui, &mut core.split_lock, "Stay on mesh part").on_hover_text(
            "Keep each stroke on the mesh part it started on, and paint through parts in \
             front of it. Fill ignores this (it is bounded by color)",
        );
        prop_row(ui, "Symmetry", |ui| {
            for (axis, label) in ["X", "Y", "Z"].iter().enumerate() {
                ui_kit::check(ui, &mut core.symmetry[axis], label).on_hover_text(format!(
                    "Mirror 3D strokes across the model's center on {label}"
                ));
                ui.add_space(4.0);
            }
        });
    });

    if tool == 0 {
        material_panel(ui, core);
    }

    let is_texture =
        core.brush.sprite.is_some() || core.brush.kind == crate::brush::FootprintKind::Sprite;
    panel(ui, "tool_texture", "Texture", is_texture, |ui| {
        if !is_texture {
            ui_kit::hint(ui, "These apply to texture brush tips (Grain).");
        }
        prop_field(
            ui,
            "Scale",
            &mut core.brush.texture_scale,
            0.25..=4.0,
            Fmt::num(2).log(),
        )
        .on_hover_text("Size of one texture repeat. Bigger = fewer, larger repeats");
        let mut locked = core.brush.texture_locked;
        if prop_check(ui, &mut locked, "Lock scale to radius")
            .on_hover_text("Keep the pattern the same size when you resize the brush")
            .changed()
        {
            if locked {
                core.brush.texture_size_lock = 0.0; // recaptured at the next stroke
            }
            core.brush.texture_locked = locked;
        }
        prop_row(ui, "Pattern", |ui| {
            ui_kit::segmented_with_tips(
                ui,
                &mut core.brush.pattern_lock,
                &[
                    (
                        crate::brush::PatternLock::Aligned,
                        "Glued",
                        "The pattern stays fixed while you drag (no smearing)",
                    ),
                    (
                        crate::brush::PatternLock::Dab,
                        "Stamp",
                        "Every dab re-centers the pattern (rubber stamp)",
                    ),
                ],
            );
        });
        prop_row(ui, "Frame", |ui| {
            ui_kit::segmented(
                ui,
                &mut core.brush.texture_window,
                &[
                    (crate::brush::Window::Round, "Round"),
                    (crate::brush::Window::Square, "Square"),
                    (crate::brush::Window::Diamond, "Diamond"),
                ],
            );
        });
        let mut deg = core.brush.rotation.to_degrees().rem_euclid(360.0);
        if prop_field(ui, "Rotation", &mut deg, 0.0..=360.0, Fmt::deg()).changed() {
            core.brush.rotation = deg.to_radians();
        }
        prop_row(ui, "Mirror", |ui| {
            ui_kit::check(ui, &mut core.brush.flip_x, "X")
                .on_hover_text("Mirror the stamp horizontally");
            ui.add_space(8.0);
            ui_kit::check(ui, &mut core.brush.flip_y, "Y")
                .on_hover_text("Mirror the stamp vertically");
        });
    });
}

/// What the brush paints: plain colour, or a material from the library.
/// A material is painted on its own layer, through that layer's mask.
fn material_panel(ui: &mut Ui, core: &mut Core) {
    let pal = UiPalette::of(ui);
    let title = match core.paint_material {
        Some(name) => format!("Paint: {name}"),
        None => "Paint: Colour".to_string(),
    };
    panel(ui, "tool_material", &title, true, |ui| {
        const CELL: f32 = 44.0;
        let mut pick: Option<Option<&'static str>> = None;
        let mut groups: Vec<(&str, Vec<&'static crate::materials::Material>)> = Vec::new();
        for m in crate::materials::LIBRARY {
            match groups.last_mut() {
                Some((c, v)) if *c == m.category => v.push(m),
                _ => groups.push((m.category, vec![m])),
            }
        }
        let cell = |ui: &mut Ui, selected: bool| {
            let (rect, resp) = ui.allocate_exact_size(egui::vec2(CELL, CELL), egui::Sense::click());
            material_cell_frame(ui, &pal, rect, selected, resp.hovered());
            (rect, resp)
        };
        ui.horizontal_wrapped(|ui| {
            ui.spacing_mut().item_spacing = egui::vec2(4.0, 4.0);
            let (rect, resp) = cell(ui, core.paint_material.is_none());
            let c = core.brush.color;
            ui.painter().circle_filled(
                rect.center(),
                CELL * 0.5 - 7.0,
                egui::Color32::from_rgb(c[0], c[1], c[2]),
            );
            if resp
                .on_hover_text("Colour: paint the brush colour")
                .clicked()
            {
                pick = Some(None);
            }
        });
        for (category, mats) in groups {
            ui.add_space(2.0);
            ui.label(egui::RichText::new(category).color(pal.chrome_text_weak));
            ui.horizontal_wrapped(|ui| {
                ui.spacing_mut().item_spacing = egui::vec2(4.0, 4.0);
                for m in mats {
                    let (rect, resp) = cell(ui, core.paint_material == Some(m.name));
                    let tex = core
                        .material_thumbs
                        .entry(m.name)
                        .or_insert_with(|| {
                            let px = 64;
                            let img = egui::ColorImage::from_rgba_unmultiplied(
                                [px as usize, px as usize],
                                &m.preview(px),
                            );
                            ui.ctx().load_texture(
                                format!("material_{}", m.name),
                                img,
                                egui::TextureOptions::LINEAR,
                            )
                        })
                        .id();
                    ui.painter().image(
                        tex,
                        rect.shrink(4.0),
                        egui::Rect::from_min_max(egui::pos2(0.0, 0.0), egui::pos2(1.0, 1.0)),
                        egui::Color32::WHITE,
                    );
                    if resp.on_hover_text(m.name).clicked() {
                        pick = Some(Some(m.name));
                    }
                }
            });
        }
        ui.add_space(4.0);
        let resp = prop_field(ui, "Pattern size", &mut core.material_scale, 0.25..=4.0, Fmt::num(2).log())
            .on_hover_text("How big the material's pattern is on the model. Applies to the selected material layer");
        // Re-lay the active material layer's pattern once the value settles
        // (not on every drag step: a re-lay walks the whole atlas).
        if resp.changed() && !resp.dragged() || resp.drag_stopped() {
            relay_material_pattern(core);
        }
        if core.paint_material.is_some() {
            ui_kit::hint(
                ui,
                "Strokes reveal the material on its own layer. The Eraser hides it again.",
            );
        }
        if let Some(p) = pick {
            core.paint_material = p;
            core.status = match p {
                Some(name) => format!("Painting {name}: strokes reveal it on a {name} layer"),
                None => "Painting colour".to_string(),
            };
        }
    });
}

/// Re-lays the active material layer's pattern at the current pattern size.
fn relay_material_pattern(core: &mut Core) {
    let scale = core.material_scale;
    let Some(mesh) = core.mesh.as_mut() else {
        return;
    };
    let active = mesh.active_layer;
    let Some(mat) = mesh
        .layers
        .get(active)
        .and_then(|l| l.pattern.as_ref())
        .filter(|p| (p.scale - scale).abs() > 1e-4)
        .and_then(|p| crate::materials::find(&p.material))
    else {
        return;
    };
    core.history.record(snapshot_of(mesh));
    let mut layer = std::mem::replace(
        &mut mesh.layers[active],
        crate::io::Layer::blank("", 1, 1, [0; 4]),
    );
    mat.rebake(mesh, &mut layer, scale);
    mesh.layers[active] = layer;
    core.needs_texture_upload = true;
    core.needs_material_upload = true;
    core.preview_gen += 1;
    core.status = format!("{} pattern size {:.2}", mat.name, scale);
}

fn material_cell_frame(ui: &Ui, pal: &UiPalette, rect: egui::Rect, selected: bool, hovered: bool) {
    let fill = if selected {
        pal.selected
    } else if hovered {
        pal.field_hover
    } else {
        pal.field
    };
    ui.painter().rect_filled(rect, ui_kit::RADIUS, fill);
    if selected {
        ui.painter().rect_stroke(
            rect,
            ui_kit::RADIUS,
            egui::Stroke::new(1.5, ACCENT),
            egui::StrokeKind::Inside,
        );
    }
}

fn current_brush_name(core: &Core) -> String {
    core.brushes
        .selected
        .and_then(|i| core.brushes.entries.get(i))
        .map(|e| e.name.clone())
        .unwrap_or_else(|| core.brush.kind.label().to_string())
}

// ---------------------------------------------------------------- header dropdowns

/// Header button showing the current brush; opens the brush library.
pub(super) fn brush_button(ui: &mut Ui, core: &mut Core) {
    let pal = UiPalette::of(ui);
    let name = current_brush_name(core);
    let font = egui::FontId::proportional(ui_kit::FONT);
    let galley = ui
        .painter()
        .layout_no_wrap(format!("{name}  ⏷"), font, pal.chrome_text);
    let size = egui::vec2(22.0 + 6.0 + galley.size().x + 12.0, ui_kit::ROW_H);
    let (rect, resp) = ui.allocate_exact_size(size, egui::Sense::click());
    let popup_open = egui::Popup::is_id_open(ui.ctx(), egui::Popup::default_response_id(&resp));
    let fill = if popup_open {
        pal.field_fill
    } else if resp.hovered() {
        pal.field_hover
    } else {
        pal.field
    };
    ui.painter().rect_filled(rect, ui_kit::RADIUS, fill);
    let thumb = egui::Rect::from_min_size(rect.min + egui::vec2(2.0, 2.0), egui::vec2(18.0, 18.0));
    ui.painter().rect_filled(thumb, 3.0, pal.well);
    let tex = brush_cursor_preview(ui.ctx(), core, 18.0);
    ui.painter().image(
        tex,
        thumb.shrink(1.0),
        egui::Rect::from_min_max(egui::pos2(0.0, 0.0), egui::pos2(1.0, 1.0)),
        egui::Color32::WHITE,
    );
    ui.painter().galley(
        egui::pos2(thumb.right() + 6.0, rect.center().y - galley.size().y / 2.0),
        galley,
        pal.chrome_text,
    );
    let resp = resp.on_hover_text("Brush library");
    egui::Popup::from_toggle_button_response(&resp)
        .close_behavior(egui::PopupCloseBehavior::CloseOnClickOutside)
        .width(430.0)
        .gap(4.0)
        .show(|ui| {
            ui.set_width(430.0);
            brush_library_ui(ui, core, 64.0, 340.0);
        });
}

/// Header color swatches (primary + secondary). The primary opens a picker
/// with the active palette; the secondary swaps in.
pub(super) fn color_button(ui: &mut Ui, core: &mut Core) {
    let pal = UiPalette::of(ui);
    let (rect, resp) =
        ui.allocate_exact_size(egui::vec2(44.0, ui_kit::ROW_H), egui::Sense::click());
    let sec_rect = egui::Rect::from_min_size(
        egui::pos2(rect.right() - 14.0, rect.bottom() - 14.0),
        egui::vec2(14.0, 14.0),
    );
    let prim_rect = egui::Rect::from_min_size(rect.min, egui::vec2(30.0, ui_kit::ROW_H));
    let hover_sec = resp
        .hover_pos()
        .is_some_and(|p| sec_rect.contains(p) && !prim_rect.contains(p));
    ui_kit::paint_swatch(ui, sec_rect, core.secondary_color, false, hover_sec);
    ui_kit::paint_swatch(
        ui,
        prim_rect,
        core.brush.color,
        false,
        resp.hovered() && !hover_sec,
    );
    let _ = pal;
    let swap_key = core.shortcuts.get(ShortcutAction::SwapColors).label();
    let clicked_sec = resp.clicked() && hover_sec;
    if clicked_sec {
        super::shell::swap_colors(core);
    }
    let resp = resp.on_hover_text(format!(
        "{}  ·  click: picker & palette  ·  small square: swap ({swap_key})",
        ui_kit::hex_of(core.brush.color)
    ));
    // Only clicks on the primary swatch toggle the picker.
    let toggle = (resp.clicked() && !clicked_sec).then_some(egui::SetOpenCommand::Toggle);
    egui::Popup::from_response(&resp)
        .open_memory(toggle)
        .close_behavior(egui::PopupCloseBehavior::CloseOnClickOutside)
        .width(250.0)
        .gap(4.0)
        .show(|ui| {
            ui.set_width(250.0);
            color_picker_ui(ui, core);
            ui.add_space(6.0);
            palette_swatches_ui(ui, core);
        });
}

// ---------------------------------------------------------------- Color page

pub(super) fn color_tab_ui(ui: &mut Ui, core: &mut Core) {
    panel(ui, "color_picker", "Color", true, |ui| {
        color_picker_ui(ui, core);
        ui.add_space(4.0);
        prop_row(ui, "Secondary", |ui| {
            ui_kit::color_swatch(ui, core.secondary_color, 20.0, false)
                .on_hover_text("Secondary color — click to swap");
            let swap_key = core.shortcuts.get(ShortcutAction::SwapColors).label();
            if ui_kit::button(ui, "Swap", ui_kit::Btn::Normal)
                .on_hover_text(format!("Swap primary and secondary ({swap_key})"))
                .clicked()
            {
                super::shell::swap_colors(core);
            }
        });
    });
    panel(ui, "color_palette", "Palette", true, |ui| {
        palette_ui(ui, core)
    });
}

/// Color picker + hex entry for the primary color.
pub(super) fn color_picker_ui(ui: &mut Ui, core: &mut Core) {
    ui_kit::hsv_picker(ui, &mut core.brush.color);
    ui.add_space(4.0);
    prop_row(ui, "Hex", |ui| {
        let id = ui.id().with("hex_edit");
        let current = ui_kit::hex_of(core.brush.color);
        let mut buf = ui
            .data_mut(|d| d.get_temp::<String>(id))
            .unwrap_or_else(|| current.clone());
        let r = ui.add(
            crate::ui_kit::text_line(&mut buf)
                .desired_width(ui.available_width())
                .font(egui::TextStyle::Monospace),
        );
        if r.has_focus() {
            ui.data_mut(|d| d.insert_temp(id, buf.clone()));
        } else {
            ui.data_mut(|d| d.remove::<String>(id));
        }
        if r.lost_focus() {
            match ui_kit::parse_hex(&buf) {
                Some(c) => core.brush.color = c,
                None => core.status = format!("“{buf}” isn't a hex color (try #3A7BD5)"),
            }
        }
    });
}

fn ensure_palettes(core: &mut Core) {
    if core.palettes.is_empty() {
        core.palettes = default_palettes();
        core.active_palette = 0;
    }
    if core.active_palette >= core.palettes.len() {
        core.active_palette = 0;
    }
}

fn palette_ui(ui: &mut Ui, core: &mut Core) {
    ensure_palettes(core);
    expire_palette_confirm(core);
    let mut dirty = false;

    ui.horizontal(|ui| {
        let names: Vec<String> = core.palettes.iter().map(|p| p.name.clone()).collect();
        let mut selected = core.active_palette;
        ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
            ui_kit::menu_button(ui, "…", |ui| {
                palette_menu(ui, core, &mut selected, &mut dirty);
            })
            .response
            .on_hover_text("New, rename, import, export, delete…");
            egui::ComboBox::from_id_salt("palette_choose")
                .selected_text(names.get(selected).map(String::as_str).unwrap_or(""))
                .width(ui.available_width())
                .show_ui(ui, |ui| {
                    for (i, name) in names.iter().enumerate() {
                        ui.selectable_value(&mut selected, i, name);
                    }
                });
        });
        core.active_palette = selected.min(core.palettes.len() - 1);
    });
    ui.add_space(4.0);
    dirty |= palette_swatches_ui(ui, core);
    if dirty {
        save_palettes(&core.palettes);
    }
}

/// The active palette's swatches: click = use, right-click = menu, + = add the
/// current color. Returns `true` when the palette changed (caller saves).
pub(super) fn palette_swatches_ui(ui: &mut Ui, core: &mut Core) -> bool {
    ensure_palettes(core);
    let mut dirty = false;
    let colors: Vec<[u8; 4]> = core.palettes[core.active_palette].colors.clone();
    let mut remove: Option<usize> = None;
    ui.horizontal_wrapped(|ui| {
        ui.spacing_mut().item_spacing = egui::vec2(3.0, 3.0);
        for (i, col) in colors.iter().enumerate() {
            let selected = *col == core.brush.color;
            let resp = ui_kit::color_swatch(ui, *col, 20.0, selected);
            if resp.clicked() {
                core.brush.color = *col;
                core.status = format!("Color {}", ui_kit::hex_of(*col));
            }
            resp.context_menu(|ui| {
                if ui.button("Use as primary").clicked() {
                    core.brush.color = *col;
                    ui.close();
                }
                if ui.button("Use as secondary").clicked() {
                    core.secondary_color = *col;
                    ui.close();
                }
                ui.separator();
                if ui.button("Remove from palette").clicked() {
                    remove = Some(i);
                    ui.close();
                }
            });
        }
        let at_cap = colors.len() >= 256;
        let add = ui
            .add_enabled_ui(!at_cap, |ui| ui_kit::button(ui, "+", ui_kit::Btn::Normal))
            .inner
            .on_hover_text("Add the current color to this palette");
        if add.clicked() {
            record_palette(core);
            core.palettes[core.active_palette]
                .colors
                .push(core.brush.color);
            core.status = format!("Added {} to the palette", ui_kit::hex_of(core.brush.color));
            dirty = true;
        }
    });
    if let Some(i) = remove {
        record_palette(core);
        core.palettes[core.active_palette].colors.remove(i);
        core.status = "Removed color from palette".to_string();
        dirty = true;
    }
    if colors.is_empty() {
        ui_kit::hint(ui, "Empty — press + to add the current color.");
    }
    if dirty {
        save_palettes(&core.palettes);
    }
    dirty
}

// ---------------------------------------------------------------- Layer page

/// Active layer: blend + opacity, then its surface material.
pub(super) fn layer_props_ui(ui: &mut Ui, core: &mut Core) {
    let Some(mesh) = core.mesh.as_mut() else {
        ui_kit::empty_state(
            ui,
            "No model loaded",
            "Open a .gltf / .glb to start painting.",
        );
        ui.vertical_centered(|ui| {
            if ui_kit::button(ui, "Open Model…", ui_kit::Btn::Accent).clicked() {
                core.command = Some(AppCommand::OpenModel);
            }
        });
        return;
    };
    if mesh.layers.is_empty() {
        ui_kit::empty_state(ui, "No layers yet", "Add one with + in the Layers area.");
        return;
    }
    let li = mesh.active_layer.min(mesh.layers.len() - 1);
    let (name, locked, blend, opacity) = {
        let l = &mesh.layers[li];
        (l.name.clone(), l.locked, l.blend, l.opacity)
    };

    let mut refresh = false;
    panel(ui, "layer_main", &name, true, |ui| {
        if locked {
            let pal = UiPalette::of(ui);
            ui.colored_label(pal.warn, "Locked — unlock it in the layer list to edit.");
        }
        ui.add_enabled_ui(!locked, |ui| {
            prop_row(ui, "Blend", |ui| {
                let mut mode = blend;
                egui::ComboBox::from_id_salt("layer_blend")
                    .selected_text(mode.name())
                    .width(ui.available_width())
                    .show_ui(ui, |ui| {
                        for m in crate::io::BlendMode::ALL {
                            ui.selectable_value(&mut mode, m, m.name());
                        }
                    });
                if mode != blend {
                    core.history.record(snapshot_of(mesh));
                    mesh.layers[li].blend = mode;
                    core.status = format!("Blend: {}", mode.name());
                    refresh = true;
                }
            });
            let mut op = opacity;
            let r = prop_field(ui, "Opacity", &mut op, 0.0..=1.0, Fmt::pct());
            if r.drag_started() || (r.changed() && !r.dragged()) {
                core.history.record(snapshot_of(mesh));
            }
            if op != opacity {
                mesh.layers[li].opacity = op;
                refresh = true;
            }
        });
    });
    if refresh {
        core.needs_texture_upload = true;
        core.needs_material_upload = true;
        core.preview_gen += 1;
        ui.ctx().request_repaint();
    }

    if core
        .mesh
        .as_ref()
        .and_then(|m| m.layers.get(m.active_layer))
        .is_some_and(|l| l.decal.is_some())
    {
        panel(ui, "layer_decal", "Decal", true, |ui| {
            super::decals::panel_ui(ui, core);
        });
    }
    mask_ui(ui, core);
    material_ui(ui, core);

    panel(ui, "layer_tools", "Layer Tools", false, |ui| {
        ui.horizontal(|ui| {
            let w = (ui.available_width() - 6.0) / 2.0;
            for (op, label) in [
                (LayerOp::FlipX, "Flip Horizontally"),
                (LayerOp::FlipY, "Flip Vertically"),
            ] {
                if ui
                    .add_enabled_ui(super::shell::layer_op_enabled(core, op), |ui| {
                        ui_kit::button_sized(ui, label, w, ui_kit::Btn::Normal)
                    })
                    .inner
                    .clicked()
                {
                    super::shell::apply_layer_op(core, op);
                }
            }
        });
        if ui
            .add_enabled_ui(!locked, |ui| {
                ui_kit::wide_button(ui, "Import Image to Layer…")
            })
            .inner
            .on_hover_text("Fit a PNG/JPG onto this layer")
            .clicked()
        {
            core.command = Some(AppCommand::ImportImage);
        }
    });
}

/// One edit to the active layer's mask.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(super) enum MaskOp {
    Add(crate::io::MaskFill),
    Toggle,
    Invert,
    /// Bake the mask into the layer's alpha and drop it.
    Apply,
    Delete,
    /// Replace the mask with the smart-mask generator's output.
    Generate,
}

/// Applies `op` to the active layer as one undo step.
pub(super) fn apply_mask_op(core: &mut Core, op: MaskOp) {
    let maps = core.smart.maps.clone();
    let generator = core.mask_gen;
    let Some(mesh) = core.mesh.as_mut() else {
        return;
    };
    let li = mesh.active_layer;
    let Some(layer) = mesh.layers.get(li) else {
        return;
    };
    if layer.locked || (layer.mask.is_none() && !matches!(op, MaskOp::Add(_) | MaskOp::Generate)) {
        return;
    }
    if op == MaskOp::Generate && maps.is_none() {
        core.status = "Bake the mesh maps first (Bake tab)".to_string();
        return;
    }
    core.history.record(snapshot_of(mesh));
    let layer = &mut mesh.layers[li];
    core.status = match op {
        MaskOp::Add(fill) => {
            layer.add_mask(fill);
            core.edit_mask = true;
            match fill {
                crate::io::MaskFill::Reveal => "Added a white mask — erase or paint black to hide",
                crate::io::MaskFill::Hide => "Added a black mask — paint to reveal the layer",
            }
            .to_string()
        }
        MaskOp::Toggle => {
            layer.mask_enabled = !layer.mask_enabled;
            if layer.mask_enabled {
                "Mask on"
            } else {
                "Mask bypassed"
            }
            .to_string()
        }
        MaskOp::Invert => {
            layer.invert_mask();
            "Inverted mask".to_string()
        }
        MaskOp::Apply => {
            layer.apply_mask();
            core.edit_mask = false;
            "Applied mask to the layer".to_string()
        }
        MaskOp::Delete => {
            layer.mask = None;
            core.edit_mask = false;
            "Deleted mask".to_string()
        }
        MaskOp::Generate => {
            let maps = maps.expect("checked above");
            let (w, h) = (layer.texture.width, layer.texture.height);
            let values =
                crate::smart::mask_values(&[generator.term], &generator.breakup, &maps, w, h);
            layer.set_mask_from_values(&values);
            core.edit_mask = true;
            format!("Generated a {} mask", generator.term.source.name())
        }
    };
    core.stroke = None;
    core.stroke_2d = None;
    core.needs_texture_upload = true;
    core.needs_material_upload = true;
    core.preview_gen += 1;
}

/// The active layer's mask: add, target, bypass, invert, apply, and the
/// smart-mask generator that fills it from the baked mesh maps.
fn mask_ui(ui: &mut Ui, core: &mut Core) {
    let Some(layer) = core
        .mesh
        .as_ref()
        .and_then(|m| m.layers.get(m.active_layer))
    else {
        return;
    };
    let (has_mask, enabled, locked) = (layer.mask.is_some(), layer.mask_enabled, layer.locked);
    let mut op = None;
    panel(ui, "layer_mask", "Mask", true, |ui| {
        ui.add_enabled_ui(!locked, |ui| {
            if !has_mask {
                ui_kit::hint(
                    ui,
                    "A mask decides where this layer shows without touching its paint. \
                     Black hides, white reveals.",
                );
                ui.horizontal(|ui| {
                    let w = (ui.available_width() - 6.0) / 2.0;
                    if ui_kit::button_sized(ui, "Add White Mask", w, ui_kit::Btn::Normal)
                        .on_hover_text("Everything shows; erase to hide")
                        .clicked()
                    {
                        op = Some(MaskOp::Add(crate::io::MaskFill::Reveal));
                    }
                    if ui_kit::button_sized(ui, "Add Black Mask", w, ui_kit::Btn::Normal)
                        .on_hover_text("Nothing shows; paint to reveal")
                        .clicked()
                    {
                        op = Some(MaskOp::Add(crate::io::MaskFill::Hide));
                    }
                });
            } else {
                prop_row(ui, "Paint on", |ui| {
                    ui_kit::segmented_with_tips(
                        ui,
                        &mut core.edit_mask,
                        &[
                            (
                                false,
                                "Layer",
                                "Brush, eraser and fill edit the layer's paint",
                            ),
                            (
                                true,
                                "Mask",
                                "Brush reveals, eraser hides, fill reveals a region",
                            ),
                        ],
                    );
                });
                let mut on = enabled;
                if prop_check(ui, &mut on, "Enabled")
                    .on_hover_text("Bypass the mask without deleting it")
                    .changed()
                {
                    op = Some(MaskOp::Toggle);
                }
                ui.horizontal(|ui| {
                    let w = (ui.available_width() - 12.0) / 3.0;
                    if ui_kit::button_sized(ui, "Invert", w, ui_kit::Btn::Normal).clicked() {
                        op = Some(MaskOp::Invert);
                    }
                    if ui_kit::button_sized(ui, "Apply", w, ui_kit::Btn::Normal)
                        .on_hover_text("Bake the mask into the layer's alpha and remove it")
                        .clicked()
                    {
                        op = Some(MaskOp::Apply);
                    }
                    if ui_kit::button_sized(ui, "Delete", w, ui_kit::Btn::Danger).clicked() {
                        op = Some(MaskOp::Delete);
                    }
                });
            }

            panel(ui, "layer_mask_gen", "Smart Mask", false, |ui| {
                smart_mask_ui(ui, core, &mut op);
            });
        });
    });
    if let Some(op) = op {
        apply_mask_op(core, op);
        ui.ctx().request_repaint();
    }
}

/// Generator settings for a mask computed from the bake.
fn smart_mask_ui(ui: &mut Ui, core: &mut Core, op: &mut Option<MaskOp>) {
    use crate::smart::MaskSource;
    let g = &mut core.mask_gen;
    prop_row(ui, "Source", |ui| {
        egui::ComboBox::from_id_salt("mask_gen_source")
            .width(ui.available_width())
            .selected_text(g.term.source.name())
            .show_ui(ui, |ui| {
                for src in MaskSource::ALL {
                    ui.selectable_value(&mut g.term.source, src, src.name());
                }
            });
    });
    if g.term.source != MaskSource::Uniform {
        prop_field(ui, "From", &mut g.term.low, 0.0..=1.0, Fmt::num(2))
            .on_hover_text("Source value where the mask starts to show");
        prop_field(ui, "To", &mut g.term.high, 0.0..=1.0, Fmt::num(2))
            .on_hover_text("Source value where the mask is fully white");
    }
    prop_check(ui, &mut g.term.invert, "Invert");
    prop_field(ui, "Breakup", &mut g.breakup.amount, 0.0..=1.0, Fmt::num(2))
        .on_hover_text("How much world-space noise eats into the mask");
    ui.add_enabled_ui(g.breakup.amount > 0.0, |ui| {
        prop_field(
            ui,
            "Noise scale",
            &mut g.breakup.scale,
            0.5..=64.0,
            Fmt::num(1).log(),
        );
        prop_row(ui, "Seed", |ui| {
            ui.add(egui::DragValue::new(&mut g.breakup.seed));
        });
    });
    ui.add_space(2.0);
    if let Some(job) = core.smart.job.as_ref() {
        ui_kit::hint(
            ui,
            &format!("Baking mesh maps… {:.0}%", job.progress.fraction() * 100.0),
        );
    } else if core.smart.maps.is_none() {
        ui_kit::hint(
            ui,
            "Smart masks read the baked mesh maps (AO, curvature, …).",
        );
        if ui_kit::wide_button(ui, "Bake Mesh Maps").clicked() {
            start_bake(core, false);
        }
    } else if ui_kit::button_wide(ui, "Generate Mask", ui_kit::Btn::Accent)
        .on_hover_text("Replace this layer's mask with the generated one (undoable)")
        .clicked()
    {
        *op = Some(MaskOp::Generate);
    }
}

/// The active layer's surface response. Values are read into locals, edited,
/// and written back once, so the undo snapshot always holds the pre-edit state
/// and is recorded exactly once per interaction (drag start, typed value or
/// preset click).
fn material_ui(ui: &mut Ui, core: &mut Core) {
    let Some(mesh) = core.mesh.as_mut() else {
        return;
    };
    if mesh.layers.is_empty() {
        return;
    }
    let li = mesh.active_layer.min(mesh.layers.len() - 1);
    let locked = mesh.layers[li].locked;
    let old = {
        let l = &mesh.layers[li];
        (
            l.roughness,
            l.metallic,
            l.emissive,
            l.ambient_occlusion,
            l.height,
            l.bump_strength,
            l.clearcoat,
            l.clearcoat_roughness,
            l.specular_ior,
            l.emissive_color,
        )
    };
    let mut s = old;
    let mut started = false;
    let track = |r: egui::Response| r.drag_started() || (r.changed() && !r.dragged());

    ui.add_enabled_ui(!locked, |ui| {
        panel(ui, "mat_surface", "Surface", true, |ui| {
            // Name, then roughness, metallic, clearcoat and opacity.
            #[allow(clippy::type_complexity)]
            let presets: [(&str, (f32, f32, f32, f32)); 4] = [
                ("Clay", (0.85, 0.0, 0.0, 1.0)),
                ("Glossy", (0.18, 0.0, 0.0, 1.0)),
                ("Metal", (0.35, 1.0, 0.0, 1.0)),
                ("Cold Metal", (0.25, 1.0, 0.1, 1.0)),
            ];
            let current = presets.iter().position(|(_, v)| *v == (s.0, s.1, s.2, s.3));
            let mut pick = current.unwrap_or(usize::MAX);
            prop_row(ui, "Preset", |ui| {
                let opts: Vec<(usize, &str)> = presets
                    .iter()
                    .enumerate()
                    .map(|(i, (n, _))| (i, *n))
                    .collect();
                if ui_kit::segmented(ui, &mut pick, &opts) {
                    let (name, (r, m, e, ao)) = presets[pick];
                    s.0 = r;
                    s.1 = m;
                    s.2 = e;
                    s.3 = ao;
                    started = true;
                    core.status = format!("Surface preset: {name}");
                }
            });
            started |= track(prop_field(
                ui,
                "Roughness",
                &mut s.0,
                0.03..=1.0,
                Fmt::num(2).log(),
            ));
            started |= track(prop_field(ui, "Metallic", &mut s.1, 0.0..=1.0, Fmt::num(2)));
            started |= track(
                prop_field(ui, "Occlusion", &mut s.3, 0.0..=1.0, Fmt::num(2))
                    .on_hover_text("Ambient occlusion: darkens indirect light in crevices"),
            );
        });
        panel(ui, "mat_emission", "Emission", false, |ui| {
            started |= track(
                prop_field(ui, "Strength", &mut s.2, 0.0..=3.0, Fmt::num(2)).on_hover_text(
                    "How brightly this layer's paint glows, in the colour you painted",
                ),
            );
        });
        panel(ui, "mat_relief", "Relief & Coat", false, |ui| {
            started |= track(
                prop_field(ui, "Height", &mut s.4, -1.0..=1.0, Fmt::num(2))
                    .on_hover_text("Raises (+) or sinks (−) the painted area"),
            );
            started |= track(
                prop_field(ui, "Bump", &mut s.5, 0.0..=8.0, Fmt::num(2))
                    .on_hover_text("How sharply the height bends the lighting"),
            );
            started |= track(prop_field(
                ui,
                "Clearcoat",
                &mut s.6,
                0.0..=1.0,
                Fmt::num(2),
            ));
            started |= track(prop_field(
                ui,
                "Coat Roughness",
                &mut s.7,
                0.1..=1.0,
                Fmt::num(2).log(),
            ));
            started |= track(prop_field(
                ui,
                "Specular IOR",
                &mut s.8,
                1.0..=2.5,
                Fmt::num(2),
            ));
        });
    });

    if started {
        core.history.record(snapshot_of(mesh));
    }
    if s != old {
        let l = &mut mesh.layers[li];
        l.roughness = s.0;
        l.metallic = s.1;
        l.emissive = s.2;
        l.ambient_occlusion = s.3;
        l.height = s.4;
        l.bump_strength = s.5;
        l.clearcoat = s.6;
        l.clearcoat_roughness = s.7;
        l.specular_ior = s.8;
        l.emissive_color = s.9;
        core.needs_material_upload = true;
    }
}

// ---------------------------------------------------------------- brush library

/// Category chips, search and a thumbnail grid of every brush. `card` is the
/// thumbnail size; the grid scrolls past `max_h`.
pub(super) fn brush_library_ui(ui: &mut Ui, core: &mut Core, card: f32, max_h: f32) {
    core.brushes.refresh();
    let pal = UiPalette::of(ui);

    // Right-to-left so the search box takes exactly what the menu leaves.
    ui.allocate_ui_with_layout(
        egui::vec2(ui.available_width(), ui_kit::ROW_H),
        egui::Layout::right_to_left(egui::Align::Center),
        |ui| {
            ui_kit::menu_button(ui, "…", |ui| {
                if load_brush_png_button(ui, core) {
                    ui.close();
                }
                if ui.button("Rescan Brush Folder").clicked() {
                    ui.close();
                    core.brushes.force_refresh();
                }
                if ui.button("Open Brush Folder").clicked() {
                    ui.close();
                    open_in_file_manager(&core.brushes.folder);
                }
                ui.separator();
                ui.label(
                    egui::RichText::new(format!(
                        "Drop .png / .gbr files into\n{}\nSubfolders become categories.",
                        core.brushes.folder.display()
                    ))
                    .small()
                    .weak(),
                );
            })
            .response
            .on_hover_text("Load, rescan or open the brush folder");
            ui.add(
                crate::ui_kit::text_line(&mut core.brush_search)
                    .hint_text("Search brushes…")
                    .desired_width(ui.available_width()),
            );
        },
    );
    let mut cats = vec!["All".to_string()];
    cats.extend(core.brushes.categories());
    if cats.len() > 2 {
        ui.horizontal_wrapped(|ui| {
            ui.spacing_mut().item_spacing.x = 2.0;
            for cat in &cats {
                if ui_kit::header_button(ui, cat, core.brush_filter == *cat).clicked() {
                    core.brush_filter = cat.clone();
                }
            }
        });
    } else {
        core.brush_filter = "All".to_string();
    }
    if let Some(err) = core.brushes.last_error.clone() {
        ui.colored_label(
            pal.warn,
            egui::RichText::new(format!("Skipped: {err}")).small(),
        );
    }
    ui.add_space(2.0);

    let needle = core.brush_search.trim().to_lowercase();
    let indices: Vec<usize> = core
        .brushes
        .entries
        .iter()
        .enumerate()
        .filter(|(_, e)| core.brush_filter == "All" || e.category == core.brush_filter)
        .filter(|(_, e)| needle.is_empty() || e.name.to_lowercase().contains(&needle))
        .map(|(i, _)| i)
        .collect();

    let sig = core.brushes.signature().to_string();
    if sig != core.brush_thumb_sig {
        core.brush_thumbs.clear();
        core.brush_thumb_sig = sig;
    }
    for &i in &indices {
        if !core.brush_thumbs.contains_key(&i) {
            let img = brush_thumb_image(&core.brushes.entries[i].sprite);
            core.brush_thumbs.insert(
                i,
                ui.ctx().load_texture(
                    format!("brush_thumb_{i}"),
                    img,
                    egui::TextureOptions::LINEAR,
                ),
            );
        }
    }

    let mut clicked = None;
    egui::ScrollArea::vertical()
        .id_salt(("brush_grid", card as u32))
        .max_height(max_h)
        .auto_shrink([false, true])
        .show(ui, |ui| {
            if indices.is_empty() {
                ui_kit::empty_state(
                    ui,
                    "No brushes match",
                    if needle.is_empty() {
                        "This category is empty."
                    } else {
                        "Try another search."
                    },
                );
                return;
            }
            ui.horizontal_wrapped(|ui| {
                ui.spacing_mut().item_spacing = egui::vec2(4.0, 4.0);
                let label_h = 16.0;
                for &i in &indices {
                    let entry = &core.brushes.entries[i];
                    let selected = core.brushes.selected == Some(i);
                    let (rect, resp) = ui.allocate_exact_size(
                        egui::vec2(card + 8.0, card + 8.0 + label_h),
                        egui::Sense::click(),
                    );
                    if !ui.is_rect_visible(rect) {
                        continue;
                    }
                    let p = ui.painter_at(rect);
                    let fill = if selected {
                        pal.field_fill
                    } else if resp.hovered() {
                        pal.field_hover
                    } else {
                        pal.field
                    };
                    p.rect_filled(rect, ui_kit::RADIUS, fill);
                    let img = egui::Rect::from_min_size(
                        rect.min + egui::vec2(4.0, 4.0),
                        egui::vec2(card, card),
                    );
                    p.rect_filled(img, 3.0, egui::Color32::from_gray(235));
                    if let Some(t) = core.brush_thumbs.get(&i) {
                        p.image(
                            t.id(),
                            img,
                            egui::Rect::from_min_max(egui::pos2(0.0, 0.0), egui::pos2(1.0, 1.0)),
                            egui::Color32::WHITE,
                        );
                    }
                    let text_rect = egui::Rect::from_min_max(
                        egui::pos2(rect.left() + 3.0, rect.bottom() - label_h - 1.0),
                        egui::pos2(rect.right() - 3.0, rect.bottom() - 1.0),
                    );
                    let galley = p.layout_no_wrap(
                        entry.name.clone(),
                        egui::FontId::proportional(11.0),
                        if selected {
                            egui::Color32::WHITE
                        } else {
                            pal.chrome_text
                        },
                    );
                    let x = text_rect.center().x - galley.size().x.min(text_rect.width()) / 2.0;
                    ui.painter_at(text_rect).galley(
                        egui::pos2(x, text_rect.center().y - galley.size().y / 2.0),
                        galley,
                        pal.chrome_text,
                    );
                    let tip = match &entry.path {
                        Some(path) => format!("{}\n{}", entry.name, path.display()),
                        None => format!("{} · built-in", entry.name),
                    };
                    if resp.on_hover_text(tip).clicked() {
                        clicked = Some(i);
                    }
                }
            });
        });
    if let Some(i) = clicked {
        apply_brush(core, i);
        core.status = format!(
            "Brush: {}",
            core.brushes
                .entries
                .get(i)
                .map(|e| e.name.as_str())
                .unwrap_or("?")
        );
    }
}

// ---------------------------------------------------------------- lighting

/// Preview lighting (sun + sky). Viewport only — nothing here is exported.
pub(super) fn lighting_ui(ui: &mut Ui, core: &mut Core) {
    let m = &mut core.material;
    panel(ui, "light_sun", "Sun", true, |ui| {
        prop_check(ui, &mut m.sun_enabled, "Enabled")
            .on_hover_text("Off = the sky alone lights the model");
        ui.add_enabled_ui(m.sun_enabled, |ui| {
            prop_field(
                ui,
                "Elevation",
                &mut m.sun_elevation,
                -89.9..=89.9,
                Fmt::num(1).suffix("°"),
            );
            prop_field(ui, "Direction", &mut m.sun_azimuth, 0.0..=360.0, Fmt::deg());
            prop_field(
                ui,
                "Intensity",
                &mut m.sun_intensity,
                0.0..=8.0,
                Fmt::num(2),
            );
            prop_row(ui, "Color", |ui| {
                ui.color_edit_button_rgb(&mut m.sun_color);
            });
            prop_field(
                ui,
                "Shadow Fill",
                &mut m.fill_intensity,
                0.0..=1.5,
                Fmt::num(2),
            )
            .on_hover_text("Soft light from the camera that keeps shadowed areas readable");
        });
    });
    panel(ui, "light_sky", "Sky", true, |ui| {
        let env = match &core.env_path {
            Some(p) => p.rsplit(['/', '\\']).next().unwrap_or(p).to_string(),
            None => "Analytic sky".to_string(),
        };
        prop_row(ui, "Source", |ui| {
            ui.label(env);
        });
        if core.env_path.is_none() {
            prop_row(ui, "Color", |ui| {
                ui.color_edit_button_rgb(&mut m.sky_color);
            });
        }
        prop_field(ui, "Strength", &mut m.env_intensity, 0.0..=2.0, Fmt::num(2));
        prop_field(ui, "Rotation", &mut m.env_rotation, 0.0..=360.0, Fmt::deg());
        prop_field(
            ui,
            "Exposure",
            &mut m.exposure,
            0.1..=4.0,
            Fmt::num(2).log(),
        );
        ui_kit::hint(ui, "Load an HDRI via File › Import › Environment.");
    });
    panel(ui, "light_relief", "Relief Preview", false, |ui| {
        prop_field(ui, "Parallax", &mut m.parallax, 0.0..=0.1, Fmt::num(3))
            .on_hover_text("Viewport-only depth from painted height. ~0.02–0.06 looks good");
    });
}

// ---------------------------------------------------------------- palette menu

fn palette_menu(ui: &mut Ui, core: &mut Core, selected: &mut usize, dirty: &mut bool) {
    // Rename in place (each keystroke is one undo step, like before).
    let stash = core.palettes.clone();
    ui.horizontal(|ui| {
        ui.label("Name");
        let r = ui.text_edit_singleline(&mut core.palettes[*selected].name);
        if r.changed() {
            core.palette_prev.push(stash);
            if core.palette_prev.len() > 64 {
                core.palette_prev.remove(0);
            }
            core.palette_redo.clear();
            core.palette_edit_pending = true;
            *dirty = true;
        }
    });
    ui.separator();
    if ui.button("New palette").clicked() {
        record_palette(core);
        core.palettes.push(crate::palette::Palette {
            name: format!("Palette {}", core.palettes.len() + 1),
            colors: Vec::new(),
        });
        *selected = core.palettes.len() - 1;
        *dirty = true;
        ui.close();
    }
    if ui.button("Import… (.gpl .pal .txt)").clicked() {
        ui.close();
        super::dialogs::ask(
            core,
            rfd::AsyncFileDialog::new().add_filter("Palettes", &["gpl", "pal", "txt"]),
            super::dialogs::Ask::Open,
            super::dialogs::Then::ImportPalette,
        );
    }
    if ui.button("Export as .gpl…").clicked() {
        ui.close();
        let name = core.palettes[*selected].name.clone();
        super::dialogs::ask(
            core,
            rfd::AsyncFileDialog::new()
                .add_filter("GIMP palette", &["gpl"])
                .set_file_name(sanitize_file_name(&name) + ".gpl"),
            super::dialogs::Ask::Save,
            super::dialogs::Then::ExportPalette(*selected),
        );
    }
    if ui
        .button("Restore stock palettes")
        .on_hover_text("Re-adds the built-in palettes (overwrites edited stock ones; undoable)")
        .clicked()
    {
        record_palette(core);
        restore_stock_palettes(&mut core.palettes, true);
        core.status = "Restored stock palettes".to_string();
        *dirty = true;
        ui.close();
    }
    ui.separator();
    let armed = |core: &Core, id| core.palette_confirm.as_ref().is_some_and(|(a, _)| *a == id);
    let clear_armed = armed(core, PALETTE_CONFIRM_CLEAR);
    if ui
        .button(if clear_armed {
            "Clear colors — click again"
        } else {
            "Clear colors"
        })
        .clicked()
    {
        if clear_armed {
            record_palette(core);
            core.palettes[*selected].colors.clear();
            core.palette_confirm = None;
            core.status = "Cleared palette (undoable)".to_string();
            *dirty = true;
            ui.close();
        } else {
            core.palette_confirm = Some((PALETTE_CONFIRM_CLEAR, std::time::Instant::now()));
        }
    }
    let del_armed = armed(core, PALETTE_CONFIRM_DELETE);
    if ui
        .add_enabled(
            core.palettes.len() > 1,
            egui::Button::new(if del_armed {
                "Delete palette — click again"
            } else {
                "Delete palette"
            }),
        )
        .clicked()
    {
        if del_armed {
            record_palette(core);
            core.palettes.remove(*selected);
            *selected = (*selected).min(core.palettes.len() - 1);
            core.palette_confirm = None;
            core.status = "Deleted palette (undoable)".to_string();
            *dirty = true;
            ui.close();
        } else {
            core.palette_confirm = Some((PALETTE_CONFIRM_DELETE, std::time::Instant::now()));
        }
    }
}

/// Adds the palette file at `path` to the library and selects it.
pub(super) fn import_palette(core: &mut Core, path: &std::path::Path) {
    match std::fs::read(path) {
        Ok(bytes) => {
            let stem = path
                .file_stem()
                .map(|s| s.to_string_lossy().to_string())
                .unwrap_or_else(|| "Imported".to_string());
            let p = crate::palette::parse_palette(&bytes, &stem);
            core.status = format!("Imported “{}” — {} colors", p.name, p.colors.len());
            record_palette(core);
            core.palettes.push(p);
            core.active_palette = core.palettes.len() - 1;
            save_palettes(&core.palettes);
        }
        Err(e) => core.status = format!("Import failed: {e}"),
    }
}

/// Writes palette `index` to `path` as a GIMP palette.
pub(super) fn export_palette(core: &mut Core, index: usize, path: &std::path::Path) {
    let Some(p) = core.palettes.get(index) else {
        return;
    };
    let name = p.name.clone();
    core.status = match std::fs::write(path, p.to_gpl().as_bytes()) {
        Ok(()) => format!("Exported “{name}”"),
        Err(e) => format!("Export failed: {e}"),
    };
}

/// Opens a folder in the OS file manager (best effort; failures are ignored).
fn open_in_file_manager(path: &std::path::Path) {
    let _ = std::fs::create_dir_all(path);
    #[cfg(target_os = "windows")]
    let cmd = "explorer";
    #[cfg(target_os = "macos")]
    let cmd = "open";
    #[cfg(not(any(target_os = "windows", target_os = "macos")))]
    let cmd = "xdg-open";
    let _ = std::process::Command::new(cmd).arg(path).spawn();
}
