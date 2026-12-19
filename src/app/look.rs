//! The Look tab: the document's pixel look (pixel size, colours, dither) and
//! the lighting baked into it, plus the per-frame sync that keeps the look's
//! shading attached to the current mesh bake.

use std::sync::Arc;

use super::*;
use crate::pixel::{Colors, Dither, Look, LookSettings, Resample, Shading};
use crate::ui_kit::{self, Btn, Fmt};

/// Transient UI state of the tab (not saved).
pub(super) struct LookUi {
    /// Colours "From texture" asks for.
    palette_size: u32,
    /// The bake this look asked for, so a failed bake isn't retried forever.
    bake_requested: bool,
}

impl Default for LookUi {
    fn default() -> Self {
        Self {
            palette_size: 16,
            bake_requested: false,
        }
    }
}

fn settings_of(core: &Core) -> LookSettings {
    core.mesh
        .as_ref()
        .and_then(|m| m.look.as_ref())
        .map_or_else(LookSettings::default, |l| l.settings.clone())
}

/// Installs `settings` as the document's look and recomposites everything.
fn set_look(core: &mut Core, settings: LookSettings) {
    let maps = core.smart.maps.clone();
    let Some(mesh) = core.mesh.as_mut() else {
        return;
    };
    mesh.look = Some(Arc::new(Look::new(settings, maps)));
    refresh(core);
}

fn refresh(core: &mut Core) {
    if let Some(mesh) = core.mesh.as_mut() {
        mesh.dirty = None;
    }
    request_upload!(core, texture);
    request_upload!(core, material);
    core.preview_gen += 1;
}

/// Keeps the look's shading on the current bake: attaches a bake when it
/// lands, drops one the geometry outgrew, and starts a bake when shading is
/// on and there is none.
pub(super) fn tick(core: &mut Core) {
    let Some(look) = core.mesh.as_ref().and_then(|m| m.look.clone()) else {
        return;
    };
    let shading = look.enabled() && look.settings.shading.enabled;
    if !shading {
        core.look_ui.bake_requested = false;
        return;
    }
    let current = core.smart.maps.as_ref().map(Arc::as_ptr);
    let attached = look.maps.as_ref().map(Arc::as_ptr);
    if current != attached {
        let settings = look.settings.clone();
        set_look(core, settings);
    }
    if core.smart.maps.is_none() && core.smart.job.is_none() && !core.look_ui.bake_requested {
        core.look_ui.bake_requested = true;
        start_bake(core, false);
    }
    if core.smart.maps.is_some() {
        core.look_ui.bake_requested = false;
    }
}

pub(super) fn look_tab_ui(ui: &mut Ui, core: &mut Core) {
    if core.mesh.is_none() {
        ui_kit::empty_state(ui, "No model", "Open a model to give it a pixel look");
        return;
    }
    let before = settings_of(core);
    let mut s = before.clone();
    let mut new_palette: Option<Vec<[u8; 3]>> = None;

    ui_kit::panel(ui, "look_pixels", "Pixel Look", true, |ui| {
        ui_kit::prop_check(ui, &mut s.enabled, "Enabled").on_hover_text(
            "Turn the painted texture into pixel art in every view, export and the live link. \
             Your layers stay as painted",
        );
        ui.add_enabled_ui(s.enabled, |ui| {
            ui_kit::prop_field(
                ui,
                "Pixel size",
                &mut s.pixel_size,
                1..=64,
                Fmt::num(0).suffix(" tx"),
            )
            .on_hover_text("Texels per art pixel. 1 keeps the texture's own resolution");
            ui_kit::prop_row(ui, "Sample", |ui| {
                ui_kit::segmented_with_tips(
                    ui,
                    &mut s.resample,
                    &[
                        (
                            Resample::Nearest,
                            "Nearest",
                            "The block's centre texel: crisp, keeps thin lines",
                        ),
                        (
                            Resample::Average,
                            "Average",
                            "The block's average: smoother, keeps small detail",
                        ),
                    ],
                );
            });
            ui_kit::prop_check(ui, &mut s.hard_alpha, "Hard alpha")
                .on_hover_text("Pixels are fully opaque or fully clear, never half");
            ui_kit::prop_check(ui, &mut s.pixelate_materials, "Pixelate material maps")
                .on_hover_text(
                    "Roughness, metallic, height and emission follow the pixel grid too",
                );
        });
    });

    ui.add_enabled_ui(s.enabled, |ui| {
        ui_kit::panel(ui, "look_colors", "Colors", true, |ui| {
            ui_kit::prop_row(ui, "Mode", |ui| {
                ui_kit::segmented_with_tips(
                    ui,
                    &mut s.colors,
                    &[
                        (Colors::Full, "Full", "Keep every colour"),
                        (Colors::Palette, "Palette", "Snap every pixel to the palette below"),
                        (Colors::BitDepth, "Bits", "Fewer levels per channel"),
                    ],
                );
            });
            match s.colors {
                Colors::Full => {}
                Colors::BitDepth => {
                    ui_kit::prop_field(ui, "Bits", &mut s.bits, 1..=8, Fmt::num(0))
                        .on_hover_text("Bits per channel: 1 = 8 colours, 2 = 64, 3 = 512…");
                }
                Colors::Palette => {
                    palette_strip(ui, &s.palette);
                    ui_kit::prop_row(ui, "", |ui| {
                        ui.spacing_mut().item_spacing.x = 4.0;
                        let half = ((ui.available_width() - 4.0) / 2.0).floor();
                        let from_tex = ui_kit::button_sized(ui, "From texture", half, Btn::Normal)
                            .on_hover_text(format!(
                                "Build a palette of {} colours from what you painted",
                                core.look_ui.palette_size
                            ));
                        if from_tex.clicked() {
                            if let Some(tex) =
                                core.mesh.as_ref().and_then(|m| m.flattened_atlas_raw())
                            {
                                let p = crate::pixel::palette_from(
                                    &tex,
                                    core.look_ui.palette_size as usize,
                                );
                                if p.is_empty() {
                                    core.status =
                                        "Nothing painted to take colours from".to_string();
                                } else {
                                    core.status =
                                        format!("Palette of {} colours from the texture", p.len());
                                    new_palette = Some(p);
                                }
                            }
                        }
                        let lib = ui_kit::button_sized(ui, "Library  ⏷", half, Btn::Normal)
                            .on_hover_text("Use a palette from your library");
                        egui::Popup::menu(&lib)
                            .style(crate::app::blender_menu_style)
                            .show(|ui| {
                                if ui.button("Built-in 16 colours").clicked() {
                                    new_palette = Some(crate::pixel::DEFAULT_PALETTE.to_vec());
                                }
                                if !core.palettes.is_empty() {
                                    ui.separator();
                                }
                                for pal in &core.palettes {
                                    if ui
                                        .button(format!("{}  ({})", pal.name, pal.colors.len()))
                                        .clicked()
                                    {
                                        new_palette = Some(
                                            pal.colors
                                                .iter()
                                                .take(crate::pixel::MAX_PALETTE)
                                                .map(|c| [c[0], c[1], c[2]])
                                                .collect(),
                                        );
                                    }
                                }
                            });
                    });
                    ui_kit::prop_field(
                        ui,
                        "Count",
                        &mut core.look_ui.palette_size,
                        2..=64,
                        Fmt::num(0).suffix(" colors"),
                    )
                    .on_hover_text("How many colours From texture picks");
                }
            }
            if s.colors != Colors::Full {
                ui_kit::prop_row(ui, "Dither", |ui| {
                    egui::ComboBox::from_id_salt("look_dither")
                        .selected_text(dither_name(s.dither))
                        .width(ui.available_width())
                        .show_ui(ui, |ui| {
                            for d in [
                                Dither::Off,
                                Dither::Bayer2,
                                Dither::Bayer4,
                                Dither::Bayer8,
                                Dither::Noise,
                                Dither::Custom,
                            ] {
                                ui.selectable_value(&mut s.dither, d, dither_name(d));
                            }
                        });
                });
                if s.dither != Dither::Off {
                    ui_kit::prop_field(ui, "Strength", &mut s.dither_strength, 0.0..=1.0, Fmt::pct())
                        .on_hover_text("How far the pattern pushes colours towards their neighbours");
                }
                if s.dither == Dither::Custom {
                    ui_kit::prop_row(ui, "Pattern", |ui| {
                        let label = match &s.custom_dither {
                            Some(m) => format!("{}×{} image", m.width, m.height),
                            None => "none".to_string(),
                        };
                        ui.label(label);
                        if ui_kit::button(ui, "Load…", Btn::Normal)
                            .on_hover_text(
                                "A greyscale image used as the threshold map, tiled over the pixels \
                                 (up to 64×64)",
                            )
                            .clicked()
                        {
                            super::dialogs::ask(
                                core,
                                rfd::AsyncFileDialog::new().add_filter(
                                    "Image",
                                    &["png", "jpg", "jpeg", "bmp", "tga", "webp"],
                                ),
                                super::dialogs::Ask::Open,
                                super::dialogs::Then::DitherPattern,
                            );
                        }
                    });
                }
            }
        });

        ui_kit::panel(ui, "look_shading", "Shading", true, |ui| {
            shading_ui(ui, core, &mut s.shading);
        });
    });

    if let Some(p) = new_palette {
        s.palette = p;
        s.colors = Colors::Palette;
    }
    if s != before {
        set_look(core, s);
    }
}

fn shading_ui(ui: &mut Ui, core: &Core, sh: &mut Shading) {
    ui_kit::prop_check(ui, &mut sh.enabled, "Bake lighting").on_hover_text(
        "Paint light and shadow into the colour from the mesh's shape, before the palette and \
         dither: shading that reads as pixel art from any angle",
    );
    if !sh.enabled {
        return;
    }
    if let Some(job) = core.smart.job.as_ref() {
        ui_kit::hint(
            ui,
            &format!("Baking mesh maps… {:.0}%", job.progress.fraction() * 100.0),
        );
    } else if core.smart.maps.is_none() {
        ui_kit::hint(ui, "Needs a mesh bake (Maps tab); one starts automatically");
    }
    ui_kit::prop_field(
        ui,
        "Light around",
        &mut sh.azimuth,
        -180.0..=180.0,
        Fmt::deg(),
    )
    .on_hover_text("Where the light comes from, around the model");
    ui_kit::prop_field(
        ui,
        "Light height",
        &mut sh.elevation,
        -10.0..=89.0,
        Fmt::deg(),
    )
    .on_hover_text("How high the light is above the horizon");
    ui_kit::prop_field(ui, "Bands", &mut sh.bands, 0..=8, Fmt::num(0))
        .on_hover_text("Steps of light, cel-shading style. 0 = smooth");
    ui_kit::prop_field(ui, "Shadow", &mut sh.strength, 0.0..=1.0, Fmt::pct())
        .on_hover_text("How dark the side away from the light gets");
    ui_kit::prop_row(ui, "Shadow tint", |ui| {
        ui.color_edit_button_srgb(&mut sh.shadow_tint)
            .on_hover_text("Shadows lean towards this colour; pixel art rarely shades to grey");
    });
    ui_kit::prop_field(ui, "Occlusion", &mut sh.ao, 0.0..=1.0, Fmt::pct())
        .on_hover_text("Darken where the surface is hidden from the sky");
    ui_kit::prop_field(ui, "Edge light", &mut sh.edge_light, 0.0..=1.0, Fmt::pct())
        .on_hover_text("Brighten convex edges, like a highlight on a bevel");
    ui_kit::prop_field(ui, "Cavity", &mut sh.cavity, 0.0..=1.0, Fmt::pct())
        .on_hover_text("Darken creases and cavities");
}

fn palette_strip(ui: &mut Ui, palette: &[[u8; 3]]) {
    if palette.is_empty() {
        ui_kit::hint(ui, "Empty palette: pick one below");
        return;
    }
    ui_kit::prop_row(ui, "Palette", |ui| {
        let w = ui.available_width().max(40.0);
        let per_row = palette.len().min(16);
        let cell_w = w / per_row as f32;
        let cell_h = 14.0;
        let rows = palette.len().div_ceil(per_row);
        let (rect, resp) = ui.allocate_exact_size(
            egui::vec2(w, (cell_h * rows as f32).max(ui_kit::ROW_H)),
            egui::Sense::hover(),
        );
        let top = rect.top() + ((rect.height() - cell_h * rows as f32) / 2.0).max(0.0);
        let painter = ui.painter_at(rect);
        let mut hovered = None;
        for (i, c) in palette.iter().enumerate() {
            let r = egui::Rect::from_min_max(
                egui::pos2(
                    (rect.left() + (i % per_row) as f32 * cell_w).round(),
                    top + (i / per_row) as f32 * cell_h,
                ),
                egui::pos2(
                    (rect.left() + (i % per_row + 1) as f32 * cell_w).round(),
                    top + (i / per_row + 1) as f32 * cell_h,
                ),
            );
            painter.rect_filled(r, 0.0, egui::Color32::from_rgb(c[0], c[1], c[2]));
            if resp.hover_pos().is_some_and(|p| r.contains(p)) {
                hovered = Some(*c);
            }
        }
        if let Some([r, g, b]) = hovered {
            resp.on_hover_text(format!("#{r:02X}{g:02X}{b:02X}"));
        }
    });
}

fn dither_name(d: Dither) -> &'static str {
    match d {
        Dither::Off => "Off",
        Dither::Bayer2 => "Bayer 2×2",
        Dither::Bayer4 => "Bayer 4×4",
        Dither::Bayer8 => "Bayer 8×8",
        Dither::Noise => "Noise",
        Dither::Custom => "Custom image",
    }
}

/// Makes the image at `path` the look's custom dither pattern.
pub(super) fn load_pattern(core: &mut Core, path: &std::path::Path) {
    if let Some(map) = read_pattern(core, path) {
        let mut s = settings_of(core);
        s.custom_dither = Some(map);
        set_look(core, s);
    }
}

fn read_pattern(core: &mut Core, path: &std::path::Path) -> Option<crate::pixel::ThresholdMap> {
    let img = match crate::io::open_image(path) {
        Ok(img) => img.to_rgba8(),
        Err(e) => {
            core.status = format!("Could not open the pattern: {e}");
            return None;
        }
    };
    let tex = crate::io::TextureData {
        width: img.width(),
        height: img.height(),
        rgba: img.into_raw(),
    };
    let map = crate::pixel::ThresholdMap::from_rgba(&tex);
    if map.is_none() {
        core.status = "That image is empty".to_string();
    }
    map
}
