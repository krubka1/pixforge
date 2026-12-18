//! The 2D texture editor (Paint 2D, and the right half of Split): the
//! flattened atlas on a pannable, zoomable canvas, with the UV wireframe and
//! a texel grid over it, painting straight into the active layer's texels.

use super::*;

/// Camera of the 2D texture-preview canvas: how the atlas is placed and scaled
/// inside the panel, image-editor style (pan with middle mouse, zoom with the
/// scroll wheel, everything stays hover-gated so it never fights the 3D tab).
pub(super) struct Canvas2D {
    /// Canvas-local offset of the image center from the panel center.
    center: egui::Vec2,
    /// Screen px per texel (1.0 = 100%, zoomed out = small).
    zoom: f32,
    /// Re-fit to the panel on the next frame (set after load/resize/blank).
    needs_fit: bool,
    /// A Space + left-drag pan is in progress.
    space_panning: bool,
}

impl Canvas2D {
    /// Fit the texture to the canvas on the next frame (after a load,
    /// resize or new document).
    pub(super) fn refit(&mut self) {
        self.needs_fit = true;
    }
}

impl Default for Canvas2D {
    fn default() -> Self {
        Self {
            center: egui::Vec2::ZERO,
            zoom: 1.0,
            needs_fit: true,
            space_panning: false,
        }
    }
}

pub(super) fn texture_ui(ui: &mut Ui, core: &mut Core) {
    let gen = core.preview_gen;
    let dims = core
        .mesh
        .as_ref()
        .and_then(|m| m.layers.first())
        .map(|l| (l.texture.width, l.texture.height));

    if let Some((tw, th)) = dims {
        if core.texture_preview.as_ref().map(|p| p.gen) != Some(gen) {
            // Incremental: a stroke flush recomposites + records the dirty
            // texel rect; patch exactly that rect into the cached egui texture
            // so a paint edit never recomposites or re-uploads the whole atlas.
            let patched = core
                .preview_patch
                .take()
                .and_then(|(x0, y0, w, h, fw, fh)| {
                    if fw != tw || fh != th {
                        // Atlas changed size (resize/blank/load); the stale
                        // region is invalid — fall through to a full rebuild.
                        return None;
                    }
                    let region = core.mesh.as_ref()?.flattened_atlas_region(x0, y0, w, h)?;
                    let p = core.texture_preview.as_mut()?;
                    let pixels = region
                        .rgba
                        .chunks_exact(4)
                        .map(|px| egui::Color32::from_rgba_unmultiplied(px[0], px[1], px[2], px[3]))
                        .collect();
                    let img =
                        ColorImage::new([region.width as usize, region.height as usize], pixels);
                    p.handle.set_partial(
                        [x0 as usize, y0 as usize],
                        img,
                        egui::TextureOptions::NEAREST,
                    );
                    p.gen = gen;
                    Some(())
                })
                .is_some();
            if !patched {
                // Full rebuild: a structure change (resize/blank/layer ops/
                // visibility) or no patch — flatten the whole atlas into a
                // fresh egui copy. Only runs when the preview actually changes.
                if let Some(tex) = core.mesh.as_ref().and_then(|m| m.flattened_atlas()) {
                    let pixels = tex
                        .rgba
                        .chunks_exact(4)
                        .map(|px| egui::Color32::from_rgba_unmultiplied(px[0], px[1], px[2], px[3]))
                        .collect();
                    let img = ColorImage::new([tex.width as usize, tex.height as usize], pixels);
                    match core.texture_preview.as_mut() {
                        Some(p) => {
                            p.handle.set(img, egui::TextureOptions::NEAREST);
                            p.gen = gen;
                        }
                        None => {
                            let handle = ui.ctx().load_texture(
                                format!("albedo_preview_{gen}"),
                                img,
                                egui::TextureOptions::NEAREST,
                            );
                            core.texture_preview = Some(PreviewTexture { gen, handle });
                        }
                    }
                }
            }
        }

        if let Some(handle_id) = core.texture_preview.as_ref().map(|p| p.handle.id()) {
            let (tw_f, th_f) = (tw.max(1) as f32, th.max(1) as f32);

            // Re-fit after load/resize/blank: center the atlas and scale it to
            // fill the available panel area.
            if core.canvas2d.needs_fit {
                let avail = ui.available_size();
                let zoom = (avail.x / tw_f).min(avail.y / th_f);
                core.canvas2d.zoom = zoom.clamp(0.01, 64.0);
                core.canvas2d.center = egui::Vec2::ZERO;
                core.canvas2d.needs_fit = false;
            }

            // The canvas widget fills the whole panel; a dark backdrop sits
            // behind the atlas.
            let (rect, _resp) =
                ui.allocate_exact_size(ui.available_size(), egui::Sense::click_and_drag());
            let pal = UiPalette::of(ui);
            ui.painter().rect_filled(rect, 0.0, pal.well);

            // T over the canvas toggles the toolbar, like over the 3D view.
            let strip_rect = egui::Rect::NOTHING;
            let bind_2d = *core.shortcuts.get(ShortcutAction::ToggleTools2d);
            if core.recording.is_none()
                && (ui.rect_contains_pointer(rect)
                    || ui
                        .input(|i| i.pointer.hover_pos())
                        .is_some_and(|p| strip_rect.expand(2.0).contains(p)))
                && bind_2d.is_bound()
                && ui
                    .ctx()
                    .input_mut(|i| i.consume_key(bind_2d.modifiers_of(), bind_2d.key_of()))
            {
                core.show_tool_strip = !core.show_tool_strip;
                core.status = if core.show_tool_strip {
                    "Toolbar shown".to_string()
                } else {
                    "Toolbar hidden".to_string()
                };
            }

            // Camera + painting input, all from *raw* pointer events read straight off
            // the context — exactly like the 3D viewport (which has always
            // painted reliably) — never egui widget `Response` flags, which the
            // dock & scroll layers occasionally interfere with. The
            // `click_and_drag` allocation above stays purely so the canvas
            // claims the drag and the enclosing ScrollArea doesn't scroll the
            // panel mid-stroke.
            let canvas_hovered = ui.rect_contains_pointer(rect);
            let strip_active = ui.rect_contains_pointer(strip_rect);
            let hovered = canvas_hovered && !strip_active;
            let pointer = ui.input(|i| i.pointer.hover_pos());
            let primary_down = ui.input(|i| i.pointer.primary_down());
            let pressed = ui.input(|i| i.pointer.button_pressed(egui::PointerButton::Primary));
            let released = ui.input(|i| i.pointer.button_released(egui::PointerButton::Primary));

            // RMB pops up the brush menu over the canvas, exactly like the 3D
            // viewport (color, pick, brush type, accumulate, load PNG).
            let secondary_pressed = ui.input(|i| i.pointer.secondary_pressed());
            if hovered && secondary_pressed && !core.brush_menu_open {
                if let Some(pos) = ui.input(|i| i.pointer.hover_pos()) {
                    core.brush_menu_open = true;
                    core.brush_menu_pos = Some(pos);
                    ui.ctx().request_repaint();
                }
            }

            // Fit the 2D canvas via the remappable shortcut (default F), like
            // the 3D viewport's Fit.
            let bind_fit_2d = *core.shortcuts.get(ShortcutAction::Fit2d);
            if core.recording.is_none()
                && hovered
                && !ui.ctx().egui_wants_keyboard_input()
                && bind_fit_2d.is_bound()
                && ui
                    .ctx()
                    .input_mut(|i| i.consume_key(bind_fit_2d.modifiers_of(), bind_fit_2d.key_of()))
            {
                core.canvas2d.needs_fit = true;
            }

            // Pan: drag with the middle mouse button, or hold Space and drag
            // with the left one (for trackpads and pens). A Space pan holds
            // until the button is released, so it never turns into a stroke.
            let space_held =
                !ui.ctx().egui_wants_keyboard_input() && ui.input(|i| i.key_down(egui::Key::Space));
            if hovered && space_held && pressed {
                core.canvas2d.space_panning = true;
            }
            if !primary_down {
                core.canvas2d.space_panning = false;
            }
            let space_panning = core.canvas2d.space_panning;
            if (hovered && ui.input(|i| i.pointer.middle_down())) || space_panning {
                let delta = ui.input(|i| i.pointer.delta());
                if delta != egui::Vec2::ZERO {
                    core.canvas2d.center += egui::vec2(delta.x, delta.y);
                    ui.ctx().request_repaint();
                }
            }
            if hovered && space_held {
                ui.ctx().set_cursor_icon(if space_panning {
                    egui::CursorIcon::Grabbing
                } else {
                    egui::CursorIcon::Grab
                });
            }

            // Zoom about a screen point, keeping the texel under it fixed.
            let zoom_about = |c: &mut Canvas2D, new_zoom: f32, at: Option<egui::Pos2>| {
                let new_zoom = new_zoom.clamp(0.01, 64.0);
                if new_zoom == c.zoom {
                    return;
                }
                let at = at.unwrap_or(rect.center());
                let factor = new_zoom / c.zoom;
                // The image center moves away from `at` by the same factor.
                let img_center = rect.center() + c.center;
                c.center = at + (img_center - at) * factor - rect.center();
                c.zoom = new_zoom;
            };
            // Pinch (and Ctrl + wheel, which egui reports the same way).
            let pinch = ui.input(|i| i.zoom_delta());
            if hovered && pinch != 1.0 {
                let z = core.canvas2d.zoom * pinch;
                zoom_about(&mut core.canvas2d, z, pointer);
                ui.ctx().request_repaint();
            }
            // + / - step by powers of two so pixel art lands on whole zooms.
            if hovered && core.recording.is_none() && !ui.ctx().egui_wants_keyboard_input() {
                let (zin, zout) = ui.input(|i| {
                    (
                        i.key_pressed(egui::Key::Plus) || i.key_pressed(egui::Key::Equals),
                        i.key_pressed(egui::Key::Minus),
                    )
                });
                if zin || zout {
                    let step = core.canvas2d.zoom.log2();
                    let step = if zin {
                        step.floor() + 1.0
                    } else {
                        step.ceil() - 1.0
                    };
                    zoom_about(&mut core.canvas2d, step.exp2(), pointer);
                    ui.ctx().request_repaint();
                }
            }

            // Zoom: plain scroll resizes about the cursor; shift+scroll keeps
            // resizing the brush (same modifier mapping as the 3D viewport).
            let scroll = ui.input(|i| i.smooth_scroll_delta);
            let shift = ui.input(|i| i.modifiers.shift);
            let scroll_amount = if scroll.y.abs() > scroll.x.abs() {
                scroll.y
            } else {
                scroll.x
            };
            if hovered && scroll_amount != 0.0 && pinch == 1.0 {
                if shift {
                    let factor = 1.0 - scroll_amount * 0.015;
                    core.brush.size = (core.brush.size * factor).clamp(1.0, 300.0);
                } else {
                    // Scale about the cursor: the texel under the pointer stays
                    // fixed on screen while everything else zooms around it.
                    let new_zoom =
                        (core.canvas2d.zoom * (scroll_amount * 0.0015).exp()).clamp(0.01, 64.0);
                    if new_zoom != core.canvas2d.zoom {
                        let factor = new_zoom / core.canvas2d.zoom;
                        let new_center = if let Some(p) = pointer {
                            let before_size =
                                egui::vec2(tw_f * core.canvas2d.zoom, th_f * core.canvas2d.zoom);
                            let before_min =
                                rect.center() + core.canvas2d.center - before_size * 0.5;
                            let fu = ((p.x - before_min.x) / before_size.x).clamp(0.0, 1.0);
                            let fv = ((p.y - before_min.y) / before_size.y).clamp(0.0, 1.0);
                            let after_size = before_size * factor;
                            let after_min =
                                egui::pos2(p.x - fu * after_size.x, p.y - fv * after_size.y);
                            after_min + after_size * 0.5 - rect.center()
                        } else {
                            core.canvas2d.center
                        };
                        core.canvas2d.center = new_center;
                    }
                    core.canvas2d.zoom = new_zoom;
                    ui.ctx().request_repaint();
                }
            }

            // Image placement from the final camera: a single on-screen rect
            // for the whole atlas at `zoom` screen px per texel.
            let img_size = egui::vec2(tw_f * core.canvas2d.zoom, th_f * core.canvas2d.zoom);
            let img_rect =
                egui::Rect::from_center_size(rect.center() + core.canvas2d.center, img_size);
            let p = ui.painter_at(rect);
            draw_checkerboard(ui, img_rect, p.clip_rect());
            p.image(
                handle_id,
                img_rect,
                egui::Rect::from_min_max(egui::pos2(0.0, 0.0), egui::pos2(1.0, 1.0)),
                egui::Color32::WHITE,
            );
            if core.show_pixel_grid {
                draw_pixel_grid(&p, img_rect, tw, th, core.canvas2d.zoom, pal.dark);
            }
            draw_uv_overlay(ui, img_rect, p.clip_rect(), core);
            p.rect_stroke(
                img_rect,
                0.0,
                egui::Stroke::new(1.0, pal.well_border),
                egui::StrokeKind::Outside,
            );
            // Zoom pill floating in the canvas corner (size + zoom readout,
            // Fit, 1:1) instead of a toolbar row eating vertical space.
            {
                // Texel under the cursor and its on-screen (composited) colour.
                let hover_texel = pointer
                    .filter(|p| hovered && img_rect.contains(*p))
                    .map(|p| {
                        let x = (((p.x - img_rect.min.x) / img_rect.width()) * tw_f) as u32;
                        let y = (((p.y - img_rect.min.y) / img_rect.height()) * th_f) as u32;
                        (x.min(tw - 1), y.min(th - 1))
                    });
                let hover_rgba = hover_texel.and_then(|(x, y)| {
                    let r = core.mesh.as_ref()?.flattened_atlas_region(x, y, 1, 1)?;
                    Some([r.rgba[0], r.rgba[1], r.rgba[2], r.rgba[3]])
                });
                let pill = egui::Rect::from_min_size(
                    rect.left_bottom() + egui::vec2(8.0, -30.0),
                    egui::vec2((rect.width() - 16.0).max(0.0), 22.0),
                );
                let mut child = ui.new_child(
                    egui::UiBuilder::new()
                        .max_rect(pill)
                        .layout(egui::Layout::left_to_right(egui::Align::Center)),
                );
                egui::Frame::new()
                    .fill(pal.header.gamma_multiply(0.92))
                    .corner_radius(crate::ui_kit::RADIUS)
                    .inner_margin(egui::Margin::symmetric(6, 1))
                    .show(&mut child, |ui| {
                        ui.spacing_mut().item_spacing.x = 4.0;
                        ui.label(
                            egui::RichText::new(format!(
                                "{tw} × {th}  ·  {:.0}%",
                                core.canvas2d.zoom * 100.0
                            ))
                            .size(11.5)
                            .color(pal.chrome_text_weak),
                        );
                        if let Some((x, y)) = hover_texel {
                            ui.label(
                                egui::RichText::new(format!("·  {x}, {y}"))
                                    .size(11.5)
                                    .monospace()
                                    .color(pal.chrome_text_weak),
                            );
                            if let Some([r, g, b, a]) = hover_rgba {
                                let (sw, _) = ui.allocate_exact_size(
                                    egui::vec2(10.0, 10.0),
                                    egui::Sense::hover(),
                                );
                                ui.painter().rect_filled(
                                    sw,
                                    1.0,
                                    egui::Color32::from_rgba_unmultiplied(r, g, b, a),
                                );
                                ui.painter().rect_stroke(
                                    sw,
                                    1.0,
                                    egui::Stroke::new(1.0, pal.well_border),
                                    egui::StrokeKind::Outside,
                                );
                                ui.label(
                                    egui::RichText::new(format!("#{r:02X}{g:02X}{b:02X}  α{a}"))
                                        .size(11.5)
                                        .monospace()
                                        .color(pal.chrome_text_weak),
                                );
                            }
                        }
                        if crate::ui_kit::button(ui, "Fit", crate::ui_kit::Btn::Normal)
                            .on_hover_text("Fit the texture to the view")
                            .clicked()
                        {
                            core.canvas2d.needs_fit = true;
                        }
                        if crate::ui_kit::button(ui, "1:1", crate::ui_kit::Btn::Normal)
                            .on_hover_text("Actual pixels (100%)")
                            .clicked()
                        {
                            core.canvas2d.zoom = 1.0;
                            core.canvas2d.center = egui::Vec2::ZERO;
                        }
                    });
            }

            let mut painted = false;
            // Painting only happens over the atlas itself (not the empty canvas
            // around it, where pan/zoom still work) so a stroke outside the
            // texture never gets force-clamped to its edge.
            let editing_locked = core.active_tool != 3
                && (core.mesh.as_ref().map(active_layer_locked).unwrap_or(false)
                    || decals::active(core));
            let over_image = pointer.is_some_and(|p| img_rect.contains(p));
            // With no layers there is nothing to paint into: the 3D stamp path
            // returns early on the same condition (paint.rs stamp_texels), and
            // the `active_layer_texture_mut().unwrap()` calls below would panic.
            let has_layer = core.mesh.as_ref().is_some_and(|m| !m.layers.is_empty());
            // Only presses that started on the canvas paint (see the 3D view).
            // egui clears the press origin on the release frame, so a stroke
            // already in progress counts as started here.
            let pressed_here = ui
                .input(|i| i.pointer.press_origin())
                .is_some_and(|p| rect.contains(p))
                || (released && core.stroke_2d.is_some());
            if hovered
                && over_image
                && pressed_here
                && !space_held
                && !space_panning
                && !editing_locked
                && has_layer
                && !core.brush_menu_open
                && (primary_down || pressed || released)
            {
                let pw = img_rect.width();
                let ph = img_rect.height();
                if pw > 0.0 && ph > 0.0 {
                    if let Some(p_pos) = pointer {
                        let u = ((p_pos.x - img_rect.min.x) / pw).clamp(0.0, 1.0);
                        let v = ((p_pos.y - img_rect.min.y) / ph).clamp(0.0, 1.0);

                        let mode = if core.active_tool == 0 || core.active_tool == 4 {
                            crate::paint::StampMode::Paint
                        } else {
                            crate::paint::StampMode::Erase
                        };
                        // Stamping happens through `&core.brush` directly (no per-dab copies):
                        // only the mode and the footprint kind are tool-driven —
                        // eraser vs paint, and rect tools stamp a Square in 2D.
                        // The chosen shape is restored after the stroke branch.
                        core.brush.mode = mode;
                        let prev_kind = core.brush.kind;
                        // Only a press on the mesh gets a layer made for it:
                        // off the mesh nothing is painted.
                        if pressed
                            && matches!(core.active_tool, 0 | 2)
                            && ((core.active_tool == 0 && !core.clip_2d_to_island)
                                || core.mesh.as_ref().is_some_and(|m| {
                                    crate::paint::uv_hit_triangle(m, (u, v)).is_some()
                                }))
                        {
                            ensure_paint_layer(core);
                        }
                        // Mask painting: white reveals, erase hides. Restored
                        // with `prev_kind` on every way out of this branch.
                        let paint_mask = painting_mask(core);
                        let prev_color = core.brush.color;
                        if paint_mask {
                            core.brush.color = MASK_PAINT;
                        }
                        if core.active_tool == 4 {
                            core.brush.kind = crate::brush::FootprintKind::Square;
                        }

                        // Brush radius in texels: the on-screen footprint stays
                        // `brush_size` px at any zoom, so the cursor ring always
                        // matches the stamp it previews.
                        let brush_r_texels = core.brush.size * (tw as f32 / pw);

                        if core.active_tool == 3 {
                            // Pick tool: sample directly from the atlas at the
                            // cursor UV and switch back to Brush. The composite
                            // (what's on screen) is flattened lazily only on
                            // press — a discrete action, not per frame.
                            if pressed {
                                if let Some(flat) =
                                    core.mesh.as_ref().and_then(|m| m.flattened_atlas())
                                {
                                    let px = (u * flat.width as f32).round() as u32;
                                    let py = (v * flat.height as f32).round() as u32;
                                    let px = px.min(flat.width.saturating_sub(1));
                                    let py = py.min(flat.height.saturating_sub(1));
                                    let idx = ((py * flat.width + px) * 4) as usize;
                                    if idx + 3 < flat.rgba.len() {
                                        let c: [u8; 4] = [
                                            flat.rgba[idx],
                                            flat.rgba[idx + 1],
                                            flat.rgba[idx + 2],
                                            flat.rgba[idx + 3],
                                        ];
                                        core.brush.color = c;
                                        core.active_tool = 0;
                                        core.status = format!(
                                            "Picked rgba({}, {}, {}, {}) — back to Brush",
                                            c[0], c[1], c[2], c[3]
                                        );
                                    }
                                }
                            }
                        } else if core.active_tool == 2 {
                            // Fill tool: flood the region around the click with
                            // the current brush colour. This routes through the
                            // SAME flood the 3D viewport uses, so both agree:
                            // bounded by colour, scoped to the linked mesh part,
                            // and crossing UV seams. The UV editor has no 3D
                            // raycast, so the clicked texel is resolved to its
                            // triangle first.
                            if pressed {
                                if let Some(mesh) = core.mesh.as_mut() {
                                    if on_paint_target(mesh, paint_mask, |mesh| {
                                        crate::paint::fill_region_uv(
                                            mesh,
                                            (u, v),
                                            core.brush.color,
                                            core.brush.opacity,
                                            core.fill_tolerance,
                                        )
                                    }) {
                                        core.palette_edit_pending = false;
                                        if let Some(m) = core.mesh.as_ref() {
                                            core.history.record(snapshot_of(m));
                                        }
                                        painted = true;
                                    } else {
                                        core.status =
                                            "Nothing to fill here — that texel is not on the mesh"
                                                .to_string();
                                    }
                                }
                            }
                        } else if primary_down {
                            // Brush / Eraser / Rect: the press stamps the initial dab
                            // (so a click-and-hold with no travel still leaves a mark),
                            // then freehand dabs continue while the button is held.
                            // Rect (tool 4) rides the same path with a square
                            // footprint — same continuous behavior as the 3D
                            // viewport. The stroke self-heals: if the pointer
                            // briefly leaves the canvas mid-drag, a new stroke
                            // begins on re-entry.
                            if core.stroke_2d.is_none() {
                                core.palette_edit_pending = false;
                                if let Some(m) = core.mesh.as_ref() {
                                    core.history.record(snapshot_of(m));
                                }
                                // Pattern-locked 2D texture strokes pin the sprite phase to the
                                // stroke-start texel, mirroring the 3D anchor.
                                let pattern = if core.brush.pattern_lock
                                    == crate::brush::PatternLock::Aligned
                                    && core.brush.kind == crate::brush::FootprintKind::Sprite
                                    && core.brush.sprite.is_some()
                                    && core.active_tool != 4
                                {
                                    Some(crate::brush::PatternAnchor::Uv {
                                        x: u * tw as f32,
                                        y: v * th as f32,
                                        radius: brush_r_texels,
                                    })
                                } else {
                                    None
                                };
                                // Pattern-locked strokes always allocate the
                                // stroke buffer so the replace blend caps every
                                // overlap at one dab's worth (never "fill up");
                                // plain non-accumulative brushes allocate as before.
                                let stroke_alpha = if core.brush.accumulate && pattern.is_none() {
                                    None
                                } else if let Some(mesh) = core.mesh.as_ref() {
                                    let (tw, th) = mesh
                                        .active_layer_texture()
                                        .map(|t| (t.width as usize, t.height as usize))
                                        .unwrap_or((0, 0));
                                    if tw > 0 && th > 0 {
                                        Some(vec![0u8; tw * th])
                                    } else {
                                        None
                                    }
                                } else {
                                    None
                                };
                                // Lock the stroke to the UV island under the press.
                                // Built once per stroke: rasterizing the island's
                                // texels costs far more than any single dab, so a
                                // per-dab rebuild would dominate the frame.
                                let island = if core.clip_2d_to_island {
                                    core.mesh
                                        .as_ref()
                                        .and_then(|m| crate::paint::uv_island_mask(m, (u, v)))
                                        .map(Some)
                                } else {
                                    Some(None) // unclipped by choice
                                };
                                // A press that lands off the mesh has no island to
                                // lock to, and must paint NOTHING. It is not
                                // "no clipping" — passing that through would put
                                // the unclipped disc straight back on the atlas.
                                // Falls through to the restores below instead
                                // of returning, so the cursor and the brush
                                // menu still draw this frame.
                                if let Some(island) = island {
                                    core.stroke_2d = Some(StrokeState {
                                        last: egui::pos2(u, v),
                                        start: egui::pos2(u, v),
                                        last_dab: egui::pos2(u, v),
                                        acc: 0.0,
                                        next_t: 0.0,
                                        accel: None,
                                        stroke_alpha,
                                        pattern,
                                        unwrap: None,
                                        unwrap_upload: None,
                                        island,
                                    });
                                    if let Some(mesh) = core.mesh.as_mut() {
                                        let mut dirty = mesh.dirty;
                                        let st = core.stroke_2d.as_mut().unwrap();
                                        on_paint_target(mesh, paint_mask, |mesh| {
                                            crate::paint::stamp_2d(
                                                mesh.active_layer_texture_mut().unwrap(),
                                                (u, v),
                                                brush_r_texels,
                                                &core.brush,
                                                &mut dirty,
                                                st.stroke_alpha.as_deref_mut(),
                                                st.pattern.as_ref(),
                                                st.island.as_ref(),
                                            )
                                        });
                                        mesh.dirty = dirty;
                                    }
                                    painted = true;
                                } else {
                                    core.status = "Not on the mesh — painting only affects the UV \
                                                   island under the cursor (turn off Clip to island \
                                                   to paint anywhere)"
                                        .to_string();
                                }
                            } else if let Some(st) = core.stroke_2d.as_mut() {
                                // Dab-to-dab travel is accumulated in *texel*
                                // space: spacing is in screen px (the 3D
                                // viewport semantics), but the 2D cursor lives
                                // in normalized UV — on a 1024² atlas a "6px"
                                // step must be 6 texels, not 6 UV units.
                                // World-locked pattern strokes ride an even
                                // denser train (half the brush radius) so the
                                // soft window masks overlap into a continuous
                                // anchored stroke — no coin-edge chain.
                                // Pattern-aligned texture strokes share this
                                // spaced dab loop and the `stroke_alpha`
                                // replace buffer, so overlaps stay flat.
                                let spacing = if st.pattern.is_some() {
                                    core.brush.pattern_spacing()
                                } else {
                                    core.brush.effective_spacing()
                                };
                                let mut dabs: Vec<egui::Pos2> = Vec::new();
                                let to_px = |x: f32, y: f32| egui::pos2(x * tw_f, y * th_f);

                                if ui.input(|i| i.modifiers.shift) {
                                    let start_px = to_px(st.start.x, st.start.y);
                                    let now_px = to_px(u, v);
                                    let dir = (now_px - start_px).normalized();
                                    let total = (now_px - start_px).length();
                                    while st.next_t + spacing <= total {
                                        st.next_t += spacing;
                                        let dab = start_px + dir * st.next_t;
                                        dabs.push(egui::pos2(dab.x / tw_f, dab.y / th_f));
                                    }
                                } else {
                                    let (dabs_here, acc, last_dab) =
                                        crate::paint::spaced_freehand_dabs(
                                            to_px(st.last.x, st.last.y),
                                            to_px(u, v),
                                            to_px(st.last_dab.x, st.last_dab.y),
                                            st.acc,
                                            spacing,
                                        );
                                    st.acc = acc;
                                    st.last_dab = egui::pos2(last_dab.x / tw_f, last_dab.y / th_f);
                                    dabs.extend(
                                        dabs_here
                                            .into_iter()
                                            .map(|p| egui::pos2(p.x / tw_f, p.y / th_f)),
                                    );
                                }
                                st.last = egui::pos2(u, v);

                                if let Some(mesh) = core.mesh.as_mut() {
                                    for dab in &dabs {
                                        let mut dirty = mesh.dirty;
                                        on_paint_target(mesh, paint_mask, |mesh| {
                                            crate::paint::stamp_2d(
                                                mesh.active_layer_texture_mut().unwrap(),
                                                (dab.x, dab.y),
                                                brush_r_texels,
                                                &core.brush,
                                                &mut dirty,
                                                st.stroke_alpha.as_deref_mut(),
                                                st.pattern.as_ref(),
                                                st.island.as_ref(),
                                            )
                                        });
                                        mesh.dirty = dirty;
                                    }
                                    painted = !dabs.is_empty();
                                }
                            }
                        }
                        core.brush.kind = prev_kind;
                        if paint_mask {
                            core.brush.color = prev_color;
                        }
                    }
                }
            }

            if painted {
                flush_paint_edit(core);
                if core.active_tool == 1 {
                    core.status = "Erased — fully transparent (alpha 0) in 2D preview".to_string();
                }
                ui.ctx().request_repaint();
            }

            // End the stroke on pointer release or when the pointer leaves the
            // painting surface — the whole canvas, or the atlas itself while it
            // wanders through the surrounding margin (mirrors the 3D viewport's
            // hover-gating). Keeping the stroke alive across a margin excursion
            // would re-interpolate a straight chord between the exit and re-entry
            // dabs over the image.
            if !(hovered && over_image && primary_down) {
                core.stroke_2d = None;
            }

            // The 2D brush cursor mirrors the 3D viewport's: same fill/stroke colors,
            // same shape handling, and the actual brush sprite (shape + pattern +
            // rotation/flips) for texture brushes — all clipped to the canvas so
            // it never bleeds over the toolbar above.
            if hovered {
                if let Some(p_pos) = pointer {
                    let brush_r = core.brush.size;
                    let painting = core.active_tool == 0 || core.active_tool == 4;
                    let (fill, stroke, dot) = if painting {
                        (
                            egui::Color32::from_rgba_unmultiplied(
                                core.brush.color[0],
                                core.brush.color[1],
                                core.brush.color[2],
                                60,
                            ),
                            egui::Color32::from_rgba_unmultiplied(
                                core.brush.color[0],
                                core.brush.color[1],
                                core.brush.color[2],
                                255,
                            ),
                            egui::Color32::WHITE,
                        )
                    } else {
                        (
                            egui::Color32::from_rgba_unmultiplied(255, 255, 255, 30),
                            egui::Color32::WHITE,
                            egui::Color32::WHITE,
                        )
                    };
                    match core.active_tool {
                        4 => {
                            let square = egui::Rect::from_center_size(
                                p_pos,
                                egui::vec2(brush_r * 2.0, brush_r * 2.0),
                            );
                            p.rect_filled(square, 0.0, fill);
                            p.rect_stroke(
                                square,
                                0.0,
                                egui::Stroke::new(1.5, stroke),
                                egui::StrokeKind::Outside,
                            );
                        }
                        _ => match core.brush.kind {
                            crate::brush::FootprintKind::Round => {
                                p.circle_filled(p_pos, brush_r, fill);
                                p.circle_stroke(p_pos, brush_r, egui::Stroke::new(1.5, stroke));
                            }
                            crate::brush::FootprintKind::Square
                            | crate::brush::FootprintKind::Rect => {
                                let square = egui::Rect::from_center_size(
                                    p_pos,
                                    egui::vec2(brush_r * 2.0, brush_r * 2.0),
                                );
                                p.rect_filled(square, 0.0, fill);
                                p.rect_stroke(
                                    square,
                                    0.0,
                                    egui::Stroke::new(1.5, stroke),
                                    egui::StrokeKind::Outside,
                                );
                            }
                            crate::brush::FootprintKind::Diamond => {
                                let r = brush_r;
                                let pts = vec![
                                    p_pos + egui::vec2(0.0, -r),
                                    p_pos + egui::vec2(r, 0.0),
                                    p_pos + egui::vec2(0.0, r),
                                    p_pos + egui::vec2(-r, 0.0),
                                ];
                                p.add(egui::Shape::convex_polygon(
                                    pts,
                                    fill,
                                    egui::Stroke::new(1.5, stroke),
                                ));
                            }
                            crate::brush::FootprintKind::Sprite => {
                                // WYSIWYG cursor: rasterize the actual
                                // stamp (frame shape + tiled sprite +
                                // rotation + flips, tinted) at the real
                                // dab radius, so selecting
                                // Square/Diamond shows the
                                // square/diamond frame live under the
                                // cursor, matching exactly what a dab
                                // paints.
                                let tex = brush_cursor_preview(ui.ctx(), core, brush_r);
                                let side = (brush_r * 2.0).max(1.0);
                                let square =
                                    egui::Rect::from_center_size(p_pos, egui::vec2(side, side));
                                p.image(
                                    tex,
                                    square,
                                    egui::Rect::from_min_max(
                                        egui::pos2(0.0, 0.0),
                                        egui::pos2(1.0, 1.0),
                                    ),
                                    egui::Color32::WHITE,
                                );
                            }
                        },
                    }
                    // Shift mid-stroke paints a straight line from the
                    // stroke's start: show where it will go.
                    if let Some(st) = core
                        .stroke_2d
                        .as_ref()
                        .filter(|_| ui.input(|i| i.modifiers.shift))
                    {
                        let start = img_rect.min
                            + egui::vec2(
                                st.start.x * img_rect.width(),
                                st.start.y * img_rect.height(),
                            );
                        p.line_segment([start, p_pos], egui::Stroke::new(1.0, stroke));
                        p.circle_stroke(start, 3.0, egui::Stroke::new(1.0, stroke));
                    }
                    p.circle_stroke(p_pos, 2.0, egui::Stroke::new(1.0, dot));
                    ui.ctx().request_repaint();
                }
            }
        }
    } else {
        let avail = ui.available_size();
        let img_size = egui::vec2(avail.x, avail.x.min(avail.y));
        let (rect, _) = ui.allocate_exact_size(img_size, egui::Sense::hover());
        ui.painter().rect_filled(rect, 0.0, UiPalette::of(ui).well);
        draw_uv_overlay(ui, rect, rect, core);
        ui.label("This model has no material texture.");
    }

    brush_menu_popup(ui, core);
}

fn draw_checkerboard(ui: &Ui, rect: egui::Rect, clip: egui::Rect) {
    let square = (rect.width() / 24.0).ceil().max(8.0);
    let pal = UiPalette::of(ui);
    let colors = [pal.checker_a, pal.checker_b];
    let painter = ui.painter_at(clip);
    let mut row = 0;
    let mut y = rect.top();
    while y < rect.bottom() {
        let h = square.min(rect.bottom() - y);
        let mut col = 0;
        let mut x = rect.left();
        while x < rect.right() {
            let w = square.min(rect.right() - x);
            let c = colors[(row + col) % 2];
            painter.rect_filled(
                egui::Rect::from_min_size(egui::pos2(x, y), egui::vec2(w, h)),
                0.0,
                c,
            );
            col += 1;
            x += square;
        }
        row += 1;
        y += square;
    }
}

/// Texel grid over the 2D canvas, faded in from 800% zoom so it never turns
/// the image into a moiré of lines. Only the visible lines are drawn.
fn draw_pixel_grid(p: &egui::Painter, img: egui::Rect, tw: u32, th: u32, zoom: f32, dark: bool) {
    const MIN_ZOOM: f32 = 8.0;
    if zoom < MIN_ZOOM || tw == 0 || th == 0 {
        return;
    }
    let fade = ((zoom - MIN_ZOOM) / MIN_ZOOM).clamp(0.0, 1.0);
    let base = if dark { 255 } else { 0 };
    let col = egui::Color32::from_rgba_unmultiplied(base, base, base, (18.0 + 30.0 * fade) as u8);
    let stroke = egui::Stroke::new(1.0, col);
    let vis = img.intersect(p.clip_rect());
    if !vis.is_positive() {
        return;
    }
    let x0 = (((vis.left() - img.left()) / zoom).floor() as u32).min(tw);
    let x1 = (((vis.right() - img.left()) / zoom).ceil() as u32).min(tw);
    for x in x0.max(1)..x1 {
        let sx = img.left() + x as f32 * zoom;
        p.vline(sx, vis.y_range(), stroke);
    }
    let y0 = (((vis.top() - img.top()) / zoom).floor() as u32).min(th);
    let y1 = (((vis.bottom() - img.top()) / zoom).ceil() as u32).min(th);
    for y in y0.max(1)..y1 {
        let sy = img.top() + y as f32 * zoom;
        p.hline(vis.x_range(), sy, stroke);
    }
}

/// The mesh's UV edges, each flagged as an island boundary (used by one
/// triangle) or interior. Rebuilt only when the geometry changes: building
/// it walks every triangle, far too much to redo each frame on a big mesh.
#[derive(Default)]
pub(super) struct UvEdgeCache {
    key: Option<(u64, usize, usize)>,
    edges: Vec<(u32, u32, bool)>,
}

impl UvEdgeCache {
    fn edges(&mut self, generation: u64, mesh: &MeshData) -> &[(u32, u32, bool)] {
        let key = (generation, mesh.indices.len(), mesh.uvs.len());
        if self.key != Some(key) {
            self.edges = uv_edges(&mesh.indices);
            self.key = Some(key);
        }
        &self.edges
    }
}

fn uv_edges(indices: &[u32]) -> Vec<(u32, u32, bool)> {
    let mut edge_count: HashMap<(u32, u32), u32> = HashMap::new();
    for tri in indices.chunks_exact(3) {
        for (a, b) in [(tri[0], tri[1]), (tri[1], tri[2]), (tri[2], tri[0])] {
            let key = if a < b { (a, b) } else { (b, a) };
            *edge_count.entry(key).or_insert(0) += 1;
        }
    }
    edge_count
        .into_iter()
        .map(|((a, b), n)| (a, b, n == 1))
        .collect()
}

/// Draws the mesh's UV layout (its islands/wireframe as seen in a UV editor)
/// over the preview rect. Boundary edges get a bright thick stroke; shared
/// interior edges stay thin and faded. `clip` keeps stray UV lines from
/// painting over the surrounding UI when the atlas overhangs the canvas.
pub(super) fn draw_uv_overlay(ui: &mut Ui, rect: egui::Rect, clip: egui::Rect, core: &mut Core) {
    if !core.show_uv_overlay {
        return;
    }
    let generation = core.renderer.mesh_generation();
    let Some(mesh) = core.mesh.as_ref() else {
        return;
    };
    if mesh.uvs.is_empty() || mesh.indices.is_empty() {
        return;
    }

    let to_pos = |u: f32, v: f32| -> egui::Pos2 {
        egui::pos2(
            rect.left() + u * rect.width(),
            rect.top() + v * rect.height(),
        )
    };

    let painter = ui.painter_at(clip);
    uvfix::paint_overlaps(&painter, core, to_pos);
    let pal = UiPalette::of(ui);
    let (boundary_col, interior_col) = if pal.dark {
        (
            egui::Color32::from_rgb(255, 214, 96),
            egui::Color32::from_rgba_unmultiplied(120, 190, 255, 190),
        )
    } else {
        (
            egui::Color32::from_rgb(176, 122, 12),
            egui::Color32::from_rgba_unmultiplied(30, 110, 190, 200),
        )
    };
    let boundary_stroke = egui::Stroke::new(2.0, boundary_col);
    let interior_stroke = egui::Stroke::new(1.0, interior_col);

    let mesh = core.mesh.as_ref().expect("checked above");
    for &(a, b, boundary) in core.uv_edges.edges(generation, mesh) {
        let (u0, v0) = mesh.uvs[a as usize];
        let (u1, v1) = mesh.uvs[b as usize];
        painter.line_segment(
            [to_pos(u0, v0), to_pos(u1, v1)],
            if boundary {
                boundary_stroke
            } else {
                interior_stroke
            },
        );
    }
}

#[cfg(test)]
mod tests {
    use super::uv_edges;

    #[test]
    fn shared_edges_are_interior_and_the_rest_boundary() {
        // Two triangles sharing the 0-2 edge: a quad.
        let mut edges = uv_edges(&[0, 1, 2, 0, 2, 3]);
        edges.sort();
        assert_eq!(
            edges,
            vec![
                (0, 1, true),
                (0, 2, false),
                (0, 3, true),
                (1, 2, true),
                (2, 3, true),
            ]
        );
    }
}
