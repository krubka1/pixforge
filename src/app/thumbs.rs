//! Layer thumbnails for the layer list: each layer's paint (and mask)
//! point-sampled down to a small texture. Sampling only `SIDE`² texels per
//! layer keeps a refresh cheap enough to follow painting live, throttled so a
//! stroke doesn't re-upload every frame.

use std::time::{Duration, Instant};

use egui::{ColorImage, TextureHandle, TextureOptions};

use crate::io::TextureData;

const SIDE: usize = 48;
const MIN_INTERVAL: Duration = Duration::from_millis(150);

#[derive(Default)]
pub(super) struct LayerThumbs {
    built_for: Option<(u64, usize)>,
    built_at: Option<Instant>,
    /// Per layer (storage order): paint, and mask when it has one.
    tex: Vec<(TextureHandle, Option<TextureHandle>)>,
}

impl LayerThumbs {
    /// Rebuilds the thumbnails when the layers changed (`generation` is the app's
    /// preview generation), at most every `MIN_INTERVAL` unless the layer
    /// count changed.
    pub(super) fn refresh(
        &mut self,
        ctx: &egui::Context,
        generation: u64,
        layers: &[crate::io::Layer],
    ) {
        let key = (generation, layers.len());
        if self.built_for == Some(key) {
            return;
        }
        let count_changed = self.tex.len() != layers.len();
        if !count_changed && self.built_at.is_some_and(|t| t.elapsed() < MIN_INTERVAL) {
            ctx.request_repaint_after(MIN_INTERVAL);
            return;
        }
        self.tex = layers
            .iter()
            .enumerate()
            .map(|(i, l)| {
                let paint = ctx.load_texture(
                    format!("layer_thumb_{i}"),
                    sample(&l.texture, false),
                    TextureOptions::LINEAR,
                );
                let mask = l.mask.as_ref().map(|m| {
                    ctx.load_texture(
                        format!("layer_mask_thumb_{i}"),
                        sample(m, true),
                        TextureOptions::LINEAR,
                    )
                });
                (paint, mask)
            })
            .collect();
        self.built_for = Some(key);
        self.built_at = Some(Instant::now());
    }

    pub(super) fn paint(&self, layer: usize) -> Option<&TextureHandle> {
        self.tex.get(layer).map(|t| &t.0)
    }

    pub(super) fn mask(&self, layer: usize) -> Option<&TextureHandle> {
        self.tex.get(layer).and_then(|t| t.1.as_ref())
    }
}

/// `SIDE`×`SIDE` point samples (2×2 per output texel, averaged). Masks show
/// their alpha as grey.
fn sample(tex: &TextureData, mask: bool) -> ColorImage {
    let mut img = ColorImage::filled([SIDE, SIDE], egui::Color32::TRANSPARENT);
    let (w, h) = (tex.width as usize, tex.height as usize);
    if w == 0 || h == 0 || tex.rgba.len() < w * h * 4 {
        return img;
    }
    for y in 0..SIDE {
        for x in 0..SIDE {
            let mut acc = [0u32; 4];
            for (sx, sy) in [(0.25, 0.25), (0.75, 0.25), (0.25, 0.75), (0.75, 0.75)] {
                let tx = (((x as f32 + sx) / SIDE as f32) * w as f32) as usize;
                let ty = (((y as f32 + sy) / SIDE as f32) * h as f32) as usize;
                let i = (ty.min(h - 1) * w + tx.min(w - 1)) * 4;
                for c in 0..4 {
                    acc[c] += tex.rgba[i + c] as u32;
                }
            }
            let px = acc.map(|v| (v / 4) as u8);
            img.pixels[y * SIDE + x] = if mask {
                egui::Color32::from_gray(px[3])
            } else {
                egui::Color32::from_rgba_unmultiplied(px[0], px[1], px[2], px[3])
            };
        }
    }
    img
}

/// Draws a thumbnail over a small checkerboard (so transparent paint reads
/// as transparent), clipped to rounded corners.
pub(super) fn draw(
    painter: &egui::Painter,
    rect: egui::Rect,
    tex: Option<&TextureHandle>,
    dark: bool,
) {
    let (a, b) = if dark {
        (egui::Color32::from_gray(58), egui::Color32::from_gray(44))
    } else {
        (egui::Color32::from_gray(232), egui::Color32::from_gray(206))
    };
    painter.rect_filled(rect, 4.0, a);
    let n = 4;
    let cell = rect.width() / n as f32;
    for y in 0..n {
        for x in 0..n {
            if (x + y) % 2 == 1 {
                let r = egui::Rect::from_min_size(
                    rect.min + egui::vec2(x as f32 * cell, y as f32 * cell),
                    egui::vec2(cell, cell),
                );
                painter.rect_filled(r, 0.0, b);
            }
        }
    }
    if let Some(t) = tex {
        painter.image(
            t.id(),
            rect,
            egui::Rect::from_min_max(egui::pos2(0.0, 0.0), egui::pos2(1.0, 1.0)),
            egui::Color32::WHITE,
        );
    }
    painter.rect_stroke(
        rect,
        4.0,
        egui::Stroke::new(1.0, egui::Color32::from_black_alpha(90)),
        egui::StrokeKind::Inside,
    );
}
