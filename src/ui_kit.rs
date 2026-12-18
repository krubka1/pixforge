//! PixForge's widget kit, so the app reads as one system:
//!
//! * **Fields** — a number field with its name and value inside; the amount
//!   shows as a faint accent wash with a thin accent line along the bottom.
//!   Drag sideways to change it (Shift = fine), click to type a value,
//!   Escape cancels.
//! * **Property rows** — right-aligned label column, control on the right.
//! * **Panels** — collapsible boxes with a header bar; open state persists.
//! * **Checkboxes, joined enum buttons, header popovers, vertical tabs.**
//!
//! Everything sizes off [`ROW_H`] so rows line up across panels.

use egui::{Response, Ui};

use crate::app::{display_font, UiPalette, ACCENT, ACCENT_DIM, ON_ACCENT};

/// Height of one control row (fields, buttons, checkboxes, enum rows).
pub const ROW_H: f32 = 24.0;
/// UI text size (Inter Text).
pub const FONT: f32 = 12.5;
/// Corner radius of fields and buttons.
pub const RADIUS: u8 = 5;
/// Corner radius of panels and areas.
pub const RADIUS_BOX: u8 = 8;

// ---------------------------------------------------------------- fields

/// How a [`field`] shows and maps its value.
#[derive(Clone, Copy, Debug)]
pub struct Fmt {
    decimals: usize,
    suffix: &'static str,
    percent: bool,
    log: bool,
}

impl Fmt {
    /// Plain number with `decimals` digits.
    pub const fn num(decimals: usize) -> Self {
        Self {
            decimals,
            suffix: "",
            percent: false,
            log: false,
        }
    }
    /// Whole pixels: `24 px`.
    pub const fn px() -> Self {
        Self::num(0).suffix(" px")
    }
    /// A 0..1 factor shown as `50%`.
    pub const fn pct() -> Self {
        Self {
            decimals: 0,
            suffix: "%",
            percent: true,
            log: false,
        }
    }
    /// Whole degrees: `90°`.
    pub const fn deg() -> Self {
        Self::num(0).suffix("°")
    }
    pub const fn suffix(mut self, suffix: &'static str) -> Self {
        self.suffix = suffix;
        self
    }
    /// Map the drag distance logarithmically (for ranges spanning decades).
    pub const fn log(mut self) -> Self {
        self.log = true;
        self
    }

    fn show(&self, v: f64) -> String {
        let v = if self.percent { v * 100.0 } else { v };
        format!("{:.*}{}", self.decimals, v, self.suffix)
    }

    /// The number as typed into the edit box (no suffix).
    fn edit_text(&self, v: f64) -> String {
        let v = if self.percent { v * 100.0 } else { v };
        let s = format!(
            "{:.*}",
            self.decimals.max(if self.percent { 0 } else { 3 }),
            v
        );
        if s.contains('.') {
            s.trim_end_matches('0').trim_end_matches('.').to_string()
        } else {
            s
        }
    }

    fn parse(&self, text: &str) -> Option<f64> {
        let t = text
            .trim()
            .trim_end_matches(self.suffix.trim())
            .trim_end_matches('%')
            .trim_end_matches('°')
            .trim_end_matches("px")
            .trim();
        let v: f64 = t.replace(',', ".").parse().ok()?;
        v.is_finite()
            .then_some(if self.percent { v / 100.0 } else { v })
    }

    fn normalize(self, v: f64, lo: f64, hi: f64) -> f64 {
        if hi <= lo {
            return 0.0;
        }
        let n = if self.log && lo > 0.0 {
            (v.max(lo) / lo).ln() / (hi / lo).ln()
        } else {
            (v - lo) / (hi - lo)
        };
        n.clamp(0.0, 1.0)
    }

    fn denormalize(self, n: f64, lo: f64, hi: f64) -> f64 {
        let n = n.clamp(0.0, 1.0);
        if self.log && lo > 0.0 {
            lo * (hi / lo).powf(n)
        } else {
            lo + (hi - lo) * n
        }
    }
}

/// A Blender-style number field filling the available width. `label` is
/// drawn inside on the left (pass `""` for none; the value is then centered).
pub fn field<N: egui::emath::Numeric>(
    ui: &mut Ui,
    label: &str,
    value: &mut N,
    range: std::ops::RangeInclusive<N>,
    fmt: Fmt,
) -> Response {
    let w = ui.available_width().max(40.0);
    field_sized(ui, w, label, value, range, fmt)
}

/// [`field`] with an explicit width (for horizontal header rows).
pub fn field_sized<N: egui::emath::Numeric>(
    ui: &mut Ui,
    width: f32,
    label: &str,
    value: &mut N,
    range: std::ops::RangeInclusive<N>,
    fmt: Fmt,
) -> Response {
    let (lo, hi) = (range.start().to_f64(), range.end().to_f64());
    let (rect, mut resp) =
        ui.allocate_exact_size(egui::vec2(width, ROW_H), egui::Sense::click_and_drag());
    let edit_id = resp.id.with("edit");
    let drag_id = resp.id.with("drag");
    let set = |value: &mut N, v: f64| -> bool {
        let mut v = v.clamp(lo, hi);
        if N::INTEGRAL {
            v = v.round();
        }
        let new = N::from_f64(v);
        if new.to_f64() != value.to_f64() {
            *value = new;
            true
        } else {
            false
        }
    };

    // ---- text entry (click to type)
    let editing: Option<String> = ui.data(|d| d.get_temp(edit_id));
    if resp.clicked() && editing.is_none() {
        ui.data_mut(|d| {
            d.insert_temp(edit_id, fmt.edit_text(value.to_f64()));
            d.insert_temp(edit_id.with("fresh"), true);
        });
        ui.ctx().request_repaint();
    }
    if let Some(mut buf) = ui.data(|d| d.get_temp::<String>(edit_id)) {
        let te_id = edit_id.with("te");
        let pal = UiPalette::of(ui);
        ui.painter().rect_filled(rect, RADIUS, pal.well);
        ui.painter().rect_stroke(
            rect,
            RADIUS,
            egui::Stroke::new(1.0, ACCENT),
            egui::StrokeKind::Inside,
        );
        let te = ui.put(
            rect.shrink2(egui::vec2(6.0, 2.0)),
            egui::TextEdit::singleline(&mut buf)
                .id(te_id)
                .frame(egui::Frame::NONE)
                .horizontal_align(egui::Align::Center)
                .vertical_align(egui::Align::Center)
                .desired_width(rect.width() - 12.0),
        );
        if ui.data(|d| d.get_temp::<bool>(edit_id.with("fresh")).unwrap_or(false)) {
            te.request_focus();
            // Select everything so typing replaces the value.
            if let Some(mut st) = egui::TextEdit::load_state(ui.ctx(), te_id) {
                let all = egui::text::CCursorRange::two(
                    egui::text::CCursor::new(0),
                    egui::text::CCursor::new(buf.chars().count()),
                );
                st.cursor.set_char_range(Some(all));
                st.store(ui.ctx(), te_id);
            }
            ui.data_mut(|d| d.remove::<bool>(edit_id.with("fresh")));
        }
        let cancel = ui.input(|i| i.key_pressed(egui::Key::Escape));
        if te.lost_focus() || cancel {
            ui.data_mut(|d| d.remove::<String>(edit_id));
            if !cancel {
                if let Some(v) = fmt.parse(&buf) {
                    if set(value, v) {
                        resp.mark_changed();
                    }
                }
            }
        } else {
            ui.data_mut(|d| d.insert_temp(edit_id, buf));
        }
        return resp;
    }

    // ---- drag to change (relative, like Blender; Shift = 10× finer)
    if resp.drag_started() {
        let n = fmt.normalize(value.to_f64(), lo, hi);
        ui.data_mut(|d| d.insert_temp(drag_id, n));
    }
    if resp.dragged() {
        let fine = if ui.input(|i| i.modifiers.shift) {
            0.1
        } else {
            1.0
        };
        let dx = resp.drag_delta().x as f64;
        let mut n: f64 = ui
            .data(|d| d.get_temp(drag_id))
            .unwrap_or_else(|| fmt.normalize(value.to_f64(), lo, hi));
        n = (n + dx / rect.width().max(1.0) as f64 * fine).clamp(0.0, 1.0);
        ui.data_mut(|d| d.insert_temp(drag_id, n));
        if set(value, fmt.denormalize(n, lo, hi)) {
            resp.mark_changed();
        }
    }
    if resp.drag_stopped() {
        ui.data_mut(|d| d.remove::<f64>(drag_id));
    }

    // ---- paint
    if ui.is_rect_visible(rect) {
        let pal = UiPalette::of(ui);
        let enabled = ui.is_enabled();
        let hot = enabled && (resp.hovered() || resp.dragged());
        let p = ui.painter_at(rect);
        p.rect_filled(rect, RADIUS, if hot { pal.field_hover } else { pal.field });
        let n = fmt.normalize(value.to_f64(), lo, hi) as f32;
        if n > 0.0 {
            // The amount: a faint wash plus a 2px line on the bottom edge,
            // brighter while the value is being set.
            let x = rect.left() + rect.width() * n;
            let fill = egui::Rect::from_min_max(rect.min, egui::pos2(x, rect.bottom()));
            let cr = if n > 0.98 {
                egui::CornerRadius::same(RADIUS)
            } else {
                egui::CornerRadius {
                    nw: RADIUS,
                    sw: RADIUS,
                    ne: 0,
                    se: 0,
                }
            };
            let lift = |c: egui::Color32, by: i16| {
                let f = |v: u8| (v as i16 + by).clamp(0, 255) as u8;
                egui::Color32::from_rgb(f(c.r()), f(c.g()), f(c.b()))
            };
            let bar = if !enabled {
                pal.field_hover
            } else if hot {
                lift(pal.value_wash, if pal.dark { 8 } else { -8 })
            } else {
                pal.value_wash
            };
            p.rect_filled(fill, cr, bar);
        }
        let text = if enabled {
            pal.chrome_text
        } else {
            pal.chrome_text_weak
        };
        let font = egui::FontId::proportional(FONT);
        let shown = fmt.show(value.to_f64());
        if label.is_empty() {
            p.text(
                rect.center(),
                egui::Align2::CENTER_CENTER,
                shown,
                font,
                text,
            );
        } else {
            p.text(
                rect.left_center() + egui::vec2(10.0, 0.0),
                egui::Align2::LEFT_CENTER,
                label,
                font.clone(),
                pal.chrome_text_weak,
            );
            p.text(
                rect.right_center() - egui::vec2(10.0, 0.0),
                egui::Align2::RIGHT_CENTER,
                shown,
                font,
                text,
            );
        }
    }
    resp.on_hover_cursor(egui::CursorIcon::ResizeHorizontal)
}

// ---------------------------------------------------------------- rows

/// Width of the label column: 40% of the row, within sane bounds.
fn label_width(ui: &Ui) -> f32 {
    (ui.available_width() * 0.4).clamp(64.0, 120.0)
}

/// A property row: right-aligned label, then the control filling the rest.
pub fn prop_row<R>(ui: &mut Ui, label: &str, add: impl FnOnce(&mut Ui) -> R) -> R {
    let lw = label_width(ui);
    ui.horizontal(|ui| {
        ui.spacing_mut().item_spacing.x = 6.0;
        let pal = UiPalette::of(ui);
        let (rect, resp) = ui.allocate_exact_size(egui::vec2(lw, ROW_H), egui::Sense::hover());
        let font = egui::FontId::proportional(FONT);
        let galley = ui
            .painter()
            .layout_no_wrap(label.to_string(), font, pal.chrome_text_weak);
        let clipped = galley.size().x > rect.width();
        let pos = egui::pos2(
            (rect.right() - galley.size().x).max(rect.left()),
            rect.center().y - galley.size().y / 2.0,
        );
        ui.painter_at(rect)
            .galley(pos, galley, pal.chrome_text_weak);
        if clipped {
            resp.on_hover_text(label);
        }
        add(ui)
    })
    .inner
}

/// Labelled number field in a property row.
pub fn prop_field<N: egui::emath::Numeric>(
    ui: &mut Ui,
    label: &str,
    value: &mut N,
    range: std::ops::RangeInclusive<N>,
    fmt: Fmt,
) -> Response {
    prop_row(ui, label, |ui| field(ui, "", value, range, fmt))
}

/// A checkbox placed in the control column of a property row (Blender puts
/// boolean options there, with their label on the right of the box).
pub fn prop_check(ui: &mut Ui, on: &mut bool, label: &str) -> Response {
    prop_row(ui, "", |ui| check(ui, on, label))
}

/// Blender-style checkbox: rounded box, accent fill when on, label after it.
/// The whole row is clickable.
pub fn check(ui: &mut Ui, on: &mut bool, label: &str) -> Response {
    let pal = UiPalette::of(ui);
    let font = egui::FontId::proportional(FONT);
    let galley = ui
        .painter()
        .layout_no_wrap(label.to_string(), font, pal.chrome_text);
    let box_side = 14.0;
    let w = box_side
        + if label.is_empty() {
            0.0
        } else {
            6.0 + galley.size().x
        };
    let (rect, mut resp) = ui.allocate_exact_size(egui::vec2(w, ROW_H), egui::Sense::click());
    if resp.clicked() {
        *on = !*on;
        resp.mark_changed();
    }
    if ui.is_rect_visible(rect) {
        let enabled = ui.is_enabled();
        let b = egui::Rect::from_center_size(
            egui::pos2(rect.left() + box_side / 2.0, rect.center().y),
            egui::vec2(box_side, box_side),
        );
        let p = ui.painter();
        let fill = if *on {
            if resp.hovered() {
                ACCENT
            } else {
                pal.field_fill
            }
        } else if resp.hovered() && enabled {
            pal.field_hover
        } else {
            pal.field
        };
        let fill = if enabled {
            fill
        } else {
            fill.gamma_multiply(0.5)
        };
        p.rect_filled(b, 4.0, fill);
        if *on {
            let c = b.center();
            p.line(
                vec![
                    c + egui::vec2(-3.5, 0.0),
                    c + egui::vec2(-1.0, 2.8),
                    c + egui::vec2(3.8, -2.8),
                ],
                egui::Stroke::new(1.8, ON_ACCENT),
            );
        }
        if !label.is_empty() {
            let color = if enabled {
                pal.chrome_text
            } else {
                pal.chrome_text_weak
            };
            p.galley(
                egui::pos2(b.right() + 6.0, rect.center().y - galley.size().y / 2.0),
                galley,
                color,
            );
        }
    }
    resp
}

/// One-of-N choice as joined buttons sharing the available width (Blender's
/// expanded enum). Returns `true` on change.
pub fn segmented<T: PartialEq + Copy>(ui: &mut Ui, value: &mut T, options: &[(T, &str)]) -> bool {
    segmented_with_tips(
        ui,
        value,
        &options
            .iter()
            .map(|(v, l)| (*v, *l, ""))
            .collect::<Vec<_>>(),
    )
}

/// [`segmented`] with a tooltip per option (empty string = none).
pub fn segmented_with_tips<T: PartialEq + Copy>(
    ui: &mut Ui,
    value: &mut T,
    options: &[(T, &str, &str)],
) -> bool {
    let mut changed = false;
    let pal = UiPalette::of(ui);
    let n = options.len().max(1);
    // Labels that don't fit their equal-width cells would be cut off: show the
    // choice as a dropdown instead (Blender does the same for long enums).
    let font = egui::FontId::proportional(FONT);
    let widest = options
        .iter()
        .map(|(_, l, _)| {
            ui.painter()
                .layout_no_wrap(l.to_string(), font.clone(), egui::Color32::PLACEHOLDER)
                .size()
                .x
        })
        .fold(0.0f32, f32::max);
    if (widest + 12.0) * n as f32 > ui.available_width() {
        let current = options
            .iter()
            .find(|(v, _, _)| *v == *value)
            .map_or("Custom", |(_, l, _)| *l);
        egui::ComboBox::from_id_salt(ui.id().with(("seg_combo", options.first().map(|o| o.1))))
            .selected_text(current)
            .width(ui.available_width())
            .show_ui(ui, |ui| {
                for (v, l, tip) in options {
                    let mut r = ui.selectable_label(*value == *v, *l);
                    if !tip.is_empty() {
                        r = r.on_hover_text(*tip);
                    }
                    if r.clicked() && *value != *v {
                        *value = *v;
                        changed = true;
                    }
                }
            });
        return changed;
    }
    let (rect, _) = ui.allocate_exact_size(
        egui::vec2(ui.available_width(), ROW_H),
        egui::Sense::hover(),
    );
    let w = rect.width() / n as f32;
    for (i, (v, label, tip)) in options.iter().enumerate() {
        let cell = egui::Rect::from_min_size(
            rect.min + egui::vec2(w * i as f32, 0.0),
            egui::vec2(w, ROW_H),
        );
        let mut r = ui.interact(cell, ui.id().with(("seg", i, *label)), egui::Sense::click());
        let sel = *value == *v;
        let cr = egui::CornerRadius {
            nw: if i == 0 { RADIUS } else { 0 },
            sw: if i == 0 { RADIUS } else { 0 },
            ne: if i + 1 == n { RADIUS } else { 0 },
            se: if i + 1 == n { RADIUS } else { 0 },
        };
        let fill = if sel {
            pal.selected
        } else if r.hovered() && ui.is_enabled() {
            pal.field_hover
        } else {
            pal.field
        };
        ui.painter().rect_filled(cell, cr, fill);
        if sel {
            ui.painter().rect_filled(
                egui::Rect::from_min_max(
                    egui::pos2(cell.left() + 6.0, cell.bottom() - 2.0),
                    egui::pos2(cell.right() - 6.0, cell.bottom()),
                ),
                1.0,
                ACCENT,
            );
        }
        if i > 0 && !sel && *value != options[i - 1].0 {
            ui.painter().vline(
                cell.left(),
                cell.y_range().shrink(4.0),
                egui::Stroke::new(1.0, pal.gap),
            );
        }
        ui.painter_at(cell).text(
            cell.center(),
            egui::Align2::CENTER_CENTER,
            *label,
            egui::FontId::proportional(FONT),
            if sel {
                pal.chrome_text
            } else {
                pal.chrome_text_weak
            },
        );
        if !tip.is_empty() {
            r = r.on_hover_text(*tip);
        }
        if r.clicked() && !sel && ui.is_enabled() {
            *value = *v;
            changed = true;
        }
    }
    changed
}

// ---------------------------------------------------------------- text

/// A single-line text box in the app's style: full row height, 6px side
/// padding, text vertically centred. Use it in place of
/// `egui::TextEdit::singleline` (it returns the same builder).
pub fn text_line(text: &mut dyn egui::TextBuffer) -> egui::TextEdit<'_> {
    egui::TextEdit::singleline(text)
        .margin(egui::Margin::symmetric(6, 3))
        .min_size(egui::vec2(0.0, ROW_H))
        .vertical_align(egui::Align::Center)
}

// ---------------------------------------------------------------- popups

/// The frame every popup / floating menu uses: panel fill, a hairline edge,
/// rounded corners, a soft shadow and even padding.
pub fn popup_frame(ui: &Ui) -> egui::Frame {
    let pal = UiPalette::of(ui);
    egui::Frame::new()
        .fill(pal.panel)
        .stroke(egui::Stroke::new(1.0, pal.field))
        .corner_radius(RADIUS_BOX + 1)
        .inner_margin(egui::Margin::same(8))
        .shadow(egui::epaint::Shadow {
            offset: [0, 4],
            blur: 16,
            spread: 0,
            color: egui::Color32::from_black_alpha(110),
        })
}

// ---------------------------------------------------------------- buttons

/// Look of a [`button`].
#[derive(Clone, Copy, PartialEq, Eq)]
pub enum Btn {
    /// Neutral grey (the common case).
    Normal,
    /// The one primary action of a panel (blue).
    Accent,
    /// Destructive (red).
    Danger,
}

const BTN_FONT: f32 = FONT;
const BTN_PAD_X: f32 = 14.0;

/// A push button: fixed row height, even side padding, centred text, one
/// font — every text button in the app goes through here so they all match.
pub fn button(ui: &mut Ui, label: &str, kind: Btn) -> Response {
    let galley = btn_galley(ui, label);
    // A lone glyph ("+", "✕") is a square; words get a sensible minimum.
    let min_w = if label.chars().count() <= 2 {
        ROW_H
    } else {
        56.0
    };
    let w = (galley.size().x + BTN_PAD_X * 2.0).max(min_w);
    let (rect, resp) = ui.allocate_exact_size(egui::vec2(w, ROW_H), egui::Sense::click());
    paint_button(ui, rect, &resp, galley, kind);
    resp
}

/// A [`button`] that opens a menu below it (same return shape as egui's
/// `Ui::menu_button`).
pub fn menu_button<R>(
    ui: &mut Ui,
    label: &str,
    add: impl FnOnce(&mut Ui) -> R,
) -> egui::InnerResponse<Option<R>> {
    let response = button(ui, label, Btn::Normal);
    let inner = egui::Popup::menu(&response)
        .style(crate::app::blender_menu_style)
        .show(add)
        .map(|r| r.inner);
    egui::InnerResponse::new(inner, response)
}

/// A [`button`] of exactly `width` (for grids of equal buttons).
pub fn button_sized(ui: &mut Ui, label: &str, width: f32, kind: Btn) -> Response {
    let galley = btn_galley(ui, label);
    let (rect, resp) = ui.allocate_exact_size(egui::vec2(width, ROW_H), egui::Sense::click());
    paint_button(ui, rect, &resp, galley, kind);
    resp
}

/// A [`button`] filling the available width (text stays centred).
pub fn button_wide(ui: &mut Ui, label: &str, kind: Btn) -> Response {
    let galley = btn_galley(ui, label);
    let w = ui.available_width().max(galley.size().x + BTN_PAD_X * 2.0);
    let (rect, resp) = ui.allocate_exact_size(egui::vec2(w, ROW_H), egui::Sense::click());
    paint_button(ui, rect, &resp, galley, kind);
    resp
}

/// Full-width neutral button (kept for existing callers).
pub fn wide_button(ui: &mut Ui, label: &str) -> Response {
    button_wide(ui, label, Btn::Normal)
}

fn btn_galley(ui: &Ui, label: &str) -> std::sync::Arc<egui::Galley> {
    ui.painter().layout_no_wrap(
        label.to_string(),
        egui::FontId::proportional(BTN_FONT),
        egui::Color32::PLACEHOLDER,
    )
}

fn paint_button(
    ui: &Ui,
    rect: egui::Rect,
    resp: &Response,
    galley: std::sync::Arc<egui::Galley>,
    kind: Btn,
) {
    if !ui.is_rect_visible(rect) {
        return;
    }
    let pal = UiPalette::of(ui);
    let enabled = ui.is_enabled();
    let hot = enabled && resp.hovered();
    let down = enabled && resp.is_pointer_button_down_on();
    let lift = |c: egui::Color32, by: i16| {
        let f = |v: u8| (v as i16 + by).clamp(0, 255) as u8;
        egui::Color32::from_rgb(f(c.r()), f(c.g()), f(c.b()))
    };
    let (base, text) = match kind {
        Btn::Normal => (pal.field, pal.chrome_text),
        Btn::Accent => (ACCENT, ON_ACCENT),
        Btn::Danger => (egui::Color32::from_rgb(178, 64, 56), egui::Color32::WHITE),
    };
    let fill = if down {
        lift(base, -10)
    } else if hot {
        lift(base, 14)
    } else {
        base
    };
    let (fill, text) = if enabled {
        (fill, text)
    } else {
        (fill.gamma_multiply(0.55), text.gamma_multiply(0.45))
    };
    ui.painter().rect_filled(rect, RADIUS, fill);
    // "…" as a font glyph sits on the baseline and reads low in the box:
    // draw it as three dots on the button's centre line instead.
    if galley.text() == "…" {
        for dx in [-4.0, 0.0, 4.0] {
            ui.painter()
                .circle_filled(rect.center() + egui::vec2(dx, 0.0), 1.3, text);
        }
        return;
    }
    // "✕" isn't in the UI fonts (it showed as a box): draw it.
    if galley.text() == "✕" {
        let c = rect.center();
        let s = egui::Stroke::new(1.4, text);
        ui.painter()
            .line_segment([c + egui::vec2(-4.0, -4.0), c + egui::vec2(4.0, 4.0)], s);
        ui.painter()
            .line_segment([c + egui::vec2(-4.0, 4.0), c + egui::vec2(4.0, -4.0)], s);
        return;
    }
    // Clip long labels to the button rather than spilling over neighbours.
    ui.painter_at(rect.shrink2(egui::vec2(4.0, 0.0))).galley(
        rect.center() - galley.size() / 2.0,
        galley,
        text,
    );
}

// ---------------------------------------------------------------- panels

/// A collapsible section: a title row with a disclosure chevron, body below.
/// Top-level sections are flat, divided by a hairline, with the title in the
/// display face; nested ones are lighter sub-headings. The open state is
/// remembered across sessions (keyed by `id_salt`).
pub fn panel<R>(
    ui: &mut Ui,
    id_salt: &str,
    title: &str,
    default_open: bool,
    add: impl FnOnce(&mut Ui) -> R,
) -> Option<R> {
    let id = ui.make_persistent_id(("pf_panel", id_salt));
    let mut open = ui.data_mut(|d| *d.get_persisted_mut_or(id, default_open));
    let pal = UiPalette::of(ui);
    let mut out = None;
    let depth_id = egui::Id::new("pf_panel_depth");
    let depth = ui.data(|d| d.get_temp::<u32>(depth_id).unwrap_or(0));
    let sub = depth > 0;
    let head_h = if sub { 24.0 } else { 30.0 };

    let (rect, resp) = ui.allocate_exact_size(
        egui::vec2(ui.available_width(), head_h),
        egui::Sense::click(),
    );
    if resp.clicked() {
        open = !open;
        ui.data_mut(|d| d.insert_persisted(id, open));
    }
    if ui.is_rect_visible(rect) {
        let p = ui.painter();
        if !sub {
            p.hline(
                rect.x_range(),
                rect.top(),
                egui::Stroke::new(1.0, pal.card_border),
            );
        }
        if resp.hovered() {
            p.rect_filled(
                rect.shrink2(egui::vec2(0.0, 2.0)),
                RADIUS,
                pal.panel_header_hover,
            );
        }
        // Chevron: › closed, ⌄ open.
        let c = egui::pos2(rect.left() + 9.0, rect.center().y);
        let col = if resp.hovered() {
            pal.chrome_text
        } else {
            pal.chrome_text_weak
        };
        let pts = if open {
            vec![
                c + egui::vec2(-3.5, -1.5),
                c + egui::vec2(0.0, 2.0),
                c + egui::vec2(3.5, -1.5),
            ]
        } else {
            vec![
                c + egui::vec2(-1.5, -3.5),
                c + egui::vec2(2.0, 0.0),
                c + egui::vec2(-1.5, 3.5),
            ]
        };
        p.add(egui::Shape::line(pts, egui::Stroke::new(1.4, col)));
        let (font, color) = if sub {
            (egui::FontId::proportional(FONT), pal.chrome_text_weak)
        } else {
            (display_font(12.5), pal.chrome_text)
        };
        p.text(
            rect.left_center() + egui::vec2(20.0, 0.0),
            egui::Align2::LEFT_CENTER,
            title,
            font,
            color,
        );
    }
    if open {
        egui::Frame::new()
            .inner_margin(egui::Margin {
                left: if sub { 6 } else { 4 },
                right: 4,
                top: 2,
                bottom: if sub { 6 } else { 12 },
            })
            .show(ui, |ui| {
                ui.set_width(ui.available_width());
                ui.spacing_mut().item_spacing.y = 5.0;
                ui.data_mut(|d| d.insert_temp(depth_id, depth + 1));
                out = Some(add(ui));
                ui.data_mut(|d| d.insert_temp(depth_id, depth));
            });
    }
    out
}

/// Dim helper line under a control or at the top of a panel.
pub fn hint(ui: &mut Ui, text: &str) {
    let pal = UiPalette::of(ui);
    ui.add(egui::Label::new(
        egui::RichText::new(text)
            .size(11.5)
            .color(pal.chrome_text_weak),
    ));
}

/// Centered "nothing here yet" message with a hint on what to do next.
pub fn empty_state(ui: &mut Ui, title: &str, hint: &str) {
    let pal = UiPalette::of(ui);
    ui.add_space(16.0);
    ui.vertical_centered(|ui| {
        ui.label(egui::RichText::new(title).size(13.0).color(pal.chrome_text));
        ui.add_space(2.0);
        ui.label(
            egui::RichText::new(hint)
                .size(11.5)
                .color(pal.chrome_text_weak),
        );
    });
    ui.add_space(12.0);
}

// ---------------------------------------------------------------- header bits

/// A header dropdown (`Label ▾`) that opens a popover panel under itself.
/// Clicks inside the popover keep it open; clicking elsewhere closes it.
pub fn popover<R>(
    ui: &mut Ui,
    label: &str,
    tip: &str,
    width: f32,
    add: impl FnOnce(&mut Ui) -> R,
) -> Response {
    let resp = header_button(ui, &format!("{label}  ⏷"), false).on_hover_text(tip);
    egui::Popup::from_toggle_button_response(&resp)
        .close_behavior(egui::PopupCloseBehavior::CloseOnClickOutside)
        .width(width)
        .gap(4.0)
        .show(|ui| {
            ui.set_width(width);
            add(ui)
        });
    resp
}

/// A flat header button (hover shows a background; `on` keeps it lit).
pub fn header_button(ui: &mut Ui, label: &str, on: bool) -> Response {
    let pal = UiPalette::of(ui);
    let font = egui::FontId::proportional(FONT);
    let galley = ui
        .painter()
        .layout_no_wrap(label.to_string(), font, pal.chrome_text);
    let size = egui::vec2(galley.size().x + 24.0, ROW_H);
    let (rect, resp) = ui.allocate_exact_size(size, egui::Sense::click());
    if ui.is_rect_visible(rect) {
        let open = egui::Popup::is_id_open(ui.ctx(), egui::Popup::default_response_id(&resp));
        // Blender's workspace tabs and header popovers: lighter grey when
        // active or open, a faint highlight on hover, never the accent.
        let fill = if on || open {
            pal.selected
        } else if resp.hovered() {
            pal.field
        } else {
            egui::Color32::TRANSPARENT
        };
        ui.painter().rect_filled(rect, RADIUS, fill);
        let color = if on || open || resp.hovered() {
            pal.chrome_text
        } else {
            pal.chrome_text_weak
        };
        ui.painter()
            .galley(rect.center() - galley.size() / 2.0, galley, color);
    }
    resp
}

// ---------------------------------------------------------------- color

/// A compact HSV picker that always fits its column: a saturation × value
/// square, a hue bar and an alpha field. Returns `true` on change.
pub fn hsv_picker(ui: &mut Ui, color: &mut [u8; 4]) -> bool {
    use egui::ecolor::Hsva;
    let id = ui.id().with("pf_hsv");
    // Keep the hue/saturation the user chose even where the RGB value can't
    // carry them (greys, black).
    let cached: Option<([u8; 4], [f32; 4])> = ui.data(|d| d.get_temp(id));
    let mut hsva = match cached {
        Some((c, [h, s, v, a])) if c == *color => Hsva::new(h, s, v, a),
        _ => Hsva::from_srgba_unmultiplied(*color),
    };
    let before = hsva;
    let w = ui.available_width().max(60.0);

    // Saturation (x) × value (y) square.
    let sv_h = (w * 0.66).clamp(110.0, 210.0);
    let (sv, sv_resp) = ui.allocate_exact_size(egui::vec2(w, sv_h), egui::Sense::click_and_drag());
    if sv_resp.is_pointer_button_down_on() {
        if let Some(p) = sv_resp.interact_pointer_pos() {
            hsva.s = ((p.x - sv.left()) / sv.width()).clamp(0.0, 1.0);
            hsva.v = (1.0 - (p.y - sv.top()) / sv.height()).clamp(0.0, 1.0);
        }
    }
    if ui.is_rect_visible(sv) {
        const N: usize = 24;
        let mut mesh = egui::Mesh::default();
        for j in 0..=N {
            for i in 0..=N {
                let (s, v) = (i as f32 / N as f32, 1.0 - j as f32 / N as f32);
                let pos = egui::pos2(
                    sv.left() + sv.width() * i as f32 / N as f32,
                    sv.top() + sv.height() * j as f32 / N as f32,
                );
                mesh.colored_vertex(pos, egui::Color32::from(Hsva::new(hsva.h, s, v, 1.0)));
            }
        }
        let row = (N + 1) as u32;
        for j in 0..N as u32 {
            for i in 0..N as u32 {
                let a = j * row + i;
                mesh.add_triangle(a, a + 1, a + row);
                mesh.add_triangle(a + 1, a + row + 1, a + row);
            }
        }
        ui.painter().add(egui::Shape::mesh(mesh));
        let m = egui::pos2(
            sv.left() + sv.width() * hsva.s,
            sv.top() + sv.height() * (1.0 - hsva.v),
        );
        let ring = if hsva.v > 0.5 {
            egui::Color32::BLACK
        } else {
            egui::Color32::WHITE
        };
        ui.painter()
            .circle_stroke(m, 5.0, egui::Stroke::new(1.5, ring));
    }
    ui.add_space(4.0);

    // Hue bar.
    let (hue, hue_resp) =
        ui.allocate_exact_size(egui::vec2(w, 14.0), egui::Sense::click_and_drag());
    if hue_resp.is_pointer_button_down_on() {
        if let Some(p) = hue_resp.interact_pointer_pos() {
            hsva.h = ((p.x - hue.left()) / hue.width()).clamp(0.0, 1.0);
        }
    }
    if ui.is_rect_visible(hue) {
        const N: usize = 36;
        let mut mesh = egui::Mesh::default();
        for i in 0..=N {
            let t = i as f32 / N as f32;
            let c = egui::Color32::from(Hsva::new(t, 1.0, 1.0, 1.0));
            let x = hue.left() + hue.width() * t;
            mesh.colored_vertex(egui::pos2(x, hue.top()), c);
            mesh.colored_vertex(egui::pos2(x, hue.bottom()), c);
        }
        for i in 0..N as u32 {
            let a = i * 2;
            mesh.add_triangle(a, a + 1, a + 2);
            mesh.add_triangle(a + 1, a + 3, a + 2);
        }
        ui.painter().add(egui::Shape::mesh(mesh));
        let x = hue.left() + hue.width() * hsva.h;
        let marker = egui::Rect::from_center_size(
            egui::pos2(x, hue.center().y),
            egui::vec2(4.0, hue.height() + 4.0),
        );
        ui.painter().rect_filled(marker, 1.0, egui::Color32::WHITE);
        ui.painter().rect_stroke(
            marker,
            1.0,
            egui::Stroke::new(1.0, egui::Color32::BLACK),
            egui::StrokeKind::Outside,
        );
    }
    ui.add_space(4.0);
    let mut a = hsva.a;
    if field(ui, "Alpha", &mut a, 0.0..=1.0, Fmt::pct()).changed() {
        hsva.a = a;
    }

    let changed = hsva != before;
    if changed {
        *color = hsva.to_srgba_unmultiplied();
    }
    ui.data_mut(|d| d.insert_temp(id, (*color, [hsva.h, hsva.s, hsva.v, hsva.a])));
    changed
}

/// Clickable color swatch with a border; the hover text shows its hex value.
pub fn color_swatch(ui: &mut Ui, color: [u8; 4], size: f32, selected: bool) -> Response {
    let (rect, resp) = ui.allocate_exact_size(egui::vec2(size, size), egui::Sense::click());
    paint_swatch(ui, rect, color, selected, resp.hovered());
    resp.on_hover_text(hex_of(color))
}

/// Paints a swatch into `rect` (checker under translucent colors).
pub fn paint_swatch(ui: &Ui, rect: egui::Rect, color: [u8; 4], selected: bool, hovered: bool) {
    if !ui.is_rect_visible(rect) {
        return;
    }
    let pal = UiPalette::of(ui);
    let radius = egui::CornerRadius::same(3);
    if color[3] < 255 {
        let half = rect.width() / 2.0;
        ui.painter().rect_filled(rect, radius, pal.checker_a);
        ui.painter().rect_filled(
            egui::Rect::from_min_size(rect.min, egui::vec2(half, rect.height() / 2.0)),
            0.0,
            pal.checker_b,
        );
        ui.painter().rect_filled(
            egui::Rect::from_min_size(
                rect.min + egui::vec2(half, rect.height() / 2.0),
                egui::vec2(half, rect.height() / 2.0),
            ),
            0.0,
            pal.checker_b,
        );
    }
    ui.painter().rect_filled(
        rect,
        radius,
        egui::Color32::from_rgba_unmultiplied(color[0], color[1], color[2], color[3]),
    );
    let stroke = if selected {
        egui::Stroke::new(2.0, egui::Color32::WHITE)
    } else if hovered {
        egui::Stroke::new(1.5, pal.chrome_text)
    } else {
        egui::Stroke::new(1.0, pal.gap)
    };
    ui.painter()
        .rect_stroke(rect, radius, stroke, egui::StrokeKind::Inside);
    if selected {
        ui.painter().rect_stroke(
            rect.expand(1.0),
            radius,
            egui::Stroke::new(1.0, ACCENT_DIM),
            egui::StrokeKind::Outside,
        );
    }
}

/// `#RRGGBB` (plus alpha when not opaque).
pub fn hex_of(c: [u8; 4]) -> String {
    if c[3] == 255 {
        format!("#{:02X}{:02X}{:02X}", c[0], c[1], c[2])
    } else {
        format!("#{:02X}{:02X}{:02X}{:02X}", c[0], c[1], c[2], c[3])
    }
}

/// Parses `#RGB`, `#RRGGBB` or `#RRGGBBAA` (with or without `#`).
pub fn parse_hex(s: &str) -> Option<[u8; 4]> {
    let h = s.trim().trim_start_matches('#');
    let byte = |i: usize| u8::from_str_radix(h.get(i..i + 2)?, 16).ok();
    match h.len() {
        3 => {
            let n = |i: usize| {
                u8::from_str_radix(h.get(i..i + 1)?, 16)
                    .ok()
                    .map(|v| v * 17)
            };
            Some([n(0)?, n(1)?, n(2)?, 255])
        }
        6 => Some([byte(0)?, byte(2)?, byte(4)?, 255]),
        8 => Some([byte(0)?, byte(2)?, byte(4)?, byte(6)?]),
        _ => None,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn hex_round_trips() {
        assert_eq!(parse_hex("#1a2B3c"), Some([0x1a, 0x2b, 0x3c, 255]));
        assert_eq!(parse_hex("fff"), Some([255, 255, 255, 255]));
        assert_eq!(parse_hex("#00000080"), Some([0, 0, 0, 0x80]));
        assert_eq!(parse_hex("#12345"), None);
        assert_eq!(parse_hex("zzzzzz"), None);
        assert_eq!(hex_of([0x1a, 0x2b, 0x3c, 255]), "#1A2B3C");
        assert_eq!(hex_of([0, 0, 0, 0x80]), "#00000080");
    }

    #[test]
    fn field_formats_and_parses() {
        let pct = Fmt::pct();
        assert_eq!(pct.show(0.5), "50%");
        assert_eq!(pct.parse("75%"), Some(0.75));
        assert_eq!(pct.parse(" 20 "), Some(0.2));
        let px = Fmt::px();
        assert_eq!(px.show(24.0), "24 px");
        assert_eq!(px.parse("48 px"), Some(48.0));
        assert_eq!(px.parse("abc"), None);
        assert_eq!(Fmt::deg().parse("90°"), Some(90.0));
        assert_eq!(Fmt::num(2).edit_text(0.5), "0.5");
        assert_eq!(Fmt::num(0).edit_text(3.0), "3");
    }

    #[test]
    fn field_norm_round_trips() {
        let lin = Fmt::num(2);
        assert!((lin.denormalize(lin.normalize(0.3, 0.0, 1.0), 0.0, 1.0) - 0.3).abs() < 1e-9);
        let log = Fmt::px().log();
        let n = log.normalize(30.0, 1.0, 300.0);
        assert!(n > 0.5, "log mapping gives small values more travel");
        assert!((log.denormalize(n, 1.0, 300.0) - 30.0).abs() < 1e-6);
        assert_eq!(lin.normalize(5.0, 0.0, 1.0), 1.0);
        assert_eq!(lin.normalize(-1.0, 0.0, 1.0), 0.0);
    }
}
