//! Small custom widgets: painted icons, the big toolbar button, the time-split bar, the
//! speed chart. Icons are drawn with lines, so they look the same on every system and need
//! no icon font.

use crate::estimate::Split;
use egui::{pos2, vec2, Color32, CornerRadius, Painter, Pos2, Rect, Response, Role, Sense, Stroke, StrokeKind, Ui, Vec2, WidgetInfo};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Icon {
    AddFiles,
    AddFolder,
    Compress,
    Extract,
    Remove,
    Settings,
    About,
    Drop,
    Test,
    Info,
    Back,
    Forward,
    Up,
    Refresh,
    Folder,
    File,
    Archive,
    Link,
    Drive,
    Places,
}

/// Colours of the app that do not come from the egui theme.
pub struct Palette {
    pub accent: Color32,
    pub good: Color32,
    pub bad: Color32,
    pub warn: Color32,
    /// time-split segments: model, coder, reading and writing
    pub split: [Color32; 3],
}

pub fn palette(dark: bool) -> Palette {
    if dark {
        Palette {
            accent: Color32::from_rgb(96, 165, 250),
            good: Color32::from_rgb(74, 222, 128),
            bad: Color32::from_rgb(248, 113, 113),
            warn: Color32::from_rgb(251, 191, 36),
            split: [Color32::from_rgb(96, 165, 250), Color32::from_rgb(251, 191, 36), Color32::from_rgb(148, 163, 184)],
        }
    } else {
        Palette {
            accent: Color32::from_rgb(29, 78, 216),
            good: Color32::from_rgb(21, 128, 61),
            bad: Color32::from_rgb(185, 28, 28),
            warn: Color32::from_rgb(161, 98, 7),
            split: [Color32::from_rgb(37, 99, 235), Color32::from_rgb(217, 119, 6), Color32::from_rgb(100, 116, 139)],
        }
    }
}

pub fn pal(ui: &Ui) -> Palette {
    palette(ui.visuals().dark_mode)
}

/// Paint `icon` into `rect` (square) with line strokes of `color`.
pub fn paint_icon(p: &Painter, rect: Rect, icon: Icon, color: Color32) {
    let s = rect.width().min(rect.height());
    let o = rect.center() - vec2(s, s) * 0.5;
    let at = |x: f32, y: f32| -> Pos2 { pos2(o.x + x * s, o.y + y * s) };
    let st = Stroke::new((s / 13.0).max(1.5), color);
    let line = |a: (f32, f32), b: (f32, f32)| {
        p.line_segment([at(a.0, a.1), at(b.0, b.1)], st);
    };
    let path = |pts: &[(f32, f32)]| {
        p.line(pts.iter().map(|&(x, y)| at(x, y)).collect(), st);
    };
    let plus = |cx: f32, cy: f32, r: f32| {
        line((cx - r, cy), (cx + r, cy));
        line((cx, cy - r), (cx, cy + r));
    };
    match icon {
        Icon::AddFiles => {
            // a page with a folded corner, and a plus
            path(&[(0.62, 0.08), (0.22, 0.08), (0.22, 0.92), (0.78, 0.92), (0.78, 0.26), (0.62, 0.08)]);
            path(&[(0.62, 0.08), (0.62, 0.26), (0.78, 0.26)]);
            plus(0.5, 0.58, 0.15);
        }
        Icon::AddFolder => {
            path(&[(0.08, 0.84), (0.08, 0.18), (0.38, 0.18), (0.48, 0.30), (0.92, 0.30), (0.92, 0.84), (0.08, 0.84)]);
            plus(0.5, 0.58, 0.14);
        }
        Icon::Compress => {
            // an arrow pressing down into a tray
            line((0.5, 0.06), (0.5, 0.58));
            path(&[(0.30, 0.38), (0.5, 0.60), (0.70, 0.38)]);
            path(&[(0.12, 0.56), (0.12, 0.92), (0.88, 0.92), (0.88, 0.56)]);
        }
        Icon::Extract => {
            // an arrow rising out of a tray
            line((0.5, 0.64), (0.5, 0.10));
            path(&[(0.30, 0.30), (0.5, 0.08), (0.70, 0.30)]);
            path(&[(0.12, 0.56), (0.12, 0.92), (0.88, 0.92), (0.88, 0.56)]);
        }
        Icon::Remove => {
            // a bin
            line((0.14, 0.24), (0.86, 0.24));
            path(&[(0.38, 0.24), (0.38, 0.10), (0.62, 0.10), (0.62, 0.24)]);
            path(&[(0.22, 0.24), (0.28, 0.92), (0.72, 0.92), (0.78, 0.24)]);
            line((0.42, 0.40), (0.42, 0.76));
            line((0.58, 0.40), (0.58, 0.76));
        }
        Icon::Settings => {
            // a cog: ring, hub and eight teeth
            p.circle_stroke(at(0.5, 0.5), 0.27 * s, st);
            p.circle_stroke(at(0.5, 0.5), 0.09 * s, st);
            for k in 0..8 {
                let a = k as f32 * std::f32::consts::TAU / 8.0;
                let (c, sn) = (a.cos(), a.sin());
                line((0.5 + 0.27 * c, 0.5 + 0.27 * sn), (0.5 + 0.42 * c, 0.5 + 0.42 * sn));
            }
        }
        Icon::About => {
            p.circle_stroke(at(0.5, 0.5), 0.40 * s, st);
            line((0.5, 0.44), (0.5, 0.72));
            p.circle_filled(at(0.5, 0.29), 0.055 * s, color);
        }
        Icon::Test => {
            // a magnifier over a tick
            p.circle_stroke(at(0.42, 0.42), 0.28 * s, st);
            line((0.62, 0.62), (0.90, 0.90));
            path(&[(0.28, 0.43), (0.39, 0.54), (0.57, 0.32)]);
        }
        Icon::Info => {
            path(&[(0.22, 0.08), (0.78, 0.08), (0.78, 0.92), (0.22, 0.92), (0.22, 0.08)]);
            line((0.5, 0.44), (0.5, 0.76));
            p.circle_filled(at(0.5, 0.28), 0.05 * s, color);
        }
        Icon::Back | Icon::Forward | Icon::Up => {
            let pts: [(f32, f32); 3] = match icon {
                Icon::Back => [(0.55, 0.22), (0.27, 0.5), (0.55, 0.78)],
                Icon::Forward => [(0.45, 0.22), (0.73, 0.5), (0.45, 0.78)],
                _ => [(0.22, 0.55), (0.5, 0.27), (0.78, 0.55)],
            };
            path(&pts);
            match icon {
                Icon::Back => line((0.29, 0.5), (0.80, 0.5)),
                Icon::Forward => line((0.20, 0.5), (0.71, 0.5)),
                _ => line((0.5, 0.29), (0.5, 0.82)),
            }
        }
        Icon::Refresh => {
            let c = at(0.5, 0.5);
            let r = 0.30 * s;
            let pts: Vec<Pos2> = (0..=20).map(|k| {
                let a = -0.3 + k as f32 * 5.2 / 20.0;
                pos2(c.x + r * a.cos(), c.y + r * a.sin())
            }).collect();
            let end = *pts.first().unwrap();
            p.line(pts, st);
            p.line(vec![end + vec2(-0.16 * s, -0.02 * s), end, end + vec2(0.02 * s, -0.17 * s)], st);
        }
        Icon::Folder => {
            p.add(egui::Shape::convex_polygon(vec![at(0.06, 0.86), at(0.06, 0.16), at(0.40, 0.16), at(0.50, 0.28), at(0.94, 0.28), at(0.94, 0.86)], color.gamma_multiply(0.35), st));
        }
        Icon::File => {
            path(&[(0.62, 0.06), (0.20, 0.06), (0.20, 0.94), (0.80, 0.94), (0.80, 0.24), (0.62, 0.06)]);
            path(&[(0.62, 0.06), (0.62, 0.24), (0.80, 0.24)]);
        }
        Icon::Archive => {
            // a box with a band: a file that holds files
            p.add(egui::Shape::convex_polygon(vec![at(0.10, 0.20), at(0.90, 0.20), at(0.90, 0.88), at(0.10, 0.88)], color.gamma_multiply(0.22), st));
            line((0.10, 0.40), (0.90, 0.40));
            line((0.5, 0.20), (0.5, 0.60));
            path(&[(0.40, 0.52), (0.40, 0.64), (0.60, 0.64), (0.60, 0.52)]);
        }
        Icon::Link => {
            path(&[(0.62, 0.06), (0.20, 0.06), (0.20, 0.94), (0.80, 0.94), (0.80, 0.24), (0.62, 0.06)]);
            path(&[(0.36, 0.76), (0.36, 0.52), (0.62, 0.52)]);
            path(&[(0.52, 0.42), (0.62, 0.52), (0.52, 0.62)]);
        }
        Icon::Drive => {
            path(&[(0.08, 0.34), (0.92, 0.34), (0.92, 0.74), (0.08, 0.74), (0.08, 0.34)]);
            p.circle_filled(at(0.78, 0.54), 0.05 * s, color);
            line((0.18, 0.54), (0.50, 0.54));
        }
        Icon::Places => {
            // a house
            path(&[(0.10, 0.50), (0.5, 0.14), (0.90, 0.50)]);
            path(&[(0.22, 0.40), (0.22, 0.88), (0.78, 0.88), (0.78, 0.40)]);
            path(&[(0.42, 0.88), (0.42, 0.62), (0.58, 0.62), (0.58, 0.88)]);
        }
        Icon::Drop => {
            // a tray with an arrow dropping in, wider than the toolbar icon
            line((0.5, 0.04), (0.5, 0.52));
            path(&[(0.32, 0.34), (0.5, 0.54), (0.68, 0.34)]);
            path(&[(0.06, 0.50), (0.06, 0.94), (0.94, 0.94), (0.94, 0.50)]);
        }
    }
}

pub const TOOL_SIZE: Vec2 = vec2(74.0, 56.0);

/// A large toolbar button: icon above, label below.
pub fn tool_button(ui: &mut Ui, icon: Icon, label: &str, enabled: bool, primary: bool) -> Response {
    let (rect, resp) = ui.allocate_exact_size(TOOL_SIZE, if enabled { Sense::click() } else { Sense::hover() });
    resp.widget_info(|| WidgetInfo::labeled(Role::Button, enabled, label));
    if ui.is_rect_visible(rect) {
        let v = ui.visuals();
        let palette = palette(v.dark_mode);
        let (bg, fg) = if !enabled {
            (Color32::TRANSPARENT, v.weak_text_color())
        } else if resp.is_pointer_button_down_on() {
            (v.widgets.active.weak_bg_fill, v.strong_text_color())
        } else if resp.hovered() || resp.has_focus() {
            (v.widgets.hovered.weak_bg_fill, v.strong_text_color())
        } else {
            (Color32::TRANSPARENT, v.text_color())
        };
        let p = ui.painter();
        p.rect_filled(rect, CornerRadius::same(8), bg);
        if resp.has_focus() {
            p.rect_stroke(rect, CornerRadius::same(8), v.selection.stroke, StrokeKind::Inside);
        }
        let icon_rect = Rect::from_center_size(pos2(rect.center().x, rect.top() + 21.0), vec2(24.0, 24.0));
        let icon_color = if enabled && primary { palette.accent } else { fg };
        paint_icon(p, icon_rect, icon, icon_color);
        p.text(pos2(rect.center().x, rect.bottom() - 11.0), egui::Align2::CENTER_CENTER, label, egui::FontId::proportional(13.0), fg);
    }
    resp
}

/// The bar that shows where the working time goes. Returns the rects of the three segments
/// (for tooltips).
pub fn split_bar(ui: &mut Ui, split: Option<Split>, height: f32) -> Response {
    let width = ui.available_width();
    let (rect, resp) = ui.allocate_exact_size(vec2(width, height), Sense::hover());
    if ui.is_rect_visible(rect) {
        let v = ui.visuals();
        let colors = palette(v.dark_mode).split;
        let p = ui.painter();
        let r = CornerRadius::same((height / 2.0) as u8);
        p.rect_filled(rect, r, v.extreme_bg_color);
        if let Some(s) = split {
            let parts = [s.model, s.coder, s.host];
            let mut x = rect.left();
            for (i, share) in parts.iter().enumerate() {
                let w = rect.width() * share.clamp(0.0, 1.0);
                if w < 0.5 {
                    continue;
                }
                let seg = Rect::from_min_max(pos2(x, rect.top()), pos2((x + w).min(rect.right()), rect.bottom()));
                // round only the outer ends of the bar
                let first = x <= rect.left() + 0.5;
                let last = x + w >= rect.right() - 0.5;
                let rr = (height / 2.0) as u8;
                let cr = CornerRadius { nw: if first { rr } else { 0 }, sw: if first { rr } else { 0 }, ne: if last { rr } else { 0 }, se: if last { rr } else { 0 } };
                p.rect_filled(seg, cr, colors[i]);
                x += w;
            }
        }
        p.rect_stroke(rect, r, Stroke::new(1.0, v.widgets.noninteractive.bg_stroke.color), StrokeKind::Inside);
    }
    resp
}

/// One legend line of the split bar: a colour swatch, a name, a percentage on the right.
pub fn legend_row(ui: &mut Ui, color: Color32, name: &str, value: &str) {
    ui.horizontal(|ui| {
        let (r, _) = ui.allocate_exact_size(vec2(10.0, 10.0), Sense::hover());
        ui.painter().rect_filled(r, CornerRadius::same(2), color);
        ui.label(name);
        ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
            ui.label(value);
        });
    });
}

/// A small line chart of recent speed. `points`: oldest first.
pub fn sparkline(ui: &mut Ui, points: &[f32], height: f32) -> Response {
    let width = ui.available_width();
    let (rect, resp) = ui.allocate_exact_size(vec2(width, height), Sense::hover());
    if ui.is_rect_visible(rect) {
        let v = ui.visuals();
        let accent = palette(v.dark_mode).accent;
        let p = ui.painter();
        p.rect_filled(rect, CornerRadius::same(4), v.extreme_bg_color);
        p.rect_stroke(rect, CornerRadius::same(4), Stroke::new(1.0, v.widgets.noninteractive.bg_stroke.color), StrokeKind::Inside);
        let inner = rect.shrink2(vec2(4.0, 5.0));
        let max = points.iter().copied().fold(0.0f32, f32::max);
        if points.len() >= 2 && max > 0.0 {
            // the newest point sits at the right edge; a full chart spans the whole width
            let n = crate::estimate::SPARK_POINTS.max(points.len());
            let step = inner.width() / (n - 1) as f32;
            let x0 = inner.right() - step * (points.len() - 1) as f32;
            let pts: Vec<Pos2> = points.iter().enumerate().map(|(i, &y)| pos2(x0 + step * i as f32, inner.bottom() - inner.height() * (y / (max * 1.1)).clamp(0.0, 1.0))).collect();
            // soft fill under the line
            let fill = accent.gamma_multiply(0.18);
            for w in pts.windows(2) {
                p.add(egui::Shape::convex_polygon(vec![w[0], w[1], pos2(w[1].x, inner.bottom()), pos2(w[0].x, inner.bottom())], fill, Stroke::NONE));
            }
            p.line(pts.clone(), Stroke::new(1.8, accent));
            if let Some(last) = pts.last() {
                p.circle_filled(*last, 2.6, accent);
            }
        } else {
            p.text(rect.center(), egui::Align2::CENTER_CENTER, "no activity", egui::FontId::proportional(12.0), v.weak_text_color());
        }
    }
    resp
}

/// A pill with a short word ("Done", "Failed").
pub fn chip(ui: &mut Ui, text: &str, color: Color32) {
    let galley = ui.painter().layout_no_wrap(text.to_string(), egui::FontId::proportional(12.5), color);
    let size = galley.size() + vec2(16.0, 6.0);
    let (rect, _) = ui.allocate_exact_size(size, Sense::hover());
    let p = ui.painter();
    p.rect_filled(rect, CornerRadius::same((size.y / 2.0) as u8), color.gamma_multiply(0.14));
    p.rect_stroke(rect, CornerRadius::same((size.y / 2.0) as u8), Stroke::new(1.0, color.gamma_multiply(0.6)), StrokeKind::Inside);
    p.galley(rect.center() - galley.size() / 2.0, galley, color);
}

/// A small square button with an icon (the navigation bar).
pub fn icon_button(ui: &mut Ui, icon: Icon, tip: &str, enabled: bool) -> Response {
    let size = vec2(30.0, 28.0);
    let (rect, resp) = ui.allocate_exact_size(size, if enabled { Sense::click() } else { Sense::hover() });
    resp.widget_info(|| WidgetInfo::labeled(Role::Button, enabled, tip));
    if ui.is_rect_visible(rect) {
        let v = ui.visuals();
        let (bg, fg) = if !enabled {
            (Color32::TRANSPARENT, v.weak_text_color().gamma_multiply(0.6))
        } else if resp.is_pointer_button_down_on() {
            (v.widgets.active.weak_bg_fill, v.strong_text_color())
        } else if resp.hovered() || resp.has_focus() {
            (v.widgets.hovered.weak_bg_fill, v.strong_text_color())
        } else {
            (Color32::TRANSPARENT, v.text_color())
        };
        ui.painter().rect_filled(rect, CornerRadius::same(5), bg);
        paint_icon(ui.painter(), Rect::from_center_size(rect.center(), vec2(18.0, 18.0)), icon, fg);
    }
    resp.on_hover_text(tip)
}
