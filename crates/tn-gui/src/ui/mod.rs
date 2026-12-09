//! Drawing with egui. Everything here reads [`App`] and calls its methods; no logic of its own.

mod dialogs;
mod panels;
pub mod widgets;

use crate::app::App;
use crate::config::ThemeChoice;
use egui::{CentralPanel, Context, FontId, Key, Modifiers, Panel, TextStyle, ThemePreference};

/// The window: the app plus the little state that only drawing needs.
pub struct Gui {
    pub app: App,
    applied_theme: Option<ThemeChoice>,
    styled: bool,
    /// tests move the clock themselves with `app.tick(t)`; the window uses egui's time
    pub manual_clock: bool,
}

impl Gui {
    pub fn new(app: App) -> Gui {
        Gui { app, applied_theme: None, styled: false, manual_clock: false }
    }

    fn prepare(&mut self, ctx: &Context) {
        if !self.styled {
            self.styled = true;
            setup_style(ctx);
            let c = ctx.clone();
            self.app.set_waker(std::sync::Arc::new(move || c.request_repaint()));
        }
        if self.applied_theme != Some(self.app.config.theme) {
            self.applied_theme = Some(self.app.config.theme);
            ctx.set_theme(match self.app.config.theme {
                ThemeChoice::System => ThemePreference::System,
                ThemeChoice::Light => ThemePreference::Light,
                ThemeChoice::Dark => ThemePreference::Dark,
            });
        }
    }

    /// Advance the app's clock from egui's (called once per frame before drawing).
    pub fn advance(&mut self, ctx: &Context) {
        if !self.manual_clock {
            self.app.tick(ctx.input(|i| i.time));
        }
        if self.app.queue.has_active() || self.app.is_calibrating() || self.app.notice.is_some() || !self.app.devices_known {
            ctx.request_repaint_after(std::time::Duration::from_millis(100));
        }
    }

    fn handle_drops(&mut self, ctx: &Context) {
        let (hovering, dropped) = ctx.input(|i| (!i.raw.hovered_files.is_empty(), i.raw.dropped_files.iter().map(|f| f.path().to_path_buf()).filter(|p| !p.as_os_str().is_empty()).collect::<Vec<_>>()));
        self.app.hovering_files = hovering;
        if !dropped.is_empty() {
            self.app.add_paths(&dropped);
        }
    }

    fn keyboard(&mut self, ctx: &Context) {
        if self.app.dialog != crate::app::Dialog::None {
            return;
        }
        let (del, all, esc) = ctx.input_mut(|i| (i.consume_key(Modifiers::NONE, Key::Delete), i.consume_key(Modifiers::COMMAND, Key::A), i.consume_key(Modifiers::NONE, Key::Escape)));
        if del && self.app.can_remove() {
            self.app.remove_selected();
        }
        if all {
            self.app.select_all();
        }
        if esc {
            self.app.clear_selection();
        }
    }

    /// Draw the whole window into `ui` (the root ui of the viewport).
    pub fn draw(&mut self, ui: &mut egui::Ui) {
        let ctx = ui.ctx().clone();
        self.prepare(&ctx);
        self.advance(&ctx);
        self.handle_drops(&ctx);
        self.keyboard(&ctx);

        Panel::top("toolbar").show(ui, |ui| panels::toolbar(&mut self.app, ui));
        Panel::bottom("status").show(ui, |ui| panels::status_bar(&mut self.app, ui));
        Panel::right("device").resizable(false).exact_size(290.0).show(ui, |ui| panels::device_panel(&mut self.app, ui));
        if !self.app.queue.jobs.is_empty() {
            let max = (ui.available_height() * 0.6).max(150.0);
            Panel::bottom("jobs").resizable(true).default_size(210.0).size_range(120.0..=max).show(ui, |ui| panels::jobs_panel(&mut self.app, ui));
        }
        CentralPanel::default().show(ui, |ui| {
            panels::output_row(&mut self.app, ui);
            ui.add_space(4.0);
            panels::file_list(&mut self.app, ui);
        });
        dialogs::show(&mut self.app, &ctx);
    }
}

impl eframe::App for Gui {
    fn ui(&mut self, ui: &mut egui::Ui, _frame: &mut eframe::Frame) {
        self.draw(ui);
    }

    fn on_exit(&mut self) {
        self.app.shutdown();
    }
}

/// Text sizes and spacing for both themes: a little larger and airier than egui's defaults.
pub fn setup_style(ctx: &Context) {
    ctx.all_styles_mut(|style| {
        style.text_styles.insert(TextStyle::Body, FontId::proportional(14.5));
        style.text_styles.insert(TextStyle::Button, FontId::proportional(14.5));
        style.text_styles.insert(TextStyle::Heading, FontId::proportional(20.0));
        style.text_styles.insert(TextStyle::Small, FontId::proportional(12.0));
        style.text_styles.insert(TextStyle::Monospace, FontId::monospace(13.0));
        style.spacing.item_spacing = egui::vec2(8.0, 6.0);
        style.spacing.button_padding = egui::vec2(10.0, 5.0);
        style.spacing.interact_size.y = 26.0;
        style.spacing.combo_width = 120.0;
        // scroll bars that are always there and take their own space, as people expect
        style.spacing.scroll = egui::style::ScrollStyle::solid();
    });
}
