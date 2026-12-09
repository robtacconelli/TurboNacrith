//! Drawing with egui. Everything here reads [`App`] and calls its methods; no logic of its own.

mod dialogs;
mod panels;
pub mod widgets;

use crate::app::{App, Dialog};
use crate::browse::SortKey;
use crate::config::ThemeChoice;
use crate::explorer::NavKind;
use crate::location::Location;
use egui::{CentralPanel, Context, FontId, Key, Modifiers, Panel, TextStyle, ThemePreference};

/// Something the user asked for through a menu, a button or a key.
#[derive(Clone, Debug, PartialEq)]
pub enum Cmd {
    /// a row of the list (double-click, Enter)
    Open(usize),
    OpenSystem(usize),
    ExtractHere,
    ExtractTo,
    Compress,
    Test,
    Info,
    /// inside an archive: the archive's own information / test
    ArchiveInfo,
    TestArchive,
    Reveal,
    CopyPath,
    Rename,
    Delete,
    Refresh,
    NewFolder,
    SelectAll,
    SelectNone,
    InvertSelection,
    Sort(SortKey),
    Up,
    Back,
    Forward,
    Go(Location),
    GoAddress,
    /// put the keyboard into the address bar (Ctrl+L)
    FocusAddress,
    ToggleHidden,
    ToggleDevicePanel,
    Settings,
    About,
    Quit,
}

/// Do what `cmd` asks.
pub fn run(app: &mut App, ctx: &Context, cmd: Cmd) {
    match cmd {
        Cmd::Open(r) => app.open_row(r),
        Cmd::OpenSystem(r) => app.open_row_with_system(r),
        Cmd::ExtractHere => app.extract_here(),
        Cmd::ExtractTo => app.extract_selection(),
        Cmd::Compress => app.compress_selection(),
        Cmd::Test => app.test_selection(),
        Cmd::Info => app.info_selection(),
        Cmd::ArchiveInfo => {
            if let Some((f, _)) = app.current_archive() {
                let f = f.to_path_buf();
                app.open_info(&f);
            }
        }
        Cmd::TestArchive => {
            if let Some((f, _)) = app.current_archive() {
                let f = f.to_path_buf();
                app.request_test(vec![f]);
            }
        }
        Cmd::Reveal => app.reveal_selection(),
        Cmd::CopyPath => app.copy_paths(),
        Cmd::Rename => app.start_rename(),
        Cmd::Delete => app.delete_selection(),
        Cmd::Refresh => app.refresh(),
        Cmd::NewFolder => app.start_new_folder(),
        Cmd::SelectAll => app.explorer.select_all(),
        Cmd::SelectNone => app.explorer.clear_selection(),
        Cmd::InvertSelection => app.explorer.invert_selection(),
        Cmd::Sort(k) => app.sort_by(k),
        Cmd::Up => app.go_up(),
        Cmd::Back => app.go_back(),
        Cmd::Forward => app.go_forward(),
        Cmd::Go(loc) => app.navigate(loc, NavKind::New, Vec::new()),
        Cmd::GoAddress => app.go_to_address(),
        Cmd::FocusAddress => app.focus_address = true,
        Cmd::ToggleHidden => {
            let show = !app.explorer.show_hidden;
            app.set_show_hidden(show);
        }
        Cmd::ToggleDevicePanel => {
            app.config.show_device_panel = !app.config.show_device_panel;
            app.save_config();
        }
        Cmd::Settings => app.dialog = Dialog::Settings,
        Cmd::About => app.dialog = Dialog::About,
        Cmd::Quit => ctx.send_viewport_cmd(egui::ViewportCommand::Close),
    }
}

/// The window: the app plus the little state that only drawing needs.
pub struct Gui {
    pub app: App,
    applied_theme: Option<ThemeChoice>,
    styled: bool,
    /// tests move the clock themselves with `app.tick(t)`; the window uses egui's time
    pub manual_clock: bool,
    /// the window title last sent
    title: String,
}

impl Gui {
    pub fn new(app: App) -> Gui {
        Gui { app, applied_theme: None, styled: false, manual_clock: false, title: String::new() }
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
        if self.app.queue.has_active() || self.app.is_calibrating() || self.app.notice.is_some() || !self.app.devices_known || self.app.explorer.loading.is_some() {
            ctx.request_repaint_after(std::time::Duration::from_millis(100));
        }
    }

    fn handle_drops(&mut self, ctx: &Context) {
        let (hovering, dropped) = ctx.input(|i| (!i.raw.hovered_files.is_empty(), i.raw.dropped_files.iter().map(|f| f.path().to_path_buf()).filter(|p| !p.as_os_str().is_empty()).collect::<Vec<_>>()));
        self.app.hovering_files = hovering;
        if !dropped.is_empty() {
            self.app.drop_paths(&dropped);
        }
    }

    /// Keys of the list. Not while a dialog is open or a text field has the keyboard.
    fn keyboard(&mut self, ctx: &Context) -> Option<Cmd> {
        // these work everywhere but in dialogs
        if self.app.dialog != Dialog::None {
            return None;
        }
        let global = ctx.input_mut(|i| {
            if i.consume_key(Modifiers::COMMAND, Key::Q) {
                Some(Cmd::Quit)
            } else if i.consume_key(Modifiers::NONE, Key::F5) {
                Some(Cmd::Refresh)
            } else if i.consume_key(Modifiers::ALT, Key::ArrowLeft) {
                Some(Cmd::Back)
            } else if i.consume_key(Modifiers::ALT, Key::ArrowRight) {
                Some(Cmd::Forward)
            } else if i.consume_key(Modifiers::ALT, Key::ArrowUp) {
                Some(Cmd::Up)
            } else if i.consume_key(Modifiers::COMMAND, Key::L) {
                Some(Cmd::FocusAddress)
            } else {
                None
            }
        });
        if global.is_some() {
            return global;
        }
        if ctx.memory(|m| m.focused().is_some()) {
            return None;
        }
        let now = self.app.now;
        let e = &mut self.app.explorer;
        let page = 20isize;
        let mut cmd = None;
        ctx.input_mut(|i| {
            let shift = i.modifiers.shift;
            let ctrl = i.modifiers.command;
            for (key, delta) in [(Key::ArrowDown, 1isize), (Key::ArrowUp, -1), (Key::PageDown, page), (Key::PageUp, -page)] {
                // the most specific first: a pattern without Shift also matches a press with it
                for m in [Modifiers::SHIFT | Modifiers::COMMAND, Modifiers::COMMAND, Modifiers::SHIFT, Modifiers::NONE] {
                    if i.consume_key(m, key) {
                        e.move_by(delta, m.shift, m.command && !m.shift);
                    }
                }
            }
            for (key, end) in [(Key::Home, false), (Key::End, true)] {
                for m in [Modifiers::SHIFT, Modifiers::COMMAND, Modifiers::NONE] {
                    if i.consume_key(m, key) {
                        e.move_to_end(end, m.shift, m.command);
                    }
                }
            }
            if i.consume_key(Modifiers::COMMAND, Key::Space) {
                e.toggle_cursor();
            }
            if i.consume_key(Modifiers::COMMAND, Key::A) {
                cmd = Some(Cmd::SelectAll);
            } else if i.consume_key(Modifiers::COMMAND | Modifiers::SHIFT, Key::C) {
                cmd = Some(Cmd::CopyPath);
            } else if i.consume_key(Modifiers::COMMAND | Modifiers::SHIFT, Key::N) {
                cmd = Some(Cmd::NewFolder);
            } else if i.consume_key(Modifiers::ALT, Key::Enter) {
                cmd = Some(Cmd::Info);
            } else if i.consume_key(Modifiers::NONE, Key::Enter) {
                cmd = e.cursor_row().map(Cmd::Open);
            } else if i.consume_key(Modifiers::NONE, Key::Backspace) {
                cmd = Some(Cmd::Up);
            } else if i.consume_key(Modifiers::NONE, Key::Delete) || i.consume_key(Modifiers::SHIFT, Key::Delete) {
                cmd = Some(Cmd::Delete);
            } else if i.consume_key(Modifiers::NONE, Key::F2) {
                cmd = Some(Cmd::Rename);
            } else if i.consume_key(Modifiers::NONE, Key::Escape) {
                cmd = Some(Cmd::SelectNone);
            }
            let _ = (shift, ctrl);
            // type-to-find: letters typed while the list has the keyboard
            if !i.modifiers.command && !i.modifiers.alt {
                let typed: String = i.events.iter().filter_map(|ev| if let egui::Event::Text(t) = ev { Some(t.as_str()) } else { None }).collect();
                if !typed.is_empty() && typed.chars().all(|c| !c.is_control()) {
                    e.type_to_find(&typed, now);
                }
            }
        });
        cmd
    }

    /// Draw the whole window into `ui` (the root ui of the viewport).
    pub fn draw(&mut self, ui: &mut egui::Ui) {
        let ctx = ui.ctx().clone();
        self.prepare(&ctx);
        self.advance(&ctx);
        self.handle_drops(&ctx);
        let mut cmds: Vec<Cmd> = Vec::new();
        cmds.extend(self.keyboard(&ctx));

        let app = &mut self.app;
        Panel::top("menubar").show(ui, |ui| cmds.extend(panels::menu_bar(app, ui)));
        Panel::top("toolbar").show(ui, |ui| cmds.extend(panels::toolbar(app, ui)));
        Panel::top("navbar").show(ui, |ui| cmds.extend(panels::nav_bar(app, ui)));
        Panel::bottom("status").show(ui, |ui| panels::status_bar(app, ui));
        if app.config.show_device_panel {
            Panel::right("device").resizable(true).default_size(290.0).size_range(250.0..=440.0).show(ui, |ui| panels::device_panel(app, ui));
        }
        if !app.queue.jobs.is_empty() {
            let max = (ui.available_height() * 0.5).max(130.0);
            Panel::bottom("jobs").resizable(true).default_size(170.0).size_range(110.0..=max).show(ui, |ui| panels::jobs_panel(app, ui));
        }
        CentralPanel::default().show(ui, |ui| {
            cmds.extend(panels::archive_strip(app, ui));
            cmds.extend(panels::file_list(app, ui));
        });
        dialogs::show(app, &ctx);
        for c in cmds {
            run(app, &ctx, c);
        }
        if let Some(text) = app.clipboard.take() {
            ctx.copy_text(text);
        }
        let title = format!("{} — {}", app.explorer.location.title(), crate::APP_NAME);
        if title != self.title {
            ctx.send_viewport_cmd(egui::ViewportCommand::Title(title.clone()));
            self.title = title;
        }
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
        style.text_styles.insert(TextStyle::Body, FontId::proportional(14.0));
        style.text_styles.insert(TextStyle::Button, FontId::proportional(14.0));
        style.text_styles.insert(TextStyle::Heading, FontId::proportional(20.0));
        style.text_styles.insert(TextStyle::Small, FontId::proportional(12.0));
        style.text_styles.insert(TextStyle::Monospace, FontId::monospace(13.0));
        style.spacing.item_spacing = egui::vec2(8.0, 5.0);
        style.spacing.button_padding = egui::vec2(8.0, 4.0);
        style.spacing.interact_size.y = 24.0;
        style.spacing.combo_width = 120.0;
        // scroll bars that are always there and take their own space, as people expect
        style.spacing.scroll = egui::style::ScrollStyle::solid();
    });
}
