//! The parts of the main window: menu bar, toolbar, navigation bar, the file list with its
//! context menu, progress, device, status bar.

use super::widgets::{self, chip, icon_button, legend_row, pal, sparkline, split_bar, tool_button, Icon};
use super::Cmd;
use crate::app::{App, Dialog};
use crate::backend::{Op, Phase};
use crate::browse::{ItemKind, SortKey};
use crate::device::{DeviceChoice, DeviceKind};
use crate::fmt;
use crate::jobs::{Job, JobState};
use crate::location::{self, Location};
use egui::{vec2, Align, CornerRadius, Frame, Label, Layout, Margin, ProgressBar, RichText, ScrollArea, Sense, Stroke, Ui};
use egui_extras::{Column, TableBuilder};

/// What the commands can do right now (worked out once per frame).
#[derive(Clone, Copy, Default)]
pub struct Can {
    pub in_archive: bool,
    pub compress: bool,
    pub extract: bool,
    pub rename: bool,
    pub delete: bool,
    pub new_folder: bool,
    pub any_selected: bool,
    pub back: bool,
    pub forward: bool,
    pub up: bool,
}

impl Can {
    pub fn of(app: &App) -> Can {
        Can {
            in_archive: app.current_archive().is_some(),
            compress: app.can_compress(),
            extract: app.can_extract(),
            rename: app.can_rename(),
            delete: app.can_delete(),
            new_folder: matches!(app.explorer.location, Location::Dir(_)),
            any_selected: app.explorer.selected_count() > 0,
            back: !app.explorer.back.is_empty(),
            forward: !app.explorer.forward.is_empty(),
            up: app.can_go_up(),
        }
    }
}

/// A menu entry with a shortcut shown at the right.
fn entry(ui: &mut Ui, enabled: bool, text: &str, key: &str) -> bool {
    let b = egui::Button::new(text).shortcut_text(key);
    ui.add_enabled(enabled, b).clicked()
}

// ---- menu bar -------------------------------------------------------------------------------------

pub fn menu_bar(app: &App, ui: &mut Ui) -> Option<Cmd> {
    let can = Can::of(app);
    let mut cmd = None;
    let mut set = |c: Cmd| cmd = Some(c);
    egui::MenuBar::new().ui(ui, |ui| {
        ui.menu_button("File", |ui| {
            let row = app.explorer.cursor_row().filter(|_| can.any_selected);
            if entry(ui, row.is_some(), "Open", "Enter") {
                set(Cmd::Open(row.unwrap_or(0)));
            }
            if entry(ui, row.is_some(), "Open with default program", "") {
                set(Cmd::OpenSystem(row.unwrap_or(0)));
            }
            if entry(ui, true, "Show in file manager", "") {
                set(Cmd::Reveal);
            }
            if entry(ui, true, "Copy path", "Ctrl+Shift+C") {
                set(Cmd::CopyPath);
            }
            ui.separator();
            if entry(ui, can.new_folder, "New folder…", "Ctrl+Shift+N") {
                set(Cmd::NewFolder);
            }
            if entry(ui, can.rename, "Rename…", "F2") {
                set(Cmd::Rename);
            }
            if entry(ui, can.delete, "Delete…", "Del") {
                set(Cmd::Delete);
            }
            ui.separator();
            if entry(ui, true, "Properties", "Alt+Enter") {
                set(Cmd::Info);
            }
            ui.separator();
            if entry(ui, true, "Quit", "Ctrl+Q") {
                set(Cmd::Quit);
            }
        });
        ui.menu_button("Commands", |ui| {
            if entry(ui, can.compress, "Add to archive…", "") {
                set(Cmd::Compress);
            }
            if entry(ui, can.extract, "Extract…", "") {
                set(Cmd::ExtractTo);
            }
            if entry(ui, can.extract, "Extract here", "") {
                set(Cmd::ExtractHere);
            }
            if entry(ui, can.extract, "Test", "") {
                set(Cmd::Test);
            }
        });
        ui.menu_button("Edit", |ui| {
            if entry(ui, true, "Select all", "Ctrl+A") {
                set(Cmd::SelectAll);
            }
            if entry(ui, true, "Invert selection", "") {
                set(Cmd::InvertSelection);
            }
            if entry(ui, can.any_selected, "Select none", "Esc") {
                set(Cmd::SelectNone);
            }
        });
        ui.menu_button("View", |ui| {
            for (key, name) in [(SortKey::Name, "Sort by name"), (SortKey::Size, "Sort by size"), (SortKey::Type, "Sort by type"), (SortKey::Modified, "Sort by date")] {
                if ui.radio(app.explorer.sort == key, name).clicked() {
                    set(Cmd::Sort(key));
                }
            }
            ui.separator();
            if ui.checkbox(&mut app.explorer.show_hidden.clone(), "Show hidden files").clicked() {
                set(Cmd::ToggleHidden);
            }
            if ui.checkbox(&mut app.config.show_device_panel.clone(), "Device panel").clicked() {
                set(Cmd::ToggleDevicePanel);
            }
            ui.separator();
            if entry(ui, true, "Refresh", "F5") {
                set(Cmd::Refresh);
            }
        });
        ui.menu_button("Go", |ui| {
            if entry(ui, can.back, "Back", "Alt+Left") {
                set(Cmd::Back);
            }
            if entry(ui, can.forward, "Forward", "Alt+Right") {
                set(Cmd::Forward);
            }
            if entry(ui, can.up, "Up one level", "Backspace") {
                set(Cmd::Up);
            }
            ui.separator();
            for (name, loc) in location::places() {
                if ui.button(name).clicked() {
                    set(Cmd::Go(loc));
                }
            }
        });
        ui.menu_button("Tools", |ui| {
            if entry(ui, true, "Settings…", "") {
                set(Cmd::Settings);
            }
        });
        ui.menu_button("Help", |ui| {
            if entry(ui, true, "About TurboNacrith", "") {
                set(Cmd::About);
            }
        });
    });
    cmd
}

// ---- toolbar ------------------------------------------------------------------------------------

pub fn toolbar(app: &App, ui: &mut Ui) -> Option<Cmd> {
    let can = Can::of(app);
    let mut cmd = None;
    ui.add_space(2.0);
    ui.horizontal(|ui| {
        ui.spacing_mut().item_spacing.x = 2.0;
        if tool_button(ui, Icon::Compress, "Add", can.compress, true)
            .on_hover_text("Compress the selected files and folders into a .tnc file.\nYou will see how long it takes before anything starts.")
            .on_disabled_hover_text(if can.in_archive { "Files inside a .tnc file cannot be added to another one: extract them first." } else { "Select files or folders first." })
            .clicked()
        {
            cmd = Some(Cmd::Compress);
        }
        if tool_button(ui, Icon::Extract, "Extract", can.extract, true)
            .on_hover_text(if can.in_archive { "Get the selected files (or everything) out of this .tnc file." } else { "Get the files back out of the selected .tnc files." })
            .on_disabled_hover_text("Select a TurboNacrith file (.tnc) first.")
            .clicked()
        {
            cmd = Some(Cmd::ExtractTo);
        }
        if tool_button(ui, Icon::Test, "Test", can.extract, false).on_hover_text("Check that a .tnc file is complete and undamaged: everything is extracted in memory and compared, nothing is saved.").on_disabled_hover_text("Select a TurboNacrith file (.tnc) first.").clicked() {
            cmd = Some(Cmd::Test);
        }
        if tool_button(ui, Icon::Info, "Info", true, false).on_hover_text("What a .tnc file holds and how it was made; the size and date of anything else.").clicked() {
            cmd = Some(Cmd::Info);
        }
        if tool_button(ui, Icon::Remove, "Delete", can.delete, false).on_hover_text("Move the selected files and folders to the Trash (you are asked first).").on_disabled_hover_text("Select something on the disk first.").clicked() {
            cmd = Some(Cmd::Delete);
        }
        ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
            ui.spacing_mut().item_spacing.x = 2.0;
            if tool_button(ui, Icon::About, "About", true, false).clicked() {
                cmd = Some(Cmd::About);
            }
            if tool_button(ui, Icon::Settings, "Settings", true, false).on_hover_text("Streams, device, language model folder, theme, hidden files.").clicked() {
                cmd = Some(Cmd::Settings);
            }
        });
    });
    cmd
}

// ---- navigation bar -----------------------------------------------------------------------------

pub fn nav_bar(app: &mut App, ui: &mut Ui) -> Option<Cmd> {
    let can = Can::of(app);
    let mut cmd = None;
    ui.add_space(3.0);
    ui.horizontal(|ui| {
        ui.spacing_mut().item_spacing.x = 3.0;
        if icon_button(ui, Icon::Back, "Back (Alt+Left)", can.back).clicked() {
            cmd = Some(Cmd::Back);
        }
        if icon_button(ui, Icon::Forward, "Forward (Alt+Right)", can.forward).clicked() {
            cmd = Some(Cmd::Forward);
        }
        if icon_button(ui, Icon::Up, "Up one level (Backspace)", can.up).clicked() {
            cmd = Some(Cmd::Up);
        }
        ui.add_space(4.0);
        let right = 150.0;
        let w = (ui.available_width() - right).max(120.0);
        let icon = if can.in_archive { Icon::Archive } else if app.explorer.location == Location::Drives { Icon::Drive } else { Icon::Folder };
        let (r, _) = ui.allocate_exact_size(vec2(18.0, 18.0), Sense::hover());
        widgets::paint_icon(ui.painter(), r, icon, if can.in_archive { pal(ui).accent } else { ui.visuals().text_color() });
        let te = egui::TextEdit::singleline(&mut app.explorer.address).desired_width(w - 24.0).id_salt("address_bar").hint_text("Type a folder and press Enter");
        let resp = ui.add(te).on_hover_text("Where you are. Type another folder (or a .tnc file) and press Enter.");
        if std::mem::take(&mut app.focus_address) {
            resp.request_focus();
        }
        if resp.lost_focus() {
            if ui.input(|i| i.key_pressed(egui::Key::Enter)) {
                cmd = Some(Cmd::GoAddress);
            } else if ui.input(|i| i.key_pressed(egui::Key::Escape)) {
                app.reset_address();
            }
        }
        if icon_button(ui, Icon::Refresh, "Refresh (F5)", true).clicked() {
            cmd = Some(Cmd::Refresh);
        }
        ui.menu_button(RichText::new("Places"), |ui| {
            for (name, loc) in location::places() {
                if ui.button(name).clicked() {
                    cmd = Some(Cmd::Go(loc));
                }
            }
        })
        .response
        .on_hover_text("Home, Desktop, Documents, Downloads, and the drives.");
    });
    ui.add_space(2.0);
    cmd
}

/// Inside a `.tnc` file: what it is, above the list.
pub fn archive_strip(app: &App, ui: &mut Ui) -> Option<Cmd> {
    let (file, _) = app.current_archive()?;
    let mut cmd = None;
    let p = pal(ui);
    Frame::new().fill(p.accent.gamma_multiply(0.08)).stroke(Stroke::new(1.0, p.accent.gamma_multiply(0.4))).corner_radius(CornerRadius::same(6)).inner_margin(Margin::symmetric(10, 5)).show(ui, |ui| {
        ui.set_width(ui.available_width());
        ui.horizontal(|ui| {
            let (r, _) = ui.allocate_exact_size(vec2(18.0, 18.0), Sense::hover());
            widgets::paint_icon(ui.painter(), r, Icon::Archive, p.accent);
            let name = file.file_name().map(|n| n.to_string_lossy().to_string()).unwrap_or_default();
            ui.label(RichText::new(name).strong());
            let facts = match app.current_archive_info() {
                Some(info) => {
                    let original = info.body.as_ref().map(|b| b.original_bytes).or(info.original_bytes).unwrap_or(0);
                    let files = info.entries.iter().filter(|e| e.kind == crate::backend::EntryType::File).count() as u64;
                    let what = if info.archive { crate::jobs::files_words(files) } else { "1 file".to_string() };
                    let mut s = format!("{what}, {} in {} ({})", fmt::size(original), fmt::size(info.file_bytes), fmt::percent(info.file_bytes, original));
                    if let Some(b) = &info.body {
                        s.push_str(&format!(" · streams: up to {}", b.streams));
                    }
                    s.push_str(&format!(" · {}", info.model_repo.rsplit('/').next().unwrap_or(&info.model_repo)));
                    if info.problem.is_some() {
                        s.push_str(" · damaged");
                    }
                    s
                }
                None => "reading…".to_string(),
            };
            ui.add(Label::new(RichText::new(facts).weak()).truncate());
            ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                if ui.button("Info").on_hover_text("Everything about this file, every checksum checked.").clicked() {
                    cmd = Some(Cmd::ArchiveInfo);
                }
                if ui.button("Test").clicked() {
                    cmd = Some(Cmd::TestArchive);
                }
                if ui.button(if app.explorer.selected_count() > 0 { "Extract selected…" } else { "Extract all…" }).clicked() {
                    cmd = Some(Cmd::ExtractTo);
                }
            });
        });
    });
    ui.add_space(3.0);
    cmd
}

// ---- file list ----------------------------------------------------------------------------------

fn item_icon(kind: ItemKind, tnc: bool) -> Icon {
    match kind {
        ItemKind::Folder => Icon::Folder,
        ItemKind::Drive => Icon::Drive,
        ItemKind::Link { .. } => Icon::Link,
        ItemKind::File if tnc => Icon::Archive,
        ItemKind::File => Icon::File,
    }
}

/// The context menu of the list (a row, or the empty space under the rows when `row` is None).
fn context_menu(ui: &mut Ui, can: &Can, row: Option<(usize, ItemKind, bool)>, cmd: &mut Option<Cmd>) {
    let mut set = |c: Cmd| *cmd = Some(c);
    if let Some((r, kind, tnc)) = row {
        let folder_like = matches!(kind, ItemKind::Folder | ItemKind::Drive | ItemKind::Link { to_folder: true });
        let open = if folder_like { "Open" } else if tnc && !can.in_archive { "Open (browse inside)" } else if can.in_archive { "Open (extract and view)" } else { "Open" };
        if ui.button(RichText::new(open).strong()).clicked() {
            set(Cmd::Open(r));
        }
        if !folder_like && (!can.in_archive || kind == ItemKind::File) && ui.button("Open with default program").clicked() {
            set(Cmd::OpenSystem(r));
        }
        ui.separator();
        if can.in_archive {
            if ui.button("Extract…").clicked() {
                set(Cmd::ExtractTo);
            }
            if ui.button("Info").clicked() {
                set(Cmd::Info);
            }
            ui.separator();
            if ui.button("Copy path").clicked() {
                set(Cmd::CopyPath);
            }
            return;
        }
        if can.extract {
            if ui.button("Extract here").clicked() {
                set(Cmd::ExtractHere);
            }
            if ui.button("Extract to…").clicked() {
                set(Cmd::ExtractTo);
            }
            if ui.button("Test").clicked() {
                set(Cmd::Test);
            }
        }
        if can.compress && ui.button("Compress…").clicked() {
            set(Cmd::Compress);
        }
        ui.separator();
        if ui.button(if tnc { "Info" } else { "Properties" }).clicked() {
            set(Cmd::Info);
        }
        if ui.button("Show in file manager").clicked() {
            set(Cmd::Reveal);
        }
        if ui.button("Copy path").clicked() {
            set(Cmd::CopyPath);
        }
        ui.separator();
        if ui.add_enabled(can.rename, egui::Button::new("Rename…")).clicked() {
            set(Cmd::Rename);
        }
        if ui.add_enabled(can.delete, egui::Button::new("Delete…")).clicked() {
            set(Cmd::Delete);
        }
    } else {
        if ui.add_enabled(can.new_folder, egui::Button::new("New folder…")).clicked() {
            set(Cmd::NewFolder);
        }
        if ui.button("Refresh").clicked() {
            set(Cmd::Refresh);
        }
        if ui.button("Select all").clicked() {
            set(Cmd::SelectAll);
        }
        if !can.in_archive && ui.button("Show in file manager").clicked() {
            set(Cmd::Reveal);
        }
        if ui.button("Copy path").clicked() {
            set(Cmd::CopyPath);
        }
    }
}

pub const ROW_H: f32 = 24.0;

pub fn file_list(app: &mut App, ui: &mut Ui) -> Option<Cmd> {
    let can = Can::of(app);
    let mut cmd: Option<Cmd> = None;
    let frame = Frame::new().stroke(Stroke::new(1.0, ui.visuals().widgets.noninteractive.bg_stroke.color)).corner_radius(CornerRadius::same(4)).inner_margin(Margin::same(1));
    let hovering = app.hovering_files;
    let in_archive = can.in_archive;
    frame.show(ui, |ui| {
        let mods = ui.input(|i| i.modifiers);
        let mut clicked: Option<(usize, bool, bool)> = None;
        let mut right: Option<usize> = None;
        let mut sort: Option<SortKey> = None;
        let scroll_to = app.explorer.scroll_to.take();
        let e = &app.explorer;
        let accent = pal(ui).accent;
        let weak = ui.visuals().weak_text_color();
        let mut table = TableBuilder::new(ui)
            .id_salt("file_list")
            .striped(true)
            .sense(Sense::click())
            .cell_layout(Layout::left_to_right(Align::Center))
            // the name takes what the other columns leave (so it is not resizable itself)
            .column(Column::remainder().at_least(160.0).clip(true).resizable(false))
            .column(Column::initial(96.0).at_least(60.0).clip(true))
            .column(Column::initial(160.0).at_least(60.0).clip(true))
            .column(Column::initial(140.0).at_least(80.0).clip(true))
            .resizable(true)
            .min_scrolled_height(60.0)
            .auto_shrink([false, false]);
        if let Some(r) = scroll_to {
            table = table.scroll_to_row(r, None);
        }
        table
            .header(24.0, |mut h| {
                for (key, title) in [(SortKey::Name, "Name"), (SortKey::Size, "Size"), (SortKey::Type, "Type"), (SortKey::Modified, "Modified")] {
                    h.col(|ui| {
                        let (rect, r) = ui.allocate_exact_size(vec2(ui.available_width(), 22.0), Sense::click());
                        r.widget_info(|| egui::WidgetInfo::labeled(egui::Role::Button, true, title));
                        if r.hovered() {
                            ui.painter().rect_filled(rect, CornerRadius::same(3), ui.visuals().widgets.hovered.weak_bg_fill);
                        }
                        let right = key == SortKey::Size;
                        let (anchor, x) = if right { (egui::Align2::RIGHT_CENTER, rect.right() - 22.0) } else { (egui::Align2::LEFT_CENTER, rect.left() + 6.0) };
                        ui.painter().text(egui::pos2(x, rect.center().y), anchor, title, egui::FontId::proportional(14.0), ui.visuals().strong_text_color());
                        if e.sort == key {
                            // a small triangle at the right: up for ascending
                            let c = egui::pos2(r.rect.right() - 10.0, r.rect.center().y);
                            // tip and base line: up for ascending, down for descending
                            let (tip, base) = if e.ascending { (c.y - 3.5, c.y + 3.0) } else { (c.y + 3.5, c.y - 3.0) };
                            let pts = vec![egui::pos2(c.x - 4.5, base), egui::pos2(c.x + 4.5, base), egui::pos2(c.x, tip)];
                            ui.painter().add(egui::Shape::convex_polygon(pts, ui.visuals().strong_text_color(), Stroke::NONE));
                        }
                        if r.on_hover_text("Click to sort by this column; click again to reverse.").clicked() {
                            sort = Some(key);
                        }
                    });
                }
            })
            .body(|body| {
                body.rows(ROW_H, e.view.len(), |mut row| {
                    let r = row.index();
                    let idx = e.view[r];
                    let it = &e.items[idx];
                    row.set_selected(e.selected[idx]);
                    row.col(|ui| {
                        ui.add_space(4.0);
                        let (rect, _) = ui.allocate_exact_size(vec2(16.0, 16.0), Sense::hover());
                        let color = if it.tnc { accent } else if it.hidden { weak } else { ui.visuals().text_color() };
                        widgets::paint_icon(ui.painter(), rect, item_icon(it.kind, it.tnc), color);
                        if e.cursor == Some(idx) && ui.ctx().memory(|m| m.focused().is_none()) {
                            ui.painter().rect_stroke(ui.max_rect().expand2(vec2(0.0, 1.0)), CornerRadius::same(2), Stroke::new(1.0, accent.gamma_multiply(0.7)), egui::StrokeKind::Inside);
                        }
                        let text = if it.hidden { RichText::new(&it.name).color(weak) } else { RichText::new(&it.name) };
                        let l = ui.add(Label::new(text).truncate().selectable(false));
                        if let Some(t) = &it.target {
                            l.on_hover_text(format!("Link to {t}"));
                        }
                    });
                    row.col(|ui| {
                        ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                            ui.add_space(6.0);
                            let s = match (it.kind, it.size) {
                                (ItemKind::Folder, None) | (ItemKind::Link { to_folder: true }, _) => String::new(),
                                (_, Some(b)) => fmt::size(b),
                                (_, None) => String::new(),
                            };
                            ui.add(Label::new(s).selectable(false));
                        });
                    });
                    row.col(|ui| {
                        ui.add_space(4.0);
                        ui.add(Label::new(RichText::new(&it.type_label).color(weak)).truncate().selectable(false));
                    });
                    row.col(|ui| {
                        ui.add_space(4.0);
                        ui.add(Label::new(RichText::new(it.modified.map(fmt::date_time).unwrap_or_default()).color(weak)).truncate().selectable(false));
                    });
                    let resp = row.response();
                    if resp.double_clicked() {
                        cmd = Some(Cmd::Open(r));
                    } else if resp.clicked() {
                        clicked = Some((r, mods.command, mods.shift));
                    } else if resp.secondary_clicked() {
                        right = Some(r);
                    }
                    let kind = (r, it.kind, it.tnc);
                    resp.context_menu(|ui| context_menu(ui, &can, Some(kind), &mut cmd));
                });
            });
        if let Some(key) = sort {
            cmd = Some(Cmd::Sort(key));
        }
        if let Some((r, toggle, range)) = clicked {
            app.explorer.click(r, toggle, range);
        }
        if let Some(r) = right {
            app.explorer.right_click(r);
        }
        // the empty space under the rows: a click clears the selection; its own menu
        let rest = ui.available_rect_before_wrap();
        let list_rect = ui.min_rect();
        let mut msg: Option<String> = None;
        if app.explorer.view.is_empty() && app.explorer.ready {
            msg = Some(if in_archive { "This folder of the archive is empty".into() } else if app.explorer.items.is_empty() { "This folder is empty".into() } else { format!("{} hidden {} not shown (View > Show hidden files)", app.explorer.items.len(), if app.explorer.items.len() == 1 { "item is" } else { "items are" }) });
        } else if !app.explorer.ready {
            msg = Some("Reading the folder…".into());
        }
        if let Some(m) = msg {
            ui.painter().text(list_rect.center_top() + vec2(0.0, 80.0), egui::Align2::CENTER_CENTER, m, egui::FontId::proportional(15.0), weak);
        }
        if rest.height() > 1.0 {
            let r = ui.allocate_rect(rest, Sense::click());
            if r.clicked() {
                app.explorer.clear_selection();
            }
            r.context_menu(|ui| context_menu(ui, &can, None, &mut cmd));
        }
        if hovering {
            let rect = ui.min_rect();
            ui.painter().rect_filled(rect, CornerRadius::same(4), accent.gamma_multiply(0.12));
            let what = "Drop: a .tnc file opens, anything else is offered for compressing";
            ui.painter().text(rect.center(), egui::Align2::CENTER_CENTER, what, egui::FontId::proportional(18.0), accent);
        }
    });
    cmd
}

// ---- progress -----------------------------------------------------------------------------------

pub fn jobs_panel(app: &mut App, ui: &mut Ui) {
    ui.add_space(4.0);
    let active = app.queue.jobs.iter().filter(|j| j.is_active()).count();
    let finished = app.queue.jobs.len() - active;
    let mut cancel_all = false;
    let mut clear = false;
    ui.horizontal(|ui| {
        ui.label(RichText::new("Progress").strong().size(15.0));
        if active > 1 {
            ui.label(RichText::new(format!("{active} jobs, one at a time")).weak());
        }
        ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
            if finished > 0 && ui.button("Clear finished").on_hover_text("Tidy up: remove finished jobs from this panel.").clicked() {
                clear = true;
            }
            if active > 1 && ui.button("Cancel all").clicked() {
                cancel_all = true;
            }
        });
    });
    let mut cancel: Option<u64> = None;
    let mut show_error = None;
    let details = app.config.show_details;
    let now = app.now;
    ScrollArea::vertical().auto_shrink([false, false]).show(ui, |ui| {
        // the running job first, then waiting ones, then the finished ones (newest first)
        let mut order: Vec<usize> = (0..app.queue.jobs.len()).collect();
        order.sort_by_key(|&i| {
            let j = &app.queue.jobs[i];
            match j.state {
                JobState::Running => (0, i as i64),
                JobState::Waiting => (1, i as i64),
                _ => (2, -(i as i64)),
            }
        });
        for i in order {
            let j = &app.queue.jobs[i];
            match job_card(ui, j, now, details, &app.show_path(match &j.state {
                JobState::Done(s) => &s.output,
                _ => &j.spec.result,
            })) {
                CardAction::Cancel => cancel = Some(j.id),
                CardAction::ShowError => {
                    if let JobState::Failed(e) = &j.state {
                        show_error = Some(e.clone());
                    }
                }
                CardAction::None => {}
            }
        }
    });
    if let Some(id) = cancel {
        app.cancel_job(id);
    }
    if cancel_all {
        app.cancel_all();
    }
    if clear {
        app.clear_finished_jobs();
    }
    if let Some(e) = show_error {
        app.dialog = Dialog::Error(Box::new(e));
    }
}

enum CardAction {
    None,
    Cancel,
    ShowError,
}

fn job_card(ui: &mut Ui, j: &Job, now: f64, details: bool, output: &str) -> CardAction {
    let mut action = CardAction::None;
    let p = pal(ui);
    let frame = Frame::new().fill(ui.visuals().faint_bg_color).stroke(Stroke::new(1.0, ui.visuals().widgets.noninteractive.bg_stroke.color)).corner_radius(CornerRadius::same(8)).inner_margin(Margin::symmetric(12, 6));
    frame.show(ui, |ui| {
        ui.set_width(ui.available_width());
        let verb = match (j.spec.op, &j.state) {
            (Op::Compress, JobState::Done(_)) => "Compressed",
            (Op::Extract, JobState::Done(_)) if j.after.view => "Ready to view",
            (Op::Extract, JobState::Done(_)) => "Extracted",
            (Op::Test, JobState::Done(_)) => "Tested",
            (Op::Compress, _) => "Compress",
            (Op::Extract, _) => "Extract",
            (Op::Test, _) => "Test",
        };
        ui.horizontal(|ui| {
            ui.label(RichText::new(verb).weak());
            ui.add(Label::new(RichText::new(&j.name).strong()).truncate()).on_hover_text(j.spec.inputs.iter().filter_map(|p| p.file_name()).map(|p| p.to_string_lossy().to_string()).collect::<Vec<_>>().join("\n"));
            ui.with_layout(Layout::right_to_left(Align::Center), |ui| match &j.state {
                JobState::Running | JobState::Waiting => {
                    let stopping = j.is_stopping();
                    let b = ui.add_enabled(!stopping, egui::Button::new(if stopping { "Stopping…" } else { "Cancel" }));
                    if b.on_hover_text("Stop this job. Nothing half-finished is left behind.").clicked() {
                        action = CardAction::Cancel;
                    }
                }
                JobState::Done(_) => chip(ui, if j.spec.op == Op::Test { "Undamaged" } else { "Done" }, p.good),
                JobState::Failed(_) => {
                    if ui.button("What happened?").clicked() {
                        action = CardAction::ShowError;
                    }
                    chip(ui, "Failed", p.bad);
                }
                JobState::Cancelled => chip(ui, "Cancelled", p.warn),
            });
        });
        match &j.state {
            JobState::Running => running_body(ui, j, now, details),
            JobState::Waiting => {
                let est = j.estimate_secs.map(|s| format!(" — about {} once it starts", fmt::duration_words(s))).unwrap_or_default();
                ui.label(RichText::new(format!("Waiting for its turn{est}")).weak());
            }
            JobState::Done(s) => {
                ui.label(j.phase_text());
                if j.spec.op != Op::Test && !j.after.view {
                    ui.horizontal(|ui| {
                        ui.label(RichText::new(if j.spec.op == Op::Extract && s.archive { "Saved in" } else { "Saved as" }).weak());
                        ui.add(Label::new(output).truncate()).on_hover_text(output);
                    });
                }
                if !s.skipped.is_empty() {
                    ui.label(RichText::new(format!("{} need a look (renamed, or left out)", crate::jobs::files_words(s.skipped.len() as u64))).color(p.warn)).on_hover_text(s.skipped.join("\n"));
                }
                if details {
                    let share = if s.work_secs > 0.0 { format!("{:.0}% in the model", 100.0 * s.model_secs / s.work_secs) } else { String::new() };
                    ui.label(
                        RichText::new(format!(
                            "{} tokens · {} tokens/s · {} block(s), up to {} stream(s) · model ready in {:.1} s · {} · {}",
                            fmt::commas(s.tokens),
                            fmt::commas((s.tokens as f64 / s.work_secs.max(1e-9)).round() as u64),
                            s.blocks,
                            s.streams,
                            s.setup_secs,
                            share,
                            s.engine
                        ))
                        .small()
                        .weak(),
                    );
                }
            }
            JobState::Failed(e) => {
                ui.label(RichText::new(&e.title).color(p.bad).strong());
                ui.label(&e.message);
                if let Some(h) = &e.hint {
                    ui.label(RichText::new(h).weak());
                }
            }
            JobState::Cancelled => {
                ui.label(RichText::new("Stopped at your request. Nothing was left behind.").weak());
            }
        }
    });
    ui.add_space(2.0);
    action
}

fn running_body(ui: &mut Ui, j: &Job, now: f64, details: bool) {
    let s = &j.snap;
    let elapsed = j.elapsed(now).unwrap_or(0.0);
    ui.label(j.phase_text());
    if let (Some((index, count, path)), Phase::Working | Phase::Verifying) = (&s.entry, s.phase) {
        if *count > 1 {
            ui.horizontal(|ui| {
                ui.label(RichText::new(format!("File {} of {}:", fmt::commas(index + 1), fmt::commas(*count))).weak());
                ui.add(Label::new(path.as_str()).truncate()).on_hover_text(path.as_str());
            });
        }
    }
    if s.streams_wanted > s.streams && s.streams > 0 {
        ui.add(Label::new(RichText::new(format!("Running with fewer streams at a time ({} instead of {}): the graphics card's memory is short. A little slower, same result.", s.streams, s.streams_wanted)).small().color(pal(ui).warn)).wrap());
    }
    match s.phase {
        Phase::Working | Phase::Verifying => {
            let frac = s.fraction().unwrap_or(0.0);
            ui.add(ProgressBar::new(frac).desired_width(ui.available_width()).desired_height(16.0).text(RichText::new(format!("{:.0}%", (frac * 100.0).floor())).strong()));
            let mut parts = vec![format!("{} of {}", fmt::size(s.done_bytes.min(s.total_bytes)), fmt::size(s.total_bytes))];
            if let Some(r) = j.tracker.bytes_per_sec() {
                parts.push(fmt::rate(r));
            }
            parts.push(format!("{} so far", fmt::clock(elapsed)));
            match j.eta() {
                Some(eta) => parts.push(format!("about {} left", fmt::duration_words(eta))),
                None => parts.push("working out the time left…".to_string()),
            }
            ui.label(parts.join("  ·  "));
            if details {
                let tps = j.tracker.tokens_per_sec().map(|t| format!("{} tokens/s", fmt::commas(t.round() as u64))).unwrap_or_else(|| "— tokens/s".into());
                ui.label(RichText::new(format!("{} tokens  ·  {tps}  ·  {}", fmt::commas(s.tokens), if s.engine.is_empty() { "engine not ready" } else { &s.engine })).small().weak());
            }
        }
        Phase::Downloading if s.download_total > 0 => {
            let frac = (s.download_done as f64 / s.download_total as f64) as f32;
            ui.add(ProgressBar::new(frac).desired_width(ui.available_width()).desired_height(16.0).text(format!("{:.0}%", frac * 100.0)));
            ui.label(RichText::new(format!("{} so far", fmt::clock(elapsed))).weak());
        }
        _ => {
            ui.horizontal(|ui| {
                ui.spinner();
                ui.label(RichText::new(format!("{} so far", fmt::clock(elapsed))).weak());
            });
        }
    }
}

// ---- device panel -------------------------------------------------------------------------------

/// The device selector (used in the device panel and in Settings). Experimental graphics
/// APIs (DirectX 12 next to Vulkan) are left out unless Settings asks for them.
pub fn device_selector(app: &mut App, ui: &mut Ui, id: &str, width: f32) {
    let auto_name = crate::device::resolve(&DeviceChoice::Auto, &app.devices).map(|d| d.label());
    let auto_label = match &auto_name {
        Some(n) => format!("Automatic ({n})"),
        None => "Automatic".to_string(),
    };
    let current = match &app.config.device {
        // in the narrow device panel the name is shown right below
        DeviceChoice::Auto if width < 300.0 => "Automatic (fastest found)".to_string(),
        DeviceChoice::Auto => auto_label.clone(),
        other => crate::device::resolve(other, &app.devices).map(crate::device::menu_label).unwrap_or_else(|| auto_label.clone()),
    };
    let busy = app.queue.has_active() || app.is_calibrating();
    let mut pick: Option<DeviceChoice> = None;
    let shown: Vec<crate::device::DeviceInfo> = crate::device::shown_devices(&app.devices, app.config.show_experimental_backends).into_iter().cloned().collect();
    let full_name = match &app.config.device {
        DeviceChoice::Auto => auto_label.clone(),
        _ => current.clone(),
    };
    ui.add_enabled_ui(!busy, |ui| {
        let combo = egui::ComboBox::from_id_salt(id).width(width).truncate().selected_text(current.as_str()).show_ui(ui, |ui| {
            if ui.selectable_label(app.config.device == DeviceChoice::Auto, &auto_label).on_hover_text("Use the fastest device found (a graphics card through Vulkan when there is one).").clicked() {
                pick = Some(DeviceChoice::Auto);
            }
            for d in &shown {
                let tip = match d.kind {
                    DeviceKind::Cpu => "The processor. Works everywhere; slower than a graphics card.".to_string(),
                    DeviceKind::SoftwareGpu => "A software stand-in for a graphics card. Works, but slower than CPU.".to_string(),
                    _ if crate::device::is_experimental(d) => format!("Graphics card through DirectX 12. Experimental: on some cards it does not work (measuring never finishes); Vulkan is the tested way. {}", d.detail),
                    _ => format!("Graphics card. {}", d.detail),
                };
                if ui.selectable_label(app.config.device == d.choice, crate::device::menu_label(d)).on_hover_text(tip).clicked() {
                    pick = Some(d.choice.clone());
                }
            }
        });
        // the whole name, when the box is too narrow for it
        combo.response.on_hover_text(full_name.as_str());
    })
    .response
    .on_disabled_hover_text("The device cannot be changed while a job is running or a device is being measured.");
    if let Some(c) = pick {
        app.set_device(c);
    }
}

/// A key and its value; a value too long for the line continues on the next one (never cut).
fn kv(ui: &mut Ui, key: &str, value: impl Into<egui::WidgetText>, tip: &str) {
    ui.horizontal_wrapped(|ui| {
        let k = ui.label(RichText::new(key).weak());
        if !tip.is_empty() {
            k.on_hover_text(tip);
        }
        ui.add(Label::new(value).wrap());
    });
}

pub fn device_panel(app: &mut App, ui: &mut Ui) {
    ui.add_space(6.0);
    // the bottom line of the panel first, so that nothing above can run into it
    ui.set_max_width(ui.available_width() - 4.0);
    let full = ui.available_rect_before_wrap();
    let foot = egui::Rect::from_min_max(egui::pos2(full.left(), full.bottom() - 30.0), full.right_bottom());
    ui.scope_builder(egui::UiBuilder::new().max_rect(foot), |ui| {
        let mut d = app.config.show_details;
        if ui.checkbox(&mut d, "Show technical details").on_hover_text("Tokens per second, engine names and other numbers for the curious.").changed() {
            app.config.show_details = d;
            app.save_config();
        }
    });
    let body = egui::Rect::from_min_max(full.min, egui::pos2(full.right(), full.bottom() - 36.0));
    ui.scope_builder(egui::UiBuilder::new().max_rect(body), |ui| {
        ui.set_clip_rect(body.intersect(ui.clip_rect()));
        ScrollArea::vertical().id_salt("device_scroll").auto_shrink([false, false]).show(ui, |ui| device_body(app, ui));
    });
}

/// "Measuring this device…" with the elapsed time, a way out, and plain words when it
/// seems stuck. Used in the device panel and in the dialogs.
pub fn measuring_box(app: &mut App, ui: &mut Ui, compact: bool) {
    let secs = app.calibration_secs().unwrap_or(0.0);
    let snap = app.calibration_snapshot();
    ui.horizontal(|ui| {
        ui.spinner();
        ui.label(RichText::new(if compact { "Measuring…".to_string() } else { "Measuring how fast this device is…".to_string() }).strong());
        ui.label(RichText::new(fmt::clock(secs)).weak()).on_hover_text("Time since measuring began");
    });
    let what = match snap.as_ref().map(|s| (s.phase, s.download_done, s.download_total)) {
        Some((Phase::Downloading, done, total)) if total > 0 => format!("Downloading the language model: {} of {} (first time only).", fmt::size(done), fmt::size(total)),
        Some((Phase::Working, ..)) => "Trying it out on a sample text (about a second).".to_string(),
        _ => "Loading the language model onto the device (usually a few seconds).".to_string(),
    };
    ui.label(what);
    if app.calibration_stalled() {
        let dev = app.current_device().cloned();
        let other = match dev.as_ref() {
            Some(d) if d.backend == "DirectX 12" => " Try the Vulkan entry of the same card, or the CPU.",
            Some(d) if d.kind.is_gpu() => " Try the CPU, or another entry for this card.",
            _ => "",
        };
        ui.label(RichText::new(format!("Nothing has moved for over a minute: the device's driver may be stuck.{other} You can stop and choose another device at any time.")).color(pal(ui).warn));
    }
    // behind a dialog (which has its own buttons) the panel only shows what is going on
    if compact && app.dialog != Dialog::None {
        return;
    }
    ui.horizontal_wrapped(|ui| {
        if ui.button("Cancel").on_hover_text("Stop measuring. If the device does not respond, TurboNacrith stops waiting for it after two seconds.").clicked() {
            app.cancel_calibration();
        }
        let current = app.config.device.clone();
        let resolved = app.current_device().map(|d| d.choice.clone());
        let others: Vec<(DeviceChoice, String)> = crate::device::shown_devices(&app.devices, app.config.show_experimental_backends).into_iter().filter(|d| Some(&d.choice) != resolved.as_ref() && d.choice != current).map(|d| (d.choice.clone(), crate::device::menu_label(d))).collect();
        if !others.is_empty() {
            ui.menu_button("Use another device", |ui| {
                for (c, label) in others {
                    if ui.button(label).clicked() {
                        app.use_device_instead(c);
                    }
                }
            });
        }
    });
}

fn device_body(app: &mut App, ui: &mut Ui) {
    ui.label(RichText::new("Device").strong().size(15.0));
    ui.label(RichText::new("What does the work").weak().small());
    ui.add_space(2.0);
    let w = ui.available_width() - 8.0;
    device_selector(app, ui, "device_panel_combo", w);
    ui.add_space(6.0);

    let running = app.queue.running();
    let snap = running.map(|j| j.snap.clone());
    let device = snap.as_ref().and_then(|s| s.device.clone()).or_else(|| app.current_device().cloned());
    let p = pal(ui);

    match &device {
        Some(d) => {
            let title = if running.is_some() { "In use" } else { "Will use" };
            ui.label(RichText::new(title).weak().small());
            ui.add(Label::new(RichText::new(&d.name).strong()).wrap()).on_hover_text(&d.detail);
            let api = if d.kind == DeviceKind::Cpu { format!("the processor, {}", d.backend) } else if crate::device::is_experimental(d) { format!("{} (experimental)", d.backend) } else { d.backend.clone() };
            ui.add(Label::new(RichText::new(format!("through {api}")).weak()).wrap()).on_hover_text("The system interface used to reach the device.");
        }
        None if !app.devices_known => {
            ui.horizontal(|ui| {
                ui.spinner();
                ui.label("Looking for devices…");
            });
        }
        None => {
            ui.label(RichText::new("No device found").color(p.bad));
        }
    }

    ui.add_space(4.0);
    ui.separator();
    let running = app.queue.running();
    if let (Some(j), Some(s)) = (running, snap.as_ref()) {
        let is_gpu = device.as_ref().is_some_and(|d| d.kind.is_gpu());
        let working = matches!(s.phase, Phase::Working | Phase::Verifying);
        ui.label(RichText::new("Right now").strong());
        let speed = j.tracker.bytes_per_sec().filter(|_| working).map(fmt::rate).unwrap_or_else(|| "—".into());
        kv(ui, "Speed", RichText::new(speed).strong(), "Bytes of the original file handled per second.");
        if app.config.show_details {
            let tps = j.tracker.tokens_per_sec().filter(|_| working).map(|t| format!("{}/s", fmt::commas(t.round() as u64))).unwrap_or_else(|| "—".into());
            kv(ui, "Tokens", tps, "Word pieces predicted per second.");
        }
        let streams = match (j.spec.op, s.streams) {
            (_, 0) => "—".to_string(),
            (Op::Compress, n) if s.phase != Phase::Verifying => format!("up to {n} per block"),
            (_, n) => format!("{n} at the same time"),
        };
        kv(ui, "Streams", streams, "A file is split into streams that are extracted side by side. Compressing writes them one after another; extracting runs them together.");
        if is_gpu {
            let mem = if s.device_mem_bytes > 0 { format!("about {}", fmt::size(s.device_mem_bytes)) } else { "—".to_string() };
            kv(ui, "Graphics memory used", mem, "Memory on the graphics card held by TurboNacrith's own buffers (an estimate; other programs are not counted).");
            if let Some(u) = app.gpu_sample.and_then(|g| g.utilisation_percent) {
                kv(ui, "Whole card busy", format!("{u:.0}%"), "How busy the graphics card is overall, all programs together.");
            }
        }
        ui.add_space(6.0);
        ui.label(RichText::new("Where the time goes").strong()).on_hover_text("Of the working time in the last few seconds.");
        let split = j.split().filter(|_| working);
        split_bar(ui, split, 12.0);
        let pct = |x: Option<f32>| x.map(|v| format!("{:.0}%", v * 100.0)).unwrap_or_else(|| "—".into());
        legend_row(ui, p.split[0], "Language model", &pct(split.map(|s| s.model)));
        legend_row(ui, p.split[1], "Packing the result", &pct(split.map(|s| s.coder)));
        legend_row(ui, p.split[2], "Reading and writing", &pct(split.map(|s| s.host)));
        ui.add_space(6.0);
        ui.label(RichText::new("Speed, last moments").strong());
        let pts: Vec<f32> = j.tracker.spark().collect();
        let max = pts.iter().copied().fold(0.0f32, f32::max);
        sparkline(ui, &pts, 36.0).on_hover_text(format!("Highest: {}", fmt::rate(max as f64)));
    } else {
        ui.label(RichText::new("Speed of this device").strong());
        if app.is_calibrating() {
            measuring_box(app, ui, true);
        } else if let Some(cal) = app.current_speed().cloned() {
            ui.label(format!("About {} of text per second", fmt::size(cal.compress_bps.round() as u64)));
            ui.label(RichText::new(format!("1 MB of text takes about {}.", fmt::duration_words(1.0e6 / cal.compress_bps.max(1.0)))).weak());
            if app.config.show_details {
                ui.label(RichText::new(format!("{} tokens/s · model ready in {:.0} s", fmt::commas(cal.tokens_per_sec.round() as u64), cal.setup_secs)).small().weak());
            }
            if ui.small_button("Measure again").on_hover_text("Takes a few seconds.").clicked() {
                app.start_calibration();
            }
        } else if device.is_some() {
            ui.label(RichText::new("Not measured yet. It is measured the first time you compress something (a few seconds).").weak());
            if ui.small_button("Measure now").clicked() {
                app.start_calibration();
            }
        }
        ui.add_space(6.0);
        ui.label(RichText::new("Text is slow to compress by design: zip handles millions of bytes per second, this handles thousands — and on plain text gets files about two to three times smaller.").small().weak());
    }
}

// ---- status bar ---------------------------------------------------------------------------------

pub fn status_bar(app: &mut App, ui: &mut Ui) {
    ui.add_space(1.0);
    ui.horizontal(|ui| {
        let e = &app.explorer;
        let n = e.shown_count();
        let s = e.selected_count();
        let what = if s > 0 {
            let bytes = e.selected_bytes();
            if bytes > 0 { format!("{} of {} selected, {}", fmt::commas(s as u64), fmt::commas(n as u64), fmt::size(bytes)) } else { format!("{} of {} selected", fmt::commas(s as u64), fmt::commas(n as u64)) }
        } else {
            let bytes = e.total_bytes();
            let items = crate::app::items_words(n);
            if bytes > 0 { format!("{items}, {}", fmt::size(bytes)) } else { items }
        };
        ui.label(what);
        if e.loading.is_some() {
            ui.spinner();
            ui.label(RichText::new("reading…").weak());
        }
        if let Some((text, _)) = &app.notice {
            ui.separator();
            ui.add(Label::new(RichText::new(text).color(pal(ui).accent)).truncate());
        }
        ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
            if app.is_simulated() {
                chip(ui, "Demo mode: nothing is really compressed", pal(ui).warn);
            } else if app.is_calibrating() {
                ui.label(RichText::new(format!("Measuring the device… {}", fmt::clock(app.calibration_secs().unwrap_or(0.0)))).weak());
            } else if let Some(j) = app.queue.running() {
                let pct = j.snap.fraction().map(|f| format!("{:.0}%", (f * 100.0).floor())).unwrap_or_default();
                ui.label(RichText::new(format!("{} {pct}", j.name)).weak());
            }
        });
    });
    ui.add_space(1.0);
}
