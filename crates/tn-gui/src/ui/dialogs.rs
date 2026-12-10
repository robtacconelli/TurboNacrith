//! The windows that open on top of the main view: "Add to archive", "Extraction path and
//! options", Test, "already exists", delete, rename, new folder, properties, file
//! information, settings, about, errors.

use super::panels::{device_selector, measuring_box};
use super::widgets::pal;
use crate::app::{App, Dialog, Exists, InfoState, Plan, PlanEstimate, Props};
use crate::backend::{EntryType, Op, TncInfo};
use crate::config::{ThemeChoice, STREAM_CHOICES};
use crate::errors::UserError;
use crate::estimate;
use crate::fmt;
use egui::{Align, Context, CornerRadius, Frame, Id, Layout, Margin, Modal, RichText, ScrollArea, Stroke, Ui};
use std::path::{Path, PathBuf};

/// What a dialog asks the app to do once it has been drawn.
enum Act {
    None,
    Close,
    Start,
    Conflict(Exists),
    ConflictBack,
    OpenSettings,
    Extract(PathBuf),
    Info(PathBuf),
    Browse,
    Trash,
    DeleteForGood,
    Rename,
    NewFolder,
}

pub fn show(app: &mut App, ctx: &Context) {
    let open_key = Id::unique("tn_dialog_open");
    if app.dialog == Dialog::None {
        ctx.data_mut(|d| d.remove::<&'static str>(open_key));
        return;
    }
    let dialog = app.dialog.clone();
    let kind = match &dialog {
        Dialog::None => "none",
        Dialog::Settings => "dlg_settings",
        Dialog::About => "dlg_about",
        Dialog::Info { .. } => "dlg_info",
        Dialog::Properties(_) => "dlg_properties",
        Dialog::Confirm(_) => "dlg_confirm",
        Dialog::Conflict(_) => "dlg_conflict",
        Dialog::Delete { .. } => "dlg_delete",
        Dialog::DeletePermanently { .. } => "dlg_delete_permanently",
        Dialog::Rename { .. } => "dlg_rename",
        Dialog::NewFolder { .. } => "dlg_new_folder",
        Dialog::Error(_) => "dlg_error",
    };
    // A dialog that has just opened: a button reached with Tab and pressed with the keyboard
    // to open it (now behind the dialog) must not keep the keyboard, or Enter would not
    // reach the dialog's own button.
    let fresh = ctx.data(|d| d.get_temp::<&'static str>(open_key)) != Some(kind);
    if fresh {
        ctx.data_mut(|d| d.insert_temp(open_key, kind));
        ctx.memory_mut(|m| {
            if let Some(f) = m.focused() {
                m.surrender_focus(f);
            }
        });
    }
    let device_before = app.config.device.clone();
    let mut edited: Option<(Plan, bool)> = None;
    let id = Id::unique(kind);
    let resp = Modal::new(id).show(ctx, |ui| {
        Frame::new()
            .inner_margin(Margin::symmetric(10, 6))
            .show(ui, |ui| match &dialog {
                Dialog::None => Act::None,
                Dialog::Settings => settings(app, ui),
                Dialog::About => about(app, ui),
                Dialog::Info { path, state } => info(app, ui, path, state),
                Dialog::Properties(p) => properties(app, ui, p),
                Dialog::Confirm(plan) => {
                    let mut plan = (**plan).clone();
                    let (act, replan) = confirm(app, ui, &mut plan);
                    edited = Some((plan, replan));
                    act
                }
                Dialog::Conflict(plan) => conflict(app, ui, plan),
                Dialog::Delete { paths } => delete(app, ui, paths),
                Dialog::DeletePermanently { paths, reason } => delete_permanently(app, ui, paths, reason),
                Dialog::Rename { path, name, error } => name_dialog(app, ui, fresh, NameKind::Rename(path), name, error.as_deref()),
                Dialog::NewFolder { dir, name, error } => name_dialog(app, ui, fresh, NameKind::NewFolder(dir), name, error.as_deref()),
                Dialog::Error(e) => error(ui, e),
            })
            .inner
    });
    // the choices made in the dialog go back into the plan (the app may have changed other
    // parts of it meanwhile, such as the estimate)
    if let (Some((mine, replan)), Dialog::Confirm(live)) = (edited, &mut app.dialog) {
        let changed = live.name != mine.name || live.dest != mine.dest || live.together != mine.together || live.streams != mine.streams || live.verify != mine.verify || live.metadata != mine.metadata || live.on_exists != mine.on_exists || live.own_folder != mine.own_folder || live.open_after != mine.open_after || live.select != mine.select || live.base != mine.base;
        if changed {
            live.name = mine.name;
            live.dest = mine.dest;
            live.together = mine.together;
            live.streams = mine.streams;
            live.verify = mine.verify;
            live.metadata = mine.metadata;
            live.on_exists = mine.on_exists;
            live.own_folder = mine.own_folder;
            live.open_after = mine.open_after;
            live.select = mine.select;
            live.base = mine.base;
        }
        if replan || app.config.device != device_before {
            app.plan_changed();
        }
    }
    let act = if resp.should_close() && matches!(resp.inner, Act::None) { Act::Close } else { resp.inner };
    match act {
        Act::None => {}
        Act::Close => app.close_dialog(),
        Act::Start => app.confirm_start(),
        Act::Conflict(how) => app.resolve_conflict(how),
        Act::ConflictBack => app.conflict_back(),
        Act::OpenSettings => {
            app.close_dialog();
            app.dialog = Dialog::Settings;
        }
        Act::Extract(path) => {
            app.close_dialog();
            app.request_extract(vec![path], Vec::new(), String::new());
        }
        Act::Info(path) => app.open_info(&path),
        Act::Browse => app.pick_destination(),
        Act::Trash => app.confirm_delete(),
        Act::DeleteForGood => app.confirm_delete_permanently(),
        Act::Rename => app.confirm_rename(),
        Act::NewFolder => app.confirm_new_folder(),
    }
}

fn title(ui: &mut Ui, text: &str) {
    ui.label(RichText::new(text).size(20.0).strong());
    ui.add_space(6.0);
}

/// Buttons at the bottom right; the first one is the main action.
fn buttons(ui: &mut Ui, add: impl FnOnce(&mut Ui)) {
    ui.add_space(10.0);
    ui.with_layout(Layout::right_to_left(Align::Min), add);
}

/// The button Enter stands for. Escape (and a click outside) closes a dialog without doing
/// anything: that is the `Modal`'s own rule.
fn primary(ui: &mut Ui, text: &str, enabled: bool) -> bool {
    let accent = pal(ui).accent;
    let fg = if ui.visuals().dark_mode { egui::Color32::from_rgb(10, 20, 40) } else { egui::Color32::WHITE };
    let b = egui::Button::new(RichText::new(text).strong().color(if enabled { fg } else { ui.visuals().weak_text_color() })).min_size(egui::vec2(96.0, 30.0));
    let b = if enabled { b.fill(accent) } else { b };
    let clicked = ui.add_enabled(enabled, b).clicked();
    // not while a button or a text field has the keyboard: Enter belongs to that one then
    let enter = enabled && ui.memory(|m| m.focused().is_none()) && ui.input(|i| i.key_pressed(egui::Key::Enter));
    clicked || enter
}

fn secondary(ui: &mut Ui, text: &str) -> egui::Response {
    ui.add(egui::Button::new(text).min_size(egui::vec2(84.0, 30.0)))
}

fn boxed<R>(ui: &mut Ui, color: egui::Color32, add: impl FnOnce(&mut Ui) -> R) -> R {
    Frame::new()
        .fill(color.gamma_multiply(0.10))
        .stroke(Stroke::new(1.0, color.gamma_multiply(0.55)))
        .corner_radius(CornerRadius::same(8))
        .inner_margin(Margin::symmetric(12, 10))
        .show(ui, |ui| {
            ui.set_width(ui.available_width());
            add(ui)
        })
        .inner
}

// ---- add to archive / extract / test ------------------------------------------------------------

fn items_list(ui: &mut Ui, plan: &Plan) {
    let p = pal(ui);
    ScrollArea::vertical().id_salt("plan_items").max_height(96.0).auto_shrink([false, true]).show(ui, |ui| {
        for item in &plan.items {
            ui.horizontal(|ui| {
                ui.add(egui::Label::new(RichText::new(&item.name).strong()).truncate()).on_hover_text(item.input.to_string_lossy());
                ui.with_layout(Layout::right_to_left(Align::Center), |ui| match (&item.problem, item.scanning) {
                    (Some(e), _) => {
                        ui.label(RichText::new(format!("skipped: {}", e.title)).color(p.bad)).on_hover_text(&e.message);
                    }
                    (None, true) => {
                        ui.spinner();
                    }
                    (None, false) => {
                        let how = if plan.op != Op::Compress {
                            ""
                        } else if item.text_fraction >= 0.9 {
                            " · text"
                        } else if item.text_fraction <= 0.1 {
                            " · not text"
                        } else {
                            " · partly text"
                        };
                        let count = if item.archive { format!("{} · ", crate::jobs::files_words(item.files)) } else { String::new() };
                        ui.label(RichText::new(format!("{count}{}{how}", fmt::size(item.bytes))).weak());
                    }
                });
            });
        }
    });
}

fn estimate_box(app: &mut App, ui: &mut Ui, plan: &Plan) -> bool {
    let p = pal(ui);
    let mut can_start = true;
    match &plan.estimate {
        PlanEstimate::Known { secs, upto, calibration } => {
            boxed(ui, p.accent, |ui| {
                let verb = match plan.op {
                    Op::Compress => "This will take",
                    Op::Extract => "Extracting will take",
                    Op::Test => "Testing will take",
                };
                ui.label(RichText::new(format!("{verb} {}.", fmt::duration_range(*secs, *upto))).size(17.0).strong());
                if upto.is_some() {
                    ui.label(RichText::new(if plan.op == Op::Compress { "A rough figure: small files are hard to predict." } else { "A rough figure: small files and the first extraction on a device are hard to predict." }).weak());
                }
                if plan.text_bytes() > 0 {
                    ui.label(estimate::speed_sentence(calibration));
                    if plan.op != Op::Compress {
                        ui.label(RichText::new("Extracting takes as long as compressing, or longer: every word is predicted again.").weak());
                    }
                    if plan.verify && plan.op == Op::Compress {
                        ui.label(RichText::new("Includes the double-check after compressing (about half of the time).").weak());
                    }
                } else {
                    ui.label("None of this is text, so the language model is not needed: ordinary compression is used, and it is quick.");
                }
                ui.label(RichText::new("You can cancel at any time; nothing half-finished is left behind.").weak());
            });
        }
        PlanEstimate::Measuring => {
            boxed(ui, p.accent, |ui| {
                if app.is_calibrating() {
                    measuring_box(app, ui, false);
                    ui.label(RichText::new("This happens once per device. Then you will see how long the job takes before it starts.").weak());
                } else {
                    ui.horizontal(|ui| {
                        ui.spinner();
                        ui.label("Waiting for the device…");
                    });
                }
            });
        }
        PlanEstimate::Unknown(why) => {
            boxed(ui, p.warn, |ui| {
                ui.label(RichText::new("The time cannot be estimated yet.").size(15.0).strong());
                ui.label(why);
                ui.label(RichText::new("Text is compressed at a few kilobytes per second, so large files take a long time.").weak());
            });
        }
    }
    if plan.mostly_packed() {
        boxed(ui, p.warn, |ui| {
            ui.label(RichText::new("Most of this will not get smaller").strong());
            ui.label(format!(
                "{} of the {} is data that is already compressed (as photos, videos, music and zip files are), and no program can shrink it noticeably. It will be stored safely, at about its present size.",
                fmt::size(plan.packed_bytes()),
                fmt::size(plan.total_bytes())
            ));
        });
    }
    if !plan.model.installed {
        if plan.model.can_download {
            boxed(ui, p.warn, |ui| {
                ui.label(format!("First the language model is downloaded ({}). This happens only once.", fmt::size(plan.model.download_bytes)));
            });
        } else if plan.text_bytes() > 0 {
            can_start = false;
            boxed(ui, p.bad, |ui| {
                ui.label(RichText::new("The language model was not found").strong());
                ui.label(format!("The folder {} does not contain it.", app.show_path(&plan.model.folder)));
            });
        }
    }
    can_start
}

/// The destination row: a text field, Browse…, and (extracting) recent destinations.
fn destination_row(app: &App, ui: &mut Ui, plan: &mut Plan, recent: bool) -> Act {
    let mut act = Act::None;
    ui.horizontal(|ui| {
        let w = ui.available_width() - if recent { 190.0 } else { 100.0 };
        ui.add(egui::TextEdit::singleline(&mut plan.dest).desired_width(w).id_salt("dest_field")).on_hover_text("A folder. It is created if it does not exist; a name without a full path is taken next to the first item.");
        if ui.button("Browse…").on_hover_text("Choose the folder in the system's dialog.").clicked() {
            act = Act::Browse;
        }
        if recent && !app.config.recent_destinations.is_empty() {
            ui.menu_button("Recent", |ui| {
                for d in &app.config.recent_destinations {
                    if ui.button(app.show_path(d)).clicked() {
                        plan.dest = app.show_path(d);
                    }
                }
            });
        }
    });
    act
}

fn exists_choice(ui: &mut Ui, plan: &mut Plan, choices: &[Exists]) {
    ui.horizontal(|ui| {
        ui.label(RichText::new(if plan.op == Op::Compress { "If the archive exists" } else { "If a file exists" }).weak());
        egui::ComboBox::from_id_salt("on_exists").width(300.0).selected_text(plan.on_exists.label()).show_ui(ui, |ui| {
            for &c in choices {
                ui.selectable_value(&mut plan.on_exists, c, c.label());
            }
        });
    });
}

fn device_row(app: &mut App, ui: &mut Ui) {
    ui.horizontal(|ui| {
        ui.label(RichText::new("Device").weak());
        device_selector(app, ui, "plan_device_combo", 330.0);
    });
}

/// Returns what to do, and whether the estimate must be worked out again.
fn confirm(app: &mut App, ui: &mut Ui, plan: &mut Plan) -> (Act, bool) {
    let mut act = Act::None;
    let mut replan = false;
    ui.set_width(600.0_f32.min(ui.ctx().content_rect().width() - 60.0));
    let p = pal(ui);
    let n = plan.runnable().count();
    // the estimate (and a stuck measurement's way out) stays in view below the options
    let room = (ui.ctx().content_rect().height() - if plan.estimate == PlanEstimate::Measuring || app.calibration_stalled() { 470.0 } else { 400.0 }).max(150.0);
    match plan.op {
        Op::Compress => title(ui, "Add to archive"),
        Op::Extract => title(ui, "Extraction path and options"),
        Op::Test => title(ui, "Test"),
    }
    ScrollArea::vertical().id_salt("confirm_scroll").max_height(room).auto_shrink([false, true]).show(ui, |ui| {
        ui.set_width(ui.available_width() - 12.0);
        match plan.op {
            Op::Compress => {
                items_list(ui, plan);
                if n > 1 {
                    ui.label(RichText::new(format!("Together: {}", fmt::size(plan.total_bytes()))).weak());
                }
                ui.add_space(4.0);
                if plan.can_choose_together() {
                    ui.horizontal(|ui| {
                        ui.add_enabled_ui(plan.together_blocked.is_none(), |ui| {
                            if ui.radio(plan.is_together(), "One .tnc file for everything").on_hover_text("Extracting it brings all of it back, folders included.").clicked() {
                                plan.together = true;
                                app.set_together(true);
                            }
                        });
                        if ui.radio(!plan.is_together(), "One .tnc file per item").clicked() {
                            plan.together = false;
                            app.set_together(false);
                        }
                    });
                    if let Some(why) = &plan.together_blocked {
                        ui.label(RichText::new(why).weak());
                    }
                }
                egui::Grid::new("compress_grid").num_columns(2).spacing([12.0, 6.0]).show(ui, |ui| {
                    ui.label(RichText::new("Archive name").weak());
                    if plan.has_name() {
                        ui.add(egui::TextEdit::singleline(&mut plan.name).desired_width(400.0).id_salt("name_field")).on_hover_text(".tnc is added when the name does not end with it.");
                    } else {
                        ui.label(RichText::new(format!("each item gets its own: {}", plan.outputs().iter().take(2).filter_map(|o| o.file_name()).map(|n| n.to_string_lossy().to_string()).collect::<Vec<_>>().join(", ") + if n > 2 { ", …" } else { "" })).weak());
                    }
                    ui.end_row();
                });
                ui.label(RichText::new("Save in").weak());
                if let Act::Browse = destination_row(app, ui, plan, false) {
                    act = Act::Browse;
                }
                if plan.has_name() {
                    ui.label(RichText::new(format!("Result: {}", app.show_path(&plan.named_output()))).small().weak());
                }
                ui.add_space(4.0);
                device_row(app, ui);
                ui.horizontal(|ui| {
                    ui.label(RichText::new("Streams").weak());
                    let before = plan.streams;
                    egui::ComboBox::from_id_salt("streams_combo").width(150.0).selected_text(if plan.streams == tn_codec::RECOMMENDED_STREAMS { format!("{} (recommended)", plan.streams) } else { plan.streams.to_string() }).show_ui(ui, |ui| {
                        for n in STREAM_CHOICES {
                            let text = if n == tn_codec::RECOMMENDED_STREAMS { format!("{n} (recommended)") } else { n.to_string() };
                            ui.selectable_value(&mut plan.streams, n, text);
                        }
                    });
                    if plan.streams != before {
                        replan = true;
                    }
                });
                ui.label(
                    RichText::new(format!(
                        "Up to {} streams are extracted side by side: more streams make extracting faster, and the file about {} bytes larger per stream. {} suits almost everything; 1 gives the very smallest file but extracts many times slower.",
                        plan.streams, 30, tn_codec::RECOMMENDED_STREAMS
                    ))
                    .small()
                    .weak(),
                );
                if ui.checkbox(&mut plan.verify, "Double-check: extract the new file again and compare before keeping it").on_hover_text("Takes about half as long again.").changed() {
                    replan = true;
                }
                ui.checkbox(&mut plan.metadata, "Store modification dates and permissions");
                exists_choice(ui, plan, &[Exists::Ask, Exists::KeepBoth, Exists::Replace, Exists::Skip]);
            }
            Op::Extract => {
                items_list(ui, plan);
                if !plan.select.is_empty() {
                    let names: Vec<&str> = plan.select.iter().map(|s| s.rsplit('/').next().unwrap_or(s)).collect();
                    let shown = if names.len() > 3 { format!("{}, … ({} chosen)", names[..3].join(", "), names.len()) } else { names.join(", ") };
                    ui.horizontal(|ui| {
                        ui.label(RichText::new("Only").weak());
                        ui.add(egui::Label::new(RichText::new(shown).strong()).truncate());
                    });
                    if ui.small_button("Extract everything instead").clicked() {
                        plan.select.clear();
                        plan.base.clear();
                        replan = true;
                    }
                }
                ui.add_space(4.0);
                ui.label(RichText::new("Extract to").weak());
                if let Act::Browse = destination_row(app, ui, plan, true) {
                    act = Act::Browse;
                }
                let archive = plan.runnable().any(|i| i.archive);
                if archive {
                    let folder = plan.items.first().map(|i| crate::app::archive_folder_name(&i.input)).unwrap_or_default();
                    ui.checkbox(&mut plan.own_folder, format!("Into a new folder named after the archive ({folder})"));
                }
                if let Some(first) = plan.runnable().next() {
                    ui.label(RichText::new(format!("{}: {}", if first.archive { "Files go into" } else { "Saved as" }, app.show_path(&plan.extract_target(first)))).small().weak());
                }
                exists_choice(ui, plan, &[Exists::Ask, Exists::KeepBoth, Exists::Replace, Exists::Skip]);
                ui.checkbox(&mut plan.open_after, "Open the destination when finished");
                ui.add_space(4.0);
                device_row(app, ui);
            }
            Op::Test => {
                items_list(ui, plan);
                ui.label(RichText::new("Everything is extracted in memory and checked against its checksums; nothing is saved.").weak());
                ui.add_space(4.0);
                device_row(app, ui);
            }
        }
        let skipped = plan.items.len() - n;
        if skipped > 0 && !plan.scanning() {
            ui.label(RichText::new(format!("{skipped} of these will be skipped (see above).")).color(p.bad));
        }
    });
    ui.add_space(6.0);
    if !estimate_box(app, ui, plan) && ui.button("Open Settings").clicked() {
        act = Act::OpenSettings;
    }
    let blocked = plan.blocked();
    let can_start = blocked.is_none() && (plan.model.installed || plan.model.can_download || plan.text_bytes() == 0);
    buttons(ui, |ui| {
        let label = match plan.op {
            Op::Compress => "Compress",
            Op::Extract => "Extract",
            Op::Test => "Test",
        };
        if primary(ui, label, can_start) {
            act = Act::Start;
        }
        if secondary(ui, "Cancel").clicked() {
            act = Act::Close;
        }
        if let Some(why) = &blocked {
            ui.label(RichText::new(why).color(p.warn));
        }
    });
    (act, replan)
}

fn conflict(app: &App, ui: &mut Ui, plan: &Plan) -> Act {
    let mut act = Act::None;
    ui.set_width(520.0);
    let n = plan.conflicts.len();
    title(ui, if n == 1 { "This already exists" } else { "Some of these already exist" });
    ScrollArea::vertical().max_height(140.0).auto_shrink([false, true]).show(ui, |ui| {
        for p in plan.conflicts.iter().take(500) {
            ui.add(egui::Label::new(RichText::new(app.show_path(p)).monospace()).truncate()).on_hover_text(app.show_path(p));
        }
        if n > 500 {
            ui.label(RichText::new(format!("… and {} more", n - 500)).weak());
        }
    });
    ui.add_space(6.0);
    ui.label("What should happen?");
    let example = if plan.op == Op::Extract { "book (2).txt" } else { "book (2).txt.tnc" };
    ui.label(RichText::new(format!("\"Keep both\" saves the new file under a free name, such as \"{example}\". \"Skip\" leaves the existing file alone and does not write that one. \"Replace\" puts the new file in its place once it is complete.")).weak());
    buttons(ui, |ui| {
        if primary(ui, "Keep both", true) {
            act = Act::Conflict(Exists::KeepBoth);
        }
        if secondary(ui, "Skip").clicked() {
            act = Act::Conflict(Exists::Skip);
        }
        if secondary(ui, "Replace").clicked() {
            act = Act::Conflict(Exists::Replace);
        }
        if secondary(ui, "Back").clicked() {
            act = Act::ConflictBack;
        }
        if secondary(ui, "Cancel").clicked() {
            act = Act::Close;
        }
    });
    act
}

// ---- delete, rename, new folder, properties -----------------------------------------------------

fn names_of(app: &App, ui: &mut Ui, paths: &[PathBuf]) {
    ScrollArea::vertical().max_height(120.0).auto_shrink([false, true]).show(ui, |ui| {
        for p in paths.iter().take(200) {
            let name = p.file_name().map(|n| n.to_string_lossy().to_string()).unwrap_or_else(|| p.to_string_lossy().to_string());
            ui.add(egui::Label::new(RichText::new(name).strong()).truncate()).on_hover_text(app.show_path(p));
        }
        if paths.len() > 200 {
            ui.label(RichText::new(format!("… and {} more", paths.len() - 200)).weak());
        }
    });
}

fn delete(app: &App, ui: &mut Ui, paths: &[PathBuf]) -> Act {
    let mut act = Act::None;
    ui.set_width(440.0);
    title(ui, &format!("Move {} to the Trash?", crate::app::items_words(paths.len())));
    names_of(app, ui, paths);
    let back = if paths.len() == 1 { "it" } else { "them" };
    ui.label(RichText::new(format!("You can get {back} back from the Trash (the Recycle Bin on Windows).")).weak());
    buttons(ui, |ui| {
        if primary(ui, "Move to Trash", true) {
            act = Act::Trash;
        }
        if secondary(ui, "Cancel").clicked() {
            act = Act::Close;
        }
    });
    act
}

fn delete_permanently(app: &App, ui: &mut Ui, paths: &[PathBuf], reason: &str) -> Act {
    let mut act = Act::None;
    ui.set_width(460.0);
    let p = pal(ui);
    ui.label(RichText::new("The Trash cannot be used").size(20.0).strong().color(p.bad));
    ui.add_space(4.0);
    ui.label(reason);
    names_of(app, ui, paths);
    boxed(ui, p.bad, |ui| {
        ui.label(RichText::new(format!("Delete {} permanently instead?", crate::app::items_words(paths.len()))).strong());
        ui.label("They cannot be brought back afterwards.");
    });
    buttons(ui, |ui| {
        if secondary(ui, "Cancel").clicked() {
            act = Act::Close;
        }
        if ui.add(egui::Button::new(RichText::new("Delete permanently").color(p.bad).strong()).min_size(egui::vec2(96.0, 30.0))).clicked() {
            act = Act::DeleteForGood;
        }
    });
    act
}

enum NameKind<'a> {
    Rename(&'a Path),
    NewFolder(&'a Path),
}

fn name_dialog(app: &mut App, ui: &mut Ui, fresh: bool, kind: NameKind, name: &str, error: Option<&str>) -> Act {
    let mut act = Act::None;
    ui.set_width(440.0);
    let (heading, button, ok) = match &kind {
        NameKind::Rename(p) => (format!("Rename \"{}\"", p.file_name().map(|n| n.to_string_lossy().to_string()).unwrap_or_default()), "Rename", Act::Rename),
        NameKind::NewFolder(dir) => (format!("New folder in {}", dir.file_name().map(|n| n.to_string_lossy().to_string()).unwrap_or_else(|| dir.to_string_lossy().to_string())), "Create", Act::NewFolder),
    };
    title(ui, &heading);
    let mut text = name.to_string();
    let resp = ui.add(egui::TextEdit::singleline(&mut text).desired_width(f32::INFINITY).id_salt("name_dialog_field"));
    if fresh {
        resp.request_focus();
        // select the name without its extension, as file managers do
        if let Some(mut state) = egui::TextEdit::load_state(ui.ctx(), resp.id) {
            let stem = match (&kind, text.rfind('.')) {
                (NameKind::Rename(_), Some(dot)) if dot > 0 => text[..dot].chars().count(),
                _ => text.chars().count(),
            };
            state.cursor.set_char_range(Some(egui::text::CCursorRange::two(egui::text::CCursor::new(0), egui::text::CCursor::new(stem))));
            state.store(ui.ctx(), resp.id);
        }
    }
    if text != name {
        match &mut app.dialog {
            Dialog::Rename { name, error, .. } | Dialog::NewFolder { name, error, .. } => {
                *name = text.clone();
                *error = None;
            }
            _ => {}
        }
    }
    if let Some(e) = error {
        ui.label(RichText::new(e).color(pal(ui).bad));
    }
    let enter = resp.lost_focus() && ui.input(|i| i.key_pressed(egui::Key::Enter));
    buttons(ui, |ui| {
        if primary(ui, button, !text.trim().is_empty()) || enter {
            act = ok;
        }
        if secondary(ui, "Cancel").clicked() {
            act = Act::Close;
        }
    });
    act
}

fn properties(app: &App, ui: &mut Ui, p: &Props) -> Act {
    let mut act = Act::None;
    ui.set_width(480.0);
    title(ui, &p.name);
    egui::Grid::new("props_grid").num_columns(2).spacing([18.0, 5.0]).min_col_width(120.0).show(ui, |ui| {
        row(ui, "Type", p.kind.clone());
        row(ui, if p.archive.is_some() { "In the archive" } else { "Folder" }, p.place.clone());
        if let Some(s) = p.size {
            row(ui, "Size", format!("{}  ({} bytes)", fmt::size(s), fmt::commas(s)));
        }
        if let Some(m) = p.modified {
            row(ui, "Modified", fmt::date_time(m));
        }
        if let Some(t) = &p.target {
            row(ui, "Points to", t.clone());
        }
    });
    if let Some(a) = &p.archive {
        ui.add_space(4.0);
        ui.label(RichText::new(format!("Inside {}. It is read-only there: extract it to change it.", app.show_path(a))).weak());
    }
    buttons(ui, |ui| {
        if primary(ui, "Close", true) {
            act = Act::Close;
        }
        if let Some(a) = &p.archive {
            if secondary(ui, "Archive info…").clicked() {
                act = Act::Info(a.clone());
            }
        }
    });
    act
}

// ---- information about a .tnc file --------------------------------------------------------------

fn row(ui: &mut Ui, key: &str, value: impl Into<egui::WidgetText>) {
    ui.label(RichText::new(key).weak());
    ui.add(egui::Label::new(value).truncate());
    ui.end_row();
}

fn hash_row(ui: &mut Ui, key: &str, hex: &str) {
    ui.label(RichText::new(key).weak());
    let short = if hex.len() > 28 { format!("{}…{}", &hex[..16], &hex[hex.len() - 8..]) } else { hex.to_string() };
    ui.label(RichText::new(short).monospace()).on_hover_text(hex);
    ui.end_row();
}

fn info(app: &App, ui: &mut Ui, path: &std::path::Path, state: &InfoState) -> Act {
    let mut act = Act::None;
    ui.set_width(600.0);
    let name = path.file_name().map(|n| n.to_string_lossy().to_string()).unwrap_or_default();
    title(ui, &name);
    ui.add(egui::Label::new(RichText::new(app.show_path(path)).weak().small()).truncate());
    ui.add_space(4.0);
    let p = pal(ui);
    let mut can_extract = false;
    match state {
        InfoState::Loading => {
            ui.horizontal(|ui| {
                ui.spinner();
                ui.label("Reading the file…");
            });
        }
        InfoState::Failed(e) => {
            boxed(ui, p.bad, |ui| {
                ui.label(RichText::new(&e.title).strong().color(p.bad));
                ui.label(&e.message);
                if let Some(h) = &e.hint {
                    ui.label(RichText::new(h).weak());
                }
            });
        }
        InfoState::Loaded(info) => {
            can_extract = info.problem.is_none();
            info_body(ui, info);
        }
    }
    buttons(ui, |ui| {
        if primary(ui, "Close", true) {
            act = Act::Close;
        }
        if can_extract && secondary(ui, "Extract…").clicked() {
            act = Act::Extract(path.to_path_buf());
        }
    });
    act
}

fn info_body(ui: &mut Ui, info: &TncInfo) {
    let p = pal(ui);
    let room = (ui.ctx().content_rect().height() - 230.0).max(200.0);
    ScrollArea::vertical().max_height(room).auto_shrink([false, true]).scroll_bar_visibility(egui::scroll_area::ScrollBarVisibility::AlwaysVisible).show(ui, |ui| {
        ui.set_width(ui.available_width() - 14.0);
        ui.label(RichText::new("Contents").strong());
        egui::Grid::new("info_contents").num_columns(2).spacing([18.0, 5.0]).min_col_width(186.0).show(ui, |ui| {
            match &info.body {
                Some(b) => {
                    row(ui, "Original size", format!("{}  ({} bytes)", fmt::size(b.original_bytes), fmt::commas(b.original_bytes)));
                    row(ui, "Compressed size", format!("{}  —  {} of the original", fmt::size(info.file_bytes), fmt::percent(info.file_bytes, b.original_bytes)));
                    if b.text_bytes > 0 {
                        row(ui, "Text (smart compression)", format!("{} stored in {}  —  {} of the original", fmt::size(b.text_bytes), fmt::size(b.text_stored_bytes), fmt::percent(b.text_stored_bytes, b.text_bytes)));
                    }
                    if b.binary_bytes > 0 {
                        row(ui, "Other data (standard)", format!("{} stored in {}  —  {} of the original", fmt::size(b.binary_bytes), fmt::size(b.binary_stored_bytes), fmt::percent(b.binary_stored_bytes, b.binary_bytes)));
                    }
                    if b.payload_checksums_ok {
                        row(ui, "Condition", RichText::new("Complete and undamaged (all checksums match)").color(p.good));
                    }
                }
                None => {
                    row(ui, "Compressed size", fmt::size(info.file_bytes));
                }
            }
        });
        if info.archive {
            ui.add_space(8.0);
            let n_files = info.entries.iter().filter(|e| e.kind == EntryType::File).count() as u64;
            let n_dirs = info.entries.iter().filter(|e| e.kind == EntryType::Folder).count();
            ui.label(RichText::new(format!("Inside: {}{}", crate::jobs::files_words(n_files), if n_dirs > 0 { format!(" in {n_dirs} folder{}", if n_dirs == 1 { "" } else { "s" }) } else { String::new() })).strong());
            Frame::new().stroke(Stroke::new(1.0, ui.visuals().widgets.noninteractive.bg_stroke.color)).corner_radius(CornerRadius::same(6)).inner_margin(Margin::symmetric(8, 6)).show(ui, |ui| {
                ui.set_width(ui.available_width());
                const SHOWN: usize = 300;
                // in folder order, so that the indentation reads as a tree
                let mut shown: Vec<&crate::backend::EntryInfo> = info.entries.iter().collect();
                shown.sort_by(|a, b| a.path.split('/').cmp(b.path.split('/')));
                shown.truncate(SHOWN);
                ui.push_id("info_entries", |ui| {
                    egui_extras::TableBuilder::new(ui)
                        .striped(true)
                        .cell_layout(Layout::left_to_right(Align::Center))
                        .column(egui_extras::Column::remainder().at_least(160.0).clip(true))
                        .column(egui_extras::Column::exact(84.0))
                        .column(egui_extras::Column::exact(92.0))
                        .min_scrolled_height(40.0)
                        .max_scroll_height(132.0)
                        .auto_shrink([false, true])
                        .body(|body| {
                            body.rows(22.0, shown.len(), |mut row| {
                                let e = shown[row.index()];
                                let depth = e.path.matches('/').count();
                                let name = e.path.rsplit('/').next().unwrap_or(&e.path);
                                row.col(|ui| {
                                    ui.add_space(4.0 + 16.0 * depth as f32);
                                    let text = if e.kind == EntryType::Folder { RichText::new(format!("{name}/")).strong() } else { RichText::new(name) };
                                    ui.add(egui::Label::new(text).truncate()).on_hover_text(&e.path);
                                });
                                row.col(|ui| {
                                    ui.label(match e.kind {
                                        EntryType::File => fmt::size(e.size),
                                        EntryType::Folder => String::new(),
                                        EntryType::Link => "link".to_string(),
                                    });
                                });
                                row.col(|ui| {
                                    ui.label(RichText::new(e.modified_unix.map(fmt::date).unwrap_or_default()).weak());
                                });
                            });
                        });
                });
                if info.entries.len() > SHOWN {
                    ui.label(RichText::new(format!("… and {} more", info.entries.len() - SHOWN)).weak());
                }
            });
        }
        if let Some(e) = &info.problem {
            ui.add_space(4.0);
            boxed(ui, p.bad, |ui| {
                ui.label(RichText::new(&e.title).strong().color(p.bad));
                ui.label(&e.message);
                if let Some(h) = &e.hint {
                    ui.label(RichText::new(h).weak());
                }
            });
        }
        ui.add_space(8.0);
        ui.label(RichText::new("How it was made").strong());
        egui::Grid::new("info_made").num_columns(2).spacing([18.0, 5.0]).min_col_width(186.0).show(ui, |ui| {
            row(ui, "Language model", info.model_repo.clone());
            row(ui, "Numerics version", info.numerics.clone());
            if let Some(b) = &info.body {
                row(ui, "Streams", format!("{} per block at most (limit in this file: {})", b.streams, info.max_streams_bound));
                row(ui, "Blocks", format!("{} (up to {} each)", b.blocks, fmt::size(info.block_size)));
                row(ui, "Tokens", fmt::commas(b.tokens));
            }
            row(ui, "Context", format!("window {} + {} anchors, {}-bit attention", info.window, info.sinks, info.attention_bits));
            row(ui, "Prediction", info.predictor.clone());
            row(ui, "Coder", info.coder.clone());
            row(ui, "File format", format!("version {}{}", info.format_version, if info.format_version == 0 { " (draft: no compatibility promise)" } else { " (frozen: every later release opens it)" }));
            if let Some(c) = &info.creator {
                row(ui, "Made with", c.clone());
            }
        });
        ui.add_space(8.0);
        ui.label(RichText::new("Checksums").strong()).on_hover_text("Fingerprints that prove the contents and the model are exactly the right ones.");
        egui::Grid::new("info_sums").num_columns(2).spacing([18.0, 5.0]).min_col_width(186.0).show(ui, |ui| {
            if let Some(b) = &info.body {
                hash_row(ui, &format!("{} ({})", if info.archive { "All contents" } else { "Original file" }, b.checksum_name), &b.checksum_hex);
            }
            hash_row(ui, "Model revision", &info.model_revision);
            hash_row(ui, "Model weights (SHA-256)", &info.weights_sha256);
            hash_row(ui, "Tokenizer (SHA-256)", &info.tokenizer_sha256);
        });
    });
}

// ---- settings -----------------------------------------------------------------------------------

fn settings(app: &mut App, ui: &mut Ui) -> Act {
    let mut act = Act::None;
    ui.set_width(820.0_f32.min(ui.ctx().content_rect().width() - 80.0));
    title(ui, "Settings");
    let p = pal(ui);
    let room = (ui.ctx().content_rect().height() - 190.0).max(200.0);
    ScrollArea::vertical().max_height(room).auto_shrink([false, true]).scroll_bar_visibility(egui::scroll_area::ScrollBarVisibility::AlwaysVisible).show(ui, |ui| {
        ui.set_width(ui.available_width() - 14.0);
        ui.columns(2, |cols| {
            {
                let ui = &mut cols[0];
                ui.label(RichText::new("Streams for new files").strong());
                ui.horizontal_wrapped(|ui| {
                    ui.spacing_mut().item_spacing.x = 4.0;
                    for n in STREAM_CHOICES {
                        // the codec's own measured default, not a claim of this window
                        let text = if n == tn_codec::RECOMMENDED_STREAMS { format!("{n} (recommended)") } else { format!(" {n} ") };
                        if ui.selectable_label(app.config.streams == n, RichText::new(text)).clicked() {
                            app.set_streams(n);
                        }
                    }
                    if !STREAM_CHOICES.contains(&app.config.streams) {
                        ui.label(RichText::new(format!("(now: {})", app.config.streams)).weak());
                    }
                });
                ui.label(RichText::new(format!("A file is cut into this many streams that are extracted side by side. More streams = faster extracting, and a slightly larger file (about 30 bytes per stream). {} suits almost everything; 1 gives the very smallest file but extracts many times slower.", tn_codec::RECOMMENDED_STREAMS)).weak());
                ui.add_space(10.0);

                ui.label(RichText::new("Device").strong());
                device_selector(app, ui, "settings_device_combo", 340.0);
                ui.label(RichText::new("Files come out identical whichever device makes them; only the speed differs.").weak());
                ui.add_space(10.0);

                ui.label(RichText::new("Graphics").strong());
                let mut x = app.config.show_experimental_backends;
                if ui.checkbox(&mut x, "Show experimental graphics backends").on_hover_text("Lists DirectX 12 next to Vulkan for cards that have both. Vulkan is the tested way; DirectX 12 does not work on every card.").changed() {
                    app.config.show_experimental_backends = x;
                    if !x && app.current_device().is_some_and(|d| crate::device::hidden_by_default(d, &app.devices)) {
                        app.set_device(crate::device::DeviceChoice::Auto);
                    }
                    app.save_config();
                }
                ui.label(RichText::new("Off: a card that works through Vulkan is listed only once, through Vulkan. DirectX 12 appears (marked experimental) only for cards without Vulkan.").weak());
                ui.add_space(10.0);

                ui.label(RichText::new("Safety").strong());
                let mut v = app.config.verify_after_compress;
                if ui.checkbox(&mut v, "Double-check every file after compressing").changed() {
                    app.config.verify_after_compress = v;
                    app.save_config();
                }
                ui.label(RichText::new("Extracts the new file again and compares it with the original before keeping it. Takes about twice as long. (Extracting always checks the result, with or without this.)").weak());
                ui.add_space(10.0);

            }
            {
                let ui = &mut cols[1];
                ui.add_space(0.0);
                ui.label(RichText::new("Language model").strong());
                let st = app.model_status();
                ui.horizontal(|ui| {
                    ui.label(RichText::new("Folder").weak());
                    ui.add(egui::Label::new(RichText::new(app.show_path(&st.folder)).monospace()).truncate()).on_hover_text(app.show_path(&st.folder));
                });
                match (&st.problem, st.installed, st.can_download) {
                    (Some(why), _, _) => {
                        ui.label(RichText::new(why).color(p.bad));
                    }
                    (None, true, _) => {
                        ui.label(RichText::new(format!("{} is installed.", st.name)).color(p.good)).on_hover_text(format!("Folder chosen by: {}", st.folder_source));
                    }
                    (None, false, true) => {
                        ui.label(RichText::new(format!("{} will be downloaded the first time it is needed ({}).", st.name, fmt::size(st.download_bytes))).color(p.warn));
                    }
                    (None, false, false) => {
                        ui.label(RichText::new(format!("{} was not found in this folder.", st.name)).color(p.bad));
                    }
                }
                ui.horizontal(|ui| {
                    if ui.button("Choose folder…").clicked() {
                        app.pick_model_folder();
                    }
                    if app.config.model_dir.is_some() && ui.button("Use the automatic folder").on_hover_text("Let TurboNacrith keep the model in its own folder and download it when needed.").clicked() {
                        app.set_model_dir(None);
                    }
                });
                ui.label(RichText::new("A file can only be extracted with exactly the model it was made with, so the model files are checked every time.").weak());
                ui.add_space(10.0);

                ui.label(RichText::new("Appearance").strong());
                ui.horizontal(|ui| {
                    for (choice, label) in [(ThemeChoice::System, "Same as the system"), (ThemeChoice::Light, "Light"), (ThemeChoice::Dark, "Dark")] {
                        if ui.radio(app.config.theme == choice, label).clicked() && app.config.theme != choice {
                            app.config.theme = choice;
                            app.save_config();
                        }
                    }
                });
                ui.add_space(10.0);
                ui.label(RichText::new("File list").strong());
                let mut h = app.explorer.show_hidden;
                if ui.checkbox(&mut h, "Show hidden files").on_hover_text("Files whose names start with a dot; on Windows, files marked hidden or system.").changed() {
                    app.set_show_hidden(h);
                }
                let mut dp = app.config.show_device_panel;
                if ui.checkbox(&mut dp, "Show the device panel at the right").changed() {
                    app.config.show_device_panel = dp;
                    app.save_config();
                }
                let mut d = app.config.show_details;
                if ui.checkbox(&mut d, "Show technical details (tokens per second, engine names)").changed() {
                    app.config.show_details = d;
                    app.save_config();
                }
            }
        });
        if let Some(path) = app.config_path() {
            ui.add_space(8.0);
            ui.add(egui::Label::new(RichText::new(format!("Settings are kept in {}", path.display())).small().weak()).truncate());
        }
    });
    buttons(ui, |ui| {
        if primary(ui, "Done", true) {
            act = Act::Close;
        }
    });
    act
}

// ---- about, errors ------------------------------------------------------------------------------

fn about(app: &mut App, ui: &mut Ui) -> Act {
    let mut act = Act::None;
    ui.set_width(460.0);
    title(ui, crate::APP_NAME);
    ui.label(RichText::new(format!("Version {} — early preview", crate::APP_BUILD)).weak());
    ui.add_space(6.0);
    ui.label("A file compressor for text. A small AI language model (SmolLM2-135M) predicts each word from the words before it, and only the surprises are stored. On plain text that gives files about two to three times smaller than zip or 7z make — and it takes much longer.");
    ui.add_space(4.0);
    ui.label("Files that are not text are stored with ordinary compression (Brotli).");
    ui.add_space(4.0);
    ui.label(RichText::new("Files are written in format version 1, which every later release will open. Files made with the first preview (draft format) still open, without that promise.").weak());
    ui.add_space(8.0);
    egui::Grid::new("about_grid").num_columns(2).spacing([18.0, 4.0]).show(ui, |ui| {
        row(ui, "Engine", if app.is_simulated() { "simulation (demo mode)".to_string() } else { format!("{}, integer arithmetic, identical on every device", app.backend_name()) });
        row(ui, "Language model", "SmolLM2-135M by Hugging Face");
        row(ui, "Interface", "egui / wgpu");
        row(ui, "License", "Apache-2.0");
    });
    buttons(ui, |ui| {
        if primary(ui, "Close", true) {
            act = Act::Close;
        }
    });
    act
}

fn error(ui: &mut Ui, e: &UserError) -> Act {
    let mut act = Act::None;
    ui.set_width(480.0);
    let p = pal(ui);
    ui.label(RichText::new(&e.title).size(20.0).strong().color(p.bad));
    ui.add_space(6.0);
    ui.label(&e.message);
    if let Some(h) = &e.hint {
        ui.add_space(4.0);
        boxed(ui, p.accent, |ui| {
            ui.label(RichText::new("What you can do").strong());
            ui.label(h);
        });
    }
    ui.add_space(4.0);
    ui.collapsing("Technical details", |ui| {
        ScrollArea::vertical().max_height(120.0).show(ui, |ui| {
            ui.add(egui::Label::new(RichText::new(&e.details).monospace()).wrap());
        });
    });
    buttons(ui, |ui| {
        if primary(ui, "OK", true) {
            act = Act::Close;
        }
    });
    act
}
