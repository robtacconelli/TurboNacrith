//! The windows that open on top of the main view: confirmation with the time estimate,
//! "already exists", file information, settings, about, errors.

use super::panels::device_selector;
use super::widgets::pal;
use crate::app::{App, Dialog, InfoState, OnConflict, Plan, PlanEstimate};
use crate::backend::{EntryType, Op, Phase, TncInfo};
use crate::config::{ThemeChoice, STREAM_CHOICES};
use crate::errors::UserError;
use crate::estimate;
use crate::fmt;
use egui::{Align, Context, CornerRadius, Frame, Id, Layout, Margin, Modal, RichText, ScrollArea, Stroke, Ui};

/// What a dialog asks the app to do once it has been drawn.
enum Act {
    None,
    Close,
    Start,
    Conflict(OnConflict),
    Together(bool),
    OpenSettings,
    Extract(std::path::PathBuf),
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
        Dialog::Confirm(_) => "dlg_confirm",
        Dialog::Conflict(_) => "dlg_conflict",
        Dialog::Error(_) => "dlg_error",
    };
    // A dialog that has just opened: a button reached with Tab and pressed with the keyboard
    // to open it (now behind the dialog) must not keep the keyboard, or Enter would not
    // reach the dialog's own button.
    if ctx.data(|d| d.get_temp::<&'static str>(open_key)) != Some(kind) {
        ctx.data_mut(|d| d.insert_temp(open_key, kind));
        ctx.memory_mut(|m| {
            if let Some(f) = m.focused() {
                m.surrender_focus(f);
            }
        });
    }
    let id = Id::unique(kind);
    let resp = Modal::new(id).show(ctx, |ui| {
        Frame::new()
            .inner_margin(Margin::symmetric(10, 6))
            .show(ui, |ui| match &dialog {
                Dialog::None => Act::None,
                Dialog::Settings => settings(app, ui),
                Dialog::About => about(app, ui),
                Dialog::Info { path, state } => info(app, ui, path, state),
                Dialog::Confirm(plan) => confirm(app, ui, plan),
                Dialog::Conflict(plan) => conflict(app, ui, plan),
                Dialog::Error(e) => error(ui, e),
            })
            .inner
    });
    let act = if resp.should_close() && matches!(resp.inner, Act::None) { Act::Close } else { resp.inner };
    match act {
        Act::None => {}
        Act::Close => app.close_dialog(),
        Act::Start => app.confirm_start(),
        Act::Conflict(how) => app.resolve_conflict(how),
        Act::Together(t) => app.set_together(t),
        Act::OpenSettings => {
            app.close_dialog();
            app.dialog = Dialog::Settings;
        }
        Act::Extract(path) => {
            app.close_dialog();
            if let Some(id) = app.files.iter().find(|f| f.path == path).map(|f| f.id) {
                app.click_row(id, false, false);
                app.request(Op::Extract);
            }
        }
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

// ---- confirm ------------------------------------------------------------------------------------

fn confirm(app: &mut App, ui: &mut Ui, plan: &Plan) -> Act {
    let mut act = Act::None;
    ui.set_width(520.0);
    let n = plan.runnable().count();
    let any_folder = plan.runnable().any(|i| i.archive && plan.op == Op::Compress);
    let files = match (n, any_folder) {
        (1, true) => "1 folder".to_string(),
        (1, false) => "1 file".to_string(),
        (n, true) => format!("{n} items"),
        (n, false) => format!("{n} files"),
    };
    title(ui, &match plan.op {
        Op::Compress => format!("Compress {files}?"),
        Op::Extract => format!("Extract {files}?"),
    });
    let p = pal(ui);

    // the files
    ScrollArea::vertical().max_height(132.0).auto_shrink([false, true]).show(ui, |ui| {
        for item in &plan.items {
            ui.horizontal(|ui| {
                ui.add(egui::Label::new(RichText::new(&item.name).strong()).truncate()).on_hover_text(item.input.to_string_lossy());
                ui.with_layout(Layout::right_to_left(Align::Center), |ui| match &item.problem {
                    Some(e) => {
                        ui.label(RichText::new(format!("skipped: {}", e.title)).color(p.bad)).on_hover_text(&e.message);
                    }
                    None => {
                        let how = if item.text_fraction >= 0.9 {
                            "text"
                        } else if item.text_fraction <= 0.1 {
                            "not text"
                        } else {
                            "partly text"
                        };
                        let count = if item.archive { format!("{} · ", crate::jobs::files_words(item.files)) } else { String::new() };
                        ui.label(RichText::new(format!("{count}{} · {how}", fmt::size(item.bytes))).weak());
                    }
                });
            });
        }
    });
    if n > 1 {
        ui.label(RichText::new(format!("Together: {}", fmt::size(plan.total_bytes()))).weak());
    }
    if plan.can_choose_together() {
        ui.add_space(4.0);
        let together = plan.is_together();
        let name = plan.together_output.file_name().map(|n| n.to_string_lossy().to_string()).unwrap_or_default();
        ui.add_enabled_ui(plan.together_blocked.is_none(), |ui| {
            if ui.radio(together, format!("Into one file: {name}")).on_hover_text("Everything goes into one .tnc file. Extracting it brings all of it back, folders included.").clicked() && !together {
                act = Act::Together(true);
            }
        });
        if ui.radio(!together, "A separate .tnc file for each").clicked() && together {
            act = Act::Together(false);
        }
        if let Some(why) = &plan.together_blocked {
            ui.label(RichText::new(why).weak());
        }
    } else if plan.op == Op::Extract {
        for item in plan.runnable().filter(|i| i.archive) {
            ui.horizontal(|ui| {
                ui.label(RichText::new(format!("{} go into", crate::jobs::files_words(item.files))).weak());
                ui.add(egui::Label::new(app.show_path(&item.output)).truncate()).on_hover_text(app.show_path(&item.output));
            });
        }
    }
    ui.add_space(6.0);

    // the estimate
    let mut can_start = n > 0;
    match &plan.estimate {
        PlanEstimate::Known { secs, upto, calibration } => {
            boxed(ui, p.accent, |ui| {
                ui.label(RichText::new(format!("This will take {}.", fmt::duration_range(*secs, *upto))).size(18.0).strong());
                if upto.is_some() {
                    ui.label(RichText::new(if plan.op == Op::Extract { "A rough figure: small files and the first extraction on a device are hard to predict." } else { "A rough figure: small files are hard to predict." }).weak());
                }
                if plan.text_bytes() > 0 {
                    ui.add_space(2.0);
                    ui.label(estimate::speed_sentence(calibration));
                    if plan.op == Op::Extract {
                        ui.label(RichText::new("Extracting takes as long as compressing, or longer: every word is predicted again.").weak());
                    }
                    if plan.verify {
                        ui.label(RichText::new("Includes the double-check after compressing (about half of the time).").weak());
                    }
                } else {
                    ui.label("None of this is text, so the language model is not needed: ordinary compression is used, and it is quick.");
                }
                ui.label(RichText::new("You can cancel at any time; nothing half-finished is left behind.").weak());
            });
        }
        PlanEstimate::Measuring => {
            can_start = false;
            boxed(ui, p.accent, |ui| {
                ui.horizontal(|ui| {
                    ui.spinner();
                    ui.label(RichText::new("Measuring how fast this device is…").size(16.0).strong());
                });
                let what = match app.calibration_snapshot().map(|s| (s.phase, s.download_done, s.download_total)) {
                    Some((Phase::Downloading, done, total)) if total > 0 => format!("Downloading the language model: {} of {} (first time only).", fmt::size(done), fmt::size(total)),
                    Some((Phase::Working, ..)) => "Trying it out on a sample text (about a second).".to_string(),
                    _ => "Loading the language model (a few seconds).".to_string(),
                };
                ui.label(what);
                ui.label(RichText::new("This happens once per device. Then you will see how long the job takes before it starts.").weak());
            });
        }
        PlanEstimate::Unknown(why) => {
            boxed(ui, p.warn, |ui| {
                ui.label(RichText::new("The time cannot be estimated yet.").size(16.0).strong());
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
    ui.add_space(6.0);

    // where and how
    if let Some(d) = &plan.device {
        ui.horizontal(|ui| {
            ui.label(RichText::new("Runs on").weak());
            ui.label(d.label());
        });
    }
    if plan.op == Op::Compress && plan.text_bytes() > 0 {
        ui.horizontal(|ui| {
            ui.label(RichText::new("Streams").weak());
            ui.label(format!("up to {}", plan.streams)).on_hover_text("Change this in Settings. More streams make extracting faster and the file slightly larger.");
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
                if ui.button("Open Settings").clicked() {
                    act = Act::OpenSettings;
                }
            });
        }
    }
    let conflicts = plan.conflicts();
    if conflicts > 0 {
        ui.label(RichText::new(format!("{conflicts} of the results already exist{}. You will be asked what to do — nothing is replaced silently.", if conflicts == 1 { "s" } else { "" }).replace("1 of the results already exists", "1 result already exists")).color(p.warn));
    }
    let skipped = plan.items.len() - n;
    if skipped > 0 {
        ui.label(RichText::new(format!("{skipped} damaged file(s) will be skipped.")).color(p.bad));
    }

    buttons(ui, |ui| {
        if primary(ui, "Start", can_start) {
            act = Act::Start;
        }
        if secondary(ui, "Cancel").clicked() {
            act = Act::Close;
        }
    });
    act
}

fn conflict(app: &App, ui: &mut Ui, plan: &Plan) -> Act {
    let mut act = Act::None;
    ui.set_width(480.0);
    let n = plan.conflicts();
    title(ui, if n == 1 { "This file already exists" } else { "Some files already exist" });
    ScrollArea::vertical().max_height(120.0).auto_shrink([false, true]).show(ui, |ui| {
        for p in plan.conflict_paths() {
            ui.add(egui::Label::new(RichText::new(app.show_path(&p)).monospace()).truncate()).on_hover_text(app.show_path(&p));
        }
    });
    ui.add_space(6.0);
    ui.label("What should happen?");
    if plan.op == Op::Extract && plan.runnable().any(|i| i.archive && i.exists) {
        ui.label(RichText::new("\"Keep both\" puts the extracted files into a new folder. \"Replace\" overwrites files with the same names.").weak());
    } else {
        let example = if plan.op == Op::Extract { "book (2).txt" } else { "book (2).txt.tnc" };
        ui.label(RichText::new(format!("\"Keep both\" saves the new file under a new name, such as \"{example}\".")).weak());
    }
    buttons(ui, |ui| {
        if primary(ui, "Keep both", true) {
            act = Act::Conflict(OnConflict::KeepBoth);
        }
        if secondary(ui, "Replace").on_hover_text("The existing file is replaced once the new one is complete.").clicked() {
            act = Act::Conflict(OnConflict::Replace);
        }
        if secondary(ui, "Cancel").clicked() {
            act = Act::Close;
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
                    row(ui, "Condition", RichText::new("Complete and undamaged (all checksums match)").color(p.good));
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
            row(ui, "File format", format!("version {}{}", info.format_version, if info.format_version == 0 { " (draft)" } else { "" }));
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
    ui.label(RichText::new(format!("Version {} — early preview", crate::APP_VERSION)).weak());
    ui.add_space(6.0);
    ui.label("A file compressor for text. A small AI language model (SmolLM2-135M) predicts each word from the words before it, and only the surprises are stored. That makes text several times smaller than zip or 7z can — and it takes much longer.");
    ui.add_space(4.0);
    ui.label("Files that are not text are stored with ordinary compression (Brotli).");
    ui.add_space(4.0);
    ui.label(RichText::new("The file format is still a draft: files made with this preview may not open in later versions. Keep your originals.").color(pal(ui).warn));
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
