//! The parts of the main window: toolbar, output row, file list, progress, device, status bar.

use super::widgets::{self, chip, legend_row, pal, sparkline, split_bar, tool_button, Icon};
use crate::app::{App, Dialog};
use crate::backend::{Op, Phase};
use crate::config::OutputChoice;
use crate::device::{DeviceChoice, DeviceKind};
use crate::files::{FileKind, FileStatus};
use crate::fmt;
use crate::jobs::{Job, JobState};
use egui::{vec2, Align, Color32, CornerRadius, Frame, Label, Layout, Margin, ProgressBar, RichText, ScrollArea, Sense, Stroke, Ui};
use egui_extras::{Column, TableBuilder};

// ---- toolbar ------------------------------------------------------------------------------------

pub fn toolbar(app: &mut App, ui: &mut Ui) {
    ui.add_space(4.0);
    ui.horizontal(|ui| {
        ui.spacing_mut().item_spacing.x = 4.0;
        if tool_button(ui, Icon::AddFiles, "Add files", true, false).on_hover_text("Choose files to compress or extract.\nYou can also drop files and folders onto the window.").clicked() {
            app.pick_and_add();
        }
        if tool_button(ui, Icon::AddFolder, "Add folder", true, false).on_hover_text("Add a whole folder. It is compressed into one file, with everything inside it.").clicked() {
            app.pick_and_add_folder();
        }
        ui.add_space(6.0);
        ui.separator();
        ui.add_space(6.0);
        let what = if app.selected.is_empty() { "everything in the list" } else { "the selected items" };
        let can = app.can_compress();
        if tool_button(ui, Icon::Compress, "Compress", can, true)
            .on_hover_text(format!("Make {what} smaller.\nYou will see how long it takes before anything starts."))
            .on_disabled_hover_text("Add a file first (anything that is not already a .tnc file).")
            .clicked()
        {
            app.request(Op::Compress);
        }
        let can = app.can_extract();
        if tool_button(ui, Icon::Extract, "Extract", can, true)
            .on_hover_text("Get the original file back out of a TurboNacrith file (.tnc).")
            .on_disabled_hover_text("Add or select a TurboNacrith file (.tnc) first.")
            .clicked()
        {
            app.request(Op::Extract);
        }
        ui.add_space(6.0);
        ui.separator();
        ui.add_space(6.0);
        let can = app.can_remove();
        if tool_button(ui, Icon::Remove, "Remove", can, false)
            .on_hover_text("Take the selected files off this list.\nThe files themselves are not deleted.")
            .on_disabled_hover_text("Select a file in the list first.")
            .clicked()
        {
            app.remove_selected();
        }
        ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
            ui.spacing_mut().item_spacing.x = 4.0;
            if tool_button(ui, Icon::About, "About", true, false).clicked() {
                app.dialog = Dialog::About;
            }
            if tool_button(ui, Icon::Settings, "Settings", true, false).on_hover_text("Streams, device, language model folder, theme.").clicked() {
                app.dialog = Dialog::Settings;
            }
        });
    });
    ui.add_space(2.0);
}

// ---- output location ----------------------------------------------------------------------------

pub fn output_row(app: &mut App, ui: &mut Ui) {
    ui.horizontal(|ui| {
        ui.label("Save results:");
        let same = app.config.output == OutputChoice::SameFolder;
        if ui.radio(same, "Next to each file").on_hover_text("book.txt becomes book.txt.tnc in the same folder.").clicked() && !same {
            app.set_output(OutputChoice::SameFolder);
        }
        let folder = match &app.config.output {
            OutputChoice::Folder(p) => Some(p.clone()),
            OutputChoice::SameFolder => None,
        };
        let label = match &folder {
            Some(p) => format!("In: {}", fmt::middle_ellipsis(&app.show_path(p), 46)),
            None => "In one folder…".to_string(),
        };
        let r = ui.radio(folder.is_some(), label);
        let r = match &folder {
            Some(p) => r.on_hover_text(app.show_path(p)),
            None => r.on_hover_text("Put every result into one folder that you choose."),
        };
        if r.clicked() || (folder.is_some() && ui.small_button("Change…").clicked()) {
            app.pick_output_folder();
        }
        ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
            ui.label(RichText::new("Existing files are never replaced without asking").small().weak());
        });
    });
}

// ---- file list ----------------------------------------------------------------------------------

fn status_color(ui: &Ui, st: &FileStatus) -> Color32 {
    let p = pal(ui);
    match st {
        FileStatus::Ready => ui.visuals().weak_text_color(),
        FileStatus::Waiting(_) => ui.visuals().text_color(),
        FileStatus::Working(..) => p.accent,
        FileStatus::Done(_) => p.good,
        FileStatus::Cancelled => p.warn,
        FileStatus::Failed(_) => p.bad,
    }
}

pub fn file_list(app: &mut App, ui: &mut Ui) {
    if app.files.is_empty() {
        empty_state(app, ui);
        return;
    }
    let frame = Frame::new().stroke(Stroke::new(1.0, ui.visuals().widgets.noninteractive.bg_stroke.color)).corner_radius(CornerRadius::same(6)).inner_margin(Margin::same(1));
    let hovering = app.hovering_files;
    frame.show(ui, |ui| {
        let mut clicked: Option<(u64, bool, bool)> = None;
        let mut opened: Option<u64> = None;
        let text_h = 26.0;
        let mods = ui.input(|i| i.modifiers);
        TableBuilder::new(ui)
            .striped(true)
            .sense(Sense::click())
            .cell_layout(Layout::left_to_right(Align::Center))
            .column(Column::remainder().at_least(140.0).clip(true))
            .column(Column::exact(74.0))
            .column(Column::exact(124.0))
            .column(Column::exact(164.0))
            .column(Column::exact(184.0).clip(true))
            .min_scrolled_height(60.0)
            .header(26.0, |mut h| {
                for (title, tip) in [
                    ("Name", "The file. Double-click a .tnc file to see what is inside."),
                    ("Size", "How large the file is now."),
                    ("Type", "Text can be made very small. Other data (photos, programs, zip files) cannot."),
                    ("Compression", "How this file will be made smaller."),
                    ("Status", "What has happened to this file."),
                ] {
                    h.col(|ui| {
                        ui.add_space(6.0);
                        ui.label(RichText::new(title).strong()).on_hover_text(tip);
                    });
                }
            })
            .body(|body| {
                let n = app.files.len();
                body.rows(text_h, n, |mut row| {
                    let f = &app.files[row.index()];
                    let id = f.id;
                    row.set_selected(app.selected.contains(&id));
                    let mut name_resp = None;
                    row.col(|ui| {
                        ui.add_space(6.0);
                        let r = ui.add(Label::new(&f.name).truncate().sense(Sense::click()));
                        name_resp = Some(r.on_hover_text(app.show_path(&f.path)));
                    });
                    row.col(|ui| {
                        ui.add_space(6.0);
                        ui.label(fmt::size(f.size));
                    });
                    row.col(|ui| {
                        ui.add_space(6.0);
                        ui.label(f.type_label());
                    });
                    row.col(|ui| {
                        ui.add_space(6.0);
                        let text = RichText::new(f.method());
                        let text = if f.kind == FileKind::Tnc || f.kind == FileKind::Empty { text.weak() } else { text };
                        let detail = match f.kind {
                            FileKind::Binary if f.packed_bytes > 0 => "This kind of file (photo, video, music, zip...) is already compressed. It is stored safely, but it will not get noticeably smaller - no program can do that.".to_string(),
                            FileKind::Mixed | FileKind::Folder => format!("{}\nAbout {:.0}% of it is text.", f.kind.method_technical(), f.text_fraction * 100.0),
                            k => k.method_technical().to_string(),
                        };
                        ui.label(text).on_hover_text(detail);
                    });
                    row.col(|ui| {
                        ui.add_space(6.0);
                        let color = status_color(ui, &f.status);
                        ui.add(Label::new(RichText::new(f.status.short()).color(color)).truncate()).on_hover_text(f.status.text());
                    });
                    let rr = row.response();
                    let nr = name_resp.unwrap();
                    if rr.double_clicked() || nr.double_clicked() {
                        opened = Some(id);
                    } else if rr.clicked() || nr.clicked() {
                        clicked = Some((id, mods.command, mods.shift));
                    }
                });
            });
        if let Some((id, toggle, range)) = clicked {
            app.click_row(id, toggle, range);
        }
        if let Some(id) = opened {
            app.click_row(id, false, false);
            app.open_info(id);
        }
        // clicking the empty space under the rows clears the selection
        let rest = ui.available_rect_before_wrap();
        if rest.height() > 1.0 {
            let r = ui.allocate_rect(rest, Sense::click());
            if r.clicked() {
                app.clear_selection();
            }
        }
        if hovering {
            let rect = ui.min_rect();
            ui.painter().rect_filled(rect, CornerRadius::same(6), pal(ui).accent.gamma_multiply(0.12));
            ui.painter().text(rect.center(), egui::Align2::CENTER_CENTER, "Drop to add", egui::FontId::proportional(22.0), pal(ui).accent);
        }
    });
}

fn empty_state(app: &mut App, ui: &mut Ui) {
    let accent = pal(ui).accent;
    let stroke_color = if app.hovering_files { accent } else { ui.visuals().widgets.noninteractive.bg_stroke.color };
    let fill = if app.hovering_files { accent.gamma_multiply(0.08) } else { Color32::TRANSPARENT };
    let rect = ui.available_rect_before_wrap();
    Frame::new().stroke(Stroke::new(if app.hovering_files { 2.0 } else { 1.0 }, stroke_color)).fill(fill).corner_radius(CornerRadius::same(10)).show(ui, |ui| {
        ui.set_min_size(rect.size() - vec2(2.0, 2.0));
        ui.vertical_centered(|ui| {
            let h = rect.height();
            ui.add_space(((h - 330.0) * 0.4).max(12.0));
            let (r, _) = ui.allocate_exact_size(vec2(64.0, 64.0), Sense::hover());
            widgets::paint_icon(ui.painter(), r, Icon::Drop, if app.hovering_files { accent } else { ui.visuals().weak_text_color() });
            ui.add_space(10.0);
            ui.label(RichText::new("Drop files or folders here").size(22.0).strong());
            ui.label(RichText::new("or use Add files above").weak());
            ui.add_space(18.0);
            ui.scope(|ui| {
                ui.set_max_width(540.0);
                ui.label("TurboNacrith makes text files far smaller than zip can — often to a tenth of their size — by letting a small AI language model predict the text.");
                ui.add_space(4.0);
                ui.label(RichText::new("It takes its time: a few kilobytes per second, where zip does millions. You will always see how long a job will take before it starts.").strong());
                ui.add_space(4.0);
                ui.label(RichText::new("Anything that is not text (photos, videos, programs) is stored with ordinary compression instead, quickly.").weak());
            });
        });
    });
}

// ---- progress -----------------------------------------------------------------------------------

pub fn jobs_panel(app: &mut App, ui: &mut Ui) {
    ui.add_space(4.0);
    let active = app.queue.jobs.iter().filter(|j| j.is_active()).count();
    let finished = app.queue.jobs.len() - active;
    let mut cancel_all = false;
    let mut clear = false;
    ui.horizontal(|ui| {
        ui.label(RichText::new("Progress").strong().size(16.0));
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
    let frame = Frame::new().fill(ui.visuals().faint_bg_color).stroke(Stroke::new(1.0, ui.visuals().widgets.noninteractive.bg_stroke.color)).corner_radius(CornerRadius::same(8)).inner_margin(Margin::symmetric(12, 8));
    frame.show(ui, |ui| {
        ui.set_width(ui.available_width());
        let verb = match (j.spec.op, &j.state) {
            (Op::Compress, JobState::Done(_)) => "Compressed",
            (Op::Extract, JobState::Done(_)) => "Extracted",
            (Op::Compress, _) => "Compress",
            (Op::Extract, _) => "Extract",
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
                JobState::Done(_) => chip(ui, "Done", p.good),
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
                ui.horizontal(|ui| {
                    ui.label(RichText::new(if j.spec.op == Op::Extract && s.archive { "Saved in" } else { "Saved as" }).weak());
                    ui.add(Label::new(output).truncate()).on_hover_text(output);
                });
                if !s.skipped.is_empty() {
                    ui.label(RichText::new(format!("{} left out (special files or names that cannot be stored)", crate::jobs::files_words(s.skipped.len() as u64))).color(p.warn)).on_hover_text(s.skipped.join("\n"));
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
            ui.add(ProgressBar::new(frac).desired_height(18.0).text(RichText::new(format!("{:.0}%", (frac * 100.0).floor())).strong()));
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
            ui.add(ProgressBar::new(frac).desired_height(18.0).text(format!("{:.0}%", frac * 100.0)));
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

/// The device selector (used in the device panel and in Settings).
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
        other => crate::device::resolve(other, &app.devices).map(|d| d.label()).unwrap_or_else(|| auto_label.clone()),
    };
    let busy = app.queue.has_active() || app.is_calibrating();
    let mut pick: Option<DeviceChoice> = None;
    ui.add_enabled_ui(!busy, |ui| {
        egui::ComboBox::from_id_salt(id).width(width).truncate().selected_text(current.as_str()).show_ui(ui, |ui| {
            if ui.selectable_label(app.config.device == DeviceChoice::Auto, &auto_label).on_hover_text("Use the fastest device found (a graphics card through Vulkan when there is one).").clicked() {
                pick = Some(DeviceChoice::Auto);
            }
            for d in &app.devices {
                let tip = match d.kind {
                    DeviceKind::Cpu => "The processor. Works everywhere; slower than a graphics card.".to_string(),
                    DeviceKind::SoftwareGpu => "A software stand-in for a graphics card. Works, but slower than CPU.".to_string(),
                    _ if d.backend == "DirectX 12" => format!("Graphics card through DirectX 12, which has not been checked as thoroughly as Vulkan yet. {}", d.detail),
                    _ => format!("Graphics card. {}", d.detail),
                };
                if ui.selectable_label(app.config.device == d.choice, d.label()).on_hover_text(tip).clicked() {
                    pick = Some(d.choice.clone());
                }
            }
        });
    })
    .response
    .on_disabled_hover_text("The device cannot be changed while a job is running.");
    if let Some(c) = pick {
        app.set_device(c);
    }
}

fn kv(ui: &mut Ui, key: &str, value: impl Into<egui::WidgetText>, tip: &str) {
    ui.horizontal(|ui| {
        let k = ui.label(RichText::new(key).weak());
        if !tip.is_empty() {
            k.on_hover_text(tip);
        }
        ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
            ui.add(Label::new(value).truncate());
        });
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

fn device_body(app: &mut App, ui: &mut Ui) {
    ui.label(RichText::new("Device").strong().size(16.0));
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
            ui.add(Label::new(RichText::new(d.label()).strong()).wrap()).on_hover_text(&d.detail);
            kv(ui, "Runs through", if d.kind == DeviceKind::Cpu { "CPU (no graphics card)".to_string() } else { d.backend.clone() }, "The system interface used to reach the device.");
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
            // only when the system offers the figure (no provider is built in yet)
            if let Some(u) = app.gpu_sample.and_then(|g| g.utilisation_percent) {
                kv(ui, "Whole card busy", format!("{u:.0}%"), "How busy the graphics card is overall, all programs together.");
            }
        }
        ui.add_space(6.0);
        ui.label(RichText::new("Where the time goes").strong()).on_hover_text("Of the working time in the last few seconds.");
        let split = j.split().filter(|_| working);
        split_bar(ui, split, 14.0);
        let pct = |x: Option<f32>| x.map(|v| format!("{:.0}%", v * 100.0)).unwrap_or_else(|| "—".into());
        let model_name = format!("Language model ({})", device.as_ref().map(|d| d.noun()).unwrap_or("device"));
        legend_row(ui, p.split[0], &model_name, &pct(split.map(|s| s.model)));
        legend_row(ui, p.split[1], "Packing the result", &pct(split.map(|s| s.coder)));
        legend_row(ui, p.split[2], "Reading and writing", &pct(split.map(|s| s.host)));
        ui.add_space(6.0);
        ui.label(RichText::new("Speed, last moments").strong());
        let pts: Vec<f32> = j.tracker.spark().collect();
        let max = pts.iter().copied().fold(0.0f32, f32::max);
        sparkline(ui, &pts, 40.0).on_hover_text(format!("Highest: {}", fmt::rate(max as f64)));
    } else {
        ui.label(RichText::new("Speed of this device").strong());
        if app.is_calibrating() {
            ui.horizontal(|ui| {
                ui.spinner();
                ui.label("Measuring…");
            });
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
        ui.label(RichText::new("Text is slow to compress by design: zip handles millions of bytes per second, this handles thousands — and gets files several times smaller.").small().weak());
    }
}

// ---- status bar ---------------------------------------------------------------------------------

pub fn status_bar(app: &mut App, ui: &mut Ui) {
    ui.add_space(2.0);
    ui.horizontal(|ui| {
        let left = match &app.notice {
            Some((text, _)) => text.clone(),
            None => {
                let n = app.files.len();
                match (n, app.selected.len()) {
                    (0, _) => "No files yet".to_string(),
                    (n, 0) => format!("{n} {} in the list", if n == 1 { "item" } else { "items" }),
                    (n, s) => format!("{s} of {n} selected"),
                }
            }
        };
        ui.label(left);
        ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
            if app.is_simulated() {
                chip(ui, "Demo mode: nothing is really compressed", pal(ui).warn);
            } else if let Some(cal) = app.current_speed() {
                ui.label(RichText::new(format!("About {}/s of text on this device — much slower than zip, much smaller files", fmt::size(cal.compress_bps.round() as u64))).weak());
            } else {
                ui.label(RichText::new("Much slower than zip, much smaller files").weak());
            }
        });
    });
    ui.add_space(2.0);
}
