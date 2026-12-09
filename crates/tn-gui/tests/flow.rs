//! Clicking through the window (simulated backend, drawn without a display).

mod common;
use common::Rig;
use egui_kittest::kittest::Queryable as _;
use tn_gui::app::Dialog;
use tn_gui::backend::mock::{ManualState, MockOptions};
use tn_gui::backend::{Op, Phase};
use tn_gui::files::FileStatus;
use tn_gui::jobs::JobState;
use tn_gui::picker::ScriptedPicker;

fn click(rig: &mut Rig, label: &str) {
    rig.frames(2);
    rig.harness.get_by_label(label).click();
    rig.frames(3);
    // files are looked at in the background: a request made meanwhile goes on by itself
    rig.until("looked at", |app| app.waiting_request.is_none());
    rig.frames(2);
}

#[test]
fn add_compress_finish_then_extract() {
    let mut rig = Rig::new("flow-basic", true, MockOptions::instant()).with_known_speed();
    let book = rig.text_file("book.txt", 20_000);
    rig.app().picker = Some(Box::new(ScriptedPicker { files: vec![book.clone()], folder: None }));

    click(&mut rig, "Add files");
    assert_eq!(rig.app().files.len(), 1);
    assert_eq!(rig.app().files[0].kind, tn_gui::files::FileKind::Text);

    click(&mut rig, "Compress");
    let Dialog::Confirm(plan) = rig.app().dialog.clone() else { panic!("the confirmation should be open") };
    assert!(matches!(plan.estimate, tn_gui::app::PlanEstimate::Known { secs, .. } if secs > 3.0 && secs < 30.0), "20 KB at 6 KB/s: {:?}", plan.estimate);
    click(&mut rig, "Start");
    rig.until("compressed", |app| !app.queue.has_active() && !app.queue.jobs.is_empty());
    let out = rig.dir.join("book.txt.tnc");
    assert!(out.exists());
    assert!(!rig.dir.join("book.txt.tnc.part").exists());
    assert!(matches!(&rig.app().files[0].status, FileStatus::Done(s) if s.contains("of original")), "{:?}", rig.app().files[0].status);
    // the result joins the list, ready to be extracted
    assert_eq!(rig.app().files.len(), 2);
    assert!(rig.app().files[1].can_extract());

    // extract it: "book.txt" exists, so the app asks and "Keep both" picks a new name
    let id = rig.id_of(&out);
    rig.app().click_row(id, false, false);
    // (a button reached with Tab keeps the keyboard: the dialog must take it over)
    rig.harness.get_by_label("Extract").focus();
    click(&mut rig, "Extract");
    // Enter stands for the highlighted button: Start here, then the safe "Keep both"
    assert!(matches!(rig.app().dialog, Dialog::Confirm(_)));
    rig.harness.key_press(egui::Key::Enter);
    rig.frames(3);
    assert!(matches!(rig.app().dialog, Dialog::Conflict(_)), "existing files are never replaced silently");
    // Escape closes a dialog without doing anything
    rig.harness.key_press(egui::Key::Escape);
    rig.frames(3);
    assert!(matches!(rig.app().dialog, Dialog::None) && !rig.app().queue.has_active());
    click(&mut rig, "Extract");
    rig.harness.key_press(egui::Key::Enter);
    rig.frames(3);
    rig.harness.key_press(egui::Key::Enter);
    rig.frames(3);
    rig.until("extracted", |app| !app.queue.has_active());
    assert!(rig.dir.join("book (2).txt").exists());
    assert_eq!(std::fs::read(&book).unwrap().len(), 20_000, "the original is untouched");
    rig.shot("flow-finished");
}

#[test]
fn cancel_leaves_nothing_behind() {
    let mut rig = Rig::new("flow-cancel", false, MockOptions::manual()).with_known_speed();
    let book = rig.text_file("novel.txt", 300_000);
    rig.app().add_paths(&[book]);
    click(&mut rig, "Compress");
    click(&mut rig, "Start");
    rig.until("running", |app| app.queue.running().is_some());
    rig.mock.set(ManualState { phase: Phase::Working, fraction: 0.4, model_secs: 9.0, coder_secs: 0.5, host_secs: 0.5, download: (0, 0) });
    rig.tick(1.0);
    click(&mut rig, "Cancel");
    rig.until("cancelled", |app| !app.queue.has_active());
    assert_eq!(rig.app().queue.jobs[0].state, JobState::Cancelled);
    assert_eq!(rig.app().files[0].status, FileStatus::Cancelled);
    let left: Vec<_> = std::fs::read_dir(&rig.dir).unwrap().map(|e| e.unwrap().file_name()).collect();
    assert_eq!(left.len(), 1, "only the original remains: {left:?}");
    // and the worker is ready for the next job
    click(&mut rig, "Clear finished");
    assert!(rig.app().queue.jobs.is_empty());
    click(&mut rig, "Compress");
    click(&mut rig, "Start");
    rig.until("running again", |app| app.queue.running().is_some());
    rig.mock.finish();
    rig.until("done", |app| !app.queue.has_active());
    assert!(rig.dir.join("novel.txt.tnc").exists());
}

#[test]
fn folder_and_file_go_into_one_archive_and_come_back() {
    let mut rig = Rig::new("flow-archive", true, MockOptions::instant()).with_known_speed();
    rig.text_file("in/Letters/a.txt", 4_000);
    rig.text_file("in/Letters/2019/b.txt", 6_000);
    let photo = rig.binary_file("in/photo.jpg", 50_000);
    let letters = rig.dir.join("in/Letters");
    rig.app().add_paths(&[letters.clone(), photo.clone()]);
    assert_eq!(rig.app().files.len(), 2, "a folder is one row");
    // the folder is read in the background: the row is there at once, and Compress chosen
    // before the look is over goes on by itself when it is
    assert!(rig.app().files[0].scanning && !rig.app().files[0].can_compress());
    rig.app().request(Op::Compress);
    assert_eq!(rig.app().waiting_request, Some(Op::Compress));
    assert!(matches!(rig.app().dialog, Dialog::None));
    rig.until("looked at", |app| matches!(app.dialog, Dialog::Confirm(_)));
    assert!(!rig.app().files[0].scanning && rig.app().waiting_request.is_none());
    rig.app().close_dialog();
    assert_eq!(rig.app().files[0].files, 2);
    assert_eq!(rig.app().files[0].size, 10_000);

    click(&mut rig, "Compress");
    let Dialog::Confirm(plan) = rig.app().dialog.clone() else { panic!() };
    assert!(plan.is_together(), "several items go into one file by default");
    assert!(plan.mostly_packed(), "50 KB of the 60 KB are a photo: the window says it will not shrink");
    click(&mut rig, "Start");
    rig.until("archived", |app| !app.queue.has_active());
    let archive = rig.dir.join("in/Letters and 1 more.tnc");
    assert!(archive.exists(), "named after the first item");
    assert_eq!(rig.app().queue.jobs.len(), 1);
    assert!(rig.app().files.iter().take(2).all(|f| matches!(f.status, FileStatus::Done(_))));

    // extract into another folder: several things at the top, so they get a folder of their own
    let out = rig.dir.join("out");
    std::fs::create_dir_all(&out).unwrap();
    rig.app().set_output(tn_gui::config::OutputChoice::Folder(out.clone()));
    let id = rig.id_of(&archive);
    rig.app().click_row(id, false, false);
    click(&mut rig, "Extract");
    click(&mut rig, "Start");
    rig.until("extracted", |app| !app.queue.has_active());
    assert!(matches!(rig.app().queue.jobs.last().unwrap().state, JobState::Done(_)), "{:?}", rig.app().queue.jobs.last().unwrap().state);
    for f in ["Letters/a.txt", "Letters/2019/b.txt", "photo.jpg"] {
        assert!(out.join("Letters and 1 more").join(f).exists(), "{f}");
    }

    // one file each instead
    rig.app().clear_finished_jobs();
    let (a, b) = (rig.id_of(&letters), rig.id_of(&photo));
    rig.app().click_row(a, false, false);
    rig.app().click_row(b, true, false);
    rig.app().set_output(tn_gui::config::OutputChoice::SameFolder);
    click(&mut rig, "Compress");
    click(&mut rig, "A separate .tnc file for each");
    click(&mut rig, "Start");
    rig.until("both done", |app| !app.queue.has_active());
    assert!(rig.dir.join("in/Letters.tnc").exists());
    assert!(rig.dir.join("in/photo.jpg.tnc").exists());
}

#[test]
fn a_failed_job_explains_itself() {
    let mut rig = Rig::new("flow-error", false, MockOptions::manual()).with_known_speed();
    let p = rig.text_file("notes.txt", 50_000);
    rig.app().add_paths(&[p]);
    click(&mut rig, "Compress");
    click(&mut rig, "Start");
    rig.until("running", |app| app.queue.running().is_some());
    rig.mock.fail_next(tn_gui::errors::UserError::gpu_out_of_memory("not enough device memory for the engine"));
    rig.until("failed", |app| !app.queue.has_active());
    let Dialog::Error(e) = rig.app().dialog.clone() else { panic!("the explanation opens by itself") };
    assert_eq!(e.kind, tn_gui::errors::ErrorKind::OutOfGpuMemory);
    assert!(e.hint.as_deref().unwrap_or("").contains("fewer streams"));
    rig.frames(2);
    click(&mut rig, "OK");
    assert_eq!(rig.app().dialog, Dialog::None);
    assert!(!rig.dir.join("notes.txt.tnc").exists() && !rig.dir.join("notes.txt.tnc.part").exists());
}

#[test]
fn settings_change_and_persist() {
    let dir = tn_gui::testutil::temp_dir("flow-settings-config");
    {
        let mut rig = Rig::new("flow-settings", true, MockOptions::instant());
        // swap the in-memory store for one on disk
        *rig.app() = tn_gui::app::App::new(|| -> Box<dyn tn_gui::backend::CodecBackend> { Box::new(tn_gui::backend::mock::MockBackend::new(MockOptions::instant()).0) }, tn_gui::config::ConfigStore::at(&dir));
        rig.until("devices", |app| app.devices_known);
        click(&mut rig, "Settings");
        assert_eq!(rig.app().dialog, Dialog::Settings);
        click(&mut rig, " 8 ");
        click(&mut rig, "Double-check every file after compressing");
        click(&mut rig, "Done");
        assert_eq!(rig.app().dialog, Dialog::None);
        assert_eq!(rig.app().config.streams, 8);
        assert!(rig.app().config.verify_after_compress);
    }
    let (config, warning) = tn_gui::config::ConfigStore::at(&dir).load();
    assert!(warning.is_none());
    assert_eq!(config.streams, 8);
    assert!(config.verify_after_compress);
}
