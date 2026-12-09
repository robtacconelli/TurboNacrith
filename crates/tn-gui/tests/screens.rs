//! Renders the main screens to PNG files under `docs/screenshots/` (simulated backend, no
//! window). Run with `scripts/gui-test.sh --test screens`.

mod common;
use common::Rig;
use egui_kittest::kittest::Queryable as _;
use std::path::PathBuf;
use tn_gui::app::Dialog;
use tn_gui::backend::mock::{ManualState, MockOptions};
use tn_gui::backend::{Op, Phase};
use tn_gui::errors::UserError;

/// A list as somebody might have it: a book, notes, a photo, a folder and an older `.tnc`.
fn fill(rig: &mut Rig) -> Vec<PathBuf> {
    let book = rig.text_file("Moby Dick.txt", 1_240_000);
    let notes = rig.text_file("meeting-notes.md", 48_300);
    let photo = rig.binary_file("holiday-photo.jpg", 2_350_000);
    for (i, n) in ["to-anna.txt", "to-the-bank.txt", "2019/new-year.txt", "2019/summer.txt"].iter().enumerate() {
        rig.text_file(&format!("Letters/{n}"), 9_000 + 3_500 * i);
    }
    let letters = rig.dir.join("Letters");
    let old = rig.mock_tnc("old-diary.txt.tnc", 412_000, 47_800, &[]);
    let all = vec![book, notes, photo, letters, old];
    rig.app().add_paths(&all);
    // the folder is read in the background
    rig.until("looked at", |app| app.files.iter().all(|f| !f.scanning));
    rig.app().notice = None;
    all
}

/// Run a manual job from `from` to `to` (fractions) over `steps` half-seconds.
fn work(rig: &mut Rig, from: f64, to: f64, steps: usize) {
    for i in 0..=steps {
        // a little unevenness, as a real device has
        let wobble = ((i * 7) % 5) as f64 * 0.12 / steps as f64 * (to - from);
        let f = from + (to - from) * i as f64 / steps as f64 + wobble;
        let secs = 60.0 * f;
        rig.mock.set(ManualState { phase: Phase::Working, fraction: f, model_secs: secs * 0.90, coder_secs: secs * 0.04, host_secs: secs * 0.06, download: (0, 0) });
        std::thread::sleep(std::time::Duration::from_millis(6));
        rig.tick(0.5);
    }
}

fn screens(dark: bool) {
    let tag = if dark { "dark" } else { "light" };
    let mut rig = Rig::new(&format!("screens-{tag}"), dark, MockOptions::manual()).with_known_speed();

    rig.shot(&format!("01-empty-{tag}"));

    let all = fill(&mut rig);
    rig.shot(&format!("02-files-{tag}"));

    // compress the book and the notes, one file each
    let (book, notes) = (rig.id_of(&all[0]), rig.id_of(&all[1]));
    rig.app().click_row(book, false, false);
    rig.app().click_row(notes, true, false);
    rig.app().request(Op::Compress);
    rig.app().set_together(false);
    rig.shot(&format!("03-confirm-{tag}"));
    rig.app().confirm_start();
    rig.until("job running", |app| app.queue.running().is_some());
    // 6 KB/s on 1.24 MB: 0.24% per half second; about a minute in
    rig.tick(52.0);
    work(&mut rig, 0.13, 0.372, 100);
    rig.shot(&format!("04-compressing-{tag}"));

    rig.mock.finish();
    rig.until("first job done", |app| app.queue.jobs.iter().filter(|j| !j.is_active()).count() == 1);
    rig.until("second job running", |app| app.queue.running().is_some());
    work(&mut rig, 0.2, 0.9, 6);
    rig.mock.finish();
    rig.until("all done", |app| !app.queue.has_active());
    rig.app().notice = None;
    rig.shot(&format!("05-finished-{tag}"));

    // a job that fails: the graphics card runs out of memory
    let photo = rig.id_of(&all[2]);
    rig.app().clear_finished_jobs();
    rig.app().click_row(photo, false, false);
    rig.app().request(Op::Compress);
    rig.app().confirm_start();
    rig.until("job running", |app| app.queue.running().is_some());
    rig.mock.fail_next(UserError::gpu_out_of_memory("cannot create the engine on NVIDIA GeForce RTX 5060: not enough device memory (3276800000 bytes for 'kv cache')"));
    rig.until("job failed", |app| !app.queue.has_active());
    rig.app().notice = None;
    // the last job of a run failing opens the explanation by itself
    assert!(matches!(rig.app().dialog, Dialog::Error(_)));
    rig.app().close_dialog();
    rig.shot(&format!("06-error-{tag}"));
    let e = rig.app().queue.jobs.iter().find_map(|j| match &j.state {
        tn_gui::jobs::JobState::Failed(e) => Some(e.clone()),
        _ => None,
    });
    rig.app().dialog = Dialog::Error(Box::new(e.expect("a failed job")));
    rig.shot(&format!("07-error-details-{tag}"));

    rig.app().dialog = Dialog::Settings;
    rig.shot(&format!("08-settings-{tag}"));

    let old = rig.id_of(&all[4]);
    rig.app().dialog = Dialog::None;
    rig.app().open_info(old);
    rig.until("info loaded", |app| matches!(&app.dialog, Dialog::Info { state: tn_gui::app::InfoState::Loaded(_), .. }));
    rig.shot(&format!("09-info-{tag}"));

    // a folder and a photo into one file
    rig.app().close_dialog();
    rig.app().clear_finished_jobs();
    let (photo, letters) = (rig.id_of(&all[2]), rig.id_of(&all[3]));
    rig.app().click_row(photo, false, false);
    rig.app().click_row(letters, true, false);
    rig.app().request(Op::Compress);
    rig.app().set_together(true);
    rig.shot(&format!("10-confirm-archive-{tag}"));
    rig.app().confirm_start();
    rig.until("job running", |app| app.queue.running().is_some());
    work(&mut rig, 0.2, 0.9, 6);
    rig.mock.finish();
    rig.until("archive done", |app| !app.queue.has_active());
    let archive = rig.app().queue.jobs.last().unwrap().spec.output.clone();
    assert!(archive.exists());
    let id = rig.id_of(&archive);
    rig.app().open_info(id);
    rig.until("info loaded", |app| matches!(&app.dialog, Dialog::Info { state: tn_gui::app::InfoState::Loaded(_), .. }));
    rig.shot(&format!("11-info-archive-{tag}"));

    // compressing the book again: its .tnc exists, so the app asks
    rig.app().close_dialog();
    rig.app().clear_finished_jobs();
    rig.app().click_row(book, false, false);
    rig.app().request(Op::Compress);
    rig.app().confirm_start();
    assert!(matches!(rig.app().dialog, Dialog::Conflict(_)));
    rig.shot(&format!("12-already-exists-{tag}"));

    // extracting an archive: where it goes, and a time range (first extraction on this device)
    rig.app().close_dialog();
    rig.app().clear_selection();
    rig.app().click_row(id, false, false);
    rig.app().request(Op::Extract);
    rig.until("confirmation", |app| matches!(app.dialog, Dialog::Confirm(_)));
    assert!(matches!(&rig.app().dialog, Dialog::Confirm(p) if matches!(p.estimate, tn_gui::app::PlanEstimate::Known { upto: Some(_), .. })));
    rig.shot(&format!("13-confirm-extract-{tag}"));
}

/// An archive job on a card whose memory is short, and the device list of a Windows machine
/// (every card once per graphics API).
fn more_screens(dark: bool) {
    use tn_gui::device::{order_devices, DeviceInfo, DeviceKind};
    let tag = if dark { "dark" } else { "light" };
    let devices = order_devices(
        vec![
            DeviceInfo::gpu("NVIDIA GeForce RTX 5060", "Dx12", DeviceKind::DiscreteGpu, "NVIDIA 32.0.15.8097"),
            DeviceInfo::gpu("NVIDIA GeForce RTX 5060", "Vulkan", DeviceKind::DiscreteGpu, "NVIDIA 580.97"),
            DeviceInfo::gpu("Intel(R) UHD Graphics 770", "Dx12", DeviceKind::IntegratedGpu, "Intel 32.0.101.6078"),
            DeviceInfo::gpu("Intel(R) UHD Graphics 770", "Vulkan", DeviceKind::IntegratedGpu, "Intel 101.6078"),
        ],
        DeviceInfo::cpu(16),
    );
    let mut rig = Rig::new(&format!("more-screens-{tag}"), dark, MockOptions { devices, streams_limit: Some(8), ..MockOptions::manual() }).with_known_speed();
    let all = fill(&mut rig);
    let (book, letters) = (rig.id_of(&all[0]), rig.id_of(&all[3]));
    rig.app().click_row(letters, false, false);
    rig.app().click_row(book, true, false);
    rig.app().request(Op::Compress);
    rig.app().set_together(true);
    rig.app().confirm_start();
    rig.until("job running", |app| app.queue.running().is_some());
    rig.tick(40.0);
    work(&mut rig, 0.02, 0.31, 60);
    let snap = rig.app().queue.running().unwrap().snap.clone();
    assert!(matches!(&snap.entry, Some((_, 5, path)) if path == "Moby Dick.txt"), "{:?}", snap.entry);
    assert_eq!((snap.streams, snap.streams_wanted), (8, 32));
    rig.app().notice = None;
    rig.shot(&format!("14-archive-progress-{tag}"));
    rig.mock.finish();
    rig.until("done", |app| !app.queue.has_active());

    // "Automatic" means the Vulkan entry of the best card, wherever the system lists it
    assert_eq!(rig.app().current_device().unwrap().label(), "NVIDIA GeForce RTX 5060 — Vulkan");
    rig.app().notice = None;
    rig.frames(2);
    rig.harness.get_by_role(egui::accesskit::Role::ComboBox).click();
    rig.frames(4);
    rig.shot(&format!("15-devices-two-backends-{tag}"));
}

#[test]
fn more_screens_dark() {
    more_screens(true);
}

#[test]
fn more_screens_light() {
    more_screens(false);
}

#[test]
fn screens_dark() {
    screens(true);
}

#[test]
fn screens_light() {
    screens(false);
}
