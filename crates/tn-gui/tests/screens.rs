//! Renders the screenshots in `docs/screenshots` (both themes) from a scripted session on
//! the simulated backend: `scripts/gui-test.sh --test screens`.

mod common;
use common::Rig;
use egui_kittest::kittest::Queryable as _;
use std::path::Path;
use tn_gui::app::Dialog;
use tn_gui::backend::mock::{ManualState, MockOptions};
use tn_gui::backend::Phase;
use tn_gui::device::{DeviceChoice, DeviceInfo, DeviceKind};
use tn_gui::errors::UserError;

fn looked_at(rig: &mut Rig) {
    rig.until("looked at", |app| matches!(&app.dialog, Dialog::Confirm(p) if !p.scanning()));
}

/// A folder as people have them: subfolders, texts, photos, an earlier archive.
fn documents(d: &Path) {
    let text = |p: &str, n: usize| {
        let p = d.join(p);
        std::fs::create_dir_all(p.parent().unwrap()).unwrap();
        std::fs::write(p, tn_gui::testutil::sample_text(n)).unwrap();
    };
    text("Letters/2019/to-grandma.txt", 6_200);
    text("Letters/2020/thanks.txt", 3_100);
    text("Letters/2021/notes.md", 2_000);
    text("Recipes/bread.txt", 4_400);
    text("Recipes/soup.txt", 2_900);
    text("Thesis/chapter-1.tex", 61_000);
    text("Thesis/chapter-2.tex", 48_000);
    text("Thesis/bibliography.bib", 12_500);
    std::fs::create_dir_all(d.join("Photos")).unwrap();
    text("War and Peace.txt", 182_000);
    text("meeting-notes.md", 8_300);
    text("server.log", 96_000);
    text("todo.txt", 640);
    text(".bash_history", 3_000);
    common::hide(&d.join(".bash_history"));
    let bin = |p: &str, n: usize| {
        let mut x = 0x2545F4914F6CDD1Du64;
        let data: Vec<u8> = (0..n)
            .map(|_| {
                x ^= x << 13;
                x ^= x >> 7;
                x ^= x << 17;
                (x >> 24) as u8
            })
            .collect();
        std::fs::write(d.join(p), data).unwrap();
    };
    bin("holiday.jpg", 2_400_000);
    bin("budget.xlsx", 38_000);
}

fn rig(name: &str, dark: bool, opts: MockOptions) -> Rig {
    Rig::with(name, dark, opts, documents).with_known_speed()
}

fn screens(dark: bool) {
    let tag = if dark { "dark" } else { "light" };
    let mut rig = rig(&format!("screens-{tag}"), dark, MockOptions::instant());
    // an archive made earlier, to browse into
    rig.select(&["Letters", "Recipes"]);
    rig.app().compress_selection();
    looked_at(&mut rig);
    if let Dialog::Confirm(p) = &mut rig.app().dialog {
        p.name = "Old letters.tnc".into();
    }
    rig.app().confirm_start();
    rig.until("made", |app| !app.queue.has_active());
    rig.app().clear_finished_jobs();
    rig.settle();
    rig.tick(10.0);
    rig.select(&["Thesis", "War and Peace.txt", "meeting-notes.md"]);
    rig.shot(&format!("01-explorer-{tag}"));

    // the File menu
    rig.harness.get_by_label("File").click();
    rig.frames(3);
    rig.shot(&format!("02-menu-{tag}"));
    rig.harness.key_press(egui::Key::Escape);
    rig.frames(3);

    // the context menu of a row
    rig.harness.get_by_label("War and Peace.txt").click_secondary();
    rig.frames(4);
    rig.shot(&format!("03-context-menu-{tag}"));
    rig.harness.key_press(egui::Key::Escape);
    rig.frames(3);

    // Add to archive
    rig.select(&["Thesis", "War and Peace.txt", "meeting-notes.md"]);
    rig.app().compress_selection();
    looked_at(&mut rig);
    rig.shot(&format!("04-add-to-archive-{tag}"));
    rig.app().close_dialog();

    // inside the archive
    let r = rig.row("Old letters.tnc");
    rig.app().open_row(r);
    rig.settle();
    let r = rig.row("Letters");
    rig.app().open_row(r);
    rig.settle();
    rig.select(&["2019", "2021"]);
    rig.shot(&format!("05-inside-archive-{tag}"));

    // Extraction path and options, for the two chosen folders
    rig.app().extract_selection();
    looked_at(&mut rig);
    rig.shot(&format!("06-extract-dialog-{tag}"));
    rig.app().close_dialog();

    // the archive's information
    rig.app().go_up();
    rig.settle();
    let tnc = rig.dir.join("Old letters.tnc");
    rig.app().open_info(&tnc);
    rig.until("read", |app| matches!(&app.dialog, Dialog::Info { state: tn_gui::app::InfoState::Loaded(_), .. }));
    rig.shot(&format!("07-info-{tag}"));
    rig.app().close_dialog();

    // extracting onto files that are there: asked first
    rig.app().go_up();
    rig.settle();
    rig.select(&["Old letters.tnc"]);
    rig.app().extract_selection();
    looked_at(&mut rig);
    if let Dialog::Confirm(p) = &mut rig.app().dialog {
        p.own_folder = false;
    }
    rig.app().confirm_start();
    rig.frames(2);
    rig.shot(&format!("08-already-exists-{tag}"));
    rig.app().close_dialog();

    // delete: into the trash, asked first
    rig.select(&["todo.txt", "server.log"]);
    rig.app().delete_selection();
    rig.shot(&format!("09-delete-{tag}"));
    rig.app().close_dialog();

    // settings
    rig.app().dialog = Dialog::Settings;
    rig.shot(&format!("10-settings-{tag}"));
    rig.app().close_dialog();

    // properties of an ordinary file
    rig.select(&["holiday.jpg"]);
    rig.app().info_selection();
    rig.shot(&format!("11-properties-{tag}"));
    rig.app().close_dialog();

    // a plain-words error
    rig.app().dialog = Dialog::Error(Box::new(UserError::from_format(&tn_codec::FormatError::Corrupt("block 3 (original bytes 12582912..16777216): payload checksum mismatch".into()))));
    rig.shot(&format!("12-error-{tag}"));
    rig.app().close_dialog();
    rig.app().set_show_hidden(true);
    rig.shot(&format!("13-hidden-files-{tag}"));
}

fn progress(dark: bool) {
    let tag = if dark { "dark" } else { "light" };
    let mut rig = rig(&format!("screens-progress-{tag}"), dark, MockOptions::manual());
    rig.select(&["Thesis"]);
    rig.app().compress_selection();
    looked_at(&mut rig);
    rig.app().confirm_start();
    rig.until("running", |app| app.queue.running().is_some());
    for k in 1..=12 {
        rig.mock.set(ManualState { phase: Phase::Working, fraction: 0.03 * k as f64, model_secs: 0.9 * k as f64, coder_secs: 0.05 * k as f64, host_secs: 0.05 * k as f64, download: (0, 0) });
        rig.tick(1.0);
        rig.frames(1);
    }
    rig.shot(&format!("14-compressing-{tag}"));
    rig.mock.finish();
    rig.until("done", |app| !app.queue.has_active());
    rig.settle();
    rig.shot(&format!("15-finished-{tag}"));
}

fn stuck(dark: bool) {
    let tag = if dark { "dark" } else { "light" };
    let devices = tn_gui::device::order_devices(
        vec![DeviceInfo::gpu("Intel(R) Iris(R) Plus Graphics", "Dx12", DeviceKind::IntegratedGpu, "Intel"), DeviceInfo::gpu("Intel(R) Iris(R) Plus Graphics", "Vulkan", DeviceKind::IntegratedGpu, "Intel")],
        DeviceInfo::cpu(8),
    );
    let opts = MockOptions { devices, hang_on: Some("DirectX 12".into()), ..MockOptions::instant() };
    let mut rig = Rig::with(&format!("screens-stuck-{tag}"), dark, opts, documents);
    rig.app().config.show_experimental_backends = true;
    rig.app().set_device(DeviceChoice::Gpu("Intel(R) Iris(R) Plus Graphics — DirectX 12".into()));
    rig.select(&["meeting-notes.md"]);
    rig.app().compress_selection();
    looked_at(&mut rig);
    while rig.mock.hung() == 0 {
        rig.tick(0.01);
        std::thread::sleep(std::time::Duration::from_millis(2));
    }
    rig.tick(0.1);
    rig.tick(64.0);
    rig.shot(&format!("16-measuring-stuck-{tag}"));
    rig.app().close_dialog();
    rig.tick(3.0);
    rig.mock.release();
}

#[test]
fn screens_dark() {
    screens(true);
}

#[test]
fn screens_light() {
    screens(false);
}

#[test]
fn progress_dark() {
    progress(true);
}

#[test]
fn progress_light() {
    progress(false);
}

#[test]
fn stuck_dark() {
    stuck(true);
}

#[test]
fn stuck_light() {
    stuck(false);
}
