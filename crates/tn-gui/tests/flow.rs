//! Clicking through the window (simulated backend, drawn without a display), on temporary
//! folders. The simulated backend stores the real bytes, so what comes out can be compared.

mod common;
use common::Rig;
use egui_kittest::kittest::Queryable as _;
use std::path::Path;
use std::sync::Arc;
use std::time::{Duration, Instant};
use tn_gui::app::{Dialog, Exists, PlanEstimate};
use tn_gui::backend::mock::{ManualState, MockOptions};
use tn_gui::backend::{Op, Phase};
use tn_gui::device::{DeviceChoice, DeviceInfo, DeviceKind};
use tn_gui::jobs::JobState;
use tn_gui::location::Location;
use tn_gui::picker::ScriptedPicker;
use tn_gui::shell::FakeShell;

fn click(rig: &mut Rig, label: &str) {
    // a dialog finds its size and place over a few frames
    rig.frames(6);
    rig.harness.get_by_label(label).click();
    rig.frames(3);
}

fn key(rig: &mut Rig, k: egui::Key) {
    rig.harness.key_press(k);
    rig.frames(2);
}

fn plan(rig: &mut Rig) -> tn_gui::app::Plan {
    match rig.app().dialog.clone() {
        Dialog::Confirm(p) => *p,
        other => panic!("the dialog should be open, not {other:?}"),
    }
}

fn selected(rig: &mut Rig) -> Vec<String> {
    rig.app().explorer.selected_items().map(|i| i.name.clone()).collect()
}

/// Wait for the dialog's files to be looked at.
fn looked_at(rig: &mut Rig) {
    rig.until("looked at", |app| matches!(&app.dialog, Dialog::Confirm(p) if !p.scanning()));
    rig.frames(2);
}

fn idle(rig: &mut Rig) {
    rig.until("jobs done", |app| !app.queue.has_active() && !app.queue.jobs.is_empty());
    rig.settle();
}

fn tree(d: &Path) {
    let w = |p: &str, n: usize| {
        let p = d.join(p);
        std::fs::create_dir_all(p.parent().unwrap()).unwrap();
        std::fs::write(p, tn_gui::testutil::sample_text(n)).unwrap();
    };
    w("Letters/a.txt", 4_000);
    w("Letters/2019/b.txt", 6_000);
    w("Letters/2019/c.txt", 1_500);
    w("notes.txt", 9_000);
    std::fs::write(d.join("photo.jpg"), [0xFFu8, 0xD8, 0xFF, 0xE0, 1, 2, 3, 4, 5, 6]).unwrap();
}

#[test]
fn browse_compress_open_and_extract_selected() {
    let mut rig = Rig::with("flow-explorer", true, MockOptions::instant(), tree).with_known_speed();
    assert_eq!(rig.names(), ["Letters", "notes.txt", "photo.jpg"], "folders first, then files by name");
    assert_eq!(rig.app().explorer.address, "/home/anna/Documents");

    // browse into Letters and back up: the folder we came from is selected
    let r = rig.row("Letters");
    rig.app().open_row(r);
    rig.settle();
    assert_eq!(rig.names(), ["2019", "a.txt"]);
    key(&mut rig, egui::Key::Backspace);
    rig.settle();
    assert_eq!(selected(&mut rig), ["Letters"]);

    // select two things and Add
    rig.select(&["Letters", "notes.txt"]);
    click(&mut rig, "Add");
    looked_at(&mut rig);
    let p = plan(&mut rig);
    assert_eq!(p.op, Op::Compress);
    assert!(p.is_together() && p.name == "Documents.tnc", "named after the folder they are in: {}", p.name);
    assert_eq!(p.total_bytes(), 4_000 + 6_000 + 1_500 + 9_000);
    assert!(matches!(p.estimate, PlanEstimate::Known { .. }), "{:?}", p.estimate);
    click(&mut rig, "Compress");
    idle(&mut rig);
    let tnc = rig.dir.join("Documents.tnc");
    assert!(tnc.exists() && !rig.dir.join("Documents.tnc.part").exists());
    // the new file shows up in the list, selected, with the keyboard on it
    assert_eq!(selected(&mut rig), ["Documents.tnc"]);

    // Enter opens it like a folder
    key(&mut rig, egui::Key::Enter);
    rig.settle();
    assert!(rig.app().explorer.location.is_archive());
    assert_eq!(rig.names(), ["Letters", "notes.txt"]);
    assert!(rig.app().explorer.address.ends_with("Documents.tnc"), "{}", rig.app().explorer.address);
    rig.shot("flow-inside-archive");
    let r = rig.row("Letters");
    rig.app().open_row(r);
    rig.settle();
    assert_eq!(rig.names(), ["2019", "a.txt"]);
    assert!(rig.app().explorer.address.ends_with(&format!("Documents.tnc{}Letters", std::path::MAIN_SEPARATOR)));
    // folders inside show what is in them
    let r = rig.row("2019");
    assert_eq!(rig.app().explorer.item_at(r).unwrap().size, Some(7_500));

    // extract two of them to a folder chosen with Browse…
    let out = rig.base.join("Out");
    rig.app().picker = Some(Box::new(ScriptedPicker { files: vec![], folder: Some(out.clone()) }));
    rig.select(&["a.txt", "2019"]);
    click(&mut rig, "Extract");
    looked_at(&mut rig);
    let p = plan(&mut rig);
    assert_eq!(p.op, Op::Extract);
    assert!(!p.own_folder, "chosen entries go straight into the destination");
    assert_eq!(p.total_bytes(), 4_000 + 7_500);
    click(&mut rig, "Browse…");
    assert_eq!(plan(&mut rig).dest, "/home/anna/Out");
    assert_eq!(plan(&mut rig).dest_dir(), out);
    rig.shot("flow-extract-dialog");
    key(&mut rig, egui::Key::Enter);
    idle(&mut rig);
    let same = |a: &Path, b: &Path| std::fs::read(a).unwrap() == std::fs::read(b).unwrap();
    assert!(same(&out.join("a.txt"), &rig.dir.join("Letters/a.txt")));
    assert!(same(&out.join("2019/b.txt"), &rig.dir.join("Letters/2019/b.txt")));
    assert!(same(&out.join("2019/c.txt"), &rig.dir.join("Letters/2019/c.txt")));
    assert!(!out.join("notes.txt").exists() && !out.join("Letters").exists(), "only what was chosen");
    assert_eq!(rig.app().config.recent_destinations[0], out, "remembered");

    // Up leaves the archive, onto the archive itself
    key(&mut rig, egui::Key::Backspace);
    rig.settle();
    key(&mut rig, egui::Key::Backspace);
    rig.settle();
    let here = Location::Dir(rig.dir.clone());
    assert_eq!(rig.app().explorer.location, here);
    assert_eq!(selected(&mut rig), ["Documents.tnc"]);
}

#[test]
fn extracting_over_existing_files_asks_and_never_overwrites_silently() {
    let mut rig = Rig::with("flow-conflicts", false, MockOptions::instant(), tree).with_known_speed();
    rig.select(&["Letters"]);
    rig.app().compress_selection();
    looked_at(&mut rig);
    rig.app().confirm_start();
    idle(&mut rig);
    let original = std::fs::read(rig.dir.join("Letters/a.txt")).unwrap();
    // Extract here: the archive holds one folder, so it goes right here, onto Letters/
    rig.select(&["Letters.tnc"]);
    rig.app().extract_here();
    rig.until("asked", |app| matches!(app.dialog, Dialog::Conflict(_)));
    let Dialog::Conflict(p) = rig.app().dialog.clone() else { unreachable!() };
    assert_eq!(p.conflicts.len(), 3, "the three files are in the way: {:?}", p.conflicts);
    rig.shot("flow-conflict");
    // keep both: new names, the old files untouched
    rig.app().resolve_conflict(Exists::KeepBoth);
    idle(&mut rig);
    assert!(rig.dir.join("Letters/a (2).txt").exists() && rig.dir.join("Letters/2019/b (2).txt").exists());
    assert_eq!(std::fs::read(rig.dir.join("Letters/a.txt")).unwrap(), original);
    assert_eq!(std::fs::read(rig.dir.join("Letters/a (2).txt")).unwrap(), original);
    // skip: only what is missing
    std::fs::remove_file(rig.dir.join("Letters/2019/c.txt")).unwrap();
    rig.app().refresh();
    rig.settle();
    rig.select(&["Letters.tnc"]);
    rig.app().extract_here();
    rig.until("asked", |app| matches!(app.dialog, Dialog::Conflict(_)));
    rig.app().resolve_conflict(Exists::Skip);
    rig.until("done", |app| !app.queue.has_active());
    assert!(rig.dir.join("Letters/2019/c.txt").exists(), "the missing one came back");
    assert!(!rig.dir.join("Letters/a (3).txt").exists());
    // replace: chosen in the dialog beforehand
    std::fs::write(rig.dir.join("Letters/a.txt"), b"changed").unwrap();
    rig.select(&["Letters.tnc"]);
    rig.app().extract_selection();
    looked_at(&mut rig);
    if let Dialog::Confirm(p) = &mut rig.app().dialog {
        p.on_exists = Exists::Replace;
        p.own_folder = false;
    }
    rig.app().confirm_start();
    rig.until("done", |app| !app.queue.has_active());
    assert_eq!(std::fs::read(rig.dir.join("Letters/a.txt")).unwrap(), original);
}

#[test]
fn delete_rename_and_new_folder() {
    let mut rig = Rig::with("flow-files", true, MockOptions::instant(), tree);
    // delete: asked first, then into the (test) trash
    rig.select(&["photo.jpg"]);
    key(&mut rig, egui::Key::Delete);
    assert!(matches!(rig.app().dialog, Dialog::Delete { .. }));
    rig.shot("flow-delete");
    click(&mut rig, "Move to Trash");
    rig.until("trashed", |app| !app.explorer.items.iter().any(|i| i.name == "photo.jpg"));
    assert!(rig.base.join(".trash/photo.jpg").exists() && !rig.dir.join("photo.jpg").exists());
    // no trash: asked again before deleting for good
    rig.app().shell = Arc::new(FakeShell::new(None));
    rig.select(&["notes.txt"]);
    rig.app().delete_selection();
    rig.app().confirm_delete();
    rig.until("asked again", |app| matches!(app.dialog, Dialog::DeletePermanently { .. }));
    assert!(rig.dir.join("notes.txt").exists(), "nothing is deleted without the second answer");
    rig.shot("flow-delete-permanently");
    click(&mut rig, "Delete permanently");
    rig.settle();
    assert!(!rig.dir.join("notes.txt").exists());

    // rename with F2: a name that is taken is refused
    std::fs::write(rig.dir.join("other.txt"), b"x").unwrap();
    rig.app().refresh();
    rig.settle();
    rig.select(&["other.txt"]);
    key(&mut rig, egui::Key::F2);
    assert!(matches!(rig.app().dialog, Dialog::Rename { .. }), "F2 renames");
    if let Dialog::Rename { name, .. } = &mut rig.app().dialog {
        *name = "Letters".into();
    }
    rig.app().confirm_rename();
    assert!(matches!(&rig.app().dialog, Dialog::Rename { error: Some(_), .. }));
    if let Dialog::Rename { name, .. } = &mut rig.app().dialog {
        *name = "renamed.txt".into();
    }
    rig.app().confirm_rename();
    rig.settle();
    assert!(rig.dir.join("renamed.txt").exists() && !rig.dir.join("other.txt").exists());
    assert_eq!(selected(&mut rig), ["renamed.txt"]);
    // new folder
    rig.app().start_new_folder();
    rig.app().confirm_new_folder();
    rig.settle();
    assert!(rig.dir.join("New folder").is_dir());
    assert_eq!(selected(&mut rig), ["New folder"]);
}

#[test]
fn keyboard_type_to_find_hidden_files_and_sorting() {
    let mut rig = Rig::with("flow-keys", false, MockOptions::instant(), |d| {
        tree(d);
        std::fs::write(d.join(".secret"), b"s").unwrap();
        common::hide(&d.join(".secret"));
        std::fs::write(d.join("nuts.txt"), b"n").unwrap();
    });
    assert!(!rig.names().contains(&".secret".to_string()), "hidden files are off by default");
    rig.harness.event(egui::Event::Text("nu".into()));
    rig.frames(2);
    assert_eq!(selected(&mut rig), ["nuts.txt"]);
    key(&mut rig, egui::Key::ArrowUp);
    assert_eq!(selected(&mut rig), ["notes.txt"]);
    rig.harness.key_press_modifiers(egui::Modifiers::SHIFT, egui::Key::ArrowDown);
    rig.frames(2);
    assert_eq!(rig.app().explorer.selected_count(), 2);
    rig.harness.key_press_modifiers(egui::Modifiers::COMMAND, egui::Key::A);
    rig.frames(2);
    assert_eq!(rig.app().explorer.selected_count(), 4);
    rig.app().set_show_hidden(true);
    assert!(rig.names().contains(&".secret".to_string()));
    // a click on a column title sorts by it; a second one turns the order round
    click(&mut rig, "Size");
    assert_eq!(rig.names().last().unwrap(), "notes.txt", "{:?}", rig.names());
    click(&mut rig, "Size");
    assert_eq!(rig.names()[1], "notes.txt", "{:?}", rig.names());
    // the address bar takes a folder
    rig.app().explorer.address = rig.dir.join("Letters").to_string_lossy().to_string();
    rig.app().go_to_address();
    rig.settle();
    assert_eq!(rig.names(), ["2019", "a.txt"]);
    rig.app().go_back();
    rig.settle();
    let here = Location::Dir(rig.dir.clone());
    assert_eq!(rig.app().explorer.location, here);
    rig.app().go_forward();
    rig.settle();
    assert_eq!(rig.names(), ["2019", "a.txt"]);
}

#[test]
fn view_a_file_inside_an_archive_and_test_it() {
    let mut rig = Rig::with("flow-view", true, MockOptions::instant(), tree);
    rig.select(&["notes.txt"]);
    rig.app().compress_selection();
    looked_at(&mut rig);
    rig.app().confirm_start();
    idle(&mut rig);
    // a single-file .tnc shows its one file, named after it
    let r = rig.row("notes.txt.tnc");
    rig.app().open_row(r);
    rig.settle();
    assert_eq!(rig.names(), ["notes.txt"]);
    let r = rig.row("notes.txt");
    rig.app().open_row(r);
    rig.until("viewed", |app| app.queue.jobs.len() == 2 && !app.queue.has_active());
    let opened = rig.shell.calls().into_iter().find(|c| c.starts_with("open ")).expect("handed to the system");
    let path = Path::new(&opened[5..]).to_path_buf();
    assert!(path.starts_with(rig.app().view_dir()), "{opened}");
    assert_eq!(std::fs::read(&path).unwrap(), std::fs::read(rig.dir.join("notes.txt")).unwrap());
    // Test: everything decoded, nothing written
    rig.app().go_up();
    rig.settle();
    rig.select(&["notes.txt.tnc"]);
    let before = std::fs::read_dir(&rig.dir).unwrap().count();
    rig.app().test_selection();
    looked_at(&mut rig);
    rig.app().confirm_start();
    rig.until("tested", |app| !app.queue.has_active());
    assert!(matches!(rig.app().queue.jobs.last().unwrap().state, JobState::Done(_)));
    assert_eq!(std::fs::read_dir(&rig.dir).unwrap().count(), before);
    // a damaged one is reported
    let tnc = rig.dir.join("notes.txt.tnc");
    let mut bytes = std::fs::read(&tnc).unwrap();
    // past the magic line and the header line: inside the stored data
    let at = 8 + bytes[8..].iter().position(|&b| b == b'\n').unwrap() + 20;
    bytes[at] ^= 0x55;
    std::fs::write(&tnc, bytes).unwrap();
    rig.app().refresh();
    rig.settle();
    rig.select(&["notes.txt.tnc"]);
    rig.app().test_selection();
    rig.until("looked at", |app| matches!(&app.dialog, Dialog::Confirm(p) if !p.scanning()) || matches!(app.dialog, Dialog::Error(_)));
    if matches!(rig.app().dialog, Dialog::Confirm(_)) {
        rig.app().confirm_start();
        rig.until("tested", |app| !app.queue.has_active());
        let n = rig.app().queue.jobs.len();
        let last = rig.app().queue.jobs.last().unwrap();
        assert!(matches!(last.state, JobState::Failed(_)), "the damage is found: {n} {:?} {:?}", last.spec.op, last.state);
    }
    let view_dir = rig.app().view_dir().to_path_buf();
    rig.app().shutdown();
    assert!(!view_dir.exists(), "temporary copies are removed at the end");
}

#[test]
fn dropping_a_tnc_opens_it_and_anything_else_offers_compressing() {
    let mut rig = Rig::with("flow-drop", false, MockOptions::instant(), tree);
    let tnc = rig.mock_tnc("old.tnc", 30_000, 3_000, &[("Mail/", 0), ("Mail/one.txt", 10_000), ("Mail/two.txt", 20_000)]);
    rig.app().drop_paths(std::slice::from_ref(&tnc));
    rig.settle();
    assert_eq!(rig.app().explorer.location, Location::archive(&tnc, ""));
    assert_eq!(rig.names(), ["Mail"]);
    let notes = rig.dir.join("notes.txt");
    rig.app().drop_paths(&[notes, tnc]);
    assert!(matches!(&rig.app().dialog, Dialog::Confirm(p) if p.op == Op::Compress && p.items.len() == 2));
}

#[test]
fn cancel_leaves_nothing_behind() {
    let mut rig = Rig::with("flow-cancel", false, MockOptions::manual(), |d| std::fs::write(d.join("novel.txt"), tn_gui::testutil::sample_text(300_000)).unwrap()).with_known_speed();
    rig.select(&["novel.txt"]);
    rig.app().compress_selection();
    looked_at(&mut rig);
    rig.app().confirm_start();
    rig.until("running", |app| app.queue.running().is_some());
    rig.mock.set(ManualState { phase: Phase::Working, fraction: 0.4, model_secs: 9.0, coder_secs: 0.5, host_secs: 0.5, download: (0, 0) });
    rig.tick(1.0);
    rig.shot("flow-compressing");
    click(&mut rig, "Cancel");
    rig.until("cancelled", |app| !app.queue.has_active());
    assert_eq!(rig.app().queue.jobs[0].state, JobState::Cancelled);
    let left: Vec<_> = std::fs::read_dir(&rig.dir).unwrap().map(|e| e.unwrap().file_name()).collect();
    assert_eq!(left.len(), 1, "only the original remains: {left:?}");
}

fn iris() -> Vec<DeviceInfo> {
    tn_gui::device::order_devices(
        vec![
            DeviceInfo::gpu("Intel(R) Iris(R) Plus Graphics", "Dx12", DeviceKind::IntegratedGpu, "Intel"),
            DeviceInfo::gpu("Intel(R) Iris(R) Plus Graphics", "Vulkan", DeviceKind::IntegratedGpu, "Intel"),
        ],
        DeviceInfo::cpu(8),
    )
}

#[test]
fn a_measurement_that_never_returns_does_not_trap_the_user() {
    let opts = MockOptions { devices: iris(), hang_on: Some("DirectX 12".into()), ..MockOptions::instant() };
    let mut rig = Rig::with("flow-hang", true, opts, tree);
    // DirectX 12 of a card that also has Vulkan: hidden unless asked for
    let shown: Vec<String> = tn_gui::device::shown_devices(&rig.app().devices, false).iter().map(|d| tn_gui::device::menu_label(d)).collect();
    assert_eq!(shown, ["Intel(R) Iris(R) Plus Graphics — Vulkan", "CPU — 8 threads"]);
    rig.app().config.show_experimental_backends = true;
    rig.app().set_device(DeviceChoice::Gpu("Intel(R) Iris(R) Plus Graphics — DirectX 12".into()));
    rig.select(&["notes.txt"]);
    rig.app().compress_selection();
    looked_at(&mut rig);
    let start = Instant::now();
    while rig.mock.hung() == 0 {
        rig.tick(0.01);
        assert!(start.elapsed() < Duration::from_secs(10), "measuring should have begun");
        std::thread::sleep(Duration::from_millis(2));
    }
    rig.tick(0.1);
    assert!(rig.app().is_calibrating() && !rig.app().calibration_stalled());
    rig.tick(61.0);
    assert!(rig.app().calibration_stalled(), "after a minute without progress it says so");
    rig.shot("flow-measuring-stuck");
    // "Use another device": the stuck thread is given up on, a fresh one measures the CPU
    rig.app().use_device_instead(DeviceChoice::Cpu);
    assert!(!rig.app().is_calibrating(), "the dialog no longer waits for the stuck device");
    rig.tick(2.5);
    assert_eq!(rig.app().worker_restarts(), 1);
    rig.until("measured", |app| matches!(&app.dialog, Dialog::Confirm(p) if matches!(p.estimate, PlanEstimate::Known { .. })));
    assert_eq!(rig.app().current_device().unwrap().kind, DeviceKind::Cpu);
    rig.app().confirm_start();
    idle(&mut rig);
    assert!(rig.dir.join("notes.txt.tnc").exists(), "the new worker does the job");

    // stuck again, then the window closes: no waiting for the driver
    rig.app().set_device(DeviceChoice::Gpu("Intel(R) Iris(R) Plus Graphics — DirectX 12".into()));
    rig.app().start_calibration();
    let start = Instant::now();
    while rig.mock.hung() < 2 {
        rig.tick(0.01);
        assert!(start.elapsed() < Duration::from_secs(10));
        std::thread::sleep(Duration::from_millis(2));
    }
    let t = Instant::now();
    rig.app().shutdown();
    assert!(t.elapsed() < Duration::from_secs(2), "shutdown took {:?}", t.elapsed());
    rig.mock.release();
}

#[test]
fn fifty_thousand_rows_draw_quickly() {
    let mut rig = Rig::new("flow-big", false, MockOptions::instant());
    let items: Vec<tn_gui::browse::Item> = (0..50_000)
        .map(|i| {
            let name = format!("file{i:05}.txt");
            let mut it = tn_gui::browse::Item::new(name.clone(), rig.dir.join(&name), String::new(), tn_gui::browse::ItemKind::File);
            it.size = Some(i as u64 * 7);
            it.modified = Some(1_796_000_000 + i as i64);
            it
        })
        .collect();
    let loc = rig.app().explorer.location.clone();
    rig.app().explorer.set_listing(loc, items, tn_gui::explorer::NavKind::Refresh, &[]);
    rig.frames(3);
    let t = Instant::now();
    rig.app().explorer.select_all();
    rig.app().sort_by(tn_gui::browse::SortKey::Size);
    rig.frames(10);
    // [INDICATIVE] only: a software-rendered test harness on a shared machine
    let per_frame = t.elapsed() / 10;
    eprintln!("50,000 rows: about {per_frame:?} per frame (sorting included) [INDICATIVE]");
    assert!(per_frame < Duration::from_millis(500));
    rig.shot("flow-50k");
}
