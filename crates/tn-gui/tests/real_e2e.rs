//! The real thing, without a window: the app's own logic drives tn-codec / tn-runtime on the
//! CPU with the real SmolLM2 model (`TURBONACRITH_MODEL_DIR`, else the per-user cache), compresses
//! a small text file and a folder, extracts them again and compares every byte. Skipped with a
//! note when the model is not there (tests never download it). The text is `TN_TEST_SAMPLE`
//! (at least 2,000 bytes), else `tests/golden/v1/streams.orig`.

use std::path::{Path, PathBuf};
use std::time::{Duration, Instant};
use tn_gui::app::{App, Dialog, PlanEstimate};
use tn_gui::backend::real::RealBackend;
use tn_gui::backend::CodecBackend;
use tn_gui::config::ConfigStore;
use tn_gui::explorer::NavKind;
use tn_gui::location::Location;
use tn_gui::device::DeviceChoice;
use tn_gui::jobs::JobState;

/// The text file to compress: `TN_TEST_SAMPLE`, else a golden original of the repository.
fn sample() -> PathBuf {
    std::env::var_os("TN_TEST_SAMPLE").filter(|v| !v.is_empty()).map(PathBuf::from).unwrap_or_else(|| Path::new(env!("CARGO_MANIFEST_DIR")).join("../../tests/golden/v1/streams.orig"))
}

/// The model folder if the model is complete there: `TURBONACRITH_MODEL_DIR`, else the runtime's cache.
fn installed_model() -> Option<PathBuf> {
    use tn_runtime::model_store as ms;
    let spec = ms::by_name(ms::DEFAULT_MODEL).ok()?;
    let env = std::env::var_os("TURBONACRITH_MODEL_DIR").filter(|v| !v.is_empty()).map(PathBuf::from);
    let (dir, _) = ms::resolve_dir(env.as_deref(), spec).ok()?;
    ms::missing_files(&dir, spec).is_empty().then_some(dir)
}

struct Run {
    app: App,
    start: Instant,
    /// the files the last job's progress passed (archives)
    entries: Vec<(u64, u64, String)>,
}

impl Run {
    fn tick(&mut self) {
        self.app.tick(self.start.elapsed().as_secs_f64());
    }
    fn until(&mut self, what: &str, limit_secs: u64, done: impl Fn(&App) -> bool) {
        let t = Instant::now();
        loop {
            self.tick();
            if done(&self.app) {
                return;
            }
            assert!(t.elapsed() < Duration::from_secs(limit_secs), "timed out waiting for: {what}");
            std::thread::sleep(Duration::from_millis(20));
        }
    }
    /// Show a place in the list and wait for it.
    fn go(&mut self, loc: Location) {
        self.app.navigate(loc, NavKind::New, Vec::new());
        self.until("the listing", 30, |app| app.explorer.loading.is_none());
    }
    fn select(&mut self, names: &[&str]) {
        let names: Vec<String> = names.iter().map(|s| s.to_string()).collect();
        self.app.explorer.select_names(&names);
        assert_eq!(self.app.explorer.selected_count(), names.len(), "{names:?} in {:?}", self.app.explorer.items.iter().map(|i| &i.name).collect::<Vec<_>>());
    }
    /// The dialog is open: wait for the estimate, set the destination, start, wait for the
    /// end; returns the outputs.
    fn run(&mut self, dest: Option<&Path>) -> Vec<PathBuf> {
        self.app.clear_finished_jobs();
        // folders and .tnc files are looked at in the background first
        self.until("the dialog", 30, |app| matches!(&app.dialog, Dialog::Confirm(p) if !p.scanning()));
        // the first time, the device's speed is measured (model load + about a second)
        self.until("the time estimate", 180, |app| matches!(&app.dialog, Dialog::Confirm(p) if !matches!(p.estimate, PlanEstimate::Measuring)));
        if let Dialog::Confirm(p) = &mut self.app.dialog {
            println!("estimate for {:?}: {:?}", p.op, p.estimate);
            assert!(matches!(p.estimate, PlanEstimate::Known { .. }), "{:?}", p.estimate);
            if let Some(d) = dest {
                p.dest = d.to_string_lossy().to_string();
            }
        }
        self.app.confirm_start();
        assert_eq!(self.app.dialog, Dialog::None, "no name clash expected");
        let mut seen_phases = Vec::new();
        self.entries.clear();
        let t = Instant::now();
        while self.app.queue.has_active() {
            self.tick();
            if let Some(j) = self.app.queue.running() {
                if seen_phases.last() != Some(&j.snap.phase) {
                    seen_phases.push(j.snap.phase);
                }
                if let Some(e) = &j.snap.entry {
                    if self.entries.last() != Some(e) {
                        self.entries.push(e.clone());
                    }
                }
            }
            assert!(t.elapsed() < Duration::from_secs(300), "job too slow");
            std::thread::sleep(Duration::from_millis(20));
        }
        println!("phases seen: {seen_phases:?}");
        println!("files seen: {:?}", self.entries);
        let mut outs = Vec::new();
        for j in &self.app.queue.jobs {
            match &j.state {
                JobState::Done(s) => {
                    println!("{}: {} -> {} bytes, {} tokens, {:.1} s work ({:.0}% model), engine {}, device {:?} [INDICATIVE]", j.name, s.original_bytes, s.compressed_bytes, s.tokens, s.work_secs, 100.0 * s.model_secs / s.work_secs.max(1e-9), s.engine, s.device.as_ref().map(|d| d.label()));
                    assert!(s.device.as_ref().is_some_and(|d| !d.kind.is_gpu()), "this test runs on the CPU");
                    outs.push(s.output.clone());
                }
                other => panic!("job {} ended as {other:?}", j.name),
            }
        }
        self.until("the listing", 30, |app| app.explorer.loading.is_none());
        outs
    }
}

#[test]
fn real_compress_and_extract_on_cpu() {
    let sample = sample();
    let Some(model) = installed_model() else {
        eprintln!("SKIPPED: the model is not installed (set TURBONACRITH_MODEL_DIR, or run `tn model download`)");
        return;
    };
    println!("model: {}", model.display());
    if !sample.exists() {
        eprintln!("SKIPPED: no sample text at {}", sample.display());
        return;
    }
    let dir = tn_gui::testutil::temp_dir("real-e2e");
    let mut app = App::new(|| -> Box<dyn CodecBackend> { Box::new(RealBackend::new()) }, ConfigStore::at(&dir.join("config")));
    assert!(!app.is_simulated());
    app.set_device(DeviceChoice::Cpu);
    app.set_streams(4);
    let mut run = Run { app, start: Instant::now(), entries: Vec::new() };
    run.until("devices", 60, |app| app.devices_known);
    println!("devices: {:?}", run.app.devices.iter().map(|d| d.label()).collect::<Vec<_>>());
    assert!(run.app.devices.iter().any(|d| d.choice == DeviceChoice::Cpu));
    let status = run.app.model_status();
    assert!(status.installed, "model at {}: {:?}", status.folder.display(), status.problem);

    // ---- one text file ----
    let original = std::fs::read(&sample).unwrap();
    assert!(original.len() >= 2000, "the sample text must have at least 2,000 bytes");
    let book = dir.join("sample.txt");
    std::fs::write(&book, &original).unwrap();
    run.go(Location::Dir(dir.clone()));
    run.select(&["sample.txt"]);
    run.app.compress_selection();
    let outs = run.run(None);
    let tnc = dir.join("sample.txt.tnc");
    assert_eq!(outs, vec![tnc.clone()]);
    let packed = std::fs::metadata(&tnc).unwrap().len();
    assert!(packed < original.len() as u64 / 2, "text should shrink a lot: {packed} of {}", original.len());
    assert!(!dir.join("sample.txt.tnc.part").exists());
    // the speed was measured and saved for next time
    let dev = run.app.current_device().cloned().unwrap();
    assert!(run.app.config.speed_for(&dev.key(), tn_gui::config::unix_now()).is_some_and(|c| c.compress_bps > 50.0), "{:?}", run.app.config.speeds);

    // A file made by the window is the file the command-line tool makes: the same bytes as
    // tn-codec's own defaults give for the same input and stream count.
    let reference = |inputs: &[PathBuf], name: &str| {
        let out = dir.join(name);
        let params = tn_codec::pipeline::Params { max_streams: 4, ..Default::default() };
        let mut prov = tn_runtime::LocalProvider::new(None, "cpu", true);
        tn_codec::files::compress_paths_with(inputs, &out, tn_codec::files::WriteOptions::default(), &params, &mut prov, &tn_codec::Progress::new()).unwrap();
        std::fs::read(&out).unwrap()
    };
    assert!(std::fs::read(&tnc).unwrap() == reference(std::slice::from_ref(&book), "reference.tnc"), "GUI-made and library-made files differ");

    // what the double-click shows
    let info = (run.app.model_status().installed).then(|| tn_gui::backend::real::inspect_tnc(&tnc).unwrap()).unwrap();
    let body = info.body.as_ref().expect("a complete file");
    assert_eq!(body.original_bytes, original.len() as u64);
    assert!(!info.archive && info.problem.is_none());
    assert_eq!(body.checksum_hex, blake3::hash(&original).to_hex().to_string());

    // extract into another folder and compare
    let out = dir.join("out");
    std::fs::create_dir_all(&out).unwrap();
    run.select(&["sample.txt.tnc"]);
    run.app.extract_selection();
    let outs = run.run(Some(&out));
    assert_eq!(outs, vec![out.join("sample.txt")]);
    assert_eq!(std::fs::read(out.join("sample.txt")).unwrap(), original, "byte-identical round trip");

    // ---- a folder (text + other data) as an archive, double-checked before it is kept ----
    let folder = dir.join("Papers");
    std::fs::create_dir_all(folder.join("old")).unwrap();
    std::fs::write(folder.join("letter.txt"), &original[..1200]).unwrap();
    std::fs::write(folder.join("old/note.txt"), &original[1200..2000]).unwrap();
    let blob: Vec<u8> = (0..5000u32).map(|i| (i.wrapping_mul(2654435761) >> 13) as u8).collect();
    std::fs::write(folder.join("old/data.bin"), &blob).unwrap();
    run.app.config.verify_after_compress = true;
    run.app.refresh();
    run.until("the listing", 30, |app| app.explorer.loading.is_none());
    run.select(&["Papers"]);
    run.app.compress_selection();
    let outs = run.run(None);
    let archive = dir.join("Papers.tnc");
    assert_eq!(outs, vec![archive.clone()]);
    // the job card names the file being worked on
    assert!(run.entries.iter().any(|(_, count, path)| *count == 3 && path.ends_with("letter.txt")), "{:?}", run.entries);
    assert!(std::fs::read(&archive).unwrap() == reference(std::slice::from_ref(&folder), "reference-archive.tnc"), "GUI-made and library-made archives differ");
    let info = tn_gui::backend::real::inspect_tnc(&archive).unwrap();
    assert!(info.archive);
    let mut names: Vec<&str> = info.entries.iter().map(|e| e.path.as_str()).collect();
    names.sort();
    assert_eq!(names, ["Papers", "Papers/letter.txt", "Papers/old", "Papers/old/data.bin", "Papers/old/note.txt"]);

    run.select(&["Papers.tnc"]);
    run.app.extract_selection();
    let outs = run.run(Some(&out));
    assert_eq!(outs, vec![out.clone()], "one thing at the top: extracted straight into the destination, no extra folder");
    assert_eq!(std::fs::read(out.join("Papers/letter.txt")).unwrap(), &original[..1200]);
    assert_eq!(std::fs::read(out.join("Papers/old/note.txt")).unwrap(), &original[1200..2000]);
    assert_eq!(std::fs::read(out.join("Papers/old/data.bin")).unwrap(), blob);

    // ---- browse inside the archive and extract one file of it (only its blocks are decoded) ----
    run.go(Location::archive(&archive, "Papers/old"));
    let mut names: Vec<String> = run.app.explorer.items.iter().map(|i| i.name.clone()).collect();
    names.sort();
    assert_eq!(names, ["data.bin", "note.txt"]);
    run.select(&["note.txt"]);
    run.app.extract_selection();
    let one = dir.join("one");
    let outs = run.run(Some(&one));
    println!("selected extraction: {outs:?}");
    assert_eq!(std::fs::read(one.join("note.txt")).unwrap(), &original[1200..2000]);
    assert!(!one.join("data.bin").exists() && !one.join("letter.txt").exists() && !one.join("Papers").exists());
    // Test: decodes everything, writes nothing
    run.app.request_test(vec![archive.clone()]);
    run.run(None);
    run.go(Location::Dir(dir.clone()));

    // ---- a damaged file is refused with a plain explanation, and nothing is written ----
    let mut bytes = std::fs::read(&tnc).unwrap();
    let mid = bytes.len() / 2;
    bytes[mid] ^= 0x55;
    let bad = dir.join("damaged.txt.tnc");
    std::fs::write(&bad, &bytes).unwrap();
    run.app.refresh();
    run.until("the listing", 30, |app| app.explorer.loading.is_none());
    run.select(&["damaged.txt.tnc"]);
    run.app.extract_selection();
    run.until("the dialog", 30, |app| matches!(&app.dialog, Dialog::Confirm(p) if !p.scanning()) || matches!(app.dialog, Dialog::Error(_)));
    if let Dialog::Confirm(p) = &mut run.app.dialog {
        p.dest = out.to_string_lossy().to_string();
    }
    run.app.clear_finished_jobs();
    run.app.confirm_start();
    run.until("the damaged file was tried", 300, |app| !app.queue.has_active());
    let failed = run.app.queue.jobs.iter().find_map(|j| if let JobState::Failed(e) = &j.state { Some(e.clone()) } else { None });
    let e = failed.expect("the damage is found");
    println!("damaged file: {} / {}", e.title, e.message);
    assert!(matches!(e.kind, tn_gui::errors::ErrorKind::Damaged | tn_gui::errors::ErrorKind::Incomplete), "{e:?}");
    assert!(!out.join("damaged.txt").exists());
    run.app.shutdown();
}

/// A graphics card whose self-test fails (a fault is injected into the comparison: no device
/// here computes wrongly): measured as the chosen device, it is reported as not usable and no
/// longer offered; with "Automatic" the CPU is measured instead and the user is told why.
/// Needs the model and a GPU adapter, a real one for the "Automatic" part (Automatic never
/// picks a software adapter; scripts/gui-test.sh shows only lavapipe). TN_GOLDEN_DEVICES, as
/// for the golden test, must list a GPU when set (CI sets it to `cpu`: skipped).
#[test]
fn real_wrong_gpu_is_refused_and_automatic_measures_the_cpu() {
    if installed_model().is_none() {
        eprintln!("SKIPPED: the model is not installed (set TURBONACRITH_MODEL_DIR, or run `tn model download`)");
        return;
    }
    if std::env::var("TN_GOLDEN_DEVICES").is_ok_and(|d| !d.split(',').any(|x| x.trim().starts_with("gpu"))) {
        eprintln!("SKIPPED: TN_GOLDEN_DEVICES lists no GPU");
        return;
    }
    let dir = tn_gui::testutil::temp_dir("real-e2e-selftest");
    let faulty = || -> Box<dyn CodecBackend> {
        let mut b = RealBackend::new();
        b.inject_selftest_fault();
        Box::new(b)
    };
    let mut run = Run { app: App::new(faulty, ConfigStore::at(&dir.join("config"))), start: Instant::now(), entries: Vec::new() };
    run.until("devices", 60, |app| app.devices_known);
    let gpus: Vec<_> = run.app.devices.iter().filter(|d| d.kind.is_gpu()).cloned().collect();
    let Some(gpu) = gpus.iter().find(|d| d.kind.is_real_gpu()).or(gpus.first()).cloned() else {
        eprintln!("SKIPPED: no GPU adapter");
        return;
    };
    println!("GPU: {}", gpu.label());

    // chosen by hand: the measurement fails with the self-test's explanation
    run.app.set_device(gpu.choice.clone());
    run.app.start_calibration();
    run.until("the measurement", 180, |app| !app.is_calibrating());
    match &run.app.dialog {
        Dialog::Error(e) => {
            println!("error: {} / {} / {:?} / {}", e.title, e.message, e.hint, e.details);
            assert_eq!(e.kind, tn_gui::errors::ErrorKind::GpuUnusable, "{e:?}");
            assert!(e.details.contains("wrong results") && e.details.contains(&gpu.name), "{}", e.details);
        }
        d => panic!("expected the error dialog, got {d:?}"),
    }
    run.until("the new device list", 30, |app| !app.devices.iter().any(|d| d.choice == gpu.choice));
    println!("notice: {:?}; device now {:?}", run.app.notice, run.app.config.device);
    assert!(run.app.notice.as_ref().is_some_and(|(n, _)| n.contains(&gpu.name) && n.contains("wrong results")));
    assert_eq!(run.app.config.device, DeviceChoice::Auto, "a card that is gone means Automatic");

    if !gpu.kind.is_real_gpu() {
        eprintln!("SKIPPED (the Automatic part): no real GPU");
        return;
    }
    // Automatic, in a fresh session: the GPU is given up for the CPU, which is measured
    let dir = tn_gui::testutil::temp_dir("real-e2e-selftest-auto");
    let mut run = Run { app: App::new(faulty, ConfigStore::at(&dir.join("config"))), start: Instant::now(), entries: Vec::new() };
    run.until("devices", 60, |app| app.devices_known);
    run.app.set_device(DeviceChoice::Auto);
    run.app.start_calibration();
    run.until("the measurement", 300, |app| !app.is_calibrating());
    assert!(!matches!(run.app.dialog, Dialog::Error(_)), "{:?}", run.app.dialog);
    run.until("the new device list", 30, |app| !app.devices.iter().any(|d| d.choice == gpu.choice));
    println!("notice: {:?}", run.app.notice);
    assert!(run.app.notice.as_ref().is_some_and(|(n, _)| n.contains(&gpu.name) && n.contains("wrong results") && n.contains("CPU")));
    let cpu = run.app.devices.iter().find(|d| d.choice == DeviceChoice::Cpu).unwrap().clone();
    assert!(run.app.config.speed_for_mut(&cpu.key()).is_some(), "the CPU's speed was measured");
    assert!(run.app.config.speed_for_mut(&gpu.key()).is_none(), "no speed recorded for the refused GPU");
}

/// A graphics card that passes the self-test but goes wrong during the job (a fault only the
/// closing check after the job sees): chosen by hand, the job fails and leaves no file; with
/// Automatic, the job is done again on the CPU and the card is not offered any more.
#[test]
fn real_gpu_that_goes_wrong_during_a_job_writes_nothing() {
    if installed_model().is_none() {
        eprintln!("SKIPPED: the model is not installed (set TURBONACRITH_MODEL_DIR, or run `tn model download`)");
        return;
    }
    if std::env::var("TN_GOLDEN_DEVICES").is_ok_and(|d| !d.split(',').any(|x| x.trim().starts_with("gpu"))) {
        eprintln!("SKIPPED: TN_GOLDEN_DEVICES lists no GPU");
        return;
    }
    let faulty = || -> Box<dyn CodecBackend> {
        let mut b = RealBackend::new();
        b.inject_closing_fault();
        Box::new(b)
    };
    let job = |run: &mut Run, dir: &Path| -> JobState {
        std::fs::write(dir.join("sample.txt"), std::fs::read(sample()).unwrap()).unwrap();
        run.go(Location::Dir(dir.to_path_buf()));
        run.select(&["sample.txt"]);
        run.app.compress_selection();
        run.until("the time estimate", 300, |app| matches!(&app.dialog, Dialog::Confirm(p) if !p.scanning() && !matches!(p.estimate, PlanEstimate::Measuring)));
        run.app.confirm_start();
        let t = Instant::now();
        while run.app.queue.has_active() {
            run.tick();
            assert!(t.elapsed() < Duration::from_secs(300), "job too slow");
            std::thread::sleep(Duration::from_millis(20));
        }
        run.app.queue.jobs.last().unwrap().state.clone()
    };
    let dir = tn_gui::testutil::temp_dir("real-e2e-closing");
    let mut run = Run { app: App::new(faulty, ConfigStore::at(&dir.join("config"))), start: Instant::now(), entries: Vec::new() };
    run.until("devices", 60, |app| app.devices_known);
    let gpus: Vec<_> = run.app.devices.iter().filter(|d| d.kind.is_gpu()).cloned().collect();
    let Some(gpu) = gpus.iter().find(|d| d.kind.is_real_gpu()).or(gpus.first()).cloned() else {
        eprintln!("SKIPPED: no GPU adapter");
        return;
    };
    println!("GPU: {}", gpu.label());

    // chosen by hand: the job fails, nothing is left on disk, the card is dropped
    run.app.set_device(gpu.choice.clone());
    match job(&mut run, &dir) {
        JobState::Failed(e) => {
            println!("error: {} / {} / {:?} / {}", e.title, e.message, e.hint, e.details);
            assert_eq!(e.kind, tn_gui::errors::ErrorKind::GpuUnusable, "{e:?}");
            assert!(e.message.contains("no file was written") && e.details.contains(&gpu.name), "{e:?}");
        }
        other => panic!("expected the job to fail, got {other:?}"),
    }
    assert!(!dir.join("sample.txt.tnc").exists() && !dir.join("sample.txt.tnc.part").exists(), "something was left on disk");
    run.until("the new device list", 30, |app| !app.devices.iter().any(|d| d.choice == gpu.choice));
    println!("notice: {:?}; device now {:?}", run.app.notice, run.app.config.device);
    assert_eq!(run.app.config.device, DeviceChoice::Auto);

    if !gpu.kind.is_real_gpu() {
        eprintln!("SKIPPED (the Automatic part): no real GPU");
        return;
    }
    // Automatic, in a fresh session: the job is done again on the CPU
    let dir = tn_gui::testutil::temp_dir("real-e2e-closing-auto");
    let mut run = Run { app: App::new(faulty, ConfigStore::at(&dir.join("config"))), start: Instant::now(), entries: Vec::new() };
    run.until("devices", 60, |app| app.devices_known);
    run.app.set_device(DeviceChoice::Auto);
    match job(&mut run, &dir) {
        JobState::Done(s) => {
            println!("done: engine {}, device {:?}", s.engine, s.device.as_ref().map(|d| d.label()));
            assert!(s.device.as_ref().is_some_and(|d| d.kind == tn_gui::device::DeviceKind::Cpu), "{:?}", s.device);
            assert!(!s.engine.starts_with("gpu"), "{}", s.engine);
        }
        other => panic!("expected the job to be done on the CPU, got {other:?}"),
    }
    assert!(dir.join("sample.txt.tnc").exists() && !dir.join("sample.txt.tnc.part").exists());
    run.until("the new device list", 30, |app| !app.devices.iter().any(|d| d.choice == gpu.choice));
    println!("notice: {:?}", run.app.notice);
    assert!(run.app.notice.as_ref().is_some_and(|(n, _)| n.contains(&gpu.name) && n.contains("stopped computing correctly") && n.contains("CPU")));
}
