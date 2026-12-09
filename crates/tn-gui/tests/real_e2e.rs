//! The real thing, without a window: the app's own logic drives tn-codec / tn-runtime on the
//! CPU with the real SmolLM2 model (`TURBONACRITH_MODEL_DIR`), compresses a small text file
//! and a folder, extracts them again and compares every byte.

use std::path::{Path, PathBuf};
use std::time::{Duration, Instant};
use tn_gui::app::{App, Dialog, PlanEstimate};
use tn_gui::backend::real::RealBackend;
use tn_gui::backend::{CodecBackend, Op};
use tn_gui::config::{ConfigStore, OutputChoice};
use tn_gui::device::DeviceChoice;
use tn_gui::jobs::JobState;

const SAMPLE: &str = "/work/TurboNacrith/benchmark/sample_3k.txt";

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
    /// Press the button, wait for the estimate, start, wait for the end; returns the outputs.
    fn run(&mut self, op: Op, paths: &[&Path]) -> Vec<PathBuf> {
        self.app.clear_selection();
        self.app.clear_finished_jobs();
        for (i, p) in paths.iter().enumerate() {
            let id = self.app.files.iter().find(|f| f.path == *p).unwrap_or_else(|| panic!("{} is in the list", p.display())).id;
            self.app.click_row(id, i > 0, false);
        }
        self.app.request(op);
        // folders and .tnc files are looked at in the background first
        self.until("the confirmation", 30, |app| !matches!(app.dialog, Dialog::None));
        assert!(matches!(self.app.dialog, Dialog::Confirm(_)), "{:?}", self.app.dialog);
        // the first time, the device's speed is measured (model load + about a second)
        self.until("the time estimate", 180, |app| matches!(&app.dialog, Dialog::Confirm(p) if !matches!(p.estimate, PlanEstimate::Measuring)));
        if let Dialog::Confirm(p) = &self.app.dialog {
            println!("estimate for {op:?}: {:?}", p.estimate);
            assert!(matches!(p.estimate, PlanEstimate::Known { .. }), "{:?}", p.estimate);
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
                    println!("{}: {} -> {} bytes, {} tokens, {:.1} s work ({:.0}% model), engine {}, device {:?}", j.name, s.original_bytes, s.compressed_bytes, s.tokens, s.work_secs, 100.0 * s.model_secs / s.work_secs.max(1e-9), s.engine, s.device.as_ref().map(|d| d.label()));
                    assert!(s.device.as_ref().is_some_and(|d| !d.kind.is_gpu()), "this test runs on the CPU");
                    outs.push(s.output.clone());
                }
                other => panic!("job {} ended as {other:?}", j.name),
            }
        }
        outs
    }
}

#[test]
fn real_compress_and_extract_on_cpu() {
    if std::env::var_os("TURBONACRITH_MODEL_DIR").is_none() || !Path::new(SAMPLE).exists() {
        eprintln!("skipped: needs TURBONACRITH_MODEL_DIR and {SAMPLE}");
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
    let original = std::fs::read(SAMPLE).unwrap();
    let book = dir.join("sample.txt");
    std::fs::write(&book, &original).unwrap();
    run.app.add_paths(&[book.clone()]);
    let outs = run.run(Op::Compress, &[&book]);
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
    run.app.set_output(OutputChoice::Folder(out.clone()));
    let outs = run.run(Op::Extract, &[&tnc]);
    assert_eq!(outs, vec![out.join("sample.txt")]);
    assert_eq!(std::fs::read(out.join("sample.txt")).unwrap(), original, "byte-identical round trip");

    // ---- a folder (text + other data) as an archive, double-checked before it is kept ----
    let folder = dir.join("Papers");
    std::fs::create_dir_all(folder.join("old")).unwrap();
    std::fs::write(folder.join("letter.txt"), &original[..1200]).unwrap();
    std::fs::write(folder.join("old/note.txt"), &original[1200..2000]).unwrap();
    let blob: Vec<u8> = (0..5000u32).map(|i| (i.wrapping_mul(2654435761) >> 13) as u8).collect();
    std::fs::write(folder.join("old/data.bin"), &blob).unwrap();
    run.app.set_output(OutputChoice::SameFolder);
    run.app.config.verify_after_compress = true;
    run.app.add_paths(&[folder.clone()]);
    let outs = run.run(Op::Compress, &[&folder]);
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

    run.app.set_output(OutputChoice::Folder(out.clone()));
    let outs = run.run(Op::Extract, &[&archive]);
    assert_eq!(outs, vec![out.join("Papers")], "one thing at the top: extracted straight into the folder");
    assert_eq!(std::fs::read(out.join("Papers/letter.txt")).unwrap(), &original[..1200]);
    assert_eq!(std::fs::read(out.join("Papers/old/note.txt")).unwrap(), &original[1200..2000]);
    assert_eq!(std::fs::read(out.join("Papers/old/data.bin")).unwrap(), blob);

    // ---- a damaged file is refused with a plain explanation, and nothing is written ----
    let mut bytes = std::fs::read(&tnc).unwrap();
    let mid = bytes.len() / 2;
    bytes[mid] ^= 0x55;
    let bad = dir.join("damaged.txt.tnc");
    std::fs::write(&bad, &bytes).unwrap();
    run.app.add_paths(&[bad.clone()]);
    run.app.clear_selection();
    let id = run.app.files.iter().find(|f| f.path == bad).unwrap().id;
    run.app.click_row(id, false, false);
    run.app.request(Op::Extract);
    run.until("the damaged file has been read", 30, |app| !matches!(app.dialog, Dialog::None));
    match &run.app.dialog {
        Dialog::Error(e) => {
            println!("damaged file: {} / {}", e.title, e.message);
            assert!(matches!(e.kind, tn_gui::errors::ErrorKind::Damaged | tn_gui::errors::ErrorKind::Incomplete), "{e:?}");
        }
        other => panic!("expected an explanation, got {other:?}"),
    }
    assert!(!out.join("damaged.txt").exists());
    run.app.shutdown();
}
