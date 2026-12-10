//! The worker thread: owns the backend (model, GPU device) and runs one command at a time.
//! The UI sends [`Command`]s and collects [`Event`]s once per frame; it never blocks.
//!
//! A graphics driver can get stuck inside a call that nothing can interrupt (creating an
//! engine on a DirectX 12 adapter did, on a real machine). Then [`Worker::restart`] gives up
//! on that thread, with its backend, and starts a fresh one; whatever the old thread says
//! afterwards is dropped. Folder listings and file reads run on short-lived threads of their
//! own and report through a channel that survives a restart.

use crate::backend::{Calibration, CodecBackend, JobSpec, JobSummary, Live, ModelStatus, TncInfo, Tools};
use crate::browse::Item;
use crate::device::{DeviceChoice, DeviceInfo};
use crate::errors::UserError;
use crate::shell::{Shell, TrashError};
use std::path::{Path, PathBuf};
use std::sync::mpsc::{channel, Receiver, Sender};
use std::sync::{Arc, Mutex};

pub enum Command {
    ListDevices,
    Calibrate { device: DeviceChoice, model_dir: Option<PathBuf>, live: Arc<Live> },
    Run { spec: JobSpec, live: Arc<Live> },
    Shutdown,
}

#[derive(Debug)]
pub enum Event {
    Devices(Vec<DeviceInfo>),
    /// a line for the user from the backend (e.g. a graphics card that is no longer used)
    Notice(String),
    Calibrated { device: DeviceChoice, result: Result<Calibration, UserError> },
    JobFinished { id: u64, result: Result<JobSummary, UserError> },
    /// a `.tnc` file was read: `full` = every payload checked (else header and tables only)
    Inspected { path: PathBuf, full: bool, result: Result<TncInfo, UserError> },
    /// a list entry has been looked at (see [`crate::files::scan`])
    Scanned { id: u64, path: PathBuf, scan: crate::files::Scan },
    /// a folder (or the drive list, `path` = None) was read
    Listed { seq: u64, path: Option<PathBuf>, result: Result<Vec<Item>, String> },
    Trashed { paths: Vec<PathBuf>, result: Result<(), TrashError> },
}

/// Called after every event so that the UI wakes up and collects it.
pub type Waker = Arc<dyn Fn() + Send + Sync>;
/// Builds a backend on the worker thread (called again after a restart).
pub type MakeBackend = Arc<dyn Fn() -> Box<dyn CodecBackend> + Send + Sync>;

pub struct Worker {
    tx: Sender<Command>,
    rx: Receiver<Event>,
    /// short-lived threads report here (survives a restart)
    aux_tx: Sender<Event>,
    aux_rx: Receiver<Event>,
    waker: Arc<Mutex<Option<Waker>>>,
    tools: Tools,
    simulated: bool,
    backend_name: &'static str,
    thread: Option<std::thread::JoinHandle<()>>,
    make: MakeBackend,
    /// threads given up on so far
    pub restarts: u64,
}

fn notify(waker: &Arc<Mutex<Option<Waker>>>) {
    let w = waker.lock().unwrap().clone();
    if let Some(w) = w {
        w();
    }
}

/// What the backend has to say after a command: notices, and the device list when it changed
/// (a graphics card it no longer uses).
fn after(backend: &mut dyn CodecBackend, emit: &dyn Fn(Event)) {
    for n in backend.take_notices() {
        emit(Event::Notice(n));
    }
    if backend.take_devices_changed() {
        emit(Event::Devices(backend.devices()));
    }
}

type Started = (Sender<Command>, Receiver<Event>, Tools, bool, &'static str, std::thread::JoinHandle<()>);

fn start(make: &MakeBackend, waker: &Arc<Mutex<Option<Waker>>>) -> Started {
    let (tx, cmd_rx) = channel::<Command>();
    let (etx, rx) = channel::<Event>();
    let (meta_tx, meta_rx) = channel::<(Tools, bool, &'static str)>();
    let (make, wk) = (make.clone(), waker.clone());
    let thread = std::thread::Builder::new()
        .name("tn-worker".into())
        .spawn(move || {
            let mut backend = make();
            let _ = meta_tx.send((backend.tools(), backend.is_simulated(), backend.name()));
            let emit = |e: Event| {
                // after a restart nobody listens any more: the send fails, and that is fine
                if etx.send(e).is_ok() {
                    notify(&wk);
                }
            };
            while let Ok(cmd) = cmd_rx.recv() {
                match cmd {
                    Command::ListDevices => emit(Event::Devices(backend.devices())),
                    Command::Calibrate { device, model_dir, live } => {
                        let result = if live.is_cancelled() { Err(UserError::cancelled()) } else { backend.calibrate(&device, model_dir.as_deref(), &live) };
                        emit(Event::Calibrated { device, result });
                        after(&mut *backend, &emit);
                    }
                    Command::Run { spec, live } => {
                        let result = if live.is_cancelled() { Err(UserError::cancelled()) } else { backend.run(&spec, &live) };
                        emit(Event::JobFinished { id: spec.id, result });
                        after(&mut *backend, &emit);
                    }
                    Command::Shutdown => break,
                }
            }
        })
        .expect("start the worker thread");
    let (tools, simulated, name) = meta_rx.recv().expect("the worker thread started");
    (tx, rx, tools, simulated, name, thread)
}

impl Worker {
    /// Start the worker. `make` builds the backend on the worker thread itself, where it
    /// stays for good: engines hold GPU objects that must not move between threads.
    pub fn spawn(make: MakeBackend) -> Worker {
        let waker: Arc<Mutex<Option<Waker>>> = Arc::new(Mutex::new(None));
        let (tx, rx, tools, simulated, backend_name, thread) = start(&make, &waker);
        let (aux_tx, aux_rx) = channel();
        Worker { tx, rx, aux_tx, aux_rx, waker, tools, simulated, backend_name, thread: Some(thread), make, restarts: 0 }
    }

    /// Give up on the current thread (it may be stuck in a driver call) and start a fresh
    /// one with a fresh backend. The old thread is not waited for: it ends on its own if it
    /// ever comes back, and what it reports is dropped. The device list is asked again.
    pub fn restart(&mut self) {
        let _ = self.tx.send(Command::Shutdown);
        // detach: joining a thread stuck in a driver would hang the window
        drop(self.thread.take());
        let (tx, rx, tools, simulated, name, thread) = start(&self.make, &self.waker);
        (self.tx, self.rx, self.tools, self.simulated, self.backend_name, self.thread) = (tx, rx, tools, simulated, name, Some(thread));
        self.restarts += 1;
        self.send(Command::ListDevices);
    }

    pub fn set_waker(&self, w: Waker) {
        *self.waker.lock().unwrap() = Some(w);
    }

    pub fn send(&self, c: Command) {
        let _ = self.tx.send(c);
    }

    /// Everything that happened since the last call.
    pub fn poll(&self) -> Vec<Event> {
        let mut v: Vec<Event> = self.rx.try_iter().collect();
        v.extend(self.aux_rx.try_iter());
        v
    }

    /// Run `f` on a short-lived thread; its event arrives through `poll`.
    fn task(&self, f: impl FnOnce() -> Event + Send + 'static) {
        let (tx, waker) = (self.aux_tx.clone(), self.waker.clone());
        std::thread::spawn(move || {
            let _ = tx.send(f());
            notify(&waker);
        });
    }

    /// Read a `.tnc` file; the answer arrives as [`Event::Inspected`]. `full`: check every
    /// payload checksum (reads the whole file), else header and tables only.
    pub fn inspect(&self, path: &Path, full: bool) {
        let f = if full { self.tools.inspect.clone() } else { self.tools.list.clone() };
        let path = path.to_path_buf();
        self.task(move || {
            let result = f(&path);
            Event::Inspected { path, full, result }
        });
    }

    /// Look at a file or folder (a big folder takes a while to read); the answer arrives as
    /// [`Event::Scanned`].
    pub fn scan(&self, id: u64, path: &Path) {
        let path = path.to_path_buf();
        self.task(move || {
            let scan = crate::files::scan(&path);
            Event::Scanned { id, path, scan }
        });
    }

    /// Read a folder (`None`: the drive list); the answer arrives as [`Event::Listed`].
    pub fn list(&self, seq: u64, path: Option<&Path>) {
        let path = path.map(|p| p.to_path_buf());
        self.task(move || {
            let result = match &path {
                Some(p) => crate::browse::list_dir(p).map_err(|e| crate::browse::list_error_text(&e)),
                None => Ok(crate::browse::list_drives()),
            };
            Event::Listed { seq, path, result }
        });
    }

    /// Move files to the trash; the answer arrives as [`Event::Trashed`].
    pub fn trash(&self, shell: Arc<dyn Shell>, paths: Vec<PathBuf>) {
        self.task(move || {
            let result = shell.trash(&paths);
            Event::Trashed { paths, result }
        });
    }

    pub fn tools(&self) -> &Tools {
        &self.tools
    }

    pub fn model_status(&self, model_dir: Option<&Path>) -> ModelStatus {
        (self.tools.model_status)(model_dir)
    }

    pub fn is_simulated(&self) -> bool {
        self.simulated
    }

    pub fn backend_name(&self) -> &'static str {
        self.backend_name
    }
}

impl Drop for Worker {
    fn drop(&mut self) {
        // do not wait here: a job may still be running (the app cancels it first when it
        // exits), or the thread may be stuck in a driver
        let _ = self.tx.send(Command::Shutdown);
    }
}
