//! The worker thread: owns the backend (model, GPU device) and runs one command at a time.
//! The UI sends [`Command`]s and collects [`Event`]s once per frame; it never blocks.

use crate::backend::{Calibration, CodecBackend, JobSpec, JobSummary, Live, ModelStatus, TncInfo, Tools};
use crate::device::{DeviceChoice, DeviceInfo};
use crate::errors::UserError;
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
    Calibrated { device: DeviceChoice, result: Result<Calibration, UserError> },
    JobFinished { id: u64, result: Result<JobSummary, UserError> },
    Inspected { path: PathBuf, result: Result<TncInfo, UserError> },
    /// a list entry has been looked at (see [`crate::files::scan`])
    Scanned { id: u64, path: PathBuf, scan: crate::files::Scan },
}

/// Called after every event so that the UI wakes up and collects it.
pub type Waker = Arc<dyn Fn() + Send + Sync>;

pub struct Worker {
    tx: Sender<Command>,
    rx: Receiver<Event>,
    event_tx: Sender<Event>,
    waker: Arc<Mutex<Option<Waker>>>,
    tools: Tools,
    simulated: bool,
    backend_name: &'static str,
    thread: Option<std::thread::JoinHandle<()>>,
}

impl Worker {
    /// Start the worker. `make` builds the backend on the worker thread itself, where it
    /// stays for good: engines hold GPU objects that must not move between threads.
    pub fn spawn(make: impl FnOnce() -> Box<dyn CodecBackend> + Send + 'static) -> Worker {
        let (tx, cmd_rx) = channel::<Command>();
        let (event_tx, rx) = channel::<Event>();
        let waker: Arc<Mutex<Option<Waker>>> = Arc::new(Mutex::new(None));
        let (meta_tx, meta_rx) = channel::<(Tools, bool, &'static str)>();
        let (etx, wk) = (event_tx.clone(), waker.clone());
        let thread = std::thread::Builder::new()
            .name("tn-worker".into())
            .spawn(move || {
                let mut backend = make();
                let _ = meta_tx.send((backend.tools(), backend.is_simulated(), backend.name()));
                let emit = |e: Event| {
                    let _ = etx.send(e);
                    let w = wk.lock().unwrap().clone();
                    if let Some(w) = w {
                        w();
                    }
                };
                while let Ok(cmd) = cmd_rx.recv() {
                    match cmd {
                        Command::ListDevices => emit(Event::Devices(backend.devices())),
                        Command::Calibrate { device, model_dir, live } => {
                            let result = if live.is_cancelled() { Err(UserError::cancelled()) } else { backend.calibrate(&device, model_dir.as_deref(), &live) };
                            emit(Event::Calibrated { device, result });
                        }
                        Command::Run { spec, live } => {
                            let result = if live.is_cancelled() { Err(UserError::cancelled()) } else { backend.run(&spec, &live) };
                            emit(Event::JobFinished { id: spec.id, result });
                        }
                        Command::Shutdown => break,
                    }
                }
            })
            .expect("start the worker thread");
        let (tools, simulated, backend_name) = meta_rx.recv().expect("the worker thread started");
        Worker { tx, rx, event_tx, waker, tools, simulated, backend_name, thread: Some(thread) }
    }

    pub fn set_waker(&self, w: Waker) {
        *self.waker.lock().unwrap() = Some(w);
    }

    pub fn send(&self, c: Command) {
        let _ = self.tx.send(c);
    }

    /// Everything that happened since the last call.
    pub fn poll(&self) -> Vec<Event> {
        self.rx.try_iter().collect()
    }

    /// Read a `.tnc` file on a short-lived thread; the answer arrives as [`Event::Inspected`].
    pub fn inspect(&self, path: &Path) {
        let (inspect, tx, waker, path) = (self.tools.inspect.clone(), self.event_tx.clone(), self.waker.clone(), path.to_path_buf());
        std::thread::spawn(move || {
            let result = inspect(&path);
            let _ = tx.send(Event::Inspected { path, result });
            let w = waker.lock().unwrap().clone();
            if let Some(w) = w {
                w();
            }
        });
    }

    /// Look at a file or folder on a short-lived thread (a big folder takes a while to
    /// read); the answer arrives as [`Event::Scanned`].
    pub fn scan(&self, id: u64, path: &Path) {
        let (tx, waker, path) = (self.event_tx.clone(), self.waker.clone(), path.to_path_buf());
        std::thread::spawn(move || {
            let scan = crate::files::scan(&path);
            let _ = tx.send(Event::Scanned { id, path, scan });
            let w = waker.lock().unwrap().clone();
            if let Some(w) = w {
                w();
            }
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

    /// Ask the thread to end after its current command and wait for it.
    pub fn shutdown(&mut self) {
        let _ = self.tx.send(Command::Shutdown);
        if let Some(t) = self.thread.take() {
            let _ = t.join();
        }
    }
}

impl Drop for Worker {
    fn drop(&mut self) {
        // do not wait here: a job may still be running (the app cancels it first when it exits)
        let _ = self.tx.send(Command::Shutdown);
    }
}
