//! The job list as the UI holds it: a queue that runs one job at a time, each job a small
//! state machine (waiting -> running -> done / failed / cancelled).

use crate::backend::{JobSpec, JobSummary, Live, LiveSnapshot, Op, Phase};
use crate::errors::UserError;
use crate::estimate::{RateTracker, Sample, Split};
use crate::fmt;
use std::path::Path;
use std::sync::Arc;

#[derive(Clone, Debug, PartialEq)]
pub enum JobState {
    Waiting,
    Running,
    Done(JobSummary),
    Failed(UserError),
    Cancelled,
}

/// What happens when a job has finished well.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct After {
    /// when the list shows this folder, refresh it and select these names
    pub select_in: Option<(std::path::PathBuf, Vec<String>)>,
    /// open this in the system (the destination folder, or a file extracted to look at it)
    pub open: Option<std::path::PathBuf>,
    /// extracted only to look at it (a temporary folder)
    pub view: bool,
}

pub struct Job {
    pub id: u64,
    /// the rows of the file list this job belongs to (several for an archive)
    pub file_ids: Vec<u64>,
    pub spec: JobSpec,
    /// file name shown on the card
    pub name: String,
    /// size of the input file
    pub input_bytes: u64,
    pub state: JobState,
    pub live: Arc<Live>,
    /// the last reading of `live`
    pub snap: LiveSnapshot,
    pub tracker: RateTracker,
    /// clock values (seconds) when the job started / ended
    pub started_at: Option<f64>,
    pub ended_at: Option<f64>,
    /// what was promised before the start, seconds
    pub estimate_secs: Option<f64>,
    pub after: After,
}

impl Job {
    pub fn is_active(&self) -> bool {
        matches!(self.state, JobState::Waiting | JobState::Running)
    }
    pub fn is_running(&self) -> bool {
        self.state == JobState::Running
    }
    /// The user asked to stop and the worker has not confirmed yet.
    pub fn is_stopping(&self) -> bool {
        self.is_running() && self.snap.cancel_requested
    }
    pub fn elapsed(&self, now: f64) -> Option<f64> {
        let start = self.started_at?;
        Some((self.ended_at.unwrap_or(now) - start).max(0.0))
    }
    /// Seconds left of the current phase.
    pub fn eta(&self) -> Option<f64> {
        if !self.is_running() || !matches!(self.snap.phase, Phase::Working | Phase::Verifying) {
            return None;
        }
        self.tracker.eta_secs(self.snap.total_bytes)
    }
    pub fn split(&self) -> Option<Split> {
        self.tracker.split()
    }
    /// One line saying what is happening, in plain words.
    pub fn phase_text(&self) -> String {
        match &self.state {
            JobState::Waiting => "Waiting for its turn".to_string(),
            JobState::Cancelled => "Cancelled — nothing was left behind".to_string(),
            JobState::Failed(e) => e.title.clone(),
            JobState::Done(s) => done_text(self.spec.op, s),
            JobState::Running if self.snap.cancel_requested => "Stopping…".to_string(),
            JobState::Running => match self.snap.phase {
                Phase::Waiting | Phase::Preparing => "Getting ready…".to_string(),
                Phase::Downloading => {
                    if self.snap.download_total > 0 {
                        format!("Downloading the language model ({} of {}) — first time only", fmt::size(self.snap.download_done), fmt::size(self.snap.download_total))
                    } else {
                        "Downloading the language model — first time only".to_string()
                    }
                }
                Phase::LoadingModel => "Loading the language model…".to_string(),
                Phase::Working => match (self.spec.op, self.spec.verify) {
                    (Op::Compress, true) => "Step 1 of 2: Compressing".to_string(),
                    (Op::Compress, false) => "Compressing".to_string(),
                    (Op::Extract, _) => "Extracting".to_string(),
                    (Op::Test, _) => "Testing: extracting without saving anything".to_string(),
                },
                Phase::Verifying => "Step 2 of 2: Double-checking the result".to_string(),
                Phase::Finishing => "Finishing…".to_string(),
            },
        }
    }
}

/// "Compressed to 12% of its size (from 152.1 KB to 17.6 KB) in 0:26"
pub fn done_text(op: Op, s: &JobSummary) -> String {
    let secs = s.setup_secs + s.work_secs + s.verify_secs;
    match op {
        Op::Compress => format!(
            "Compressed to {} of its size (from {} to {}) in {}{}",
            fmt::percent(s.compressed_bytes, s.original_bytes),
            fmt::size(s.original_bytes),
            fmt::size(s.compressed_bytes),
            fmt::clock(secs),
            if s.verified { ", double-checked" } else { "" }
        ),
        Op::Extract if s.archive => format!("Extracted {} ({}) in {} — verified, identical to the originals", files_words(s.files), fmt::size(s.original_bytes), fmt::clock(secs)),
        Op::Extract => format!("Extracted {} in {} — verified, identical to the original", fmt::size(s.original_bytes), fmt::clock(secs)),
        Op::Test if s.archive => format!("Tested: complete and undamaged — {} ({}) checked in {}", files_words(s.files), fmt::size(s.original_bytes), fmt::clock(secs)),
        Op::Test => format!("Tested: complete and undamaged — {} checked in {}", fmt::size(s.original_bytes), fmt::clock(secs)),
    }
}

pub fn files_words(n: u64) -> String {
    if n == 1 {
        "1 file".to_string()
    } else {
        format!("{} files", fmt::commas(n))
    }
}

/// The short version for the file list's status column.
pub fn done_status(op: Op, s: &JobSummary) -> String {
    let name = s.output.file_name().map(|n| n.to_string_lossy().to_string()).unwrap_or_default();
    match op {
        Op::Compress => format!("Done — {} of original", fmt::percent(s.compressed_bytes, s.original_bytes)),
        Op::Extract => {
            let _ = name;
            "Done — extracted".to_string()
        }
        Op::Test => "Done — undamaged".to_string(),
    }
}

#[derive(Default)]
pub struct JobQueue {
    pub jobs: Vec<Job>,
    next_id: u64,
}

impl JobQueue {
    pub fn new() -> JobQueue {
        JobQueue::default()
    }

    /// Add a job at the end of the queue. The spec's id is assigned here.
    pub fn push(&mut self, file_ids: &[u64], name: &str, input_bytes: u64, spec: JobSpec, estimate_secs: Option<f64>) -> u64 {
        let id = self.push_after(name, input_bytes, spec, estimate_secs, After::default());
        if let Some(j) = self.jobs.last_mut() {
            j.file_ids = file_ids.to_vec();
        }
        id
    }

    /// Add a job with what to do once it has finished well.
    pub fn push_after(&mut self, name: &str, input_bytes: u64, mut spec: JobSpec, estimate_secs: Option<f64>, after: After) -> u64 {
        self.next_id += 1;
        spec.id = self.next_id;
        self.jobs.push(Job {
            id: spec.id,
            file_ids: Vec::new(),
            spec,
            name: name.to_string(),
            input_bytes,
            state: JobState::Waiting,
            live: Live::new(),
            snap: LiveSnapshot::default(),
            tracker: RateTracker::default(),
            started_at: None,
            ended_at: None,
            estimate_secs,
            after,
        });
        self.next_id
    }

    pub fn get(&self, id: u64) -> Option<&Job> {
        self.jobs.iter().find(|j| j.id == id)
    }
    pub fn running(&self) -> Option<&Job> {
        self.jobs.iter().find(|j| j.is_running())
    }
    pub fn has_active(&self) -> bool {
        self.jobs.iter().any(|j| j.is_active())
    }
    pub fn waiting_count(&self) -> usize {
        self.jobs.iter().filter(|j| j.state == JobState::Waiting).count()
    }

    /// If nothing runs, mark the first waiting job as running and return what to send to the worker.
    pub fn start_next(&mut self, now: f64) -> Option<(JobSpec, Arc<Live>)> {
        if self.running().is_some() {
            return None;
        }
        let j = self.jobs.iter_mut().find(|j| j.state == JobState::Waiting)?;
        j.state = JobState::Running;
        j.started_at = Some(now);
        Some((j.spec.clone(), j.live.clone()))
    }

    /// Cancel one job: a waiting job is cancelled at once; a running job is asked to stop and
    /// becomes `Cancelled` when the worker confirms through [`JobQueue::finish`].
    pub fn cancel(&mut self, id: u64, now: f64) {
        if let Some(j) = self.jobs.iter_mut().find(|j| j.id == id) {
            match j.state {
                JobState::Waiting => {
                    j.live.request_cancel();
                    j.state = JobState::Cancelled;
                    j.ended_at = Some(now);
                }
                JobState::Running => {
                    j.live.request_cancel();
                    j.snap.cancel_requested = true;
                }
                _ => {}
            }
        }
    }

    pub fn cancel_all(&mut self, now: f64) {
        let ids: Vec<u64> = self.jobs.iter().filter(|j| j.is_active()).map(|j| j.id).collect();
        // waiting jobs first, so that none of them starts when the running one stops
        for &id in ids.iter().rev() {
            self.cancel(id, now);
        }
    }

    /// The worker reported the end of a job.
    pub fn finish(&mut self, id: u64, result: Result<JobSummary, UserError>, now: f64) {
        let Some(j) = self.jobs.iter_mut().find(|j| j.id == id) else { return };
        if j.state != JobState::Running {
            return; // already cancelled while waiting
        }
        j.snap = j.live.snapshot();
        j.ended_at = Some(now);
        j.state = match result {
            Ok(s) => JobState::Done(s),
            Err(e) if e.is_cancelled() => JobState::Cancelled,
            Err(e) => JobState::Failed(e),
        };
    }

    /// Read the running job's counters (once per frame).
    pub fn observe(&mut self, now: f64) {
        for j in self.jobs.iter_mut().filter(|j| j.is_running()) {
            let s = j.live.snapshot();
            if s.phase != j.snap.phase {
                // every phase counts from zero
                j.tracker.reset();
            }
            if matches!(s.phase, Phase::Working | Phase::Verifying) {
                j.tracker.push(Sample { t: now, done_bytes: s.done_bytes, tokens: s.tokens, model_secs: s.model_secs, coder_secs: s.coder_secs, host_secs: s.host_secs });
            }
            j.snap = s;
        }
    }

    /// Remove finished, failed and cancelled jobs from the list.
    pub fn clear_finished(&mut self) {
        self.jobs.retain(|j| j.is_active());
    }

    /// An active job will write to this path.
    pub fn output_taken(&self, path: &Path) -> bool {
        self.jobs.iter().any(|j| j.is_active() && (j.spec.result == path || j.spec.output == path))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::device::DeviceChoice;
    use crate::errors::ErrorKind;

    fn spec(name: &str) -> JobSpec {
        JobSpec { id: 0, op: Op::Compress, inputs: vec![name.into()], output: format!("{name}.tnc").into(), result: format!("{name}.tnc").into(), archive: false, overwrite: false, device: DeviceChoice::Auto, streams: 32, verify: false, model_dir: None, select: Vec::new(), base: String::new(), rename_existing: false, no_metadata: false }
    }

    fn queue3() -> JobQueue {
        let mut q = JobQueue::new();
        for (i, n) in ["a.txt", "b.txt", "c.txt"].iter().enumerate() {
            q.push(&[i as u64 + 10], n, 1000, spec(n), Some(10.0));
        }
        q
    }

    #[test]
    fn one_job_runs_at_a_time_in_order() {
        let mut q = queue3();
        assert_eq!(q.waiting_count(), 3);
        let (s1, _) = q.start_next(1.0).unwrap();
        assert_eq!(s1.id, 1);
        assert!(q.start_next(1.0).is_none(), "one at a time");
        assert_eq!(q.running().unwrap().id, 1);
        q.finish(1, Ok(JobSummary { original_bytes: 1000, compressed_bytes: 120, ..Default::default() }), 5.0);
        assert!(matches!(q.get(1).unwrap().state, JobState::Done(_)));
        assert_eq!(q.get(1).unwrap().elapsed(99.0), Some(4.0));
        let (s2, _) = q.start_next(5.0).unwrap();
        assert_eq!(s2.id, 2);
        q.finish(2, Err(UserError::other("boom")), 6.0);
        assert!(matches!(q.get(2).unwrap().state, JobState::Failed(_)));
        // a failure does not stop the queue
        assert_eq!(q.start_next(6.0).unwrap().0.id, 3);
        q.finish(3, Ok(JobSummary::default()), 7.0);
        assert!(!q.has_active());
        assert!(q.start_next(8.0).is_none());
        q.clear_finished();
        assert!(q.jobs.is_empty());
    }

    #[test]
    fn cancelling_a_waiting_job_is_immediate() {
        let mut q = queue3();
        q.start_next(0.0).unwrap();
        q.cancel(2, 1.0);
        assert_eq!(q.get(2).unwrap().state, JobState::Cancelled);
        assert!(q.get(2).unwrap().live.is_cancelled());
        q.finish(1, Ok(JobSummary::default()), 2.0);
        // the cancelled job is skipped
        assert_eq!(q.start_next(2.0).unwrap().0.id, 3);
        // a late report for a job that is not running changes nothing
        q.finish(2, Ok(JobSummary::default()), 3.0);
        assert_eq!(q.get(2).unwrap().state, JobState::Cancelled);
    }

    #[test]
    fn cancelling_a_running_job_waits_for_the_worker() {
        let mut q = queue3();
        let (_, live) = q.start_next(0.0).unwrap();
        q.cancel(1, 1.0);
        let j = q.get(1).unwrap();
        assert!(j.is_running() && j.is_stopping(), "still running until the worker confirms");
        assert!(live.is_cancelled());
        assert_eq!(j.phase_text(), "Stopping…");
        assert!(q.start_next(1.0).is_none(), "nothing starts while it stops");
        q.finish(1, Err(UserError::cancelled()), 1.5);
        assert_eq!(q.get(1).unwrap().state, JobState::Cancelled);
        assert_eq!(q.get(1).unwrap().phase_text(), "Cancelled — nothing was left behind");
    }

    #[test]
    fn cancel_all_leaves_nothing_to_start() {
        let mut q = queue3();
        q.start_next(0.0).unwrap();
        q.cancel_all(1.0);
        assert_eq!(q.waiting_count(), 0);
        q.finish(1, Err(UserError::cancelled()), 2.0);
        assert!(!q.has_active());
        assert!(q.start_next(2.0).is_none());
        assert!(q.jobs.iter().all(|j| j.state == JobState::Cancelled));
    }

    #[test]
    fn observing_feeds_the_tracker_and_phases_reset_it() {
        let mut q = queue3();
        let (_, live) = q.start_next(0.0).unwrap();
        live.set_phase(Phase::LoadingModel);
        q.observe(0.5);
        assert_eq!(q.running().unwrap().phase_text(), "Loading the language model…");
        assert_eq!(q.running().unwrap().eta(), None);
        live.set_phase(Phase::Working);
        for i in 0..=10u64 {
            live.set_progress(i * 100, 10_000, i * 25);
            live.set_times(i * 900_000_000, i * 40_000_000, i * 60_000_000);
            q.observe(1.0 + i as f64);
        }
        let j = q.running().unwrap();
        assert_eq!(j.phase_text(), "Compressing");
        assert!((j.tracker.bytes_per_sec().unwrap() - 100.0).abs() < 1e-6);
        assert!((j.eta().unwrap() - 90.0).abs() < 1e-6);
        assert!((j.split().unwrap().model - 0.9).abs() < 1e-3);
        assert_eq!(j.snap.fraction(), Some(0.1));
        // the double-check starts from zero
        live.set_phase(Phase::Verifying);
        live.set_progress(0, 10_000, 0);
        q.observe(12.0);
        assert_eq!(q.running().unwrap().tracker.bytes_per_sec(), None);
        assert_eq!(q.running().unwrap().phase_text(), "Step 2 of 2: Double-checking the result");
    }

    #[test]
    fn outputs_of_active_jobs_are_taken() {
        let mut q = queue3();
        assert!(q.output_taken(Path::new("b.txt.tnc")));
        assert!(!q.output_taken(Path::new("z.txt.tnc")));
        q.cancel(2, 0.0);
        assert!(!q.output_taken(Path::new("b.txt.tnc")));
    }

    #[test]
    fn summaries_in_plain_words() {
        let s = JobSummary { output: "/x/alice29.txt.tnc".into(), original_bytes: 152_089, compressed_bytes: 17_600, setup_secs: 5.0, work_secs: 21.0, ..Default::default() };
        assert_eq!(done_text(Op::Compress, &s), "Compressed to 12% of its size (from 152.1 KB to 17.6 KB) in 0:26");
        assert_eq!(done_status(Op::Compress, &s), "Done — 12% of original");
        let x = JobSummary { output: "/x/alice29.txt".into(), original_bytes: 152_089, compressed_bytes: 17_600, work_secs: 30.0, verified: true, ..Default::default() };
        assert_eq!(done_text(Op::Extract, &x), "Extracted 152.1 KB in 0:30 — verified, identical to the original");
        let mut q = queue3();
        q.start_next(0.0);
        q.finish(1, Err(UserError::from_format(&tn_codec::FormatError::BadMagic)), 1.0);
        assert_eq!(q.get(1).unwrap().phase_text(), "This is not a TurboNacrith file");
        assert!(matches!(&q.get(1).unwrap().state, JobState::Failed(e) if e.kind == ErrorKind::NotTnc));
    }
}
