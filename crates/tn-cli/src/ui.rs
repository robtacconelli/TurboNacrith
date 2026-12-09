//! Progress line and number formatting.
//!
//! On a terminal the line is refreshed in place a few times per second; otherwise one line
//! is printed every 10%. The rate is smoothed over the last few seconds.

use std::io::{IsTerminal, Write};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use std::time::{Duration, Instant};
use tn_codec::progress::{Progress, Snapshot};

pub fn fmt_time(sec: f64) -> String {
    if sec < 60.0 {
        return format!("{sec:.1}s");
    }
    let t = (sec + 0.5) as u64;
    let (m, s) = (t / 60, t % 60);
    if m < 60 {
        format!("{m}m{s:02}s")
    } else {
        format!("{}h{:02}m", m / 60, m % 60)
    }
}

/// 1234567 -> "1,234,567"
pub fn commas(v: u64) -> String {
    let s = v.to_string();
    let mut out = String::new();
    for (i, c) in s.chars().enumerate() {
        if i > 0 && (s.len() - i) % 3 == 0 {
            out.push(',');
        }
        out.push(c);
    }
    out
}

pub fn fmt_size(b: u64) -> String {
    if b < 10_000 {
        format!("{b} B")
    } else if b < 10_000_000 {
        format!("{:.1} KB", b as f64 / 1e3)
    } else if b < 10_000_000_000 {
        format!("{:.1} MB", b as f64 / 1e6)
    } else {
        format!("{:.2} GB", b as f64 / 1e9)
    }
}

const REFRESH: Duration = Duration::from_millis(250);
const WINDOW: f64 = 5.0;

struct Line {
    label: &'static str,
    t0: Instant,
    hist: Vec<(f64, Snapshot)>,
    t_first: Option<f64>,
}

impl Line {
    /// Record a sample (called on every tick, whether or not a line is printed).
    fn observe(&mut self, s: &Snapshot) {
        if s.engine.is_empty() && s.done_bytes == 0 {
            return;
        }
        let el = self.t0.elapsed().as_secs_f64();
        // rates are measured from the moment the model is ready
        self.t_first.get_or_insert(el);
        self.hist.push((el, s.clone()));
        while self.hist.len() > 2 && el - self.hist[0].0 > WINDOW {
            self.hist.remove(0);
        }
    }

    fn render(&self, s: &Snapshot, last: bool) -> String {
        let el = self.t0.elapsed().as_secs_f64();
        let (Some(t_first), Some((t_old, old))) = (self.t_first, self.hist.first()) else {
            let what = match s.phase {
                tn_codec::Phase::DownloadingModel if s.aux_total > 0 => format!("downloading model {:.0}%", 100.0 * s.aux_done as f64 / s.aux_total as f64),
                tn_codec::Phase::Idle => "preparing".to_string(),
                p => p.label().to_string(),
            };
            return format!("{}: {what}...  elapsed {}", self.label, fmt_time(el));
        };
        let dt = el - t_old;
        // smoothed over the last seconds while running; the overall average at the end
        let (tok_rate, byte_rate) = if !last && dt >= 0.5 {
            ((s.tokens - old.tokens) as f64 / dt, (s.done_bytes - old.done_bytes) as f64 / dt)
        } else {
            let since = (el - t_first).max(0.05);
            (s.tokens as f64 / since, s.done_bytes as f64 / since)
        };
        let mut line = format!("{}: ", self.label);
        if s.total_bytes > 0 {
            let pct = 100.0 * s.done_bytes.min(s.total_bytes) as f64 / s.total_bytes as f64;
            line += &format!("{pct:5.1}%  {} / {}", fmt_size(s.done_bytes), fmt_size(s.total_bytes));
        } else {
            line += &fmt_size(s.done_bytes);
        }
        line += &format!("  {} tok  {} tok/s  elapsed {}", commas(s.tokens), commas(tok_rate.round() as u64), fmt_time(el));
        if !last {
            if s.total_bytes > s.done_bytes && byte_rate > 0.0 {
                line += &format!("  ETA {}", fmt_time((s.total_bytes - s.done_bytes) as f64 / byte_rate));
            } else if s.total_bytes > 0 {
                line += "  ETA --";
            }
        }
        if !s.engine.is_empty() {
            line += &format!("  [{}]", s.engine);
        }
        line
    }
}

/// Background thread that prints the progress line to stderr.
pub struct ProgressUi {
    stop: Arc<AtomicBool>,
    ok: Arc<AtomicBool>,
    handle: Option<std::thread::JoinHandle<()>>,
}

impl ProgressUi {
    pub fn start(label: &'static str, prog: Arc<Progress>, enabled: bool) -> ProgressUi {
        let stop = Arc::new(AtomicBool::new(false));
        let ok = Arc::new(AtomicBool::new(false));
        if !enabled {
            return ProgressUi { stop, ok, handle: None };
        }
        let (stop2, ok2) = (stop.clone(), ok.clone());
        let handle = std::thread::spawn(move || {
            let tty = std::io::stderr().is_terminal();
            let mut line = Line { label, t0: Instant::now(), hist: Vec::new(), t_first: None };
            line.observe(&prog.snapshot());
            let mut next_decile = 10u64;
            let mut width = 0usize;
            let mut show = |text: String, newline: bool| {
                let mut e = std::io::stderr().lock();
                if tty {
                    width = width.max(text.chars().count());
                    let _ = write!(e, "\r{text:<width$}{}", if newline { "\n" } else { "" });
                } else {
                    let _ = writeln!(e, "{text}");
                }
                let _ = e.flush();
            };
            loop {
                let stopping = stop2.load(Ordering::Relaxed);
                let s = prog.snapshot();
                line.observe(&s);
                if stopping {
                    // final line only after success; after an error just end the line
                    if ok2.load(Ordering::Relaxed) {
                        show(line.render(&s, true), true);
                    } else if tty {
                        let _ = writeln!(std::io::stderr());
                    }
                    return;
                }
                if tty {
                    show(line.render(&s, false), false);
                } else if s.total_bytes > 0 && s.done_bytes * 100 >= next_decile * s.total_bytes && s.done_bytes < s.total_bytes {
                    while s.done_bytes * 100 >= next_decile * s.total_bytes {
                        next_decile += 10;
                    }
                    show(line.render(&s, false), true);
                }
                std::thread::sleep(REFRESH);
            }
        });
        ProgressUi { stop, ok, handle: Some(handle) }
    }

    /// Stop the thread; `ok` prints the final (100%) line.
    pub fn finish(mut self, ok: bool) {
        self.ok.store(ok, Ordering::Relaxed);
        self.stop.store(true, Ordering::Relaxed);
        if let Some(h) = self.handle.take() {
            let _ = h.join();
        }
    }
}

impl Drop for ProgressUi {
    fn drop(&mut self) {
        self.stop.store(true, Ordering::Relaxed);
        if let Some(h) = self.handle.take() {
            let _ = h.join();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn formats() {
        assert_eq!(commas(0), "0");
        assert_eq!(commas(999), "999");
        assert_eq!(commas(1000), "1,000");
        assert_eq!(commas(1234567), "1,234,567");
        assert_eq!(fmt_time(7.46), "7.5s");
        assert_eq!(fmt_time(75.0), "1m15s");
        assert_eq!(fmt_time(3725.0), "1h02m");
        assert_eq!(fmt_size(152089), "152.1 KB");
        assert_eq!(fmt_size(512), "512 B");
    }

    #[test]
    fn line_has_percent_rate_and_eta() {
        let mut l = Line { label: "Compressing", t0: Instant::now() - Duration::from_secs(10), hist: Vec::new(), t_first: None };
        let s0 = Snapshot { total_bytes: 1000, done_bytes: 0, tokens: 0, engine: String::new(), ..Default::default() };
        l.observe(&s0);
        assert!(l.render(&s0, false).contains("preparing..."));
        l.t_first = Some(0.0);
        l.hist.push((8.0, Snapshot { total_bytes: 1000, done_bytes: 100, tokens: 50, engine: "cpu".into(), ..Default::default() }));
        let s = Snapshot { total_bytes: 1000, done_bytes: 400, tokens: 250, engine: "cpu".into(), ..Default::default() };
        let text = l.render(&s, false);
        // 300 bytes and 200 tokens in ~2 s: 100 tok/s, 600 bytes left at 150 B/s = 4 s
        assert!(text.contains(" 40.0%") && text.contains("100 tok/s") && text.contains("ETA 4.0s") && text.contains("[cpu]"), "{text}");
        let done = Snapshot { total_bytes: 1000, done_bytes: 1000, tokens: 500, engine: "cpu".into(), ..Default::default() };
        let text = l.render(&done, true);
        assert!(text.contains("100.0%") && text.contains("50 tok/s") && !text.contains("ETA"), "{text}");
    }
}
