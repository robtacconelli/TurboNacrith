//! Numbers as people read them: sizes, speeds, durations.

/// "512 bytes", "152.1 KB", "4.2 MB", "1.35 GB" (decimal units, as file managers show them).
pub fn size(bytes: u64) -> String {
    let b = bytes as f64;
    if bytes < 1000 {
        format!("{bytes} bytes")
    } else if b < 999_950.0 {
        format!("{:.1} KB", b / 1e3)
    } else if b < 999_950_000.0 {
        format!("{:.1} MB", b / 1e6)
    } else {
        format!("{:.2} GB", b / 1e9)
    }
}

/// Bytes per second: "850 bytes/s", "6.1 KB/s", "2.3 MB/s".
pub fn rate(bytes_per_sec: f64) -> String {
    if !bytes_per_sec.is_finite() || bytes_per_sec <= 0.0 {
        return "—".to_string();
    }
    if bytes_per_sec < 1000.0 {
        format!("{:.0} bytes/s", bytes_per_sec)
    } else if bytes_per_sec < 99_950.0 {
        format!("{:.1} KB/s", bytes_per_sec / 1e3)
    } else if bytes_per_sec < 999_500.0 {
        format!("{:.0} KB/s", bytes_per_sec / 1e3)
    } else {
        format!("{:.1} MB/s", bytes_per_sec / 1e6)
    }
}

/// A running clock: "0:07", "3:25", "1:02:09".
pub fn clock(secs: f64) -> String {
    let t = if secs.is_finite() && secs > 0.0 { secs.round() as u64 } else { 0 };
    let (h, m, s) = (t / 3600, (t / 60) % 60, t % 60);
    if h > 0 {
        format!("{h}:{m:02}:{s:02}")
    } else {
        format!("{m}:{s:02}")
    }
}

/// A duration in words, rounded the way a person would say it:
/// "a few seconds", "20 seconds", "1 minute", "4 minutes", "1 hour 20 minutes", "5 hours", "2 days".
pub fn duration_words(secs: f64) -> String {
    if !secs.is_finite() || secs < 0.0 {
        return "an unknown time".to_string();
    }
    let plural = |n: u64, unit: &str| if n == 1 { format!("1 {unit}") } else { format!("{n} {unit}s") };
    if secs < 5.0 {
        "a few seconds".to_string()
    } else if secs < 55.0 {
        // to the nearest 5 seconds
        plural(((secs / 5.0).round() * 5.0) as u64, "second")
    } else if secs < 90.0 {
        "1 minute".to_string()
    } else if secs < 3570.0 {
        plural((secs / 60.0).round() as u64, "minute")
    } else if secs < 86_400.0 {
        // to the nearest 5 minutes
        let mins = ((secs / 300.0).round() * 5.0) as u64;
        let (h, m) = (mins / 60, mins % 60);
        if m == 0 || h >= 5 {
            plural(((secs / 3600.0).round() as u64).max(1), "hour")
        } else {
            format!("{} {}", plural(h, "hour"), plural(m, "minute"))
        }
    } else {
        let d = secs / 86_400.0;
        if d < 10.0 {
            let whole = d.floor() as u64;
            let hours = ((d - whole as f64) * 24.0).round() as u64;
            if hours == 0 {
                plural(whole, "day")
            } else if hours == 24 {
                plural(whole + 1, "day")
            } else {
                format!("{} {}", plural(whole, "day"), plural(hours, "hour"))
            }
        } else {
            plural(d.round() as u64, "day")
        }
    }
}

/// "12%" / "0.4%" / "100%": how much of the original size is left.
pub fn percent(part: u64, whole: u64) -> String {
    if whole == 0 {
        return "—".to_string();
    }
    let p = 100.0 * part as f64 / whole as f64;
    if p < 10.0 {
        format!("{p:.1}%")
    } else {
        format!("{p:.0}%")
    }
}

/// 1234567 -> "1,234,567"
pub fn commas(v: u64) -> String {
    let s = v.to_string();
    let mut out = String::with_capacity(s.len() + s.len() / 3);
    for (i, c) in s.chars().enumerate() {
        if i > 0 && (s.len() - i) % 3 == 0 {
            out.push(',');
        }
        out.push(c);
    }
    out
}

/// Shorten a long path or name in the middle: "a-very-long…name.txt".
pub fn middle_ellipsis(s: &str, max_chars: usize) -> String {
    let n = s.chars().count();
    if n <= max_chars || max_chars < 5 {
        return s.to_string();
    }
    let keep = max_chars - 1;
    let head = keep / 2;
    let tail = keep - head;
    let h: String = s.chars().take(head).collect();
    let t: String = s.chars().skip(n - tail).collect();
    format!("{h}…{t}")
}

/// An estimate that may run longer: "about 20 seconds" or "20 to 40 seconds".
pub fn duration_range(secs: f64, upto: Option<f64>) -> String {
    let low = duration_words(secs);
    match upto.map(duration_words) {
        Some(high) if high != low => {
            // "20 seconds to 40 seconds" reads better as "20 to 40 seconds"
            let (ln, lu) = low.split_once(' ').unwrap_or((&low, ""));
            let (_, hu) = high.split_once(' ').unwrap_or((&high, ""));
            if lu.trim_end_matches('s') == hu.trim_end_matches('s') && ln.parse::<u64>().is_ok() {
                format!("{ln} to {high}")
            } else {
                format!("{low} to {high}")
            }
        }
        _ => format!("about {low}"),
    }
}

/// A calendar date (UTC) from seconds since 1970: "2026-12-09".
pub fn date(unix: i64) -> String {
    // days-to-civil, Howard Hinnant's algorithm
    let z = unix.div_euclid(86_400) + 719_468;
    let era = z.div_euclid(146_097);
    let doe = z.rem_euclid(146_097);
    let yoe = (doe - doe / 1460 + doe / 36_524 - doe / 146_096) / 365;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let d = doy - (153 * mp + 2) / 5 + 1;
    let m = if mp < 10 { mp + 3 } else { mp - 9 };
    let y = yoe + era * 400 + if m <= 2 { 1 } else { 0 };
    format!("{y:04}-{m:02}-{d:02}")
}

/// Seconds to add to UTC for the local time at `unix` (0 when unknown).
pub fn local_offset(unix: i64) -> i64 {
    #[cfg(unix)]
    {
        let t = unix as libc::time_t;
        // SAFETY: `tm` is plain data written by localtime_r; both pointers are valid.
        let mut tm: libc::tm = unsafe { std::mem::zeroed() };
        if unsafe { libc::localtime_r(&t, &mut tm) }.is_null() {
            return 0;
        }
        tm.tm_gmtoff
    }
    #[cfg(windows)]
    {
        use windows_sys::Win32::Foundation::{FILETIME, SYSTEMTIME};
        use windows_sys::Win32::System::Time::{FileTimeToSystemTime, SystemTimeToFileTime, SystemTimeToTzSpecificLocalTime};
        let ticks = (unix + 11_644_473_600).max(0) as u64 * 10_000_000;
        let ft = FILETIME { dwLowDateTime: ticks as u32, dwHighDateTime: (ticks >> 32) as u32 };
        // SAFETY: plain data structures, valid pointers, a null time zone means the current one.
        unsafe {
            let mut utc: SYSTEMTIME = std::mem::zeroed();
            let mut local: SYSTEMTIME = std::mem::zeroed();
            let mut back: FILETIME = std::mem::zeroed();
            if FileTimeToSystemTime(&ft, &mut utc) == 0 || SystemTimeToTzSpecificLocalTime(std::ptr::null(), &utc, &mut local) == 0 || SystemTimeToFileTime(&local, &mut back) == 0 {
                return 0;
            }
            let local_ticks = ((back.dwHighDateTime as u64) << 32) | back.dwLowDateTime as u64;
            (local_ticks as i64 - ticks as i64) / 10_000_000
        }
    }
    #[cfg(not(any(unix, windows)))]
    {
        let _ = unix;
        0
    }
}

/// Local date and time, to the minute: "2026-12-09 14:03".
pub fn date_time(unix: i64) -> String {
    let t = unix + local_offset(unix);
    let m = t.rem_euclid(86_400) / 60;
    format!("{} {:02}:{:02}", date(t), m / 60, m % 60)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sizes_and_rates() {
        assert_eq!(size(0), "0 bytes");
        assert_eq!(size(512), "512 bytes");
        assert_eq!(size(152_089), "152.1 KB");
        assert_eq!(size(999_960), "1.0 MB");
        assert_eq!(size(4_200_000), "4.2 MB");
        assert_eq!(size(1_350_000_000), "1.35 GB");
        assert_eq!(rate(0.0), "—");
        assert_eq!(rate(850.0), "850 bytes/s");
        assert_eq!(rate(6_100.0), "6.1 KB/s");
        assert_eq!(rate(250_000.0), "250 KB/s");
        assert_eq!(rate(2_300_000.0), "2.3 MB/s");
    }

    #[test]
    fn clocks_and_words() {
        assert_eq!(clock(7.2), "0:07");
        assert_eq!(clock(205.0), "3:25");
        assert_eq!(clock(3729.0), "1:02:09");
        assert_eq!(clock(f64::NAN), "0:00");
        assert_eq!(duration_words(2.0), "a few seconds");
        assert_eq!(duration_words(22.0), "20 seconds");
        assert_eq!(duration_words(70.0), "1 minute");
        assert_eq!(duration_words(250.0), "4 minutes");
        assert_eq!(duration_words(3600.0), "1 hour");
        assert_eq!(duration_words(4800.0), "1 hour 20 minutes");
        assert_eq!(duration_words(5.4 * 3600.0), "5 hours");
        assert_eq!(duration_words(2.0 * 86_400.0), "2 days");
        assert_eq!(duration_words(2.5 * 86_400.0), "2 days 12 hours");
        assert_eq!(duration_words(30.0 * 86_400.0), "30 days");
    }

    #[test]
    fn misc() {
        assert_eq!(percent(12, 100), "12%");
        assert_eq!(percent(4, 1000), "0.4%");
        assert_eq!(percent(1, 0), "—");
        assert_eq!(commas(1234567), "1,234,567");
        assert_eq!(middle_ellipsis("short.txt", 20), "short.txt");
        let m = middle_ellipsis("a-very-long-file-name-indeed.txt", 15);
        assert_eq!(m.chars().count(), 15);
        assert!(m.starts_with("a-very-") && m.ends_with(".txt") && m.contains('…'), "{m}");
    }

    #[test]
    fn ranges() {
        assert_eq!(duration_range(22.0, None), "about 20 seconds");
        assert_eq!(duration_range(22.0, Some(44.0)), "20 to 45 seconds");
        assert_eq!(duration_range(40.0, Some(80.0)), "40 seconds to 1 minute");
        assert_eq!(duration_range(240.0, Some(360.0)), "4 to 6 minutes");
        assert_eq!(duration_range(2.0, Some(4.0)), "about a few seconds");
        assert_eq!(duration_range(240.0, Some(250.0)), "about 4 minutes");
    }

    #[test]
    fn dates() {
        assert_eq!(date(0), "1970-01-01");
        assert_eq!(date(951_782_400), "2000-02-29");
        assert_eq!(date(1_796_774_400), "2026-12-09");
        assert_eq!(date(-86_400), "1969-12-31");
    }
}
