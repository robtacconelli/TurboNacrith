//! Devices the compressor can run on, and (optional) system-wide GPU statistics.

use serde::{Deserialize, Serialize};

/// What the user picked in the device selector. Stored in the config file.
#[derive(Clone, Debug, PartialEq, Eq, Hash, Serialize, Deserialize, Default)]
pub enum DeviceChoice {
    /// The fastest device found: a real GPU if there is one, else the CPU.
    #[default]
    Auto,
    Cpu,
    /// A graphics adapter, by the name the system reports.
    Gpu(String),
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum DeviceKind {
    DiscreteGpu,
    IntegratedGpu,
    /// A software implementation of the GPU API (lavapipe, WARP): works, slower than the CPU backend.
    SoftwareGpu,
    OtherGpu,
    Cpu,
}

impl DeviceKind {
    pub fn is_gpu(self) -> bool {
        self != DeviceKind::Cpu
    }
    pub fn is_real_gpu(self) -> bool {
        matches!(self, DeviceKind::DiscreteGpu | DeviceKind::IntegratedGpu | DeviceKind::OtherGpu)
    }
}

/// One selectable device.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct DeviceInfo {
    /// what to put in the config to select it
    pub choice: DeviceChoice,
    /// "NVIDIA GeForce RTX 5060" / "CPU"
    pub name: String,
    /// "Vulkan", "Metal", "DirectX 12" / "16 threads"
    pub backend: String,
    pub kind: DeviceKind,
    /// driver and other technical details (for the details view)
    pub detail: String,
}

impl DeviceInfo {
    pub fn cpu(threads: usize) -> DeviceInfo {
        DeviceInfo {
            choice: DeviceChoice::Cpu,
            name: "CPU".to_string(),
            backend: if threads == 1 { "1 thread".to_string() } else { format!("{threads} threads") },
            kind: DeviceKind::Cpu,
            detail: "This computer's processor".to_string(),
        }
    }

    /// "NVIDIA GeForce RTX 5060 — Vulkan" / "CPU — 16 threads"
    pub fn label(&self) -> String {
        format!("{} — {}", self.name, self.backend)
    }

    /// Key of the speed cache: a measurement belongs to one device on one backend.
    pub fn key(&self) -> String {
        match self.kind {
            DeviceKind::Cpu => format!("cpu|{}", self.backend),
            _ => format!("gpu|{}|{}", self.name, self.backend),
        }
    }

    /// One word for what the device is, for labels such as "Model (graphics card)".
    pub fn noun(&self) -> &'static str {
        match self.kind {
            DeviceKind::Cpu => "processor",
            DeviceKind::SoftwareGpu => "software graphics",
            _ => "graphics card",
        }
    }
}

pub fn cpu_threads() -> usize {
    std::thread::available_parallelism().map(|n| n.get()).unwrap_or(1)
}

/// The device `choice` means, given the devices found. `Auto` takes the first discrete GPU,
/// then any other real GPU, then the CPU (a software rasterizer is slower than the CPU
/// backend, so `Auto` never picks one). A GPU that is no longer present falls back to `Auto`.
pub fn resolve<'a>(choice: &DeviceChoice, devices: &'a [DeviceInfo]) -> Option<&'a DeviceInfo> {
    let auto = || {
        devices
            .iter()
            .find(|d| d.kind == DeviceKind::DiscreteGpu)
            .or_else(|| devices.iter().find(|d| d.kind.is_real_gpu()))
            .or_else(|| devices.iter().find(|d| d.kind == DeviceKind::Cpu))
            .or_else(|| devices.first())
    };
    match choice {
        DeviceChoice::Auto => auto(),
        other => devices.iter().find(|d| d.choice == *other).or_else(auto),
    }
}

/// Parse one line of `tn_gpu::list_adapters()`:
/// `name | Backend | DeviceType | driver ... | max_buffer ... | packed_4x8_dot ...`.
pub fn parse_adapter_line(line: &str) -> Option<DeviceInfo> {
    let mut parts = line.split(" | ");
    let name = parts.next()?.trim();
    let backend = parts.next()?.trim();
    let device_type = parts.next()?.trim();
    if name.is_empty() {
        return None;
    }
    let detail: Vec<&str> = parts.collect();
    let kind = match device_type {
        "DiscreteGpu" => DeviceKind::DiscreteGpu,
        "IntegratedGpu" => DeviceKind::IntegratedGpu,
        "Cpu" => DeviceKind::SoftwareGpu,
        _ => DeviceKind::OtherGpu,
    };
    let backend = match backend {
        "Dx12" => "DirectX 12",
        "BrowserWebGpu" => "WebGPU",
        "Gl" => "OpenGL",
        other => other,
    };
    Some(DeviceInfo { choice: DeviceChoice::Gpu(name.to_string()), name: name.to_string(), backend: backend.to_string(), kind, detail: detail.join(", ") })
}

/// Device list from adapter lines + the CPU. Adapters reported twice under one name (the
/// same card through two APIs) are listed once: the backend selects adapters by name.
pub fn devices_from_adapter_lines(lines: &[String], threads: usize) -> Vec<DeviceInfo> {
    let mut out: Vec<DeviceInfo> = Vec::new();
    for l in lines {
        if let Some(d) = parse_adapter_line(l) {
            if !out.iter().any(|o| o.name == d.name) {
                out.push(d);
            }
        }
    }
    out.sort_by_key(|d| match d.kind {
        DeviceKind::DiscreteGpu => 0,
        DeviceKind::IntegratedGpu => 1,
        DeviceKind::OtherGpu => 2,
        DeviceKind::SoftwareGpu => 4,
        DeviceKind::Cpu => 3,
    });
    let at = out.iter().position(|d| d.kind == DeviceKind::SoftwareGpu).unwrap_or(out.len());
    out.insert(at, DeviceInfo::cpu(threads));
    out
}

// ---- system-wide GPU statistics ---------------------------------------------------------------

/// A reading of the whole graphics card (every program, not just this one).
#[derive(Clone, Copy, Debug, PartialEq, Default)]
pub struct SystemGpuSample {
    /// how busy the card is, 0..=100
    pub utilisation_percent: Option<f32>,
    pub memory_used_bytes: Option<u64>,
    pub memory_total_bytes: Option<u64>,
    pub temperature_c: Option<f32>,
}

/// Overall GPU utilisation is not available portably through wgpu. An implementation of this
/// trait asks the system instead (NVML on NVIDIA, sysfs `gpu_busy_percent` on AMD/Intel Linux,
/// PDH counters on Windows, IOReport on macOS). The default knows nothing, and the device
/// panel then shows only what this program measures itself.
///
/// Implementations must not start other programs (no `nvidia-smi`): load the vendor library or
/// read the system interface directly.
pub trait SystemGpuStats: Send {
    /// A fresh reading for the named adapter, or `None` when nothing is known.
    fn sample(&mut self, adapter_name: &str) -> Option<SystemGpuSample> {
        let _ = adapter_name;
        None
    }
    /// Short name of the source, for the details view.
    fn source(&self) -> &'static str {
        "not available"
    }
}

/// The default: no system statistics.
#[derive(Default)]
pub struct NoSystemGpuStats;

impl SystemGpuStats for NoSystemGpuStats {}

// TODO(later phase): `NvmlGpuStats`: dlopen `libnvidia-ml.so.1` / `nvml.dll` (e.g. with
// `libloading`), `nvmlInit_v2`, match the adapter by name with `nvmlDeviceGetName`, then
// `nvmlDeviceGetUtilizationRates` and `nvmlDeviceGetMemoryInfo` once per second.
// TODO(later phase): Linux sysfs (`/sys/class/drm/card*/device/gpu_busy_percent`) for AMD and Intel.

#[cfg(test)]
mod tests {
    use super::*;

    fn lines() -> Vec<String> {
        vec![
            "llvmpipe (LLVM 20.1.2, 256 bits) | Vulkan | Cpu | driver llvmpipe Mesa 25 | max_buffer 2048 MiB, max_storage_binding 2048 MiB | packed_4x8_dot (instance) true".to_string(),
            "NVIDIA GeForce RTX 5060 | Vulkan | DiscreteGpu | driver NVIDIA 580.1 | max_buffer 8192 MiB, max_storage_binding 4096 MiB | packed_4x8_dot (instance) true".to_string(),
            "NVIDIA GeForce RTX 5060 | Dx12 | DiscreteGpu | driver x | y | z".to_string(),
            "garbage".to_string(),
        ]
    }

    #[test]
    fn parses_and_orders_adapters() {
        let d = devices_from_adapter_lines(&lines(), 16);
        let labels: Vec<String> = d.iter().map(|x| x.label()).collect();
        assert_eq!(labels, ["NVIDIA GeForce RTX 5060 — Vulkan", "CPU — 16 threads", "llvmpipe (LLVM 20.1.2, 256 bits) — Vulkan"]);
        assert_eq!(d[0].kind, DeviceKind::DiscreteGpu);
        assert_eq!(d[2].kind, DeviceKind::SoftwareGpu);
        assert!(d[0].detail.contains("driver NVIDIA"));
        assert_eq!(d[0].key(), "gpu|NVIDIA GeForce RTX 5060|Vulkan");
        assert_eq!(d[1].key(), "cpu|16 threads");
    }

    #[test]
    fn auto_prefers_real_gpu_then_cpu() {
        let d = devices_from_adapter_lines(&lines(), 8);
        assert_eq!(resolve(&DeviceChoice::Auto, &d).unwrap().name, "NVIDIA GeForce RTX 5060");
        assert_eq!(resolve(&DeviceChoice::Cpu, &d).unwrap().name, "CPU");
        // only a software rasterizer: auto means the CPU
        let d = devices_from_adapter_lines(&lines()[..1], 8);
        assert_eq!(resolve(&DeviceChoice::Auto, &d).unwrap().kind, DeviceKind::Cpu);
        // explicit choice of the software adapter is respected
        let sw = DeviceChoice::Gpu("llvmpipe (LLVM 20.1.2, 256 bits)".into());
        assert_eq!(resolve(&sw, &d).unwrap().kind, DeviceKind::SoftwareGpu);
        // a card that is gone falls back to auto
        assert_eq!(resolve(&DeviceChoice::Gpu("Old Card".into()), &d).unwrap().kind, DeviceKind::Cpu);
        assert!(resolve(&DeviceChoice::Auto, &[]).is_none());
    }

    #[test]
    fn default_system_stats_know_nothing() {
        let mut s = NoSystemGpuStats;
        assert_eq!(s.sample("NVIDIA GeForce RTX 5060"), None);
        assert_eq!(s.source(), "not available");
    }
}
