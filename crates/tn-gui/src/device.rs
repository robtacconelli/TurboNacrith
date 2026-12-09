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
    /// the id the runtime selects this device by (`cpu`, `gpu:<name>`, `gpu#<n>`)
    #[serde(default)]
    pub runtime_id: String,
}

impl DeviceInfo {
    pub fn cpu(threads: usize) -> DeviceInfo {
        DeviceInfo {
            choice: DeviceChoice::Cpu,
            name: "CPU".to_string(),
            backend: if threads == 1 { "1 thread".to_string() } else { format!("{threads} threads") },
            kind: DeviceKind::Cpu,
            detail: "This computer's processor".to_string(),
            runtime_id: "cpu".to_string(),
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
    // Vulkan first: it is the backend the engine is verified on (DirectX 12 is not yet)
    let best = |want: &dyn Fn(&DeviceInfo) -> bool| devices.iter().filter(|d| want(d)).min_by_key(|d| d.backend != "Vulkan");
    // an experimental API (DirectX 12) only when chosen by hand: it once hung a real machine
    let auto = || {
        best(&|d| d.kind == DeviceKind::DiscreteGpu && !is_experimental(d))
            .or_else(|| best(&|d| d.kind.is_real_gpu() && !is_experimental(d)))
            .or_else(|| devices.iter().find(|d| d.kind == DeviceKind::Cpu))
            .or_else(|| devices.first())
    };
    match choice {
        DeviceChoice::Auto => auto(),
        other => devices
            .iter()
            .find(|d| d.choice == *other)
            // a choice saved by name only (before backends were listed separately)
            .or_else(|| match other {
                DeviceChoice::Gpu(name) => best(&|d| d.name == *name),
                _ => None,
            })
            .or_else(auto),
    }
}

impl DeviceInfo {
    /// A graphics adapter as the system reports it. `backend`: "Vulkan", "Metal", "Dx12", ...
    pub fn gpu(name: &str, backend: &str, kind: DeviceKind, detail: &str) -> DeviceInfo {
        let backend = match backend {
            "Dx12" => "DirectX 12",
            "BrowserWebGpu" => "WebGPU",
            "Gl" => "OpenGL",
            other => other,
        };
        // the same card can be listed once per graphics API (Vulkan and DirectX 12 on
        // Windows): the backend is part of what is chosen
        DeviceInfo { choice: DeviceChoice::Gpu(format!("{name} — {backend}")), name: name.to_string(), backend: backend.to_string(), kind, detail: detail.to_string(), runtime_id: format!("gpu:{name}") }
    }
}

/// The list shown in the device selector: real GPUs first (discrete, integrated, other), then
/// the CPU, then software implementations. Adapters reported twice under one name (the same
/// card through two APIs) are listed once, because the runtime selects adapters by name.
pub fn order_devices(gpus: Vec<DeviceInfo>, cpu: DeviceInfo) -> Vec<DeviceInfo> {
    let mut out: Vec<DeviceInfo> = Vec::new();
    for d in gpus {
        if d.kind != DeviceKind::Cpu && !out.iter().any(|o| o.name == d.name && o.backend == d.backend) {
            out.push(d);
        }
    }
    out.sort_by_key(|d| {
        let kind = match d.kind {
            DeviceKind::DiscreteGpu => 0,
            DeviceKind::IntegratedGpu => 1,
            DeviceKind::OtherGpu => 2,
            DeviceKind::Cpu => 3,
            DeviceKind::SoftwareGpu => 4,
        };
        (kind, d.backend != "Vulkan")
    });
    let at = out.iter().position(|d| d.kind == DeviceKind::SoftwareGpu).unwrap_or(out.len());
    out.insert(at, cpu);
    out
}

/// A graphics API the engine is not verified on yet (DirectX 12: on a real Windows machine
/// with an Intel card the device measurement never came back through it).
pub fn is_experimental(d: &DeviceInfo) -> bool {
    d.kind.is_gpu() && d.backend == "DirectX 12"
}

/// Hidden from the device list unless the user asks for experimental entries: a DirectX 12
/// entry of a card that is also offered through Vulkan.
pub fn hidden_by_default(d: &DeviceInfo, all: &[DeviceInfo]) -> bool {
    is_experimental(d) && all.iter().any(|o| o.name == d.name && o.backend == "Vulkan")
}

/// The entries of the device selector.
pub fn shown_devices(all: &[DeviceInfo], show_experimental: bool) -> Vec<&DeviceInfo> {
    all.iter().filter(|d| show_experimental || !hidden_by_default(d, all)).collect()
}

/// The label of an entry in the selector: experimental APIs say so.
pub fn menu_label(d: &DeviceInfo) -> String {
    if is_experimental(d) {
        format!("{} (experimental)", d.label())
    } else {
        d.label()
    }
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

    #[test]
    fn directx12_is_hidden_behind_vulkan_and_marked_experimental() {
        let all = order_devices(
            vec![
                DeviceInfo::gpu("Intel(R) Iris(R) Plus Graphics", "Dx12", DeviceKind::IntegratedGpu, ""),
                DeviceInfo::gpu("Intel(R) Iris(R) Plus Graphics", "Vulkan", DeviceKind::IntegratedGpu, ""),
                DeviceInfo::gpu("Old Card", "Dx12", DeviceKind::DiscreteGpu, ""),
            ],
            DeviceInfo::cpu(8),
        );
        let shown: Vec<String> = shown_devices(&all, false).iter().map(|d| menu_label(d)).collect();
        assert_eq!(shown, ["Old Card — DirectX 12 (experimental)", "Intel(R) Iris(R) Plus Graphics — Vulkan", "CPU — 8 threads"]);
        assert_eq!(shown_devices(&all, true).len(), 4);
        // Automatic never picks an experimental entry: Vulkan, else the CPU
        assert_eq!(resolve(&DeviceChoice::Auto, &all).unwrap().label(), "Intel(R) Iris(R) Plus Graphics — Vulkan");
        let only_dx: Vec<DeviceInfo> = all.iter().filter(|d| d.backend != "Vulkan").cloned().collect();
        assert_eq!(resolve(&DeviceChoice::Auto, &only_dx).unwrap().label(), "CPU — 8 threads");
        // chosen by hand, it is used
        let dx = DeviceChoice::Gpu("Old Card — DirectX 12".into());
        assert_eq!(resolve(&dx, &all).unwrap().backend, "DirectX 12");
    }

    fn gpus() -> Vec<DeviceInfo> {
        vec![
            DeviceInfo::gpu("llvmpipe (LLVM 20.1.2, 256 bits)", "Vulkan", DeviceKind::SoftwareGpu, "llvmpipe Mesa 25"),
            DeviceInfo::gpu("NVIDIA GeForce RTX 5060", "Vulkan", DeviceKind::DiscreteGpu, "NVIDIA 580.1"),
            DeviceInfo::gpu("NVIDIA GeForce RTX 5060", "Dx12", DeviceKind::DiscreteGpu, "x"),
        ]
    }

    #[test]
    fn orders_and_labels_devices() {
        let d = order_devices(gpus(), DeviceInfo::cpu(16));
        let labels: Vec<String> = d.iter().map(|x| x.label()).collect();
        // one card under two graphics APIs is two choices, Vulkan first
        assert_eq!(labels, ["NVIDIA GeForce RTX 5060 — Vulkan", "NVIDIA GeForce RTX 5060 — DirectX 12", "CPU — 16 threads", "llvmpipe (LLVM 20.1.2, 256 bits) — Vulkan"]);
        assert_eq!(d[0].kind, DeviceKind::DiscreteGpu);
        assert_eq!(d[3].kind, DeviceKind::SoftwareGpu);
        assert_ne!(d[0].choice, d[1].choice);
        assert_ne!(d[0].key(), d[1].key(), "speed is remembered per backend");
        assert!(d[0].detail.contains("NVIDIA"));
        assert_eq!(d[0].key(), "gpu|NVIDIA GeForce RTX 5060|Vulkan");
        assert_eq!(d[2].key(), "cpu|16 threads");
        assert_eq!(DeviceInfo::gpu("X", "Dx12", DeviceKind::IntegratedGpu, "").backend, "DirectX 12");
    }

    #[test]
    fn auto_prefers_real_gpu_then_cpu() {
        let d = order_devices(gpus(), DeviceInfo::cpu(8));
        assert_eq!(resolve(&DeviceChoice::Auto, &d).unwrap().label(), "NVIDIA GeForce RTX 5060 — Vulkan");
        assert_eq!(resolve(&DeviceChoice::Cpu, &d).unwrap().name, "CPU");
        // DirectX 12 listed first (as Windows may): automatic still means Vulkan, and
        // DirectX 12 is used only when chosen, or when it is all there is
        let mut win = gpus();
        win.swap(1, 2);
        let d12_first = order_devices(win.clone(), DeviceInfo::cpu(8));
        assert_eq!(resolve(&DeviceChoice::Auto, &d12_first).unwrap().backend, "Vulkan");
        assert_eq!(resolve(&d12_first[1].choice.clone(), &d12_first).unwrap().backend, "DirectX 12");
        // DirectX 12 alone: experimental, so automatic means the CPU (it can still be chosen)
        let only_d12 = order_devices(vec![win[1].clone()], DeviceInfo::cpu(8));
        assert_eq!(resolve(&DeviceChoice::Auto, &only_d12).unwrap().kind, DeviceKind::Cpu);
        // a choice saved by the card's name alone still finds the card
        assert_eq!(resolve(&DeviceChoice::Gpu("NVIDIA GeForce RTX 5060".into()), &d).unwrap().backend, "Vulkan");
        // only a software rasterizer: auto means the CPU
        let d = order_devices(gpus()[..1].to_vec(), DeviceInfo::cpu(8));
        assert_eq!(resolve(&DeviceChoice::Auto, &d).unwrap().kind, DeviceKind::Cpu);
        // explicit choice of the software adapter is respected
        let sw = DeviceChoice::Gpu("llvmpipe (LLVM 20.1.2, 256 bits) — Vulkan".into());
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
