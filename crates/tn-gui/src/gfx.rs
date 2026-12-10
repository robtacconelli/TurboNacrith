//! The wgpu side of the window: the adapter check before the window opens ([`probe`]) and
//! eframe's wgpu settings ([`wgpu_options`]), with every step written to the log (adapters
//! found, adapter chosen, device requested, surface problems).

use crate::diag;
use crate::start::Adapters;
use eframe::egui_wgpu::{wgpu, SurfaceErrorAction, WgpuConfiguration, WgpuSetup};
use std::sync::atomic::{AtomicU32, Ordering};
use std::sync::Arc;

/// `TURBONACRITH_GUI_TEST_GPU_FAIL=1` (tests only): the `gpu` window finds no adapter, to test
/// the restart in `software` mode.
pub const TEST_FAIL_ENV: &str = "TURBONACRITH_GUI_TEST_GPU_FAIL";

/// One line about an adapter.
pub fn describe(i: &wgpu::AdapterInfo) -> String {
    format!("{:?} \"{}\" ({:?}, driver \"{}\" {})", i.backend, i.name, i.device_type, i.driver, i.driver_info)
}

/// Whether an adapter is a software rasteriser (WARP, llvmpipe/lavapipe, SwiftShader).
pub fn is_software(i: &wgpu::AdapterInfo) -> bool {
    i.device_type == wgpu::DeviceType::Cpu || ["Basic Render Driver", "llvmpipe", "lavapipe", "SwiftShader", "softpipe"].iter().any(|n| i.name.contains(n))
}

/// The adapter for drawing: hardware before software; discrete, integrated, then others;
/// Vulkan or Metal, then DirectX 12, then OpenGL.
pub fn pick(infos: &[wgpu::AdapterInfo]) -> Option<usize> {
    let rank = |i: &wgpu::AdapterInfo| match i.device_type {
        wgpu::DeviceType::DiscreteGpu => 0,
        wgpu::DeviceType::IntegratedGpu => 1,
        wgpu::DeviceType::VirtualGpu | wgpu::DeviceType::Other => 2,
        wgpu::DeviceType::Cpu => 3,
    };
    let backend_rank = |b: wgpu::Backend| match b {
        wgpu::Backend::Vulkan | wgpu::Backend::Metal => 0,
        wgpu::Backend::Dx12 => 1,
        _ => 2,
    };
    (0..infos.len()).min_by_key(|&k| (is_software(&infos[k]), rank(&infos[k]), backend_rank(infos[k].backend)))
}

/// The backends eframe's wgpu uses (`WGPU_BACKEND` overrides, as in eframe).
fn backends() -> wgpu::Backends {
    wgpu::Backends::from_env().unwrap_or(wgpu::Backends::PRIMARY | wgpu::Backends::GL)
}

/// Sort found adapters into [`Adapters`].
pub fn summarize(infos: &[wgpu::AdapterInfo]) -> Adapters {
    let list = |sw: bool| infos.iter().filter(|i| is_software(i) == sw).map(describe).collect::<Vec<_>>().join("; ");
    if infos.iter().any(|i| !is_software(i)) {
        Adapters::Hardware(list(false))
    } else if infos.is_empty() {
        Adapters::None
    } else {
        Adapters::SoftwareOnly(list(true))
    }
}

/// List the graphics adapters (no device is created; the same enumeration `tn devices` does).
pub fn probe() -> Adapters {
    let instance = wgpu::Instance::new(wgpu::InstanceDescriptor {
        backends: backends(),
        flags: wgpu::InstanceFlags::from_build_config().with_env(),
        backend_options: wgpu::BackendOptions::from_env_or_default(),
        memory_budget_thresholds: wgpu::MemoryBudgetThresholds::default(),
        display: None,
    });
    let adapters = pollster::block_on(instance.enumerate_adapters(backends()));
    let infos: Vec<wgpu::AdapterInfo> = adapters.iter().map(|a| a.get_info()).collect();
    for i in &infos {
        diag::line(&format!("adapter check: {}{}", describe(i), if is_software(i) { " [software]" } else { "" }));
    }
    if infos.is_empty() {
        diag::line("adapter check: no graphics adapter");
    }
    summarize(&infos)
}

/// eframe's wgpu configuration: our adapter choice ([`pick`]) and log lines.
pub fn wgpu_options() -> WgpuConfiguration {
    let mut cfg = WgpuConfiguration::default();
    let WgpuSetup::CreateNew(ref mut create) = cfg.wgpu_setup else { return cfg };
    create.native_adapter_selector = Some(Arc::new(|adapters: &[wgpu::Adapter], surface: Option<&wgpu::Surface<'_>>| {
        if std::env::var_os(TEST_FAIL_ENV).is_some_and(|v| v == "1") {
            return Err(format!("{TEST_FAIL_ENV}=1: no adapter, on purpose"));
        }
        // only adapters that can present to this window
        let usable: Vec<&wgpu::Adapter> = adapters.iter().filter(|a| surface.is_none_or(|s| a.is_surface_supported(s))).collect();
        for a in adapters {
            if !usable.iter().any(|u| std::ptr::eq(*u, a)) {
                diag::line(&format!("window: cannot present with {}", describe(&a.get_info())));
            }
        }
        let infos: Vec<wgpu::AdapterInfo> = usable.iter().map(|a| a.get_info()).collect();
        match pick(&infos) {
            Some(k) => {
                diag::line(&format!("window: adapter chosen {} (of {} that can present)", describe(&infos[k]), infos.len()));
                Ok(usable[k].clone())
            }
            None => Err(format!("none of the {} graphics adapters can draw this window", adapters.len())),
        }
    }));
    let base = create.device_descriptor.clone();
    create.device_descriptor = Arc::new(move |adapter: &wgpu::Adapter| {
        diag::line("window: requesting the device; then the surface is configured and the shaders compiled");
        base(adapter)
    });
    let base_status = cfg.on_surface_status.clone();
    static REPORTED: AtomicU32 = AtomicU32::new(0);
    cfg.on_surface_status = Arc::new(move |status: &wgpu::CurrentSurfaceTexture| -> SurfaceErrorAction {
        if REPORTED.fetch_add(1, Ordering::Relaxed) < 20 {
            diag::line(&format!("window: surface frame not available: {status:?}"));
        }
        base_status(status)
    });
    cfg
}

#[cfg(test)]
mod tests {
    use super::*;

    fn info(name: &str, t: wgpu::DeviceType, b: wgpu::Backend) -> wgpu::AdapterInfo {
        wgpu::AdapterInfo { name: name.into(), ..wgpu::AdapterInfo::new(t, b) }
    }

    #[test]
    fn hardware_before_software() {
        use wgpu::{Backend as B, DeviceType as T};
        let warp = info("Microsoft Basic Render Driver", T::Cpu, B::Dx12);
        let iris = info("Intel(R) Iris(R) Plus Graphics", T::IntegratedGpu, B::Dx12);
        let iris_vk = info("Intel(R) Iris(R) Plus Graphics", T::IntegratedGpu, B::Vulkan);
        let rtx = info("NVIDIA GeForce RTX 5060", T::DiscreteGpu, B::Vulkan);
        let llvm = info("llvmpipe (LLVM 20.1.2, 256 bits)", T::Cpu, B::Vulkan);
        assert!(is_software(&warp) && is_software(&llvm) && !is_software(&iris));
        assert_eq!(pick(&[warp.clone(), iris.clone()]), Some(1));
        assert_eq!(pick(&[iris.clone(), iris_vk.clone()]), Some(1));
        assert_eq!(pick(&[llvm.clone(), iris.clone(), rtx.clone()]), Some(2));
        assert_eq!(pick(&[warp.clone()]), Some(0));
        assert_eq!(pick(&[]), None);

        assert!(matches!(summarize(&[warp.clone(), iris.clone()]), Adapters::Hardware(s) if s.contains("Iris") && !s.contains("Basic")));
        assert!(matches!(summarize(&[warp.clone()]), Adapters::SoftwareOnly(s) if s.contains("Basic Render Driver")));
        assert_eq!(summarize(&[]), Adapters::None);
    }
}
