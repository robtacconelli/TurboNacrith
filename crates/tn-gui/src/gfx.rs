//! The wgpu side of the window: the adapter check before the window opens ([`probe`]) and
//! eframe's wgpu settings ([`wgpu_options`]), with every step written to the log (adapters
//! found, adapter chosen, device requested, surface problems).
//!
//! The rule (see `start.rs`): the window is drawn through Vulkan, Metal or DirectX 12 on a
//! hardware adapter. OpenGL and software adapters draw it only when `gpu` mode is forced. The
//! check before the window and eframe's own choice apply the same rule: in automatic mode
//! eframe's wgpu instance does not even load the OpenGL backend.

use crate::diag;
use crate::rescue::{self, TestFail};
use crate::start::Adapters;
use eframe::egui_wgpu::{wgpu, SurfaceErrorAction, WgpuConfiguration, WgpuSetup};
use std::sync::atomic::{AtomicU32, Ordering};
use std::sync::Arc;

pub use crate::rescue::TEST_FAIL_ENV;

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

/// Whether the window may be drawn through this backend without `--renderer gpu`.
pub fn window_backend(b: wgpu::Backend) -> bool {
    matches!(b, wgpu::Backend::Vulkan | wgpu::Backend::Metal | wgpu::Backend::Dx12)
}

/// The backends of the adapter check (`WGPU_BACKEND` overrides, as in eframe): all of them,
/// so that the log shows what the machine has.
fn probe_backends() -> wgpu::Backends {
    wgpu::Backends::from_env().unwrap_or(wgpu::Backends::PRIMARY | wgpu::Backends::GL)
}

/// The backends eframe's wgpu may use for the window: OpenGL only when `allow_gl` (forced
/// `gpu` mode). `WGPU_BACKEND` narrows them further.
pub fn window_backends(allow_gl: bool) -> wgpu::Backends {
    let allowed = if allow_gl { wgpu::Backends::PRIMARY | wgpu::Backends::GL } else { wgpu::Backends::VULKAN | wgpu::Backends::METAL | wgpu::Backends::DX12 };
    wgpu::Backends::from_env().unwrap_or(allowed) & allowed
}

/// Sort found adapters into [`Adapters`].
pub fn summarize(infos: &[wgpu::AdapterInfo]) -> Adapters {
    let list = |f: &dyn Fn(&wgpu::AdapterInfo) -> bool| infos.iter().filter(|i| f(i)).map(describe).collect::<Vec<_>>().join("; ");
    let hardware = |i: &wgpu::AdapterInfo| !is_software(i) && window_backend(i.backend);
    let hardware_gl = |i: &wgpu::AdapterInfo| !is_software(i) && !window_backend(i.backend);
    if infos.iter().any(hardware) {
        Adapters::Hardware(list(&hardware))
    } else if infos.iter().any(hardware_gl) {
        Adapters::OpenGlOnly(list(&hardware_gl))
    } else if infos.is_empty() {
        Adapters::None
    } else {
        Adapters::SoftwareOnly(list(&|i| is_software(i)))
    }
}

/// List the graphics adapters (no device is created; the same enumeration `tn devices` does).
pub fn probe() -> Adapters {
    let instance = wgpu::Instance::new(wgpu::InstanceDescriptor {
        backends: probe_backends(),
        flags: wgpu::InstanceFlags::from_build_config().with_env(),
        backend_options: wgpu::BackendOptions::from_env_or_default(),
        memory_budget_thresholds: wgpu::MemoryBudgetThresholds::default(),
        display: None,
    });
    let adapters = pollster::block_on(instance.enumerate_adapters(probe_backends()));
    let infos: Vec<wgpu::AdapterInfo> = adapters.iter().map(|a| a.get_info()).collect();
    for i in &infos {
        diag::line(&format!("adapter check: {}{}", describe(i), if is_software(i) { " [software]" } else { "" }));
    }
    if infos.is_empty() {
        diag::line("adapter check: no graphics adapter");
    }
    summarize(&infos)
}

/// eframe's wgpu configuration: the backends ([`window_backends`]), our adapter choice
/// ([`pick`]) and log lines. `forced`: `gpu` mode was asked for, so OpenGL and software
/// adapters may draw. Otherwise a window that only a software adapter could draw is refused
/// (the app then starts again in `software` mode, which does the same work without a driver).
pub fn wgpu_options(forced: bool) -> WgpuConfiguration {
    let test = TestFail::from_env();
    // the test switch draws on whatever there is (runners have only software adapters)
    let allow_software = forced || test.is_some();
    let mut cfg = WgpuConfiguration::default();
    let WgpuSetup::CreateNew(ref mut create) = cfg.wgpu_setup else { return cfg };
    create.instance_descriptor.backends = window_backends(forced);
    diag::line(&format!("window: wgpu backends {:?}", create.instance_descriptor.backends));
    create.native_adapter_selector = Some(Arc::new(move |adapters: &[wgpu::Adapter], surface: Option<&wgpu::Surface<'_>>| {
        rescue::heartbeat();
        if test == Some(TestFail::NoAdapter) {
            return Err(format!("{TEST_FAIL_ENV}: no adapter, on purpose"));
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
            Some(k) if !allow_software && is_software(&infos[k]) => Err(format!("only a software adapter can draw this window ({}); the CPU draws it better without a driver", describe(&infos[k]))),
            Some(k) if !forced && !window_backend(infos[k].backend) => Err(format!("only {} can draw this window; OpenGL is not used unless --renderer gpu is given", describe(&infos[k]))),
            Some(k) => {
                diag::line(&format!("window: adapter chosen {} (of {} that can present)", describe(&infos[k]), infos.len()));
                Ok(usable[k].clone())
            }
            None => Err(format!("none of the {} graphics adapters can draw this window", adapters.len())),
        }
    }));
    let base = create.device_descriptor.clone();
    create.device_descriptor = Arc::new(move |adapter: &wgpu::Adapter| {
        rescue::heartbeat();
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
        assert!(matches!(summarize(&[warp.clone(), info("Intel(R) HD Graphics 2500", T::IntegratedGpu, B::Gl)]), Adapters::OpenGlOnly(s) if s.starts_with("Gl ")));
        assert!(matches!(summarize(&[warp.clone()]), Adapters::SoftwareOnly(s) if s.contains("Basic Render Driver")));
        assert_eq!(summarize(&[]), Adapters::None);
    }

    #[test]
    fn the_window_backends_leave_out_opengl_unless_forced() {
        if std::env::var_os("WGPU_BACKEND").is_some() {
            return; // the environment decides then
        }
        assert!(!window_backends(false).contains(wgpu::Backends::GL));
        assert!(window_backends(false).contains(wgpu::Backends::VULKAN | wgpu::Backends::METAL | wgpu::Backends::DX12));
        assert!(window_backends(true).contains(wgpu::Backends::GL | wgpu::Backends::VULKAN));
        assert!(window_backend(wgpu::Backend::Dx12) && !window_backend(wgpu::Backend::Gl));
    }
}
