//! The GPU self-test's failure paths, with a fault injected into the comparison (no device here
//! computes wrongly): an explicitly chosen GPU must then fail with `GpuError::WrongResults`,
//! and `auto` (or a GPU chosen with `set_cpu_fallback`) must compress on the CPU, to the same
//! bytes as the CPU device. Also: without the fault the self-test passes.
//!
//! Needs the model (TURBONACRITH_MODEL_DIR, or the per-user cache filled by `tn model
//! download`) and a GPU adapter; skipped with a note otherwise. TN_GOLDEN_DEVICES (as for the
//! golden test of tn-cli) restricts the GPUs: its `gpu...` entries, none when it lists no GPU
//! (CI sets it to `cpu`).

use std::sync::{Arc, Mutex};
use tn_codec::pipeline::{EngineReq, ModelProvider};
use tn_codec::{Params, Progress};
use tn_runtime::{error_kind, ErrorKind, GpuError, Hooks, LocalProvider, SelfTest};

/// The GPU devices to test, or `None` (with the reason) to skip.
fn gpu_devices() -> Result<Vec<String>, String> {
    if !LocalProvider::new(None, "cpu", true).model_present() {
        return Err("the model is not installed (set TURBONACRITH_MODEL_DIR, or run `tn model download`)".into());
    }
    let list: Vec<String> = match std::env::var("TN_GOLDEN_DEVICES") {
        Ok(d) => d.split(',').map(|s| s.trim().to_string()).filter(|s| s.starts_with("gpu")).collect(),
        Err(_) => tn_runtime::devices().into_iter().filter(|d| d.id.starts_with("gpu")).map(|d| d.id).collect(),
    };
    if list.is_empty() {
        return Err("no GPU device (TN_GOLDEN_DEVICES lists none, or the machine has no adapter)".into());
    }
    Ok(list)
}

/// A provider whose messages are collected.
fn provider(device: &str) -> (LocalProvider, Arc<Mutex<Vec<String>>>) {
    let said = Arc::new(Mutex::new(Vec::new()));
    let s = said.clone();
    let hooks = Hooks { print: false, log: Some(Arc::new(move |t: &str| s.lock().unwrap().push(t.to_string()))), progress: None };
    (LocalProvider::with_hooks(None, device, hooks), said)
}

fn sample() -> Vec<u8> {
    std::fs::read(std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../tests/golden/streams.orig")).unwrap()
}

fn compress(prov: &mut LocalProvider, data: &[u8]) -> anyhow::Result<Vec<u8>> {
    let mut out = Vec::new();
    tn_codec::compress(&mut &data[..], Some(data.len() as u64), &mut out, &Params::default(), prov, &Progress::new())?;
    Ok(out)
}

fn req() -> EngineReq {
    let p = Params::default();
    EngineReq { window: p.window, sinks: p.sinks, att16: p.att16, max_seqs: 1, max_batch: 1024, max_pos: 4096 }
}

#[test]
fn self_test_refuses_a_wrong_gpu_and_auto_falls_back_to_the_cpu() {
    let devices = match gpu_devices() {
        Ok(d) => d,
        Err(why) => {
            eprintln!("SKIPPED: {why}");
            return;
        }
    };
    let data = sample();
    let cpu_bytes = compress(&mut LocalProvider::new(None, "cpu", true), &data).unwrap();

    for dev in &devices {
        // without a fault: the test passes and the engine is a GPU engine
        let (mut prov, _) = provider(dev);
        prov.select(None).unwrap();
        let e = prov.engine(&req()).unwrap_or_else(|e| panic!("{dev}: {e:#}"));
        let info = prov.last_engine().unwrap().clone();
        println!("{dev}: {} / {}", info.name, info.self_test);
        assert!(info.is_gpu, "{dev}");
        assert!(matches!(info.self_test, SelfTest::Passed { .. } | SelfTest::PassedBefore), "{dev}: {:?}", info.self_test);
        prov.recycle(e);
        // the same process asks again: no second test (the pooled engine or the record)
        drop(prov);
        let (mut prov, _) = provider(dev);
        prov.select(None).unwrap();
        prov.engine(&req()).unwrap();
        assert_eq!(prov.last_engine().unwrap().self_test, SelfTest::PassedBefore, "{dev}");
        drop(prov);

        // (a) explicitly chosen and wrong: the self-test error, naming the adapter and the place
        let (mut prov, said) = provider(dev);
        prov.inject_selftest_fault();
        prov.select(None).unwrap();
        let err = match prov.engine(&req()) {
            Ok(_) => panic!("{dev}: the injected fault was not found"),
            Err(e) => e,
        };
        let text = format!("{err:#}");
        println!("{dev}: {text}");
        match error_kind(&err) {
            ErrorKind::Gpu(GpuError::WrongResults { adapter, at }) => {
                assert!(info.name.contains(adapter.split(" (").next().unwrap()), "{adapter} / {}", info.name);
                // the fault is in the last call: every call before it was compared and equal
                let calls: Vec<&str> = at.split("forward call ").nth(1).unwrap().split(' ').collect();
                assert!(calls[0] == calls[2] && calls[1] == "of" && at.contains("CDF answer"), "{at}");
            }
            k => panic!("{dev}: {k:?}: {text}"),
        }
        assert!(text.contains("gives wrong results and cannot be used for compression"), "{text}");
        assert!(prov.take_fallback().is_none() && said.lock().unwrap().iter().all(|s| !s.contains("using the CPU")));
        drop(prov);

        // (b) chosen on the user's behalf: compressed on the CPU, to the CPU's bytes
        let (mut prov, said) = provider(dev);
        prov.inject_selftest_fault();
        prov.set_cpu_fallback(true);
        let bytes = compress(&mut prov, &data).unwrap_or_else(|e| panic!("{dev}: {e:#}"));
        assert_eq!(bytes, cpu_bytes, "{dev}: the CPU fallback wrote other bytes");
        assert!(!prov.last_engine().unwrap().is_gpu);
        let f = prov.take_fallback().expect("a fallback is reported");
        assert!(matches!(f.gpu_error, Some(GpuError::WrongResults { .. })), "{f:?}");
        let said = said.lock().unwrap().clone();
        println!("{dev}: said {said:?}");
        let line = said.iter().find(|s| s.ends_with("; using the CPU")).expect("one line says why");
        assert!(line.contains("gives wrong results") && !line.contains('\n'), "{line}");
        // later engines of that provider are CPU engines, without another attempt
        prov.engine(&EngineReq { max_seqs: 4, max_batch: 1, ..req() }).unwrap();
        assert!(!prov.last_engine().unwrap().is_gpu && prov.take_fallback().is_none());
    }

    // (c) `auto` on a machine with a real GPU: the same, on its first real adapter
    if tn_runtime::devices().iter().any(|d| matches!(d.kind, tn_runtime::DeviceKind::DiscreteGpu | tn_runtime::DeviceKind::IntegratedGpu)) {
        let (mut prov, said) = provider("auto");
        prov.inject_selftest_fault();
        let bytes = compress(&mut prov, &data).unwrap();
        assert_eq!(bytes, cpu_bytes, "auto: the CPU fallback wrote other bytes");
        assert!(!prov.last_engine().unwrap().is_gpu);
        assert!(prov.take_fallback().is_some_and(|f| matches!(f.gpu_error, Some(GpuError::WrongResults { .. }))));
        println!("auto: said {:?}", said.lock().unwrap());
    }
}
