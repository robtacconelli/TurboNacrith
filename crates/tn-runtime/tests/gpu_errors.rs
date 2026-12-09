//! Device failures must come back as errors (`GpuError`), never as panics.
//!
//! The out-of-memory test really fills the memory of the first GPU, so it is `#[ignore]`d:
//! run it alone with `cargo test --release -p tn-runtime --test gpu_errors -- --ignored`
//! (needs TURBONACRITH_MODEL_DIR and a hardware GPU).

use std::sync::Arc;
use tn_codec::pipeline::{EngineReq, ModelProvider};
use tn_model::{Backend, BackendOpts, QModel, Row};
use tn_runtime::{error_kind, ErrorKind, GpuError, LocalProvider};

#[test]
fn error_kinds_are_found_through_context() {
    let e = anyhow::Error::new(GpuError::OutOfMemory).context("cannot create the engine").context("book.txt");
    assert!(matches!(error_kind(&e), ErrorKind::Gpu(GpuError::OutOfMemory)));
    let e = anyhow::Error::new(tn_codec::Cancelled).context("x");
    assert!(matches!(error_kind(&e), ErrorKind::Cancelled));
    let e = anyhow::Error::new(tn_codec::FormatError::BadMagic).context("x");
    assert!(matches!(error_kind(&e), ErrorKind::Format(tn_codec::FormatError::BadMagic)));
    let e = anyhow::Error::new(std::io::Error::from(std::io::ErrorKind::NotFound)).context("cannot open x");
    assert!(matches!(error_kind(&e), ErrorKind::Io(_)));
    assert!(matches!(error_kind(&anyhow::anyhow!("text")), ErrorKind::Other));
    // a missing model directory is a value, without command-line wording
    let dir = std::env::temp_dir().join(format!("tn-runtime-nomodel-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let mut prov = LocalProvider::new(Some(dir.clone()), "cpu", true);
    let e = prov.select(None).unwrap_err();
    match error_kind(&e) {
        ErrorKind::Model(tn_runtime::ModelError::Missing { dir: d, files, .. }) => assert!(d == &dir && files.len() == 3, "{e:#}"),
        k => panic!("{k:?}: {e:#}"),
    }
    assert!(!format!("{e:#}").contains("tn model"), "{e:#}");
    std::fs::remove_dir_all(&dir).unwrap();
}

#[test]
#[ignore = "fills the memory of the GPU"]
fn gpu_out_of_memory_is_an_error_and_the_provider_falls_back() {
    let Some(dir) = std::env::var_os("TURBONACRITH_MODEL_DIR") else {
        eprintln!("SKIPPED: set TURBONACRITH_MODEL_DIR");
        return;
    };
    let m = Arc::new(QModel::load(std::path::Path::new(&dir), 4096).unwrap());
    let opts = BackendOpts { window: 2048, sinks: 4, att16: false, max_batch: 256, max_seqs: 64 };
    // about 1.8 GB each: keep them until the device refuses
    let mut held = Vec::new();
    let err = loop {
        match tn_gpu::GpuBackend::new(m.clone(), opts.clone(), "", false) {
            Ok(b) => held.push(b),
            Err(e) => break e,
        }
        assert!(held.len() < 64, "the device never ran out of memory");
    };
    eprintln!("engine {} failed: {err:#}", held.len() + 1);
    assert!(matches!(error_kind(&err), ErrorKind::Gpu(GpuError::OutOfMemory)), "{err:#}");

    // with the memory still nearly full, the provider settles for fewer streams
    let mut prov = LocalProvider::new(Some(dir.into()), "gpu", true);
    prov.select(None).unwrap();
    let req = EngineReq { window: 2048, sinks: 4, att16: false, max_seqs: 64, max_batch: 256, max_pos: 4096 };
    match prov.engine(&req) {
        Ok(mut e) => {
            eprintln!("provider engine: {} sequences instead of 64", e.max_seqs);
            assert!(e.max_seqs < 64);
            let info = prov.last_engine().unwrap().clone();
            eprintln!("provider engine: {} MB of device memory", info.device_bytes >> 20);
            assert!(info.max_seqs == e.max_seqs && info.is_gpu && info.device_bytes > 100 << 20);
            let mut out = [tn_model::ints::CdfAnswer { token: 0, lo: 0, hi: 0 }];
            e.backend.forward_cdf(&[Row { seq: 0, pos: 0, token: 0 }], &[tn_model::ints::CdfQuery::Encode(1)], &mut out).unwrap();
            assert!(out[0].hi > out[0].lo);
        }
        Err(e) => {
            eprintln!("provider: {e:#}");
            assert!(matches!(error_kind(&e), ErrorKind::Gpu(GpuError::OutOfMemory)), "{e:#}");
        }
    }
    // after the memory is released everything works again in this process
    drop(held);
    let mut b = tn_gpu::GpuBackend::new(m, opts, "", false).unwrap();
    let mut out = [tn_model::ints::CdfAnswer { token: 0, lo: 0, hi: 0 }];
    b.forward_cdf(&[Row { seq: 0, pos: 0, token: 0 }], &[tn_model::ints::CdfQuery::Encode(1)], &mut out).unwrap();
    assert!(out[0].hi > out[0].lo);
}
