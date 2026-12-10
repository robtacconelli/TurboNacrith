//! Pinned values of numerics-1 (docs/NUMERICS.md, section "numerics-1 (frozen)"):
//! - the SHA-256 of the V calibration file compiled into the binary;
//! - the model fingerprint (every integer of the quantized model and its tables), which must
//!   not depend on how many RoPE rows are precomputed.
//!
//! The fingerprint test needs the model (TURBONACRITH_MODEL_DIR, or the per-user cache filled
//! by `tn model download`) and is skipped with a note otherwise. The RoPE rows of every
//! position below 2^24 are checked by `tn check rope` (a CI step), not here.

use sha2::{Digest, Sha256};
use tn_model::QModel;
use tn_runtime::model_store;

/// SHA-256 of data/smollm2-135m.v_amax.f64 (5760 f64 values, little-endian).
const V_CALIBRATION_SHA256: &str = "6990fdbca4d2871779e3f5d6d052874734fcdd697882481a65fca0e58fea98e5";

/// `QModel::fingerprint` of SmolLM2-135M at the pinned revision under numerics-1.
const MODEL_FINGERPRINT: u64 = 0xcaf6_625e_c802_c305;

#[test]
fn v_calibration_is_pinned() {
    let got = tn_codec::container::hex(&Sha256::digest(tn_model::quant::V_CALIBRATION));
    assert_eq!(tn_model::quant::V_CALIBRATION.len(), 30 * 3 * 64 * 8);
    assert_eq!(got, V_CALIBRATION_SHA256);
}

#[test]
fn model_fingerprint_is_pinned_and_independent_of_the_rope_table() {
    let spec = model_store::by_name(model_store::DEFAULT_MODEL).unwrap();
    let dir = match model_store::resolve_dir(std::env::var_os("TURBONACRITH_MODEL_DIR").filter(|v| !v.is_empty()).map(std::path::PathBuf::from).as_deref(), spec) {
        Ok((d, _)) if model_store::missing_files(&d, spec).is_empty() => d,
        _ => {
            eprintln!("SKIPPED: the model is not installed (set TURBONACRITH_MODEL_DIR, or run `tn model download`)");
            return;
        }
    };
    let small = QModel::load(&dir, 16).unwrap();
    assert_eq!(small.cfg.rope_theta, tn_model::tables::ROPE_THETA);
    assert_eq!(small.fingerprint(), MODEL_FINGERPRINT, "fingerprint {:016x}", small.fingerprint());
    drop(small);
    let large = QModel::load(&dir, 70_000).unwrap();
    assert_eq!(large.fingerprint(), MODEL_FINGERPRINT, "fingerprint with 70,000 precomputed RoPE rows {:016x}", large.fingerprint());
}
