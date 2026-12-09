# Vendored crates

`egui-wgpu` 0.38.0 and `egui_kittest` 0.38.0, copied from crates.io and patched so that the
GUI and the compression engine (`tn-gpu`) share ONE wgpu (31.x). Upstream 0.38 is built
against wgpu 30. They are wired in through `[patch.crates-io]` in the workspace `Cargo.toml`.

Changes against the published sources (search for `wgpu 31`):

- `Cargo.toml` of both: wgpu `30.0` -> `31.0`; lock files, `.orig` files and upstream tests
  removed; `[[test]]` sections dropped from `egui_kittest`.
- `egui-wgpu/src/renderer.rs`: `is_srgb()` -> `has_srgb_suffix()`.
- `TextureDescriptor` literals (`renderer.rs`, `capture.rs`, `winit.rs` twice,
  `egui_kittest/src/wgpu.rs`): new field `texture_binding_view_dimension: None`.
- `egui_kittest/src/texture_to_image.rs`: `submission_index: Some(i)` -> `submission_index: i`.

Drop this folder and the `[patch]` section once egui publishes a release on the same wgpu
major as `tn-gpu`.
