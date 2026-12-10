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

Drop `egui-wgpu`, `egui_kittest` and the `[patch]` section once egui publishes a release on the
same wgpu major as `tn-gpu`.

## egui_software_backend

`egui_software_backend` 0.0.3 (crates.io; MIT OR Apache-2.0; github.com/DGriffin91/egui_software_backend),
a CPU rasteriser for egui with a winit + softbuffer window. The desktop app uses it for its
`software` drawing mode (docs/GUI.md). Upstream 0.0.3 is built against egui 0.34; it is a plain path
dependency of `tn-gui` here (not a `[patch]`). Changes (search for `TurboNacrith port`):

- `Cargo.toml`: egui and egui-winit `0.34` -> `0.38`; winit and softbuffer without default features
  (no KMS/DRM, no window decorations crate); the `test_render` feature, tests, examples and images
  removed.
- egui 0.38 API: no `egui::ahash` (std `HashMap`; the crate now needs its `std` feature), several
  texture deltas per texture, `ColorImage::pixels()`, `ImageData::resolution()`, the new
  `Primitive::Clear` (skipped), `ViewportBuilder::monitor`, the new viewport commands
  `SetMonitor` and `RequestPaintWhileHidden` (ignored); texture deltas are cleared after use.
- `src/winit.rs`: a delayed repaint (`request_repaint_after`) waits for its time (upstream drew at
  once, so the app redrew continuously); the viewport info (size, monitor, focus) and the system theme are
  given to egui as eframe does; `App::on_exit` is also called when the app closes its own window; a
  pixel check of the next presented frame (`request_pixel_check` / `take_pixel_check`).
- `Cargo.toml`: winit gets `rwh_06`, `x11` and `wayland` itself (needed when the crate is built
  alone, as `cargo test --workspace` does); the two doc examples are marked `ignore` (they need
  egui_demo_lib and egui_extras, which are not here).
