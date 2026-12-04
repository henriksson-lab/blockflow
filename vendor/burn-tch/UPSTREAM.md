# Burn LibTorch compatibility patch

Copied from `crates/burn-tch` in <https://github.com/mahogny/burn> at
`e20ada6837eaadf59e2e78efd572788c178c9bd5` (MIT OR Apache-2.0).
The source is retained verbatim initially. The standalone Cargo manifest
replaces workspace inheritance and pins `tch` / `torch-sys` 0.23.0 for
PyTorch/LibTorch 2.10.0, shared with drifting-distillation.
No automatic LibTorch download or version-check bypass is enabled.

`src/lib.rs` adds a test-only module, `src/runtime_compatibility.rs`, checking
that direct tch tensors pass through Burn's backend on the shared CPU/CUDA
runtime. No production tensor implementation was changed.
The pre-existing `should_support_dtypes` test is corrected to expect unsupported
I32/I16/I8/U8, matching this pinned fork's explicit I64-only integer mapping in
`IntoKind`. The old assertions contradicted that implementation; no dtype
capability or production operation was changed.

Cargo patches apply at the consuming workspace root. An external workspace that
enables Blockflow's Burn/LibTorch feature alongside drifting-distillation must
carry the same `patch."https://github.com/mahogny/burn.git"` override to this
compatibility crate. The repository workspace already supplies it.
