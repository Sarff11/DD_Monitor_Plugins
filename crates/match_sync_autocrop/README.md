# match_sync_autocrop

PyO3 `abi3-py311` native accelerator for `plugins/match_sync/autocrop.py` (A2 architecture: Rust compute core + OpenCV YuNet kept in Python).

## ABI & Packaging
- Built with `pyo3 0.30` (`abi3-py311`, `generate-import-lib`, `extension-module`) using PEP 3118 `PyBuffer` (zero NumPy C-API coupling).
- PE import table links `python3.dll` (Limited API), NOT `python311.dll` / `python312.dll`, so a single `_autocrop_rs.pyd` works across Python 3.11 dev and DDMonitorCE's bundled Python 3.12.
- Pure-Rust unit tests run without linking Python: `cargo test --no-default-features --manifest-path crates/match_sync_autocrop/Cargo.toml`.

## Build

### Local (requires MSVC Build Tools + Windows SDK on Windows, or gcc/clang on Linux)
```bash
py -3.11 tools/build_autocrop_rust.py
```

### Cloud CI (GitHub Actions)
Push to `feat/autocrop-rust` or trigger `.github/workflows/build-autocrop-rust.yml` via `workflow_dispatch`, then download artifact `autocrop-rs-win64` (`_autocrop_rs.pyd`) into `plugins/match_sync/_autocrop_rs.pyd`.
