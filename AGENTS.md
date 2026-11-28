# AGENTS.md

Guidance for coding agents working in `bezcaptcha`.

## Project Overview

Single-crate Rust (edition 2024, nightly toolchain) library and Axum server for stateless-token, replay-protected path-tracing CAPTCHAs:

- `src/lib.rs` — SHAKE256 dual-MAC token issuance/verification, bounded `AttemptStore` / `SpentNonceStore`, `AppState`, `VerifyError`, and HTTP DTOs.
- `src/captcha.rs` — Arc-length resampled cubic Bézier generation, harmonic Fourier jitter, 3D bridge weaves, underpass swerves, `skrifa` + `ab_glyph_rasterizer` glyph rendering, `CaptchaError`, and lossless WebP encoding (`zenwebp`).
- `src/main.rs` — Production Axum HTTP server (`/api/captcha/challenge`, `/api/captcha/verify`).
- `src/bin/main_debug.rs` — Debug server returning ground-truth answers and optional `?debug_overlay=true`.
- `src/bin/test_captcha.rs` — End-to-end generator and verification CLI (writes `test_captcha_*.webp` into the current working directory; run from a temporary directory to avoid polluting the repo root).
- `benches/captcha_benchmark.rs` — Criterion benchmarks for image generation and token operations.
- `assets/minimal.ttf` — Subsetted Iosevka font (`--no-hinting`, dropped `name`, `post`, `OS/2` tables).
- `assets/solver.py` — Automated solver benchmark harness.

## Toolchain, Lints, and Dependencies

- **Nightly toolchain**: Required by `rust-toolchain.toml` and `rustfmt.toml` (`group_imports = "StdExternalCrate"`, `imports_granularity = "Crate"`).
- **Strict lint policy** (`Cargo.toml`):
  - `[lints.rust]`: `unsafe_code = "forbid"`, `unused_must_use = "deny"`, `missing_docs = "warn"`.
  - `[lints.clippy]`: `unwrap_used`, `expect_used`, `panic`, `todo`, `unimplemented`, `indexing_slicing`, `await_holding_lock`, `await_holding_refcell_ref`, and `mem_forget` are denied; default groups and selective pedantic lints (`doc_markdown`, `missing_errors_doc`, `must_use_candidate`, `semicolon_if_nothing_returned`, `unused_self`, `wildcard_imports`, `uninlined_format_args`) are enabled.
  - Use `#[expect(lint, reason = "...")]` instead of `#[allow(...)]` for localized test/bench exceptions.
- **Font stack**: Use `skrifa` (`default-features = false, features = ["std"]`) + `ab_glyph_rasterizer`. Do not introduce `ab_glyph` or `ttf-parser` (unmaintained, RUSTSEC-2026-0192).
- **Supply chain**: All dependencies must satisfy `deny.toml` (`cargo deny check`), `supply-chain/` (`cargo vet`), and have no unused direct entries (`cargo +nightly udeps --all-targets`).

## Critical Invariants

- **DoS-resistant verification (`src/lib.rs`)**:
  - Keep `verify_captcha_token_with_hardness` allocation-free (fixed-size stack buffers).
  - Always verify `issue_mac` in constant time (`subtle::ConstantTimeEq`) *before* locking `attempts` or `spent_nonces`, so forged tokens cannot pollute or exhaust bounded stores.
  - Redact `AppState.mac_secret` in `Debug` output and never log secrets.
- **Public API hygiene**:
  - Return domain error types (`VerifyError`, `CaptchaError`, `ParseHardnessError`) without leaking third-party error types (`zenwebp`, `skrifa`) in public signatures.
  - Keep all public types `Send + Sync` (guarded by compile-time assertions in `src/lib.rs`) and document all public items with `# Errors` sections where fallible.
- **Font & rendering (`src/captcha.rs`)**:
  - `assets/minimal.ttf` omits `name`, `post`, and `OS/2` tables; derive scaling from `head`/`hhea` metrics (`units_per_em / (ascent - descent)`) and flip Y from font space (Y-up) to image space (Y-down).
  - Reuse outline, rasterizer, and alpha buffers across glyphs inside `GlyphRenderer` to avoid per-glyph allocations.
  - Keep `BASE32_ALPHABET` and `BASE32_ALPHABET_STR` in sync, keep queried wire numbers sorted ascending in prompts, and keep `LosslessConfig::new().with_quality(0.0).with_method(0)` for fast WebP encoding.
- **Solver boundary**: If `assets/solver.py` solves the CAPTCHA, harden `src/captcha.rs` without hurting human legibility; if `solver.py` fails to solve it, fix `solver.py`, not `src/captcha.rs`.

## Verification Workflow

Run these checks before finalizing changes (mirrors `release.sh`):

1. `cargo fmt --check`
2. `cargo clippy --all-targets --all-features -- -D warnings`
3. `RUSTDOCFLAGS="-D warnings" cargo doc --no-deps --all-features`
4. `cargo test --all-features`
5. `cargo deny check` (and `cargo vet` / `cargo +nightly udeps --all-targets` when changing dependencies)
6. When modifying visual rendering or glyph rasterization, generate sample images via `test_captcha` in a temporary directory and inspect them visually to confirm glyph orientation, scale, and legibility.

## Performance Verification (`cargo bench`)

Run Criterion benchmarks whenever changing geometry, glyph rendering, WebP encoding, or token creation/verification to verify performance does not degrade unexpectedly. Always pass `--bench captcha_benchmark` so Criterion flags are not forwarded to `libtest` unit-test harnesses:

- Full suite: `cargo bench --bench captcha_benchmark`
- Targeted groups: `cargo bench --bench captcha_benchmark -- image_generation` or `cargo bench --bench captcha_benchmark -- token_operations`
- Save and compare baselines across refactors:
  - Before changes: `cargo bench --bench captcha_benchmark -- --save-baseline before`
  - After changes: `cargo bench --bench captcha_benchmark -- --baseline before`

Key targets to watch:
- `image_generation/generate_path_captcha` (Medium hardness; ~5–7 ms target, sensitive to per-glyph allocations and WebP encoder settings).
- `token_operations/verify_forged_token_rejection` (must remain lock-free and allocation-free).
- `token_operations/create_captcha_token` and `token_operations/verify_valid_token_success`.
