# Contributing to `panegrid`

Thank you for contributing to `panegrid`!

## Development Setup

1. Enable repository git hooks:
   ```bash
   git config core.hooksPath .githooks
   ```
2. Install toolchains:
   - Rust `>= 1.88` (`edition = "2024"`), `rustfmt`, `clippy`, `cargo-deny`
   - Python `>= 3.12` and `uv`
   - Node.js `>= 20` and `pnpm`
3. Run the full verification gate before opening a PR:
   ```bash
   ./scripts/verify_gate.sh
   ```

## Standards

- **License:** All contributions are licensed under `Apache-2.0`.
- **Strict ASCII in Native Sources:** `.rs`, `.lean`, `.ml`, and `.mli` files must contain ASCII characters only (enforced by `.githooks/pre-commit` and `verify_gate.sh`).
- **Compiler Strictness:** Zero warnings under `cargo clippy --workspace --all-targets -- -D warnings`, clean `cargo fmt --all -- --check`, and passing `cargo deny check licenses advisories sources`.
- **Contract Alignment:** Any change touching invariants in `CONTRACT.md` must include or update a named test in `docs/INVARIANTS.md`.
- **Honest Measurements:** Never commit fabricated benchmark numbers or unverified citations. Include GPU adapter, backend, and exact reproduction command for any latency measurement.
- **Mobile Rule:** `@panegrid/native` targets `react-native-webgpu >= 0.5.17` on React Native `>= 0.81.0`. Never add a dependency on deprecated `react-native-wgpu`.

## Commit Style

Use concise [Conventional Commits](https://www.conventionalcommits.org/) (`feat:`, `fix:`, `docs:`, `test:`, `chore:`, `ci:`).
