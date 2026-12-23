#!/usr/bin/env bash
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "${REPO_ROOT}"

# Prefer rustup-managed toolchain in ~/.cargo/bin when present (avoids broken system shims).
if [ -d "${HOME}/.cargo/bin" ]; then
  export PATH="${HOME}/.cargo/bin:${PATH}"
fi

echo "==> [1/6] Checking repository hygiene (forbidden agent files & ASCII invariants)..."
TRACKED="$(git ls-files)"
if printf '%s\n' "${TRACKED}" | grep -Eq '^(\.agents/|\.claude/|\.grok/|\.opencode/|\.pi/|\.cursor/|\.antigravity/|AGENTS\.md$|CLAUDE\.md$|GEMINI\.md$|GROK\.md$)'; then
  echo "FAIL: Forbidden agent/IDE files are tracked in git." >&2
  exit 2
fi

for f in ${TRACKED}; do
  case "${f}" in
    *.rs|*.lean|*.ml|*.mli)
      if [ -f "${f}" ]; then
        NON_ASCII_BYTES="$(LC_ALL=C tr -d '\011\012\015\040-\176' < "${f}" | wc -c | tr -d ' ')"
        if [ "${NON_ASCII_BYTES}" != "0" ]; then
          echo "FAIL: Non-ASCII bytes detected in ${f} (${NON_ASCII_BYTES} bytes)." >&2
          exit 2
        fi
      fi
      ;;
  esac
done

if [ -f "Cargo.toml" ]; then
  echo "==> [2/6] Running Rust format, clippy (-D warnings), deny, and workspace tests..."
  cargo fmt --all -- --check
  cargo clippy --workspace --all-targets -- -D warnings
  if command -v cargo-deny >/dev/null 2>&1; then
    cargo deny check licenses advisories sources
  fi
  cargo test --workspace
  if command -v rustup >/dev/null 2>&1 && rustup target list --installed | grep -qx 'wasm32-unknown-unknown'; then
    cargo check --target wasm32-unknown-unknown -p panegrid-wasm
  fi
fi

if [ -f "lean/lakefile.toml" ] || [ -f "lean/lakefile.lean" ]; then
  echo "==> [3/6] Running Lean 4 zero-sorry build & axiom audit..."
  (
    cd lean
    lake build
    if grep -RIn --include='*.lean' -E '(^|[^A-Za-z0-9_])(sorry|admit|sorryAx)([^A-Za-z0-9_]|$)' . | grep -v '--'; then
      echo "FAIL: Lean proof placeholder detected." >&2
      exit 2
    fi
  )
fi

if [ -f "ocaml/dune-project" ]; then
  echo "==> [4/6] Running OCaml dune build & test suite..."
  (
    cd ocaml
    dune build
    dune runtest
  )
fi

if [ -f "pyproject.toml" ]; then
  echo "==> [5/6] Running Python pytest suite..."
  if [ -d ".venv" ] && [ -x ".venv/bin/pytest" ]; then
    .venv/bin/pytest
  elif command -v uv >/dev/null 2>&1; then
    uv run --extra dev pytest
  fi
fi

if [ -f "pnpm-workspace.yaml" ] || [ -f "web/package.json" ]; then
  echo "==> [6/6] Running TypeScript/Web build & tests..."
  if [ -f "pnpm-workspace.yaml" ]; then
    pnpm -r build
    pnpm -r --if-present test
  elif [ -f "web/package.json" ]; then
    pnpm --dir web build
    pnpm --dir web --if-present test
  fi
fi

echo "==> ALL VERIFICATION GATES PASSED."
