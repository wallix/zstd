# Coding Guidelines

## General Conventions

- Small, surgical diffs. Preserve existing style in untouched code.
- Extend patterns already present rather than inventing new ones.
- Validate assumptions by inspecting files before large changes.
- Do not mass-format unrelated files.
- Comments, docstrings and test descriptions describe the code as it is and the behaviour a
  test checks. They do not tell the history of the change: the defect it fixes, the previous
  behaviour, how the code got there. That history goes in the commit message. A rationale for
  why the current code is right stays in the code.
- Favor the standard library over external dependencies. `zstd-codec` has none and
  `zstd-codec-cpu` depends only on `zstd-codec`; keep it that way. The `zstd` crate is a
  dev-dependency for differential tests and benchmarks only.
- Reproducibility is a hard constraint: encoded frames and trained dictionaries are
  byte-stable (see [Byte stability](../README.md#byte-stability)). A change to either byte
  sequence updates the golden hashes in `zstd-codec/tests/` in the same commit and requires
  the version bump the README describes. Do not introduce output that depends on the CPU,
  pointer width, byte order or allocator.

## Formatting Requirements

Generated code **must** pass the checks in `.github/workflows/quality.yml`:

| Check | Command |
|-------|---------|
| Format | `cargo fmt --all -- --check` |
| Lint | `cargo clippy --locked --workspace --all-targets -- -D warnings` |
| Lint, `no_std` | `cargo clippy --locked -p zstd-codec --no-default-features --all-targets -- -D warnings` |

## Rust Conventions

- Single responsibility per module; avoid cyclic dependencies.
- When you change a function's signature or return type, update every call site. A successful
  build does not prove all callers are covered — use repo-wide search or find-references first.
- `Result` with custom error enums; validate external inputs early; no panics/unwraps on
  untrusted data. Use inline interpolation in format macros: `write!(f, "Error: {key}")` not
  `write!(f, "Error: {}", key)`.
- **Panics are DoS:** compressed frames, dictionaries and declared sizes are untrusted input.
  Treat every `unwrap`, `expect`, indexing, and `as` cast on them as a potential
  denial-of-service. Use `?`, `.get()`, `checked_*`, `TryFrom`, and surface real errors. The
  workspace enables the clippy lints `unwrap_used`, `expect_used` and `panic` (allow them in
  `#[cfg(test)]` modules).
- **Propagate errors:** do not discard `Result` with `.ok()`, `.unwrap_or_default()`, or
  `let _ =` without a comment explaining why the failure is safe to ignore.
- **Stay in bytes:** stream contents are `&[u8]`/`Vec<u8>`. Never round-trip them through
  `String`; prefer `Write::write_all` over `print!`/`format!` for binary data.
- Deterministic seeds for property/fuzz tests. Co-locate fast unit tests; heavier integration
  tests under `tests/` (e.g. `zstd-codec/tests/encode.rs`).
- Measure before optimizing; document benchmark context when micro-optimizing.
