# Changelog

All notable changes to `zstd-codec` and `zstd-codec-cpu` are documented in this file.
The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and both crates
share one version.

## [Unreleased]

## [0.9.0] - 2026-12-06

### Added

- `zstd-codec`: slice and streaming Zstandard encoding and decoding in safe Rust, with four
  compression levels (`Fast`, the default, then `Light`, `Better` and `Best`), dictionary
  support and training.
- Slice encoding and decoding, frame inspection, dictionaries and training support `no_std`
  with `alloc`. Streaming I/O and runtime CPU detection use the default `std` feature.
- Encoded frames and trained dictionaries are byte-stable throughout 0.9.x.
- `zstd-codec-cpu`: runtime selection of portable or x86-64-v3 encoders and decoders.

[Unreleased]: https://github.com/wallix/zstd/compare/v0.9.0...HEAD
[0.9.0]: https://github.com/wallix/zstd/releases/tag/v0.9.0
