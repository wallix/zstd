# Changelog

All notable changes to `zstd-codec` and `zstd-codec-cpu` are documented in this file.
The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and both crates
share one version.

## [Unreleased]

## [0.10.2] - 2026-12-14

### Added

- Each GitHub release carries a CycloneDX SBOM per crate, with checksums and a build
  provenance attestation.

## [0.10.1] - 2026-12-07

### Added

- The `zstd-codec` documentation shows how to use the AVX2 loops, through
  `zstd-codec-cpu` or by calling the x86-64-v3 constructors after checking the CPU.

## [0.10.0] - 2026-12-07

### Changed

- **Breaking (API):** `Level::Light` is renamed `Level::FastDecode`. `Level` declares its
  variants by compression ratio: `FastDecode`, `Fast` (the default), `Better`, `Best`.
- **Breaking (byte stability):** `Best` writes different frames for every input, and `Better`
  writes different frames for inputs of more than 32 KiB that fit in one block (128 KiB).
  `FastDecode` and `Fast` frames and trained dictionaries are unchanged. Frames from 0.9.x
  still decode.
- `Best` compresses more in fewer cycles: on Silesia whole files the ratio rises from 3.496
  to 3.533, and on 1 MiB and 64 KiB frames it now exceeds libzstd level 9, which it still
  encodes faster than.
- `Better` encodes frames of 64 KiB and less 2–10% faster.
- The encoder builds Huffman and FSE tables faster, which shows mostly on small frames.

## [0.9.0] - 2026-12-06

### Added

- `zstd-codec`: slice and streaming Zstandard encoding and decoding in safe Rust, with four
  compression levels (`Fast`, the default, then `Light`, `Better` and `Best`), dictionary
  support and training.
- Slice encoding and decoding, frame inspection, dictionaries and training support `no_std`
  with `alloc`. Streaming I/O and runtime CPU detection use the default `std` feature.
- Encoded frames and trained dictionaries are byte-stable throughout 0.9.x.
- `zstd-codec-cpu`: runtime selection of portable or x86-64-v3 encoders and decoders.

[Unreleased]: https://github.com/wallix/zstd/compare/v0.10.2...HEAD
[0.10.2]: https://github.com/wallix/zstd/compare/v0.10.1...v0.10.2
[0.10.1]: https://github.com/wallix/zstd/compare/v0.10.0...v0.10.1
[0.10.0]: https://github.com/wallix/zstd/compare/v0.9.0...v0.10.0
[0.9.0]: https://github.com/wallix/zstd/releases/tag/v0.9.0
