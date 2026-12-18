# Changelog

All notable changes to `zstd-codec` and `zstd-codec-cpu` are documented in this file.
The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and both crates
share one version.

## [Unreleased]

## [0.11.5] - 2026-12-18

### Changed

- Huffman-coded literals decode faster: `Fast` frames 7–8% with AVX2 and 2% with
  the portable decoder. `FastDecode` frames, whose literals are raw, are unchanged.

## [0.11.4] - 2026-12-18

### Fixed

- `zstd-codec-cli` ships `LICENSE` and `NOTICE`, which version 0.11.3 omitted.

## [0.11.3] - 2026-12-18

### Added

- `zstd-codec-cli` installs `zc`. It accepts a subset of `zstd` options and maps
  levels 1–19 to `zstd-codec` levels. `zc` finishes writing each regular output
  file before moving it into place.
- GitHub releases include static `zc` binaries for x86-64 and AArch64 Linux.

### Fixed

- `Frame::rebuild` returns `Error::Corrupt` if an FSE table lacks a sequence code.
  With overflow checks enabled, this could cause a panic in 0.11.2.
- `Frame::dissect_parallel` and `Frame::rebuild_parallel` process a batch once the
  table count reaches or exceeds 32,768. Many small blocks with their own tables
  could exhaust memory in 0.11.2.
- `Frame::content_len` returns `Error::Corrupt` instead of overflowing when block
  lengths sum past `usize::MAX`.

## [0.11.2] - 2026-12-18

### Added

- With `std`, `Frame::dissect_parallel` returns the same frame and byte count as
  `Frame::dissect`. `Frame::rebuild_parallel` appends the same bytes as `Frame::rebuild`.
  Both use at most the requested number of threads. With `threads = 48` on a 169 MB
  frame, dissection time fell from 3.2 s to 0.22 s and rebuild time from 3.3 s to 0.42 s.

### Changed

- `Frame::dissect` reads sequence bitstreams a word at a time. On the same frame,
  single-threaded dissection took half the time (1.6 s, down from 3.2 s).

## [0.11.1] - 2026-12-18

### Added

- `dissect::Frame::dissect` extracts a frame's structure.
  `Frame::rebuild` reproduces supported frames byte for byte from that structure
  and the decoded content.

## [0.11.0] - 2026-12-17

### Added

- `Level::Strong` extends the `Best` row search with three-byte repeat matches
  and sampled long-distance matches in 4 MiB jobs. On four package archives
  of 43 to 226 MB, it wrote 15.8% fewer bytes than `Best` and took 1.6 times
  as long on one thread and 0.9 times as long on four. An encoder retains
  about 22 MiB.
- `Level::Max` uses a binary tree over the last 32 MiB, a cost-based parser
  and long-distance matches. On the same archives, it wrote 22.4% fewer
  bytes than `Best` and took 33 times as long. An encoder retains up to
  about 290 MiB.
- Both levels use windows of up to 128 MiB. Set `max_window` to `1 << 27` on
  a `Reader`. A `Writer` buffers up to 256 MiB plus one 128 KiB block of input.
- With `std`, `Encoder::compress_parallel` can use up to four threads at
  `Strong`. It produces the same bytes as `Encoder::compress` at any thread count.
- The `zc` example in `zstd-codec-cpu` times one file at a chosen level and thread count.

### Changed

- **Breaking (API):** `Level` is now `#[non_exhaustive]`. Add a wildcard arm
  when matching on it outside the crate.
- `FastDecode`, `Fast`, `Better` and `Best` frames and trained dictionaries are
  unchanged.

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

[Unreleased]: https://github.com/wallix/zstd/compare/v0.11.5...HEAD
[0.11.5]: https://github.com/wallix/zstd/compare/v0.11.4...v0.11.5
[0.11.4]: https://github.com/wallix/zstd/compare/v0.11.3...v0.11.4
[0.11.3]: https://github.com/wallix/zstd/compare/v0.11.2...v0.11.3
[0.11.2]: https://github.com/wallix/zstd/compare/v0.11.1...v0.11.2
[0.11.1]: https://github.com/wallix/zstd/compare/v0.11.0...v0.11.1
[0.11.0]: https://github.com/wallix/zstd/compare/v0.10.2...v0.11.0
[0.10.2]: https://github.com/wallix/zstd/compare/v0.10.1...v0.10.2
[0.10.1]: https://github.com/wallix/zstd/compare/v0.10.0...v0.10.1
[0.10.0]: https://github.com/wallix/zstd/compare/v0.9.0...v0.10.0
[0.9.0]: https://github.com/wallix/zstd/releases/tag/v0.9.0
