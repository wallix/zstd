# Changelog

## [Unreleased]

## 0.1.0

- Initial release of `zstd-codec` with slice and streaming Zstandard encoding
  and decoding, four compression levels, dictionary support and training.
- Slice encoding and decoding, frame inspection, dictionaries and training support
  `no_std` with `alloc`. Streaming I/O and runtime CPU detection use the default `std` feature.
- Encoded frames and trained dictionaries are byte-stable throughout 0.1.x.
- Initial release of `zstd-codec-cpu` with runtime selection of portable or
  x86-64-v3 encoders and decoders.
