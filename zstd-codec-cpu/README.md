# zstd-codec-cpu

`zstd_codec_cpu::encoder(level)`, `decoder()`, `state()` and `reader(source, max_window)`
construct codecs from `zstd-codec`. They select loops compiled for the x86-64-v3
feature level (AVX2, BMI1, BMI2, FMA, LZCNT, MOVBE) on CPUs with those
features and use the portable implementation elsewhere. Import types
such as `Level`, `Encoder` and `Writer` from `zstd_codec`.

Calling a `#[target_feature]` constructor from baseline code requires an
unsafe call after checking the CPU features. This crate holds those two
guarded calls so the core library can enforce `#![forbid(unsafe_code)]`.
