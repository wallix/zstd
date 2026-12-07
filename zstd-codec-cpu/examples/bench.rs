//! Throughput, ratio and memory of `zstd-codec` against libzstd, as in the README.
//!
//! `cargo run --release -p zstd-codec-cpu --example bench -- <chunk files or directories>`
//!
//! Each file is one chunk. `BENCH_REPS` (default 5) sets the timed passes; each speed
//! is the best pass, in MB/s (10^6 bytes) of uncompressed data, on one thread.
//! `BENCH_DECODE=1` prints only the decode columns of the first table.

#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

use std::path::PathBuf;
use std::time::{Duration, Instant};
use zstd::zstd_safe::{CCtx, CParameter, DCtx};
use zstd_codec::{Decoder, Encoder, Level};

fn files(args: impl Iterator<Item = String>) -> Vec<PathBuf> {
    let mut out = Vec::new();
    for a in args {
        let p = PathBuf::from(a);
        if p.is_dir() {
            let mut v: Vec<_> = std::fs::read_dir(&p)
                .unwrap()
                .map(|e| e.unwrap().path())
                .filter(|p| p.is_file())
                .collect();
            v.sort();
            out.extend(v);
        } else {
            out.push(p);
        }
    }
    out
}

fn best(reps: usize, mut f: impl FnMut()) -> Duration {
    (0..reps)
        .map(|_| {
            let t = Instant::now();
            f();
            t.elapsed()
        })
        .min()
        .unwrap()
}

fn mbs(bytes: usize, d: Duration) -> f64 {
    bytes as f64 / d.as_secs_f64() / 1e6
}

fn split(chunks: &[Vec<u8>], size: Option<usize>) -> Vec<&[u8]> {
    match size {
        None => chunks.iter().map(|c| c.as_slice()).collect(),
        Some(n) => chunks.iter().flat_map(|c| c.chunks(n)).collect(),
    }
}

fn encode(enc: &mut Encoder, frames: &[&[u8]]) -> Vec<Vec<u8>> {
    frames
        .iter()
        .map(|f| {
            let mut out = Vec::new();
            enc.compress(f, &mut out);
            out
        })
        .collect()
}

fn lib_encode(cctx: &mut CCtx, level: i32, frames: &[&[u8]]) -> Vec<Vec<u8>> {
    cctx.set_parameter(CParameter::CompressionLevel(level))
        .unwrap();
    frames
        .iter()
        .map(|f| {
            let mut out = Vec::with_capacity(zstd::zstd_safe::compress_bound(f.len()));
            cctx.compress2(&mut out, f).unwrap();
            out
        })
        .collect()
}

fn total(v: &[Vec<u8>]) -> usize {
    v.iter().map(Vec::len).sum()
}

fn main() {
    let reps: usize = std::env::var("BENCH_REPS")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(5);
    let decode_only = std::env::var_os("BENCH_DECODE").is_some();
    let paths = files(std::env::args().skip(1));
    assert!(
        !paths.is_empty(),
        "usage: bench <chunk files or directories>"
    );
    let chunks: Vec<Vec<u8>> = paths.iter().map(|p| std::fs::read(p).unwrap()).collect();
    let raw: usize = chunks.iter().map(Vec::len).sum();
    let largest = chunks.iter().map(Vec::len).max().unwrap();
    println!(
        "{} chunks, {:.1} MB (avg {:.2} MB), x86-64-v3: {}, libzstd {}, {reps} passes",
        chunks.len(),
        raw as f64 / 1e6,
        raw as f64 / chunks.len() as f64 / 1e6,
        zstd_codec::x86_64_v3_available(),
        zstd::zstd_safe::version_string(),
    );

    let mut out = vec![0u8; largest];
    let mut cctx = CCtx::create();
    let mut dctx = DCtx::create();
    println!(
        "\n| Frame size | Codec | Ratio | Encode | Decode (AVX2) | Decode (portable) | libzstd decode |"
    );
    println!("| --- | --- | ---: | ---: | ---: | ---: | ---: |");
    let mut lib_rows = Vec::new();
    for (name, size) in [
        ("whole chunks", None),
        ("1 MiB", Some(1 << 20)),
        ("64 KiB", Some(64 << 10)),
    ] {
        let frames = split(&chunks, size);
        for level in [Level::FastDecode, Level::Fast] {
            let mut enc = zstd_codec_cpu::encoder(level);
            let mut comp = Vec::new();
            let te = best(if decode_only { 1 } else { reps }, || {
                comp = encode(&mut enc, &frames)
            });
            let mut dec = |d: &mut Decoder| {
                best(reps, || {
                    for (c, f) in comp.iter().zip(&frames) {
                        let n = d.decode(c, &mut out).unwrap();
                        assert_eq!(n, f.len());
                    }
                })
            };
            let tv3 = dec(&mut zstd_codec_cpu::decoder());
            let tp = dec(&mut Decoder::new());
            let tl = best(reps, || {
                for (c, f) in comp.iter().zip(&frames) {
                    let n = dctx.decompress(&mut out[..], c).unwrap();
                    assert_eq!(n, f.len());
                }
            });
            println!(
                "| {name} | {level:?} | {:.3} | {:.0} | {:.0} | {:.0} | {:.0} |",
                raw as f64 / total(&comp) as f64,
                mbs(raw, te),
                mbs(raw, tv3),
                mbs(raw, tp),
                mbs(raw, tl),
            );
        }
        if decode_only {
            continue;
        }
        // libzstd level 1 for the encode comparison.
        let mut comp = Vec::new();
        let t = best(reps, || comp = lib_encode(&mut cctx, 1, &frames));
        let td = best(reps, || {
            for c in &comp {
                dctx.decompress(&mut out[..], c).unwrap();
            }
        });
        lib_rows.push(format!(
            "| {name} | libzstd 1 | {:.3} | {:.0} | {:.0} |",
            raw as f64 / total(&comp) as f64,
            mbs(raw, t),
            mbs(raw, td)
        ));
    }
    if decode_only {
        return;
    }
    println!("\n| Frame size | Codec | Ratio | Encode | Decode |");
    println!("| --- | --- | ---: | ---: | ---: |");
    for r in lib_rows {
        println!("{r}");
    }

    // Ratios of the slower levels against libzstd, on whole chunks.
    println!("\n| Level | Ratio | Encode | libzstd level | Ratio | Encode |");
    println!("| --- | ---: | ---: | --- | ---: | ---: |");
    let frames = split(&chunks, None);
    for (level, lib) in [(Level::Fast, 1), (Level::Better, 3), (Level::Best, 9)] {
        let mut enc = zstd_codec_cpu::encoder(level);
        let mut comp = Vec::new();
        let t = best(1, || comp = encode(&mut enc, &frames));
        let mut lcomp = Vec::new();
        let lt = best(1, || lcomp = lib_encode(&mut cctx, lib, &frames));
        println!(
            "| {level:?} | {:.3} | {:.0} | {lib} | {:.3} | {:.0} |",
            raw as f64 / total(&comp) as f64,
            mbs(raw, t),
            raw as f64 / total(&lcomp) as f64,
            mbs(raw, lt),
        );
    }

    // Memory retained by fresh decoders after one whole-chunk frame each.
    println!();
    for level in [Level::FastDecode, Level::Fast] {
        let mut enc = zstd_codec_cpu::encoder(level);
        let comp = encode(&mut enc, &frames);
        let mut ours = Vec::new();
        let mut lib = Vec::new();
        for c in &comp {
            let mut d = zstd_codec_cpu::decoder();
            d.decode(c, &mut out).unwrap();
            ours.push(d.size());
            let mut l = DCtx::create();
            l.decompress(&mut out[..], c).unwrap();
            lib.push(l.sizeof());
        }
        ours.sort();
        lib.sort();
        let k = |b: usize| b as f64 / 1024.0;
        println!(
            "decoder {level:?}: min {:.2} / median {:.2} / max {:.2} KiB; libzstd min {:.2} / max {:.2} KiB",
            k(ours[0]),
            k(ours[ours.len() / 2]),
            k(*ours.last().unwrap()),
            k(lib[0]),
            k(*lib.last().unwrap()),
        );
    }

    // Encoder state on a pledged 4 MiB prefix of the largest chunk.
    let big = chunks.iter().max_by_key(|c| c.len()).unwrap();
    let prefix = &big[..big.len().min(4 << 20)];
    let mib = |b: usize| b as f64 / (1 << 20) as f64;
    for (level, lib) in [(Level::Fast, 1), (Level::Better, 3), (Level::Best, 9)] {
        let mut enc = zstd_codec_cpu::encoder(level);
        enc.compress(prefix, &mut Vec::new());
        let mut c = CCtx::create();
        c.set_parameter(CParameter::CompressionLevel(lib)).unwrap();
        let mut o = Vec::with_capacity(zstd::zstd_safe::compress_bound(prefix.len()));
        c.compress2(&mut o, prefix).unwrap();
        println!(
            "encoder {level:?}: {:.2} MiB; libzstd level {lib}: {:.2} MiB ({} B prefix)",
            mib(enc.size()),
            mib(c.sizeof()),
            prefix.len()
        );
    }
}
