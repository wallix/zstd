//! Times compression of one file at one level and checks the round trip.
//! Used for the README's `Strong` and `Max` measurements.
//!
//! `cargo run --release -p zstd-codec-cpu --example level_bench -- <level> <input> <output> [threads] [portable]`
//!
//! Choose `fast-decode`, `fast`, `better`, `best`, `strong` or `max`. The thread count
//! defaults to 1 and goes to `Encoder::compress_parallel`. Pass `portable` to use
//! portable loops in place of those selected by `zstd_codec_cpu::encoder`.
//! Reports frame size in bytes, encoding time in seconds and retained memory
//! in KiB. On Linux, peak resident memory includes input and output and is
//! measured before decoding.

#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

use std::time::Instant;
use zstd_codec::{Encoder, Level};

fn main() {
    let args: Vec<String> = std::env::args().collect();
    assert!(
        (4..=6).contains(&args.len()),
        "level_bench <level> <input> <output> [threads] [portable]"
    );
    let level = match args[1].as_str() {
        "fast-decode" => Level::FastDecode,
        "fast" => Level::Fast,
        "better" => Level::Better,
        "best" => Level::Best,
        "strong" => Level::Strong,
        "max" => Level::Max,
        l => panic!("unknown level {l}"),
    };
    let mut threads = 1;
    let mut portable = false;
    for arg in &args[4..] {
        if arg == "portable" {
            portable = true;
        } else {
            threads = arg.parse().expect("thread count");
        }
    }
    let src = std::fs::read(&args[2]).unwrap();
    let mut enc = if portable {
        Encoder::new(level)
    } else {
        zstd_codec_cpu::encoder(level)
    };
    let mut dst = Vec::new();
    let t = Instant::now();
    enc.compress_parallel(&src, &mut dst, threads).unwrap();
    let time = t.elapsed();
    // Exclude the decoded copy. Report an unknown peak if VmHWM is unavailable.
    let peak = std::fs::read_to_string("/proc/self/status")
        .ok()
        .and_then(|s| {
            let line = s.lines().find(|line| line.starts_with("VmHWM:"))?;
            line.split_whitespace().nth(1).map(str::to_owned)
        })
        .unwrap_or_else(|| "unknown".into());
    std::fs::write(&args[3], &dst).unwrap();
    let back = zstd_codec_cpu::decoder()
        .decode_to_vec(&dst, src.len())
        .unwrap();
    assert!(back == src, "round trip mismatch");
    println!(
        "{} {} {:.3}s retained={}KiB peak={peak}KiB threads={threads} portable={portable}",
        args[2],
        dst.len(),
        time.as_secs_f64(),
        enc.size() >> 10
    );
}
