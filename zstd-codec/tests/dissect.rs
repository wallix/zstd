//! Check that frames from libzstd and this crate rebuild byte for byte.
#![allow(clippy::unwrap_used)]

use zstd_codec::dissect::Frame;
use zstd_codec::{Encoder, Level};

/// Mix numbers with a small vocabulary to exercise all table modes and both short
/// and long matches.
fn content(n: usize, seed: u64) -> Vec<u8> {
    let words = [
        "alpha ", "beta ", "gamma ", "delta\n", "epsilon ", "zeta ", "eta, ", "theta. ",
    ];
    let mut x = seed;
    let mut out = Vec::with_capacity(n);
    while out.len() < n {
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        if x.is_multiple_of(7) {
            out.extend_from_slice(format!("{} ", x % 100_000).as_bytes());
        } else {
            out.extend_from_slice(words[(x % 8) as usize].as_bytes());
        }
    }
    out.truncate(n);
    out
}

fn round_trip(frame: &[u8], plain: &[u8]) {
    let (f, len) = Frame::dissect(frame).unwrap();
    assert_eq!(len, frame.len());
    assert_eq!(f.content_len().unwrap(), plain.len());
    let mut out = Vec::new();
    f.rebuild(plain, &mut out).unwrap();
    assert!(out == frame, "rebuilt frame differs");
    #[cfg(feature = "std")]
    for threads in [2, 3, 8] {
        let (g, _) = Frame::dissect_parallel(frame, threads).unwrap();
        assert!(g == f, "frame dissected on {threads} threads differs");
        out.clear();
        f.rebuild_parallel(plain, &mut out, threads).unwrap();
        assert!(out == frame, "frame rebuilt on {threads} threads differs");
    }
}

#[test]
fn reference_frames_are_rebuilt() {
    for (n, seed) in [(0, 1), (100, 2), (70_000, 3), (1_500_000, 4)] {
        let plain = content(n, seed);
        for level in [-5, 1, 3, 9, 19] {
            let frame = zstd::bulk::compress(&plain, level).unwrap();
            round_trip(&frame, &plain);
            let mut streamed = Vec::new();
            let mut e = zstd::stream::Encoder::new(&mut streamed, level).unwrap();
            e.include_checksum(true).unwrap();
            std::io::copy(&mut plain.as_slice(), &mut e).unwrap();
            e.finish().unwrap();
            round_trip(&streamed, &plain);
        }
    }
}

#[test]
fn incompressible_and_repeated_content_is_rebuilt() {
    let mut x = 7u64;
    let noise: Vec<u8> = (0..300_000)
        .map(|_| {
            x = x
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            (x >> 56) as u8
        })
        .collect();
    let zeros = vec![0u8; 400_000];
    for plain in [noise, zeros] {
        for level in [1, 19] {
            let frame = zstd::bulk::compress(&plain, level).unwrap();
            round_trip(&frame, &plain);
        }
    }
}

#[test]
fn this_crates_frames_are_rebuilt() {
    let plain = content(1_000_000, 9);
    for level in [
        Level::FastDecode,
        Level::Fast,
        Level::Better,
        Level::Best,
        Level::Strong,
        Level::Max,
    ] {
        let mut frame = Vec::new();
        Encoder::new(level)
            .with_checksum(true)
            .compress(&plain, &mut frame);
        round_trip(&frame, &plain);
    }
}

/// `ZSTD_DISSECT_FILES` lists colon-separated paths, one frame per file.
#[test]
#[ignore = "needs ZSTD_DISSECT_FILES"]
fn named_frames_are_rebuilt() {
    let files = std::env::var("ZSTD_DISSECT_FILES").unwrap();
    for path in files.split(':') {
        let frame = std::fs::read(path).unwrap();
        let plain = zstd::decode_all(frame.as_slice()).unwrap();
        let t = std::time::Instant::now();
        round_trip(&frame, &plain);
        eprintln!("{path}: {} B, rebuilt in {:?}", frame.len(), t.elapsed());
    }
}

/// A failed rebuild leaves the output as it was.
#[test]
fn failed_rebuilds_append_nothing() {
    let bytes = [0x28, 0xb5, 0x2f, 0xfd, 0x20, 1, 9, 0, 0, b'a'];
    let (f, _) = Frame::dissect(&bytes).unwrap();
    let mut out = vec![42];
    assert!(f.rebuild(b"ab", &mut out).is_err());
    assert!(f.rebuild(b"", &mut out).is_err());
    assert_eq!(out, [42]);
}

/// Each one-sequence block defines three RLE tables. Dissection and rebuilding
/// cross a batch boundary and reproduce the frame byte for byte.
#[test]
fn many_blocks_with_their_own_tables_are_rebuilt() {
    let mut frame = vec![0x28, 0xb5, 0x2f, 0xfd, 0x00, 0x38];
    let n = 12_000;
    for i in 0..n {
        let last = u8::from(i + 1 == n);
        frame.extend_from_slice(&[0x44 | last, 0, 0, 8, 0x61, 1, 0x54, 1, 0, 0, 1]);
    }
    let plain = vec![b'a'; 4 * n];
    assert_eq!(zstd::decode_all(&frame[..]).unwrap(), plain);
    round_trip(&frame, &plain);
}
