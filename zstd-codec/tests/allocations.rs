//! Counts allocations: a decoder, a reader state or an encoder in use makes none once it
//! has seen the largest block of its frames.

#![allow(clippy::unwrap_used)]

#[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
#[path = "../src/cpu.rs"]
mod cpu;

use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::Cell;
#[cfg(feature = "std")]
use std::io::{Read, Write};

use zstd_codec::{Decoder, Dictionary, Encoder, EncoderDictionary, Level};
#[cfg(feature = "std")]
use zstd_codec::{Reader, State, Writer};

thread_local! {
    /// Allocations and reallocations made by this thread.
    static COUNT: Cell<usize> = const { Cell::new(0) };
}

struct Counting;

fn count() {
    // A thread that is ending has no counter left.
    let _ = COUNT.try_with(|c| c.set(c.get() + 1));
}

// SAFETY: every request goes to the system allocator unchanged.
unsafe impl GlobalAlloc for Counting {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        count();
        // SAFETY: the caller's contract is the system allocator's.
        unsafe { System.alloc(layout) }
    }

    unsafe fn alloc_zeroed(&self, layout: Layout) -> *mut u8 {
        count();
        // SAFETY: as above.
        unsafe { System.alloc_zeroed(layout) }
    }

    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, size: usize) -> *mut u8 {
        count();
        // SAFETY: as above.
        unsafe { System.realloc(ptr, layout, size) }
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        // SAFETY: as above.
        unsafe { System.dealloc(ptr, layout) }
    }
}

#[global_allocator]
static ALLOCATOR: Counting = Counting;

/// What `f` allocates on this thread, and its result.
fn allocations<T>(f: impl FnOnce() -> T) -> (usize, T) {
    let before = COUNT.get();
    let value = f();
    (COUNT.get() - before, value)
}

/// Decoders of each path this processor supports.
fn decoders() -> Vec<fn() -> Decoder> {
    let mut v: Vec<fn() -> Decoder> = vec![Decoder::new];
    #[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
    if cpu::x86_64_v3_available() {
        // SAFETY: the processor has the features, checked above.
        v.push(|| unsafe { Decoder::new_x86_64_v3() });
    }
    v
}

/// An encoder of each path this processor supports, at each level.
fn encoders() -> Vec<(Level, Encoder)> {
    let mut v = Vec::new();
    for level in [
        Level::Fast,
        Level::Better,
        Level::Best,
        Level::FastDecode,
        Level::Strong,
        Level::Max,
    ] {
        v.push((level, Encoder::new(level)));
        #[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
        if cpu::x86_64_v3_available() {
            // SAFETY: the processor has the features, checked above.
            v.push((level, unsafe { Encoder::new_x86_64_v3(level) }));
        }
    }
    v
}

/// Words and counters: Huffman literals, matches near and far.
fn text(len: usize, seed: u64) -> Vec<u8> {
    let mut x = seed | 1;
    let mut v = Vec::with_capacity(len + 64);
    while v.len() < len {
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        let word = ["alpha", "beta", "gamma", "delta", "epsilon"][(x % 5) as usize];
        v.extend(format!("{word}={} ", (x >> 20) % 5000).bytes());
    }
    v.truncate(len);
    v
}

/// Reads all of `frame` into `buf`, piece by piece or in one buffer that holds it.
#[cfg(feature = "std")]
fn read(frame: &[u8], state: State, buf: &mut [u8], piece: usize) -> (State, usize) {
    let mut r = Reader::with_state(frame, 1 << 27, state);
    let mut at = 0usize;
    loop {
        let end = buf.len().min(at.saturating_add(piece));
        match r.read(&mut buf[at..end]).unwrap() {
            0 => return (r.into_state(), at),
            n => at += n,
        }
    }
}

#[cfg(feature = "std")]
#[test]
fn a_state_in_use_allocates_nothing() {
    let raws: Vec<Vec<u8>> = (0..6)
        .map(|i| text(100_000 + 700_000 * i, i as u64))
        .collect();
    let frames: Vec<Vec<u8>> = raws
        .iter()
        .map(|r| zstd::bulk::compress(r, 1).unwrap())
        .collect();
    let mut buf = vec![0u8; 4 << 20];
    for new in decoders() {
        let (n, state) = allocations(|| State::with_decoder(new()));
        assert_eq!(n, 1, "a state is its decoder's tables");
        let mut state = state;
        for piece in [usize::MAX, 64 << 10] {
            // The first pass sizes the buffers.
            for round in 0..3 {
                for (f, raw) in frames.iter().zip(&raws) {
                    let (n, (s, len)) = allocations(|| read(f, state, &mut buf, piece));
                    state = s;
                    assert!(buf[..len] == raw[..]);
                    assert!(round == 0 || n == 0, "{n} allocations, pieces of {piece}");
                }
            }
        }
    }
}

#[test]
fn a_decoder_in_use_allocates_nothing() {
    let raws: Vec<Vec<u8>> = (0..40).map(|i| text(200 + 5000 * i, i as u64)).collect();
    let samples: Vec<Vec<u8>> = (0..2000).map(|i| text(300, 1000 + i)).collect();
    let dict = zstd::dict::from_samples(&samples, 16 << 10).unwrap();
    let plain: Vec<Vec<u8>> = raws
        .iter()
        .map(|r| zstd::bulk::compress(r, 3).unwrap())
        .collect();
    let mut c = zstd::bulk::Compressor::with_dictionary(3, &dict).unwrap();
    let dicted: Vec<Vec<u8>> = raws.iter().map(|r| c.compress(r).unwrap()).collect();
    let mut buf = vec![0u8; 1 << 20];
    for new in decoders() {
        let (n, d) = allocations(new);
        assert_eq!(n, 1, "a decoder is its tables");
        let mut d = d;
        let shared = Dictionary::new(&dict).unwrap();
        let mut first = new();
        first.set_prepared_dictionary(&shared);
        // The first decoder of a path built the shared tables: the next only takes them.
        let (n, mut with_dict) = allocations(|| {
            let mut d = new();
            d.set_prepared_dictionary(&shared);
            d
        });
        assert_eq!(n, 1, "a prepared dictionary is shared");
        for round in 0..3 {
            for ((p, x), raw) in plain.iter().zip(&dicted).zip(&raws) {
                let (n, len) = allocations(|| d.decode(p, &mut buf).unwrap());
                assert!(buf[..len] == raw[..]);
                assert!(round == 0 || n == 0, "{n} allocations");
                let (n, len) = allocations(|| with_dict.decode(x, &mut buf).unwrap());
                assert!(buf[..len] == raw[..]);
                assert!(round == 0 || n == 0, "{n} allocations with a dictionary");
                if round > 0 {
                    let (n, v) = allocations(|| with_dict.decode_to_vec(x, 1 << 20).unwrap());
                    assert!(v == *raw);
                    assert_eq!(n, 1, "the vector alone");
                }
            }
        }
    }
}

/// An encoder that has written a frame writes others no larger without allocating,
/// from a slice or through a writer, with or without a pledge.
#[test]
fn encoder_steady_state() {
    let big: Vec<u8> = (0..3_000_000u32)
        .map(|i| (i.wrapping_mul(2654435761) >> (20 + i % 7)) as u8)
        .collect();
    for (level, mut enc) in encoders() {
        let mut out = Vec::with_capacity(big.len() + 1024);
        enc.compress(&big, &mut out);
        #[cfg(feature = "std")]
        {
            let mut w = Writer::with_state(out, None, enc);
            w.write_all(&big).unwrap();
            (out, enc) = w.finish().unwrap();
        }
        let (n, ()) = allocations(|| {
            for len in [big.len(), 70_000, 1, 0, 2_000_000] {
                enc.set_checksum(len % 2 == 0);
                out.clear();
                enc.compress(&big[..len], &mut out);
                out.clear();
                enc.compress_unsized(&big[..len], &mut out);
                #[cfg(feature = "std")]
                for pledged in [None, Some(len as u64)] {
                    out.clear();
                    let mut w = Writer::with_state(out, pledged, enc);
                    for piece in big[..len].chunks(50_001) {
                        w.write_all(piece).unwrap();
                    }
                    (out, enc) = w.finish().unwrap();
                }
            }
        });
        assert_eq!(n, 0, "{level:?}");
    }
}

/// Small inputs compressed with a prepared dictionary: nothing is allocated per input,
/// by the encoder or for the dictionary.
#[test]
fn dictionary_frames_allocate_nothing() {
    let samples: Vec<Vec<u8>> = (0..40).map(|i| text(3000 + 50 * i, i as u64 % 7)).collect();
    let trained = zstd_codec::train(&samples, 20_000).unwrap();
    let raw = text(50_000, 3);
    for (level, mut enc) in encoders() {
        for dict in [&trained[..], &raw[..]] {
            let dict = EncoderDictionary::new(dict, level).unwrap();
            let mut out = Vec::with_capacity(1 << 20);
            let big = text(300_000, 5);
            enc.compress_with_dictionary(&dict, &big, &mut out);
            let (n, ()) = allocations(|| {
                for (i, s) in samples.iter().enumerate() {
                    out.clear();
                    enc.set_checksum(i % 2 == 0);
                    enc.compress_with_dictionary(&dict, s, &mut out);
                    enc.compress_with_dictionary(&dict, &big[..i * 7000], &mut out);
                }
            });
            assert_eq!(n, 0, "{level:?}");
        }
    }
}

/// A frame with a dictionary leaves room for a smaller frame without one.
#[test]
fn dictionary_frame_then_plain_frame() {
    let dict = EncoderDictionary::new(&text(50_000, 3), Level::Fast).unwrap();
    let big = text(256 << 10, 5);
    for (level, mut enc) in encoders() {
        if level != Level::Fast {
            continue;
        }
        let mut out = Vec::with_capacity(1 << 20);
        enc.compress_with_dictionary(&dict, &big, &mut out);
        let (n, ()) = allocations(|| {
            for len in [65_536, 1000, 20] {
                out.clear();
                enc.compress(&big[..len], &mut out);
            }
        });
        assert_eq!(n, 0);
    }
}
