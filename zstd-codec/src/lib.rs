//! Zstandard decoder and encoder (RFC 8878), without dependencies or `unsafe`.
//!
//! `Writer` and [`Encoder::compress`] write frames at a chosen [`Level`]. The frame
//! bytes depend only on the input, level, pledged size, checksum setting and dictionary,
//! if one is supplied via [`Encoder::compress_with_dictionary`].
//!
//! [`Decoder::decode`] decodes whole frames from a slice into a slice, and
//! [`Decoder::decode_to_vec`] into a vector bounded by the caller. `Reader` decodes from
//! any `std::io::Read`, one block per read of its source, and suits a `std::fs::File` as is.
//!
//! ## AVX2
//!
//! [`Encoder::new`], [`Decoder::new`], [`State::new`] and `Reader::new` use portable
//! loops. For the AVX2 loops, add the [`zstd-codec-cpu`](https://docs.rs/zstd-codec-cpu)
//! crate and construct codecs with `zstd_codec_cpu::encoder(level)`, `decoder()`,
//! `state()` or `reader(source, max_window)`. They select loops compiled for AVX, AVX2,
//! BMI1, BMI2, FMA, LZCNT, MOVBE and POPCNT on CPUs that have them, and the portable
//! loops elsewhere. Both encoders write the same frames, and both decoders
//! return the same output.
//!
//! This crate forbids unsafe code with `#![forbid(unsafe_code)]`. The x86-64-v3
//! constructors are safe functions marked `#[target_feature]`, which code built for
//! baseline x86-64 may only call in `unsafe` after checking the CPU. `zstd-codec-cpu`
//! makes two such calls, one per constructor it uses, each right after that check.
//!
//! Without that crate, on x86-64 targets with SSE2, call `Encoder::new_x86_64_v3(level)`,
//! `Decoder::new_x86_64_v3()` or `State::new_x86_64_v3()` in an `unsafe` block after
//! checking the CPU. With `std`, `x86_64_v3_available()` does the check. The constructors
//! exist only on those targets: guard the call with
//! `#[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]`.
#![cfg_attr(
    feature = "std",
    doc = r#"
```
use zstd_codec::{Encoder, Level};

fn encoder(level: Level) -> Encoder {
    #[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
    if zstd_codec::x86_64_v3_available() {
        // SAFETY: the CPU supports every feature the constructor enables.
        return unsafe { Encoder::new_x86_64_v3(level) };
    }
    Encoder::new(level)
}

let mut frame = Vec::new();
encoder(Level::Fast).compress(b"some input", &mut frame);
assert!(!frame.is_empty());
```
"#
)]
//!
//! ## Cargo features
//!
//! Disable the default `std` feature to use the slice APIs, frame inspection,
//! dictionaries and training with `no_std` and `alloc`. The `Reader` and `Writer`
//! adapters, conversions to `std::io::Error` and runtime CPU detection require `std`.
//! Shared dictionaries use `Arc`, so the target must support pointer-sized atomics.
//! The x86-64-v3 constructors are available on x86-64 targets with baseline SSE2.
//! Soft-float targets such as `x86_64-unknown-none` use the portable kernels.
//!
//! ## Supported
//!
//! Everything a frame of the current format can hold: concatenated and skippable frames,
//! raw, RLE and compressed blocks, every literal and sequence mode, content checksums,
//! formatted and raw-content dictionaries. Frames of the formats that predate zstd 1.0
//! have other magic numbers and are refused as malformed.
//!
//! ## Limits
//!
//! - A frame may declare a window of at most 2^31 bytes ([`WINDOW_LOG_MAX`]) unless it is a
//!   single segment. `Reader` takes a lower limit and checks it before it allocates.
//! - A block holds at most 128 KiB, or the window if that is smaller.
//! - A match reaches at most one window back, and never before the start of its frame.
//!   Dictionary content is reachable until the frame has produced more than a window.
//! - Every bitstream must be consumed exactly.
//!
//! The reference decoder does not check all of these. A frame it accepts and this one
//! refuses is not one a conforming encoder writes.
//!
//! ## Memory
//!
//! A [`Decoder`] is one allocation of tables, 34 KiB or less, and a literal buffer that
//! grows to at most 128 KiB. The slice decoders use the output as the window. A
//! `Reader` adds a buffer for one compressed block. A read whose buffer holds the rest
//! of the frame is decoded there. Other reads go through a window buffer that grows
//! with the bytes decoded, up to the frame's content size or its window plus two blocks;
//! [`State::trim`] frees it. A decoder or a state in use allocates nothing once its
//! buffers fit the largest block. A [`Dictionary`] is held once for all its decoders.
//!
//! No allocation follows from a header field alone, except the output of
//! [`Decoder::decode_to_vec`] for a declared size within the caller's bound.
//!
//! Decoding untrusted input returns an error. It must neither panic nor write outside the
//! output.

#![cfg_attr(not(feature = "std"), no_std)]
#![forbid(unsafe_code)]

extern crate alloc;

use alloc::{boxed::Box, sync::Arc, vec, vec::Vec};
use core::{any::Any, fmt, hint::select_unpredictable};
#[cfg(feature = "std")]
use std::io::{self, Read};
#[cfg(feature = "std")]
use std::sync::OnceLock;

pub mod dissect;
mod encode;
#[cfg(feature = "std")]
pub use encode::Writer;
pub use encode::{Encoder, EncoderDictionary, Level, TrainError, compress, train};

/// The first four bytes of a frame, little-endian.
pub const MAGIC: u32 = 0xFD2F_B528;
/// The longest frame header, magic included: enough input for [`frame_info`].
pub const HEADER_MAX: usize = 18;
/// Base-2 logarithm of the largest window a frame may declare.
pub const WINDOW_LOG_MAX: u32 = 31;
const DICT_MAGIC: u32 = 0xEC30_A437;
/// Largest regenerated and compressed size of a block.
const BLOCK_MAX: usize = 128 << 10;
/// Bytes a wild copy may write past the end of its sequence.
const WILD: usize = 64;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Error {
    /// The input is not a valid sequence of frames, or ends early.
    Corrupt,
    /// The content does not fit the output.
    OutputTooSmall,
    /// The declared window exceeds the limit.
    WindowTooLarge,
    /// The content checksum does not match.
    Checksum,
    /// The frame needs a dictionary other than the one loaded, or the dictionary is
    /// malformed.
    Dictionary,
}

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(match self {
            Error::Corrupt => "malformed zstd data",
            Error::OutputTooSmall => "zstd content larger than the output",
            Error::WindowTooLarge => "zstd window larger than the limit",
            Error::Checksum => "zstd content checksum mismatch",
            Error::Dictionary => "zstd dictionary mismatch",
        })
    }
}

impl core::error::Error for Error {}

#[cfg(feature = "std")]
impl From<Error> for io::Error {
    fn from(e: Error) -> io::Error {
        io::Error::new(io::ErrorKind::InvalidData, e)
    }
}

// ---------------------------------------------------------------- xxh64

const P1: u64 = 0x9E37_79B1_85EB_CA87;
const P2: u64 = 0xC2B2_AE3D_27D4_EB4F;
const P3: u64 = 0x1656_67B1_9E37_79F9;
const P4: u64 = 0x85EB_CA77_C2B2_AE63;
const P5: u64 = 0x27D4_EB2F_1656_67C5;

/// Streaming XXH64 with seed 0.
#[derive(Clone)]
struct Xxh64 {
    v: [u64; 4],
    buf: [u8; 32],
    n: usize,
    total: u64,
}

#[inline(always)]
fn xround(acc: u64, x: u64) -> u64 {
    acc.wrapping_add(x.wrapping_mul(P2))
        .rotate_left(31)
        .wrapping_mul(P1)
}

#[inline(always)]
fn le64(b: &[u8; 8]) -> u64 {
    u64::from_le_bytes(*b)
}

impl Xxh64 {
    fn new() -> Self {
        Xxh64 {
            v: [P1.wrapping_add(P2), P2, 0, 0u64.wrapping_sub(P1)],
            buf: [0; 32],
            n: 0,
            total: 0,
        }
    }

    #[inline(always)]
    fn stripe(v: &mut [u64; 4], s: &[u8; 32]) {
        let (a, r) = s.split_at(8);
        let (b, r) = r.split_at(8);
        let (c, d) = r.split_at(8);
        for (v, w) in v.iter_mut().zip([a, b, c, d]) {
            let mut x = [0u8; 8];
            x.copy_from_slice(w);
            *v = xround(*v, u64::from_le_bytes(x));
        }
    }

    fn update(&mut self, mut data: &[u8]) {
        // The length counts modulo 2^64, as the hash defines it.
        self.total = self.total.wrapping_add(data.len() as u64);
        if self.n > 0 {
            let take = (32 - self.n).min(data.len());
            self.buf[self.n..self.n + take].copy_from_slice(&data[..take]);
            self.n += take;
            data = &data[take..];
            if self.n < 32 {
                return;
            }
            let b = self.buf;
            Self::stripe(&mut self.v, &b);
            self.n = 0;
        }
        let mut v = self.v;
        let (stripes, r) = data.as_chunks::<32>();
        for s in stripes {
            Self::stripe(&mut v, s);
        }
        self.v = v;
        self.buf[..r.len()].copy_from_slice(r);
        self.n = r.len();
    }

    fn finish(&self) -> u64 {
        let v = self.v;
        let mut h = if self.total >= 32 {
            let mut h = v[0]
                .rotate_left(1)
                .wrapping_add(v[1].rotate_left(7))
                .wrapping_add(v[2].rotate_left(12))
                .wrapping_add(v[3].rotate_left(18));
            for x in v {
                h = (h ^ xround(0, x)).wrapping_mul(P1).wrapping_add(P4);
            }
            h
        } else {
            P5
        };
        h = h.wrapping_add(self.total);
        let mut r = &self.buf[..self.n];
        while let Some((c, rest)) = r.split_first_chunk::<8>() {
            h = (h ^ xround(0, le64(c)))
                .rotate_left(27)
                .wrapping_mul(P1)
                .wrapping_add(P4);
            r = rest;
        }
        if let Some((c, rest)) = r.split_first_chunk::<4>() {
            h = (h ^ (u32::from_le_bytes(*c) as u64).wrapping_mul(P1))
                .rotate_left(23)
                .wrapping_mul(P2)
                .wrapping_add(P3);
            r = rest;
        }
        for &b in r {
            h = (h ^ (b as u64).wrapping_mul(P5))
                .rotate_left(11)
                .wrapping_mul(P1);
        }
        h ^= h >> 33;
        h = h.wrapping_mul(P2);
        h ^= h >> 29;
        h = h.wrapping_mul(P3);
        h ^ (h >> 32)
    }
}

/// XXH64 of `data` with seed 0.
fn xxh64(data: &[u8]) -> u64 {
    let mut x = Xxh64::new();
    x.update(data);
    x.finish()
}

// ---------------------------------------------------------------- bit readers

/// A backward bitstream: the last byte holds the end mark, bits are read from the end.
trait Bits {
    /// Makes at least 56 bits readable without another refill.
    fn refill(&mut self) -> Option<()>;
    /// Reads `n <= 32` bits. The portable fast reader uses the supplied low-bit mask.
    fn read(&mut self, n: u32, mask: u32) -> usize;
    /// Accounts for `n` bits read since the last refill or call.
    fn advance(&mut self, n: u32);
    /// Whether this is the fast reader, whose loop is worth a shortcut for sequences
    /// without length bits.
    const FAST: bool;
}

/// A window ending at the last byte of `rem`. The portable reader moves consumed bits from
/// the high end into the low bits with a rotation. The shift reader indexes the original word
/// from its low end, so each field depends only on its bit position.
struct Fast<'a, const SHIFT: bool> {
    rem: &'a [u8],
    x: u64,
    /// The rotate reader counts consumed bits up from zero. The shift reader holds the
    /// position of the lowest consumed bit: right shifts use its low six bits.
    cursor: u32,
}

impl<'a, const SHIFT: bool> Fast<'a, SHIFT> {
    #[inline(always)]
    fn window(rem: &'a [u8], w: &[u8; 8], used: u32) -> Self {
        let x = le64(w);
        let (x, cursor) = if SHIFT {
            (x, 64 - used)
        } else {
            (x << used, used)
        };
        Self { rem, x, cursor }
    }

    #[inline(always)]
    fn new(src: &'a [u8]) -> Option<Self> {
        let w = src.last_chunk::<8>()?;
        if w[7] == 0 {
            return None;
        }
        Some(Self::window(src, w, w[7].leading_zeros() + 1))
    }

    #[inline(always)]
    fn used(&self) -> u32 {
        if SHIFT {
            64 - (self.cursor & 63)
        } else {
            self.cursor
        }
    }

    #[inline(always)]
    fn unread(&self) -> isize {
        (self.rem.len() * 8) as isize - self.used() as isize
    }

    /// Whether a whole sequence can be read without leaving the stream: a sequence
    /// refills at most twice and each refill drops at most 7 bytes.
    #[inline(always)]
    fn more(&self) -> bool {
        self.rem.len() >= 24
    }
}

impl<const SHIFT: bool> Bits for Fast<'_, SHIFT> {
    #[inline(always)]
    fn refill(&mut self) -> Option<()> {
        // A word holds up to 8 leading bits, 29 extra bits and 26 state bits.
        // Longer sequences refill after the offset and match length (up to 31 + 16
        // bits), leaving at most 16 literal length bits and the state bits.
        if SHIFT {
            // Keeping one to eight consumed bits takes a single operation on the cursor.
            let bytes = 7 - ((self.cursor & 63) >> 3) as usize;
            let n = self.rem.len().checked_sub(bytes)?;
            let rem = self.rem.get(..n)?;
            self.rem = rem;
            self.x = le64(rem.last_chunk::<8>()?);
            self.cursor |= 56;
        } else {
            let used = self.cursor;
            let bytes = ((used & 63) >> 3) as usize;
            let n = self.rem.len().checked_sub(bytes)?;
            let rem = self.rem.get(..n)?;
            *self = Self::window(rem, rem.last_chunk::<8>()?, used & 7);
        }
        Some(())
    }

    #[inline(always)]
    fn read(&mut self, n: u32, mask: u32) -> usize {
        if SHIFT {
            self.cursor = self.cursor.wrapping_sub(n);
            (self.x.wrapping_shr(self.cursor) & ((1u64 << n) - 1)) as usize
        } else {
            self.x = self.x.rotate_left(n);
            (self.x as u32 & mask) as usize
        }
    }

    #[inline(always)]
    fn advance(&mut self, n: u32) {
        if !SHIFT {
            self.cursor += n;
        }
    }

    const FAST: bool = true;
}

/// Reads any position, with zeros below the start of the stream. `left` goes negative when
/// more bits were read than the stream holds.
struct Slow<'a> {
    src: &'a [u8],
    left: isize,
}

fn load8(src: &[u8], i: usize) -> u64 {
    let s = src.get(i..).unwrap_or(&[]);
    match s.first_chunk::<8>() {
        Some(c) => le64(c),
        None => {
            let mut b = [0u8; 8];
            b[..s.len()].copy_from_slice(s);
            u64::from_le_bytes(b)
        }
    }
}

impl<'a> Slow<'a> {
    fn new(src: &'a [u8]) -> Option<Self> {
        let last = *src.last()?;
        if last == 0 {
            return None;
        }
        Some(Slow {
            src,
            left: (src.len() * 8) as isize - (last.leading_zeros() as isize + 1),
        })
    }
}

impl Bits for Slow<'_> {
    #[inline(always)]
    fn refill(&mut self) -> Option<()> {
        Some(())
    }

    #[inline(always)]
    fn advance(&mut self, _: u32) {}

    #[inline(always)]
    fn read(&mut self, n: u32, _: u32) -> usize {
        self.left -= n as isize;
        let p = self.left;
        let w = if p >= 0 {
            load8(self.src, (p >> 3) as usize) >> (p & 7)
        } else if p > -64 {
            load8(self.src, 0) << -p
        } else {
            0
        };
        (w & ((1u64 << n) - 1)) as usize
    }

    const FAST: bool = false;
}

// ---------------------------------------------------------------- FSE tables

/// A sequence table entry. The portable layout stores a low-bit mask for each count
/// (`MASKS = 1`). The shift layout omits both masks (`MASKS = 0`).
#[derive(Clone, Copy)]
#[repr(C)]
struct Sym<const MASKS: usize> {
    base: u32,
    extra_mask: [u32; MASKS],
    next: u16,
    state_mask: [u16; MASKS],
    extra: u8,
    nbits: u8,
    // Initialize every byte of the 16-byte layout so blank tables use a bulk zero fill.
    _padding: [u16; MASKS],
}

impl<const MASKS: usize> Sym<MASKS> {
    const ZERO: Self = Self {
        base: 0,
        next: 0,
        extra: 0,
        nbits: 0,
        extra_mask: [0; MASKS],
        state_mask: [0; MASKS],
        _padding: [0; MASKS],
    };

    #[inline(always)]
    fn extra_bits<B: Bits>(&self, r: &mut B) -> usize {
        r.read(
            self.extra as u32,
            self.extra_mask.first().copied().unwrap_or(0),
        )
    }

    #[inline(always)]
    fn next_state<B: Bits>(&self, r: &mut B) -> usize {
        self.next as usize
            + r.read(
                self.nbits as u32,
                self.state_mask.first().copied().unwrap_or(0) as u32,
            )
    }
}

const fn sym<const MASKS: usize>(base: u32, extra: u8, nbits: u8, next: u16) -> Sym<MASKS> {
    Sym {
        base,
        extra_mask: [(1u32 << extra) - 1; MASKS],
        next,
        state_mask: [(1u16 << nbits) - 1; MASKS],
        extra,
        nbits,
        _padding: [0; MASKS],
    }
}

/// Sized for the largest accuracy log (9).
type FseTab<const MASKS: usize> = [Sym<MASKS>; 512];

const LL: usize = 0;
const OF: usize = 1;
const ML: usize = 2;
/// A table whose symbols are their own values, for Huffman weights.
const PLAIN: usize = 3;

#[rustfmt::skip]
const LL_BASE: [u32; 36] = [
    0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 18, 20, 22, 24, 28, 32, 40, 48, 64,
    128, 256, 512, 1024, 2048, 4096, 8192, 16384, 32768, 65536,
];
#[rustfmt::skip]
const LL_BITS: [u8; 36] = [
    0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 3, 3, 4, 6, 7, 8, 9, 10, 11,
    12, 13, 14, 15, 16,
];
#[rustfmt::skip]
const ML_BASE: [u32; 53] = [
    3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27,
    28, 29, 30, 31, 32, 33, 34, 35, 37, 39, 41, 43, 47, 51, 59, 67, 83, 99, 131, 259, 515, 1027,
    2051, 4099, 8195, 16387, 32771, 65539,
];
#[rustfmt::skip]
const ML_BITS: [u8; 53] = [
    0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
    1, 1, 1, 1, 2, 2, 3, 3, 4, 4, 5, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16,
];
#[rustfmt::skip]
const LL_DEFAULT: [i16; 36] = [
    4, 3, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 1, 1, 1, 2, 2, 2, 2, 2, 2, 2, 2, 2, 3, 2, 1, 1, 1, 1, 1,
    -1, -1, -1, -1,
];
#[rustfmt::skip]
const ML_DEFAULT: [i16; 53] = [
    1, 4, 3, 2, 2, 2, 2, 2, 2, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1,
    1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, -1, -1, -1, -1, -1, -1, -1,
];
#[rustfmt::skip]
const OF_DEFAULT: [i16; 29] = [
    1, 1, 1, 1, 1, 1, 2, 2, 2, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, -1, -1, -1, -1, -1,
];
const DEFAULT_LOG: [u32; 3] = [6, 5, 6];
/// (largest accuracy log, number of codes) per table kind.
const LIMITS: [(u32, usize); 3] = [(9, 36), (8, 32), (9, 53)];

/// Fields that depend only on the alphabet and symbol, shared by every frame.
const fn templates<const N: usize, const MASKS: usize>(kind: usize) -> [Sym<MASKS>; N] {
    let mut t = [Sym::ZERO; N];
    let mut s = 0;
    while s < N {
        let (base, extra) = match kind {
            LL => (LL_BASE[s], LL_BITS[s]),
            ML => (ML_BASE[s], ML_BITS[s]),
            // Real offsets subtract three. Codes zero and one select repeats.
            OF if s < 2 => (s as u32, s as u8),
            OF => ((1u32 << s) - 3, s as u8),
            _ => (s as u32, 0),
        };
        t[s] = sym(base, extra, 0, 0);
        s += 1;
    }
    t
}

/// The alphabet of `kind`, padded with blank entries to any byte.
fn padded<const MASKS: usize>(kind: usize) -> Option<&'static [Sym<MASKS>; 256]> {
    const fn pad<const N: usize, const MASKS: usize>(kind: usize) -> [Sym<MASKS>; 256] {
        let t = templates::<N, MASKS>(kind);
        let mut p = [Sym::ZERO; 256];
        let mut s = 0;
        while s < N {
            p[s] = t[s];
            s += 1;
        }
        p
    }
    Some(match kind {
        LL => &const { pad::<36, MASKS>(LL) },
        OF => &const { pad::<32, MASKS>(OF) },
        ML => &const { pad::<53, MASKS>(ML) },
        PLAIN => &const { templates::<256, MASKS>(PLAIN) },
        _ => return None,
    })
}

fn alphabet<const MASKS: usize>(kind: usize) -> Option<&'static [Sym<MASKS>]> {
    Some(match kind {
        LL => &const { templates::<36, MASKS>(LL) },
        OF => &const { templates::<32, MASKS>(OF) },
        ML => &const { templates::<53, MASKS>(ML) },
        PLAIN => &const { templates::<256, MASKS>(PLAIN) },
        _ => return None,
    })
}

/// Reads `n <= 16` bits at `*pos` of a forward bitstream, zeros past the end.
fn fwd(src: &[u8], pos: &mut usize, n: u32) -> u32 {
    let v = (load8(src, *pos >> 3) >> (*pos & 7)) as u32 & ((1 << n) - 1);
    *pos += n as usize;
    v
}

/// Reads a table description into `counts` (-1: less than one). Returns the accuracy log,
/// the number of symbols through the final nonzero count and the bytes used.
fn read_ncount(
    src: &[u8],
    max_log: u32,
    max_syms: usize,
    counts: &mut [i16; 256],
) -> Option<(u32, usize, usize)> {
    let mut pos = 0usize;
    let log = fwd(src, &mut pos, 4) + 5;
    if log > max_log {
        return None;
    }
    let mut remaining = 1i32 << log;
    let mut s = 0usize;
    while remaining > 0 {
        if s >= max_syms {
            return None;
        }
        let bits = 32 - ((remaining + 1) as u32).leading_zeros();
        let val = fwd(src, &mut pos, bits) as i32;
        let lower = (1i32 << (bits - 1)) - 1;
        let threshold = (1i32 << bits) - 1 - (remaining + 1);
        let v = if (val & lower) < threshold {
            pos -= 1;
            val & lower
        } else if val > lower {
            val - threshold
        } else {
            val
        };
        let p = v - 1;
        remaining -= p.abs();
        *counts.get_mut(s)? = p as i16;
        s += 1;
        if p == 0 {
            loop {
                let rep = fwd(src, &mut pos, 2) as usize;
                if s + rep > max_syms {
                    return None;
                }
                counts.get_mut(s..s + rep)?.fill(0);
                s += rep;
                if rep != 3 {
                    break;
                }
            }
        }
    }
    let used = pos.div_ceil(8);
    (remaining == 0 && used <= src.len()).then_some((log, s, used))
}

/// Builds the decoding table of `counts`, which sum to `1 << log` with -1 counting as one.
fn build_fse<const MASKS: usize>(
    tab: &mut [Sym<MASKS>],
    counts: &[i16],
    log: u32,
    kind: usize,
) -> Option<()> {
    let size = 1usize << log;
    if size > tab.len() || size > 512 || counts.len() > 256 {
        return None;
    }
    // Every symbol with a count is in the alphabet, so the padding is never read.
    if counts.len() > alphabet::<MASKS>(kind)?.len() {
        return None;
    }
    let mut next = [0u16; 256];
    let proto = padded::<MASKS>(kind)?;
    let mut syms = [0u8; 512];
    let mut high = size;
    for (s, &c) in counts.iter().enumerate() {
        if c == 0 {
            continue;
        }
        if c == -1 {
            high = high.checked_sub(1)?;
            syms[high] = s as u8;
            next[s] = 1;
        } else {
            next[s] = c as u16;
        }
    }
    let mask = size - 1;
    let step = (size >> 1) + (size >> 3) + 3;
    let mut pos = 0usize;
    if high == size {
        // Without counts of -1 no position is reserved: lay the symbols out in order,
        // eight at a time, then deal them out.
        let mut spread = [0u8; 512 + 8];
        let mut at = 0;
        for (s, &c) in counts.iter().enumerate() {
            let c = c.max(0) as usize;
            let mut i = 0;
            while i < c {
                *spread.get_mut(at + i..at + i + 8)?.first_chunk_mut()? = [s as u8; 8];
                i += 8;
            }
            at += c;
        }
        for &x in &spread[..size] {
            syms[pos & 511] = x;
            pos = (pos + step) & mask;
        }
    } else {
        for (s, &c) in counts.iter().enumerate() {
            for _ in 0..c.max(0) {
                *syms.get_mut(pos)? = s as u8;
                pos = (pos + step) & mask;
                // The counts leave room below `high`, or the final check fails.
                let mut guard = 0;
                while pos >= high {
                    pos = (pos + step) & mask;
                    guard += 1;
                    if guard > size {
                        return None;
                    }
                }
            }
        }
    }
    if pos != 0 {
        return None;
    }
    for (e, &s) in tab.get_mut(..size)?.iter_mut().zip(&syms[..size]) {
        let n = next[s as usize] as u32;
        next[s as usize] += 1;
        // One comparison for 0 < n < 2 * size.
        if n.wrapping_sub(1) >= 2 * size as u32 - 1 {
            return None;
        }
        let nbits = log - (31 - n.leading_zeros());
        *e = Sym {
            next: ((n << nbits) - size as u32) as u16,
            state_mask: [(1u16 << nbits) - 1; MASKS],
            nbits: nbits as u8,
            ..proto[s as usize]
        };
    }
    Some(())
}

// ---------------------------------------------------------------- Huffman

/// An 11-bit lookup. The high byte holds the symbol and the low byte holds the code length.
#[derive(Clone)]
struct HufTab {
    entry: [u16; 2048],
}

impl HufTab {
    const EMPTY: Self = Self { entry: [0; 2048] };

    #[inline(always)]
    fn symbol(&self, bits: &mut u64) -> u8 {
        let i = (*bits >> 53) as usize;
        let e = self.entry[i];
        *bits = bits.wrapping_shl(e as u32);
        (e >> 8) as u8
    }
}

/// Reads a tree description and builds `tab`. Returns the bytes used.
#[inline(always)]
fn read_huf<const MASKS: usize>(src: &[u8], tab: &mut HufTab) -> Option<usize> {
    let hb = *src.first()? as usize;
    let mut w = [0u8; 256];
    let (mut n, used);
    if hb >= 128 {
        n = hb - 127;
        used = 1 + n.div_ceil(2);
        let body = src.get(1..used)?;
        for (i, w) in w[..n].iter_mut().enumerate() {
            *w = (body[i / 2] >> (4 * (1 - i % 2))) & 15;
        }
    } else {
        used = 1 + hb;
        let body = src.get(1..used)?;
        let mut counts = [0i16; 256];
        let (log, nsym, nc) = read_ncount(body, 6, 256, &mut counts)?;
        let mut t = [Sym::<MASKS>::ZERO; 64];
        build_fse(&mut t, &counts[..nsym], log, PLAIN)?;
        // The stream in a padded array: every load is in bounds.
        let stream = body.get(nc..)?;
        let mut buf = [0u8; 136];
        buf.get_mut(..stream.len())?.copy_from_slice(stream);
        let mut left = stream_bits(stream)? as isize;
        let mut read = |n: u32| -> Option<usize> {
            left -= n as isize;
            let at = usize::try_from(left).ok()?;
            let w = u32::from_le_bytes(*buf.get(at >> 3..)?.first_chunk()?);
            Some((w >> (at & 7)) as usize & ((1 << n) - 1))
        };
        let mut a = read(log)?;
        let mut b = read(log)?;
        n = 0;
        // Two states alternate until one of them reads past the start of the stream.
        loop {
            if n > 253 {
                return None;
            }
            let e = t[a & 63];
            w[n] = e.base as u8;
            n += 1;
            match read(e.nbits as u32) {
                Some(v) => a = e.next as usize + v,
                None => {
                    w[n] = t[b & 63].base as u8;
                    n += 1;
                    break;
                }
            }
            core::mem::swap(&mut a, &mut b);
        }
    }
    let mut sum = 0u32;
    let mut rank = [0u32; 13];
    for &x in &w[..n] {
        if x > 11 {
            return None;
        }
        rank[x as usize] += 1;
        sum += (1u32 << x) >> 1;
    }
    if sum == 0 {
        return None;
    }
    let max = 32 - sum.leading_zeros();
    let rest = (1u32 << max) - sum;
    if max > 11 || !rest.is_power_of_two() {
        return None;
    }
    let last = rest.trailing_zeros() + 1;
    w[n] = last as u8;
    rank[last as usize] += 1;
    n += 1;
    // The longest codes come in pairs: without any, the tree is shallower than declared.
    if rank[1] < 2 || rank[1] % 2 != 0 {
        return None;
    }
    // Sort symbols by weight, preserving their order within each rank.
    let mut end = [0usize; 13];
    let mut total = 0;
    for (pos, &count) in end.iter_mut().zip(&rank) {
        *pos = total;
        total += count as usize;
    }
    let mut ordered = [0u8; 256];
    for (symbol, &weight) in w[..n].iter().enumerate() {
        let pos = &mut end[weight as usize];
        *ordered.get_mut(*pos)? = symbol as u8;
        *pos += 1;
    }

    #[inline(always)]
    fn fill<const N: usize>(entries: &mut [u16], symbols: &[u8], bits: u16) {
        for (run, &symbol) in entries.as_chunks_mut::<N>().0.iter_mut().zip(symbols) {
            *run = [u16::from(symbol) << 8 | bits; N];
        }
    }

    // Symbols of equal weight occupy equal runs of consecutive lookup entries.
    let mut table = &mut tab.entry[..];
    for weight in 1..=max as usize {
        let symbols = ordered.get(end[weight - 1]..end[weight])?;
        let bits = max as u16 + 1 - weight as u16;
        let width = 1 << (11 - bits);
        let (entries, rest) = table.split_at_mut_checked(symbols.len() * width)?;
        table = rest;
        match width {
            1 => fill::<1>(entries, symbols, bits),
            2 => fill::<2>(entries, symbols, bits),
            4 => fill::<4>(entries, symbols, bits),
            8 => fill::<8>(entries, symbols, bits),
            16 => fill::<16>(entries, symbols, bits),
            _ => {
                for (run, &symbol) in entries.chunks_exact_mut(width).zip(symbols) {
                    run.fill(u16::from(symbol) << 8 | bits);
                }
            }
        }
    }
    table.is_empty().then_some(used)
}

/// Decodes `dst` one symbol at a time from the `bitpos` unread bits of stream `s`, which
/// must then be exhausted.
fn huf_tail(tab: &HufTab, s: &[u8], mut bitpos: usize, dst: &mut [u8]) -> Option<()> {
    for d in dst {
        let (byte, sh) = (bitpos >> 3, bitpos & 7);
        // The 4 bytes ending at `byte`, zeros outside the stream.
        let w = match byte
            .checked_sub(3)
            .and_then(|a| s.get(a..)?.first_chunk::<4>())
        {
            Some(c) => u32::from_le_bytes(*c),
            None => {
                let mut c = [0u8; 4];
                for (i, c) in c.iter_mut().enumerate() {
                    if let Some(&b) = (byte + i).checked_sub(3).and_then(|j| s.get(j)) {
                        *c = b;
                    }
                }
                u32::from_le_bytes(c)
            }
        };
        let i = ((w >> (13 + sh)) & 0x7FF) as usize;
        let e = tab.entry[i];
        let (bits, symbol) = ((e & 0xff) as usize, (e >> 8) as u8);
        bitpos = bitpos.checked_sub(bits)?;
        *d = symbol;
    }
    (bitpos == 0).then_some(())
}

/// Unread bits of a stream of `len` bytes, from its end mark.
fn stream_bits(s: &[u8]) -> Option<usize> {
    let last = *s.last()?;
    if last == 0 {
        return None;
    }
    Some(s.len() * 8 - (last.leading_zeros() as usize + 1))
}

/// A stream being decoded: the unread bits sit at the top of `bits`, followed by a one,
/// then zeros. The trailing zeros count the bits consumed from the 8 bytes at `ip`.
struct Stream {
    ip: usize,
    bits: u64,
}

impl Stream {
    /// At the end mark of `data[..end]`, which is a stream of at least 8 bytes.
    fn new(data: &[u8], end: usize) -> Option<Stream> {
        let ip = end.checked_sub(8)?;
        let w = data.get(ip..)?.first_chunk::<8>()?;
        Some(Stream {
            ip,
            bits: (le64(w) | 1) << (w[7].leading_zeros() + 1),
        })
    }

    /// Makes 56 bits available, unless that would load from before `data`.
    #[inline(always)]
    fn refill<const SHIFT: bool>(&mut self, data: &[u8]) -> bool {
        let c = if SHIFT {
            self.bits
        } else {
            self.bits | 1 << 63
        }
        .trailing_zeros();
        let delta = (c >> 3) as usize;
        let (ip, w) = if SHIFT {
            // Block positions fit in 32 bits. Underflow makes the range miss the payload.
            let ip = (self.ip as u32).wrapping_sub(delta as u32) as usize;
            let Some(w) = data
                .get(ip..ip.wrapping_add(8))
                .and_then(|s| s.try_into().ok())
            else {
                return false;
            };
            (ip, w)
        } else {
            let ip = self.ip.wrapping_sub(delta);
            let Some(w) = data.get(ip..).and_then(|s| s.first_chunk::<8>()) else {
                return false;
            };
            (ip, w)
        };
        self.ip = ip;
        self.bits = (le64(w) | 1) << (c & 7);
        true
    }

    /// Five symbols of at most 11 bits.
    #[inline(always)]
    fn five(&mut self, tab: &HufTab, o: &mut [u8; 5]) {
        let mut b = self.bits;
        for d in o {
            *d = tab.symbol(&mut b);
        }
        self.bits = b;
    }

    /// Five symbols from each of two streams, interleaved.
    #[inline(always)]
    fn five2(s: &mut Stream, t: &mut Stream, tab: &HufTab, o: &mut [u8; 5], p: &mut [u8; 5]) {
        let (mut a, mut b) = (s.bits, t.bits);
        for (x, y) in o.iter_mut().zip(p) {
            *x = tab.symbol(&mut a);
            *y = tab.symbol(&mut b);
        }
        (s.bits, t.bits) = (a, b);
    }

    /// Unread bits of the stream that starts at `data[start]`, if it was not overrun.
    fn unread(&self, start: usize) -> Option<usize> {
        ((self.ip + 8) * 8).checked_sub(self.bits.trailing_zeros() as usize + start * 8)
    }
}

/// One stream into `dst`.
#[inline(always)]
fn huf1<const SHIFT: bool>(tab: &HufTab, s: &[u8], dst: &mut [u8]) -> Option<()> {
    let mut done = 0;
    let mut bitpos = stream_bits(s)?;
    if s.len() >= 8 {
        let mut st = Stream::new(s, s.len())?;
        for d in dst.as_chunks_mut::<5>().0 {
            if !st.refill::<SHIFT>(s) {
                break;
            }
            st.five(tab, d);
            done += 5;
        }
        bitpos = st.unread(0)?;
    }
    huf_tail(tab, s, bitpos, dst.get_mut(done..)?)
}

#[inline(always)]
fn four_chunks(out: [&mut [u8]; 4]) -> impl Iterator<Item = [&mut [u8; 5]; 4]> {
    let [a, b, c, d] = out.map(|s| s.as_chunks_mut::<5>().0);
    a.iter_mut()
        .zip(b)
        .zip(c.iter_mut().zip(d))
        .map(|((a, b), (c, d))| [a, b, c, d])
}

/// Four streams behind a 6-byte jump table into `dst`.
#[inline(always)]
fn huf4<const SHIFT: bool>(tab: &HufTab, src: &[u8], dst: &mut [u8]) -> Option<()> {
    let (jump, data) = src.split_first_chunk::<6>()?;
    let size = |i: usize| u16::from_le_bytes([jump[i], jump[i + 1]]) as usize;
    let b1 = size(0);
    let b2 = b1 + size(2);
    let b3 = b2 + size(4);
    let bounds = [0, b1, b2, b3, data.len()];
    if b3 > data.len() {
        return None;
    }
    let seg = dst.len().div_ceil(4);
    if 3 * seg > dst.len() {
        return None;
    }
    let (d0, rest) = dst.split_at_mut(seg);
    let (d1, rest) = rest.split_at_mut(seg);
    let (d2, d3) = rest.split_at_mut(seg);
    let mut bitpos = [0usize; 4];
    for (k, p) in bitpos.iter_mut().enumerate() {
        *p = stream_bits(data.get(bounds[k]..bounds[k + 1])?)?;
    }
    let mut done = [0usize; 4];
    if (0..4).all(|k| bounds[k + 1] - bounds[k] >= 8) {
        let mut s0 = Stream::new(data, bounds[1])?;
        let mut s1 = Stream::new(data, bounds[2])?;
        let mut s2 = Stream::new(data, bounds[3])?;
        let mut s3 = Stream::new(data, bounds[4])?;
        for [o0, o1, o2, o3] in four_chunks([d0, d1, d2, d3]) {
            // The first stream runs out of bytes to load before its last symbols, which
            // the checked loop decodes.
            if !(s0.refill::<SHIFT>(data) && s1.refill::<SHIFT>(data)) {
                break;
            }
            Stream::five2(&mut s0, &mut s1, tab, o0, o1);
            done[0] += 5;
            done[1] += 5;
            if !(s2.refill::<SHIFT>(data) && s3.refill::<SHIFT>(data)) {
                break;
            }
            Stream::five2(&mut s2, &mut s3, tab, o2, o3);
            done[2] += 5;
            done[3] += 5;
        }
        for (k, s) in [s0, s1, s2, s3].iter().enumerate() {
            bitpos[k] = s.unread(bounds[k])?;
        }
    }
    for (k, d) in [d0, d1, d2, d3].into_iter().enumerate() {
        let s = data.get(bounds[k]..bounds[k + 1])?;
        huf_tail(tab, s, bitpos[k], d.get_mut(done[k]..)?)?;
    }
    Some(())
}

// ---------------------------------------------------------------- sequences

/// What lies before the output of a block.
#[derive(Clone, Copy)]
struct Hist<'a> {
    /// Bytes logically just before `out[0]`: dictionary content, or the buffer segment a
    /// reader wrote before it wrapped.
    ext: &'a [u8],
    /// Whether `ext` is a dictionary, reachable only until the frame passed its window.
    dict: bool,
    /// The frame's window: no match reaches further back.
    window: usize,
    /// Whether a match within the output buffer needs a window check.
    long: bool,
}

struct Cur<'a> {
    /// History and room: the block is written at `o`.
    out: &'a mut [u8],
    o: usize,
    /// Unread literals, then whatever follows them.
    lit: &'a [u8],
    hist: Hist<'a>,
    rep: [usize; 3],
    /// States of the literal length, offset and match length tables.
    st: [usize; 3],
    left: usize,
    /// Set when a sequence failed for want of room in `out`.
    full: bool,
}

/// Copy a match whose source starts at least one chunk before its destination.
#[inline(always)]
fn copy_match<const N: usize>(out: &mut [u8], from: usize, to: usize, len: usize) -> Option<()> {
    let (history, dst) = out.split_at_mut_checked(to)?;
    *dst.first_chunk_mut::<N>()? = *history.get(from..)?.first_chunk::<N>()?;
    if len > N {
        // Each window starts at the source and ends with the destination chunk.
        // The extra N - 1 bytes include the last partial chunk in the copy.
        let width = to - from + N;
        let mut buf = out.get_mut(from + N..to + len + N - 1)?;
        while let Some(w) = buf.get_mut(..width) {
            let v = *w.first_chunk::<N>()?;
            *w.last_chunk_mut::<N>()? = v;
            buf = buf.get_mut(N..)?;
        }
    }
    Some(())
}

/// A mask selects one period. Multiplication places a copy at each multiple
/// of the offset in the low 16 bytes. The stride is a whole number of periods.
const PERIOD: [(u128, u128, usize); 16] = {
    let mut t = [(0, 0, 0); 16];
    let mut off = 1;
    while off < 16 {
        let bits = 8 * off;
        let mut multiplier = 0;
        let mut pos = 0;
        while pos < 128 {
            multiplier |= 1u128 << pos;
            pos += bits;
        }
        t[off] = ((1u128 << bits) - 1, multiplier, off * 16usize.div_ceil(off));
        off += 1;
    }
    t
};

/// One sequence with exact lengths and every check. Returns the new output position, and
/// sets `full` when the sequence does not fit `out`.
#[cold]
#[inline(never)]
fn exec_exact(
    out: &mut [u8],
    mut o: usize,
    lit: &[u8],
    (ll, mut ml, off): (usize, usize, usize),
    h: &Hist,
    full: &mut bool,
) -> Option<usize> {
    let lit = lit.get(..ll)?;
    if ll + ml > out.len() - o {
        *full = true;
        return None;
    }
    out[o..o + ll].copy_from_slice(lit);
    o += ll;
    if off == 0 {
        return None;
    }
    if off > o {
        // While a dictionary is reachable, `o` is the position in the frame.
        let far = if h.dict { o > h.window } else { off > h.window };
        if far {
            return None;
        }
        let d = off - o;
        let from = h.ext.len().checked_sub(d)?;
        let n = d.min(ml);
        out[o..o + n].copy_from_slice(&h.ext[from..from + n]);
        o += n;
        ml -= n;
        if ml == 0 {
            return Some(o);
        }
    } else if off > h.window {
        return None;
    }
    let s = o - off;
    if off == 1 {
        let b = out[s];
        out[o..o + ml].fill(b);
        return Some(o + ml);
    }
    // The copyable span doubles each round.
    while ml > 0 {
        let c = ml.min(o - s);
        out.copy_within(s..s + c, o);
        o += c;
        ml -= c;
    }
    Some(o)
}

/// Extra bits at which the fast reader refills before the FSE state updates.
const REFILL_EXTRA_BITS: u32 = 30;

/// Executes one sequence at `o`, with `LONG` as in [`Hist::long`], and moves `o` and
/// `lit` past it. Literals are copied `L` bytes at a time.
#[inline(always)]
fn exec_one<const LONG: bool, const L: usize>(
    out: &mut [u8],
    o: &mut usize,
    lit: &mut &[u8],
    hist: &Hist,
    (ll, ml, off): (usize, usize, usize),
    full: &mut bool,
) -> Option<()> {
    // The source lies in `out`, within the window. Anything else, and the last
    // sequences before the end of `out`, take the checked path.
    let near = !LONG || off <= hist.window;
    let room = out.get_mut(*o..)?;
    let wild = room.len() >= ll + ml + WILD && off <= *o + ll && near;
    // Raw literals borrow the input block and may lack the decoder's usual slack.
    let (true, Some(src)) = (wild, lit.get(..ll + L)) else {
        *o = exec_exact(out, *o, lit, (ll, ml, off), hist, full)?;
        *lit = lit.get(ll..)?;
        return Some(());
    };
    *room.first_chunk_mut::<L>()? = *src.first_chunk::<L>()?;
    if ll > L {
        // Including `L - 1` bytes of slack gives one full chunk for the final literal.
        let dst = room.get_mut(L..ll + L - 1)?;
        let extra = src.get(L..ll + L - 1)?;
        for (d, s) in dst
            .as_chunks_mut::<L>()
            .0
            .iter_mut()
            .zip(extra.as_chunks::<L>().0)
        {
            *d = *s;
        }
    }
    let to = *o + ll;
    *lit = lit.get(ll..)?;
    let s = to - off;
    if off >= 32 {
        copy_match::<32>(out, s, to, ml)?;
    } else if off >= 16 {
        copy_match::<16>(out, s, to, ml)?;
    } else {
        // Spread one period over 16 bytes, then copy from a multiple of the period
        // that is at least 16 back.
        let t: [u8; 16] = *out.get(s..)?.first_chunk()?;
        let (mask, multiplier, stride) = PERIOD[off & 15];
        let period = u128::from_le_bytes(t) & mask;
        *out.get_mut(to..)?.first_chunk_mut()? = period.wrapping_mul(multiplier).to_le_bytes();
        if ml > 16 {
            copy_match::<16>(out, to + 16 - stride, to + 16, ml - 16)?;
        }
    }
    *o = to + ml;
    Some(())
}

/// Decodes one sequence and, unless it is the `last` of the block, moves the states `st`
/// (literal lengths, offsets, match lengths) on. Returns the literal length, the match
/// length and the resolved offset.
#[inline(always)]
fn decode_one<B: Bits, const MASKS: usize, const SHORT_OFFSETS: bool>(
    r: &mut B,
    t: &[FseTab<MASKS>; 3],
    rep: &mut [usize; 3],
    st: &mut [usize; 3],
    last: bool,
) -> Option<(usize, usize, usize)> {
    r.refill()?;
    let [sl, so, sm] = *st;
    // States fit the table by construction. On v3 a predicted bounds check
    // keeps a mask off the dependency chain between successive table loads.
    let (le, oe, me) = if MASKS == 0 {
        (t[LL].get(sl)?, t[OF].get(so)?, t[ML].get(sm)?)
    } else {
        (&t[LL][sl & 511], &t[OF][so & 511], &t[ML][sm & 511])
    };
    let (ob, mb, lb) = (oe.extra as u32, me.extra as u32, le.extra as u32);
    let extra = oe.extra_bits(r);
    let [first, second, third] = *rep;
    let no_literals = le.base == 0;
    let off;
    if ob == 1 {
        let idx = 1 + extra + usize::from(no_literals);
        off = match idx {
            1 => second,
            2 => third,
            _ => first - 1,
        };
        if off == 0 {
            return None;
        }
        *rep = [off, first, if idx == 1 { third } else { second }];
    } else {
        // Direct offsets and zero-bit repeats alternate often in the same block.
        let direct = ob != 0;
        let repeat = if no_literals { second } else { first };
        off = select_unpredictable(direct, oe.base as usize + extra, repeat);
        *rep = [
            off,
            select_unpredictable(direct || no_literals, first, second),
            select_unpredictable(direct, second, third),
        ];
    }
    let (ml, ll);
    // Zero extra bits leave both lengths at their base values.
    if B::FAST && (mb | lb) == 0 {
        ml = me.base;
        ll = le.base;
        r.advance(ob);
        if !SHORT_OFFSETS && ob >= REFILL_EXTRA_BITS {
            r.refill()?;
        }
    } else {
        // Sums of 32 bits tell the compiler that the lengths are short.
        ml = me.base + me.extra_bits(r) as u32;
        if ob + mb + lb >= REFILL_EXTRA_BITS {
            r.advance(ob + mb);
            r.refill()?;
            ll = le.base + le.extra_bits(r) as u32;
            r.advance(lb);
        } else {
            ll = le.base + le.extra_bits(r) as u32;
            r.advance(ob + mb + lb);
        }
    }
    if !last {
        let sl = le.next_state(r);
        let sm = me.next_state(r);
        let so = oe.next_state(r);
        r.advance(le.nbits as u32 + me.nbits as u32 + oe.nbits as u32);
        *st = [sl, so, sm];
    }
    Some((ll as usize, ml as usize, off))
}

/// Decodes and executes one sequence at a time while the fast reader `r` has room,
/// leaving at least the last one, which does not update the states, to the careful
/// reader. Nothing waits between the decoding of a sequence and its copies, so those
/// overlap the decoding of the next ones, which waits on each state for the next. The
/// branches of the copies also follow those that decoded the lengths.
#[inline(always)]
fn run_fast<
    const SHIFT: bool,
    const MASKS: usize,
    const SHORT_OFFSETS: bool,
    const LONG: bool,
    const L: usize,
>(
    r: &mut Fast<SHIFT>,
    t: &[FseTab<MASKS>; 3],
    c: &mut Cur,
) -> Option<()> {
    if c.left <= 1 || !r.more() {
        return Some(());
    }
    let out = &mut *c.out;
    let hist = &c.hist;
    let (mut o, mut lit) = (c.o, c.lit);
    let (mut rep, mut st, mut left) = (c.rep, c.st, c.left - 1);
    let mut q = decode_one::<_, MASKS, SHORT_OFFSETS>(r, t, &mut rep, &mut st, false)?;
    // With the decoding last in the loop, nothing of it has to be kept through a copy.
    loop {
        exec_one::<LONG, L>(out, &mut o, &mut lit, hist, q, &mut c.full)?;
        if left <= 1 || !r.more() {
            break;
        }
        left -= 1;
        q = decode_one::<_, MASKS, SHORT_OFFSETS>(r, t, &mut rep, &mut st, false)?;
    }
    (c.o, c.lit, c.rep, c.st, c.left) = (o, lit, rep, st, left);
    Some(())
}

/// Decodes and executes the sequences left with the careful reader.
#[inline(always)]
fn run_slow<const MASKS: usize>(r: &mut Slow, t: &[FseTab<MASKS>; 3], c: &mut Cur) -> Option<()> {
    while c.left > 0 {
        c.left -= 1;
        let q = decode_one::<_, MASKS, false>(r, t, &mut c.rep, &mut c.st, c.left == 0)?;
        // The window check is harmless where no match can fail it.
        exec_one::<true, 16>(c.out, &mut c.o, &mut c.lit, &c.hist, q, &mut c.full)?;
    }
    Some(())
}

/// Runs the sequences of bitstream `bs`: the fast reader while it has room, then the
/// careful one. The stream must be consumed exactly.
#[inline(always)]
fn sequences<const SHIFT: bool, const MASKS: usize>(
    bs: &[u8],
    entropy: &Entropy<MASKS>,
    c: &mut Cur,
) -> Option<()> {
    let (t, logs) = (&entropy.tabs, entropy.logs);
    let init = |r: &mut dyn FnMut(u32) -> usize| [r(logs[0]), r(logs[1]), r(logs[2])];
    let total = logs[0] + logs[1] + logs[2];
    let mut s = match Fast::<SHIFT>::new(bs) {
        Some(mut f) => {
            c.st = init(&mut |n| f.read(n, (1 << n) - 1));
            f.advance(total);
            // A short offset and two base lengths leave room for all three state updates.
            let short = SHIFT && u32::from(entropy.max_offset_bits) < REFILL_EXTRA_BITS;
            // With 32-byte registers, a whole register of literals at once leaves the
            // test for a longer run more predictable: fewer runs are longer.
            match (short, c.hist.long, SHIFT) {
                (true, true, _) => run_fast::<SHIFT, MASKS, true, true, 32>(&mut f, t, c)?,
                (true, false, _) => run_fast::<SHIFT, MASKS, true, false, 32>(&mut f, t, c)?,
                (false, true, true) => run_fast::<SHIFT, MASKS, false, true, 32>(&mut f, t, c)?,
                (false, false, true) => run_fast::<SHIFT, MASKS, false, false, 32>(&mut f, t, c)?,
                (false, true, false) => run_fast::<SHIFT, MASKS, false, true, 16>(&mut f, t, c)?,
                (false, false, false) => run_fast::<SHIFT, MASKS, false, false, 16>(&mut f, t, c)?,
            }
            Slow {
                src: bs,
                left: f.unread(),
            }
        }
        None => {
            let mut s = Slow::new(bs)?;
            c.st = init(&mut |n| s.read(n, 0));
            s
        }
    };
    run_slow(&mut s, t, c)?;
    (s.left == 0).then_some(())
}

// ---------------------------------------------------------------- decoder

/// Tables a block may reuse from the block before it, or from a dictionary.
struct Entropy<const MASKS: usize> {
    huf: HufTab,
    tabs: [FseTab<MASKS>; 3],
    logs: [u32; 3],
    /// Highest code in the active offset table, also its extra-bit count.
    max_offset_bits: u8,
}

impl<const MASKS: usize> Entropy<MASKS> {
    const BLANK: Self = Entropy {
        huf: HufTab::EMPTY,
        tabs: [[Sym::ZERO; 512]; 3],
        logs: [0; 3],
        max_offset_bits: 0,
    };
}

/// The tables of a decoder, in one allocation.
struct Tables<const MASKS: usize> {
    cur: Entropy<MASKS>,
    /// The predefined tables use at most 64 states.
    predefined: [[Sym<MASKS>; 64]; 3],
}

type Tree = fn(&[u8], &mut HufTab) -> Option<usize>;

/// Reads into `e` the entropy tables at the start of `src`, a dictionary after its
/// identifier. Returns their length in `src`.
fn dict_entropy<const MASKS: usize>(
    tree: Tree,
    src: &[u8],
    e: &mut Entropy<MASKS>,
) -> Option<usize> {
    let mut p = tree(src, &mut e.huf)?;
    let mut counts = [0i16; 256];
    for kind in [OF, ML, LL] {
        let (max_log, max_syms) = LIMITS[kind];
        let (log, n, used) = read_ncount(src.get(p..)?, max_log, max_syms, &mut counts)?;
        build_fse(&mut e.tabs[kind], &counts[..n], log, kind)?;
        e.logs[kind] = log;
        if kind == OF {
            e.max_offset_bits = (n - 1) as u8;
        }
        p += used;
    }
    Some(p)
}

fn dictionary_table<const MASKS: usize>(
    tree: Tree,
    d: &[u8],
) -> Option<(usize, Arc<Entropy<MASKS>>)> {
    let src = d.get(8..)?;
    let mut table = Arc::new(Entropy::BLANK);
    let used = dict_entropy(tree, src, Arc::get_mut(&mut table)?)?;
    Some((used, table))
}

type SharedTable = Arc<dyn Any + Send + Sync>;

/// A dictionary, parsed once for any number of decoders: clones share its content and
/// its tables.
#[derive(Clone)]
pub struct Dictionary(Arc<Prepared>);

struct Prepared {
    id: u32,
    /// The dictionary as given. Its content starts at `content`.
    bytes: Box<[u8]>,
    content: usize,
    /// The repeat offsets a frame starts with. `None` for raw content, which has no
    /// tables either.
    rep: Option<[usize; 3]>,
    /// Entry MASKS holds the shared Entropy<MASKS> for that decoder layout.
    #[cfg(feature = "std")]
    tables: [OnceLock<Option<SharedTable>>; 2],
    #[cfg(not(feature = "std"))]
    tables: [Option<SharedTable>; 2],
}

impl Dictionary {
    /// Parses `d`. Bytes that do not start with the dictionary magic are raw content.
    /// Without `std`, formatted dictionaries build their shared decoding tables here.
    /// With `std`, each layout is built on its first use by a decoder.
    pub fn new(d: &[u8]) -> Result<Dictionary, Error> {
        if d.first_chunk() != Some(&DICT_MAGIC.to_le_bytes()) {
            return Ok(Self::raw(d));
        }
        let (used, portable) =
            dictionary_table::<1>(Kernels::<1>::PORTABLE.tree, d).ok_or(Error::Dictionary)?;
        let (id, at, rep) = Self::parse(d, used).ok_or(Error::Dictionary)?;
        // With std, build each shared layout on first use. Without OnceLock, keep
        // the validated portable table and prepare the other supported layout now.
        #[cfg(feature = "std")]
        let tables = {
            drop(portable);
            Default::default()
        };
        #[cfg(not(feature = "std"))]
        let tables: [Option<SharedTable>; 2] = [
            #[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
            Some(
                dictionary_table::<0>(read_huf::<0>, d)
                    .ok_or(Error::Dictionary)?
                    .1,
            ),
            #[cfg(not(all(target_arch = "x86_64", target_feature = "sse2")))]
            None,
            Some(portable),
        ];
        Ok(Dictionary(Arc::new(Prepared {
            id,
            bytes: d.into(),
            content: at,
            rep: Some(rep),
            tables,
        })))
    }

    /// `d` as content, whatever it starts with.
    fn raw(d: &[u8]) -> Dictionary {
        Dictionary(Arc::new(Prepared {
            id: 0,
            bytes: d.into(),
            content: 0,
            rep: None,
            tables: Default::default(),
        }))
    }

    /// The identifier of formatted dictionary `d`, where its content starts and its
    /// repeat offsets.
    fn parse(d: &[u8], used: usize) -> Option<(u32, usize, [usize; 3])> {
        let id = u32::from_le_bytes(*d.get(4..)?.first_chunk()?);
        let at = 8 + used + 12;
        let (reps, content) = d.get(8 + used..)?.split_first_chunk::<12>()?;
        let mut rep = [0usize; 3];
        for (r, c) in rep.iter_mut().zip(reps.as_chunks::<4>().0) {
            *r = usize::try_from(u32::from_le_bytes(*c)).ok()?;
            if *r == 0 || *r > content.len() {
                return None;
            }
        }
        Some((id, at, rep))
    }

    /// Heap bytes held, once for all clones: the dictionary and the tables built so far.
    pub fn size(&self) -> usize {
        // With the two counters of a shared allocation.
        let shared = |n: usize| (2 * size_of::<usize>() + n).next_multiple_of(align_of::<usize>());
        let sizes = [size_of::<Entropy<0>>(), size_of::<Entropy<1>>()];
        let tables = self.0.tables.iter().zip(sizes);
        #[cfg(feature = "std")]
        let tables = tables.filter(|(t, _)| t.get().is_some_and(Option::is_some));
        #[cfg(not(feature = "std"))]
        let tables = tables.filter(|(t, _)| t.is_some());
        let tables: usize = tables.map(|(_, n)| shared(n)).sum();
        shared(size_of::<Prepared>()) + self.0.bytes.len() + tables
    }
}

impl Prepared {
    fn content(&self) -> &[u8] {
        self.bytes.get(self.content..).unwrap_or_default()
    }

    /// The tables in the layout of a decoder whose tree reader is `tree`.
    fn entropy<const MASKS: usize>(&self, _tree: Tree) -> Option<Arc<Entropy<MASKS>>> {
        self.rep?;
        let slot = self.tables.get(MASKS)?;
        #[cfg(feature = "std")]
        let built = slot.get_or_init(|| Some(dictionary_table::<MASKS>(_tree, &self.bytes)?.1));
        #[cfg(not(feature = "std"))]
        let built = slot;
        built.clone()?.downcast().ok()
    }
}

/// Reusable decoding state: entropy tables, a literal buffer and an optional dictionary.
///
/// [`Decoder::new`] runs on any CPU. On supported x86-64 targets, `Decoder::new_x86_64_v3`
/// compiles the block loops for BMI2 and AVX2. Both decoders accept the same frames
/// and decode them to the same bytes.
pub struct Decoder(Backend);

/// The table layout follows the instruction set: see [`Sym`].
enum Backend {
    Portable(Core<1>),
    #[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
    V3(Core<0>),
}

type Huffman = fn(&HufTab, &[u8], &mut [u8]) -> Option<()>;
type Sequences<const MASKS: usize> = fn(&[u8], &Entropy<MASKS>, &mut Cur) -> Option<()>;

/// The block loops, as compiled for one instruction set. A decoder calls them through
/// these pointers, so no loop tests for CPU features.
struct Kernels<const MASKS: usize> {
    tree: Tree,
    one: Huffman,
    four: Huffman,
    sequences: Sequences<MASKS>,
}

impl<const MASKS: usize> Kernels<MASKS> {
    const PORTABLE: Self = Self {
        tree: read_huf::<MASKS>,
        one: huf1::<false>,
        four: Self::portable_four,
        sequences: Self::portable_sequences,
    };

    #[inline(never)]
    fn portable_four(tab: &HufTab, src: &[u8], dst: &mut [u8]) -> Option<()> {
        huf4::<false>(tab, src, dst)
    }

    #[inline(never)]
    fn portable_sequences(bs: &[u8], entropy: &Entropy<MASKS>, c: &mut Cur) -> Option<()> {
        sequences::<false, MASKS>(bs, entropy, c)
    }
}

/// A decoder for one table layout.
struct Core<const MASKS: usize> {
    kernels: &'static Kernels<MASKS>,
    t: Box<Tables<MASKS>>,
    /// Per sequence table: 0 none yet, 1 predefined, in `t.cur`, 2 the one in `t.cur`,
    /// 3 the dictionary's.
    sel: [u8; 3],
    /// The Huffman table: 0 none yet, 2 the one in `t.cur`, 3 the dictionary's.
    huf: u8,
    rep: [usize; 3],
    /// Set when a block failed for want of room in the output.
    full: bool,
    /// Grows to the largest literal section seen, plus room for wild reads.
    lits: Vec<u8>,
    dict: Option<Dictionary>,
    /// The dictionary's tables, in the layout of this decoder.
    dict_tabs: Option<Arc<Entropy<MASKS>>>,
    /// Whether the dictionary is this decoder's alone, and counts in its size.
    own_dict: bool,
}

/// What a frame header declares.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct FrameInfo {
    /// Bytes the frame decodes to, when its header says.
    pub content_size: Option<u64>,
    /// How far back a match may reach. The content size for a single-segment frame.
    pub window_size: u64,
    /// 0 when the frame names no dictionary.
    pub dict_id: u32,
    /// Whether a content checksum follows the last block.
    pub checksum: bool,
}

/// Length of the header that starts with descriptor byte `d`.
fn header_len(d: u8) -> usize {
    let single = d & 0x20 != 0;
    let fcs = match d >> 6 {
        0 => single as usize,
        1 => 2,
        2 => 4,
        _ => 8,
    };
    1 + !single as usize + [0, 1, 2, 4][d as usize & 3] + fcs
}

/// Parses a whole header, from its descriptor byte.
fn parse_header(h: &[u8]) -> Result<FrameInfo, Error> {
    let d = *h.first().ok_or(Error::Corrupt)?;
    if d & 0x08 != 0 || h.len() != header_len(d) {
        return Err(Error::Corrupt);
    }
    let single = d & 0x20 != 0;
    let mut p = 1;
    let mut window_size = 0;
    if !single {
        let b = h[p] as u64;
        p += 1;
        if 10 + (b >> 3) > WINDOW_LOG_MAX as u64 {
            return Err(Error::WindowTooLarge);
        }
        let base = 1u64 << (10 + (b >> 3));
        window_size = base + (base >> 3) * (b & 7);
    }
    let le = |s: &[u8]| s.iter().rev().fold(0u64, |a, &b| a << 8 | b as u64);
    let did = [0, 1, 2, 4][d as usize & 3];
    let dict_id = le(&h[p..p + did]) as u32;
    let f = &h[p + did..];
    let content_size = match f.len() {
        0 => None,
        2 => Some(le(f) + 256),
        _ => Some(le(f)),
    };
    if single {
        window_size = content_size.ok_or(Error::Corrupt)?;
    }
    Ok(FrameInfo {
        content_size,
        window_size,
        dict_id,
        checksum: d & 4 != 0,
    })
}

fn skippable(magic: u32) -> bool {
    magic & 0xFFFF_FFF0 == 0x184D_2A50
}

/// The header of the frame at the start of `src`, which may end anywhere after it:
/// [`HEADER_MAX`] bytes always suffice. An error for anything else, a skippable frame
/// included.
pub fn frame_info(src: &[u8]) -> Result<FrameInfo, Error> {
    let (m, rest) = src.split_first_chunk::<4>().ok_or(Error::Corrupt)?;
    if u32::from_le_bytes(*m) != MAGIC {
        return Err(Error::Corrupt);
    }
    let hl = header_len(*rest.first().ok_or(Error::Corrupt)?);
    parse_header(rest.get(..hl).ok_or(Error::Corrupt)?)
}

/// The decoded size the first frame of `src` declares, `None` when it declares none, as
/// the reference `ZSTD_getFrameContentSize`: a skippable frame holds 0 bytes, and an
/// input too short for its header is an error.
pub fn content_size(src: &[u8]) -> Result<Option<u64>, Error> {
    match src.first_chunk::<8>() {
        Some(h) if skippable(u32::from_le_bytes([h[0], h[1], h[2], h[3]])) => Ok(Some(0)),
        _ => Ok(frame_info(src)?.content_size),
    }
}

/// Skips skippable frames and parses the next frame header. Returns it and the input
/// from its first block on, or `None` at the end of `src`.
fn next_frame(mut src: &[u8]) -> Result<Option<(FrameInfo, &[u8])>, Error> {
    loop {
        if src.is_empty() {
            return Ok(None);
        }
        let (m, rest) = src.split_first_chunk::<4>().ok_or(Error::Corrupt)?;
        let magic = u32::from_le_bytes(*m);
        if skippable(magic) {
            let (n, rest) = rest.split_first_chunk::<4>().ok_or(Error::Corrupt)?;
            let n = usize::try_from(u32::from_le_bytes(*n)).map_err(|_| Error::Corrupt)?;
            src = rest.get(n..).ok_or(Error::Corrupt)?;
            continue;
        }
        if magic != MAGIC {
            return Err(Error::Corrupt);
        }
        let hl = header_len(*rest.first().ok_or(Error::Corrupt)?);
        let fi = parse_header(rest.get(..hl).ok_or(Error::Corrupt)?)?;
        return Ok(Some((fi, &rest[hl..])));
    }
}

/// Where a frame is written.
trait Space {
    /// The frame from its first byte, with room up to `need` bytes if it can be had.
    fn room(&mut self, need: usize) -> &mut [u8];
}

impl Space for &mut [u8] {
    fn room(&mut self, _: usize) -> &mut [u8] {
        self
    }
}

/// A frame at `v[base..]`, in a vector that grows to at most `max` bytes.
struct Grow<'a> {
    v: &'a mut Vec<u8>,
    base: usize,
    max: usize,
}

impl Space for Grow<'_> {
    fn room(&mut self, need: usize) -> &mut [u8] {
        let want = self.base.saturating_add(need).min(self.max);
        if self.v.len() < want {
            let grown = self.v.len().saturating_add(self.v.len() / 2);
            let len = grown.clamp(want, self.max);
            self.v.reserve_exact(len - self.v.len());
            self.v.resize(len, 0);
        }
        self.v.get_mut(self.base..).unwrap_or_default()
    }
}

impl Default for Decoder {
    fn default() -> Self {
        Self::new()
    }
}

#[cfg(feature = "std")]
mod cpu;
#[cfg(feature = "std")]
pub use cpu::x86_64_v3_available;

impl Decoder {
    /// A decoder for any CPU.
    pub fn new() -> Self {
        Self(Backend::Portable(Core::new(&Kernels::PORTABLE)))
    }

    /// A decoder whose block loops use AVX2, BMI1, BMI2, FMA, LZCNT, MOVBE and POPCNT.
    ///
    /// The decoder keeps these loops for its lifetime, in a [`State`] and across readers
    /// too.
    ///
    /// # Safety
    ///
    /// The CPU and operating environment must support every feature enabled on this constructor.
    #[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
    #[target_feature(enable = "avx,avx2,bmi1,bmi2,fma,lzcnt,movbe,popcnt")]
    #[allow(
        clippy::redundant_closure,
        reason = "a closure is compiled with the features of the function it is written in"
    )]
    pub fn new_x86_64_v3() -> Self {
        Self(Backend::V3(Core::new(&Kernels {
            tree: |s, t| read_huf::<0>(s, t),
            one: |t, s, d| huf1::<true>(t, s, d),
            four: |t, s, d| huf4::<true>(t, s, d),
            sequences: |bs, entropy, c| sequences::<true, 0>(bs, entropy, c),
        })))
    }

    /// Loads a dictionary for the frames decoded from now on, replacing any other.
    /// Bytes that do not start with the dictionary magic are raw content. A frame that
    /// names a dictionary must name this one.
    pub fn set_dictionary(&mut self, d: &[u8]) -> Result<(), Error> {
        self.set(&Dictionary::new(d)?, true);
        Ok(())
    }

    /// Like [`Decoder::set_dictionary`], with a dictionary that other decoders may use
    /// too: one copy of it serves them all.
    pub fn set_prepared_dictionary(&mut self, d: &Dictionary) {
        self.set(d, false);
    }

    fn set(&mut self, d: &Dictionary, own: bool) {
        match &mut self.0 {
            Backend::Portable(c) => c.set_dictionary(d, own),
            #[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
            Backend::V3(c) => c.set_dictionary(d, own),
        }
    }

    /// Heap bytes this decoder retains. A dictionary counts if [`Decoder::set_dictionary`]
    /// loaded it; one set by [`Decoder::set_prepared_dictionary`] has its own
    /// [`Dictionary::size`].
    pub fn size(&self) -> usize {
        match &self.0 {
            Backend::Portable(c) => c.size(),
            #[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
            Backend::V3(c) => c.size(),
        }
    }

    /// Decodes every frame of `src` into `out`, skippable frames aside, and returns the
    /// number of bytes written: 0 for an empty `src`. A frame that declares its content
    /// size is refused before decoding if it does not fit. Bytes of `out` past the
    /// returned length, and all of them on error, are unspecified.
    pub fn decode(&mut self, src: &[u8], out: &mut [u8]) -> Result<usize, Error> {
        match &mut self.0 {
            Backend::Portable(c) => c.decode(src, out),
            #[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
            Backend::V3(c) => c.decode(src, out),
        }
    }

    /// Decodes every frame of `src`, skippable frames aside, into a vector of at most
    /// `max_len` bytes. Frames need not declare their content size. One that declares more
    /// than `max_len` allows is refused before anything is allocated for it.
    pub fn decode_to_vec(&mut self, src: &[u8], max_len: usize) -> Result<Vec<u8>, Error> {
        match &mut self.0 {
            Backend::Portable(c) => c.decode_to_vec(src, max_len),
            #[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
            Backend::V3(c) => c.decode_to_vec(src, max_len),
        }
    }

    /// Frees the literal buffer.
    fn trim(&mut self) {
        match &mut self.0 {
            Backend::Portable(c) => c.lits = Vec::new(),
            #[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
            Backend::V3(c) => c.lits = Vec::new(),
        }
    }

    /// Whether the last block failed for want of room in its output.
    #[cfg(feature = "std")]
    fn full(&self) -> bool {
        match &self.0 {
            Backend::Portable(c) => c.full,
            #[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
            Backend::V3(c) => c.full,
        }
    }

    #[cfg(feature = "std")]
    fn begin(&mut self, dict_id: u32) -> Result<(), Error> {
        match &mut self.0 {
            Backend::Portable(c) => c.begin(dict_id),
            #[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
            Backend::V3(c) => c.begin(dict_id),
        }
    }

    #[cfg(feature = "std")]
    fn block(
        &mut self,
        src: &[u8],
        out: &mut [u8],
        o: usize,
        history: Option<&[u8]>,
        window: usize,
    ) -> Option<usize> {
        match &mut self.0 {
            Backend::Portable(c) => c.block(src, out, o, history, window),
            #[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
            Backend::V3(c) => c.block(src, out, o, history, window),
        }
    }
}

impl<const MASKS: usize> Core<MASKS> {
    /// The portable kernels are known at compile time: their calls are direct.
    #[inline(always)]
    fn kernels(&self) -> &'static Kernels<MASKS> {
        if MASKS == 1 {
            &Kernels::PORTABLE
        } else {
            self.kernels
        }
    }

    fn new(kernels: &'static Kernels<MASKS>) -> Self {
        let mut t = Box::new(Tables {
            cur: Entropy::BLANK,
            predefined: [[Sym::ZERO; 64]; 3],
        });
        let defaults: [&[i16]; 3] = [&LL_DEFAULT, &OF_DEFAULT, &ML_DEFAULT];
        for (kind, counts) in defaults.into_iter().enumerate() {
            // The predefined distributions are valid.
            let _ = build_fse(&mut t.predefined[kind], counts, DEFAULT_LOG[kind], kind);
        }
        Self {
            kernels,
            t,
            sel: [0; 3],
            huf: 0,
            rep: [1, 4, 8],
            full: false,
            lits: Vec::new(),
            dict: None,
            dict_tabs: None,
            own_dict: false,
        }
    }

    fn set_dictionary(&mut self, d: &Dictionary, own: bool) {
        // Tables that cannot be built stay absent, and fail the frames that use them.
        self.dict_tabs = d.0.entropy(self.kernels().tree);
        self.dict = Some(d.clone());
        self.own_dict = own;
    }

    fn size(&self) -> usize {
        let dict = self.dict.as_ref().filter(|_| self.own_dict);
        size_of::<Tables<MASKS>>() + self.lits.capacity() + dict.map_or(0, |d| d.size())
    }

    /// Resets the state a frame starts from.
    fn begin(&mut self, dict_id: u32) -> Result<(), Error> {
        self.rep = [1, 4, 8];
        self.sel = [0; 3];
        self.huf = 0;
        match &self.dict {
            Some(d) => {
                if dict_id != 0 && dict_id != d.0.id {
                    return Err(Error::Dictionary);
                }
                if let Some(rep) = d.0.rep {
                    self.rep = rep;
                    self.sel = [3; 3];
                    self.huf = 3;
                }
            }
            None if dict_id != 0 => return Err(Error::Dictionary),
            None => {}
        }
        Ok(())
    }

    /// Decodes the literals section at the start of `src`. Returns where raw literals
    /// start in `src` (others are in `self.lits`), their count, and the section's length.
    fn literals(&mut self, src: &[u8]) -> Option<(Option<usize>, usize, usize)> {
        let b0 = *src.first()? as usize;
        let (kind, sf) = (b0 & 3, (b0 >> 2) & 3);
        let h = load8(src, 0);
        let field = |shift: u32, bits: u32| ((h >> shift) & ((1 << bits) - 1)) as usize;
        if kind < 2 {
            let (regen, hl) = match sf {
                0 | 2 => (b0 >> 3, 1),
                1 => (field(4, 12), 2),
                _ => (field(4, 20), 3),
            };
            if regen > BLOCK_MAX {
                return None;
            }
            if kind == 0 {
                src.get(hl..hl + regen)?;
                return Some((Some(hl), regen, hl + regen));
            }
            let b = *src.get(hl)?;
            self.lits_mut(regen + WILD)?.fill(b);
            return Some((None, regen, hl + 1));
        }
        let (four, regen, comp, hl) = match sf {
            0 | 1 => (sf == 1, field(4, 10), field(14, 10), 3),
            2 => (true, field(4, 14), field(18, 14), 4),
            _ => (true, field(4, 18), field(22, 18), 5),
        };
        if regen == 0 || regen > BLOCK_MAX {
            return None;
        }
        let mut body = src.get(hl..hl + comp)?;
        if kind == 2 {
            // A table that fails to build is not left behind for a later block.
            self.huf = 0;
            body = body.get((self.kernels().tree)(body, &mut self.t.cur.huf)?..)?;
            self.huf = 2;
        }
        self.lits_mut(regen + WILD)?;
        let kernels = self.kernels();
        let tab = match self.huf {
            0 => return None,
            3 => &self.dict_tabs.as_deref()?.huf,
            _ => &self.t.cur.huf,
        };
        let dst = self.lits.get_mut(..regen)?;
        if four {
            (kernels.four)(tab, body, dst)?;
        } else {
            (kernels.one)(tab, body, dst)?;
        }
        Some((None, regen, hl + comp))
    }

    /// The first `n` bytes of the literal buffer, grown to hold them.
    fn lits_mut(&mut self, n: usize) -> Option<&mut [u8]> {
        if self.lits.len() < n {
            let len = n.next_multiple_of(4096).min(BLOCK_MAX + WILD);
            self.lits.reserve_exact(len - self.lits.len());
            self.lits.resize(len, 0);
        }
        self.lits.get_mut(..n)
    }

    /// Reads the sequences header at the start of `src` and readies the three tables.
    /// Returns the number of sequences and the header's length.
    fn seq_tables(&mut self, src: &[u8]) -> Option<(usize, usize)> {
        let b0 = *src.first()? as usize;
        let (n, mut p) = match b0 {
            0..128 => (b0, 1),
            128..255 => (((b0 - 128) << 8) + *src.get(1)? as usize, 2),
            _ => (
                *src.get(1)? as usize + ((*src.get(2)? as usize) << 8) + 0x7F00,
                3,
            ),
        };
        // Without sequences, however the count is written, the section ends here.
        if n == 0 {
            return (src.len() == p).then_some((0, p));
        }
        let modes = *src.get(p)?;
        p += 1;
        if modes & 3 != 0 {
            return None;
        }
        let mut counts = [0i16; 256];
        for kind in [LL, OF, ML] {
            let (max_log, max_syms) = LIMITS[kind];
            match (modes >> (6 - 2 * kind)) & 3 {
                0 => {
                    if self.sel[kind] != 1 {
                        self.t.cur.tabs[kind][..64].copy_from_slice(&self.t.predefined[kind]);
                        self.t.cur.logs[kind] = DEFAULT_LOG[kind];
                        if kind == OF {
                            self.t.cur.max_offset_bits = (OF_DEFAULT.len() - 1) as u8;
                        }
                        self.sel[kind] = 1;
                    }
                }
                1 => {
                    let code = *src.get(p)?;
                    self.t.cur.tabs[kind][0] = *alphabet(kind)?.get(code as usize)?;
                    if kind == OF {
                        self.t.cur.max_offset_bits = code;
                    }
                    p += 1;
                    self.t.cur.logs[kind] = 0;
                    self.sel[kind] = 2;
                }
                2 => {
                    // A table that fails to build is not left behind for a later block.
                    self.sel[kind] = 0;
                    let (log, n, used) =
                        read_ncount(src.get(p..)?, max_log, max_syms, &mut counts)?;
                    build_fse(&mut self.t.cur.tabs[kind], &counts[..n], log, kind)?;
                    p += used;
                    self.t.cur.logs[kind] = log;
                    if kind == OF {
                        self.t.cur.max_offset_bits = (n - 1) as u8;
                    }
                    self.sel[kind] = 2;
                }
                _ => {
                    if self.sel[kind] == 0 {
                        return None;
                    }
                }
            }
        }
        Some((n, p))
    }

    /// Decodes the compressed block `src` to `out[o0..]`, with `out[..o0]` as history and
    /// `history` ahead of it (the dictionary when `None`). Returns the end of the block
    /// in `out` and may scribble on the bytes after it.
    fn block(
        &mut self,
        src: &[u8],
        out: &mut [u8],
        o0: usize,
        history: Option<&[u8]>,
        window: usize,
    ) -> Option<usize> {
        self.full = false;
        let (raw_at, regen, p) = self.literals(src)?;
        let (nseq, used) = self.seq_tables(src.get(p..)?)?;
        let p = p + used;
        // The three tables are read side by side: a block that takes only some of them
        // from the dictionary has those copied.
        if self.sel.contains(&3) && self.sel != [3; 3] {
            let d = self.dict_tabs.as_deref()?;
            for kind in [LL, OF, ML] {
                if self.sel[kind] == 3 {
                    self.t.cur.tabs[kind] = d.tabs[kind];
                    self.t.cur.logs[kind] = d.logs[kind];
                    if kind == OF {
                        self.t.cur.max_offset_bits = d.max_offset_bits;
                    }
                    self.sel[kind] = 2;
                }
            }
        }
        let lit_all: &[u8] = match raw_at {
            Some(a) => src.get(a..)?,
            None => &self.lits,
        };
        let mut o = o0;
        let mut rest = lit_all.get(..regen)?;
        let mut rep = self.rep;
        if nseq > 0 {
            let (ext, dict): (&[u8], bool) = match (history, &self.dict) {
                (Some(ext), _) => (ext, false),
                (None, Some(d)) => (d.0.content(), true),
                (None, None) => (&[], true),
            };
            let entropy = match self.sel {
                [3, 3, 3] => self.dict_tabs.as_deref()?,
                _ => &self.t.cur,
            };
            let long = window < out.len() && {
                // A direct offset with b extra bits is at most 2^(b + 1) - 4.
                // Repeat codes reuse or decrement an offset already in the history.
                let first_wide_code = window.saturating_add(4).ilog2() as u8;
                entropy.max_offset_bits >= first_wide_code
                    || self.rep.iter().any(|&off| off > window)
            };
            let mut c = Cur {
                out,
                o,
                lit: lit_all,
                hist: Hist {
                    ext,
                    dict,
                    window,
                    long,
                },
                rep: self.rep,
                st: [0; 3],
                left: nseq,
                full: false,
            };
            let run = self.kernels().sequences;
            let done = run(src.get(p..)?, entropy, &mut c);
            self.full = c.full;
            done?;
            rep = c.rep;
            o = c.o;
            rest = lit_all.get(lit_all.len() - c.lit.len()..regen)?;
        }
        let Some(dst) = out.get_mut(o..o + rest.len()) else {
            self.full = true;
            return None;
        };
        dst.copy_from_slice(rest);
        o += rest.len();
        // A block that fails leaves the decoder as it was for another try with more room:
        // tables it built are built again.
        self.rep = rep;
        (o - o0 <= window.min(BLOCK_MAX)).then_some(o)
    }

    fn decode(&mut self, mut src: &[u8], out: &mut [u8]) -> Result<usize, Error> {
        let mut o = 0;
        while let Some((fi, body)) = next_frame(src)? {
            let room = out.get_mut(o..).ok_or(Error::Corrupt)?;
            // The frame's own slice: matches cannot reach an earlier frame.
            let mut fout = match fi.content_size {
                Some(n) => usize::try_from(n)
                    .ok()
                    .and_then(|n| room.get_mut(..n))
                    .ok_or(Error::OutputTooSmall)?,
                None => room,
            };
            let (n, used) = self.frame(body, &mut fout, &fi)?;
            o += n;
            src = body.get(used..).ok_or(Error::Corrupt)?;
        }
        Ok(o)
    }

    /// Decodes every frame of `src`, skippable frames aside, into a vector of at most
    /// `max_len` bytes. Frames need not declare their content size. One that declares more
    /// than `max_len` allows is refused before anything is allocated for it.
    pub fn decode_to_vec(&mut self, mut src: &[u8], max_len: usize) -> Result<Vec<u8>, Error> {
        let mut v = Vec::new();
        let mut exact = true;
        while let Some((fi, body)) = next_frame(src)? {
            let base = v.len();
            let (n, used) = match fi.content_size {
                Some(n) => {
                    let n = usize::try_from(n)
                        .ok()
                        .filter(|&n| n <= max_len - base)
                        .ok_or(Error::OutputTooSmall)?;
                    if base == 0 {
                        // Zeroed pages straight from the allocator.
                        v = vec![0; n];
                    } else {
                        v.reserve_exact(n);
                        v.resize(base + n, 0);
                    }
                    self.frame(body, &mut v.get_mut(base..).unwrap_or_default(), &fi)?
                }
                None => {
                    let mut space = Grow {
                        v: &mut v,
                        base,
                        max: max_len,
                    };
                    let done = self.frame(body, &mut space, &fi)?;
                    exact = false;
                    done
                }
            };
            v.truncate(base + n);
            src = body.get(used..).ok_or(Error::Corrupt)?;
        }
        // A vector that grew by doubling gives back what it holds for nothing.
        if !exact && v.capacity() - v.len() > v.len() / 8 + 4096 {
            v.shrink_to_fit();
        }
        Ok(v)
    }

    /// Decodes the blocks and checksum of one frame. Returns the bytes written and read.
    fn frame(
        &mut self,
        src: &[u8],
        space: &mut dyn Space,
        fi: &FrameInfo,
    ) -> Result<(usize, usize), Error> {
        self.begin(fi.dict_id)?;
        let window = usize::try_from(fi.window_size).unwrap_or(usize::MAX);
        let bmax = window.min(BLOCK_MAX);
        // An exact output that overflows means a wrong header, not a small output.
        let short = match fi.content_size {
            Some(_) => Error::Corrupt,
            None => Error::OutputTooSmall,
        };
        let (mut p, mut o) = (0usize, 0usize);
        loop {
            let h = src.get(p..).and_then(|s| s.first_chunk::<3>());
            let h = h.ok_or(Error::Corrupt)?;
            let h = u32::from_le_bytes([h[0], h[1], h[2], 0]) as usize;
            p += 3;
            let size = h >> 3;
            if size > bmax {
                return Err(Error::Corrupt);
            }
            let out = space.room(o + bmax + WILD);
            match (h >> 1) & 3 {
                0 => {
                    let s = src.get(p..p + size).ok_or(Error::Corrupt)?;
                    out.get_mut(o..o + size).ok_or(short)?.copy_from_slice(s);
                    p += size;
                    o += size;
                }
                1 => {
                    let b = *src.get(p).ok_or(Error::Corrupt)?;
                    out.get_mut(o..o + size).ok_or(short)?.fill(b);
                    p += 1;
                    o += size;
                }
                2 => {
                    let b = src.get(p..p + size).ok_or(Error::Corrupt)?;
                    let end = self.block(b, out, o, None, window);
                    o = end.ok_or(if self.full { short } else { Error::Corrupt })?;
                    p += size;
                }
                _ => return Err(Error::Corrupt),
            }
            if h & 1 != 0 {
                break;
            }
        }
        if fi.content_size.is_some_and(|n| n != o as u64) {
            return Err(Error::Corrupt);
        }
        if fi.checksum {
            let c = src.get(p..).and_then(|s| s.first_chunk::<4>());
            let c = u32::from_le_bytes(*c.ok_or(Error::Corrupt)?);
            let content = space.room(0).get(..o).ok_or(Error::Corrupt)?;
            if c != xxh64(content) as u32 {
                return Err(Error::Checksum);
            }
            p += 4;
        }
        Ok((o, p))
    }
}

// ---------------------------------------------------------------- streaming

/// The buffers of a `Reader`, to reuse for another source.
#[derive(Default)]
pub struct State {
    dec: Decoder,
    /// Decoded bytes: the window, for reads that are not decoded into their own buffer.
    buf: Vec<u8>,
    /// Input: one block and the header of the next.
    inp: Vec<u8>,
}

impl State {
    pub fn new() -> State {
        State::default()
    }

    /// A state around `dec`, which may hold a dictionary.
    pub fn with_decoder(dec: Decoder) -> State {
        State {
            dec,
            buf: Vec::new(),
            inp: Vec::new(),
        }
    }

    /// Like [`State::new`], around [`Decoder::new_x86_64_v3`].
    ///
    /// # Safety
    ///
    /// The CPU must support the features required by [`Decoder::new_x86_64_v3`].
    #[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
    #[target_feature(enable = "avx,avx2,bmi1,bmi2,fma,lzcnt,movbe,popcnt")]
    pub fn new_x86_64_v3() -> State {
        State::with_decoder(Decoder::new_x86_64_v3())
    }

    pub fn into_decoder(self) -> Decoder {
        self.dec
    }

    /// Heap bytes retained: what keeping this state costs.
    pub fn size(&self) -> usize {
        self.dec.size() + self.buf.capacity() + self.inp.capacity()
    }

    /// Frees buffers until at most `max` bytes are retained, or none is left to free:
    /// first the window, which only frames read in small pieces use.
    pub fn trim(&mut self, max: usize) {
        if self.size() > max {
            self.buf = Vec::new();
        }
        if self.size() > max {
            self.inp = Vec::new();
            self.dec.trim();
        }
    }
}

/// Decodes the concatenated frames of `R`, skippable frames aside. An empty source is an
/// empty output.
///
/// The source is read once per block: a block comes with the header of the next, and the
/// last block of a frame with up to 9 bytes of the frame that may follow. Nothing is read
/// past the end of the last frame.
///
/// A read at the start of a frame, into a buffer that holds the frame or at least two of
/// its windows, decodes into that buffer: block after block, until the frame ends or the
/// next block may not fit. Nothing is copied, and no window buffer is needed for a frame
/// that fits. Such a read may write decoded bytes past the count it returns, never past
/// the buffer nor past a declared content size. Any other read returns one block, or
/// part of one, from the window buffer.
///
/// Errors: [`io::ErrorKind::UnexpectedEof`] when the source ends inside a frame,
/// [`io::ErrorKind::InvalidData`] wrapping an [`Error`] for malformed data, which every
/// later read repeats, and the source's own errors unchanged
/// ([`io::ErrorKind::Interrupted`] is retried). After an error of the source, of any
/// kind, the read may be tried again. An error that comes after bytes were decoded into the caller's
/// buffer is returned by the next read.
#[cfg(feature = "std")]
pub struct Reader<R> {
    r: R,
    s: State,
    /// `buf[served..pos]` is decoded and not yet returned. `buf[..pos]` is history.
    pos: usize,
    served: usize,
    /// When the buffer wrapped: the end of the segment written before, whose tail is
    /// history until the new segment holds a window. 0 otherwise.
    old: usize,
    /// `inp[lo..hi]` is read and not yet parsed.
    lo: usize,
    hi: usize,
    eof: bool,
    /// Bytes of a skippable frame still to drop.
    skip: u64,
    max_window: u64,
    /// Buffer length at which it wraps instead of growing.
    cap: usize,
    window: usize,
    /// The largest block of the frame, and what a wild copy may write past it.
    room: usize,
    frame: Option<FrameInfo>,
    produced: u64,
    hash: Xxh64,
    /// The buffer starts with the frame: the dictionary sits right before it.
    at_start: bool,
    done: bool,
    failed: Option<Fail>,
    /// An error of the source that came after bytes this read had to return first.
    deferred: Option<io::Error>,
    /// The error being returned is the source's own, whatever its kind or payload:
    /// it leaves the state whole, so the read can be tried again.
    source_failed: bool,
}

/// An error every later read repeats.
#[derive(Clone, Copy)]
#[cfg(feature = "std")]
enum Fail {
    Eof,
    Data(Error),
}

#[cfg(feature = "std")]
impl<R: Read> Reader<R> {
    /// A reader that refuses frames whose window exceeds `max_window` bytes.
    pub fn new(r: R, max_window: u64) -> Self {
        Self::with_state(r, max_window, State::default())
    }

    /// Like [`Reader::new`], with the buffers and the decoder of `state`.
    pub fn with_state(r: R, max_window: u64, state: State) -> Self {
        Reader {
            r,
            s: state,
            pos: 0,
            served: 0,
            old: 0,
            lo: 0,
            hi: 0,
            eof: false,
            skip: 0,
            max_window,
            cap: 0,
            window: 0,
            room: 0,
            frame: None,
            produced: 0,
            hash: Xxh64::new(),
            at_start: true,
            done: false,
            failed: None,
            deferred: None,
            source_failed: false,
        }
    }

    /// The buffers, for [`Reader::with_state`]. Input read ahead is dropped.
    pub fn into_state(self) -> State {
        self.s
    }

    pub fn get_ref(&self) -> &R {
        &self.r
    }

    /// Makes `need` unparsed input bytes available, reading up to `goal` of them. Returns
    /// how many there are: less than `goal` at the end of the source.
    fn fill(&mut self, need: usize, goal: usize) -> io::Result<usize> {
        let have = self.hi - self.lo;
        if have < goal && !self.eof {
            let inp = &mut self.s.inp;
            if self.lo > 0 {
                inp.copy_within(self.lo..self.hi, 0);
                (self.lo, self.hi) = (0, have);
            }
            if inp.len() < goal {
                // In few steps, up to the largest block and what is read along with it.
                let len = goal.max((4 * inp.len()).min(BLOCK_MAX + 32)).max(4096);
                inp.reserve_exact(len - inp.len());
                inp.resize(len, 0);
            }
            while self.hi < goal {
                match self.r.read(&mut inp[self.hi..goal]) {
                    Ok(0) => {
                        self.eof = true;
                        break;
                    }
                    // A source may not return more than it was given room for.
                    Ok(n) => self.hi = (self.hi + n).min(goal),
                    Err(e) if e.kind() == io::ErrorKind::Interrupted => {}
                    Err(e) => {
                        self.source_failed = true;
                        return Err(e);
                    }
                }
            }
        }
        match self.hi - self.lo {
            have if have >= need => Ok(have),
            _ => Err(io::ErrorKind::UnexpectedEof.into()),
        }
    }

    /// Reads the next frame header and the header of its first block. `Ok(false)` at a
    /// clean end of input.
    fn start(&mut self) -> io::Result<bool> {
        loop {
            // The rest of a skippable frame, through the input buffer.
            while self.skip > 0 {
                let have = (self.hi - self.lo) as u64;
                if have == 0 {
                    let n = self.skip.min(BLOCK_MAX as u64) as usize;
                    self.fill(1, n)?;
                    continue;
                }
                let n = have.min(self.skip);
                self.lo += n as usize;
                self.skip -= n;
            }
            // The shortest frame is 9 bytes long, the shortest skippable frame 8.
            let have = self.fill(0, 9)?;
            if have == 0 {
                return Ok(false);
            }
            let short = || io::Error::from(io::ErrorKind::UnexpectedEof);
            let h = &self.s.inp[self.lo..self.lo + have];
            let (m, rest) = h.split_first_chunk::<4>().ok_or_else(short)?;
            let magic = u32::from_le_bytes(*m);
            if skippable(magic) {
                let n = rest.first_chunk::<4>().ok_or_else(short)?;
                self.skip = u32::from_le_bytes(*n) as u64;
                self.lo += 8;
                continue;
            }
            if magic != MAGIC {
                return Err(Error::Corrupt.into());
            }
            let hl = header_len(*rest.first().ok_or_else(short)?);
            self.fill(4 + hl, 4 + hl + 3)?;
            let fi = parse_header(&self.s.inp[self.lo + 4..self.lo + 4 + hl])?;
            if fi.window_size > self.max_window {
                return Err(Error::WindowTooLarge.into());
            }
            self.fill(4 + hl + 3, 4 + hl + 3)?;
            self.s.dec.begin(fi.dict_id)?;
            let window = usize::try_from(fi.window_size).map_err(|_| Error::WindowTooLarge)?;
            // A wrapped buffer keeps a window before the block being written, and a block
            // of room after it.
            let room = window.min(BLOCK_MAX) + WILD;
            let cap = window.checked_add(2 * room).ok_or(Error::WindowTooLarge)?;
            // A frame of known size never needs more than its content.
            let content = fi.content_size.and_then(|n| usize::try_from(n).ok());
            self.cap = cap.min(content.unwrap_or(cap).saturating_add(room));
            self.window = window;
            self.room = room;
            self.lo += 4 + hl;
            self.pos = 0;
            self.served = 0;
            self.old = 0;
            self.produced = 0;
            self.hash = Xxh64::new();
            self.at_start = true;
            self.frame = Some(fi);
            return Ok(true);
        }
    }

    /// The header of the next block of the current frame, which the input buffer holds:
    /// whether the block is the last, its type and its size.
    fn head(&self) -> Result<(bool, usize, usize), Error> {
        let h = self.s.inp.get(self.lo..).and_then(|s| s.first_chunk::<3>());
        let h = h.ok_or(Error::Corrupt)?;
        let h = u32::from_le_bytes([h[0], h[1], h[2], 0]) as usize;
        let (last, kind, size) = (h & 1 != 0, (h >> 1) & 3, h >> 3);
        if size > self.window.min(BLOCK_MAX) || kind == 3 {
            return Err(Error::Corrupt);
        }
        Ok((last, kind, size))
    }

    /// Decodes the next block of the current frame, whose header is `head`: into the
    /// buffer, or at `direct.1` in `direct.0`, which holds the frame from its start and
    /// ends where nothing may be written. Returns the size of the decoded block, or
    /// `None`, with nothing done, for a block that may not `fit` and does not.
    fn step(
        &mut self,
        fi: FrameInfo,
        head: (bool, usize, usize),
        direct: Option<(&mut [u8], usize)>,
        fit: bool,
    ) -> io::Result<Option<usize>> {
        let (last, kind, size) = head;
        let body = if kind == 1 { 1 } else { size };
        // With the block: the next block's header, or the checksum and what may be the
        // start of another frame.
        let need = 3 + body + if last { 4 * fi.checksum as usize } else { 3 };
        self.fill(need, need + 9 * last as usize)?;
        let src = self.s.inp.get(self.lo + 3..self.lo + 3 + body);
        let src = src.ok_or(Error::Corrupt)?;
        let made = if let Some((out, o)) = direct {
            let end = match kind {
                0 => {
                    let dst = out.get_mut(o..o + size).ok_or(Error::Corrupt)?;
                    dst.copy_from_slice(src);
                    o + size
                }
                1 => {
                    let dst = out.get_mut(o..o + size).ok_or(Error::Corrupt)?;
                    dst.fill(src[0]);
                    o + size
                }
                _ => match self.s.dec.block(src, out, o, None, self.window) {
                    Some(end) => end,
                    // The block is decoded again elsewhere: nothing of it was kept.
                    None if !fit && self.s.dec.full() => return Ok(None),
                    None => return Err(Error::Corrupt.into()),
                },
            };
            if fi.checksum {
                self.hash.update(&out[o..end]);
            }
            end - o
        } else {
            let buf = &mut self.s.buf;
            let room = self.room;
            if self.pos + room > buf.len() {
                if self.pos + room > self.cap {
                    // Everything was returned already, and the segment holds a window and
                    // a block: write from the start again.
                    self.old = self.pos;
                    self.pos = 0;
                    self.served = 0;
                    self.at_start = false;
                } else {
                    // Exactly: the vector's own growth would double past the cap.
                    let len = (buf.len() * 2).clamp(self.pos + room, self.cap);
                    buf.reserve_exact(len - buf.len());
                    buf.resize(len, 0);
                }
            }
            let o = self.pos;
            let end = match kind {
                0 => {
                    let dst = buf.get_mut(o..o + size).ok_or(Error::Corrupt)?;
                    dst.copy_from_slice(src);
                    o + size
                }
                1 => {
                    let dst = buf.get_mut(o..o + size).ok_or(Error::Corrupt)?;
                    dst.fill(src[0]);
                    o + size
                }
                _ => {
                    // The block is written below `o + room`; the old segment's bytes from
                    // there on are still history.
                    let (out, history): (&mut [u8], Option<&[u8]>) = match self.old > o + room {
                        true => {
                            let (out, rest) = buf.split_at_mut(o + room);
                            (out, Some(&rest[..self.old - (o + room)]))
                        }
                        false if self.at_start => (&mut buf[..], None),
                        false => (&mut buf[..], Some(&[])),
                    };
                    let end = self.s.dec.block(src, out, o, history, self.window);
                    end.ok_or(Error::Corrupt)?
                }
            };
            if fi.checksum {
                self.hash.update(&self.s.buf[o..end]);
            }
            self.pos = end;
            end - o
        };
        self.lo += 3 + body;
        self.produced += made as u64;
        let declared = fi.content_size.unwrap_or(u64::MAX);
        if self.produced > declared || (last && fi.content_size.is_some_and(|n| n != self.produced))
        {
            return Err(Error::Corrupt.into());
        }
        if last {
            if fi.checksum {
                let c = self.s.inp[self.lo..].first_chunk::<4>();
                if u32::from_le_bytes(*c.ok_or(Error::Corrupt)?) != self.hash.finish() as u32 {
                    return Err(Error::Checksum.into());
                }
                self.lo += 4;
            }
            self.frame = None;
        }
        Ok(Some(made))
    }

    /// Ends decoding into the caller's buffer inside a frame: `done` is the frame so far,
    /// and the buffer takes its last window as history.
    fn save(&mut self, done: &[u8]) {
        let h = done.len().min(self.window);
        let buf = &mut self.s.buf;
        let len = (h + self.room).min(self.cap).max(h);
        if buf.len() < len {
            buf.reserve_exact(len - buf.len());
            buf.resize(len, 0);
        }
        buf[..h].copy_from_slice(&done[done.len() - h..]);
        self.pos = h;
        self.served = h;
        self.old = 0;
        self.at_start = h == done.len();
    }

    /// One step of a read into `out`, whose first `n` bytes this read decoded there: a
    /// frame from its start. Returns whether the read goes on.
    fn advance(&mut self, out: &mut [u8], n: &mut usize) -> io::Result<bool> {
        let Some(fi) = self.frame else {
            if *n > 0 {
                return Ok(false);
            }
            self.done = !self.start()?;
            return Ok(true);
        };
        let head = self.head()?;
        let left = fi.content_size.map_or(usize::MAX, |c| {
            usize::try_from(c.saturating_sub(self.produced)).unwrap_or(usize::MAX)
        });
        // A block that fits what is left of `out` is decoded there, with the frame so far
        // as its history: nothing is copied. A block is no longer than the rest of a
        // frame of declared size, so such a frame needs no margin. In a frame of unknown
        // size, a block that may fit what is left is tried there: no shorter than its
        // compressed form, from any encoder that prefers a raw block to a longer one.
        let avail = out.len() - *n;
        let (last, kind, size) = head;
        let most = if kind == 2 {
            self.window.min(BLOCK_MAX)
        } else {
            size
        };
        let fit = avail >= most.min(left);
        // This starts with a frame, in a buffer that takes it whole or at least two
        // windows of it: leaving `out` inside a frame costs the copy of a window.
        let start =
            self.at_start && self.pos == 0 && (last || avail >= left || avail / 2 >= self.window);
        let may_fit = kind == 2 && fi.content_size.is_none() && avail >= size;
        if (*n > 0 || start) && (fit || may_fit) {
            // Nothing is written past the frame's content.
            let end = *n + avail.min(left);
            if let Some(made) = self.step(fi, head, Some((&mut out[..end], *n)), fit)? {
                *n += made;
                return Ok(true);
            }
        }
        if *n > 0 {
            self.save(&out[..*n]);
            return Ok(false);
        }
        self.step(fi, head, None, true)?;
        Ok(true)
    }
}

#[cfg(feature = "std")]
impl<R: Read> Read for Reader<R> {
    fn read(&mut self, out: &mut [u8]) -> io::Result<usize> {
        if let Some(e) = self.deferred.take() {
            return Err(e);
        }
        match self.failed {
            Some(Fail::Eof) => return Err(io::ErrorKind::UnexpectedEof.into()),
            Some(Fail::Data(e)) => return Err(e.into()),
            None => {}
        }
        let mut n = 0;
        while self.served == self.pos && !self.done && !out.is_empty() {
            self.source_failed = false;
            match self.advance(out, &mut n) {
                Ok(true) => {}
                Ok(false) => return Ok(n),
                Err(e) => {
                    // Only the source's own errors leave the state whole. Ours are told
                    // apart by where they arose, not by kind: a source may return
                    // `UnexpectedEof` or wrap an [`Error`] too.
                    let ours = !std::mem::take(&mut self.source_failed);
                    let data = e.get_ref().and_then(|x| x.downcast_ref::<Error>());
                    if let (true, Some(x)) = (ours, data) {
                        self.failed = Some(Fail::Data(*x));
                    } else if ours && e.kind() == io::ErrorKind::UnexpectedEof {
                        self.failed = Some(Fail::Eof);
                    } else if !ours && n > 0 {
                        self.save(&out[..n]);
                        self.deferred = Some(e);
                        return Ok(n);
                    }
                    // What was decoded before the error is good: the next read fails.
                    return if n > 0 { Ok(n) } else { Err(e) };
                }
            }
        }
        let n = out.len().min(self.pos - self.served);
        out[..n].copy_from_slice(&self.s.buf[self.served..self.served + n]);
        self.served += n;
        Ok(n)
    }
}

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]
mod tests {
    //! Vectors that pin the format without the reference library: frames built here bit
    //! by bit, and frames the reference encoder wrote for inputs that [`letters`]
    //! regenerates. `tests/differential.rs` compares with the reference decoder.

    use super::*;

    /// Yields one byte per read.
    #[cfg(feature = "std")]
    struct OneByte<'a>(&'a [u8]);

    #[cfg(feature = "std")]
    impl Read for OneByte<'_> {
        fn read(&mut self, buf: &mut [u8]) -> io::Result<usize> {
            let n = buf.len().min(1).min(self.0.len());
            buf[..n].copy_from_slice(&self.0[..n]);
            self.0 = &self.0[n..];
            Ok(n)
        }
    }

    /// Decodes `src` every way, which must agree.
    fn all(src: &[u8], dict: Option<&[u8]>) -> Result<Vec<u8>, Error> {
        let dec = || {
            let mut d = Decoder::new();
            if let Some(x) = dict {
                d.set_dictionary(x).unwrap();
            }
            d
        };
        let mut out = vec![0u8; 1 << 16];
        let r = dec().decode(src, &mut out).map(|n| out[..n].to_vec());
        assert_eq!(dec().decode_to_vec(src, 1 << 16).ok(), r.clone().ok());
        #[cfg(feature = "std")]
        {
            let mut v = Vec::new();
            let s =
                Reader::with_state(src, 1 << 27, State::with_decoder(dec())).read_to_end(&mut v);
            assert_eq!(s.is_ok().then_some(&v), r.as_ref().ok());
            let mut w = Vec::new();
            let state = State::with_decoder(dec());
            let s = Reader::with_state(OneByte(src), 1 << 27, state).read_to_end(&mut w);
            assert_eq!(s.is_ok().then_some(&w), r.as_ref().ok());
        }
        r
    }

    #[test]
    fn xxh64_vectors() {
        assert_eq!(xxh64(b""), 0xEF46_DB37_51D8_E999);
        assert_eq!(xxh64(b"a"), 0xD24E_C4F1_A98C_6E5B);
        assert_eq!(xxh64(b"abc"), 0x44BC_2CF5_AD77_0999);
        let s: Vec<u8> = (0..1000u32).map(|i| (i * 7 + 3) as u8).collect();
        let mut x = Xxh64::new();
        for c in s.chunks(13) {
            x.update(c);
        }
        assert_eq!(x.finish(), xxh64(&s));
    }

    /// A single-segment frame of `content` bytes, no checksum.
    fn frame(content: u8, blocks: &[u8]) -> Vec<u8> {
        let mut f = MAGIC.to_le_bytes().to_vec();
        f.extend([0x20, content]);
        f.extend(blocks);
        f
    }

    /// A frame with a window of `1 << (10 + exponent)` bytes and no content size.
    fn windowed(exponent: u8, blocks: &[u8]) -> Vec<u8> {
        let mut f = MAGIC.to_le_bytes().to_vec();
        f.extend([0x00, exponent << 3]);
        f.extend(blocks);
        f
    }

    /// A block header: type 0 raw, 1 RLE, 2 compressed.
    fn bh(last: bool, ty: u32, size: usize) -> [u8; 3] {
        let h = ((size as u32) << 3 | ty << 1 | last as u32).to_le_bytes();
        [h[0], h[1], h[2]]
    }

    fn raw_block(last: bool, bytes: &[u8]) -> Vec<u8> {
        let mut b = bh(last, 0, bytes.len()).to_vec();
        b.extend(bytes);
        b
    }

    fn compressed_block(last: bool, body: &[u8]) -> Vec<u8> {
        let mut b = bh(last, 2, body.len()).to_vec();
        b.extend(body);
        b
    }

    /// A backward bitstream: what is put first is read last.
    #[derive(Default)]
    struct BitWriter(Vec<bool>);

    impl BitWriter {
        fn put(&mut self, value: u32, bits: u32) {
            self.0.extend((0..bits).map(|i| value >> i & 1 != 0));
        }

        /// The bytes, closed by the end mark.
        fn finish(mut self) -> Vec<u8> {
            self.0.push(true);
            let byte = |c: &[bool]| c.iter().rev().fold(0, |a, &b| a << 1 | b as u8);
            self.0.chunks(8).map(byte).collect()
        }
    }

    /// The body of a compressed block: raw literals, then sequences that all use the
    /// literal length, offset and match length codes `codes`, each with its own extra
    /// bits in that order. A table of one code takes no state bits.
    fn seq_body(lits: &[u8], codes: [u8; 3], extras: &[[u32; 3]]) -> Vec<u8> {
        let mut c = match lits.len() {
            n @ 0..32 => vec![(n as u8) << 3],
            n => ((n as u16) << 4 | 4).to_le_bytes().to_vec(),
        };
        c.extend(lits);
        c.extend([extras.len() as u8, 0b01_01_01_00]);
        c.extend(codes);
        let [ll, of, ml] = codes.map(usize::from);
        let mut w = BitWriter::default();
        for &[l, o, m] in extras.iter().rev() {
            w.put(l, LL_BITS[ll] as u32);
            w.put(m, ML_BITS[ml] as u32);
            w.put(o, of as u32);
        }
        c.extend(w.finish());
        c
    }

    fn pattern(n: usize) -> Vec<u8> {
        (0..n).map(|i| (i % 251) as u8).collect()
    }

    #[test]
    fn empty_raw_rle_skippable() {
        // An empty frame: one empty raw block.
        assert_eq!(all(&frame(0, &bh(true, 0, 0)), None).unwrap(), b"");
        assert_eq!(all(&[], None).unwrap(), b"");
        let mut b = raw_block(false, b"abc");
        b.extend(bh(true, 1, 5));
        b.push(b'z');
        let mut f = vec![0x50, 0x2A, 0x4D, 0x18, 2, 0, 0, 0, 9, 9];
        f.extend(frame(8, &b));
        f.extend([0x5F, 0x2A, 0x4D, 0x18, 0, 0, 0, 0]);
        f.extend(frame(0, &bh(true, 0, 0)));
        assert_eq!(all(&f, None).unwrap(), b"abczzzzz");
        // The declared size must match, the block type must exist, the input must be whole.
        assert_eq!(all(&frame(7, &b), None), Err(Error::Corrupt));
        assert_eq!(all(&frame(9, &b), None), Err(Error::Corrupt));
        assert_eq!(all(&frame(0, &bh(true, 3, 0)), None), Err(Error::Corrupt));
        assert_eq!(all(&f[..f.len() - 1], None), Err(Error::Corrupt));
        assert_eq!(all(&f[..9], None), Err(Error::Corrupt));
        // A compressed block of no literals and no sequences, the count in one byte or
        // two. Nothing may follow the count.
        for (body, ok) in [
            (&[0, 0][..], true),
            (&[0, 0x80, 0], true),
            (&[0, 0x80, 0, 0], false),
        ] {
            let f = windowed(0, &compressed_block(true, body));
            assert_eq!(all(&f, None).is_ok(), ok);
        }
        assert!(all(&windowed(0, &compressed_block(true, &[0, 0, 0])), None).is_err());
        // An empty single segment has no room for a block that is not empty.
        assert!(all(&frame(0, &compressed_block(true, &[0, 0])), None).is_err());
    }

    #[test]
    fn headers() {
        let f = frame(3, &[]);
        let info = FrameInfo {
            content_size: Some(3),
            window_size: 3,
            dict_id: 0,
            checksum: false,
        };
        assert_eq!(frame_info(&f), Ok(info));
        assert_eq!(content_size(&f), Ok(Some(3)));
        // Every field at its longest: a window, a 4-byte dictionary id, 8 bytes of size.
        let mut f = MAGIC.to_le_bytes().to_vec();
        f.extend([0xC7, 0x51, 4, 3, 2, 1, 8, 7, 6, 5, 4, 3, 2, 1]);
        assert_eq!(f.len(), HEADER_MAX);
        let info = FrameInfo {
            content_size: Some(0x0102_0304_0506_0708),
            window_size: (1 << 20) + (1 << 17),
            dict_id: 0x0102_0304,
            checksum: true,
        };
        assert_eq!(frame_info(&f), Ok(info));
        assert_eq!(frame_info(&f[..HEADER_MAX - 1]), Err(Error::Corrupt));
        // Two bytes of size count from 256.
        let mut f = MAGIC.to_le_bytes().to_vec();
        f.extend([0x40, 0x00, 1, 0]);
        assert_eq!(content_size(&f), Ok(Some(257)));
        assert_eq!(content_size(&windowed(0, &[])), Ok(None));
        assert_eq!(frame_info(&windowed(0, &[])).unwrap().window_size, 1024);
        // A reserved bit, another magic, a window past the limit.
        let mut f = frame(0, &bh(true, 0, 0));
        f[4] |= 0x08;
        assert_eq!(all(&f, None), Err(Error::Corrupt));
        assert_eq!(frame_info(&[1, 2, 3, 4, 5]), Err(Error::Corrupt));
        assert_eq!(windowed(21, &[])[5], 0xA8);
        assert_eq!(frame_info(&windowed(21, &[])).unwrap().window_size, 1 << 31);
        assert_eq!(frame_info(&windowed(22, &[])), Err(Error::WindowTooLarge));
        // A skippable frame holds no content, and is no frame to describe.
        let skip = [0x5A, 0x2A, 0x4D, 0x18, 1, 0, 0, 0, 0];
        assert_eq!(content_size(&skip), Ok(Some(0)));
        assert_eq!(content_size(&skip[..7]), Err(Error::Corrupt));
        assert_eq!(frame_info(&skip), Err(Error::Corrupt));
        // The reader refuses a window above its limit before it allocates.
        let f = windowed(18, &bh(true, 0, 0));
        #[cfg(feature = "std")]
        {
            let mut r = Reader::new(&f[..], 1 << 27);
            let e = r.read(&mut [0; 8]).unwrap_err();
            assert_eq!(e.kind(), io::ErrorKind::InvalidData);
            assert_eq!(e.to_string(), Error::WindowTooLarge.to_string());
            assert!(r.into_state().size() < State::new().size() + (8 << 10));
        }
        let mut d = Decoder::new();
        assert_eq!(d.decode_to_vec(&f, 10), Ok(vec![]));
        assert_eq!(
            d.decode_to_vec(&windowed(22, &bh(true, 0, 0)), 10),
            Err(Error::WindowTooLarge)
        );
    }

    #[test]
    fn block_size_follows_the_window() {
        let p = pattern(1025);
        let f = windowed(0, &raw_block(true, &p[..1024]));
        assert_eq!(all(&f, None).unwrap(), &p[..1024]);
        assert_eq!(
            all(&windowed(0, &raw_block(true, &p)), None),
            Err(Error::Corrupt)
        );
        assert_eq!(all(&windowed(1, &raw_block(true, &p)), None).unwrap(), p);
        let mut rle = bh(true, 1, 1025).to_vec();
        rle.push(1);
        assert_eq!(all(&windowed(0, &rle), None), Err(Error::Corrupt));
        // A compressed block may not regenerate more either: 1020 literals and a match
        // of 5 bytes after the first 16 of them.
        let body = seq_body(&p[..1020], [16, 0, 2], &[[0, 0, 0]]);
        let f = windowed(0, &compressed_block(true, &body));
        assert_eq!(all(&f, None), Err(Error::Corrupt));
        assert_eq!(
            all(&windowed(1, &compressed_block(true, &body)), None)
                .unwrap()
                .len(),
            1025
        );
    }

    #[test]
    fn huffman_direct_weights() {
        // Weights 2 and 1 for bytes 0 and 1, and the implied 1 for byte 2: codes 1, 00, 01.
        let symbols = [0u8, 1, 2, 0, 0, 1, 0, 2, 0, 0, 2, 2, 1];
        let literals = |tree: &[u8]| {
            let mut w = BitWriter::default();
            for s in symbols.iter().rev() {
                let (code, bits) = [(1, 1), (0, 2), (1, 2)][*s as usize];
                w.put(code, bits);
            }
            let mut section = tree.to_vec();
            section.extend(w.finish());
            // One stream: 10 bits each of regenerated and compressed size.
            let h = 2 | (symbols.len() as u32) << 4 | (section.len() as u32) << 14;
            let mut body = h.to_le_bytes()[..3].to_vec();
            body.extend(section);
            // No sequences.
            body.push(0);
            frame(symbols.len() as u8, &compressed_block(true, &body))
        };
        assert_eq!(all(&literals(&[129, 0x21]), None).unwrap(), symbols);
        // No code of the longest length: the tree is not the one its weights declare.
        assert_eq!(all(&literals(&[128, 0x20]), None), Err(Error::Corrupt));
        // A stream that is not consumed exactly.
        let mut f = literals(&[129, 0x21]);
        let n = f.len();
        f[n - 2] <<= 1;
        assert_eq!(all(&f, None), Err(Error::Corrupt));
    }

    #[test]
    fn four_stream_refill_boundaries() {
        // Canonical code 0 has eleven zero bits. Each subsequent code is 1 with
        // enough leading zeroes to give widths 11, 10, ..., 1.
        let tree = [138, 0x11, 0x23, 0x45, 0x67, 0x89, 0xA0];
        let (mut portable, mut packed) = (HufTab::EMPTY, HufTab::EMPTY);
        assert_eq!(read_huf::<1>(&tree, &mut portable), Some(tree.len()));
        assert_eq!(read_huf::<0>(&tree, &mut packed), Some(tree.len()));

        fn encode(symbols: &[u8]) -> Vec<u8> {
            let width = |s: u8| 11.min(12 - s as usize);
            let bits: usize = symbols.iter().map(|&s| width(s)).sum();
            let mut bytes = vec![0; bits / 8 + 1];
            let mut pos = 0;
            for &s in symbols.iter().rev() {
                bytes[pos / 8] |= u8::from(s != 0) << (pos & 7);
                pos += width(s);
            }
            bytes[pos / 8] |= 1 << (pos & 7);
            bytes
        }

        for seg in [5, 6, 44, 45, 46, 89, 90, 91, 135] {
            for short_by in 0..4 {
                let raw: Vec<u8> = (0..4 * seg - short_by)
                    .map(|i| if i / seg == 0 { 0 } else { (i % 12) as u8 })
                    .collect();
                let mut streams: Vec<_> = raw.chunks(seg).map(encode).collect();
                for extra in [false, true] {
                    if extra {
                        // A whole byte still unread after the second stream's last symbol.
                        streams[1].insert(0, 0);
                    }
                    let mut src = Vec::new();
                    for s in &streams[..3] {
                        src.extend((s.len() as u16).to_le_bytes());
                    }
                    for s in &streams {
                        src.extend(s);
                    }
                    let mut a = vec![0xA5; raw.len()];
                    let mut b = a.clone();
                    assert_eq!(
                        huf4::<false>(&portable, &src, &mut a),
                        (!extra).then_some(())
                    );
                    assert_eq!(huf4::<true>(&packed, &src, &mut b), (!extra).then_some(()));
                    if !extra {
                        assert_eq!(a, raw);
                        assert_eq!(b, raw);
                    }
                }
            }
        }
    }

    #[test]
    fn sequence_refill_positions() {
        fn check<const SHIFT: bool>(src: &[u8]) {
            for used in 1..64 {
                let mut fast = Fast::<SHIFT>::window(src, src.last_chunk().unwrap(), used);
                let mut slow = Slow {
                    src,
                    left: (src.len() * 8) as isize - used as isize,
                };
                fast.refill().unwrap();
                assert_eq!(fast.unread(), slow.left);
                for n in [0, 31, 16, 9] {
                    assert_eq!(fast.read(n, (1 << n) - 1), slow.read(n, 0));
                    fast.advance(n);
                }
                assert_eq!(fast.unread(), slow.left);
            }
        }
        let src = pattern(32);
        check::<false>(&src);
        check::<true>(&src);
    }

    #[test]
    fn offset_table_width() {
        let mut core = Core::new(&Kernels::<1>::PORTABLE);
        for (header, bits) in [
            (&[1, 0x10, 31][..], 31), // Single symbol.
            (&[1, 0x30], 31),         // Reuse it.
            (&[1, 0], 28),            // Predefined.
            // Described table with counts 16, 0, 16.
            (&[1, 0x20, 0x10, 0x83, 0x0F], 2),
            (&[1, 0x30], 2),
        ] {
            assert_eq!(core.seq_tables(header), Some((1, header.len())));
            assert_eq!(core.t.cur.max_offset_bits, bits);
        }
    }

    #[test]
    fn repeat_offsets() {
        let p = pattern(20);
        let then = |body: &[u8]| {
            let mut b = raw_block(false, &p);
            b.extend(compressed_block(true, body));
            all(&windowed(0, &b), None)
        };
        // Offset code 0 after literals is the last offset, 1 at the start of a frame.
        let mut want = p.clone();
        want.extend(b"xxxx");
        assert_eq!(
            then(&seq_body(b"x", [1, 0, 0], &[[0, 0, 0]])).unwrap(),
            want
        );
        // Without literals the codes shift: code 0 is the second offset, 4.
        let mut want = p.clone();
        want.extend(&p[16..19]);
        assert_eq!(then(&seq_body(b"", [0, 0, 0], &[[0, 0, 0]])).unwrap(), want);
        // And the last code is the first offset minus one, which is no offset here.
        assert_eq!(
            then(&seq_body(b"", [0, 1, 0], &[[0, 1, 0]])),
            Err(Error::Corrupt)
        );
        // The third offset is 8. Once used it is the first, and the second is 1.
        let mut want = p.clone();
        want.extend(b"y");
        want.extend(&p[13..16]);
        want.extend(b"yyyy");
        let body = seq_body(b"yy", [1, 1, 0], &[[0, 1, 0], [0, 0, 0]]);
        assert_eq!(then(&body).unwrap(), want);
        // An offset that reaches before the frame.
        let body = seq_body(b"", [0, 0, 0], &[[0, 0, 0]]);
        assert_eq!(
            all(&windowed(0, &compressed_block(true, &body)), None),
            Err(Error::Corrupt)
        );
    }

    #[test]
    fn matches_across_copy_chunks() {
        let history = pattern(97);
        let literals = b"trailing literals";
        for off in [1u32, 15, 16, 17, 31, 32, 33, 63, 64, 65] {
            let of = (off + 3).ilog2();
            for ml in [15, 16, 17, 31, 32, 33, 63, 64, 65, 97] {
                let code = ML_BASE.iter().rposition(|&base| base <= ml).unwrap();
                let extra = [0, off + 3 - (1 << of), ml - ML_BASE[code]];
                let body = seq_body(literals, [0, of as u8, code as u8], &[extra]);
                let mut blocks = raw_block(false, &history);
                blocks.extend(compressed_block(true, &body));

                let mut want = history.clone();
                for _ in 0..ml {
                    want.push(want[want.len() - off as usize]);
                }
                want.extend(literals);
                assert_eq!(all(&windowed(0, &blocks), None).unwrap(), want);
            }
        }
    }

    #[test]
    fn matches_stay_in_the_window() {
        // 1100 bytes, then 2 literals and a match of 8 bytes: code 10 is an offset of
        // 1021 plus 10 extra bits. The window is 1024 bytes.
        let p = pattern(1100);
        let with = |extra: u32| {
            let mut b = raw_block(false, &p[..600]);
            b.extend(raw_block(false, &p[600..]));
            b.extend(compressed_block(
                true,
                &seq_body(b"xy", [2, 10, 5], &[[0, extra, 0]]),
            ));
            b
        };
        let mut want = p.clone();
        want.extend(b"xy");
        want.extend(&p[78..86]);
        assert_eq!(all(&windowed(0, &with(3)), None).unwrap(), want);
        // One byte further is inside the frame, and outside the window.
        assert_eq!(all(&windowed(0, &with(4)), None), Err(Error::Corrupt));
        assert_eq!(all(&windowed(0, &with(9)), None), Err(Error::Corrupt));
        // Under a window of 2 KiB it is a match like any other.
        let mut want = p.clone();
        want.extend(b"xy");
        want.extend(&p[72..80]);
        assert_eq!(all(&windowed(1, &with(9)), None).unwrap(), want);
    }

    #[test]
    fn repeat_offset_after_leaving_the_dictionary_window() {
        let dict = pattern(1030);
        let repeat = |extra| {
            let mut blocks = compressed_block(false, &seq_body(b"", [0, 10, 0], &[[0, extra, 0]]));
            blocks.extend(raw_block(false, &pattern(1024)));
            // This block can only reuse the offset saved by the dictionary match.
            let body = seq_body(b"x and trailing literals", [1, 0, 0], &[[0, 0, 0]]);
            blocks.extend(compressed_block(true, &body));
            all(&windowed(0, &blocks), Some(&dict))
        };
        assert!(repeat(3).is_ok()); // 1024 bytes back
        assert_eq!(repeat(4), Err(Error::Corrupt)); // 1025 bytes back
    }

    #[test]
    fn dictionary_reach() {
        let dict = pattern(64);
        let p: Vec<u8> = pattern(1100).iter().map(|b| !b).collect();
        // At the start of a frame, 12 back from position 2 is 10 bytes into the dictionary.
        let body = seq_body(b"ab", [2, 3, 5], &[[0, 7, 0]]);
        let f = windowed(0, &compressed_block(true, &body));
        let mut want = b"ab".to_vec();
        want.extend(&dict[54..62]);
        assert_eq!(all(&f, Some(&dict)).unwrap(), want);
        assert_eq!(all(&f, None), Err(Error::Corrupt));
        // The match may run from the dictionary into the frame.
        let body = seq_body(b"ab", [2, 3, 5], &[[0, 0, 0]]);
        let f = windowed(0, &compressed_block(true, &body));
        assert_eq!(
            all(&f, Some(&dict)).unwrap(),
            [b"ab", &dict[61..], b"ab", &dict[61..]].concat()
        );
        // Until the frame holds a window, it may reach further back than the window.
        let reach = |size: usize, extra: u32| {
            let mut b = raw_block(false, &p[..size / 2]);
            b.extend(raw_block(false, &p[size / 2..size]));
            b.extend(compressed_block(
                true,
                &seq_body(b"ab", [2, 10, 5], &[[0, extra, 0]]),
            ));
            all(&windowed(0, &b), Some(&dict))
        };
        let mut want = p[..1000].to_vec();
        want.extend(b"ab");
        want.extend(&dict[24..32]);
        assert_eq!(reach(1000, 21).unwrap(), want);
        // Then no more: 1112 back from position 1102.
        assert_eq!(reach(1100, 91), Err(Error::Corrupt));
        // Nor before the dictionary.
        assert_eq!(reach(1000, 50), Err(Error::Corrupt));
    }

    /// Skewed letters and short copies, from a seed.
    fn letters(seed: u32, len: usize) -> Vec<u8> {
        let mut x = seed;
        let mut v = Vec::new();
        while v.len() < len {
            x = x.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            let r = (x >> 8) as usize;
            if v.len() > 40 && r.is_multiple_of(4) {
                let d = 1 + (r >> 2) % v.len().min(300);
                for _ in 0..3 + (r >> 12) % 12 {
                    v.push(v[v.len() - d]);
                }
            } else {
                v.push(b'a' + ((r >> 2) % 16).min((r >> 6) % 16) as u8);
            }
        }
        v.truncate(len);
        v
    }

    fn hex(s: &str) -> Vec<u8> {
        let digit = |c: u8| (c as char).to_digit(16).unwrap() as u8;
        let pair = |c: &[u8]| digit(c[0]) << 4 | digit(c[1]);
        s.as_bytes().chunks(2).map(pair).collect()
    }

    // Frames written by the reference encoder, zstd 1.5.7, with the kinds of their blocks:
    // the literals section, the number of sequences and the modes of the three tables.
    /// letters(1, 1500) at level 3, with a checksum: [huf4(fse) seq=124 fse/fse/fse]
    const TEXT: &str = "\
        28b52ffd64dc04ad0f00c6da3810b0256dcd122229b9726792198661f4043200330035003e22d785ceb40cebb946\
        da3d2ed030ec9cf74e13aa5a78ac682cd52316d3b846ca2e41d79e651b0ccaafbe004ff9a70c8a0454370df8aa93\
        b4a1470cb061bd4676126a10239fdb01a89c5de006fe1b4610ff7d7c16695dd23025a94a38abb48cca6e168b1617\
        5854042754844708c0734198ceb8eed787682699bc14745c780832eaa46c35543a3ed104621bbb9e0534b0093b82\
        91842aa2673ca59327c3b66449009647f3656be5bef8cca8112906d5b3e056042563c64198e88eac6ee13f63238e\
        3f4123b6fad0c21b0f367ca8012da44e094d52c8b01d2002431042e9011020856a6866dd9f19408f4cc48936fe38\
        5ec0b1e60e202c66b5124c606f210e6bedecd68d66385429d23c1a4fac6e98c3d46046fed121664fe6f8c5272b45\
        cbcf4adb3120ebba9a39b04053ab6a3ba0024ac957d448dcb3973bfbcc8870c269ed19032c4b6693f1f52b62d162\
        fdfe22604c9130b4eb65d3b93973d6613307da5556c6f8f04a5f7094f84e48dc4b1c3808fc806453425f90bedbb8\
        1129614c745b2b69e21bf55f3dfe60f5fdbcc5ee00c1581b5b160183302fb9466284c0f9171aa1f3715abc318f67\
        bdb70586afa4630b18256f0ff01580094c2c7dc07746381560c9e1231821c08a18acbf00b09a9e11b0053272b2c6\
        96456ca802383ee06c\
    ";
    /// letters(2, 700) at level 19: [huf4(fse) seq=47 pre/fse/fse]
    const BEST: &str = "\
        28b52ffd60bc0145080076d0240fc0a50dad9b2412d99b76620000382f20001f002000a2865147fed45b66119728\
        47c90b4ae6af82a1f15055fa720889c85932ea22147c95d01464ce33674f186d4cdec8ca6980e48868aa7536272a\
        b5fe0a7aac01e6bbcc500cfc5832535a9c027b39c89aa4030dda9e37e9093100d09089291a141dbd18a0b965d8b8\
        6393d478f405690a775c02b66eb3e35d52d488253d052f282044a010643e20c42121a111d9181f9940381b7a7fed\
        22819879c8ac5b0ffb95d1c45125b086e4cdf0c2791581b1d94bf2e40eb844bbfc5948f7ce235c997a6c029cca5d\
        0eff7880c5597ecf9436959567030e0e17df589a00243e2061b5c52062f21ab0a39991ae7991373024519501\
    ";
    /// letters(12, 1600) at level 19, flushed every 300 bytes:
    /// [huf1(fse) seq=18 pre/pre/pre] [treeless1 seq=48 pre/fse/fse] [treeless1 seq=59
    /// fse/rep/rep] raw(0)
    const BLOCKS: &str = "\
        28b52ffd0068cc030032c7110ed0e744444488944926c900002e0265182e9970d1b11f2da4e6d9126ab4d326004f\
        0de784d05d395e45c582a032a2210c97ccc06b1277c35765efca5580140be6bb6837259e26120068c3b2540340a1\
        1b0c0b653b850a0689790ab7dd502ea041c628c7bada705406aa825c81179883b418933466193c0600c34a14c60a\
        8340a1820267b7b30a4c208a16aca2ae3beb32005a36679949aff68516b097e01bf82253fd03220996c5070ae165\
        34c956a2247d0f6abcee9682ce7012c256441a46b24f1791000a6cd38122effb15302810104208c3f82004198888\
        441d200470a554a55154044a36313985c901ad84df486bef4257f6a17771834348ec6820f97ebf05b86cd8380ef0\
        2698581bea75a80383ff9820d752111060995c882365407bcd6284d1abe720f4b032bea3f7241ce2bbd6803c4829\
        158ccc3ae3da6143fd209c0600338b1537513b591213044d1e56b65a494dd8fcf95455004b31fca1904bc19c6018\
        d493d91f4fd656499c0c0ef23054a10a5e75a9e78ee6dd312b89ca0106002d1a47da591ca4d41b295828cb3cc85d\
        2314167c56fb2a74fc0c3bbc904c0d6d920c073a612627d1ca60b9d5a406b86f21dea9ad187255008606b03f9fe3\
        2781841f622f256ae790f78e50e56d9cb73c6b22aea7cc8de0f43ab90b3f6adca865bfa35a9b77b31d7358c6abbb\
        33400959a314086a84f3667d5303635535c03ea5e1b35cf4c63ec9196a4b00cb28737160bbe63103010000\
    ";
    /// 700 z, letters(4, 80), 300 q, at level 3: [raw seq=5 pre/pre/pre]
    const RUNS: &str = "\
        28b52ffd6038035d020084037a7a63676564626b616668626b61696163626a686768656b62646467636f61646261\
        67656563656564656665686765616362636263666b710500283895764ad0e2cc9ac2caad0ab401\
    ";
    /// dict[100..400], letters(6, 200), dict[300..600] with dict = letters(5, 600) as raw content, at level 3:
    /// [huf1(fse) seq=17 pre/pre/pre]
    const DICT: &str = "\
        28b52ffd6020024d030022c50d0fc0a50da01149a12d6967e2aaaa3a3dc245b3db6bc7561a7ce76f50010184787d\
        33271957604565323c63ca0d8941d4f419a8618c1c7f1100292345f19741f286a82f0f772c0ce2411530b05427ae\
        eabedc324a0009d9dde4b0b30d14f44d92d653eed50504\
    ";

    #[test]
    fn reference_frames() {
        let text = letters(1, 1500);
        assert_eq!(all(&hex(TEXT), None).unwrap(), text);
        let mut bad = hex(TEXT);
        *bad.last_mut().unwrap() ^= 1;
        assert_eq!(all(&bad, None), Err(Error::Checksum));
        assert_eq!(all(&hex(BEST), None).unwrap(), letters(2, 700));
        let blocks = hex(BLOCKS);
        assert_eq!(content_size(&blocks), Ok(None));
        assert_eq!(all(&blocks, None).unwrap(), letters(12, 1600));
        let runs = [vec![b'z'; 700], letters(4, 80), vec![b'q'; 300]].concat();
        assert_eq!(all(&hex(RUNS), None).unwrap(), runs);
        let dict = letters(5, 600);
        let want = [&dict[100..400], &letters(6, 200), &dict[300..600]].concat();
        assert_eq!(all(&hex(DICT), Some(&dict)).unwrap(), want);
        assert_eq!(all(&hex(DICT), None), Err(Error::Corrupt));
        // Every frame, cut anywhere or with any one bit flipped: an error or other
        // bytes, and the reader agrees with the slice decoder.
        let mut d = Decoder::new();
        d.set_dictionary(&dict).unwrap();
        #[cfg(feature = "std")]
        let mut state = {
            let mut d = Decoder::new();
            d.set_dictionary(&dict).unwrap();
            State::with_decoder(d)
        };
        let mut out = vec![0u8; 1 << 16];
        let mut both = |m: &[u8]| {
            let r = d.decode(m, &mut out).map(|n| &out[..n]).ok();
            #[cfg(feature = "std")]
            {
                let mut v = Vec::new();
                let mut reader = Reader::with_state(m, 1 << 27, core::mem::take(&mut state));
                let s = reader.read_to_end(&mut v);
                state = reader.into_state();
                assert_eq!(s.is_ok().then_some(&v[..]), r);
            }
            r.is_some()
        };
        for f in [TEXT, BEST, BLOCKS, RUNS, DICT] {
            let f = hex(f);
            assert!(both(&f));
            for cut in 1..f.len() {
                assert!(!both(&f[..cut]));
            }
            for bit in 0..f.len() * 8 {
                let mut m = f.clone();
                m[bit / 8] ^= 1 << (bit % 8);
                both(&m);
            }
        }
    }

    #[test]
    #[cfg(feature = "std")]
    fn reader_keeps_what_it_decodes() {
        // 64 MiB of one byte in 2 KiB of input, under a window of 128 KiB.
        let mut blocks = Vec::new();
        for i in 0..512 {
            blocks.extend(bh(i == 511, 1, BLOCK_MAX));
            blocks.push(5);
        }
        let f = windowed(7, &blocks);
        let mut r = Reader::new(&f[..], 1 << 27);
        let mut buf = vec![0u8; 1 << 20];
        let mut total = 0;
        loop {
            match r.read(&mut buf).unwrap() {
                0 => break,
                n => {
                    assert!(buf[..n].iter().all(|&b| b == 5));
                    total += n;
                }
            }
        }
        assert_eq!(total, 64 << 20);
        let state = r.into_state();
        assert!(state.size() < 600 << 10, "{} bytes", state.size());
        // A bounded vector refuses it once the bound is passed.
        let mut d = state.into_decoder();
        assert_eq!(d.decode_to_vec(&f, 1 << 20), Err(Error::OutputTooSmall));
        assert_eq!(d.decode(&f, &mut buf), Err(Error::OutputTooSmall));
        // A declared size above the bound is refused at the header.
        let mut f = MAGIC.to_le_bytes().to_vec();
        f.push(0xE0);
        f.extend((1u64 << 40).to_le_bytes());
        assert_eq!(d.decode_to_vec(&f, 1 << 30), Err(Error::OutputTooSmall));
        assert_eq!(d.decode(&f, &mut buf), Err(Error::OutputTooSmall));
    }
}
