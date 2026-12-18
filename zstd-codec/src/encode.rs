//! Zstandard encoder (RFC 8878), written from the format description.
//!
//! `Writer` encodes a stream of any length, [`Encoder::compress`] a slice. Both write
//! one frame, with a checksum of its content if asked.
//! [`Encoder::compress_with_dictionary`] writes the frame of a slice that starts from an
//! [`EncoderDictionary`], and [`train`] makes a dictionary from samples.
//!
//! ## Determinism
//!
//! A frame depends only on the input bytes, the [`Level`], the pledged size, whether a
//! checksum was asked and the dictionary if there is one: not on how the input was cut
//! into writes, on a reused [`Encoder`], on the CPU or the loops chosen for it
//! (`Encoder::new_x86_64_v3`), the pointer width or the byte order. Blocks are cut
//! at most 128 KiB apart. Without a dictionary, [`Level::Better`] and higher
//! levels may split earlier based on the next 128 KiB.
//! [`Level::Strong`] also ends a block at each 4 MiB job boundary.
//! Match validity depends on distance and byte equality, independent of buffer
//! contents outside the window. Each frame starts with fresh table state. Costs
//! use integer arithmetic. `tests/encode.rs` pins hashes of sample frames.
//!
//! ## Frames
//!
//! The window is 512 KiB at [`Level::Fast`], 128 MiB at [`Level::Strong`] and
//! [`Level::Max`], and 2 MiB elsewhere. Offsets stay below the level's window.
//! A pledged frame that fits the window uses a single segment. An unpledged
//! one-block frame declares the smallest window that fits it. Blocks of repeated
//! bytes use run-length encoding when shorter. Other blocks stay raw if
//! compression saves no space.
//!
//! A frame with a dictionary declares its size and the identifier of the dictionary.
//! Its matches reach the content of the dictionary until it has written a window, and
//! its first blocks may keep the tables of the dictionary: on inputs of a few KiB, most
//! of the gain. The levels then search one table of the frame and one of the
//! dictionary, or two of each above [`Level::Fast`], and differ by how far they look
//! for a better match.
//!
//! ## Memory
//!
//! An [`Encoder`] grows with its frames, to about 0.8 MiB at [`Level::Fast`],
//! 1.0 MiB at [`Level::FastDecode`], 1.4 MiB at [`Level::Better`], 3.3 MiB at
//! [`Level::Best`], 22 MiB at [`Level::Strong`] and 290 MiB at [`Level::Max`].
//! This covers match tables and one block of sequences, literals and output.
//! The full [`Level::Max`] tree takes 256 MiB. Known lengths up to 16 MiB use a
//! smaller tree, though a reused encoder keeps its allocation. Dictionary frames
//! at [`Level::Best`] use up to 1 MiB more for separate tables. A `Writer` also
//! buffers up to two windows and a block of input, or the pledged size if smaller.
//! Serial encoding reuses these buffers without allocating once they fit.

use alloc::{boxed::Box, vec::Vec};
#[cfg(feature = "std")]
use std::io::{self, Write};

mod dict;
mod far;
mod jobs;
mod opt;
mod train;

pub use dict::EncoderDictionary;
pub use train::{TrainError, train};

use super::{
    BLOCK_MAX, DEFAULT_LOG, HEADER_MAX, LIMITS, LL_BASE, LL_BITS, LL_DEFAULT, MAGIC, ML_BASE,
    ML_BITS, ML_DEFAULT, OF_DEFAULT, Xxh64,
};

/// A frame of no content, as written for an empty input whatever was pledged.
const EMPTY: [u8; 9] = [0x28, 0xB5, 0x2F, 0xFD, 0x20, 0x00, 0x01, 0x00, 0x00];

/// Compression effort.
///
/// Matches outside this crate need a wildcard arm so new levels can be added
/// without breaking callers.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum Level {
    /// Frames that decode fast. Uses raw literals, eight-byte hashes, six-byte repeat
    /// matches, small sequence tables and a 2 MiB window. The frames are larger than
    /// at [`Level::Fast`] and decode in about two thirds of the time.
    FastDecode,
    /// One hash table, greedy matching, a 512 KiB window.
    #[default]
    Fast,
    /// Two hash tables with a one-byte lookahead, a 2 MiB window.
    Better,
    /// Rows of the last 16 positions per hash, a two-byte lookahead and a 2 MiB
    /// window. Each position checks the repeat offsets and up to 16 row entries, 8 once
    /// a match is held. A frame of one block searches whole rows.
    Best,
    /// Uses the row search of [`Level::Best`] within 8 MiB, three-byte repeat
    /// matches and sampled long-distance matches within a 128 MiB window.
    /// Encodes 4 MiB jobs and retains about 22 MiB.
    /// With `std`, `Encoder::compress_parallel` can distribute jobs across threads.
    Strong,
    /// Searches a binary tree over the last 32 MiB, repeat offsets and sampled
    /// long-distance matches within a 128 MiB window. Prices paths through matches
    /// of at least three bytes using earlier symbol counts. The slowest level, with the
    /// largest encoder (about 290 MiB at full size).
    Max,
}

struct Params {
    window_log: u32,
    /// Entries of the first table, or rows of [`ROW`] entries at [`Level::Best`].
    short_log: u32,
    /// Zero without a second table.
    long_log: u32,
}

// Packed entries store the low 24 bits of each position. That suffices to
// distinguish all distances within these windows.
const _: () = assert!(Level::Fast.params().window_log < 24);
const _: () = assert!(Level::Better.params().window_log < 24);
const _: () = assert!(Level::Best.params().window_log < 24);

impl Level {
    const fn params(self) -> Params {
        match self {
            Level::Fast => Params {
                window_log: 19,
                short_log: 15,
                long_log: 0,
            },
            Level::Better => Params {
                window_log: 21,
                short_log: 16,
                long_log: 17,
            },
            Level::Best => Params {
                window_log: 21,
                short_log: 15,
                long_log: 0,
            },
            Level::FastDecode => Params {
                window_log: 21,
                short_log: LIGHT_TABLE_LOG,
                long_log: 0,
            },
            Level::Strong => Params {
                window_log: far::WINDOW_LOG,
                short_log: 16,
                long_log: 0,
            },
            Level::Max => Params {
                window_log: far::WINDOW_LOG,
                short_log: 0,
                long_log: 0,
            },
        }
    }
}

// ---------------------------------------------------------------- bits

#[inline(always)]
fn rd32(b: &[u8], i: usize) -> u32 {
    match b[i..i + 4].try_into() {
        Ok(c) => u32::from_le_bytes(c),
        Err(_) => 0,
    }
}

#[inline(always)]
fn rd64(b: &[u8], i: usize) -> u64 {
    match b[i..i + 8].try_into() {
        Ok(c) => u64::from_le_bytes(c),
        Err(_) => 0,
    }
}

#[inline(always)]
fn highbit(v: u32) -> u32 {
    31 - (v | 1).leading_zeros()
}

/// Smallest `n` with `v <= 1 << n`.
fn ceil_log2(v: u64) -> u32 {
    64 - v.saturating_sub(1).leading_zeros()
}

/// Length of the common prefix of `buf[a..]` and `buf[b..]`, for `a < b`.
#[inline(always)]
fn common(buf: &[u8], a: usize, b: usize) -> usize {
    let (Some(x), Some(y)) = (buf.get(a..), buf.get(b..)) else {
        return 0;
    };
    // `y` is the shorter.
    let (xc, _) = x.as_chunks::<8>();
    let (yc, tail) = y.as_chunks::<8>();
    for (i, (p, q)) in xc.iter().zip(yc).enumerate() {
        let d = u64::from_le_bytes(*p) ^ u64::from_le_bytes(*q);
        if d != 0 {
            return 8 * i + (d.trailing_zeros() >> 3) as usize;
        }
    }
    let n = 8 * yc.len();
    n + x
        .get(n..)
        .unwrap_or(&[])
        .iter()
        .zip(tail)
        .take_while(|(p, q)| p == q)
        .count()
}

/// Packs bits from the low end into a slice. A stream that does not fit is dropped and
/// reported when it is finished.
pub(crate) struct Sink<'a> {
    /// What is not written yet.
    rest: &'a mut [u8],
    len: usize,
    acc: u64,
    bits: u32,
    full: bool,
}

impl<'a> Sink<'a> {
    pub(crate) fn new(buf: &'a mut [u8]) -> Self {
        Sink {
            len: buf.len(),
            rest: buf,
            acc: 0,
            bits: 0,
            full: false,
        }
    }

    /// Adds the `n` bits of `v`. At most 63 bits may be pending, 7 after a flush.
    #[inline(always)]
    pub(crate) fn add(&mut self, v: u64, n: u32) {
        debug_assert!(self.bits + n < 64 && v >> n == 0);
        self.acc |= v << (self.bits & 63);
        self.bits += n;
    }

    /// Writes the whole bytes pending.
    #[inline(always)]
    pub(crate) fn flush(&mut self) {
        let rest = core::mem::take(&mut self.rest);
        match rest.first_chunk_mut::<8>() {
            Some(d) => {
                *d = self.acc.to_le_bytes();
                // Seven bytes at most, of the eight there are.
                self.rest = &mut rest[(self.bits >> 3) as usize & 7..];
                self.acc >>= self.bits & 56;
                self.bits &= 7;
            }
            None => {
                self.full = true;
                self.acc = 0;
                self.bits = 0;
            }
        }
    }

    /// Ends the stream, with the bit that marks the end of one read backward if `mark`.
    /// Returns its length in bytes.
    pub(crate) fn finish(mut self, mark: bool) -> Option<usize> {
        self.flush();
        if mark {
            self.add(1, 1);
        }
        self.flush();
        (!self.full).then_some(self.len - self.rest.len() + usize::from(self.bits > 0))
    }
}

// ---------------------------------------------------------------- codes

/// Pack the symbol, bit count and extra value of each small length into one lookup.
const fn lengths<const N: usize, const M: usize>(
    base: &[u32; M],
    bits: &[u8; M],
    bias: u32,
) -> [u32; N] {
    let mut tab = [0; N];
    let mut code = 0;
    let mut i = 0;
    while i < N {
        let v = i as u32 + bias;
        while code + 1 < M && base[code + 1] <= v {
            code += 1;
        }
        tab[i] = code as u32 | (bits[code] as u32) << 8 | (v - base[code]) << 16;
        i += 1;
    }
    tab
}

const LL_FIELDS: [u32; 64] = lengths(&LL_BASE, &LL_BITS, 0);
const ML_FIELDS: [u32; 128] = lengths(&ML_BASE, &ML_BITS, 3);

#[inline(always)]
fn length_fields(v: u32, table: &[u32], bias: u32) -> u32 {
    if let Some(&e) = table.get(v as usize) {
        e
    } else {
        let bits = highbit(v);
        (bits + bias) | bits << 8 | (v ^ (1 << bits)) << 16
    }
}

/// `log2(p)` in 1/256 bit for `p` in `1..=512`.
const LOG2: [u16; 513] = {
    let mut t = [0u16; 513];
    let mut p = 1usize;
    while p <= 512 {
        let hb = 31 - (p as u32).leading_zeros();
        let mut m = (p as u64) << (16 - hb);
        let mut frac = 0u32;
        let mut i = 0;
        while i < 8 {
            m = (m * m) >> 16;
            frac <<= 1;
            if m >= 1 << 17 {
                frac |= 1;
                m >>= 1;
            }
            i += 1;
        }
        t[p] = ((hb << 8) | frac) as u16;
        p += 1;
    }
    t
};

/// Cost of a symbol a table does not hold.
const MISSING: u16 = u16::MAX;

// ---------------------------------------------------------------- FSE

#[derive(Clone, Copy, Default)]
struct SymEnc {
    /// `(maxbits << 16) - thresh`: a state sheds `maxbits` bits, or one less below
    /// `thresh`, which is the high half of its sum with this.
    delta: u32,
    /// Added to the reduced state to index `next`.
    base: i16,
    /// The state that sheds the most bits: where a stream starts.
    first: u16,
}

/// The `n` low bits.
const LOW: [u32; 16] = {
    let mut t = [0; 16];
    let mut n = 0;
    while n < 16 {
        t[n] = (1 << n) - 1;
        n += 1;
    }
    t
};

/// An encoding table: for a state and a symbol, the bits to write and the state after.
#[derive(Clone)]
pub(crate) struct FseEnc {
    log: u32,
    sym: [SymEnc; 64],
    /// States, table size included, by symbol then rank.
    next: [u16; 512],
    /// Bits per symbol in 1/256, or [`MISSING`].
    cost: [u16; 53],
}

impl FseEnc {
    pub(crate) const fn new() -> Self {
        FseEnc {
            log: 0,
            sym: [SymEnc {
                delta: 0,
                base: 0,
                first: 0,
            }; 64],
            next: [0; 512],
            cost: [MISSING; 53],
        }
    }

    /// Builds the table of `counts`, which sum to `1 << log` with -1 counting as one,
    /// laid out as the decoder lays out its own.
    pub(crate) fn build(&mut self, counts: &[i16], log: u32) {
        let size = 1usize << log;
        self.log = log;
        let mut cells = [0u8; 512];
        let mut high = size;
        for (s, &c) in counts.iter().enumerate() {
            if c == -1 && high > 0 {
                high -= 1;
                cells[high] = s as u8;
            }
        }
        let step = (size >> 1) + (size >> 3) + 3;
        if high == size {
            // No cell is skipped: the symbols are laid out in order, eight cells at a
            // time, then moved to where the walk takes each.
            let mut run = [0u8; 512 + 8];
            let mut at = 0usize;
            for (s, &c) in counts.iter().enumerate() {
                let c = usize::from(c.unsigned_abs());
                for i in (0..c).step_by(8) {
                    if let Some(to) = run.get_mut(at + i..at + i + 8) {
                        to.copy_from_slice(&[s as u8; 8]);
                    }
                }
                at += c;
            }
            let mut pos = 0usize;
            for &s in &run[..size] {
                cells[pos & 511] = s;
                pos = (pos + step) & (size - 1);
            }
        } else {
            let mut pos = 0usize;
            for (s, &c) in counts.iter().enumerate() {
                for _ in 0..c.max(0) {
                    cells[pos] = s as u8;
                    // Counts that sum to the size end every walk below `high`.
                    for _ in 0..size {
                        pos = (pos + step) & (size - 1);
                        if pos < high {
                            break;
                        }
                    }
                }
            }
        }
        self.cost = [MISSING; 53];
        let mut rank = [0u16; 53];
        let mut cum = 0u32;
        for (s, &c) in counts.iter().enumerate() {
            let c = u32::from(c.unsigned_abs());
            if c == 0 || c as usize > size {
                continue;
            }
            let maxbits = log - highbit(c);
            self.sym[s] = SymEnc {
                // Wraps for a symbol at full probability, of a dictionary: `step` adds
                // it back, wrapping, to states of `size..2 * size` for zero bits.
                delta: (maxbits << 16).wrapping_sub(c << maxbits),
                base: (cum as i32 - c as i32) as i16,
                first: 0,
            };
            rank[s] = c as u16;
            self.cost[s] = ((log << 8) - u32::from(LOG2[c as usize])) as u16;
            cum += c;
        }
        for (x, &s) in cells[..size].iter().enumerate() {
            let s = s as usize;
            let at = (i32::from(self.sym[s].base) + i32::from(rank[s])) as usize & 511;
            self.next[at] = (x + size) as u16;
            rank[s] += 1;
        }
        for (s, &c) in counts.iter().enumerate() {
            if c != 0 {
                let e = &mut self.sym[s];
                e.first =
                    self.next[(i32::from(e.base) + i32::from(c.unsigned_abs())) as usize & 511];
            }
        }
    }

    /// Returns whether the table encodes `s`. Call [`FseEnc::build`] or
    /// [`FseEnc::single`] on a fresh [`FseEnc::new`] table. [`FseEnc::single`]
    /// leaves other symbols' entries intact.
    pub(crate) fn has(&self, s: usize) -> bool {
        if self.log == 0 {
            self.sym.get(s).is_some_and(|e| e.delta == u32::MAX)
        } else {
            self.cost.get(s).is_some_and(|&c| c != MISSING)
        }
    }

    /// The table of the lone symbol `s`, whose states take no bits.
    pub(crate) fn single(&mut self, s: usize) {
        self.log = 0;
        self.sym[s] = SymEnc {
            delta: u32::MAX,
            base: -1,
            first: 1,
        };
        self.next[0] = 1;
    }

    #[inline(always)]
    pub(crate) fn start(&self, s: usize) -> u32 {
        u32::from(self.sym[s].first)
    }

    /// Moves `st` to the state of `s` that leads back to it. Returns the bits to write
    /// and their count.
    #[inline(always)]
    pub(crate) fn step(&self, st: &mut u32, s: usize) -> (u64, u32) {
        self.step_bits::<false>(st, s)
    }

    #[inline(always)]
    fn step_bits<const V3: bool>(&self, st: &mut u32, s: usize) -> (u64, u32) {
        let e = &self.sym[s];
        let nb = st.wrapping_add(e.delta) >> 16 & 15;
        let bits = u64::from(
            *st & if V3 {
                (1u32 << nb) - 1
            } else {
                LOW[nb as usize]
            },
        );
        *st = u32::from(self.next[((*st >> nb) as i32 + i32::from(e.base)) as usize & 511]);
        (bits, nb)
    }

    /// Writes the state a decoder starts from.
    #[inline(always)]
    pub(crate) fn end(&self, st: u32, sink: &mut Sink) {
        sink.add(u64::from(st) - (1 << self.log), self.log);
    }

    /// Bits to code `hist` in 1/256, or `None` if the table lacks one of its symbols.
    fn cost(&self, hist: &[u32]) -> Option<u64> {
        let mut sum = 0u64;
        for (&n, &c) in hist.iter().zip(&self.cost) {
            if n != 0 {
                if c == MISSING {
                    return None;
                }
                sum += u64::from(n) * u64::from(c);
            }
        }
        Some(sum)
    }
}

/// Scales `hist`, of sum `total` over at least two symbols and at most `1 << log`, to
/// counts that sum to `1 << log` and keep every symbol present.
fn normalize(hist: &[u32], total: u32, log: u32, out: &mut [i16]) {
    let size = 1i64 << log;
    let mut sum = 0i64;
    // The largest count, and the first of those.
    let (mut top, mut first) = (0i64, 0usize);
    if total >> (31 - log) == 0 && total != 0 {
        // One division for all: the product by the inverse rounded down is the
        // quotient or one less.
        let inverse = u64::MAX / u64::from(total);
        for (i, (o, &h)) in out.iter_mut().zip(hist).enumerate() {
            let x = (h << log) + total / 2;
            let q = ((u128::from(x) * u128::from(inverse)) >> 64) as u32;
            let q = q + u32::from(x - q * total >= total);
            let p = i64::from(q.max(u32::from(h != 0)));
            *o = p as i16;
            sum += p;
            first = if p > top { i } else { first };
            top = top.max(p);
        }
        // The rounding error goes to the largest count, where it costs least: all of
        // it, unless that takes more than half of the count.
        let d = size - sum;
        if d > 0 || (d < 0 && -d <= (top / 2).max(1)) {
            out[first] = (top + d) as i16;
            return;
        }
    } else {
        for (o, &h) in out.iter_mut().zip(hist) {
            let p = if h == 0 {
                0
            } else {
                (((u64::from(h) << log) + u64::from(total / 2)) / u64::from(total)).max(1) as i64
            };
            *o = p as i16;
            sum += p;
        }
    }
    // The rounding error goes to the largest counts, where it costs least.
    let mut guard = 0;
    while sum != size && guard < 1024 {
        guard += 1;
        let Some((i, &p)) = out
            .iter()
            .enumerate()
            .max_by_key(|&(i, &p)| (p, usize::MAX - i))
        else {
            return;
        };
        let p = i64::from(p);
        let d = if sum < size {
            size - sum
        } else {
            -(sum - size).min((p / 2).max(1))
        };
        out[i] = (p + d) as i16;
        sum += d;
    }
}

/// Writes the description of a table without less-than-one counts. Returns its length.
fn write_ncount(counts: &[i16], log: u32, out: &mut [u8]) -> Option<usize> {
    let mut sink = Sink::new(out);
    sink.add(u64::from(log - 5), 4);
    let mut remaining = 1i32 << log;
    let mut s = 0usize;
    while remaining > 0 {
        let p = i32::from(*counts.get(s)?);
        s += 1;
        let v = p + 1;
        let bits = 32 - ((remaining + 1) as u32).leading_zeros();
        let lower = (1i32 << (bits - 1)) - 1;
        let threshold = (1i32 << bits) - 1 - (remaining + 1);
        if v < threshold {
            sink.add(v as u64, bits - 1);
        } else if v > lower {
            sink.add((v + threshold) as u64, bits);
        } else {
            sink.add(v as u64, bits);
        }
        remaining -= p;
        if p == 0 {
            let mut zeros = 0u64;
            while counts.get(s) == Some(&0) {
                zeros += 1;
                s += 1;
            }
            sink.flush();
            while zeros >= 3 {
                sink.add(3, 2);
                zeros -= 3;
                sink.flush();
            }
            sink.add(zeros, 2);
        }
        sink.flush();
    }
    sink.finish(false)
}

// ---------------------------------------------------------------- Huffman

/// Longest code, and the width of the decoder's lookup.
const HUF_MAX: u32 = 11;

struct HufEnc {
    /// Code in the low half, its length above. Zero for a symbol without a code.
    tab: [u32; 256],
    /// The tree description.
    desc: [u8; 144],
    desc_len: usize,
    weights: FseEnc,
}

impl HufEnc {
    fn new() -> Self {
        HufEnc {
            tab: [0; 256],
            desc: [0; 144],
            desc_len: 0,
            weights: FseEnc::new(),
        }
    }

    /// Bits to code `hist`, or `None` if a symbol has no code.
    fn bits(&self, hist: &[u32; 256]) -> Option<u64> {
        let mut sum = 0u64;
        for (&n, &e) in hist.iter().zip(&self.tab) {
            if n != 0 {
                if e == 0 {
                    return None;
                }
                sum += u64::from(n) * u64::from(e >> 16);
            }
        }
        Some(sum)
    }

    /// Builds codes of at most [`HUF_MAX`] bits for `hist`, of a block, which holds at
    /// least two symbols, and their description. `None` if the description cannot be
    /// written.
    fn build(&mut self, hist: &[u32; 256]) -> Option<()> {
        // Leaves rarest first, then by symbol: a count, below 2^24, above its symbol.
        let mut leaves = [0u32; 256];
        let (mut m, mut all) = (0usize, 0u32);
        for (s, &n) in hist.iter().enumerate() {
            leaves[m] = n << 8 | s as u32;
            m += usize::from(n != 0);
            all |= n;
        }
        if m < 2 || all >> 24 != 0 {
            return None;
        }
        if m > RADIX_MIN && all >> 16 == 0 {
            // Two passes over the bytes of the counts keep the order of the symbols.
            let mut half = [0u32; 256];
            radix_pass(&leaves[..m], &mut half, 8, 256);
            radix_pass(&half[..m], &mut leaves, 16, (all >> 8) as usize + 1);
        } else {
            leaves[..m].sort_unstable();
        }
        let leaves = &leaves[..m];
        // Nodes are made in ascending order of weight, as the leaves are: the two
        // lightest are at the heads of the two runs. A run that is over, or a node not
        // yet made, weighs more than any.
        let mut light = [u32::MAX; 257];
        let mut heavy = [u32::MAX; 256];
        // The node above each leaf, then above each node: the last made is the root.
        let mut above = [0u8; 512];
        for (w, l) in light.iter_mut().zip(leaves.iter()) {
            *w = l >> 8;
        }
        let (mut leaf, mut node) = (0usize, 0usize);
        for made in 0..m - 1 {
            let mut sum = 0;
            for _ in 0..2 {
                let (l, n) = (light[leaf & 255 | leaf & 256], heavy[node & 255]);
                let first = l <= n;
                let pick = if first { leaf } else { 256 + node };
                sum += if first { l } else { n };
                above[pick & 511] = made as u8;
                leaf += usize::from(first);
                node += usize::from(!first);
            }
            heavy[made] = sum;
        }
        let mut deep = [0u8; 256];
        for i in (0..m - 2).rev() {
            deep[i] = deep[usize::from(above[256 + i])] + 1;
        }
        let mut depth = [0u8; 256];
        for (d, &up) in depth[..m].iter_mut().zip(&above) {
            *d = deep[usize::from(up)] + 1;
        }
        // Too long codes are cut, then others lengthened until the code is a prefix
        // code again, then shortened while room is left.
        let lens = &mut depth[..m];
        let mut over = -(1i64 << HUF_MAX);
        for l in lens.iter_mut() {
            *l = (*l).min(HUF_MAX as u8);
            over += 1 << (HUF_MAX - u32::from(*l));
        }
        while over > 0 {
            let (mut pick, mut best) = (None, 0u8);
            for (i, &l) in lens.iter().enumerate() {
                if l < HUF_MAX as u8 && l > best {
                    best = l;
                    pick = Some(i);
                }
            }
            lens[pick?] += 1;
            over -= 1 << (HUF_MAX - 1 - u32::from(best));
        }
        let mut room = -over;
        while room > 0 {
            let before = room;
            for l in lens.iter_mut().rev() {
                let gain = 1i64 << (HUF_MAX - u32::from(*l));
                if *l > 1 && gain <= room {
                    *l -= 1;
                    room -= gain;
                }
            }
            if room == before {
                return None;
            }
        }
        let mut len = [0u8; 256];
        for (l, &leaf) in lens.iter().zip(leaves.iter()) {
            len[leaf as usize & 255] = *l;
        }
        self.canonical(&len)
    }

    /// Approximate the ideal prefix lengths, then spend free code space on the
    /// symbols that save the most bits per slot. The exact builder handles
    /// distributions that cannot fill the last slots with one adjustment each.
    fn build_fast(&mut self, hist: &[u32; 256], n: u32) -> Option<()> {
        let log = highbit(n);
        let mut len = [0u8; 256];
        let mut heads = [256u16; 64];
        let mut next = [256u16; 256];
        let mut used = 0u32;
        for (s, &f) in hist.iter().enumerate() {
            if f == 0 {
                continue;
            }
            let l = log - highbit(f);
            let l = (l + u32::from((f << l) < n)).clamp(1, HUF_MAX);
            len[s] = l as u8;
            used += 1 << (HUF_MAX - l);
            let score = ((f << l) >> log.saturating_sub(4)).min(63) as usize;
            next[s] = heads[score];
            heads[score] = s as u16;
        }
        let Some(mut room) = (1u32 << HUF_MAX).checked_sub(used) else {
            return self.build(hist);
        };
        for mut s in heads.into_iter().rev() {
            while let Some(l) = len.get_mut(usize::from(s)) {
                let w = 1 << (HUF_MAX - u32::from(*l));
                if w <= room && *l > 1 {
                    room -= w;
                    *l -= 1;
                }
                s = next[usize::from(s)];
            }
        }
        if room != 0 {
            return self.build(hist);
        }
        self.canonical(&len)
    }

    /// Assigns codes from the lengths and describes their weights.
    fn canonical(&mut self, len: &[u8; 256]) -> Option<()> {
        let (weights, last) = huf_codes(len, &mut self.tab);
        // The last weight is implied.
        self.describe(&weights[..last])
    }

    fn describe(&mut self, weights: &[u8]) -> Option<()> {
        let n = weights.len();
        let direct = if n <= 128 {
            1 + n.div_ceil(2)
        } else {
            usize::MAX
        };
        if let Some(c) = self.compress_weights(weights)
            && c + 1 < direct
        {
            self.desc[0] = c as u8;
            self.desc_len = c + 1;
            return Some(());
        }
        if direct == usize::MAX {
            return None;
        }
        self.desc[..direct].fill(0);
        self.desc[0] = (127 + n) as u8;
        for (i, &w) in weights.iter().enumerate() {
            self.desc[1 + i / 2] |= w << (4 * (1 - i % 2));
        }
        self.desc_len = direct;
        Some(())
    }

    /// Writes `weights` after the first byte of the description, as two interleaved
    /// streams of one table. Returns the length, below 128.
    fn compress_weights(&mut self, weights: &[u8]) -> Option<usize> {
        let n = weights.len();
        let mut hist = [0u32; 13];
        for &w in weights {
            hist[w as usize] += 1;
        }
        // A decoder ends on a state that needs bits and has none left: a symbol of
        // probability one never needs any.
        if n < 3 || hist.iter().filter(|&&h| h != 0).count() < 2 {
            return None;
        }
        let log = if n >= 64 { 6 } else { 5 };
        let mut norm = [0i16; 13];
        normalize(&hist, n as u32, log, &mut norm);
        let body = self.desc.get_mut(1..136)?;
        let nc = write_ncount(&norm, log, body)?;
        let t = &mut self.weights;
        t.build(&norm, log);
        let mut sink = Sink::new(body.get_mut(nc..)?);
        let mut st = [0u32; 2];
        st[(n - 1) & 1] = t.start(weights[n - 1] as usize);
        st[(n - 2) & 1] = t.start(weights[n - 2] as usize);
        for (i, &w) in weights[..n - 2].iter().enumerate().rev() {
            let (bits, n) = t.step(&mut st[i & 1], w as usize);
            sink.add(bits, n);
            sink.flush();
        }
        t.end(st[1], &mut sink);
        t.end(st[0], &mut sink);
        let len = nc + sink.finish(true)?;
        (len < 128).then_some(len)
    }
}

/// The fewest leaves that are sorted by their bytes rather than by comparisons.
const RADIX_MIN: usize = 24;

/// Moves `from` to `to` in the order of the byte at `shift`, which is below `buckets`,
/// keeping the order of those that have it equal.
fn radix_pass(from: &[u32], to: &mut [u32; 256], shift: u32, buckets: usize) {
    // Two counts by turns: an increment does not wait for the one before it.
    let mut count = [[0u16; 256]; 2];
    let (pairs, last) = from.as_chunks::<2>();
    for &[a, b] in pairs {
        count[0][(a >> shift) as usize & 255] += 1;
        count[1][(b >> shift) as usize & 255] += 1;
    }
    for &a in last {
        count[0][(a >> shift) as usize & 255] += 1;
    }
    let mut at = [0u16; 256];
    let mut sum = 0u16;
    for ((a, c0), c1) in at.iter_mut().zip(&count[0]).zip(&count[1]).take(buckets) {
        *a = sum;
        sum += c0 + c1;
    }
    for &x in from {
        let b = (x >> shift) as usize & 255;
        to[usize::from(at[b]) & 255] = x;
        at[b] += 1;
    }
}

/// Sets in `tab` the codes of the lengths `len`, of [`HUF_MAX`] bits at most, which make
/// a prefix code. Returns the weights and the last symbol that has a code.
fn huf_codes(len: &[u8; 256], tab: &mut [u32; 256]) -> ([u8; 256], usize) {
    let longest = len.iter().copied().max().unwrap_or(0).min(HUF_MAX as u8);
    // Codes ascend from the longest, and by symbol within a length.
    let mut weights = [0u8; 256];
    let mut count = [[0u32; 16]; 4];
    let mut last = 0usize;
    // A symbol without a code counts as of weight zero: no test on what it is.
    for (s, (&l, w)) in len.iter().zip(&mut weights).enumerate() {
        let coded = l != 0 && l <= longest;
        *w = if coded { longest + 1 - l } else { 0 };
        count[s & 3][usize::from(*w) & 15] += 1;
        last = if coded { s } else { last };
    }
    let mut at = [0u32; 16];
    let mut total = 0u32;
    for w in 1..=longest as usize {
        at[w] = total;
        total += (count[0][w] + count[1][w] + count[2][w] + count[3][w]) << (w - 1);
    }
    for ((e, &w), &l) in tab.iter_mut().zip(&weights).zip(len) {
        let w = usize::from(w) & 15;
        let code = (at[w] << 1) >> w;
        *e = (code | u32::from(l) << 16) & 0u32.wrapping_sub(u32::from(w != 0));
        at[w] += (1 << w) >> 1;
    }
    (weights, last)
}

/// Writes one stream of `src`, last byte first. Returns its length.
pub(crate) fn huf_stream(tab: &[u32; 256], src: &[u8], out: &mut [u8]) -> Option<usize> {
    let mut sink = Sink::new(out);
    let (head, chunks) = src.as_rchunks::<5>();
    for c in chunks.iter().rev() {
        for &b in c.iter().rev() {
            let e = tab[b as usize];
            sink.add(u64::from(e & 0xFFFF), e >> 16);
        }
        sink.flush();
    }
    for &b in head.iter().rev() {
        let e = tab[b as usize];
        sink.add(u64::from(e & 0xFFFF), e >> 16);
    }
    sink.finish(true)
}

/// Writes the four streams of `src` one after the other, a quarter of `out` being enough
/// for each, and their lengths. `None` if one does not fit.
#[inline(always)]
pub(crate) fn huf_streams(tab: &[u32; 256], src: &[u8], out: &mut [u8]) -> Option<[usize; 4]> {
    let quarter = src.len().div_ceil(4);
    let room = out.len() / 4;
    let (s0, r) = src.split_at_checked(quarter)?;
    let (s1, r) = r.split_at_checked(quarter)?;
    let (s2, s3) = r.split_at_checked(quarter)?;
    let lens = {
        let (o0, r) = out.split_at_mut(room);
        let (o1, r) = r.split_at_mut(room);
        let (o2, o3) = r.split_at_mut(room);
        let mut sinks = [Sink::new(o0), Sink::new(o1), Sink::new(o2), Sink::new(o3)];
        let tails = [s0, s1, s2, s3].map(|s| s.as_rchunks::<5>());
        // The streams advance together: each waits on its own bits only.
        let together = tails.iter().map(|t| t.1.len()).min()?;
        for i in 0..together {
            for (sink, (_, chunks)) in sinks.iter_mut().zip(&tails) {
                let c = &chunks[chunks.len() - 1 - i];
                for &b in c.iter().rev() {
                    let e = tab[b as usize];
                    sink.add(u64::from(e & 0xFFFF), e >> 16);
                }
                sink.flush();
            }
        }
        for (sink, (head, chunks)) in sinks.iter_mut().zip(&tails) {
            for c in chunks[..chunks.len() - together].iter().rev() {
                for &b in c.iter().rev() {
                    let e = tab[b as usize];
                    sink.add(u64::from(e & 0xFFFF), e >> 16);
                }
                sink.flush();
            }
            for &b in head.iter().rev() {
                let e = tab[b as usize];
                sink.add(u64::from(e & 0xFFFF), e >> 16);
            }
        }
        let [a, b, c, d] = sinks;
        [
            a.finish(true)?,
            b.finish(true)?,
            c.finish(true)?,
            d.finish(true)?,
        ]
    };
    let mut pos = lens[0];
    for (i, &len) in lens.iter().enumerate().skip(1) {
        out.copy_within(i * room..i * room + len, pos);
        pos += len;
    }
    Some(lens)
}

fn histogram(src: &[u8]) -> [u32; 256] {
    let mut h = [[0u32; 256]; 4];
    let (chunks, tail) = src.as_chunks::<4>();
    for c in chunks {
        h[0][c[0] as usize] += 1;
        h[1][c[1] as usize] += 1;
        h[2][c[2] as usize] += 1;
        h[3][c[3] as usize] += 1;
    }
    for &b in tail {
        h[0][b as usize] += 1;
    }
    let mut out = [0u32; 256];
    for (i, o) in out.iter_mut().enumerate() {
        *o = h[0][i] + h[1][i] + h[2][i] + h[3][i];
    }
    out
}

/// Whether 512 bytes taken at four places of `src` are spread as evenly as noise is:
/// literals that a tree would not shorten, told without counting them all. Among 512
/// bytes drawn evenly, about 511 pairs are of equal bytes, and the squares of the counts
/// sum to 512 plus twice that.
fn noise(src: &[u8]) -> bool {
    const PART: usize = 128;
    if src.len() < 32 * PART {
        return false;
    }
    let step = (src.len() - PART) / 3;
    let mut count = [0u16; 256];
    for part in 0..4 {
        for &b in &src[part * step..][..PART] {
            count[b as usize] += 1;
        }
    }
    let squares: u32 = count.iter().map(|&n| u32::from(n) * u32::from(n)).sum();
    squares < 512 + 2 * 560
}

/// Estimated zero-order entropy in bits, using an eight-bit log mantissa.
fn literal_entropy(hist: &[u32; 256], n: u32) -> u64 {
    #[inline(always)]
    fn log(n: u32) -> u32 {
        let shift = highbit(n).saturating_sub(8);
        (shift << 8) + u32::from(LOG2[(n >> shift) as usize & 511])
    }
    let sum: u64 = hist.iter().map(|&f| u64::from(f) * u64::from(log(f))).sum();
    (u64::from(n) * u64::from(log(n))).saturating_sub(sum) >> 8
}

/// Header of raw (`kind` 0) or single-byte (`kind` 1) literals. Returns its length.
fn plain_literals_header(out: &mut [u8], kind: u32, n: usize) -> Option<usize> {
    let n = n as u32;
    let (v, len) = if n < 32 {
        (kind | n << 3, 1)
    } else if n < 4096 {
        (kind | 1 << 2 | n << 4, 2)
    } else {
        (kind | 3 << 2 | n << 4, 3)
    };
    out.get_mut(..len)?.copy_from_slice(&v.to_le_bytes()[..len]);
    Some(len)
}

fn raw_literals(lits: &[u8], out: &mut [u8]) -> Option<usize> {
    let h = plain_literals_header(out, 0, lits.len())?;
    out.get_mut(h..h + lits.len())?.copy_from_slice(lits);
    Some(h + lits.len())
}

// ---------------------------------------------------------------- blocks

/// Twelve bytes per match. Fast stores the codes and payload directly. The other
/// parsers leave the two lengths and offset here until the histogram pass;
/// FastDecode, the start in the block instead of the literal length, until its
/// matches are merged.
#[derive(Clone, Copy, Default)]
struct Seq {
    extra_lo: u32,
    extra_hi: u32,
    /// After preparation, literal length, offset and match length symbols and the extra-bit count.
    codes: [u8; 4],
}

impl Seq {
    #[inline(always)]
    fn lengths(ll: u32, ml: u32, of: u32) -> Self {
        Self {
            extra_lo: ll,
            extra_hi: ml,
            codes: of.to_le_bytes(),
        }
    }

    /// Literal length of a record not yet prepared.
    fn ll(self) -> u32 {
        self.extra_lo
    }

    /// Match length of a record not yet prepared.
    fn ml(self) -> u32 {
        self.extra_hi
    }

    /// Offset value of a record not yet prepared.
    fn of(self) -> u32 {
        u32::from_le_bytes(self.codes)
    }

    /// Literal length, offset and match length codes of a record not yet prepared.
    fn codes(self) -> [usize; 3] {
        let [l, o, m, _] = Self::make::<false>(self.ll(), self.ml(), self.of()).codes;
        [l, o, m].map(usize::from)
    }

    #[inline(always)]
    fn count(&self, hist: &mut SeqHist) {
        let [l, o, m, _] = self.codes;
        hist[0][usize::from(l)] += 1;
        hist[1][usize::from(o)] += 1;
        hist[2][usize::from(m)] += 1;
    }

    #[inline(always)]
    fn prepare<const V3: bool>(&mut self) {
        *self = Self::make::<V3>(self.extra_lo, self.extra_hi, u32::from_le_bytes(self.codes));
    }

    #[inline(always)]
    fn make<const V3: bool>(ll: u32, ml: u32, of: u32) -> Self {
        let o = highbit(of);
        let extra = u64::from(if V3 {
            of & ((1 << o) - 1)
        } else {
            of ^ (1 << o)
        });
        // Short lengths have no extra bits. Only the offset contributes to the payload.
        if ll < 16 && ml <= 34 {
            return Seq {
                extra_lo: extra as u32,
                extra_hi: 0,
                codes: [ll as u8, o as u8, (ml - 3) as u8, o as u8],
            };
        }
        let l = length_fields(ll, &LL_FIELDS, 19);
        let m = length_fields(ml - 3, &ML_FIELDS, 36);
        let (ln, mn) = (l >> 8 & 31, m >> 8 & 31);
        let bits = u64::from(l >> 16) | (u64::from(m >> 16) | extra << mn) << ln;
        Seq {
            extra_lo: bits as u32,
            extra_hi: (bits >> 32) as u32,
            codes: [l as u8, o as u8, m as u8, (ln + mn + o) as u8],
        }
    }

    #[inline(always)]
    fn write<const V3: bool>(self, fse: u64, nf: u32, sink: &mut Sink) {
        let bits = u32::from(self.codes[3]);
        let extra = u64::from(self.extra_lo) | u64::from(self.extra_hi) << 32;
        // On v3, decide whether to flush before the three state widths are ready.
        const MAX_STATE_BITS: u32 = LIMITS[0].0 + LIMITS[1].0 + LIMITS[2].0;
        let fits = if V3 {
            bits <= 56 - MAX_STATE_BITS
        } else {
            nf + bits <= 56
        };
        if fits {
            sink.add(fse | extra << nf, nf + bits);
        } else {
            sink.add(fse, nf);
            sink.flush();
            // With both lengths at least 32 KiB and an offset value of 2^26 or
            // more, a sequence can need 58 extra bits. A flush guarantees room for 56.
            if bits > 56 {
                sink.add(extra & 0xFFFF_FFFF, 32);
                sink.flush();
                sink.add(extra >> 32, bits - 32);
            } else {
                sink.add(extra, bits);
            }
        }
        sink.flush();
    }
}

const PREDEFINED: u8 = 0;
const SINGLE: u8 = 1;
const DESCRIBED: u8 = 2;
const REPEAT: u8 = 3;

type SeqHist = [[u32; 53]; 3];
#[derive(Clone, Copy, PartialEq, Eq)]
enum SeqStage {
    Lengths,
    Codes,
    Counted,
}

#[derive(Clone, Copy)]
struct TablePolicy {
    fee: u32,
    max_log: u32,
}

const RATIO_TABLES: TablePolicy = TablePolicy { fee: 0, max_log: 9 };

/// Tables a decoder holds after a block, and those of the block being written.
struct Entropy {
    hist: SeqHist,
    default: [FseEnc; 3],
    prev: [FseEnc; 3],
    prev_ok: [bool; 3],
    next: [FseEnc; 3],
    huf_prev: HufEnc,
    huf_ok: bool,
    huf_next: HufEnc,
    /// Whether the frame started from the tables of a dictionary, which small blocks
    /// then keep without costing others: fitted to few symbols, new tables would not
    /// pay for their description.
    lean: bool,
}

/// Literals of a block that keeps the tree of its dictionary unquestioned, at most.
const LEAN_LITERALS: usize = 1024;
/// Likewise, sequences and their tables.
const LEAN_SEQUENCES: usize = 512;

/// What a written block changes in the tables a decoder holds.
struct Commit {
    huf: bool,
    modes: Option<[u8; 3]>,
}

impl Entropy {
    fn new() -> Box<Self> {
        let mut e = Box::new(Entropy {
            hist: [[0; 53]; 3],
            default: [FseEnc::new(), FseEnc::new(), FseEnc::new()],
            prev: [FseEnc::new(), FseEnc::new(), FseEnc::new()],
            prev_ok: [false; 3],
            next: [FseEnc::new(), FseEnc::new(), FseEnc::new()],
            huf_prev: HufEnc::new(),
            huf_ok: false,
            huf_next: HufEnc::new(),
            lean: false,
        });
        e.default[0].build(&LL_DEFAULT, DEFAULT_LOG[0]);
        e.default[1].build(&OF_DEFAULT, DEFAULT_LOG[1]);
        e.default[2].build(&ML_DEFAULT, DEFAULT_LOG[2]);
        e
    }

    fn reset(&mut self) {
        self.prev_ok = [false; 3];
        self.huf_ok = false;
        self.lean = false;
    }

    fn commit(&mut self, c: &Commit) {
        if c.huf {
            core::mem::swap(&mut self.huf_prev, &mut self.huf_next);
            self.huf_ok = true;
        }
        if let Some(modes) = c.modes {
            for (f, &m) in modes.iter().enumerate() {
                match m {
                    DESCRIBED => {
                        core::mem::swap(&mut self.prev[f], &mut self.next[f]);
                        self.prev_ok[f] = true;
                    }
                    REPEAT => {}
                    _ => self.prev_ok[f] = false,
                }
            }
        }
    }

    /// Writes the literals section. Returns its length and whether it holds a new tree.
    fn literals(
        &mut self,
        lits: &[u8],
        out: &mut [u8],
        fast: bool,
        write_four: WriteHuf,
    ) -> Option<(usize, bool)> {
        let n = lits.len();
        if n < 8 {
            return Some((raw_literals(lits, out)?, false));
        }
        let hist = histogram(lits);
        if hist.iter().any(|&h| h as usize == n) {
            let h = plain_literals_header(out, 1, n)?;
            *out.get_mut(h)? = lits[0];
            return Some((h + 1, false));
        }
        let four = n > 1023;
        let header = if n <= 1023 {
            3
        } else if n <= 16383 {
            4
        } else {
            5
        };
        let repeat = if self.huf_ok {
            self.huf_prev.bits(&hist)
        } else {
            None
        };
        // Small blocks keep the tree of their dictionary unquestioned.
        let lean = self.lean && n <= LEAN_LITERALS && repeat.is_some();
        // A new description must repay its cost. Allow an eighth of a bit per
        // literal above the estimated entropy when deciding to reuse the tree.
        let reuse = if fast && !lean {
            let ideal = literal_entropy(&hist, n as u32);
            if ideal.div_ceil(8) as usize + (n >> 6) + header >= n {
                return Some((raw_literals(lits, out)?, false));
            }
            repeat.is_some_and(|bits| {
                bits <= ideal + (n as u64 >> 3) + 8 * self.huf_prev.desc_len as u64
            })
        } else {
            lean
        };
        let fresh = if reuse {
            None
        } else {
            (if fast {
                self.huf_next.build_fast(&hist, n as u32)
            } else {
                self.huf_next.build(&hist)
            })
            .and_then(|()| self.huf_next.bits(&hist))
            .map(|b| b + 8 * self.huf_next.desc_len as u64)
        };
        let new = match (repeat, fresh) {
            (Some(r), Some(f)) => f < r,
            (None, Some(_)) => true,
            (Some(_), None) => false,
            (None, None) => return Some((raw_literals(lits, out)?, false)),
        };
        let bits = if new { fresh } else { repeat }?;
        let estimate = header + bits.div_ceil(8) as usize + if four { 10 } else { 1 };
        // Raw literals decode faster: a tree must earn its place.
        if estimate + (n >> 6) + 2 >= n {
            return Some((raw_literals(lits, out)?, false));
        }
        let huf = if new { &self.huf_next } else { &self.huf_prev };
        let mut pos = header;
        if new {
            out.get_mut(pos..pos + huf.desc_len)?
                .copy_from_slice(&huf.desc[..huf.desc_len]);
            pos += huf.desc_len;
        }
        if four {
            let jump = pos;
            pos += 6;
            let lens = match write_four(&huf.tab, lits, out.get_mut(pos..)?) {
                Some(lens) => lens,
                None => {
                    // A stream outgrew its quarter: one at a time, each where it starts.
                    let mut lens = [0; 4];
                    let mut at = pos;
                    for (part, len) in lits.chunks(n.div_ceil(4)).zip(&mut lens) {
                        *len = huf_stream(&huf.tab, part, out.get_mut(at..)?)?;
                        at += *len;
                    }
                    lens
                }
            };
            for (i, &len) in lens[..3].iter().enumerate() {
                out.get_mut(jump + 2 * i..jump + 2 * i + 2)?
                    .copy_from_slice(&u16::try_from(len).ok()?.to_le_bytes());
            }
            pos += lens.iter().sum::<usize>();
        } else {
            pos += huf_stream(&huf.tab, lits, out.get_mut(pos..)?)?;
        }
        let size = pos - header;
        if pos >= n {
            return Some((raw_literals(lits, out)?, false));
        }
        let kind = if new { 2u64 } else { 3 };
        let (n, size) = (n as u64, size as u64);
        let v = match header {
            3 => kind | n << 4 | size << 14,
            4 => kind | 2 << 2 | n << 4 | size << 18,
            _ => kind | 3 << 2 | n << 4 | size << 22,
        };
        out.get_mut(..header)?
            .copy_from_slice(&v.to_le_bytes()[..header]);
        Some((pos, new))
    }

    /// Writes the sequences section. Returns its length and the mode of each table.
    #[inline(always)]
    fn sequences<const V3: bool>(
        &mut self,
        seqs: &mut [Seq],
        stage: SeqStage,
        policy: TablePolicy,
        out: &mut [u8],
    ) -> Option<(usize, Option<[u8; 3]>)> {
        let n = seqs.len();
        let mut pos = if n < 128 {
            *out.get_mut(0)? = n as u8;
            1
        } else if n < 0x7F00 {
            out.get_mut(..2)?
                .copy_from_slice(&[(n >> 8) as u8 + 0x80, n as u8]);
            2
        } else {
            let v = ((n - 0x7F00) as u16).to_le_bytes();
            out.get_mut(..3)?.copy_from_slice(&[0xFF, v[0], v[1]]);
            3
        };
        if n == 0 {
            return Some((pos, None));
        }
        if stage != SeqStage::Counted {
            self.hist = [[0; 53]; 3];
            for s in seqs.iter_mut() {
                if stage == SeqStage::Lengths {
                    s.prepare::<V3>();
                }
                s.count(&mut self.hist);
            }
        }
        let hist = &self.hist;
        let mut modes = [PREDEFINED; 3];
        let mut desc = [[0u8; 96]; 3];
        let mut desc_len = [0usize; 3];
        for f in 0..3 {
            let (max_log, codes) = LIMITS[f];
            let hist = &hist[f][..codes];
            let present = hist.iter().filter(|&&h| h != 0).count();
            let mut best = u64::MAX;
            if let Some(c) = self.default[f].cost(hist) {
                best = c;
            }
            if self.prev_ok[f]
                && let Some(c) = self.prev[f].cost(hist)
                && c < best
            {
                best = c;
                modes[f] = REPEAT;
            }
            if present == 1 {
                if 8 << 8 < best {
                    modes[f] = SINGLE;
                    let s = hist.iter().position(|&h| h != 0)?;
                    self.next[f].single(s);
                    desc[f][0] = s as u8;
                    desc_len[f] = 1;
                }
                continue;
            }
            if (best <= u64::from(policy.fee) << 11)
                || (self.lean && n <= LEAN_SEQUENCES && modes[f] == REPEAT)
            {
                continue;
            }
            let log = (highbit(n as u32 - 1).saturating_sub(1))
                .max(ceil_log2(present as u64))
                .clamp(5, max_log.min(policy.max_log));
            let mut norm = [0i16; 53];
            normalize(hist, n as u32, log, &mut norm[..codes]);
            let len = write_ncount(&norm[..codes], log, &mut desc[f])?;
            // Costed before it is built: most blocks keep another table.
            let mut cost = (len as u64 + u64::from(policy.fee)) << 11;
            for (&h, &p) in hist.iter().zip(&norm) {
                if h != 0 {
                    cost += u64::from(h)
                        * u64::from((log << 8) - u32::from(LOG2[p.max(1) as usize & 511]));
                }
            }
            if cost < best {
                modes[f] = DESCRIBED;
                desc_len[f] = len;
                self.next[f].build(&norm[..codes], log);
            }
        }
        *out.get_mut(pos)? = modes[0] << 6 | modes[1] << 4 | modes[2] << 2;
        pos += 1;
        for f in 0..3 {
            out.get_mut(pos..pos + desc_len[f])?
                .copy_from_slice(&desc[f][..desc_len[f]]);
            pos += desc_len[f];
        }
        let table = |f: usize| match modes[f] {
            PREDEFINED => &self.default[f],
            REPEAT => &self.prev[f],
            _ => &self.next[f],
        };
        let (llt, oft, mlt) = (table(0), table(1), table(2));
        let mut sink = Sink::new(out.get_mut(pos..)?);
        let (last, rest) = seqs.split_last()?;
        let [l, o, m, _] = last.codes;
        let [l, o, m] = [l, o, m].map(|c| c as usize & 63);
        let (mut ll, mut of, mut ml) = (llt.start(l), oft.start(o), mlt.start(m));
        last.write::<V3>(0, 0, &mut sink);
        for s in rest.iter().rev() {
            let [l, o, m, _] = s.codes;
            let [l, o, m] = [l, o, m].map(|c| c as usize & 63);
            let (ob, on) = oft.step_bits::<V3>(&mut of, o);
            let (mb, mn) = mlt.step_bits::<V3>(&mut ml, m);
            let (lb, ln) = llt.step_bits::<V3>(&mut ll, l);
            s.write::<V3>(ob | mb << on | lb << (on + mn), on + mn + ln, &mut sink);
        }
        mlt.end(ml, &mut sink);
        oft.end(of, &mut sink);
        llt.end(ll, &mut sink);
        pos += sink.finish(true)?;
        Some((pos, Some(modes)))
    }
}

// ---------------------------------------------------------------- matches

const HASH_MUL: u64 = 0x9E37_79B1_85EB_CA87;

/// Bits of a hash that index a table: one of fewer entries takes the low ones.
const SLOT_LOG: u32 = 20;
/// Bits of a hash kept in a table entry, under the position: a candidate whose tag
/// differs is not looked at.
const TAG_LOG: u32 = 8;

/// Hash of the low `bytes` bytes of `v`: a slot above a tag.
#[inline(always)]
fn hash(v: u64, bytes: u32) -> u32 {
    (v.wrapping_mul(HASH_MUL << (64 - 8 * bytes)) >> (64 - SLOT_LOG - TAG_LOG)) as u32
}

#[inline(always)]
fn slot(h: u32) -> usize {
    (h >> TAG_LOG) as usize
}

/// The table entry of stream position `pos`: its low 24 bits above the tag of `h`.
#[inline(always)]
fn entry(pos: u32, h: u32) -> u32 {
    pos << TAG_LOG | h & ((1 << TAG_LOG) - 1)
}

/// The candidate `old` gives for the four bytes `v` at `at`, whose own entry is `new`:
/// where it starts and how far back, if it is nearer than `window` and starts alike. An
/// entry never written, or written 16 MiB before, is a candidate like another: the bytes
/// decide.
#[inline(always)]
fn candidate(
    data: &[u8],
    at: usize,
    old: u32,
    new: u32,
    v: u32,
    window: usize,
) -> Option<(usize, usize)> {
    // Equal tags leave the wrapped position difference in the high bits.
    let delta = new.wrapping_sub(old);
    if delta & ((1 << TAG_LOG) - 1) != 0 {
        return None;
    }
    let d = (delta >> TAG_LOG) as usize;
    let m = at.wrapping_sub(d);
    (m < at && rd32(data, m) == v && d < window).then_some((m, d))
}

/// The offset value of `off` after `ll0` (no literals), and the repeats it leaves.
#[inline(always)]
fn offset_value(reps: &mut [u32; 3], off: u32, ll0: bool) -> u32 {
    let [a, b, c] = *reps;
    let (value, next) = if !ll0 {
        if off == a {
            (1, [a, b, c])
        } else if off == b {
            (2, [b, a, c])
        } else if off == c {
            (3, [c, a, b])
        } else {
            (off + 3, [off, a, b])
        }
    } else if off == b {
        (1, [b, a, c])
    } else if off == c {
        (2, [c, a, b])
    } else if off == a - 1 {
        (3, [off, a, b])
    } else {
        (off + 3, [off, a, b])
    };
    *reps = next;
    value
}

/// The sequences and literals of a block.
struct Parsed<'a> {
    hist: &'a mut SeqHist,
    seqs: &'a mut [Seq],
    nseqs: usize,
    lits: &'a mut [u8],
    nlits: usize,
    reps: [u32; 3],
}

impl Parsed<'_> {
    #[inline(always)]
    fn literals(&mut self, buf: &[u8], from: usize, to: usize) {
        let n = to - from;
        if n <= 16
            && let Some(s) = buf.get(from..).and_then(|b| b.first_chunk::<16>())
            && let Some(d) = self.lits.get_mut(self.nlits..)
            && let Some(d) = d.first_chunk_mut::<16>()
        {
            *d = *s;
        } else {
            self.lits[self.nlits..self.nlits + n].copy_from_slice(&buf[from..to]);
        }
        self.nlits += n;
    }

    /// Adds the literals `buf[anchor..at]` and a match of `len` bytes at offset `off`,
    /// which `repeat` tells to be the first repeat offset.
    #[inline(always)]
    fn seq(&mut self, buf: &[u8], anchor: usize, at: usize, len: usize, off: usize, repeat: bool) {
        if at != anchor {
            self.literals(buf, anchor, at);
        }
        let of = if repeat && at > anchor {
            1
        } else {
            offset_value(&mut self.reps, off as u32, at == anchor)
        };
        // The level's minimum match length bounds the number of sequences per block.
        self.seqs[self.nseqs] = Seq::lengths((at - anchor) as u32, len as u32, of);
        self.nseqs += 1;
    }
}

/// At 64 KiB the direct table holds 2^14 two-byte positions.
const SMALL_FAST_LOG: u32 = 14;

/// A short frame can index its input directly with two bytes per slot.
trait FastSlot: Copy {
    /// Distance between pairs of probes at the start of a literal run.
    const STEP: usize;
    fn hash(word: u64) -> u32;
    fn new(pos: u32, hash: u32) -> Self;
    fn distance<const DIRECT: bool>(
        self,
        data: &[u8],
        at: usize,
        new: Self,
        word: u32,
        window: usize,
    ) -> Option<usize>;
}

impl FastSlot for u32 {
    const STEP: usize = 3;

    #[inline(always)]
    fn hash(word: u64) -> u32 {
        hash(word, 7)
    }

    #[inline(always)]
    fn new(pos: u32, h: u32) -> Self {
        entry(pos, h)
    }

    #[inline(always)]
    fn distance<const DIRECT: bool>(
        self,
        data: &[u8],
        at: usize,
        new: Self,
        word: u32,
        window: usize,
    ) -> Option<usize> {
        if DIRECT {
            let from = (self >> TAG_LOG) as usize;
            let d = at.wrapping_sub(from);
            // The distance range excludes zero. Checking the source position
            // also gives the compiler the input bound for the four-byte load.
            (self as u8 == new as u8
                && d.wrapping_sub(1) < window - 1
                && from < at
                && rd32(data, from) == word)
                .then_some(d)
        } else {
            candidate(data, at, self, new, word, window).map(|(_, d)| d)
        }
    }
}

impl FastSlot for u16 {
    const STEP: usize = 2;

    #[inline(always)]
    fn hash(word: u64) -> u32 {
        // With less history, search adjacent pairs and hash a shorter prefix.
        // Shift the high hash bits into the slot index of the smaller table.
        hash(word, 6) >> (SLOT_LOG - SMALL_FAST_LOG)
    }

    #[inline(always)]
    fn new(pos: u32, _: u32) -> Self {
        pos as u16
    }

    #[inline(always)]
    fn distance<const DIRECT: bool>(
        self,
        data: &[u8],
        at: usize,
        _: Self,
        word: u32,
        _: usize,
    ) -> Option<usize> {
        let m = usize::from(self);
        (m < at && rd32(data, m) == word).then(|| at - m)
    }
}

/// Four leading bytes have matched, and at least twelve are available at `at`.
#[inline(always)]
fn match_len<const WIDE: bool>(data: &[u8], at: usize, off: usize) -> usize {
    if !WIDE {
        return 4 + common(data, at + 4 - off, at + 4);
    }
    let diff = rd64(data, at + 4) ^ rd64(data, at + 4 - off);
    if diff != 0 {
        return 4 + diff.trailing_zeros() as usize / 8;
    }
    let start = at + 12;
    let (a, _) = data[start - off..data.len() - off].as_chunks::<32>();
    let (b, _) = data[start..].as_chunks::<32>();
    for (i, (a, b)) in a.iter().zip(b).enumerate() {
        // The array comparison tests a full vector. Locate the differing byte only on a mismatch.
        if a != b {
            let (words, _) = a.as_chunks::<8>();
            let (other, _) = b.as_chunks::<8>();
            for (j, (x, y)) in words.iter().zip(other).enumerate() {
                let d = u64::from_le_bytes(*x) ^ u64::from_le_bytes(*y);
                if d != 0 {
                    return 12 + 32 * i + 8 * j + d.trailing_zeros() as usize / 8;
                }
            }
        }
    }
    let bytes = 32 * b.len();
    12 + bytes + common(data, start + bytes - off, start + bytes)
}

/// Extend a match towards the literal anchor and the beginning of the history.
#[inline(always)]
fn match_start(data: &[u8], anchor: usize, mut at: usize, off: usize) -> usize {
    if at - off >= 8 {
        let diff = rd64(data, at - 8) ^ rd64(data, at - off - 8);
        let back = ((diff.leading_zeros() >> 3) as usize).min(at - anchor);
        at -= back;
        if back < 8 {
            return at;
        }
    }
    while at > anchor && at > off && data[at - 1] == data[at - off - 1] {
        at -= 1;
    }
    at
}

/// Bytes scanned without a match before the scan skips one more byte per step.
const SKIP_LOG: u32 = 6;

/// Parses `buf[start..end]`, at stream position `base` plus its index, and returns where
/// the last match ends. Reads nothing past `end`, and nothing before `start` that is not
/// within `window` of the byte it is matched to.
///
/// Each step inserts two positions. A repeat at the third position takes priority over either hash hit.
#[inline(always)]
fn fast<S: FastSlot, const V3: bool>(
    buf: &[u8],
    start: usize,
    end: usize,
    base: u32,
    window: usize,
    table: &mut [S],
    p: &mut Parsed,
) -> usize {
    // Before the 24-bit table positions wrap, a slot indexes the input directly.
    if base == 0 && end <= 1 << 24 {
        fast_scan::<S, V3, true>(buf, start, end, base, window, table, p)
    } else {
        fast_scan::<S, V3, false>(buf, start, end, base, window, table, p)
    }
}

#[inline(always)]
fn fast_scan<S: FastSlot, const V3: bool, const DIRECT: bool>(
    buf: &[u8],
    start: usize,
    end: usize,
    base: u32,
    window: usize,
    table: &mut [S],
    p: &mut Parsed,
) -> usize {
    let data = &buf[..end];
    let mask = table.len().wrapping_sub(1);
    let mut anchor = start;
    let mut ip = start;
    let [mut rep, mut second, mut third] = p.reps.map(|r| r as usize);
    let Some(limit) = data.len().checked_sub(16) else {
        return anchor;
    };
    while ip <= limit {
        let v0 = rd64(data, ip);
        let v1 = v0 >> 8;
        let cur = base.wrapping_add(ip as u32);
        let (h0, h1) = (S::hash(v0), S::hash(v1));
        let (n0, n1) = (S::new(cur, h0), S::new(cur.wrapping_add(1), h1));
        let e0 = core::mem::replace(&mut table[slot(h0) & mask], n0);
        let e1 = core::mem::replace(&mut table[slot(h1) & mask], n1);
        let r = (ip + 2).wrapping_sub(rep);
        let (mut at, off, repeat);
        if r < ip + 2 && rd32(data, r) == (v0 >> 16) as u32 {
            (at, off, repeat) = (ip + 2, rep, true);
        } else if let Some(d) = e0.distance::<DIRECT>(data, ip, n0, v0 as u32, window) {
            (at, off, repeat) = (ip, d, false);
        } else if let Some(d) = e1.distance::<DIRECT>(data, ip + 1, n1, v1 as u32, window) {
            (at, off, repeat) = (ip + 1, d, false);
        } else {
            ip += S::STEP + ((ip - anchor) >> SKIP_LOG);
            continue;
        }
        let match_end = at + match_len::<V3>(data, at, off);
        if at != anchor {
            at = match_start(data, anchor, at, off);
            let ll = at - anchor;
            // The scan stops sixteen bytes before the end. The literal buffer has the same slack.
            if ll <= 16 {
                p.lits[p.nlits..p.nlits + 16].copy_from_slice(&data[anchor..anchor + 16]);
            } else {
                p.lits[p.nlits..p.nlits + ll].copy_from_slice(&data[anchor..at]);
            }
            p.nlits += ll;
        }
        let len = match_end - at;
        let of = if repeat && at > anchor {
            1
        } else {
            third = second;
            second = rep;
            rep = off;
            off as u32 + 3
        };
        p.seqs[p.nseqs] = Seq::make::<V3>((at - anchor) as u32, len as u32, of);
        p.nseqs += 1;
        ip = match_end;
        anchor = ip;
        if ip > limit {
            break;
        }
        for q in [at + 2, ip - 2] {
            let h = S::hash(rd64(data, q));
            table[slot(h) & mask] = S::new(base.wrapping_add(q as u32), h);
        }
        loop {
            let r = second;
            if ip > limit || r > ip || rd32(data, ip) != rd32(data, ip - r) {
                break;
            }
            let len = match_len::<V3>(data, ip, r);
            let h = S::hash(rd64(data, ip));
            table[slot(h) & mask] = S::new(base.wrapping_add(ip as u32), h);
            core::mem::swap(&mut rep, &mut second);
            p.seqs[p.nseqs] = Seq::make::<V3>(0, len as u32, 1);
            p.nseqs += 1;
            ip += len;
            anchor = ip;
        }
    }
    p.reps = [rep as u32, second as u32, third as u32];
    anchor
}

/// Minimum match length at a repeat offset. A hash candidate must match all eight bytes.
const LIGHT_REPEAT: usize = 6;
/// Each further 16 unmatched bytes add one position to the scan step.
const LIGHT_SKIP: u32 = 4;
const LIGHT_CAP: usize = 32;
/// A match is folded into the next one if that one covers all but fewer than this many
/// of its bytes when extended backwards: one sequence instead of two.
const LIGHT_MERGE: usize = 5;
/// Positions of the first table of [`Level::FastDecode`], at most.
const LIGHT_TABLE_LOG: u32 = 17;
/// A new sequence table must save this many bytes more than its description, and is
/// small: cheap to build for the decoder.
const LIGHT_TABLES: TablePolicy = TablePolicy {
    fee: 192,
    max_log: 7,
};

/// Ends the record of a match at `at..end`, `off` back, or folds the matches before it
/// into it when it starts where they end and extends backwards over all but a few of
/// their bytes. Records hold the start in the block, the length and the distance until
/// [`light`] finishes them.
#[allow(clippy::too_many_arguments)]
#[inline(always)]
fn light_record(
    p: &mut Parsed,
    data: &[u8],
    start: usize,
    anchor: usize,
    at: usize,
    end: usize,
    off: usize,
) {
    let mut at = at;
    if at == anchor {
        while p.nseqs != 0 {
            let prev = p.seqs[p.nseqs - 1];
            let earlier = start + prev.ll() as usize;
            // A long match is worth keeping, and bounds the work.
            if at - earlier > 32 {
                break;
            }
            let floor = if p.nseqs >= 2 {
                let s = p.seqs[p.nseqs - 2];
                start + s.ll() as usize + s.ml() as usize
            } else {
                start
            };
            let joined = match_start(data, floor, at, off);
            if joined >= earlier + LIGHT_MERGE {
                break;
            }
            p.nseqs -= 1;
            at = joined;
            if joined != floor {
                break;
            }
        }
    }
    p.seqs[p.nseqs] = Seq::lengths((at - start) as u32, (end - at) as u32, off as u32);
    p.nseqs += 1;
}

/// Parses `buf[start..end]` as [`fast`] does, for [`Level::FastDecode`]: two positions per
/// step and a repeat at the third. Merge overlapping matches, then gather the
/// literals and finalize the offset codes.
#[allow(clippy::too_many_arguments)]
#[inline(always)]
fn light<const V3: bool>(
    buf: &[u8],
    start: usize,
    end: usize,
    base: u32,
    window: usize,
    table: &mut [u32],
    p: &mut Parsed,
) -> usize {
    // Probe more densely on the first block and while the hash table is small.
    let small = table.len() < 1 << LIGHT_TABLE_LOG;
    let (step, cap, skip) = match (start, small) {
        (0, true) => (2, 8, LIGHT_SKIP + 2),
        (0, false) => (2, 24, LIGHT_SKIP),
        (_, true) => (2, 12, LIGHT_SKIP),
        (_, false) => (3, LIGHT_CAP, LIGHT_SKIP),
    };
    const REP_MASK: u64 = u64::MAX >> (8 * (8 - LIGHT_REPEAT));
    let data = &buf[..end];
    let Some(limit) = end.checked_sub(18) else {
        return start;
    };
    let mask = table.len() - 1;
    let shift = 64 - table.len().ilog2();
    let mut stamp = |at: usize, word: u64| {
        let hash = word.wrapping_mul(HASH_MUL);
        let tag = (hash >> 32) as u8;
        let new = (base.wrapping_add(at as u32) << 8) | u32::from(tag);
        let old = core::mem::replace(&mut table[(hash >> shift) as usize & mask], new);
        // Equal tags leave the distance modulo 16 MiB in the high bits.
        new.wrapping_sub(old)
    };
    let find = |at: usize, word: u64, delta: u32| {
        let off = (delta >> 8) as usize;
        if delta as u8 == 0
            && off.wrapping_sub(1) < at.min(window - 1)
            && rd64(data, at - off) == word
        {
            off
        } else {
            0
        }
    };
    let mut ip = start;
    let mut anchor = start;
    // Search hints only: merging changes the repeats a decoder sees, which the
    // records get once the block is parsed.
    let [mut rep, mut second, _] = p.reps.map(|r| r as usize);
    while ip <= limit {
        let v = rd64(data, ip);
        let w = rd64(data, ip + 1);
        let e = stamp(ip, v);
        let e1 = stamp(ip + 1, w);
        let r = (ip + 2).wrapping_sub(rep);
        let mut at = ip + 2;
        let mut off = rep;
        if r >= at || (rd64(data, r) ^ rd64(data, at)) & REP_MASK != 0 {
            off = find(ip, v, e);
            at = ip;
            if off == 0 {
                off = find(ip + 1, w, e1);
                at = ip + 1;
            }
            if off == 0 {
                ip += step + ((ip - anchor) >> skip).min(cap);
                continue;
            }
        }
        // match_len starts after four known bytes. A repeat matched six, a hash eight.
        let known = if at == ip + 2 { LIGHT_REPEAT - 4 } else { 4 };
        let match_end = at + known + match_len::<V3>(data, at + known, off);
        if at != anchor {
            at = match_start(data, anchor, at, off);
        }
        light_record(p, data, start, anchor, at, match_end, off);
        if off != rep || at == anchor {
            second = rep;
            rep = off;
        }
        ip = match_end;
        anchor = ip;
        if ip > limit {
            break;
        }
        for q in [at + 2, ip - 5, ip - 2] {
            stamp(q, rd64(data, q));
        }
        while ip <= limit
            && second <= ip
            && (rd64(data, ip) ^ rd64(data, ip - second)) & REP_MASK == 0
        {
            let len = LIGHT_REPEAT - 4 + match_len::<V3>(data, ip + LIGHT_REPEAT - 4, second);
            core::mem::swap(&mut rep, &mut second);
            light_record(p, data, start, anchor, ip, ip + len, rep);
            ip += len;
            anchor = ip;
        }
    }
    // Only the retained matches advance the frame's repeat offsets. Gather the
    // literal runs and count their sequence codes in this pass.
    let mut pos = start;
    let mut nlits = 0;
    *p.hist = [[0; 53]; 3];
    let mut reps = p.reps;
    for seq in &mut p.seqs[..p.nseqs] {
        let at = start + seq.ll() as usize;
        let ll = at - pos;
        let len = seq.ml();
        if ll != 0 {
            if ll <= 16 {
                p.lits[nlits..nlits + 16].copy_from_slice(&data[pos..pos + 16]);
            } else {
                p.lits[nlits..nlits + ll].copy_from_slice(&data[pos..at]);
            }
            nlits += ll;
        }
        // The first repeat code needs no extra bits. Writing other distances
        // directly keeps the one-bit repeat case out of the decoder's loop.
        let off = seq.of();
        let value = if ll != 0 && off == reps[0] {
            1
        } else if ll == 0 && off == reps[1] {
            reps.swap(0, 1);
            1
        } else {
            reps = [off, reps[0], reps[1]];
            off + 3
        };
        *seq = Seq::make::<V3>(ll as u32, len, value);
        seq.count(p.hist);
        pos = at + len as usize;
    }
    p.reps = reps;
    p.nlits = nlits;
    anchor
}

/// Entries of the short table of [`Level::Better`], at most, in a frame whose short
/// matches are found by their first four bytes: one of 16 KiB or less.
const BETTER_SHORT_FRAME: usize = 1 << 13;

/// The logarithm of the size of the short table of [`Level::Better`] in a frame of
/// several blocks, or of one of more than 64 KiB; the long table is twice as large.
const BETTER_FULL: u32 = 16;
/// The same in a frame of 32 to 64 KiB, the size of many records and pages.
const BETTER_HALF: u32 = 15;
const _: () = {
    let full = Level::Better.params();
    assert!(full.short_log == BETTER_FULL && full.long_log == BETTER_FULL + 1);
};

/// As [`fast`], one position at a time, with a second table of 8-byte hashes: a short
/// match is given up for a long one that starts one byte later.
///
/// The tables of a frame of several blocks have their full sizes; smaller ones belong
/// to a frame of one block, whose positions need no `base` unless its tables are `KEPT`
/// from a frame to the next. `LOG` is the logarithm of the size of the short table,
/// with a long one twice as large, or zero for tables of any size: the sizes that are
/// most used are constants of their own loops.
#[allow(clippy::too_many_arguments)]
#[inline(always)]
fn better<const LOG: u32, const KEPT: bool, const V3: bool>(
    buf: &[u8],
    start: usize,
    end: usize,
    base: u32,
    window: usize,
    short: &mut [u32],
    long: &mut [u32],
    p: &mut Parsed,
) -> usize {
    let data = &buf[..end];
    let Some(limit) = data.len().checked_sub(9) else {
        return start;
    };
    let full = Level::Better.params();
    if short.is_empty()
        || long.is_empty()
        || (LOG != 0 && (short.len() != 1 << LOG || long.len() != 2 << LOG))
    {
        return start;
    }
    let (smask, lmask) = if LOG != 0 {
        ((1 << LOG) - 1, (2 << LOG) - 1)
    } else {
        (short.len() - 1, long.len() - 1)
    };
    // The bits of the product of eight bytes below bit 40 hash the first five, and
    // those below bit 32 the first four: matches of four bytes pay in short frames.
    // Tables that are `KEPT` are not cleared for each frame, whose positions start after
    // those of the frame before: an entry it left is too far to be a candidate. The
    // high byte of `base` changes the tags, or it would pass for one as often as the
    // frames are alike, and be refused by a test that nothing predicts.
    let salt = if KEPT { base >> (32 - TAG_LOG) } else { 0 };
    let (sshift, lshift, base) = if LOG == full.short_log {
        (40 - LOG - TAG_LOG, 64 - full.long_log, base)
    } else if KEPT {
        (40 - LOG - TAG_LOG, 64 - SLOT_LOG, base)
    } else if short.len() <= BETTER_SHORT_FRAME {
        (32 - short.len().ilog2() - TAG_LOG, 64 - SLOT_LOG, 0)
    } else {
        (40 - short.len().ilog2() - TAG_LOG, 64 - SLOT_LOG, 0)
    };
    // The slots of the bytes `v` at stream position `pos` in both tables, from one
    // product, and the entry of both: its tag comes from the bits under the short slot.
    let probe = |v: u64, pos: u32| {
        let x = v.wrapping_mul(HASH_MUL);
        let hs = (x >> sshift) as u32;
        (
            (hs >> TAG_LOG) as usize & smask,
            (x >> lshift) as usize & lmask,
            entry(pos, hs) ^ salt,
        )
    };
    let mut reps = p.reps;
    let (mut nlits, mut nseqs) = (p.nlits, p.nseqs);
    let mut anchor = start;
    let mut ip = start;
    'block: while ip <= limit {
        let rep = reps[0] as usize;
        let (mut at, off, mut len, repeat);
        // Positions without a match stay in this loop.
        loop {
            let v = rd64(data, ip);
            let cur = base.wrapping_add(ip as u32);
            let (s, l, n) = probe(v, cur);
            let es = core::mem::replace(&mut short[s], n);
            let el = core::mem::replace(&mut long[l], n);
            let r = (ip + 1).wrapping_sub(rep);
            if r <= ip && rd32(data, r) == (v >> 8) as u32 {
                (at, off, repeat) = (ip + 1, rep, true);
                len = 4 + common(data, r + 4, ip + 5);
                break;
            }
            if let Some((m, d)) = candidate(data, ip, el, n, v as u32, window)
                && rd32(data, m + 4) == (v >> 32) as u32
            {
                (at, off, repeat) = (ip, d, false);
                len = 8 + common(data, m + 8, ip + 8);
                break;
            }
            if let Some((m, d)) = candidate(data, ip, es, n, v as u32, window) {
                let v1 = rd64(data, ip + 1);
                let (_, l1, n1) = probe(v1, cur.wrapping_add(1));
                let e1 = core::mem::replace(&mut long[l1], n1);
                if let Some((m1, d1)) = candidate(data, ip + 1, e1, n1, v1 as u32, window)
                    && rd32(data, m1 + 4) == (v1 >> 32) as u32
                {
                    (at, off, repeat) = (ip + 1, d1, false);
                    len = 8 + common(data, m1 + 8, ip + 9);
                } else {
                    (at, off, repeat) = (ip, d, false);
                    len = 4 + common(data, m + 4, ip + 4);
                }
                break;
            }
            ip += 1 + ((ip - anchor) >> (SKIP_LOG + 2));
            if ip > limit {
                break 'block;
            }
        }
        while at > anchor && at > off && data[at - 1] == data[at - 1 - off] {
            at -= 1;
            len += 1;
        }
        let ll = at - anchor;
        if ll != 0 {
            if ll <= 16
                && let Some(s) = data.get(anchor..).and_then(|b| b.first_chunk::<16>())
                && let Some(d) = p.lits.get_mut(nlits..)
                && let Some(d) = d.first_chunk_mut::<16>()
            {
                *d = *s;
            } else {
                p.lits[nlits..nlits + ll].copy_from_slice(&data[anchor..at]);
            }
            nlits += ll;
        }
        let of = if repeat && ll != 0 {
            1
        } else {
            offset_value(&mut reps, off as u32, ll == 0)
        };
        // A match is of four bytes or more: a block has room for all of its own.
        p.seqs[nseqs] = Seq::make::<V3>(ll as u32, len as u32, of);
        nseqs += 1;
        ip = at + len;
        anchor = ip;
        if ip > limit {
            break;
        }
        // Positions of the match are entered at both of its ends: one more at the
        // start in the full tables, which have the room and the cycles for it.
        let mut enter = |q: usize| {
            let (s, l, n) = probe(rd64(data, q), base.wrapping_add(q as u32));
            short[s] = n;
            long[l] = n;
        };
        if LOG == full.short_log {
            enter(at + 1);
        }
        for q in [at + 2, ip - 2, ip - 1] {
            enter(q);
        }
        while ip <= limit {
            let r = reps[1] as usize;
            if r > ip || rd32(data, ip) != rd32(data, ip - r) {
                break;
            }
            let len = 4 + common(data, ip + 4 - r, ip + 4);
            let (s, l, n) = probe(rd64(data, ip), base.wrapping_add(ip as u32));
            short[s] = n;
            long[l] = n;
            reps.swap(0, 1);
            p.seqs[nseqs] = Seq::make::<V3>(0, len as u32, 1);
            nseqs += 1;
            ip += len;
            anchor = ip;
        }
    }
    p.reps = reps;
    p.nlits = nlits;
    p.nseqs = nseqs;
    anchor
}

/// Entries of a row: the last positions seen with one hash.
const ROW: usize = 16;
/// Bytes hashed by the best level.
const BEST_BYTES: u32 = 5;
/// Candidates checked in a row, starting with the nearest: where no match is held, and
/// where one is. A match held is seldom given up, and the positions after its start
/// have most of their candidates in common with it.
const BEST_TRIES: [u32; 2] = [16, 8];
/// Likewise in a frame of one block, whose rows are searched whole.
const BEST_BLOCK_TRIES: [u32; 2] = [ROW as u32; 2];
/// The largest frame whose rows hold 8 bytes of input each, where those of a larger
/// frame of one block hold 16: a short frame has few matches to find, and each is a
/// larger part of it.
const BEST_SHORT_FRAME: usize = 16 << 10;
/// A match this long is taken without looking for a better one after it.
const BEST_ENOUGH: usize = 96;
/// The row search at Strong reaches this far. Repeat offsets and long-distance
/// matches reach the whole window.
const STRONG_NEAR: usize = 8 << 20;
/// What a match must be worth more than the one held, for each byte it starts later.
const BEST_LATE: i64 = 3;
/// Positions before a match's end that are entered in the table.
const BEST_INSERT: usize = 384;

/// The last positions seen with one hash, and a byte of the hash of each: the tags lie
/// together so that a lookup tells in a few operations which entries to look at.
#[derive(Clone, Copy)]
struct Row {
    tags: [u8; ROW],
    /// Stream positions, modulo 2^32.
    positions: [u32; ROW],
    /// The entry written last; older ones follow, around the end.
    head: u8,
}

impl Row {
    const EMPTY: Row = Row {
        tags: [0; ROW],
        positions: [0; ROW],
        head: 0,
    };

    #[inline(always)]
    fn push(&mut self, pos: u32, tag: u8) {
        let i = self.head.wrapping_sub(1) as usize % ROW;
        self.head = i as u8;
        self.tags[i] = tag;
        self.positions[i] = pos;
    }
}

/// A bit per tag that is `tag`, the first lowest.
#[inline(always)]
fn tagged(tags: &[u8; ROW], tag: u8) -> u16 {
    const ONES: u64 = 0x0101_0101_0101_0101;
    const LOW: u64 = 0x7F7F_7F7F_7F7F_7F7F;
    let (halves, _) = tags.as_chunks::<8>();
    let mut bits = 0u16;
    for (i, half) in halves.iter().enumerate() {
        let x = u64::from_le_bytes(*half) ^ (u64::from(tag) * ONES);
        // The top bit of each byte that is zero, then all of them in one byte.
        let zero = !(((x & LOW) + LOW) | x | LOW);
        bits |= (((zero >> 7).wrapping_mul(0x0102_0408_1020_4080) >> 56) as u16) << (8 * i);
    }
    bits
}

/// A bit per entry of `row` that holds `tag`, the newest lowest, and those of them not
/// to look at: all but the `tries` newest.
#[inline(always)]
fn candidates(row: &Row, tag: u8, tries: u32) -> (u32, u32) {
    let bits = u32::from(tagged(&row.tags, tag).rotate_right(u32::from(row.head)));
    let mut rest = 0;
    if tries < ROW as u32 {
        rest = bits;
        for _ in 0..tries {
            rest &= rest.wrapping_sub(1);
        }
    }
    (bits, rest)
}

/// As [`candidates`], with the instructions of the CPU.
#[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
#[target_feature(enable = "sse2,bmi2")]
#[inline]
fn candidates_v3(row: &Row, tag: u8, tries: u32) -> (u32, u32) {
    use core::arch::x86_64::{
        _mm_cmpeq_epi8, _mm_movemask_epi8, _mm_set_epi64x, _mm_set1_epi8, _pdep_u32,
    };
    let (halves, _) = row.tags.as_chunks::<8>();
    let all = _mm_set_epi64x(i64::from_le_bytes(halves[1]), i64::from_le_bytes(halves[0]));
    let bits = _mm_movemask_epi8(_mm_cmpeq_epi8(all, _mm_set1_epi8(tag as i8))) as u16;
    let bits = u32::from(bits.rotate_right(u32::from(row.head)));
    // The lowest bits set, as many as there are tries.
    (_pdep_u32((1 << tries) - 1, bits), 0)
}

/// Search rows and long-distance matches for the current block.
struct Rows<'a> {
    rows: &'a mut [Row],
    matches: &'a [far::Match],
    /// Candidates checked in a row that is not of the full table: [`BEST_TRIES`].
    tries: [u32; 2],
    /// The bits of a hash below its row and tag in such a table.
    shift: u32,
}

/// Hash width for Strong and for single-block Best frames, where offsets
/// are short enough to make even the shortest matches worthwhile.
const BEST_BLOCK_BYTES: u32 = 4;

/// The hash of the best level, a row above a tag: the high bits of the product, down to
/// `shift` in a table that is not the full one.
#[inline(always)]
fn best_hash<const FULL: bool>(word: u64, shift: u32) -> u32 {
    if FULL {
        hash(word, BEST_BYTES) >> (SLOT_LOG - Level::Best.params().short_log)
    } else {
        (word.wrapping_mul(HASH_MUL << (64 - 8 * BEST_BLOCK_BYTES)) >> (shift & 63)) as u32
    }
}

/// Reads the row of hash `h` for nothing but to have it in the cache by the time it is
/// searched: the search of a position waits for its row, and for nothing before.
#[inline(always)]
fn best_touch(rows: &[Row], h: u32) {
    if let Some(row) = rows.get(slot(h) & rows.len().wrapping_sub(1)) {
        core::hint::black_box(row.tags[0] ^ row.head);
    }
}

/// Inserts up to the last `LIMIT` positions in `from..to`. Each needs eight bytes.
#[inline(always)]
fn best_enter<const FULL: bool, const LIMIT: usize>(
    rows: &mut [Row],
    shift: u32,
    data: &[u8],
    base: u32,
    from: usize,
    to: usize,
) {
    let mask = rows.len().wrapping_sub(1);
    for q in from.max(to.saturating_sub(LIMIT))..to {
        let h = best_hash::<FULL>(word(data, q), shift);
        rows[slot(h) & mask].push(base.wrapping_add(q as u32), h as u8);
    }
}

/// What a match saves, to compare two: four per byte, less the bits of a new offset.
#[inline(always)]
fn worth(len: usize, off: usize, repeat: bool) -> i64 {
    4 * len as i64
        - if repeat {
            0
        } else {
            i64::from(highbit(off as u32)) + 4
        }
}

/// A match at the first repeat offset.
const FIRST: u8 = 0;
/// A match at another repeat offset.
const OTHER: u8 = 1;
/// A match at a new offset.
const NEW: u8 = 2;

/// As [`worth`], for a match of one of the kinds above.
#[inline(always)]
fn gain(len: usize, off: usize, kind: u8) -> i64 {
    4 * len as i64
        - match kind {
            FIRST => 0,
            OTHER => 2,
            _ => i64::from(highbit(off as u32)) + 4,
        }
}

/// As [`rd64`], where `i` is below 2^32, for the search of [`Level::Best`]: one test
/// tells that the bytes are there.
#[inline(always)]
fn word(b: &[u8], i: usize) -> u64 {
    rd64(b, i as u32 as usize)
}

/// As [`word`], of four bytes.
#[inline(always)]
fn half(b: &[u8], i: usize) -> u32 {
    rd32(b, i as u32 as usize)
}

/// As [`common`], out of line.
#[inline(never)]
fn common_far(buf: &[u8], a: usize, b: usize) -> usize {
    common(buf, a, b)
}

/// Length of the common prefix of `buf[a..]` and `buf[b..]`, for `a < b`, where `v` is
/// the eight bytes at `b`. Those are compared in place: longer matches are few.
#[inline(always)]
fn agree(buf: &[u8], a: usize, b: usize, v: u64) -> usize {
    let d = word(buf, a) ^ v;
    if d != 0 {
        (d.trailing_zeros() >> 3) as usize
    } else {
        8 + common_far(buf, a + 8, b + 8)
    }
}

/// As [`fast`], with the best of the candidates of a row at each position, and a match
/// given up for a better one that starts one or two bytes later. `candidates` is
/// [`candidates`], or does as much.
#[inline(always)]
#[allow(clippy::too_many_arguments)]
fn best<const FULL: bool, const STRONG: bool>(
    buf: &[u8],
    start: usize,
    end: usize,
    base: u32,
    window: usize,
    rows: &mut Rows,
    p: &mut Parsed,
    candidates: impl Fn(&Row, u8, u32) -> (u32, u32),
) -> usize {
    // Nothing before the window is looked at: positions are counted from where it
    // starts, and fit in 32 bits.
    let low = start.saturating_sub(window);
    let data = &buf[low..end];
    debug_assert!(data.len() <= u32::MAX as usize);
    let (start, base) = (start - low, base.wrapping_add(low as u32));
    let mut anchor = start;
    let mut ip = start;
    let Some(limit) = data.len().checked_sub(9) else {
        return low + anchor;
    };
    // Strong takes repeat matches of three bytes.
    let repeat_mask = if STRONG { 0x00FF_FFFF } else { 0xFFFF_FFFF };
    let max_tries = if FULL { BEST_TRIES } else { rows.tries };
    let shift = rows.shift;
    let mut matches = rows.matches;
    let rows = &mut *rows.rows;
    let mask = rows.len().wrapping_sub(1);
    // Positions below this are entered: all but the last bytes of the block before,
    // which had no eight bytes then.
    let mut next = start.saturating_sub(7);
    'scan: while ip <= limit {
        let reps = p.reps;
        // The match to write, once one is found, and what it is worth.
        let (mut at, mut len, mut off, mut kind) = (ip, 0usize, 0usize, NEW);
        let mut value = 0i64;
        let mut waited = 0;
        let mut q = ip;
        loop {
            // The best match at `q`: one at a repeat offset, unless one of its row is
            // worth more.
            let v = word(data, q);
            let (mut l, mut o, mut k) = (0usize, 0usize, NEW);
            // Reject low-scoring short matches at Strong. A four-byte match
            // needs a new offset below 32 KiB to clear this threshold.
            let mut g = if STRONG { -3 } else { i64::MIN };
            for (i, rep) in reps.into_iter().enumerate() {
                let rep = rep as usize;
                // The first is no repeat offset right after a match.
                if (i > 0 || q > anchor) && rep <= q {
                    let d = word(data, q - rep) ^ v;
                    if d & repeat_mask == 0 {
                        let rl = if d != 0 {
                            (d.trailing_zeros() >> 3) as usize
                        } else {
                            8 + common_far(data, q - rep + 8, q + 8)
                        };
                        let rk = if i == 0 { FIRST } else { OTHER };
                        if gain(rl, rep, rk) > g {
                            (l, o, k) = (rl, rep, rk);
                            g = gain(rl, rep, rk);
                        }
                    }
                }
            }
            let h = best_hash::<FULL>(v, shift);
            let pos = base.wrapping_add(q as u32);
            // The row is fetched while the positions before it are entered, and that of
            // the next position, the likeliest to be searched after this one, during
            // this search.
            // After 1 KiB of literals, Strong stops indexing skipped positions.
            // The sparse index can still find long copies.
            if next < q && (!STRONG || ip - anchor < 1024) {
                best_touch(rows, h);
                best_enter::<FULL, BEST_INSERT>(rows, shift, data, base, next, q);
            }
            best_touch(rows, best_hash::<FULL>(word(data, q + 1), shift));
            let row = &mut rows[slot(h) & mask];
            let head = usize::from(row.head);
            // Nothing shorter than a repeat is worth more, nor than what the match held
            // is worth at the nearest offset.
            let mut over = if len == 0 {
                l.max(3)
            } else {
                l.max(3)
                    .max(((value + BEST_LATE * (q - at) as i64 + 4) >> 2).max(0) as usize)
            };
            // Offsets of the window that are in the block.
            let reach = q.min(if STRONG { STRONG_NEAR - 1 } else { window - 1 });
            let (mut bits, rest) = candidates(row, h as u8, max_tries[usize::from(len != 0)]);
            // A longer match agrees at the four bytes that end past the length to beat.
            if q + over < data.len() {
                let mut tail = half(data, q + over - 3);
                while bits != rest {
                    let i = (head + bits.trailing_zeros() as usize) % ROW;
                    bits &= bits - 1;
                    let d = pos.wrapping_sub(row.positions[i]) as usize;
                    // A position never entered, or entered 4 GiB before, is a candidate
                    // like another: the bytes decide.
                    if d.wrapping_sub(1) >= reach {
                        continue;
                    }
                    let m = q - d;
                    if half(data, m + over - 3) != tail {
                        continue;
                    }
                    let cl = agree(data, m, q, v);
                    if cl <= over {
                        continue;
                    }
                    // Farther candidates are worth less at this length.
                    over = cl;
                    if gain(cl, d, NEW) > g {
                        (l, o, k) = (cl, d, NEW);
                        g = gain(cl, d, NEW);
                    }
                    if q + over >= data.len() {
                        break;
                    }
                    tail = half(data, q + over - 3);
                }
            }
            if STRONG
                && let Some((ml, d)) = far::at(&mut matches, q - start)
                && ml >= 4
                && gain(ml as usize, d as usize, NEW) > g
            {
                (l, o, k) = (ml as usize, d as usize, NEW);
                g = gain(l, o, k);
            }
            row.push(pos, h as u8);
            next = q + 1;
            if l == 0 {
                if len == 0 {
                    ip += 1 + ((ip - anchor) >> (SKIP_LOG + 2));
                    // A run of literals does not skip the next long-distance match.
                    if STRONG && let Some(m) = matches.first() {
                        ip = ip.min((start + m.start as usize).max(q + 1));
                    }
                    continue 'scan;
                }
            } else if len == 0 || g > value + BEST_LATE * (q - at) as i64 {
                (at, len, off, kind) = (q, l, o, k);
                value = g;
                waited = 0;
            }
            if waited == 2 || q >= limit || len >= BEST_ENOUGH {
                break;
            }
            q += 1;
            waited += 1;
        }
        while at > anchor && at > off && data[at - 1] == data[at - 1 - off] {
            at -= 1;
            len += 1;
        }
        p.seq(data, anchor, at, len, off, kind == FIRST);
        ip = at + len;
        anchor = ip;
        while ip <= limit {
            let r = p.reps[1] as usize;
            if r > ip || rd32(data, ip) != rd32(data, ip - r) {
                break;
            }
            let len = 4 + common(data, ip + 4 - r, ip + 4);
            p.seq(data, ip, ip, len, r, false);
            ip += len;
            anchor = ip;
        }
    }
    let to = limit + 1;
    best_enter::<FULL, BEST_INSERT>(rows, shift, data, base, next.min(to), to);
    low + anchor
}

// ---------------------------------------------------------------- frames

/// Where a block starts in its buffer: after room for a frame header.
const OFF: usize = HEADER_MAX;

/// Blocks shorter than this are not searched.
const MIN_BLOCK: usize = 16;

type FindFast<S> = fn(&[u8], usize, usize, u32, usize, &mut [S], &mut Parsed) -> usize;
type FindLight = fn(&[u8], usize, usize, u32, usize, &mut [u32], &mut Parsed) -> usize;
type WriteSeqs = fn(
    &mut Entropy,
    &mut [Seq],
    SeqStage,
    TablePolicy,
    &mut [u8],
) -> Option<(usize, Option<[u8; 3]>)>;
type WriteHuf = fn(&[u32; 256], &[u8], &mut [u8]) -> Option<[usize; 4]>;
type FindBetter = fn(&[u8], usize, usize, u32, usize, &mut [u32], &mut [u32], &mut Parsed) -> usize;
type FindBest = fn(&[u8], usize, usize, u32, usize, &mut Rows, &mut Parsed) -> usize;
type FindDict = fn(&dict::Reach, &[u8], usize, usize, &mut [u32], &mut [u32], &mut Parsed) -> usize;

/// The loops an encoder was built for the CPU with.
struct Kernels {
    fast_small: FindFast<u16>,
    fast_window: FindFast<u32>,
    light: FindLight,
    better: FindBetter,
    better_half: FindBetter,
    better_full: FindBetter,
    better_kept: FindBetter,
    best: FindBest,
    best_full: FindBest,
    strong: FindBest,
    sequences: WriteSeqs,
    huffman: WriteHuf,
    dict: FindDict,
}

impl Kernels {
    const PORTABLE: Kernels = Kernels {
        fast_small: fast::<_, false>,
        fast_window: fast::<_, false>,
        light: light::<false>,
        better: better::<0, false, false>,
        better_half: better::<BETTER_HALF, true, false>,
        better_full: better::<BETTER_FULL, false, false>,
        better_kept: better::<BETTER_FULL, true, false>,
        best: |buf, start, end, base, window, rows, parsed| {
            best::<false, false>(buf, start, end, base, window, rows, parsed, candidates)
        },
        best_full: |buf, start, end, base, window, rows, parsed| {
            best::<true, false>(buf, start, end, base, window, rows, parsed, candidates)
        },
        strong: |buf, start, end, base, window, rows, parsed| {
            best::<false, true>(buf, start, end, base, window, rows, parsed, candidates)
        },
        sequences: Entropy::sequences::<false>,
        huffman: huf_streams,
        dict: dict::search,
    };
}

struct Core {
    level: Level,
    kernels: &'static Kernels,
    short: Vec<u32>,
    /// Direct positions for complete frames that fit in a u16.
    positions16: Vec<u16>,
    use_positions16: bool,
    long: Vec<u32>,
    /// Table sizes of the current frame.
    short_log: u32,
    long_log: u32,
    /// The position after the last frame of [`Level::Better`] whose entries are left in
    /// the tables, one of more than 32 KiB in one block, and how much of each table holds
    /// nothing later: a frame that starts there finds every entry too far to be its own,
    /// and clears nothing. Zero if the tables may hold anything.
    epoch: u32,
    kept: [usize; 2],
    /// Changes with each such frame.
    salt: u8,
    /// Where the frame starts, zero or the epoch it found under its salt.
    origin: u32,
    reps: [u32; 3],
    seqs: Vec<Seq>,
    lits: Vec<u8>,
    /// The table of [`Level::Best`] and [`Level::Strong`].
    rows: Vec<Row>,
    /// Long-distance matches in the current block.
    matches: Vec<far::Match>,
    /// The tables of [`Level::Max`].
    max: Box<opt::State>,
    /// The block being written, header included, at [`OFF`].
    blk: Vec<u8>,
    ent: Box<Entropy>,
}

/// Keep amortized growth within the largest possible block, including its slack.
fn grow_block<T: Clone>(buf: &mut Vec<T>, n: usize, limit: usize, fill: T) {
    if n > buf.len() {
        if n > buf.capacity() {
            let capacity = n.max(buf.capacity().saturating_mul(2)).min(limit);
            buf.reserve_exact(capacity - buf.len());
        }
        buf.resize(n, fill);
    }
}

impl Core {
    fn new(level: Level, kernels: &'static Kernels) -> Self {
        Core {
            level,
            kernels,
            short: Vec::new(),
            positions16: Vec::new(),
            use_positions16: false,
            long: Vec::new(),
            short_log: 0,
            long_log: 0,
            epoch: 0,
            kept: [0; 2],
            salt: 0,
            origin: 0,
            reps: [1, 4, 8],
            seqs: Vec::new(),
            lits: Vec::new(),
            rows: Vec::new(),
            matches: Vec::new(),
            max: Box::new(opt::State::new()),
            blk: Vec::new(),
            ent: Entropy::new(),
        }
    }

    fn size(&self) -> usize {
        4 * (self.short.capacity() + self.long.capacity())
            + 2 * self.positions16.capacity()
            + size_of::<Seq>() * self.seqs.capacity()
            + self.lits.capacity()
            + size_of::<Row>() * self.rows.capacity()
            + size_of::<far::Match>() * self.matches.capacity()
            + self.max.size()
            + self.blk.capacity()
            + size_of::<Entropy>()
    }

    /// Starts a frame of length `len` if known. `only` gives the length when
    /// the entire frame fits in one block.
    fn reset(&mut self, only: Option<usize>, len: Option<u64>) {
        let p = self.level.params();
        // A table larger than the input would cost more to clear than it saves.
        let fit = |log: u32| match only {
            Some(n) => log.min(ceil_log2(n as u64).saturating_sub(2).max(8)),
            None => log,
        };
        let roomy = |log: u32, less: u32| match only {
            Some(n) => log.min(ceil_log2(n as u64).saturating_sub(less).max(8)),
            None => log,
        };
        self.use_positions16 = self.level == Level::Fast && only.is_some_and(|n| n <= 1 << 16);
        let rows = matches!(self.level, Level::Best | Level::Strong);
        self.short_log = if self.level == Level::FastDecode {
            // A single block needs at most one slot per pair of input bytes.
            only.map_or(p.short_log, |n| {
                p.short_log
                    .min(ceil_log2(n as u64).saturating_sub(1).max(8))
            })
        } else if rows {
            // Size single-block tables for one row per 16 input bytes, or per 8.
            let less = match only {
                Some(n) if n <= BEST_SHORT_FRAME => 1,
                _ => 2,
            };
            fit(p.short_log + less).saturating_sub(less).max(4)
        } else if self.level == Level::Better {
            // A slot per two input bytes, and one per byte in the second table.
            roomy(p.short_log, 1)
        } else {
            fit(p.short_log)
        };
        self.long_log = match (self.level, p.long_log) {
            (_, 0) => 0,
            (Level::Better, log) => roomy(log, 0),
            (_, log) => fit(log),
        };
        self.origin = 0;
        if let (Some(len), Level::Better, true) = (only, self.level, self.short_log >= BETTER_HALF)
        {
            self.keep(len);
        } else if self.level == Level::Max {
            self.max.reset(only, len);
        } else if rows {
            let n = 1usize << self.short_log;
            if self.rows.len() < n {
                self.rows.resize(n, Row::EMPTY);
            }
            self.rows[..n].fill(Row::EMPTY);
        } else if self.use_positions16 {
            let n = 1 << self.short_log;
            if self.positions16.len() < n {
                self.positions16.resize(n, 0);
            }
            self.positions16[..n].fill(0);
        } else {
            self.epoch = 0;
            self.reserve_positions16();
            for (t, log) in [
                (&mut self.short, self.short_log),
                (&mut self.long, self.long_log),
            ] {
                let n = if log == 0 { 0 } else { 1usize << log };
                if t.len() < n {
                    t.resize(n, 0);
                }
                t[..n].fill(0);
            }
        }
        self.reps = [1, 4, 8];
        self.ent.reset();
    }

    /// Starts a frame of `len` bytes, in one block, after the entries that the tables
    /// hold, rather than clearing six bytes of them per byte of input.
    #[inline(never)]
    fn keep(&mut self, len: usize) {
        // Positions are of 24 bits: the tables are cleared when all have been used, or
        // when another kind of frame wrote to them.
        if self.epoch == 0 || self.epoch as usize + len > 1 << 24 {
            self.epoch = 1;
            self.kept = [0; 2];
        }
        self.reserve_positions16();
        for ((t, log), kept) in [
            (&mut self.short, self.short_log),
            (&mut self.long, self.long_log),
        ]
        .into_iter()
        .zip(&mut self.kept)
        {
            let n = if log == 0 { 0 } else { 1usize << log };
            if t.len() < n {
                t.resize(n, 0);
            }
            if *kept < n {
                t[*kept..n].fill(0);
                *kept = n;
            }
        }
        // The entries left by another frame seldom have the tags of this one, even
        // those of the same bytes.
        self.salt = self.salt.wrapping_add(1);
        self.origin = self.epoch | u32::from(self.salt) << 24;
        self.epoch += len as u32;
    }

    /// At [`Level::Fast`], room for the direct table of a frame no larger than this one,
    /// which then allocates nothing: a frame of 64 KiB fits its table to 2^14 entries.
    fn reserve_positions16(&mut self) {
        let n = 1 << self.short_log.min(SMALL_FAST_LOG);
        if self.level == Level::Fast && self.positions16.len() < n {
            self.positions16.resize(n, 0);
        }
    }

    /// As [`Core::reset`], for a frame that starts from `dict`.
    fn reset_with(&mut self, only: Option<usize>, dict: &dict::Shared) {
        let k = self.level.knobs();
        let fit = |log: u32| match (only, log) {
            (_, 0) => 0,
            (Some(n), _) => log.min(ceil_log2(n as u64).saturating_sub(1).max(8)),
            (None, _) => log,
        };
        self.short_log = fit(k.short_log);
        self.long_log = fit(k.long_log);
        self.use_positions16 = false;
        (self.epoch, self.origin) = (0, 0);
        self.reserve_positions16();
        for (t, log) in [
            (&mut self.short, self.short_log),
            (&mut self.long, self.long_log),
        ] {
            let n = if log == 0 { 0 } else { 1usize << log };
            if t.len() < n {
                t.resize(n, 0);
            }
            t[..n].fill(0);
        }
        self.reps = dict.reps;
        self.ent.reset();
        if let Some(t) = &dict.tables {
            for (prev, fse) in self.ent.prev.iter_mut().zip(&t.fse) {
                prev.clone_from(fse);
            }
            self.ent.prev_ok = [true; 3];
            self.ent.huf_prev.tab = t.huf;
            self.ent.huf_prev.desc_len = t.huf_desc_len;
            self.ent.huf_ok = true;
            self.ent.lean = true;
        }
    }

    /// Writes a block without a dictionary. Levels with long-distance matches
    /// index sampled positions in `far` and collect matches in `self.matches`.
    fn plain_block(
        &mut self,
        far: &mut far::Table,
        buf: &[u8],
        start: usize,
        end: usize,
        base: u32,
        last: bool,
    ) -> usize {
        if self.level == Level::Strong && start != 0 && jobs::boundary(base, start) {
            self.start_job(buf, start, base);
        }
        if matches!(self.level, Level::Strong | Level::Max) {
            self.matches.clear();
            far.find(&buf[..end], start, base, &mut self.matches);
        }
        self.block(buf, start, end, base, last, None)
    }

    /// Writes `buf[start..end]` as one block into `blk`, where `base` is the stream
    /// position of `buf[0]`. Returns the length of the block with its header.
    fn block(
        &mut self,
        buf: &[u8],
        start: usize,
        end: usize,
        base: u32,
        last: bool,
        dict: Option<&dict::Reach>,
    ) -> usize {
        let len = end - start;
        let need = OFF + 3 + len + 8;
        grow_block(&mut self.blk, need, OFF + 3 + BLOCK_MAX + 8, 0);
        let src = &buf[start..end];
        let (kind, size) = if len > 1 && src.iter().all(|&b| b == src[0]) {
            self.blk[OFF + 3] = src[0];
            (1, 1)
        } else if let Some(n) = self.compress(buf, start, end, base, dict) {
            (2, n)
        } else {
            self.blk[OFF + 3..OFF + 3 + len].copy_from_slice(src);
            (0, len)
        };
        let field = if kind == 2 { size } else { len };
        let header = u32::from(last) | kind << 1 | (field as u32) << 3;
        self.blk[OFF..OFF + 3].copy_from_slice(&header.to_le_bytes()[..3]);
        3 + size
    }

    /// Writes the content of a compressed block, if that is shorter than the input.
    fn compress(
        &mut self,
        buf: &[u8],
        start: usize,
        end: usize,
        base: u32,
        dict: Option<&dict::Reach>,
    ) -> Option<usize> {
        let len = end - start;
        if len < MIN_BLOCK {
            return None;
        }
        let (nlits, nseqs, reps) = self.parse(buf, start, end, base, dict);
        let light = self.level == Level::FastDecode;
        // FastDecode keeps its literals raw: without sequences, a block would not shrink.
        if light && dict.is_none() && nseqs == 0 {
            return None;
        }
        let out = self.blk.get_mut(OFF + 3..OFF + 3 + len + 8)?;
        let lits = &self.lits[..nlits];
        let fast = self.level == Level::Fast;
        // FastDecode's literals are raw: copied, not decoded.
        let (a, huf) = if light || (fast && noise(lits)) {
            (raw_literals(lits, out)?, false)
        } else {
            self.ent.literals(lits, out, fast, self.kernels.huffman)?
        };
        let (stage, policy) = match (self.level, dict.is_none()) {
            (Level::FastDecode, true) => (SeqStage::Counted, LIGHT_TABLES),
            (Level::Fast | Level::Better, true) => (SeqStage::Codes, RATIO_TABLES),
            _ => (SeqStage::Lengths, RATIO_TABLES),
        };
        let (b, modes) = (self.kernels.sequences)(
            &mut self.ent,
            &mut self.seqs[..nseqs],
            stage,
            policy,
            out.get_mut(a..)?,
        )?;
        if a + b >= len {
            return None;
        }
        self.ent.commit(&Commit { huf, modes });
        self.reps = reps;
        Some(a + b)
    }

    /// Searches `buf[start..end]` and leaves its sequences in `seqs` and its literals in
    /// `lits`. Returns how many there are of each, and the repeat offsets after them.
    fn parse(
        &mut self,
        buf: &[u8],
        start: usize,
        end: usize,
        base: u32,
        dict: Option<&dict::Reach>,
    ) -> (usize, usize, [u32; 3]) {
        let len = end - start;
        let min = if self.level == Level::FastDecode && dict.is_none() {
            LIGHT_REPEAT
        } else if matches!(self.level, Level::Strong | Level::Max) && dict.is_none() {
            3
        } else {
            4
        };
        grow_block(
            &mut self.seqs,
            len / min + 1,
            BLOCK_MAX / min + 1,
            Seq::default(),
        );
        grow_block(&mut self.lits, len + 16, BLOCK_MAX + 16, 0);
        let window = dict.map_or(1 << self.level.params().window_log, |r| r.window);
        let mut p = Parsed {
            hist: &mut self.ent.hist,
            seqs: &mut self.seqs,
            nseqs: 0,
            lits: &mut self.lits,
            nlits: 0,
            reps: self.reps,
        };
        let anchor = if let Some(r) = dict {
            let short = &mut self.short[..1 << self.short_log];
            let long = match self.long_log {
                0 => &mut [][..],
                log => &mut self.long[..1 << log],
            };
            (self.kernels.dict)(r, buf, start, end, short, long, &mut p)
        } else if self.level == Level::Max {
            opt::parse(&mut self.max, buf, start, end, base, &self.matches, &mut p)
        } else if matches!(self.level, Level::Best | Level::Strong) {
            let mut rows = Rows {
                rows: &mut self.rows[..1 << self.short_log],
                matches: &self.matches,
                tries: BEST_BLOCK_TRIES,
                shift: 64 - TAG_LOG - self.short_log,
            };
            let search = if self.level == Level::Strong {
                self.kernels.strong
            } else if self.short_log == Level::Best.params().short_log {
                self.kernels.best_full
            } else {
                self.kernels.best
            };
            search(buf, start, end, base, window, &mut rows, &mut p)
        } else if self.use_positions16 {
            (self.kernels.fast_small)(
                buf,
                start,
                end,
                base,
                window,
                &mut self.positions16[..1 << self.short_log],
                &mut p,
            )
        } else if self.level == Level::FastDecode {
            let table = &mut self.short[..1 << self.short_log];
            (self.kernels.light)(buf, start, end, base, window, table, &mut p)
        } else if self.long_log == 0 {
            let table = &mut self.short[..1 << self.short_log];
            (self.kernels.fast_window)(buf, start, end, base, window, table, &mut p)
        } else {
            let short = &mut self.short[..1 << self.short_log];
            let long = &mut self.long[..1 << self.long_log];
            let find = match self.short_log {
                BETTER_FULL if self.origin != 0 => self.kernels.better_kept,
                BETTER_FULL => self.kernels.better_full,
                BETTER_HALF => self.kernels.better_half,
                _ => self.kernels.better,
            };
            let base = base.wrapping_add(self.origin);
            find(buf, start, end, base, window, short, long, &mut p)
        };
        if self.level != Level::FastDecode || dict.is_some() || p.nseqs != 0 {
            p.literals(buf, anchor, end);
        }
        (p.nlits, p.nseqs, p.reps)
    }
}

/// Bytes of a block compared at a time to find where its content changes.
const SPLIT_CHUNK: usize = 8 << 10;
/// Bytes between those counted in a chunk.
const SPLIT_STEP: usize = 16;

/// Returns the block length at stream position `pos` for slices and writers.
/// A writer normally buffers more than [`BLOCK_MAX`] bytes before emitting a
/// nonfinal block. At [`Level::Strong`], even the last buffered bytes may need
/// splitting at a job boundary.
fn next_block(level: Level, ahead: &[u8], pos: u32) -> usize {
    let ahead = if level == Level::Strong {
        &ahead[..ahead.len().min(jobs::remaining(pos))]
    } else {
        ahead
    };
    match ahead.get(..BLOCK_MAX) {
        Some(head) if ahead.len() > BLOCK_MAX => block_len(level, head),
        _ => ahead.len(),
    }
}

/// Where to end the block that starts `ahead`, the [`BLOCK_MAX`] bytes after the last
/// block when more input follows them: before the first chunk whose bytes are
/// distributed unlike those before it, so that each block gets entropy tables that fit
/// it. Levels from [`Level::Better`] up cut blocks short.
fn block_len(level: Level, ahead: &[u8]) -> usize {
    if !matches!(
        level,
        Level::Better | Level::Best | Level::Strong | Level::Max
    ) {
        return ahead.len();
    }
    let count = |chunk: &[u8]| {
        // Four tables: equal bytes in a row would wait on each other in one.
        let mut hist = [[0u32; 256]; 4];
        for group in chunk.as_chunks::<{ 4 * SPLIT_STEP }>().0 {
            for (h, &b) in hist.iter_mut().zip(group.iter().step_by(SPLIT_STEP)) {
                h[usize::from(b)] += 1;
            }
        }
        let [mut sum, b, c, d] = hist;
        for (((s, b), c), d) in sum.iter_mut().zip(&b).zip(&c).zip(&d) {
            *s += b + c + d;
        }
        sum
    };
    let each = (SPLIT_CHUNK / SPLIT_STEP) as u64;
    let mut chunks = ahead.as_chunks::<SPLIT_CHUNK>().0.iter();
    let Some(first) = chunks.next() else {
        return ahead.len();
    };
    let mut past = count(first);
    let mut seen = each;
    // The first chunks are too few to tell a change from their own variation.
    let mut margin = 3;
    for (i, chunk) in chunks.enumerate() {
        let new = count(chunk);
        // The distance between both distributions, scaled by both counts.
        let apart: u64 = past
            .iter()
            .zip(&new)
            .map(|(&p, &n)| (u64::from(p) * each).abs_diff(u64::from(n) * seen))
            .sum();
        if apart >= seen * each * (12 + margin) / 16 {
            return (i + 1) * SPLIT_CHUNK;
        }
        for (p, n) in past.iter_mut().zip(&new) {
            *p += n;
        }
        seen += each;
        margin = margin.saturating_sub(1);
    }
    ahead.len()
}

/// Writes a frame header at the end of `out`. Returns its length.
fn frame_header(
    out: &mut [u8; HEADER_MAX],
    pledged: Option<u64>,
    window_log: u32,
    checksum: bool,
    dict: u32,
) -> usize {
    let mut h = [0u8; HEADER_MAX];
    h[..4].copy_from_slice(&MAGIC.to_le_bytes());
    let descriptor = ((window_log - 10) << 3) as u8;
    let mut n = 5;
    // The identifier of the dictionary, none for zero, in the fewest bytes.
    let (id_flag, id_len) = match dict {
        0 => (0, 0),
        1..=0xFF => (1, 1),
        0x100..=0xFFFF => (2, 2),
        _ => (3, 4),
    };
    let id = |h: &mut [u8; HEADER_MAX], n: &mut usize| {
        h[*n..*n + id_len].copy_from_slice(&dict.to_le_bytes()[..id_len]);
        *n += id_len;
    };
    match pledged {
        None => {
            h[n] = descriptor;
            n += 1;
            id(&mut h, &mut n);
        }
        Some(size) => {
            let single = size <= 1 << window_log;
            if !single {
                h[n] = descriptor;
                n += 1;
            }
            id(&mut h, &mut n);
            let (flag, field, len) = if size < 256 && single {
                (0, size, 1)
            } else if (256..65536 + 256).contains(&size) {
                (1, size - 256, 2)
            } else if size <= u64::from(u32::MAX) {
                (2, size, 4)
            } else {
                (3, size, 8)
            };
            h[4] = flag << 6 | u8::from(single) << 5;
            h[n..n + len].copy_from_slice(&field.to_le_bytes()[..len]);
            n += len;
        }
    }
    h[4] |= u8::from(checksum) << 2 | id_flag;
    out[HEADER_MAX - n..].copy_from_slice(&h[..n]);
    n
}

/// The tables and buffers of an encoder, kept between frames. A reused encoder writes
/// the same bytes as a new one.
///
/// The memory of a frame is bounded by its level: two windows and a block of input, the
/// hash tables, and the sequences, literals and output of one block. A shorter frame
/// takes less.
pub struct Encoder {
    core: Core,
    /// The long-distance matches of [`Level::Strong`] and [`Level::Max`].
    far: far::Table,
    /// The input not yet written and the window before it.
    buf: Vec<u8>,
    /// End of the input already written as blocks.
    done: usize,
    /// Stream position of `buf[0]`, modulo 2^32.
    base: u32,
    total: u64,
    pledged: Option<u64>,
    started: bool,
    checksum: bool,
    hash: Xxh64,
}

impl Default for Encoder {
    fn default() -> Self {
        Encoder::new(Level::default())
    }
}

impl Encoder {
    /// Creates an encoder for any CPU.
    pub fn new(level: Level) -> Self {
        Self::with_kernels(level, &Kernels::PORTABLE)
    }

    fn with_kernels(level: Level, kernels: &'static Kernels) -> Self {
        Encoder {
            core: Core::new(level, kernels),
            far: far::Table::default(),
            buf: Vec::new(),
            done: 0,
            base: 0,
            total: 0,
            pledged: None,
            started: false,
            checksum: false,
            hash: Xxh64::new(),
        }
    }

    /// Creates an encoder with x86-64-v3 block loops.
    ///
    /// # Safety
    ///
    /// The CPU and operating environment must support AVX, AVX2, BMI1, BMI2, FMA,
    /// LZCNT, MOVBE and POPCNT.
    #[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
    #[target_feature(enable = "avx,avx2,bmi1,bmi2,fma,lzcnt,movbe,popcnt")]
    pub fn new_x86_64_v3(level: Level) -> Self {
        Self::with_kernels(
            level,
            &Kernels {
                fast_small: |buf, start, end, base, window, table, parsed| {
                    fast::<_, true>(buf, start, end, base, window, table, parsed)
                },
                fast_window: |buf, start, end, base, window, table, parsed| {
                    fast::<_, true>(buf, start, end, base, window, table, parsed)
                },
                light: |buf, start, end, base, window, table, parsed| {
                    light::<true>(buf, start, end, base, window, table, parsed)
                },
                better: |buf, start, end, base, window, short, long, parsed| {
                    better::<0, false, true>(buf, start, end, base, window, short, long, parsed)
                },
                better_half: |buf, start, end, base, window, short, long, parsed| {
                    better::<BETTER_HALF, true, true>(
                        buf, start, end, base, window, short, long, parsed,
                    )
                },
                better_full: |buf, start, end, base, window, short, long, parsed| {
                    better::<BETTER_FULL, false, true>(
                        buf, start, end, base, window, short, long, parsed,
                    )
                },
                better_kept: |buf, start, end, base, window, short, long, parsed| {
                    better::<BETTER_FULL, true, true>(
                        buf, start, end, base, window, short, long, parsed,
                    )
                },
                best: |buf, start, end, base, window, rows, parsed| {
                    best::<false, false>(
                        buf,
                        start,
                        end,
                        base,
                        window,
                        rows,
                        parsed,
                        |row, tag, tries| candidates_v3(row, tag, tries),
                    )
                },
                best_full: |buf, start, end, base, window, rows, parsed| {
                    best::<true, false>(
                        buf,
                        start,
                        end,
                        base,
                        window,
                        rows,
                        parsed,
                        |row, tag, tries| candidates_v3(row, tag, tries),
                    )
                },
                strong: |buf, start, end, base, window, rows, parsed| {
                    best::<false, true>(
                        buf,
                        start,
                        end,
                        base,
                        window,
                        rows,
                        parsed,
                        |row, tag, tries| candidates_v3(row, tag, tries),
                    )
                },
                sequences: |ent, s, stage, policy, out| {
                    ent.sequences::<true>(s, stage, policy, out)
                },
                huffman: |t, s, out| huf_streams(t, s, out),
                dict: |r, buf, start, end, short, long, parsed| {
                    dict::search(r, buf, start, end, short, long, parsed)
                },
            },
        )
    }

    pub fn level(&self) -> Level {
        self.core.level
    }

    /// Whether frames end with a checksum of their content: off at first.
    pub fn checksum(&self) -> bool {
        self.checksum
    }

    /// Sets whether the frames written from now on end with a checksum of their content,
    /// which a decoder verifies: the low 32 bits of its XXH64.
    pub fn set_checksum(&mut self, on: bool) {
        self.checksum = on;
    }

    /// As [`Encoder::set_checksum`].
    pub fn with_checksum(mut self, on: bool) -> Self {
        self.checksum = on;
        self
    }

    /// Heap bytes retained: what keeping this encoder costs.
    pub fn size(&self) -> usize {
        self.core.size() + self.far.size() + self.buf.capacity()
    }

    /// Frees every buffer if more than `max` bytes are retained.
    pub fn trim(&mut self, max: usize) {
        if self.size() > max {
            *self =
                Self::with_kernels(self.core.level, self.core.kernels).with_checksum(self.checksum);
        }
    }

    /// Appends to `dst` the frame of `src`, the one a `Writer` pledged `src.len()`
    /// bytes writes. `src` is not copied.
    pub fn compress(&mut self, src: &[u8], dst: &mut Vec<u8>) {
        self.frame(Some(src.len() as u64), src, dst);
    }

    /// Appends to `dst` the frame of `src` that declares no size, the one a `Writer`
    /// without a pledge writes. `src` is not copied.
    pub fn compress_unsized(&mut self, src: &[u8], dst: &mut Vec<u8>) {
        self.frame(None, src, dst);
    }

    /// Appends to `dst` the frame of `src` that starts from `dict`, at the level `dict`
    /// was prepared for, whatever the level of this encoder. The frame declares its size
    /// and names the dictionary, which a decoder needs; an empty frame names none.
    /// `src` is not copied, and nothing is done that grows with the dictionary.
    pub fn compress_with_dictionary(
        &mut self,
        dict: &EncoderDictionary,
        src: &[u8],
        dst: &mut Vec<u8>,
    ) {
        self.begin(Some(src.len() as u64));
        if src.is_empty() {
            dst.extend_from_slice(&self.empty()[..self.empty_len()]);
            return;
        }
        let d = &*dict.0;
        let own = core::mem::replace(&mut self.core.level, d.level);
        self.started = true;
        let first = src.len().min(BLOCK_MAX);
        self.core
            .reset_with((src.len() <= BLOCK_MAX).then_some(first), d);
        let need = OFF + 3 + first + 8;
        grow_block(&mut self.core.blk, need, OFF + 3 + BLOCK_MAX + 8, 0);
        let mut h = [0u8; HEADER_MAX];
        let window_log = d.level.params().window_log;
        let mut header = frame_header(&mut h, self.pledged, window_log, self.checksum, dict.id());
        self.core.blk[OFF - header..OFF].copy_from_slice(&h[HEADER_MAX - header..]);
        let mut at = 0;
        while at < src.len() {
            let end = src.len().min(at + BLOCK_MAX);
            let reach = d.reach(end);
            let mut n = self
                .core
                .block(src, at, end, 0, end == src.len(), Some(&reach));
            if self.checksum {
                self.hash.update(&src[at..end]);
                if end == src.len() {
                    n += self.trailer(n);
                }
            }
            dst.extend_from_slice(&self.core.blk[OFF - header..OFF + n]);
            header = 0;
            at = end;
        }
        self.core.level = own;
    }

    fn frame(&mut self, pledged: Option<u64>, src: &[u8], dst: &mut Vec<u8>) {
        self.begin(pledged);
        if src.is_empty() {
            dst.extend_from_slice(&self.empty()[..self.empty_len()]);
            return;
        }
        let len = Some(src.len() as u64);
        let mut header = self.open(src.len().min(BLOCK_MAX), src.len() <= BLOCK_MAX, len);
        let mut at = 0;
        while at < src.len() {
            let end = at + next_block(self.core.level, &src[at..], at as u32);
            // Positions wrap as they do in a stream.
            let mut n = self
                .core
                .plain_block(&mut self.far, src, at, end, 0, end == src.len());
            if self.checksum {
                self.hash.update(&src[at..end]);
                if end == src.len() {
                    n += self.trailer(n);
                }
            }
            dst.extend_from_slice(&self.core.blk[OFF - header..OFF + n]);
            header = 0;
            at = end;
        }
    }

    fn begin(&mut self, pledged: Option<u64>) {
        self.buf.clear();
        self.done = 0;
        self.base = 0;
        self.total = 0;
        self.pledged = pledged;
        self.started = false;
        if self.checksum {
            self.hash = Xxh64::new();
        }
    }

    /// The frame of no content, and its length.
    fn empty(&self) -> [u8; 13] {
        let mut f = [0u8; 13];
        f[..9].copy_from_slice(&EMPTY);
        f[4] |= u8::from(self.checksum) << 2;
        f[9..].copy_from_slice(&(Xxh64::new().finish() as u32).to_le_bytes());
        f
    }

    fn empty_len(&self) -> usize {
        if self.checksum { 13 } else { 9 }
    }

    /// Writes the checksum after the last block, of `n` bytes. Returns its length.
    fn trailer(&mut self, n: usize) -> usize {
        let sum = (self.hash.finish() as u32).to_le_bytes();
        self.core.blk[OFF + n..OFF + n + 4].copy_from_slice(&sum);
        4
    }

    /// Bytes of input held at most.
    #[cfg(feature = "std")]
    fn capacity(&self) -> usize {
        (2 << self.core.level.params().window_log) + BLOCK_MAX
    }

    /// Writes the header before [`OFF`] and returns its length. `len` is the frame
    /// length if known. `first` bounds the first block size, and `last` marks a single block.
    fn open(&mut self, first: usize, last: bool, len: Option<u64>) -> usize {
        self.started = true;
        let only = last.then_some(first);
        self.core.reset(only, len);
        if matches!(self.core.level, Level::Strong | Level::Max) {
            self.far.reset(only);
        }
        let mut window_log = self.core.level.params().window_log;
        // A frame that declares no size still tells a decoder how little it needs.
        if let (None, Some(n)) = (self.pledged, only) {
            window_log = ceil_log2(n as u64).max(10);
        }
        let need = OFF + 3 + first + 8;
        grow_block(&mut self.core.blk, need, OFF + 3 + BLOCK_MAX + 8, 0);
        let mut h = [0u8; HEADER_MAX];
        let n = frame_header(&mut h, self.pledged, window_log, self.checksum, 0);
        self.core.blk[OFF - n..OFF].copy_from_slice(&h[HEADER_MAX - n..]);
        n
    }
}

#[cfg(feature = "std")]
impl Encoder {
    fn emit<W: Write>(&mut self, w: &mut W, end: usize, last: bool) -> io::Result<()> {
        let header = if self.started {
            0
        } else {
            self.open(end - self.done, last, self.pledged)
        };
        let mut n =
            self.core
                .plain_block(&mut self.far, &self.buf, self.done, end, self.base, last);
        if self.checksum {
            self.hash.update(&self.buf[self.done..end]);
            if last {
                n += self.trailer(n);
            }
        }
        self.done = end;
        w.write_all(&self.core.blk[OFF - header..OFF + n])
    }

    fn feed<W: Write>(&mut self, w: &mut W, mut data: &[u8]) -> io::Result<()> {
        let cap = self.capacity();
        // Saturating: only zero means empty.
        self.total = self.total.saturating_add(data.len() as u64);
        while !data.is_empty() {
            if self.buf.len() == cap {
                // Every block is written but the last, so two windows precede it.
                let shift = self.done - (cap - BLOCK_MAX) / 2;
                self.buf.copy_within(shift.., 0);
                self.buf.truncate(self.buf.len() - shift);
                self.done -= shift;
                self.base = self.base.wrapping_add(shift as u32);
            }
            let take = data.len().min(cap - self.buf.len());
            let need = self.buf.len() + take;
            if need > self.buf.capacity() {
                let target = need.max(2 * self.buf.capacity()).min(cap);
                self.buf.reserve_exact(target - self.buf.len());
            }
            self.buf.extend_from_slice(&data[..take]);
            data = &data[take..];
            // A block is written once it is known not to be the last.
            while self.buf.len() - self.done > BLOCK_MAX {
                let pos = self.base.wrapping_add(self.done as u32);
                let len = next_block(self.core.level, &self.buf[self.done..], pos);
                self.emit(w, self.done + len, false)?;
            }
        }
        Ok(())
    }

    fn end<W: Write>(&mut self, w: &mut W) -> io::Result<()> {
        if self.total == 0 {
            return w.write_all(&self.empty()[..self.empty_len()]);
        }
        // The input left may cross the end of a job.
        let pos = self.base.wrapping_add(self.done as u32);
        let len = next_block(self.core.level, &self.buf[self.done..], pos);
        if self.done + len < self.buf.len() {
            self.emit(w, self.done + len, false)?;
        }
        self.emit(w, self.buf.len(), true)
    }
}

/// Writes one frame to `W`, one write per block: of 128 KiB of input or less.
///
/// With a pledged size the frame header declares it, and writing more, or finishing
/// with less, is an error: [`io::ErrorKind::InvalidInput`]. Finishing with nothing
/// written yields an empty frame whatever was pledged. Without a pledge the header
/// declares no size, except in an empty frame.
///
/// [`Write::flush`] flushes `W` and no pending input: where blocks end does not depend
/// on the calls made. After an error the frame is lost.
#[cfg(feature = "std")]
pub struct Writer<W: Write> {
    w: W,
    enc: Encoder,
    failed: bool,
}

#[cfg(feature = "std")]
impl<W: Write> Writer<W> {
    /// A writer at the default level.
    pub fn new(w: W, pledged: Option<u64>) -> Self {
        Writer::with_state(w, pledged, Encoder::default())
    }

    /// A writer at the level of `state`.
    pub fn with_state(w: W, pledged: Option<u64>, mut state: Encoder) -> Self {
        state.begin(pledged);
        if let Some(p) = pledged {
            let cap = state.capacity() as u64;
            let want = p.min(cap) as usize;
            if want > state.buf.capacity() {
                state.buf.reserve_exact(want);
            }
        }
        Writer {
            w,
            enc: state,
            failed: false,
        }
    }

    /// Ends the frame.
    pub fn finish(mut self) -> io::Result<(W, Encoder)> {
        if self.failed {
            return Err(io::Error::other("zstd frame abandoned after an error"));
        }
        if let Some(p) = self.enc.pledged
            && self.enc.total != p
            && self.enc.total != 0
        {
            return Err(pledge_error());
        }
        self.enc.end(&mut self.w)?;
        Ok((self.w, self.enc))
    }

    /// Sets whether the frame ends with a checksum, as [`Encoder::set_checksum`] does: the
    /// state keeps the setting. Without effect once bytes were written.
    pub fn checksum(mut self, on: bool) -> Self {
        if self.enc.total == 0 {
            self.enc.set_checksum(on);
            self.enc.hash = Xxh64::new();
        }
        self
    }

    /// Abandons the frame.
    pub fn into_state(self) -> Encoder {
        self.enc
    }

    pub fn get_ref(&self) -> &W {
        &self.w
    }
}

#[cfg(feature = "std")]
fn pledge_error() -> io::Error {
    io::Error::new(
        io::ErrorKind::InvalidInput,
        "zstd input differs from the pledged size",
    )
}

#[cfg(feature = "std")]
impl<W: Write> Write for Writer<W> {
    fn write(&mut self, data: &[u8]) -> io::Result<usize> {
        if self.failed {
            return Err(io::Error::other("zstd frame abandoned after an error"));
        }
        if let Some(p) = self.enc.pledged
            && p - self.enc.total.min(p) < data.len() as u64
        {
            self.failed = true;
            return Err(pledge_error());
        }
        // Failed until it returns: an error, or a panic of the sink, loses the frame.
        self.failed = true;
        self.enc.feed(&mut self.w, data)?;
        self.failed = false;
        Ok(data.len())
    }

    fn flush(&mut self) -> io::Result<()> {
        if self.failed {
            return Err(io::Error::other("zstd frame abandoned after an error"));
        }
        self.w.flush().inspect_err(|_| self.failed = true)
    }
}

/// The frame of `src` at the default level, declaring its size.
pub fn compress(src: &[u8]) -> Vec<u8> {
    let mut dst = Vec::new();
    Encoder::default().compress(src, &mut dst);
    dst
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests {
    use super::*;
    use alloc::vec;

    /// A frame of one compressed block, decoded by this crate and by the C library.
    fn decoded(literals: &[u8], seqs: &[Seq], len: usize) -> Vec<u8> {
        let mut ent = Entropy::new();
        let mut body = vec![0u8; 3 * BLOCK_MAX];
        let (a, _) = ent
            .literals(literals, &mut body, false, huf_streams)
            .unwrap();
        let (b, _) = ent
            .sequences::<false>(
                &mut seqs.to_vec(),
                SeqStage::Codes,
                RATIO_TABLES,
                &mut body[a..],
            )
            .unwrap();
        let mut h = [0u8; HEADER_MAX];
        let n = frame_header(&mut h, Some(len as u64), 19, false, 0);
        let mut frame = h[HEADER_MAX - n..].to_vec();
        frame.extend(&(1 | 2 << 1 | ((a + b) as u32) << 3).to_le_bytes()[..3]);
        frame.extend(&body[..a + b]);
        let out = crate::Decoder::new().decode_to_vec(&frame, len).unwrap();
        assert!(out == zstd::stream::decode_all(&frame[..]).unwrap());
        out
    }

    /// Trimming keeps the loops an encoder was built with, and its checksum setting.
    #[test]
    fn trim_keeps_kernels() {
        static OTHER: Kernels = Kernels::PORTABLE;
        let mut enc = Encoder::with_kernels(Level::Better, &OTHER).with_checksum(true);
        let src: Vec<u8> = (0..300_000u32)
            .map(|i| (i.wrapping_mul(i) >> 9) as u8)
            .collect();
        let mut f = Vec::new();
        enc.compress(&src, &mut f);
        assert!(enc.size() > 0);
        enc.trim(0);
        assert_eq!(enc.size(), Encoder::new(Level::Better).size());
        assert!(core::ptr::eq(enc.core.kernels, &OTHER));
        assert!(enc.checksum());
    }

    /// More sequences than the two-byte count holds.
    #[test]
    fn long_sequence_count() {
        let mut seqs = vec![Seq::make::<false>(0, 3, 4); 33_000];
        seqs[0] = Seq::make::<false>(1, 3, 4);
        assert!(decoded(b"x", &seqs, 99_001) == vec![b'x'; 99_001]);
    }

    /// Counts that follow Fibonacci make the deepest tree: codes are cut to 11 bits.
    #[test]
    fn deep_huffman_tree() {
        let mut lits = Vec::new();
        let (mut a, mut b) = (1usize, 1usize);
        for s in 0..24u8 {
            lits.resize(lits.len() + a, s);
            (a, b) = (b, a + b);
        }
        let mut x = 1u64;
        for i in (1..lits.len()).rev() {
            x = x
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            lits.swap(i, (x >> 33) as usize % (i + 1));
        }
        let mut huf = HufEnc::new();
        huf.build(&histogram(&lits)).unwrap();
        let kraft: u32 = (0..24).map(|s| 1 << (HUF_MAX - (huf.tab[s] >> 16))).sum();
        assert_eq!(kraft, 1 << HUF_MAX);
        assert!(decoded(&lits, &[], lits.len()) == lits);
    }

    /// All 57 extra bits (16 literal length, 15 match length, 26 offset) follow
    /// the state bits intact for every initial bit alignment.
    #[test]
    fn widest_sequence() {
        let (ll, ml, of) = (65_536 + 0x1234, 32_771 + 0x2345, (1 << 26) + 0x2AB_CDEF);
        for seq in [
            Seq::make::<false>(ll, ml, of),
            Seq::make::<true>(ll, ml, of),
        ] {
            let bits = u32::from(seq.codes[3]);
            assert_eq!(bits, 57);
            let extra = u64::from(seq.extra_lo) | u64::from(seq.extra_hi) << 32;
            for pending in 0..8 {
                let mut buf = [0u8; 24];
                let mut sink = Sink::new(&mut buf);
                sink.add(0x55 & ((1 << pending) - 1), pending);
                seq.write::<false>(0b101, 3, &mut sink);
                let n = sink.finish(false).unwrap();
                let mut word = [0u8; 16];
                word[..n].copy_from_slice(&buf[..n]);
                let got = u128::from_le_bytes(word) >> pending;
                assert_eq!(got & 7, 0b101, "pending {pending}");
                assert_eq!((got >> 3) as u64 & ((1 << bits) - 1), extra, "{pending}");
            }
        }
    }
}
