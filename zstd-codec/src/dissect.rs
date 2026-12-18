//! [`Frame::dissect`] records block boundaries, literals and sequences section headers,
//! and sequences. [`Frame::rebuild`] uses the saved tables and decoded content to
//! regenerate the Huffman and FSE bitstreams, block sizes and optional checksum.
//!
//! For fixed content, tables and sequences, byte-for-byte reconstruction depends on
//! the initial FSE states. Like libzstd, this crate starts each sequence stream in
//! the first state for its last symbol. That state has the widest transition for
//! the symbol. Initialization writes no transition bits.

use alloc::vec::Vec;

use crate::encode::{FseEnc, Sink, huf_stream, huf_streams};
use crate::{
    DEFAULT_LOG, Error, LIMITS, LL_BASE, LL_BITS, LL_DEFAULT, MAGIC, ML_BASE, ML_BITS, ML_DEFAULT,
    OF_DEFAULT, header_len, xxh64,
};

/// A run of literals from the decoded content followed by a match.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct Sequence {
    /// Number of literal bytes before the match.
    pub lit: u32,
    /// Values 1, 2 and 3 select the first, second and third repeat offsets. When `lit`
    /// is zero, they select the second, the third and the first minus one, respectively.
    /// Larger values encode the match distance plus 3.
    pub off: u32,
    /// Match length in bytes, at least 3.
    pub len: u32,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Block {
    /// Number of bytes stored verbatim.
    Raw(u32),
    /// Repeated byte and run length in bytes.
    Rle(u8, u32),
    Compressed {
        /// Literals section header and any Huffman tree description or RLE byte.
        literals: Vec<u8>,
        /// Sequences section header, including the count, modes and table descriptions.
        tables: Vec<u8>,
        sequences: Vec<Sequence>,
    },
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Frame {
    /// The magic number and frame header.
    pub header: Vec<u8>,
    pub blocks: Vec<Block>,
    /// Whether the content checksum follows the last block.
    pub checksum: bool,
}

impl Block {
    /// Decoded block length in bytes.
    pub fn content_len(&self) -> Result<usize, Error> {
        Ok(match self {
            Block::Raw(len) | Block::Rle(_, len) => *len as usize,
            Block::Compressed {
                literals,
                sequences,
                ..
            } => {
                let mut len = lits_header(literals)?.regen;
                for s in sequences {
                    len = len.checked_add(s.len as usize).ok_or(Error::Corrupt)?;
                }
                len
            }
        })
    }
}

const RAW: u8 = 0;
const RLE: u8 = 1;
const COMPRESSED: u8 = 2;
const TREELESS: u8 = 3;

const PREDEFINED: u8 = 0;
const SINGLE: u8 = 1;
const DESCRIBED: u8 = 2;
const REPEAT: u8 = 3;

/// Reads bits backward from the end marker.
struct Back<'a> {
    s: &'a [u8],
    /// Bits remaining below the marker. Negative after a read past the start.
    pos: i64,
}

impl<'a> Back<'a> {
    fn new(s: &'a [u8]) -> Result<Self, Error> {
        let last = *s.last().ok_or(Error::Corrupt)?;
        if last == 0 {
            return Err(Error::Corrupt);
        }
        let pos = 8 * (s.len() as i64 - 1) + i64::from(7 - last.leading_zeros());
        Ok(Back { s, pos })
    }

    /// The next `n` bits, at most 32. Bits before the start read as zeros.
    #[inline]
    fn read(&mut self, n: u32) -> u32 {
        let lo = self.pos - i64::from(n);
        if lo >= 0 {
            // An 8-byte word starting at byte `lo / 8` covers all `n` bits
            // because `lo % 8 + n <= 39`.
            let at = (lo >> 3) as usize;
            let word = match self.s.get(at..).and_then(|s| s.first_chunk::<8>()) {
                Some(&w) => u64::from_le_bytes(w),
                None => {
                    let mut w = [0u8; 8];
                    for (i, x) in w.iter_mut().enumerate() {
                        *x = self.s.get(at + i).copied().unwrap_or(0);
                    }
                    u64::from_le_bytes(w)
                }
            };
            self.pos = lo;
            return ((word >> (lo & 7)) & ((1u64 << n) - 1)) as u32;
        }
        let mut v = 0u32;
        for i in (lo.max(0)..self.pos).rev() {
            let bit = self
                .s
                .get((i >> 3) as usize)
                .map_or(0, |b| (b >> (i & 7)) & 1);
            v |= u32::from(bit) << (i - lo);
        }
        self.pos = lo;
        v
    }
}

/// Reads bits forward, low bit first.
struct Fwd<'a> {
    s: &'a [u8],
    pos: usize,
}

impl Fwd<'_> {
    fn peek(&self, n: u32) -> u32 {
        let mut v = 0u32;
        for i in 0..n as usize {
            let at = self.pos + i;
            let bit = self.s.get(at >> 3).map_or(0, |b| (b >> (at & 7)) & 1);
            v |= u32::from(bit) << i;
        }
        v
    }

    fn skip(&mut self, n: u32) -> Result<(), Error> {
        self.pos += n as usize;
        if self.pos > 8 * self.s.len() {
            return Err(Error::Corrupt);
        }
        Ok(())
    }

    fn read(&mut self, n: u32) -> Result<u32, Error> {
        let v = self.peek(n);
        self.skip(n)?;
        Ok(v)
    }
}

fn highbit(v: u32) -> u32 {
    31 - (v | 1).leading_zeros()
}

/// Reads normalized counts as in libzstd's `FSE_readNCount`, with at most `symbols`
/// symbols and an accuracy log of at most `max_log`. Returns the counts, accuracy log
/// and number of bytes consumed.
fn read_ncount(b: &[u8], max_log: u32, symbols: usize) -> Result<(Vec<i16>, u32, usize), Error> {
    let mut r = Fwd { s: b, pos: 0 };
    let log = r.read(4)? + 5;
    if log > max_log {
        return Err(Error::Corrupt);
    }
    let mut counts = alloc::vec![0i16; symbols];
    let mut remaining = (1i32 << log) + 1;
    let mut threshold = 1i32 << log;
    let mut bits = log + 1;
    let mut sym = 0usize;
    let mut zero = false;
    while remaining > 1 && sym < symbols {
        if zero {
            loop {
                let f = r.read(2)? as usize;
                sym += f;
                if f != 3 {
                    break;
                }
            }
            if sym >= symbols {
                return Err(Error::Corrupt);
            }
        }
        let max = (2 * threshold - 1) - remaining;
        let low = r.peek(bits - 1) as i32;
        let mut count = if low < max {
            r.skip(bits - 1)?;
            low
        } else {
            let v = r.peek(bits) as i32;
            r.skip(bits)?;
            if v >= threshold { v - max } else { v }
        };
        count -= 1;
        remaining -= count.abs();
        *counts.get_mut(sym).ok_or(Error::Corrupt)? = count as i16;
        sym += 1;
        zero = count == 0;
        while remaining < threshold && bits > 1 {
            bits -= 1;
            threshold >>= 1;
        }
    }
    if remaining != 1 {
        return Err(Error::Corrupt);
    }
    Ok((counts, log, r.pos.div_ceil(8)))
}

/// Each FSE state maps to a symbol, a bit count and a base for the next state.
#[derive(Clone)]
struct Dec {
    log: u32,
    cells: Vec<(u8, u8, u16)>,
}

impl Dec {
    fn build(counts: &[i16], log: u32) -> Result<Self, Error> {
        let size = 1usize << log;
        let mut sym = alloc::vec![0u8; size];
        let mut next = alloc::vec![0u32; counts.len()];
        let mut high = size;
        for (s, &c) in counts.iter().enumerate() {
            if c == -1 {
                high = high.checked_sub(1).ok_or(Error::Corrupt)?;
                sym[high] = s as u8;
                next[s] = 1;
            } else {
                next[s] = u32::try_from(c).map_err(|_| Error::Corrupt)?;
            }
        }
        let step = (size >> 1) + (size >> 3) + 3;
        let mut pos = 0usize;
        for (s, &c) in counts.iter().enumerate() {
            for _ in 0..c.max(0) {
                sym[pos] = s as u8;
                loop {
                    pos = (pos + step) & (size - 1);
                    if pos < high {
                        break;
                    }
                }
            }
        }
        let mut cells = Vec::with_capacity(size);
        for &s in &sym {
            let n = next.get_mut(usize::from(s)).ok_or(Error::Corrupt)?;
            let nb = log - highbit(*n);
            let base = (*n << nb).wrapping_sub(size as u32);
            *n += 1;
            cells.push((s, nb as u8, base as u16));
        }
        Ok(Dec { log, cells })
    }

    fn single(s: u8) -> Self {
        Dec {
            log: 0,
            cells: alloc::vec![(s, 0, 0)],
        }
    }

    fn sym(&self, st: u32) -> Result<u8, Error> {
        self.cells
            .get(st as usize)
            .map(|c| c.0)
            .ok_or(Error::Corrupt)
    }

    fn update(&self, st: &mut u32, r: &mut Back) -> Result<(), Error> {
        let &(_, nb, base) = self.cells.get(*st as usize).ok_or(Error::Corrupt)?;
        *st = u32::from(base) + r.read(u32::from(nb));
        Ok(())
    }
}

/// A literals section header.
struct Lits {
    kind: u8,
    streams: usize,
    regen: usize,
    /// Compressed size in bytes, including any tree description.
    comp: usize,
    /// Header length in bytes, excluding the tree description.
    len: usize,
}

fn lits_header(b: &[u8]) -> Result<Lits, Error> {
    let byte = |i: usize| b.get(i).map(|&v| v as usize).ok_or(Error::Corrupt);
    let b0 = byte(0)?;
    let kind = (b0 & 3) as u8;
    let format = b0 >> 2 & 3;
    if kind == RAW || kind == RLE {
        let (len, regen) = match format {
            0 | 2 => (1, b0 >> 3),
            1 => (2, b0 >> 4 | byte(1)? << 4),
            _ => (3, b0 >> 4 | byte(1)? << 4 | byte(2)? << 12),
        };
        let comp = if kind == RAW { regen } else { 1 };
        return Ok(Lits {
            kind,
            streams: 1,
            regen,
            comp,
            len,
        });
    }
    let (len, bits) = match format {
        0 | 1 => (3, 10),
        2 => (4, 14),
        _ => (5, 18),
    };
    let mut v = 0u64;
    for i in (0..len).rev() {
        v = v << 8 | byte(i)? as u64;
    }
    let mask = (1u64 << bits) - 1;
    Ok(Lits {
        kind,
        streams: if format == 0 { 1 } else { 4 },
        regen: (v >> 4 & mask) as usize,
        comp: (v >> (4 + bits) & mask) as usize,
        len,
    })
}

/// Length of the Huffman tree description at the start of `b`.
fn tree_len(b: &[u8]) -> Result<usize, Error> {
    let h = usize::from(*b.first().ok_or(Error::Corrupt)?);
    Ok(if h < 128 {
        1 + h
    } else {
        1 + (h - 127).div_ceil(2)
    })
}

/// Reconstructs Huffman codes as in libzstd's `HUF_readCTable`.
/// Each entry holds the code in the low 16 bits and its length in the high 16.
fn huf_table(desc: &[u8]) -> Result<[u32; 256], Error> {
    let h = usize::from(*desc.first().ok_or(Error::Corrupt)?);
    let mut w = Vec::with_capacity(256);
    if h >= 128 {
        for i in 0..h - 127 {
            let b = *desc.get(1 + i / 2).ok_or(Error::Corrupt)?;
            w.push(if i % 2 == 0 { b >> 4 } else { b & 15 });
        }
    } else {
        let body = desc.get(1..1 + h).ok_or(Error::Corrupt)?;
        let (counts, log, used) = read_ncount(body, 6, 13)?;
        let t = Dec::build(&counts, log)?;
        let mut r = Back::new(body.get(used..).ok_or(Error::Corrupt)?)?;
        let mut st = [r.read(log), r.read(log)];
        loop {
            for i in 0..2 {
                w.push(t.sym(st[i])?);
                t.update(&mut st[i], &mut r)?;
                if r.pos < 0 {
                    w.push(t.sym(st[1 - i])?);
                    break;
                }
            }
            if r.pos < 0 {
                break;
            }
            if w.len() > 255 {
                return Err(Error::Corrupt);
            }
        }
    }
    let total: u32 = w
        .iter()
        .filter(|&&x| x > 0)
        .map(|&x| 1u32 << (x - 1).min(15))
        .sum();
    if total == 0 {
        return Err(Error::Corrupt);
    }
    let log = highbit(total) + 1;
    let rest = (1u32 << log) - total;
    if log > 11 || !rest.is_power_of_two() || w.len() > 255 {
        return Err(Error::Corrupt);
    }
    w.push((highbit(rest) + 1) as u8);
    let mut nb = [0u32; 256];
    let mut per_rank = [0u32; 13];
    for (s, &x) in w.iter().enumerate() {
        if x > 0 {
            let n = (log + 1).checked_sub(u32::from(x)).ok_or(Error::Corrupt)?;
            nb[s] = n;
            per_rank[n as usize] += 1;
        }
    }
    let mut val = [0u32; 13];
    let mut min = 0u32;
    for n in (1..=log as usize).rev() {
        val[n] = min;
        min = (min + per_rank[n]) >> 1;
    }
    let mut tab = [0u32; 256];
    for (s, &n) in nb.iter().enumerate().take(w.len()) {
        if n > 0 {
            tab[s] = val[n as usize] | n << 16;
            val[n as usize] += 1;
        }
    }
    Ok(tab)
}

/// FSE table mode and parameters for one sequence field.
enum Table {
    Predefined,
    Single(u8),
    Described(Vec<i16>, u32),
    Repeat,
}

/// Returns the sequence count, the literal length, offset and match length tables
/// (in that order), and the header length in bytes.
fn seq_header(b: &[u8]) -> Result<(usize, [Table; 3], usize), Error> {
    let byte = |i: usize| b.get(i).map(|&v| v as usize).ok_or(Error::Corrupt);
    let b0 = byte(0)?;
    let (n, mut pos) = match b0 {
        0..128 => (b0, 1),
        128..255 => ((b0 - 128) << 8 | byte(1)?, 2),
        _ => ((byte(1)? | byte(2)? << 8) + 0x7F00, 3),
    };
    let none = || [Table::Predefined, Table::Predefined, Table::Predefined];
    if n == 0 {
        return Ok((0, none(), pos));
    }
    let modes = byte(pos)?;
    pos += 1;
    if modes & 3 != 0 {
        return Err(Error::Corrupt);
    }
    let mut t = none();
    for (f, slot) in t.iter_mut().enumerate() {
        *slot = match (modes >> (6 - 2 * f) & 3) as u8 {
            PREDEFINED => Table::Predefined,
            SINGLE => {
                pos += 1;
                let s = byte(pos - 1)?;
                if s >= LIMITS[f].1 {
                    return Err(Error::Corrupt);
                }
                Table::Single(s as u8)
            }
            DESCRIBED => {
                let (max_log, codes) = LIMITS[f];
                let desc = b.get(pos..).ok_or(Error::Corrupt)?;
                let (counts, log, used) = read_ncount(desc, max_log, codes)?;
                pos += used;
                Table::Described(counts, log)
            }
            REPEAT => Table::Repeat,
            _ => return Err(Error::Corrupt),
        };
    }
    Ok((n, t, pos))
}

fn default_counts(f: usize) -> &'static [i16] {
    match f {
        0 => &LL_DEFAULT,
        1 => &OF_DEFAULT,
        _ => &ML_DEFAULT,
    }
}

fn le24(b: &[u8]) -> Result<usize, Error> {
    let b = b.get(..3).ok_or(Error::Corrupt)?;
    Ok(usize::from(b[0]) | usize::from(b[1]) << 8 | usize::from(b[2]) << 16)
}

impl Frame {
    /// Returns the structure and byte length of the frame at the start of `src`.
    /// Rejects frames with a dictionary ID field. Does not verify the checksum.
    pub fn dissect(src: &[u8]) -> Result<(Frame, usize), Error> {
        Self::dissect_on(src, 1)
    }

    /// Decodes block sequences on up to `threads` worker threads. The result matches
    /// [`Frame::dissect`], including errors. The calling thread handles all blocks
    /// for `threads <= 1`.
    ///
    /// # Panics
    ///
    /// Panics if the OS cannot start a worker thread.
    #[cfg(feature = "std")]
    pub fn dissect_parallel(src: &[u8], threads: usize) -> Result<(Frame, usize), Error> {
        Self::dissect_on(src, threads)
    }

    fn dissect_on(src: &[u8], threads: usize) -> Result<(Frame, usize), Error> {
        let magic = src.get(..4).ok_or(Error::Corrupt)?;
        if u32::from_le_bytes([magic[0], magic[1], magic[2], magic[3]]) != MAGIC {
            return Err(Error::Corrupt);
        }
        let d = *src.get(4).ok_or(Error::Corrupt)?;
        if d & 3 != 0 {
            return Err(Error::Dictionary);
        }
        let hl = 4 + header_len(d);
        let header = src.get(..hl).ok_or(Error::Corrupt)?.to_vec();
        let checksum = d & 4 != 0;
        let mut pos = hl;
        let mut blocks = Vec::new();
        let mut tables = Decs::default();
        // Each entry holds a block index, sequence bitstream, count and table indices.
        let mut streams = Vec::new();
        loop {
            let bh = le24(src.get(pos..).ok_or(Error::Corrupt)?)?;
            pos += 3;
            let last = bh & 1 != 0;
            let size = bh >> 3;
            match (bh >> 1 & 3) as u8 {
                0 => {
                    src.get(pos..pos + size).ok_or(Error::Corrupt)?;
                    blocks.push(Block::Raw(size as u32));
                    pos += size;
                }
                1 => {
                    blocks.push(Block::Rle(
                        *src.get(pos).ok_or(Error::Corrupt)?,
                        size as u32,
                    ));
                    pos += 1;
                }
                2 => {
                    let body = src.get(pos..pos + size).ok_or(Error::Corrupt)?;
                    let (b, stream) = compressed(body, &mut tables)?;
                    if let Some((stream, n, t)) = stream {
                        streams.push((blocks.len(), stream, n, t));
                    }
                    blocks.push(b);
                    pos += size;
                    if tables.all.len() >= TABLES {
                        decode(&mut streams, &mut tables, &mut blocks, threads)?;
                    }
                }
                _ => return Err(Error::Corrupt),
            }
            if last {
                break;
            }
        }
        if checksum {
            src.get(pos..pos + 4).ok_or(Error::Corrupt)?;
            pos += 4;
        }
        decode(&mut streams, &mut tables, &mut blocks, threads)?;
        Ok((
            Frame {
                header,
                blocks,
                checksum,
            },
            pos,
        ))
    }

    /// Decoded length in bytes, summed over all blocks.
    pub fn content_len(&self) -> Result<usize, Error> {
        self.blocks.iter().try_fold(0usize, |n, b| {
            n.checked_add(b.content_len()?).ok_or(Error::Corrupt)
        })
    }

    /// Appends the rebuilt frame to `out`. Pass the original decoded bytes as `content`.
    pub fn rebuild(&self, content: &[u8], out: &mut Vec<u8>) -> Result<(), Error> {
        self.rebuild_on(content, out, 1)
    }

    /// Encodes blocks on up to `threads` worker threads. This method appends the same
    /// bytes and returns the same errors as [`Frame::rebuild`]. The calling thread
    /// handles all work for `threads <= 1`. Otherwise, an extra thread computes the
    /// optional content checksum.
    ///
    /// # Panics
    ///
    /// Panics if the OS cannot start a worker or checksum thread.
    #[cfg(feature = "std")]
    pub fn rebuild_parallel(
        &self,
        content: &[u8],
        out: &mut Vec<u8>,
        threads: usize,
    ) -> Result<(), Error> {
        self.rebuild_on(content, out, threads)
    }

    /// Leaves `out` as it was on error.
    fn rebuild_on(&self, content: &[u8], out: &mut Vec<u8>, threads: usize) -> Result<(), Error> {
        if self.content_len()? != content.len() {
            return Err(Error::Corrupt);
        }
        let start = out.len();
        let r = self.rebuild_into(content, out, threads);
        if r.is_err() {
            out.truncate(start);
        }
        r
    }

    fn rebuild_into(&self, content: &[u8], out: &mut Vec<u8>, threads: usize) -> Result<(), Error> {
        let checksum = || self.checksum.then(|| xxh64(content) as u32);
        // With at least three threads, one can hash while the others encode blocks.
        #[cfg(feature = "std")]
        let sum = if threads > 2 && self.checksum {
            std::thread::scope(|scope| {
                match std::thread::Builder::new().spawn_scoped(scope, checksum) {
                    Ok(sum) => {
                        let blocks = self.blocks_into(content, out, threads - 1);
                        let sum = sum.join().unwrap_or_else(|e| std::panic::resume_unwind(e));
                        blocks.map(|()| sum)
                    }
                    Err(_) => self.blocks_into(content, out, threads).map(|()| checksum()),
                }
            })?
        } else {
            self.blocks_into(content, out, threads)?;
            checksum()
        };
        #[cfg(not(feature = "std"))]
        let sum = {
            self.blocks_into(content, out, threads)?;
            checksum()
        };
        if let Some(sum) = sum {
            out.extend_from_slice(&sum.to_le_bytes());
        }
        Ok(())
    }

    /// Appends the header and blocks. Blocks can reuse earlier Huffman and FSE tables,
    /// so each batch resolves tables in frame order before workers encode blocks
    /// independently. The next batch inherits the current and predefined tables.
    fn blocks_into(&self, content: &[u8], out: &mut Vec<u8>, threads: usize) -> Result<(), Error> {
        out.extend_from_slice(&self.header);
        let mut hufs: Vec<[u32; 256]> = Vec::new();
        let mut encs = Encs::default();
        let mut jobs = Vec::new();
        let mut pos = 0usize;
        let n = self.blocks.len();
        for (i, b) in self.blocks.iter().enumerate() {
            let mut fse = None;
            if let Block::Compressed {
                literals,
                tables,
                sequences,
            } = b
            {
                let lh = lits_header(literals)?;
                if lh.kind == COMPRESSED {
                    hufs.push(huf_table(literals.get(lh.len..).ok_or(Error::Corrupt)?)?);
                }
                let (n, t, hl) = seq_header(tables)?;
                if hl != tables.len() || n != sequences.len() {
                    return Err(Error::Corrupt);
                }
                if n > 0 {
                    fse = Some(encs.update(t)?);
                }
            }
            jobs.push((b, pos, hufs.len().checked_sub(1), fse));
            pos = pos.checked_add(b.content_len()?).ok_or(Error::Corrupt)?;
            if pos > content.len() {
                return Err(Error::Corrupt);
            }
            if i + 1 == n || hufs.len() + encs.all.len() >= TABLES {
                let all = &encs.all;
                let bodies = map(&jobs, threads, &|&(b, start, huf, fse)| {
                    let huf = huf.and_then(|i| hufs.get(i));
                    let fse = match fse {
                        Some(t) => {
                            let [ll, of, ml] = t.map(|i| all.get(i));
                            let (Some(ll), Some(of), Some(ml)) = (ll, of, ml) else {
                                return Err(Error::Corrupt);
                            };
                            Some([ll, of, ml])
                        }
                        None => None,
                    };
                    encode(b, content, start, huf, fse)
                });
                let mut size = 4;
                for (_, _, body) in bodies.iter().flatten() {
                    size += 3 + body.len();
                }
                out.reserve(size);
                let first = i + 1 - jobs.len();
                for (k, body) in bodies.into_iter().enumerate() {
                    let (kind, size, body) = body?;
                    let last = u32::from(first + k + 1 == n);
                    let h = last | kind << 1 | (size as u32) << 3;
                    out.extend_from_slice(&h.to_le_bytes()[..3]);
                    out.extend_from_slice(&body);
                }
                jobs.clear();
                if hufs.len() > 1 {
                    hufs.drain(..hufs.len() - 1);
                }
                encs.keep_current();
            }
        }
        if pos != content.len() {
            return Err(Error::Corrupt);
        }
        Ok(())
    }
}

/// A block ends the batch when the table count reaches or exceeds this threshold.
/// Table data alone can take roughly 60 MiB, depending on the representation and
/// excluding spare vector capacity. At three new tables per 128 KiB block, the
/// first batch spans over 1 GiB of decoded content.
const TABLES: usize = 1 << 15;

/// Decodes each stream into its block, clears `streams` and retains current and
/// predefined tables.
#[allow(clippy::type_complexity)]
fn decode(
    streams: &mut Vec<(usize, &[u8], usize, [usize; 3])>,
    tables: &mut Decs,
    blocks: &mut [Block],
    threads: usize,
) -> Result<(), Error> {
    let decs = &tables.all;
    let decoded = map(streams, threads, &|&(_, stream, n, t)| {
        let [ll, of, ml] = t.map(|i| decs.get(i));
        let (Some(ll), Some(of), Some(ml)) = (ll, of, ml) else {
            return Err(Error::Corrupt);
        };
        sequences(stream, n, ll, of, ml)
    });
    for (&(i, ..), seqs) in streams.iter().zip(decoded) {
        if let Some(Block::Compressed { sequences, .. }) = blocks.get_mut(i) {
            *sequences = seqs?;
        }
    }
    streams.clear();
    tables.keep_current();
    Ok(())
}

/// Returns the results of `f` in input order. With `std`, up to `threads` workers
/// process contiguous chunks.
fn map<T: Sync, R: Send>(items: &[T], threads: usize, f: &(dyn Fn(&T) -> R + Sync)) -> Vec<R> {
    #[cfg(feature = "std")]
    if threads > 1 && items.len() > 1 {
        let per = items.len().div_ceil(threads.min(items.len()));
        return std::thread::scope(|scope| {
            let runs: Vec<_> = items
                .chunks(per)
                .map(|run| {
                    let work = move || run.iter().map(f).collect::<Vec<R>>();
                    std::thread::Builder::new()
                        .spawn_scoped(scope, work)
                        .map_err(|_| run)
                })
                .collect();
            runs.into_iter()
                .flat_map(|h| match h {
                    Ok(h) => h.join().unwrap_or_else(|e| std::panic::resume_unwind(e)),
                    // The system refused a thread: the caller maps the run.
                    Err(run) => run.iter().map(f).collect(),
                })
                .collect()
        });
    }
    #[cfg(not(feature = "std"))]
    let _ = threads; // Without `std`, the caller processes all items.
    items.iter().map(f).collect()
}

/// `Decs` tracks the frame's FSE decoding tables and each field's current table.
#[derive(Default)]
struct Decs {
    all: Vec<Dec>,
    now: [Option<usize>; 3],
    predefined: [Option<usize>; 3],
}

impl Decs {
    /// Keeps one copy of each current or predefined table and remaps its indices.
    fn keep_current(&mut self) {
        let old = core::mem::take(&mut self.all);
        let mut moved: Vec<(usize, usize)> = Vec::new();
        for slot in self.now.iter_mut().chain(&mut self.predefined).flatten() {
            *slot = match moved.iter().find(|&&(from, _)| from == *slot) {
                Some(&(_, to)) => to,
                None => {
                    let to = self.all.len();
                    if let Some(t) = old.get(*slot) {
                        self.all.push(t.clone());
                    }
                    moved.push((*slot, to));
                    to
                }
            };
        }
    }

    /// Resolves the block's table modes to indices in LL, OF, ML order.
    fn update(&mut self, t: [Table; 3]) -> Result<[usize; 3], Error> {
        for (f, t) in t.into_iter().enumerate() {
            let i = match t {
                Table::Predefined => match self.predefined[f] {
                    Some(i) => i,
                    None => {
                        self.all
                            .push(Dec::build(default_counts(f), DEFAULT_LOG[f])?);
                        self.predefined[f] = Some(self.all.len() - 1);
                        self.all.len() - 1
                    }
                },
                Table::Single(s) => {
                    self.all.push(Dec::single(s));
                    self.all.len() - 1
                }
                Table::Described(c, log) => {
                    self.all.push(Dec::build(&c, log)?);
                    self.all.len() - 1
                }
                Table::Repeat => self.now[f].ok_or(Error::Corrupt)?,
            };
            self.now[f] = Some(i);
        }
        match self.now {
            [Some(ll), Some(of), Some(ml)] => Ok([ll, of, ml]),
            _ => Err(Error::Corrupt),
        }
    }
}

/// `Encs` tracks the frame's FSE encoding tables and each field's current table.
#[derive(Default)]
struct Encs {
    all: Vec<FseEnc>,
    now: [Option<usize>; 3],
    predefined: [Option<usize>; 3],
}

impl Encs {
    /// Keeps one copy of each current or predefined table and remaps its indices.
    fn keep_current(&mut self) {
        let old = core::mem::take(&mut self.all);
        let mut moved: Vec<(usize, usize)> = Vec::new();
        for slot in self.now.iter_mut().chain(&mut self.predefined).flatten() {
            *slot = match moved.iter().find(|&&(from, _)| from == *slot) {
                Some(&(_, to)) => to,
                None => {
                    let to = self.all.len();
                    if let Some(t) = old.get(*slot) {
                        self.all.push(t.clone());
                    }
                    moved.push((*slot, to));
                    to
                }
            };
        }
    }

    /// Resolves the block's table modes to indices in LL, OF, ML order.
    fn update(&mut self, t: [Table; 3]) -> Result<[usize; 3], Error> {
        for (f, t) in t.into_iter().enumerate() {
            let mut new = |build: &dyn Fn(&mut FseEnc)| {
                let mut e = FseEnc::new();
                build(&mut e);
                self.all.push(e);
                self.all.len() - 1
            };
            let i = match t {
                Table::Predefined => match self.predefined[f] {
                    Some(i) => i,
                    None => {
                        let i = new(&|e| e.build(default_counts(f), DEFAULT_LOG[f]));
                        self.predefined[f] = Some(i);
                        i
                    }
                },
                Table::Single(s) => new(&|e| e.single(usize::from(s))),
                Table::Described(c, log) => new(&|e| e.build(&c, log)),
                Table::Repeat => self.now[f].ok_or(Error::Corrupt)?,
            };
            self.now[f] = Some(i);
        }
        match self.now {
            [Some(ll), Some(of), Some(ml)] => Ok([ll, of, ml]),
            _ => Err(Error::Corrupt),
        }
    }
}

/// Returns the block type, size field and encoded body. For RLE, the size field
/// gives the run length.
fn encode(
    b: &Block,
    content: &[u8],
    start: usize,
    huf: Option<&[u32; 256]>,
    fse: Option<[&FseEnc; 3]>,
) -> Result<(u32, usize, Vec<u8>), Error> {
    Ok(match b {
        Block::Raw(len) => {
            let len = *len as usize;
            let body = content.get(start..start + len).ok_or(Error::Corrupt)?;
            (0, len, body.to_vec())
        }
        Block::Rle(byte, len) => {
            let len = *len as usize;
            let run = content.get(start..start + len).ok_or(Error::Corrupt)?;
            if run.iter().any(|x| x != byte) {
                return Err(Error::Corrupt);
            }
            (1, len, alloc::vec![*byte])
        }
        Block::Compressed {
            literals,
            tables,
            sequences,
        } => {
            let mut body = Vec::new();
            block(
                literals, tables, sequences, content, start, huf, fse, &mut body,
            )?;
            (2, body.len(), body)
        }
    })
}

/// Returns a compressed block with an empty sequence list. If the count is nonzero,
/// the second value holds the sequence bitstream, count and table indices.
#[allow(clippy::type_complexity)]
fn compressed<'a>(
    body: &'a [u8],
    decs: &mut Decs,
) -> Result<(Block, Option<(&'a [u8], usize, [usize; 3])>), Error> {
    let lh = lits_header(body)?;
    let (kept, skip) = match lh.kind {
        RAW => (lh.len, lh.regen),
        RLE => (lh.len + 1, 0),
        COMPRESSED => {
            let t = tree_len(body.get(lh.len..).ok_or(Error::Corrupt)?)?;
            if t > lh.comp {
                return Err(Error::Corrupt);
            }
            (lh.len + t, lh.comp - t)
        }
        TREELESS => (lh.len, lh.comp),
        _ => return Err(Error::Corrupt),
    };
    let literals = body.get(..kept).ok_or(Error::Corrupt)?.to_vec();
    let rest = body.get(kept + skip..).ok_or(Error::Corrupt)?;
    let (n, t, hl) = seq_header(rest)?;
    let tables = rest[..hl].to_vec();
    let stream = &rest[hl..];
    let b = Block::Compressed {
        literals,
        tables,
        sequences: Vec::new(),
    };
    if n == 0 {
        if !stream.is_empty() {
            return Err(Error::Corrupt);
        }
        return Ok((b, None));
    }
    Ok((b, Some((stream, n, decs.update(t)?))))
}

/// Decodes `n` sequences. They must consume the entire bitstream.
fn sequences(
    stream: &[u8],
    n: usize,
    llt: &Dec,
    oft: &Dec,
    mlt: &Dec,
) -> Result<Vec<Sequence>, Error> {
    let mut sequences = Vec::with_capacity(n);
    let mut r = Back::new(stream)?;
    let mut ll = r.read(llt.log);
    let mut of = r.read(oft.log);
    let mut ml = r.read(mlt.log);
    for i in 0..n {
        let oc = u32::from(oft.sym(of)?);
        let mc = usize::from(mlt.sym(ml)?);
        let lc = usize::from(llt.sym(ll)?);
        if oc > 31 {
            return Err(Error::Corrupt);
        }
        let off = (1u32 << oc) + r.read(oc);
        let len = ML_BASE.get(mc).ok_or(Error::Corrupt)?
            + r.read(u32::from(*ML_BITS.get(mc).ok_or(Error::Corrupt)?));
        let lit = LL_BASE.get(lc).ok_or(Error::Corrupt)?
            + r.read(u32::from(*LL_BITS.get(lc).ok_or(Error::Corrupt)?));
        sequences.push(Sequence { lit, off, len });
        if i + 1 < n {
            llt.update(&mut ll, &mut r)?;
            mlt.update(&mut ml, &mut r)?;
            oft.update(&mut of, &mut r)?;
        }
        if r.pos < 0 {
            return Err(Error::Corrupt);
        }
    }
    if r.pos != 0 {
        return Err(Error::Corrupt);
    }
    Ok(sequences)
}

/// Index of the last length code whose base is at most `v`.
fn code(v: u32, base: &[u32]) -> usize {
    base.partition_point(|&b| b <= v).saturating_sub(1)
}

/// Appends a compressed block body and returns the next byte offset in `content`.
#[allow(clippy::too_many_arguments)]
fn block(
    literals: &[u8],
    tables: &[u8],
    seqs: &[Sequence],
    content: &[u8],
    start: usize,
    huf: Option<&[u32; 256]>,
    fse: Option<[&FseEnc; 3]>,
    body: &mut Vec<u8>,
) -> Result<usize, Error> {
    let lh = lits_header(literals)?;
    let mut lits = Vec::with_capacity(lh.regen);
    let mut pos = start;
    for s in seqs {
        let lit = s.lit as usize;
        lits.extend_from_slice(content.get(pos..pos + lit).ok_or(Error::Corrupt)?);
        pos += lit + s.len as usize;
    }
    let tail = lh.regen.checked_sub(lits.len()).ok_or(Error::Corrupt)?;
    lits.extend_from_slice(content.get(pos..pos + tail).ok_or(Error::Corrupt)?);
    pos += tail;
    if pos > content.len() {
        return Err(Error::Corrupt);
    }
    body.extend_from_slice(literals);
    match lh.kind {
        RAW => body.extend_from_slice(&lits),
        RLE => {
            let b = *literals.get(lh.len).ok_or(Error::Corrupt)?;
            if lits.iter().any(|&x| x != b) {
                return Err(Error::Corrupt);
            }
        }
        _ => {
            let mut desc = 0;
            if lh.kind == COMPRESSED {
                let d = literals.get(lh.len..).ok_or(Error::Corrupt)?;
                desc = d.len();
            }
            let tab = huf.ok_or(Error::Corrupt)?;
            let mut buf = alloc::vec![0u8; 4 * (lits.len().div_ceil(4) * 11 / 8 + 16)];
            let streams = if lh.streams == 1 {
                let n = huf_stream(tab, &lits, &mut buf).ok_or(Error::Corrupt)?;
                body.extend_from_slice(&buf[..n]);
                n
            } else {
                let lens = huf_streams(tab, &lits, &mut buf).ok_or(Error::Corrupt)?;
                for l in &lens[..3] {
                    body.extend_from_slice(
                        &u16::try_from(*l).map_err(|_| Error::Corrupt)?.to_le_bytes(),
                    );
                }
                let n: usize = lens.iter().sum();
                body.extend_from_slice(&buf[..n]);
                n + 6
            };
            if desc + streams != lh.comp {
                return Err(Error::Corrupt);
            }
        }
    }
    let (n, _, hl) = seq_header(tables)?;
    if hl != tables.len() || n != seqs.len() {
        return Err(Error::Corrupt);
    }
    body.extend_from_slice(tables);
    if n == 0 {
        return Ok(pos);
    }
    let [llt, oft, mlt] = fse.ok_or(Error::Corrupt)?;
    let mut codes = Vec::with_capacity(n);
    for s in seqs {
        if s.len < 3 || s.off == 0 {
            return Err(Error::Corrupt);
        }
        let c = [
            code(s.lit, &LL_BASE),
            highbit(s.off) as usize,
            code(s.len, &ML_BASE),
        ];
        // No FSE state encodes a missing code.
        if !(llt.has(c[0]) && oft.has(c[1]) && mlt.has(c[2])) {
            return Err(Error::Corrupt);
        }
        codes.push(c);
    }
    let mut buf = alloc::vec![0u8; n * 16 + 16];
    let mut sink = Sink::new(&mut buf);
    let extra = |sink: &mut Sink, s: &Sequence, c: &[usize; 3]| {
        let lb = u32::from(LL_BITS[c[0]]);
        let mb = u32::from(ML_BITS[c[2]]);
        sink.add(u64::from(s.lit - LL_BASE[c[0]]), lb);
        sink.add(u64::from(s.len - ML_BASE[c[2]]), mb);
        sink.flush();
        let ob = c[1] as u32;
        let ov = u64::from(s.off) ^ (1 << ob);
        let lo = ob.min(24);
        sink.add(ov & ((1 << lo) - 1), lo);
        sink.flush();
        sink.add(ov >> lo, ob - lo);
        sink.flush();
    };
    let (Some(ls), Some(lc)) = (seqs.last(), codes.last()) else {
        return Err(Error::Corrupt);
    };
    let (mut ll, mut of, mut ml) = (llt.start(lc[0]), oft.start(lc[1]), mlt.start(lc[2]));
    extra(&mut sink, ls, lc);
    for (s, c) in seqs.iter().zip(&codes).rev().skip(1) {
        let (ob, on) = oft.step(&mut of, c[1]);
        let (mb, mn) = mlt.step(&mut ml, c[2]);
        let (lb, ln) = llt.step(&mut ll, c[0]);
        sink.add(ob | mb << on | lb << (on + mn), on + mn + ln);
        sink.flush();
        extra(&mut sink, s, c);
    }
    mlt.end(ml, &mut sink);
    oft.end(of, &mut sink);
    llt.end(ll, &mut sink);
    let len = sink.finish(true).ok_or(Error::Corrupt)?;
    body.extend_from_slice(&buf[..len]);
    Ok(pos)
}

#[cfg(test)]
mod tests {
    #![allow(clippy::unwrap_used)]

    use super::*;

    /// An RLE table's symbol must be one its field has: 64 is past every field's.
    #[test]
    fn rle_symbols_past_the_field_are_corrupt() {
        let f = Frame {
            header: Vec::new(),
            blocks: alloc::vec![Block::Compressed {
                literals: alloc::vec![0],
                tables: alloc::vec![1, 0x40, 64],
                sequences: Vec::new(),
            }],
            checksum: false,
        };
        assert!(f.rebuild(&[], &mut Vec::new()).is_err());
        assert!(seq_header(&[1, 0x40, 64]).is_err());
        assert!(seq_header(&[1, 0x40, 31]).is_ok());
    }

    /// Rebuilding rejects a sequence if any FSE table lacks its code.
    #[test]
    fn codes_absent_from_the_table_are_corrupt() {
        let f = Frame {
            header: Vec::new(),
            blocks: alloc::vec![Block::Compressed {
                // Four raw literals and one sequence with three RLE tables.
                // The literal length table admits only code 1, but `lit` needs code 0.
                literals: alloc::vec![0x20],
                tables: alloc::vec![1, 0x54, 1, 0, 0],
                sequences: alloc::vec![Sequence {
                    lit: 0,
                    off: 1,
                    len: 3
                }],
            }],
            checksum: false,
        };
        assert_eq!(f.rebuild(b"aaaaaaa", &mut Vec::new()), Err(Error::Corrupt));
    }

    /// A count from 0x7F00 on takes three bytes: 0xFF, then the count less 0x7F00.
    #[test]
    fn three_byte_sequence_counts_add_their_base() {
        let (n, _, len) = seq_header(&[0xFF, 0x00, 0x01, 0x00]).unwrap();
        assert_eq!((n, len), (0x8000, 4));
    }
}
