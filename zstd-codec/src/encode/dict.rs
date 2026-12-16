//! Frames that start from a dictionary: its content as history, its repeat offsets and
//! its tables.
//!
//! The dictionary is prepared once: tables of the positions of its content, which the
//! search of a frame reads beside the tables of the frame's own positions, and the
//! encoding tables. A frame then costs nothing that grows with the dictionary.

use alloc::{boxed::Box, sync::Arc, vec};

use super::{
    FseEnc, Level, Parsed, SKIP_LOG, TAG_LOG, candidate, ceil_log2, common, entry, hash, huf_codes,
    rd32, rd64, slot, worth,
};
use crate::{Dictionary, Error, HufTab, Kernels, LIMITS, LL, ML, OF, read_ncount};

/// How a level searches a frame that has a dictionary.
#[derive(Clone, Copy)]
pub(super) struct Knobs {
    /// Bytes hashed for the first table.
    pub bytes: u32,
    pub short_log: u32,
    /// Zero without a second table, of 8-byte hashes.
    pub long_log: u32,
    /// Positions after a match's start that are tried for a better one.
    pub lazy: u32,
    /// Bytes scanned without a match before the scan skips one more byte per step.
    pub skip: u32,
    /// A match this long is taken without looking at the other tables, or further.
    pub enough: usize,
    /// Positions the tables of the dictionary keep for a hash, the last ones.
    pub ways: usize,
}

impl Level {
    pub(super) const fn knobs(self) -> Knobs {
        match self {
            Level::Fast | Level::FastDecode => Knobs {
                bytes: 5,
                short_log: 15,
                long_log: 0,
                lazy: 0,
                skip: SKIP_LOG,
                enough: 16,
                ways: 1,
            },
            Level::Better => Knobs {
                bytes: 5,
                short_log: 16,
                long_log: 17,
                lazy: 1,
                skip: SKIP_LOG + 2,
                enough: 64,
                ways: 1,
            },
            Level::Best | Level::Strong | Level::Max => Knobs {
                bytes: 4,
                short_log: 17,
                long_log: 17,
                lazy: 2,
                skip: SKIP_LOG + 3,
                enough: 48,
                ways: 4,
            },
        }
    }
}

/// The tables of a dictionary, as an encoder holds those of a block before.
pub(super) struct Tables {
    pub fse: [FseEnc; 3],
    pub huf: [u32; 256],
    /// Length of the description of `huf` in the dictionary, which the fast level weighs
    /// a new tree by.
    pub huf_desc_len: usize,
}

pub(super) struct Shared {
    pub dict: Dictionary,
    pub level: Level,
    /// Where the content a frame can reach starts in the dictionary's content.
    from: usize,
    short: Box<[u32]>,
    long: Box<[u32]>,
    pub tables: Option<Box<Tables>>,
    pub reps: [u32; 3],
}

/// A dictionary prepared for compressing at one level: clones share it, and any number of
/// encoders can use it at once. See [`Encoder::compress_with_dictionary`].
///
/// A formatted dictionary gives a frame its content as history, its repeat offsets and
/// its tables, and its identifier is written in the frame. Bytes that do not start with
/// the dictionary magic are content only, and the frame names no dictionary.
///
/// [`Encoder::compress_with_dictionary`]: super::Encoder::compress_with_dictionary
#[derive(Clone)]
pub struct EncoderDictionary(pub(super) Arc<Shared>);

impl EncoderDictionary {
    /// Parses and prepares `dict`, as [`Dictionary::new`] and
    /// [`EncoderDictionary::from_dictionary`] do.
    pub fn new(dict: &[u8], level: Level) -> Result<Self, Error> {
        Ok(Self::from_dictionary(&Dictionary::new(dict)?, level))
    }

    /// Prepares `dict`, whose bytes are shared with it, for frames of `level`.
    pub fn from_dictionary(dict: &Dictionary, level: Level) -> Self {
        let k = level.knobs();
        let all = dict.0.content();
        // No offset reaches a window back.
        let window = 1usize << level.params().window_log;
        let from = all.len().saturating_sub(window - 1);
        let content = &all[from..];
        // As many entries as the content has positions, at most, whatever the ways.
        let fit = |log: u32| match log {
            0 => 0,
            _ => log.min(ceil_log2(content.len() as u64).max(8)) - k.ways.trailing_zeros(),
        };
        let reps = dict.0.rep.unwrap_or([1, 4, 8]);
        EncoderDictionary(Arc::new(Shared {
            dict: dict.clone(),
            level,
            from,
            short: fill(content, k.bytes, fit(k.short_log), k.ways),
            long: fill(content, 8, fit(k.long_log), k.ways),
            tables: dict.0.rep.and_then(|_| tables(&dict.0.bytes)),
            reps: reps.map(|r| u32::try_from(r).unwrap_or(u32::MAX)),
        }))
    }

    /// The identifier frames carry: zero, and none in the frame, for content alone.
    pub fn id(&self) -> u32 {
        self.0.dict.0.id
    }

    /// The level of the frames compressed with it.
    pub fn level(&self) -> Level {
        self.0.level
    }

    /// The dictionary this was prepared from, for a decoder.
    pub fn dictionary(&self) -> &Dictionary {
        &self.0.dict
    }

    /// Heap bytes held, once for all clones, with those of the dictionary itself.
    pub fn size(&self) -> usize {
        let tables = self.0.tables.as_ref().map_or(0, |_| size_of::<Tables>());
        size_of::<Shared>()
            + 2 * size_of::<usize>()
            + 4 * (self.0.short.len() + self.0.long.len())
            + tables
            + self.0.dict.size()
    }
}

impl Shared {
    /// What a block that ends `end` bytes into its frame searches.
    pub(super) fn reach(&self, end: usize) -> Reach<'_> {
        let window = 1usize << self.level.params().window_log;
        let content = self.dict.0.content().get(self.from..).unwrap_or_default();
        let base = content.len() as u32;
        // A decoder reaches the dictionary until the frame has produced a window.
        let (content, short, long): (&[u8], &[u32], &[u32]) = if end <= window {
            (content, &self.short, &self.long)
        } else {
            (&[], &[], &[])
        };
        Reach {
            content,
            short,
            long,
            base,
            window,
            knobs: self.level.knobs(),
        }
    }
}

/// A table of the positions of `content` that have eight bytes, the last `ways` of each
/// hash side by side, the last first. Empty when there is none.
fn fill(content: &[u8], bytes: u32, log: u32, ways: usize) -> Box<[u32]> {
    let Some(last) = content.len().checked_sub(8) else {
        return Box::default();
    };
    if log == 0 {
        return Box::default();
    }
    let mut t = vec![0u32; ways << log].into_boxed_slice();
    let mask = (1usize << log) - 1;
    for j in 0..=last {
        let h = hash(rd64(content, j), bytes);
        let at = (slot(h) & mask) * ways;
        t.copy_within(at..at + ways - 1, at + 1);
        t[at] = entry(j as u32, h);
    }
    t
}

/// The encoding tables of formatted dictionary `d`, which a decoder accepts.
fn tables(d: &[u8]) -> Option<Box<Tables>> {
    let src = d.get(8..)?;
    let mut tree = Box::new(HufTab::EMPTY);
    let mut p = (Kernels::<1>::PORTABLE.tree)(src, &mut tree)?;
    let huf_desc_len = p;
    let mut len = [0u8; 256];
    for &entry in &tree.entry {
        len[(entry >> 8) as usize] = entry as u8;
    }
    let mut t = Box::new(Tables {
        fse: [FseEnc::new(), FseEnc::new(), FseEnc::new()],
        huf: [0; 256],
        huf_desc_len,
    });
    huf_codes(&len, &mut t.huf);
    let mut counts = [0i16; 256];
    for kind in [OF, ML, LL] {
        let (max_log, max_syms) = LIMITS[kind];
        let (log, n, used) = read_ncount(src.get(p..)?, max_log, max_syms, &mut counts)?;
        t.fse[kind].build(counts.get(..n)?, log);
        p += used;
    }
    Some(t)
}

/// The dictionary as the search of one block sees it.
pub(super) struct Reach<'a> {
    /// What matches may start in: nothing once the frame is past its first window.
    content: &'a [u8],
    short: &'a [u32],
    long: &'a [u32],
    /// Stream position of the first byte of the frame: positions count from the start
    /// of the dictionary's content.
    base: u32,
    pub window: usize,
    knobs: Knobs,
}

/// Length of the common prefix of `a` and `b`.
#[inline(always)]
fn prefix(a: &[u8], b: &[u8]) -> usize {
    let (ac, _) = a.as_chunks::<8>();
    let (bc, _) = b.as_chunks::<8>();
    for (i, (p, q)) in ac.iter().zip(bc).enumerate() {
        let d = u64::from_le_bytes(*p) ^ u64::from_le_bytes(*q);
        if d != 0 {
            return 8 * i + (d.trailing_zeros() >> 3) as usize;
        }
    }
    let n = 8 * ac.len().min(bc.len());
    n + a[n..]
        .iter()
        .zip(&b[n..])
        .take_while(|(p, q)| p == q)
        .count()
}

/// The dictionary's content followed by the frame up to the end of the block searched.
struct History<'a> {
    dict: &'a [u8],
    src: &'a [u8],
}

impl History<'_> {
    /// Length of the match of `src[at..]` with what lies `d` bytes before it: zero if
    /// that is before the dictionary.
    #[inline(always)]
    fn len(&self, at: usize, d: usize) -> usize {
        if d <= at {
            return common(self.src, at - d, at);
        }
        let Some(seg) = (self.dict.len().checked_sub(d - at)).and_then(|j| self.dict.get(j..))
        else {
            return 0;
        };
        let n = prefix(seg, self.src.get(at..).unwrap_or_default());
        if n < seg.len() {
            n
        } else {
            // The match runs on from the dictionary into the frame.
            n + common(self.src, 0, at + n)
        }
    }

    /// The byte `d` before `src[i]`, if there is one.
    #[inline(always)]
    fn back(&self, i: usize, d: usize) -> Option<u8> {
        if d <= i {
            self.src.get(i - d).copied()
        } else {
            self.dict.get(self.dict.len().checked_sub(d - i)?).copied()
        }
    }
}

/// A match: its length, its offset, and whether that is the first repeat offset.
type Found = Option<(usize, usize, bool)>;

/// Keeps in `found` the match given if it is one, within `window`, and worth more.
#[inline(always)]
fn offer(found: &mut Found, window: usize, len: usize, off: usize, repeat: bool) {
    if len >= 4
        && off < window
        && found.is_none_or(|(l, o, x)| worth(len, off, repeat) > worth(l, o, x))
    {
        *found = Some((len, off, repeat));
    }
}

/// Parses `buf[start..end]` as the searches of [`super`] do, with matches that start in
/// the dictionary `r` as well. `short` and `long` hold the positions of the frame.
#[inline(always)]
pub(super) fn search(
    r: &Reach,
    buf: &[u8],
    start: usize,
    end: usize,
    short: &mut [u32],
    long: &mut [u32],
    p: &mut Parsed,
) -> usize {
    let data = &buf[..end];
    let k = r.knobs;
    let h = History {
        dict: r.content,
        src: data,
    };
    let dl = r.content.len();
    let window = r.window;
    let (smask, lmask) = (short.len().wrapping_sub(1), long.len().wrapping_sub(1));
    let ways = k.ways.max(1);
    let (dsmask, dlmask) = (
        (r.short.len() / ways).wrapping_sub(1),
        (r.long.len() / ways).wrapping_sub(1),
    );
    let tag = |a: u32, b: u32| (a ^ b) & ((1 << TAG_LOG) - 1) == 0;
    let mut anchor = start;
    let mut ip = start;
    let Some(limit) = data.len().checked_sub(9) else {
        return anchor;
    };
    let enter = |short: &mut [u32], long: &mut [u32], q: usize| {
        let v = rd64(data, q);
        let pos = r.base.wrapping_add(q as u32);
        let hs = hash(v, k.bytes);
        short[slot(hs) & smask] = entry(pos, hs);
        if !long.is_empty() {
            let hl = hash(v, 8);
            long[slot(hl) & lmask] = entry(pos, hl);
        }
    };
    // The match worth most at `q`, among the repeat offset and what the tables give:
    // the first that is long enough, without the tables after it.
    let look = |short: &mut [u32], long: &mut [u32], q: usize, rep: usize, anchor: usize| {
        let v = rd64(data, q);
        let pos = r.base.wrapping_add(q as u32);
        let mut found: Found = None;
        let short_of = |found: &Found| found.is_none_or(|f| f.0 < k.enough);
        // A repeat offset of the dictionary may be a window or more: not measured.
        if q > anchor && rep < window {
            if rep <= q {
                if rd32(data, q - rep) == v as u32 {
                    offer(
                        &mut found,
                        window,
                        4 + common(data, q - rep + 4, q + 4),
                        rep,
                        true,
                    );
                }
            } else {
                offer(&mut found, window, h.len(q, rep), rep, true);
            }
        }
        let hs = hash(v, k.bytes);
        let ns = entry(pos, hs);
        if !long.is_empty() {
            let hl = hash(v, 8);
            let n = entry(pos, hl);
            let e = core::mem::replace(&mut long[slot(hl) & lmask], n);
            if short_of(&found)
                && let Some((m, d)) = candidate(data, q, e, n, v as u32, window)
            {
                offer(&mut found, window, 4 + common(data, m + 4, q + 4), d, false);
            }
            for way in 0..ways {
                if short_of(&found)
                    && let Some(&e) = r.long.get((slot(hl) & dlmask) * ways + way)
                    && tag(e, n)
                    && let j = (e >> TAG_LOG) as usize
                    && r.content.get(j..j + 8) == Some(&v.to_le_bytes())
                    // Tested first: a match a window back would be measured for nothing.
                    && dl - j + q < window
                {
                    let d = dl - j + q;
                    offer(&mut found, window, h.len(q, d), d, false);
                }
            }
        }
        let e = core::mem::replace(&mut short[slot(hs) & smask], ns);
        if short_of(&found)
            && let Some((m, d)) = candidate(data, q, e, ns, v as u32, window)
        {
            offer(&mut found, window, 4 + common(data, m + 4, q + 4), d, false);
        }
        for way in 0..ways {
            if short_of(&found)
                && let Some(&e) = r.short.get((slot(hs) & dsmask) * ways + way)
                && tag(e, ns)
                && let j = (e >> TAG_LOG) as usize
                && r.content.get(j..j + 4) == Some(&v.to_le_bytes()[..4])
                && dl - j + q < window
            {
                let d = dl - j + q;
                offer(&mut found, window, h.len(q, d), d, false);
            }
        }
        found
    };
    while ip <= limit {
        let rep = p.reps[0] as usize;
        let Some((mut len, mut off, mut repeat)) = look(short, long, ip, rep, anchor) else {
            ip += 1 + ((ip - anchor) >> k.skip);
            continue;
        };
        let mut at = ip;
        let mut tries = 0;
        let mut q = at;
        while tries < k.lazy && q < limit && len < k.enough {
            q += 1;
            tries += 1;
            if let Some((l, o, x)) = look(short, long, q, rep, anchor)
                && worth(l, o, x) > worth(len, off, repeat) + 4 * (q - at) as i64
            {
                (at, len, off, repeat) = (q, l, o, x);
                tries = 0;
            }
        }
        while at > anchor && h.back(at - 1, off) == Some(data[at - 1]) {
            at -= 1;
            len += 1;
        }
        p.seq(data, anchor, at, len, off, repeat);
        ip = at + len;
        anchor = ip;
        for q in [at + 2, ip.saturating_sub(2)] {
            if q <= limit {
                enter(short, long, q);
            }
        }
        while ip <= limit {
            let rep = p.reps[1] as usize;
            let len = if rep < window { h.len(ip, rep) } else { 0 };
            if len < 4 {
                break;
            }
            enter(short, long, ip);
            p.seq(data, ip, ip, len, rep, false);
            ip += len;
            anchor = ip;
        }
    }
    anchor
}
