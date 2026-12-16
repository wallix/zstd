//! Long-distance matches from a sparse index of content-defined positions.

use super::{ceil_log2, common};
use alloc::vec::Vec;

/// Log2 of the largest window libzstd accepts by default when streaming.
pub(super) const WINDOW_LOG: u32 = 27;
/// Minimum match length in bytes, also the span of the gear hash.
const FAR_MIN: usize = 64;
/// Log2 of the maximum number of table entries.
const FAR_LOG: u32 = 21;
/// Sample positions whose gear hash starts with this many zero bits (about 1 in 64).
const FAR_RATE: u32 = 6;

/// Gear hash constants, from splitmix64.
const GEAR: [u64; 256] = {
    let mut t = [0u64; 256];
    let mut x: u64 = 0x005E_ED0F_F412_7A57;
    let mut i = 0;
    while i < 256 {
        x = x.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = x;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        t[i] = z ^ (z >> 31);
        i += 1;
    }
    t
};

/// A match within one block, in bytes from its start.
#[derive(Clone, Copy)]
pub(super) struct Match {
    pub start: u32,
    pub end: u32,
    pub offset: u32,
}

/// The suffix still available at `at` as the parser advances through the block.
#[inline(always)]
pub(super) fn at(matches: &mut &[Match], at: usize) -> Option<(u32, u32)> {
    let at = at as u32;
    while let Some((m, rest)) = matches.split_first() {
        if at < m.end {
            return (at >= m.start).then_some((m.end - at, m.offset));
        }
        *matches = rest;
    }
    None
}

/// High 32 bits of each sampled gear hash and its stream position modulo 2^32.
#[derive(Default)]
pub(super) struct Table(Vec<(u32, u32)>);

impl Table {
    pub(super) fn size(&self) -> usize {
        size_of::<(u32, u32)>() * self.0.capacity()
    }

    pub(super) fn reset(&mut self, only: Option<usize>) {
        let log = only.map_or(FAR_LOG, |n| {
            FAR_LOG.min(ceil_log2(n as u64).saturating_sub(FAR_RATE).max(8))
        });
        self.0.resize(1 << log, (0, 0));
        self.0.fill((0, 0));
    }

    /// Indexes sampled positions in `data[start..]` and extends matches of at
    /// least [`FAR_MIN`] bytes in both directions without overlapping earlier matches.
    pub(super) fn find(&mut self, data: &[u8], start: usize, base: u32, found: &mut Vec<Match>) {
        let block = &data[start..];
        // RLE blocks bypass the parser.
        if block.len() < FAR_MIN || block.iter().all(|&b| b == block[0]) {
            return;
        }
        // Empty until the first frame resets it.
        let Some(mask) = self.0.len().checked_sub(1) else {
            return;
        };
        let sel = (1u64 << FAR_RATE) - 1;
        let mut g = 0u64;
        let mut done = start;
        let mut i = start;
        while i < data.len() {
            g = (g << 1).wrapping_add(GEAR[usize::from(data[i])]);
            i += 1;
            if i < start + FAR_MIN || (g >> (64 - FAR_RATE)) & sel != 0 {
                continue;
            }
            let s = i - FAR_MIN;
            let pos = base.wrapping_add(s as u32);
            let slot = &mut self.0[(g as usize) & mask];
            let (check, old) = core::mem::replace(slot, ((g >> 32) as u32, pos));
            if s < done || check != (g >> 32) as u32 {
                continue;
            }
            let d = pos.wrapping_sub(old) as usize;
            if d == 0 || d > s.min((1 << WINDOW_LOG) - 1) {
                continue;
            }
            let len = common(data, s - d, s);
            if len < FAR_MIN {
                continue;
            }
            let mut at = s;
            while at > done && at > d && data[at - 1] == data[at - 1 - d] {
                at -= 1;
            }
            let stop = s + len;
            found.push(Match {
                start: (at - start) as u32,
                end: (stop - start) as u32,
                offset: d as u32,
            });
            done = stop;
        }
    }
}
