//! [`Level::Max`](super::Level::Max) searches a binary tree ordered by input
//! bytes. It prices paths using earlier symbol counts. Each candidate that
//! improves the best length supplies the offset for the newly covered lengths.

use super::{LL_FIELDS, ML_FIELDS, Parsed, common, far, highbit, length_fields, offset_value};
use alloc::vec;
use alloc::vec::Vec;

/// Heads of the tree, by the hash of four bytes.
const HASH_LOG: u32 = 22;
/// Last position of each hash of three bytes.
const HASH3_LOG: u32 = 16;
/// Maximum distance for the three-byte hash lookup.
const NEAR3: usize = 1 << 18;
/// Log2 of the maximum number of positions in the tree.
const TREE_LOG: u32 = 25;
/// Maximum number of tree nodes compared per position.
const DEPTH: u32 = 128;
/// Take matches longer than this without pricing alternatives.
const ENOUGH: usize = 256;
/// Positions priced at a time.
const SPAN: usize = 4096;
const NODES: usize = SPAN + ENOUGH + 2;

const LIT_ADD: u32 = 2;
/// Longer matches let us skip up to [`LONG_SKIP`] insertions even without overlap.
const LONG: usize = 384;
const LONG_SKIP: usize = 192;

/// Approximate log2(x + 1) in 1/256 bits with a linear fraction and a constant
/// bias. [`price_of`] subtracts the symbol weight from the total weight, so the
/// bias cancels.
#[inline(always)]
fn weight(x: u32) -> u32 {
    let s = u64::from(x) + 1;
    let hb = 63 - s.leading_zeros();
    (hb << 8) + ((s << 8) >> hb) as u32
}

struct Stats {
    lit: [u32; 256],
    ll: [u32; 36],
    ml: [u32; 53],
    of: [u32; 32],
}

struct Prices {
    lit: [u32; 256],
    ll: [u32; 36],
    ml: [u32; 53],
    of: [u32; 32],
}

fn price_of(freq: &[u32], out: &mut [u32]) {
    let sum: u32 = freq.iter().sum();
    let w = weight(sum);
    for (o, &f) in out.iter_mut().zip(freq) {
        *o = w.saturating_sub(weight(f));
    }
}

impl Prices {
    fn from(s: &Stats) -> Self {
        let mut p = Prices {
            lit: [0; 256],
            ll: [0; 36],
            ml: [0; 53],
            of: [0; 32],
        };
        price_of(&s.lit, &mut p.lit);
        for v in &mut p.lit {
            *v = (*v).min(8 << 8);
        }
        price_of(&s.ll, &mut p.ll);
        price_of(&s.ml, &mut p.ml);
        price_of(&s.of, &mut p.of);
        p
    }

    #[inline(always)]
    fn ll(&self, v: u32) -> i64 {
        let f = length_fields(v, &LL_FIELDS, 19);
        i64::from(self.ll[(f & 0xFF) as usize] + ((f >> 8 & 31) << 8))
    }

    #[inline(always)]
    fn ml(&self, v: u32) -> i64 {
        let f = length_fields(v - 3, &ML_FIELDS, 36);
        i64::from(self.ml[(f & 0xFF) as usize] + ((f >> 8 & 31) << 8))
    }

    #[inline(always)]
    fn of(&self, value: u32) -> i64 {
        let c = highbit(value);
        i64::from(self.of[c as usize] + (c << 8))
    }
}

#[derive(Clone, Copy)]
struct Node {
    price: i64,
    /// Length of the match that ends here, zero after a literal.
    len: u32,
    off: u32,
    /// Literals since the last match.
    lits: u32,
    reps: [u32; 3],
}

const UNSEEN: Node = Node {
    price: i64::MAX,
    len: 0,
    off: 0,
    lits: 0,
    reps: [0; 3],
};

/// The tables of [`Level::Max`].
pub(super) struct State {
    head: Vec<u32>,
    head3: Vec<u32>,
    /// Two older children per position, indexed modulo the tree size. Their
    /// suffixes sort before and after the parent's suffix, respectively.
    tree: Vec<u32>,
    /// Next stream position to insert.
    next: u32,
    /// Log2 sizes of the hash tables and tree for this frame.
    logs: [u32; 3],
    stats: Stats,
    first: bool,
    nodes: Vec<Node>,
    found: Vec<(u32, u32)>,
    /// Matches in reverse path order as (position, length, offset).
    path: Vec<(usize, u32, u32)>,
}

impl State {
    pub(super) fn new() -> Self {
        State {
            head: Vec::new(),
            head3: Vec::new(),
            tree: Vec::new(),
            next: 0,
            logs: [0; 3],
            stats: Stats {
                lit: [0; 256],
                ll: [0; 36],
                ml: [0; 53],
                of: [0; 32],
            },
            first: true,
            nodes: Vec::new(),
            found: Vec::new(),
            path: Vec::new(),
        }
    }

    pub(super) fn size(&self) -> usize {
        4 * (self.head.capacity() + self.head3.capacity() + self.tree.capacity())
            + size_of::<Node>() * self.nodes.capacity()
            + size_of::<(u32, u32)>() * self.found.capacity()
            + size_of::<(usize, u32, u32)>() * self.path.capacity()
    }

    /// Sizes the tree for a known length `len`. Only single-block frames
    /// (`only`) also scale down the hash tables.
    pub(super) fn reset(&mut self, only: Option<usize>, len: Option<u64>) {
        let fit = |log: u32, less: u32, n: Option<u64>| match n {
            Some(n) => log.min(super::ceil_log2(n).saturating_sub(less).max(8)),
            None => log,
        };
        let only = only.map(|n| n as u64);
        // Positions wrap modulo the tree size. A tree that holds every position
        // in the frame finds the same matches as a full tree, preserving frame bytes.
        let tree = fit(TREE_LOG, 0, len.or(only));
        self.logs = [fit(HASH_LOG, 1, only), fit(HASH3_LOG, 2, only), tree];
        let [hash, hash3, tree] = self.logs;
        for (t, n) in [
            (&mut self.head, 1usize << hash),
            (&mut self.head3, 1 << hash3),
            (&mut self.tree, 2 << tree),
        ] {
            if t.len() < n {
                t.resize(n, 0);
            }
            t[..n].fill(0);
        }
        if self.nodes.len() < NODES + 1 {
            self.nodes = vec![UNSEEN; NODES + 1];
        }
        self.next = 0;
        self.first = true;
    }

    /// Scales the counts down for a new block, or sets them for the first.
    fn rescale(&mut self, block: &[u8]) {
        let s = &mut self.stats;
        if self.first {
            self.first = false;
            let mut hist = [0u32; 256];
            for &b in block {
                hist[usize::from(b)] += 1;
            }
            for (f, h) in s.lit.iter_mut().zip(hist) {
                *f = 1 + (h >> 8);
            }
            s.ll = [1; 36];
            s.ll[0] = 4;
            s.ll[1] = 2;
            s.ml = [1; 53];
            const OF: [u32; 32] = [
                6, 2, 1, 1, 2, 3, 4, 4, 4, 3, 2, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1,
                1, 1, 1, 1,
            ];
            s.of = OF;
        } else {
            for f in s
                .lit
                .iter_mut()
                .chain(&mut s.ll)
                .chain(&mut s.ml)
                .chain(&mut s.of)
            {
                *f = 1 + (*f >> 4);
            }
        }
    }

    /// Inserts stream position `pos` at `data[q]`. If `record`, append each
    /// improvement over `best` to `found`. Returns how many positions to skip.
    #[inline(always)]
    fn search(
        &mut self,
        data: &[u8],
        q: usize,
        pos: u32,
        reach: usize,
        mut best: usize,
        record: bool,
    ) -> usize {
        let v = u64::from(super::half(data, q));
        let [hash, hash3, tree] = self.logs;
        let h3 = ((v << 40).wrapping_mul(super::HASH_MUL) >> (64 - hash3)) as usize;
        let h = ((v << 32).wrapping_mul(super::HASH_MUL) >> (64 - hash)) as usize;
        let old3 = core::mem::replace(&mut self.head3[h3], pos);
        if record {
            let d = pos.wrapping_sub(old3) as usize;
            if d >= 1 && d <= reach.min(NEAR3) {
                let l = common(data, q - d, q);
                if l > best && l >= 3 {
                    best = l;
                    self.found.push((l as u32, d as u32));
                }
            }
        }
        let mask = (1usize << tree) - 1;
        let reach = reach.min(mask);
        let mut cand = core::mem::replace(&mut self.head[h], pos);
        let node = 2 * (pos as usize & mask);
        let (mut smaller, mut larger) = (node, node + 1);
        let (mut cs, mut cl) = (0usize, 0usize);
        let mut prev = 0usize;
        let mut end = q + 8;
        let mut first = best;
        for _ in 0..DEPTH {
            let d = pos.wrapping_sub(cand) as usize;
            // Children are older than their parent: anything else ends the walk.
            if d <= prev || d > reach {
                break;
            }
            prev = d;
            let m = q - d;
            let known = cs.min(cl);
            let l = known + common(data, m + known, q + known);
            if l > first {
                first = l;
                if m + l > end {
                    end = m + l;
                }
                if record && l > best {
                    // Verify the prefix inferred from the tree before keeping the match.
                    if data.get(m..m + known) != data.get(q..q + known) {
                        break;
                    }
                    best = l;
                    self.found.push((l as u32, d as u32));
                }
            }
            if q + l >= data.len() {
                break;
            }
            let child = 2 * (cand as usize & mask);
            if data[m + l] < data[q + l] {
                self.tree[smaller] = cand;
                cs = l;
                smaller = child + 1;
                cand = self.tree[child + 1];
            } else {
                self.tree[larger] = cand;
                cl = l;
                larger = child;
                cand = self.tree[child];
            }
        }
        // A position's own entry ends a walk.
        self.tree[smaller] = pos;
        self.tree[larger] = pos;
        // Skip insertions inside long matches to avoid comparing long prefixes again.
        let long = if first > LONG {
            (first - LONG).min(LONG_SKIP)
        } else {
            0
        };
        (end - (q + 8)).max(long)
    }
}

/// Parses `buf[start..end]` along the cheapest path found and returns the start
/// of the trailing literals, as [`super::best`] does.
pub(super) fn parse(
    st: &mut State,
    buf: &[u8],
    start: usize,
    end: usize,
    base: u32,
    mut matches: &[far::Match],
    p: &mut Parsed,
) -> usize {
    let window = 1 << far::WINDOW_LOG;
    let low = start.saturating_sub(window);
    let data = &buf[low..end];
    let (start, base) = (start - low, base.wrapping_add(low as u32));
    let Some(limit) = data.len().checked_sub(8) else {
        return low + start;
    };
    st.rescale(&data[start..]);
    // Resume insertion after positions already indexed or deliberately skipped.
    let mut next = (st.next.wrapping_sub(base) as usize).min(start);
    let mut anchor = start;
    let mut ip = start;
    let mut prices = Prices::from(&st.stats);
    let mut priced = ip;
    while ip < limit {
        if ip >= priced + SPAN {
            prices = Prices::from(&st.stats);
            priced = ip;
        }
        let ll0 = prices.ll(0);
        st.nodes[0] = Node {
            price: 0,
            len: 0,
            off: 0,
            lits: (ip - anchor) as u32,
            reps: p.reps,
        };
        // Nodes past `last` are cleared as they are reached.
        let mut last = 0;
        let mut forced = None;
        let mut cur = 0;
        while cur < SPAN && ip + cur < limit {
            let q = ip + cur;
            let n = st.nodes[cur];
            let lit = n.price + i64::from(prices.lit[usize::from(data[q])]) + prices.ll(n.lits + 1)
                - prices.ll(n.lits);
            if last < cur + 1 {
                st.nodes[cur + 1] = UNSEEN;
            }
            let t = &mut st.nodes[cur + 1];
            if lit < t.price {
                *t = Node {
                    price: lit,
                    len: 0,
                    off: 0,
                    lits: n.lits + 1,
                    reps: n.reps,
                };
            }
            last = last.max(cur + 1);
            // Enter the positions skipped.
            while next < q {
                let skip = st.search(
                    data,
                    next,
                    base.wrapping_add(next as u32),
                    next.min(window - 1),
                    0,
                    false,
                );
                next += 1 + skip;
            }
            st.found.clear();
            let mut best = 2usize;
            let zero = n.lits == 0;
            let reps = if zero {
                [n.reps[1], n.reps[2], n.reps[0].wrapping_sub(1)]
            } else {
                n.reps
            };
            for r in reps {
                let r = r as usize;
                if r >= 1 && r <= q && r < window {
                    let l = common(data, q - r, q);
                    if l > best {
                        best = l;
                        st.found.push((l as u32, r as u32));
                    }
                }
            }
            if next == q {
                let skip = st.search(
                    data,
                    q,
                    base.wrapping_add(q as u32),
                    q.min(window - 1),
                    best,
                    true,
                );
                next = q + 1 + skip;
            }
            if let Some((rest, d)) = far::at(&mut matches, q - start)
                && st.found.last().is_none_or(|&(top, _)| rest > top)
            {
                st.found.push((rest, d));
            }
            let Some(&(top, top_off)) = st.found.last() else {
                cur += 1;
                continue;
            };
            if top as usize > ENOUGH {
                forced = Some((cur, top, top_off));
                break;
            }
            // Initialize newly reachable nodes before comparing path costs.
            if let Some(new) = st.nodes.get_mut(last + 1..=cur + top as usize) {
                new.fill(UNSEEN);
            }
            let mut from = 3;
            for i in 0..st.found.len() {
                let (len, off) = st.found[i];
                let mut after = n.reps;
                let value = offset_value(&mut after, off, zero);
                let head = n.price + prices.of(value) + ll0;
                for ml in from..=len {
                    let price = head + prices.ml(ml);
                    let t = &mut st.nodes[cur + ml as usize];
                    if price < t.price {
                        *t = Node {
                            price,
                            len: ml,
                            off,
                            lits: 0,
                            reps: after,
                        };
                    }
                }
                from = len + 1;
            }
            last = last.max(cur + top as usize);
            cur += 1;
        }
        let stop = match forced {
            Some((c, ..)) => c,
            None => last,
        };
        // Trace the path back from `stop`, then emit matches in input order.
        let mut path = core::mem::take(&mut st.path);
        path.clear();
        let mut c = stop;
        while c > 0 {
            let n = st.nodes[c];
            if n.len == 0 {
                c -= 1;
            } else {
                c -= n.len as usize;
                path.push((c, n.len, n.off));
            }
        }
        if let Some((c, len, off)) = forced {
            path.insert(0, (c, len, off));
        }
        for &(c, len, off) in path.iter().rev() {
            let at = ip + c;
            emit(&mut st.stats, data, anchor, at, len as usize, off, p);
            anchor = at + len as usize;
        }
        st.path = path;
        ip = match forced {
            Some((c, len, _)) => ip + c + len as usize,
            None => ip + stop,
        };
    }
    st.next = base.wrapping_add(next as u32);
    low + anchor
}

fn emit(
    st: &mut Stats,
    data: &[u8],
    anchor: usize,
    at: usize,
    len: usize,
    off: u32,
    p: &mut Parsed,
) {
    let mut reps = p.reps;
    let value = offset_value(&mut reps, off, at == anchor);
    for &b in &data[anchor..at] {
        st.lit[usize::from(b)] += LIT_ADD;
    }
    st.ll[(length_fields((at - anchor) as u32, &LL_FIELDS, 19) & 0xFF) as usize] += 1;
    st.ml[(length_fields(len as u32 - 3, &ML_FIELDS, 36) & 0xFF) as usize] += 1;
    st.of[highbit(value) as usize] += 1;
    p.seq(data, anchor, at, len, off as usize, false);
}
