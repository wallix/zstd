//! Training of a dictionary from samples.
//!
//! Parse separate samples against batches of candidate history. Keep contiguous
//! ranges in proportion to the bytes matched there, with the busiest ranges last.
//! Trial frames select short-offset exemplars. A final parse fits the entropy
//! tables and initial repeat offsets.

use alloc::{boxed::Box, vec, vec::Vec};
use core::fmt;

use super::dict::Shared;
use super::{
    BLOCK_MAX, Core, EncoderDictionary, HufEnc, Kernels, LIMITS, Level, Seq, histogram,
    write_ncount,
};
use crate::{DICT_MAGIC, Dictionary, Encoder, LL, ML, OF, xxh64};

/// Why no dictionary was trained.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TrainError {
    /// Fewer than five samples hold eight bytes or more.
    TooFewSamples,
    /// The dictionary may not be as small as asked: 256 bytes at least.
    TooSmall,
    /// The samples have nothing in common worth a dictionary.
    NothingShared,
}

impl fmt::Display for TrainError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(match self {
            TrainError::TooFewSamples => "too few samples to train a zstd dictionary",
            TrainError::TooSmall => "a zstd dictionary takes 256 bytes or more",
            TrainError::NothingShared => "samples too small or too unlike for a zstd dictionary",
        })
    }
}

impl core::error::Error for TrainError {}

#[cfg(feature = "std")]
impl From<TrainError> for std::io::Error {
    fn from(e: TrainError) -> Self {
        std::io::Error::new(std::io::ErrorKind::InvalidInput, e)
    }
}

/// Samples needed, as the reference trainer needs them.
pub const MIN_SAMPLES: usize = 5;
/// The smallest dictionary, as the reference trainer has it.
const MIN_SIZE: usize = 256;
/// Minimum sample and content length.
const K: usize = 8;
/// Bound the number of references and the bytes parsed per fitting pass.
const SAMPLE_MAX: usize = 4096;
const TRIAL_MAX: usize = 8 << 20;
/// Bytes per bin of match coverage.
const BIN: usize = 8;
/// Fractional units in the space charge.
const SCALE: i64 = 32;
/// Room for the entropy tables, repeat offsets and identifier.
const HEADER_ROOM: usize = 384;
/// The level whose search the dictionary is fitted to.
const LEVEL: Level = Level::Better;

/// The smallest identifier of a trained dictionary, and one past the largest. RFC 8878
/// reserves identifiers below 2^15 and from 2^31 for registered dictionaries; the
/// reference trainer draws from the same range.
const ID_RANGE: (u32, u32) = (1 << 15, 1 << 31);

/// A piece of the corpus and what it is worth.
#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
struct Piece {
    worth: u64,
    start: usize,
    end: usize,
}

/// Maximize coverage less a charge per bin and six bins per span. A rise from
/// the lowest prefix sum pays to open a span. A fall from the peak pays to split it.
fn runs(hits: &[i32], price: i64, mut visit: impl FnMut(usize, usize)) {
    let fee = price * 6;
    let mut sum = 0i64;
    let (mut low, mut high) = (0, 0);
    let (mut begin, mut end) = (0, 0);
    let mut active = false;
    for (i, &h) in hits.iter().enumerate() {
        sum += SCALE * i64::from(h) - price;
        if active {
            if sum > high {
                (high, end) = (sum, i + 1);
            } else if high - sum > fee {
                visit(begin, end);
                active = false;
                (low, begin) = (sum, i + 1);
            }
        } else if sum <= low {
            (low, begin) = (sum, i + 1);
        } else if sum - low > fee {
            active = true;
            (high, end) = (sum, i + 1);
        }
    }
    if active {
        visit(begin, end);
    }
}

/// Resolve an encoded offset and advance the repeat history.
fn distance(q: Seq, reps: &mut [u32; 3]) -> u32 {
    let [a, b, c] = *reps;
    let off = if q.of() > 3 {
        q.of() - 3
    } else {
        match q.of() + u32::from(q.ll() == 0) {
            1 => return a,
            2 => {
                reps.swap(0, 1);
                return b;
            }
            3 => c,
            _ => a - 1,
        }
    };
    *reps = [off, a, b];
    off
}

/// Each retained sample fits one block.
fn parse<'a>(core: &'a mut Core, s: &[u8], dict: &Shared) -> (&'a [u8], &'a [Seq]) {
    core.reset_with(Some(s.len()), dict);
    let (lits, seqs, _) = core.parse(s, 0, s.len(), 0, Some(&dict.reach(s.len())));
    (&core.lits[..lits], &core.seqs[..seqs])
}

/// Matched bytes per bin, summed over at most TRIAL_MAX bytes of probes.
fn coverage(raw: &[u8], samples: &[&[u8]], core: &mut Core) -> Vec<i32> {
    let dict = EncoderDictionary::from_dictionary(&Dictionary::raw(raw), LEVEL);
    let bins = raw.len().div_ceil(BIN);
    let mut hits = vec![0i32; bins + 2];
    for &s in samples {
        let mut reps = dict.0.reps;
        let (_, seqs) = parse(core, s, &dict.0);
        let mut pos = 0;
        for &q in seqs {
            pos += q.ll() as usize;
            let off = distance(q, &mut reps);
            if off as usize > pos {
                let start = raw.len() - (off as usize - pos);
                let end = (start + q.ml() as usize).min(raw.len());
                // Each endpoint changes two adjacent bins in the difference array.
                for (p, sign) in [(start, 1), (end, -1)] {
                    let part = (p % BIN) as i32;
                    hits[p / BIN] += sign * (BIN as i32 - part);
                    hits[p / BIN + 1] += sign * part;
                }
            }
            pos += q.ml() as usize;
        }
    }
    hits.truncate(bins);
    let mut sum = 0;
    for h in &mut hits {
        sum += *h;
        *h = sum;
    }
    hits
}

/// Find a space charge near the budget, then trim the least dense spans to fit.
fn refine(raw: &[u8], budget: usize, hits: &[i32]) -> Vec<u8> {
    let keep = budget / BIN;
    let mut low = 1;
    let mut high = 2 + SCALE * i64::from(hits.iter().sum::<i32>()) / keep as i64;
    while high - low > 1 {
        let mid = (low + high) / 2;
        let mut size = 0;
        runs(hits, mid, |a, b| size += b - a);
        if size > keep { low = mid } else { high = mid }
    }
    let mut spans = Vec::new();
    runs(hits, low, |a, b| {
        let worth = hits[a..b].iter().sum::<i32>() as u64;
        let (start, end) = (a * BIN, (b * BIN).min(raw.len()));
        spans.push(Piece {
            worth: worth * 256 / (end - start) as u64,
            start,
            end,
        });
    });
    spans.sort_unstable();
    let mut left = budget;
    for p in spans.iter_mut().rev() {
        p.end = p.end.min(p.start + left);
        left -= p.end - p.start;
    }
    let mut out = Vec::with_capacity(budget - left);
    for p in spans {
        out.extend_from_slice(&raw[p.start..p.end]);
    }
    if out.len() < K {
        raw[raw.len().saturating_sub(budget)..].to_vec()
    } else {
        out
    }
}

/// What compressing samples with a content shows of their literals and sequences.
struct Stats {
    literals: [u32; 256],
    codes: [[u32; 53]; 3],
    /// Initial distances and zero-literal flags. Distance zero ends a short prefix.
    first: Vec<[(u32, bool); 4]>,
}

fn stats(content: &[u8], samples: &[&[u8]], core: &mut Core) -> Stats {
    let dict = EncoderDictionary::from_dictionary(&Dictionary::raw(content), LEVEL);
    let mut st = Stats {
        literals: [0; 256],
        codes: [[0; 53]; 3],
        first: Vec::with_capacity(samples.len()),
    };
    for &s in samples {
        let (lits, seqs) = parse(core, s, &dict.0);
        for (sum, n) in st.literals.iter_mut().zip(histogram(lits)) {
            *sum += n;
        }
        for q in seqs {
            for (hist, code) in st.codes.iter_mut().zip(q.codes()) {
                hist[code] += 1;
            }
        }
        let mut reps = dict.0.reps;
        let mut first = [(0, false); 4];
        for (p, &q) in first.iter_mut().zip(seqs) {
            *p = (distance(q, &mut reps), q.ll() == 0);
        }
        st.first.push(first);
    }
    st
}

/// Estimate offset bits over the first four sequences, including the code for an explicit offset.
fn repeats(first: &[[(u32, bool); 4]], content: usize) -> [u32; 3] {
    let mut seen = Vec::new();
    for prefix in first {
        for &(off, ll0) in prefix {
            if off != 0 && off as usize <= content {
                seen.push(off);
                if ll0 && (off as usize) < content {
                    seen.push(off + 1);
                }
            }
        }
    }
    seen.sort_unstable();
    let mut freq: Vec<_> = seen
        .chunk_by(|a, b| a == b)
        .map(|r| (r.len(), r[0]))
        .collect();
    freq.sort_unstable_by(|a, b| b.cmp(a));
    freq.truncate(16);
    let cost = |init: [u32; 3]| {
        let mut bits = 0;
        for prefix in first {
            let mut reps = init;
            for &(off, ll0) in prefix {
                if off == 0 {
                    break;
                }
                let v = super::offset_value(&mut reps, off, ll0);
                bits += v.ilog2() + 3 * u32::from(v > 3);
            }
        }
        bits
    };
    let mut reps = [1, 4, 8];
    let mut best = cost(reps);
    // Slot one serves a match with or without literals. Revisit it after the other two.
    for slot in [1, 0, 2, 1] {
        for &(_, off) in &freq {
            let mut trial = reps;
            trial[slot] = off;
            let bits = cost(trial);
            if bits < best {
                best = bits;
                reps = trial;
            }
        }
    }
    reps
}

/// Appends the description of a table for `hist` over `syms` symbols, each of which it
/// can code.
fn table(hist: &[u32], syms: usize, log: u32, out: &mut Vec<u8>) -> Option<()> {
    let mut norm = [1i16; 53];
    let norm = norm.get_mut(..syms)?;
    let hist = hist.get(..syms)?;
    // Next slot to the largest (observations + 1) / (slots + 1/2).
    for _ in syms..1 << log {
        let mut best = 0;
        for i in 1..syms {
            let priority = u64::from(hist[i] + 1) * (2 * norm[best] as u64 + 1);
            let current = u64::from(hist[best] + 1) * (2 * norm[i] as u64 + 1);
            if priority > current {
                best = i;
            }
        }
        norm[best] += 1;
    }
    let mut desc = [0u8; 128];
    let n = write_ncount(norm, log, &mut desc)?;
    out.extend_from_slice(&desc[..n]);
    Some(())
}

/// Appends the description of a tree that codes every byte, fitted to `hist`.
fn tree(hist: &[u32; 256], out: &mut Vec<u8>) -> Option<()> {
    let mut huf = Box::new(HufEnc::new());
    let mut h = hist.map(|n| n + 1);
    // A tree too uneven to describe is evened out.
    for _ in 0..32 {
        if huf.build(&h).is_some() {
            out.extend_from_slice(&huf.desc[..huf.desc_len]);
            return Some(());
        }
        h = h.map(|n| n / 2 + 1);
    }
    // Two lengths, which always can be.
    for (i, n) in h.iter_mut().enumerate() {
        *n = if i < 128 { 3 } else { 1 };
    }
    huf.build(&h)?;
    out.extend_from_slice(&huf.desc[..huf.desc_len]);
    Some(())
}

/// Sample across the input by both byte position and sample index. At most
/// SAMPLE_MAX blocks reach this point, so both byte products fit in u64.
fn sampled<'a>(input: &[&'a [u8]], byte_limit: usize, count_limit: usize) -> Vec<&'a [u8]> {
    let total: usize = input.iter().map(|s| s.len()).sum();
    let budget = byte_limit.min(total);
    let count = count_limit.min(input.len());
    let mut out = Vec::new();
    let mut used = 0;
    let mut pos = 0u64;
    for (i, &s) in input.iter().enumerate() {
        let spaced = i * count >= out.len() * input.len();
        if spaced && pos * budget as u64 >= used as u64 * total as u64 {
            let n = s.len().min(budget - used);
            if n < K {
                break;
            }
            out.push(&s[..n]);
            used += n;
        }
        pos += s.len() as u64;
    }
    out
}

/// One representative per stratum when the input exceeds the sample limit.
fn collect_samples<S: AsRef<[u8]>>(samples: &[S]) -> Result<Vec<&[u8]>, TrainError> {
    let mut usable = samples.iter().map(AsRef::as_ref).filter(|s| s.len() >= K);
    let count = usable.clone().count();
    let groups = count.min(SAMPLE_MAX);
    let mut all = Vec::with_capacity(groups);
    let mut skip = 0;
    for i in 0..groups {
        let width = count / groups + usize::from(i < count % groups);
        let offset = if width == 1 {
            0
        } else {
            (xxh64(&(i as u64).to_le_bytes()) % width as u64) as usize
        };
        let Some(s) = usable.nth(skip + offset) else {
            break;
        };
        all.push(&s[..s.len().min(BLOCK_MAX)]);
        skip = width - offset - 1;
    }
    if all.len() < MIN_SAMPLES {
        Err(TrainError::TooFewSamples)
    } else {
        Ok(all)
    }
}

fn learn(corpus: &[&[u8]], probes: &[&[u8]], budget: usize, core: &mut Core) -> Vec<u8> {
    let window = 1 << LEVEL.params().window_log;
    // Leave room for the previous content and the sample that finishes a batch.
    let chunk = (budget * 2).min(window / 2 - BLOCK_MAX);
    let mut raw = Vec::new();
    let mut made = Vec::new();
    for s in sampled(corpus, chunk * 12, corpus.len()) {
        raw.extend_from_slice(s);
        if raw.len() >= chunk {
            raw.extend_from_slice(&made);
            made = refine(&raw, budget, &coverage(&raw, probes, core));
            raw.clear();
        }
    }
    if !raw.is_empty() {
        raw.extend_from_slice(&made);
        made = refine(&raw, budget, &coverage(&raw, probes, core));
    }
    made
}

/// Try intact frame beginnings and endings at short offsets with fixed coding tables.
fn exemplars(
    out: &mut Vec<u8>,
    header: usize,
    corpus: &[&[u8]],
    examples: usize,
    check: &[&[u8]],
) -> Result<bool, TrainError> {
    let mut enc = Encoder::new(LEVEL);
    let mut buf = Vec::new();
    let (screen, rest): (Vec<_>, Vec<_>) = (0..check.len()).partition(|i| i % 4 == 0);
    let mut measure = |d: &EncoderDictionary, indices: &[usize]| {
        let mut size = 0;
        for &i in indices {
            buf.clear();
            enc.compress_with_dictionary(d, check[i], &mut buf);
            size += buf.len();
        }
        size
    };
    let prepare =
        |bytes: &[u8]| EncoderDictionary::new(bytes, LEVEL).map_err(|_| TrainError::NothingShared);
    let initial_dict = prepare(out)?;
    // Fully score proposals within 1/128 of the incumbent on the smaller set.
    let mut best_screen = measure(&initial_dict, &screen);
    let mut best = best_screen + measure(&initial_dict, &rest);
    drop(initial_dict);
    let initial = best;
    let mut proposal = out.to_vec();
    for &s in corpus.iter().step_by(corpus.len().div_ceil(examples)) {
        let n = 4096.min((out.len() - header) / 8).min(s.len().div_ceil(2));
        if n < K {
            continue;
        }
        for piece in [&s[..n], &s[s.len() - n..]] {
            let at = out.len() - n;
            proposal[header..at].copy_from_slice(&out[header + n..]);
            proposal[at..].copy_from_slice(piece);
            let d = prepare(&proposal)?;
            let partial = measure(&d, &screen);
            if partial > best_screen + best_screen / 128 {
                continue;
            }
            let size = partial + measure(&d, &rest);
            if size < best {
                best = size;
                best_screen = partial;
                core::mem::swap(out, &mut proposal);
            }
        }
    }
    Ok(best < initial)
}

/// Whether frames of `check` are smaller with dictionary `d` than without one.
fn gains(d: &[u8], check: &[&[u8]]) -> Result<bool, TrainError> {
    let dict = EncoderDictionary::new(d, LEVEL).map_err(|_| TrainError::NothingShared)?;
    let mut enc = Encoder::new(LEVEL);
    let (mut with, mut without) = (Vec::new(), Vec::new());
    for &s in check {
        enc.compress_with_dictionary(&dict, s, &mut with);
        enc.compress(s, &mut without);
    }
    Ok(with.len() < without.len())
}

fn finish(
    made: &[u8],
    fitted: &[&[u8]],
    max_size: usize,
    core: &mut Core,
) -> Result<(Vec<u8>, usize), TrainError> {
    let st = stats(made, fitted, core);
    let mut out = Vec::with_capacity(made.len() + HEADER_ROOM);
    out.extend_from_slice(&DICT_MAGIC.to_le_bytes());
    // A four-byte trial identifier keeps header costs equal across candidates.
    out.extend_from_slice(&(1u32 << 30).to_le_bytes());
    tree(&st.literals, &mut out).ok_or(TrainError::NothingShared)?;
    for kind in [OF, ML, LL] {
        let (log, syms) = LIMITS[kind];
        let syms = if kind == OF { 31 } else { syms };
        table(&st.codes[kind], syms, log, &mut out).ok_or(TrainError::NothingShared)?;
    }
    // The start of the content is what is worth least.
    let room = max_size.saturating_sub(out.len() + 12);
    let made = &made[made.len().saturating_sub(room)..];
    if made.len() < K {
        return Err(TrainError::NothingShared);
    }
    for r in repeats(&st.first, made.len()) {
        out.extend_from_slice(&r.to_le_bytes());
    }
    let header = out.len();
    out.extend_from_slice(made);
    Dictionary::new(&out).map_err(|_| TrainError::NothingShared)?;
    Ok((out, header))
}

/// Trains a dictionary of `max_size` bytes at most from `samples`: one that
/// [`Dictionary::new`] and the reference library take, with tables, repeat offsets and
/// an identifier drawn from its content, in the range left to private use.
///
/// The same samples in the same order give the same dictionary. Samples of less than
/// eight bytes are left out, and at least five must remain. Training reads
/// at most one block from each selected sample and keeps at most half the Better
/// search window as content, leaving the other half for candidate bytes. Fails with
/// [`TrainError::NothingShared`] unless the samples it checks compress smaller with the
/// dictionary than without. Time is linear in the number of samples given, and bounded
/// otherwise.
pub fn train<S: AsRef<[u8]>>(samples: &[S], max_size: usize) -> Result<Vec<u8>, TrainError> {
    if max_size < MIN_SIZE {
        return Err(TrainError::TooSmall);
    }
    let all = collect_samples(samples)?;
    let mut corpus = Vec::new();
    let mut probes = Vec::new();
    let (mut total, mut probe_bytes) = (0usize, 0usize);
    for (i, &sample) in all.iter().enumerate() {
        if all.len() >= 16
            && (probe_bytes < total || probe_bytes == total && i.count_ones() % 2 == 1)
        {
            probes.push(sample);
            probe_bytes += sample.len();
        } else {
            corpus.push(sample);
            total += sample.len();
        }
    }
    let tested = sampled(
        if probes.is_empty() { &all } else { &probes },
        TRIAL_MAX,
        1024,
    );
    let window = 1 << LEVEL.params().window_log;
    let budget = (max_size - HEADER_ROOM.min(max_size / 2))
        .min(total)
        .min(window / 2);
    let mut core = Core::new(LEVEL, &Kernels::PORTABLE);
    let made = learn(&corpus, &tested, budget, &mut core);
    let fitted = sampled(&all, TRIAL_MAX, 1024);
    let (mut out, header) = finish(&made, &fitted, max_size, &mut core)?;
    let check = sampled(&tested, 512 << 10, 64);
    let examples = (total / budget).clamp(1, 32);
    if exemplars(&mut out, header, &corpus, examples, &check)?
        && let Ok((refitted, _)) = finish(&out[header..], &fitted, max_size, &mut core)
    {
        out = refitted;
    }
    if !gains(&out, &check)? {
        return Err(TrainError::NothingShared);
    }
    let id = ID_RANGE.0 + (xxh64(&out[8..]) % u64::from(ID_RANGE.1 - ID_RANGE.0)) as u32;
    out[4..8].copy_from_slice(&id.to_le_bytes());
    Ok(out)
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests {
    use super::*;

    #[test]
    fn coverage_includes_partial_bins() {
        let sample = b"defghijklmno!";
        let mut core = Core::new(LEVEL, &Kernels::PORTABLE);
        assert_eq!(
            coverage(b"ABCDEFGHIJKLMNOPabcdefghijklmnop", &[sample], &mut core),
            [0, 0, 5, 7]
        );
    }

    #[test]
    fn extreme_requested_capacity() {
        let samples = [b"abcdefghijklmnopqrstuvwxyz abcdefghijklmnopqrstuvwxyz"; MIN_SAMPLES];
        let dict = train(&samples, usize::MAX).unwrap();
        assert_eq!(dict, train(&samples, MIN_SIZE).unwrap());
        assert!(Dictionary::new(&dict).is_ok());
    }
}
