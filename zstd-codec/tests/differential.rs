//! Differential tests against the reference C library, over generated inputs: every way
//! of decoding a frame gives the bytes that were compressed, and damaged frames are
//! refused or decoded as the reference decodes them, without a panic. Every test runs on
//! each decoding path the processor supports.

#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

#[path = "../src/cpu.rs"]
mod cpu;

use std::cell::Cell;
use std::io::Write;
#[cfg(feature = "std")]
use std::io::{self, Read};

use zstd::zstd_safe::CParameter;
#[cfg(feature = "std")]
use zstd_codec::Reader;
use zstd_codec::{Decoder, Dictionary, Error, State, content_size, frame_info};

/// The window limit the readers of these tests run with.
#[cfg(feature = "std")]
const MAX_WINDOW: u64 = 1 << 27;

struct Rng(u64);

impl Rng {
    fn next(&mut self) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0.wrapping_mul(0x2545_F491_4F6C_DD1D)
    }

    fn below(&mut self, n: usize) -> usize {
        (self.next() >> 33) as usize % n.max(1)
    }

    fn range(&mut self, lo: i32, hi: i32) -> i32 {
        lo + self.below((hi - lo + 1) as usize) as i32
    }
}

/// `len` bytes of `kind`: 0 words of skewed letters, 1 records, 2 noise, 3 runs and far
/// copies, 4 a mix of them.
fn data(rng: &mut Rng, len: usize, kind: usize) -> Vec<u8> {
    let vocab: Vec<Vec<u8>> = (0..200)
        .map(|_| {
            let n = 2 + rng.below(9);
            (0..n)
                .map(|_| b'a' + rng.below(26).min(rng.below(26)) as u8)
                .collect()
        })
        .collect();
    let mut v = Vec::with_capacity(len + 4096);
    while v.len() < len {
        match if kind == 4 { rng.below(4) } else { kind } {
            0 => {
                for _ in 0..50 {
                    v.extend(&vocab[rng.below(200).min(rng.below(200))]);
                    v.push(b' ');
                }
            }
            1 => {
                for i in 0..40u32 {
                    v.extend(i.to_le_bytes());
                    v.extend((rng.below(1000) as u16).to_le_bytes());
                    v.extend([0, 0, 7]);
                }
            }
            2 => {
                for _ in 0..1 + rng.below(300) {
                    v.push(rng.next() as u8);
                }
            }
            _ => {
                let b = rng.next() as u8;
                v.extend(std::iter::repeat_n(b, 1 + rng.below(2000)));
                if v.len() > 5000 {
                    let (n, at) = (rng.below(400), rng.below(v.len() - 400));
                    v.extend_from_within(at..at + n);
                }
            }
        }
    }
    v.truncate(len);
    v
}

/// Fewer than `max` bytes of any kind.
fn any(rng: &mut Rng, max: usize) -> Vec<u8> {
    let (len, kind) = (rng.below(max), rng.below(5));
    data(rng, len, kind)
}

/// One frame that declares its content size, unless a parameter says otherwise.
fn compress(raw: &[u8], level: i32, params: Vec<CParameter>, dict: Option<&[u8]>) -> Vec<u8> {
    let mut c = match dict {
        Some(d) => zstd::bulk::Compressor::with_dictionary(level, d),
        None => zstd::bulk::Compressor::new(level),
    }
    .unwrap();
    for p in params {
        c.set_parameter(p).unwrap();
    }
    c.compress(raw).unwrap()
}

/// One frame without a content size, its blocks cut at `cuts`.
fn compress_stream(
    raw: &[u8],
    level: i32,
    params: Vec<CParameter>,
    cuts: &[usize],
    dict: Option<&[u8]>,
) -> Vec<u8> {
    let mut e = match dict {
        Some(d) => zstd::stream::Encoder::with_dictionary(Vec::new(), level, d),
        None => zstd::stream::Encoder::new(Vec::new(), level),
    }
    .unwrap();
    for p in params {
        e.set_parameter(p).unwrap();
    }
    let mut cuts = cuts.to_vec();
    cuts.sort_unstable();
    let mut at = 0;
    for c in cuts {
        let c = c.min(raw.len());
        e.write_all(&raw[at..c]).unwrap();
        e.flush().unwrap();
        at = c;
    }
    e.write_all(&raw[at..]).unwrap();
    e.finish().unwrap()
}

thread_local! {
    /// Whether the decoders of the running test take the x86-64-v3 path.
    static V3: Cell<bool> = const { Cell::new(false) };
}

/// Runs `test` on the portable path, then on the x86-64-v3 one where it exists.
fn both(test: fn()) {
    test();
    if cpu::x86_64_v3_available() {
        V3.set(true);
        test();
        V3.set(false);
    }
}

/// A decoder of the path under test.
fn fresh() -> Decoder {
    #[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
    if V3.get() {
        assert!(cpu::x86_64_v3_available());
        // SAFETY: the processor has the features, checked above.
        return unsafe { Decoder::new_x86_64_v3() };
    }
    Decoder::new()
}

/// A reader state of the path under test.
#[cfg(feature = "std")]
fn fresh_state() -> State {
    #[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
    if V3.get() {
        assert!(cpu::x86_64_v3_available());
        // SAFETY: the processor has the features, checked above.
        return unsafe { State::new_x86_64_v3() };
    }
    State::new()
}

#[cfg(feature = "std")]
fn reader<R: Read>(src: R, max_window: u64) -> Reader<R> {
    Reader::with_state(src, max_window, fresh_state())
}

thread_local! {
    /// Decoders made with a dictionary so far: every other one takes it prepared.
    static MADE: Cell<usize> = const { Cell::new(0) };
}

fn decoder(dict: Option<&[u8]>) -> Decoder {
    let mut d = fresh();
    if let Some(x) = dict {
        MADE.set(MADE.get() + 1);
        if MADE.get().is_multiple_of(2) {
            d.set_prepared_dictionary(&Dictionary::new(x).unwrap());
        } else {
            d.set_dictionary(x).unwrap();
        }
    }
    d
}

/// Everything `r` yields, asked for `step` bytes at a time.
#[cfg(feature = "std")]
fn drain(mut r: impl Read, step: usize) -> io::Result<Vec<u8>> {
    let mut out = Vec::new();
    let mut buf = vec![0u8; step];
    loop {
        match r.read(&mut buf)? {
            0 => return Ok(out),
            n => out.extend(&buf[..n]),
        }
    }
}

#[cfg(feature = "std")]
fn stream(frame: &[u8], dict: Option<&[u8]>, step: usize) -> io::Result<Vec<u8>> {
    let state = State::with_decoder(decoder(dict));
    drain(Reader::with_state(frame, MAX_WINDOW, state), step)
}

/// Decodes `frame` every way and expects `raw`.
fn check(frame: &[u8], raw: &[u8], dict: Option<&[u8]>) {
    let mut d = decoder(dict);
    let mut out = vec![0xA5u8; raw.len() + 100];
    assert_eq!(d.decode(frame, &mut out), Ok(raw.len()));
    assert!(out[..raw.len()] == *raw, "slice decoder differs");
    out.truncate(raw.len());
    out.fill(0x5A);
    assert_eq!(d.decode(frame, &mut out), Ok(raw.len()));
    assert!(out == raw, "slice decoder differs in an exact output");
    assert!(d.decode_to_vec(frame, raw.len()).unwrap() == raw);
    assert!(d.decode_to_vec(frame, usize::MAX).unwrap() == raw);
    if !raw.is_empty() {
        let short = raw.len() - 1;
        assert_eq!(d.decode_to_vec(frame, short), Err(Error::OutputTooSmall));
        assert_eq!(
            d.decode(frame, &mut out[..short]),
            Err(Error::OutputTooSmall)
        );
    }
    #[cfg(feature = "std")]
    for step in [1 << 16, 1 + raw.len() / 3, 4099] {
        assert!(stream(frame, dict, step).unwrap() == raw, "reader differs");
    }
}

#[test]
fn levels_and_shapes() {
    both(levels_and_shapes_on_path);
}

fn levels_and_shapes_on_path() {
    let mut rng = Rng(0x1234_5678_9ABC_DEF1);
    for kind in 0..5 {
        for len in [0, 1, 2, 7, 100, 5000, 70_000, 400_000] {
            let raw = data(&mut rng, len, kind);
            for level in [-7, -1, 1, 3, 6, 9, 13, 19, 22] {
                if len > 100_000 && level > 9 && kind != 4 {
                    continue;
                }
                let f = compress(&raw, level, vec![], None);
                assert_eq!(content_size(&f), Ok(Some(len as u64)));
                check(&f, &raw, None);
            }
        }
    }
}

#[test]
fn options() {
    both(options_on_path);
}

fn options_on_path() {
    use zstd::zstd_safe::Strategy;
    let mut rng = Rng(0x0BAD_5EED_0BAD_5EED);
    let strategies = [
        Strategy::ZSTD_fast,
        Strategy::ZSTD_dfast,
        Strategy::ZSTD_greedy,
        Strategy::ZSTD_lazy2,
        Strategy::ZSTD_btlazy2,
        Strategy::ZSTD_btopt,
        Strategy::ZSTD_btultra2,
    ];
    for i in 0..260 {
        let len = match rng.below(4) {
            0 => rng.below(300),
            1 => rng.below(20_000),
            _ => rng.below(300_000),
        };
        let raw = any(&mut rng, len + 1);
        let len = raw.len();
        let level = rng.range(-5, if len > 100_000 { 9 } else { 22 });
        let mut p = vec![CParameter::ChecksumFlag(rng.below(2) == 0)];
        if rng.below(3) == 0 {
            p.push(CParameter::WindowLog(rng.range(10, 22) as u32));
        }
        if rng.below(4) == 0 {
            p.push(CParameter::MinMatch(rng.range(3, 7) as u32));
        }
        if rng.below(5) == 0 {
            p.push(CParameter::Strategy(
                strategies[rng.below(strategies.len())],
            ));
        }
        if rng.below(4) == 0 {
            p.push(CParameter::TargetCBlockSize(rng.range(1340, 20_000) as u32));
        }
        if rng.below(8) == 0 {
            p.push(CParameter::EnableLongDistanceMatching(true));
        }
        let f = if i % 3 == 0 {
            let cuts: Vec<usize> = (0..rng.below(12)).map(|_| rng.below(len / 4 + 2)).collect();
            let f = compress_stream(&raw, level, p, &cuts, None);
            assert_eq!(content_size(&f), Ok(None));
            f
        } else {
            p.push(CParameter::ContentSizeFlag(rng.below(5) > 0));
            compress(&raw, level, p, None)
        };
        check(&f, &raw, None);
    }
}

fn skippable(rng: &mut Rng, magic: u8) -> Vec<u8> {
    let n = rng.below(40);
    let mut f = vec![0x50 | (magic & 15), 0x2A, 0x4D, 0x18, n as u8, 0, 0, 0];
    f.extend((0..n).map(|_| rng.next() as u8));
    f
}

#[test]
fn concatenated_and_skippable_frames() {
    both(concatenated_and_skippable_frames_on_path);
}

fn concatenated_and_skippable_frames_on_path() {
    let mut rng = Rng(0x00C0_FFEE_1234_4321);
    for _ in 0..60 {
        let (mut all, mut raw) = (Vec::new(), Vec::new());
        for part in 0..rng.below(7) {
            if rng.below(3) == 0 {
                all.extend(skippable(&mut rng, part as u8));
            }
            let max = 1 + 40_000 * rng.below(2);
            let r = any(&mut rng, max);
            let p = vec![CParameter::ChecksumFlag(rng.below(2) == 0)];
            all.extend(match rng.below(2) {
                0 => compress(&r, rng.range(-3, 12), p, None),
                _ => compress_stream(&r, rng.range(-3, 12), p, &[r.len() / 2], None),
            });
            raw.extend(r);
            if rng.below(4) == 0 {
                all.extend(skippable(&mut rng, 7));
            }
        }
        check(&all, &raw, None);
        // Byte by byte, the frames arrive the same.
        #[cfg(feature = "std")]
        if all.len() < 20_000 {
            assert!(drain(reader(OneByte(&all), MAX_WINDOW), 777).unwrap() == raw);
        }
    }
}

#[test]
fn windows() {
    both(windows_on_path);
}

fn windows_on_path() {
    let mut rng = Rng(0x7777_1111_3333_5555);
    // Far matches under a large window, found by long-distance matching.
    let mut raw = data(&mut rng, 3 << 20, 4);
    let unit = raw.clone();
    for _ in 0..5 {
        raw.extend(data(&mut rng, 1 << 19, 2));
        raw.extend(&unit);
    }
    let p = || {
        vec![
            CParameter::WindowLog(25),
            CParameter::EnableLongDistanceMatching(true),
        ]
    };
    let f = compress(&raw, 3, p(), None);
    assert_eq!(frame_info(&f).unwrap().window_size, raw.len() as u64);
    check(&f, &raw, None);
    let f = compress_stream(&raw, 1, p(), &[], None);
    assert_eq!(frame_info(&f).unwrap().window_size, 1 << 25);
    check(&f, &raw, None);
    #[cfg(feature = "std")]
    {
        let e = drain(reader(&f[..], (1 << 25) - 1), 1 << 16).unwrap_err();
        assert_eq!(e.kind(), io::ErrorKind::InvalidData);
        assert_eq!(e.to_string(), Error::WindowTooLarge.to_string());
    }

    // A window far smaller than the content: the reader's buffer wraps, and stays small.
    for log in [10, 11, 14, 17, 18] {
        let raw = data(&mut rng, 3 << 20, 4);
        let f = compress_stream(&raw, 2, vec![CParameter::WindowLog(log)], &[], None);
        assert_eq!(frame_info(&f).unwrap().window_size, 1 << log);
        check(&f, &raw, None);
        #[cfg(feature = "std")]
        {
            let mut r = reader(&f[..], MAX_WINDOW);
            assert!(drain(&mut r, 50_000).unwrap() == raw);
            let size = r.into_state().size();
            assert!(
                size < (1 << log) + (600 << 10),
                "{size} bytes for a window of 2^{log}"
            );
        }
    }
}

/// A dictionary trained on samples like those of [`small`].
fn trained(rng: &mut Rng) -> Vec<u8> {
    let samples: Vec<Vec<u8>> = (0..2000).map(|_| small(rng)).collect();
    zstd::dict::from_samples(&samples, 16 << 10).unwrap()
}

/// A small record with fields that repeat across records.
fn small(rng: &mut Rng) -> Vec<u8> {
    let names = ["alpha", "beta", "gamma", "delta", "epsilon", "zeta"];
    let mut v = Vec::new();
    for _ in 0..1 + rng.below(12) {
        let (k, n) = (names[rng.below(names.len())], rng.below(100_000));
        v.extend(format!("{{\"kind\":\"{k}\",\"count\":{n},\"enabled\":true}},\n").bytes());
    }
    v
}

#[test]
fn dictionaries() {
    both(dictionaries_on_path);
}

fn dictionaries_on_path() {
    let mut rng = Rng(0x0D1C_7104_A27E_5EED);
    let formatted = trained(&mut rng);
    assert_eq!(formatted[..4], [0x37, 0xA4, 0x30, 0xEC]);
    let raw_content = data(&mut rng, 30_000, 0);
    for dict in [&formatted, &raw_content] {
        // One decoder for many frames, as a store of small values uses it.
        let mut d = decoder(Some(dict));
        for i in 0..400 {
            let raw = match i % 4 {
                0 => any(&mut rng, 100_000),
                _ => small(&mut rng),
            };
            let level = rng.range(-3, 19);
            let f = match i % 3 {
                0 => compress_stream(&raw, level, vec![], &[raw.len() / 3], Some(dict)),
                _ => compress(&raw, level, vec![], Some(dict)),
            };
            assert!(d.decode_to_vec(&f, raw.len()).unwrap() == raw);
            if i % 8 == 0 {
                check(&f, &raw, Some(dict));
            }
            // A window smaller than the content: the dictionary goes out of reach.
            if i % 16 == 0 && raw.len() > 4000 {
                let p = vec![CParameter::WindowLog(10)];
                let f = compress_stream(&raw, level.min(9), p, &[], Some(dict));
                check(&f, &raw, Some(dict));
            }
        }
    }
    // A frame names the formatted dictionary: none, or another, is an error.
    let raw = small(&mut rng);
    let f = compress(&raw, 3, vec![], Some(&formatted));
    assert_ne!(frame_info(&f).unwrap().dict_id, 0);
    let mut out = vec![0u8; raw.len()];
    assert_eq!(fresh().decode(&f, &mut out), Err(Error::Dictionary));
    let mut other = formatted.clone();
    other[4] ^= 1;
    assert_eq!(
        decoder(Some(&other)).decode(&f, &mut out),
        Err(Error::Dictionary)
    );
    #[cfg(feature = "std")]
    assert!(stream(&f, None, 100).is_err());
    // What follows the magic must be tables.
    assert_eq!(
        fresh().set_dictionary(&formatted[..40]),
        Err(Error::Dictionary)
    );
}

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

/// Yields a few bytes per read, between errors.
#[cfg(feature = "std")]
struct Flaky<'a> {
    data: &'a [u8],
    rng: Rng,
    /// Reads and the largest request seen.
    reads: usize,
    largest: usize,
}

#[cfg(feature = "std")]
impl Read for Flaky<'_> {
    fn read(&mut self, buf: &mut [u8]) -> io::Result<usize> {
        self.reads += 1;
        self.largest = self.largest.max(buf.len());
        match self.rng.below(10) {
            0 => return Err(io::ErrorKind::Interrupted.into()),
            1 => return Err(io::ErrorKind::WouldBlock.into()),
            // Kinds and payloads the reader's own errors have too.
            2 => return Err(io::ErrorKind::UnexpectedEof.into()),
            3 => return Err(Error::Corrupt.into()),
            _ => {}
        }
        let n = buf.len().min(1 + self.rng.below(3000)).min(self.data.len());
        buf[..n].copy_from_slice(&self.data[..n]);
        self.data = &self.data[n..];
        Ok(n)
    }
}

#[cfg(feature = "std")]
#[test]
fn fragmented_and_failing_sources() {
    both(fragmented_and_failing_sources_on_path);
}

#[cfg(feature = "std")]
fn fragmented_and_failing_sources_on_path() {
    let mut rng = Rng(0x00F1_A6ED_00F1_A6ED);
    for i in 0..40 {
        let raw = any(&mut rng, 300_000);
        let mut all = compress(&raw, rng.range(-2, 6), vec![], None);
        all.extend(skippable(&mut rng, 3));
        all.extend(compress_stream(&raw, 1, vec![], &[raw.len() / 2], None));
        if i % 4 == 0 && all.len() < 60_000 {
            let got = drain(reader(OneByte(&all), MAX_WINDOW), 1000).unwrap();
            assert!(
                got.len() == 2 * raw.len() && got[..raw.len()] == raw && got[raw.len()..] == raw
            );
        }
        // The source's error comes through as it is, and the read can be tried again,
        // even one of a kind the reader's own errors have.
        let src = Flaky {
            data: &all,
            rng: Rng(rng.next() | 1),
            reads: 0,
            largest: 0,
        };
        let mut r = reader(src, MAX_WINDOW);
        let mut got: Vec<u8> = Vec::new();
        let mut buf = vec![0u8; 1 + rng.below(100_000)];
        // A reader that latched an error of the source would repeat it forever.
        let mut failures = 0;
        loop {
            match r.read(&mut buf) {
                Ok(0) => break,
                Ok(n) => {
                    got.extend(&buf[..n]);
                    failures = 0;
                }
                Err(e) => {
                    assert!(matches!(
                        e.kind(),
                        io::ErrorKind::WouldBlock
                            | io::ErrorKind::UnexpectedEof
                            | io::ErrorKind::InvalidData
                    ));
                    failures += 1;
                    assert!(failures < 100, "the reader repeats an error of its source");
                }
            }
        }
        assert!(got.len() == 2 * raw.len() && got[..raw.len()] == raw && got[raw.len()..] == raw);
    }
}

/// Counts the reads of a source that serves each in full.
#[cfg(feature = "std")]
struct Counting<'a> {
    data: &'a [u8],
    reads: usize,
    largest: usize,
}

#[cfg(feature = "std")]
impl Read for Counting<'_> {
    fn read(&mut self, buf: &mut [u8]) -> io::Result<usize> {
        self.reads += 1;
        self.largest = self.largest.max(buf.len());
        let n = buf.len().min(self.data.len());
        buf[..n].copy_from_slice(&self.data[..n]);
        self.data = &self.data[n..];
        Ok(n)
    }
}

/// The number of blocks of the frame at the start of `f`, and its length.
#[cfg(feature = "std")]
fn blocks(f: &[u8]) -> (usize, usize) {
    let d = f[4];
    let single = d & 0x20 != 0;
    let size = match d >> 6 {
        0 => single as usize,
        n => 1 << n,
    };
    let mut p = 5 + !single as usize + [0, 1, 2, 4][d as usize & 3] + size;
    let mut n = 0;
    loop {
        let h = u32::from_le_bytes([f[p], f[p + 1], f[p + 2], 0]) as usize;
        p += 3 + if h & 6 == 2 { 1 } else { h >> 3 };
        n += 1;
        if h & 1 != 0 {
            return (n, p + 4 * (d as usize >> 2 & 1));
        }
    }
}

#[cfg(feature = "std")]
#[test]
fn one_read_per_block() {
    both(one_read_per_block_on_path);
}

#[cfg(feature = "std")]
fn one_read_per_block_on_path() {
    let mut rng = Rng(0x0B10_C4B1_0C4B_10C5);
    let raw = data(&mut rng, 1 << 20, 4);
    // A frame of several blocks, then one of a single block.
    let mut all = compress(&raw, 1, vec![CParameter::ChecksumFlag(true)], None);
    let (n, len) = blocks(&all);
    assert!(n >= 8 && len == all.len());
    all.extend(compress(&raw[..1000], 1, vec![], None));
    assert_eq!(blocks(&all[len..]), (1, all.len() - len));
    let src = Counting {
        data: &all,
        reads: 0,
        largest: 0,
    };
    let mut r = reader(src, MAX_WINDOW);
    let got = drain(&mut r, 1 << 16).unwrap();
    assert!(got.len() == raw.len() + 1000 && got[..raw.len()] == raw);
    let src = r.get_ref();
    // Per frame: two reads for the header and one per block. Then the end of the source.
    assert!(src.reads <= 2 + n + 2 + 1 + 1, "{} reads", src.reads);
    assert!(src.largest <= (128 << 10) + 16, "a read of {}", src.largest);
}

#[cfg(feature = "std")]
#[test]
fn ends_and_errors() {
    both(ends_and_errors_on_path);
}

#[cfg(feature = "std")]
fn ends_and_errors_on_path() {
    let mut rng = Rng(0x0E0F_0E0F_0E0F_0E0F);
    // Nothing at all is an empty output.
    assert!(drain(reader(&[][..], MAX_WINDOW), 10).unwrap().is_empty());
    assert_eq!(fresh().decode(&[], &mut [0; 4]), Ok(0));
    assert_eq!(fresh().decode_to_vec(&[], 0), Ok(vec![]));
    assert!(content_size(&[]).is_err());

    let a = data(&mut rng, 3000, 0);
    let b = data(&mut rng, 500, 1);
    let first = compress(&a, 3, vec![CParameter::ChecksumFlag(true)], None);
    let mut all = first.clone();
    all.extend(compress_stream(&b, 3, vec![], &[200], None));
    // A source that ends inside a frame, at every length.
    for cut in 1..all.len() {
        let whole = cut == first.len();
        let r = drain(reader(&all[..cut], MAX_WINDOW), 512);
        let mut out = vec![0u8; 4000];
        let d = fresh().decode(&all[..cut], &mut out);
        if whole {
            assert!(r.unwrap() == a);
            assert_eq!(d, Ok(a.len()));
        } else {
            assert_eq!(
                r.unwrap_err().kind(),
                io::ErrorKind::UnexpectedEof,
                "cut at {cut}"
            );
            assert_eq!(d, Err(Error::Corrupt), "cut at {cut}");
        }
    }
    // The error stays.
    let mut r = reader(&all[..all.len() - 1], MAX_WINDOW);
    let mut buf = [0u8; 8192];
    assert_eq!(r.read(&mut buf).unwrap(), a.len());
    // The first block of the second frame is whole.
    assert_eq!(r.read(&mut buf).unwrap(), 200);
    for _ in 0..3 {
        assert_eq!(
            r.read(&mut buf).unwrap_err().kind(),
            io::ErrorKind::UnexpectedEof
        );
    }
    // Bytes that are no frame, alone or after one.
    for junk in [
        &b"junk"[..],
        b"not a zstd frame at all",
        &[0x28, 0xB5, 0x2F, 0xFD, 0x08, 0],
    ] {
        let e = drain(reader(junk, MAX_WINDOW), 64).unwrap_err();
        assert_eq!(e.kind(), io::ErrorKind::InvalidData);
        assert!(e.get_ref().is_some_and(|x| x.is::<Error>()));
        let mut both = first.clone();
        both.extend(junk);
        let mut r = reader(&both[..], MAX_WINDOW);
        assert_eq!(r.read(&mut buf).unwrap(), a.len());
        assert_eq!(
            r.read(&mut buf).unwrap_err().kind(),
            io::ErrorKind::InvalidData
        );
        assert_eq!(
            r.read(&mut buf).unwrap_err().kind(),
            io::ErrorKind::InvalidData
        );
        assert!(fresh().decode_to_vec(&both, 1 << 20).is_err());
    }
    // A wrong checksum.
    let mut bad = first.clone();
    *bad.last_mut().unwrap() ^= 0x40;
    assert_eq!(fresh().decode_to_vec(&bad, 1 << 20), Err(Error::Checksum));
    let e = drain(reader(&bad[..], MAX_WINDOW), 64).unwrap_err();
    assert_eq!(e.to_string(), Error::Checksum.to_string());
}

/// Frame header: magic, descriptor, the bytes after it.
fn header(descriptor: u8, rest: &[u8]) -> Vec<u8> {
    let mut f = zstd_codec::MAGIC.to_le_bytes().to_vec();
    f.push(descriptor);
    f.extend(rest);
    f
}

/// A block of `size` times `byte`.
fn rle(last: bool, size: u32, byte: u8) -> [u8; 4] {
    let h = (size << 3 | 1 << 1 | last as u32).to_le_bytes();
    [h[0], h[1], h[2], byte]
}

#[test]
fn bombs() {
    both(bombs_on_path);
}

fn bombs_on_path() {
    // 4 GiB declared in a single segment, 256 KiB delivered. A block is read with the
    // header of the next, so the reader yields the first one.
    let mut f = header(0xE0, &(1u64 << 32).to_le_bytes());
    f.extend(rle(false, 128 << 10, 7));
    f.extend(rle(false, 128 << 10, 7));
    assert_eq!(content_size(&f), Ok(Some(1 << 32)));
    let mut d = fresh();
    assert_eq!(d.decode_to_vec(&f, 1 << 30), Err(Error::OutputTooSmall));
    assert_eq!(d.decode(&f, &mut [0; 1000]), Err(Error::OutputTooSmall));
    // The reader refuses the window before it allocates.
    #[cfg(feature = "std")]
    {
        let mut r = reader(&f[..], MAX_WINDOW);
        let e = r.read(&mut [0; 16]).unwrap_err();
        assert_eq!(e.to_string(), Error::WindowTooLarge.to_string());
        assert!(r.into_state().size() < 64 << 10);
        // Allowed that window, it holds what it decoded, not what was declared.
        if usize::BITS > 32 {
            let mut r = reader(&f[..], u64::MAX);
            let mut got = vec![0u8; 200 << 10];
            assert_eq!(r.read(&mut got).unwrap(), 128 << 10);
            assert!(got[..128 << 10].iter().all(|&b| b == 7));
            assert_eq!(
                r.read(&mut got).unwrap_err().kind(),
                io::ErrorKind::UnexpectedEof
            );
            assert!(r.into_state().size() < 1 << 20);
        }
    }

    // The largest window a descriptor can declare, and one past the limit.
    let f = header(0x00, &[21 << 3 | 7]);
    assert_eq!(frame_info(&f).unwrap().window_size, 15 << 28);
    #[cfg(feature = "std")]
    {
        let mut r = reader(&f[..], MAX_WINDOW);
        assert_eq!(
            r.read(&mut [0; 16]).unwrap_err().to_string(),
            Error::WindowTooLarge.to_string()
        );
        assert!(r.into_state().size() < 64 << 10);
    }
    let f = header(0x00, &[22 << 3]);
    assert_eq!(frame_info(&f), Err(Error::WindowTooLarge));
    assert_eq!(content_size(&f), Err(Error::WindowTooLarge));
    assert_eq!(d.decode_to_vec(&f, 1 << 20), Err(Error::WindowTooLarge));

    // 1 GiB of runs in 32 KiB of input, no size declared, window of 128 KiB.
    let mut f = header(0x00, &[7 << 3]);
    for _ in 0..8191 {
        f.extend(rle(false, 128 << 10, 9));
    }
    f.extend(rle(true, 128 << 10, 9));
    assert_eq!(d.decode_to_vec(&f, 1 << 20), Err(Error::OutputTooSmall));
    let mut out = vec![0u8; 1 << 20];
    assert_eq!(d.decode(&f, &mut out), Err(Error::OutputTooSmall));
    #[cfg(feature = "std")]
    {
        let mut r = reader(&f[..], MAX_WINDOW);
        let mut total = 0u64;
        loop {
            match r.read(&mut out).unwrap() {
                0 => break,
                n => {
                    assert!(out[..n].iter().all(|&b| b == 9));
                    total += n as u64;
                }
            }
        }
        assert_eq!(total, 1 << 30);
        assert!(r.into_state().size() < 1 << 20);
    }
}

#[cfg(feature = "std")]
#[test]
fn state_reuse() {
    both(state_reuse_on_path);
}

#[cfg(feature = "std")]
fn state_reuse_on_path() {
    let mut rng = Rng(0x5747_E5E7_5747_E5E7);
    let mut state = fresh_state();
    let mut largest = 0;
    for i in 0..200 {
        let raw = any(&mut rng, 600_000);
        let mut f = compress(&raw, rng.range(-3, 5), vec![], None);
        let damaged = i % 5 == 0 && f.len() > 30;
        if damaged {
            let at = 6 + rng.below(f.len() - 6);
            f[at] ^= 1 << rng.below(8);
        }
        let mut r = Reader::with_state(&f[..], MAX_WINDOW, state);
        match drain(&mut r, 1 << 16) {
            Ok(v) => assert!(damaged || v == raw),
            Err(_) => assert!(damaged),
        }
        state = r.into_state();
        largest = largest.max(raw.len());
        // The window buffer grows by doubling, and a block of each kind comes on top.
        assert!(
            state.size() <= 2 * largest + (700 << 10),
            "{}",
            state.size()
        );
    }
    assert!(fresh_state().size() < 64 << 10);
}

fn mutate(rng: &mut Rng, f: &mut Vec<u8>) {
    if f.is_empty() {
        return;
    }
    let n = f.len();
    match rng.below(12) {
        0 => f.truncate(rng.below(n)),
        1 => f[rng.below(n)] = rng.next() as u8,
        2 => {
            f.remove(rng.below(n));
        }
        3 => f.insert(rng.below(n), rng.next() as u8),
        4 => {
            let (a, b) = (rng.below(n), rng.below(n));
            f.swap(a, b);
        }
        5 => {
            let (a, b) = (rng.below(n), rng.below(n));
            let c = rng.below(40).min(n - a.max(b));
            f.copy_within(a..a + c, b);
        }
        // Headers decide the most.
        6..=8 => f[rng.below(n.min(24))] ^= 1 << rng.below(8),
        _ => f[rng.below(n)] ^= 1 << rng.below(8),
    }
}

/// Frames to damage: the frame, its content size, whether it needs `dict`.
fn damageable(rng: &mut Rng, dict: &[u8]) -> Vec<(Vec<u8>, usize, bool)> {
    (0..300)
        .map(|i| {
            let with_dict = i % 6 == 0;
            let len = rng.below(if i % 10 == 0 { 300_000 } else { 12_000 });
            let raw = any(rng, len + 1);
            let len = raw.len();
            let level = rng.range(-5, if len > 20_000 { 5 } else { 19 });
            let mut p = vec![CParameter::ChecksumFlag(rng.below(4) == 0)];
            if rng.below(3) == 0 {
                p.push(CParameter::WindowLog(rng.range(10, 20) as u32));
            }
            let d = with_dict.then_some(dict);
            let f = match rng.below(3) {
                0 => compress_stream(&raw, level, p, &[rng.below(len + 1)], d),
                _ => compress(&raw, level, p, d),
            };
            (f, len, with_dict)
        })
        .collect()
}

#[test]
fn invalid_repeat_after_full_output() {
    both(|| {
        let mut frame = header(0, &[0x08]);
        frame.extend(rle(false, 8, b'x'));

        // 600 three-byte matches with no literals and a one-bit repeat offset.
        // Zero bits cycle the three offsets. Sequence 66 instead selects 1 - 1.
        let mut body = vec![0, 130, 88, 0x54, 0, 1, 0];
        let mut bits = [0u8; 76];
        let bad = 599 - 66;
        bits[bad / 8] = 1 << (bad % 8);
        bits[75] = 1; // End mark.
        body.extend(bits);
        let block = ((body.len() as u32) << 3 | 5).to_le_bytes();
        frame.extend(&block[..3]);
        frame.extend(body);

        // Sequences run in order: output that ends before the invalid one is too
        // small, whatever follows.
        let mut d = fresh();
        let mut out = [0; 8 + 600 * 3];
        for valid in [64, 65] {
            assert_eq!(
                d.decode(&frame, &mut out[..8 + valid * 3]),
                Err(Error::OutputTooSmall)
            );
        }
        assert_eq!(
            d.decode(&frame, &mut out[..8 + 66 * 3]),
            Err(Error::Corrupt)
        );
        assert_eq!(d.decode(&frame, &mut out), Err(Error::Corrupt));
    });
}

#[test]
fn corruption() {
    both(corruption_on_path);
}

fn corruption_on_path() {
    let mut rng = Rng(0x0C02_2097_0C02_2097);
    let dict = trained(&mut rng);
    let frames = damageable(&mut rng, &dict);
    let mut ours = [decoder(None), decoder(Some(&dict))];
    let mut theirs = [
        zstd::bulk::Decompressor::new().unwrap(),
        zstd::bulk::Decompressor::with_dictionary(&dict).unwrap(),
    ];
    let mut out = Vec::new();
    let (mut both, mut only_ours, mut only_theirs) = (0, 0, 0);
    for case in 0..40_000 {
        let (f, len, with_dict) = &frames[rng.below(frames.len())];
        let mut m = f.clone();
        for _ in 0..1 + rng.below(2) * rng.below(3) {
            mutate(&mut rng, &mut m);
        }
        let cap = len + 64 + rng.below(2) * 20_000;
        out.clear();
        out.resize(cap, 0);
        let a = ours[*with_dict as usize].decode(&m, &mut out).ok();
        let a = a.map(|n| &out[..n]);
        let b = theirs[*with_dict as usize].decompress(&m, cap).ok();
        match (a, &b) {
            (Some(x), Some(y)) => {
                assert!(
                    x == &y[..],
                    "case {case}: the decoders disagree on the content"
                );
                both += 1;
            }
            (Some(_), None) => only_ours += 1,
            (None, Some(_)) => only_theirs += 1,
            (None, None) => {}
        }
        let v = ours[*with_dict as usize].decode_to_vec(&m, cap).ok();
        assert!(v.as_deref() == a, "case {case}: decode_to_vec disagrees");
        #[cfg(feature = "std")]
        if case % 3 == 0 {
            let d = with_dict.then_some(&dict[..]);
            let r = stream(&m, d, 1 + rng.below(30_000)).ok();
            let agree = match (&r, a) {
                (Some(v), Some(x)) => v == x,
                // The reader is not bound by `cap`.
                (Some(v), None) => v.len() > cap,
                (None, None) => true,
                // Nor the slice decoder by the reader's window limit.
                (None, Some(_)) => frame_info(&m).is_ok_and(|i| i.window_size > MAX_WINDOW),
            };
            assert!(agree, "case {case}: the reader disagrees");
        }
    }
    // Most damage is caught by both, and some is harmless to both.
    assert!(both > 1000, "{both} cases decoded by both");
    // This decoder checks more than the reference: frames it alone decodes are rare.
    println!(
        "{both} decoded by both, {only_theirs} by the reference alone, {only_ours} by this one"
    );
    assert!(
        only_ours * 1000 < both,
        "{only_ours} frames the reference refuses"
    );
}

/// What a reader gave: the content, or what it yielded before the error and the error.
#[cfg(feature = "std")]
fn outcome(r: impl Read, step: usize) -> Result<Vec<u8>, (usize, io::ErrorKind, String)> {
    let mut r = r;
    let mut out = Vec::new();
    let mut buf = vec![0u8; step];
    loop {
        match r.read(&mut buf) {
            Ok(0) => return Ok(out),
            Ok(n) => out.extend(&buf[..n]),
            Err(e) => return Err((out.len(), e.kind(), e.to_string())),
        }
    }
}

/// The two paths take the same decision on every damaged frame, with the same bytes or
/// the same error, through every entry point.
#[test]
fn paths_agree() {
    if !cpu::x86_64_v3_available() {
        return;
    }
    let mut rng = Rng(0x9A75_A62E_9A75_A62E);
    let dict = trained(&mut rng);
    let frames = damageable(&mut rng, &dict);
    let pair = |v3: bool| {
        V3.set(v3);
        [decoder(None), decoder(Some(&dict))]
    };
    let (mut portable, mut fast) = (pair(false), pair(true));
    let (mut out, mut other) = (Vec::new(), Vec::new());
    let mut decoded = 0;
    for case in 0..60_000 {
        let (f, len, with_dict) = &frames[rng.below(frames.len())];
        let which = *with_dict as usize;
        let mut m = f.clone();
        for _ in 0..rng.below(2) + rng.below(2) * rng.below(3) {
            mutate(&mut rng, &mut m);
        }
        let cap = match rng.below(8) {
            0 => rng.below(len + 1),
            _ => len + 64 + rng.below(2) * 20_000,
        };
        for o in [&mut out, &mut other] {
            o.clear();
            o.resize(cap, 0);
        }
        let a = portable[which].decode(&m, &mut out);
        let b = fast[which].decode(&m, &mut other);
        assert_eq!(a, b, "case {case}: the paths disagree");
        if let Ok(n) = a {
            assert!(out[..n] == other[..n], "case {case}: the contents differ");
            decoded += 1;
        }
        if case % 4 == 0 {
            let a = portable[which].decode_to_vec(&m, cap);
            let b = fast[which].decode_to_vec(&m, cap);
            assert!(a == b, "case {case}: the paths disagree in decode_to_vec");
            #[cfg(feature = "std")]
            {
                let step = 1 + rng.below(30_000);
                let d = with_dict.then_some(&dict[..]);
                let [a, b] = [false, true].map(|v3| {
                    V3.set(v3);
                    let state = State::with_decoder(decoder(d));
                    outcome(Reader::with_state(&m[..], MAX_WINDOW, state), step)
                });
                assert!(a == b, "case {case}: the paths disagree in the reader");
            }
        }
    }
    V3.set(false);
    assert!(decoded > 5000, "{decoded} cases decoded");
    println!("{decoded} decoded by both paths, no disagreement");
}

/// Everything `r` yields, read into buffers of `sizes` and then of 64 KiB. A source that
/// would block is asked again.
#[cfg(feature = "std")]
fn read_sized(mut r: impl Read, sizes: &[usize]) -> io::Result<Vec<u8>> {
    let mut out = Vec::new();
    let mut sizes = sizes.iter();
    loop {
        let mut buf = vec![0xC3u8; *sizes.next().unwrap_or(&(64 << 10))];
        let n = loop {
            match r.read(&mut buf) {
                Err(e) if e.kind() == io::ErrorKind::WouldBlock => {}
                r => break r?,
            }
        };
        if n == 0 && !buf.is_empty() {
            return Ok(out);
        }
        out.extend(&buf[..n]);
    }
}

/// [`read_sized`] over a [`Flaky`] source, whose errors all come back to be retried. A
/// reader that latched one of them as its own would repeat it until the bound.
#[cfg(feature = "std")]
fn read_sized_flaky(mut r: impl Read, sizes: &[usize]) -> io::Result<Vec<u8>> {
    let mut out = Vec::new();
    let mut sizes = sizes.iter();
    loop {
        let mut buf = vec![0xC3u8; *sizes.next().unwrap_or(&(64 << 10))];
        let mut failures = 0;
        let n = loop {
            match r.read(&mut buf) {
                Err(e) if failures < 100 => {
                    assert!(matches!(
                        e.kind(),
                        io::ErrorKind::WouldBlock
                            | io::ErrorKind::UnexpectedEof
                            | io::ErrorKind::InvalidData
                    ));
                    failures += 1;
                }
                r => break r?,
            }
        };
        if n == 0 && !buf.is_empty() {
            return Ok(out);
        }
        out.extend(&buf[..n]);
    }
}

/// A read buffer that holds a frame, or a good part of one, is decoded into: whatever
/// the sizes of the buffers and wherever they change, the bytes are the same.
#[cfg(feature = "std")]
#[test]
fn reads_into_the_buffer_of_the_caller() {
    both(reads_into_the_buffer_of_the_caller_on_path);
}

#[cfg(feature = "std")]
fn reads_into_the_buffer_of_the_caller_on_path() {
    let mut rng = Rng(0xD12E_C7ED_D12E_C7ED);
    let dict = trained(&mut rng);
    for i in 0..150 {
        let raw = any(&mut rng, if i % 10 == 0 { 1_500_000 } else { 60_000 });
        let n = raw.len();
        let d = (i % 5 == 0).then_some(&dict[..]);
        let mut p = vec![CParameter::ChecksumFlag(i % 3 == 0)];
        if i % 4 == 1 {
            p.push(CParameter::WindowLog(rng.range(10, 17) as u32));
        }
        let level = rng.range(-3, if n > 100_000 { 4 } else { 12 });
        let mut all = match i % 3 {
            0 => compress_stream(&raw, level, p, &[rng.below(n + 1)], d),
            _ => compress(&raw, level, p, d),
        };
        let mut want = raw.clone();
        if i % 4 == 0 {
            all.extend(skippable(&mut rng, 1));
            all.extend(compress(&raw, 1, vec![], d));
            want.extend(&raw);
        }
        let total = want.len();
        let random: Vec<usize> = (0..6).map(|_| rng.below(2 * n + 2)).collect();
        let plans: [&[usize]; 12] = [
            &[n],
            &[n + 1],
            &[n.saturating_sub(1), 1],
            &[n.saturating_sub(1), 0, 1 << 20],
            &[1 + rng.below(40), n + 100],
            &[n / 2 + rng.below(1000), n],
            &[n + (1 << 20)],
            &[total],
            &[total + 1],
            &[n + rng.below(n + 1)],
            &[rng.below(n + 1), rng.below(n + 1), n],
            &random,
        ];
        for plan in plans {
            let state = State::with_decoder(decoder(d));
            let got = read_sized(Reader::with_state(&all[..], MAX_WINDOW, state), plan);
            assert!(got.unwrap() == want, "frame {i}, buffers {plan:?}");
            // The source fails between blocks: nothing decoded is lost or repeated.
            let src = Flaky {
                data: &all,
                rng: Rng(rng.next() | 1),
                reads: 0,
                largest: 0,
            };
            let state = State::with_decoder(decoder(d));
            let got = read_sized_flaky(Reader::with_state(src, MAX_WINDOW, state), plan);
            assert!(
                got.unwrap() == want,
                "frame {i}, buffers {plan:?}, failing source"
            );
        }
        // Damage is an error or other bytes, and never more than the frame declares.
        if n > 30 {
            let mut bad = all.clone();
            let at = 6 + rng.below(bad.len() - 6);
            bad[at] ^= 1 << rng.below(8);
            let whole = read_sized(reader(&bad[..], MAX_WINDOW), &[total + 1]);
            let pieces = read_sized(reader(&bad[..], MAX_WINDOW), &[4099; 4]);
            match (whole, pieces) {
                (Ok(a), Ok(b)) => assert!(a == b, "frame {i}"),
                (Err(a), Err(b)) => assert_eq!(a.to_string(), b.to_string(), "frame {i}"),
                (a, b) => panic!("frame {i}: {:?} and {:?}", a.is_ok(), b.is_ok()),
            }
        }
    }
}

/// Reads all of `frame` into `buf`, which holds it, and returns the state.
#[cfg(feature = "std")]
fn read_whole(frame: &[u8], state: State, buf: &mut [u8]) -> (State, usize) {
    let mut r = Reader::with_state(frame, MAX_WINDOW, state);
    let mut at = 0;
    loop {
        match r.read(&mut buf[at..]).unwrap() {
            0 => return (r.into_state(), at),
            n => at += n,
        }
    }
}

/// A frame read into a buffer that holds it needs no window buffer. A state that read
/// one in pieces holds a window, until it is trimmed.
#[cfg(feature = "std")]
#[test]
fn a_whole_read_keeps_no_window() {
    both(a_whole_read_keeps_no_window_on_path);
}

#[cfg(feature = "std")]
fn a_whole_read_keeps_no_window_on_path() {
    let mut rng = Rng(0x0077_1BD0_0077_1BD0);
    let raw = data(&mut rng, 3 << 20, 4);
    let sized = compress(&raw, 1, vec![CParameter::WindowLog(19)], None);
    let unsized_ = compress_stream(&raw, 1, vec![CParameter::WindowLog(19)], &[], None);
    let mut buf = vec![0u8; raw.len() + 1];
    // Tables, a block of input and a block of literals.
    let small = 400 << 10;
    for f in [&sized, &unsized_] {
        let (mut state, n) = read_whole(f, fresh_state(), &mut buf);
        assert!(n == raw.len() && buf[..n] == raw);
        let size = state.size();
        assert!(size < small, "{size}");
        for _ in 0..3 {
            (state, _) = read_whole(f, state, &mut buf);
            assert_eq!(state.size(), size);
        }
        let got = drain(Reader::with_state(&f[..], MAX_WINDOW, state), 64 << 10);
        assert!(got.unwrap() == raw);
    }
    let mut r = reader(&sized[..], MAX_WINDOW);
    assert!(drain(&mut r, 64 << 10).unwrap() == raw);
    let mut state = r.into_state();
    assert!(state.size() > 512 << 10);
    state.trim(small);
    assert!(state.size() < small);
    let (mut state, n) = read_whole(&sized, state, &mut buf);
    assert!(n == raw.len() && buf[..n] == raw);
    state.trim(0);
    assert_eq!(state.size(), fresh_state().size());
    let (_, n) = read_whole(&sized, state, &mut buf);
    assert!(n == raw.len() && buf[..n] == raw);
}

/// Decoders share a prepared dictionary: each holds its own tables and nothing of it.
#[test]
fn prepared_dictionaries() {
    both(prepared_dictionaries_on_path);
}

fn prepared_dictionaries_on_path() {
    let mut rng = Rng(0x5A4E_DD1C_5A4E_DD1C);
    let formatted = trained(&mut rng);
    let raw_content = data(&mut rng, 30_000, 0);
    for dict in [&formatted, &raw_content] {
        let shared = Dictionary::new(dict).unwrap();
        let mut own = fresh();
        own.set_dictionary(dict).unwrap();
        let mut users: Vec<Decoder> = (0..3)
            .map(|_| {
                let mut d = fresh();
                d.set_prepared_dictionary(&shared.clone());
                d
            })
            .collect();
        assert!(shared.size() >= dict.len());
        assert!(shared.size() < dict.len() + (80 << 10));
        for d in &users {
            assert_eq!(d.size(), fresh().size());
        }
        assert!(own.size() >= fresh().size() + dict.len());
        for i in 0..60 {
            let raw = match i % 4 {
                0 => any(&mut rng, 100_000),
                _ => small(&mut rng),
            };
            let f = compress(&raw, rng.range(-3, 12), vec![], Some(dict));
            let want = own.decode_to_vec(&f, raw.len()).unwrap();
            assert!(want == raw);
            for d in &mut users {
                assert!(d.decode_to_vec(&f, raw.len()).unwrap() == raw);
            }
            #[cfg(feature = "std")]
            {
                let state = State::with_decoder(users.swap_remove(0));
                let mut r = Reader::with_state(&f[..], MAX_WINDOW, state);
                assert!(drain(&mut r, 1 + rng.below(5000)).unwrap() == raw);
                users.push(r.into_state().into_decoder());
            }
        }
        // A plain frame needs no dictionary and ignores the one loaded.
        let raw = small(&mut rng);
        let f = compress(&raw, 3, vec![], None);
        assert!(users[0].decode_to_vec(&f, raw.len()).unwrap() == raw);
    }
    assert!(matches!(
        Dictionary::new(&formatted[..40]),
        Err(Error::Dictionary)
    ));
}

/// The vector of a decoded frame holds little more than the frame.
#[test]
fn vectors_are_sized_to_the_content() {
    both(vectors_are_sized_to_the_content_on_path);
}

fn vectors_are_sized_to_the_content_on_path() {
    let mut rng = Rng(0x7EC7_025A_7EC7_025A);
    let mut d = fresh();
    for i in 0..60 {
        let raw = any(&mut rng, if i % 6 == 0 { 2_000_000 } else { 50_000 });
        let n = raw.len();
        let f = compress(&raw, 1, vec![], None);
        let v = d.decode_to_vec(&f, usize::MAX).unwrap();
        assert!(v == raw && v.capacity() == n);
        let f = compress_stream(&raw, 1, vec![], &[n / 2], None);
        for max in [usize::MAX, n + 1, n] {
            let v = d.decode_to_vec(&f, max).unwrap();
            assert!(v == raw, "frame {i}, limit {max}");
            assert!(v.capacity() <= n + n / 8 + 4096, "{} for {n}", v.capacity());
        }
        if n > 0 {
            assert_eq!(d.decode_to_vec(&f, n - 1), Err(Error::OutputTooSmall));
        }
    }
}

/// Pools keep decoders, states and dictionaries in statics and hand them across threads.
#[test]
fn pooled_types_cross_threads() {
    fn shared<T: Send + Sync>() {}
    shared::<Decoder>();
    shared::<State>();
    shared::<Dictionary>();
    #[cfg(feature = "std")]
    shared::<Reader<std::fs::File>>();
}
