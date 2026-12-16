//! The encoder against both decoders: every frame decodes to its input with this crate
//! and with the reference C library, is the same however its input was written, and
//! does not change from one version of the encoder to the next without notice.

#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

#[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
#[path = "../src/cpu.rs"]
mod cpu;

#[cfg(feature = "std")]
use std::io::{self, Read, Write};

use zstd_codec::{Decoder, Encoder, EncoderDictionary, Level, frame_info};
#[cfg(feature = "std")]
use zstd_codec::{Reader, Writer};

const BLOCK: usize = 128 << 10;
/// What the reference decoder accepts by default, and the readers of the callers.
#[cfg(feature = "std")]
const MAX_WINDOW: u64 = 1 << 27;
const LEVELS: [Level; 6] = [
    Level::Fast,
    Level::Better,
    Level::Best,
    Level::FastDecode,
    Level::Strong,
    Level::Max,
];

fn window(level: Level) -> usize {
    match level {
        Level::Fast => 1 << 19,
        Level::Better => 1 << 21,
        Level::Best => 1 << 21,
        Level::FastDecode => 1 << 21,
        Level::Strong | Level::Max => 1 << 27,
        level => panic!("no window for {level:?}"),
    }
}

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

    fn fill(&mut self, v: &mut Vec<u8>, n: usize) {
        for _ in 0..n.div_ceil(8) {
            v.extend(self.next().to_le_bytes());
        }
    }
}

const KINDS: usize = 12;

/// `len` bytes of `kind`. The golden test pins frames of this data: changing what a
/// kind generates changes them.
fn data(rng: &mut Rng, len: usize, kind: usize) -> Vec<u8> {
    let mut v = Vec::with_capacity(len + 8192);
    let vocab: Vec<Vec<u8>> = (0..200)
        .map(|_| {
            let n = 2 + rng.below(9);
            (0..n)
                .map(|_| b'a' + rng.below(26).min(rng.below(26)) as u8)
                .collect()
        })
        .collect();
    let period = 1 + rng.below(40);
    while v.len() < len {
        match if kind == 11 { rng.below(11) } else { kind } {
            // Zeros.
            0 => v.resize(v.len() + 1 + rng.below(4000), 0),
            // One byte.
            1 => {
                let n = if kind == 1 {
                    len
                } else {
                    v.len() + 1 + rng.below(3000)
                };
                v.resize(n, 0xAB);
            }
            // A short period.
            2 => {
                for i in 0..1 + rng.below(3000) {
                    v.push((i % period) as u8 ^ 0x55);
                }
            }
            // Noise.
            3 => {
                let n = 1 + rng.below(3000);
                rng.fill(&mut v, n);
            }
            // Words of skewed letters.
            4 => {
                for _ in 0..50 {
                    v.extend(&vocab[rng.below(200).min(rng.below(200))]);
                    v.push(b' ');
                }
            }
            // Records.
            5 => {
                for i in 0..40u32 {
                    v.extend(i.to_le_bytes());
                    v.extend((rng.below(1000) as u16).to_le_bytes());
                    v.extend([0, 0, 7]);
                }
            }
            // Copies from far back, some beyond any window.
            6 => {
                if v.len() < 4096 {
                    rng.fill(&mut v, 4096);
                }
                let n = 8 + rng.below(3000).min(v.len() - 1);
                let far = [1 << 12, 1 << 17, 1 << 19, 1 << 21, 1 << 22][rng.below(5)];
                let at = v.len() - 1 - rng.below(far.min(v.len() - n));
                let at = at.min(v.len() - n);
                v.extend_from_within(at..at + n);
                let n = rng.below(64);
                rng.fill(&mut v, n);
            }
            // Every byte value, skewed: literals whose tree has more than 128 weights.
            7 => {
                for _ in 0..2000 {
                    let b = rng.below(256).min(rng.below(256)).min(rng.below(256));
                    v.push(b as u8);
                }
            }
            // A few byte values.
            8 => {
                for _ in 0..2000 {
                    v.push(b"abc"[rng.below(3).min(rng.below(3))]);
                }
            }
            // The same match after the same literals, over and over.
            9 => {
                if v.len() < 64 {
                    rng.fill(&mut v, 64);
                }
                for _ in 0..100 {
                    let at = v.len() - 40;
                    v.extend_from_within(at..at + 12);
                    v.extend((rng.next() as u32).to_le_bytes());
                }
            }
            // Runs and near copies.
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

/// One frame of `src`, written `cut` bytes at a time, or at once if `cut` is 0, or in
/// pieces of random sizes if it is `usize::MAX`.
#[cfg(feature = "std")]
fn write(src: &[u8], pledged: bool, cut: usize, state: Encoder) -> (Vec<u8>, Encoder) {
    let mut w = Writer::with_state(Vec::new(), pledged.then_some(src.len() as u64), state);
    match cut {
        0 => w.write_all(src).unwrap(),
        usize::MAX => {
            let mut rng = Rng(src.len() as u64 + 1);
            let mut rest = src;
            while !rest.is_empty() {
                let n = match rng.below(4) {
                    0 => 1 + rng.below(8),
                    1 => 1 + rng.below(5000),
                    2 => BLOCK - 2 + rng.below(5),
                    _ => 1 + rng.below(700_000),
                }
                .min(rest.len());
                w.write_all(&rest[..n]).unwrap();
                rest = &rest[n..];
            }
        }
        n => src.chunks(n).for_each(|c| w.write_all(c).unwrap()),
    }
    w.finish().unwrap()
}

fn frame(src: &[u8], level: Level, pledged: bool) -> Vec<u8> {
    #[cfg(feature = "std")]
    {
        write(src, pledged, 0, Encoder::new(level)).0
    }
    #[cfg(not(feature = "std"))]
    {
        let mut dst = Vec::new();
        let mut enc = Encoder::new(level);
        if pledged {
            enc.compress(src, &mut dst);
        } else {
            enc.compress_unsized(src, &mut dst);
        }
        dst
    }
}

/// Checks that `frame` decodes to `src` everywhere and declares what it should.
fn check(src: &[u8], frame: &[u8], level: Level, pledged: bool) {
    check_sum(src, frame, level, pledged, false);
}

fn check_sum(src: &[u8], frame: &[u8], level: Level, pledged: bool, checksum: bool) {
    let what = format!("{} bytes, {level:?}, pledged {pledged}", src.len());
    let info = frame_info(frame).expect(&what);
    let declared = (pledged || src.is_empty()).then_some(src.len() as u64);
    assert_eq!(info.content_size, declared, "{what}");
    assert!(info.checksum == checksum && info.dict_id == 0, "{what}");
    assert!(
        info.window_size <= (window(level) as u64).max(1024),
        "{what}"
    );
    let c = zstd::stream::decode_all(frame).expect(&what);
    assert!(c == src, "reference decoder: {what}");
    let ours = Decoder::new().decode_to_vec(frame, src.len()).expect(&what);
    assert!(ours == src, "decoder: {what}");
}

/// Also through the streaming reader, a few bytes of input at a time.
#[cfg(feature = "std")]
fn check_reader(src: &[u8], frame: &[u8]) {
    struct Slow<'a>(&'a [u8]);
    impl Read for Slow<'_> {
        fn read(&mut self, buf: &mut [u8]) -> io::Result<usize> {
            let n = buf.len().min(self.0.len()).min(4099);
            buf[..n].copy_from_slice(&self.0[..n]);
            self.0 = &self.0[n..];
            Ok(n)
        }
    }
    let mut out = Vec::new();
    let mut r = Reader::new(Slow(frame), MAX_WINDOW);
    let mut buf = [0u8; 3001];
    loop {
        let n = r.read(&mut buf).unwrap();
        if n == 0 {
            break;
        }
        out.extend_from_slice(&buf[..n]);
    }
    assert!(out == src, "reader: {} bytes", src.len());
}

/// Encodes `src` every way and checks the frames: the same bytes for any cut, for a
/// reused state, and from [`Encoder::compress`] or [`Encoder::compress_unsized`].
fn all_ways(src: &[u8], _cuts: &[usize], state: &mut [Encoder; LEVELS.len()]) {
    for (i, level) in LEVELS.into_iter().enumerate() {
        // Max takes seconds per MiB. `golden_max` covers a 5 MiB input.
        if level == Level::Max && src.len() > MAX_ALL_WAYS {
            continue;
        }
        for pledged in [false, true] {
            let f = frame(src, level, pledged);
            check(src, &f, level, pledged);
            #[cfg(feature = "std")]
            for &cut in _cuts {
                let (g, s) = write(src, pledged, cut, std::mem::take(&mut state[i]));
                state[i] = s;
                assert!(
                    f == g,
                    "{} bytes, {level:?}, pledged {pledged}, cut {cut}",
                    src.len()
                );
            }
            let mut g = Vec::new();
            match pledged {
                true => state[i].compress(src, &mut g),
                false => state[i].compress_unsized(src, &mut g),
            }
            assert!(
                f == g,
                "{} bytes, {level:?}, pledged {pledged}, at once",
                src.len()
            );
            // With a checksum: the same frame, flagged, and four bytes more.
            if src.len() % 3 != 1 {
                continue;
            }
            let mut want = f.clone();
            want[4] |= 4;
            want.extend_from_slice(&(Xxh64::hash(src) as u32).to_le_bytes());
            #[cfg(feature = "std")]
            {
                let cut = _cuts.first().copied().unwrap_or(0);
                let w = Writer::with_state(Vec::new(), None, std::mem::take(&mut state[i]));
                let (_, s) = w.checksum(true).finish().unwrap();
                let (g, s) = write(src, pledged, cut, s);
                assert!(s.checksum());
                assert!(g == want, "{} bytes, {level:?}, checksum", src.len());
                check_sum(src, &g, level, pledged, true);
                state[i] = s;
            }
            let s = &mut state[i];
            s.set_checksum(true);
            let mut g = Vec::new();
            match pledged {
                true => s.compress(src, &mut g),
                false => s.compress_unsized(src, &mut g),
            }
            assert!(
                g == want,
                "{} bytes, {level:?}, checksum at once",
                src.len()
            );
            s.set_checksum(false);
        }
    }
}

/// The longest input [`all_ways`] encodes at [`Level::Max`].
const MAX_ALL_WAYS: usize = 2 << 20;

fn states() -> [Encoder; LEVELS.len()] {
    LEVELS.map(Encoder::new)
}

#[test]
fn every_small_length() {
    let mut rng = Rng(0x5EED);
    let mut state = states();
    for kind in 0..KINDS {
        let whole = data(&mut rng, 2100, kind);
        for len in 0..=2100 {
            // Every length for some kinds, one in four for the others.
            if kind >= 3 && len % 4 != kind % 4 {
                continue;
            }
            let cuts: &[usize] = if len % 16 == kind { &[1, 7] } else { &[] };
            all_ways(&whole[..len], cuts, &mut state);
        }
    }
}

/// Lengths around the block size, the windows, the input buffers and the sizes at which
/// the header changes shape.
#[test]
fn boundaries() {
    let mut lens = vec![];
    for at in [
        255usize,
        256,
        65791,
        65792,
        BLOCK,
        2 * BLOCK,
        3 * BLOCK,
        1 << 19,
        (1 << 19) + BLOCK,
        (2 << 19) + BLOCK,
        (3 << 19) + BLOCK,
        1 << 21,
        (2 << 21) + BLOCK,
    ] {
        lens.extend([at - 1, at, at + 1]);
    }
    lens.extend([(2 << 21) + 2 * BLOCK + 3, (3 << 21) + BLOCK]);
    let mut rng = Rng(0xB0D5);
    let mut state = states();
    let longest = *lens.iter().max().unwrap();
    let sources = [4, 6, 11].map(|kind| data(&mut rng, longest, kind));
    for (i, &len) in lens.iter().enumerate() {
        let src = &sources[i % 3][..len];
        let cuts: &[usize] = match i % 4 {
            0 => &[BLOCK],
            1 => &[8191],
            2 => &[usize::MAX],
            _ => &[BLOCK + 1, if len < 600_000 { 1 } else { 65537 }],
        };
        all_ways(src, cuts, &mut state);
        #[cfg(feature = "std")]
        if i % 5 == 0 {
            check_reader(src, &frame(src, Level::Fast, false));
        }
    }
}

/// What the frames of a test were made of.
#[derive(Default, Debug)]
struct Seen {
    /// Raw, single-byte and compressed blocks.
    blocks: [usize; 3],
    /// Raw, single-byte, compressed and treeless literals.
    literals: [usize; 4],
    one_stream: usize,
    four_streams: usize,
    weights_direct: usize,
    weights_compressed: usize,
    /// Predefined, single, described and repeated tables, for literal lengths, offsets
    /// and match lengths.
    modes: [[usize; 4]; 3],
    no_sequences: usize,
    sequences: usize,
    literal_bytes: usize,
}

impl Seen {
    fn frame(&mut self, f: &[u8]) {
        let d = f[4];
        let single = d & 0x20 != 0;
        let fcs = [single as usize, 2, 4, 8][(d >> 6) as usize];
        let mut at = 5 + !single as usize + fcs;
        loop {
            let h = u32::from_le_bytes([f[at], f[at + 1], f[at + 2], 0]);
            let (last, kind, size) = (h & 1 != 0, (h >> 1) & 3, (h >> 3) as usize);
            at += 3;
            self.blocks[kind as usize] += 1;
            match kind {
                0 => at += size,
                1 => at += 1,
                _ => {
                    self.block(&f[at..at + size]);
                    at += size;
                }
            }
            if last {
                break;
            }
        }
        assert_eq!(at, f.len());
    }

    fn block(&mut self, b: &[u8]) {
        let kind = b[0] & 3;
        let format = (b[0] >> 2) & 3;
        self.literals[kind as usize] += 1;
        let v = b.iter().take(5).rev().fold(0u64, |v, &x| v << 8 | x as u64);
        let at = if kind < 2 {
            let (header, n) = match format {
                0 | 2 => (1, v >> 3 & 0x1F),
                1 => (2, v >> 4 & 0xFFF),
                _ => (3, v >> 4 & 0xF_FFFF),
            };
            self.literal_bytes += n as usize;
            header + if kind == 0 { n as usize } else { 1 }
        } else {
            let (header, size) = match format {
                0 | 1 => (3, v >> 14 & 0x3FF),
                2 => (4, v >> 18 & 0x3FFF),
                _ => (5, v >> 22 & 0x3_FFFF),
            };
            self.literal_bytes +=
                (v >> 4) as usize & [0x3FF, 0x3FF, 0x3FFF, 0x3_FFFF][format as usize];
            if format == 0 {
                self.one_stream += 1;
            } else {
                self.four_streams += 1;
            }
            if kind == 2 {
                if b[header] < 128 {
                    self.weights_compressed += 1;
                } else {
                    self.weights_direct += 1;
                }
            }
            header + size as usize
        };
        let n = b[at] as usize;
        if n == 0 {
            self.no_sequences += 1;
            assert_eq!(at + 1, b.len());
            return;
        }
        self.sequences += match n {
            0..128 => n,
            128..255 => (n - 128) << 8 | b[at + 1] as usize,
            _ => 0x7F00 + b[at + 1] as usize + ((b[at + 2] as usize) << 8),
        };
        let modes = b[at + 1 + (n >= 128) as usize + (n == 255) as usize];
        for (f, shift) in [6, 4, 2].into_iter().enumerate() {
            self.modes[f][(modes >> shift & 3) as usize] += 1;
        }
    }
}

/// Every kind of block, of literals and of table is written, and decodes.
#[test]
fn kinds_and_modes() {
    let mut rng = Rng(0xC0DE);
    let mut seen = Seen::default();
    let mut state = states();
    for kind in 0..KINDS {
        for len in [300, 5000, 70_000, 300_000, 700_000] {
            let src = data(&mut rng, len, kind);
            all_ways(&src, &[usize::MAX], &mut state);
            for level in LEVELS {
                seen.frame(&frame(&src, level, true));
            }
        }
    }
    // Noise between matches at one distance: every sequence alike.
    let mut src = Vec::new();
    rng.fill(&mut src, 64);
    for _ in 0..500 {
        let at = src.len() - 24;
        src.extend_from_within(at..at + 8);
        src.extend((rng.next() as u32 | 0x8080_8080).to_le_bytes());
    }
    all_ways(&src, &[1], &mut state);
    seen.frame(&frame(&src, Level::Fast, true));
    // Pieces seen in a first block, then with a zero between them: literals of a
    // single value.
    let mut pieces = Vec::new();
    rng.fill(&mut pieces, 64 * 16);
    let mut src = vec![1, 2];
    while src.len() < BLOCK + 3000 * 17 {
        src.extend_from_slice(&pieces[16 * rng.below(64)..][..16]);
        src.push(if src.len() < BLOCK {
            rng.next() as u8 | 1
        } else {
            0
        });
    }
    all_ways(&src, &[1000], &mut state);
    seen.frame(&frame(&src, Level::Fast, true));
    // Four low byte values: a tree short enough to be written as it is.
    let src: Vec<u8> = (0..5000)
        .map(|_| rng.below(4).min(rng.below(4)) as u8)
        .collect();
    all_ways(&src, &[1], &mut state);
    seen.frame(&frame(&src, Level::Fast, true));
    println!("{seen:?}");
    assert!(seen.blocks.iter().all(|&n| n > 0), "{seen:?}");
    assert!(seen.literals.iter().all(|&n| n > 0), "{seen:?}");
    assert!(seen.modes.iter().flatten().all(|&n| n > 0), "{seen:?}");
    assert!(seen.one_stream > 0 && seen.four_streams > 0, "{seen:?}");
    assert!(
        seen.weights_direct > 0 && seen.weights_compressed > 0,
        "{seen:?}"
    );
    assert!(seen.no_sequences > 0, "{seen:?}");
}

fn random_cases(seed: u64, count: usize, max: usize) {
    let mut rng = Rng(seed);
    let mut state = states();
    for _ in 0..count {
        let len = match rng.below(8) {
            0 => rng.below(max),
            1 | 2 => rng.below(max / 16),
            _ => rng.below(max / 256 + 2),
        };
        let kind = rng.below(KINDS);
        let src = data(&mut rng, len, kind);
        let cut = [usize::MAX, 1 + rng.below(9), 1 + rng.below(300_000)][rng.below(3)];
        let cut = if len > 200_000 && cut < 10 { 4097 } else { cut };
        all_ways(&src, &[cut], &mut state);
    }
}

#[test]
fn random() {
    random_cases(0xFACE, 450, 2 << 20);
}

/// `ZSTD_CODEC_ENCODE_CASES` cases from seed `ZSTD_CODEC_ENCODE_SEED`.
#[test]
#[ignore]
fn random_long() {
    let var = |name: &str, or: u64| {
        std::env::var(name)
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(or)
    };
    let count = var("ZSTD_CODEC_ENCODE_CASES", 6_000) as usize;
    random_cases(var("ZSTD_CODEC_ENCODE_SEED", 1), count, 12 << 20);
}

#[test]
fn empty_and_pledges() {
    const EMPTY: [u8; 9] = [0x28, 0xB5, 0x2F, 0xFD, 0x20, 0x00, 0x01, 0x00, 0x00];
    for level in LEVELS {
        // Nothing written: an empty frame, whatever was pledged.
        #[cfg(feature = "std")]
        for pledged in [None, Some(0), Some(7), Some(1 << 40)] {
            let w = Writer::with_state(Vec::new(), pledged, Encoder::new(level));
            assert_eq!(w.finish().unwrap().0, EMPTY);
            let mut w = Writer::with_state(Vec::new(), pledged, Encoder::new(level));
            w.write_all(&[]).unwrap();
            w.flush().unwrap();
            assert_eq!(w.finish().unwrap().0, EMPTY);
        }
        let mut out = Vec::new();
        Encoder::new(level).compress(&[], &mut out);
        assert_eq!(out, EMPTY);
        // Less than pledged.
        #[cfg(feature = "std")]
        for (pledged, written) in [(7u64, 6usize), (300_000, 299_999), (1 << 40, 1)] {
            let mut w = Writer::with_state(Vec::new(), Some(pledged), Encoder::new(level));
            w.write_all(&vec![1; written]).unwrap();
            let e = w.finish().err().unwrap();
            assert_eq!(e.kind(), io::ErrorKind::InvalidInput);
        }
        // More than pledged: refused when written, and the frame is lost.
        #[cfg(feature = "std")]
        for (pledged, written) in [(0u64, 1usize), (7, 8), (300_000, 300_001)] {
            let mut w = Writer::with_state(Vec::new(), Some(pledged), Encoder::new(level));
            let e = w.write_all(&vec![1; written]).unwrap_err();
            assert_eq!(e.kind(), io::ErrorKind::InvalidInput);
            assert!(w.write(&[1]).is_err());
            assert!(w.finish().is_err());
        }
    }
    // With a checksum, and one that is wrong.
    for level in LEVELS {
        let src = b"a checksum covers the content, not the frame".repeat(40);
        let mut f = Vec::new();
        let mut enc = Encoder::new(level).with_checksum(true);
        enc.compress(&[], &mut f);
        assert_eq!(f.len(), 13);
        assert_eq!(
            f[..9],
            [0x28, 0xB5, 0x2F, 0xFD, 0x24, 0x00, 0x01, 0x00, 0x00]
        );
        assert!(zstd::stream::decode_all(&f[..]).unwrap().is_empty());
        assert!(Decoder::new().decode_to_vec(&f, 0).unwrap().is_empty());
        #[cfg(feature = "std")]
        let mut enc = {
            let w = Writer::with_state(Vec::new(), Some(9), enc);
            let (g, enc) = w.finish().unwrap();
            assert_eq!(f, g);
            enc
        };
        f.clear();
        enc.compress(&src, &mut f);
        assert!(zstd::stream::decode_all(&f[..]).unwrap() == src);
        let last = f.len() - 1;
        f[last] ^= 1;
        assert!(zstd::stream::decode_all(&f[..]).is_err());
        assert!(Decoder::new().decode_to_vec(&f, src.len()).is_err());
        // The setting survives a trim, and is refused once bytes were written.
        enc.trim(0);
        assert!(enc.checksum());
        #[cfg(feature = "std")]
        {
            let mut w = Writer::with_state(Vec::new(), None, enc);
            w.write_all(b"x").unwrap();
            let (g, enc) = w.checksum(false).finish().unwrap();
            assert!(enc.checksum() && frame_info(&g).unwrap().checksum);
        }
    }
    assert_eq!(zstd_codec::compress(&[]), EMPTY);
    #[cfg(feature = "std")]
    assert_eq!(Writer::new(Vec::new(), None).finish().unwrap().0, EMPTY);
}

/// An encoder of each path this processor supports, at `level`.
fn encoders(level: Level) -> Vec<Encoder> {
    let mut v = vec![Encoder::new(level)];
    #[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
    if cpu::x86_64_v3_available() {
        // SAFETY: the processor has the features, checked above.
        v.push(unsafe { Encoder::new_x86_64_v3(level) });
    }
    v
}

/// Every frame an encoder can write, of `src`: from a slice and through a writer, with
/// and without a pledge, then with each dictionary.
fn all_frames(src: &[u8], enc: &mut Encoder, dicts: &[EncoderDictionary]) -> Vec<Vec<u8>> {
    let mut frames = vec![Vec::new(), Vec::new()];
    enc.compress(src, &mut frames[0]);
    enc.compress_unsized(src, &mut frames[1]);
    #[cfg(feature = "std")]
    for pledged in [false, true] {
        let state = std::mem::replace(enc, Encoder::new(enc.level()));
        let (f, state) = write(src, pledged, 50_001, state);
        *enc = state;
        frames.push(f);
    }
    for d in dicts {
        let mut f = Vec::new();
        enc.compress_with_dictionary(d, src, &mut f);
        frames.push(f);
    }
    frames
}

/// The x86-64-v3 encoder writes the frames of the portable one, at every level, with and
/// without a checksum, a pledge or a dictionary, reused and trimmed.
#[test]
fn every_path_writes_the_same_frames() {
    let mut rng = Rng(0x5A3E);
    let samples: Vec<Vec<u8>> = (0..60)
        .map(|i| {
            let mut s = data(&mut Rng(1 + i % 4), 1500, 4);
            s.extend(data(&mut rng, 300, 9));
            s
        })
        .collect();
    let trained = zstd_codec::train(&samples, 8192).unwrap();
    let raw = data(&mut rng, 40_000, 4);
    let inputs: Vec<Vec<u8>> = [
        (0, 0),
        (7, 1),
        (100, 2),
        (1000, 4),
        (20_000, 7),
        (65_536, 3),
        (70_000, 5),
        (150_000, 8),
        (300_000, 11),
    ]
    .into_iter()
    .map(|(len, kind)| data(&mut rng, len, kind))
    .chain(samples.iter().take(3).cloned())
    .collect();
    for level in LEVELS {
        let dicts = [&trained, &raw].map(|d| EncoderDictionary::new(d, level).unwrap());
        let mut encs = encoders(level);
        if encs.len() < 2 {
            eprintln!("no x86-64-v3 on this processor: one path only");
            return;
        }
        for (i, src) in inputs.iter().enumerate() {
            for checksum in [false, true] {
                let [a, b] = [0, 1].map(|e| {
                    encs[e].set_checksum(checksum);
                    all_frames(src, &mut encs[e], &dicts)
                });
                assert!(a == b, "{level:?} input {i} checksum {checksum}");
            }
            if i % 3 == 2 {
                encs.iter_mut().for_each(|e| e.trim(0));
            }
        }
    }
}

/// A state writes a frame of one block as a new state does, whatever it wrote before:
/// tables that are not cleared for each frame hold nothing that the next takes for its
/// own, when the frames are alike and when their positions start over, after 16 MiB.
#[test]
fn frames_of_one_block_after_others() {
    let mut rng = Rng(0x7AB1E);
    let record = data(&mut rng, BLOCK, 4);
    let inputs: Vec<Vec<u8>> = (0..12)
        .map(|i| {
            let mut s = record[..40_000 + 8_000 * i].to_vec();
            for _ in 0..50 {
                let at = rng.below(s.len());
                s[at] ^= 1 + rng.below(255) as u8;
            }
            s
        })
        .collect();
    let other = [data(&mut rng, 1000, 4), data(&mut rng, 300_000, 7)];
    for level in LEVELS {
        let want: Vec<Vec<u8>> = inputs
            .iter()
            .map(|s| {
                let mut f = Vec::new();
                Encoder::new(level).compress(s, &mut f);
                f
            })
            .collect();
        for mut enc in encoders(level) {
            let mut f = Vec::new();
            for round in 0..if level == Level::Better { 60 } else { 4 } {
                for (i, s) in inputs.iter().enumerate() {
                    f.clear();
                    enc.compress(s, &mut f);
                    assert!(f == want[i], "{level:?} round {round} input {i}");
                }
                if round % 6 > 3 {
                    f.clear();
                    enc.compress(&other[round % 2], &mut f);
                }
            }
        }
    }
}

/// A state abandoned in any frame writes the next one as a new state does, at either
/// level, and an error of the sink is returned.
#[cfg(feature = "std")]
#[test]
fn reuse_and_errors() {
    struct Failing(usize);
    impl Write for Failing {
        fn write(&mut self, b: &[u8]) -> io::Result<usize> {
            if self.0 < b.len() {
                return Err(io::Error::other("full"));
            }
            self.0 -= b.len();
            Ok(b.len())
        }
        fn flush(&mut self) -> io::Result<()> {
            Ok(())
        }
    }
    let mut rng = Rng(0xAB);
    let big = data(&mut rng, 3_000_000, 11);
    let small = data(&mut rng, 1000, 4);
    for level in LEVELS {
        let want = [frame(&big, level, false), frame(&small, level, true)];
        let mut state = Encoder::new(level);
        for round in 0..6 {
            // Abandoned mid-frame.
            let mut w = Writer::with_state(Vec::new(), None, state);
            w.write_all(&big[..rng.below(big.len())]).unwrap();
            state = w.into_state();
            // Failed mid-frame.
            let mut w = Writer::with_state(Failing(rng.below(2000)), None, state);
            assert!(w.write_all(&big).is_err());
            assert!(w.write_all(&[1]).is_err());
            state = w.into_state();
            if round == 3 {
                state.trim(0);
                assert_eq!(state.size(), Encoder::new(level).size());
            }
            let (f, s) = write(&big, false, 100_003, state);
            assert!(f == want[0]);
            let (f, s) = write(&small, true, 0, s);
            assert!(f == want[1]);
            state = s;
            assert_eq!(state.level(), level);
            // The unpledged 3 MB input needs the full tree at Max. Strong
            // buffers the input, well below its 128 MiB window.
            let most = match level {
                Level::Max => 300 << 20,
                Level::Strong => 32 << 20,
                _ => 8 << 20,
            };
            assert!(state.size() < most, "{level:?}: {}", state.size());
        }
    }
    // A failed flush abandons the frame too.
    struct NoFlush;
    impl Write for NoFlush {
        fn write(&mut self, b: &[u8]) -> io::Result<usize> {
            Ok(b.len())
        }
        fn flush(&mut self) -> io::Result<()> {
            Err(io::Error::other("flush"))
        }
    }
    let mut w = Writer::new(NoFlush, None);
    w.write_all(b"abc").unwrap();
    assert!(w.flush().is_err());
    assert!(w.finish().is_err());
}

struct Xxh64;

impl Xxh64 {
    const P: [u64; 5] = [
        0x9E37_79B1_85EB_CA87,
        0xC2B2_AE3D_27D4_EB4F,
        0x1656_67B1_9E37_79F9,
        0x85EB_CA77_C2B2_AE63,
        0x27D4_EB2F_1656_67C5,
    ];

    fn round(acc: u64, x: u64) -> u64 {
        acc.wrapping_add(x.wrapping_mul(Self::P[1]))
            .rotate_left(31)
            .wrapping_mul(Self::P[0])
    }

    fn hash(mut d: &[u8]) -> u64 {
        let [p1, p2, p3, p4, p5] = Self::P;
        let len = d.len() as u64;
        let mut h = if d.len() >= 32 {
            let mut v = [p1.wrapping_add(p2), p2, 0, 0u64.wrapping_sub(p1)];
            while d.len() >= 32 {
                for (i, v) in v.iter_mut().enumerate() {
                    let x = u64::from_le_bytes(d[8 * i..8 * i + 8].try_into().unwrap());
                    *v = Self::round(*v, x);
                }
                d = &d[32..];
            }
            let mut h = v[0]
                .rotate_left(1)
                .wrapping_add(v[1].rotate_left(7))
                .wrapping_add(v[2].rotate_left(12))
                .wrapping_add(v[3].rotate_left(18));
            for v in v {
                h = (h ^ Self::round(0, v)).wrapping_mul(p1).wrapping_add(p4);
            }
            h
        } else {
            p5
        };
        h = h.wrapping_add(len);
        while d.len() >= 8 {
            let x = u64::from_le_bytes(d[..8].try_into().unwrap());
            h = (h ^ Self::round(0, x))
                .rotate_left(27)
                .wrapping_mul(p1)
                .wrapping_add(p4);
            d = &d[8..];
        }
        if d.len() >= 4 {
            let x = u32::from_le_bytes(d[..4].try_into().unwrap()) as u64;
            h = (h ^ x.wrapping_mul(p1))
                .rotate_left(23)
                .wrapping_mul(p2)
                .wrapping_add(p3);
            d = &d[4..];
        }
        for &b in d {
            h = (h ^ (b as u64).wrapping_mul(p5))
                .rotate_left(11)
                .wrapping_mul(p1);
        }
        h ^= h >> 33;
        h = h.wrapping_mul(p2);
        h ^= h >> 29;
        h = h.wrapping_mul(p3);
        h ^ (h >> 32)
    }
}

/// XXH64 of frames of fixed inputs. Frames feed content digests: a change of these
/// values changes the digest of everything stored from then on, and must be meant.
#[test]
fn golden() {
    assert_eq!(Xxh64::hash(b""), 0xEF46_DB37_51D8_E999);
    assert_eq!(Xxh64::hash(b"abc"), 0x44BC_2CF5_AD77_0999);
    let mut rng = Rng(0x601D);
    let mut got = Vec::new();
    for (len, kind) in [(1000, 4), (70_000, 5), (300_000, 11), (1_500_000, 11)] {
        let src = data(&mut rng, len, kind);
        for level in [Level::Fast, Level::Better, Level::Best] {
            for pledged in [true, false] {
                let f = frame(&src, level, pledged);
                got.push((f.len(), Xxh64::hash(&f)));
            }
        }
        if len == 70_000 {
            for level in [Level::Fast, Level::Best] {
                let mut f = Vec::new();
                Encoder::new(level)
                    .with_checksum(true)
                    .compress(&src, &mut f);
                got.push((f.len(), Xxh64::hash(&f)));
            }
        }
    }
    let want: [(usize, u64); 26] = [
        (0x204, 0xb72c442957c8b76e),
        (0x203, 0x38c324f172471336),
        (0x1fd, 0x54feeff17eaac270),
        (0x1fc, 0x9bf6514475891729),
        (0x1f9, 0xa9e4be06d417df68),
        (0x1f8, 0x542572a3a9d34fd6),
        (0x31c1, 0x2be2e9258545fde1),
        (0x31be, 0x7b349b01801b53bc),
        (0x4702, 0x60aebd8608b36e05),
        (0x46ff, 0x5a76bdfbc71aa6c1),
        (0x344a, 0x79924eade63753a9),
        (0x3447, 0x50896e39fd544b05),
        (0x31c5, 0xd662632c817acd19),
        (0x344e, 0x3bfdc18eee5417f4),
        (0x19251, 0x40c7c701a6cb5c94),
        (0x1924e, 0x875a350870f61b76),
        (0x17bc0, 0x1ef35bdab767bda0),
        (0x17bbd, 0x4a5f89c5f9d8606c),
        (0x174bd, 0x64aba78834f27952),
        (0x174ba, 0x1f797607393cba82),
        (0x77e38, 0xff17c53455cec2b4),
        (0x77e34, 0x6817173978281c28),
        (0x72857, 0x5223c9bbea5b621e),
        (0x72854, 0x5d6501ad2709e7),
        (0x71cc2, 0xbd5dc1cf16a35b9c),
        (0x71cbf, 0x3f3f1df57d1825ac),
    ];
    assert!(got == want, "{got:#x?}");
}

/// As [`golden`], at [`Level::FastDecode`].
#[test]
fn golden_fast_decode() {
    let mut rng = Rng(0x601D);
    let mut got = Vec::new();
    for (len, kind) in [
        (1000, 4),
        (70_000, 5),
        (300_000, 11),
        (1_500_000, 11),
        (3 << 20, 6),
    ] {
        let src = data(&mut rng, len, kind);
        for pledged in [true, false] {
            let f = frame(&src, Level::FastDecode, pledged);
            got.push((f.len(), Xxh64::hash(&f)));
        }
    }
    let want: [(usize, u64); 10] = [
        (0x34f, 0x940d6cfc11ecffd9),
        (0x34e, 0x9795d062083eb23a),
        (0x3d01, 0xc9628e538706218),
        (0x3cfe, 0xc1be1bc5a785ae14),
        (0x1af1e, 0x9e8460b86e80dd83),
        (0x1af1b, 0xf767f4c52fbdd05c),
        (0x7b4ac, 0x60bb8df5975399a3),
        (0x7b4a9, 0xf07f5afe9cbe0f7),
        (0x1d194, 0x47781c994f6b189e),
        (0x1d190, 0x4c772d043d3bcd7a),
    ];
    assert!(got == want, "{got:#x?}");
}

/// Pins [`Level::Max`] frames as in [`golden`], including copies from up to
/// 4 MiB back. With `std`, the writer and slice must produce identical bytes.
#[test]
fn golden_max() {
    let mut rng = Rng(0x601D);
    let mut got = Vec::new();
    for (len, kind) in [
        (1000, 4),
        (70_000, 5),
        (300_000, 11),
        (1_500_000, 11),
        (5 << 20, 6),
    ] {
        let src = data(&mut rng, len, kind);
        for pledged in [true, false] {
            let f = frame(&src, Level::Max, pledged);
            check(&src, &f, Level::Max, pledged);
            let mut g = Vec::new();
            match pledged {
                true => Encoder::new(Level::Max).compress(&src, &mut g),
                false => Encoder::new(Level::Max).compress_unsized(&src, &mut g),
            }
            assert!(f == g, "{len} bytes, pledged {pledged}");
            got.push((f.len(), Xxh64::hash(&f)));
        }
        if len == 70_000 {
            let mut f = Vec::new();
            Encoder::new(Level::Max)
                .with_checksum(true)
                .compress(&src, &mut f);
            check_sum(&src, &f, Level::Max, true, true);
            got.push((f.len(), Xxh64::hash(&f)));
        }
    }
    let want: [(usize, u64); 11] = [
        (0x201, 0x2cc1bd5e416bf8fe),
        (0x200, 0x4042fc8d178d9d59),
        (0x3708, 0x97d7d38317ef8d8e),
        (0x3705, 0xecfc0739e34dcf23),
        (0x370c, 0x2b7cde940ca43208),
        (0x17053, 0x92e59cd77183b3da),
        (0x17050, 0xe955ccf49e83b14b),
        (0x72273, 0xc1a1ebcdf40952a5),
        (0x72270, 0x355f8e654b5c992),
        (0x26ea9, 0x6f2eff9905a92e42),
        (0x26ea6, 0x34194b925ff316ad),
    ];
    assert!(got == want, "{got:#x?}");
}

/// Covers raw, single-byte and compressed blocks, a copy from the first job
/// beyond row search range and a short final block just past a job boundary.
/// With `std`, slice, writer and parallel output must agree across thread counts.
#[test]
fn golden_strong() {
    let mut rng = Rng(0x005E_ED27);
    let mut src = Vec::new();
    rng.fill(&mut src, 2 * BLOCK);
    for job in 1..=4 {
        src.resize((job << 22) - 48_000, job as u8);
        src.extend(data(&mut rng, 48_000, 4));
        if job == 3 {
            src.extend_from_within(..2 * BLOCK);
        } else if job == 1 {
            rng.fill(&mut src, BLOCK);
        }
    }
    src.extend_from_slice(b"last short block");
    let mut enc = Encoder::new(Level::Strong).with_checksum(true);
    let mut serial = Vec::new();
    enc.compress(&src, &mut serial);
    check_sum(&src, &serial, Level::Strong, true, true);
    assert!(serial.len() < 4 * BLOCK);
    #[cfg(feature = "std")]
    {
        for cut in [39_997, BLOCK + 1, usize::MAX] {
            let (stream, e) = write(&src, true, cut, enc);
            assert!(stream == serial, "cut {cut}");
            enc = e;
        }
        let mut plain = Vec::new();
        Encoder::new(Level::Strong).compress(&src, &mut plain);
        for mut enc in encoders(Level::Strong) {
            for threads in [4, 0, 1, 2, 3, 64] {
                for (checksum, want) in [(true, &serial), (false, &plain)] {
                    enc.set_checksum(checksum);
                    let mut out = vec![42];
                    enc.compress_parallel(&src, &mut out, threads).unwrap();
                    assert!(out[0] == 42 && out[1..] == want[..], "{threads} threads");
                }
            }
        }
    }
    assert_eq!(
        (serial.len(), Xxh64::hash(&serial)),
        (446_686, 0x4d73_1398_3ce3_1068)
    );
}

/// At 20, 72 and 130 MiB, copy data from the first two blocks beyond the
/// reach of the rows, tree and window, respectively. Both decoders must read
/// the [`Level::Strong`] and [`Level::Max`] frames.
#[test]
fn long_distances() {
    let mut rng = Rng(0x10_4D15);
    let mut src = Vec::new();
    rng.fill(&mut src, 2 * BLOCK);
    src.resize(20 << 20, 0);
    src.extend_from_within(..BLOCK);
    src.resize(72 << 20, 0);
    src.extend_from_within(BLOCK..2 * BLOCK);
    src.resize(130 << 20, 0);
    src.extend_from_within(..2 * BLOCK);
    src.extend_from_slice(b"end");
    for level in [Level::Strong, Level::Max] {
        let mut f = Vec::new();
        Encoder::new(level).compress(&src, &mut f);
        check(&src, &f, level, true);
        // Allow four raw blocks for the original data and the out-of-window copy.
        assert!(f.len() < 4 * BLOCK + 10_000, "{level:?}: {}", f.len());
    }
}

/// [`Encoder::compress_parallel`] must match [`Encoder::compress`] on empty,
/// tiny, incompressible and multi-job inputs, including serial fallback paths.
#[cfg(feature = "std")]
#[test]
fn parallel_frames() {
    let mut rng = Rng(0x7A2A);
    let job = 4 << 20;
    let noise = data(&mut rng, 2 * job + 3, 3);
    let mixed = data(&mut rng, 2 * job + 3, 11);
    for len in [0, 1, 1000, BLOCK + 1, job, job + 1, 2 * job + 3] {
        for (src, levels) in [
            (&noise[..len], &[Level::Strong][..]),
            (&mixed[..len], &[Level::Strong, Level::Best, Level::Max][..]),
        ] {
            for &level in levels {
                if level == Level::Max && len > job {
                    continue;
                }
                let mut want = Vec::new();
                Encoder::new(level).compress(src, &mut want);
                for threads in [2, 4] {
                    let mut f = Vec::new();
                    Encoder::new(level)
                        .compress_parallel(src, &mut f, threads)
                        .unwrap();
                    assert!(f == want, "{len} bytes, {level:?}, {threads} threads");
                }
            }
        }
    }
}

/// Writer and slice frames must agree at [`Level::Strong`] and [`Level::Max`]
/// even when long-distance matches span a buffer slide past 256 MiB.
/// Uses about 700 MiB. Run with `cargo test --release -- --ignored window_slide`.
#[cfg(feature = "std")]
#[test]
#[ignore]
fn window_slide() {
    let mut rng = Rng(0x511DE);
    let mut src = data(&mut rng, 4 << 20, 11);
    let mut at = 0;
    while src.len() < 300 << 20 {
        // Alternate 40 MiB and 120 MiB distances, capped by available history,
        // between runs of zeros and fresh data.
        let n = src.len();
        let back = [40 << 20, 120 << 20][at % 2].min(n);
        src.extend_from_within(n - back..n - back + (1 << 20));
        src.resize(src.len() + (6 << 20), 0);
        src.extend(data(&mut rng, 1 << 20, 11));
        at += 1;
    }
    for level in [Level::Strong, Level::Max] {
        for (pledged, cut) in [(true, 1 << 20), (false, 333_333)] {
            let mut want = Vec::new();
            match pledged {
                true => Encoder::new(level).compress(&src, &mut want),
                false => Encoder::new(level).compress_unsized(&src, &mut want),
            }
            check(&src, &want, level, pledged);
            let (f, _) = write(&src, pledged, cut, Encoder::new(level));
            assert!(f == want, "{level:?}, pledged {pledged}");
        }
    }
}
