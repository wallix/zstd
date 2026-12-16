//! Frames compressed with a dictionary, and trained dictionaries, against the reference
//! C library: its decoder reads our frames, its encoder and decoder take our
//! dictionaries, and ours take its own.

#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

use zstd_codec::{
    Decoder, Dictionary, Encoder, EncoderDictionary, Error, Level, TrainError, frame_info, train,
};

const LEVELS: [Level; 6] = [
    Level::Fast,
    Level::Better,
    Level::Best,
    Level::FastDecode,
    Level::Strong,
    Level::Max,
];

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

    fn pick<'a>(&mut self, of: &[&'a str]) -> &'a str {
        of[self.below(of.len())]
    }

    fn bytes(&mut self, n: usize) -> Vec<u8> {
        (0..n).map(|_| (self.next() >> 40) as u8).collect()
    }
}

/// A job description much like the others of its family, with a little of its own.
fn spec(rng: &mut Rng, family: &str) -> Vec<u8> {
    let image = rng.pick(&["build:1.80", "build:1.81", "test:stable", "deploy:3"]);
    let stage = rng.pick(&["build", "test", "lint", "deploy"]);
    let mut s = format!(
        r#"{{"job":{{"id":{},"name":"{stage}-{family}","stage":"{stage}"}},"image":"registry.example.com/{family}/{image}","variables":["#,
        rng.below(1 << 30)
    );
    for v in 0..10 + rng.below(50) {
        let value = match v % 5 {
            0 => format!("{:016x}", rng.next()),
            1 => format!(
                "https://ci.example.com/{family}/-/jobs/{}",
                rng.below(1 << 20)
            ),
            2 => rng
                .pick(&["true", "false", "main", "fetch", "20"])
                .to_string(),
            _ => format!("value-{}", rng.below(13)),
        };
        s += &format!(r#"{{"key":"CI_{family}_VAR_{v}","value":"{value}","public":true}},"#);
    }
    s += r#"{"key":"CI","value":"true","public":true}],"script":["#;
    for _ in 0..1 + rng.below(6) {
        let step = rng.pick(&[
            "make -j8 all",
            "make check",
            "cargo test --workspace --locked",
            "cargo clippy --workspace --all-targets -- -D warnings",
            "./ci/upload.sh target/release",
        ]);
        s += &format!(r#""{step}","#);
    }
    s += &format!(r#""echo done {}"]}}"#, rng.below(1000));
    s.into_bytes()
}

fn specs(seed: u64, family: &str, count: usize) -> Vec<Vec<u8>> {
    let mut rng = Rng(seed);
    (0..count).map(|_| spec(&mut rng, family)).collect()
}

/// A hash of `data` to pin it: FNV-1a.
fn fnv(data: &[u8]) -> u64 {
    data.iter().fold(0xCBF2_9CE4_8422_2325, |h, &b| {
        (h ^ u64::from(b)).wrapping_mul(0x0000_0100_0000_01B3)
    })
}

fn c_decode(frame: &[u8], dict: Option<&[u8]>, len: usize) -> std::io::Result<Vec<u8>> {
    match dict {
        Some(d) => zstd::bulk::Decompressor::with_dictionary(d)?.decompress(frame, len),
        None => zstd::bulk::Decompressor::new()?.decompress(frame, len),
    }
}

fn decode(frame: &[u8], dict: Option<&Dictionary>, len: usize) -> Result<Vec<u8>, Error> {
    let mut dec = Decoder::new();
    if let Some(d) = dict {
        dec.set_prepared_dictionary(d);
    }
    dec.decode_to_vec(frame, len)
}

/// Compresses `src` with `dict` at every level, with and without a checksum, with a
/// fresh encoder and a used one of another level, and decodes each frame with both
/// decoders. Returns the frames without checksum.
fn round_trip(dict: &[u8], src: &[u8], used: &mut Encoder) -> [Vec<u8>; LEVELS.len()] {
    let plain = Dictionary::new(dict).unwrap();
    LEVELS.map(|level| {
        let prepared = EncoderDictionary::from_dictionary(&plain, level);
        assert!(prepared.level() == level);
        let what = format!("{} bytes, {level:?}", src.len());
        let mut frame = Vec::new();
        Encoder::new(level).compress_with_dictionary(&prepared, src, &mut frame);
        for checksum in [false, true] {
            let mut f = Vec::new();
            used.set_checksum(checksum);
            used.compress_with_dictionary(&prepared, src, &mut f);
            if !checksum {
                assert!(f == frame, "a used encoder: {what}");
            }
            let info = frame_info(&f).expect(&what);
            assert_eq!(info.content_size, Some(src.len() as u64), "{what}");
            assert_eq!(info.checksum, checksum, "{what}");
            let id = if src.is_empty() { 0 } else { prepared.id() };
            assert_eq!(info.dict_id, id, "{what}");
            let c = c_decode(&f, Some(dict), src.len()).expect(&what);
            assert!(c == src, "reference decoder: {what}");
            let ours = decode(&f, Some(prepared.dictionary()), src.len()).expect(&what);
            assert!(ours == src, "decoder: {what}");
        }
        used.set_checksum(false);
        // What a frame without a dictionary would be is left as it was.
        let mut a = Vec::new();
        used.compress(src, &mut a);
        let mut b = Vec::new();
        Encoder::new(used.level()).compress(src, &mut b);
        assert!(a == b, "after a dictionary: {what}");
        frame
    })
}

struct Dicts {
    /// Trained by the reference library.
    c: Vec<u8>,
    ours: Vec<u8>,
    /// Content alone.
    raw: Vec<u8>,
}

fn dicts() -> Dicts {
    let samples = specs(1, "alpha", 150);
    Dicts {
        c: zstd::dict::from_samples(&samples, 16 << 10).unwrap(),
        ours: train(&samples, 16 << 10).unwrap(),
        raw: samples[..8].concat(),
    }
}

#[test]
fn frames_decode_with_their_dictionary() {
    let d = dicts();
    let mut used = Encoder::new(Level::Better);
    let fresh = specs(2, "alpha", 30);
    let mut rng = Rng(3);
    // More than a block, and more than the window of each level: past it a frame no
    // longer reaches its dictionary.
    let mut long = Vec::new();
    while long.len() < 2_300_000 {
        long.extend(spec(&mut rng, "alpha"));
        let n = rng.below(3000);
        long.extend(rng.bytes(n));
    }
    for (name, dict) in [("reference", &d.c), ("ours", &d.ours), ("raw", &d.raw)] {
        let (mut with, mut without) = (0, 0);
        for s in &fresh {
            let frames = round_trip(dict, s, &mut used);
            with += frames[1].len();
            let mut plain = Vec::new();
            Encoder::new(Level::Better).compress(s, &mut plain);
            without += plain.len();
        }
        // A trained one more than halves these.
        let gain = if name == "raw" { 1 } else { 2 };
        assert!(gain * with < without, "{name}: {with} of {without}");
        // Nothing, and inputs too short to search, some of them found in the dictionary.
        for n in [0, 1, 2, 7, 8, 9, 15, 16, 17, 33, 100] {
            round_trip(dict, &dict[dict.len() - 500..][..n], &mut used);
            round_trip(dict, &rng.bytes(n), &mut used);
        }
        // Nothing in common with the dictionary.
        round_trip(dict, &rng.bytes(5000), &mut used);
        for len in [128 << 10, (128 << 10) + 1, 300_000, 600_000, long.len()] {
            round_trip(dict, &long[..len], &mut used);
        }
    }
}

/// A formatted dictionary of `content` whose tables are at the edges of the format: a
/// tree of 128 symbols of seven bits, given by direct weights, and sequence tables of
/// one symbol at full probability.
fn handmade(content: &[u8]) -> Vec<u8> {
    let mut d = 0xEC30_A437u32.to_le_bytes().to_vec();
    d.extend(0x1234_5678u32.to_le_bytes());
    // 127 weights of one, four bits each; the last is implied.
    d.push(127 + 127);
    d.extend([0x11; 63]);
    d.push(0x10);
    // Accuracy log 5, then symbol 0 at 33 - 1 = 32, written as 63 in six bits.
    for _ in 0..3 {
        d.extend([0xF0, 0x03]);
    }
    for rep in [1u32, 4, 8] {
        d.extend(rep.to_le_bytes());
    }
    d.extend(content);
    d
}

/// Dictionaries at the edges of what the format allows.
#[test]
fn odd_dictionaries() {
    let d = dicts();
    let mut used = Encoder::new(Level::Fast);
    let fresh = specs(4, "alpha", 6);
    // Where the content of the reference dictionary starts: its repeat offsets are 1, 4
    // and 8, so it parses once eight bytes follow them.
    let start = (9..d.c.len())
        .find(|&at| Dictionary::new(&d.c[..at]).is_ok())
        .unwrap()
        - 8;
    let mut rng = Rng(5);
    let mut odd: Vec<Vec<u8>> = Vec::new();
    // Content of a few bytes, or none, raw and formatted.
    for n in [0, 1, 3, 7, 8, 9, 20] {
        odd.push(d.raw[..n].to_vec());
    }
    for n in [8, 9, 16, 100] {
        odd.push(d.c[..start + n].to_vec());
    }
    // Repeat offsets that reach the start of the content, and far into it.
    let mut far = d.c.clone();
    let len = (far.len() - start) as u32;
    for (i, rep) in [len, len / 2, 3].into_iter().enumerate() {
        far[start - 12 + 4 * i..][..4].copy_from_slice(&rep.to_le_bytes());
    }
    odd.push(far);
    // More content than a window of any level.
    let mut big = rng.bytes(2_500_000);
    big.extend(d.raw.iter());
    odd.push(big);
    let mut large = d.c.clone();
    large.splice(start..start, rng.bytes(2_200_000));
    odd.push(large);
    let handmade = handmade(&d.raw);
    // Matches without literals between them, which keep its literal lengths table.
    let pieces: Vec<u8> = (0..20)
        .flat_map(|i| &d.raw[(i * 7919) % (d.raw.len() - 300)..][..300])
        .copied()
        .collect();
    round_trip(&handmade, &pieces, &mut used);
    odd.push(handmade);
    for dict in &odd {
        for s in &fresh {
            round_trip(dict, s, &mut used);
        }
        round_trip(dict, &fresh.concat().repeat(40), &mut used);
    }
    // Not a dictionary: the magic, then tables that are not.
    let mut bad = d.c.clone();
    bad.truncate(start - 20);
    for level in LEVELS {
        assert!(matches!(
            EncoderDictionary::new(&bad, level),
            Err(Error::Dictionary)
        ));
        assert!(matches!(
            EncoderDictionary::new(&d.c[..8], level),
            Err(Error::Dictionary)
        ));
    }
}

/// What a frame costs an encoder depends on the frame, not on the size of its dictionary.
#[test]
fn frames_cost_the_same_with_any_dictionary() {
    let d = dicts();
    let mut rng = Rng(11);
    let mut huge = rng.bytes(3_000_000);
    huge.extend(&d.raw);
    let fresh = specs(12, "alpha", 5);
    for level in LEVELS {
        let small = EncoderDictionary::new(&d.raw[..2000], level).unwrap();
        let large = EncoderDictionary::new(&huge, level).unwrap();
        assert!(large.size() > small.size());
        let (mut a, mut b) = (Encoder::new(level), Encoder::new(level));
        for s in &fresh {
            let mut f = Vec::new();
            a.compress_with_dictionary(&small, s, &mut f);
            b.compress_with_dictionary(&large, s, &mut f);
            assert_eq!(a.size(), b.size(), "{level:?}");
        }
    }
}

/// A frame read without its dictionary, or with another, is refused by both decoders.
#[test]
fn the_wrong_dictionary_is_refused() {
    let d = dicts();
    let other = train(&specs(6, "beta", 150), 16 << 10).unwrap();
    assert!(d.ours[4..8] != other[4..8] && d.c[4..8] != other[4..8]);
    let other_plain = Dictionary::new(&other).unwrap();
    let fresh = specs(7, "alpha", 10);
    for dict in [&d.c, &d.ours] {
        for level in LEVELS {
            let prepared = EncoderDictionary::new(dict, level).unwrap();
            let mut enc = Encoder::new(level);
            for s in &fresh {
                let mut f = Vec::new();
                enc.compress_with_dictionary(&prepared, s, &mut f);
                assert!(c_decode(&f, None, s.len()).is_err());
                assert!(c_decode(&f, Some(&other), s.len()).is_err());
                assert_eq!(decode(&f, None, s.len()), Err(Error::Dictionary));
                let wrong = decode(&f, Some(&other_plain), s.len());
                assert_eq!(wrong, Err(Error::Dictionary));
            }
        }
    }
    // Content alone has no identifier: a checksum tells that it was another.
    let prepared = EncoderDictionary::new(&d.raw, Level::Better).unwrap();
    assert_eq!(prepared.id(), 0);
    let mut enc = Encoder::new(Level::Better).with_checksum(true);
    for s in &fresh {
        let mut f = Vec::new();
        enc.compress_with_dictionary(&prepared, s, &mut f);
        assert!(c_decode(&f, None, s.len()).is_err());
        assert!(decode(&f, None, s.len()).is_err());
        let cut = &d.raw[..d.raw.len() - 7];
        let other_raw = Dictionary::new(cut).unwrap();
        assert!(c_decode(&f, Some(cut), s.len()).is_err());
        assert!(decode(&f, Some(&other_raw), s.len()).is_err());
    }
}

#[test]
fn trained_dictionaries() {
    let samples = specs(1, "alpha", 150);
    let fresh = specs(8, "alpha", 60);
    let d = dicts();
    assert!(d.ours.len() <= 16 << 10 && d.ours.len() > 8 << 10);
    assert!(train(&samples, 16 << 10).unwrap() == d.ours);
    let id = u32::from_le_bytes(d.ours[4..8].try_into().unwrap());
    assert!((1 << 15..1 << 31).contains(&id));
    assert_eq!(
        EncoderDictionary::new(&d.ours, Level::Fast).unwrap().id(),
        id
    );
    // The reference encoder takes it as a dictionary with tables, and our decoder reads
    // what it writes with it.
    let plain = Dictionary::new(&d.ours).unwrap();
    let mut c = zstd::bulk::Compressor::with_dictionary(3, &d.ours).unwrap();
    let (mut c_ours, mut c_c, mut ours_ours) = (0, 0, 0);
    let mut c_ref = zstd::bulk::Compressor::with_dictionary(3, &d.c).unwrap();
    let prepared = EncoderDictionary::new(&d.ours, Level::Better).unwrap();
    let mut enc = Encoder::new(Level::Better);
    for s in &fresh {
        let f = c.compress(s).unwrap();
        assert_eq!(frame_info(&f).unwrap().dict_id, id);
        assert!(decode(&f, Some(&plain), s.len()).unwrap() == *s);
        c_ours += f.len();
        c_c += c_ref.compress(s).unwrap().len();
        let mut f = Vec::new();
        enc.compress_with_dictionary(&prepared, s, &mut f);
        ours_ours += f.len();
    }
    // As good as the reference trainer's, or nearly, under either encoder.
    assert!(10 * c_ours < 11 * c_c, "{c_ours} against {c_c}");
    assert!(10 * ours_ours < 11 * c_c, "{ours_ours} against {c_c}");
    // Any size down to the smallest.
    for max in [256, 300, 1000, 5000] {
        let small = train(&samples, max).unwrap();
        assert!(small.len() <= max, "{max}");
        round_trip(&small, &fresh[0], &mut enc);
        zstd::bulk::Compressor::with_dictionary(3, &small).unwrap();
    }
    assert_eq!(train(&samples, 255), Err(TrainError::TooSmall));
    assert_eq!(train(&samples[..4], 4096), Err(TrainError::TooFewSamples));
    assert_eq!(train::<Vec<u8>>(&[], 4096), Err(TrainError::TooFewSamples));
    let tiny = vec![b"abcdefg".to_vec(); 100];
    assert_eq!(train(&tiny, 4096), Err(TrainError::TooFewSamples));
    // Nothing in common, everything in common, and very little of it.
    let mut rng = Rng(9);
    let noise: Vec<Vec<u8>> = (0..20).map(|_| rng.bytes(2000)).collect();
    assert_eq!(train(&noise, 4096), Err(TrainError::NothingShared));
    let same = vec![samples[0].clone(); 30];
    let small = train(&same, 4096).unwrap();
    round_trip(&small, &same[0], &mut enc);
    zstd::bulk::Compressor::with_dictionary(3, &small).unwrap();
    // Samples too short for a frame to gain anything.
    let short = vec![b"abcdefgh".to_vec(); 30];
    assert_eq!(train(&short, 4096), Err(TrainError::NothingShared));
    #[cfg(feature = "std")]
    {
        let io: std::io::Error = TrainError::TooSmall.into();
        assert_eq!(io.kind(), std::io::ErrorKind::InvalidInput);
    }
}

/// Pin the trained dictionary and frame bytes across patch releases so independent
/// encoders can reproduce stored data byte for byte.
#[test]
fn golden() {
    let d = dicts();
    let fresh = specs(10, "alpha", 3).concat();
    let mut got = vec![(d.ours.len(), fnv(&d.ours))];
    let mut used = Encoder::default();
    for dict in [&d.ours, &d.raw] {
        // FastDecode has its own pins.
        for f in &round_trip(dict, &fresh, &mut used)[..3] {
            got.push((f.len(), fnv(f)));
        }
    }
    let want: [(usize, u64); 7] = [
        (0x3f04, 0x08d8_4ec4_fc9d_a9d2),
        (0x32e, 0x6a56_2ca2_305a_4589),
        (0x2bc, 0x79f8_a1ac_99fa_afb3),
        (0x2a1, 0x24e2_17cd_43db_013d),
        (0x335, 0x29f3_5cc8_a577_fe25),
        (0x2c3, 0x1717_065c_ad95_e5a7),
        (0x2ab, 0xc019_c4ce_5e29_202e),
    ];
    assert!(got == want, "{got:#x?}");
    let mut light = Vec::new();
    for dict in [&d.ours, &d.raw] {
        let f = &round_trip(dict, &fresh, &mut used)[3];
        light.push((f.len(), fnv(f)));
    }
    let want: [(usize, u64); 2] = [
        (0x3de, 0x4646_ac7b_334d_9a71),
        (0x3fc, 0x715b_7858_a189_f4c2),
    ];
    assert!(light == want, "{light:#x?}");
}
