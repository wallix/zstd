//! `zstd-codec` decoders and encoders that use the fastest loops the running CPU supports.
//!
//! `zstd-codec` compiles its hot loops twice: for any x86-64 CPU, and for CPUs with AVX,
//! AVX2, BMI1, BMI2, FMA, LZCNT, MOVBE and POPCNT. Constructing the second kind is safe Rust marked
//! `#[target_feature]`, which baseline code may only call inside `unsafe`, after checking
//! the CPU. This crate makes that check and that call. Both kinds decode the same frames
//! to the same bytes and refuse the same input, and encode the same input to the same
//! frames.
//!
//! On other architectures, and on older x86-64 CPUs, these are the portable ones.

use std::io::Read;

/// A decoder for the running CPU.
pub fn decoder() -> zstd_codec::Decoder {
    #[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
    if zstd_codec::x86_64_v3_available() {
        // SAFETY: the constructor requires the CPU features it is compiled with, and
        // `x86_64_v3_available` has just reported every one of them in this process.
        return unsafe { zstd_codec::Decoder::new_x86_64_v3() };
    }
    zstd_codec::Decoder::new()
}

/// An encoder at `level` for the running CPU. It keeps its loops when trimmed and in a
/// [`zstd_codec::Writer`].
pub fn encoder(level: zstd_codec::Level) -> zstd_codec::Encoder {
    #[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
    if zstd_codec::x86_64_v3_available() {
        // SAFETY: the constructor requires the CPU features it is compiled with, and
        // `x86_64_v3_available` has just reported every one of them in this process.
        return unsafe { zstd_codec::Encoder::new_x86_64_v3(level) };
    }
    zstd_codec::Encoder::new(level)
}

/// A reader's state around [`decoder`], for a pool.
pub fn state() -> zstd_codec::State {
    zstd_codec::State::with_decoder(decoder())
}

/// A reader of the frames in `r`, refusing windows over `max_window` bytes.
pub fn reader<R: Read>(r: R, max_window: u64) -> zstd_codec::Reader<R> {
    zstd_codec::Reader::with_state(r, max_window, state())
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests {
    use std::io::{Read, Write};

    /// Text, runs and noise, so frames carry Huffman literals and sequences.
    fn sample(len: usize) -> Vec<u8> {
        let mut state = 0x9E37_79B9_7F4A_7C15u64;
        (0..len)
            .map(|i| {
                state = state
                    .wrapping_mul(6364136223846793005)
                    .wrapping_add(1442695040888963407);
                match (i / 4096) % 3 {
                    0 => b"the quick brown fox jumps over the lazy dog\n"[i % 44],
                    1 => (i / 97) as u8,
                    _ => (state >> 60) as u8 * 17,
                }
            })
            .collect()
    }

    /// The decoder chosen for this CPU and the portable one read the same bytes, through
    /// a slice and through a reader.
    #[test]
    fn the_chosen_decoder_reads_what_the_portable_one_does() {
        let raw = sample(3 << 20);
        for level in [1, 3, 19] {
            let frame = zstd::encode_all(&raw[..], level).unwrap();
            let mut out = vec![0u8; raw.len()];
            assert_eq!(super::decoder().decode(&frame, &mut out), Ok(raw.len()));
            assert!(out == raw, "level {level}");
            let mut portable = vec![0u8; raw.len()];
            zstd_codec::Decoder::new()
                .decode(&frame, &mut portable)
                .unwrap();
            assert!(portable == raw, "level {level}");
            let mut read = Vec::new();
            super::reader(&frame[..], 1 << 27)
                .read_to_end(&mut read)
                .unwrap();
            assert!(read == raw, "level {level}");
        }
    }

    /// The encoder chosen for this CPU writes the frames of the portable one, which both
    /// decoders read back, after a trim and through a writer too.
    #[test]
    fn the_chosen_encoder_writes_what_the_portable_one_does() {
        let raw = sample(1 << 20);
        for level in [
            zstd_codec::Level::Fast,
            zstd_codec::Level::Better,
            zstd_codec::Level::Best,
            zstd_codec::Level::FastDecode,
            zstd_codec::Level::Strong,
            zstd_codec::Level::Max,
        ] {
            let mut chosen = super::encoder(level);
            let mut portable = zstd_codec::Encoder::new(level);
            for round in 0..2 {
                let (mut a, mut b) = (Vec::new(), Vec::new());
                chosen.compress(&raw, &mut a);
                portable.compress(&raw, &mut b);
                assert!(a == b, "{level:?} round {round}");
                assert!(zstd::decode_all(&a[..]).unwrap() == raw);
                chosen.trim(0);
            }
            let mut w = zstd_codec::Writer::with_state(Vec::new(), None, chosen);
            w.write_all(&raw).unwrap();
            let (frame, _) = w.finish().unwrap();
            let mut read = Vec::new();
            super::reader(&frame[..], 1 << 27)
                .read_to_end(&mut read)
                .unwrap();
            assert!(read == raw, "{level:?}");
        }
    }

    /// A pooled state keeps its loops: a reader built from it decodes, and returns it.
    #[test]
    fn a_state_survives_a_reader() {
        let raw = sample(200_000);
        let frame = zstd::encode_all(&raw[..], 3).unwrap();
        let mut state = super::state();
        for _ in 0..3 {
            let mut reader = zstd_codec::Reader::with_state(&frame[..], 1 << 27, state);
            let mut read = Vec::new();
            reader.read_to_end(&mut read).unwrap();
            assert!(read == raw);
            state = reader.into_state();
        }
    }
}
