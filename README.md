# zstd-codec

`zstd-codec` is a Zstandard encoder and decoder written in 100% safe Rust.
It needs no C toolchain or dependencies and produces byte-stable output for the same input and settings.

On the Silesia corpus with AVX2, `zstd-codec` performs on par overall with libzstd 1.6.0 (the C implementation).
It decodes its `FastDecode` and `Fast` frames faster than libzstd decodes the same frames at every tested frame size.
On whole files, `Fast` and `Better` encode faster with slightly higher compression ratios than libzstd levels 1 and 3, respectively.
`Best` encodes faster than level 9, with a 1.5% lower compression ratio (3.533 vs 3.587); on 1 MiB and 64 KiB frames it also compresses better.

| | `zstd-codec` | libzstd (the C library behind the `zstd` crate) |
| --- | --- | --- |
| Build | Rust only, unsafe code forbidden | C toolchain |
| Retained decoder state (whole files) | 17.5 KiB (`FastDecode`), 29.5–145.6 KiB (`Fast`) | 93.75 KiB (both) |
| Decode speed (AVX2, MB/s, whole files) | 3563 (`FastDecode`), 2072 (`Fast`) | 3231 (`FastDecode`), 1929 (`Fast`) |
| Encode speed (AVX2, MB/s, 1 MiB frames) | 607 (`Fast`, ratio 2.891) | 604 (level 1, ratio 2.881) |
| Output stability | Byte-identical across CPUs and 0.11.x releases | No byte-stability guarantee across releases |

See [Performance](#performance) for benchmark details. Results depend on the data and host.

## Round trip

```rust
use std::io::{Read, Write};
use zstd_codec::{Decoder, Encoder, Level, Reader, Writer};

fn main() -> std::io::Result<()> {
    let input = b"one frame, two ways to write it";
    let mut encoder = Encoder::new(Level::Fast);
    let mut frame = Vec::new();
    encoder.compress(input, &mut frame);

    let mut output = [0; 64];
    let len = Decoder::new().decode(&frame, &mut output)?;
    assert_eq!(&output[..len], input);

    let mut writer = Writer::with_state(Vec::new(), Some(input.len() as u64), encoder);
    for piece in input.chunks(8) {
        writer.write_all(piece)?;
    }
    let (streamed, _encoder) = writer.finish()?;
    assert_eq!(streamed, frame);

    let max_window = 2 << 20;
    let mut reader = Reader::new(streamed.as_slice(), max_window);
    let mut decoded = Vec::new();
    reader.read_to_end(&mut decoded)?;
    assert_eq!(decoded.as_slice(), input);
    Ok(())
}
```

`Encoder::compress` appends one frame to the destination and declares the input
size. Pass `None` to the writer when the size is unknown. Call `finish()` to
write the last block and recover the destination and encoder.

## `no_std`

Use `zstd-codec = { version = "0.11", default-features = false }` for slice encoding
and decoding, frame inspection, dictionaries and training with `alloc`. The default
`std` feature enables `Reader`, `Writer`, `Encoder::compress_parallel`, conversions to
`std::io::Error` and runtime CPU detection. The `zstd-codec-cpu` companion requires `std`.

## CPU selection and safety

`Encoder::new`, `Decoder::new`, `State::new` and `Reader::new` select the
portable implementation.
For runtime CPU selection, add `zstd-codec-cpu` and use
`zstd_codec_cpu::encoder(level)`, `decoder()`, `state()` or `reader(source, max_window)`
from that crate. On x86-64 CPUs with AVX, AVX2, BMI1, BMI2, FMA, LZCNT,
MOVBE and POPCNT, it selects loops compiled for those instructions. The companion checks for all of
them before its unsafe calls to the specialized constructors and falls back to the portable
implementation elsewhere. Import codec types such as `Level` and `Writer` from
`zstd_codec`.

## Command line

`cargo install zstd-codec-cli` installs `zc`. It accepts a subset of `zstd` options.
GitHub releases include static `zc` binaries for Linux.
The [CLI guide](zstd-codec-cli/README.md) maps levels 1–19 to the codec levels below.

- `zc -19 data.tar` compresses `data.tar` to `data.tar.zst`.
- `zc -d data.tar.zst` restores `data.tar` unless it already exists.
- `tar -cf - dir | zc -12` compresses a stream. Redirect stdout to a file or pipe.

## Compression levels

| Level | When to use it | Search window |
| --- | --- | ---: |
| `FastDecode` | Favor decode speed when larger frames are acceptable. Uses raw literals and longer matches. | 2 MiB |
| `Fast` (default) | General-purpose, fast encoding with greedy matching. | 512 KiB |
| `Better` | Improve compression with a second hash table and one-byte lookahead. | 2 MiB |
| `Best` | Favor compression ratio when more encoding time and memory are available. Searches multiple candidates per position. | 2 MiB |
| `Strong` | For large inputs with distant repetitions, such as archives. Extends the `Best` row search with three-byte repeat matches and sampled long-distance matches. Can encode 4 MiB jobs in parallel. | 128 MiB |
| `Max` | Prioritizes compression ratio. Prices paths through matches from a binary tree over the last 32 MiB and a long-distance index. The slowest level. | 128 MiB |

`Level` is non-exhaustive. Include a wildcard arm when matching on it.

`Strong` and `Max` use windows of up to 128 MiB, the default limit for libzstd
streaming decompression. Set `max_window` to `1 << 27` on a `Reader` to accept
these frames. A `Writer` buffers up to two windows plus one block (256 MiB plus
128 KiB), or the pledged size if smaller.

An encoder retains about 22 MiB at `Strong` and up to about 290 MiB at `Max`.
The full `Max` tree accounts for 256 MiB. For a slice or a pledged writer, the
tree uses eight bytes per position, rounding the input length up to a power of
two between 256 and 2^25 positions. A reused encoder keeps its allocation.

With `std`, `Encoder::compress_parallel` produces the same bytes as `compress`
for any thread count. Only `Strong` inputs larger than 4 MiB can use multiple
threads, up to four including the caller. Each additional thread needs about
6 MiB of tables. Each batch buffers up to two compressed jobs per thread.

```rust
use zstd_codec::{Encoder, Level};

fn archive(input: &[u8]) -> std::io::Result<Vec<u8>> {
    let mut frame = Vec::new();
    Encoder::new(Level::Strong).compress_parallel(input, &mut frame, 4)?;
    Ok(frame)
}
```

## Byte stability

The frame guarantee includes inputs with no pledged size. Reusing an encoder
or changing pointer width or byte order preserves the frame bytes.
Training with the same samples in the same order and the same size limit also
produces identical dictionary bytes. Changes to either byte sequence are
breaking and require a bump to 0.12 during the 0.11 series, or a new major
version after 1.0.

## Decoding and memory

The decoder reads concatenated frames, skips skippable frames and verifies
content checksums when present. To inspect the first frame,
use `content_size` for its declared output size or `frame_info` for its window,
dictionary ID and checksum flag.

`decode_to_vec` takes a maximum total output length. For streaming input,
`Reader` checks the caller's window limit before allocating for the window and
grows its history as bytes are decoded. Use `Reader::into_state` and `Reader::with_state`
to reuse streaming buffers, and `State::trim` or `Encoder::trim` to release them.

## Rebuilding a frame

Store each frame's structure separately to deduplicate decoded content across frames.

`zstd_codec::dissect::Frame::dissect(src)` returns `(frame, len)` for the frame
at the start of `src`. It rejects frames with a dictionary ID field and skips the checksum
without verifying it. `frame.content_len()` gives the decoded length in bytes.

Decode `&src[..len]` separately. With those bytes, `frame.rebuild(content, &mut out)`
appends supported frames byte for byte. For sequences, reconstruction uses the
same initial FSE states as `zstd-codec` and libzstd.

With `std`, `Frame::dissect_parallel(src, threads)` returns the same `(frame, len)` and
`frame.rebuild_parallel(content, &mut out, threads)` appends the same bytes.
Both use at most `threads` threads and run on the calling thread for 0 or 1. With
more than two, `rebuild_parallel` hashes the content for the checksum on one of them.

## Dictionaries

Use a formatted Zstandard dictionary or raw content shared by the encoder and
decoder. To train a formatted dictionary, pass representative samples and a
maximum dictionary size in bytes to `train(&samples, max_size)`. Prepare the
bytes once with `EncoderDictionary::new(&bytes, level)`, then pass the result to
`Encoder::compress_with_dictionary` for each input slice. On the decoding side,
load the same bytes with `Decoder::set_dictionary`, or share a prepared
`Dictionary` across decoders with `Decoder::set_prepared_dictionary`.

## Performance

These measurements used the [Silesia corpus](https://sun.aei.polsl.pl/~sdeor/index.php?page=silesia)
(12 files, 211.9 MB) on one core of an Intel Core i7-1355U laptop (AVX2, BMI2),
on bare metal, on AC power with the performance power profile. Absolute speeds
depend on the host; compare the columns with each other rather than with other
machines. Encoding and decoding used the AVX2 loops `zstd-codec-cpu` selects,
except in the portable column, which uses the loops `Decoder::new` uses.
Libzstd is version 1.6.0, via the `zstd` crate. Ratio is uncompressed size
divided by compressed size. The tables report the best of three runs of five passes
in MB/s of uncompressed data (1 MB = 10^6 bytes). The current `bench` example times
only one pass per run for `Better`, `Best` and their libzstd counterparts.

Each frame holds a whole file (17.7 MB on average) or a slice of up to 1 MiB or
64 KiB. Higher ratios and speeds are better.

Each row pairs a `zstd-codec` level with the closest libzstd level in encoding speed
among those tested.

| Frames | Level | libzstd level | Ratio | libzstd ratio | Enc. MB/s | libzstd enc. MB/s |
| --- | --- | :---: | ---: | ---: | ---: | ---: |
| whole files | `FastDecode` | 1 | 2.454 | 2.894 | 582 | 570 |
| whole files | `Fast` | 1 | 2.910 | 2.894 | 605 | 570 |
| whole files | `Better` | 3 | 3.223 | 3.205 | 352 | 333 |
| whole files | `Best` | 9 | 3.533 | 3.587 | 91 | 76 |
| 1 MiB | `FastDecode` | 1 | 2.354 | 2.881 | 607 | 604 |
| 1 MiB | `Fast` | 1 | 2.891 | 2.881 | 607 | 604 |
| 64 KiB | `FastDecode` | 1 | 2.096 | 2.764 | 611 | 582 |
| 64 KiB | `Fast` | 1 | 2.774 | 2.764 | 604 | 582 |

Both libraries decode the same `zstd-codec` frames in each row.

| Frames | Level | Decode AVX2, MB/s | Decode portable, MB/s | libzstd decode, MB/s |
| --- | --- | ---: | ---: | ---: |
| whole files | `FastDecode` | 3563 | 3157 | 3231 |
| whole files | `Fast` | 2072 | 1769 | 1929 |
| 1 MiB | `FastDecode` | 3757 | 3281 | 3384 |
| 1 MiB | `Fast` | 2073 | 1760 | 1909 |
| 64 KiB | `FastDecode` | 3817 | 3338 | 3523 |
| 64 KiB | `Fast` | 1900 | 1630 | 1790 |

These figures depend on the data.

To reproduce, run
`cargo run --release -p zstd-codec-cpu --example bench -- <directory of files>`;
`BENCH_REPS` sets the number of passes and `BENCH_DECODE=1` measures only decoding.

Across the 12 whole files, fresh slice decoders retained 29.5–145.6 KiB on `Fast`
frames and 17.5 KiB on every `FastDecode` frame. Libzstd 1.6.0 retained 93.75 KiB on
every frame. These are `Decoder::size()` and `DCtx::sizeof()` after decoding
the same frame into a caller-owned output slice. On a pledged 4 MiB prefix of
the largest file, `Encoder::size()` was 0.80/1.40/3.27 MiB for `Fast`/`Better`/`Best`,
versus 0.56/1.24/10.49 MiB from `CCtx::sizeof()` at levels 1/3/9.

### `Strong` and `Max` on package archives

The Silesia files are too small to exercise a 128 MiB window. We compressed
each of four Debian packages' `data.tar` files into one frame without a checksum,
using AVX2 on the same laptop. The host was shared, so compare times only
within this table. Times are medians of three runs in seconds, except for
`Max` (one run). All frames decoded with libzstd 1.5.7. The portable loops and
all thread counts produced identical bytes.

Smaller compressed sizes are better. Percentages show the change from `Best`.

| `data.tar`, MB | `Best` | `Strong` | `Max` |
| ---: | ---: | ---: | ---: |
| 42.6 | 15.57 | 12.00 (−22.9%) | 10.37 (−33.4%) |
| 89.8 | 53.52 | 45.70 (−14.6%) | 44.23 (−17.4%) |
| 137.8 | 33.29 | 32.07 (−3.6%) | 28.88 (−13.2%) |
| 225.5 | 69.47 | 54.85 (−21.0%) | 49.92 (−28.1%) |
| **595.7** | **171.84** | **144.63 (−15.8%)** | **133.41 (−22.4%)** |

The table shows encoding times in seconds. Each encoder uses one thread unless noted.

| `data.tar`, MB | `Best` | `Strong` | `Strong`, 2 threads | `Strong`, 4 threads | `Max` |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 42.6 | 0.62 | 0.96 | 0.74 | 0.52 | 19.2 |
| 89.8 | 0.96 | 1.44 | 1.12 | 0.84 | 38.0 |
| 137.8 | 1.66 | 2.81 | 1.89 | 1.43 | 59.1 |
| 225.5 | 3.13 | 4.81 | 3.57 | 2.96 | 94.0 |
| **595.7** | **6.36** | **10.02** | **7.32** | **5.74** | **210.4** |

Across all four archives, `Strong` wrote 15.8% fewer bytes than `Best` and took
1.6 times as long on one thread and 0.9 times as long on four. `Max` wrote
22.4% fewer bytes than `Best` and took 33 times as long. Fixed job boundaries
cost `Strong` 0.5% compared with the same search over the whole input.

`Encoder::size()` was 22.0 MiB at `Strong` and 289.2 MiB at `Max`. The peak memory of
the process, input and output included, was 77–293 MiB at `Strong` on one thread,
27–45 MiB more on four, and 343–555 MiB at `Max`.

To reproduce, run
`cargo run --release -p zstd-codec-cpu --example level_bench -- strong data.tar data.tar.zst 4`.
The arguments specify the level, input, output and thread count. Append
`portable` for the portable loops.

## Requirements and license

Both crates require Rust 1.88 or later and use the Apache-2.0 license.
See [LICENSE](https://github.com/wallix/zstd/blob/HEAD/LICENSE) and
[NOTICE](https://github.com/wallix/zstd/blob/HEAD/NOTICE).
