# zstd-codec

`zstd-codec` is a Zstandard encoder and decoder written in 100% safe Rust.
It needs no C toolchain or dependencies and produces byte-stable output for the same input and settings.

| | `zstd-codec` | libzstd (the C library behind the `zstd` crate) |
| --- | --- | --- |
| Build | Rust only, unsafe code forbidden | C toolchain |
| Median decoder state | 17.5 KiB (`Light`), 85.5 KiB (`Fast`) | 93.75 KiB (both) |
| Decode speed (AVX2, MB/s) | 3102 (`Light`), 1880 (`Fast`, 94% of libzstd) | 3362 (`Light`), 1999 (`Fast`) |
| Encode speed (AVX2, MB/s, 1 MiB frames) | 613 (`Fast`, ratio 2.891) | 575 (level 1, ratio 2.881) |
| Output stability | Byte-identical across CPUs and 0.1.x releases | No byte-stability guarantee across releases |

See [Performance](#performance) for benchmark details and caveats.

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

Use `zstd-codec = { version = "0.1", default-features = false }` for slice encoding
and decoding, frame inspection, dictionaries and training with `alloc`. The default
`std` feature enables `Reader`, `Writer`, conversions to `std::io::Error` and runtime
CPU detection. The `zstd-codec-cpu` companion requires `std`.

## CPU selection and safety

`Encoder::new`, `Decoder::new`, `State::new` and `Reader::new` select the
portable implementation.
For runtime CPU selection, add `zstd-codec-cpu` and use
`zstd_codec_cpu::encoder(level)`, `decoder()`, `state()` or `reader(source, max_window)`
from that crate. On x86-64 CPUs with the x86-64-v3 feature level (AVX2, BMI1,
BMI2, FMA, LZCNT and MOVBE: Intel since Haswell, AMD since Excavator), it
selects loops compiled for those instructions. The companion checks for all of
them before its unsafe calls to the specialized constructors and falls back to the portable
implementation elsewhere. Import codec types such as `Level` and `Writer` from
`zstd_codec`.

## Compression levels

| Level | When to use it | Search window |
| --- | --- | ---: |
| `Fast` (default) | General-purpose, fast encoding with greedy matching. | 512 KiB |
| `Light` | Favor decode speed when larger frames are acceptable. Uses raw literals and longer matches. | 2 MiB |
| `Better` | Improve compression with a second hash table and one-byte lookahead. | 2 MiB |
| `Best` | Favor compression ratio when more encoding time and memory are available. Searches multiple candidates per position. | 2 MiB |

## Byte stability

The frame guarantee includes inputs with no pledged size. Reusing an encoder
or changing pointer width or byte order preserves the frame bytes.
Training with the same samples in the same order and the same size limit also
produces identical dictionary bytes. Changes to either byte sequence are
breaking and require a bump to 0.2 during the 0.1 series, or a new major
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
machines. Each row uses the indicated encoder level. The last three columns measure decoding of the same
frames: with the AVX2 loops `zstd-codec-cpu` selects, with the portable loops
`Decoder::new` uses, and with libzstd 1.6.0 via the `zstd` crate. Encoding used
the AVX2 loops. Ratio is uncompressed size divided by compressed size. Speeds
are MB/s of uncompressed data, the best of three runs of five passes.

| Frame size | Codec | Ratio | Encode | Decode (AVX2) | Decode (portable) | libzstd decode |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| whole files (avg 17.7 MB) | Fast | 2.910 | 616 | 1880 | 1638 | 1999 |
| whole files | Light | 2.454 | 601 | 3102 | 2801 | 3362 |
| 1 MiB | Fast | 2.891 | 613 | 1865 | 1625 | 1965 |
| 1 MiB | Light | 2.354 | 616 | 3165 | 2825 | 3451 |
| 64 KiB | Fast | 2.774 | 570 | 1636 | 1423 | 1718 |
| 64 KiB | Light | 2.096 | 590 | 3000 | 2693 | 3408 |

Libzstd level 1 on the same frames reached ratios of 2.894, 2.881 and 2.764,
encoding at 589, 575 and 563 MB/s. On whole files, `Better` and `Best` had
compression ratios 1.0% and 3.1% below libzstd levels 3 and 9 respectively
(3.174 vs 3.205, 3.476 vs 3.587), at about the same encode speed. These figures
depend on the data.

To reproduce, run
`cargo run --release -p zstd-codec-cpu --example bench -- <directory of files>`;
`BENCH_REPS` sets the number of passes and `BENCH_DECODE=1` measures only decoding.

Across the 12 whole files, fresh slice decoders retained 29.5–145.6 KiB on `Fast`
frames and 17.5 KiB on every `Light` frame. Libzstd 1.6.0 retained 93.75 KiB on
every frame. These are `Decoder::size()` and `DCtx::sizeof()` after decoding
the same frame into a caller-owned output slice. On a pledged 4 MiB prefix of
the largest file, `Encoder::size()` was 0.80/1.40/3.27 MiB for `Fast`/`Better`/`Best`,
versus 0.56/1.24/10.49 MiB from `CCtx::sizeof()` at levels 1/3/9.

## Requirements and license

Both crates require Rust 1.88 or later and use the Apache-2.0 license.
See [LICENSE](https://github.com/wallix/zstd/blob/HEAD/LICENSE) and
[NOTICE](https://github.com/wallix/zstd/blob/HEAD/NOTICE).
