# zstd-codec-cli

`zc` compresses and decompresses Zstandard files with `zstd-codec`. It accepts a
subset of `zstd` options and runs without libzstd. libzstd can decode frames from
`zc`. The CLI forbids `unsafe` code and allocates with
[rsalloc](https://github.com/wallix/rsalloc), a Rust port of mimalloc.

[GitHub releases](https://github.com/wallix/zstd/releases) include static Linux
binaries in `zc-linux-x86_64.tar.gz` and `zc-linux-aarch64.tar.gz`.
`SHA256SUMS.txt` lists both hashes. One build provenance attestation covers
both archives. `gh attestation verify zc-linux-x86_64.tar.gz -R wallix/zstd`
verifies the x86-64 archive.

```sh
cargo install zstd-codec-cli
zc -19 --rm data.tar     # replaces data.tar with data.tar.zst
zc -d data.tar.zst       # writes data.tar
tar -cf - dir | zc -12 > dir.tar.zst
```

`zc` maps levels 1–2 to `Fast`, 3–5 to `Better` (the default), 6–9 to `Best`, 10–15 to
`Strong` and 16–19 to `Max`. `--level=NAME` selects a `zstd-codec` level by name:
`fast-decode`, `fast`, `better`, `best`, `strong` or `max`. `--level=fast-decode`
trades a larger frame for decoding about 1.7 times as fast as `Fast`. `zc` rejects
`zstd`'s `--fast`, whose negative levels `zstd-codec` lacks. On regular files, `-T#`
lets `Strong` use up to four threads without changing a byte of the frame.

`zc` accepts `-z`, `-d`, `-c`, `-o FILE` or `-o=FILE`, `-f`, `-k`, `--rm`, `-T#`,
`--check`, `--no-check`, `--memory=SIZE`, `-q` and `-v`.

- `zc` keeps inputs by default. After a successful write to a named destination,
  `--rm` compares the input path's metadata with the metadata at open time.
  On Unix, `zc` checks device, inode, size, modification time and change time.
  The check skips symlink traversal, so a symlink input fails on Unix. Elsewhere,
  `zc` checks size, modification time and creation time. Like `zstd`, `zc` removes
  the input in a separate step after a match. If another file takes its place
  between steps, `zc` removes the replacement.
- `zc` checks output paths against input paths, the files their symlinks lead to,
  dangling or not, and other outputs.
- `-o` writes directly to devices and pipes. For regular files, `zc` finishes
  writing and copies the input file's permissions and modification time before
  moving the output into place. Without `-f`, `zc` refuses existing files.
  If a hard link fails, `zc` may reserve the name with an empty file. The rename
  replaces whatever occupies that name at the time.
- Terminal input requires `-f`. Compressed stdout on a terminal requires `-c` or `-f`.
- The decoder verifies every frame checksum. `--memory` limits the window size
  to 128 MiB by default.

Both tools compressed a 628 MB tar archive on one thread.

| Command | Time | Output |
| --- | ---: | ---: |
| `zc -3` | 4.7 s | 201.5 MB |
| `zstd -3` | 5.5 s | 203.1 MB |
| `zc -12` | 19.1 s | 105.9 MB |
| `zstd -12` | 49.8 s | 167.7 MB |

`zc -12 -T4` took 8.6 s. Both tools decompressed the archive in 1.0 s.
