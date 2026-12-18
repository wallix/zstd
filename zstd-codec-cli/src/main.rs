//! `zc` compresses and decompresses Zstandard files with `zstd-codec`.
//! It accepts a subset of `zstd` options.

#![forbid(unsafe_code)]

#[global_allocator]
static ALLOC: rsalloc::RsAlloc = rsalloc::RsAlloc;

use std::ffi::{OsStr, OsString};
use std::fs::{self, File, Metadata, OpenOptions};
use std::io::{self, BufReader, BufWriter, IsTerminal, Read, Write};
use std::path::{Path, PathBuf};
use std::process::ExitCode;

use zstd_codec::{Level, Writer};

const USAGE: &str = "\
Usage: zc [OPTIONS] [FILE...]

zc compresses FILE to FILE.zst. With -d it restores FILE.zst to FILE and FILE.tzst
to FILE.tar. With no FILE or with -, zc reads stdin and writes stdout by default.

  -z, --compress      compress (default)
  -d, --decompress    decompress (also --uncompress)
  -#                  select level 1 to 19 (default 3)
                      1-2 Fast, 3-5 Better, 6-9 Best, 10-15 Strong, 16-19 Max
      --level=NAME    fast-decode, fast, better, best, strong or max
  -c, --stdout        write to standard output
  -o FILE             write to FILE (one input only)
  -f, --force         overwrite files and allow terminal I/O
  -k, --keep          keep inputs (default)
      --rm            remove inputs after successful output to a named destination
  -T#, --threads=#    set threads for Strong on files (0 uses available CPUs, 4 max)
      --check         write a frame checksum (default)
      --no-check      omit checksums when encoding (decoding always verifies them)
      --memory=SIZE   limit the decode window (K, M or G suffix, default 128M)
  -q, --quiet         hide statistics (-qq also hides errors)
  -v, --verbose       report each file
  -h, --help          print this help
  -V, --version       print the version
";

#[derive(Clone, Copy, PartialEq, Eq)]
enum Mode {
    Compress,
    Decompress,
}

#[derive(Clone, PartialEq, Eq)]
enum Input {
    Stdin,
    File(PathBuf),
}

struct Opts {
    mode: Mode,
    level: Level,
    stdout: bool,
    output: Option<PathBuf>,
    force: bool,
    rm: bool,
    threads: usize,
    check: bool,
    memory: u64,
    /// 0 silent, 1 errors only, 2 default, 3 or higher verbose.
    verbosity: u8,
    inputs: Vec<Input>,
}

/// Maps `zstd` level `n` to a `zstd-codec` level.
fn numbered(n: u32) -> Option<Level> {
    Some(match n {
        1..=2 => Level::Fast,
        3..=5 => Level::Better,
        6..=9 => Level::Best,
        10..=15 => Level::Strong,
        16..=19 => Level::Max,
        _ => return None,
    })
}

fn named(s: &str) -> Option<Level> {
    Some(match s {
        "fast-decode" => Level::FastDecode,
        "fast" => Level::Fast,
        "better" => Level::Better,
        "best" => Level::Best,
        "strong" => Level::Strong,
        "max" => Level::Max,
        _ => return None,
    })
}

/// `zc` accepts only decimal digits, like `zstd`.
fn number(s: &str) -> Option<u64> {
    if s.is_empty() || !s.bytes().all(|b| b.is_ascii_digit()) {
        return None;
    }
    s.parse().ok()
}

/// K, M and G scale byte counts by powers of 1024, with or without `iB` or `B`.
fn size(s: &str) -> Option<u64> {
    let digits = s.find(|c: char| !c.is_ascii_digit()).unwrap_or(s.len());
    let n = number(&s[..digits])?;
    let shift = match &s[digits..] {
        "" => 0,
        "K" | "KiB" | "KB" => 10,
        "M" | "MiB" | "MB" => 20,
        "G" | "GiB" | "GB" => 30,
        _ => return None,
    };
    n.checked_mul(1 << shift)
}

fn threads(s: &str) -> Result<usize, String> {
    let n = number(s).ok_or_else(|| format!("invalid thread count: {s}"))?;
    Ok(if n == 0 {
        std::thread::available_parallelism().map_or(1, |n| n.get())
    } else {
        usize::try_from(n).unwrap_or(usize::MAX)
    })
}

/// Help and version output propagate stdout write and flush errors.
fn print(text: &str) -> Result<bool, String> {
    let mut out = io::stdout().lock();
    out.write_all(text.as_bytes())
        .and_then(|()| out.flush())
        .map_err(|e| format!("standard output: {e}"))?;
    Ok(false)
}

fn defaults() -> Opts {
    Opts {
        mode: Mode::Compress,
        level: Level::Better,
        stdout: false,
        output: None,
        force: false,
        rm: false,
        threads: 1,
        check: true,
        memory: 1 << 27,
        verbosity: 2,
        inputs: Vec::new(),
    }
}

/// Attached file names accept any bytes on Unix and require UTF-8 elsewhere.
fn os(bytes: &[u8]) -> Option<OsString> {
    #[cfg(unix)]
    {
        use std::os::unix::ffi::OsStrExt;
        Some(OsStr::from_bytes(bytes).to_os_string())
    }
    #[cfg(not(unix))]
    {
        std::str::from_utf8(bytes).ok().map(OsString::from)
    }
}

/// Parses `args` into `o`. Returns `false` after printing help or the version.
fn parse(args: Vec<OsString>, o: &mut Opts) -> Result<bool, String> {
    let version = format!("zc {}\n", env!("CARGO_PKG_VERSION"));
    let mut args = args.into_iter();
    while let Some(arg) = args.next() {
        if arg == "-" {
            o.inputs.push(Input::Stdin);
            continue;
        }
        let bytes = arg.as_encoded_bytes();
        if bytes.first() != Some(&b'-') {
            o.inputs.push(Input::File(PathBuf::from(arg)));
            continue;
        }
        if bytes == b"--" {
            // After `--`, every argument names a file, including `-`.
            o.inputs
                .extend(args.by_ref().map(|a| Input::File(PathBuf::from(a))));
            break;
        }
        if bytes.starts_with(b"--") {
            let s = arg
                .to_str()
                .ok_or_else(|| format!("invalid option: {}", arg.to_string_lossy()))?;
            let long = &s[2..];
            let (name, mut value) = match long.split_once('=') {
                Some((n, v)) => (n, Some(v.to_string())),
                None => (long, None),
            };
            // `--threads` and `--memory` also accept a separate argument.
            if value.is_none() && matches!(name, "threads" | "memory") {
                let next = args.next().ok_or(format!("--{name} needs a value"))?;
                value = Some(
                    next.into_string()
                        .map_err(|_| format!("--{name} needs a value"))?,
                );
            }
            let value = value.as_deref();
            match (name, value) {
                ("compress", None) => o.mode = Mode::Compress,
                ("decompress" | "uncompress", None) => o.mode = Mode::Decompress,
                ("stdout", None) => {
                    o.stdout = true;
                    o.output = None;
                }
                ("force", None) => o.force = true,
                ("keep", None) => o.rm = false,
                ("rm", None) => o.rm = true,
                ("quiet", None) => o.verbosity = o.verbosity.saturating_sub(1),
                ("verbose", None) => o.verbosity = o.verbosity.saturating_add(1),
                ("check", None) => o.check = true,
                ("no-check", None) => o.check = false,
                // zstd's --fast selects negative levels, which zstd-codec lacks.
                ("fast", _) => {
                    return Err("--fast is not supported; use --level=fast-decode".into());
                }
                ("level", Some(v)) => {
                    o.level = named(v).ok_or_else(|| format!("unknown level: {v}"))?;
                }
                ("threads", Some(v)) => o.threads = threads(v)?,
                ("memory", Some(v)) => {
                    o.memory = size(v).ok_or_else(|| format!("invalid size: {v}"))?;
                }
                ("help", None) => return print(USAGE),
                ("version", None) => return print(&version),
                _ => return Err(format!("invalid option: {s}")),
            }
            continue;
        }
        let mut rest = &bytes[1..];
        while let Some((&b, tail)) = rest.split_first() {
            rest = tail;
            let digits = |rest: &mut &[u8]| {
                let end = rest
                    .iter()
                    .position(|c| !c.is_ascii_digit())
                    .unwrap_or(rest.len());
                let (d, tail) = rest.split_at(end);
                *rest = tail;
                String::from_utf8_lossy(d).into_owned()
            };
            let c = char::from(b);
            match c {
                '0'..='9' => {
                    let n = format!("{c}{}", digits(&mut rest));
                    o.level = number(&n)
                        .and_then(|n| u32::try_from(n).ok())
                        .and_then(numbered)
                        .ok_or_else(|| format!("invalid level {n}. Choose 1 to 19"))?;
                }
                'T' => o.threads = threads(&digits(&mut rest))?,
                'z' => o.mode = Mode::Compress,
                'd' => o.mode = Mode::Decompress,
                'c' => {
                    o.stdout = true;
                    o.output = None;
                }
                'f' => o.force = true,
                'k' => o.rm = false,
                'q' => o.verbosity = o.verbosity.saturating_sub(1),
                'v' => o.verbosity = o.verbosity.saturating_add(1),
                'o' => {
                    let path = if rest.is_empty() {
                        let next = args.next().ok_or("-o needs a file")?;
                        if next.as_encoded_bytes().first() == Some(&b'-') {
                            return Err("-o needs a file".into());
                        }
                        next
                    } else {
                        // `-o=FILE` names FILE, as in `zstd`.
                        let name = core::mem::take(&mut rest);
                        os(name.strip_prefix(b"=").unwrap_or(name)).ok_or_else(|| {
                            format!("invalid file name: {}", arg.to_string_lossy())
                        })?
                    };
                    if path.is_empty() {
                        return Err("-o needs a file".into());
                    }
                    o.output = Some(PathBuf::from(path));
                    o.stdout = false;
                }
                'h' => return print(USAGE),
                'V' => return print(&version),
                _ if !b.is_ascii() => {
                    return Err(format!("invalid option: {}", arg.to_string_lossy()));
                }
                _ => return Err(format!("invalid option: -{c}")),
            }
        }
    }
    if o.inputs.is_empty() {
        o.inputs.push(Input::Stdin);
    }
    if o.output.is_some() && o.inputs.len() > 1 {
        return Err("-o takes one input".into());
    }
    Ok(true)
}

/// Counts bytes read or written.
struct Counted<T> {
    inner: T,
    n: u64,
}

impl<R: Read> Read for Counted<R> {
    fn read(&mut self, buf: &mut [u8]) -> io::Result<usize> {
        let n = self.inner.read(buf)?;
        self.n += n as u64;
        Ok(n)
    }
}

impl<W: Write> Write for Counted<W> {
    fn write(&mut self, buf: &[u8]) -> io::Result<usize> {
        let n = self.inner.write(buf)?;
        self.n += n as u64;
        Ok(n)
    }

    fn flush(&mut self) -> io::Result<()> {
        self.inner.flush()
    }
}

/// Compresses `r` into `w` and returns the byte counts read and written.
/// The frame declares `size` for regular files. Only those files qualify for
/// parallel `Strong` encoding because it needs the entire input in memory.
fn compress(r: impl Read, size: Option<u64>, w: impl Write, o: &Opts) -> io::Result<(u64, u64)> {
    let mut enc = zstd_codec_cpu::encoder(o.level);
    enc.set_checksum(o.check);
    let mut r = Counted { inner: r, n: 0 };
    let mut w = Counted { inner: w, n: 0 };
    if o.level == Level::Strong && o.threads > 1 && size.is_some() {
        let mut src = Vec::new();
        r.read_to_end(&mut src)?;
        if Some(src.len() as u64) != size {
            return Err(io::Error::other("byte count differs from file size"));
        }
        let mut frame = Vec::new();
        enc.compress_parallel(&src, &mut frame, o.threads)?;
        w.write_all(&frame)?;
    } else {
        let mut z = Writer::with_state(&mut w, size, enc);
        io::copy(&mut r, &mut z)?;
        z.finish()?;
        // `finish` accepts zero bytes even when `size` promises more.
        if size.is_some_and(|n| n != r.n) {
            return Err(io::Error::other("byte count differs from file size"));
        }
    }
    w.flush()?;
    Ok((r.n, w.n))
}

/// Decompresses frames from `r` into `w` and returns the byte counts read and written.
fn decompress(r: impl Read, w: impl Write, o: &Opts) -> io::Result<(u64, u64)> {
    let mut r = Counted { inner: r, n: 0 };
    let mut w = Counted { inner: w, n: 0 };
    io::copy(&mut zstd_codec_cpu::reader(&mut r, o.memory), &mut w)?;
    if r.n == 0 {
        return Err(io::Error::new(
            io::ErrorKind::UnexpectedEof,
            "input contains no frame",
        ));
    }
    w.flush()?;
    Ok((r.n, w.n))
}

/// Derives the output path from `input` and the mode.
fn derived(input: &Path, mode: Mode) -> Result<PathBuf, String> {
    if mode == Mode::Compress {
        let mut out = input.as_os_str().to_os_string();
        out.push(".zst");
        return Ok(PathBuf::from(out));
    }
    match input.extension().and_then(OsStr::to_str) {
        Some("zst") => Ok(input.with_extension("")),
        Some("tzst") => Ok(input.with_extension("tar")),
        _ => Err("unknown suffix: expected .zst or .tzst".into()),
    }
}

fn shown(i: &Input) -> String {
    match i {
        Input::Stdin => "stdin".into(),
        Input::File(p) => p.display().to_string(),
    }
}

/// Matching metadata suggests the same file and contents.
#[cfg(unix)]
fn same(a: &Metadata, b: &Metadata) -> bool {
    use std::os::unix::fs::MetadataExt;
    let id = |m: &Metadata| {
        (
            m.dev(),
            m.ino(),
            m.len(),
            m.mtime(),
            m.mtime_nsec(),
            m.ctime(),
        )
    };
    id(a) == id(b) && a.ctime_nsec() == b.ctime_nsec()
}

#[cfg(not(unix))]
fn same(a: &Metadata, b: &Metadata) -> bool {
    let id = |m: &Metadata| (m.len(), m.modified().ok(), m.created().ok());
    id(a) == id(b)
}

/// Resolves the parent even if `p` does not exist. Keeps both the directory
/// entry and its final symlink target when they differ.
fn resolved(p: &Path) -> Vec<PathBuf> {
    let entry = |p: &Path| {
        let dir = match p.parent() {
            Some(d) if !d.as_os_str().is_empty() => d,
            _ => Path::new("."),
        };
        match (fs::canonicalize(dir), p.file_name()) {
            (Ok(d), Some(name)) => d.join(name),
            _ => p.to_path_buf(),
        }
    };
    let mut names = vec![entry(p)];
    // Follow links by hand: a dangling one names a file that an earlier output may
    // create.
    let mut at = names[0].clone();
    for _ in 0..40 {
        let Ok(link) = fs::read_link(&at) else {
            break;
        };
        let next = entry(&at.parent().unwrap_or(Path::new("/")).join(link));
        if names.contains(&next) {
            break;
        }
        names.push(next.clone());
        at = next;
    }
    if let Ok(target) = fs::canonicalize(p)
        && !names.contains(&target)
    {
        names.push(target);
    }
    names
}

/// `Temp` writes beside the destination and removes the file unless `keep` succeeds.
struct Temp {
    path: PathBuf,
    file: File,
    kept: bool,
}

impl Temp {
    fn new(dest: &Path) -> io::Result<Temp> {
        let dir = dest.parent().unwrap_or(Path::new(""));
        for k in 0u32.. {
            let path = dir.join(format!(".zc{}-{k}.tmp", std::process::id()));
            // The destination itself may have such a name.
            if path.file_name() == dest.file_name() {
                continue;
            }
            match OpenOptions::new().write(true).create_new(true).open(&path) {
                Ok(file) => {
                    return Ok(Temp {
                        path,
                        file,
                        kept: false,
                    });
                }
                Err(e) if e.kind() == io::ErrorKind::AlreadyExists && k < 100 => {}
                Err(e) => return Err(e),
            }
        }
        Err(io::Error::other("no temporary file name left"))
    }

    /// Moves the file to `dest`. Without `force`, `keep` rejects an existing path.
    fn keep(mut self, dest: &Path, force: bool) -> io::Result<()> {
        if force {
            fs::rename(&self.path, dest)?;
        } else {
            // A hard link also protects files that appear after the existence check.
            match fs::hard_link(&self.path, dest) {
                Ok(()) => fs::remove_file(&self.path)?,
                Err(e) if e.kind() == io::ErrorKind::AlreadyExists => {
                    return Err(io::Error::new(e.kind(), "output exists. Use -f"));
                }
                // If linking fails, reserve the name with an empty file before
                // renaming. Another process can still replace the reservation.
                Err(_) => {
                    let claimed = OpenOptions::new()
                        .write(true)
                        .create_new(true)
                        .open(dest)
                        .and_then(|f| f.metadata())
                        .map_err(|e| match e.kind() {
                            io::ErrorKind::AlreadyExists => {
                                io::Error::new(e.kind(), "output exists. Use -f")
                            }
                            _ => e,
                        })?;
                    if let Err(e) = fs::rename(&self.path, dest) {
                        // Remove the placeholder only if its metadata still matches.
                        if fs::symlink_metadata(dest).is_ok_and(|m| same(&m, &claimed)) {
                            let _ = fs::remove_file(dest);
                        }
                        return Err(e);
                    }
                }
            }
        }
        self.kept = true;
        Ok(())
    }
}

impl Drop for Temp {
    fn drop(&mut self) {
        if !self.kept {
            // Drop cannot report a cleanup failure.
            let _ = fs::remove_file(&self.path);
        }
    }
}

/// Writes one input to `dest` or to stdout for `None`.
fn one(input: &Input, dest: Option<&Path>, o: &Opts) -> Result<(), String> {
    let to_stdout = dest.is_none();
    if !o.force {
        let (from_tty, to_tty) = (io::stdin().is_terminal(), io::stdout().is_terminal());
        let stdin = *input == Input::Stdin;
        if o.mode == Mode::Compress && stdin && from_tty {
            return Err("terminal input for compression requires -f".into());
        }
        if o.mode == Mode::Compress && to_stdout && !o.stdout && to_tty {
            return Err("compressed output to a terminal requires -c or -f".into());
        }
        if o.mode == Mode::Decompress && stdin && from_tty {
            return Err("compressed input from a terminal requires -f".into());
        }
    }
    let (source, meta): (Box<dyn Read>, Option<Metadata>) = match input {
        Input::Stdin => (Box::new(io::stdin().lock()), None),
        Input::File(p) => {
            let f = File::open(p).map_err(|e| e.to_string())?;
            let m = f.metadata().map_err(|e| e.to_string())?;
            if !m.is_file() {
                return Err("not a regular file".into());
            }
            (Box::new(BufReader::with_capacity(1 << 20, f)), Some(m))
        }
    };
    let size = meta.as_ref().map(Metadata::len);
    let run = |w: &mut dyn Write| match o.mode {
        Mode::Compress => compress(source, size, w, o),
        Mode::Decompress => decompress(source, w, o),
    };
    let fail = |e: io::Error| e.to_string();
    let (read, written) = match dest {
        None => {
            let mut w = BufWriter::with_capacity(1 << 20, io::stdout().lock());
            run(&mut w).map_err(fail)?
        }
        // `-o` writes directly to devices and pipes.
        Some(d) if o.output.is_some() && fs::metadata(d).is_ok_and(|m| !m.is_file()) => {
            let f = OpenOptions::new().write(true).open(d).map_err(fail)?;
            run(&mut BufWriter::with_capacity(1 << 20, f)).map_err(fail)?
        }
        // Regular files move into place only after a successful write.
        Some(d) => {
            if !o.force && fs::symlink_metadata(d).is_ok() {
                return Err(format!("{} already exists. Use -f", d.display()));
            }
            let temp = Temp::new(d).map_err(|e| format!("{}: {e}", d.display()))?;
            let mut w = BufWriter::with_capacity(1 << 20, &temp.file);
            let n = run(&mut w).map_err(fail)?;
            drop(w);
            if let Some(m) = &meta {
                temp.file.set_permissions(m.permissions()).map_err(fail)?;
                temp.file
                    .set_modified(m.modified().map_err(fail)?)
                    .map_err(fail)?;
            }
            temp.keep(d, o.force)
                .map_err(|e| format!("{}: {e}", d.display()))?;
            n
        }
    };
    if o.rm
        && dest.is_some()
        && let (Input::File(p), Some(m)) = (input, &meta)
    {
        // The input path may now name a different file.
        match fs::symlink_metadata(p) {
            Ok(now) if same(m, &now) => fs::remove_file(p).map_err(fail)?,
            _ => return Err("input metadata changed or unavailable. Kept input".into()),
        }
    }
    let tty = io::stderr().is_terminal();
    if o.verbosity >= 3 || (o.verbosity == 2 && dest.is_some() && tty) {
        let to = dest.map_or("stdout".into(), |p| p.display().to_string());
        let name = shown(input);
        let line = match o.mode {
            Mode::Compress => {
                let pct = if read == 0 {
                    0.0
                } else {
                    100.0 * written as f64 / read as f64
                };
                format!("{name:20} :{pct:6.2}%   ({read} B => {written} B, {to})\n")
            }
            Mode::Decompress => format!("{name:20}: {written} B\n"),
        };
        // A failed statistics write to stderr does not fail the file.
        let _ = io::stderr().write_all(line.as_bytes());
    }
    Ok(())
}

/// Plans a path, stdout (`None`) or an error per input.
/// Rejects paths that match an input or an earlier output.
fn plan(o: &Opts) -> Vec<Result<Option<PathBuf>, String>> {
    let inputs: Vec<PathBuf> = o
        .inputs
        .iter()
        .filter_map(|i| match i {
            Input::File(p) => Some(resolved(p)),
            Input::Stdin => None,
        })
        .flatten()
        .collect();
    let mut taken = Vec::new();
    o.inputs
        .iter()
        .map(|input| {
            let dest = match (input, &o.output) {
                _ if o.stdout => return Ok(None),
                (_, Some(p)) => p.clone(),
                (Input::File(p), None) => derived(p, o.mode)?,
                (Input::Stdin, None) => return Ok(None),
            };
            let keys = resolved(&dest);
            if keys.iter().any(|k| inputs.contains(k)) {
                return Err(format!("{} is an input", dest.display()));
            }
            if keys.iter().any(|k| taken.contains(k)) {
                return Err(format!("{} is another input's output", dest.display()));
            }
            taken.extend(keys);
            Ok(Some(dest))
        })
        .collect()
}

fn main() -> ExitCode {
    let mut o = defaults();
    match parse(std::env::args_os().skip(1).collect(), &mut o) {
        Ok(true) => {}
        Ok(false) => return ExitCode::SUCCESS,
        Err(e) => {
            if o.verbosity >= 1 {
                // No other channel can report a stderr failure.
                let _ = writeln!(io::stderr(), "zc: {e}\nTry 'zc --help'.");
            }
            return ExitCode::FAILURE;
        }
    }
    let mut code = ExitCode::SUCCESS;
    for (input, dest) in o.inputs.iter().zip(plan(&o)) {
        if let Err(e) = dest.and_then(|d| one(input, d.as_deref(), &o)) {
            if o.verbosity >= 1 {
                let _ = writeln!(io::stderr(), "zc: {}: {e}", shown(input));
            }
            code = ExitCode::FAILURE;
        }
    }
    code
}
