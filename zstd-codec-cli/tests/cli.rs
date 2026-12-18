//! Tests run `zc` on files and pipes and check both directions against libzstd.
#![allow(clippy::unwrap_used)]

use std::io::Write;
use std::path::PathBuf;
use std::process::{Command, Output, Stdio};

fn zc(args: &[&str], stdin: &[u8]) -> Output {
    let mut child = Command::new(env!("CARGO_BIN_EXE_zc"))
        .args(args)
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .unwrap();
    // Concurrent reads and writes keep full pipes from blocking both processes.
    let mut pipe = child.stdin.take().unwrap();
    let input = stdin.to_vec();
    let feeder = std::thread::spawn(move || pipe.write_all(&input));
    let out = child.wait_with_output().unwrap();
    // An error can make zc stop reading early and break the pipe.
    let _ = feeder.join().unwrap();
    out
}

/// Creates an empty directory for `test`.
fn dir(test: &str) -> PathBuf {
    let d = PathBuf::from(env!("CARGO_TARGET_TMPDIR")).join(test);
    let _ = std::fs::remove_dir_all(&d);
    std::fs::create_dir_all(&d).unwrap();
    d
}

fn sample(n: usize) -> Vec<u8> {
    let mut x = 0x9E37_79B9_7F4A_7C15u64;
    (0..n)
        .map(|i| {
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            if i % 1000 < 600 {
                b"abcdefgh"[(x % 8) as usize]
            } else {
                x as u8
            }
        })
        .collect()
}

fn s(p: &std::path::Path) -> &str {
    p.to_str().unwrap()
}

#[test]
fn files_round_trip_and_keep_their_inputs() {
    let d = dir("files");
    let data = sample(300_000);
    let input = d.join("a.bin");
    std::fs::write(&input, &data).unwrap();
    let out = zc(&[s(&input)], b"");
    assert!(
        out.status.success(),
        "{}",
        String::from_utf8_lossy(&out.stderr)
    );
    let frame = std::fs::read(d.join("a.bin.zst")).unwrap();
    assert_eq!(zstd::decode_all(&frame[..]).unwrap(), data);
    assert!(input.exists());

    // zc requires -f to replace an existing output.
    assert!(!zc(&[s(&input)], b"").status.success());
    assert!(zc(&["-f", s(&input)], b"").status.success());

    std::fs::remove_file(&input).unwrap();
    let out = zc(&["-d", s(&d.join("a.bin.zst"))], b"");
    assert!(
        out.status.success(),
        "{}",
        String::from_utf8_lossy(&out.stderr)
    );
    assert_eq!(std::fs::read(&input).unwrap(), data);
}

#[test]
fn pipes_carry_frames_both_ways() {
    let data = sample(200_000);
    for level in [
        "-1",
        "-3",
        "-9",
        "-12",
        "-19",
        "--level=fast-decode",
        "--level=best",
    ] {
        let out = zc(&[level, "-c", "-f"], &data);
        assert!(out.status.success(), "{level}");
        assert!(
            zstd::decode_all(&out.stdout[..]).unwrap() == data,
            "{level}"
        );
    }
    // zc decodes consecutive libzstd frames.
    let mut frames = zstd::encode_all(&data[..], 19).unwrap();
    frames.extend(zstd::encode_all(&b"tail"[..], 1).unwrap());
    let out = zc(&["-d", "-f"], &frames);
    assert!(out.status.success());
    let mut want = data.clone();
    want.extend_from_slice(b"tail");
    assert!(out.stdout == want);
}

/// Both streaming and parallel encoders declare the input file's size.
#[test]
fn strong_frames_are_the_same_on_threads() {
    let d = dir("strong");
    let data = sample(9 << 20);
    let input = d.join("s.bin");
    std::fs::write(&input, &data).unwrap();
    let (one, four) = (d.join("one.zst"), d.join("four.zst"));
    assert!(zc(&["-12", "-o", s(&one), s(&input)], b"").status.success());
    assert!(
        zc(&["-12", "-T4", "-o", s(&four), s(&input)], b"")
            .status
            .success()
    );
    let (one, four) = (std::fs::read(one).unwrap(), std::fs::read(four).unwrap());
    assert!(one == four, "frames differ");
    assert!(zstd::decode_all(&four[..]).unwrap() == data);
}

#[test]
fn options_name_outputs_and_remove_inputs() {
    let d = dir("options");
    let data = sample(50_000);
    let tar = d.join("x.tar");
    std::fs::write(&tar, &data).unwrap();
    let tzst = d.join("x.tzst");
    assert!(zc(&["--rm", "-o", s(&tzst), s(&tar)], b"").status.success());
    assert!(!tar.exists());
    assert!(zc(&["-d", s(&tzst)], b"").status.success());
    assert_eq!(std::fs::read(&tar).unwrap(), data);

    // zc rejects unknown suffixes, multiple inputs for -o and invalid levels.
    assert!(!zc(&["-d", s(&tar)], b"").status.success());
    assert!(!zc(&["-o", "y", s(&tar), s(&tar)], b"").status.success());
    assert!(!zc(&["-20", "-c", "-f"], b"").status.success());
}

#[test]
fn no_check_leaves_out_the_checksum() {
    let data = sample(10_000);
    let with = zc(&["-c", "-f"], &data).stdout;
    let without = zc(&["--no-check", "-c", "-f"], &data).stdout;
    // Bit 2 of the frame header descriptor flags the checksum.
    assert_ne!(with[4] & 4, 0);
    assert_eq!(without[4] & 4, 0);
    assert_eq!(with.len(), without.len() + 4);
}

#[test]
fn outputs_replace_files_only_when_complete() {
    let d = dir("replace");
    let data = sample(20_000);
    let a = d.join("a");
    std::fs::write(&a, &data).unwrap();
    // Replacing a hard link must preserve the input's contents.
    let b = d.join("b");
    std::fs::hard_link(&a, &b).unwrap();
    assert!(zc(&["-f", "-o", s(&b), s(&a)], b"").status.success());
    assert!(zstd::decode_all(&std::fs::read(&b).unwrap()[..]).unwrap() == data);
    assert!(std::fs::read(&a).unwrap() == data);

    // A failed decompression preserves the existing file.
    let bad = d.join("bad.zst");
    std::fs::write(&bad, b"not a frame").unwrap();
    let kept = d.join("bad");
    std::fs::write(&kept, b"keep me").unwrap();
    assert!(!zc(&["-d", "-f", s(&bad)], b"").status.success());
    assert_eq!(std::fs::read(&kept).unwrap(), b"keep me");
    let names: Vec<_> = std::fs::read_dir(&d).unwrap().collect();
    assert_eq!(names.len(), 4, "a temporary file is left");
}

#[test]
fn options_parse_like_zstd() {
    let data = sample(5_000);
    // -T4c means -T4 -c. The last of -c and -o wins.
    assert!(zc(&["-T4c", "-f"], &data).stdout.len() > 4);
    let d = dir("parse");
    let out = d.join("o.zst");
    assert!(zc(&["-o", s(&out), "-c", "-f"], &data).stdout.len() > 4);
    assert!(!out.exists());
    for bad in [
        "--fast",
        "--fast=1",
        "--level=fastdecode",
        "--memory=1MiBiB",
        "--threads=+2",
        "-T",
        "--nope",
    ] {
        assert!(!zc(&[bad, "-c", "-f"], &data).status.success(), "{bad}");
    }
    // Decompression rejects empty input.
    assert!(!zc(&["-d", "-c", "-f"], b"").status.success());

    // -o=FILE names FILE. --threads and --memory also accept separate arguments.
    let eq = d.join("eq.zst");
    let arg = format!("-fo={}", s(&eq));
    assert!(
        zc(&[&arg, "--threads", "2", "--memory", "1M"], &data)
            .status
            .success()
    );
    assert_eq!(
        zstd::decode_all(&std::fs::read(&eq).unwrap()[..]).unwrap(),
        data
    );
    // A separate -o argument cannot start with a dash, even a lone `-`.
    assert!(!zc(&["-o", "-", "-c", "-f"], &data).status.success());
}

/// On Unix, grouped `-o` accepts an attached file name with non-UTF-8 bytes.
#[cfg(unix)]
#[test]
fn grouped_output_names_take_any_bytes() {
    use std::os::unix::ffi::OsStrExt;
    let d = dir("bytes");
    let mut arg = b"-fo".to_vec();
    arg.extend_from_slice(d.as_os_str().as_bytes());
    arg.extend_from_slice(b"/\xff\xfe.zst");
    let arg = std::ffi::OsStr::from_bytes(&arg);
    let out = Command::new(env!("CARGO_BIN_EXE_zc"))
        .arg(arg)
        .stdin(Stdio::null())
        .output()
        .unwrap();
    assert!(
        out.status.success(),
        "{}",
        String::from_utf8_lossy(&out.stderr)
    );
    let name = std::ffi::OsStr::from_bytes(&arg.as_bytes()[3..]);
    assert!(std::path::Path::new(name).exists());
}

/// A `/sys` file can yield zero bytes despite a nonzero size. Compression must fail.
#[cfg(target_os = "linux")]
#[test]
fn files_shorter_than_their_size_fail() {
    let p = "/sys/devices/system/cpu/uevent";
    if std::fs::metadata(p).map_or(true, |m| m.len() == 0) {
        return;
    }
    assert!(!zc(&["-c", "-f", p], b"").status.success());
}

#[test]
fn outputs_never_name_inputs_or_each_other() {
    let d = dir("collide");
    let (a, b) = (d.join("x.tar.zst"), d.join("x.tzst"));
    std::fs::write(&a, zstd::encode_all(&b"first"[..], 3).unwrap()).unwrap();
    std::fs::write(&b, zstd::encode_all(&b"second"[..], 3).unwrap()).unwrap();
    // Both inputs map to x.tar. zc rejects the second and keeps its input.
    assert!(!zc(&["-df", "--rm", s(&a), s(&b)], b"").status.success());
    assert_eq!(std::fs::read(d.join("x.tar")).unwrap(), b"first");
    assert!(b.exists());

    // zc rejects outputs that name the same input or a later input under an alias.
    let c = d.join("c");
    std::fs::write(&c, b"original").unwrap();
    assert!(!zc(&["-f", "-o", s(&c), s(&c)], b"").status.success());
    std::fs::write(d.join("c.zst"), b"other").unwrap();
    let alias = d.join(".").join("c.zst");
    assert!(!zc(&["-f", s(&c), s(&alias)], b"").status.success());
    assert_eq!(std::fs::read(&c).unwrap(), b"original");

    // zc rejects an output that names the input's symlink target.
    #[cfg(unix)]
    {
        let link = d.join("link");
        std::os::unix::fs::symlink(&c, &link).unwrap();
        assert!(!zc(&["-f", "-o", s(&c), s(&link)], b"").status.success());
        assert_eq!(std::fs::read(&c).unwrap(), b"original");
        // A dangling link to an earlier input's output.
        let f = d.join("f");
        std::fs::write(&f, b"x").unwrap();
        let dangling = d.join("dangling");
        std::os::unix::fs::symlink(d.join("f.zst"), &dangling).unwrap();
        assert!(!zc(&["-f", s(&f), s(&dangling)], b"").status.success());
    }
    assert_eq!(std::fs::read(d.join("c.zst")).unwrap(), b"other");
}

#[cfg(unix)]
#[test]
fn derived_outputs_do_not_follow_links_without_force() {
    let d = dir("links");
    let z = d.join("a.zst");
    std::fs::write(&z, zstd::encode_all(&b"data"[..], 3).unwrap()).unwrap();
    std::os::unix::fs::symlink("/dev/null", d.join("a")).unwrap();
    assert!(!zc(&["-d", "--rm", s(&z)], b"").status.success());
    assert!(z.exists());
}

#[test]
fn quiet_twice_hides_errors() {
    let out = zc(&["-qq", "--nope"], b"");
    assert!(!out.status.success());
    assert!(out.stderr.is_empty());
    // -o rejects a separate option as its file name.
    assert!(!zc(&["-o", "-f", "-c"], b"x").status.success());
}
