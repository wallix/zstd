//! [`Level::Strong`](super::Level::Strong) splits input into 4 MiB jobs.
//! Each job starts with fresh state except for a prefix of the preceding input
//! and the frame-wide long-distance index.
//! With `std`, multiple threads can encode these jobs in parallel.

use super::{BLOCK_MAX, Core, TAG_LOG, best_enter};

/// Bytes of input in a job.
const SIZE: usize = 4 << 20;
/// Bytes before a job entered in its rows.
const PREFIX: usize = 256 << 10;
const _: () = assert!(SIZE.is_power_of_two() && SIZE >= BLOCK_MAX && PREFIX < SIZE);

/// Bytes from stream position `pos` to the end of its job.
pub(super) fn remaining(pos: u32) -> usize {
    SIZE - (pos as usize & (SIZE - 1))
}

/// Whether `buf[at]`, where `buf[0]` is at stream position `base`, starts a job.
pub(super) fn boundary(base: u32, at: usize) -> bool {
    remaining(base.wrapping_add(at as u32)) == SIZE
}

impl Core {
    /// Starts a subsequent job at `buf[at]` with the preceding [`PREFIX`] bytes
    /// in its rows. The decoder carries entropy tables and repeat offsets across
    /// jobs, so the encoder disables table reuse and treats repeat offsets as
    /// unknown until explicit offsets replace them.
    pub(super) fn start_job(&mut self, buf: &[u8], at: usize, base: u32) {
        self.reset(None, None);
        self.reps = [u32::MAX; 3];
        let from = at.saturating_sub(PREFIX);
        let prefix = &buf[from..at];
        // The search enters the last seven, whose eight bytes reach into the job.
        best_enter::<false, PREFIX>(
            &mut self.rows[..1 << self.short_log],
            64 - TAG_LOG - self.short_log,
            prefix,
            base.wrapping_add(from as u32),
            0,
            prefix.len().saturating_sub(7),
        );
    }
}

#[cfg(feature = "std")]
mod parallel {
    use super::{Core, SIZE};
    use crate::encode::{Encoder, HEADER_MAX, Level, OFF, far, frame_header, next_block};
    use std::panic::{self, AssertUnwindSafe};
    use std::{io, sync::Mutex, thread};

    /// Thread limit for [`Encoder::compress_parallel`], including the caller.
    const THREADS: usize = 4;

    /// Block boundaries and long-distance matches planned in input order.
    struct Job {
        start: usize,
        /// The end of each block in the input, and of its matches in `matches`.
        ends: Vec<(usize, usize)>,
        matches: Vec<far::Match>,
    }

    impl Job {
        /// Splits `src[start..end]` as [`Encoder::compress`] does. The shared
        /// index `far` includes sampled positions from preceding jobs.
        fn plan(src: &[u8], start: usize, end: usize, far: &mut far::Table) -> Self {
            let mut matches = Vec::new();
            let mut ends = Vec::new();
            let mut at = start;
            while at < end {
                let stop = at + next_block(Level::Strong, &src[at..end], at as u32);
                far.find(&src[..stop], at, 0, &mut matches);
                ends.push((stop, matches.len()));
                at = stop;
            }
            Job {
                start,
                ends,
                matches,
            }
        }

        /// Writes the blocks of the job into `out`.
        fn encode(self, core: &mut Core, src: &[u8], out: &mut Vec<u8>) {
            if self.start == 0 {
                core.reset(None, None);
            } else {
                core.start_job(src, self.start, 0);
            }
            out.clear();
            let mut at = self.start;
            let mut first = 0;
            for (end, limit) in self.ends {
                core.matches.clear();
                core.matches.extend_from_slice(&self.matches[first..limit]);
                let n = core.block(src, at, end, 0, end == src.len(), None);
                out.extend_from_slice(&core.blk[OFF..OFF + n]);
                at = end;
                first = limit;
            }
        }
    }

    impl Encoder {
        /// Appends the same frame as [`Encoder::compress`] to `dst`, regardless of
        /// thread count. Only [`Level::Strong`] inputs larger than one 4 MiB job
        /// can use multiple threads. The limit is `threads`, capped at four
        /// including the caller.
        /// Requesting zero or one thread runs on the caller alone.
        ///
        /// Each additional thread needs about 6 MiB of private tables. A batch
        /// buffers up to two compressed jobs per thread until it can append them
        /// in input order.
        ///
        /// # Errors
        ///
        /// When a thread cannot be started, or a worker panics, returns the error and
        /// leaves `dst` as it was.
        pub fn compress_parallel(
            &mut self,
            src: &[u8],
            dst: &mut Vec<u8>,
            threads: usize,
        ) -> io::Result<()> {
            let workers = threads.min(THREADS).min(src.len().div_ceil(SIZE));
            if self.level() != Level::Strong || workers < 2 {
                self.compress(src, dst);
                return Ok(());
            }
            let before = dst.len();
            self.parallel_frame(src, dst, workers)
                .inspect_err(|_| dst.truncate(before))
        }

        fn parallel_frame(
            &mut self,
            src: &[u8],
            dst: &mut Vec<u8>,
            workers: usize,
        ) -> io::Result<()> {
            self.begin(Some(src.len() as u64));
            self.far.reset(None);
            let mut h = [0; HEADER_MAX];
            let window_log = Level::Strong.params().window_log;
            let n = frame_header(&mut h, self.pledged, window_log, self.checksum, 0);
            dst.extend_from_slice(&h[HEADER_MAX - n..]);
            let mut others: Vec<_> = (1..workers)
                .map(|_| Core::new(Level::Strong, self.core.kernels))
                .collect();
            // Bound temporary storage to two output slots per thread. Append
            // each batch in order once all jobs finish.
            let mut slots = vec![Vec::new(); 2 * workers];
            for base in (0..src.len()).step_by(SIZE * slots.len()) {
                let count = slots.len().min((src.len() - base).div_ceil(SIZE));
                let outputs = &mut slots[..count];
                // Plan under the queue lock to advance the long-distance index
                // and checksum in input order. Encode blocks outside the lock.
                let queue = Mutex::new(outputs.iter_mut().enumerate().map(|(i, out)| {
                    let start = base + i * SIZE;
                    let end = (start + SIZE).min(src.len());
                    if self.checksum {
                        self.hash.update(&src[start..end]);
                    }
                    (Job::plan(src, start, end, &mut self.far), out)
                }));
                let work = |core: &mut Core| -> io::Result<()> {
                    loop {
                        let next = queue
                            .lock()
                            .map_err(|_| io::Error::other("zstd job queue poisoned"))?
                            .next();
                        let Some((job, out)) = next else {
                            return Ok(());
                        };
                        job.encode(core, src, out);
                    }
                };
                let panicked = || io::Error::other("zstd compression worker panicked");
                thread::scope(|scope| -> io::Result<()> {
                    let mut handles = Vec::new();
                    let mut result = Ok(());
                    for core in others.iter_mut().take(count - 1) {
                        match thread::Builder::new().spawn_scoped(scope, || work(core)) {
                            Ok(handle) => handles.push(handle),
                            Err(e) => {
                                result = Err(e);
                                break;
                            }
                        }
                    }
                    if result.is_ok() {
                        result = panic::catch_unwind(AssertUnwindSafe(|| work(&mut self.core)))
                            .unwrap_or_else(|_| Err(panicked()));
                    }
                    // Join every thread: the scope panics on a panicked thread left
                    // unjoined. Keep the first error.
                    for handle in handles {
                        let joined = handle.join().unwrap_or_else(|_| Err(panicked()));
                        result = result.and(joined);
                    }
                    result
                })?;
                for out in outputs {
                    dst.extend_from_slice(out);
                }
            }
            if self.checksum {
                dst.extend_from_slice(&(self.hash.finish() as u32).to_le_bytes());
            }
            Ok(())
        }
    }
}
