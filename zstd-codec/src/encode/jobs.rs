//! [`Level::Strong`](super::Level::Strong) splits input into 4 MiB jobs.
//! Each job starts with fresh state except for a prefix of the preceding input
//! and the frame-wide long-distance index. This lets jobs run in parallel.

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
