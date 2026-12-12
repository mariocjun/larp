//! The layer's worker threads, started once for the run.
//!
//! A worker takes work off the title's and the submission's threads: the mip
//! textures made ahead of their copies (`crate::mips`), the store's trim and
//! the heaps' compaction, the recorder of the mip handles' ops and the drain
//! of the descriptor mirrors (`crate::host`). The system may refuse a thread
//! (a quota, or a machine short of memory), and work queued for a worker that
//! never runs would be held for the rest of the run. So whether the thread
//! runs is kept, and each caller does its work itself where it does not: the
//! work is then done on the caller's thread, as it was before the worker.

use std::sync::OnceLock;

/// Whether the worker `once` stands for runs: it is started on the first
/// call, running `body`, and later calls answer as the first one did. A
/// refusal is said once, and the worker is not tried again: the caller does
/// the work itself from then on, which is bounded, where a retry each call
/// would cost a refused creation each time.
pub(crate) fn running(once: &'static OnceLock<bool>, name: &'static str, body: impl FnOnce() + Send + 'static) -> bool {
    running_with(once, name, || std::thread::Builder::new().name(name.into()).spawn(body).map(drop))
}

/// [`running`], with the thread's creation given (tests refuse it).
fn running_with(once: &OnceLock<bool>, name: &'static str, start: impl FnOnce() -> std::io::Result<()>) -> bool {
    *once.get_or_init(|| match start() {
        Ok(()) => true,
        Err(error) => {
            tracing::warn!(%error, thread = name, "a worker thread could not be started: its work is done on the caller's thread");
            false
        }
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_refused_worker_is_never_running_and_never_tried_again() {
        let once = OnceLock::new();
        assert!(!running_with(&once, "test", || Err(std::io::Error::other("refused"))));
        let mut tried = false;
        assert!(!running_with(&once, "test", || {
            tried = true;
            Ok(())
        }));
        assert!(!tried);
    }

    #[test]
    fn a_started_worker_is_started_once() {
        let once = OnceLock::new();
        let mut starts = 0;
        for _ in 0..3 {
            assert!(running_with(&once, "test", || {
                starts += 1;
                Ok(())
            }));
        }
        assert_eq!(starts, 1);
    }
}
