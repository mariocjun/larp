//! The submit path's zones in the profiler (builds that are its client,
//! `larp_tracy::ON`; nothing otherwise): the title's queue calls and
//! present, the frame event wait, the layer's places around a submission
//! ([`enter`]), the stages of a submission one after another inside it
//! ([`submission`], [`to`]), and the waits and host calls inside those
//! ([`within`], [`host`]).
//!
//! A place entered is a zone until its guard goes; a stage is a zone from
//! its [`to`] until the next one or the end of the place it is in. A place
//! entered inside a stage is a zone inside the stage's, its own stages end
//! with it, and the stage goes on after it: zones end in the order they
//! began.
//! A reader of the trace finds the frames by "the title's present".

use std::cell::{Cell, RefCell};
use std::sync::atomic::{AtomicU64, Ordering};
use larp_tracy::Zone;

/// A place or stage that has a zone.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) enum Place {
    // `Host::submit`, stage by stage.
    /// Waiting for the submission lock.
    Lock,
    /// `plan_card_order`.
    Plan,
    /// `late_blocked` and the settle or wait it asks for.
    Blocked,
    /// The sweep, with the settle made for it.
    Sweep,
    /// `make_waiting`, `shadow::preparing`.
    Begin,
    /// The one write-watch asking, its rechecks and the settles they ask for.
    AskOnce,
    /// `run_deferred` of each list (with its planned fills' wait).
    Steps,
    /// `prelude` of each list.
    Preludes,
    /// `Batch::flush`.
    Flush,
    /// `ask_once_end`, `take_snapshots`, the settle for card results.
    Snapshots,
    PiecesSend,
    TextureSend,
    SmallSend,
    CardBefore,
    /// The host's `ExecuteCommandLists` of the lists, its `Signal`, the
    /// card clock's signal.
    Execute,
    /// After the send: the ranges the flight declares, until the return.
    After,
    /// A submission that is waited for: from its execute to the return.
    Sync,
    // Outside `Host::submit`.
    /// The title's `ExecuteCommandLists`, outside what is below.
    Queue,
    /// `execute_late` around its submission: joining the line of flights.
    Join,
    /// `execute_late` after the join: the settle or wait it asks for
    /// (fewer than 256 lists in the air; bottom-of-pipe writes).
    Most,
    /// `land`: landed flights' lists reset and kept.
    Land,
    /// `queue::release_held`, outside the submissions it makes.
    Release,
    /// The title's present, outside the above.
    Present,
    /// The title's queue `Signal`.
    Signal,
    /// The title's queue `Wait`.
    Wait,
    /// The frame event wait (`frame::wait`, sleeping to the tick).
    FrameWait,
}

/// A wait or host call inside a place ([`within`]).
#[derive(Clone, Copy)]
pub(crate) enum Kind {
    /// Waiting for flights to land, or for the card.
    Landings,
    /// Waiting for the submission lock outside a submission.
    Lock,
    /// A host call of the layer's own: list resets and closes,
    /// `ExecuteCommandLists`, `UpdateTileMappings`, signals.
    Host,
}

thread_local! {
    /// The zone of the stage this thread is in.
    static STAGE: RefCell<Option<Zone>> = const { RefCell::new(None) };
    /// With `LARP_CARD_TIMES`: the stage of `Host::submit` this thread is
    /// in and when it began ([`STAGE_US`]).
    static TIMED: Cell<Option<(Place, std::time::Instant)>> = const { Cell::new(None) };
}

/// The stages of `Host::submit` up to [`Place::Sync`].
const STAGES: usize = Place::Sync as usize + 1;

/// With `LARP_CARD_TIMES`: microseconds the submissions spent in each
/// stage since the last line, on whatever thread prepared them ([`report`]).
static STAGE_US: [AtomicU64; STAGES] = [const { AtomicU64::new(0) }; STAGES];

/// Submissions timed since the last line.
static TIMED_SUBMISSIONS: AtomicU64 = AtomicU64::new(0);

/// Parts of the title's present timed with `LARP_CARD_TIMES` ([`present_part`]).
pub(crate) const PRESENT_RELEASE: usize = 0;
pub(crate) const PRESENT_HOST: usize = 1;
pub(crate) const PRESENT_SWAP: usize = 2;
/// The title's thread waiting for frame generation's lock, which the
/// pacer's thread holds while it shows a picture.
pub(crate) const PRESENT_LOCK: usize = 3;
/// The pacer's own swap chain Present calls (not on the title's thread).
pub(crate) const PRESENT_PACER: usize = 4;
const PRESENT_PARTS: usize = 5;

/// Microseconds in each part of the title's present since the last line.
static PRESENT_US: [AtomicU64; PRESENT_PARTS] = [const { AtomicU64::new(0) }; PRESENT_PARTS];

/// Our swap chain Present calls with frame generation since the last line,
/// and of them those under [`CLOSE_PRESENT`] after the one before.
static PRESENT_CALLS: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];

/// Two Presents closer than this share one refresh of a 60 Hz display, so
/// one of the two pictures is not shown for a refresh of its own.
const CLOSE_PRESENT: std::time::Duration = std::time::Duration::from_millis(4);

/// Whether a Present at `at` came close after the one at `last`.
fn close_present(last: std::time::Instant, at: std::time::Instant) -> bool {
    at.saturating_duration_since(last) < CLOSE_PRESENT
}

/// With `LARP_CARD_TIMES`: frame generation called its swap chain's Present
/// at `at` (on the title's thread or the pacer's).
pub(crate) fn present_called(at: std::time::Instant) {
    if !crate::cardzones::times() {
        return;
    }
    static LAST: std::sync::Mutex<Option<std::time::Instant>> = std::sync::Mutex::new(None);
    let last = LAST.lock().unwrap_or_else(|e| e.into_inner()).replace(at);
    PRESENT_CALLS[0].fetch_add(1, Ordering::Relaxed);
    if last.is_some_and(|last| close_present(last, at)) {
        PRESENT_CALLS[1].fetch_add(1, Ordering::Relaxed);
    }
}

/// With `LARP_CARD_TIMES`: part `part` of the title's present took the time
/// since `since`.
pub(crate) fn present_part(part: usize, since: std::time::Instant) {
    if crate::cardzones::times() && part < PRESENT_PARTS {
        PRESENT_US[part].fetch_add(since.elapsed().as_micros() as u64, Ordering::Relaxed);
    }
}

/// Parts of the `texture_send` stage timed with `LARP_CARD_TIMES`
/// ([`texture_part`]): the mip handles' copies, the texture events' drain,
/// the slots made again that were due, the slots of released textures
/// made null.
pub(crate) const TEXTURE_MIPS: usize = 0;
pub(crate) const TEXTURE_DRAIN: usize = 1;
pub(crate) const TEXTURE_DUE: usize = 2;
pub(crate) const TEXTURE_LINGERED: usize = 3;
/// Of the mip handles' part: the store's look at the card's memory and the
/// heaps' compaction (`crate::mips::submission`).
pub(crate) const TEXTURE_LOOK: usize = 4;
/// Of the mip handles' part: the graphics queue's sends ahead of their list;
/// recording their list (with the host textures made for it); the lists'
/// textures and ops let go; the slots showing their handles made again.
pub(crate) const TEXTURE_MIPS_AHEAD: usize = 5;
pub(crate) const TEXTURE_MIPS_RECORD: usize = 6;
pub(crate) const TEXTURE_MIPS_DROP: usize = 7;
pub(crate) const TEXTURE_MIPS_REMAKE: usize = 8;
/// Of recording the mip handles' list: its close and `ExecuteCommandLists`.
pub(crate) const TEXTURE_MIPS_EXECUTE: usize = 9;
/// Of recording the mip handles' list: working out its commands (the
/// textures' states, and the host textures not made yet).
pub(crate) const TEXTURE_MIPS_PLAN: usize = 10;
const TEXTURE_PARTS: usize = 11;

/// The mip handles' copies recorded since the last line (`Host::mips_send`).
pub(crate) static MIPS_COPIES: AtomicU64 = AtomicU64::new(0);
/// Of them, the card copies of levels a change keeps.
pub(crate) static MIPS_CARD_COPIES: AtomicU64 = AtomicU64::new(0);
/// Of them, the copies the recorder had recorded ahead of the submission.
pub(crate) static MIPS_AHEAD_COPIES: AtomicU64 = AtomicU64::new(0);
/// The host textures the mip handles' list made, not made before it.
pub(crate) static MIPS_MADE: AtomicU64 = AtomicU64::new(0);
/// The texture events' drain: the host textures it made, not made before it,
/// and its copies.
pub(crate) static DRAIN_MADE: AtomicU64 = AtomicU64::new(0);
pub(crate) static DRAIN_COPIES: AtomicU64 = AtomicU64::new(0);
/// The drain's slots kept on released textures (lingering), and its slots
/// mirrored: each counted, and microseconds.
pub(crate) static DRAIN_LINGER: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];
pub(crate) static DRAIN_MIRRORS: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];
/// Microseconds the submission waited for the slots made aside
/// (`crate::host` `mirrors_made`).
pub(crate) static DRAIN_MIRRORS_WAITED: AtomicU64 = AtomicU64::new(0);

/// Microseconds in each part of `texture_send` since the last line.
static TEXTURE_US: [AtomicU64; TEXTURE_PARTS] = [const { AtomicU64::new(0) }; TEXTURE_PARTS];

/// With `LARP_CARD_TIMES`: part `part` of `texture_send` took the time
/// since `since`.
pub(crate) fn texture_part(part: usize, since: std::time::Instant) {
    if crate::cardzones::times() && part < TEXTURE_PARTS {
        TEXTURE_US[part].fetch_add(since.elapsed().as_micros() as u64, Ordering::Relaxed);
    }
}

/// The stage this thread was timed in ends now; `next`, if any, begins.
fn time_to(next: Option<Place>) {
    if !crate::cardzones::times() {
        return;
    }
    let now = std::time::Instant::now();
    if let Some((place, since)) = TIMED.with(|t| t.replace(next.map(|p| (p, now)))) {
        let i = place as usize;
        if i < STAGES {
            STAGE_US[i].fetch_add(now.duration_since(since).as_micros() as u64, Ordering::Relaxed);
        }
    }
}

/// The words of a stage in [`report`].
fn stage_words(i: usize) -> &'static str {
    [
        "the submission lock",
        "plan_card_order",
        "late_blocked",
        "sweep",
        "make_waiting",
        "the write-watch asking",
        "steps",
        "preludes",
        "flushes",
        "snapshots",
        "pieces_send",
        "texture_send",
        "small_send",
        "card_before",
        "execute and signal",
        "after the send",
        "waited-for submission",
    ][i]
}

/// With `LARP_CARD_TIMES`: an INFO line of the CPU time the submissions
/// took per frame, by stage, the heaviest first.
pub(crate) fn report(frames: f64) {
    if !crate::cardzones::times() || frames <= 0.0 {
        return;
    }
    let us: [u64; STAGES] = std::array::from_fn(|i| STAGE_US[i].swap(0, Ordering::Relaxed));
    let count = TIMED_SUBMISSIONS.swap(0, Ordering::Relaxed);
    let total: u64 = us.iter().sum();
    let mut order: Vec<usize> = (0..STAGES).collect();
    order.sort_by_key(|&i| std::cmp::Reverse(us[i]));
    let parts: Vec<String> = order
        .iter()
        .filter(|&&i| us[i] > 0)
        .map(|&i| format!("{} {:.2}", stage_words(i), us[i] as f64 / 1e3 / frames))
        .collect();
    tracing::info!(
        "the submissions' CPU time by stage (LARP_CARD_TIMES), ms per frame over {frames:.0} frames: {:.2} in all, \
         {:.1} submissions a frame; {}",
        total as f64 / 1e3 / frames,
        count as f64 / frames,
        parts.join(", ")
    );
    // Textures the compaction moved since the last line (`crate::mips::compacted`).
    static MOVED: AtomicU64 = AtomicU64::new(0);
    let now_moved = crate::mips::compacted()[0];
    let moved = now_moved.saturating_sub(MOVED.swap(now_moved, Ordering::Relaxed)) as f64 / frames;
    let t: [f64; TEXTURE_PARTS] =
        std::array::from_fn(|i| TEXTURE_US[i].swap(0, Ordering::Relaxed) as f64 / 1e3 / frames);
    tracing::info!(
        "texture_send by part (LARP_CARD_TIMES), ms per frame: the mip handles' copies {:.2} (of it the store's \
         look and the heaps' compaction {:.2}, {:.1} textures moved a frame; the sends ahead {:.2}, recording {:.2} (working out its commands {:.2} with {:.1} host textures made, its close and execute {:.2}, {:.0} copies a frame, {:.0} of them card copies, {:.0} recorded ahead), \
         letting go {:.2}, slots made again {:.2}), the texture events' drain {:.2} ({:.1} host textures \
         made, {:.0} copies a frame; {:.0} slots kept on released textures, {:.2} ms; {:.0} slots mirrored, {:.2} \
         ms, aside, waited for {:.2} ms), slots made again that were due {:.2}, slots of released textures made null {:.2}",
        t[TEXTURE_MIPS],
        t[TEXTURE_LOOK],
        moved,
        t[TEXTURE_MIPS_AHEAD],
        t[TEXTURE_MIPS_RECORD],
        t[TEXTURE_MIPS_PLAN],
        MIPS_MADE.swap(0, Ordering::Relaxed) as f64 / frames,
        t[TEXTURE_MIPS_EXECUTE],
        MIPS_COPIES.swap(0, Ordering::Relaxed) as f64 / frames,
        MIPS_CARD_COPIES.swap(0, Ordering::Relaxed) as f64 / frames,
        MIPS_AHEAD_COPIES.swap(0, Ordering::Relaxed) as f64 / frames,
        t[TEXTURE_MIPS_DROP],
        t[TEXTURE_MIPS_REMAKE],
        t[TEXTURE_DRAIN],
        DRAIN_MADE.swap(0, Ordering::Relaxed) as f64 / frames,
        DRAIN_COPIES.swap(0, Ordering::Relaxed) as f64 / frames,
        DRAIN_LINGER[0].swap(0, Ordering::Relaxed) as f64 / frames,
        DRAIN_LINGER[1].swap(0, Ordering::Relaxed) as f64 / 1e3 / frames,
        DRAIN_MIRRORS[0].swap(0, Ordering::Relaxed) as f64 / frames,
        DRAIN_MIRRORS[1].swap(0, Ordering::Relaxed) as f64 / 1e3 / frames,
        DRAIN_MIRRORS_WAITED.swap(0, Ordering::Relaxed) as f64 / 1e3 / frames,
        t[TEXTURE_DUE],
        t[TEXTURE_LINGERED]
    );
    let p: [f64; PRESENT_PARTS] =
        std::array::from_fn(|i| PRESENT_US[i].swap(0, Ordering::Relaxed) as f64 / 1e3 / frames);
    let [calls, close] = PRESENT_CALLS.each_ref().map(|c| c.swap(0, Ordering::Relaxed) as f64);
    tracing::info!(
        "the title's present by part (LARP_CARD_TIMES), ms per frame: what queues held, run {:.2}; the host's \
         present {:.2}, of it in the swap chain's Present calls {:.2} and waiting for frame generation's lock \
         {:.2}; the frame pacer's own Present calls {:.2}; frame generation's Presents {:.2} a frame, {:.1} % of \
         them under 4 ms after the one before",
        p[PRESENT_RELEASE],
        p[PRESENT_HOST],
        p[PRESENT_SWAP],
        p[PRESENT_LOCK],
        p[PRESENT_PACER],
        calls / frames,
        if calls > 0.0 { 100.0 * close / calls } else { 0.0 }
    );
}

fn of(place: Place) -> Zone {
    use larp_tracy::location as at;
    if !larp_tracy::connected() {
        return Zone::off();
    }
    Zone::at(match place {
        Place::Lock => at!("submit: the submission lock"),
        Place::Plan => at!("submit: plan_card_order"),
        Place::Blocked => at!("submit: late_blocked"),
        Place::Sweep => at!("submit: sweep"),
        Place::Begin => at!("submit: make_waiting"),
        Place::AskOnce => at!("submit: the write-watch asking"),
        Place::Steps => at!("submit: steps (copies, refreshes, fills)"),
        Place::Preludes => at!("submit: preludes"),
        Place::Flush => at!("submit: flushes"),
        Place::Snapshots => at!("submit: snapshots"),
        Place::PiecesSend => at!("submit: pieces_send"),
        Place::TextureSend => at!("submit: texture_send"),
        Place::SmallSend => at!("submit: small_send"),
        Place::CardBefore => at!("submit: card_before"),
        Place::Execute => at!("submit: execute and signal"),
        Place::After => at!("submit: after the send"),
        Place::Sync => at!("submit: waited-for submission"),
        Place::Queue => at!("the title's ExecuteCommandLists"),
        Place::Join => at!("execute_late: join the line"),
        Place::Most => at!("execute_late: the wait under 256 lists"),
        Place::Land => at!("land: lists reset"),
        Place::Release => at!("release_held"),
        Place::Present => at!("the title's present"),
        Place::Signal => at!("the title's queue Signal"),
        Place::Wait => at!("the title's queue Wait"),
        Place::FrameWait => at!("frame event wait"),
    })
}

/// A place's zone and the stage it interrupts, until the guard goes.
#[must_use]
pub(crate) struct Opened {
    zone: Option<Zone>,
    outer: Option<Zone>,
    /// A submission's, whose stages are timed ([`time_to`]).
    timed: bool,
}

/// In `place` until the guard goes.
pub(crate) fn enter(place: Place) -> Opened {
    if !larp_tracy::ON {
        return Opened { zone: None, outer: None, timed: false };
    }
    let zone = of(place);
    let outer = STAGE.with(|s| s.take());
    Opened { zone: Some(zone), outer, timed: false }
}

/// `Host::submit` until the guard goes: its first stage is the lock.
pub(crate) fn submission() -> Opened {
    if crate::cardzones::times() {
        TIMED_SUBMISSIONS.fetch_add(1, Ordering::Relaxed);
        time_to(Some(Place::Lock));
    }
    if !larp_tracy::ON {
        return Opened { zone: None, outer: None, timed: true };
    }
    let zone = larp_tracy::zone!("submission");
    let outer = STAGE.with(|s| s.replace(Some(of(Place::Lock))));
    Opened { zone: Some(zone), outer, timed: true }
}

impl Drop for Opened {
    fn drop(&mut self) {
        if self.timed {
            time_to(None);
        }
        if !larp_tracy::ON {
            return;
        }
        // Its last stage, then itself, then the stage it interrupted
        // goes on: zones end in the order they began.
        drop(STAGE.with(|s| s.take()));
        drop(self.zone.take());
        let outer = self.outer.take();
        STAGE.with(|s| *s.borrow_mut() = outer);
    }
}

/// The next stage of a submission (or the next part of a place).
pub(crate) fn to(place: Place) {
    if (place as usize) < STAGES && TIMED.with(|t| t.get().is_some()) {
        time_to(Some(place));
    }
    if !larp_tracy::ON {
        return;
    }
    drop(STAGE.with(|s| s.take()));
    let next = of(place);
    STAGE.with(|s| *s.borrow_mut() = Some(next));
}

/// A wait or host call, a zone until it goes.
pub(crate) fn within(kind: Kind) -> Zone {
    use larp_tracy::location as at;
    if !larp_tracy::connected() {
        return Zone::off();
    }
    Zone::at(match kind {
        Kind::Landings => at!("wait: landings or the card"),
        Kind::Lock => at!("wait: the submission lock"),
        Kind::Host => at!("host call"),
    })
}

/// `f`, a host call of the layer's own ([`Kind::Host`]).
pub(crate) fn host<R>(f: impl FnOnce() -> R) -> R {
    let _host = within(Kind::Host);
    f()
}

#[cfg(test)]
mod tests {
    use super::close_present;
    use std::time::{Duration, Instant};

    #[test]
    fn presents_under_4_ms_apart_are_close() {
        let t = Instant::now();
        assert!(close_present(t, t));
        assert!(close_present(t, t + Duration::from_micros(3_999)));
        assert!(!close_present(t, t + Duration::from_millis(4)));
        assert!(!close_present(t, t + Duration::from_millis(17)));
        // Out of order (two threads): not counted as apart.
        assert!(close_present(t + Duration::from_millis(5), t));
    }
}
