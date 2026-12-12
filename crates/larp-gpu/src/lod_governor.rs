//! Closed-loop frame-time governor for the world LOD scale (`object_detail_distance`).
//!
//! When the user sets an `object_detail_distance` ceiling (e.g. `0.75` on a 6 GB
//! laptop GPU) and `LARP_LOD_GOVERNOR` is enabled (the default), this module
//! observes 16-frame windows of 3D world title presents (`draws >= 500`, F10
//! menu closed), smooths the window mean with an exponential moving average, and
//! adapts the effective world LOD scale within `[floor, ceiling]`:
//! - Deadband `45.0..=51.0 ms` (~39-44 fps with 2x frame generation): holds steady.
//! - Above `51.0 ms`: steps down by `0.04` per 16-frame window toward `0.45`
//!   (or `ceiling` if the user configured a lower ceiling).
//! - Below `45.0 ms` for `3` consecutive 16-frame windows (48 world frames):
//!   steps back up by `0.02` toward `ceiling`.
//!
//! Menu, loading, and video frames (`draws < 500`) or frames while the F10
//! overlay is open are ignored so calibration is never skewed by non-world
//! intervals, and the first world interval after an interruption is skipped so
//! pause duration never leaks into the window mean. The title's per-frame
//! settings hook reads [`effective_for_hold`] via lock-free atomics and writes
//! `LodScale.scale` (`+0x0A15_E200`, read directly by the per-frame world LOD
//! divider), intentionally leaving `LodScale.metres` (`+0x06B5_20B0`, set during
//! `applying()`) anchored at the user's `object_detail_distance` cull radius so
//! intermediate LOD draw density drops without shrinking outer building/wall
//! streaming distance. When frame generation is off (`asked_count() == 0`), the
//! deadband shifts to `29.0..=33.0 ms` (~30-34.5 native fps).

use std::sync::Mutex;
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, Ordering};
use std::time::{Duration, Instant};

/// Canonical 3D world draw threshold (`LARP_CAPTURE_WORLD` uses the same 500-draw
/// boundary between menus/loading and 3D world frames).
pub const MIN_WORLD_DRAWS: u64 = 500;
/// World frames per evaluation window.
pub const WINDOW_FRAMES: u32 = 16;
/// EMA smoothing factor across 16-frame window means.
const EMA_ALPHA: f32 = 0.25;
/// Per-frame clamp bounds (ms) so a single pause/alt-tab hitch cannot skew an
/// entire 16-frame window.
const CLAMP_MIN_MS: f32 = 8.0;
const CLAMP_MAX_MS: f32 = 120.0;
/// Upper edge of the deadband with frame generation active (ms): ~19.6 title fps (~39.2 shown 2x FG fps).
pub const HIGH_MS: f32 = 51.0;
/// Lower edge of the deadband with frame generation active (ms): ~22.2 title fps (~44.4 shown 2x FG fps).
pub const LOW_MS: f32 = 45.0;
/// Deadband bounds when frame generation is off (~30.3-34.5 native title fps).
pub const HIGH_NO_FG_MS: f32 = 33.0;
pub const LOW_NO_FG_MS: f32 = 29.0;
/// Fast downward step when `ema_ms > HIGH_MS`.
pub const STEP_DOWN: f32 = 0.04;
/// Gentle upward step after [`CALM_WINDOWS_FOR_UP`] consecutive windows `< LOW_MS`.
pub const STEP_UP: f32 = 0.02;
/// Consecutive calm 16-frame windows required before stepping up.
pub const CALM_WINDOWS_FOR_UP: u32 = 3;
/// Default lower bound on world LOD scale (within the title's `[0.25, 4.0]` range,
/// avoiding overly aggressive `< 0.45` culling).
pub const DEFAULT_FLOOR: f32 = 0.45;
/// Periodic adherence log cadence in play.
const LOG_EVERY: Duration = Duration::from_secs(5);

/// Pure, deterministic LOD governor state machine (unit-tested directly without
/// a D3D12 device or global state).
#[derive(Debug, Clone)]
pub struct Governor {
    ceiling_bits: u32,
    effective_bits: u32,
    window_sum_ms: f32,
    window_draws: u64,
    window_count: u32,
    ema_ms: Option<f32>,
    calm_windows: u32,
    mean_draws: u32,
    steps_down: u64,
    steps_up: u64,
    interrupted: bool,
    last_logged: Option<Instant>,
}

impl Default for Governor {
    fn default() -> Self {
        Self::new()
    }
}

impl Governor {
    pub const fn new() -> Self {
        Self {
            ceiling_bits: 0,
            effective_bits: 0,
            window_sum_ms: 0.0,
            window_draws: 0,
            window_count: 0,
            ema_ms: None,
            calm_windows: 0,
            mean_draws: 0,
            steps_down: 0,
            steps_up: 0,
            interrupted: false,
            last_logged: None,
        }
    }

    fn clear_window(&mut self) {
        self.window_sum_ms = 0.0;
        self.window_draws = 0;
        self.window_count = 0;
        self.calm_windows = 0;
    }

    fn sanitize_bits(bits: u32) -> u32 {
        if bits == 0 {
            0
        } else {
            let v = f32::from_bits(bits);
            if v.is_finite() && v > 0.0 { bits } else { 0 }
        }
    }

    /// Updates the user's configured `object_detail_distance` ceiling (`0` =
    /// unset / title default). Idempotent when called from unrelated settings
    /// applies with the same ceiling.
    pub fn set_ceiling_bits(&mut self, bits: u32) -> bool {
        let valid = Self::sanitize_bits(bits);
        if valid == self.ceiling_bits {
            return false;
        }
        self.ceiling_bits = valid;
        self.effective_bits = valid;
        self.ema_ms = None;
        self.interrupted = false;
        self.clear_window();
        true
    }

    /// Reasserts the user's explicit F10 choice even if it round-tripped back
    /// to the previous ceiling before `hand_over` drained the queue.
    pub fn reassert_ceiling_bits(&mut self, bits: u32) {
        let valid = Self::sanitize_bits(bits);
        self.ceiling_bits = valid;
        self.effective_bits = valid;
        self.ema_ms = None;
        self.interrupted = false;
        self.clear_window();
    }

    pub fn effective_bits(&self) -> u32 {
        self.effective_bits
    }

    pub fn ceiling_bits(&self) -> u32 {
        self.ceiling_bits
    }

    pub fn ema_ms(&self) -> Option<f32> {
        self.ema_ms
    }

    pub fn steps(&self) -> (u64, u64) {
        (self.steps_down, self.steps_up)
    }

    /// Observes one presented title frame (`frame_us` microseconds since the
    /// previous title present, `draws` draw calls in that frame). Returns
    /// `Some(new_scale)` when a 16-frame window moved the effective LOD scale.
    pub fn observe_frame(
        &mut self,
        enabled: bool,
        menu_open: bool,
        frame_us: u32,
        draws: u64,
    ) -> Option<f32> {
        self.observe_frame_band(enabled, menu_open, frame_us, draws, LOW_MS, HIGH_MS)
    }

    pub fn observe_frame_band(
        &mut self,
        enabled: bool,
        menu_open: bool,
        frame_us: u32,
        draws: u64,
        low_ms: f32,
        high_ms: f32,
    ) -> Option<f32> {
        if self.ceiling_bits == 0 {
            return None;
        }
        if !enabled {
            self.effective_bits = self.ceiling_bits;
            self.interrupted = false;
            self.clear_window();
            return None;
        }
        if menu_open || draws < MIN_WORLD_DRAWS || frame_us == 0 {
            if draws < MIN_WORLD_DRAWS {
                self.clear_window();
            }
            if menu_open || draws < MIN_WORLD_DRAWS {
                self.interrupted = true;
            }
            return None;
        }
        if self.interrupted {
            // Skip the single post-pause / post-loading transition interval.
            self.interrupted = false;
            return None;
        }
        let ms = (frame_us as f32 / 1_000.0).clamp(CLAMP_MIN_MS, CLAMP_MAX_MS);
        self.window_sum_ms += ms;
        self.window_draws += draws;
        self.window_count += 1;
        if self.window_count < WINDOW_FRAMES {
            return None;
        }
        let mean_ms = self.window_sum_ms / WINDOW_FRAMES as f32;
        self.mean_draws = (self.window_draws / u64::from(WINDOW_FRAMES)).min(u64::from(u32::MAX)) as u32;
        self.window_sum_ms = 0.0;
        self.window_draws = 0;
        self.window_count = 0;

        let ema = match self.ema_ms {
            Some(prev) => prev + EMA_ALPHA * (mean_ms - prev),
            None => mean_ms,
        };
        self.ema_ms = Some(ema);

        let ceiling = f32::from_bits(self.ceiling_bits);
        let floor = DEFAULT_FLOOR.min(ceiling);
        let current = f32::from_bits(self.effective_bits).clamp(floor, ceiling);

        if ema > high_ms {
            self.calm_windows = 0;
            let next = round_hundredths(current - STEP_DOWN).clamp(floor, ceiling);
            if (next - current).abs() > 1e-4 {
                self.effective_bits = next.to_bits();
                self.steps_down += 1;
                return Some(next);
            }
        } else if ema < low_ms {
            self.calm_windows += 1;
            if self.calm_windows >= CALM_WINDOWS_FOR_UP {
                self.calm_windows = 0;
                let next = round_hundredths(current + STEP_UP).clamp(floor, ceiling);
                if (next - current).abs() > 1e-4 {
                    self.effective_bits = next.to_bits();
                    self.steps_up += 1;
                    return Some(next);
                }
            }
        } else {
            self.calm_windows = 0;
        }
        None
    }
}

#[inline]
fn round_hundredths(v: f32) -> f32 {
    (v * 100.0).round() / 100.0
}

static CEILING_BITS: AtomicU32 = AtomicU32::new(0);
static EFFECTIVE_BITS: AtomicU32 = AtomicU32::new(0);
static LAST_WRITTEN_BITS: AtomicU32 = AtomicU32::new(0);
static CLOBBERS: AtomicU64 = AtomicU64::new(0);
static MENU_OPEN: AtomicBool = AtomicBool::new(false);
static STATE: Mutex<Governor> = Mutex::new(Governor::new());

/// Synchronizes the configured `object_detail_distance` ceiling (`0` = unset).
pub fn set_ceiling_bits(bits: u32) {
    let mut g = STATE.lock().unwrap_or_else(|e| e.into_inner());
    let changed = g.set_ceiling_bits(bits);
    EFFECTIVE_BITS.store(g.effective_bits(), Ordering::Release);
    CEILING_BITS.store(g.ceiling_bits(), Ordering::Release);
    if changed {
        LAST_WRITTEN_BITS.store(g.ceiling_bits(), Ordering::Relaxed);
    }
}

/// Reasserts the user's live F10 choice (including same-ceiling round-trips).
pub fn reassert_ceiling_bits(bits: u32) {
    let mut g = STATE.lock().unwrap_or_else(|e| e.into_inner());
    g.reassert_ceiling_bits(bits);
    EFFECTIVE_BITS.store(g.effective_bits(), Ordering::Release);
    CEILING_BITS.store(g.ceiling_bits(), Ordering::Release);
    LAST_WRITTEN_BITS.store(g.ceiling_bits(), Ordering::Relaxed);
}

/// Notifies the governor whether the F10 settings overlay is open.
pub fn set_menu_open(open: bool) {
    MENU_OPEN.store(open, Ordering::Relaxed);
}

/// Lock-free effective `f32` bits for `larp_hle::settings::lod_scale_once`.
/// Falls back to `asked_bits` whenever nothing is configured, `asked_bits` was
/// written directly in a unit test without [`set_ceiling_bits`], or
/// `LARP_LOD_GOVERNOR` is disabled.
#[inline]
pub fn effective_for_hold(asked_bits: u32) -> u32 {
    if asked_bits == 0 || CEILING_BITS.load(Ordering::Acquire) != asked_bits {
        return asked_bits;
    }
    if !crate::perf_flags::lod_governor() {
        return asked_bits;
    }
    let eff = EFFECTIVE_BITS.load(Ordering::Acquire);
    if eff == 0 {
        asked_bits
    } else {
        let asked = f32::from_bits(asked_bits);
        let eff_f = f32::from_bits(eff);
        if eff_f.is_finite() && asked.is_finite() && eff_f > asked {
            asked_bits
        } else {
            eff
        }
    }
}

/// Last `f32` bits written to `LOD_SCALE_AT` by `lod_scale_once`, used to
/// distinguish a governor step from a title overwrite (`1.0` / `0.0`).
#[inline]
pub fn last_written_bits() -> u32 {
    LAST_WRITTEN_BITS.load(Ordering::Relaxed)
}

#[inline]
pub fn note_written(bits: u32) {
    LAST_WRITTEN_BITS.store(bits, Ordering::Relaxed);
}

#[inline]
pub fn note_clobber() {
    CLOBBERS.fetch_add(1, Ordering::Relaxed);
}

#[inline]
pub fn clobbers() -> u64 {
    CLOBBERS.load(Ordering::Relaxed)
}

#[doc(hidden)]
pub fn feed_frame_for_test(frame_us: u32, draws: u64) {
    let mut g = STATE.lock().unwrap_or_else(|e| e.into_inner());
    let _ = g.observe_frame(true, MENU_OPEN.load(Ordering::Relaxed), frame_us, draws);
    EFFECTIVE_BITS.store(g.effective_bits(), Ordering::Release);
}

/// Called once per presented title frame from `host::Meter::frame_at`.
/// Fast-paths out with a single atomic load when no `object_detail_distance`
/// ceiling is configured.
pub(crate) fn on_frame(now: Instant, frame_us: u32, draws: u64) {
    if CEILING_BITS.load(Ordering::Relaxed) == 0 {
        return;
    }
    let enabled = crate::perf_flags::lod_governor();
    let menu_open = MENU_OPEN.load(Ordering::Relaxed);
    let (low_ms, high_ms) = if crate::dlssfg::asked_count() > 0 {
        (LOW_MS, HIGH_MS)
    } else {
        (LOW_NO_FG_MS, HIGH_NO_FG_MS)
    };
    let mut g = STATE.lock().unwrap_or_else(|e| e.into_inner());
    let _ = g.observe_frame_band(enabled, menu_open, frame_us, draws, low_ms, high_ms);
    EFFECTIVE_BITS.store(g.effective_bits(), Ordering::Release);
    if !enabled {
        return;
    }
    let Some(ema) = g.ema_ms() else { return };
    let due = g
        .last_logged
        .is_none_or(|at| now.saturating_duration_since(at) >= LOG_EVERY);
    if due {
        g.last_logged = Some(now);
        let scale = f32::from_bits(g.effective_bits());
        let ceiling = f32::from_bits(g.ceiling_bits());
        let (steps_down, steps_up) = g.steps();
        let clobbers = CLOBBERS.load(Ordering::Relaxed);
        let mean_draws = g.mean_draws;
        drop(g);
        tracing::info!(
            scale = format_args!("{scale:.2}"),
            ceiling = format_args!("{ceiling:.2}"),
            ema_ms = format_args!("{ema:.1}"),
            steps_down,
            steps_up,
            clobbers,
            draws = mean_draws,
            "lod_governor"
        );
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn feed_window(g: &mut Governor, enabled: bool, menu_open: bool, ms: f32, draws: u64) -> Option<f32> {
        let us = (ms * 1_000.0) as u32;
        let mut out = None;
        for _ in 0..WINDOW_FRAMES {
            out = g.observe_frame(enabled, menu_open, us, draws).or(out);
        }
        out
    }

    #[test]
    fn menus_low_draws_and_f10_overlay_are_ignored() {
        let mut g = Governor::new();
        g.set_ceiling_bits(0.75_f32.to_bits());
        // Low-draw frames (menus, loading screens, videos) never move scale or seed EMA.
        assert_eq!(feed_window(&mut g, true, false, 90.0, MIN_WORLD_DRAWS - 1), None);
        assert_eq!(g.ema_ms(), None);
        assert_eq!(f32::from_bits(g.effective_bits()), 0.75);

        // High-draw frames while F10 menu is open are also ignored.
        assert_eq!(feed_window(&mut g, true, true, 90.0, 6_000), None);
        assert_eq!(g.ema_ms(), None);
        assert_eq!(f32::from_bits(g.effective_bits()), 0.75);
    }

    #[test]
    fn deadband_holds_steady_without_oscillation() {
        let mut g = Governor::new();
        g.set_ceiling_bits(0.75_f32.to_bits());
        for ms in [45.0_f32, 48.0, 51.0, 46.5, 50.5] {
            assert_eq!(feed_window(&mut g, true, false, ms, 5_500), None);
        }
        assert_eq!(f32::from_bits(g.effective_bits()), 0.75);
        assert_eq!(g.steps(), (0, 0));
    }

    #[test]
    fn sustained_heavy_frames_ramp_down_to_floor_and_calm_recovers_with_hysteresis() {
        let mut g = Governor::new();
        g.set_ceiling_bits(0.75_f32.to_bits());

        // Sustained 62 ms world frames (~16 title fps) step down 0.04 per window down to 0.45.
        for _ in 0..12 {
            feed_window(&mut g, true, false, 62.0, 8_200);
        }
        assert_eq!(f32::from_bits(g.effective_bits()), DEFAULT_FLOOR);
        assert!(g.steps().0 >= 8);

        // Once calm (34 ms world frames), EMA decays below 45 ms, and scale steps up only
        // every 3 consecutive calm windows (+0.02 each), never exceeding the 0.75 ceiling.
        let mut ups = 0u32;
        for _ in 0..60 {
            if let Some(next) = feed_window(&mut g, true, false, 34.0, 4_200) {
                ups += 1;
                assert!(next <= 0.75 + 1e-5);
            }
        }
        assert!(ups > 0);
        assert_eq!(f32::from_bits(g.effective_bits()), 0.75);
    }

    #[test]
    fn disabled_governor_or_lower_user_ceiling_never_exceeds_user_choice() {
        let mut g = Governor::new();
        g.set_ceiling_bits(0.75_f32.to_bits());
        assert_eq!(feed_window(&mut g, true, false, 65.0, 7_000), Some(0.71));
        // Turning `enabled = false` (`LARP_LOD_GOVERNOR=0`) immediately restores the ceiling.
        assert_eq!(g.observe_frame(false, false, 65_000, 7_000), None);
        assert_eq!(f32::from_bits(g.effective_bits()), 0.75);

        // If user explicitly chooses `0.25` (< DEFAULT_FLOOR 0.45), floor clamps to 0.25.
        g.set_ceiling_bits(0.25_f32.to_bits());
        assert_eq!(f32::from_bits(g.effective_bits()), 0.25);
        assert_eq!(feed_window(&mut g, true, false, 70.0, 7_000), None);
        assert_eq!(f32::from_bits(g.effective_bits()), 0.25);
    }

    #[test]
    fn menu_and_loading_transitions_drop_first_resume_interval_and_reassert_resets() {
        let mut g = Governor::new();
        g.set_ceiling_bits(0.75_f32.to_bits());
        // 15 calm 46 ms world frames before a loading screen (`draws < 500`):
        for _ in 0..(WINDOW_FRAMES - 1) {
            assert_eq!(g.observe_frame(true, false, 46_000, 6_000), None);
        }
        // Loading screen clears partial window; multi-second resume interval (500 ms) is dropped!
        assert_eq!(g.observe_frame(true, false, 50_000, 120), None);
        assert_eq!(g.observe_frame(true, false, 500_000, 6_000), None);
        assert_eq!(feed_window(&mut g, true, false, 48.0, 6_000), None);
        assert_eq!(f32::from_bits(g.effective_bits()), 0.75);

        // Step down to 0.71, then reassert the same 0.75 ceiling (F10 0.75 -> 0.5 -> 0.75 round-trip):
        assert_eq!(feed_window(&mut g, true, false, 65.0, 7_000), Some(0.71));
        g.reassert_ceiling_bits(0.75_f32.to_bits());
        assert_eq!(f32::from_bits(g.effective_bits()), 0.75);
    }
}
