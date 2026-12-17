//! Calm frames: frames with time to spare, used for memory upkeep ahead of
//! need. (Draft.)
//!
//! The layer sheds the card's memory mostly once the use is past its target
//! (`crate::cardmem`), and that lands in heavy scenes: kept mips dropped,
//! compaction copies and streaming pressure then compete with the frame, and
//! as the use creeps up over a long session it happens more and more often.
//!
//! Here a frame is calm when the recent frames came well under the run's
//! usual interval or draw count (standing still, indoors, a quiet street) and
//! none of them was a spike. On calm frames the layer does upkeep it would
//! otherwise leave until it must:
//! - the textures' heaps are compacted below the target too, so heaps that
//!   empty go back to the system (`crate::mips` `sparse_heaps`);
//! - from the run's own baseline use plus a fifth ([`soft_start`]) the
//!   oldest kept mips are dropped, a little each frame (`crate::mips`
//!   `calm_shed`). The baseline is the card's use about a minute into the
//!   world: after [`BASELINE_FRAMES`] frames of the world ([`WORLD_DRAWS`]
//!   draws or more; menus and loading screens draw a handful). It is taken
//!   once a run. Before it is taken, the zone starts twice the heaps'
//!   reserve below the target.
//!
//! Only kept textures (none of a handle's shown ones) are dropped, least
//! recently kept first; compaction moves shown textures, it does not drop
//! them. Past the target (the last ~1/32 of the budget) the layer sheds as
//! before, calm or not: this is in addition to that.
//!
//! On busy frames the preventive compaction slices below the target wait for
//! a calm one; past the target the layer sheds as before, calm or not.
//!
//! `LARP_CALM_CLEANUP=0` turns all of it off (the layer then behaves as
//! without this module). Counted, and said every 30 s with the card memory
//! summary: the share of calm frames, the kept bytes shed on them and the
//! calm compaction passes.

use std::sync::atomic::{AtomicBool, AtomicU64, Ordering::Relaxed};
use std::sync::{Mutex, OnceLock};

/// Whether calm-frame upkeep runs (`LARP_CALM_CLEANUP`, read once). On by
/// default in this build.
pub(crate) fn enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let on = !matches!(std::env::var("LARP_CALM_CLEANUP").as_deref().map(str::trim), Ok("0" | "off" | "false"));
        tracing::info!(on, "calm cleanup: memory upkeep on calm frames (LARP_CALM_CLEANUP=0 turns it off)");
        on
    })
}

/// Running averages of the presented frames.
#[derive(Clone, Copy, Debug)]
struct Rates {
    /// Frame interval, microseconds: over ~20 s and over ~0.5 s.
    long_dt: f64,
    short_dt: f64,
    /// Draws per frame: over ~20 s and over ~0.5 s.
    long_draws: f64,
    short_draws: f64,
    /// Frames seen, frames of the world ([`WORLD_DRAWS`]), and frames since
    /// the last spike.
    frames: u64,
    world_frames: u64,
    since_spike: u64,
}

impl Rates {
    const NEW: Self =
        Self { long_dt: 0.0, short_dt: 0.0, long_draws: 0.0, short_draws: 0.0, frames: 0, world_frames: 0, since_spike: 0 };

    /// Takes in one presented frame: its interval and its draws.
    fn note(&mut self, dt_us: f64, draws: f64) {
        self.frames += 1;
        if draws >= WORLD_DRAWS {
            self.world_frames += 1;
        }
        if self.frames == 1 {
            (self.long_dt, self.short_dt, self.long_draws, self.short_draws) = (dt_us, dt_us, draws, draws);
            return;
        }
        if dt_us > SPIKE * self.long_dt {
            self.since_spike = 0;
        } else {
            self.since_spike += 1;
        }
        self.long_dt += (dt_us - self.long_dt) * LONG;
        self.short_dt += (dt_us - self.short_dt) * SHORT;
        self.long_draws += (draws - self.long_draws) * LONG;
        self.short_draws += (draws - self.short_draws) * SHORT;
    }

    /// Whether the frames now are calm: past the warm-up, no spike lately,
    /// and either faster or lighter than usual by a clear margin.
    fn calm(&self) -> bool {
        self.frames >= WARMUP
            && self.since_spike >= QUIET_FRAMES
            && (self.short_dt <= CALM_DT * self.long_dt || self.short_draws <= CALM_DRAWS * self.long_draws)
    }
}

/// Weights of the long (~20 s at 60 fps) and short (~0.5 s) averages.
const LONG: f64 = 1.0 / 1200.0;
const SHORT: f64 = 1.0 / 30.0;
/// Frames before any frame is judged calm (~10 s at 60 fps).
const WARMUP: u64 = 600;
/// A frame this much over the long interval is a spike; this many frames
/// without one before a frame is calm (~1 s at 60 fps).
const SPIKE: f64 = 1.5;
const QUIET_FRAMES: u64 = 60;
/// Calm: the short interval at most this share of the long one, or the short
/// draw count at most this share of the long one.
const CALM_DT: f64 = 0.85;
const CALM_DRAWS: f64 = 0.6;

/// Frames of the world before the baseline use is taken (~1 min at 60 fps,
/// past the world's first load), and the draws a frame of the world has at
/// least (a menu or loading screen draws a handful; the world thousands).
const BASELINE_FRAMES: u64 = 3_600;
const WORLD_DRAWS: f64 = 1_000.0;

static RATES: Mutex<Rates> = Mutex::new(Rates::NEW);
/// The card's use at [`BASELINE_FRAMES`], bytes; 0 before.
static BASELINE: AtomicU64 = AtomicU64::new(0);
static CALM: AtomicBool = AtomicBool::new(false);

/// Frames seen and calm frames, kept bytes shed and calm compaction passes,
/// since the last summary line ([`take`]).
static FRAMES: AtomicU64 = AtomicU64::new(0);
static CALM_FRAMES: AtomicU64 = AtomicU64::new(0);
static SHED: AtomicU64 = AtomicU64::new(0);
static PASSES: AtomicU64 = AtomicU64::new(0);

/// A presented frame (`crate::host`, once a frame on the present path):
/// its interval and draws. Whether it is calm.
pub(crate) fn note_frame(dt_us: u32, draws: u64) -> bool {
    if !enabled() {
        return false;
    }
    let (calm, world_frames, was) = {
        let mut r = RATES.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
        let was = r.world_frames;
        r.note(f64::from(dt_us), draws as f64);
        (r.calm(), r.world_frames, was)
    };
    if world_frames == BASELINE_FRAMES
        && was < BASELINE_FRAMES
        && let Some(f) = crate::cardmem::figures()
        && f.budget != 0
    {
        BASELINE.store(f.used, Relaxed);
        tracing::info!(
            baseline_mb = f.used >> 20,
            soft_start_mb = soft_start(f) >> 20,
            target_mb = f.target() >> 20,
            "calm cleanup: baseline taken; calm frames shed kept mips from the soft start up"
        );
    }
    CALM.store(calm, Relaxed);
    FRAMES.fetch_add(1, Relaxed);
    if calm {
        CALM_FRAMES.fetch_add(1, Relaxed);
    }
    calm
}

/// How the last presented frame was judged, for the upkeep below the target.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Gate {
    /// Calm-frame upkeep is off: the layer's own rules alone.
    Off,
    Calm,
    Busy,
}

pub(crate) fn gate() -> Gate {
    if !enabled() {
        Gate::Off
    } else if CALM.load(Relaxed) {
        Gate::Calm
    } else {
        Gate::Busy
    }
}

/// Where the soft zone starts: kept mips are shed on calm frames from this
/// use up ([`soft_start_for`] with the run's baseline).
pub(crate) fn soft_start(f: crate::cardmem::Figures) -> u64 {
    soft_start_for(f, BASELINE.load(Relaxed))
}

/// The baseline use plus a fifth, at least 256 MiB below the target; with
/// no baseline yet, twice the heaps' free reserve (at least 1 GiB) below it.
fn soft_start_for(f: crate::cardmem::Figures, baseline: u64) -> u64 {
    let top = f.target().saturating_sub(256 << 20);
    if baseline == 0 {
        return f.target().saturating_sub((2 * f.reserve()).max(1 << 30));
    }
    baseline.saturating_add(baseline / 5).min(top)
}

pub(crate) fn add_shed(bytes: u64) {
    SHED.fetch_add(bytes, Relaxed);
}

pub(crate) fn add_pass() {
    PASSES.fetch_add(1, Relaxed);
}

/// Says the counts since the last call (`crate::cardmem`'s summary) and
/// starts them again.
pub(crate) fn line() {
    if !enabled() {
        return;
    }
    let frames = FRAMES.swap(0, Relaxed);
    let calm = CALM_FRAMES.swap(0, Relaxed);
    let shed = SHED.swap(0, Relaxed);
    let passes = PASSES.swap(0, Relaxed);
    let pct = if frames == 0 { 0 } else { calm * 100 / frames };
    tracing::info!(calm_pct = pct, frames, shed_mb = shed >> 20, compaction_passes = passes, "calm cleanup");
}

#[cfg(test)]
mod tests {
    use super::*;

    fn run(r: &mut Rates, frames: u64, dt_us: f64, draws: f64) {
        for _ in 0..frames {
            r.note(dt_us, draws);
        }
    }

    #[test]
    fn steady_frames_are_not_calm() {
        let mut r = Rates::NEW;
        run(&mut r, 5_000, 16_000.0, 5_000.0);
        assert!(!r.calm());
    }

    #[test]
    fn lighter_or_faster_frames_are_calm_after_warmup() {
        let mut r = Rates::NEW;
        run(&mut r, 2_000, 30_000.0, 8_000.0);
        run(&mut r, 120, 30_000.0, 3_000.0);
        assert!(r.calm(), "fewer draws than usual (indoors)");

        let mut r = Rates::NEW;
        run(&mut r, 2_000, 30_000.0, 8_000.0);
        run(&mut r, 120, 20_000.0, 8_000.0);
        assert!(r.calm(), "faster frames than usual (standing still)");
    }

    #[test]
    fn nothing_is_calm_in_the_warmup() {
        let mut r = Rates::NEW;
        run(&mut r, WARMUP - 1, 30_000.0, 8_000.0);
        run(&mut r, 1, 10_000.0, 1_000.0);
        assert!(!r.calm());
    }

    #[test]
    fn menus_and_loading_screens_are_not_frames_of_the_world() {
        let mut r = Rates::NEW;
        run(&mut r, 10_000, 16_000.0, 40.0);
        assert_eq!(r.world_frames, 0);
        run(&mut r, 10, 30_000.0, 6_000.0);
        assert_eq!(r.world_frames, 10);
    }

    #[test]
    fn a_spike_ends_calm_for_a_while() {
        let mut r = Rates::NEW;
        run(&mut r, 2_000, 30_000.0, 8_000.0);
        run(&mut r, 120, 20_000.0, 3_000.0);
        assert!(r.calm());
        r.note(90_000.0, 3_000.0);
        assert!(!r.calm());
        run(&mut r, QUIET_FRAMES, 20_000.0, 3_000.0);
        assert!(r.calm());
    }

    #[test]
    fn soft_zone_starts_well_below_the_target_without_a_baseline() {
        let f = crate::cardmem::Figures { budget: 13_500 << 20, system: 13_500 << 20, used: 0 };
        let start = soft_start_for(f, 0);
        assert!(start < f.target());
        assert!(f.target() - start >= 1 << 30);
    }

    #[test]
    fn soft_zone_starts_at_the_baseline_plus_a_fifth() {
        let f = crate::cardmem::Figures { budget: 13_500 << 20, system: 13_500 << 20, used: 0 };
        // 9.5 GiB a minute in: the zone starts at 11.4 GiB.
        assert_eq!(soft_start_for(f, 9_728 << 20), (9_728 << 20) + ((9_728 << 20) / 5));
        // A high baseline still leaves room below the target.
        assert_eq!(soft_start_for(f, 12_000 << 20), f.target() - (256 << 20));
    }
}
