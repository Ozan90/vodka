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
//! - once less than 8% of the budget is free ([`soft_start`];
//!   `LARP_CALM_FREE_PCT` sets another share, `LARP_CALM_FREE_MB` a fixed
//!   amount) the oldest kept mips are
//!   dropped, a little each frame (`crate::mips` `calm_shed`). The zone
//!   starts at least 256 MiB below the target.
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
    /// Frames seen, and frames since the last spike.
    frames: u64,
    since_spike: u64,
}

impl Rates {
    const NEW: Self = Self { long_dt: 0.0, short_dt: 0.0, long_draws: 0.0, short_draws: 0.0, frames: 0, since_spike: 0 };

    /// Takes in one presented frame: its interval and its draws.
    fn note(&mut self, dt_us: f64, draws: f64) {
        self.frames += 1;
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

/// The budget's share, in percent, below which free calm frames shed kept
/// mips, by default.
const FREE_PCT: u64 = 8;

/// How much free budget the soft zone starts at: a share of the budget
/// (`LARP_CALM_FREE_PCT`) or a fixed amount (`LARP_CALM_FREE_MB`, first),
/// read once.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Free {
    Pct(u64),
    Mib(u64),
}

impl Free {
    fn bytes(self, budget: u64) -> u64 {
        match self {
            Free::Pct(p) => budget / 100 * p.min(100),
            Free::Mib(m) => m << 20,
        }
    }
}

fn free_setting() -> Free {
    static FREE: OnceLock<Free> = OnceLock::new();
    *FREE.get_or_init(|| {
        let num = |k: &str| std::env::var(k).ok().and_then(|v| v.trim().parse::<u64>().ok());
        let free = num("LARP_CALM_FREE_MB").map(Free::Mib).or(num("LARP_CALM_FREE_PCT").map(Free::Pct)).unwrap_or(Free::Pct(FREE_PCT));
        tracing::info!(?free, "calm cleanup: calm frames shed kept mips once less than this of the budget is free");
        free
    })
}

static RATES: Mutex<Rates> = Mutex::new(Rates::NEW);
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
    let calm = {
        let mut r = RATES.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
        r.note(f64::from(dt_us), draws as f64);
        r.calm()
    };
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
/// use up ([`soft_start_for`] with [`free_setting`]).
pub(crate) fn soft_start(f: crate::cardmem::Figures) -> u64 {
    soft_start_for(f, free_setting().bytes(f.budget))
}

/// `free` below the budget, and at least 256 MiB below the target.
fn soft_start_for(f: crate::cardmem::Figures, free: u64) -> u64 {
    f.budget.saturating_sub(free).min(f.target().saturating_sub(256 << 20))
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
    fn soft_zone_starts_a_share_of_the_budget_below_it() {
        let f = crate::cardmem::Figures { budget: 13_500 << 20, system: 13_500 << 20, used: 0 };
        let free = Free::Pct(FREE_PCT).bytes(f.budget);
        assert_eq!(free, (13_500u64 << 20) / 100 * 8);
        assert_eq!(soft_start_for(f, free), f.budget - free);
        // An 8 GB card: about 650 MB, still below its target.
        let small = crate::cardmem::Figures { budget: 8 << 30, system: 8 << 30, used: 0 };
        let free = Free::Pct(FREE_PCT).bytes(small.budget);
        assert_eq!(soft_start_for(small, free), small.budget - free);
        assert_eq!(Free::Mib(1_000).bytes(f.budget), 1_000 << 20);
    }

    #[test]
    fn soft_zone_stays_below_the_target() {
        let f = crate::cardmem::Figures { budget: 13_500 << 20, system: 13_500 << 20, used: 0 };
        assert_eq!(soft_start_for(f, 100 << 20), f.target() - (256 << 20));
        let small = crate::cardmem::Figures { budget: 1 << 30, system: 1 << 30, used: 0 };
        assert_eq!(soft_start_for(small, 2 << 30), 0);
    }
}
