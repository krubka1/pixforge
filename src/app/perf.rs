//! Opt-in frame timing for chasing lag: run with `PIXFORGE_PERF=1` (and
//! `RUST_LOG=pixforge=info`) and every slow frame is logged with what was
//! going on, plus a summary every 10 s of active use. Off by default, and
//! free when off.

use std::cell::RefCell;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::{Duration, Instant};

use super::*;

/// A frame whose own work (UI + painting, not GPU) takes longer than this is
/// logged on its own.
const SLOW_UI: Duration = Duration::from_millis(50);
/// Two repaints this far apart while the user is dragging is a visible hitch.
const SLOW_GAP: Duration = Duration::from_millis(100);
const SUMMARY_EVERY: Duration = Duration::from_secs(10);

static ENABLED: AtomicBool = AtomicBool::new(false);

thread_local! {
    /// Time spent in each named part of the current frame.
    static SECTIONS: RefCell<Vec<(&'static str, Duration)>> = const { RefCell::new(Vec::new()) };
}

/// Run `f`, and when timing is on, charge its time to `name` for this
/// frame's slow-frame report.
/// Times the rest of the enclosing scope as `name` (for code that a
/// closure would make awkward to wrap).
pub(super) struct Timer(&'static str, Option<Instant>);

impl Timer {
    pub(super) fn new(name: &'static str) -> Self {
        Self(name, ENABLED.load(Ordering::Relaxed).then(Instant::now))
    }
}

impl Drop for Timer {
    fn drop(&mut self) {
        if let Some(t) = self.1 {
            record(self.0, t.elapsed());
        }
    }
}

pub(super) fn section<R>(name: &'static str, f: impl FnOnce() -> R) -> R {
    if !ENABLED.load(Ordering::Relaxed) {
        return f();
    }
    let start = Instant::now();
    let r = f();
    record(name, start.elapsed());
    r
}

fn record(name: &'static str, took: Duration) {
    SECTIONS.with(|s| {
        let mut s = s.borrow_mut();
        match s.iter_mut().find(|(n, _)| *n == name) {
            Some((_, d)) => *d += took,
            None => s.push((name, took)),
        }
    });
}

/// The frame's sections, slowest first, as "name 12.3 ms, …"; clears them.
fn take_sections() -> String {
    SECTIONS.with(|s| {
        let mut v = std::mem::take(&mut *s.borrow_mut());
        v.sort_by_key(|s| std::cmp::Reverse(s.1));
        v.iter()
            .filter(|(_, d)| *d >= Duration::from_millis(1))
            .map(|(n, d)| format!("{n} {:.1} ms", ms(*d)))
            .collect::<Vec<_>>()
            .join(", ")
    })
}

pub(super) struct Perf {
    enabled: bool,
    last_frame: Option<Instant>,
    window_start: Instant,
    frames: u32,
    worst_ui: Duration,
    total_ui: Duration,
    slow: u32,
}

impl Default for Perf {
    fn default() -> Self {
        let enabled = std::env::var_os("PIXFORGE_PERF").is_some();
        ENABLED.store(enabled, Ordering::Relaxed);
        Self {
            enabled,
            last_frame: None,
            window_start: Instant::now(),
            frames: 0,
            worst_ui: Duration::ZERO,
            total_ui: Duration::ZERO,
            slow: 0,
        }
    }
}

impl Perf {
    pub(super) fn enabled(&self) -> bool {
        self.enabled
    }

    /// Record one frame: `start` is when `ui()` began, `busy` says whether
    /// the user was dragging (so a long gap between frames is a hitch, not
    /// idle time).
    pub(super) fn frame(&mut self, start: Instant, busy: bool, what: impl FnOnce() -> String) {
        let now = Instant::now();
        let ui_time = now - start;
        let gap = self.last_frame.map(|t| start - t);
        self.last_frame = Some(now);

        self.frames += 1;
        self.total_ui += ui_time;
        self.worst_ui = self.worst_ui.max(ui_time);
        let hitch = busy && gap.is_some_and(|g| g > SLOW_GAP);
        let sections = take_sections();
        if ui_time > SLOW_UI || hitch {
            self.slow += 1;
            log::warn!(
                "slow frame: ui {:.1} ms, since last frame {} — [{sections}] — {}",
                ms(ui_time),
                gap.map_or("-".to_string(), |g| format!("{:.1} ms", ms(g))),
                what()
            );
        }
        if now - self.window_start >= SUMMARY_EVERY {
            if self.frames > 0 {
                log::info!(
                    "perf: {} frames in {:.0} s, ui avg {:.2} ms, worst {:.1} ms, {} slow",
                    self.frames,
                    (now - self.window_start).as_secs_f32(),
                    ms(self.total_ui) / self.frames as f32,
                    ms(self.worst_ui),
                    self.slow
                );
            }
            *self = Self {
                enabled: true,
                last_frame: self.last_frame,
                ..Self::default()
            };
        }
    }
}

fn ms(d: Duration) -> f32 {
    d.as_secs_f32() * 1000.0
}

/// One line on what the app was doing, for a slow-frame report.
pub(super) fn describe(core: &Core) -> String {
    let mesh = core.mesh.as_ref().map_or("no model".to_string(), |m| {
        let (w, h) = m
            .layers
            .first()
            .map_or((0, 0), |l| (l.texture.width, l.texture.height));
        format!(
            "{} tris, {} layers, {w}×{h}",
            m.indices.len() / 3,
            m.layers.len()
        )
    });
    format!(
        "{:?}, tool {}, brush {:.0}px {:?}, stroke3d {}, stroke2d {}, live {}, {mesh}",
        core.layout.workspace,
        core.active_tool,
        core.brush.size,
        core.brush.kind,
        core.stroke.is_some(),
        core.stroke_2d.is_some(),
        core.live.is_connected(),
    )
}
