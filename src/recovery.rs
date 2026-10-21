//! Crash recovery. Release builds abort on panic, so a crash loses every
//! unsaved stroke; to bound that loss the open project is autosaved to a
//! recovery file in the user config dir while there are unsaved edits.
//!
//! The file is removed on a clean exit and after an explicit Save Project, so
//! finding it at startup means the previous session ended without either, and
//! the app offers to restore it.
//!
//! Saving PNG-encodes every layer, which takes long enough on a big atlas to
//! hitch a frame, so the write runs on a background thread from a clone of the
//! mesh. At most one write is in flight; anything that deletes the file joins
//! it first, so a late write can't resurrect a file that was just removed.

use std::path::{Path, PathBuf};
use std::thread::JoinHandle;
use std::time::{Duration, Instant};

use crate::io::MeshData;

/// How long after an edit the autosave waits before writing.
pub const INTERVAL: Duration = Duration::from_secs(60);

pub struct Autosave {
    path: PathBuf,
    /// `EditHistory::edits` value the recovery file (or the user's own save)
    /// last matched; autosave writes only when the live counter moves past it.
    saved_edits: u64,
    last_save: Instant,
    in_flight: Option<JoinHandle<()>>,
}

impl Autosave {
    pub fn new(path: PathBuf) -> Self {
        Self {
            path,
            saved_edits: 0,
            last_save: Instant::now(),
            in_flight: None,
        }
    }

    pub fn path(&self) -> &Path {
        &self.path
    }

    /// True when a previous session left a recovery file behind.
    pub fn has_recovery(&self) -> bool {
        self.path.is_file()
    }

    /// Called once per frame. Starts a background save when there are edits
    /// newer than the last save, `INTERVAL` has passed, and the caller isn't
    /// `busy` (mid-stroke, or still asking about an old recovery file).
    ///
    /// Returns how long until a save would be due, so the caller can schedule
    /// a repaint: egui only runs frames on input, and an idle app would
    /// otherwise never get to write its last edits.
    pub fn tick(&mut self, edits: u64, mesh: Option<&MeshData>, busy: bool) -> Option<Duration> {
        if self.in_flight.as_ref().is_some_and(|h| h.is_finished()) {
            self.join();
        }
        let mesh = mesh?;
        if edits == self.saved_edits || busy || self.in_flight.is_some() {
            return None;
        }
        let elapsed = self.last_save.elapsed();
        if elapsed < INTERVAL {
            return Some(INTERVAL - elapsed);
        }
        let mesh = mesh.clone();
        let path = self.path.clone();
        self.in_flight = Some(std::thread::spawn(move || {
            if let Some(dir) = path.parent() {
                let _ = std::fs::create_dir_all(dir);
            }
            if let Err(e) = crate::project::save_project(&path.to_string_lossy(), &mesh) {
                log::warn!("autosave to {} failed: {e}", path.display());
            }
        }));
        self.saved_edits = edits;
        self.last_save = Instant::now();
        None
    }

    /// The user saved (or restored) explicitly at edit count `edits`; the
    /// recovery file is no longer needed.
    pub fn mark_saved(&mut self, edits: u64) {
        self.saved_edits = edits;
        self.discard();
    }

    /// Like `mark_saved` but keeps the file: used right after restoring from
    /// it, when it is still the only copy of that work on disk.
    pub fn mark_restored(&mut self, edits: u64) {
        self.join();
        self.saved_edits = edits;
    }

    /// Waits for any in-flight write, then deletes the recovery file.
    pub fn discard(&mut self) {
        self.join();
        let _ = std::fs::remove_file(&self.path);
    }

    fn join(&mut self) {
        if let Some(h) = self.in_flight.take() {
            let _ = h.join();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn autosave(name: &str) -> Autosave {
        let path = std::env::temp_dir().join(format!("{name}_{}.pixforge", std::process::id()));
        let _ = std::fs::remove_file(&path);
        Autosave::new(path)
    }

    fn mesh() -> MeshData {
        MeshData::uv_sphere(0.6, 4, 6).with_texture(crate::io::default_albedo())
    }

    /// Pretends the last save happened long enough ago that one is due now.
    fn make_due(a: &mut Autosave) {
        a.last_save = Instant::now() - INTERVAL;
    }

    #[test]
    fn writes_only_when_edits_move_and_interval_passes() {
        let mut a = autosave("pixforge_autosave_due");
        let m = mesh();

        make_due(&mut a);
        assert_eq!(a.tick(0, Some(&m), false), None, "no edits, nothing due");
        a.join();
        assert!(!a.has_recovery());

        a.last_save = Instant::now();
        assert!(a.tick(1, Some(&m), false).is_some(), "edit but too soon");
        assert!(!a.has_recovery());

        make_due(&mut a);
        a.tick(1, Some(&m), true);
        a.join();
        assert!(!a.has_recovery(), "busy defers the save");

        a.tick(1, Some(&m), false);
        a.join();
        assert!(a.has_recovery());
        assert!(crate::project::load_project(&a.path().to_string_lossy()).is_ok());

        a.discard();
        assert!(!a.has_recovery());
    }

    #[test]
    fn explicit_save_removes_file_and_restore_keeps_it() {
        let mut a = autosave("pixforge_autosave_marks");
        let m = mesh();
        make_due(&mut a);
        a.tick(3, Some(&m), false);
        a.mark_restored(3);
        assert!(a.has_recovery(), "restored work stays recoverable");

        make_due(&mut a);
        a.tick(3, Some(&m), false);
        a.join();
        a.mark_saved(3);
        assert!(!a.has_recovery());
    }
}
