//! Native file dialogs that don't freeze the app.
//!
//! A blocking dialog stops the frame loop until it closes: the window goes
//! grey, stops repainting, and the OS may call it "not responding". Here a
//! dialog runs on its own thread instead; the app keeps drawing, picks the
//! answer up on a later frame ([`Dialogs::poll`]) and carries out what the
//! dialog was opened for ([`Then`]). One dialog is open at a time.

use std::path::PathBuf;
use std::sync::mpsc::{channel, Receiver, TryRecvError};

use super::{Core, PixForgeApp};

/// What to do with the chosen path.
#[derive(Debug, Clone)]
pub(super) enum Then {
    OpenModel,
    OpenProject,
    SaveProjectAs,
    OpenEnvironment,
    ImportImage,
    ExportGlb,
    /// Into this folder, as the current export preset's maps.
    ExportTextures,
    ExportAlbedo,
    NewDecal,
    ReplaceDecalImage,
    BrushSprite,
    DitherPattern,
    ImportPalette,
    /// The palette at this index.
    ExportPalette(usize),
    SaveAddon,
}

/// Which kind of dialog.
pub(super) enum Ask {
    Open,
    Save,
    Folder,
}

#[derive(Default)]
pub(super) struct Dialogs {
    ctx: Option<egui::Context>,
    pending: Option<(Then, Receiver<Option<PathBuf>>)>,
}

impl Dialogs {
    /// The context to wake when a dialog closes (set once at startup).
    pub(super) fn set_context(&mut self, ctx: &egui::Context) {
        self.ctx = Some(ctx.clone());
    }

    /// Opens `dialog`; its answer is handled as `then` once it closes.
    /// Returns `false` (and opens nothing) while another dialog is open.
    pub(super) fn ask(&mut self, dialog: rfd::AsyncFileDialog, ask: Ask, then: Then) -> bool {
        if self.pending.is_some() {
            return false;
        }
        let (tx, rx) = channel();
        let ctx = self.ctx.clone();
        // The dialog is created here, on the UI thread (macOS requires
        // that), and only waited on from the worker.
        let send = move |path: Option<PathBuf>| {
            let _ = tx.send(path);
            if let Some(ctx) = ctx {
                ctx.request_repaint();
            }
        };
        match ask {
            Ask::Open => {
                let fut = dialog.pick_file();
                std::thread::spawn(move || {
                    send(pollster::block_on(fut).map(|f| f.path().to_path_buf()))
                });
            }
            Ask::Save => {
                let fut = dialog.save_file();
                std::thread::spawn(move || {
                    send(pollster::block_on(fut).map(|f| f.path().to_path_buf()))
                });
            }
            Ask::Folder => {
                let fut = dialog.pick_folder();
                std::thread::spawn(move || {
                    send(pollster::block_on(fut).map(|f| f.path().to_path_buf()))
                });
            }
        }
        self.pending = Some((then, rx));
        true
    }

    /// The path chosen in the open dialog, once it has closed (a cancelled
    /// dialog just closes).
    pub(super) fn poll(&mut self) -> Option<(Then, PathBuf)> {
        let (_, rx) = self.pending.as_ref()?;
        let answer = match rx.try_recv() {
            Ok(answer) => answer,
            Err(TryRecvError::Empty) => return None,
            Err(TryRecvError::Disconnected) => None,
        };
        let (then, _) = self.pending.take()?;
        answer.map(|path| (then, path))
    }
}

/// Opens `dialog` for `then`, or says a dialog is already open.
pub(super) fn ask(core: &mut Core, dialog: rfd::AsyncFileDialog, ask: Ask, then: Then) {
    if !core.dialogs.ask(dialog, ask, then) {
        core.status = "A file dialog is already open".to_string();
    }
}

impl PixForgeApp {
    /// Carries out a closed dialog's answer.
    pub(super) fn poll_dialogs(&mut self) {
        let Some((then, path)) = self.core.dialogs.poll() else {
            return;
        };
        let p = path.to_string_lossy().into_owned();
        match then {
            Then::OpenModel => self.open_model(&p),
            Then::OpenProject => {
                let _ = self.open_project(&p);
            }
            Then::SaveProjectAs => self.save_project(&p),
            Then::OpenEnvironment => self.finish_open_environment(&path),
            Then::ImportImage => self.import_image_to_layer(&p),
            Then::ExportGlb => self.export_glb(&p),
            Then::ExportTextures => self.finish_export_textures(&path),
            Then::ExportAlbedo => self.export_albedo(&p),
            Then::NewDecal => super::decals::add_from_path(&mut self.core, &path, None),
            Then::ReplaceDecalImage => super::decals::replace_image(&mut self.core, &path),
            Then::BrushSprite => super::load_brush_sprite(&mut self.core, &p),
            Then::DitherPattern => super::look::load_pattern(&mut self.core, &path),
            Then::ImportPalette => super::panels::import_palette(&mut self.core, &path),
            Then::ExportPalette(i) => super::panels::export_palette(&mut self.core, i, &path),
            Then::SaveAddon => super::live::save_addon_to(&mut self.core, &path),
        }
    }
}
