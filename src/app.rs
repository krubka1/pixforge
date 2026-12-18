use std::collections::HashMap;
use std::sync::Arc;

use egui::{ColorImage, Id, TextureHandle, Ui};
use egui_dock::{DockState, NodeIndex};

mod decals;
mod live;
mod thumbs;
mod uvfix;
mod panels;
mod shell;

use crate::io::MeshData;
use crate::render::{Camera, Renderer, ViewportTextures};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, serde::Serialize, serde::Deserialize)]
pub enum Panel {
    Viewport,
    Channels,
    Texture,
    Layers,
    Lighting,
    Brushes,
    Palette,
    Preferences,
    SmartMaterials,
}

impl Panel {
    const ALL: [Panel; 9] = [
        Panel::Viewport,
        Panel::Channels,
        Panel::Texture,
        Panel::Layers,
        Panel::Lighting,
        Panel::Brushes,
        Panel::Palette,
        Panel::Preferences,
        Panel::SmartMaterials,
    ];
}

/// What the central workspace shows.
#[derive(Clone, Copy, PartialEq, Eq, Debug, Default, serde::Serialize, serde::Deserialize)]
enum Workspace {
    #[default]
    View3d,
    Texture2d,
    Split,
}

/// Which page the sidebar's property area shows.
#[derive(Clone, Copy, PartialEq, Eq, Debug, Default, serde::Serialize, serde::Deserialize)]
enum SideTab {
    // Order is part of the saved layout format: only ever append.
    Layer,
    #[default]
    Tool,
    Color,
    Bake,
}

/// The fixed-region layout: workspace mode, sidebar page and the shelf. Every
/// field defaults, so older or newer configs always load.
#[derive(Clone, Debug, serde::Serialize, serde::Deserialize)]
#[serde(default)]
struct LayoutMemory {
    workspace: Workspace,
    side_tab: SideTab,
    shelf_open: bool,
}

impl Default for LayoutMemory {
    fn default() -> Self {
        Self {
            workspace: Workspace::View3d,
            side_tab: SideTab::Tool,
            shelf_open: true,
        }
    }
}

pub struct PixForgeApp {
    /// Legacy docking layout. No longer drives the UI (the layout is fixed
    /// regions now), but kept so `ui_layout.msgpack` stays readable by older
    /// builds and older files keep loading their other settings.
    dock_state: DockState<Panel>,
    core: Core,
}

struct Core {
    device: wgpu::Device,
    egui_renderer: Arc<egui::epaint::mutex::RwLock<egui_wgpu::Renderer>>,
    renderer: Renderer,
    viewport: Option<ViewportResources>,
    mesh: Option<MeshData>,
    center: glam::Vec3,
    bounds_radius: f32,
    needs_fit: bool,
    /// Per-panel tab visibility (View menu). Kept as a `Vec` so older saved
    /// layouts (a smaller array) still load; entries past the stored length
    /// default to visible.
    panel_visible: Vec<bool>,
    active_tool: usize,
    channels: [bool; 6],
    /// Set when the layer stack's material compositing changed, so `update`
    /// re-uploads the material map (roughness/metallic/emissive/ao) to the GPU
    /// texture separate from the albedo atlas.
    needs_material_upload: bool,
    /// Texels painted since the last material upload (x0, y0, x1, y1,
    /// inclusive). Painting only changes this rect of the material, height
    /// and extras maps, so it is uploaded alone; anything that sets
    /// `needs_material_upload` still forces the full rebuild.
    material_region: Option<(u32, u32, u32, u32)>,
    /// Wall clock of the last material/height map GPU upload, used to coalesce
    /// the (expensive) full-atlas recomposites across rapid paint dabs.
    last_material_upload: std::time::Instant,
    /// Viewport render-resolution scale. While the user interacts (orbit, pan,
    /// zoom, paint) the 3D scene renders at a reduced internal resolution for
    /// FPS; it snaps back to 1.0 (full res) the moment interaction stops.
    vp_scale: f32,
    /// The active brush: footprint kind, size (screen px), hardness, spacing,
    /// opacity, color, build-up flag, Paint/Erase mode and the optional
    /// texture stamp (+ rotation/flips). Persisted through `UiMemory`'s legacy
    /// scalar fields (translated via shape codes at load/save); the sprite is
    /// session-only.
    brush: crate::brush::Brush,
    /// Loaded environment/skybox map (HDRI or plain equirect photo; session-only);
    /// `None` = analytic sky.
    env_path: Option<String>,
    /// Folder-backed brush library (built-ins + files dropped in `brushes/`).
    brushes: crate::brushes::BrushLibrary,
    /// Cached thumbnail textures keyed by `brushes.entries` index; rebuilt
    /// (keyed off the library signature) when the folder contents change.
    brush_thumbs: HashMap<usize, TextureHandle>,
    brush_thumb_sig: String,
    /// Selected category filter ("All" or a category name) for the panel.
    brush_filter: String,
    /// Color palette library (persisted to a sidecar file next to the UI
    /// layout). The active palette feeds the RMB brush menu's swatch grid.
    palettes: Vec<crate::palette::Palette>,
    active_palette: usize,
    /// Undo/redo stacks for palette-library edits (transient). Palette changes
    /// snapshot the whole library; the Ctrl+Z / Ctrl+Y handlers route here
    /// whenever the most recent action was a palette edit, so a mistakenly
    /// cleared / deleted palette can always be restored.
    palette_prev: Vec<Vec<crate::palette::Palette>>,
    palette_redo: Vec<Vec<crate::palette::Palette>>,
    palette_edit_pending: bool,
    /// Armed confirmation for destructive palette actions (Clear / Delete):
    /// an action id + the instant it was armed. The button reads "Confirm?"
    /// until the arming deadline passes.
    palette_confirm: Option<(u8, std::time::Instant)>,
    /// PBR material (roughness/metallic/emissive/AO + lighting), persisted.
    material: crate::render::Material,
    /// Runtime state of the brush stroke in progress.
    stroke: Option<StrokeState>,
    /// Cached geodesic unwrap of the hover pose (anchor focus): rebuilt when
    /// the cursor crosses into a new triangle or at most every 100 ms, so the
    /// cursor overlay previews the along-surface phase field without paying
    /// for a full unfold every frame. The stored anchor position/triangle
    /// stamp the field it was built for.
    hover_unwrap: Option<(
        std::time::Instant,
        u32,
        glam::Vec3,
        crate::paint::SurfaceUnwrap,
        std::sync::Arc<Vec<f32>>,
    )>,
    /// Cached egui texture of the 2D-canvas cursor / 3D viewport cursor /
    /// T-bar brush icon: the exact stamp the current brush paints (frame
    /// shape + tiled sprite + rotation + flips, tinted, no checkerboard), so
    /// the floating cursors show the WYSIWYG masked dab — never the raw round
    /// sprite — and selecting Square/Diamond changes the frame live. Keyed by
    /// `settings_preview_sig` plus the dab radius in px.
    settings_preview_flat: Option<(u64, u32, TextureHandle)>,
    /// Undo/redo history of full-texture snapshots.
    history: EditHistory,
    /// Periodic background save of the open project, for crash recovery.
    autosave: crate::recovery::Autosave,
    /// A previous session left a recovery file; the restore dialog is up and
    /// autosave holds off so it can't overwrite that file first.
    recovery_prompt: bool,
    /// A model or project named on the command line, opened on the first frame.
    startup_open: Option<String>,
    /// Mesh bakes and the smart-material library (not persisted, except the
    /// user's presets, which are files).
    smart: SmartState,
    /// Target atlas resolution (longest side) for Resize / Blank (not persisted).
    atlas_res: u32,
    /// Right-click brush menu popped up over the viewport (not persisted).
    brush_menu_open: bool,
    brush_menu_pos: Option<egui::Pos2>,
    /// One-shot guard so the floating brush menu is rendered by exactly one
    /// panel per frame (the 3D viewport and the 2D texture canvas can both be
    /// docked — a second Area with the same id would collide). Reset each frame.
    brush_menu_rendered: bool,
    /// Eyedropper icon (lucide pipette, ISC licensed). Loaded once at startup;
    /// a broken/absent texture degrades to a transparent 1x1 so it can never
    /// take the whole app down.
    pick_icon: TextureHandle,
    /// Shared UI icons (lucide, ISC licensed). Same resilience as `pick_icon`.
    icons: IconSet,
    /// Set when the CPU atlas changed and must be re-uploaded before the next render.
    needs_texture_upload: bool,
    /// Cached egui copy of the current albedo texture, rebuilt when `preview_gen` bumps.
    texture_preview: Option<PreviewTexture>,
    preview_gen: u64,
    /// Dirty albedo region `(x0, y0, w, h, atlas_w, atlas_h)` captured at the
    /// last flush so the 2D preview can patch just that rectangle into its
    /// cached egui texture (`set_partial`) instead of recompositing the whole
    /// atlas. The stored atlas dims guard against a resize/blank making the
    /// stale region invalid; a full rebuild is used then.
    preview_patch: Option<(u32, u32, u32, u32, u32, u32)>,
    show_uv_overlay: bool,
    /// Texel grid over the 2D texture once zoomed in far enough to see it.
    show_pixel_grid: bool,
    /// 2D strokes stay inside the UV island they start on. Off: paint the
    /// atlas freely, margins included.
    clip_2d_to_island: bool,
    /// 3D viewport UV checkerboard / grid overlays (shader-driven).
    show_uv_checker_3d: bool,
    show_uv_grid_3d: bool,
    /// Mesh isolation: restrict 3D stamping to the welded 3D mesh part under
    /// the brush, and pick *through* foreground parts so the seeded part keeps
    /// painting even when another part is in front of it. Applies to the stroke
    /// tools only — the Fill tool ignores it, since a fill's region is defined
    /// by colour rather than by UV layout.
    split_lock: bool,
    /// Dabs only reach what's within the radius along the surface.
    surface_reach: bool,
    /// The material strokes paint (`None`: plain colour). Painting a
    /// material reveals it on its own material layer (see
    /// `ensure_paint_layer`).
    paint_material: Option<&'static str>,
    /// Pattern size for new material layers (1 = the material's default).
    material_scale: f32,
    /// Material preview balls for the picker, built on first show.
    material_thumbs: std::collections::HashMap<&'static str, TextureHandle>,
    /// Paint, erase and fill edit the active layer's mask instead of its
    /// paint (only while that layer has a mask; see [`painting_mask`]).
    edit_mask: bool,
    /// Mirror 3D strokes across the model's bounding-box centre on X / Y / Z,
    /// each enabled axis doubling the dabs (all three = 8-way).
    symmetry: [bool; 3],
    /// Settings of the "generate mask from bake" panel (transient).
    mask_gen: MaskGenerator,
    /// Blender live link: server, linked object, send throttling.
    live: live::LiveState,
    layer_thumbs: thumbs::LayerThumbs,
    uv: uvfix::UvState,
    decals: decals::DecalState,
    /// Preset of the last texture-set export (transient).
    export_preset: crate::export::ExportPreset,
    /// Bucket-fill tolerance: the maximum normalized 0..1 RGBA distance a
    /// texel may sit from the clicked colour and still be flooded. Non-zero so
    /// anti-aliased edges and gently shaded areas fill as one region instead
    /// of stopping at every step.
    fill_tolerance: f32,
    /// Show the in-viewport vertical tool strip (its translucent T-bar).
    show_tool_strip: bool,
    /// UI chrome theme, chosen in Preferences (persisted).
    theme_pref: ThemePref,
    /// Category open in the Preferences panel (transient).
    prefs_tab: PrefsTab,
    /// Remappable keyboard shortcuts (persisted).
    shortcuts: Shortcuts,
    /// A shortcut capture in progress from the Preferences window; while set,
    /// the app's own key handlers yield so the pressed key is captured instead.
    recording: Option<ShortcutAction>,
    /// Armed confirmation for "Reset all shortcuts" (Preferences): the instant
    /// the arm button was clicked. The button reads "Confirm?" until the
    /// deadline passes, mirroring the palette panel's clear/delete flow.
    prefs_reset_armed: Option<std::time::Instant>,
    /// Layer currently being renamed (transient): shows an inline text field in
    /// place of its label. `None` when no rename is in progress.
    renaming: Option<usize>,
    /// Edit buffer for the in-progress rename.
    rename_buf: String,
    /// One-shot flag: request keyboard focus in the rename field on the frame
    /// right after a rename is started (it is cleared as soon as it is used).
    rename_grab_focus: bool,
    /// Stroke in progress inside the 2D texture preview (screen-space paint
    /// positions), kept separate from the 3D viewport's `stroke`.
    stroke_2d: Option<StrokeState>,
    /// 2D texture-preview camera (pan + zoom), image-editor style.
    canvas2d: Canvas2D,
    /// Camera view to restore on the first frame (from a previous session).
    restore_view: Option<(glam::Vec3, glam::Vec3, f32, bool)>,
    /// Fixed-region UI layout (workspace mode, sidebar page, shelf), persisted.
    layout: LayoutMemory,
    /// Preferences window open (transient).
    prefs_open: bool,
    /// "New blank canvas" confirmation is up (transient).
    confirm_blank: bool,
    /// Secondary brush color; the Swap Colors shortcut (X) trades it with the
    /// primary (persisted).
    secondary_color: [u8; 4],
    /// Brush shelf search text (transient).
    brush_search: String,
    /// File name of the open model or project, shown in the menu bar.
    doc_name: Option<String>,
    /// A file dialog / app-level action requested from inside a panel; run
    /// after the frame's panels are drawn.
    command: Option<shell::AppCommand>,
    /// Where the open project was last saved/opened, so Save writes in place
    /// (Save As always asks). `None` for a freshly imported model.
    project_path: Option<String>,
    status: String,
}

/// The smart-mask generator: one baked source through a levels ramp, broken
/// up by world-space noise — a single smart-material term applied to a mask.
#[derive(Clone, Copy)]
struct MaskGenerator {
    term: crate::smart::MaskTerm,
    breakup: crate::smart::Breakup,
}

impl Default for MaskGenerator {
    fn default() -> Self {
        Self {
            term: crate::smart::MaskTerm::new(crate::smart::MaskSource::Edges, 0.1, 0.5),
            breakup: crate::smart::Breakup::default(),
        }
    }
}

/// Makes the active layer the right target for a stroke that is about to
/// start: with a material chosen, that material's layer (made on demand,
/// above the active one) with its mask targeted, so the stroke reveals the
/// material; with plain colour, never a material layer (its paint is the
/// material's own colours), so a fresh paint layer is added above it.
fn ensure_paint_layer(core: &mut Core) {
    let res = core.atlas_res;
    let Some(mesh) = core.mesh.as_mut() else {
        return;
    };
    let active = mesh.active_layer.min(mesh.layers.len().saturating_sub(1));
    let active_material = mesh
        .layers
        .get(active)
        .and_then(|l| l.pattern.as_ref().filter(|_| l.mask.is_some()))
        .map(|p| p.material.clone());
    let (w, h) = mesh
        .layers
        .first()
        .map_or((res, res), |l| (l.texture.width, l.texture.height));
    let at = if mesh.layers.is_empty() { 0 } else { active + 1 };
    match core.paint_material.and_then(crate::materials::find) {
        Some(mat) => {
            if active_material.as_deref() == Some(mat.name) {
                core.edit_mask = true;
                return;
            }
            core.history.record(snapshot_of(mesh));
            let layer = mat.bake_layer(mesh, w, h, core.material_scale);
            mesh.layers.insert(at, layer);
            mesh.active_layer = at;
            core.edit_mask = true;
            core.status = format!("Added a {} layer: your strokes reveal it", mat.name);
        }
        None => {
            if active_material.is_none() {
                return;
            }
            core.history.record(snapshot_of(mesh));
            let name = format!("Layer {}", mesh.layers.len() + 1);
            mesh.layers.insert(at, crate::io::Layer::blank(name.clone(), w, h, [0, 0, 0, 0]));
            mesh.active_layer = at;
            core.edit_mask = false;
            core.status = format!("Added {name} for colour paint (material layers hold only their material)");
        }
    }
    core.stroke = None;
    core.stroke_2d = None;
    core.needs_texture_upload = true;
    core.needs_material_upload = true;
    core.preview_gen += 1;
}

/// Whether paint tools currently target the active layer's mask.
fn painting_mask(core: &Core) -> bool {
    core.edit_mask
        && core
            .mesh
            .as_ref()
            .and_then(|m| m.layers.get(m.active_layer))
            .is_some_and(|l| l.mask.is_some())
}

/// Runs a paint call with the active layer's mask swapped into its paint slot
/// when `mask` is set, so the stamp, fill and seam-dilation code edits the
/// mask unchanged. The swap is two pointer moves and is always undone before
/// returning, so undo snapshots and compositing never see it.
fn on_paint_target<R>(mesh: &mut MeshData, mask: bool, f: impl FnOnce(&mut MeshData) -> R) -> R {
    let li = mesh.active_layer;
    let swapped = mask
        && mesh
            .layers
            .get_mut(li)
            .is_some_and(|l| l.swap_mask_with_texture());
    let out = f(mesh);
    if swapped {
        mesh.layers[li].swap_mask_with_texture();
    }
    out
}

/// White at full alpha: what paint lays into a mask (reveal). Erase hides.
const MASK_PAINT: [u8; 4] = [255, 255, 255, 255];

/// Every mirror image of a ray across the planes through `center` picked by
/// `axes`, excluding the identity: one axis gives 1 extra ray, all three 7.
fn mirrored_rays(
    axes: [bool; 3],
    center: glam::Vec3,
    origin: glam::Vec3,
    dir: glam::Vec3,
) -> Vec<(glam::Vec3, glam::Vec3)> {
    let mut out = Vec::new();
    for bits in 1u8..8 {
        if (0..3).any(|a| bits & (1 << a) != 0 && !axes[a]) {
            continue;
        }
        let m = glam::Vec3::new(
            if bits & 1 != 0 { -1.0 } else { 1.0 },
            if bits & 2 != 0 { -1.0 } else { 1.0 },
            if bits & 4 != 0 { -1.0 } else { 1.0 },
        );
        out.push((center + (origin - center) * m, dir * m));
    }
    out
}

/// Brush stroke in progress. Dabs are spaced a fixed number of screen pixels
/// apart (`Core::brush_spacing`); `acc`/`next_t` carry the leftover travel so
/// slow or jittery cursor motion doesn't clump dabs together, and fast flicks
/// still get evenly spaced dabs along their path.
struct StrokeState {
    /// Cursor position on the previous frame (distance accrues from here).
    last: egui::Pos2,
    /// Where the stroke began: with Shift held, dabs ride the straight line
    /// from here to the cursor instead of following the drag.
    start: egui::Pos2,
    /// Where the most recent freehand dab landed; the next one is `spacing`
    /// past it along the current travel direction.
    last_dab: egui::Pos2,
    /// Freehand: path length travelled since the last dab was laid down.
    acc: f32,
    /// Shift-line: distance along the straight line already covered by dabs.
    next_t: f32,
    /// Per-geometry acceleration (convexity, bounding sphere, occlusion grid,
    /// split-lock / mesh-isolation components) built once at stroke start from
    /// the mesh under the brush, so the O(V·F) convexity scan and the occlusion
    /// index are not recomputed for every dab of the stroke. The lock rides
    /// inside it (welded-mesh isolation): when locked, every dab of this stroke
    /// stays on the part connected to the seed face captured on the mouse-down
    /// press — it never chases the cursor onto a different part (dabs that land
    /// elsewhere paint nothing).
    accel: Option<crate::paint::StampAccel>,
    /// Per-stroke alpha buffer for the replace blend: tracks the maximum alpha
    /// this stroke has applied to each texel, so later dabs cap rather than
    /// stack. Allocated for non-accumulative brushes and for pattern-aligned
    /// texture strokes (the anchored sprite must stay flat across overlap).
    /// Indexed as `y * width + x`.
    stroke_alpha: Option<Vec<u8>>,
    /// Pattern-locked anchor captured at the stroke's first dab
    /// ([`crate::brush::PatternLock::Aligned`] texture brushes only): the
    /// sprite phase stays glued to this point for the whole stroke.
    pattern: Option<crate::brush::PatternAnchor>,
    /// Geodesic surface unwrap built once at stroke start for a
    /// [`PatternAnchor::Surface`] stroke: per-vertex phases that unfold the
    /// mesh patch around the anchor along the surface, so curved bodies paint
    /// the world-uniform tile without the fold/chord collapse, and the cursor
    /// overlay previews the very same field.
    unwrap: Option<crate::paint::SurfaceUnwrap>,
    /// `unwrap`'s per-vertex GPU phase buffer for the cursor, built on first
    /// use and shared (the renderer skips re-uploading the same buffer).
    unwrap_upload: Option<std::sync::Arc<Vec<f32>>>,
    /// UV island the stroke is locked to, captured on the press
    /// ([`crate::paint::IslandMask`]). The 2D editor stamps in texture space
    /// with no 3D raycast to isolate the part, so without this a dab is a disc
    /// over the whole atlas and a stroke on one face of a model also paints
    /// every other face packed into the same texture. `None` means the press
    /// landed off the mesh, in which case nothing is painted.
    island: Option<crate::paint::IslandMask>,
}

/// The 2D Texture preview shows the classic alpha checkerboard behind
/// transparent (erased) texels — a preview backdrop only. The 3D viewport
/// renders fully erased texels transparent; semi-transparent ones show the
/// surface behind them (source-over), nothing is painted over them.
struct PreviewTexture {
    gen: u64,
    handle: TextureHandle,
}

/// Camera of the 2D texture-preview canvas: how the atlas is placed and scaled
/// inside the panel, image-editor style (pan with middle mouse, zoom with the
/// scroll wheel, everything stays hover-gated so it never fights the 3D tab).
struct Canvas2D {
    /// Canvas-local offset of the image center from the panel center.
    center: egui::Vec2,
    /// Screen px per texel (1.0 = 100%, zoomed out = small).
    zoom: f32,
    /// Re-fit to the panel on the next frame (set after load/resize/blank).
    needs_fit: bool,
    /// A Space + left-drag pan is in progress.
    space_panning: bool,
}

impl Default for Canvas2D {
    fn default() -> Self {
        Self {
            center: egui::Vec2::ZERO,
            zoom: 1.0,
            needs_fit: true,
            space_panning: false,
        }
    }
}

/// A full copy of one layer's atlas + attributes, used to restore layer state.
#[derive(Clone)]
struct LayerSnapshot {
    name: String,
    visible: bool,
    locked: bool,
    opacity: f32,
    blend: crate::io::BlendMode,
    roughness: f32,
    metallic: f32,
    emissive: f32,
    ambient_occlusion: f32,
    height: f32,
    bump_strength: f32,
    clearcoat: f32,
    clearcoat_roughness: f32,
    specular_ior: f32,
    emissive_color: [f32; 3],
    texture: crate::io::TextureData,
    mask: Option<crate::io::TextureData>,
    mask_enabled: bool,
    decal: Option<crate::decal::Decal>,
    pattern: Option<std::sync::Arc<crate::io::LayerPattern>>,
}

/// Byte cost of one snapshot's worth of layer *properties* (names, scalars,
/// blend mode…), independent of the texture payload.
const LAYER_SNAP_OVERHEAD: u64 = 160;

/// Ceiling on the total texture bytes retained by the undo history (undo +
/// redo combined). At 512px an atlas layer is ~1 MiB, so this keeps ~24 steps
/// of a 10-layer stack without ever letting a huge (resized) atlas balloon
/// into gigabytes. Roughly costed once when the action ran.
const UNDO_MEM_BUDGET: u64 = 256 << 20;

/// A full copy of the whole layer stack (all layers + the active index), used
/// to restore texture state for undo/redo. One snapshot covers every edit:
/// paint strokes, layer add/delete/duplicate/reorder, opacity/visibility.
#[derive(Clone)]
struct LayerStackSnapshot {
    layers: Vec<LayerSnapshot>,
    active_layer: usize,
}

impl LayerStackSnapshot {
    /// Approximate heap footprint: the layer atlas RGBA payloads plus per-layer
    /// fixed overhead. Cheap to call (no iteration over texels).
    fn footprint_bytes(&self) -> u64 {
        let mut total = 0u64;
        for l in &self.layers {
            total += l.texture.rgba.len() as u64
                + l.mask.as_ref().map_or(0, |m| m.rgba.len() as u64)
                + LAYER_SNAP_OVERHEAD;
        }
        total
    }
}

/// Bounded undo/redo history. `undo` holds states that can restore *to*; the
/// most recent is last. Pushing a new snapshot clears the redo stack. Memory is
/// bounded two ways: a hard count (`limit`) and a byte budget — when the
/// retained layers' total atlas bytes exceed [`UNDO_MEM_BUDGET`], the oldest
/// snapshots are dropped (keeping at least the one most recent so a single
/// huge texture can't leave the user with no undo at all).
struct SmartState {
    settings: crate::bake::BakeSettings,
    /// The finished bake of the current mesh's geometry.
    maps: Option<Arc<crate::bake::BakedMaps>>,
    job: Option<BakeJob>,
    /// Built-ins first, then the user's presets.
    library: Vec<crate::smart::SmartMaterial>,
    selected: usize,
    /// Working copy of the selected material: edits stay here until applied
    /// or saved, and reselecting reloads it from the library.
    draft: crate::smart::SmartMaterial,
    save_name: String,
    preview_map: crate::bake::BakedMap,
    /// Thumbnail of `preview_map`, keyed by the map it shows and the bake it
    /// came from.
    preview: Option<(crate::bake::BakedMap, usize, TextureHandle)>,
    /// Armed delete of the selected user preset (the button reads "Confirm?").
    confirm_delete: bool,
}

struct BakeJob {
    handle: std::thread::JoinHandle<Option<crate::bake::BakedMaps>>,
    progress: Arc<crate::bake::BakeProgress>,
    /// Apply the draft once the bake lands ("Bake & Apply").
    apply_after: bool,
}

impl SmartState {
    fn new() -> Self {
        let library = smart_library();
        let draft = library[0].clone();
        Self {
            settings: crate::bake::BakeSettings::default(),
            maps: None,
            job: None,
            save_name: draft.name.clone(),
            library,
            selected: 0,
            draft,
            preview_map: crate::bake::BakedMap::Ao,
            preview: None,
            confirm_delete: false,
        }
    }

    /// Drops the bake (and any bake in flight) when the geometry it was made
    /// from goes away.
    fn invalidate(&mut self) {
        if let Some(job) = self.job.take() {
            // The worker exits at its next row; nothing waits for it.
            job.progress.cancel();
        }
        self.maps = None;
        self.preview = None;
    }

    fn select(&mut self, i: usize) {
        if let Some(m) = self.library.get(i) {
            self.selected = i;
            self.draft = m.clone();
            self.save_name = m.name.clone();
            self.confirm_delete = false;
        }
    }
}

fn smart_presets_dir() -> std::path::PathBuf {
    crate::smart::user_dir(&user_config_dir())
}

fn smart_library() -> Vec<crate::smart::SmartMaterial> {
    let mut lib = crate::smart::builtin_materials();
    lib.extend(crate::smart::load_user_materials(&smart_presets_dir()));
    lib
}

struct EditHistory {
    undo: Vec<LayerStackSnapshot>,
    redo: Vec<LayerStackSnapshot>,
    limit: usize,
    undo_bytes: u64,
    redo_bytes: u64,
    /// Bumped by every record, undo and redo; never reset. Crash recovery
    /// compares it against the count at its last save to tell whether there
    /// is anything new to autosave.
    edits: u64,
}

impl EditHistory {
    fn new(limit: usize) -> Self {
        Self {
            undo: Vec::new(),
            redo: Vec::new(),
            limit: limit.max(1),
            undo_bytes: 0,
            redo_bytes: 0,
            edits: 0,
        }
    }

    fn record(&mut self, snap: LayerStackSnapshot) {
        self.edits += 1;
        self.undo_bytes += snap.footprint_bytes();
        self.undo.push(snap);
        self.evict_oldest();
        self.redo.clear();
        self.redo_bytes = 0;
    }

    /// Drops the oldest undo states until both the count limit and the byte
    /// budget hold; the most recent snapshot is always kept.
    fn evict_oldest(&mut self) {
        while self.undo.len() > 1
            && (self.undo.len() > self.limit || self.undo_bytes > UNDO_MEM_BUDGET)
        {
            if let Some(oldest) = self.undo.first() {
                self.undo_bytes -= oldest.footprint_bytes();
            }
            self.undo.remove(0);
        }
    }

    fn can_undo(&self) -> bool {
        !self.undo.is_empty()
    }

    fn can_redo(&self) -> bool {
        !self.redo.is_empty()
    }

    /// Pops the state to restore to, pushing `current` onto the redo stack.
    fn undo(&mut self, current: LayerStackSnapshot) -> Option<LayerStackSnapshot> {
        let snap = self.undo.pop()?;
        self.edits += 1;
        self.undo_bytes -= snap.footprint_bytes();
        self.redo_bytes += current.footprint_bytes();
        self.redo.push(current);
        Some(snap)
    }

    /// Pops the state to restore to, pushing `current` onto the undo stack.
    fn redo(&mut self, current: LayerStackSnapshot) -> Option<LayerStackSnapshot> {
        let snap = self.redo.pop()?;
        self.edits += 1;
        self.redo_bytes -= snap.footprint_bytes();
        self.undo_bytes += current.footprint_bytes();
        self.undo.push(current);
        self.evict_oldest();
        Some(snap)
    }

    fn clear(&mut self) {
        self.undo.clear();
        self.redo.clear();
        self.undo_bytes = 0;
        self.redo_bytes = 0;
    }
}

fn snapshot_of(mesh: &MeshData) -> LayerStackSnapshot {
    LayerStackSnapshot {
        layers: mesh
            .layers
            .iter()
            .map(|l| LayerSnapshot {
                name: l.name.clone(),
                visible: l.visible,
                locked: l.locked,
                opacity: l.opacity,
                blend: l.blend,
                roughness: l.roughness,
                metallic: l.metallic,
                emissive: l.emissive,
                ambient_occlusion: l.ambient_occlusion,
                height: l.height,
                bump_strength: l.bump_strength,
                clearcoat: l.clearcoat,
                clearcoat_roughness: l.clearcoat_roughness,
                specular_ior: l.specular_ior,
                emissive_color: l.emissive_color,
                texture: l.texture.clone(),
                mask: l.mask.clone(),
                mask_enabled: l.mask_enabled,
                decal: l.decal.clone(),
                pattern: l.pattern.clone(),
            })
            .collect(),
        active_layer: mesh.active_layer,
    }
}

/// Persisted UI state (dock layout, tool settings, camera).
#[derive(serde::Serialize, serde::Deserialize)]
struct UiMemory {
    dock: DockState<Panel>,
    panel_visible: Vec<bool>,
    active_tool: usize,
    channels: [bool; 6],
    brush_size: f32,
    brush_hardness: f32,
    brush_opacity: f32,
    brush_spacing: f32,
    brush_color: [u8; 4],
    show_uv_overlay: bool,
    show_uv_checker_3d: bool,
    show_uv_grid_3d: bool,
    /// The brush footprint (shape + rotation/flip; the sprite itself is not
    /// persisted since it lives in the user's filesystem).
    brush_shape: u8,
    brush_rotation: f32,
    brush_flip_x: bool,
    brush_flip_y: bool,
    /// [`crate::brush::PatternLock`] as a `u8` (0 = Dab, 1 = Aligned).
    /// Defaults on older configs that predate pattern-lock.
    #[serde(default)]
    brush_pattern_lock: u8,
    /// Texture-repeat multiplier + fixed-size lock for sprite/texture brushes.
    /// Defaults (scale) on configs that predate texture-size controls.
    #[serde(default)]
    brush_texture_scale: f32,
    #[serde(default)]
    brush_texture_locked: bool,
    material: crate::render::Material,
    show_tool_strip: bool,
    camera: Option<CameraState>,
    /// Theme preference as a `u8` (0 = System, 1 = Dark, 2 = Light). Defaults
    /// on older configs that predate Preferences.
    #[serde(default)]
    theme: u8,
    /// Remappable shortcut layout. Defaults on older configs.
    #[serde(default, deserialize_with = "shortcuts_or_default")]
    shortcuts: Shortcuts,
    /// Fixed-region layout. Defaults on configs from the docking-UI era.
    #[serde(default)]
    layout: LayoutMemory,
    #[serde(default)]
    secondary_color: Option<[u8; 4]>,
    /// Library brush last picked, as (name, category), so a texture brush
    /// comes back with its texture instead of as an empty shape.
    #[serde(default)]
    brush_entry: Option<(String, String)>,
    /// `None` on configs that predate the setting: on.
    #[serde(default)]
    show_pixel_grid: Option<bool>,
    #[serde(default)]
    clip_2d_to_island: Option<bool>,
}

/// Decode `Shortcuts`, falling back to the stock defaults if the stored blob
/// is absent, older/corrupt (pre-map format was positional and mis-reordered
/// on upgrade), or otherwise unreadable — so a bad shortcuts section can never
/// wipe the rest of the UI layout.
fn shortcuts_or_default<'de, D>(d: D) -> Result<Shortcuts, D::Error>
where
    D: serde::Deserializer<'de>,
{
    Ok(<Shortcuts as serde::Deserialize>::deserialize(d).unwrap_or_default())
}

#[derive(serde::Serialize, serde::Deserialize)]
struct CameraState {
    eye: [f32; 3],
    target: [f32; 3],
    radius: f32,
    /// Orthographic projection flag (nav-gizmo axis views). Defaults on older
    /// configs that predate the gizmo.
    #[serde(default)]
    ortho: bool,
}

/// The app's UI chrome theme, chosen in Preferences (persisted as a `u8`).
#[derive(Clone, Copy, PartialEq, Eq, Debug, Default)]
enum ThemePref {
    /// Follow the OS light/dark preference.
    #[default]
    System,
    Dark,
    Light,
}

/// Category shown in the Preferences panel's tabbed layout (transient UI
/// state — which page the user is on, not a persisted preference).
#[derive(Clone, Copy, PartialEq, Eq, Debug, Default)]
enum PrefsTab {
    /// Theme selection (System / Dark / Light).
    #[default]
    Appearance,
    /// Viewport / canvas display toggles.
    Viewport,
    /// Remappable keyboard shortcuts.
    Shortcuts,
}

/// The one accent: a calm blue for selection and the primary action. Neutral
/// greys carry everything else, so painted colours are the loudest thing on
/// screen.
pub const ACCENT: egui::Color32 = egui::Color32::from_rgb(86, 140, 228);
pub const ACCENT_DIM: egui::Color32 = egui::Color32::from_rgb(62, 104, 176);
/// Text and icons drawn on the accent.
pub const ON_ACCENT: egui::Color32 = egui::Color32::WHITE;

/// Shared corner radii so every panel, card and pill agrees.
pub const RADIUS_CARD: u8 = 6;
pub const RADIUS_CONTROL: u8 = 5;

/// Theme-aware colors for the app's custom-painted "chrome" — the toolbar,
/// viewport overlays, tool strip, layer cards and canvases. egui's stock
/// widgets follow [`blender_dark_visuals`] / [`blender_light_visuals`]; this is
/// the matching palette for everything drawn by hand, so both themes read as
/// intentional instead of only the dark one working.
#[derive(Clone, Copy)]
pub struct UiPalette {
    pub dark: bool,
    /// Toolbar / menu frame background and its text.
    pub chrome_text: egui::Color32,
    pub chrome_text_weak: egui::Color32,
    /// Panel list cards (layers, brush grid, palette).
    pub card: egui::Color32,
    pub card_active: egui::Color32,
    pub card_border: egui::Color32,
    pub card_border_active: egui::Color32,
    /// Recessed image wells (texture canvas, thumbnail backdrops).
    pub well: egui::Color32,
    pub well_border: egui::Color32,
    /// Translucent floating chrome over the viewport.
    /// Tool-strip buttons.
    pub warn: egui::Color32,
    pub checker_a: egui::Color32,
    pub checker_b: egui::Color32,
    pub axis_x: egui::Color32,
    pub axis_y: egui::Color32,
    pub axis_z: egui::Color32,
    /// Window background showing through the gaps between areas.
    pub gap: egui::Color32,
    /// Area body (properties, layers, rails) and area headers.
    pub area: egui::Color32,
    pub header: egui::Color32,
    /// Collapsible panels inside an area.
    pub panel: egui::Color32,
    pub panel_header_hover: egui::Color32,
    /// Number fields / buttons, and a field's value fill.
    pub field: egui::Color32,
    pub field_hover: egui::Color32,
    pub field_fill: egui::Color32,
    /// A selected row, tab or tile: lifted warm grey (the accent marks it).
    pub selected: egui::Color32,
    /// Faint accent wash behind a field's value.
    pub value_wash: egui::Color32,
}

impl UiPalette {
    pub fn of(ui: &Ui) -> Self {
        Self::for_dark(ui.visuals().dark_mode)
    }

    pub fn for_dark(dark: bool) -> Self {
        if dark {
            Self {
                dark,
                // Neutral graphite: no tint, so painted colours read true.
                chrome_text: egui::Color32::from_rgb(226, 226, 228),
                chrome_text_weak: egui::Color32::from_rgb(148, 148, 154),
                card: egui::Color32::from_rgb(40, 40, 43),
                card_active: egui::Color32::from_rgb(52, 55, 62),
                card_border: egui::Color32::from_rgb(52, 52, 56),
                card_border_active: ACCENT,
                well: egui::Color32::from_rgb(24, 24, 26),
                well_border: egui::Color32::from_rgb(48, 48, 52),
                warn: egui::Color32::from_rgb(232, 160, 72),
                checker_a: egui::Color32::from_gray(92),
                checker_b: egui::Color32::from_gray(76),
                axis_x: egui::Color32::from_rgb(232, 72, 84),
                axis_y: egui::Color32::from_rgb(120, 196, 72),
                axis_z: egui::Color32::from_rgb(72, 136, 232),
                gap: egui::Color32::from_rgb(22, 22, 24),
                area: egui::Color32::from_rgb(33, 33, 36),
                header: egui::Color32::from_rgb(33, 33, 36),
                panel: egui::Color32::from_rgb(33, 33, 36),
                panel_header_hover: egui::Color32::from_rgb(41, 41, 45),
                field: egui::Color32::from_rgb(45, 45, 49),
                field_hover: egui::Color32::from_rgb(54, 54, 59),
                field_fill: ACCENT,
                selected: egui::Color32::from_rgb(56, 58, 65),
                value_wash: egui::Color32::from_rgb(68, 70, 78),
            }
        } else {
            Self {
                dark,
                chrome_text: egui::Color32::from_rgb(38, 42, 50),
                chrome_text_weak: egui::Color32::from_rgb(104, 110, 121),
                card: egui::Color32::from_rgb(237, 239, 243),
                card_active: egui::Color32::from_rgb(220, 226, 236),
                card_border: egui::Color32::from_rgb(208, 212, 220),
                card_border_active: egui::Color32::from_rgb(150, 178, 205),
                well: egui::Color32::from_rgb(198, 202, 210),
                well_border: egui::Color32::from_rgb(172, 177, 187),
                warn: egui::Color32::from_rgb(176, 112, 32),
                checker_a: egui::Color32::from_gray(211),
                checker_b: egui::Color32::from_gray(190),
                axis_x: egui::Color32::from_rgb(214, 54, 72),
                axis_y: egui::Color32::from_rgb(54, 170, 74),
                axis_z: egui::Color32::from_rgb(52, 116, 214),
                gap: egui::Color32::from_gray(150),
                area: egui::Color32::from_gray(214),
                header: egui::Color32::from_gray(200),
                panel: egui::Color32::from_gray(224),
                panel_header_hover: egui::Color32::from_gray(196),
                field: egui::Color32::from_gray(245),
                field_hover: egui::Color32::from_gray(255),
                field_fill: ACCENT_DIM,
                selected: egui::Color32::from_rgb(210, 220, 236),
                value_wash: egui::Color32::from_rgb(214, 220, 232),
            }
        }
    }
}

fn dark_shadows(dark: bool) -> (egui::epaint::Shadow, egui::epaint::Shadow) {
    use egui::epaint::Shadow;
    if dark {
        (
            Shadow {
                offset: [0, 10],
                blur: 28,
                spread: 0,
                color: egui::Color32::from_black_alpha(130),
            },
            Shadow {
                offset: [0, 6],
                blur: 18,
                spread: 0,
                color: egui::Color32::from_black_alpha(110),
            },
        )
    } else {
        (
            Shadow {
                offset: [0, 8],
                blur: 24,
                spread: 0,
                color: egui::Color32::from_black_alpha(38),
            },
            Shadow {
                offset: [0, 5],
                blur: 16,
                spread: 0,
                color: egui::Color32::from_black_alpha(30),
            },
        )
    }
}

pub fn blender_dark_visuals() -> egui::Visuals {
    // The studio palette for stock egui widgets (combo boxes, menus,
    // tooltips, text boxes, scroll bars) so they match the custom ones.
    let mut v = egui::Visuals::dark();
    let pal = UiPalette::for_dark(true);
    let rgb = egui::Color32::from_rgb;
    let r = egui::CornerRadius::same(RADIUS_CONTROL);
    v.panel_fill = pal.area;
    v.window_fill = rgb(38, 38, 42); // menus, tooltips, dialogs
    v.faint_bg_color = pal.card;
    v.extreme_bg_color = pal.well; // text fields
    v.code_bg_color = pal.well;
    v.hyperlink_color = ACCENT;
    v.warn_fg_color = pal.warn;

    v.widgets.noninteractive.bg_fill = pal.area;
    v.widgets.noninteractive.weak_bg_fill = pal.area;
    v.widgets.noninteractive.bg_stroke = egui::Stroke::new(1.0, rgb(48, 48, 52)); // separators
    v.widgets.noninteractive.fg_stroke = egui::Stroke::new(1.0, pal.chrome_text);
    v.widgets.noninteractive.corner_radius = r;

    // bg_fill: checkbox boxes, slider rails, scroll handles;
    // weak_bg_fill: button / combo backgrounds.
    v.widgets.inactive.bg_fill = pal.field;
    v.widgets.inactive.weak_bg_fill = pal.field;
    v.widgets.inactive.bg_stroke = egui::Stroke::NONE;
    v.widgets.inactive.fg_stroke = egui::Stroke::new(1.0, pal.chrome_text);
    v.widgets.inactive.corner_radius = r;

    v.widgets.hovered.bg_fill = pal.field_hover;
    v.widgets.hovered.weak_bg_fill = pal.field_hover;
    v.widgets.hovered.bg_stroke = egui::Stroke::NONE;
    v.widgets.hovered.fg_stroke = egui::Stroke::new(1.0, rgb(246, 246, 248));
    v.widgets.hovered.corner_radius = r;
    v.widgets.hovered.expansion = 0.0;

    v.widgets.active.bg_fill = pal.selected;
    v.widgets.active.weak_bg_fill = pal.selected;
    v.widgets.active.bg_stroke = egui::Stroke::NONE;
    v.widgets.active.fg_stroke = egui::Stroke::new(1.0, rgb(246, 246, 248));
    v.widgets.active.corner_radius = r;
    v.widgets.active.expansion = 0.0;

    v.widgets.open.bg_fill = pal.selected;
    v.widgets.open.weak_bg_fill = pal.selected;
    v.widgets.open.bg_stroke = egui::Stroke::NONE;
    v.widgets.open.fg_stroke = egui::Stroke::new(1.0, rgb(246, 246, 248));
    v.widgets.open.corner_radius = r;

    v.selection.bg_fill = egui::Color32::from_rgba_unmultiplied(86, 140, 228, 110);
    v.selection.stroke = egui::Stroke::new(1.0, egui::Color32::WHITE);

    v.window_corner_radius = egui::CornerRadius::same(8);
    v.menu_corner_radius = egui::CornerRadius::same(6);
    v.window_stroke = egui::Stroke::new(1.0, rgb(54, 54, 58));
    v.text_cursor.stroke = egui::Stroke::new(1.5, ACCENT);
    v.popup_shadow = egui::epaint::Shadow {
        offset: [0, 8],
        blur: 24,
        spread: 0,
        color: egui::Color32::from_black_alpha(140),
    };
    v.window_shadow = egui::epaint::Shadow {
        offset: [0, 14],
        blur: 40,
        spread: 0,
        color: egui::Color32::from_black_alpha(160),
    };
    v
}

/// Blender's menu look for every dropdown menu (menu bar, "…" menus):
/// transparent items that highlight in the accent blue with white text,
/// 20px rows, a little side padding.
pub fn blender_menu_style(style: &mut egui::Style) {
    let dark = style.visuals.dark_mode;
    let hover = if dark {
        egui::Color32::from_rgb(56, 58, 65)
    } else {
        egui::Color32::from_rgb(210, 220, 236)
    };
    style.spacing.button_padding = egui::vec2(12.0, 4.0);
    style.spacing.item_spacing.y = 1.0;
    style.spacing.interact_size.y = 24.0;
    style.spacing.menu_margin = egui::Margin::same(6);
    for w in [
        &mut style.visuals.widgets.inactive,
        &mut style.visuals.widgets.hovered,
        &mut style.visuals.widgets.active,
        &mut style.visuals.widgets.open,
    ] {
        w.bg_stroke = egui::Stroke::NONE;
        w.corner_radius = egui::CornerRadius::same(5);
    }
    style.visuals.widgets.inactive.weak_bg_fill = egui::Color32::TRANSPARENT;
    style.visuals.widgets.hovered.weak_bg_fill = hover;
    style.visuals.widgets.open.weak_bg_fill = hover;
}

pub fn blender_light_visuals() -> egui::Visuals {
    let mut v = egui::Visuals::light();
    v.panel_fill = egui::Color32::from_rgb(241, 242, 246);
    v.window_fill = egui::Color32::from_rgb(233, 235, 240);
    v.faint_bg_color = egui::Color32::from_rgb(248, 248, 250);
    v.extreme_bg_color = egui::Color32::from_rgb(214, 217, 224);
    v.code_bg_color = egui::Color32::from_rgb(238, 239, 243);

    v.widgets.noninteractive.bg_fill = egui::Color32::from_rgb(233, 235, 240);
    v.widgets.noninteractive.weak_bg_fill = egui::Color32::from_rgb(239, 240, 244);
    v.widgets.noninteractive.bg_stroke =
        egui::Stroke::new(1.0, egui::Color32::from_rgb(214, 217, 224));
    v.widgets.noninteractive.fg_stroke =
        egui::Stroke::new(1.0, egui::Color32::from_rgb(96, 100, 110));
    v.widgets.noninteractive.corner_radius = egui::CornerRadius::same(RADIUS_CONTROL);

    v.widgets.inactive.bg_fill = egui::Color32::from_rgb(226, 228, 234);
    v.widgets.inactive.weak_bg_fill = egui::Color32::from_rgb(233, 235, 240);
    v.widgets.inactive.bg_stroke = egui::Stroke::new(1.0, egui::Color32::from_rgb(206, 209, 217));
    v.widgets.inactive.fg_stroke = egui::Stroke::new(1.0, egui::Color32::from_rgb(46, 49, 56));
    v.widgets.inactive.corner_radius = egui::CornerRadius::same(RADIUS_CONTROL);

    v.widgets.hovered.bg_fill = egui::Color32::from_rgb(202, 207, 216);
    v.widgets.hovered.weak_bg_fill = egui::Color32::from_rgb(211, 215, 223);
    v.widgets.hovered.bg_stroke = egui::Stroke::new(1.0, egui::Color32::from_rgb(178, 184, 195));
    v.widgets.hovered.fg_stroke = egui::Stroke::new(1.0, egui::Color32::BLACK);
    v.widgets.hovered.corner_radius = egui::CornerRadius::same(RADIUS_CONTROL);

    v.widgets.active.bg_fill = ACCENT_DIM;
    v.widgets.active.weak_bg_fill = ACCENT_DIM;
    v.widgets.active.bg_stroke = egui::Stroke::new(1.0, ACCENT_DIM);
    v.widgets.active.fg_stroke = egui::Stroke::new(1.0, ON_ACCENT);
    v.widgets.active.corner_radius = egui::CornerRadius::same(RADIUS_CONTROL);

    v.widgets.open.bg_fill = egui::Color32::from_rgb(233, 235, 240);
    v.widgets.open.corner_radius = egui::CornerRadius::same(RADIUS_CONTROL);

    v.selection.bg_fill = egui::Color32::from_rgba_unmultiplied(86, 140, 228, 90);
    v.selection.stroke = egui::Stroke::new(1.0, egui::Color32::BLACK);

    v.window_corner_radius = egui::CornerRadius::same(RADIUS_CARD);
    v.menu_corner_radius = egui::CornerRadius::same(RADIUS_CARD);
    v.window_stroke = egui::Stroke::new(1.0, egui::Color32::from_rgb(200, 203, 211));
    v.text_cursor.stroke = egui::Stroke::new(2.0, ACCENT_DIM);
    (v.window_shadow, v.popup_shadow) = dark_shadows(false);

    v
}

/// UI typeface: Noto Sans (SIL OFL 1.1, `assets/fonts/NotoSans-OFL.txt`) in
/// front of egui's defaults, which stay as fallbacks for symbols and emoji.
fn install_fonts(ctx: &egui::Context) {
    let mut fonts = egui::FontDefinitions::default();
    let font = |bytes: &'static [u8]| std::sync::Arc::new(egui::FontData::from_static(bytes));
    fonts.font_data.insert(
        "noto_sans".to_owned(),
        font(include_bytes!("../assets/fonts/NotoSans-Regular.ttf")),
    );
    // Static instances cut from Inter 4 (SIL OFL 1.1): the text cut at a
    // slightly heavier 450 weight, which holds up light-on-dark at small
    // sizes, and the tighter Display cut in SemiBold for titles.
    fonts.font_data.insert(
        "inter_text".to_owned(),
        font(include_bytes!("../assets/fonts/Inter-Text.ttf")),
    );
    fonts.font_data.insert(
        "inter_display".to_owned(),
        font(include_bytes!("../assets/fonts/Inter-DisplaySemiBold.ttf")),
    );
    if let Some(family) = fonts.families.get_mut(&egui::FontFamily::Proportional) {
        family.insert(0, "noto_sans".to_owned());
        family.insert(0, "inter_text".to_owned());
    }
    let mut display = vec!["inter_display".to_owned(), "inter_text".to_owned(), "noto_sans".to_owned()];
    if let Some(rest) = fonts.families.get(&egui::FontFamily::Proportional) {
        display.extend(rest.iter().filter(|f| !display.contains(f)).cloned().collect::<Vec<_>>());
    }
    fonts
        .families
        .insert(egui::FontFamily::Name(DISPLAY_FONT.into()), display);
    ctx.set_fonts(fonts);
}

/// Font family name of the title face (Inter Display SemiBold).
pub const DISPLAY_FONT: &str = "display";

/// A title-face font id.
pub fn display_font(size: f32) -> egui::FontId {
    egui::FontId::new(size, egui::FontFamily::Name(DISPLAY_FONT.into()))
}

fn apply_theme(ctx: &egui::Context, pref: ThemePref) {
    let (theme, visuals) = match pref {
        ThemePref::Light => (egui::Theme::Light, blender_light_visuals()),
        ThemePref::Dark | ThemePref::System => (egui::Theme::Dark, blender_dark_visuals()),
    };
    ctx.set_theme(theme);
    ctx.set_visuals_of(theme, visuals);
    ctx.style_mut_of(theme, |style| {
        // One spacing scale for the whole app: comfortable hit targets, a
        // uniform gutter, and a consistent default slider width (panels may
        // narrow it). Kept compact so selection highlights fit inside cards.
        // Blender's compact scale: 20px rows, 2px between rows, Inter 12px.
        style.spacing.item_spacing = egui::vec2(6.0, 4.0);
        style.spacing.button_padding = egui::vec2(12.0, 4.0);
        style.spacing.interact_size = egui::vec2(36.0, 24.0);
        style.spacing.slider_width = 120.0;
        style.spacing.combo_width = 132.0;
        style.spacing.indent = 16.0;
        style.spacing.menu_margin = egui::Margin::same(4);
        style.spacing.window_margin = egui::Margin::same(10);
        style.spacing.icon_width = 14.0;
        style.spacing.icon_width_inner = 8.0;
        style.spacing.scroll = egui::style::ScrollStyle::thin();
        style.interaction.tooltip_delay = 0.45;
        use egui::{FontFamily, FontId, TextStyle};
        style.text_styles = [
            (TextStyle::Small, FontId::new(11.0, FontFamily::Proportional)),
            (TextStyle::Body, FontId::new(12.5, FontFamily::Proportional)),
            (TextStyle::Button, FontId::new(12.5, FontFamily::Proportional)),
            (TextStyle::Heading, display_font(14.0)),
            (TextStyle::Monospace, FontId::new(12.0, FontFamily::Monospace)),
        ]
        .into();
    });
}

/// A remappable keyboard binding. The key is stored as its index into
/// [`egui::Key::ALL`] (egui's `Key` only serializes behind its `serde`
/// feature) and the modifiers as plain bits, so a bind round-trips through the
/// persisted UI config.
#[derive(Clone, Copy, PartialEq, Eq, Debug, serde::Serialize, serde::Deserialize)]
struct KeyBind {
    /// Index into [`egui::Key::ALL`]; `usize::MAX` = unbound.
    key: usize,
    ctrl: bool,
    shift: bool,
    alt: bool,
    /// Command (⌘ on macOS); mirrors Ctrl on Windows/Linux.
    command: bool,
    /// The Mac ⌘ key specifically (false on other platforms).
    mac_cmd: bool,
}

impl KeyBind {
    fn unbound() -> Self {
        Self {
            key: usize::MAX,
            ctrl: false,
            shift: false,
            alt: false,
            command: false,
            mac_cmd: false,
        }
    }

    fn new(key: egui::Key, modifiers: egui::Modifiers) -> Self {
        Self {
            key: egui::Key::ALL
                .iter()
                .position(|k| *k == key)
                .unwrap_or(usize::MAX),
            ctrl: modifiers.ctrl,
            shift: modifiers.shift,
            alt: modifiers.alt,
            command: modifiers.command,
            mac_cmd: modifiers.mac_cmd,
        }
    }

    /// Ctrl/Meta (and never Shift/Alt) — the classic "Ctrl+<key>" binding.
    fn ctrl(key: egui::Key) -> Self {
        Self::new(
            key,
            egui::Modifiers {
                ctrl: true,
                shift: false,
                alt: false,
                command: true,
                mac_cmd: false,
            },
        )
    }

    /// Ctrl/Meta+Shift+<key>.
    fn ctrl_shift(key: egui::Key) -> Self {
        Self::new(
            key,
            egui::Modifiers {
                ctrl: true,
                shift: true,
                alt: false,
                command: true,
                mac_cmd: false,
            },
        )
    }

    fn is_bound(&self) -> bool {
        self.key < egui::Key::ALL.len()
    }

    fn key_of(&self) -> egui::Key {
        egui::Key::ALL
            .get(self.key)
            .copied()
            .unwrap_or(egui::Key::A)
    }

    fn modifiers_of(&self) -> egui::Modifiers {
        egui::Modifiers {
            ctrl: self.ctrl,
            shift: self.shift,
            alt: self.alt,
            command: self.command,
            mac_cmd: self.mac_cmd,
        }
    }

    fn label(&self) -> String {
        if !self.is_bound() {
            return "None".to_string();
        }
        let mut parts: Vec<String> = Vec::new();
        if self.command && !self.ctrl {
            parts.push("Cmd".to_string());
        } else if self.ctrl {
            parts.push("Ctrl".to_string());
        }
        if self.alt {
            parts.push("Alt".to_string());
        }
        if self.shift {
            parts.push("Shift".to_string());
        }
        parts.push(key_name(self.key_of()));
        // Space-separated like Blender ("Ctrl Shift ]"), so a "+" key never
        // reads as "Ctrl++".
        parts.join(" ")
    }
}

fn key_name(key: egui::Key) -> String {
    // "]" rather than "CloseBracket".
    key.symbol_or_name().to_string()
}

/// Exposed, remappable actions. The actual key layout is user-configurable from
/// Preferences; defaults match the historic hard-coded keys.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum ShortcutAction {
    /// Open a .gltf/.glb model.
    OpenModel,
    /// Open a .pixforge project file.
    OpenProject,
    /// Save the current project.
    SaveProject,
    /// Load an environment/skybox HDRI.
    OpenEnvironment,
    /// Select the Brush tool.
    SelectBrush,
    /// Select the Eraser tool.
    SelectEraser,
    /// Select the Fill tool.
    SelectFill,
    /// Select the Pick (eyedropper) tool.
    SelectPicker,
    /// Select the Rect stamp tool.
    SelectRect,
    /// Increase the brush size.
    BrushSizeUp,
    /// Decrease the brush size.
    BrushSizeDown,
    /// Increase the brush opacity.
    BrushOpacityUp,
    /// Decrease the brush opacity.
    BrushOpacityDown,
    /// 3D viewport T-bar (tool strip).
    ToggleTools3d,
    /// Texture editor brush picker strip.
    ToggleTools2d,
    /// Show/hide the 3D viewport overlay bar (UV checker / grid).
    ToggleOverlayBar,
    /// Fit the 3D camera to the model.
    Fit3d,
    /// Fit the 2D canvas to the panel.
    Fit2d,
    /// Redo the last undone edit (checked before Undo — it is a modifier
    /// superset, and egui's logical match ignores the extra Shift).
    Redo,
    /// Undo the last texture edit.
    Undo,
    /// Swap the primary and secondary brush colors.
    SwapColors,
    /// Open the Preferences window.
    Preferences,
}

impl ShortcutAction {
    const ALL: [Self; 22] = [
        Self::OpenModel,
        Self::OpenProject,
        Self::SaveProject,
        Self::OpenEnvironment,
        Self::SelectBrush,
        Self::SelectEraser,
        Self::SelectFill,
        Self::SelectPicker,
        Self::SelectRect,
        Self::BrushSizeUp,
        Self::BrushSizeDown,
        Self::BrushOpacityUp,
        Self::BrushOpacityDown,
        Self::ToggleTools3d,
        Self::ToggleTools2d,
        Self::ToggleOverlayBar,
        Self::Fit3d,
        Self::Fit2d,
        Self::Redo,
        Self::Undo,
        Self::SwapColors,
        Self::Preferences,
    ];

    fn category(self) -> &'static str {
        match self {
            Self::OpenModel | Self::OpenProject | Self::SaveProject | Self::OpenEnvironment => {
                "File"
            }
            Self::SelectBrush
            | Self::SelectEraser
            | Self::SelectFill
            | Self::SelectPicker
            | Self::SelectRect => "Tools",
            Self::BrushSizeUp
            | Self::BrushSizeDown
            | Self::BrushOpacityUp
            | Self::BrushOpacityDown
            | Self::SwapColors => "Brush",
            Self::ToggleTools3d
            | Self::ToggleTools2d
            | Self::ToggleOverlayBar
            | Self::Fit3d
            | Self::Fit2d => "Viewport",
            Self::Undo | Self::Redo | Self::Preferences => "Edit",
        }
    }

    fn label(self) -> &'static str {
        match self {
            Self::OpenModel => "Open Model…",
            Self::OpenProject => "Open Project…",
            Self::SaveProject => "Save Project…",
            Self::OpenEnvironment => "Open Environment…",
            Self::SelectBrush => "Select Brush",
            Self::SelectEraser => "Select Eraser",
            Self::SelectFill => "Select Fill",
            Self::SelectPicker => "Select Pick",
            Self::SelectRect => "Select Rect",
            Self::BrushSizeUp => "Brush size up",
            Self::BrushSizeDown => "Brush size down",
            Self::BrushOpacityUp => "Brush opacity up",
            Self::BrushOpacityDown => "Brush opacity down",
            Self::ToggleTools3d => "Toggle 3D tools bar",
            Self::ToggleTools2d => "Toggle 2D tools bar",
            Self::ToggleOverlayBar => "Toggle UV checker (3D)",
            Self::Fit3d => "Fit camera (3D)",
            Self::Fit2d => "Fit canvas (2D)",
            Self::Undo => "Undo",
            Self::Redo => "Redo",
            Self::SwapColors => "Swap colors",
            Self::Preferences => "Preferences…",
        }
    }

    fn description(self) -> &'static str {
        match self {
            Self::OpenModel => "Open a .gltf/.glb model from disk",
            Self::OpenProject => "Open a saved .pixforge project (geometry + all layers)",
            Self::SaveProject => "Save the model geometry and all layers to a .pixforge project",
            Self::OpenEnvironment => "Load an HDR/equirect environment map for the 3D scene",
            Self::SelectBrush => "Activate the brush (paint) tool",
            Self::SelectEraser => "Activate the eraser tool",
            Self::SelectFill => "Activate the fill (bucket) tool",
            Self::SelectPicker => "Activate the pick (eyedropper) tool",
            Self::SelectRect => "Activate the rectangular stamp tool",
            Self::BrushSizeUp => "Increase the brush radius (1/10th of size, min 1 px)",
            Self::BrushSizeDown => "Decrease the brush radius (1/10th of size, min 1 px)",
            Self::BrushOpacityUp => "Increase the brush opacity by 5%",
            Self::BrushOpacityDown => "Decrease the brush opacity by 5%",
            Self::ToggleTools3d => {
                "Show/hide the vertical tool strip over the 3D viewport's left edge"
            }
            Self::ToggleTools2d => "Show/hide the brush picker over the texture editor's left edge",
            Self::ToggleOverlayBar => "Show/hide the UV checker overlay in the 3D viewport",
            Self::Fit3d => "Frame the loaded model in the 3D viewport",
            Self::Fit2d => "Fit the texture atlas to the texture editor panel",
            Self::Undo => "Undo the last texture edit",
            Self::Redo => "Redo the last undone edit",
            Self::SwapColors => "Swap the primary and secondary brush colors",
            Self::Preferences => "Open the Preferences window",
        }
    }

    /// The brush-tool index this action selects, if it is a tool selection.
    fn tool_index(self) -> Option<usize> {
        match self {
            Self::SelectBrush => Some(0),
            Self::SelectEraser => Some(1),
            Self::SelectFill => Some(2),
            Self::SelectPicker => Some(3),
            Self::SelectRect => Some(4),
            _ => None,
        }
    }

    /// Position in [`Self::ALL`], used to index parallel arrays.
    fn index(self) -> usize {
        Self::ALL.iter().position(|a| *a == self).unwrap()
    }

    /// Stable, human-friendly id used as the persistence key. Never rename
    /// these — adding a new one is fine, and old entries simply become unknown
    /// (silently dropped) or unbound-but-defaulted.
    fn serial(self) -> &'static str {
        match self {
            Self::OpenModel => "open_model",
            Self::OpenProject => "open_project",
            Self::SaveProject => "save_project",
            Self::OpenEnvironment => "open_environment",
            Self::SelectBrush => "select_brush",
            Self::SelectEraser => "select_eraser",
            Self::SelectFill => "select_fill",
            Self::SelectPicker => "select_picker",
            Self::SelectRect => "select_rect",
            Self::BrushSizeUp => "brush_size_up",
            Self::BrushSizeDown => "brush_size_down",
            Self::BrushOpacityUp => "brush_opacity_up",
            Self::BrushOpacityDown => "brush_opacity_down",
            Self::ToggleTools3d => "toggle_tools_3d",
            Self::ToggleTools2d => "toggle_tools_2d",
            Self::ToggleOverlayBar => "toggle_overlay_bar",
            Self::Fit3d => "fit_3d",
            Self::Fit2d => "fit_2d",
            Self::Undo => "undo",
            Self::Redo => "redo",
            Self::SwapColors => "swap_colors",
            Self::Preferences => "preferences",
        }
    }

    fn from_serial(s: &str) -> Option<Self> {
        Self::ALL.iter().copied().find(|a| a.serial() == s)
    }
}

/// The persisted shortcut layout (serialized as a *named map* of action id →
/// binding).
///
/// msgpack's struct encoding is positional, so a plain derived struct would
/// silently mis-assign stored bindings whenever fields were added or moved
/// between builds. A keyed map avoids that entirely: adding actions later is
/// backward compatible, unknown keys are ignored, and any action the stored
/// map does not mention falls back to its default binding.
#[derive(Clone, Debug, PartialEq, Eq)]
struct Shortcuts {
    open_model: KeyBind,
    open_project: KeyBind,
    save_project: KeyBind,
    open_environment: KeyBind,
    select_brush: KeyBind,
    select_eraser: KeyBind,
    select_fill: KeyBind,
    select_picker: KeyBind,
    select_rect: KeyBind,
    brush_size_up: KeyBind,
    brush_size_down: KeyBind,
    brush_opacity_up: KeyBind,
    brush_opacity_down: KeyBind,
    toggle_tools_3d: KeyBind,
    toggle_tools_2d: KeyBind,
    toggle_overlay_bar: KeyBind,
    fit_3d: KeyBind,
    fit_2d: KeyBind,
    undo: KeyBind,
    redo: KeyBind,
    swap_colors: KeyBind,
    preferences: KeyBind,
}

impl Shortcuts {
    /// A fresh layout with every action unbound (used as the base when reading
    /// a partial/older map from disk).
    fn default_binds_unset() -> Self {
        Self {
            open_model: KeyBind::unbound(),
            open_project: KeyBind::unbound(),
            save_project: KeyBind::unbound(),
            open_environment: KeyBind::unbound(),
            select_brush: KeyBind::unbound(),
            select_eraser: KeyBind::unbound(),
            select_fill: KeyBind::unbound(),
            select_picker: KeyBind::unbound(),
            select_rect: KeyBind::unbound(),
            brush_size_up: KeyBind::unbound(),
            brush_size_down: KeyBind::unbound(),
            brush_opacity_up: KeyBind::unbound(),
            brush_opacity_down: KeyBind::unbound(),
            toggle_tools_3d: KeyBind::unbound(),
            toggle_tools_2d: KeyBind::unbound(),
            toggle_overlay_bar: KeyBind::unbound(),
            fit_3d: KeyBind::unbound(),
            fit_2d: KeyBind::unbound(),
            undo: KeyBind::unbound(),
            redo: KeyBind::unbound(),
            swap_colors: KeyBind::unbound(),
            preferences: KeyBind::unbound(),
        }
    }

    fn default_binds() -> Self {
        Self {
            open_model: KeyBind::ctrl(egui::Key::O),
            open_project: KeyBind::ctrl_shift(egui::Key::O),
            save_project: KeyBind::ctrl(egui::Key::S),
            open_environment: KeyBind::unbound(),
            select_brush: KeyBind::new(egui::Key::B, egui::Modifiers::NONE),
            select_eraser: KeyBind::new(egui::Key::E, egui::Modifiers::NONE),
            select_fill: KeyBind::new(egui::Key::G, egui::Modifiers::NONE),
            select_picker: KeyBind::new(egui::Key::I, egui::Modifiers::NONE),
            select_rect: KeyBind::new(egui::Key::R, egui::Modifiers::NONE),
            brush_size_up: KeyBind::new(egui::Key::CloseBracket, egui::Modifiers::NONE),
            brush_size_down: KeyBind::new(egui::Key::OpenBracket, egui::Modifiers::NONE),
            brush_opacity_up: KeyBind::new(egui::Key::CloseCurlyBracket, egui::Modifiers::SHIFT),
            brush_opacity_down: KeyBind::new(egui::Key::OpenCurlyBracket, egui::Modifiers::SHIFT),
            toggle_tools_3d: KeyBind::new(egui::Key::T, egui::Modifiers::NONE),
            toggle_tools_2d: KeyBind::new(egui::Key::T, egui::Modifiers::NONE),
            toggle_overlay_bar: KeyBind::unbound(),
            fit_3d: KeyBind::new(egui::Key::F, egui::Modifiers::NONE),
            fit_2d: KeyBind::new(egui::Key::F, egui::Modifiers::NONE),
            undo: KeyBind::ctrl(egui::Key::Z),
            redo: KeyBind::ctrl_shift(egui::Key::Z),
            swap_colors: KeyBind::new(egui::Key::X, egui::Modifiers::NONE),
            preferences: KeyBind::ctrl(egui::Key::Comma),
        }
    }

    fn get(&self, action: ShortcutAction) -> &KeyBind {
        match action {
            ShortcutAction::OpenModel => &self.open_model,
            ShortcutAction::OpenProject => &self.open_project,
            ShortcutAction::SaveProject => &self.save_project,
            ShortcutAction::OpenEnvironment => &self.open_environment,
            ShortcutAction::SelectBrush => &self.select_brush,
            ShortcutAction::SelectEraser => &self.select_eraser,
            ShortcutAction::SelectFill => &self.select_fill,
            ShortcutAction::SelectPicker => &self.select_picker,
            ShortcutAction::SelectRect => &self.select_rect,
            ShortcutAction::BrushSizeUp => &self.brush_size_up,
            ShortcutAction::BrushSizeDown => &self.brush_size_down,
            ShortcutAction::BrushOpacityUp => &self.brush_opacity_up,
            ShortcutAction::BrushOpacityDown => &self.brush_opacity_down,
            ShortcutAction::ToggleTools3d => &self.toggle_tools_3d,
            ShortcutAction::ToggleTools2d => &self.toggle_tools_2d,
            ShortcutAction::ToggleOverlayBar => &self.toggle_overlay_bar,
            ShortcutAction::Fit3d => &self.fit_3d,
            ShortcutAction::Fit2d => &self.fit_2d,
            ShortcutAction::Undo => &self.undo,
            ShortcutAction::Redo => &self.redo,
            ShortcutAction::SwapColors => &self.swap_colors,
            ShortcutAction::Preferences => &self.preferences,
        }
    }

    fn get_mut(&mut self, action: ShortcutAction) -> &mut KeyBind {
        match action {
            ShortcutAction::OpenModel => &mut self.open_model,
            ShortcutAction::OpenProject => &mut self.open_project,
            ShortcutAction::SaveProject => &mut self.save_project,
            ShortcutAction::OpenEnvironment => &mut self.open_environment,
            ShortcutAction::SelectBrush => &mut self.select_brush,
            ShortcutAction::SelectEraser => &mut self.select_eraser,
            ShortcutAction::SelectFill => &mut self.select_fill,
            ShortcutAction::SelectPicker => &mut self.select_picker,
            ShortcutAction::SelectRect => &mut self.select_rect,
            ShortcutAction::BrushSizeUp => &mut self.brush_size_up,
            ShortcutAction::BrushSizeDown => &mut self.brush_size_down,
            ShortcutAction::BrushOpacityUp => &mut self.brush_opacity_up,
            ShortcutAction::BrushOpacityDown => &mut self.brush_opacity_down,
            ShortcutAction::ToggleTools3d => &mut self.toggle_tools_3d,
            ShortcutAction::ToggleTools2d => &mut self.toggle_tools_2d,
            ShortcutAction::ToggleOverlayBar => &mut self.toggle_overlay_bar,
            ShortcutAction::Fit3d => &mut self.fit_3d,
            ShortcutAction::Fit2d => &mut self.fit_2d,
            ShortcutAction::Undo => &mut self.undo,
            ShortcutAction::Redo => &mut self.redo,
            ShortcutAction::SwapColors => &mut self.swap_colors,
            ShortcutAction::Preferences => &mut self.preferences,
        }
    }
}

impl Default for Shortcuts {
    fn default() -> Self {
        Self::default_binds()
    }
}

impl serde::Serialize for Shortcuts {
    fn serialize<S: serde::Serializer>(&self, s: S) -> Result<S::Ok, S::Error> {
        use serde::ser::SerializeMap;
        let mut map = s.serialize_map(Some(ShortcutAction::ALL.len()))?;
        for action in ShortcutAction::ALL {
            map.serialize_entry(action.serial(), self.get(action))?;
        }
        map.end()
    }
}

impl<'de> serde::Deserialize<'de> for Shortcuts {
    fn deserialize<D: serde::Deserializer<'de>>(d: D) -> Result<Self, D::Error> {
        struct Vis;
        impl<'de> serde::de::Visitor<'de> for Vis {
            type Value = Shortcuts;
            fn expecting(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
                write!(f, "a map of shortcut action → binding")
            }
            fn visit_map<A: serde::de::MapAccess<'de>>(
                self,
                mut map: A,
            ) -> Result<Self::Value, A::Error> {
                use serde::de::IgnoredAny;
                let mut sc = Shortcuts::default_binds_unset();
                let mut present = vec![false; ShortcutAction::ALL.len()];
                while let Some(key) = map.next_key::<String>()? {
                    match ShortcutAction::from_serial(&key) {
                        Some(action) => {
                            let bind: KeyBind = map.next_value()?;
                            *sc.get_mut(action) = bind;
                            present[action.index()] = true;
                        }
                        // Unknown/obsolete action ids are skipped, not fatal, so
                        // older or newer configs stay readable either way.
                        None => {
                            let _: IgnoredAny = map.next_value()?;
                        }
                    }
                }
                // Any action the stored map did not mention is treated as
                // "never configured": give it its default binding. This is what
                // makes newly added shortcuts appear with sane defaults when an
                // older config is loaded (and unbound-by-choice entries persist,
                // because those exist as explicit map entries).
                let defaults = Shortcuts::default();
                for action in ShortcutAction::ALL {
                    if !present[action.index()] && defaults.get(action).is_bound() {
                        *sc.get_mut(action) = *defaults.get(action);
                    }
                }
                Ok(sc)
            }
        }
        d.deserialize_map(Vis)
    }
}

struct ViewportResources {
    textures: ViewportTextures,
    texture_id: Option<egui::TextureId>,
    camera: Camera,
}

const TOOLS: [&str; 5] = ["Brush", "Eraser", "Fill", "Pick", "Rect"];

fn load_pick_icon(ctx: &egui::Context) -> TextureHandle {
    let bytes: &[u8] = include_bytes!("../assets/pipette.png");
    if let Ok(img) = image::load_from_memory(bytes) {
        if img.width() > 0 && img.height() > 0 {
            let img = img.to_rgba8();
            let color_image = egui::ColorImage::from_rgba_unmultiplied(
                [img.width() as usize, img.height() as usize],
                img.as_raw(),
            );
            return ctx.load_texture("pick_icon", color_image, egui::TextureOptions::LINEAR);
        }
    }
    log::warn!("pick icon could not be decoded; using a transparent placeholder");
    let color_image = egui::ColorImage::from_rgba_unmultiplied([1, 1], &[0, 0, 0, 0]);
    ctx.load_texture("pick_icon", color_image, egui::TextureOptions::LINEAR)
}

/// Shared UI icon textures (lucide, ISC licensed — same source as the pipette
/// icon). Rasterized from white strokes so every use can be tinted to the
/// current theme. Loaded once, lazily, on the first frame that shows them.
#[allow(dead_code)]
#[derive(Clone)]
pub struct IconSet {
    pub eye: TextureHandle,
    pub eye_off: TextureHandle,
    pub lock: TextureHandle,
    pub lock_open: TextureHandle,
    pub grip: TextureHandle,
    pub plus: TextureHandle,
    pub copy: TextureHandle,
    pub trash: TextureHandle,
    pub arrow_up: TextureHandle,
    pub arrow_down: TextureHandle,
    pub brush: TextureHandle,
    pub eraser: TextureHandle,
    pub fill: TextureHandle,
    pub pick: TextureHandle,
    pub rect: TextureHandle,
    pub grid: TextureHandle,
    pub undo: TextureHandle,
    pub redo: TextureHandle,
    pub sun: TextureHandle,
    pub layers: TextureHandle,
    pub sliders: TextureHandle,
}

/// Rasterized-64px PNG bytes of the icon set (rendered white for tinting).
const ICON_EYE: &[u8] = include_bytes!("../assets/icons/eye.png");
const ICON_EYE_OFF: &[u8] = include_bytes!("../assets/icons/eye-off.png");
const ICON_LOCK: &[u8] = include_bytes!("../assets/icons/lock.png");
const ICON_LOCK_OPEN: &[u8] = include_bytes!("../assets/icons/lock-open.png");
const ICON_GRIP: &[u8] = include_bytes!("../assets/icons/grip-vertical.png");
const ICON_PLUS: &[u8] = include_bytes!("../assets/icons/plus.png");
const ICON_COPY: &[u8] = include_bytes!("../assets/icons/copy.png");
const ICON_TRASH: &[u8] = include_bytes!("../assets/icons/trash-2.png");
const ICON_ARROW_UP: &[u8] = include_bytes!("../assets/icons/arrow-up.png");
const ICON_ARROW_DOWN: &[u8] = include_bytes!("../assets/icons/arrow-down.png");
const ICON_BRUSH: &[u8] = include_bytes!("../assets/icons/paintbrush.png");
const ICON_ERASER: &[u8] = include_bytes!("../assets/icons/eraser.png");
const ICON_FILL: &[u8] = include_bytes!("../assets/icons/paint-bucket.png");
const ICON_PICK: &[u8] = include_bytes!("../assets/icons/pipette.png");
const ICON_RECT: &[u8] = include_bytes!("../assets/icons/square.png");
const ICON_GRID: &[u8] = include_bytes!("../assets/icons/grid-2x2.png");
const ICON_UNDO: &[u8] = include_bytes!("../assets/icons/undo.png");
const ICON_REDO: &[u8] = include_bytes!("../assets/icons/redo.png");
const ICON_SUN: &[u8] = include_bytes!("../assets/icons/sun.png");
const ICON_LAYERS: &[u8] = include_bytes!("../assets/icons/layers.png");
const ICON_SLIDERS: &[u8] = include_bytes!("../assets/icons/sliders.png");

/// Loads a single PNG as a tinted egui texture. Never fails: a broken or
/// garbled PNG logs a warning and falls back to a transparent 1x1 texture so
/// one corrupt asset degrades to a missing icon instead of taking the whole
/// icon set (and the app bars that use it) down with it.
fn icon_texture(ctx: &egui::Context, name: &str, bytes: &[u8]) -> TextureHandle {
    if let Ok(img) = image::load_from_memory(bytes) {
        if img.width() > 0 && img.height() > 0 {
            let img = img.to_rgba8();
            let color_image = egui::ColorImage::from_rgba_unmultiplied(
                [img.width() as usize, img.height() as usize],
                img.as_raw(),
            );
            return ctx.load_texture(name, color_image, egui::TextureOptions::LINEAR);
        }
    }
    log::warn!("icon '{name}' could not be decoded; using a transparent placeholder");
    let color_image = egui::ColorImage::from_rgba_unmultiplied([1, 1], &[0, 0, 0, 0]);
    ctx.load_texture(name, color_image, egui::TextureOptions::LINEAR)
}

fn load_icons(ctx: &egui::Context) -> IconSet {
    IconSet {
        eye: icon_texture(ctx, "icon_eye", ICON_EYE),
        eye_off: icon_texture(ctx, "icon_eye_off", ICON_EYE_OFF),
        lock: icon_texture(ctx, "icon_lock", ICON_LOCK),
        lock_open: icon_texture(ctx, "icon_lock_open", ICON_LOCK_OPEN),
        grip: icon_texture(ctx, "icon_grip", ICON_GRIP),
        plus: icon_texture(ctx, "icon_plus", ICON_PLUS),
        copy: icon_texture(ctx, "icon_copy", ICON_COPY),
        trash: icon_texture(ctx, "icon_trash", ICON_TRASH),
        arrow_up: icon_texture(ctx, "icon_arrow_up", ICON_ARROW_UP),
        arrow_down: icon_texture(ctx, "icon_arrow_down", ICON_ARROW_DOWN),
        brush: icon_texture(ctx, "icon_brush", ICON_BRUSH),
        eraser: icon_texture(ctx, "icon_eraser", ICON_ERASER),
        fill: icon_texture(ctx, "icon_fill", ICON_FILL),
        pick: icon_texture(ctx, "icon_pick", ICON_PICK),
        rect: icon_texture(ctx, "icon_rect", ICON_RECT),
        grid: icon_texture(ctx, "icon_grid", ICON_GRID),
        undo: icon_texture(ctx, "icon_undo", ICON_UNDO),
        redo: icon_texture(ctx, "icon_redo", ICON_REDO),
        sun: icon_texture(ctx, "icon_sun", ICON_SUN),
        layers: icon_texture(ctx, "icon_layers", ICON_LAYERS),
        sliders: icon_texture(ctx, "icon_sliders", ICON_SLIDERS),
    }
}

/// Icon clickable in a compact strip: tinted to `tint`, shows a hover
/// background + pointing-hand cursor when `enabled`, and carries a tooltip.
/// Disabled icons drop the click sense so they can never fire.
fn icon_button(
    ui: &mut Ui,
    tex: &TextureHandle,
    size: f32,
    enabled: bool,
    tint: egui::Color32,
    tooltip: &str,
) -> egui::Response {
    // Allocate + interact first so the hover backdrop can be painted *under*
    // the glyph — the frame painter emits in call order, so a backdrop emitted
    // after the image would cover the icon (drawing pictures an opaque box
    // over every hovered glyph).
    let sense = if enabled {
        egui::Sense::click()
    } else {
        egui::Sense::hover()
    };
    // The hit area carries its own padding, so neighbouring icon buttons
    // never touch and the hover backdrop stays inside the button.
    let pad = 5.0;
    let (cell, mut resp) = ui.allocate_exact_size(egui::vec2(size + pad * 2.0, size + pad * 2.0), sense);
    let rect = egui::Rect::from_center_size(cell.center(), egui::vec2(size, size));
    if enabled && resp.hovered() {
        ui.painter().rect_filled(cell, 5.0, ui.visuals().widgets.hovered.weak_bg_fill);
    }
    ui.painter().image(
        tex.id(),
        rect,
        egui::Rect::from_min_max(egui::pos2(0.0, 0.0), egui::pos2(1.0, 1.0)),
        tint,
    );
    resp = resp.on_hover_text(tooltip);
    if enabled && resp.hovered() {
        resp = resp.on_hover_cursor(egui::CursorIcon::PointingHand);
    }
    resp
}

/// Cheap stable hash of a brush sprite, used to key the cached preview texture.
fn sprite_sig(sprite: &crate::io::TextureData) -> u64 {
    crate::brush::footprint::sprite_key(sprite)
}

/// Full content hash of a sprite (see `footprint::sprite_key`, which
/// memoizes it).
pub(crate) fn sprite_content_hash(sprite: &crate::io::TextureData) -> u64 {
    let mut h = 0xcbf2_9ce4_8422_2325u64;
    for &b in &sprite.rgba {
        h ^= b as u64;
        h = h.wrapping_mul(0x0000_0100_0000_01B3);
    }
    h ^= (sprite.width as u64) << 32 | sprite.height as u64;
    h
}

impl Core {
    fn pick_icon_tex(&self) -> &TextureHandle {
        &self.pick_icon
    }
}

impl PixForgeApp {
    pub fn new(cc: &eframe::CreationContext<'_>) -> Self {
        let rs = cc
            .wgpu_render_state
            .as_ref()
            .expect("PixForge requires the wgpu backend");
        let device = rs.device.clone();
        let queue = rs.queue.clone();
        let egui_renderer = rs.renderer.clone();

        let mut renderer = Renderer::new(device.clone(), queue.clone());

        let (mut dock_state, memory) = match load_ui_memory() {
            Some((dock, mem)) => (dock, Some(mem)),
            None => (default_dock(), None),
        };

        let default_mesh =
            crate::io::MeshData::uv_sphere(0.6, 12, 16).with_texture(crate::io::default_albedo());
        let center = mesh_center(&default_mesh);
        let radius = mesh_bounds_radius(&default_mesh, center);
        renderer.set_mesh(&default_mesh);
        crate::paint::prewarm_mesh(&default_mesh);

        let mut core = Core {
            device,
            egui_renderer,
            renderer,
            viewport: None,
            mesh: Some(default_mesh),
            center,
            bounds_radius: radius,
            needs_fit: true,
            panel_visible: vec![true; Panel::ALL.len()],
            active_tool: 0,
            channels: [true, true, false, false, false, false],
            brush: crate::brush::Brush::default(),
            env_path: None,
            brushes: crate::brushes::BrushLibrary::new(brushes_folder()),
            brush_thumbs: HashMap::new(),
            brush_thumb_sig: String::new(),
            brush_filter: "All".to_string(),
            palettes: load_palettes(),
            active_palette: 0,
            palette_prev: Vec::new(),
            palette_redo: Vec::new(),
            palette_edit_pending: false,
            palette_confirm: None,
            material: crate::render::Material::default(),
            stroke: None,
            hover_unwrap: None,
            settings_preview_flat: None,
            history: EditHistory::new(24),
            autosave: crate::recovery::Autosave::new(user_config_dir().join("recovery.pixforge")),
            recovery_prompt: false,
            startup_open: std::env::args().skip(1).find(|a| !a.starts_with("--")),
            smart: SmartState::new(),
            atlas_res: 1024,
            brush_menu_open: false,
            brush_menu_pos: None,
            brush_menu_rendered: false,
            pick_icon: load_pick_icon(&cc.egui_ctx),
            icons: load_icons(&cc.egui_ctx),
            needs_texture_upload: false,
            needs_material_upload: false,
            material_region: None,
            last_material_upload: std::time::Instant::now(),
            vp_scale: 1.0,
            texture_preview: None,
            preview_gen: 1,
            preview_patch: None,
            show_uv_overlay: true,
            show_pixel_grid: true,
            clip_2d_to_island: true,
            show_uv_checker_3d: false,
            show_uv_grid_3d: false,
            split_lock: false,
            surface_reach: true,
            paint_material: None,
            material_scale: 1.0,
            material_thumbs: Default::default(),
            edit_mask: false,
            symmetry: [false; 3],
            mask_gen: MaskGenerator::default(),
            export_preset: crate::export::ExportPreset::Gltf,
            live: live::LiveState::default(),
            layer_thumbs: thumbs::LayerThumbs::default(),
            uv: uvfix::UvState::default(),
            decals: decals::DecalState::default(),
            fill_tolerance: 0.1,
            show_tool_strip: true,
            theme_pref: ThemePref::default(),
            prefs_tab: PrefsTab::default(),
            shortcuts: Shortcuts::default(),
            recording: None,
            prefs_reset_armed: None,
            renaming: None,
            rename_buf: String::new(),
            rename_grab_focus: false,
            stroke_2d: None,
            canvas2d: Canvas2D::default(),
            restore_view: None,
            layout: LayoutMemory::default(),
            prefs_open: false,
            confirm_blank: false,
            secondary_color: [255, 255, 255, 255],
            brush_search: String::new(),
            doc_name: None,
            command: None,
            project_path: None,
            status: "Ready — File › Open Model to paint your own model"
                .to_string(),
        };
        core.recovery_prompt = core.autosave.has_recovery();

        if let Some(mem) = memory {
            // Layouts saved before a panel existed don't dock it; their
            // shorter visibility list is how to tell.
            for panel in Panel::ALL.iter().skip(mem.panel_visible.len()) {
                dock_beside_layers(&mut dock_state, *panel);
            }
            core.panel_visible = mem.panel_visible;
            // New panels added after a saved layout are visible by default.
            while core.panel_visible.len() < Panel::ALL.len() {
                core.panel_visible.push(true);
            }
            core.active_tool = mem.active_tool;
            core.channels = mem.channels;
            core.brush.size = mem.brush_size;
            core.brush.hardness = mem.brush_hardness;
            core.brush.opacity = mem.brush_opacity;
            core.brush.spacing = mem.brush_spacing;
            core.brush.color = mem.brush_color;
            core.show_uv_overlay = mem.show_uv_overlay;
            core.show_pixel_grid = mem.show_pixel_grid.unwrap_or(true);
            core.clip_2d_to_island = mem.clip_2d_to_island.unwrap_or(true);
            core.show_uv_checker_3d = mem.show_uv_checker_3d;
            core.show_uv_grid_3d = mem.show_uv_grid_3d;
            // Legacy `BrushShape` code (Round/Square/Diamond/Texture) →
            // footprint kind; `Texture` (3) loads as a sprite brush (whose
            // session sprite, if any, degrades gracefully to round).
            core.brush.kind = crate::brush::FootprintKind::from_shape_code(mem.brush_shape);
            core.brush.rotation = mem.brush_rotation;
            core.brush.flip_x = mem.brush_flip_x;
            core.brush.flip_y = mem.brush_flip_y;
            core.brush.pattern_lock = match mem.brush_pattern_lock {
                1 => crate::brush::PatternLock::Aligned,
                _ => crate::brush::PatternLock::Dab,
            };
            // Old configs default `brush_texture_scale` to 0.0; a 0 multiplier
            // would collapse every repeat, so only adopt a positive stored scale.
            if mem.brush_texture_scale > 0.0 {
                core.brush.texture_scale = mem.brush_texture_scale;
            }
            core.brush.texture_locked = mem.brush_texture_locked;
            core.material = mem.material;
            core.show_tool_strip = mem.show_tool_strip;
            core.theme_pref = match mem.theme {
                1 => ThemePref::Dark,
                2 => ThemePref::Light,
                _ => ThemePref::System,
            };
            core.shortcuts = mem.shortcuts;
            core.layout = mem.layout;
            if let Some(c) = mem.secondary_color {
                core.secondary_color = c;
            }
            restore_brush_entry(&mut core, mem.brush_entry.as_ref());
            // Hidden panels were removed from the dock when they were unchecked;
            // re-apply that so a restored layout doesn't resurrect closed tabs.
            for (i, panel) in Panel::ALL.iter().enumerate() {
                if !core.panel_visible.get(i).copied().unwrap_or(true) && *panel != Panel::Viewport
                {
                    let paths: Vec<_> = dock_state
                        .iter_all_tabs()
                        .filter(|(_, tab)| **tab == *panel)
                        .map(|(path, _)| path)
                        .collect();
                    for path in paths {
                        dock_state.remove_tab(path);
                    }
                }
            }
            if let Some(cam) = mem.camera {
                core.restore_view = Some((
                    glam::Vec3::from(cam.eye),
                    glam::Vec3::from(cam.target),
                    cam.radius,
                    cam.ortho,
                ));
                core.needs_fit = false;
            }
        }

        install_fonts(&cc.egui_ctx);
        apply_theme(&cc.egui_ctx, core.theme_pref);

        Self { dock_state, core }
    }

    fn open_model(&mut self, path: &str) {
        match crate::io::load_gltf(path) {
            crate::io::LoadedModel::Mesh(mesh) => {
                let center = mesh_center(&mesh);
                let radius = mesh_bounds_radius(&mesh, center);
                self.core.renderer.set_mesh(&mesh);
                crate::paint::prewarm_mesh(&mesh);
                self.core.smart.invalidate();
                self.core.mesh = Some(mesh);
                self.core.center = center;
                self.core.bounds_radius = radius;
                self.core.needs_fit = true;
                self.core.canvas2d.needs_fit = true;
                self.core.preview_gen += 1;
                self.core.stroke = None;
                self.core.history.clear();
                self.core.doc_name = Some(file_name_of(path));
                self.core.project_path = None;
                self.core.live.unlink_document();
                self.core.status = format!("Loaded {}", file_name_of(path));
            }
            crate::io::LoadedModel::Invalid => {
                self.core.status = format!("Failed to load {path}");
            }
        }
    }

    fn export_albedo(&mut self, path: &str) {
        match self.core.mesh.as_ref().and_then(|m| m.flattened_atlas()) {
            Some(tex) => {
                let (tw, th) = (tex.width, tex.height);
                match crate::io::save_atlas_png(path, &tex) {
                    Ok(()) => {
                        self.core.status = format!("Exported albedo atlas ({tw}x{th}) to {path}");
                    }
                    Err(e) => self.core.status = format!("Export failed: {e}"),
                }
            }
            None => self.core.status = "Nothing to export — no layers".to_string(),
        }
    }

    fn export_glb(&mut self, path: &str) {
        match self.core.mesh.as_ref() {
            Some(mesh) => match crate::io::save_glb(path, mesh) {
                Ok(()) => {
                    self.core.status = format!(
                        "Exported .glb with baked layers ({}) to {path}",
                        mesh.layers.len()
                    );
                }
                Err(e) => self.core.status = format!("Export failed: {e}"),
            },
            None => self.core.status = "Nothing to export — no model loaded".to_string(),
        }
    }

    fn save_project(&mut self, path: &str) {
        match self.core.mesh.as_ref() {
            Some(mesh) => match crate::project::save_project(path, mesh) {
                Ok(()) => {
                    self.core.autosave.mark_saved(self.core.history.edits);
                    self.core.doc_name = Some(file_name_of(path));
                    self.core.project_path = Some(path.to_string());
                    self.core.status = format!("Saved {}", file_name_of(path));
                }
                Err(e) => self.core.status = format!("Save failed: {e}"),
            },
            None => self.core.status = "Nothing to save — no model loaded".to_string(),
        }
    }

    /// Returns whether the project loaded; failures go to the status line.
    fn open_project(&mut self, path: &str) -> bool {
        match crate::project::load_project(path) {
            Ok(mesh) => {
                let center = mesh_center(&mesh);
                let radius = mesh_bounds_radius(&mesh, center);
                self.core.renderer.set_mesh(&mesh);
                crate::paint::prewarm_mesh(&mesh);
                self.core.smart.invalidate();
                self.core.mesh = Some(mesh);
                self.core.center = center;
                self.core.bounds_radius = radius;
                self.core.needs_fit = true;
                self.core.canvas2d.needs_fit = true;
                self.core.preview_gen += 1;
                self.core.stroke = None;
                self.core.history.clear();
                self.core.doc_name = Some(file_name_of(path));
                self.core.project_path = Some(path.to_string());
                self.core.live.unlink_document();
                self.core.status = format!("Opened {}", file_name_of(path));
                true
            }
            Err(e) => {
                self.core.status = format!("Failed to open project: {e}");
                false
            }
        }
    }

    fn import_image_to_layer(&mut self, path: &str) {
        let Some(mesh) = self.core.mesh.as_mut() else {
            self.core.status = "Import failed — no model loaded".to_string();
            return;
        };
        if mesh.layers.is_empty() {
            self.core.status = "Import failed — add a layer first".to_string();
            return;
        }
        if active_layer_locked(mesh) {
            self.core.status = "Import failed — active layer is locked".to_string();
            return;
        }
        let (w, h) = {
            let tex = mesh.active_layer_texture().unwrap();
            (tex.width, tex.height)
        };
        match crate::io::load_image_into_atlas(path, w, h) {
            Ok(img) => {
                self.core.history.record(snapshot_of(mesh));
                let li = mesh.active_layer;
                mesh.layers[li].texture = img;
                self.core.stroke = None;
                self.core.needs_texture_upload = true;
                self.core.needs_material_upload = true;
                self.core.preview_gen += 1;
                self.core.status = format!("Imported image onto layer {}", li + 1);
            }
            Err(e) => self.core.status = format!("Import failed: {e}"),
        }
    }

    fn save_ui_memory(&self) {
        let mem = UiMemory {
            dock: self.dock_state.clone(),
            panel_visible: self.core.panel_visible.clone(),
            active_tool: self.core.active_tool,
            channels: self.core.channels,
            brush_size: self.core.brush.size,
            brush_hardness: self.core.brush.hardness,
            brush_opacity: self.core.brush.opacity,
            brush_spacing: self.core.brush.spacing,
            brush_color: self.core.brush.color,
            show_uv_overlay: self.core.show_uv_overlay,
            show_pixel_grid: Some(self.core.show_pixel_grid),
            clip_2d_to_island: Some(self.core.clip_2d_to_island),
            show_uv_checker_3d: self.core.show_uv_checker_3d,
            show_uv_grid_3d: self.core.show_uv_grid_3d,
            brush_shape: self.core.brush.kind.shape_code(),
            brush_rotation: self.core.brush.rotation,
            brush_flip_x: self.core.brush.flip_x,
            brush_flip_y: self.core.brush.flip_y,
            brush_pattern_lock: match self.core.brush.pattern_lock {
                crate::brush::PatternLock::Dab => 0,
                crate::brush::PatternLock::Aligned => 1,
            },
            brush_texture_scale: self.core.brush.texture_scale,
            brush_texture_locked: self.core.brush.texture_locked,
            material: self.core.material,
            show_tool_strip: self.core.show_tool_strip,
            theme: match self.core.theme_pref {
                ThemePref::System => 0,
                ThemePref::Dark => 1,
                ThemePref::Light => 2,
            },
            shortcuts: self.core.shortcuts.clone(),
            layout: self.core.layout.clone(),
            secondary_color: Some(self.core.secondary_color),
            brush_entry: self
                .core
                .brushes
                .selected
                .and_then(|i| self.core.brushes.entries.get(i))
                .map(|e| (e.name.clone(), e.category.clone())),
            camera: self.core.viewport.as_ref().map(|vp| CameraState {
                eye: vp.camera.eye.into(),
                target: vp.camera.target.into(),
                radius: vp.camera.radius,
                ortho: vp.camera.ortho,
            }),
        };

        let path = ui_memory_path();
        // MessagePack (not JSON): egui_dock's node rects hold infinite values
        // that JSON cannot represent but rmp-serde round-trips fine.
        let bytes = match rmp_serde::to_vec(&mem) {
            Ok(b) => b,
            Err(e) => {
                log::warn!("failed to serialize UI config: {e}");
                return;
            }
        };
        if let Some(dir) = path.parent() {
            let _ = std::fs::create_dir_all(dir);
        }
        if let Err(e) = std::fs::write(&path, bytes) {
            log::warn!("failed to save UI config to {}: {e}", path.display());
        }
    }

}

/// The last path component, for display (`C:\a\b.glb` and `/a/b.glb` → `b.glb`).
fn file_name_of(path: &str) -> String {
    path.rsplit(['/', '\\']).next().unwrap_or(path).to_string()
}

fn mesh_center(mesh: &MeshData) -> glam::Vec3 {
    if mesh.positions.is_empty() {
        return glam::Vec3::ZERO;
    }
    let mut min = mesh.positions[0];
    let mut max = mesh.positions[0];
    for p in &mesh.positions {
        min = min.min(*p);
        max = max.max(*p);
    }
    (min + max) * 0.5
}

fn mesh_bounds_radius(mesh: &MeshData, center: glam::Vec3) -> f32 {
    mesh.positions
        .iter()
        .map(|p| (p - center).length())
        .fold(0.0, f32::max)
}

/// Projects a world point to viewport pixel coordinates. Returns `None` if the
/// point is behind the camera.
fn project_to_screen(
    cam: &Camera,
    world: glam::Vec3,
    rect: egui::Rect,
    w: u32,
    h: u32,
) -> Option<egui::Pos2> {
    let clip = cam.view_proj().project_point3(world);
    if clip.z > 1.0 || clip.z < 0.0 {
        return None;
    }
    let ndc_x = (clip.x * 0.5 + 0.5) * w as f32;
    let ndc_y = (1.0 - (clip.y * 0.5 + 0.5)) * h as f32;
    Some(egui::pos2(rect.left() + ndc_x, rect.top() + ndc_y))
}

/// Converts a brush radius given in screen pixels into a world-space radius at
/// the depth of `world` (e.g. a mesh hit point).
/// Converts a viewport point (in `rect` coordinates) to normalized device coords.
fn viewport_ndc(x: f32, y: f32, rect: egui::Rect) -> (f32, f32) {
    let nx = ((x - rect.left()) / rect.width().max(1.0)) * 2.0 - 1.0;
    let ny = 1.0 - ((y - rect.top()) / rect.height().max(1.0)) * 2.0;
    (nx, ny)
}

fn screen_to_world_radius(
    cam: &Camera,
    world: glam::Vec3,
    screen_px: f32,
    rect: egui::Rect,
    w: u32,
    h: u32,
) -> f32 {
    let eye_dir = (cam.target - cam.eye).normalize_or_zero();
    // A tangent that is guaranteed perpendicular to the view direction — the
    // camera's right vector. Using `eye_dir.cross(world)` (the hit *position*)
    // was wrong: near the sphere's silhouette the position is no longer
    // perpendicular to the view ray, so the measured pixels-per-world unit was
    // compressed along one axis and the brush flattened in 3D.
    let tangent = {
        let up = if eye_dir.y.abs() > 0.9 {
            glam::Vec3::X
        } else {
            glam::Vec3::Y
        };
        eye_dir.cross(up).normalize_or_zero()
    };
    // Measure how many screen pixels a 1.0 world-unit probe maps to.
    let (Some(center), Some(edge)) = (
        project_to_screen(cam, world, rect, w, h),
        project_to_screen(cam, world + tangent, rect, w, h),
    ) else {
        return screen_px;
    };
    let px_per_world = (edge - center).length().max(1e-6);
    screen_px / px_per_world
}

/// The layout used when no persisted UI config exists (or it fails to load).
fn default_dock() -> DockState<Panel> {
    let mut dock_state = DockState::new(vec![Panel::Viewport]);
    let main = dock_state.main_surface_mut();
    let [_old, left] = main.split_left(NodeIndex::root(), 0.2, vec![Panel::Channels]);
    let [_, lighting] = main.split_below(left, 0.42, vec![Panel::Lighting]);
    let [_old, brushes] = main.split_below(lighting, 0.5, vec![Panel::Brushes]);
    let _ = main.split_below(brushes, 1.0, vec![Panel::Palette]);
    let [_old, right] = main.split_right(NodeIndex::root(), 0.28, vec![Panel::Texture]);
    let [_old, layers] = main.split_below(right, 0.5, vec![Panel::Layers]);
    let _ = main.split_below(layers, 0.5, vec![Panel::Preferences]);
    dock_beside_layers(&mut dock_state, Panel::SmartMaterials);
    dock_state
}

/// Docks `panel` as a background tab beside Layers (or into the first leaf if
/// Layers is closed), leaving the tab that was in front there.
fn dock_beside_layers(dock: &mut DockState<Panel>, panel: Panel) {
    if let Some((node, _)) = dock.find_main_surface_tab(&Panel::Layers) {
        if let egui_dock::Node::Leaf(leaf) = &mut dock.main_surface_mut()[node] {
            let front = leaf.active;
            leaf.append_tab(panel);
            leaf.active = front;
            return;
        }
    }
    dock.push_to_first_leaf(panel);
}

/// Per-user config dir. `%APPDATA%\pixforge` on Windows, else
/// `$HOME/.config/pixforge` — the latter kept as-is so existing installs keep
/// finding their saved layout. Falls back to the CWD only when the environment
/// gives us nothing better.
fn user_config_dir() -> std::path::PathBuf {
    if cfg!(windows) {
        // Windows sets HOME for MSYS/Cygwin shells but not for normal
        // processes, so prefer APPDATA: it is what Explorer and the shell use.
        if let Some(appdata) = std::env::var_os("APPDATA") {
            return std::path::PathBuf::from(appdata).join("pixforge");
        }
    }
    if let Some(home) = std::env::var_os("HOME") {
        return std::path::PathBuf::from(home).join(".config/pixforge");
    }
    std::path::PathBuf::from(".")
}

fn ui_memory_path() -> std::path::PathBuf {
    user_config_dir().join("ui_layout.msgpack")
}

/// Reads the persisted UI state, if any. Returns `None` when the file is
/// missing or unreadable so the caller can fall back to the default layout.
fn load_ui_memory() -> Option<(DockState<Panel>, UiMemory)> {
    let path = ui_memory_path();
    let bytes = std::fs::read(&path).ok()?;
    let mem: UiMemory = match rmp_serde::from_slice(&bytes) {
        Ok(m) => m,
        Err(e) => {
            log::warn!("ignoring unreadable UI config {}: {e}", path.display());
            return None;
        }
    };
    // Make sure every panel is present even if the file came from another version.
    let mut dock = mem.dock.clone();
    for panel in Panel::ALL {
        if !dock.iter_all_tabs().any(|(_, tab)| *tab == panel) {
            dock.push_to_first_leaf(panel);
        }
    }
    Some((dock, mem))
}

fn palettes_path() -> std::path::PathBuf {
    user_config_dir().join("palettes.msgpack")
}

/// Loads the palette library; falls back to the built-in default palette when
/// the file is missing or unreadable (never fails — palettes are a convenience).
/// Restores every stock palette that is missing or — when `force` — not
/// pristine. This is the "factory default" floor for the built-in set: a stock
/// palette that was deleted or fully cleared comes back automatically on load,
/// and the "Restore stock" button also resets edited stock palettes (forced).
fn restore_stock_palettes(palettes: &mut Vec<crate::palette::Palette>, force: bool) {
    for stock in crate::palette::builtin_palettes() {
        match palettes.iter_mut().find(|p| p.name == stock.name) {
            Some(p) => {
                if force || p.colors.is_empty() {
                    p.colors = stock.colors;
                }
            }
            None => palettes.push(stock),
        }
    }
}

fn load_palettes() -> Vec<crate::palette::Palette> {
    let path = palettes_path();
    let bytes = std::fs::read(&path);
    let bytes = match bytes {
        Ok(b) => b,
        Err(_) => return default_palettes(),
    };
    let mut palettes: Vec<crate::palette::Palette> =
        rmp_serde::from_slice(&bytes).unwrap_or_default();
    if palettes.is_empty() {
        return default_palettes();
    }
    // Auto-restore stock palettes that were deleted or cleared (see
    // restore_stock_palettes). Custom palettes are never touched.
    restore_stock_palettes(&mut palettes, false);
    palettes
}

fn save_palettes(palettes: &[crate::palette::Palette]) {
    let path = palettes_path();
    if let Some(dir) = path.parent() {
        let _ = std::fs::create_dir_all(dir);
    }
    match rmp_serde::to_vec_named(palettes) {
        Ok(bytes) => {
            if let Err(e) = std::fs::write(&path, bytes) {
                log::warn!("could not save palettes to {}: {e}", path.display());
            }
        }
        Err(e) => log::warn!("could not serialize palettes: {e}"),
    }
}

fn default_palettes() -> Vec<crate::palette::Palette> {
    crate::palette::builtin_palettes()
}

impl eframe::App for PixForgeApp {
    fn clear_color(&self, visuals: &egui::Visuals) -> [f32; 4] {
        if visuals.dark_mode {
            [0.055, 0.06, 0.07, 1.0]
        } else {
            [0.90, 0.91, 0.93, 1.0]
        }
    }

    fn on_exit(&mut self) {
        // A clean exit leaves nothing to recover. An undecided restore prompt
        // keeps the file, so closing without answering doesn't lose it.
        if !self.core.recovery_prompt {
            self.core.autosave.discard();
        }
        self.save_ui_memory();
        save_palettes(&self.core.palettes);
    }

    fn ui(&mut self, ui: &mut Ui, _frame: &mut eframe::Frame) {
        if let Some(path) = self.core.startup_open.take() {
            if path.to_ascii_lowercase().ends_with(".pixforge") {
                self.open_project(&path);
            } else {
                self.open_model(&path);
            }
        }
        // The floating brush menu may be hosted by whichever panel is first to
        // draw it (3D viewport or 2D canvas); re-allow it this frame.
        self.core.brush_menu_rendered = false;

        // Capture a pending shortcut binding before the app's own key handlers
        // run, so a key meant for recording never triggers an action.
        self.capture_binding(ui);
        self.handle_shortcuts(ui);
        self.shell(ui);

        if self.core.recovery_prompt {
            self.recovery_dialog(ui);
        }
        let busy = self.core.recovery_prompt || self.core.stroke.is_some();
        if let Some(due) =
            self.core
                .autosave
                .tick(self.core.history.edits, self.core.mesh.as_ref(), busy)
        {
            ui.ctx().request_repaint_after(due);
        }
        live::tick(&mut self.core, ui.ctx());
        live::confirm_modal(ui.ctx(), &mut self.core);
        uvfix::tick(&mut self.core);
        uvfix::dialog(ui.ctx(), &mut self.core);
        decals::tick(ui.ctx(), &mut self.core);
        if poll_bake(&mut self.core) {
            ui.ctx()
                .request_repaint_after(std::time::Duration::from_millis(100));
        }
    }
}

impl PixForgeApp {
    /// Offers to reopen the autosave a crashed session left behind.
    fn recovery_dialog(&mut self, ui: &mut Ui) {
        let mut choice = None;
        egui::Modal::new(Id::new("recovery_dialog")).show(ui.ctx(), |ui| {
            ui.heading("Restore unsaved work?");
            ui.label(
                "PixForge didn't close cleanly last time. \
                 Its autosave of the project you were painting is still on disk.",
            );
            ui.add_space(8.0);
            ui.horizontal(|ui| {
                if crate::ui_kit::button(ui, "Restore", crate::ui_kit::Btn::Accent).clicked() {
                    choice = Some(true);
                }
                if crate::ui_kit::button(ui, "Discard", crate::ui_kit::Btn::Normal).clicked() {
                    choice = Some(false);
                }
            });
        });
        match choice {
            Some(true) => {
                let path = self.core.autosave.path().to_string_lossy().into_owned();
                if self.open_project(&path) {
                    self.core.project_path = None;
                    self.core.doc_name = Some("Recovered work".to_string());
                    self.core.autosave.mark_restored(self.core.history.edits);
                    self.core.status =
                        "Restored autosaved work — use Save Project to keep it".to_string();
                } else {
                    // An unreadable autosave would otherwise re-prompt on
                    // every launch.
                    self.core.autosave.discard();
                }
                self.core.recovery_prompt = false;
            }
            Some(false) => {
                self.core.autosave.discard();
                self.core.status = "Discarded autosaved work".to_string();
                self.core.recovery_prompt = false;
            }
            None => {}
        }
    }
}

impl PixForgeApp {
    /// App-level keyboard shortcuts (Ctrl+Z / Ctrl+Shift+Z / Ctrl+Y). Ignored
    /// App-level keyboard shortcuts (tools, brush size/opacity, file ops,
    /// undo/redo). Ignored while an egui text widget has keyboard focus
    /// (e.g. typing in a field) or a shortcut capture is pending.
    fn handle_shortcuts(&mut self, ui: &mut Ui) {
        if self.core.recording.is_some() {
            return;
        }
        if ui.ctx().egui_wants_keyboard_input() {
            return;
        }
        // Order matters: modifiers match logically (pattern ⊆ pressed), so the
        // Shift-superset variants must be checked before their bare counterparts
        // (Redo before Undo, Open Project before Open Model).
        let mut do_undo = false;
        let mut do_redo = false;
        let mut open_model = false;
        let mut open_project = false;
        let mut save_project = false;
        let mut open_env = false;
        let mut pick_tool: Option<usize> = None;
        let mut brush_delta = 0.0f32;
        let mut opacity_delta = 0.0f32;
        let mut swap_colors = false;
        let mut open_prefs = false;
        ui.ctx().input_mut(|i| {
            let swap = *self.core.shortcuts.get(ShortcutAction::SwapColors);
            if swap.is_bound() {
                swap_colors = i.consume_key(swap.modifiers_of(), swap.key_of());
            }
            let prefs = *self.core.shortcuts.get(ShortcutAction::Preferences);
            if prefs.is_bound() {
                open_prefs = i.consume_key(prefs.modifiers_of(), prefs.key_of());
            }
            let redo = *self.core.shortcuts.get(ShortcutAction::Redo);
            if redo.is_bound() {
                do_redo = i.consume_key(redo.modifiers_of(), redo.key_of());
            }
            let undo = *self.core.shortcuts.get(ShortcutAction::Undo);
            if undo.is_bound() && !do_redo {
                do_undo = i.consume_key(undo.modifiers_of(), undo.key_of());
            }

            let project = *self.core.shortcuts.get(ShortcutAction::OpenProject);
            if project.is_bound() {
                open_project = i.consume_key(project.modifiers_of(), project.key_of());
            }
            let model = *self.core.shortcuts.get(ShortcutAction::OpenModel);
            if model.is_bound() && !open_project {
                open_model = i.consume_key(model.modifiers_of(), model.key_of());
            }
            let save = *self.core.shortcuts.get(ShortcutAction::SaveProject);
            if save.is_bound() {
                save_project = i.consume_key(save.modifiers_of(), save.key_of());
            }
            let env = *self.core.shortcuts.get(ShortcutAction::OpenEnvironment);
            if env.is_bound() {
                open_env = i.consume_key(env.modifiers_of(), env.key_of());
            }

            for action in ShortcutAction::ALL {
                if let Some(index) = action.tool_index() {
                    let bind = *self.core.shortcuts.get(action);
                    if bind.is_bound() && i.consume_key(bind.modifiers_of(), bind.key_of()) {
                        pick_tool = Some(index);
                    }
                }
            }
            let size_up = *self.core.shortcuts.get(ShortcutAction::BrushSizeUp);
            if size_up.is_bound() && i.consume_key(size_up.modifiers_of(), size_up.key_of()) {
                brush_delta = self.core.brush.size * 0.1;
            }
            let size_down = *self.core.shortcuts.get(ShortcutAction::BrushSizeDown);
            if size_down.is_bound() && i.consume_key(size_down.modifiers_of(), size_down.key_of()) {
                brush_delta = -self.core.brush.size * 0.1;
            }
            let op_up = *self.core.shortcuts.get(ShortcutAction::BrushOpacityUp);
            if op_up.is_bound() && i.consume_key(op_up.modifiers_of(), op_up.key_of()) {
                opacity_delta = 0.05;
            }
            let op_down = *self.core.shortcuts.get(ShortcutAction::BrushOpacityDown);
            if op_down.is_bound() && i.consume_key(op_down.modifiers_of(), op_down.key_of()) {
                opacity_delta = -0.05;
            }
        });

        if swap_colors {
            std::mem::swap(&mut self.core.brush.color, &mut self.core.secondary_color);
            self.core.status = "Swapped primary and secondary colors".to_string();
        }
        if open_prefs {
            self.core.prefs_open = true;
        }
        if let Some(index) = pick_tool {
            self.core.active_tool = index;
            self.core.status = format!("Tool: {}", TOOLS[index]);
        }
        if brush_delta != 0.0 {
            self.core.brush.size = (self.core.brush.size + brush_delta).clamp(1.0, 300.0);
            self.core.status = format!("Brush size: {:.0}px", self.core.brush.size);
        }
        if opacity_delta != 0.0 {
            self.core.brush.opacity = (self.core.brush.opacity + opacity_delta).clamp(0.0, 1.0);
            self.core.status = format!("Brush opacity: {:.0}%", self.core.brush.opacity * 100.0);
        }
        if open_model {
            self.prompt_open_model();
        }
        if open_project {
            self.prompt_open_project();
        }
        if save_project {
            self.prompt_save_project();
        }
        if open_env {
            self.prompt_open_environment();
        }
        if do_undo {
            self.undo();
        }
        if do_redo {
            self.redo();
        }
    }

    /// Open a model via a native file dialog (used by File menu + shortcut).
    fn prompt_open_model(&mut self) {
        if let Some(path) = rfd::FileDialog::new()
            .add_filter("3D models", &["gltf", "glb"])
            .pick_file()
        {
            self.open_model(&path.to_string_lossy());
        }
    }

    /// Open a saved project via a native file dialog.
    fn prompt_open_project(&mut self) {
        if let Some(path) = rfd::FileDialog::new()
            .add_filter("PixForge project", &["pixforge"])
            .pick_file()
        {
            let _ = self.open_project(&path.to_string_lossy());
        }
    }

    /// Save the project (Save-As semantics via a native dialog).
    /// Save in place when the project already has a file, else ask (Save As).
    fn prompt_save_project(&mut self) {
        match self.core.project_path.clone() {
            Some(path) if self.core.mesh.is_some() => self.save_project(&path),
            _ => self.prompt_save_project_as(),
        }
    }

    fn prompt_save_project_as(&mut self) {
        if self.core.mesh.is_none() {
            self.core.status = "Nothing to save — no model loaded".to_string();
            return;
        }
        let suggested = self
            .core
            .doc_name
            .as_deref()
            .map(|n| {
                let stem = n.rsplit_once('.').map_or(n, |(s, _)| s);
                format!("{}.pixforge", sanitize_file_name(stem))
            })
            .unwrap_or_else(|| "untitled.pixforge".to_string());
        if let Some(path) = rfd::FileDialog::new()
            .add_filter("PixForge project", &["pixforge"])
            .set_file_name(&suggested)
            .save_file()
        {
            self.save_project(&path.to_string_lossy());
        }
    }

    /// Load an environment map via a native file dialog.
    fn prompt_open_environment(&mut self) {
        if let Some(path) = rfd::FileDialog::new()
            .add_filter(
                "Environment maps",
                &["hdr", "png", "jpg", "jpeg", "bmp", "webp"],
            )
            .pick_file()
        {
            match crate::io::load_environment(&path.to_string_lossy()) {
                Ok(env) => {
                    self.core.renderer.set_environment(Some(env));
                    self.core.env_path = Some(path.to_string_lossy().to_string());
                    self.core.status = format!("Loaded environment from {}", path.display());
                }
                Err(e) => self.core.status = format!("Environment load failed: {e}"),
            }
        }
    }

    fn undo(&mut self) {
        undo_action(&mut self.core);
    }

    fn redo(&mut self) {
        redo_action(&mut self.core);
    }
}

fn undo_action(core: &mut Core) {
    // Most recent action was a palette edit -> undo the palette library first,
    // so a cleared / deleted palette restores instead of being lost forever.
    if core.palette_edit_pending && !core.palette_prev.is_empty() {
        if let Some(prev) = core.palette_prev.pop() {
            core.palette_redo.push(core.palettes.clone());
            core.palettes = prev;
            if core.active_palette >= core.palettes.len() {
                core.active_palette = core.palettes.len().saturating_sub(1);
            }
            save_palettes(&core.palettes);
            core.palette_confirm = None;
            let left = core.palette_prev.len();
            core.status = if left > 0 {
                "Undo palette".to_string()
            } else {
                "Undo palette — no more history".to_string()
            };
            return;
        }
    }
    core.palette_edit_pending = false;
    let current = snapshot_of_current(core);
    if let Some(snap) = core.history.undo(current) {
        restore_snapshot(core, snap);
        let left = core.history.can_undo();
        core.status = if left {
            "Undo".to_string()
        } else {
            "Undo — history empty".to_string()
        };
    }
}

fn redo_action(core: &mut Core) {
    // Mirror the palette-undo routing for Ctrl+Y / Ctrl+Shift+Z.
    if core.palette_edit_pending && !core.palette_redo.is_empty() {
        if let Some(next) = core.palette_redo.pop() {
            core.palette_prev.push(core.palettes.clone());
            core.palettes = next;
            if core.active_palette >= core.palettes.len() {
                core.active_palette = core.palettes.len().saturating_sub(1);
            }
            save_palettes(&core.palettes);
            core.palette_confirm = None;
            let left = core.palette_redo.len();
            core.status = if left > 0 {
                "Redo palette".to_string()
            } else {
                "Redo palette — nothing to redo".to_string()
            };
            return;
        }
    }
    core.palette_edit_pending = false;
    let current = snapshot_of_current(core);
    if let Some(snap) = core.history.redo(current) {
        restore_snapshot(core, snap);
        let left = core.history.can_redo();
        core.status = if left {
            "Redo".to_string()
        } else {
            "Redo — nothing to redo".to_string()
        };
    }
}

impl PixForgeApp {
    /// Capture the next key press as a shortcut binding (Preferences window).
    /// Esc cancels; a raw modifier key alone never binds.
    fn capture_binding(&mut self, ui: &mut Ui) {
        let Some(action) = self.core.recording else {
            return;
        };
        // Modifier keys arrive as their own *first* `Event::Key` press when the
        // user types a combination (Ctrl, then Z). Ignore them — a binding with
        // only a modifier key is useless, and without this check "Ctrl+Z" would
        // bind a lone "ControlLeft". The modifier is still captured implicitly
        // in the modifiers state on the non-modifier key's event.
        let is_modifier = |k: egui::Key| {
            matches!(
                k,
                egui::Key::ShiftLeft
                    | egui::Key::ShiftRight
                    | egui::Key::ControlLeft
                    | egui::Key::ControlRight
                    | egui::Key::AltLeft
                    | egui::Key::AltRight
                    | egui::Key::SuperLeft
                    | egui::Key::SuperRight
            )
        };
        let Some((key, modifiers)) = ui.ctx().input(|i| {
            i.events.iter().find_map(|e| match e {
                egui::Event::Key {
                    key,
                    pressed: true,
                    modifiers,
                    ..
                } if !is_modifier(*key) => Some((*key, *modifiers)),
                _ => None,
            })
        }) else {
            return;
        };

        // Consume the event so the same key press can't also fire the action it
        // was just bound to (or a panel-local handler) later this frame.
        ui.ctx().input_mut(|i| i.consume_key(modifiers, key));

        if key == egui::Key::Escape {
            self.core.recording = None;
            self.core.status = "Shortcut capture cancelled".to_string();
            return;
        }

        let bind = KeyBind::new(key, modifiers);
        *self.core.shortcuts.get_mut(action) = bind;
        self.core.recording = None;
        self.core.status = format!("{} bound to {}", action.label(), bind.label());
    }
}

/// Renders the Preferences window like Blender's: a flat category list on the
/// left (active = lighter grey), the selected page on the right built from
/// the same panels / property rows as the sidebar. The Shortcuts page starts a
/// capture via `Core::recording`, which `capture_binding` resolves each frame
/// before the app's own key handlers run.
fn prefs_ui(ui: &mut Ui, core: &mut Core) {
    use crate::ui_kit;
    egui::Panel::left("prefs_category")
        .exact_size(120.0)
        .resizable(false)
        .show_separator_line(false)
        .frame(egui::Frame::new().inner_margin(egui::Margin::symmetric(4, 6)))
        .show(ui, |ui| {
            let pal = UiPalette::of(ui);
            ui.spacing_mut().item_spacing.y = 2.0;
            for (tab, label) in [
                (PrefsTab::Appearance, "Interface"),
                (PrefsTab::Viewport, "Viewport"),
                (PrefsTab::Shortcuts, "Keymap"),
            ] {
                let active = core.prefs_tab == tab;
                let (rect, resp) = ui.allocate_exact_size(
                    egui::vec2(ui.available_width(), ui_kit::ROW_H + 2.0),
                    egui::Sense::click(),
                );
                let fill = if active {
                    pal.field
                } else if resp.hovered() {
                    pal.panel_header_hover
                } else {
                    egui::Color32::TRANSPARENT
                };
                ui.painter().rect_filled(rect, ui_kit::RADIUS, fill);
                ui.painter().text(
                    rect.left_center() + egui::vec2(10.0, 0.0),
                    egui::Align2::LEFT_CENTER,
                    label,
                    egui::FontId::proportional(ui_kit::FONT),
                    if active { egui::Color32::WHITE } else { pal.chrome_text },
                );
                if resp.clicked() {
                    core.prefs_tab = tab;
                }
            }
        });

    egui::CentralPanel::default()
        .frame(egui::Frame::new().inner_margin(egui::Margin::symmetric(8, 6)))
        .show(ui, |ui| {
            egui::ScrollArea::vertical()
                .id_salt("prefs_page")
                .auto_shrink([false, false])
                .show(ui, |ui| match core.prefs_tab {
                    PrefsTab::Appearance => appearance_prefs_ui(ui, core),
                    PrefsTab::Viewport => viewport_prefs_ui(ui, core),
                    PrefsTab::Shortcuts => shortcuts_prefs_ui(ui, core),
                });
        });
}

/// Preferences page "Interface": the UI theme.
fn appearance_prefs_ui(ui: &mut Ui, core: &mut Core) {
    use crate::ui_kit;
    ui_kit::panel(ui, "prefs_theme", "Theme", true, |ui| {
        ui_kit::prop_row(ui, "Theme", |ui| {
            let mut pref = core.theme_pref;
            if ui_kit::segmented(
                ui,
                &mut pref,
                &[
                    (ThemePref::System, "System"),
                    (ThemePref::Dark, "Dark"),
                    (ThemePref::Light, "Light"),
                ],
            ) {
                core.theme_pref = pref;
                apply_theme(ui.ctx(), pref);
            }
        });
    });
}

/// Preferences page "Viewport": display toggles for the 3D viewport and the
/// 2D texture canvas.
fn viewport_prefs_ui(ui: &mut Ui, core: &mut Core) {
    use crate::ui_kit;
    ui_kit::panel(ui, "prefs_display", "Display", true, |ui| {
        ui_kit::prop_check(ui, &mut core.show_tool_strip, "Toolbar  (T)").on_hover_text(
            "The tool buttons on the window's left edge. Also toggled with T over a view.",
        );
        ui_kit::prop_check(ui, &mut core.renderer.show_world_background, "World background")
            .on_hover_text("Show the sky / environment behind the model instead of neutral grey");
        let mut crisp = core.renderer.crisp_texels();
        if ui_kit::prop_check(ui, &mut crisp, "Pixelated texels")
            .on_hover_text("Show each texel as a hard square when zoomed in (pixel-art look) instead of blending them smoothly")
            .changed()
        {
            core.renderer.set_crisp_texels(crisp);
        }
    });
    ui_kit::panel(ui, "prefs_overlays", "Overlays", true, |ui| {
        ui_kit::prop_check(ui, &mut core.show_uv_checker_3d, "UV checker  (3D)")
            .on_hover_text("A checkerboard mapped through the UVs, to check texel density and seams");
        ui_kit::prop_check(ui, &mut core.show_uv_grid_3d, "UV grid  (3D)")
            .on_hover_text("UV grid lines mapped through the UVs");
        ui_kit::prop_check(ui, &mut core.show_uv_overlay, "UV wireframe  (2D)")
            .on_hover_text("The UV layout drawn over the 2D texture");
        ui_kit::prop_check(ui, &mut core.show_pixel_grid, "Pixel grid  (2D)")
            .on_hover_text("Texel grid over the 2D texture when zoomed in to 800% or more");
    });
}

/// Preferences page "Keymap": remappable keyboard bindings, grouped by
/// category, each row a label, the key button (click, then press a key) and a
/// clear button; Reset arms on the first click.
fn shortcuts_prefs_ui(ui: &mut Ui, core: &mut Core) {
    use crate::ui_kit;
    let pal = UiPalette::of(ui);
    ui_kit::hint(ui, "Click a binding, then press the new key. Esc cancels.");
    ui.add_space(4.0);
    let mut categories: Vec<&'static str> = Vec::new();
    for a in ShortcutAction::ALL {
        if !categories.contains(&a.category()) {
            categories.push(a.category());
        }
    }
    for cat in categories {
        ui_kit::panel(ui, &format!("prefs_keys_{cat}"), cat, true, |ui| {
            for action in ShortcutAction::ALL.iter().copied().filter(|a| a.category() == cat) {
                ui_kit::prop_row(ui, action.label(), |ui| {
                    if core.recording == Some(action) {
                        ui.label(
                            egui::RichText::new("Press a key…")
                                .color(pal.warn)
                                .size(ui_kit::FONT),
                        );
                        return;
                    }
                    let bind = *core.shortcuts.get(action);
                    if ui_kit::button_sized(ui, &bind.label(), 180.0, ui_kit::Btn::Normal)
                        .on_hover_text(action.description())
                        .clicked()
                    {
                        core.recording = Some(action);
                    }
                    let clear = ui
                        .add_enabled_ui(bind.is_bound(), |ui| {
                            ui_kit::button(ui, "✕", ui_kit::Btn::Normal)
                        })
                        .inner
                        .on_hover_text("Remove this binding");
                    if clear.clicked() {
                        *core.shortcuts.get_mut(action) = KeyBind::unbound();
                    }
                });
            }
        });
    }
    ui.add_space(6.0);
    let armed = core
        .prefs_reset_armed
        .is_some_and(|t| t.elapsed().as_secs_f32() < 3.0);
    if !armed {
        core.prefs_reset_armed = None;
    }
    let (label, kind) = if armed {
        ("Click again to reset all shortcuts", ui_kit::Btn::Danger)
    } else {
        ("Reset to Defaults", ui_kit::Btn::Normal)
    };
    if ui_kit::button(ui, label, kind).clicked() {
        if armed {
            core.shortcuts = Shortcuts::default();
            core.prefs_reset_armed = None;
            core.status = "Shortcuts reset to defaults".to_string();
        } else {
            core.prefs_reset_armed = Some(std::time::Instant::now());
        }
    }
}

fn snapshot_of_current(core: &Core) -> LayerStackSnapshot {
    core.mesh
        .as_ref()
        .map(snapshot_of)
        .unwrap_or_else(|| LayerStackSnapshot {
            layers: Vec::new(),
            active_layer: 0,
        })
}

/// True when the mesh has an active layer that is protected from edits. A mesh
/// with no layers is not "locked" — there is simply nothing to edit.
fn active_layer_locked(mesh: &MeshData) -> bool {
    mesh.layers.get(mesh.active_layer).is_some_and(|l| l.locked)
}

/// Drag-and-drop payload for reordering the layer stack: the storage index of
/// the layer being dragged.
#[derive(Clone, Copy)]
struct LayerDrag {
    from: usize,
}

/// Moves the layer at `from` relative to `target` (either above or below it in UI order),
/// returning the new active layer index.
fn move_layer_relative(
    layers: &mut Vec<crate::io::Layer>,
    from: usize,
    target: usize,
    above_in_ui: bool,
    active: usize,
) -> usize {
    if layers.len() <= 1 || from >= layers.len() || target >= layers.len() || from == target {
        return active;
    }
    let moved = layers.remove(from);
    let target_idx = if from < target { target - 1 } else { target };
    // In UI, layers are displayed in reverse (top of list = highest storage index).
    // So "above_in_ui" means higher storage index (+1).
    let insert_at = if above_in_ui {
        target_idx + 1
    } else {
        target_idx
    };
    let insert_at = insert_at.min(layers.len());
    layers.insert(insert_at, moved);

    let new_active = if active == from {
        insert_at
    } else {
        let a = if active > from { active - 1 } else { active };
        if a >= insert_at {
            a + 1
        } else {
            a
        }
    };
    new_active.min(layers.len().saturating_sub(1))
}

/// Moves the layer at `from` so it lands at storage index `to` (dropped onto
/// the row displayed there), returning the corrected active-layer index.
fn reorder_layers(
    layers: &mut Vec<crate::io::Layer>,
    from: usize,
    to: usize,
    active: usize,
) -> usize {
    debug_assert!(from < layers.len());
    let to = to.min(layers.len().saturating_sub(1));
    let moved = layers.remove(from);
    layers.insert(to, moved);
    let new_active = if active == from {
        to
    } else {
        // Compose the two index shifts (remove shifts down, insert shifts up).
        let x = if active > from { active - 1 } else { active };
        if x >= to {
            x + 1
        } else {
            x
        }
    };
    new_active.min(layers.len().saturating_sub(1))
}

/// Restores a snapshot as the mesh's layer stack, scheduling a GPU re-upload
/// and preview rebuild. Handles dimension changes (update_texture recreates
/// the texture when the size differs).
fn restore_snapshot(core: &mut Core, snap: LayerStackSnapshot) {
    if let Some(mesh) = core.mesh.as_mut() {
        mesh.layers = snap
            .layers
            .into_iter()
            .map(|l| crate::io::Layer {
                name: l.name,
                visible: l.visible,
                locked: l.locked,
                opacity: l.opacity,
                blend: l.blend,
                roughness: l.roughness,
                metallic: l.metallic,
                emissive: l.emissive,
                ambient_occlusion: l.ambient_occlusion,
                height: l.height,
                bump_strength: l.bump_strength,
                clearcoat: l.clearcoat,
                clearcoat_roughness: l.clearcoat_roughness,
                specular_ior: l.specular_ior,
                emissive_color: l.emissive_color,
                texture: l.texture,
                mask: l.mask,
                mask_enabled: l.mask_enabled,
                decal: l.decal,
                pattern: l.pattern,
            })
            .collect();
        mesh.active_layer = snap.active_layer.min(mesh.layers.len().saturating_sub(1));
    }
    core.stroke = None;
    core.stroke_2d = None;
    core.needs_texture_upload = true;
    core.needs_material_upload = true;
    core.preview_gen += 1;
}

/// Common bookkeeping after a texture swap (resize / blank): abort any active
/// stroke, schedule a GPU upload and preview rebuild, update the status line.
/// Starts baking the current mesh on a worker thread, cancelling any bake
/// already running. The bake gets its own rayon pool, one thread short of the
/// machine, so the global pool stays free for painting and compositing.
fn start_bake(core: &mut Core, apply_after: bool) {
    let Some(mesh) = core.mesh.as_ref() else {
        return;
    };
    if let Some(job) = core.smart.job.take() {
        job.progress.cancel();
    }
    let geom = crate::bake::BakeGeometry::of(mesh);
    let settings = core.smart.settings;
    let progress = Arc::new(crate::bake::BakeProgress::default());
    let worker_progress = progress.clone();
    let threads = std::thread::available_parallelism()
        .map_or(2, |n| n.get())
        .saturating_sub(1)
        .max(1);
    let spawned = std::thread::Builder::new()
        .name("pixforge-bake".to_string())
        .spawn(move || {
            let pool = rayon::ThreadPoolBuilder::new()
                .num_threads(threads)
                .build()
                .ok()?;
            pool.install(|| crate::bake::bake(&geom, settings, &worker_progress))
        });
    match spawned {
        Ok(handle) => {
            core.smart.job = Some(BakeJob {
                handle,
                progress,
                apply_after,
            });
            core.status = format!("Baking mesh maps at {}px…", settings.resolution);
        }
        Err(e) => core.status = format!("Could not start the bake: {e}"),
    }
}

/// Collects a finished bake. Returns whether one is still running.
fn poll_bake(core: &mut Core) -> bool {
    let Some(job) = core.smart.job.as_ref() else {
        return false;
    };
    if !job.handle.is_finished() {
        return true;
    }
    let job = core.smart.job.take().unwrap();
    match job.handle.join() {
        Ok(Some(maps)) => {
            core.status = format!("Baked mesh maps at {}px", maps.width);
            core.smart.maps = Some(Arc::new(maps));
            core.smart.preview = None;
            if job.apply_after {
                apply_smart_material(core);
            }
        }
        Ok(None) => core.status = "Bake cancelled".to_string(),
        Err(_) => core.status = "Bake failed".to_string(),
    }
    false
}

/// Generates the draft smart material from the bake and inserts its layers
/// above the active layer as one undo step.
fn apply_smart_material(core: &mut Core) {
    let Some(maps) = core.smart.maps.clone() else {
        return;
    };
    let Some(mesh) = core.mesh.as_mut() else {
        return;
    };
    let (w, h) = mesh
        .active_layer_texture()
        .map_or((core.atlas_res, core.atlas_res), |t| (t.width, t.height));
    let draft = &core.smart.draft;
    let layers = draft.generate(&maps, w, h);
    if layers.is_empty() {
        core.status = format!("{} has no layers", draft.name);
        return;
    }
    core.history.record(snapshot_of(mesh));
    let at = if mesh.layers.is_empty() {
        0
    } else {
        mesh.active_layer.min(mesh.layers.len() - 1) + 1
    };
    let n = layers.len();
    mesh.layers.splice(at..at, layers);
    mesh.active_layer = at + n - 1;
    core.renaming = None;
    core.stroke = None;
    core.stroke_2d = None;
    core.needs_texture_upload = true;
    core.needs_material_upload = true;
    core.preview_gen += 1;
    core.status = format!("Applied {} ({n} layers)", draft.name);
}

fn smart_materials_ui(ui: &mut Ui, core: &mut Core) {
    use crate::ui_kit::{panel, prop_field, prop_row, wide_button, Fmt};
    if core.mesh.is_none() {
        crate::ui_kit::empty_state(ui, "No model loaded", "File › Open Model… to load a .gltf or .glb");
        return;
    }
    let baking = core.smart.job.is_some();

    panel(ui, "bake_maps", "Mesh Maps", true, |ui| {
        let st = &mut core.smart.settings;
        ui.add_enabled_ui(!baking, |ui| {
            prop_row(ui, "Resolution", |ui| {
                egui::ComboBox::from_id_salt("bake_res")
                    .width(ui.available_width())
                    .selected_text(format!("{} px", st.resolution))
                    .show_ui(ui, |ui| {
                        for r in [256, 512, 1024, 2048] {
                            ui.selectable_value(&mut st.resolution, r, format!("{r} px"));
                        }
                    });
            });
            prop_row(ui, "AO Rays", |ui| {
                egui::ComboBox::from_id_salt("bake_rays")
                    .width(ui.available_width())
                    .selected_text(st.ao_rays.to_string())
                    .show_ui(ui, |ui| {
                        for r in [16, 32, 64, 128] {
                            ui.selectable_value(&mut st.ao_rays, r, r.to_string());
                        }
                    });
            });
            prop_field(ui, "AO Distance", &mut st.ao_distance, 0.02..=0.5, Fmt::num(3))
                .on_hover_text("How far an occluder still darkens, relative to the model's size");
            prop_field(ui, "Edge Width", &mut st.edge_width, 0.002..=0.08, Fmt::num(4).log())
                .on_hover_text("Width of the band the edge and cavity masks see, relative to the model's size");
        });
        ui.add_space(2.0);
        if let Some(job) = core.smart.job.as_ref() {
            let frac = job.progress.fraction();
            let mut cancel = false;
            ui.horizontal(|ui| {
                ui.add(
                    egui::ProgressBar::new(frac)
                        .desired_width(ui.available_width() - 70.0)
                        .show_percentage(),
                );
                cancel = crate::ui_kit::button(ui, "Cancel", crate::ui_kit::Btn::Normal).clicked();
            });
            if cancel {
                job.progress.cancel();
            }
        } else {
            let note = match core.smart.maps.as_ref() {
                None => "Not baked yet".to_string(),
                Some(m) if m.settings != core.smart.settings => {
                    "Settings changed — rebake to use them".to_string()
                }
                Some(m) => format!("Baked at {} px", m.width),
            };
            let label = if core.smart.maps.is_some() { "Rebake" } else { "Bake Mesh Maps" };
            if wide_button(ui, label)
                .on_hover_text("Bake ambient occlusion, curvature, thickness, normal and position maps from the mesh")
                .clicked()
            {
                start_bake(core, false);
            }
            crate::ui_kit::hint(ui, &note);
        }
        smart_bake_preview(ui, core);
    });

    let mut apply = false;
    let mut bake_and_apply = false;
    panel(ui, "bake_material", "Smart Material", true, |ui| {
        let sm = &mut core.smart;
        let mut pick = None;
        prop_row(ui, "Preset", |ui| {
            egui::ComboBox::from_id_salt("smart_preset")
                .width(ui.available_width())
                .selected_text(sm.library.get(sm.selected).map_or("", |m| m.name.as_str()))
                .show_ui(ui, |ui| {
                    for (i, m) in sm.library.iter().enumerate() {
                        let label = if m.builtin {
                            m.name.clone()
                        } else {
                            format!("{} (yours)", m.name)
                        };
                        if ui.selectable_label(i == sm.selected, label).clicked() {
                            pick = Some(i);
                        }
                    }
                });
        });
        if let Some(i) = pick {
            sm.select(i);
        }
        if sm.draft != sm.library[sm.selected] {
            prop_row(ui, "", |ui| {
                crate::ui_kit::hint(ui, "Edited");
                if crate::ui_kit::button(ui, "Revert", crate::ui_kit::Btn::Normal).clicked() {
                    let i = sm.selected;
                    sm.select(i);
                }
            });
        }
        ui.add_space(4.0);
        smart_draft_editor(ui, &mut sm.draft);
        ui.add_space(6.0);

        let ready = sm.maps.is_some();
        ui.add_enabled_ui(!baking, |ui| {
            let (text, hint) = if ready {
                ("Apply to Model", "Add this material's layers above the active layer")
            } else {
                ("Bake & Apply", "Bake the mesh maps first, then add the layers")
            };
            if crate::ui_kit::button_wide(ui, text, crate::ui_kit::Btn::Accent)
                .on_hover_text(hint)
                .clicked()
            {
                if ready {
                    apply = true;
                } else {
                    bake_and_apply = true;
                }
            }
        });

        ui.add_space(6.0);
        ui.allocate_ui_with_layout(
            egui::vec2(ui.available_width(), crate::ui_kit::ROW_H),
            egui::Layout::right_to_left(egui::Align::Center),
            |ui| {
                if crate::ui_kit::button(ui, "Save Preset", crate::ui_kit::Btn::Normal).clicked() {
                    save_smart_preset(sm, &mut core.status);
                }
                ui.add(
                    crate::ui_kit::text_line(&mut sm.save_name)
                        .desired_width(ui.available_width())
                        .hint_text("Preset name"),
                );
            },
        );
        let selected_is_user = sm.library.get(sm.selected).is_some_and(|m| !m.builtin);
        if selected_is_user {
            let text = if sm.confirm_delete {
                "Confirm delete?"
            } else {
                "Delete preset"
            };
            let kind = if sm.confirm_delete {
                crate::ui_kit::Btn::Danger
            } else {
                crate::ui_kit::Btn::Normal
            };
            if crate::ui_kit::button(ui, text, kind).clicked() {
                if sm.confirm_delete {
                    let name = sm.library[sm.selected].name.clone();
                    match crate::smart::delete_user_material(&smart_presets_dir(), &name) {
                        Ok(()) => {
                            sm.library = smart_library();
                            sm.select(0);
                            core.status = format!("Deleted preset {name}");
                        }
                        Err(e) => core.status = format!("Could not delete {name}: {e}"),
                    }
                } else {
                    sm.confirm_delete = true;
                }
            }
        }
    });
    if apply {
        apply_smart_material(core);
    } else if bake_and_apply {
        start_bake(core, true);
    }
}

/// Saves the draft under the name in the save box, refusing built-in names
/// (they would shadow the shipped preset on the next launch).
fn save_smart_preset(sm: &mut SmartState, status: &mut String) {
    let name = sm.save_name.trim().to_string();
    if name.is_empty() {
        *status = "Name the preset before saving".to_string();
        return;
    }
    if sm
        .library
        .iter()
        .any(|m| m.builtin && m.name.eq_ignore_ascii_case(&name))
    {
        *status = format!("{name} is a built-in preset; save under another name");
        return;
    }
    let mut m = sm.draft.clone();
    m.name = name.clone();
    match crate::smart::save_user_material(&smart_presets_dir(), &m) {
        Ok(_) => {
            sm.library = smart_library();
            let i = sm.library.iter().position(|l| l.name == name).unwrap_or(0);
            sm.select(i);
            *status = format!("Saved preset {name}");
        }
        Err(e) => *status = format!("Could not save {name}: {e}"),
    }
}

fn smart_bake_preview(ui: &mut Ui, core: &mut Core) {
    let Some(maps) = core.smart.maps.clone() else {
        return;
    };
    let sm = &mut core.smart;
    ui.add_space(4.0);
    egui::ComboBox::from_id_salt("bake_preview_map")
        .width(ui.available_width())
        .selected_text(sm.preview_map.name())
        .show_ui(ui, |ui| {
            for m in crate::bake::BakedMap::ALL {
                ui.selectable_value(&mut sm.preview_map, m, m.name());
            }
        });
    let key = Arc::as_ptr(&maps) as usize;
    let stale = !matches!(&sm.preview, Some((m, k, _)) if *m == sm.preview_map && *k == key);
    if stale {
        let image = ColorImage::from_rgba_unmultiplied(
            [maps.width as usize, maps.height as usize],
            &maps.preview_rgba(sm.preview_map),
        );
        let tex = ui
            .ctx()
            .load_texture("bake_preview", image, egui::TextureOptions::LINEAR);
        sm.preview = Some((sm.preview_map, key, tex));
    }
    if let Some((_, _, tex)) = &sm.preview {
        let side = ui.available_width().min(256.0);
        ui.add(egui::Image::new(tex).fit_to_exact_size(egui::vec2(side, side)));
    }
}

/// Editor for a smart material's layers: colour, material, and the mask
/// terms and breakup that place it.
fn smart_draft_editor(ui: &mut Ui, draft: &mut crate::smart::SmartMaterial) {
    use crate::smart::{MaskSource, MaskTerm, SmartLayer};
    use crate::ui_kit::{prop_field, prop_row, Fmt};
    let pal = UiPalette::of(ui);
    let mut remove_layer = None;
    for (li, layer) in draft.layers.iter_mut().enumerate() {
        ui.push_id(li, |ui| {
            // A Blender-style sub-panel per material layer.
            let title = layer.name.clone();
            crate::ui_kit::panel(ui, &format!("smart_layer_{li}"), &title, false, |ui| {
                    prop_row(ui, "Name", |ui| {
                        ui.add(crate::ui_kit::text_line(&mut layer.name).desired_width(ui.available_width()));
                    });
                    prop_row(ui, "Color", |ui| {
                        let [r, g, b] = layer.color;
                        let mut c = egui::Color32::from_rgb(r, g, b);
                        if ui.color_edit_button_srgba(&mut c).changed() {
                            layer.color = [c.r(), c.g(), c.b()];
                        }
                    });
                    prop_row(ui, "Blend", |ui| {
                        let mut mode = crate::io::BlendMode::from_byte(layer.blend);
                        egui::ComboBox::from_id_salt("blend")
                            .width(ui.available_width())
                            .selected_text(mode.name())
                            .show_ui(ui, |ui| {
                                for m in crate::io::BlendMode::ALL {
                                    ui.selectable_value(&mut mode, m, m.name());
                                }
                            });
                        layer.blend = mode.to_byte();
                    });
                    prop_field(ui, "Opacity", &mut layer.opacity, 0.0..=1.0, Fmt::pct());
                    prop_field(ui, "Roughness", &mut layer.roughness, 0.03..=1.0, Fmt::num(2).log());
                    prop_field(ui, "Metallic", &mut layer.metallic, 0.0..=1.0, Fmt::num(2));
                    prop_field(ui, "Height", &mut layer.height, -1.0..=1.0, Fmt::num(2));

                    ui.add_space(4.0);
                    ui.label(egui::RichText::new("Mask").color(pal.chrome_text_weak));
                    let mut remove_term = None;
                    for (ti, term) in layer.terms.iter_mut().enumerate() {
                        ui.push_id(ti, |ui| {
                            ui.horizontal(|ui| {
                                egui::ComboBox::from_id_salt("source")
                                    .selected_text(term.source.name())
                                    .show_ui(ui, |ui| {
                                        for s in MaskSource::ALL {
                                            ui.selectable_value(&mut term.source, s, s.name());
                                        }
                                    });
                                crate::ui_kit::check(ui, &mut term.invert, "Invert");
                                if crate::ui_kit::button(ui, "✕", crate::ui_kit::Btn::Normal)
                                    .on_hover_text("Remove term")
                                    .clicked()
                                {
                                    remove_term = Some(ti);
                                }
                            });
                            if term.source != MaskSource::Uniform {
                                prop_field(ui, "From", &mut term.low, 0.0..=1.0, Fmt::num(2));
                                prop_field(ui, "To", &mut term.high, 0.0..=1.0, Fmt::num(2));
                            }
                        });
                    }
                    if let Some(ti) = remove_term {
                        layer.terms.remove(ti);
                    }
                    if layer.terms.len() < 8
                        && crate::ui_kit::button(ui, "+ Term", crate::ui_kit::Btn::Normal)
                            .on_hover_text("Multiply in another mask source")
                            .clicked()
                    {
                        layer
                            .terms
                            .push(MaskTerm::new(MaskSource::Occlusion, 0.2, 0.8));
                    }

                    ui.add_space(4.0);
                    ui.label(egui::RichText::new("Breakup").color(pal.chrome_text_weak));
                    let b = &mut layer.breakup;
                    prop_field(ui, "Amount", &mut b.amount, 0.0..=1.0, Fmt::num(2))
                        .on_hover_text("How much world-space noise eats into the mask");
                    ui.add_enabled_ui(b.amount > 0.0, |ui| {
                        prop_field(ui, "Scale", &mut b.scale, 0.5..=64.0, Fmt::num(1).log());
                        prop_row(ui, "Seed", |ui| {
                            ui.add(egui::DragValue::new(&mut b.seed));
                        });
                    });
                    ui.add_space(2.0);
                    if crate::ui_kit::button(ui, "Remove layer", crate::ui_kit::Btn::Normal).clicked() {
                        remove_layer = Some(li);
                    }
                });
        });
    }
    if let Some(li) = remove_layer {
        draft.layers.remove(li);
    }
    if draft.layers.len() < 16 && crate::ui_kit::button(ui, "+ Layer", crate::ui_kit::Btn::Normal).clicked() {
        draft
            .layers
            .push(SmartLayer::new("New layer", [200, 200, 200]));
    }
}

fn finish_texture_change(core: &mut Core, status: String) {
    core.stroke = None;
    core.stroke_2d = None;
    core.canvas2d.needs_fit = true;
    core.needs_texture_upload = true;
    core.needs_material_upload = true;
    core.preview_gen += 1;
    core.status = status;
}

/// Pushes a CPU-side paint edit (3D stamp or 2D preview stamp) to the GPU:
/// recomposite + upload just the dirty texel rect when one was recorded,
/// otherwise fall back to a full atlas upload. Bumps the preview generation and
/// schedules the material-map recomposite + upload. Shared by the 3D viewport
/// and the 2D texture preview so both paint paths end with the same pipeline.
fn flush_paint_edit(core: &mut Core) {
    let mut uploaded_region = false;
    if let Some((x0, y0, x1, y1)) = core.mesh.as_ref().and_then(|m| m.dirty) {
        let (fw, fh, rx, ry, rw, rh) = {
            let mesh = core.mesh.as_ref().unwrap();
            let (fw, fh) = mesh
                .layers
                .first()
                .map(|l| (l.texture.width, l.texture.height))
                .unwrap_or((0, 0));
            (
                fw,
                fh,
                x0,
                y0,
                x1.saturating_sub(x0) + 1,
                y1.saturating_sub(y0) + 1,
            )
        };
        let region = core
            .mesh
            .as_ref()
            .and_then(|m| m.flattened_atlas_region(rx, ry, rw, rh));
        if let Some(region) = region {
            uploaded_region = core.renderer.update_texture_region(&region, rx, ry, fw, fh);
        }
        if uploaded_region {
            core.preview_patch = Some((rx, ry, rw, rh, fw, fh));
            if let Some(m) = core.mesh.as_mut() {
                m.dirty = None;
            }
            let (x1, y1) = (rx + rw - 1, ry + rh - 1);
            core.material_region = Some(match core.material_region {
                Some((a, b, c, d)) => (a.min(rx), b.min(ry), c.max(x1), d.max(y1)),
                None => (rx, ry, x1, y1),
            });
        } else {
            core.preview_patch = None;
            core.needs_texture_upload = true;
            core.needs_material_upload = true;
        }
    } else {
        core.preview_patch = None;
        core.needs_texture_upload = true;
        core.needs_material_upload = true;
    }
    core.preview_gen += 1;
}

fn viewport_ui(ui: &mut Ui, core: &mut Core) {
    let full_rect = ui.max_rect();

    // Remappable per-panel shortcuts: T toggles the 3D T-bar, and (when bound)
    // the UV overlay bar pin. Both consume only while the pointer is over the
    // viewport, so the texture editor keeps its own T for its picker.
    let bind_tools = *core.shortcuts.get(ShortcutAction::ToggleTools3d);
    let pressed_tools = bind_tools.is_bound()
        && core.recording.is_none()
        && ui
            .ctx()
            .input_mut(|i| i.consume_key(bind_tools.modifiers_of(), bind_tools.key_of()));
    if ui.rect_contains_pointer(full_rect) && pressed_tools {
        core.show_tool_strip = !core.show_tool_strip;
        core.status = if core.show_tool_strip {
            "Toolbar shown".to_string()
        } else {
            "Toolbar hidden".to_string()
        };
    }
    let bind_overlay = *core.shortcuts.get(ShortcutAction::ToggleOverlayBar);
    let pressed_overlay = bind_overlay.is_bound()
        && core.recording.is_none()
        && ui
            .ctx()
            .input_mut(|i| i.consume_key(bind_overlay.modifiers_of(), bind_overlay.key_of()));
    if ui.rect_contains_pointer(full_rect) && pressed_overlay {
        core.show_uv_checker_3d = !core.show_uv_checker_3d;
        core.status = if core.show_uv_checker_3d {
            "UV checker: on".to_string()
        } else {
            "UV checker: off".to_string()
        };
    }

    // The tools live in the app's toolbar now; nothing floats over the view.
    let strip_rect = egui::Rect::NOTHING;

    // Top-right corner: the navigation gizmo (six orthographic axis views + a
    // perspective home hub). Pointer gating is precise — only a small radius
    // around each dot/hub blocks painting, so the rest of the corner stays
    // paintable. (The overlay toggles live in the workspace header now.)
    let gizmo_size = 84.0;
    let gizmo_rect = egui::Rect::from_min_size(
        egui::pos2(full_rect.right() - 10.0 - gizmo_size, full_rect.top() + 8.0),
        egui::vec2(gizmo_size, gizmo_size),
    );
    let nav = core.viewport.as_ref().map(|vp| {
        nav_gizmo_build(
            &vp.camera,
            gizmo_rect.center(),
            gizmo_size * 0.30,
            UiPalette::of(ui),
        )
    });
    let gizmo_active = ui
        .input(|i| i.pointer.hover_pos())
        .is_some_and(|q| nav.as_ref().is_some_and(|n| n.hit(q).is_some()));

    // The offscreen texture always spans the full viewport.
    let size = full_rect.size();
    let (w, h) = (size.x.max(1.0) as u32, size.y.max(1.0) as u32);

    // Dynamic resolution: while the user is interacting (orbiting / panning /
    // zooming / painting) render the 3D scene at a reduced internal resolution
    // and let egui upscale it — motion hides the softness, and the visible FPS
    // jump is large. The instant interaction stops the scale snaps back to 1.0,
    // so the resting frame is full quality (nothing is ever degraded at rest).
    let interacting = ui.input(|i| {
        i.pointer.middle_down()
            || i.pointer.primary_down()
            || i.pointer.secondary_down()
            || i.smooth_scroll_delta != egui::Vec2::ZERO
    });
    let target_scale = if interacting { 0.75 } else { 1.0 };
    if core.vp_scale != target_scale {
        // Cheap, known & bounded transitions only: idle -> interacting and back.
        core.vp_scale = target_scale;
    }
    let (tw, th) = (
        ((w as f32 * core.vp_scale).ceil() as u32).max(2) & !1,
        ((h as f32 * core.vp_scale).ceil() as u32).max(2) & !1,
    );

    // Ensure viewport resources exist and match the current size.
    let needs_create = core.viewport.is_none();
    if let Some(vp) = core.viewport.as_mut() {
        if vp.textures.resize(&core.device, tw, th) {
            // The offscreen texture was recreated, so the egui native texture must be too.
            if let Some(old) = vp.texture_id.take() {
                core.egui_renderer.write().free_texture(&old);
            }
        }
        vp.camera.aspect = w as f32 / h.max(1) as f32;
    }
    let just_created = core.viewport.is_none();

    if needs_create || just_created {
        let textures = ViewportTextures::new(&core.device, tw, th);
        let camera = Camera::new(w as f32 / h.max(1) as f32);
        core.viewport = Some(ViewportResources {
            textures,
            texture_id: None,
            camera,
        });
    }

    // Restore the camera from a previous session (once) instead of fitting.
    if let Some((eye, target, radius, ortho)) = core.restore_view.take() {
        let vp = core.viewport.as_mut().unwrap();
        vp.camera.eye = eye;
        vp.camera.target = target;
        vp.camera.radius = radius;
        vp.camera.ortho = ortho;
        core.needs_fit = false;
    }

    // Re-register the viewport texture with egui when it changes size. Linear
    // filtering smooths the upscale of the reduced interaction-resolution frame
    // (and keeps panel resizes from looking blocky).
    let vp = core.viewport.as_mut().unwrap();
    if vp.texture_id.is_none() {
        let id = core.egui_renderer.write().register_native_texture(
            &core.device,
            &vp.textures.color_view,
            wgpu::FilterMode::Linear,
        );
        vp.texture_id = Some(id);
    }
    let _ = vp;

    // Handle camera interaction. LMB is painting; MMB orbits and Shift+MMB
    // pans. RMB is reserved for future tools. Wheel zooms the camera, or
    // (with Shift) resizes the brush. No widget is allocated here — inputs are
    // read straight from the context while the pointer is over the viewport rect.
    let rect = full_rect;
    let hovered = ui.rect_contains_pointer(rect)
        && !ui.rect_contains_pointer(strip_rect)
        && !gizmo_active;

    if core.needs_fit {
        let vp = core.viewport.as_mut().unwrap();
        vp.camera.fit(core.center, core.bounds_radius);
        core.needs_fit = false;
    }

    let (delta, scroll, m_middle, shift) = ui.input(|i| {
        (
            i.pointer.delta(),
            i.smooth_scroll_delta,
            i.pointer.middle_down(),
            i.modifiers.shift,
        )
    });

    let bind_fit = *core.shortcuts.get(ShortcutAction::Fit3d);
    if core.recording.is_none()
        && !ui.ctx().egui_wants_keyboard_input()
        && ui.rect_contains_pointer(full_rect)
        && bind_fit.is_bound()
        && ui
            .ctx()
            .input_mut(|i| i.consume_key(bind_fit.modifiers_of(), bind_fit.key_of()))
    {
        core.needs_fit = true;
    }

    let navigating = hovered && m_middle;
    if navigating {
        // Keep frames flowing while a navigation button is held so orbit/pan is smooth
        // even though no egui widget is capturing the drag.
        ui.ctx().request_repaint();
        let vp = core.viewport.as_mut().unwrap();
        vp.camera.aspect = w as f32 / h.max(1) as f32;
        if shift {
            vp.camera.pan(delta.x, delta.y, h as f32);
        } else {
            vp.camera.orbit(delta.x * 0.008, -delta.y * 0.008);
        }
    }

    if hovered && (scroll.x != 0.0 || scroll.y != 0.0) {
        ui.ctx().request_repaint();
        // On some platforms Shift+wheel surfaces as horizontal scroll, so pick
        // the dominant axis (Shift -> horizontal/brush, plain -> vertical/zoom).
        let amount = if shift {
            if scroll.x.abs() > scroll.y.abs() {
                scroll.x
            } else {
                scroll.y
            }
        } else if scroll.y.abs() > scroll.x.abs() {
            scroll.y
        } else {
            scroll.x
        };
        if shift {
            // Shift+wheel resizes the brush (screen-space radius).
            core.brush.size = (core.brush.size + amount * 0.8).clamp(1.0, 300.0);
        } else {
            let vp = core.viewport.as_mut().unwrap();
            // Blender-style: scroll up (positive egui delta) zooms in.
            vp.camera.zoom((-amount * 0.0015).exp());
            vp.camera.aspect = w as f32 / h.max(1) as f32;
        }
    }

    // RMB pops up the brush menu on press (like Blender), not on release:
    // waiting for a "click" made it feel slow and ignored presses that moved
    // a few pixels or were held a moment.
    let secondary_pressed = ui.input(|i| i.pointer.secondary_pressed());
    if hovered && !navigating && secondary_pressed && !core.brush_menu_open {
        if let Some(pos) = ui.input(|i| i.pointer.hover_pos()) {
            core.brush_menu_open = true;
            core.brush_menu_pos = Some(pos);
            ui.ctx().request_repaint();
        }
    }

    // Tool interaction: LMB paints / erases / fills / picks on the mesh.
    // Suppressed while the right-click brush menu is open so a click inside it
    // doesn't also paint on the model underneath. Locked layers still allow the
    // (read-only) picker, but reject paint / erase / fill.
    let edits_locked =
        core.active_tool != 3 && core.mesh.as_ref().map(active_layer_locked).unwrap_or(false);
    // The press must have *started* over the view: a drag that began on a
    // header field or a panel and ends over the model must not paint.
    // A quick click can arrive whole in one frame (press and release queued
    // while the app was idle): egui then reports neither `primary_down` nor
    // a `press_origin`, and the click painted nothing. Treat it as a stroke
    // of one dab, started where the click is.
    let quick_click = ui.input(|i| {
        i.pointer.button_pressed(egui::PointerButton::Primary)
            && i.pointer.button_released(egui::PointerButton::Primary)
    });
    let pressed_here = ui.input(|i| {
        i.pointer.press_origin().is_some_and(|p| rect.contains(p))
            || (quick_click && i.pointer.interact_pos().is_some_and(|p| rect.contains(p)))
    });
    // A decal layer's pixels come from its projection: LMB moves the decal.
    let decal_tool = decals::active(core);
    if decal_tool {
        decals::viewport_input(
            ui,
            rect,
            core,
            hovered && pressed_here && !navigating && !core.brush_menu_open,
        );
    }
    if hovered
        && pressed_here
        && !navigating
        && !core.brush_menu_open
        && !edits_locked
        && !decal_tool
        && (quick_click || ui.input(|i| i.pointer.primary_down()))
    {
        if let Some(pos) = ui.input(|i| i.pointer.hover_pos()) {
            let mut painted = false;
            let mut picked: Option<[u8; 4]> = None;
            // A brush or fill press on the model: make sure it lands on the
            // right layer (the chosen material's, or a colour layer).
            if core.stroke.is_none() && matches!(core.active_tool, 0 | 2) {
                let on_model = core
                    .viewport
                    .as_ref()
                    .zip(core.mesh.as_ref())
                    .is_some_and(|(vp, mesh)| {
                        let (x, y) = viewport_ndc(pos.x, pos.y, rect);
                        let (o, d) = vp.camera.ray(x, y);
                        crate::paint::mesh_raycast(mesh, o, d).is_some()
                    });
                if on_model {
                    ensure_paint_layer(core);
                }
            }
            // Mask painting lays white (reveal) and erases to hide; the brush
            // colour is swapped back right after this block.
            let paint_mask = painting_mask(core);
            let brush_color = core.brush.color;
            if paint_mask {
                core.brush.color = MASK_PAINT;
            }
            let mirror = core.symmetry;
            let mirror_center = core.center;
            {
                let vp = core.viewport.as_ref();
                let mesh = core.mesh.as_mut();
                if let (Some(vp), Some(mesh)) = (vp, mesh) {
                    let (ndc_x, ndc_y) = viewport_ndc(pos.x, pos.y, rect);
                    let (origin, dir) = vp.camera.ray(ndc_x, ndc_y);
                    if let Some(hit) = crate::paint::mesh_raycast(mesh, origin, dir) {
                        let began = core.stroke.is_none();
                        match core.active_tool {
                            0 | 1 | 2 | 4 if began => {
                                // One undo step per stroke (or per fill press).
                                core.palette_edit_pending = false;
                                core.history.record(snapshot_of(mesh));
                                // The fill tool (2) is a one-shot flood fill: it
                                // consumes no dab loop and no occlusion/pattern
                                // machinery, so skip the mesh-wide StampAccel
                                // build, the unwrap and the whole-texture stroke
                                // buffer. A StrokeState is still recorded so the
                                // `began` lifecycle (one undo per press) is
                                // unchanged; its `accel` simply stays `None`.
                                let accel = if core.active_tool == 2 {
                                    None
                                } else {
                                    let mut a = crate::paint::StampAccel::with_isolation(
                                        mesh,
                                        None,
                                        core.split_lock.then_some(hit.triangle),
                                    );
                                    a.surface_reach = core.surface_reach;
                                    Some(a)
                                };
                                // Pattern-locked texture strokes pin a tiled seamless
                                // fill to the click point through the captured
                                // world-space tangent frame: each texel's phase is
                                // its world position relative to that anchor, so
                                // the grid stays world-uniform no matter how the
                                // mesh's UV chart is laid out — no stretching across
                                // faces of differing texel density, and the
                                // pattern's world size is constant even if the dab
                                // radius changes mid-stroke.
                                let (pattern, unwrap) = if core.active_tool != 2
                                    && core.active_tool != 4
                                    && core.brush.pattern_lock == crate::brush::PatternLock::Aligned
                                    && core.brush.kind == crate::brush::FootprintKind::Sprite
                                    && core.brush.sprite.is_some()
                                {
                                    let world_r = screen_to_world_radius(
                                        &vp.camera,
                                        hit.position,
                                        core.brush.size,
                                        rect,
                                        w,
                                        h,
                                    );
                                    let (axis_u, axis_v) = crate::paint::brush_axes(
                                        &mesh.positions,
                                        &mesh.indices,
                                        hit.position,
                                        world_r,
                                        dir,
                                        None,
                                    );
                                    let pattern = crate::brush::PatternAnchor::Surface {
                                        pos: hit.position,
                                        axis_u,
                                        axis_v,
                                        radius: world_r,
                                    };
                                    // A "locked texture size" keeps the pattern
                                    // tile at the size it had when locking was
                                    // toggled on, no matter how the brush is
                                    // resized afterwards. Capture that size from
                                    // this first dab's world radius the first
                                    // time a locked stroke starts.
                                    if core.brush.texture_locked
                                        && core.brush.texture_size_lock <= 0.0
                                    {
                                        core.brush.texture_size_lock = world_r.max(1e-6);
                                    }
                                    // Unfold the whole reachable mesh once per
                                    // stroke so every dab (and the cursor
                                    // overlay) shares one field: phases run
                                    // *along the surface*, so a curved tile
                                    // wraps the curvature instead of collapsing
                                    // onto the anchor plane. A full unfold (not
                                    // a dab-sized patch) is what keeps the
                                    // pattern uniform all the way to the far
                                    // endpoint of a long drag — with a tiny
                                    // patch the far dabs fell back to the
                                    // chord and the stretching reappeared.
                                    // Triangles the unfold can't reach (split
                                    // parts) keep the anchor-plane chord via
                                    // the fallback.
                                    let unwrap = crate::paint::surface_unwrap(
                                        &mesh.positions,
                                        &mesh.indices,
                                        hit.position,
                                        axis_u,
                                        axis_v,
                                        hit.triangle,
                                        f32::INFINITY,
                                    );
                                    (Some(pattern), unwrap)
                                } else {
                                    (None, None)
                                };
                                // Pattern-locked strokes always allocate the stroke buffer: the
                                // replace blend must cap every overlap at one
                                // dab's worth, so the anchored texture never
                                // "fills up". Plain non-accumulative brushes
                                // allocate as before.
                                let stroke_alpha = if core.active_tool != 2 {
                                    if core.brush.accumulate && pattern.is_none() {
                                        None
                                    } else {
                                        let (tw, th) = mesh
                                            .active_layer_texture()
                                            .map(|t| (t.width as usize, t.height as usize))
                                            .unwrap_or((0, 0));
                                        if tw > 0 && th > 0 {
                                            Some(vec![0u8; tw * th])
                                        } else {
                                            None
                                        }
                                    }
                                } else {
                                    None
                                };
                                core.stroke = Some(StrokeState {
                                    last: pos,
                                    start: pos,
                                    last_dab: pos,
                                    acc: 0.0,
                                    next_t: 0.0,
                                    accel,
                                    stroke_alpha,
                                    pattern,
                                    unwrap,
                                    unwrap_upload: None,
                                    island: None,
                                });
                            }
                            _ => {}
                        }
                        match core.active_tool {
                            0 | 1 | 4 => {
                                // Dabs are spaced `brush_spacing` screen px apart,
                                // carrying the leftover travel across frames so a
                                // slow drag doesn't clump dabs and a fast flick
                                // still gets evenly spaced dabs along its path.
                                // Spacing 0 = continuous: step at half the brush
                                // radius so successive dabs always overlap.
                                let st = core.stroke.as_mut().expect("stroke recorded right above");
                                // `.effective_spacing()`: 0 (continuous) steps at
                                // half the brush radius so dabs always overlap.
                                // World-locked pattern strokes ride an even denser
                                // train (half the brush radius) so consecutive soft
                                // window masks overlap into one continuous stroke —
                                // no coin-edge chain, no density dip.
                                let spacing = if st.pattern.is_some() {
                                    core.brush.pattern_spacing()
                                } else {
                                    core.brush.effective_spacing()
                                };
                                let shift = ui.input(|i| i.modifiers.shift);
                                let mut dabs: Vec<egui::Pos2> = Vec::new();
                                if began {
                                    // The click itself is a dab.
                                    dabs.push(pos);
                                }
                                if shift {
                                    // Ride the straight line start -> cursor; emit
                                    // only dabs not yet covered by previous frames.
                                    let delta = pos - st.start;
                                    let t = delta.length();
                                    if t > 0.0 {
                                        let dir = delta / t;
                                        while st.next_t + spacing <= t {
                                            st.next_t += spacing;
                                            dabs.push(st.start + dir * st.next_t);
                                        }
                                    }
                                } else {
                                    let (dabs_here, acc, last_dab) =
                                        crate::paint::spaced_freehand_dabs(
                                            st.last,
                                            pos,
                                            st.last_dab,
                                            st.acc,
                                            spacing,
                                        );
                                    st.acc = acc;
                                    st.last_dab = last_dab;
                                    dabs.extend(dabs_here);
                                }
                                st.last = pos;
                                let is_rect = core.active_tool == 4;
                                let mode = if core.active_tool == 0 || core.active_tool == 4 {
                                    crate::paint::StampMode::Paint
                                } else {
                                    crate::paint::StampMode::Erase
                                };
                                // The brush object stays the single source of
                                // stamp properties (shape/sprite/color/…); only
                                // the mode varies per tool. Every dab below
                                // stamps `&core.brush` directly (no per-dab
                                // copies); the rect tool overrides the footprint
                                // with a square via `rect`. Pattern-aligned
                                // texture strokes ride the SAME spaced dab loop
                                // (each dab samples the anchored sprite phase
                                // through its footprint); the shared
                                // `stroke_alpha` buffer overlaps them into a
                                // flat non-accumulating replace.
                                core.brush.mode = mode;
                                for dab in dabs {
                                    let (dx, dy) = viewport_ndc(dab.x, dab.y, rect);
                                    let (o, d) = vp.camera.ray(dx, dy);
                                    // Mesh isolation picks *through* foreground
                                    // objects: while the stroke is locked to a
                                    // welded part, the dab ray ignores triangles
                                    // of other parts so it lands on the seeded
                                    // surface even when a separate part sits in
                                    // front of it. The stamp's own component
                                    // filter + occlusion still keep other parts
                                    // unpainted.
                                    let iso = st.accel.as_ref().and_then(|a| a.mesh_isolation());
                                    let rayhit = if let Some((seed, comps)) = iso {
                                        crate::paint::mesh_raycast_filtered(mesh, o, d, |tri| {
                                            comps.get(tri).copied() == Some(seed)
                                        })
                                    } else {
                                        crate::paint::mesh_raycast(mesh, o, d)
                                    };
                                    let Some(hi) = rayhit else { continue };
                                    // The brush's world radius comes from the
                                    // real dab, so its mirror images match it
                                    // even where they face the camera at a
                                    // different distance.
                                    let world_r = screen_to_world_radius(
                                        &vp.camera,
                                        hi.position,
                                        core.brush.size,
                                        rect,
                                        w,
                                        h,
                                    );
                                    // Symmetry casts the dab's ray mirrored
                                    // across the model's centre planes: the
                                    // mirrored "camera" sees the far side the
                                    // way this one sees the near side, so the
                                    // occlusion and facing gates agree.
                                    let mirrored = mirrored_rays(mirror, mirror_center, o, d)
                                        .into_iter()
                                        .filter_map(|(mo, md)| {
                                            crate::paint::mesh_raycast(mesh, mo, md)
                                                .map(|mh| (mh.position, mo, md))
                                        });
                                    let targets: Vec<_> =
                                        std::iter::once((hi.position, o, d)).chain(mirrored).collect();
                                    for (at, ro, rd) in targets {
                                        on_paint_target(mesh, paint_mask, |mesh| {
                                            crate::paint::apply_brush_stamp(
                                                mesh,
                                                at,
                                                world_r,
                                                ro,
                                                rd,
                                                if is_rect {
                                                    Some((world_r, world_r))
                                                } else {
                                                    None
                                                },
                                                &core.brush,
                                                st.accel.as_ref(),
                                                st.stroke_alpha.as_deref_mut(),
                                                st.pattern.as_ref(),
                                                st.unwrap.as_ref(),
                                            )
                                        });
                                    }
                                    painted = true;
                                }
                            }
                            2 if began => {
                                // Bucket fill: flood outward from the clicked
                                // texel through texels of similar colour,
                                // stopping at colour boundaries. The region is
                                // decided purely by colour, so split lock does
                                // not apply here — a fill spans the whole linked
                                // mesh part, crossing UV seams, and only colour
                                // boundaries stop it.
                                //
                                // `if began` is load-bearing: the enclosing block
                                // runs every frame the button is held, and a flood
                                // re-run per frame would re-seed on the texel the
                                // previous pass just recoloured and blend again, so
                                // the region would creep outward continuously while
                                // held. A fill is one press, one flood.
                                on_paint_target(mesh, paint_mask, |mesh| {
                                    crate::paint::fill_region(
                                        mesh,
                                        &hit,
                                        core.brush.color,
                                        core.brush.opacity,
                                        core.fill_tolerance,
                                    )
                                });
                                painted = true;
                            }
                            3 => {
                                if let Some(tex) = mesh.flattened_atlas() {
                                    picked = Some(crate::paint::pick_color(&tex, &hit));
                                }
                            }
                            _ => {}
                        }
                    }
                }
            }
            if paint_mask {
                core.brush.color = brush_color;
            }
            if let Some(c) = picked {
                core.brush.color = c;
                core.active_tool = 0;
                core.status = format!("Picked rgb({}, {}, {}) — back to Brush", c[0], c[1], c[2]);
            }
            if painted {
                // Paint/erase/fill only touch a bounded texel rect on the active
                // layer; recomposite + re-upload just that region instead of the
                // whole atlas. Fall back to a full upload when no dirty rect was
                // recorded or the GPU texture isn't ready at full size yet.
                flush_paint_edit(core);
                if core.active_tool == 1 {
                    core.status = "Erased — fully transparent (alpha 0) in the 3D view".to_string();
                }
                ui.ctx().request_repaint();
            }
        }
    }
    // End the stroke when the button is released or the pointer leaves.
    if !ui.input(|i| i.pointer.primary_down()) || !hovered {
        core.stroke = None;
    }

    // Push any freshly painted texels to the GPU before the render below: the
    // layers are flattened on the CPU, so upload is the composited atlas.
    if core.needs_texture_upload {
        if let (Some(tex), renderer) = (
            core.mesh.as_ref().and_then(|m| m.flattened_atlas()),
            &mut core.renderer,
        ) {
            renderer.update_texture(&tex);
        }
        core.needs_texture_upload = false;
    }
    // Same for the per-layer material map (roughness/metallic/emissive/ao),
    // which is a second texture sampled by the shader, and the height/bump
    // map that feeds the normal perturbation. Both are full-atlas
    // recomposites; during a fast paint stroke they're coalesced to at most
    // one upload per ~30 ms (the albedo region upload above stays per-dab), so
    // drawing frames stay cheap. When the stroke ends the pending upload
    // flushes immediately.
    // Painted texels only: composite and upload just their rect of the
    // three material maps (falls back to the full rebuild below if the GPU
    // textures aren't there yet).
    if !core.needs_material_upload {
        if let Some((x0, y0, x1, y1)) = core.material_region {
            let done = core.mesh.as_ref().is_some_and(|m| {
                let (fw, fh) = m
                    .layers
                    .iter()
                    .find(|l| l.visible && l.opacity > 0.0)
                    .map_or((0, 0), |l| (l.texture.width, l.texture.height));
                m.flattened_maps_region(x0, y0, x1 - x0 + 1, y1 - y0 + 1)
                    .is_some_and(|maps| core.renderer.update_maps_region(&maps, x0, y0, fw, fh))
            });
            if !done {
                core.needs_material_upload = true;
            }
            core.material_region = None;
        }
    }
    if core.needs_material_upload {
        let due =
            core.stroke.is_none() || core.last_material_upload.elapsed().as_millis() as u64 >= 30;
        if due {
            core.material_region = None;
            let material_map = core
                .mesh
                .as_ref()
                .and_then(|m| m.flattened_material_atlas());
            core.renderer.update_material_map(material_map.as_ref());
            let height_map = core.mesh.as_ref().and_then(|m| m.flattened_height_atlas());
            core.renderer.update_height_map(height_map.as_ref());
            let extras_map = core.mesh.as_ref().and_then(|m| m.flattened_extras_atlas());
            core.renderer.update_extras_map(extras_map.as_ref());
            core.needs_material_upload = false;
            core.last_material_upload = std::time::Instant::now();
        }
    }

    // Erased texels (alpha 0) are discarded by the shader — nothing is
    // composited over them; semi-transparent ones (0 < alpha < 1) are blended
    // source-over so the backdrop shows through.

    // Render the 3D scene into the offscreen viewport texture.
    let uv_mode = (core.show_uv_checker_3d as u32 * crate::render::UV_OVERLAY_CHECKER)
        | (core.show_uv_grid_3d as u32 * crate::render::UV_OVERLAY_GRID);
    core.renderer.set_uv_overlay(uv_mode);
    core.renderer.set_material(core.material);
    // 3D brush-cursor mask: the fragment shader traces the mesh a third time
    // and keeps only the surface fragments inside the brush footprint, so the
    // cursor reads as a stencil sitting on the model. Texture brush shapes get
    // a `shape == 3` mask that samples the sprite (its alpha is the coverage,
    // exactly like the stamp).
    if let Some(sprite) = core.brush.sprite.as_ref() {
        let sig = sprite_sig(sprite);
        core.renderer.set_brush_sprite(sig, sprite);
    }
    // The active 3D stroke's pattern-lock anchor, captured at stroke
    // start; the cursor preview uses it so the texture is glued to the
    // exact seam being painted. While hovering (no stroke) the anchor
    // falls back to the current hover pose below.
    let stroke_anchor = match &core.stroke {
        Some(st) => match st.pattern {
            Some(crate::brush::PatternAnchor::Surface {
                pos,
                axis_u,
                axis_v,
                radius,
            }) => Some((pos, axis_u, axis_v, radius)),
            _ => None,
        },
        None => None,
    };
    // Per-vertex surface phase field for the cursor overlay. While an aligned
    // sprite stroke is live the field is the stroke's own geodesic unwrap, so
    // the cursor previews the exact seam being painted; hovering, a throttled
    // unwrap of the hover pose keeps the preview glued to the cursor. The
    // shader interpolates these vertex phases per fragment, mirroring the
    // per-texel CPU phase on the very same triangles.
    // The cursor's phase field: the GPU buffer (built once per unwrap and
    // shared, so the renderer re-uploads it only when it changes) and the
    // phase origin a stamp-mode dab subtracts (its centre).
    let overlay_phases: Option<(std::sync::Arc<Vec<f32>>, [f32; 2])> = {
        let sprite_brush = core.brush.kind == crate::brush::FootprintKind::Sprite
            && core.brush.sprite.is_some()
            && matches!(core.active_tool, 0 | 1);
        let anchored =
            sprite_brush && core.brush.pattern_lock == crate::brush::PatternLock::Aligned;
        // Rubber-stamp texture dabs preview the same continuous per-dab field
        // the stamp paints with (`paint::dab_unwrap`), centred on the cursor.
        let dab = sprite_brush && !anchored;
        if !(anchored || dab) || !hovered || navigating || core.brush_menu_open {
            None
        } else {
            let hover_pos = ui.input(|i| i.pointer.hover_pos());
            let hit = hover_pos.and_then(|p| {
                let vp = core.viewport.as_ref()?;
                let mesh = core.mesh.as_ref()?;
                let (nx, ny) = viewport_ndc(p.x, p.y, rect);
                let (o, d) = vp.camera.ray(nx, ny);
                let hit = crate::paint::mesh_raycast(mesh, o, d)?;
                let r =
                    screen_to_world_radius(&vp.camera, hit.position, core.brush.size, rect, w, h);
                Some((hit, d, r))
            });
            match (hit, core.mesh.as_ref()) {
                (Some((hit, d, r)), Some(mesh)) => {
                    let n_verts = mesh.positions.len();
                    // Live aligned sprite stroke: the cursor previews the
                    // stroke's own geodesic unwrap (the exact seam being
                    // painted) while it covers the cursor.
                    let live = core.stroke.as_mut().and_then(|st| {
                        let apos = match (&st.pattern, &st.unwrap) {
                            (Some(crate::brush::PatternAnchor::Surface { pos, .. }), Some(_)) => {
                                *pos
                            }
                            _ => return None,
                        };
                        let u = st.unwrap.as_ref()?;
                        if (hit.position - apos).length() > u.radius() {
                            return Some(None);
                        }
                        let buf = st
                            .unwrap_upload
                            .get_or_insert_with(|| std::sync::Arc::new(u.upload(n_verts)))
                            .clone();
                        Some(Some((buf, [0.0, 0.0])))
                    });
                    if let Some(l) = live {
                        l
                    } else {
                        // Hover: a throttled unwrap of the hover pose keeps
                        // the preview glued to the cursor. Rebuilt when the
                        // cursor crosses into a new triangle, wanders half
                        // the brush radius, or ages past the throttle.
                        let now = std::time::Instant::now();
                        let fresh = match &core.hover_unwrap {
                            Some((at, tri, pos, _, _)) => {
                                *tri != hit.triangle as u32
                                    || (*pos - hit.position).length() > r * 0.5
                                    || now.duration_since(*at)
                                        >= std::time::Duration::from_millis(100)
                            }
                            None => true,
                        };
                        if fresh {
                            let axes = if dab {
                                crate::paint::stable_frame(
                                    &mesh.positions,
                                    &mesh.indices,
                                    hit.triangle,
                                )
                            } else {
                                Some(crate::paint::brush_axes(
                                    &mesh.positions,
                                    &mesh.indices,
                                    hit.position,
                                    r,
                                    d,
                                    None,
                                ))
                            };
                            core.hover_unwrap = axes.and_then(|(axis_u, axis_v)| {
                                let u = crate::paint::surface_unwrap(
                                    &mesh.positions,
                                    &mesh.indices,
                                    hit.position,
                                    axis_u,
                                    axis_v,
                                    hit.triangle,
                                    2.5 * r,
                                )?;
                                let buf = std::sync::Arc::new(u.upload(n_verts));
                                Some((now, hit.triangle as u32, hit.position, u, buf))
                            });
                        }
                        core.hover_unwrap.as_ref().and_then(|(_, _, pos, u, buf)| {
                            if (hit.position - *pos).length() > u.radius() {
                                return None;
                            }
                            // A dab's phase origin is its centre: the shader
                            // subtracts the phase under the cursor.
                            let origin = if dab {
                                u.phase_at(
                                    &mesh.positions,
                                    &mesh.indices,
                                    hit.triangle,
                                    hit.position,
                                )
                                .unwrap_or_default()
                            } else {
                                glam::Vec2::ZERO
                            };
                            Some((buf.clone(), [origin.x, origin.y]))
                        })
                    }
                }
                _ => None,
            }
        }
    };

    core.renderer.brush_overlay = {
        // 0 = round, 1 = square, 2 = diamond, 3 = texture-sprite. Rect tools
        // stamp a square footprint, so they get the square mask regardless of
        // the brush shape; a sprite shape with no sprite loads no mask (the
        // flat screen-space fallback cursor remains). Every sprite brush is
        // drawn as a texture-sprite: aligned texture brushes sample the
        // anchored, world-locked seam through it, dab brushes the plain
        // sprite.
        let overlay_shape: Option<u32> = match core.active_tool {
            4 => Some(1),
            0 | 1 => match core.brush.kind {
                crate::brush::FootprintKind::Round => Some(0),
                crate::brush::FootprintKind::Square => Some(1),
                crate::brush::FootprintKind::Diamond => Some(2),
                crate::brush::FootprintKind::Sprite if core.brush.sprite.is_some() => Some(3),
                crate::brush::FootprintKind::Sprite | crate::brush::FootprintKind::Rect => None,
            },
            _ => None,
        };
        if overlay_shape.is_some() && hovered && !navigating && !core.brush_menu_open && !decal_tool {
            let pos = ui.input(|i| i.pointer.hover_pos());
            pos.and_then(|p| {
                let vp = core.viewport.as_ref()?;
                let mesh = core.mesh.as_ref()?;
                let (nx, ny) = viewport_ndc(p.x, p.y, rect);
                let (o, d) = vp.camera.ray(nx, ny);
                crate::paint::mesh_raycast(mesh, o, d).map(|hit| {
                    let r = screen_to_world_radius(
                        &vp.camera,
                        hit.position,
                        core.brush.size,
                        rect,
                        w,
                        h,
                    );
                    let (axis_u, axis_v) = crate::paint::brush_axes(
                        &mesh.positions,
                        &mesh.indices,
                        hit.position,
                        r,
                        d,
                        None,
                    );
                    let shape = overlay_shape.expect("checked just above");
                    // Anchored pattern preview: while an aligned texture stroke
                    // is live the frame rides the stroke-start anchor, so the
                    // cursor shows the exact seam being painted; hovering, it
                    // centers the repeat on the cursor. Dab sprites preview as
                    // plain rubber stamps (no anchor).
                    let anchored = core.brush.pattern_lock == crate::brush::PatternLock::Aligned;
                    let anchor = if anchored {
                        let (ap, au, av, ar) =
                            stroke_anchor.unwrap_or((hit.position, axis_u, axis_v, r));
                        // Same "phase divider" rule as the 3D stamp
                        // (`paint.rs stamp_texels`): the pattern's world size
                        // locks to the stroke-start dab, or the captured fixed
                        // size when texture-locked. The shader cancels this
                        // against `texture_scale` via `r / anchor.w`.
                        let divider =
                            if core.brush.texture_locked && core.brush.texture_size_lock > 0.0 {
                                core.brush.texture_size_lock
                            } else {
                                ar.max(1e-6)
                            };
                        Some(crate::render::OverlayAnchor {
                            pos: ap,
                            axis_u: au,
                            axis_v: av,
                            radius: divider / core.brush.texture_scale.max(1e-6),
                        })
                    } else {
                        None
                    };
                    crate::render::BrushOverlay {
                        center: hit.position,
                        axis_u,
                        axis_v,
                        radius: r,
                        shape,
                        window: window_code(core.brush.texture_window),
                        // rgb: the colour the stroke lays down (the eraser
                        // previews as a dark scrim: it removes paint). a: the
                        // outline width as a fraction of the radius, ~1.5px.
                        color: {
                            let c = if core.active_tool == 1 {
                                [0.08, 0.08, 0.08]
                            } else {
                                core.brush.color.map(|v| v as f32 / 255.0)[..3]
                                    .try_into()
                                    .unwrap_or([1.0; 3])
                            };
                            [c[0], c[1], c[2], (1.5 / core.brush.size.max(1.0)).min(0.5)]
                        },
                        rotation: core.brush.rotation,
                        flip_x: core.brush.flip_x,
                        flip_y: core.brush.flip_y,
                        anchor,
                        phase_origin: overlay_phases.as_ref().map_or([0.0; 2], |p| p.1),
                        phases: overlay_phases.map(|p| p.0),
                    }
                })
            })
        } else {
            None
        }
    };
    if let Some(vp) = core.viewport.as_ref() {
        core.renderer
            .render(&vp.camera, &vp.textures.color_view, &vp.textures.depth_view);
    }

    // Draw the offscreen texture across the whole viewport (under the T-bar).
    // The render is fully opaque — transparency was already resolved to the
    // backdrop by skipping alpha<1 fragments entirely.
    if let Some(vp) = core.viewport.as_ref() {
        if let Some(tex_id) = vp.texture_id {
            ui.painter().image(
                tex_id,
                full_rect,
                egui::Rect::from_min_max(egui::pos2(0.0, 0.0), egui::pos2(1.0, 1.0)),
                egui::Color32::WHITE,
            );
        }
    }

    // Top-edge horizontal overlay bar (UV checker / grid toggles) + its
    // visibility button, floating over the render like the T-bar floats over
    // the left edge. The bar only draws while explicitly pinned.
    viewport_nav_gizmo(ui, core, gizmo_rect, nav.as_ref());

    // Brush preview shape: a fixed-size ring in screen pixels matching the brush
    // radius (Paint/Eraser) or a square outline (Rect). Shift+wheel
    // in the viewport resizes it.
    // The RMB brush menu is drawn before the cursor below (which returns
    // early once the renderer has the cursor on the surface).
    brush_menu_popup(ui, core);

    if (core.active_tool == 0 || core.active_tool == 1 || core.active_tool == 4)
        && hovered
        && !navigating
        && !core.brush_menu_open
        && !decal_tool
    {
        let pos = ui.input(|i| i.pointer.hover_pos());
        if let Some(pos) = pos {
            // Shape brushes, texture brushes with a sprite, and rect tools get
            // their cursor drawn by the renderer's 3D overlay pipeline whenever
            // the pointer is over the mesh, so no flat screen-space cursor is
            // needed there — showing one would double the mask. The egui
            // fallback below only appears when no surface mask exists (over
            // empty space, a sprite-less texture brush, or while the menu is
            // open).
            // Over the model the renderer draws the cursor on the surface
            // itself (every tool/brush combination has a surface mask), so a
            // flat screen-space shape never covers the mesh.
            let on_surface_mask = core
                    .mesh
                    .as_ref()
                    .zip(core.viewport.as_ref())
                    .is_some_and(|(mesh, vp)| {
                        let (nx, ny) = viewport_ndc(pos.x, pos.y, rect);
                        let (o, d) = vp.camera.ray(nx, ny);
                        crate::paint::mesh_raycast(mesh, o, d).is_some()
                    });
            if on_surface_mask {
                return;
            }
            let screen_r = core.brush.size;
            let painting = core.active_tool == 0 || core.active_tool == 4;
            let (_, stroke, dot) = if painting {
                (
                    egui::Color32::from_rgba_unmultiplied(
                        core.brush.color[0],
                        core.brush.color[1],
                        core.brush.color[2],
                        60,
                    ),
                    egui::Color32::from_rgba_unmultiplied(
                        core.brush.color[0],
                        core.brush.color[1],
                        core.brush.color[2],
                        255,
                    ),
                    egui::Color32::WHITE,
                )
            } else {
                (
                    egui::Color32::from_rgba_unmultiplied(255, 255, 255, 30),
                    egui::Color32::WHITE,
                    egui::Color32::WHITE,
                )
            };
            // Off the model there is no surface to preview on: show only the
            // footprint's outline, never a filled shape.
            let fill = egui::Color32::TRANSPARENT;
            if core.active_tool == 4 {
                let square =
                    egui::Rect::from_center_size(pos, egui::vec2(screen_r * 2.0, screen_r * 2.0));
                ui.painter().rect_filled(square, 0.0, fill);
                ui.painter().rect_stroke(
                    square,
                    0.0,
                    egui::Stroke::new(1.5, stroke),
                    egui::StrokeKind::Outside,
                );
            } else {
                match core.brush.kind {
                    crate::brush::FootprintKind::Round => {
                        ui.painter().circle_filled(pos, screen_r, fill);
                        ui.painter()
                            .circle_stroke(pos, screen_r, egui::Stroke::new(1.5, stroke));
                    }
                    crate::brush::FootprintKind::Square | crate::brush::FootprintKind::Rect => {
                        let square = egui::Rect::from_center_size(
                            pos,
                            egui::vec2(screen_r * 2.0, screen_r * 2.0),
                        );
                        ui.painter().rect_filled(square, 0.0, fill);
                        ui.painter().rect_stroke(
                            square,
                            0.0,
                            egui::Stroke::new(1.5, stroke),
                            egui::StrokeKind::Outside,
                        );
                    }
                    crate::brush::FootprintKind::Sprite => {
                        // WYSIWYG cursor: rasterize the actual stamp (frame
                        // shape + tiled sprite + rotation + flips, tinted) at
                        // the dab radius, so selecting Square/Diamond shows the
                        // square/diamond frame live under the cursor and it
                        // exactly matches the painted dab.
                        let Some(_sprite) = &core.brush.sprite else {
                            let square = egui::Rect::from_center_size(
                                pos,
                                egui::vec2(screen_r * 2.0, screen_r * 2.0),
                            );
                            ui.painter().rect_filled(square, 0.0, fill);
                            ui.painter().rect_stroke(
                                square,
                                0.0,
                                egui::Stroke::new(1.5, stroke),
                                egui::StrokeKind::Outside,
                            );
                            return;
                        };
                        let tex = brush_cursor_preview(ui.ctx(), core, screen_r);
                        let side = (screen_r * 2.0).max(1.0);
                        let square = egui::Rect::from_center_size(pos, egui::vec2(side, side));
                        ui.painter().image(
                            tex,
                            square,
                            egui::Rect::from_min_max(egui::pos2(0.0, 0.0), egui::pos2(1.0, 1.0)),
                            egui::Color32::WHITE,
                        );
                    }
                    crate::brush::FootprintKind::Diamond => {
                        let r = screen_r;
                        let pts = vec![
                            pos + egui::vec2(0.0, -r),
                            pos + egui::vec2(r, 0.0),
                            pos + egui::vec2(0.0, r),
                            pos + egui::vec2(-r, 0.0),
                        ];
                        ui.painter().add(egui::Shape::convex_polygon(
                            pts,
                            fill,
                            egui::Stroke::new(1.5, stroke),
                        ));
                    }
                }
            }
            ui.painter()
                .circle_stroke(pos, 2.0, egui::Stroke::new(1.0, dot));
            ui.ctx().request_repaint();
        }
    }

    // Pick tool: hide the OS cursor and draw the pipette icon (lucide, ISC)
    // centered so its tip sits near the pointer.
    if core.active_tool == 3 && hovered && !navigating && !core.brush_menu_open {
        ui.ctx().set_cursor_icon(egui::CursorIcon::None);
        if let (icon, Some(pos)) = (core.pick_icon_tex(), ui.input(|i| i.pointer.hover_pos())) {
            draw_pick_icon(ui.ctx(), icon, pos);
            ui.ctx().request_repaint();
        }
    }

    decals::handle_drop(ui, rect, core);
    decals::draw_gizmo(ui, rect, core, w, h);
    uvfix::banner(ui, rect, core);
}

/// Precomputed screen-space layout for the viewport navigation gizmo: six
/// orthographic axis views (front/back/right/left/top/bottom) plus the
/// perspective "home" hub. Pin positions are the world axis projected
/// orthographically onto the camera's right/up plane, so the widget mirrors the
/// model's visible orientation and each pin glides through the hub as its axis
/// swings toward the view direction (no snapping).
struct NavGizmo {
    center: egui::Pos2,
    /// Screen distance from the hub to each dot, in points.
    arm: f32,
    /// (view label, axis to look along, dot position, dot color).
    views: [(&'static str, glam::Vec3, egui::Pos2, egui::Color32); 6],
    /// Indices into `views` that are the positive (fully colored) axes.
    positives: [usize; 3],
    /// Per-view depth: `axis · forward`. Positive = toward the camera (front
    /// hemisphere, drawn solid); negative = behind it (drawn faint).
    depths: [f32; 6],
}

impl NavGizmo {
    /// Hit radius around each axis dot, in points.
    const DOT_R: f32 = 15.0;
    /// Hit radius around the home hub, in points. Kept smaller than `DOT_R`
    /// so the (more important) axis pins win any overlap at the center.
    const HUB_R: f32 = 9.0;

    /// Interactive target under `q`: `Some(6)` for the home hub, the index of
    /// a dot, or `None` for a dead corner where painting passes through. When
    /// a front pin passes over the hub (axis nearly view-aligned) the nearest
    /// target wins.
    fn hit(&self, q: egui::Pos2) -> Option<usize> {
        let mut best: Option<(usize, f32)> = None;
        let hub = self.center.distance(q);
        if hub <= Self::HUB_R {
            best = Some((6, hub));
        }
        for (i, (_, _, pt, _)) in self.views.iter().enumerate() {
            // Bias toward the front hemisphere so a faint back pin never steals
            // a click from the solid front pin it overlaps.
            let bias = if self.depths[i] < 0.0 { 8.0 } else { 0.0 };
            let d = pt.distance(q) + bias;
            if d <= Self::DOT_R && best.is_none_or(|(_, bd)| d < bd) {
                best = Some((i, d));
            }
        }
        best.map(|(i, _)| i)
    }
}

/// Position for a pin on the gizmo face. Orthographic projection of the world
/// axis onto the camera's right/up plane — deliberately NOT normalized: a pin's
/// distance from the hub is the axis' perpendicular component, so as an axis
/// swings toward the view direction its pin glides smoothly in to the center
/// (and back out the far side) instead of snapping/flickering on the rim.
fn nav_gizmo_build(
    camera: &crate::render::Camera,
    center: egui::Pos2,
    arm: f32,
    pal: UiPalette,
) -> NavGizmo {
    let forward = (camera.target - camera.eye).normalize_or_zero();
    let right = forward.cross(camera.up).normalize_or_zero();
    let up = right.cross(forward).normalize_or_zero();
    let pin_of = |dir: glam::Vec3| {
        let x = dir.dot(right);
        let y = -dir.dot(up);
        egui::pos2(center.x + x * arm, center.y + y * arm)
    };
    let axes = [
        glam::Vec3::X,
        glam::Vec3::NEG_X,
        glam::Vec3::Y,
        glam::Vec3::NEG_Y,
        glam::Vec3::Z,
        glam::Vec3::NEG_Z,
    ];
    // Vibrant, Blender-like axis hues (theme-tuned so they read on light too).
    // Both signs share the axis color (depth shading conveys near/far); every
    // pin carries its sign in the label.
    let red = pal.axis_x;
    let green = pal.axis_y;
    let blue = pal.axis_z;
    NavGizmo {
        center,
        arm,
        views: [
            ("Right", glam::Vec3::X, pin_of(glam::Vec3::X), red),
            ("Left", glam::Vec3::NEG_X, pin_of(glam::Vec3::NEG_X), red),
            ("Top", glam::Vec3::Y, pin_of(glam::Vec3::Y), green),
            (
                "Bottom",
                glam::Vec3::NEG_Y,
                pin_of(glam::Vec3::NEG_Y),
                green,
            ),
            ("Back", glam::Vec3::Z, pin_of(glam::Vec3::Z), blue),
            ("Front", glam::Vec3::NEG_Z, pin_of(glam::Vec3::NEG_Z), blue),
        ],
        positives: [0, 2, 4],
        depths: axes.map(|a| a.dot(forward)),
    }
}

/// Draws the viewport navigation gizmo as a Blender-style wireframe globe (a
/// translucent sphere with meridian rings, colored axis pins on the rim, home
/// hub in the center) and handles its clicks: an axis pin snaps the camera to
/// that orthographic view, the home hub returns to perspective. Only the
/// pins/hub block pointer input (see `NavGizmo::hit`), so the surrounding
/// corner of the viewport stays paintable.
fn viewport_nav_gizmo(ui: &mut Ui, core: &mut Core, rect: egui::Rect, nav: Option<&NavGizmo>) {
    let Some(nav) = nav else {
        return;
    };
    let resp = ui.allocate_rect(rect, egui::Sense::click());
    let p = ui.painter();
    let hovered = ui.input(|i| i.pointer.hover_pos()).and_then(|q| nav.hit(q));

    let c = nav.center;
    let pal = UiPalette::of(ui);
    // Blender-style: a faint disc behind it while hovered, axis lines from
    // the centre to the positive balls, positive axes as solid balls with
    // their letter inside, negative axes as smaller tinted balls. Drawn
    // back to front so nearer balls cover farther ones.
    if hovered.is_some() || ui.rect_contains_pointer(rect) {
        p.circle_filled(c, nav.arm + 14.0, egui::Color32::from_white_alpha(if pal.dark { 14 } else { 60 }));
    }
    let mut order: Vec<usize> = (0..6).collect();
    // depth = dot(axis, forward): larger points away from the viewer.
    order.sort_by(|a, b| nav.depths[*b].total_cmp(&nav.depths[*a]));
    let labels = ["X", "", "Y", "", "Z", ""];
    for i in order {
        let (_, _, pt, color) = nav.views[i];
        let positive = nav.positives.contains(&i);
        let hover = hovered == Some(i);
        // Far side a little dimmer, so the orientation reads at a glance.
        let fade = (0.75 - 0.25 * nav.depths[i]).clamp(0.5, 1.0);
        if positive {
            p.line_segment([c, pt], egui::Stroke::new(2.0, color.gamma_multiply(fade)));
            let r = if hover { 9.5 } else { 8.5 };
            p.circle_filled(pt, r, color.gamma_multiply(fade));
            if hover {
                p.circle_stroke(pt, r, egui::Stroke::new(1.5, egui::Color32::WHITE));
            }
            p.text(
                pt + egui::vec2(0.0, 0.5),
                egui::Align2::CENTER_CENTER,
                labels[i],
                egui::FontId::proportional(11.0),
                egui::Color32::from_rgb(20, 20, 22),
            );
        } else {
            let r = if hover { 8.0 } else { 7.0 };
            let fill = color.gamma_multiply(0.35 * fade);
            p.circle_filled(pt, r, fill);
            p.circle_stroke(
                pt,
                r - 0.75,
                egui::Stroke::new(1.5, color.gamma_multiply(if hover { 1.0 } else { 0.75 * fade })),
            );
        }
    }
    // Home hub: a small dot in the middle returns to perspective.
    let hub_hover = hovered == Some(6);
    p.circle_filled(
        c,
        if hub_hover { 5.5 } else { 4.0 },
        if hub_hover { pal.chrome_text } else { pal.chrome_text_weak.gamma_multiply(0.8) },
    );

    if resp.clicked() {
        let q = resp.interact_pointer_pos();
        if let Some(h) = q.and_then(|q| nav.hit(q)) {
            let vp = core.viewport.as_mut().unwrap();
            if h == 6 {
                vp.camera.view_home();
                core.status = "Perspective view".to_string();
            } else {
                let (label, axis, _, _) = &nav.views[h];
                vp.camera.look_along(*axis);
                core.status = format!("View: {} (orthographic)", label);
            }
        }
    }
    if let Some(h) = hovered {
        let label = if h == 6 {
            "Home (perspective)"
        } else {
            nav.views[h].0
        };
        resp.on_hover_text(label);
    }
}


/// One tool button of the toolbar (the active tool is highlighted).
fn tool_strip_button(ui: &mut Ui, core: &mut Core, index: usize, strip_width: f32) {
    let side = (strip_width - 6.0).max(22.0);
    let (rect, resp) = ui.allocate_exact_size(egui::vec2(side, side), egui::Sense::click());
    let pal = UiPalette::of(ui);
    let corner = egui::CornerRadius::same(RADIUS_CONTROL);
    let is_active = core.active_tool == index;
    let p = ui.painter();

    if is_active {
        p.rect_filled(rect, corner, ACCENT);
    } else if resp.hovered() {
        p.rect_filled(rect, corner, pal.field);
    }

    let tint = if is_active {
        ON_ACCENT
    } else if resp.hovered() {
        pal.chrome_text
    } else {
        pal.chrome_text_weak
    };

    let center = rect.center();
    let icon_size = (side - 12.0).max(16.0);
    let icon_rect = egui::Rect::from_center_size(center, egui::vec2(icon_size, icon_size));

    let icons = &core.icons;
    match index {
        0 => {
            if core.brush.sprite.is_some() || core.brush.kind == crate::brush::FootprintKind::Sprite
            {
                let tex = brush_cursor_preview(ui.ctx(), core, 32.0);
                p.image(
                    tex,
                    icon_rect,
                    egui::Rect::from_min_max(egui::pos2(0.0, 0.0), egui::pos2(1.0, 1.0)),
                    tint,
                );
            } else {
                p.image(
                    icons.brush.id(),
                    icon_rect,
                    egui::Rect::from_min_max(egui::pos2(0.0, 0.0), egui::pos2(1.0, 1.0)),
                    tint,
                );
            }
        }
        1 => {
            p.image(
                icons.eraser.id(),
                icon_rect,
                egui::Rect::from_min_max(egui::pos2(0.0, 0.0), egui::pos2(1.0, 1.0)),
                tint,
            );
        }
        2 => {
            p.image(
                icons.fill.id(),
                icon_rect,
                egui::Rect::from_min_max(egui::pos2(0.0, 0.0), egui::pos2(1.0, 1.0)),
                tint,
            );
        }
        3 => {
            p.image(
                icons.pick.id(),
                icon_rect,
                egui::Rect::from_min_max(egui::pos2(0.0, 0.0), egui::pos2(1.0, 1.0)),
                tint,
            );
        }
        4 => {
            p.image(
                icons.rect.id(),
                icon_rect,
                egui::Rect::from_min_max(egui::pos2(0.0, 0.0), egui::pos2(1.0, 1.0)),
                tint,
            );
        }
        _ => {}
    }

    let name = match index {
        0 => "Brush",
        1 => "Eraser",
        2 => "Fill Bucket",
        3 => "Pipette / Pick Color",
        4 => "Rectangle Stamp",
        _ => TOOLS.get(index).copied().unwrap_or("Tool"),
    };
    // Reflect the *actual* (remappable) shortcut instead of a stale literal.
    let tooltip = ShortcutAction::ALL
        .iter()
        .find(|a| a.tool_index() == Some(index))
        .map(|a| core.shortcuts.get(*a))
        .filter(|b| b.is_bound())
        .map(|b| format!("{} [{}]", name, b.label()))
        .unwrap_or_else(|| name.to_string());

    if resp.clicked() {
        core.active_tool = index;
        core.status = format!("Tool: {}", TOOLS[index]);
    }
    resp.on_hover_text(tooltip);
}

/// Renders the right-click brush menu as a floating popup over the viewport.
/// Closes on Escape or any click outside it.
fn brush_menu_popup(ui: &mut Ui, core: &mut Core) {
    if !core.brush_menu_open {
        return;
    }
    // Drawn at most once a frame even when multiple panels are visible.
    if core.brush_menu_rendered {
        return;
    }
    core.brush_menu_rendered = true;
    let pos = core.brush_menu_pos.unwrap_or_else(|| {
        ui.input(|i| i.pointer.hover_pos())
            .unwrap_or_else(|| ui.max_rect().left_top())
    });
    ui.ctx().request_repaint();
    let inner = egui::Area::new(egui::Id::new("viewport_brush_menu"))
        .order(egui::Order::Foreground)
        .fixed_pos(pos)
        .constrain(true)
        .show(ui.ctx(), |ui| {
            crate::ui_kit::popup_frame(ui).show(ui, |ui| {
                draw_brush_menu(ui, core);
            });
        });
    close_brush_menu_on_outside_click(ui, core, inner.response.rect);
}

/// Closes the brush menu on Escape or a new press outside the popup. Closing
/// is keyed to fresh presses (not the live cursor position) so dragging the
/// color picker around doesn't flicker the menu open/closed.
fn close_brush_menu_on_outside_click(ui: &mut Ui, core: &mut Core, popup_rect: egui::Rect) {
    let escape = ui.input(|i| i.key_pressed(egui::Key::Escape));
    // The press that opened the menu (at `brush_menu_pos`) isn't "outside".
    let opener = core.brush_menu_pos;
    let press_outside = ui.input(|i| {
        (i.pointer.primary_pressed() || i.pointer.secondary_pressed())
            && i.pointer
                .interact_pos()
                .is_some_and(|p| !popup_rect.expand(4.0).contains(p) && Some(p) != opener)
    });
    if escape || press_outside {
        core.brush_menu_open = false;
        core.brush_menu_pos = None;
    }
}

fn draw_brush_menu(ui: &mut Ui, core: &mut Core) {
    // A quick panel at the cursor (like Blender's RMB paint menu): the stroke
    // values, the color, and the brush shape. Everything else lives in the
    // sidebar, so this stays small and never runs off the screen.
    use crate::ui_kit::{self, Fmt};
    ui.set_width(236.0);
    ui.spacing_mut().item_spacing = egui::vec2(6.0, 4.0);
    ui_kit::field(ui, "Radius", &mut core.brush.size, 1.0..=300.0, Fmt::px().log());
    ui_kit::field(ui, "Strength", &mut core.brush.opacity, 0.0..=1.0, Fmt::pct());
    ui_kit::field(ui, "Hardness", &mut core.brush.hardness, 0.0..=1.0, Fmt::pct());
    ui.add_space(4.0);
    panels::color_picker_ui(ui, core);
    ui.add_space(2.0);
    panels::palette_swatches_ui(ui, core);
    ui.add_space(4.0);
    let mut shape = core.brush.kind;
    let shapes = [
        (crate::brush::FootprintKind::Round, "Round"),
        (crate::brush::FootprintKind::Square, "Square"),
        (crate::brush::FootprintKind::Diamond, "Diamond"),
    ];
    if ui_kit::segmented(ui, &mut shape, &shapes) {
        core.brush.kind = shape;
    }
    ui.add_space(2.0);
    ui.horizontal(|ui| {
        if ui_kit::button(ui, "Pick color", ui_kit::Btn::Normal)
            .on_hover_text("Switch to the Pick tool and click the model to sample a color")
            .clicked()
        {
            core.active_tool = 3;
            core.brush_menu_open = false;
            core.brush_menu_pos = None;
        }
        ui_kit::check(ui, &mut core.brush.accumulate, "Build-up").on_hover_text(
            "On: overlapping dabs in one stroke keep adding paint.\n\
             Off: a stroke never gets more opaque than its Strength.",
        );
    });
}

/// File-picker button "Load brush PNG…": promotes the brush to a sprite stamp
/// and loads the chosen image. Returns `true` when a sprite was actually loaded
/// (callers close their floating menu on success). Shared by the RMB brush menu
/// and the Brushes panel, so both accept image brushes the same way.
fn load_brush_png_button(ui: &mut Ui, core: &mut Core) -> bool {
    let mut loaded = false;
    ui.horizontal(|ui| {
        if ui.button("Load brush PNG…").clicked() {
            if let Some(path) = rfd::FileDialog::new()
                .add_filter("PNG", &["png"])
                .pick_file()
            {
                let path_str = path.to_string_lossy().into_owned();
                match crate::io::brush_sprite(&path_str) {
                    Ok(sprite) => {
                        core.brush.kind = crate::brush::FootprintKind::Sprite;
                        core.brush.sprite = Some(sprite);
                        core.status = format!("Loaded brush sprite: {path_str}");
                        loaded = true;
                    }
                    Err(e) => core.status = format!("Brush load failed: {e}"),
                }
            }
        }
    });
    loaded
}

/// Draws the pipette icon (lucide, ISC) at the cursor as the Pick-mode
/// pointer. The tip of the pipette (lower-left) sits near the actual click
/// point; the rest extends up-right. Drawn on a dedicated tooltip layer.
fn draw_pick_icon(ctx: &egui::Context, icon: &TextureHandle, cursor: egui::Pos2) {
    let id = egui::Id::new("pick_cursor");
    let painter = ctx.layer_painter(egui::LayerId::new(egui::Order::Tooltip, id));
    let size = 22.0;
    let offset = egui::vec2(8.0, 6.0); // shift so tip lines up with cursor
    let rect = egui::Rect::from_center_size(cursor + offset, egui::vec2(size, size));
    painter.image(
        icon.id(),
        rect,
        egui::Rect::from_min_max(egui::pos2(0.0, 0.0), egui::pos2(1.0, 1.0)),
        egui::Color32::WHITE,
    );
}

/// Numeric code for the texture paint-window shape (0 round, 1 square, 2
/// diamond), shared by the sig, the preview and the GPU cursor overlay.
fn window_code(win: crate::brush::Window) -> u32 {
    match win {
        crate::brush::Window::Round | crate::brush::Window::SpriteBounds => 0,
        crate::brush::Window::Square => 1,
        crate::brush::Window::Diamond => 2,
    }
}

/// The paint-window falloff, mirroring `brush::Window::mask`: `1.0` across the
/// flat core (up to half the radius), then a C¹ smoothstep skirt to `0.0` at
/// the rim (`t >= 1`). The preview applies this to the same normalized
/// `t` (`shape distance / radius`) the stamp uses, so the square/diamond
/// frames read exactly as painted.
fn window_mask(t: f32) -> f32 {
    let t = t.clamp(0.0, 1.0);
    if t <= 0.5 {
        1.0
    } else {
        let x = (t - 0.5) * 2.0;
        1.0 - x * x * (3.0 - 2.0 * x)
    }
}

/// Fingerprint of everything that changes the settings preview's look.
fn settings_preview_sig(core: &Core) -> u64 {
    let b = &core.brush;
    let mut h = 0x6a09_e667_f3bc_c909u64;
    h = h.rotate_left(17) ^ (b.kind as u8 as u64);
    h = h.rotate_left(17) ^ b.rotation.to_bits() as u64;
    h = h.rotate_left(17) ^ b.texture_scale.to_bits() as u64;
    h = h.rotate_left(17) ^ b.opacity.to_bits() as u64;
    h = h.rotate_left(17) ^ window_code(b.texture_window) as u64;
    // Combine the two flip flags and the four RGBA bytes into disjoint bit
    // ranges and xor them in at once, so every field change is guaranteed to
    // alter the signature (naively mixing `^` and `|` leaves a field's bits at
    // the mercy of whatever the accumulator already holds).
    let flips = (b.flip_x as u64) | ((b.flip_y as u64) << 1);
    let rgba = ((b.color[3] as u64) << 8)
        | ((b.color[0] as u64) << 16)
        | ((b.color[1] as u64) << 24)
        | ((b.color[2] as u64) << 32);
    h = h.rotate_left(17) ^ flips ^ rgba;
    if let Some(s) = &b.sprite {
        h = h.rotate_left(17) ^ sprite_sig(s);
    }
    h
}

/// Rasterizes the current brush into `px`×`px`. Geometric footprints paint
/// their signed-distance rim in the brush tint at `opacity`; texture brushes
/// sample a tiling of the sprite (rotation + flips per tile) masked by the
/// paint window (`texture_window`) — the sprite's alpha is the coverage and
/// the tint color the paint, mirroring how a stamp lands. The mask uses the
/// same normalized distance + [`window_mask`] falloff as `brush::Window::mask`,
/// so square and diamond frames read their exact painted shapes.
///
/// `dab_radius` (canvas px) makes the frame fill the image and sizes the tile
/// cell from the sprite-to-dab mapping the stamp uses (`sw/m · 2r`), so the
/// 2D canvas cursor shows the stamp texel-for-texel. `None` uses the panel's
/// fixed `CELL_BASE × texture_scale` repeat. `checker` draws the transparency
/// checkerboard (panel) or leaves texels transparent (cursor overlay).
fn render_settings_preview(
    core: &Core,
    px: u32,
    dab_radius: Option<f32>,
    checker: bool,
) -> egui::ColorImage {
    let b = &core.brush;
    let n = px as f32;
    let r = match dab_radius {
        Some(_) => n * 0.5,
        None => n * 0.30,
    };
    let tint = b.color;
    let fa = ((tint[3] as f32 / 255.0) * b.opacity.clamp(0.0, 1.0)).clamp(0.06, 1.0);
    let (tw, th) = match &b.sprite {
        Some(s) => (s.width.max(1) as usize, s.height.max(1) as usize),
        None => (1, 1),
    };
    let m = (tw.max(th) as f32).max(1.0);
    let (cellx, celly) = match dab_radius {
        // The stamp maps the sprite's longest side to the dab diameter (`2r`),
        // so in image px (drawn at `2·dab_radius`) the tile is `sw/m · n`.
        Some(_) => (tw as f32 / m * n, th as f32 / m * n),
        None => {
            let cell = (CELL_BASE * b.texture_scale.clamp(0.1, 6.0)).max(10.0);
            (cell, cell)
        }
    };
    let (sr, cr) = b.rotation.sin_cos();
    let mut out = Vec::with_capacity((px * px) as usize);
    for y in 0..px as usize {
        for x in 0..px as usize {
            let dx = x as f32 + 0.5 - n * 0.5;
            let dy = y as f32 + 0.5 - n * 0.5;
            // Normalized distance to the footprint rim in dab radii (t = 1 at
            // the rim). Geometric brushes shape by kind; texture brushes shape
            // by the paint-window mask (`texture_window`), matching
            // `brush::Window::mask` exactly (square: inscribed square, diamond:
            // inscribed diamond with vertices on the axes).
            let t = match b.kind {
                crate::brush::FootprintKind::Round => (dx * dx + dy * dy).sqrt() / r,
                crate::brush::FootprintKind::Diamond => (dx.abs() + dy.abs()) / r,
                crate::brush::FootprintKind::Square | crate::brush::FootprintKind::Rect => {
                    (dx.abs() / r).max(dy.abs() / r)
                }
                crate::brush::FootprintKind::Sprite => match b.texture_window {
                    crate::brush::Window::Round | crate::brush::Window::SpriteBounds => {
                        (dx * dx + dy * dy).sqrt() / r
                    }
                    crate::brush::Window::Square => (dx.abs() / r).max(dy.abs() / r),
                    crate::brush::Window::Diamond => (dx.abs() + dy.abs()) / r,
                },
            };
            let cov = window_mask(t);
            // Checkerboard backdrop.
            let cb = if checker {
                if ((x / 8) + (y / 8)) % 2 == 0 {
                    [232, 232, 232]
                } else {
                    [208, 208, 208]
                }
            } else {
                [0, 0, 0]
            };
            let (fc, alpha) = if let Some(sp) = &b.sprite {
                let (sx, sy, sz, sa) = if dab_radius.is_some() {
                    // Cursor / stamp mode: FIT ONE SPRITE inside the painted
                    // dab (rubber-stamp style), so the preview reads as the
                    // single framed brush — never a repeated tile. The sprite
                    // box is the same aspect-correct fit the brush paints
                    // (longest side = the dab, rotated + flipped), and
                    // whatever falls outside the box is transparent, so the
                    // frame mask alone shapes the visible stamp.
                    let hw = r * tw as f32 / m;
                    let hh = r * th as f32 / m;
                    // Inverse sprite↔screen rotation (matches the painted
                    // stamp: sprite-local (x,y) → screen (x·cr − y·sr, …)),
                    // then flips, then the boxed fit test.
                    let x_local = dx * cr + dy * sr;
                    let y_local = -dx * sr + dy * cr;
                    let mut su = x_local / hw;
                    let mut sv = y_local / hh;
                    if b.flip_x {
                        su = -su;
                    }
                    if b.flip_y {
                        sv = -sv;
                    }
                    if su.abs() > 1.0 || sv.abs() > 1.0 {
                        (0u8, 0u8, 0u8, 0.0f32)
                    } else {
                        let u = ((su * 0.5 + 0.5) * tw as f32).floor().max(0.0) as usize % tw;
                        let v = ((sv * 0.5 + 0.5) * th as f32).floor().max(0.0) as usize % th;
                        let idx = (v * tw + u) * 4;
                        let a = sp.rgba[idx + 3] as f32 / 255.0;
                        (sp.rgba[idx], sp.rgba[idx + 1], sp.rgba[idx + 2], a)
                    }
                } else {
                    // Panel mode: show the tiled repeat (world-size) look.
                    // Tile the plane: local coords in the cell around the dab,
                    // rotated + flipped into sprite space, nearest-texel read.
                    let lx = (dx + cellx * 0.5).rem_euclid(cellx) - cellx * 0.5;
                    let ly = (dy + celly * 0.5).rem_euclid(celly) - celly * 0.5;
                    let (mut rx, mut ry) = (lx * cr - ly * sr, lx * sr + ly * cr);
                    if b.flip_x {
                        rx = -rx;
                    }
                    if b.flip_y {
                        ry = -ry;
                    }
                    let su =
                        ((rx + cellx * 0.5) / cellx * tw as f32).floor().max(0.0) as usize % tw;
                    let sv =
                        ((ry + celly * 0.5) / celly * th as f32).floor().max(0.0) as usize % th;
                    let idx = (sv * tw + su) * 4;
                    // Sprite alpha = coverage; sprite rgb modulates the tint.
                    let a = sp.rgba[idx + 3] as f32 / 255.0;
                    (sp.rgba[idx], sp.rgba[idx + 1], sp.rgba[idx + 2], a)
                };
                (
                    [
                        (sx as f32 * tint[0] as f32 / 255.0) as u8,
                        (sy as f32 * tint[1] as f32 / 255.0) as u8,
                        (sz as f32 * tint[2] as f32 / 255.0) as u8,
                    ],
                    cov * fa * sa,
                )
            } else {
                ([tint[0], tint[1], tint[2]], cov * fa)
            };
            let a = alpha.clamp(0.0, 1.0);
            if checker {
                let r8 = (cb[0] as f32 + (fc[0] as f32 - cb[0] as f32) * a) as u8;
                let g8 = (cb[1] as f32 + (fc[1] as f32 - cb[1] as f32) * a) as u8;
                let b8 = (cb[2] as f32 + (fc[2] as f32 - cb[2] as f32) * a) as u8;
                out.push(egui::Color32::from_rgba_unmultiplied(r8, g8, b8, 255));
            } else {
                out.push(egui::Color32::from_rgba_unmultiplied(
                    fc[0],
                    fc[1],
                    fc[2],
                    (a * 255.0).round() as u8,
                ));
            }
        }
    }
    egui::ColorImage::new([px as usize, px as usize], out)
}

/// Cached WYSIWYG dab texture for the floating cursors and the T-bar brush
/// button: the exact stamp the current brush paints, rasterized at `dab_px`
/// so the frame fills the image (see `render_settings_preview`). Reuses
/// `settings_preview_flat`, keyed on the settings signature plus the radius;
/// the 3D viewport cursor, 2D canvas cursor, and toolbar icon all draw the
/// same masked dab so none of them lingers on the raw round sprite.
fn brush_cursor_preview(ctx: &egui::Context, core: &mut Core, dab_px: f32) -> egui::TextureId {
    const RASTER: u32 = 128;
    let sig = settings_preview_sig(core);
    let rkey = (dab_px.clamp(1.0, 512.0) * 2.0) as u32;
    let stale = core
        .settings_preview_flat
        .as_ref()
        .map(|(s, r, _)| *s != sig || *r != rkey)
        .unwrap_or(true);
    if stale {
        let image = render_settings_preview(core, RASTER, Some(dab_px), false);
        let handle = ctx.load_texture(
            format!("settings_preview_flat_{sig:016x}_{rkey}"),
            image,
            egui::TextureOptions::LINEAR,
        );
        core.settings_preview_flat = Some((sig, rkey, handle));
    }
    core.settings_preview_flat.as_ref().unwrap().2.id()
}

/// Base repeat-cell size (in preview px at `texture_scale = 1`) for the
/// texture-brush preview.
const CELL_BASE: f32 = 46.0;

/// Snapshot the palette library before a mutation so Ctrl+Z can restore it.
/// Keeps at most 64 steps; redo is cleared on a fresh edit.
fn record_palette(core: &mut Core) {
    core.palette_prev.push(core.palettes.clone());
    if core.palette_prev.len() > 64 {
        core.palette_prev.remove(0);
    }
    core.palette_redo.clear();
    core.palette_edit_pending = true;
}

/// Armed-confirmation ids for the destructive palette buttons.
const PALETTE_CONFIRM_CLEAR: u8 = 1;
const PALETTE_CONFIRM_DELETE: u8 = 2;
const PALETTE_CONFIRM_ARM_MS: u128 = 2000;

/// Drains a stale armed confirmation (first click on a destructive button arms
/// it; if the user walks away the label turns back to normal after ~2 s).
fn expire_palette_confirm(core: &mut Core) {
    let stale = core
        .palette_confirm
        .as_ref()
        .is_some_and(|(_, t)| t.elapsed().as_millis() > PALETTE_CONFIRM_ARM_MS);
    if stale {
        core.palette_confirm = None;
    }
}

/// Strips characters that would be awkward in a file name used as an export
/// suggestion (the exporter still lets the user pick any path).
fn sanitize_file_name(name: &str) -> String {
    let mut out: String = name
        .chars()
        .map(|c| {
            if c.is_whitespace() || "\\/:*?\"<>|".contains(c) {
                '_'
            } else {
                c
            }
        })
        .collect();
    if out.is_empty() {
        out = "palette".to_string();
    }
    out
}

/// Sets the brush from a library entry, keeping the current tool active (the
/// footprint changes; an eraser in use stays an eraser) and clearing any stale
/// stamp transform.
/// Re-attach the saved library brush's texture on startup. A texture brush
/// whose texture can't be found becomes Round: the stamp would paint a round
/// dab anyway, and the cursor must show what actually lands on the surface.
fn restore_brush_entry(core: &mut Core, entry: Option<&(String, String)>) {
    core.brushes.refresh();
    let found = entry.and_then(|(name, cat)| {
        core.brushes
            .entries
            .iter()
            .position(|e| &e.name == name && &e.category == cat)
    });
    if let Some(i) = found {
        core.brushes.selected = Some(i);
        let e = &core.brushes.entries[i];
        if core.brush.kind == crate::brush::FootprintKind::Sprite
            && !matches!(e.kind, crate::brushes::BrushKind::Shape(_))
        {
            core.brush.sprite = Some(e.sprite.clone());
        }
    }
    if core.brush.kind == crate::brush::FootprintKind::Sprite && core.brush.sprite.is_none() {
        core.brush.kind = crate::brush::FootprintKind::Round;
    }
}

fn apply_brush(core: &mut Core, index: usize) {
    use crate::brushes::BrushKind;
    let Some(entry) = core.brushes.entries.get(index) else {
        return;
    };
    match entry.kind {
        BrushKind::Shape(shape) => {
            core.brush.kind = shape.into();
            core.brush.sprite = None;
        }
        BrushKind::Texture => {
            core.brush.kind = crate::brush::FootprintKind::Sprite;
            core.brush.sprite = Some(entry.sprite.clone());
            core.brush.pattern_lock = crate::brush::PatternLock::Aligned;
        }
        BrushKind::Stamp => {
            core.brush.kind = crate::brush::FootprintKind::Sprite;
            core.brush.sprite = Some(entry.sprite.clone());
            core.brush.pattern_lock = crate::brush::PatternLock::Dab;
        }
    }
    core.brush.rotation = 0.0;
    core.brush.flip_x = false;
    core.brush.flip_y = false;
    // Eraser and Fill keep going with the new brush. The Rectangle Stamp
    // and the color picker ignore the brush entirely, so picking a brush
    // there means "paint with this": switch to the Brush tool, or the pick
    // looks like it did nothing (a Diamond still painting squares).
    if matches!(core.active_tool, 3 | 4) {
        core.active_tool = 0;
    }
    core.status = format!("Brush: {} · {}", entry.name, entry.category);
    core.brushes.selected = Some(index);
}

/// Renders a brush's coverage mask as dark marks on a light ground, the
/// classic way brush packs show their stamps.
fn brush_thumb_image(sprite: &crate::io::TextureData) -> ColorImage {
    let pixels = sprite
        .rgba
        .chunks_exact(4)
        .map(|px| {
            let cov = px[3] as f32 / 255.0;
            let v = (235.0 * (1.0 - cov) + 16.0 * cov).round() as u8;
            egui::Color32::from_rgb(v, v, v)
        })
        .collect();
    ColorImage::new([sprite.width as usize, sprite.height as usize], pixels)
}

/// Where the brush library lives: `$PIXFORGE_BRUSHES` if set, else a
/// `brushes/` folder next to the executable, else `./brushes`.
///
/// The exe-relative lookup is what makes an installed build work: a Start Menu
/// or desktop shortcut leaves the CWD at `C:\Windows\System32`, so a
/// CWD-relative folder would come up empty there. It is checked before the CWD
/// so that an installed copy always wins over a stray folder in the CWD.
fn brushes_folder() -> std::path::PathBuf {
    if let Some(path) = std::env::var_os("PIXFORGE_BRUSHES") {
        return std::path::PathBuf::from(path);
    }
    if let Some(dir) = std::env::current_exe()
        .ok()
        .and_then(|exe| exe.parent().map(|p| p.join("brushes")))
        .filter(|p| p.is_dir())
    {
        return dir;
    }
    std::env::current_dir()
        .unwrap_or_else(|_| std::path::PathBuf::from("."))
        .join("brushes")
}

fn texture_ui(ui: &mut Ui, core: &mut Core) {
    let gen = core.preview_gen;
    let dims = core
        .mesh
        .as_ref()
        .and_then(|m| m.layers.first())
        .map(|l| (l.texture.width, l.texture.height));

    if let Some((tw, th)) = dims {
        if core.texture_preview.as_ref().map(|p| p.gen) != Some(gen) {
            // Incremental: a stroke flush recomposites + records the dirty
            // texel rect; patch exactly that rect into the cached egui texture
            // so a paint edit never recomposites or re-uploads the whole atlas.
            let patched = core
                .preview_patch
                .take()
                .and_then(|(x0, y0, w, h, fw, fh)| {
                    if fw != tw || fh != th {
                        // Atlas changed size (resize/blank/load); the stale
                        // region is invalid — fall through to a full rebuild.
                        return None;
                    }
                    let region = core.mesh.as_ref()?.flattened_atlas_region(x0, y0, w, h)?;
                    let p = core.texture_preview.as_mut()?;
                    let pixels = region
                        .rgba
                        .chunks_exact(4)
                        .map(|px| egui::Color32::from_rgba_unmultiplied(px[0], px[1], px[2], px[3]))
                        .collect();
                    let img =
                        ColorImage::new([region.width as usize, region.height as usize], pixels);
                    p.handle.set_partial(
                        [x0 as usize, y0 as usize],
                        img,
                        egui::TextureOptions::NEAREST,
                    );
                    p.gen = gen;
                    Some(())
                })
                .is_some();
            if !patched {
                // Full rebuild: a structure change (resize/blank/layer ops/
                // visibility) or no patch — flatten the whole atlas into a
                // fresh egui copy. Only runs when the preview actually changes.
                if let Some(tex) = core.mesh.as_ref().and_then(|m| m.flattened_atlas()) {
                    let pixels = tex
                        .rgba
                        .chunks_exact(4)
                        .map(|px| egui::Color32::from_rgba_unmultiplied(px[0], px[1], px[2], px[3]))
                        .collect();
                    let img = ColorImage::new([tex.width as usize, tex.height as usize], pixels);
                    match core.texture_preview.as_mut() {
                        Some(p) => {
                            p.handle.set(img, egui::TextureOptions::NEAREST);
                            p.gen = gen;
                        }
                        None => {
                            let handle = ui.ctx().load_texture(
                                format!("albedo_preview_{gen}"),
                                img,
                                egui::TextureOptions::NEAREST,
                            );
                            core.texture_preview = Some(PreviewTexture { gen, handle });
                        }
                    }
                }
            }
        }

        if let Some(handle_id) = core.texture_preview.as_ref().map(|p| p.handle.id()) {
            let (tw_f, th_f) = (tw.max(1) as f32, th.max(1) as f32);

            // Re-fit after load/resize/blank: center the atlas and scale it to
            // fill the available panel area.
            if core.canvas2d.needs_fit {
                let avail = ui.available_size();
                let zoom = (avail.x / tw_f).min(avail.y / th_f);
                core.canvas2d.zoom = zoom.clamp(0.01, 64.0);
                core.canvas2d.center = egui::Vec2::ZERO;
                core.canvas2d.needs_fit = false;
            }


            // The canvas widget fills the whole panel; a dark backdrop sits
            // behind the atlas.
            let (rect, _resp) =
                ui.allocate_exact_size(ui.available_size(), egui::Sense::click_and_drag());
            let pal = UiPalette::of(ui);
            ui.painter().rect_filled(rect, 0.0, pal.well);

            // T over the canvas toggles the toolbar, like over the 3D view.
            let strip_rect = egui::Rect::NOTHING;
            let bind_2d = *core.shortcuts.get(ShortcutAction::ToggleTools2d);
            if core.recording.is_none()
                && (ui.rect_contains_pointer(rect)
                    || ui
                        .input(|i| i.pointer.hover_pos())
                        .is_some_and(|p| strip_rect.expand(2.0).contains(p)))
                && bind_2d.is_bound()
                && ui
                    .ctx()
                    .input_mut(|i| i.consume_key(bind_2d.modifiers_of(), bind_2d.key_of()))
            {
                core.show_tool_strip = !core.show_tool_strip;
                core.status = if core.show_tool_strip {
                    "Toolbar shown".to_string()
                } else {
                    "Toolbar hidden".to_string()
                };
            }

            // Camera + painting input, all from *raw* pointer events read straight off
            // the context — exactly like the 3D viewport (which has always
            // painted reliably) — never egui widget `Response` flags, which the
            // dock & scroll layers occasionally interfere with. The
            // `click_and_drag` allocation above stays purely so the canvas
            // claims the drag and the enclosing ScrollArea doesn't scroll the
            // panel mid-stroke.
            let canvas_hovered = ui.rect_contains_pointer(rect);
            let strip_active = ui.rect_contains_pointer(strip_rect);
            let hovered = canvas_hovered && !strip_active;
            let pointer = ui.input(|i| i.pointer.hover_pos());
            let primary_down = ui.input(|i| i.pointer.primary_down());
            let pressed = ui.input(|i| i.pointer.button_pressed(egui::PointerButton::Primary));
            let released = ui.input(|i| i.pointer.button_released(egui::PointerButton::Primary));

            // RMB pops up the brush menu over the canvas, exactly like the 3D
            // viewport (color, pick, brush type, accumulate, load PNG).
            let secondary_pressed = ui.input(|i| i.pointer.secondary_pressed());
            if hovered && secondary_pressed && !core.brush_menu_open {
                if let Some(pos) = ui.input(|i| i.pointer.hover_pos()) {
                    core.brush_menu_open = true;
                    core.brush_menu_pos = Some(pos);
                    ui.ctx().request_repaint();
                }
            }

            // Fit the 2D canvas via the remappable shortcut (default F), like
            // the 3D viewport's Fit.
            let bind_fit_2d = *core.shortcuts.get(ShortcutAction::Fit2d);
            if core.recording.is_none()
                && hovered
                && !ui.ctx().egui_wants_keyboard_input()
                && bind_fit_2d.is_bound()
                && ui
                    .ctx()
                    .input_mut(|i| i.consume_key(bind_fit_2d.modifiers_of(), bind_fit_2d.key_of()))
            {
                core.canvas2d.needs_fit = true;
            }

            // Pan: drag with the middle mouse button, or hold Space and drag
            // with the left one (for trackpads and pens). A Space pan holds
            // until the button is released, so it never turns into a stroke.
            let space_held = !ui.ctx().egui_wants_keyboard_input()
                && ui.input(|i| i.key_down(egui::Key::Space));
            if hovered && space_held && pressed {
                core.canvas2d.space_panning = true;
            }
            if !primary_down {
                core.canvas2d.space_panning = false;
            }
            let space_panning = core.canvas2d.space_panning;
            if (hovered && ui.input(|i| i.pointer.middle_down())) || space_panning {
                let delta = ui.input(|i| i.pointer.delta());
                if delta != egui::Vec2::ZERO {
                    core.canvas2d.center += egui::vec2(delta.x, delta.y);
                    ui.ctx().request_repaint();
                }
            }
            if hovered && space_held {
                ui.ctx().set_cursor_icon(if space_panning {
                    egui::CursorIcon::Grabbing
                } else {
                    egui::CursorIcon::Grab
                });
            }

            // Zoom about a screen point, keeping the texel under it fixed.
            let zoom_about = |c: &mut Canvas2D, new_zoom: f32, at: Option<egui::Pos2>| {
                let new_zoom = new_zoom.clamp(0.01, 64.0);
                if new_zoom == c.zoom {
                    return;
                }
                let at = at.unwrap_or(rect.center());
                let factor = new_zoom / c.zoom;
                // The image center moves away from `at` by the same factor.
                let img_center = rect.center() + c.center;
                c.center = at + (img_center - at) * factor - rect.center();
                c.zoom = new_zoom;
            };
            // Pinch (and Ctrl + wheel, which egui reports the same way).
            let pinch = ui.input(|i| i.zoom_delta());
            if hovered && pinch != 1.0 {
                let z = core.canvas2d.zoom * pinch;
                zoom_about(&mut core.canvas2d, z, pointer);
                ui.ctx().request_repaint();
            }
            // + / - step by powers of two so pixel art lands on whole zooms.
            if hovered && core.recording.is_none() && !ui.ctx().egui_wants_keyboard_input() {
                let (zin, zout) = ui.input(|i| {
                    (
                        i.key_pressed(egui::Key::Plus) || i.key_pressed(egui::Key::Equals),
                        i.key_pressed(egui::Key::Minus),
                    )
                });
                if zin || zout {
                    let step = core.canvas2d.zoom.log2();
                    let step = if zin { step.floor() + 1.0 } else { step.ceil() - 1.0 };
                    zoom_about(&mut core.canvas2d, step.exp2(), pointer);
                    ui.ctx().request_repaint();
                }
            }

            // Zoom: plain scroll resizes about the cursor; shift+scroll keeps
            // resizing the brush (same modifier mapping as the 3D viewport).
            let scroll = ui.input(|i| i.smooth_scroll_delta);
            let shift = ui.input(|i| i.modifiers.shift);
            let scroll_amount = if scroll.y.abs() > scroll.x.abs() {
                scroll.y
            } else {
                scroll.x
            };
            if hovered && scroll_amount != 0.0 && pinch == 1.0 {
                if shift {
                    let factor = 1.0 - scroll_amount * 0.015;
                    core.brush.size = (core.brush.size * factor).clamp(1.0, 300.0);
                } else {
                    // Scale about the cursor: the texel under the pointer stays
                    // fixed on screen while everything else zooms around it.
                    let new_zoom =
                        (core.canvas2d.zoom * (scroll_amount * 0.0015).exp()).clamp(0.01, 64.0);
                    if new_zoom != core.canvas2d.zoom {
                        let factor = new_zoom / core.canvas2d.zoom;
                        let new_center = if let Some(p) = pointer {
                            let before_size =
                                egui::vec2(tw_f * core.canvas2d.zoom, th_f * core.canvas2d.zoom);
                            let before_min =
                                rect.center() + core.canvas2d.center - before_size * 0.5;
                            let fu = ((p.x - before_min.x) / before_size.x).clamp(0.0, 1.0);
                            let fv = ((p.y - before_min.y) / before_size.y).clamp(0.0, 1.0);
                            let after_size = before_size * factor;
                            let after_min =
                                egui::pos2(p.x - fu * after_size.x, p.y - fv * after_size.y);
                            after_min + after_size * 0.5 - rect.center()
                        } else {
                            core.canvas2d.center
                        };
                        core.canvas2d.center = new_center;
                    }
                    core.canvas2d.zoom = new_zoom;
                    ui.ctx().request_repaint();
                }
            }

            // Image placement from the final camera: a single on-screen rect
            // for the whole atlas at `zoom` screen px per texel.
            let img_size = egui::vec2(tw_f * core.canvas2d.zoom, th_f * core.canvas2d.zoom);
            let img_rect =
                egui::Rect::from_center_size(rect.center() + core.canvas2d.center, img_size);
            let p = ui.painter_at(rect);
            draw_checkerboard(ui, img_rect, p.clip_rect());
            p.image(
                handle_id,
                img_rect,
                egui::Rect::from_min_max(egui::pos2(0.0, 0.0), egui::pos2(1.0, 1.0)),
                egui::Color32::WHITE,
            );
            if core.show_pixel_grid {
                draw_pixel_grid(&p, img_rect, tw, th, core.canvas2d.zoom, pal.dark);
            }
            draw_uv_overlay(ui, img_rect, p.clip_rect(), core);
            p.rect_stroke(
                img_rect,
                0.0,
                egui::Stroke::new(1.0, pal.well_border),
                egui::StrokeKind::Outside,
            );
            // Zoom pill floating in the canvas corner (size + zoom readout,
            // Fit, 1:1) instead of a toolbar row eating vertical space.
            {
                // Texel under the cursor and its on-screen (composited) colour.
                let hover_texel = pointer
                    .filter(|p| hovered && img_rect.contains(*p))
                    .map(|p| {
                        let x = (((p.x - img_rect.min.x) / img_rect.width()) * tw_f) as u32;
                        let y = (((p.y - img_rect.min.y) / img_rect.height()) * th_f) as u32;
                        (x.min(tw - 1), y.min(th - 1))
                    });
                let hover_rgba = hover_texel.and_then(|(x, y)| {
                    let r = core.mesh.as_ref()?.flattened_atlas_region(x, y, 1, 1)?;
                    Some([r.rgba[0], r.rgba[1], r.rgba[2], r.rgba[3]])
                });
                let pill = egui::Rect::from_min_size(
                    rect.left_bottom() + egui::vec2(8.0, -30.0),
                    egui::vec2((rect.width() - 16.0).max(0.0), 22.0),
                );
                let mut child = ui.new_child(
                    egui::UiBuilder::new()
                        .max_rect(pill)
                        .layout(egui::Layout::left_to_right(egui::Align::Center)),
                );
                egui::Frame::new()
                    .fill(pal.header.gamma_multiply(0.92))
                    .corner_radius(crate::ui_kit::RADIUS)
                    .inner_margin(egui::Margin::symmetric(6, 1))
                    .show(&mut child, |ui| {
                        ui.spacing_mut().item_spacing.x = 4.0;
                        ui.label(
                            egui::RichText::new(format!(
                                "{tw} × {th}  ·  {:.0}%",
                                core.canvas2d.zoom * 100.0
                            ))
                            .size(11.5)
                            .color(pal.chrome_text_weak),
                        );
                        if let Some((x, y)) = hover_texel {
                            ui.label(
                                egui::RichText::new(format!("·  {x}, {y}"))
                                    .size(11.5)
                                    .monospace()
                                    .color(pal.chrome_text_weak),
                            );
                            if let Some([r, g, b, a]) = hover_rgba {
                                let (sw, _) = ui.allocate_exact_size(
                                    egui::vec2(10.0, 10.0),
                                    egui::Sense::hover(),
                                );
                                ui.painter().rect_filled(
                                    sw,
                                    1.0,
                                    egui::Color32::from_rgba_unmultiplied(r, g, b, a),
                                );
                                ui.painter().rect_stroke(
                                    sw,
                                    1.0,
                                    egui::Stroke::new(1.0, pal.well_border),
                                    egui::StrokeKind::Outside,
                                );
                                ui.label(
                                    egui::RichText::new(format!("#{r:02X}{g:02X}{b:02X}  α{a}"))
                                        .size(11.5)
                                        .monospace()
                                        .color(pal.chrome_text_weak),
                                );
                            }
                        }
                        if crate::ui_kit::button(ui, "Fit", crate::ui_kit::Btn::Normal)
                            .on_hover_text("Fit the texture to the view")
                            .clicked()
                        {
                            core.canvas2d.needs_fit = true;
                        }
                        if crate::ui_kit::button(ui, "1:1", crate::ui_kit::Btn::Normal)
                            .on_hover_text("Actual pixels (100%)")
                            .clicked()
                        {
                            core.canvas2d.zoom = 1.0;
                            core.canvas2d.center = egui::Vec2::ZERO;
                        }
                    });
            }

            let mut painted = false;
            // Painting only happens over the atlas itself (not the empty canvas
            // around it, where pan/zoom still work) so a stroke outside the
            // texture never gets force-clamped to its edge.
            let editing_locked = core.active_tool != 3
                && (core.mesh.as_ref().map(active_layer_locked).unwrap_or(false)
                    || decals::active(core));
            let over_image = pointer.is_some_and(|p| img_rect.contains(p));
            // With no layers there is nothing to paint into: the 3D stamp path
            // returns early on the same condition (paint.rs stamp_texels), and
            // the `active_layer_texture_mut().unwrap()` calls below would panic.
            let has_layer = core.mesh.as_ref().is_some_and(|m| !m.layers.is_empty());
            // Only presses that started on the canvas paint (see the 3D view).
            // egui clears the press origin on the release frame, so a stroke
            // already in progress counts as started here.
            let pressed_here = ui
                .input(|i| i.pointer.press_origin())
                .is_some_and(|p| rect.contains(p))
                || (released && core.stroke_2d.is_some());
            if hovered
                && over_image
                && pressed_here
                && !space_held
                && !space_panning
                && !editing_locked
                && has_layer
                && !core.brush_menu_open
                && (primary_down || pressed || released)
            {
                let pw = img_rect.width();
                let ph = img_rect.height();
                if pw > 0.0 && ph > 0.0 {
                    if let Some(p_pos) = pointer {
                        let u = ((p_pos.x - img_rect.min.x) / pw).clamp(0.0, 1.0);
                        let v = ((p_pos.y - img_rect.min.y) / ph).clamp(0.0, 1.0);

                        let mode = if core.active_tool == 0 || core.active_tool == 4 {
                            crate::paint::StampMode::Paint
                        } else {
                            crate::paint::StampMode::Erase
                        };
                        // Stamping happens through `&core.brush` directly (no per-dab copies):
                        // only the mode and the footprint kind are tool-driven —
                        // eraser vs paint, and rect tools stamp a Square in 2D.
                        // The chosen shape is restored after the stroke branch.
                        core.brush.mode = mode;
                        let prev_kind = core.brush.kind;
                        // Only a press on the mesh gets a layer made for it:
                        // off the mesh nothing is painted.
                        if pressed
                            && matches!(core.active_tool, 0 | 2)
                            && ((core.active_tool == 0 && !core.clip_2d_to_island)
                                || core.mesh.as_ref().is_some_and(|m| {
                                    crate::paint::uv_hit_triangle(m, (u, v)).is_some()
                                }))
                        {
                            ensure_paint_layer(core);
                        }
                        // Mask painting: white reveals, erase hides. Restored
                        // with `prev_kind` on every way out of this branch.
                        let paint_mask = painting_mask(core);
                        let prev_color = core.brush.color;
                        if paint_mask {
                            core.brush.color = MASK_PAINT;
                        }
                        if core.active_tool == 4 {
                            core.brush.kind = crate::brush::FootprintKind::Square;
                        }

                        // Brush radius in texels: the on-screen footprint stays
                        // `brush_size` px at any zoom, so the cursor ring always
                        // matches the stamp it previews.
                        let brush_r_texels = core.brush.size * (tw as f32 / pw);

                        if core.active_tool == 3 {
                            // Pick tool: sample directly from the atlas at the
                            // cursor UV and switch back to Brush. The composite
                            // (what's on screen) is flattened lazily only on
                            // press — a discrete action, not per frame.
                            if pressed {
                                if let Some(flat) =
                                    core.mesh.as_ref().and_then(|m| m.flattened_atlas())
                                {
                                    let px = (u * flat.width as f32).round() as u32;
                                    let py = (v * flat.height as f32).round() as u32;
                                    let px = px.min(flat.width.saturating_sub(1));
                                    let py = py.min(flat.height.saturating_sub(1));
                                    let idx = ((py * flat.width + px) * 4) as usize;
                                    if idx + 3 < flat.rgba.len() {
                                        let c: [u8; 4] = [
                                            flat.rgba[idx],
                                            flat.rgba[idx + 1],
                                            flat.rgba[idx + 2],
                                            flat.rgba[idx + 3],
                                        ];
                                        core.brush.color = c;
                                        core.active_tool = 0;
                                        core.status = format!(
                                            "Picked rgba({}, {}, {}, {}) — back to Brush",
                                            c[0], c[1], c[2], c[3]
                                        );
                                    }
                                }
                            }
                        } else if core.active_tool == 2 {
                            // Fill tool: flood the region around the click with
                            // the current brush colour. This routes through the
                            // SAME flood the 3D viewport uses, so both agree:
                            // bounded by colour, scoped to the linked mesh part,
                            // and crossing UV seams. The UV editor has no 3D
                            // raycast, so the clicked texel is resolved to its
                            // triangle first.
                            if pressed {
                                if let Some(mesh) = core.mesh.as_mut() {
                                    if on_paint_target(mesh, paint_mask, |mesh| {
                                        crate::paint::fill_region_uv(
                                            mesh,
                                            (u, v),
                                            core.brush.color,
                                            core.brush.opacity,
                                            core.fill_tolerance,
                                        )
                                    }) {
                                        core.palette_edit_pending = false;
                                        if let Some(m) = core.mesh.as_ref() {
                                            core.history.record(snapshot_of(m));
                                        }
                                        painted = true;
                                    } else {
                                        core.status =
                                            "Nothing to fill here — that texel is not on the mesh"
                                                .to_string();
                                    }
                                }
                            }
                        } else if primary_down {
                            // Brush / Eraser / Rect: the press stamps the initial dab
                            // (so a click-and-hold with no travel still leaves a mark),
                            // then freehand dabs continue while the button is held.
                            // Rect (tool 4) rides the same path with a square
                            // footprint — same continuous behavior as the 3D
                            // viewport. The stroke self-heals: if the pointer
                            // briefly leaves the canvas mid-drag, a new stroke
                            // begins on re-entry.
                            if core.stroke_2d.is_none() {
                                core.palette_edit_pending = false;
                                if let Some(m) = core.mesh.as_ref() {
                                    core.history.record(snapshot_of(m));
                                }
                                // Pattern-locked 2D texture strokes pin the sprite phase to the
                                // stroke-start texel, mirroring the 3D anchor.
                                let pattern = if core.brush.pattern_lock
                                    == crate::brush::PatternLock::Aligned
                                    && core.brush.kind == crate::brush::FootprintKind::Sprite
                                    && core.brush.sprite.is_some()
                                    && core.active_tool != 4
                                {
                                    Some(crate::brush::PatternAnchor::Uv {
                                        x: u * tw as f32,
                                        y: v * th as f32,
                                        radius: brush_r_texels,
                                    })
                                } else {
                                    None
                                };
                                // Pattern-locked strokes always allocate the
                                // stroke buffer so the replace blend caps every
                                // overlap at one dab's worth (never "fill up");
                                // plain non-accumulative brushes allocate as before.
                                let stroke_alpha = if core.brush.accumulate && pattern.is_none() {
                                    None
                                } else if let Some(mesh) = core.mesh.as_ref() {
                                    let (tw, th) = mesh
                                        .active_layer_texture()
                                        .map(|t| (t.width as usize, t.height as usize))
                                        .unwrap_or((0, 0));
                                    if tw > 0 && th > 0 {
                                        Some(vec![0u8; tw * th])
                                    } else {
                                        None
                                    }
                                } else {
                                    None
                                };
                                // Lock the stroke to the UV island under the press.
                                // Built once per stroke: rasterizing the island's
                                // texels costs far more than any single dab, so a
                                // per-dab rebuild would dominate the frame.
                                let island = if core.clip_2d_to_island {
                                    core.mesh
                                        .as_ref()
                                        .and_then(|m| crate::paint::uv_island_mask(m, (u, v)))
                                        .map(Some)
                                } else {
                                    Some(None) // unclipped by choice
                                };
                                // A press that lands off the mesh has no island to
                                // lock to, and must paint NOTHING. It is not
                                // "no clipping" — passing that through would put
                                // the unclipped disc straight back on the atlas.
                                // Falls through to the restores below instead
                                // of returning, so the cursor and the brush
                                // menu still draw this frame.
                                if let Some(island) = island {
                                    core.stroke_2d = Some(StrokeState {
                                        last: egui::pos2(u, v),
                                        start: egui::pos2(u, v),
                                        last_dab: egui::pos2(u, v),
                                        acc: 0.0,
                                        next_t: 0.0,
                                        accel: None,
                                        stroke_alpha,
                                        pattern,
                                        unwrap: None,
                                        unwrap_upload: None,
                                        island,
                                    });
                                    if let Some(mesh) = core.mesh.as_mut() {
                                        let mut dirty = mesh.dirty;
                                        let st = core.stroke_2d.as_mut().unwrap();
                                        on_paint_target(mesh, paint_mask, |mesh| {
                                            crate::paint::stamp_2d(
                                                mesh.active_layer_texture_mut().unwrap(),
                                                (u, v),
                                                brush_r_texels,
                                                &core.brush,
                                                &mut dirty,
                                                st.stroke_alpha.as_deref_mut(),
                                                st.pattern.as_ref(),
                                                st.island.as_ref(),
                                            )
                                        });
                                        mesh.dirty = dirty;
                                    }
                                    painted = true;
                                } else {
                                    core.status = "Not on the mesh — painting only affects the UV \
                                                   island under the cursor (turn off Clip to island \
                                                   to paint anywhere)"
                                        .to_string();
                                }
                            } else if let Some(st) = core.stroke_2d.as_mut() {
                                // Dab-to-dab travel is accumulated in *texel*
                                // space: spacing is in screen px (the 3D
                                // viewport semantics), but the 2D cursor lives
                                // in normalized UV — on a 1024² atlas a "6px"
                                // step must be 6 texels, not 6 UV units.
                                // World-locked pattern strokes ride an even
                                // denser train (half the brush radius) so the
                                // soft window masks overlap into a continuous
                                // anchored stroke — no coin-edge chain.
                                // Pattern-aligned texture strokes share this
                                // spaced dab loop and the `stroke_alpha`
                                // replace buffer, so overlaps stay flat.
                                let spacing = if st.pattern.is_some() {
                                    core.brush.pattern_spacing()
                                } else {
                                    core.brush.effective_spacing()
                                };
                                let mut dabs: Vec<egui::Pos2> = Vec::new();
                                let to_px = |x: f32, y: f32| egui::pos2(x * tw_f, y * th_f);

                                if ui.input(|i| i.modifiers.shift) {
                                    let start_px = to_px(st.start.x, st.start.y);
                                    let now_px = to_px(u, v);
                                    let dir = (now_px - start_px).normalized();
                                    let total = (now_px - start_px).length();
                                    while st.next_t + spacing <= total {
                                        st.next_t += spacing;
                                        let dab = start_px + dir * st.next_t;
                                        dabs.push(egui::pos2(dab.x / tw_f, dab.y / th_f));
                                    }
                                } else {
                                    let (dabs_here, acc, last_dab) =
                                        crate::paint::spaced_freehand_dabs(
                                            to_px(st.last.x, st.last.y),
                                            to_px(u, v),
                                            to_px(st.last_dab.x, st.last_dab.y),
                                            st.acc,
                                            spacing,
                                        );
                                    st.acc = acc;
                                    st.last_dab = egui::pos2(last_dab.x / tw_f, last_dab.y / th_f);
                                    dabs.extend(
                                        dabs_here
                                            .into_iter()
                                            .map(|p| egui::pos2(p.x / tw_f, p.y / th_f)),
                                    );
                                }
                                st.last = egui::pos2(u, v);

                                if let Some(mesh) = core.mesh.as_mut() {
                                    for dab in &dabs {
                                        let mut dirty = mesh.dirty;
                                        on_paint_target(mesh, paint_mask, |mesh| {
                                            crate::paint::stamp_2d(
                                                mesh.active_layer_texture_mut().unwrap(),
                                                (dab.x, dab.y),
                                                brush_r_texels,
                                                &core.brush,
                                                &mut dirty,
                                                st.stroke_alpha.as_deref_mut(),
                                                st.pattern.as_ref(),
                                                st.island.as_ref(),
                                            )
                                        });
                                        mesh.dirty = dirty;
                                    }
                                    painted = !dabs.is_empty();
                                }
                            }
                        }
                        core.brush.kind = prev_kind;
                        if paint_mask {
                            core.brush.color = prev_color;
                        }
                    }
                }
            }

            if painted {
                flush_paint_edit(core);
                if core.active_tool == 1 {
                    core.status = "Erased — fully transparent (alpha 0) in 2D preview".to_string();
                }
                ui.ctx().request_repaint();
            }

            // End the stroke on pointer release or when the pointer leaves the
            // painting surface — the whole canvas, or the atlas itself while it
            // wanders through the surrounding margin (mirrors the 3D viewport's
            // hover-gating). Keeping the stroke alive across a margin excursion
            // would re-interpolate a straight chord between the exit and re-entry
            // dabs over the image.
            if !(hovered && over_image && primary_down) {
                core.stroke_2d = None;
            }

            // The 2D brush cursor mirrors the 3D viewport's: same fill/stroke colors,
            // same shape handling, and the actual brush sprite (shape + pattern +
            // rotation/flips) for texture brushes — all clipped to the canvas so
            // it never bleeds over the toolbar above.
            if hovered {
                if let Some(p_pos) = pointer {
                    let brush_r = core.brush.size;
                    let painting = core.active_tool == 0 || core.active_tool == 4;
                    let (fill, stroke, dot) = if painting {
                        (
                            egui::Color32::from_rgba_unmultiplied(
                                core.brush.color[0],
                                core.brush.color[1],
                                core.brush.color[2],
                                60,
                            ),
                            egui::Color32::from_rgba_unmultiplied(
                                core.brush.color[0],
                                core.brush.color[1],
                                core.brush.color[2],
                                255,
                            ),
                            egui::Color32::WHITE,
                        )
                    } else {
                        (
                            egui::Color32::from_rgba_unmultiplied(255, 255, 255, 30),
                            egui::Color32::WHITE,
                            egui::Color32::WHITE,
                        )
                    };
                    match core.active_tool {
                        4 => {
                            let square = egui::Rect::from_center_size(
                                p_pos,
                                egui::vec2(brush_r * 2.0, brush_r * 2.0),
                            );
                            p.rect_filled(square, 0.0, fill);
                            p.rect_stroke(
                                square,
                                0.0,
                                egui::Stroke::new(1.5, stroke),
                                egui::StrokeKind::Outside,
                            );
                        }
                        _ => match core.brush.kind {
                            crate::brush::FootprintKind::Round => {
                                p.circle_filled(p_pos, brush_r, fill);
                                p.circle_stroke(p_pos, brush_r, egui::Stroke::new(1.5, stroke));
                            }
                            crate::brush::FootprintKind::Square
                            | crate::brush::FootprintKind::Rect => {
                                let square = egui::Rect::from_center_size(
                                    p_pos,
                                    egui::vec2(brush_r * 2.0, brush_r * 2.0),
                                );
                                p.rect_filled(square, 0.0, fill);
                                p.rect_stroke(
                                    square,
                                    0.0,
                                    egui::Stroke::new(1.5, stroke),
                                    egui::StrokeKind::Outside,
                                );
                            }
                            crate::brush::FootprintKind::Diamond => {
                                let r = brush_r;
                                let pts = vec![
                                    p_pos + egui::vec2(0.0, -r),
                                    p_pos + egui::vec2(r, 0.0),
                                    p_pos + egui::vec2(0.0, r),
                                    p_pos + egui::vec2(-r, 0.0),
                                ];
                                p.add(egui::Shape::convex_polygon(
                                    pts,
                                    fill,
                                    egui::Stroke::new(1.5, stroke),
                                ));
                            }
                            crate::brush::FootprintKind::Sprite => {
                                // WYSIWYG cursor: rasterize the actual
                                // stamp (frame shape + tiled sprite +
                                // rotation + flips, tinted) at the real
                                // dab radius, so selecting
                                // Square/Diamond shows the
                                // square/diamond frame live under the
                                // cursor, matching exactly what a dab
                                // paints.
                                let tex = brush_cursor_preview(ui.ctx(), core, brush_r);
                                let side = (brush_r * 2.0).max(1.0);
                                let square =
                                    egui::Rect::from_center_size(p_pos, egui::vec2(side, side));
                                p.image(
                                    tex,
                                    square,
                                    egui::Rect::from_min_max(
                                        egui::pos2(0.0, 0.0),
                                        egui::pos2(1.0, 1.0),
                                    ),
                                    egui::Color32::WHITE,
                                );
                            }
                        },
                    }
                    p.circle_stroke(p_pos, 2.0, egui::Stroke::new(1.0, dot));
                    ui.ctx().request_repaint();
                }
            }
        }
    } else {
        let avail = ui.available_size();
        let img_size = egui::vec2(avail.x, avail.x.min(avail.y));
        let (rect, _) = ui.allocate_exact_size(img_size, egui::Sense::hover());
        ui.painter().rect_filled(rect, 0.0, UiPalette::of(ui).well);
        draw_uv_overlay(ui, rect, rect, core);
        ui.label("This model has no material texture.");
    }

    brush_menu_popup(ui, core);
}

/// Layer stack panel: per-layer visibility / lock / rename / opacity /
/// selection plus the structural operations (add, duplicate, delete, reorder).
/// The topmost layer is listed first. Rows reorder by dragging the ⠿ handle.
/// Every mutation here is undoable: visibility, lock, rename, blend, opacity
/// (recorded once per drag) and all structural edits.
fn layers_ui(ui: &mut Ui, core: &mut Core) {
    let Some(mesh) = core.mesh.as_mut() else {
        return;
    };

    let len = mesh.layers.len();
    core.layer_thumbs.refresh(ui.ctx(), core.preview_gen, &mesh.layers);
    // A stale rename target (layer removed/reordered underneath it) is dropped.
    if core.renaming.is_some_and(|r| r >= len) {
        core.renaming = None;
        core.rename_grab_focus = false;
    }

    let (i_eye, i_eye_off, i_lock, i_lock_open, i_grip) = {
        let s = &core.icons;
        (
            s.eye.clone(),
            s.eye_off.clone(),
            s.lock.clone(),
            s.lock_open.clone(),
            s.grip.clone(),
        )
    };
    let theme = ui.visuals().text_color();
    let dim = ui.visuals().weak_text_color();

    if mesh.layers.is_empty() {
        let pal = UiPalette::of(ui);
        ui.add_space(24.0);
        ui.vertical_centered(|ui| {
            ui.label(
                egui::RichText::new("No layers yet")
                    .size(13.0)
                    .color(pal.chrome_text_weak),
            );
            ui.add_space(4.0);
            ui.label(
                egui::RichText::new("Press + to add one and start painting.")
                    .size(11.0)
                    .color(pal.card_border_active),
            );
        });
        return;
    }

    let mut needs_refresh = false;
    let mut hover_target: Option<usize> = None;
    let mut drop_target: Option<(usize, bool)> = None;
    let drag_payload = egui::DragAndDrop::payload::<LayerDrag>(ui.ctx()).map(|p| *p);
    let is_dragging = drag_payload.is_some();
    let drag_from = drag_payload.map(|p| p.from);
    let pointer_pos = ui.input(|i| i.pointer.hover_pos());

    // Topmost layer listed first: iterate the stack in reverse. The whole list
    // is one drop zone; each unlocked row has a grip-icon drag handle as its
    // DnD source. Locked rows are rendered inert (no handle, no edits).
    let dropped = {
        ui.dnd_drop_zone::<LayerDrag, _>(egui::Frame::NONE, |ui| {
            ui.spacing_mut().item_spacing.y = 2.0;
            for li in (0..mesh.layers.len()).rev() {
                let (name, visible, locked, opacity, blend, is_decal, is_material) = {
                    let l = &mesh.layers[li];
                    (
                        l.name.clone(),
                        l.visible,
                        l.locked,
                        l.opacity,
                        l.blend,
                        l.decal.is_some(),
                        l.pattern.is_some(),
                    )
                };
                // (has mask, mask enabled)
                let mask_state = mesh.layers[li].mask.as_ref().map(|_| mesh.layers[li].mask_enabled);
                let mut mask_clicked = false;
                let is_active = li == mesh.active_layer;
                let is_renaming = core.renaming == Some(li);
                let grab = core.rename_grab_focus && is_renaming;
                let mut local_buf = if is_renaming {
                    core.rename_buf.clone()
                } else {
                    name.clone()
                };

                let mut toggled = false;
                let mut lock_toggled = false;
                let mut selected = false;
                let mut start_rename = false;
                let mut commit_rename = false;
                let mut cancel_rename = false;

                // Blender-style card container
                let pal = UiPalette::of(ui);
                let is_being_dragged = drag_from == Some(li);
                let card_bg = if is_being_dragged {
                    // Origin slot looks vacated / ghosted
                    egui::Color32::from_rgba_unmultiplied(
                        pal.card.r(),
                        pal.card.g(),
                        pal.card.b(),
                        90,
                    )
                } else if is_active {
                    pal.card_active
                } else {
                    pal.panel
                };
                let card_stroke = if is_being_dragged {
                    egui::Stroke::new(
                        1.0,
                        egui::Color32::from_rgba_unmultiplied(
                            ACCENT.r(),
                            ACCENT.g(),
                            ACCENT.b(),
                            120,
                        ),
                    )
                } else {
                    egui::Stroke::NONE
                };

                let row_id = Id::new(("pixforge_layer_row_hover", li));
                let row_hot = ui.data(|d| d.get_temp::<bool>(row_id).unwrap_or(false));
                let card_bg = if !is_being_dragged && !is_active && row_hot {
                    pal.panel_header_hover
                } else {
                    card_bg
                };
                let card_resp = egui::Frame::NONE
                    .fill(card_bg)
                    .stroke(card_stroke)
                    .corner_radius(egui::CornerRadius::same(RADIUS_CONTROL))
                    .inner_margin(egui::Margin { left: 4, right: 6, top: 4, bottom: 4 })
                    .show(ui, |ui| {
                        ui.horizontal(|ui| {
                            ui.set_min_height(36.0);
                            ui.spacing_mut().item_spacing.x = 6.0;
                            // Grip: faint until the row is hovered.
                            if !locked {
                                ui.dnd_drag_source(
                                    Id::new(("pixforge_layer_row", li)),
                                    LayerDrag { from: li },
                                    |ui| {
                                        let img = egui::Image::new(&i_grip)
                                            .fit_to_exact_size(egui::vec2(12.0, 14.0))
                                            .tint(if row_hot { dim } else { pal.card_border });
                                        let resp =
                                            ui.add(img).on_hover_cursor(egui::CursorIcon::Grab);
                                        resp.on_hover_text("Drag to reorder");
                                    },
                                );
                            } else {
                                ui.add_space(12.0);
                            }

                            // Thumbnail of the layer's paint.
                            let (thumb_rect, thumb_resp) = ui.allocate_exact_size(
                                egui::vec2(36.0, 36.0),
                                egui::Sense::click(),
                            );
                            thumbs::draw(
                                ui.painter(),
                                thumb_rect,
                                core.layer_thumbs.paint(li),
                                pal.dark,
                            );
                            if is_active && !core.edit_mask {
                                ui.painter().rect_stroke(
                                    thumb_rect.expand(1.5),
                                    5.0,
                                    egui::Stroke::new(1.5, ACCENT),
                                    egui::StrokeKind::Outside,
                                );
                            }
                            if !visible {
                                ui.painter().rect_filled(
                                    thumb_rect,
                                    4.0,
                                    egui::Color32::from_black_alpha(140),
                                );
                            }
                            if thumb_resp.clicked() {
                                selected = true;
                            }

                            // Mask thumbnail, linked to the paint like a chain.
                            if let Some(mask_on) = mask_state {
                                let (r, resp) = ui.allocate_exact_size(
                                    egui::vec2(36.0, 36.0),
                                    egui::Sense::click(),
                                );
                                thumbs::draw(ui.painter(), r, core.layer_thumbs.mask(li), pal.dark);
                                if is_active && core.edit_mask {
                                    ui.painter().rect_stroke(
                                        r.expand(1.5),
                                        5.0,
                                        egui::Stroke::new(1.5, ACCENT),
                                        egui::StrokeKind::Outside,
                                    );
                                }
                                if !mask_on {
                                    ui.painter().line_segment(
                                        [r.left_bottom() + egui::vec2(4.0, -4.0), r.right_top() + egui::vec2(-4.0, 4.0)],
                                        egui::Stroke::new(2.0, pal.warn),
                                    );
                                }
                                if resp
                                    .on_hover_cursor(egui::CursorIcon::PointingHand)
                                    .on_hover_text(if mask_on {
                                        "Mask: click to paint on it"
                                    } else {
                                        "Mask (bypassed): click to paint on it"
                                    })
                                    .clicked()
                                {
                                    mask_clicked = true;
                                }
                            }

                            // Name over a quiet line saying what this layer is.
                            let mut parts: Vec<String> = Vec::new();
                            if is_decal {
                                parts.push("Sticker".to_string());
                            }
                            if is_material {
                                parts.push("Material".to_string());
                            } else if mask_state.is_some() {
                                parts.push(if core.edit_mask && is_active {
                                    "Painting mask".to_string()
                                } else {
                                    "Masked".to_string()
                                });
                            }
                            parts.push(blend.name().to_string());
                            parts.push(format!("{:.0}%", opacity * 100.0));
                            let sub = parts.join("  ");
                            ui.vertical(|ui| {
                                ui.spacing_mut().item_spacing.y = 1.0;
                                ui.add_space(2.0);
                                let text_w = (ui.available_width() - 48.0).max(40.0);
                                if is_renaming {
                                    let r = ui.add(
                                        crate::ui_kit::text_line(&mut local_buf)
                                            .desired_width(text_w)
                                            .clip_text(true),
                                    );
                                    if grab {
                                        r.request_focus();
                                    }
                                    if r.changed() {
                                        core.rename_buf = local_buf.clone();
                                    }
                                    if r.lost_focus() {
                                        commit_rename = true;
                                    }
                                    if ui.input(|i| i.key_pressed(egui::Key::Escape)) {
                                        cancel_rename = true;
                                    }
                                } else {
                                    let name_label = egui::RichText::new(&name)
                                        .size(12.5)
                                        .color(if !visible {
                                            dim
                                        } else {
                                            pal.chrome_text
                                        });
                                    ui.set_max_width(text_w);
                                    let r = ui
                                        .add(
                                            egui::Label::new(name_label)
                                                .sense(egui::Sense::click())
                                                .truncate(),
                                        )
                                        .on_hover_cursor(egui::CursorIcon::PointingHand);
                                    if r.clicked() {
                                        selected = true;
                                    }
                                    if r.double_clicked() {
                                        start_rename = true;
                                    }
                                    r.on_hover_text("Click to select, double-click to rename");
                                    if ui
                                        .add(
                                            egui::Label::new(
                                                egui::RichText::new(&sub)
                                                    .size(11.0)
                                                    .color(pal.chrome_text_weak),
                                            )
                                            .sense(egui::Sense::click())
                                            .truncate(),
                                        )
                                        .clicked()
                                    {
                                        selected = true;
                                    }
                                }
                            });

                            ui.with_layout(
                                egui::Layout::right_to_left(egui::Align::Center),
                                |ui| {
                                    ui.spacing_mut().item_spacing.x = 2.0;
                                    // Lock shows when locked, or on hover.
                                    if locked || row_hot {
                                        lock_toggled = icon_button(
                                            ui,
                                            if locked { &i_lock } else { &i_lock_open },
                                            15.0,
                                            true,
                                            if locked { ACCENT } else { dim },
                                            if locked {
                                                "Unlock layer"
                                            } else {
                                                "Lock layer: protects it from paint, fill and property edits"
                                            },
                                        )
                                        .clicked();
                                    } else {
                                        ui.add_space(25.0);
                                    }
                                    toggled = icon_button(
                                        ui,
                                        if visible { &i_eye } else { &i_eye_off },
                                        15.0,
                                        true,
                                        if visible { theme } else { dim },
                                        if visible { "Hide layer" } else { "Show layer" },
                                    )
                                    .clicked();
                                },
                            );
                        });
                    });
                let hot_now = ui.rect_contains_pointer(card_resp.response.rect);
                if hot_now != row_hot {
                    ui.data_mut(|d| d.insert_temp(row_id, hot_now));
                    ui.ctx().request_repaint();
                }

                let card_rect = card_resp.response.rect;
                if ui.rect_contains_pointer(card_rect) {
                    hover_target = Some(li);
                }

                // Draw active layer left amber accent stripe (Blender Outliner style)
                if is_active {
                    let stripe_rect = egui::Rect::from_min_max(
                        egui::pos2(card_rect.left(), card_rect.top() + 8.0),
                        egui::pos2(card_rect.left() + 2.5, card_rect.bottom() - 8.0),
                    );
                    ui.painter().rect_filled(stripe_rect, 1.5, ACCENT);
                }

                // Drag-and-drop indicator & target detection
                if is_dragging {
                    if let Some(pos) = pointer_pos {
                        if card_rect.expand2(egui::vec2(15.0, 3.0)).contains(pos) {
                            let above_in_ui = pos.y < card_rect.center().y;
                            if drag_from != Some(li) {
                                drop_target = Some((li, above_in_ui));

                                // Draw Blender-style insertion indicator line
                                let line_y = if above_in_ui {
                                    card_rect.top() - 2.0
                                } else {
                                    card_rect.bottom() + 2.0
                                };
                                let p = ui.painter();
                                p.line_segment(
                                    [
                                        egui::pos2(card_rect.left() + 4.0, line_y),
                                        egui::pos2(card_rect.right() - 4.0, line_y),
                                    ],
                                    egui::Stroke::new(2.5, ACCENT),
                                );
                                p.circle_filled(
                                    egui::pos2(card_rect.left() + 6.0, line_y),
                                    3.5,
                                    ACCENT,
                                );
                            }
                        }
                    }
                }

                if toggled {
                    core.history.record(snapshot_of(mesh));
                    mesh.layers[li].visible = !mesh.layers[li].visible;
                    needs_refresh = true;
                }
                if lock_toggled {
                    core.history.record(snapshot_of(mesh));
                    mesh.layers[li].locked = !mesh.layers[li].locked;
                    needs_refresh = true;
                    core.status = if mesh.layers[li].locked {
                        "Layer locked".to_string()
                    } else {
                        "Layer unlocked".to_string()
                    };
                }
                if mask_clicked {
                    mesh.active_layer = li;
                    core.edit_mask = true;
                    core.status = format!("Painting the mask of {}", mesh.layers[li].name);
                }
                if selected {
                    mesh.active_layer = li;
                    // Picking a layer by name targets its paint; the mask chip
                    // targets the mask. A material layer is painted through
                    // its mask, and selecting it picks its material.
                    let l = &mesh.layers[li];
                    let mat = l
                        .pattern
                        .as_ref()
                        .and_then(|p| crate::materials::find(&p.material));
                    core.edit_mask = mat.is_some() && l.mask.is_some();
                    core.paint_material = mat.map(|m| m.name);
                    if let Some(p) = l.pattern.as_ref().filter(|_| mat.is_some()) {
                        core.material_scale = p.scale;
                    }
                    core.status = format!(
                        "Editing {} ({})",
                        l.name,
                        if l.visible { "visible" } else { "hidden" }
                    );
                }
                if start_rename {
                    core.renaming = Some(li);
                    core.rename_buf = name.clone();
                    core.rename_grab_focus = true;
                }
                if cancel_rename {
                    core.renaming = None;
                    core.rename_grab_focus = false;
                }
                if commit_rename {
                    core.renaming = None;
                    core.rename_grab_focus = false;
                    if local_buf.trim().is_empty() {
                        local_buf = name.clone();
                    }
                    if local_buf != name {
                        core.history.record(snapshot_of(mesh));
                        mesh.layers[li].name = local_buf;
                        core.status = format!("Renamed layer to {}", mesh.layers[li].name);
                    }
                }
                if is_renaming {
                    core.rename_grab_focus = false;
                }
            }
        })
        .1
    };

    // --- Floating ghost card during drag -------------------------------------------
    // When a layer is being dragged, render a semi-transparent copy of its card
    // following the pointer so the user feels like they are truly holding the layer.
    if is_dragging {
        if let (Some(drag_idx), Some(ptr)) = (drag_from, pointer_pos) {
            if drag_idx < mesh.layers.len() {
                let ghost_layer = &mesh.layers[drag_idx];
                let ghost_name = ghost_layer.name.clone();
                let ghost_visible = ghost_layer.visible;
                let ghost_opacity = ghost_layer.opacity;
                egui::Area::new(egui::Id::new("layer_dnd_ghost"))
                    .order(egui::Order::Tooltip)
                    .fixed_pos(ptr + egui::vec2(14.0, -10.0))
                    .interactable(false)
                    .show(ui.ctx(), |ui| {
                        let pal = UiPalette::of(ui);
                        let ghost_bg = egui::Color32::from_rgba_unmultiplied(
                            pal.card_active.r(),
                            pal.card_active.g(),
                            pal.card_active.b(),
                            235,
                        );
                        egui::Frame::NONE
                            .fill(ghost_bg)
                            .stroke(egui::Stroke::new(1.5, ACCENT))
                            .corner_radius(egui::CornerRadius::same(RADIUS_CONTROL))
                            .inner_margin(egui::Margin::symmetric(8, 5))
                            .show(ui, |ui| {
                                ui.set_max_width(160.0);
                                ui.horizontal(|ui| {
                                    ui.spacing_mut().item_spacing.x = 6.0;
                                    // drag-handle dot accent
                                    let (r, _) = ui.allocate_exact_size(
                                        egui::vec2(8.0, 14.0),
                                        egui::Sense::hover(),
                                    );
                                    for dy in [-3.0f32, 0.0, 3.0] {
                                        ui.painter().circle_filled(
                                            r.center() + egui::vec2(0.0, dy),
                                            1.8,
                                            ACCENT,
                                        );
                                    }
                                    let vis_color = if ghost_visible {
                                        pal.chrome_text
                                    } else {
                                        pal.chrome_text_weak
                                    };
                                    ui.label(
                                        egui::RichText::new(&ghost_name)
                                            .color(pal.chrome_text)
                                            .strong()
                                            .size(12.0),
                                    );
                                    ui.with_layout(
                                        egui::Layout::right_to_left(egui::Align::Center),
                                        |ui| {
                                            ui.label(
                                                egui::RichText::new(format!(
                                                    "{:.0}%",
                                                    ghost_opacity * 100.0
                                                ))
                                                .color(vis_color)
                                                .size(10.0),
                                            );
                                        },
                                    );
                                });
                            });
                    });
            }
        }
    }
    // ---------------------------------------------------------------------------------

    if let Some(payload) = dropped {
        if let Some((target_li, above_in_ui)) = drop_target {
            if payload.from < mesh.layers.len()
                && target_li < mesh.layers.len()
                && payload.from != target_li
            {
                core.history.record(snapshot_of(mesh));
                let new_active = move_layer_relative(
                    &mut mesh.layers,
                    payload.from,
                    target_li,
                    above_in_ui,
                    mesh.active_layer,
                );
                mesh.active_layer = new_active;
                core.renaming = None;
                core.stroke = None;
                core.stroke_2d = None;
                needs_refresh = true;
                core.status = format!("Reordered layer {}", mesh.layers[new_active].name);
            }
        } else if let Some(to) = hover_target.filter(|&t| t != payload.from) {
            if payload.from < mesh.layers.len() && to < mesh.layers.len() {
                core.history.record(snapshot_of(mesh));
                let new_active =
                    reorder_layers(&mut mesh.layers, payload.from, to, mesh.active_layer);
                mesh.active_layer = new_active;
                core.renaming = None;
                core.stroke = None;
                core.stroke_2d = None;
                needs_refresh = true;
                core.status = format!("Reordered layer {}", mesh.layers[new_active].name);
            }
        }
    }

    if needs_refresh {
        core.needs_texture_upload = true;
        core.needs_material_upload = true;
        core.preview_gen += 1;
        ui.ctx().request_repaint();
    }

}

fn draw_checkerboard(ui: &Ui, rect: egui::Rect, clip: egui::Rect) {
    let square = (rect.width() / 24.0).ceil().max(8.0);
    let pal = UiPalette::of(ui);
    let colors = [pal.checker_a, pal.checker_b];
    let painter = ui.painter_at(clip);
    let mut row = 0;
    let mut y = rect.top();
    while y < rect.bottom() {
        let h = square.min(rect.bottom() - y);
        let mut col = 0;
        let mut x = rect.left();
        while x < rect.right() {
            let w = square.min(rect.right() - x);
            let c = colors[(row + col) % 2];
            painter.rect_filled(
                egui::Rect::from_min_size(egui::pos2(x, y), egui::vec2(w, h)),
                0.0,
                c,
            );
            col += 1;
            x += square;
        }
        row += 1;
        y += square;
    }
}

/// Texel grid over the 2D canvas, faded in from 800% zoom so it never turns
/// the image into a moiré of lines. Only the visible lines are drawn.
fn draw_pixel_grid(p: &egui::Painter, img: egui::Rect, tw: u32, th: u32, zoom: f32, dark: bool) {
    const MIN_ZOOM: f32 = 8.0;
    if zoom < MIN_ZOOM || tw == 0 || th == 0 {
        return;
    }
    let fade = ((zoom - MIN_ZOOM) / MIN_ZOOM).clamp(0.0, 1.0);
    let base = if dark { 255 } else { 0 };
    let col = egui::Color32::from_rgba_unmultiplied(base, base, base, (18.0 + 30.0 * fade) as u8);
    let stroke = egui::Stroke::new(1.0, col);
    let vis = img.intersect(p.clip_rect());
    if !vis.is_positive() {
        return;
    }
    let x0 = (((vis.left() - img.left()) / zoom).floor() as u32).min(tw);
    let x1 = (((vis.right() - img.left()) / zoom).ceil() as u32).min(tw);
    for x in x0.max(1)..x1 {
        let sx = img.left() + x as f32 * zoom;
        p.vline(sx, vis.y_range(), stroke);
    }
    let y0 = (((vis.top() - img.top()) / zoom).floor() as u32).min(th);
    let y1 = (((vis.bottom() - img.top()) / zoom).ceil() as u32).min(th);
    for y in y0.max(1)..y1 {
        let sy = img.top() + y as f32 * zoom;
        p.hline(vis.x_range(), sy, stroke);
    }
}

/// Draws the mesh's UV layout (its islands/wireframe as seen in a UV editor)
/// over the preview rect. Boundary edges get a bright thick stroke; shared
/// interior edges stay thin and faded. `clip` keeps stray UV lines from
/// painting over the surrounding UI when the atlas overhangs the canvas.
fn draw_uv_overlay(ui: &mut Ui, rect: egui::Rect, clip: egui::Rect, core: &Core) {
    if !core.show_uv_overlay {
        return;
    }
    let Some(mesh) = core.mesh.as_ref() else {
        return;
    };
    if mesh.uvs.is_empty() || mesh.indices.is_empty() {
        return;
    }

    let mut edge_count: HashMap<(u32, u32), u32> = HashMap::new();
    for tri in mesh.indices.chunks_exact(3) {
        for (a, b) in [(tri[0], tri[1]), (tri[1], tri[2]), (tri[2], tri[0])] {
            let key = if a < b { (a, b) } else { (b, a) };
            *edge_count.entry(key).or_insert(0) += 1;
        }
    }

    let to_pos = |u: f32, v: f32| -> egui::Pos2 {
        egui::pos2(
            rect.left() + u * rect.width(),
            rect.top() + v * rect.height(),
        )
    };

    let painter = ui.painter_at(clip);
    uvfix::paint_overlaps(&painter, core, to_pos);
    let pal = UiPalette::of(ui);
    let (boundary_col, interior_col) = if pal.dark {
        (
            egui::Color32::from_rgb(255, 214, 96),
            egui::Color32::from_rgba_unmultiplied(120, 190, 255, 190),
        )
    } else {
        (
            egui::Color32::from_rgb(176, 122, 12),
            egui::Color32::from_rgba_unmultiplied(30, 110, 190, 200),
        )
    };
    let boundary_stroke = egui::Stroke::new(2.0, boundary_col);
    let interior_stroke = egui::Stroke::new(1.0, interior_col);

    for ((a, b), count) in &edge_count {
        let (u0, v0) = mesh.uvs[*a as usize];
        let (u1, v1) = mesh.uvs[*b as usize];
        painter.line_segment(
            [to_pos(u0, v0), to_pos(u1, v1)],
            if *count == 1 {
                boundary_stroke
            } else {
                interior_stroke
            },
        );
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A config saved *before* a set of actions existed encodes them as a
    /// missing-key map; loading must give those actions their default bindings
    /// while preserving explicit (including explicitly-unbound) entries.
    #[test]
    fn shortcuts_missing_actions_fall_back_to_defaults() {
        use serde::ser::SerializeMap;
        use serde::Serializer;
        let mut w = Vec::new();
        let mut se = rmp_serde::Serializer::new(&mut w);
        let mut map = se.serialize_map(Some(2)).unwrap();
        map.serialize_entry(
            ShortcutAction::Undo.serial(),
            &KeyBind::new(egui::Key::A, egui::Modifiers::NONE),
        )
        .unwrap();
        map.serialize_entry(
            ShortcutAction::ToggleOverlayBar.serial(),
            &KeyBind::unbound(),
        )
        .unwrap();
        map.end().unwrap();

        let sc: Shortcuts = rmp_serde::from_slice(&w).unwrap();
        // Explicit entries survive verbatim…
        assert_eq!(sc.get(ShortcutAction::Undo).label(), "A");
        assert!(!sc.get(ShortcutAction::ToggleOverlayBar).is_bound());
        // …and actions the map never mentioned get their default bindings.
        assert_eq!(sc.get(ShortcutAction::OpenModel).label(), "Ctrl O");
        assert_eq!(sc.get(ShortcutAction::SelectBrush).label(), "B");
        // An unknown action id is skipped, not fatal.
        let mut w2 = Vec::new();
        let mut se2 = rmp_serde::Serializer::new(&mut w2);
        let mut map2 = se2.serialize_map(Some(1)).unwrap();
        map2.serialize_entry("obsolete_action", &KeyBind::unbound())
            .unwrap();
        map2.end().unwrap();
        let sc2: Shortcuts = rmp_serde::from_slice(&w2).unwrap();
        assert_eq!(sc2, Shortcuts::default());
    }

    #[test]
    fn new_panels_dock_behind_layers() {
        let dock = default_dock();
        let (node, tab) = dock.find_main_surface_tab(&Panel::SmartMaterials).unwrap();
        let egui_dock::Node::Leaf(leaf) = &dock.main_surface()[node] else {
            panic!("not a leaf");
        };
        assert!(leaf.tabs.contains(&Panel::Layers));
        assert_ne!(leaf.active, tab, "the new tab must not cover Layers");
        assert_eq!(
            dock.iter_all_tabs()
                .filter(|(_, t)| **t == Panel::SmartMaterials)
                .count(),
            1
        );
    }

    #[test]
    fn ui_memory_round_trips() {
        let dock = default_dock();
        let mem = UiMemory {
            dock,
            panel_visible: vec![true, true, false, true, true, false],
            active_tool: 2,
            channels: [true, false, true, false, false, true],
            brush_size: 42.0,
            brush_hardness: 0.25,
            brush_opacity: 0.75,
            brush_spacing: 12.0,
            brush_color: [12, 34, 56, 255],
            show_uv_overlay: false,
            show_uv_checker_3d: true,
            show_uv_grid_3d: false,
            brush_shape: 2,
            brush_rotation: 0.5,
            brush_flip_x: true,
            brush_flip_y: false,
            brush_pattern_lock: 1,
            brush_texture_scale: 1.75,
            brush_texture_locked: true,
            material: crate::render::Material {
                roughness: 0.3,
                metallic: 1.0,
                emissive: 0.5,
                ambient_occlusion: 0.7,
                sun_intensity: 3.5,
                sun_color: [0.9, 0.8, 0.7],
                sun_enabled: false,
                sun_elevation: 45.0,
                sun_azimuth: 180.0,
                env_rotation: 90.0,
                sky_color: [0.55, 0.44, 0.33],
                env_intensity: 0.4,
                exposure: 1.6,
                fill_intensity: 0.3,
                parallax: 0.03,
            },
            show_tool_strip: false,
            theme: 2,
            shortcuts: Shortcuts::default(),
            camera: Some(CameraState {
                eye: [1.0, 2.0, 3.0],
                target: [0.5, 0.5, 0.5],
                radius: 4.25,
                ortho: false,
            }),
            layout: LayoutMemory {
                workspace: Workspace::Split,
                side_tab: SideTab::Color,
                shelf_open: false,
            },
            secondary_color: Some([1, 2, 3, 255]),
            brush_entry: Some(("Wood".into(), "Grain".into())),
            show_pixel_grid: Some(false),
            clip_2d_to_island: None,
        };

        let bytes = rmp_serde::to_vec(&mem).expect("serialize");
        let back: UiMemory = rmp_serde::from_slice(&bytes).expect("deserialize");

        assert_eq!(
            back.dock.iter_all_tabs().count(),
            mem.dock.iter_all_tabs().count()
        );
        assert_eq!(back.panel_visible, mem.panel_visible);
        assert_eq!(back.active_tool, 2);
        assert_eq!(back.channels, mem.channels);
        assert_eq!(back.brush_size, 42.0);
        assert_eq!(back.brush_spacing, 12.0);
        assert!(!back.show_uv_overlay);
        assert!(back.show_uv_checker_3d);
        assert!(!back.show_uv_grid_3d);
        assert_eq!(back.brush_shape, 2);
        assert_eq!(back.brush_rotation, 0.5);
        assert!(back.brush_flip_x);
        assert!(!back.brush_flip_y);
        assert_eq!(back.brush_pattern_lock, 1);
        assert_eq!(back.material, mem.material);
        assert_eq!(back.material.roughness, 0.3);
        assert_eq!(back.material.exposure, 1.6);
        assert_eq!(back.camera.unwrap().radius, 4.25);
        assert_eq!(back.theme, 2);
        assert_eq!(back.shortcuts, mem.shortcuts);
        assert_eq!(back.layout.workspace, Workspace::Split);
        assert_eq!(back.layout.side_tab, SideTab::Color);
        assert!(!back.layout.shelf_open);
        assert_eq!(back.secondary_color, Some([1, 2, 3, 255]));
        assert_eq!(back.brush_entry, Some(("Wood".into(), "Grain".into())));
        assert!(back
            .shortcuts
            .get(ShortcutAction::Undo)
            .label()
            .to_ascii_lowercase()
            .contains("ctrl"));
        assert!(!back
            .shortcuts
            .get(ShortcutAction::ToggleOverlayBar)
            .is_bound());

        // The fixup path must keep every panel present.
        let all: Vec<Panel> = back.dock.iter_all_tabs().map(|(_, tab)| *tab).collect();
        for panel in Panel::ALL {
            assert!(
                all.contains(&panel),
                "panel {panel:?} missing after restore"
            );
        }
    }

    fn snap(r: u8) -> LayerStackSnapshot {
        LayerStackSnapshot {
            active_layer: 0,
            layers: vec![LayerSnapshot {
                mask: None,
                mask_enabled: true,
                decal: None,
                pattern: None,
                name: "Layer 1".to_string(),
                visible: true,
                locked: false,
                opacity: 1.0,
                blend: crate::io::BlendMode::Normal,
                roughness: 0.55,
                metallic: 0.0,
                emissive: 0.0,
                ambient_occlusion: 1.0,
                height: 0.0,
                bump_strength: 2.0,
                clearcoat: 0.0,
                clearcoat_roughness: 0.6,
                specular_ior: 1.5,
                emissive_color: [1.0, 1.0, 1.0],
                texture: crate::io::TextureData {
                    width: 2,
                    height: 2,
                    rgba: vec![r; 16],
                },
            }],
        }
    }

    #[test]
    fn reorder_layers_moves_and_keeps_active_valid() {
        let mut layers = vec![
            crate::io::Layer::blank("a", 2, 2, [0, 0, 0, 0]),
            crate::io::Layer::blank("b", 2, 2, [0, 0, 0, 0]),
            crate::io::Layer::blank("c", 2, 2, [0, 0, 0, 0]),
            crate::io::Layer::blank("d", 2, 2, [0, 0, 0, 0]),
        ];
        // Move top-of-storage (index 3) down-visually → land on row 0: d,a,b,c.
        let na = reorder_layers(&mut layers, 3, 0, 3);
        let names: Vec<_> = layers.iter().map(|l| l.name.clone()).collect();
        assert_eq!(names, ["d", "a", "b", "c"]);
        assert_eq!(na, 0); // the moved layer is active, now at 0

        // Active elsewhere shifts with the move.
        let mut layers2 = vec![
            crate::io::Layer::blank("a", 2, 2, [0, 0, 0, 0]),
            crate::io::Layer::blank("b", 2, 2, [0, 0, 0, 0]),
            crate::io::Layer::blank("c", 2, 2, [0, 0, 0, 0]),
            crate::io::Layer::blank("d", 2, 2, [0, 0, 0, 0]),
        ];
        // Move c (index 2) to land on row 1 → a,c,b,d; active was b (1).
        let na = reorder_layers(&mut layers2, 2, 1, 1);
        let names2: Vec<_> = layers2.iter().map(|l| l.name.clone()).collect();
        assert_eq!(names2, ["a", "c", "b", "d"]);
        assert_eq!(na, 2); // b slid from index 1 to 2

        // Move up-in-storage a (0) onto row 3 (top of display) → b,c,d,a; active a → 3.
        let mut layers3 = vec![
            crate::io::Layer::blank("a", 2, 2, [0, 0, 0, 0]),
            crate::io::Layer::blank("b", 2, 2, [0, 0, 0, 0]),
            crate::io::Layer::blank("c", 2, 2, [0, 0, 0, 0]),
            crate::io::Layer::blank("d", 2, 2, [0, 0, 0, 0]),
        ];
        let na = reorder_layers(&mut layers3, 0, 3, 0);
        let names3: Vec<_> = layers3.iter().map(|l| l.name.clone()).collect();
        assert_eq!(names3, ["b", "c", "d", "a"]);
        assert_eq!(na, 3);
    }

    #[test]
    fn move_layer_relative_tests() {
        let mut layers = vec![
            crate::io::Layer::blank("a", 2, 2, [0, 0, 0, 0]),
            crate::io::Layer::blank("b", 2, 2, [0, 0, 0, 0]),
            crate::io::Layer::blank("c", 2, 2, [0, 0, 0, 0]),
        ];
        // Move c (storage 2) below a (storage 0) in UI -> storage index 0
        let new_active = move_layer_relative(&mut layers, 2, 0, false, 2);
        let names: Vec<_> = layers.iter().map(|l| l.name.clone()).collect();
        assert_eq!(names, ["c", "a", "b"]);
        assert_eq!(new_active, 0);

        // Move c (storage 0) above b (storage 2) in UI -> storage index 2
        let new_active = move_layer_relative(&mut layers, 0, 2, true, 0);
        let names: Vec<_> = layers.iter().map(|l| l.name.clone()).collect();
        assert_eq!(names, ["a", "b", "c"]);
        assert_eq!(new_active, 2);

        // Move c (storage 2) below b (storage 1) in UI -> storage index 1
        let new_active = move_layer_relative(&mut layers, 2, 1, false, 0);
        let names: Vec<_> = layers.iter().map(|l| l.name.clone()).collect();
        assert_eq!(names, ["a", "c", "b"]);
        assert_eq!(new_active, 0);
    }

    #[test]
    fn snapshot_round_trips_locked_and_rename() {
        let mut mesh = crate::io::MeshData::uv_sphere(0.5, 3, 5);
        mesh.layers
            .push(crate::io::Layer::blank("base", 4, 4, [0, 0, 0, 0]));
        mesh.layers[0].locked = true;
        mesh.layers[0].name = "armor".to_string();

        let snap = snapshot_of(&mesh);
        let snap_layer = &snap.layers[0];
        assert!(snap_layer.locked);
        assert_eq!(snap_layer.name, "armor");

        // Rebuild a layer from the snapshot exactly like restore_snapshot does
        // (minus the GPU upload bits), and confirm locked + name survive.
        let rebuilt: Vec<crate::io::Layer> = snap
            .layers
            .iter()
            .map(|l| crate::io::Layer {
                mask: None,
                mask_enabled: true,
                decal: None,
                pattern: None,
                name: l.name.clone(),
                visible: l.visible,
                locked: l.locked,
                opacity: l.opacity,
                blend: l.blend,
                roughness: l.roughness,
                metallic: l.metallic,
                emissive: l.emissive,
                ambient_occlusion: l.ambient_occlusion,
                height: l.height,
                bump_strength: l.bump_strength,
                clearcoat: l.clearcoat,
                clearcoat_roughness: l.clearcoat_roughness,
                specular_ior: l.specular_ior,
                emissive_color: l.emissive_color,
                texture: l.texture.clone(),
            })
            .collect();
        assert!(rebuilt[0].locked);
        assert_eq!(rebuilt[0].name, "armor");
        assert_eq!(rebuilt[0].texture.width, mesh.layers[0].texture.width);
        assert_eq!(rebuilt[0].texture.rgba, mesh.layers[0].texture.rgba);
    }

    #[test]
    fn edit_history_undo_redo_round_trip() {
        let mut h = EditHistory::new(8);
        assert!(!h.can_undo());
        h.record(snap(1));
        h.record(snap(2));
        assert!(h.can_undo());

        // Undo twice: restores 2 then 1, pushes current onto redo.
        let cur = snap(3);
        let s1 = h.undo(cur).expect("undo 1");
        assert_eq!(s1.layers[0].texture.rgba, snap(2).layers[0].texture.rgba);
        assert!(h.can_redo());

        let cur = snap(2);
        let s2 = h.undo(cur).expect("undo 2");
        assert_eq!(s2.layers[0].texture.rgba, snap(1).layers[0].texture.rgba);
        assert!(h.can_redo());

        // Redo restores the most recent undone state.
        let cur = snap(1);
        let r1 = h.redo(cur).expect("redo 1");
        assert_eq!(r1.layers[0].texture.rgba, snap(2).layers[0].texture.rgba);
        assert!(h.can_redo());

        let cur = snap(2);
        let r2 = h.redo(cur).expect("redo 2");
        assert_eq!(r2.layers[0].texture.rgba, snap(3).layers[0].texture.rgba);
        assert!(!h.can_redo());
    }

    #[test]
    fn record_clears_redo_and_caps_undo() {
        let mut h = EditHistory::new(3);
        h.record(snap(1));
        h.record(snap(2));
        h.record(snap(3));
        let _ = h.undo(snap(9));
        assert!(h.can_redo());

        // A new record must clear the redo stack.
        h.record(snap(4));
        assert!(!h.can_redo());

        // Cap: only the last `limit` states survive. After the 5 extra records
        // plus the earlier manipulations, popping everything left exactly 3.
        for i in 1..=5 {
            h.record(snap(i));
        }
        while h.can_undo() {
            h.undo(snap(0));
        }
        assert!(!h.can_undo());
        assert_eq!(h.redo.len(), 3);
        h.clear();
        assert!(!h.can_undo());
        assert!(!h.can_redo());
    }

    #[test]
    fn mirrored_rays_reflect_across_the_center() {
        use glam::Vec3;
        let c = Vec3::new(1.0, 2.0, 3.0);
        let (o, d) = (Vec3::new(4.0, 2.5, 5.0), Vec3::new(-1.0, 0.0, 0.2));
        assert!(mirrored_rays([false; 3], c, o, d).is_empty());
        let x = mirrored_rays([true, false, false], c, o, d);
        assert_eq!(x, vec![(Vec3::new(-2.0, 2.5, 5.0), Vec3::new(1.0, 0.0, 0.2))]);
        assert_eq!(mirrored_rays([true, true, false], c, o, d).len(), 3);
        let all = mirrored_rays([true; 3], c, o, d);
        assert_eq!(all.len(), 7);
        // Every image is distinct and keeps its distance to the centre.
        for (i, (mo, md)) in all.iter().enumerate() {
            assert!(((*mo - c).length() - (o - c).length()).abs() < 1e-5);
            assert!((md.length() - d.length()).abs() < 1e-6);
            assert!(all[i + 1..].iter().all(|(oo, _)| oo != mo));
        }
    }

    #[test]
    fn paint_target_edits_the_mask_and_swaps_back() {
        let mut mesh = MeshData {
            layers: vec![crate::io::Layer::blank("l", 2, 2, [9, 9, 9, 255])],
            ..Default::default()
        };
        let paint = mesh.layers[0].texture.clone();
        // No mask: the call edits the paint even when the mask is asked for.
        on_paint_target(&mut mesh, true, |m| m.layers[0].texture.rgba[0] = 1);
        assert_eq!(mesh.layers[0].texture.rgba[0], 1);
        mesh.layers[0].texture = paint.clone();
        mesh.layers[0].add_mask(crate::io::MaskFill::Hide);
        on_paint_target(&mut mesh, true, |m| {
            m.active_layer_texture_mut().unwrap().rgba[3] = 255;
        });
        assert_eq!(mesh.layers[0].texture, paint, "paint untouched");
        let mask = mesh.layers[0].mask.as_ref().unwrap();
        assert_eq!(mask.rgba[3], 255, "first mask texel revealed");
        assert_eq!(mask.rgba[7], 0);
        on_paint_target(&mut mesh, false, |m| m.layers[0].texture.rgba[0] = 7);
        assert_eq!(mesh.layers[0].texture.rgba[0], 7);
    }

    #[test]
    fn snapshot_of_clones_texture_state() {
        let mesh =
            crate::io::MeshData::uv_sphere(0.6, 4, 6).with_texture(crate::io::default_albedo());
        let s = snapshot_of(&mesh);
        assert_eq!(s.layers.len(), mesh.layers.len());
        assert_eq!(s.active_layer, mesh.active_layer);
        let src = &s.layers[0].texture;
        let dst = &mesh.layers[0].texture;
        assert_eq!(src.width, dst.width);
        assert_eq!(src.height, dst.height);
        assert_eq!(src.rgba, dst.rgba);
    }

    /// The nav-gizmo orthographic camera must unproject viewport rays that
    /// actually sweep the model: moving the pointer across the viewport must
    /// move the raycast hit accordingly (a frozen hit here would mean a brush
    /// that "doesn't move" in orthographic views).
    #[test]
    fn ortho_view_ray_sweeps_the_model() {
        use crate::io::{default_albedo, MeshData};
        use crate::paint::mesh_raycast;
        let mesh = MeshData::uv_sphere(0.6, 12, 16).with_texture(default_albedo());
        let mut cam = Camera::new(1920.0 / 1080.0);
        let c = mesh_center(&mesh);
        let r = mesh_bounds_radius(&mesh, c);
        cam.fit(c, r);
        cam.look_along(glam::Vec3::NEG_Z);

        let rect = egui::Rect::from_min_size(egui::Pos2::ZERO, egui::vec2(1920.0, 1080.0));
        let hits: Vec<glam::Vec3> = (0..=10)
            .map(|i| {
                // Sweep the central half of the viewport (inside the sphere's
                // screen span), so every column hits the surface.
                let nx = -0.5 + i as f32 / 10.0;
                let (o, d) = cam.ray(nx, 0.0);
                mesh_raycast(&mesh, o, d).unwrap().position
            })
            .collect();
        let _ = rect;
        // A frozen sweep here (all hits identical) is the "brush doesn't move"
        // bug; breaking it means the columns actually spread. They must spread
        // along the camera's geometric screen-right vector and nowhere else.
        let f = (cam.target - cam.eye).normalize();
        let right = f.cross(cam.up).normalize();
        let drift = hits[0] - hits[10];
        let along = drift.dot(right).abs();
        assert!(along > 0.5, "ortho ray sweep stalled: drift = {drift:?}");
        assert!(
            (drift - right * drift.dot(right)).length() < 1e-3,
            "ortho sweep not purely horizontal: drift = {drift:?}"
        );
        for pair in hits.windows(2) {
            assert_ne!(pair[0], pair[1], "ortho sweep froze mid-column");
        }
    }
}
