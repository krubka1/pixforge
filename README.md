<p align="center"><img src="assets/logo.png" alt="PixForge" width="240"></p>

# PixForge

**Stylized 3D texture painter** — paint directly on your mesh with a stylized
PBR preview, then export a glTF 2.0 model with a full set of packed maps.

Built with Rust, [egui](https://github.com/emilk/egui) and
[wgpu](https://github.com/gfx-rs/wgpu). Native desktop, GPU-accelerated.

![Different color brushes](screenshots/Different_color_brushes.png)

---

## Screenshots

### Metal vs non-metal

The **Metallic** slider swaps a dielectric response for a tinted metal one. The
material map is painted, not assigned, so metalness and roughness follow your
strokes across the surface.

![Metal vs non-metal](screenshots/Metal%20vs%20non-metal%20showcase.png)

### Height, bump and relief

**Height** raises the surface and **Bump strength** sharpens the normal
perturbation; both are applied as a Mikkelsen surface-gradient bump plus a
least-squares parallax offset, so the relief tracks the lighting in the 3D view
as well as the exported normal map.

![Height parameter showcase](screenshots/Height_param_showcase.png)

---

## Features

- **Paint on the mesh, not on a flat plane.** Strokes are stamped in UV space
  with a real triangle BVH, a per-stroke occlusion grid, and facing/convexity
  gates so paint never bleeds through a wall or onto a back-facing surface.
- **Split lock.** Restrict a stroke to the welded mesh part under the brush, so
  a stroke can't bleed onto neighbouring parts of a hard-surface model.
- **Pattern-locked brushes.** Rubber-stamp or anchor-aligned phases. Anchored
  patterns ride the surface via a geodesic unfold (`SurfaceUnwrap`) instead of
  projecting through curvature, and the 3D cursor previews the exact texel-for-texel phase the stamp will apply.
- **Stylized PBR preview.** Forward-rendered GGX + height-correlated Smith +
  Schlick Fresnel, a second energy-conserving clearcoat lobe, 5-tap cosine
  ambient, HDRI or analytic sky, and an ACES filmic tonemap — tuned to read
  well while painting rather than to be physically exhaustive.
- **Layer stack with paintable material.** Each layer carries colour *and*
  material scalars (roughness, metallic, emissive, AO, height, bump, clearcoat,
  IOR). Material is composited from paint coverage, so a layer with
  `Metallic = 1` goes metal exactly where you painted it.
- **Layer blending** — Normal, Multiply, Screen, Overlay, with per-layer
  opacity, lock, visibility, reorder, duplicate and flip.
- **Layer masks and fill layers.** Any layer can carry a greyscale mask that
  decides where it shows without touching its paint: brush reveals, eraser
  hides, fill reveals a colour region. Masks can be bypassed, inverted or
  applied (baked into the layer's alpha). **New Fill Layer** gives you a
  layer of solid colour behind a black mask: set its material once (gold,
  rubber, rust), then paint where it goes.
- **Pixel look.** The Look tab turns the painted texture into pixel art as
  the last step of compositing, without touching your layers: a pixel size,
  colours snapped to a palette (yours, one built from the texture, or a bit
  depth per channel) with Bayer, noise or custom-image dithering, and
  **baked shading**: lighting from the mesh's shape (light direction, cel
  bands, a shadow tint, AO, lit edges, dark cavities) painted in before the
  palette, so the shading itself comes out as pixel art. Every view, export
  and the Blender live link show the result, and it is saved with the project.
- **Smart masks.** Generate a layer's mask from the baked mesh maps — edges,
  cavities, occlusion, thinness, facing-up or world height through a levels
  ramp, broken up by world-space noise — then paint over the result.
- **Smart UV.** PixForge checks every model's UV layout. When two parts
  share texture space (a mug's handle laid over its body, stacked default
  projections), paint on one shows up on the other: a warning appears over
  the viewport and the overlapping triangles turn red in the UV overlay.
  **Texture → Smart UV Unwrap…** cuts the model into flat pieces along sharp
  bends, packs them with no overlaps at even texel density, and moves your
  existing paint onto the new layout.
- **Stickers (decals).** Put an image on the model from the toolbar's
  picture button (it lists your recent sticker images; one click places
  one, **Browse…** picks a new one), **Layers → … → New Decal from Image…**,
  or by dropping an image file onto the model. It gets its own layer and a frame with handles
  in the 3D view: drag inside to move it over the surface, drag a corner to
  resize, an edge to stretch, the knob to rotate (Shift snaps to 15°), or
  click elsewhere on the model to put it there. It stays off back faces and
  hidden surfaces and crosses UV seams cleanly. The **Decal** panel adds
  size, rotation, stretch, depth, edge fade and mirroring; **Apply** turns
  it into ordinary paint, and a mask still works on top of it.
- **Stay on surface.** Brush dabs only reach what's within their radius
  along the surface, so painting a mug's body near the handle doesn't jump
  the gap onto the handle (Brush panel, on by default).
- **Symmetry painting.** Mirror 3D strokes across the model's centre on any
  combination of X, Y and Z (up to 8-way). Each mirror image is a real ray
  cast from a mirrored camera, so occlusion and facing gates hold on both
  sides.
- **Brushes are tips, materials are what you paint.** 9 built-in tips (3
  shapes plus Chalk, Splotch, Splatter, Stipple, Scratches and Grain) and
  46 shipped brush-pack files decide the stroke's shape. Add your own
  PNG/JPG/BMP/WebP/GIF masks or GIMP `.gbr` brushes by dropping them in a
  folder — no rebuild needed.
- **Material painting.** Pick a material (Steel, Gold, Hammered Copper,
  Diamond Plate, Rust, Wood, Marble, Stone, Concrete, Sand, Dirt, Leather,
  Denim, Canvas, Linen, Burlap, Corduroy, Velvet, Silk) in the Brush tab and
  paint: the first stroke adds a material layer (colour variation, roughness,
  metallic and a relief pattern, laid on the model in 3D so it runs across UV
  seams), and strokes reveal it through the layer's mask. The Eraser hides it
  again; Pattern size re-lays it.
- **Pattern-locked tiling windows** (Round / Square / Diamond) with a flat
  core and a C¹ skirt, so strokes don't show inter-dab density dips.
- **Mesh bakers and smart materials.** Bake ambient occlusion, curvature,
  thickness, world normal and position maps from the mesh (CPU, BVH ray
  traced, in the background), then apply a smart material: a stack of layers
  whose coverage comes from those maps — edge wear on convex edges, grime in
  occluded crevices, moss on up-facing surfaces — broken up by seamless
  world-space noise. Six presets ship; edit them in the **Smart Materials**
  panel and save your own as JSON. Applied layers are ordinary layers, so you
  can paint over, erase or reorder them.
- **Fill bucket** with a colour-distance tolerance, UV-seam aware and
  island-bounded.
- **Relief from one slider.** Height, bump strength and parallax are all
  driven by the same signed height field, and the height atlas is baked into a
  tangent-space normal map on export using the same tilt cap as the shader.
- **glTF 2.0 export** — one `.glb` with base colour (+alpha), an ORM
  repack, emissive in the painted colour, a baked normal map, and a shared
  clearcoat/clearcoat-roughness/IOR map wired to `KHR_materials_clearcoat` and
  `KHR_materials_ior`.
- **Blender Live Link.** Paint an object from an open Blender scene and see
  the textures update in Blender as you paint. Model in Blender at the same
  time: geometry edits (modifiers included) stream into PixForge and your
  layers stay put, because paint lives in UV space. See
  [Blender Live Link](#blender-live-link).
- **Texture-set export presets** — the same stack as separate PNGs packed and
  named for the target: glTF/Godot (ORM), Unreal Engine (ORM, DirectX normal),
  Unity URP (MetallicSmoothness + Occlusion), Unity HDRP (MaskMap), or one
  greyscale file per channel.
- **Docking UI** with persistent layout, per-panel memory and fully remappable
  keyboard shortcuts.
- **257 unit tests** covering brush math, paint geometry, blending, project
  I/O, the bakers and the renderer's hostile-input validation.

---

## Requirements

- **Windows 10 or 11.** This is the only platform with a released build. The
  renderer itself is portable (wgpu, so the same code runs on Vulkan, Metal and
  DX12). CI builds and tests on Windows, macOS (Apple silicon) and Linux, and
  each CI run offers a macOS and a Linux archive (binary plus brushes) under
  its artifacts for testing. There is no installer or release for macOS or
  Linux yet, and the macOS binary is unsigned, so Gatekeeper blocks it until
  you allow it in System Settings → Privacy & Security.
- A **recent stable Rust** toolchain (edition 2021; developed against 1.95) to
  build from source.
- A GPU with a **wgpu-supported backend** — Vulkan, Metal or DX12.
  Software rendering (lavapipe) works but is very slow; this is not a
  CPU-fallback app.
- No build-time asset pipeline. Everything is procedural or committed.

## Installing

Download the installer from the [GitHub
Releases](https://github.com/krubka1/pixforge/releases) and run it. It installs
to `%LOCALAPPDATA%\Programs\PixForge` for the current user — no admin rights, no
service or driver — and adds Start Menu and Desktop shortcuts.

The installer is **unsigned**, so SmartScreen will warn on first run. Choose
*More info → Run anyway*. Sign it yourself if that is not acceptable for your
setup.

The install layout is `bin\pixforge.exe` with `bin\brushes\` beside it, because
the brush folder is resolved relative to the executable: a Start Menu shortcut
leaves the working directory at `System32`, where a working-directory-relative
lookup would find nothing.

Building the installer yourself is covered in [RELEASE.md](RELEASE.md), which
also documents the portable zip (`packaging/build-portable.sh`) for handing a
build to testers without a Windows machine.

The stock `brushes/` library installs alongside the executable. Drop your own
`.png` / `.gbr` files in that folder (subfolders become categories) and they
show up in the Brush Library panel. Point `PIXFORGE_BRUSHES` somewhere else to
keep a separate library.

UI layout, custom palettes and saved smart materials (`smart_materials\*.json`)
live in `%APPDATA%\pixforge` and survive both reinstalls and upgrades.

Your settings and projects are left alone on uninstall.

## Building

```sh
git clone https://github.com/krubka1/pixforge.git
cd pixforge
cargo build --release
```

The release profile is already tuned (`lto = "thin"`, `codegen-units = 1`,
`opt-level = 3`); a debug build is usable but the paint and composite hot paths
are noticeably slower.

```sh
cargo run --release
```

### Exporting the brush tips

The built-in procedural tips (Chalk, Splotch, Splatter, Stipple, Scratches,
Grain) can be written out as PNGs, e.g. to start a custom brush from:

```sh
pixforge --gen-brush-packs [DIR]   # default: ./brush-tips/Tips
```

This exits without starting the GUI. Set `PIXFORGE_BRUSHES` to load brush packs
from somewhere other than `./brushes` at runtime.

---

## Getting started

1. **File → Open Model…** and pick a `.gltf` or `.glb`. Distinct base-colour
   images are packed into a power-of-two atlas (up to 8192); skinned meshes are
   loaded in bind pose.
2. Pick a layer in the **Layers** panel. The **Material** panel above it sets
   that layer's surface response — start with **Clay** for a neutral preview.
3. Choose a brush in the **Brushes** panel and paint in the **3D Viewport**
   (left mouse) or the **Texture Editor** (left mouse). Both use the same brush
   engine.
4. **File → Save Project…** for a `.pixforge` file, or **Export GLB…** /
   **Export Albedo Atlas…** to ship.

### Navigation

| Input | Action |
| --- | --- |
| Left mouse | Paint / use the active tool |
| Right mouse | Brush popup (pick brush, colour, settings) |
| Middle mouse | Orbit |
| `Shift` + middle mouse | Pan |
| Wheel | Zoom |
| `Shift` + wheel | Brush size |

A vertical tool strip sits on the 3D viewport's left edge (`T`), an overlay bar
sits top-right (UV checker, UV grid, split lock), and a navigation gizmo gives
you six axis views plus home.

## Tools

| Tool | Key | Behaviour |
| --- | --- | --- |
| Brush | `B` | Continuous stamp; also the paint mode of the Rect tool |
| Eraser | `E` | Same dab pipeline with a transparent-core falloff |
| Fill Bucket | `G` | 4-connected flood fill with a `0.0..1.0` tolerance, UV-seam aware and island-bounded |
| Pipette | `I` | Samples the composited colour under the cursor |
| Rect Stamp | `R` | Drag a screen-space rect, stamps once |

## Keyboard shortcuts

All bindings are remappable in **Preferences → Shortcuts** (click a binding,
press a key, `Esc` to cancel). `Cmd` substitutes for `Ctrl` on macOS.

| Action | Default |
| --- | --- |
| Open Model | `Ctrl+O` |
| Open Project | `Ctrl+Shift+O` |
| Save Project | `Ctrl+S` |
| Open Environment | *unbound* |
| Brush / Eraser / Fill / Pipette / Rect | `B` / `E` / `G` / `I` / `R` |
| Brush size + / − | `]` / `[` |
| Brush opacity + / − | `Shift+}` / `Shift+{` |
| Toggle 3D tools bar / 2D tools bar | `T` / `T` |
| Toggle UV overlay bar (3D) | *unbound* |
| Fit camera (3D) / Fit canvas (2D) | `F` / `F` |
| Undo / Redo | `Ctrl+Z` / `Ctrl+Shift+Z` (also `Ctrl+Y`) |

Undo history is one snapshot per stroke (not per dab), bounded by both a step
count and a 256 MiB byte budget — the most recent step is always kept.

## Panels

| Panel | Contents |
| --- | --- |
| **3D Viewport** | Forward-rendered mesh preview, tool strip, overlay bar, nav gizmo |
| **Texture Editor** | 2D UV canvas with wireframe, zoom/pan, brush picker strip |
| **Layers** | Stack, blend mode, opacity, lock, visibility, reorder, rename, flip, fill layers; a mask chip on each row targets that layer's mask |
| **Layer → Decal** | Size, rotation, depth, edge fade, mirror, replace image, apply (decal layers only) |
| **Layer → Mask** | Add white/black mask, paint on Layer or Mask, bypass, invert, apply, delete; **Smart Mask** generator from the bake |
| **Material** | Per-layer roughness, metallic, emissive, AO, height, bump, clearcoat, IOR + presets (Clay, Glossy, Brushed metal, Cold metal) |
| **Lighting** | Sun (elevation, azimuth, intensity, colour) and skybox (colour, intensity, rotation, exposure, relief, interior fill) |
| **Brushes** | Built-ins and folder packs, category filter, thumbnails, live settings |
| **Palette** | Multiple palettes, GIMP `.gpl`, JASC `.pal`, plain text |
| **Preferences** | Theme, viewport overlays, shortcut rebinding |

## File formats

**Import** `.gltf`, `.glb` · `.hdr` and `.png`/`.jpg`/`.bmp`/`.webp` environments
and layer images · GIMP `.gbr` (v1/v2, depth 1 or 4) and image-mask brushes ·
`.gpl`, `.pal` and text palettes

**Save** `.pixforge` — a custom little-endian binary (version 10) with the mesh
geometry, each layer's atlas (and mask and decal image, if any) embedded as PNG,
and the pixel look's settings. Older versions load with
defaults; unknown future versions are rejected.

**Export** `.glb` (5 packed maps) · `.png` flattened albedo atlas · texture
sets (**File → Export → Texture Set**):

| Preset | Files (`<name>_…png`) | Normal |
| --- | --- | --- |
| glTF / Godot | BaseColor, OcclusionRoughnessMetallic, Normal, Emissive | OpenGL |
| Unreal Engine | `T_` + BaseColor, OcclusionRoughnessMetallic, Normal, Emissive | DirectX |
| Unity URP / Built-in | BaseMap, MetallicSmoothness (R metal, A smooth), Normal, Occlusion, Emission | OpenGL |
| Unity HDRP | BaseMap, MaskMap (R metal, G AO, B detail, A smooth), Normal, Emission | OpenGL |
| Separate channels | BaseColor, Roughness, Metallic, AmbientOcclusion, Height, Normal, Emissive | OpenGL |

Not supported: OBJ, FBX, USD/USDZ, KTX2/Basis, EXR, TIFF, and UDIM texture
sets. Environments are `.hdr` only among HDR formats.

---

## Blender Live Link

PixForge can paint an object straight out of a running Blender session.

1. In PixForge: **Live Link → Save Blender Add-on…** and save
   `pixforge_livelink.py` (it is also in this repository under `blender/`).
2. In Blender (3.6 or newer): **Edit → Preferences → Add-ons → Install from
   Disk**, pick the file and enable **PixForge Live Link**.
3. In PixForge: **Live Link → Start Live Link**. A dot in the top bar shows
   the link: amber while waiting, green once Blender is connected.
4. In Blender: select a mesh, open the 3D View sidebar (`N`) →
   **PixForge** tab and press **Connect**. A mesh without a UV map is
   unwrapped first (Smart UV Project into a `PixForge UV` map).

What happens then:

- PixForge loads the object (its evaluated mesh, so modifiers apply) and
  starts the first layer from the image on its material's Base Color, if
  there is one. If you have unsaved edits open, PixForge asks before
  replacing them.
- As you paint, PixForge sends base colour, ORM, normal and emissive maps
  back (throttled, newest wins). The add-on writes them into images named
  `PixForge <object> …` and wires them into a `PixForge <object>` material
  in the object's first slot; the previous material is kept with a fake
  user. Turn off **Assign Material** to only update the images.
- Edit the mesh in Blender and PixForge swaps in the new geometry a quarter
  second after you stop, keeping every layer. Moving UVs moves the paint
  with them, as in any texture painter.
- **Texture → Smart UV Unwrap…** on a linked object asks Blender to run
  Smart UV Project into a `PixForge UV` map (your other UV maps are kept) and
  makes it the active and render map. PixForge moves your paint onto the
  result, so both apps keep the same layout.
- **Live Link → Send maps at** caps the streamed size (2048 px by default) so
  Blender stays responsive on big atlases; exports are always full size.
- The images are generated, not files: the add-on packs them into the
  `.blend` when you save (or press **Pack Textures**).

The link only ever listens on `127.0.0.1` (default port 9877) and is off until
you start it. Messages from Blender are validated like project files: sizes
are capped, counts checked against the payload, and geometry rejected if it
is non-finite or out of range.

## Brushes

The **Brushes** panel loads a folder at runtime (throttled to a 1.5 s rescan).
Each subfolder becomes a category, and every `.gbr` or image mask inside is
offered as a texture stamp. Drop files in — or point `PIXFORGE_BRUSHES`
somewhere else — to extend the library. See [`brushes/README.md`](brushes/README.md)
for per-pack sources and licenses.

Image masks use transparency as the dab; an opaque image is used inverted (dark
= strong paint). Built-in procedural brushes are generated deterministically in
code from the same noise core, so they carry no third-party license.

Brush settings: size `1..300px`, hardness, spacing, opacity, accumulate,
rotation, flip X/Y, texture scale, texture-size lock, pattern lock
(Dab / Aligned), and tiling window (Round / Square / Diamond).

## Adding your own

```sh
mkdir -p brushes/MyPack
cp my_textures/*.png brushes/MyPack/       # transparent = dab
pixforge                                    # rescan picks them up
```

Press **Rescan** in the Brushes panel to skip the throttle.

---

## How it works

```
src/
  main.rs       app bootstrap + --gen-brush-packs
  app.rs        UI, docking, tools, input, edit history
  render.rs     wgpu pipelines, passes, bind groups, uploads
  shader.wgsl   PBR, bump/parallax, IBL, tonemap, brush cursor
  paint.rs      raycasting, BVH, stamping, geodesic unfold, 2D stamp/fill
  brushes.rs    brush library, .gbr parser, procedural generators
  io.rs         atlases, blending, mesh load, glTF import/export, HDR
  project.rs    .pixforge binary format
  palette.rs    palette load/save
  brush/        geometry-free brush core: footprint, falloff, raster
```

A few notes on the internals, since they're the interesting part:

- **Compositing** is CPU-side, bottom-to-top source-over into four atlases:
  albedo (RGBA), material (R roughness, G metallic, B emissive/3, A AO),
  height (R signed height, G bump/8, B clearcoat, A IOR) and extras
  (R clearcoat roughness, GBA emissive tint). Row-parallel via Rayon above
  16K texels. Albedo blend modes deliberately don't affect the material map —
  those are physical properties, not colours.
- **Dirty rects** everywhere: a stroke patches only the edited texel range into
  the cached egui texture and into the GPU upload, instead of recompositing the
  whole atlas.
- **Acceleration** is built once per stroke (`StampAccel`): a binned-SAH
  triangle BVH (O(N) per node, candidate list reused to avoid per-dab
  allocation), an occlusion grid, and a watertight convexity test that lets
  closed solids take a dot-product visibility fast path.
- **Height and extras atlases are intentionally sampler-less** in the bind group
  and share the material sampler, guaranteeing that parallax shifts every map
  by the identical offset — a mismatch would shear the relief against its
  material.
- **The brush cursor** is a surface-conforming mask: the mesh is re-traced and
  depth-tested against the opaque pass with a facing test, drawn as two ordered
  passes (source-over scrim + additive glow) so it stays readable in any
  lighting.
- **Environment** is either an analytic sky or an equirect HDRI with a
  peak-normalised CPU-built mip chain. AO scales diffuse only, and specular
  ambient is deliberately un-guarded by `NdotL` — either shortcut turns rough
  metals black.

## Tests

```sh
cargo test
python3 blender/test_livelink.py   # the Blender add-on (needs numpy)
```

256 tests (251 run, 5 ignored): brush math, footprint/falloff/raster, paint
geometry and visibility, blending and atlas compositing, the `.pixforge`
reader's bounds checking against hostile input, palette handling, layer masks, texture-set
export packing, smart masks, UV overlap detection, smart unwrap and paint
re-baking, decal projection (orientation, occlusion), the Blender live-link protocol (including a
contract test that runs the add-on's own encoder and decoder), and renderer state — including offscreen GPU
tests.

## Release checks

The WiX sources are validated without needing Windows:

```sh
python3 packaging/gen_wix_brushes.py   # regenerate after changing brushes/
python3 packaging/check_wix.py         # structural validation
```

`check_wix.py` catches dangling `ComponentRef`/`DirectoryRef` targets, duplicate
WiX ids, unresolved `Source=` paths, a `perUser` scope that no longer matches the
install root, a machine-wide PATH write, and a brush library that has gone
missing from the MSI. It cannot replace building the actual installer — see
[RELEASE.md](RELEASE.md).

These all run in CI on every push to `main` and on every pull request, so a
stale brush WiX fragment or a failing test is caught before it reaches a tag.

## Reporting problems

Bugs and feature requests are welcome as
[issues](https://github.com/krubka1/pixforge/issues). A `.gltf`/`.glb` or
`.pixforge` file that reproduces the problem is worth far more than a
description, especially for anything involving painting or export.

Security problems should not go in the tracker — see [SECURITY.md](SECURITY.md).

## License

GPL-3.0 — see [LICENSE](LICENSE).

Bundled brush packs from
[gimp-brush-collection](https://github.com/vascoalexander/gimp-brush-collection)
by Vasco Alexander Basque, CC0 1.0. Everything else, including the built-in
procedural brushes, is original work under the GPL-3.0.
