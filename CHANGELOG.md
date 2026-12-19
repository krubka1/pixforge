# Changelog

## 0.2.1 - 2026-12-19

### New

- **Shape stamps.** Star, Heart, Triangle, Hexagon, Moon, Sparkle and Cross
  in the brush picker, with crisp edges at any size. They stamp the same in
  the 3D view and the 2D canvas.

### Fixed

- **File dialogs no longer freeze the app.** The window keeps drawing while
  a dialog is open.
- **Gaps in 2D strokes.** Zoomed in on a small texture, even spacing 0 left
  gaps between dabs. Strokes are now continuous at any zoom.
- **Colour picker.** Picking an empty spot no longer gives an invisible
  brush (it now picks nothing). In 2D it takes exactly the pixel under the
  cursor, and a pick made while editing a mask is no longer lost.
- **Images with the wrong extension.** A JPEG or WebP saved as `.png` now
  opens as a decal, brush, dither pattern, environment or imported image
  instead of failing with "Invalid PNG signature".

### Notes

- With `RUST_LOG=info`, the log now records every status message and what
  triggered each slow full texture upload, to help track down bugs and lag.

## 0.2.0 - 2026-12-18

### New

- **Pixel look.** A new **Look** tab turns the painted texture into pixel
  art without touching your layers: a pixel size, colours snapped to a
  palette (your own, one built from the texture, or a bit depth per channel)
  and Bayer, noise or custom-image dithering. Every view, export and the
  Blender live link show the result, and it is saved with the project.
- **Baked shading.** Part of the look: light and shadow from the mesh's
  shape (light direction, cel bands, a shadow tint, occlusion, lit edges and
  dark cavities) painted in before the palette, so the shading is pixel art
  too. Turning it on starts the mesh bake if there is none.
- **Blender live link.** Paint in PixForge and see it on the model in
  Blender as you go. **Live Link → Save Blender Add-on…** writes the add-on
  to install in Blender. PixForge warns when the installed add-on is older than the one it ships.
- **Mesh baking and smart masks.** Bake ambient occlusion, curvature and
  thickness from the mesh, then generate layer masks from them (edges,
  cavities, occlusion, thin parts, surfaces facing up).
- **Stickers (decals).** Place an image on the model and move, resize,
  stretch and rotate it with handles in the 3D view. The toolbar's sticker
  button lists your recent images; you can also drop an image file onto the
  model.
- **Material painting**, **UV overlap check and smart unwrap** (your paint
  moves to the new layout) and **texture-set export** with presets for
  common engines.
- **Crash recovery.** Unsaved work is autosaved and offered back after a
  crash.

### Improved

- A new logo and app icon, chosen by community vote. The window now shows
  the icon on Linux and macOS too.
- A new interface: Paint 3D, Paint 2D and Split workspaces, a tool header,
  property tabs, layer thumbnails, and a Preferences window with a
  remappable keymap.
- The 2D editor: Space + drag to pan, pinch or Ctrl + wheel to zoom, +/- to
  zoom in steps, a pixel grid from 800%, the texel and colour under the
  cursor, a preview of Shift straight lines, a **Clip to island** toggle and
  navigation hints in the status bar.
- Smoother decal dragging on large textures.

### Fixed

- The Blender add-on no longer stops working when the texture size changes.
- The live link no longer gets stuck resending textures in a loop with
  older add-ons.
- Project saves are atomic, and malformed project, model, brush and palette
  files are rejected instead of crashing.

### Notes

- Projects are now format version 10. Older projects open as before;
  PixForge 0.1.0 cannot open projects saved by 0.2.0.
- The generated Material brush pack was removed; material painting replaces
  it.
- Live-link users should reinstall the add-on (1.1.1) with **Live Link →
  Save Blender Add-on…**.

## 0.1.0

First release.
